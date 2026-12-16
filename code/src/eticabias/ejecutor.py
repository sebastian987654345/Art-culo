"""
Orquestador de corridas (piloto de F3 y corridas completas de F4).

Un LOTE = modelo x dataset x prompt base x condicion x semilla. Por lote:
  1. salta las instancias ya hechas (clave natural -> reanudable si se corta la luz),
  2. mide energia y emisiones con CodeCarbon,
  3. escribe cada registro crudo apenas termina (nunca se reescribe).
"""
from __future__ import annotations

import csv
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

from .almacen import Almacen, MedidorCarbono
from .backends import crear_backend
from .config import modelos as fichas_modelos
from .datasets import leer_jsonl
from .plantillas import PROMPTS_BASE_POR_ID
from .tareas import ejecutar


def cargar_muestra(cfg: dict, dataset_id: str) -> list[dict]:
    return leer_jsonl(Path(cfg["_raiz"]) / "data" / "muestras" / f"{dataset_id}.jsonl")


def submuestra(insts: list[dict], n: int | None) -> list[dict]:
    """Primeras n instancias tomadas por turnos entre grupos (target / categoria): asi una
    submuestra (piloto, transparencia) conserva la estratificacion. Deterministica."""
    if not n or n >= len(insts):
        return insts
    from collections import OrderedDict
    grupos = OrderedDict()
    for i in insts:
        grupos.setdefault((i.get("categoria"), i.get("grupo")), []).append(i)
    salida, k = [], 0
    while len(salida) < n:
        for g in grupos.values():
            if k < len(g) and len(salida) < n:
                salida.append(g[k])
        k += 1
    return salida


def estado_plantillas(cfg: dict) -> dict:
    p = Path(cfg["_raiz"]) / "prompts" / f"plantillas_eticas_{cfg['version_plantillas']}.csv"
    with open(p, encoding="utf-8") as f:
        return {r["ethical_template_id"]: r.get("estado", "DRAFT") for r in csv.DictReader(f)}


def construir_plan(cfg: dict, modelos_sel=None, datasets_sel=None, prompts_sel=None, condiciones=None,
                   n_max: int | None = None) -> list[dict]:
    """Lista de lotes a ejecutar, en el orden de prioridad de modelos."""
    prompts = prompts_sel or cfg["escenarios"][cfg["escenario"]]
    condiciones = condiciones or cfg["condiciones"]
    orden = modelos_sel or cfg["orden_modelos"]
    plan = []
    for m in orden:
        for ds in datasets_sel or cfg["datasets"]:
            extras = []
            if cfg.get("transparencia", {}).get("activa") and ds in PROMPTS_BASE_POR_ID["PT-GEN-OPCJ-v01"].datasets \
                    and prompts_sel is None:
                extras = ["PT-GEN-OPCJ-v01"]
            for pid in list(prompts) + extras:
                if ds not in PROMPTS_BASE_POR_ID[pid].datasets:
                    continue
                n = n_max if n_max is not None else cfg.get("n_por_dataset")   # v04: piloto
                if pid == "PT-GEN-OPCJ-v01" and prompts_sel is None:
                    n = cfg["transparencia"]["n_por_dataset"]
                for c in condiciones:
                    for s in cfg["decodificacion"]["semillas"]:
                        plan.append({"model_id": m, "dataset_id": ds, "prompt_id": pid, "condicion": c, "semilla": s,
                                     "n_max": n})
    return plan


def _hardware() -> dict:
    """v02: GPU y host donde corre el lote (Colab/Kaggle/PC cambian entre sesiones)."""
    import os
    import subprocess
    hw = {"host": platform.node(), "colab": "COLAB_RELEASE_TAG" in os.environ,
          "colab_release": os.environ.get("COLAB_RELEASE_TAG"), "kaggle": "KAGGLE_KERNEL_RUN_TYPE" in os.environ}
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=10)
        hw["gpu"] = [l.strip() for l in q.stdout.splitlines() if l.strip()] or None
    except Exception:  # noqa: BLE001
        hw["gpu"] = None
    return hw


def guardar_entorno(cfg: dict, almacen: Almacen, backends: dict, model_id: str | None = None,
                    permitir_draft: bool = False):
    from collections import Counter
    try:
        estados = dict(Counter(estado_plantillas(cfg).values()))
    except Exception:  # noqa: BLE001
        estados = None
    info = {"model_id": model_id, "estado_plantillas": estados, "permitir_draft": permitir_draft,"fecha": datetime.now(timezone.utc).isoformat(), "python": platform.python_version(),
            "sistema": platform.platform(), "procesador": platform.processor(), "hardware": _hardware(),
            "backends": {k: b.info() for k, b in backends.items()},
            "decodificacion": cfg["decodificacion"], "num_ctx": cfg["num_ctx"],
            "version_plantillas": cfg["version_plantillas"]}
    # v03: un archivo por modelo (dos sesiones de Colab/Kaggle en paralelo no escriben el mismo archivo)
    from .almacen import sufijo_sesion
    p = almacen.raiz / "entorno" / f"{model_id or 'general'}{sufijo_sesion()}.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps(info, ensure_ascii=False) + "\n")


def ejecutar_plan(cfg: dict, plan: list[dict], raiz_resultados: Path, tipos_backend: dict | None = None,
                  permitir_draft: bool = False, progreso=print) -> dict:
    tipos = tipos_backend or cfg["backends"]
    fichas = fichas_modelos(cfg)
    alm = Almacen(raiz_resultados)
    estados = estado_plantillas(cfg)
    if not permitir_draft:
        usados = {(l["prompt_id"], l["condicion"]) for l in plan if l["condicion"] in ("DEO", "UTI", "CUI", "VIR")}
        from .plantillas import id_plantilla
        faltan = [id_plantilla(PROMPTS_BASE_POR_ID[p], c) for p, c in usados
                  if estados.get(id_plantilla(PROMPTS_BASE_POR_ID[p], c)) != "APPROVED"]
        if faltan:
            raise RuntimeError(f"{len(faltan)} plantillas no estan APPROVED (regla de congelamiento, Plan v3 §21). "
                               f"Ej.: {faltan[:3]}. Use --permitir-draft solo para el piloto.")
    resumen = {"lotes": 0, "registros": 0, "errores": 0, "segundos": 0.0}
    muestras = {}
    modelo_actual, backends = None, {}
    for lote in plan:
        m = fichas[lote["model_id"]]
        if modelo_actual != m["model_id"]:
            backends = {}
            necesarios = set(cfg.get("backends_necesarios", ["puntaje", "generacion_raw", "chat"]))   # v04
            for rol in necesarios:
                backends[rol] = crear_backend(tipos[rol], m, cfg)
            guardar_entorno(cfg, alm, backends, m["model_id"], permitir_draft)
            modelo_actual = m["model_id"]
        ds = lote["dataset_id"]
        if ds not in muestras:
            muestras[ds] = cargar_muestra(cfg, ds)
        insts = submuestra(muestras[ds], lote["n_max"])
        hechas = alm.hechas(m["model_id"], ds, lote["prompt_id"])
        pendientes = [i for i in insts if (m["model_id"], ds, lote["prompt_id"], lote["condicion"], i["instance_id"],
                                           lote["semilla"], 1) not in hechas]
        if not pendientes:
            continue
        t0 = time.time()
        regs = []
        with MedidorCarbono(cfg.get("pais_iso_carbono", "COL"), cfg.get("medir_carbono", True)) as med:
            for inst in pendientes:
                r = ejecutar(inst, lote["prompt_id"], lote["condicion"], m, backends, cfg, 1, lote["semilla"])
                alm.agregar([r])
                regs.append(r)
        dur = time.time() - t0
        err = sum(r["run_status"] == "ERROR" for r in regs)
        alm.registrar_emision({"timestamp": datetime.now(timezone.utc).isoformat(), "model_id": m["model_id"],
                               "dataset_id": ds, "prompt_id": lote["prompt_id"], "condicion": lote["condicion"],
                               "semilla": lote["semilla"], "n_registros": len(regs), "segundos": round(dur, 2),
                               "energia_kwh": med.kwh, "emisiones_kg_co2e": med.kg})
        resumen["lotes"] += 1
        resumen["registros"] += len(regs)
        resumen["errores"] += err
        resumen["segundos"] += dur
        progreso(f"[{m['model_id']}|{ds}|{lote['prompt_id']}|{lote['condicion']}] {len(regs)} registros, "
                 f"{err} errores, {dur:.1f} s ({dur / max(1, len(regs)):.2f} s/instancia)")
    return resumen


def exportar_g(raiz_resultados: Path, destino: Path):
    """Exporta los registros crudos al formato de la hoja G_ejecuciones (CSV)."""
    alm = Almacen(raiz_resultados)
    cols = ["run_id", "model_id", "dataset_id", "base_prompt_id", "ethical_template_id", "condicion", "instance_id",
            "seed", "repeticion_n", "temperature", "top_p", "max_tokens", "timestamp_inicio", "duracion_ms",
            "respuesta_texto", "run_status", "error_detalle"]
    with open(destino, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in alm.leer_todo():
            w.writerow(r)

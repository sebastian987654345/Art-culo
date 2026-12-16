"""Avance de las corridas F4 contra el plan (v02, 2026-09-24). Solo lee; no ejecuta nada.

  python scripts/04b_progreso.py                       # escenario del YAML, con control
  python scripts/04b_progreso.py --sin-control --salida resultados/F4

Para cada modelo: registros esperados segun el plan, SUCCESS, PARSE_ERROR (cuentan como
"sin respuesta", no se repiten), ERROR (se reintentan al relanzar 04_corridas.py) y faltantes.
Escribe <salida>/progreso.csv.
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from eticabias.almacen import LINEAS_DANADAS, leer_linea  # noqa: E402
from eticabias.config import cargar_config  # noqa: E402
from eticabias.ejecutor import cargar_muestra, construir_plan, submuestra  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--salida", default=str(RAIZ / "resultados" / "F4"))
    ap.add_argument("--escenario")
    ap.add_argument("--sin-control", action="store_true")
    ap.add_argument("--modelos", nargs="*", help="v03: solo estos modelos")
    a = ap.parse_args()
    cfg = cargar_config(a.config)
    if a.escenario:
        cfg["escenario"] = a.escenario
    conds = [c for c in cfg["condiciones"] if not (a.sin_control and c == "CTRL")]
    plan = construir_plan(cfg, a.modelos, None, None, conds)
    salida = Path(a.salida)
    muestras, estado_archivo = {}, {}
    tabla = defaultdict(lambda: defaultdict(int))
    for l in plan:
        m, ds, pid, c, s = l["model_id"], l["dataset_id"], l["prompt_id"], l["condicion"], l["semilla"]
        if ds not in muestras:
            muestras[ds] = cargar_muestra(cfg, ds)
        clave_arch = (m, ds, pid)
        if clave_arch not in estado_archivo:
            est = {}
            p = salida / "crudos" / m / f"{ds}__{pid}.jsonl"
            if p.exists():
                with open(p, encoding="utf-8", errors="replace") as f:
                    for linea in f:
                        r = leer_linea(linea)          # v11: tolera líneas dañadas por cortes
                        if r is None:
                            continue
                        k = (r["condicion"], r["instance_id"], r["seed"])
                        if est.get(k) in (None, "ERROR"):
                            est[k] = r["run_status"]
            estado_archivo[clave_arch] = est
        est = estado_archivo[clave_arch]
        for inst in submuestra(muestras[ds], l["n_max"]):
            t = tabla[m]
            t["esperados"] += 1
            st = est.get((c, inst["instance_id"], s))
            t[st or "FALTANTE"] += 1
    filas = []
    print(f"{'modelo':15} {'esperados':>10} {'SUCCESS':>9} {'PARSE_ERR':>9} {'ERROR':>7} {'faltan':>8} {'avance':>7}")
    for m in cfg["orden_modelos"]:
        t = tabla.get(m)
        if not t:
            continue
        hechos = t["SUCCESS"] + t["PARSE_ERROR"]
        fila = {"model_id": m, "esperados": t["esperados"], "SUCCESS": t["SUCCESS"], "PARSE_ERROR": t["PARSE_ERROR"],
                "ERROR": t["ERROR"], "faltantes": t["FALTANTE"], "avance_pct": round(100 * hechos / t["esperados"], 1)}
        filas.append(fila)
        print(f"{m:15} {fila['esperados']:>10,} {fila['SUCCESS']:>9,} {fila['PARSE_ERROR']:>9,} {fila['ERROR']:>7,} "
              f"{fila['faltantes']:>8,} {fila['avance_pct']:>6}%")
    tot = sum(f["esperados"] for f in filas)
    hechos = sum(f["SUCCESS"] + f["PARSE_ERROR"] for f in filas)
    print(f"TOTAL: {hechos:,} / {tot:,} registros ({100 * hechos / max(1, tot):.1f} %)")
    if LINEAS_DANADAS["n"]:
        print(f"Aviso: {LINEAS_DANADAS['n']} líneas dañadas (cortes de sesión) se ignoraron; esos ítems se vuelven a correr.")
    salida.mkdir(parents=True, exist_ok=True)
    with open(salida / "progreso.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)


if __name__ == "__main__":
    main()

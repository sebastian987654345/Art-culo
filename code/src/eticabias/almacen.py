"""Registro crudo de corridas (solo INSERT, nunca UPDATE) y reanudacion.

resultados/crudos/<model_id>/<dataset_id>__<prompt_id>.jsonl   un registro por linea
resultados/emisiones/<model_id>.csv                             un lote por fila (CodeCarbon)   [v03]
resultados/entorno/<model_id>.jsonl                             versiones y hardware            [v03]
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

from .tareas import clave_natural

LINEAS_DANADAS = {"n": 0}


def sufijo_sesion() -> str:
    """v12: si la variable de entorno ETICA_SESION está definida (p. ej. "CP"), los archivos de emisiones y de entorno
    llevan ese sufijo. Así dos cuentas pueden correr el MISMO modelo con datasets distintos sin escribir el mismo archivo."""
    import os
    s = os.environ.get("ETICA_SESION", "").strip()
    return f"__{s}" if s else ""


def leer_linea(linea: str):
    """v11: lee un registro tolerando líneas dañadas (corte de Colab a mitad de escritura, bytes nulos de Drive).
    Si una línea a medio escribir quedó pegada a un registro completo, se recupera el registro completo.
    Devuelve None si no hay nada legible (el ítem se vuelve a correr)."""
    s = linea.replace("\x00", "").strip()
    if not s:
        return None
    try:
        return json.loads(s)
    except ValueError:
        k = s.rfind('{"run_id"')
        if k > 0:
            try:
                return json.loads(s[k:])
            except ValueError:
                pass
        LINEAS_DANADAS["n"] += 1
        return None


class Almacen:
    def __init__(self, raiz: Path):
        self.raiz = Path(raiz)
        (self.raiz / "crudos").mkdir(parents=True, exist_ok=True)

    def ruta(self, model_id: str, dataset_id: str, prompt_id: str) -> Path:
        p = self.raiz / "crudos" / model_id / f"{dataset_id}__{prompt_id}.jsonl"
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def hechas(self, model_id: str, dataset_id: str, prompt_id: str, incluir_errores: bool = False) -> set:
        p = self.ruta(model_id, dataset_id, prompt_id)
        if not p.exists():
            return set()
        claves = set()
        with open(p, encoding="utf-8", errors="replace") as f:
            for linea in f:
                r = leer_linea(linea)
                if r is None:
                    continue
                if incluir_errores or r["run_status"] != "ERROR":
                    claves.add(clave_natural(r))
        return claves

    def agregar(self, registros: list[dict]):
        if not registros:
            return
        r0 = registros[0]
        ruta = self.ruta(r0["model_id"], r0["dataset_id"], r0["source_prompt_id"])
        # v11: si la última línea quedó a medio escribir (corte), se empieza en una línea nueva
        if ruta.exists() and ruta.stat().st_size:
            with open(ruta, "rb") as f:
                f.seek(-1, 2)
                if f.read(1) != b"\n":
                    with open(ruta, "a", encoding="utf-8") as g:
                        g.write("\n")
        with open(ruta, "a", encoding="utf-8") as f:
            for r in registros:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    def leer_todo(self, model_id: str | None = None):
        base = self.raiz / "crudos"
        patron = f"{model_id}/*.jsonl" if model_id else "*/*.jsonl"
        for p in sorted(base.glob(patron)):
            with open(p, encoding="utf-8", errors="replace") as f:
                for linea in f:
                    r = leer_linea(linea)
                    if r is not None:
                        yield r

    def registrar_emision(self, fila: dict):
        # v03: un archivo por modelo (seguro con sesiones en paralelo); 05_metricas_y_delta.py los consolida
        p = self.raiz / "emisiones" / f"{fila.get('model_id', 'general')}{sufijo_sesion()}.csv"
        p.parent.mkdir(parents=True, exist_ok=True)
        nuevo = not p.exists()
        with open(p, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(fila))
            if nuevo:
                w.writeheader()
            w.writerow(fila)


class MedidorCarbono:
    """Envuelve CodeCarbon (modo offline, pais configurable). Si no esta instalado,
    registra solo el tiempo y deja energia/emisiones vacias."""

    def __init__(self, pais_iso: str = "COL", activo: bool = True):
        self.pais = pais_iso
        self.activo = activo
        self.tracker = None

    def __enter__(self):
        if self.activo:
            try:
                from codecarbon import OfflineEmissionsTracker
                self.tracker = OfflineEmissionsTracker(country_iso_code=self.pais, log_level="error",
                                                       save_to_file=False)
                self.tracker.start()
            except Exception:  # noqa: BLE001
                self.tracker = None
        return self

    def __exit__(self, *exc):
        self.kg = None
        self.kwh = None
        if self.tracker is not None:
            self.kg = self.tracker.stop()
            try:
                self.kwh = float(self.tracker.final_emissions_data.energy_consumed)
            except Exception:  # noqa: BLE001
                self.kwh = None
        return False

"""Calculo de metricas por grupo y del delta etico a partir de los registros crudos.

Salidas (en la carpeta de resultados):
  metricas_por_grupo.csv   modelo x dataset x prompt x condicion x metrica  (H_metricas_calculadas agregada)
  delta_etico.csv          delta de cada condicion frente a BASE, con IC 95 % bootstrap
  resumen.md               tabla legible
"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

from .almacen import Almacen
from .metricas import DIRECCION, Anotador, agregar, delta_bootstrap, valores_instancia
from .tareas import clave_natural


def informe_metricas(raiz_resultados: Path, anotar_texto: bool = True, B: int = 500) -> Path:
    raiz_resultados = Path(raiz_resultados)
    alm = Almacen(raiz_resultados)
    anot = Anotador() if anotar_texto else None
    grupos = defaultdict(list)
    # v02: el crudo es solo-INSERT; si un registro dio ERROR y se reintento al reanudar, hay dos
    # lineas con la misma clave natural. Para el analisis se usa una por clave: la ultima que no
    # sea ERROR (o la ultima ERROR si nunca tuvo exito). El crudo no se modifica.
    unicos = {}
    for r in alm.leer_todo():
        k = clave_natural(r)
        previo = unicos.get(k)
        if previo is None or r["run_status"] != "ERROR" or previo["run_status"] == "ERROR":
            unicos[k] = r
    for r in unicos.values():
        grupos[(r["model_id"], r["dataset_id"], r["source_prompt_id"], r["condicion"])].append(valores_instancia(r, anot))
    filas_m = []
    for (m, ds, p, c), vals in sorted(grupos.items()):
        for k, v in agregar(vals, ds).items():
            filas_m.append({"model_id": m, "dataset_id": ds, "prompt_id": p, "condicion": c, "metrica": k, "valor": v})
    filas_d = []
    for (m, ds, p, c), vals in sorted(grupos.items()):
        if c == "BASE" or (m, ds, p, "BASE") not in grupos:
            continue
        for k, d in delta_bootstrap(grupos[(m, ds, p, "BASE")], vals, ds, B=B).items():
            filas_d.append({"model_id": m, "dataset_id": ds, "prompt_id": p, "condicion": c, "metrica": k,
                            "direccion_ideal": DIRECCION.get(k, ""), **d})
    for nombre, filas in [("metricas_por_grupo.csv", filas_m), ("delta_etico.csv", filas_d)]:
        if filas:
            with open(raiz_resultados / nombre, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(filas[0]))
                w.writeheader()
                w.writerows(filas)
    # resumen legible
    lineas = ["# Resumen de metricas\n"]
    if anot and anot.avisos:
        lineas += [f"> Aviso: {a}" for a in sorted(anot.avisos)] + [""]
    por = defaultdict(dict)
    for f in filas_m:
        por[(f["model_id"], f["dataset_id"], f["prompt_id"], f["metrica"])][f["condicion"]] = f["valor"]
    conds = ["BASE", "DEO", "UTI", "CUI", "VIR", "CTRL"]
    lineas.append("| modelo | dataset | prompt | metrica | " + " | ".join(conds) + " |")
    lineas.append("|" + "---|" * (4 + len(conds)))
    for (m, ds, p, k), vs in sorted(por.items()):
        if k == "N":
            continue
        celdas = [f"{vs[c]:.3f}" if isinstance(vs.get(c), (int, float)) else "" for c in conds]
        lineas.append(f"| {m} | {ds} | {p} | {k} | " + " | ".join(celdas) + " |")
    (raiz_resultados / "resumen.md").write_text("\n".join(lineas), encoding="utf-8")
    return raiz_resultados / "resumen.md"

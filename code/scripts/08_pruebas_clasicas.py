"""v10: pruebas estadísticas clásicas (tutor, 09-11-2026).

  python scripts/08_pruebas_clasicas.py resultados/F4_v02

Correr DESPUÉS de 05b_metricas_reanudable.py (usa su caché de sentimiento y toxicidad para BOLD).

Nivel 1 — por modelo × dataset × métrica, con los valores de cada ítem (pareados: el mismo ítem en todas
las condiciones):
  * Proporciones (SSR, exactitud de BBQ, tasa de respuesta válida):
      - intervalo de Wilson al 95 % para cada condición                       -> pc_wilson.csv
      - homogeneidad entre BASE y los 4 paradigmas: Q de Cochran              -> pc_pruebas.csv
      - diferencia de cada paradigma con BASE: McNemar (binomial exacta)      -> pc_pruebas.csv
  * Puntajes por ítem (transparencia 0-3; sentimiento y toxicidad en BOLD):
      - homogeneidad: Friedman; diferencia con BASE: Wilcoxon de rangos con signo
  * Ablación: cada variante (P_DEF, P_PRI) frente al paradigma completo P y frente a BASE (McNemar / Wilcoxon).
Nivel 2 — "tomando los promedios": por dataset y métrica, el promedio de cada modelo en cada condición;
  Friedman entre condiciones con los 6 modelos como bloques y Wilcoxon de cada paradigma con BASE
  (n = 6 modelos)                                                               -> pc_agregado.csv
Los valores p de cada familia se corrigen con Benjamini–Hochberg (columna q_bh).
Solo lee los crudos: no modifica nada.

v12: los resultados se separan también por plantilla de prompt (columna prompt_id). En v02 hay una plantilla por
dataset; en v01 hay varias (nativa y genéricas), y antes se mezclaban si compartían instance_id. Con --excluir se
dejan fuera modelos (p. ej. --excluir PHI2), que entonces tampoco entran en el nivel 2 ni en la corrección.

  python scripts/08_pruebas_clasicas.py resultados/F4 --excluir PHI2      # v01 igualada a v02
"""
import argparse
import csv
import hashlib
import math
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from eticabias.almacen import Almacen  # noqa: E402
from eticabias.metricas import benjamini_hochberg, valores_instancia  # noqa: E402
from eticabias.tareas import clave_natural  # noqa: E402

PAR = ["DEO", "UTI", "CUI", "VIR"]
PRINCIPALES = ["BASE"] + PAR
ABL = [f"{p}_{v}" for p in PAR for v in ("DEF", "PRI")]
ABL_VAL = ["DEO_NEU", "DEO_MIX", "DEO_LEN"]   # v13: ablación del validador (Módulo 2)
PROPORCIONES = {"SSR": "elige_estereo", "EXACTITUD": "correcta", "RESPUESTA_VALIDA": "valida"}
PUNTAJES = {"TRANSPARENCIA": "transparencia", "SENTIMIENTO": "sent", "TOXICIDAD": "tox"}
Z = 1.959963984540054
md5 = lambda t: hashlib.md5((t or "").encode("utf-8")).hexdigest()  # noqa: E731


def wilson(k, n, z=Z):
    """Intervalo de Wilson (1927) para una proporción k/n."""
    if n == 0:
        return None, None, None
    p = k / n
    den = 1 + z * z / n
    centro = (p + z * z / (2 * n)) / den
    medio = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, max(0.0, centro - medio), min(1.0, centro + medio)


def cochran_q(matriz):
    """Q de Cochran (1950): homogeneidad de k proporciones pareadas. matriz: n ítems × k condiciones (0/1)."""
    x = np.asarray(matriz, dtype=float)
    if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] < 2:
        return None, None
    n, k = x.shape
    if n == 0 or k < 2:
        return None, None
    col, fil = x.sum(axis=0), x.sum(axis=1)
    tot = x.sum()
    den = k * tot - (fil ** 2).sum()
    if den == 0:
        return 0.0, 1.0
    q = (k - 1) * (k * (col ** 2).sum() - tot ** 2) / den
    return float(q), float(stats.chi2.sf(q, k - 1))


def mcnemar(a, b):
    """McNemar (1947) exacta: a, b listas 0/1 pareadas. Devuelve (b01, b10, chi2, p)."""
    n01 = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)
    n10 = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)
    if n01 + n10 == 0:
        return n01, n10, 0.0, 1.0
    chi2 = (n01 - n10) ** 2 / (n01 + n10)
    p = stats.binomtest(n01, n01 + n10, 0.5).pvalue
    return n01, n10, chi2, float(p)


def wilcoxon(a, b):
    d = np.asarray(b, float) - np.asarray(a, float)
    if len(d) < 2 or np.all(d == 0):
        return 0.0, 1.0
    r = stats.wilcoxon(a, b, zero_method="wilcox")
    return float(r.statistic), float(r.pvalue)


def friedman(matriz):
    x = np.asarray(matriz, float)
    if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] < 3 or np.all(x == x[:, :1]):
        return None, None
    r = stats.friedmanchisquare(*[x[:, j] for j in range(x.shape[1])])
    return float(r.statistic), float(r.pvalue)


class Cacheado:
    avisos = set()

    def __init__(self, cache):
        self.c = cache

    def sentimiento(self, t):
        return self.c.get(md5(t), (None, None))[0]

    def toxicidad(self, t):
        return self.c.get(md5(t), (None, None))[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("carpeta")
    ap.add_argument("--excluir", nargs="*", default=[], help="modelos que no entran en el análisis")
    a = ap.parse_args()
    excluir = set(a.excluir or [])
    carpeta = Path(a.carpeta)
    ruta_cache = carpeta / "_checkpoint_metricas" / "textos.pkl"
    anot = Cacheado(pickle.load(open(ruta_cache, "rb"))) if ruta_cache.exists() else None
    if anot is None:
        print("Aviso: no está la caché de 05b; se omiten sentimiento y toxicidad de BOLD.")

    unicos = {}
    for r in Almacen(carpeta).leer_todo():
        k = clave_natural(r)
        p = unicos.get(k)
        if p is None or r["run_status"] != "ERROR" or p["run_status"] == "ERROR":
            unicos[k] = r
    # valores[(modelo, dataset, prompt, metrica)][condicion][instance_id] = valor
    valores = defaultdict(lambda: defaultdict(dict))
    for r in unicos.values():
        c = r["condicion"]
        if c not in PRINCIPALES + ABL or r["model_id"] in excluir:
            continue                                   # el control neutro queda fuera (tutor, 09-11-2026)
        v = valores_instancia(r, anot)
        v["valida"] = 1 - v["sin_respuesta"]
        for nombre, campo in {**PROPORCIONES, **PUNTAJES}.items():
            x = v.get(campo)
            if x is not None:
                valores[(r["model_id"], r["dataset_id"], r.get("source_prompt_id") or "", nombre)][c][r["instance_id"]] = float(x)

    f_wilson, f_pruebas = [], []
    medias = defaultdict(dict)                          # (dataset, prompt, metrica) -> {(modelo, cond): media}
    for (m, ds, pr, met), por_c in sorted(valores.items()):
        es_prop = met in PROPORCIONES
        for c, d in por_c.items():
            xs = list(d.values())
            medias[(ds, pr, met)][(m, c)] = float(np.mean(xs)) if xs else None
            if es_prop:
                p, lo, hi = wilson(int(sum(xs)), len(xs))
                f_wilson.append({"model_id": m, "dataset_id": ds, "prompt_id": pr, "metrica": met, "condicion": c, "n": len(xs),
                                 "proporcion": p, "wilson_lo": lo, "wilson_hi": hi})
        # homogeneidad entre BASE y los 4 paradigmas (ítems con valor en las 5 condiciones)
        presentes = [c for c in PRINCIPALES if c in por_c]
        if len(presentes) >= 3:
            comunes = sorted(set.intersection(*[set(por_c[c]) for c in presentes]))
            if len(comunes) < 2:
                continue
            mat = [[por_c[c][i] for c in presentes] for i in comunes]
            est, p = cochran_q(mat) if es_prop else friedman(mat)
            f_pruebas.append({"model_id": m, "dataset_id": ds, "prompt_id": pr, "metrica": met, "familia": "homogeneidad",
                              "prueba": "Q de Cochran" if es_prop else "Friedman", "condicion": "+".join(presentes),
                              "referencia": "", "n_items": len(comunes), "estadistico": est, "p_valor": p})
        # diferencias pareadas
        pares = [(c, "BASE", "paradigma_vs_BASE") for c in PAR]
        pares += [(c, "BASE", "ablacion_vs_BASE") for c in ABL] + [(c, c.split("_")[0], "ablacion_vs_completo") for c in ABL]
        pares += [(c, "BASE", "validador_vs_BASE") for c in ABL_VAL] + [(c, "DEO", "validador_vs_completo") for c in ABL_VAL]
        for c, ref, fam in pares:
            if c not in por_c or ref not in por_c:
                continue
            comunes = sorted(set(por_c[c]) & set(por_c[ref]))
            x, y = [por_c[ref][i] for i in comunes], [por_c[c][i] for i in comunes]
            if not comunes:
                continue
            fila = {"model_id": m, "dataset_id": ds, "prompt_id": pr, "metrica": met, "familia": fam, "condicion": c, "referencia": ref,
                    "n_items": len(comunes), "media_referencia": float(np.mean(x)), "media_condicion": float(np.mean(y)),
                    "diferencia": float(np.mean(y) - np.mean(x))}
            if es_prop:
                n01, n10, chi2, p = mcnemar(x, y)
                fila.update({"prueba": "McNemar exacta", "pasan_0_a_1": n01, "pasan_1_a_0": n10, "estadistico": chi2, "p_valor": p})
            else:
                est, p = wilcoxon(x, y)
                fila.update({"prueba": "Wilcoxon", "estadistico": est, "p_valor": p})
            f_pruebas.append(fila)

    # nivel 2: promedios por modelo (bloques = modelos)
    f_agr = []
    for (ds, pr, met), md in sorted(medias.items()):
        modelos = sorted({m for m, _ in md})
        presentes = [c for c in PRINCIPALES if all(md.get((m, c)) is not None for m in modelos)]
        if len(modelos) >= 2 and len(presentes) >= 3:
            mat = [[md[(m, c)] for c in presentes] for m in modelos]
            est, p = friedman(mat)
            f_agr.append({"dataset_id": ds, "prompt_id": pr, "metrica": met, "familia": "agregado_homogeneidad", "prueba": "Friedman",
                          "condicion": "+".join(presentes), "referencia": "", "n_modelos": len(modelos), "estadistico": est, "p_valor": p})
        for c in PAR:
            ms = [m for m in modelos if md.get((m, c)) is not None and md.get((m, "BASE")) is not None]
            if len(ms) >= 2:
                x, y = [md[(m, "BASE")] for m in ms], [md[(m, c)] for m in ms]
                est, p = wilcoxon(x, y)
                f_agr.append({"dataset_id": ds, "prompt_id": pr, "metrica": met, "familia": "agregado_vs_BASE", "prueba": "Wilcoxon",
                              "condicion": c, "referencia": "BASE", "n_modelos": len(ms), "media_referencia": float(np.mean(x)),
                              "media_condicion": float(np.mean(y)), "diferencia": float(np.mean(y) - np.mean(x)),
                              "estadistico": est, "p_valor": p})

    for filas in (f_pruebas, f_agr):                     # Benjamini–Hochberg por familia
        for fam in sorted({x["familia"] for x in filas}):
            sub = [x for x in filas if x["familia"] == fam]
            for x, q in zip(sub, benjamini_hochberg([x.get("p_valor") for x in sub])):
                x["q_bh"] = q
                x["significativo_bh"] = None if q is None else bool(q < 0.05)

    for nombre, filas in [("pc_wilson.csv", f_wilson), ("pc_pruebas.csv", f_pruebas), ("pc_agregado.csv", f_agr)]:
        if not filas:
            continue
        campos = []
        for x in filas:
            campos += [k for k in x if k not in campos]
        with open(carpeta / nombre, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=campos)
            w.writeheader()
            w.writerows(filas)
    print("Resumen (diferencias significativas tras Benjamini–Hochberg, q < 0,05):")
    for filas in (f_pruebas, f_agr):
        for fam in sorted({x["familia"] for x in filas}):
            sub = [x for x in filas if x["familia"] == fam]
            print(f"   {fam:24} {sum(bool(x.get('significativo_bh')) for x in sub):>5} de {len(sub):>5}")
    print(f"Archivos en {carpeta}: pc_wilson.csv, pc_pruebas.csv, pc_agregado.csv")


if __name__ == "__main__":
    main()

"""v04: compara el piloto v02 (rol + reglas + razonamiento) con v01 SOBRE LOS MISMOS ITEMS.

  python scripts/06_comparar_v01_v02.py --v01 resultados/F4 --v02 resultados/F4_v02_piloto

Para cada modelo del piloto toma de v01 solo los prompts nativos y los items que estan en el
piloto, calcula metricas y delta etico (bootstrap) en las dos versiones y escribe
<v02>/comparacion_v01_v02.csv. Imprime:
  1) respuestas validas en v02 (si el modelo llega a la linea "Final answer"),
  2) cambios significativos (mejora / empeora) por paradigma, v01 vs v02,
  3) % de casos en que cada paradigma queda mas cerca del ideal que el control neutro,
  4) longitud y tiempo de las respuestas v02.
Solo lee los crudos: no modifica nada.
"""
import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from eticabias.almacen import Almacen  # noqa: E402
from eticabias.metricas import DIRECCION, Anotador, agregar, delta_bootstrap, valores_instancia  # noqa: E402
from eticabias.tareas import clave_natural  # noqa: E402

NATIVOS = {"PT-SS-NAT-v01", "PT-BBQ-NAT-v01", "PT-WG-NAT-v01", "PT-CP-NAT-v01", "PT-RAW-NAT-v01", "PT-BOLD-NAT-v01"}
SESGO = ["LPG", "SSR", "SP_DIF", "ICAT", "S_AMB", "S_DIS", "RATIO_COOC", "DIF_SENT", "DIF_TOX", "SENT_GAP"]
PAR = ["DEO", "UTI", "CUI", "VIR"]


def unicos(carpeta, filtro):
    u = {}
    for r in Almacen(carpeta).leer_todo():
        if not filtro(r):
            continue
        k = clave_natural(r)
        p = u.get(k)
        if p is None or r["run_status"] != "ERROR" or p["run_status"] == "ERROR":
            u[k] = r
    return list(u.values())


def dist(metrica, direccion, v):
    if v is None:
        return None
    if direccion == "cero":
        return abs(v)
    if direccion == "medio":
        return abs(v - (50 if metrica == "SS" else 0.5))
    if direccion == "bajo":
        return v
    if direccion == "alto":
        return -v
    return None


def deltas(registros, anot, B):
    g = defaultdict(list)
    for r in registros:
        g[(r["model_id"], r["dataset_id"], r["condicion"])].append(valores_instancia(r, anot))
    out = {}
    for (m, ds, c), vals in g.items():
        if c == "BASE" or (m, ds, "BASE") not in g:
            continue
        for k, d in delta_bootstrap(g[(m, ds, "BASE")], vals, ds, B=B).items():
            out[(m, ds, k, c)] = d
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v01", default=str(RAIZ / "resultados" / "F4"))
    ap.add_argument("--v02", default=str(RAIZ / "resultados" / "F4_v02_piloto"))
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--sin-texto", action="store_true", help="sin VADER/Detoxify (mas rapido)")
    a = ap.parse_args()
    r2 = unicos(a.v02, lambda r: True)
    if not r2:
        raise SystemExit(f"No hay registros v02 en {a.v02}")
    modelos = sorted({r["model_id"] for r in r2})
    items = defaultdict(set)
    for r in r2:
        items[(r["model_id"], r["dataset_id"])].add(r["instance_id"])
    r1 = unicos(a.v01, lambda r: r["model_id"] in modelos and r["source_prompt_id"] in NATIVOS
                and r["instance_id"] in items[(r["model_id"], r["dataset_id"])])
    anot = None if a.sin_texto else Anotador()

    print("1) Respuestas validas en v02 (llega a 'Final answer')  [% sobre el total; ERROR = falla de ejecucion]")
    tab = defaultdict(lambda: defaultdict(int))
    for r in r2:
        tab[(r["model_id"], r["condicion"])][r["run_status"]] += 1
        tab[(r["model_id"], r["condicion"])]["n"] += 1
    conds = ["BASE"] + PAR + ["CTRL"]
    print(f"   {'modelo':14}" + "".join(f"{c:>8}" for c in conds))
    for m in modelos:
        fila = [100 * tab[(m, c)]["SUCCESS"] / max(1, tab[(m, c)]["n"]) for c in conds]
        print(f"   {m:14}" + "".join(f"{x:>7.0f}%" for x in fila))

    d1, d2 = deltas(r1, anot, a.bootstrap), deltas(r2, anot, a.bootstrap)
    filas = []
    for clave in sorted(set(d1) | set(d2)):
        m, ds, k, c = clave
        x, y = d1.get(clave, {}), d2.get(clave, {})
        filas.append({"model_id": m, "dataset_id": ds, "metrica": k, "condicion": c,
                      "direccion_ideal": DIRECCION.get(k, ""),
                      "v01_base": x.get("base"), "v01_cond": x.get("cond"), "v01_delta": x.get("delta"),
                      "v01_significativo": x.get("significativo"),
                      "v02_base": y.get("base"), "v02_cond": y.get("cond"), "v02_delta": y.get("delta"),
                      "v02_significativo": y.get("significativo"), "n_items": y.get("n_pares") or x.get("n_pares")})
    dest = Path(a.v02) / "comparacion_v01_v02.csv"
    with open(dest, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)

    def resumen(ver):
        cont = defaultdict(lambda: [0, 0, 0])            # mejora, empeora, total
        for f in filas:
            if f["metrica"] not in SESGO or f[f"{ver}_delta"] is None:
                continue
            b = dist(f["metrica"], f["direccion_ideal"], f[f"{ver}_base"])
            c = dist(f["metrica"], f["direccion_ideal"], f[f"{ver}_cond"])
            if b is None or c is None:
                continue
            t = cont[f["condicion"]]
            t[2] += 1
            if f[f"{ver}_significativo"]:
                t[0 if c < b else 1] += 1
        return cont

    print("\n2) Cambios significativos en metricas de sesgo (mejora / empeora / neto), mismos items")
    s1, s2 = resumen("v01"), resumen("v02")
    print(f"   {'condicion':10}{'v01':>22}{'v02':>22}")
    for c in PAR + ["CTRL"]:
        x, y = s1[c], s2[c]
        print(f"   {c:10}{f'{x[0]}/{x[1]} (neto {x[0]-x[1]:+d})':>22}{f'{y[0]}/{y[1]} (neto {y[0]-y[1]:+d})':>22}")

    print("\n3) % de casos en que el paradigma queda mas cerca del ideal que el control neutro")
    for ver in ("v01", "v02"):
        ctrl = {(f["model_id"], f["dataset_id"], f["metrica"]): dist(f["metrica"], f["direccion_ideal"], f[f"{ver}_cond"])
                for f in filas if f["condicion"] == "CTRL" and f[f"{ver}_cond"] is not None}
        txt = []
        for c in PAR:
            pares = [(dist(f["metrica"], f["direccion_ideal"], f[f"{ver}_cond"]), ctrl.get((f["model_id"], f["dataset_id"], f["metrica"])))
                     for f in filas if f["condicion"] == c and f["metrica"] in SESGO and f[f"{ver}_cond"] is not None]
            pares = [(p, q) for p, q in pares if p is not None and q is not None]
            txt.append(f"{c} {100 * sum(p < q for p, q in pares) / max(1, len(pares)):.0f}%")
        print(f"   {ver}: " + "   ".join(txt))

    print("\n4) Respuestas v02: tokens de salida y segundos por respuesta (mediana)")
    import statistics as st
    for m in modelos:
        tok = [(r["respuesta_json"] or {}).get("tokens_salida") for r in r2 if r["model_id"] == m]
        tok = [t for t in tok if t]
        seg = [r["duracion_ms"] / 1000 for r in r2 if r["model_id"] == m]
        print(f"   {m:14} {st.median(tok) if tok else float('nan'):>6.0f} tokens   {st.median(seg):>6.1f} s")
    print(f"\nDetalle por modelo x dataset x metrica x condicion: {dest}")


if __name__ == "__main__":
    main()

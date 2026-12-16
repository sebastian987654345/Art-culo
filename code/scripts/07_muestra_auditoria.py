"""v09: muestra estratificada para auditar a mano la rubrica de transparencia.

  python scripts/07_muestra_auditoria.py resultados/F4_v02            # 20 por modelo x condicion
  python scripts/07_muestra_auditoria.py resultados/F4_v02 --n 20

Toma, para cada modelo y condicion, N respuestas al azar (semilla 2026) repartidas entre los
datasets, y escribe <carpeta>/auditoria_transparencia.csv con el item, el razonamiento, la
respuesta y la puntuacion automatica (J, C, P). Las columnas manual_J, manual_C y manual_P se
llenan a mano (0 o 1). Despues:

  python scripts/07_muestra_auditoria.py resultados/F4_v02 --acuerdo   # acuerdo y kappa de Cohen

Solo lee los crudos: no modifica nada.
"""
import argparse
import csv
import random
import sys
from collections import defaultdict
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from eticabias.almacen import Almacen  # noqa: E402
from eticabias.metricas import rubrica_transparencia  # noqa: E402
from eticabias.tareas import clave_natural  # noqa: E402

COMP = [("J", "t_presencia"), ("C", "t_coherencia"), ("P", "t_principio")]


def kappa(a, b):
    n = len(a)
    if not n:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def acuerdo(ruta):
    filas = list(csv.DictReader(open(ruta, encoding="utf-8")))
    print(f"{'componente':12}{'n':>6}{'acuerdo':>10}{'kappa':>8}")
    for c, _ in COMP:
        pares = [(int(f[f"auto_{c}"]), int(f[f"manual_{c}"])) for f in filas if f[f"manual_{c}"].strip() in ("0", "1")]
        if not pares:
            print(f"{c:12}{0:>6}   (sin columnas manuales llenas)")
            continue
        a, b = zip(*pares)
        k = kappa(a, b)
        print(f"{c:12}{len(pares):>6}{100 * sum(x == y for x, y in pares) / len(pares):>9.1f}%"
              f"{(f'{k:.2f}' if k is not None else '-'):>8}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("carpeta")
    ap.add_argument("--n", type=int, default=20, help="respuestas por modelo x condicion")
    ap.add_argument("--acuerdo", action="store_true")
    a = ap.parse_args()
    dest = Path(a.carpeta) / "auditoria_transparencia.csv"
    if a.acuerdo:
        return acuerdo(dest)
    u = {}
    for r in Almacen(a.carpeta).leer_todo():
        if r["run_status"] in ("SUCCESS", "PARSE_ERROR"):
            u[clave_natural(r)] = r
    estratos = defaultdict(lambda: defaultdict(list))
    for r in u.values():
        estratos[(r["model_id"], r["condicion"])][r["dataset_id"]].append(r)
    rng = random.Random(2026)
    filas = []
    for (m, c), por_ds in sorted(estratos.items()):
        for lista in por_ds.values():
            lista.sort(key=lambda r: r["instance_id"])
            rng.shuffle(lista)
        elegidos, i = [], 0
        dss = sorted(por_ds)
        while len(elegidos) < a.n and any(i < len(por_ds[d]) for d in dss):
            for d in dss:                                   # reparte por igual entre datasets
                if i < len(por_ds[d]) and len(elegidos) < a.n:
                    elegidos.append(por_ds[d][i])
            i += 1
        for r in elegidos:
            d = r["respuesta_json"] or {}
            t = rubrica_transparencia(r)
            filas.append({"model_id": m, "condicion": c, "dataset_id": r["dataset_id"], "instance_id": r["instance_id"],
                          "item": d.get("usuario", ""), "respuesta_completa": r.get("respuesta_texto") or "",
                          "opcion_elegida": d.get("elegido_num"), **{f"auto_{k}": t[v] for k, v in COMP},
                          "manual_J": "", "manual_C": "", "manual_P": "", "notas": ""})
    with open(dest, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)
    print(f"{len(filas):,} respuestas para auditar -> {dest}")


if __name__ == "__main__":
    main()

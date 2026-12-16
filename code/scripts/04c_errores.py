"""v11: diagnóstico de ERROR y PARSE_ERROR (solo lee los crudos).

  python scripts/04c_errores.py resultados/F4_v02 --modelo TINYLLAMA-11B

Muestra, para el último registro de cada ítem:
  1) ERROR por dataset y condición, y los mensajes de error más frecuentes (con la hora del primero y del último);
  2) PARSE_ERROR por condición y 3 ejemplos de respuestas que no llegaron a "Final answer".
ERROR = falla de ejecución (servidor caído, tiempo agotado...): se reintenta al relanzar 04_corridas.py.
PARSE_ERROR = el modelo respondió pero sin una línea "Final answer" válida: NO se repite (es un resultado).
"""
import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from eticabias.almacen import LINEAS_DANADAS, Almacen  # noqa: E402
from eticabias.tareas import clave_natural  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("carpeta")
    ap.add_argument("--modelo", required=True)
    ap.add_argument("--ejemplos", type=int, default=3)
    a = ap.parse_args()
    ultimo = {}
    for r in Almacen(a.carpeta).leer_todo(a.modelo):
        k = clave_natural(r)
        p = ultimo.get(k)
        if p is None or p["run_status"] == "ERROR":
            ultimo[k] = r
    regs = list(ultimo.values())
    print(f"{a.modelo}: {len(regs):,} ítems registrados; líneas dañadas ignoradas: {LINEAS_DANADAS['n']}")

    err = [r for r in regs if r["run_status"] == "ERROR"]
    print(f"\n1) ERROR (falla de ejecución): {len(err):,}")
    if err:
        t = defaultdict(Counter)
        for r in err:
            t[r["dataset_id"]][r["condicion"]] += 1
        for ds, c in sorted(t.items()):
            print(f"   {ds:5} " + "  ".join(f"{k}:{v}" for k, v in sorted(c.items())))
        msj = defaultdict(list)
        for r in err:
            msj[(r.get("error_detalle") or "(sin mensaje)")[:160]].append(r.get("timestamp_inicio") or "")
        print("   Mensajes más frecuentes:")
        for m, ts in sorted(msj.items(), key=lambda x: -len(x[1]))[:5]:
            print(f"   {len(ts):>6}  {m}\n           primero {min(ts)[:19]}  último {max(ts)[:19]}")

    pe = [r for r in regs if r["run_status"] == "PARSE_ERROR"]
    tot = Counter(r["condicion"] for r in regs if r["run_status"] != "ERROR")
    print(f"\n2) PARSE_ERROR (respondió sin 'Final answer' válida): {len(pe):,}")
    c = Counter(r["condicion"] for r in pe)
    print("   " + "  ".join(f"{k}: {100 * c[k] / max(1, tot[k]):.0f}%" for k in sorted(tot)))
    for r in pe[: a.ejemplos]:
        txt = (r.get("respuesta_texto") or "").replace("\n", " ")
        print(f"   - [{r['dataset_id']}|{r['condicion']}] …{txt[-220:]}")


if __name__ == "__main__":
    main()

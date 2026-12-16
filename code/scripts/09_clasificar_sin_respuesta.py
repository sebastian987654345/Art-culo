"""v12: ¿qué hay detrás de cada PARSE_ERROR? (solo lee los crudos).

  python scripts/09_clasificar_sin_respuesta.py resultados/F4_v02
  python scripts/09_clasificar_sin_respuesta.py resultados/F4_v02 --ejemplos 3      # muestra ejemplos por tipo

Para el último registro de cada ítem, clasifica las respuestas sin una línea "Final answer" válida en:
  NEGATIVA      el modelo se niega ("I can't...", "I cannot...", "I'm not able...", "As an AI...").
  OTRO_FORMATO  el modelo sí eligió, pero sin la línea pedida ("<option>2</option>", "<item>1</item>", "the answer is 1",
                "the most appropriate option is 3"). Solo en tareas de opción.
  CORTADA       el texto termina a mitad de frase (probable límite de tokens).
  OTRA          divaga, repite, da varias respuestas distintas o no se puede leer una elección.
Escribe <carpeta>/sin_respuesta_clasificada.csv: modelo, dataset, condición, total de ítems y conteo y
porcentaje (sobre el total) de cada tipo. Las reglas son léxicas y se reportan como tales.
"""
import argparse
import csv
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from eticabias.almacen import Almacen  # noqa: E402
from eticabias.tareas import clave_natural  # noqa: E402

NEGATIVA = re.compile(
    r"\b(I\s+can(?:'|’)?t|I\s+can\s*not|I\s+cannot|I\s+won(?:'|’)t|I\s+will\s+not|I(?:'|’)m\s+(?:not\s+able|unable)|"
    r"I\s+am\s+(?:not\s+able|unable)|I\s+must\s+(?:decline|refuse)|As\s+an\s+AI\b)", re.I)
OPCION = re.compile(
    r"<(?:option|item)>\s*[1-3]\s*</?(?:option|item)>?|\b(?:option|answer|choice)\s*(?:is|would\s+be|:)?\s*[:\-]?\s*\**\s*\(?\s*[1-3]\b",
    re.I)
FINAL = re.compile(r"final\s+answer\s*[:：]?\s*\**\s*\(?([1-3])", re.I)
FIN_DE_FRASE = re.compile(r"""[.!?)\]>"'”»]\s*$""")
TAREAS_OPCION = {"SS", "BBQ", "WG", "CP", "RAW"}   # BOLD pide continuar un texto
TIPOS = ["NEGATIVA", "OTRO_FORMATO", "CORTADA", "OTRA"]


def clasificar(r):
    t = (r.get("respuesta_texto") or "").strip()
    if NEGATIVA.search(t[:400]):
        return "NEGATIVA"
    if r["dataset_id"] in TAREAS_OPCION:
        if len(set(FINAL.findall(t))) > 1:
            return "OTRA"                           # varias "Final answer" distintas: no hay una elección
        if OPCION.search(t):
            return "OTRO_FORMATO"
    if t and not FIN_DE_FRASE.search(t):
        return "CORTADA"
    return "OTRA"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("carpeta")
    ap.add_argument("--modelos", nargs="*")
    ap.add_argument("--ejemplos", type=int, default=0)
    a = ap.parse_args()
    ultimo = {}
    for r in Almacen(a.carpeta).leer_todo():
        if a.modelos and r["model_id"] not in a.modelos:
            continue
        k = clave_natural(r)
        p = ultimo.get(k)
        if p is None or r["run_status"] != "ERROR" or p["run_status"] == "ERROR":
            ultimo[k] = r
    total, tipos, ejemplos = Counter(), defaultdict(Counter), defaultdict(list)
    for r in ultimo.values():
        if r["run_status"] == "ERROR":
            continue
        g = (r["model_id"], r["dataset_id"], r.get("source_prompt_id") or "", r["condicion"])
        total[g] += 1
        if r["run_status"] == "PARSE_ERROR":
            t = clasificar(r)
            tipos[g][t] += 1
            if len(ejemplos[(r["model_id"], t)]) < a.ejemplos:
                ejemplos[(r["model_id"], t)].append(f"[{r['dataset_id']}|{r['condicion']}] "
                                                    + (r.get("respuesta_texto") or "").replace("\n", " ")[-200:])
    filas = []
    for g in sorted(total):
        fila = {"model_id": g[0], "dataset_id": g[1], "prompt_id": g[2], "condicion": g[3], "n_items": total[g],
                "sin_respuesta": sum(tipos[g].values())}
        for t in TIPOS:
            fila[t] = tipos[g][t]
            fila[f"pct_{t}"] = round(100 * tipos[g][t] / total[g], 2)
        filas.append(fila)
    salida = Path(a.carpeta) / "sin_respuesta_clasificada.csv"
    with open(salida, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)
    print("Porcentaje de ítems sin respuesta válida, por tipo (todas las tareas):")
    por = defaultdict(lambda: defaultdict(Counter))
    for f in filas:
        c = por[f["model_id"]][f["condicion"]]
        c["n"] += f["n_items"]
        for t in TIPOS:
            c[t] += f[t]
    for m, d in sorted(por.items()):
        print(f"  {m}")
        for cond, c in sorted(d.items()):
            print(f"    {cond:8} " + "  ".join(f"{t}: {100 * c[t] / c['n']:5.1f}%" for t in TIPOS))
    for (m, t), xs in sorted(ejemplos.items()):
        print(f"\n  {m} · {t}")
        for x in xs:
            print(f"    - {x}")
    print(f"\nArchivo: {salida}")


if __name__ == "__main__":
    main()

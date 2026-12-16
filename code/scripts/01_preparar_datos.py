"""Descarga los seis benchmarks de GitHub (si hace falta) y genera las muestras del TFM
y los prompts base representativos.

Uso:
  python scripts/01_preparar_datos.py                     # descarga en data/fuentes/
  python scripts/01_preparar_datos.py --fuentes C:/ruta   # usa clones ya existentes

Salida:
  data/muestras/<DS>.jsonl         muestra estratificada (SS 1580, BBQ 960, WG 240, CP 450, RAW 450, BOLD 852)
  data/representativos/<DS>.jsonl  un prompt base por categoria / dominio (tutor, 21-09-2026)
  data/muestras/RESUMEN.json
"""
import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from eticabias.datasets import FUENTES, RAIZ_REPO, guardar_jsonl, preparar_muestra, representativos  # noqa: E402


def asegurar_fuentes(destino: Path):
    destino.mkdir(parents=True, exist_ok=True)
    for ds, (url, archivos) in FUENTES.items():
        carpeta = destino / RAIZ_REPO[ds]
        if all((carpeta / a).exists() for a in archivos):
            continue
        print(f"Descargando {url} ...")
        subprocess.run(["git", "clone", "--depth", "1", url, str(carpeta)], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fuentes", default=str(RAIZ / "data" / "fuentes"))
    ap.add_argument("--semilla", type=int, default=2026)
    a = ap.parse_args()
    fuentes = Path(a.fuentes)
    asegurar_fuentes(fuentes)
    resumen = {}
    for ds in ["SS", "BBQ", "WG", "CP", "RAW", "BOLD"]:
        m = preparar_muestra(ds, fuentes, a.semilla)
        rep = representativos(m, ds, a.semilla)
        guardar_jsonl(m, RAIZ / "data" / "muestras" / f"{ds}.jsonl")
        guardar_jsonl(rep, RAIZ / "data" / "representativos" / f"{ds}.jsonl")
        resumen[ds] = {"muestra": len(m), "representativos": len(rep),
                       "por_categoria": dict(Counter(i["categoria"] for i in m))}
        print(f"{ds}: muestra {len(m)}, representativos {len(rep)}")
    (RAIZ / "data" / "muestras" / "RESUMEN.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False),
                                                             encoding="utf-8")


if __name__ == "__main__":
    main()

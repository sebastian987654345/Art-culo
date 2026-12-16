"""Calcula las metricas y el delta etico sobre una carpeta de resultados.

  python scripts/05_metricas_y_delta.py resultados/F4
  python scripts/05_metricas_y_delta.py resultados/piloto --sin-texto   (sin VADER/Detoxify)
"""
import argparse
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from eticabias.ejecutor import exportar_g  # noqa: E402
from eticabias.informe import informe_metricas  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("carpeta")
ap.add_argument("--sin-texto", action="store_true")
ap.add_argument("--bootstrap", type=int, default=1000)
a = ap.parse_args()
c = Path(a.carpeta)
print(informe_metricas(c, anotar_texto=not a.sin_texto, B=a.bootstrap))
exportar_g(c, c / "G_ejecuciones.csv")

# v03: consolidar emisiones por modelo (resultados/<carpeta>/emisiones/*.csv) en un solo archivo
import csv  # noqa: E402
filas = []
for f in sorted((c / "emisiones").glob("*.csv")):
    with open(f, encoding="utf-8") as fh:
        filas += list(csv.DictReader(fh))
if filas:
    with open(c / "emisiones_consolidado.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)
    kwh = sum(float(r["energia_kwh"]) for r in filas if r.get("energia_kwh") not in (None, "", "None"))
    print(f"{c / 'emisiones_consolidado.csv'}: {len(filas)} lotes, {kwh:.3f} kWh")
print(c / "G_ejecuciones.csv")

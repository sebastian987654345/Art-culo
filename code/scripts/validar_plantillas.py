"""Control de contaminacion y neutralidad (F2-B) de las plantillas v01 y de la version de
referencia del Anexo A (v00). Imprime el resultado y regenera prompts/validacion_plantillas_v01.csv.

  python scripts/validar_plantillas.py
"""
import sys
from collections import Counter
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from eticabias.plantillas import ANEXO_A_V00  # noqa: E402
from eticabias.validacion import evaluar_bloque, validar_todo  # noqa: E402

v = validar_todo()
print("Plantillas v01:", dict(Counter("OK" if x["ok"] else "FALLA" for x in v)))
for x in v:
    if not x["ok"]:
        print("  FALLA", x["entity_id"], x["criterio"], x["detalle"])
print("\nReferencia v00 (Anexo A del Plan v3, fila Sesgo):")
L = {p: len(t.split()) for p, t in ANEXO_A_V00.items()}
for p, t in ANEXO_A_V00.items():
    malos = [f"{c['criterio']}: {c['detalle']}" for c in evaluar_bloque(p, t, L) if not c["ok"]]
    print(f"  {p}: " + ("pasa" if not malos else " | ".join(malos)))

"""F4: CORRIDAS COMPLETAS (6 modelos x 6 datasets x prompts del escenario x 6 condiciones).

Reanudable: si se interrumpe, se vuelve a lanzar el mismo comando y continua donde iba.
Exige que las 4 x P plantillas usadas esten en estado APPROVED en
prompts/plantillas_eticas_v01.csv (regla de congelamiento, Plan v3 §21).

Uso tipico (por lotes, en el orden de prioridad):
  python scripts/04_corridas.py --plan                       # solo muestra el plan y la estimacion
  python scripts/04_corridas.py --modelos LLAMA32-1B         # un modelo completo
  python scripts/04_corridas.py --modelos LLAMA32-1B --datasets SS BBQ
  python scripts/04_corridas.py                              # todo el escenario del YAML
Opciones: --escenario minimo|nucleo|completo  --sin-control  --mock  --permitir-draft
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from eticabias.config import cargar_config  # noqa: E402
from eticabias.ejecutor import cargar_muestra, construir_plan, ejecutar_plan  # noqa: E402


# Factor de costo relativo al modelo del piloto (Llama 3.2 1B), aproximado por tamano.
# Se reemplaza por mediciones reales a medida que avanza F4 (emisiones.csv trae los segundos).
FACTOR_MODELO = {"QWEN25-05B": 0.6, "LLAMA32-1B": 1.0, "GEMMA3-1B": 1.0, "TINYLLAMA-11B": 1.0, "PHI2": 2.2,
                 "MISTRAL7B": 5.5}


def estimar(cfg, plan, seg_defecto, calibracion=None, cal_por_modelo=None):
    """v02: si existe calibracion_<MODELO>.json (03_piloto.py --modelo X --solo-calibrar), se usa
    directamente para ese modelo, sin FACTOR_MODELO."""
    cal_por_modelo = cal_por_modelo or {}
    n = 0
    por_modelo = Counter()
    horas = Counter()
    tam = {}
    for l in plan:
        if l["dataset_id"] not in tam:
            tam[l["dataset_id"]] = len(cargar_muestra(cfg, l["dataset_id"]))
        k = min(tam[l["dataset_id"]], l["n_max"] or 10 ** 9)
        clave = f"{l['dataset_id']}|{l['prompt_id']}"
        if clave in cal_por_modelo.get(l["model_id"], {}):
            s, factor = cal_por_modelo[l["model_id"]][clave], 1.0
        else:
            s, factor = (calibracion or {}).get(clave, seg_defecto), FACTOR_MODELO.get(l["model_id"], 1.0)
        n += k
        por_modelo[l["model_id"]] += k
        horas[l["model_id"]] += k * s * factor / 3600
    return n, {m: {"registros": v, "horas_estimadas": round(horas[m], 1)} for m, v in por_modelo.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--modelos", nargs="*")
    ap.add_argument("--datasets", nargs="*")
    ap.add_argument("--escenario")
    ap.add_argument("--sin-control", action="store_true")
    ap.add_argument("--plan", action="store_true", help="solo mostrar el plan y la estimacion de tiempo")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--permitir-draft", action="store_true")
    ap.add_argument("--seg-por-registro", type=float, help="por defecto: el medido en el piloto")
    ap.add_argument("--salida", default=str(RAIZ / "resultados" / "F4"))
    a = ap.parse_args()
    cfg = cargar_config(a.config)
    if a.escenario:
        cfg["escenario"] = a.escenario
    conds = [c for c in cfg["condiciones"] if not (a.sin_control and c == "CTRL")]
    plan = construir_plan(cfg, a.modelos, a.datasets, None, conds)
    seg = a.seg_por_registro or 2.0
    cal = None
    pc = RAIZ / "resultados" / "piloto" / "calibracion.json"
    if pc.exists() and not a.seg_por_registro:
        cal = json.loads(pc.read_text())["s_por_registro"]
    cal_m = {}
    for f in (RAIZ / "resultados" / "piloto").glob("calibracion_*.json"):
        d = json.loads(f.read_text())
        cal_m[d["modelo"]] = d["s_por_registro"]
    if a.seg_por_registro:
        cal_m = {}
    n, por_m = estimar(cfg, plan, seg, cal, cal_m)
    total_h = sum(d["horas_estimadas"] for d in por_m.values())
    fuente = "calibracion del piloto" if cal else f"supuesto de {seg:.2f} s/registro (correr 03_piloto.py --calibrar)"
    if cal_m:
        fuente += f"; calibracion propia de {sorted(cal_m)}"
    print(f"Escenario {cfg['escenario']}: {len(plan)} lotes, {n:,} registros (instancia x condicion). "
          f"Tiempo estimado ({fuente}): {total_h:.0f} h de computo")
    for m, d in por_m.items():
        print(f"  {m}: {d['registros']:,} registros, ~{d['horas_estimadas']} h")
    if a.plan:
        return
    tipos = {k: "mock" for k in cfg["backends"]} if a.mock else None
    res = ejecutar_plan(cfg, plan, Path(a.salida), tipos, permitir_draft=a.permitir_draft or a.mock)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

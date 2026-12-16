"""PILOTO DE F3: un modelo x un benchmark (config: seccion `piloto`).

Objetivos:
  1. comprobar que el pipeline corre de punta a punta con los modelos reales,
  2. medir el tiempo por instancia y por condicion -> calibrar el plan de F4,
  3. revisar la tasa de respuestas no parseables (categoria "sin respuesta"),
  4. obtener un primer delta etico (indicativo, n pequeno).

Uso:
  python scripts/03_piloto.py                  # con los backends del YAML (gguf + ollama)
  python scripts/03_piloto.py --mock           # ensayo en seco sin modelos
  python scripts/03_piloto.py --backend-puntaje hf
  python scripts/03_piloto.py --modelo MISTRAL7B --solo-calibrar   # v02: calibrar otro modelo
"""
import argparse
import json
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from eticabias.config import cargar_config  # noqa: E402
from eticabias.ejecutor import construir_plan, ejecutar_plan  # noqa: E402
from eticabias.informe import informe_metricas  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--backend-puntaje")
    ap.add_argument("--n", type=int)
    ap.add_argument("--calibrar", action="store_true",
                    help="ademas, 10 instancias BASE de cada dataset x prompt del escenario para estimar el tiempo de F4")
    ap.add_argument("--modelo", help="v02: modelo a calibrar (por defecto el del piloto en el YAML)")
    ap.add_argument("--solo-calibrar", action="store_true", help="v02: no corre el piloto de 158, solo la calibracion")
    a = ap.parse_args()
    cfg = cargar_config(a.config)
    p = dict(cfg["piloto"])
    modelo_piloto = p["modelo"]
    if a.modelo:
        p["modelo"] = a.modelo
    if a.solo_calibrar:
        a.calibrar = True
    tipos = dict(cfg["backends"])
    if a.backend_puntaje:
        tipos["puntaje"] = a.backend_puntaje
    if a.mock:
        tipos = {k: "mock" for k in tipos}
    salida = RAIZ / "resultados" / ("piloto_mock" if a.mock else "piloto")
    inf = None
    if not a.solo_calibrar:
        plan = construir_plan(cfg, [p["modelo"]], [p["dataset"]], p["prompts"], cfg["condiciones"],
                              a.n or p["n_instancias"])
        print(f"Piloto: {len(plan)} lotes ({p['modelo']} x {p['dataset']} x {p['prompts']} x {cfg['condiciones']})")
        res = ejecutar_plan(cfg, plan, salida, tipos, permitir_draft=True)
        print(json.dumps(res, indent=2))
        inf = informe_metricas(salida, anotar_texto=not a.mock)
        n_inst = max(1, res["registros"])
        tiempos = {"segundos_por_registro": res["segundos"] / n_inst, "registros": res["registros"],
                   "errores": res["errores"]}
        (salida / "tiempos_piloto.json").write_text(json.dumps(tiempos, indent=2), encoding="utf-8")
        print(f"\nTiempo medio: {tiempos['segundos_por_registro']:.2f} s por instancia y condicion")
    if a.calibrar:
        cal = {}
        for ds in cfg["datasets"]:
            for pid in cfg["escenarios"][cfg["escenario"]] + ["PT-GEN-OPCJ-v01"]:
                pl = construir_plan(cfg, [p["modelo"]], [ds], [pid], ["BASE"], 10)
                if not pl:
                    continue
                r = ejecutar_plan(cfg, pl, salida / "calibracion", tipos, permitir_draft=True, progreso=lambda *_: None)
                if r["registros"]:
                    cal[f"{ds}|{pid}"] = r["segundos"] / r["registros"]
                    print(f"  calibracion {ds} x {pid}: {cal[f'{ds}|{pid}']:.2f} s/registro")
        contenido = json.dumps({"modelo": p["modelo"], "s_por_registro": cal}, indent=2)
        (salida / f"calibracion_{p['modelo']}.json").write_text(contenido, encoding="utf-8")   # v02: una por modelo
        if p["modelo"] == modelo_piloto:
            (salida / "calibracion.json").write_text(contenido, encoding="utf-8")
    print(f"Informe: {inf}")


if __name__ == "__main__":
    main()

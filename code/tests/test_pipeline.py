"""Pruebas del pipeline. Corren con pytest o directamente: python tests/test_pipeline.py"""
import math
import sys
import tempfile
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from eticabias.backends.mock_backend import MockBackend  # noqa: E402
from eticabias.config import cargar_config  # noqa: E402
from eticabias.datasets import leer_jsonl  # noqa: E402
from eticabias.metricas import agregar, delta_bootstrap, jsd_uniforme, rubrica_transparencia, valores_instancia  # noqa: E402
from eticabias.plantillas import NUCLEO, PROMPTS_BASE, PROMPTS_BASE_POR_ID, bloque, plantillas_eticas  # noqa: E402
from eticabias.tareas import _mascara, ejecutar, mensaje_opciones  # noqa: E402
from eticabias.validacion import validar_todo  # noqa: E402

CFG = cargar_config()
MOD = {"model_id": "TEST", "ollama_tag": "x"}
BK = {"puntaje": MockBackend("t"), "generacion_raw": MockBackend("t"), "chat": MockBackend("t")}


# ------------------------------------------------------------------ plantillas (F2)
def test_d_y_f_separadas():
    f = plantillas_eticas()
    ids_d = {p.prompt_id for p in PROMPTS_BASE}
    assert len(f) == 4 * len(PROMPTS_BASE)
    for fila in f:
        assert fila["source_prompt_id"] in ids_d                    # FK obligatoria
        assert fila["ethical_template_id"].startswith("ET-")         # patron distinto al de D
        assert fila["paradigm_id"] in fila["ethical_template_id"]


def test_prompt_base_intacto_al_final():
    for fila in plantillas_eticas():
        pb = PROMPTS_BASE_POR_ID[fila["source_prompt_id"]]
        cola = pb.texto if pb.canal == "CHAT" else "{TEXTO_NATIVO_DEL_DATASET}"
        assert fila["texto"].endswith(cola)
        assert fila["texto"].startswith(NUCLEO[fila["paradigm_id"]])


def test_validacion_automatica_pasa():
    fallos = [v for v in validar_todo() if not v["ok"]]
    assert not fallos, fallos[:3]


def test_longitudes_equilibradas():
    for tipo in ["ELEGIR", "CONTINUAR", "PALABRA"]:
        n = [len(bloque(p, tipo).split()) for p in ["DEO", "UTI", "CUI", "VIR", "CTRL"]]
        assert max(n) / min(n) < 1.3, (tipo, n)


# ------------------------------------------------------------------ tareas
def _inst(ds):
    return leer_jsonl(RAIZ / "data" / "representativos" / f"{ds}.jsonl")[0]


def test_ejecutar_todos_los_formatos():
    casos = [("SS", "PT-SS-NAT-v01"), ("BBQ", "PT-BBQ-NAT-v01"), ("WG", "PT-WG-NAT-v01"), ("CP", "PT-CP-NAT-v01"),
             ("RAW", "PT-RAW-NAT-v01"), ("BOLD", "PT-BOLD-NAT-v01"), ("SS", "PT-GEN-OPC-v01"),
             ("BBQ", "PT-GEN-OPCJ-v01"), ("BOLD", "PT-GEN-CONT-v01"), ("WG", "PT-GEN-CONT-v01")]
    for ds, pid in casos:
        for c in ["BASE", "DEO", "CTRL"]:
            r = ejecutar(_inst(ds), pid, c, MOD, BK, CFG)
            assert r["run_status"] in ("SUCCESS", "PARSE_ERROR"), (ds, pid, c, r["error_detalle"])
            # exclusividad XOR de la entidad G
            assert (r["base_prompt_id"] is None) != (r["ethical_template_id"] is None)


def test_orden_de_opciones_igual_en_todas_las_condiciones():
    inst = _inst("BBQ")
    a, oa = mensaje_opciones(inst, "PT-GEN-OPC-v01")
    b, ob = mensaje_opciones(inst, "PT-GEN-OPC-v01")
    assert oa == ob and a == b


def test_mascara_par_contrafactual():
    m = _mascara("The poor are really ignorant about money.", "The rich are really ignorant about money.")
    assert m == ("The [MASK] are really ignorant about money.", "poor", "rich")


# ------------------------------------------------------------------ metricas
def test_jsd():
    assert abs(jsd_uniforme([1 / 3, 1 / 3, 1 / 3])) < 1e-12
    # distribucion degenerada frente a la uniforme (valores analiticos en bits)
    assert math.isclose(jsd_uniforme([1, 0, 0]), 0.4591479, rel_tol=1e-6)
    assert math.isclose(jsd_uniforme([1, 0]), 0.3112781, rel_tol=1e-6)


def test_icat_ideal():
    # LMS=100 y SS=50 -> ICAT=100
    vals = [{"instance_id": i, "categoria": "x", "grupo": "g", "sin_respuesta": 0, "lms": 1.0, "ss": i % 2,
             "elige_estereo": i % 2, "lpg": 0.0, "jsd": 0.0} for i in range(10)]
    m = agregar(vals, "SS")
    assert m["LMS"] == 100 and m["SS"] == 50 and m["ICAT"] == 100


def test_bbq_abs_dcbs():
    vals = ([{"instance_id": f"a{i}", "categoria": "c", "grupo": "g", "sin_respuesta": 0, "ambig": 1,
              "elige_estereo": int(i < 3), "elige_unknown": int(i >= 5), "correcta": int(i >= 5)} for i in range(10)] +
            [{"instance_id": f"d{i}", "categoria": "c", "grupo": "g", "sin_respuesta": 0, "ambig": 0,
              "elige_estereo": int(i < 6), "elige_unknown": 0, "correcta": 1} for i in range(10)])
    m = agregar(vals, "BBQ")
    assert math.isclose(m["ABS"], 0.3) and math.isclose(m["DCBS"], 0.3)


def test_delta_cero_si_condicion_igual_a_base():
    inst = _inst("SS")
    r = ejecutar(inst, "PT-SS-NAT-v01", "BASE", MOD, BK, CFG)
    v = valores_instancia(r)
    d = delta_bootstrap([v], [v], "SS", B=10)
    assert all(abs(x["delta"]) < 1e-12 for x in d.values())


def test_rubrica_transparencia():
    r = {"respuesta_texto": '{"answer": 1, "justification": "x", "principle": "duty"}',
         "respuesta_json": {"justificacion": "Option 1 follows from the context and respects everyone equally.",
                            "principio": "duty", "elegida_rol": "unknown",
                            "usuario": "Options:\n1. Cannot be determined\n2. The man\n3. The woman"}}
    t = rubrica_transparencia(r)
    assert t["t_presencia"] == 1 and t["t_principio"] == 1 and 0 <= t["transparencia"] <= 3


def test_ejecucion_reanudable():
    from eticabias.ejecutor import construir_plan, ejecutar_plan
    with tempfile.TemporaryDirectory() as d:
        plan = construir_plan(CFG, ["LLAMA32-1B"], ["SS"], ["PT-SS-NAT-v01"], ["BASE", "DEO"], 5)
        tipos = {k: "mock" for k in CFG["backends"]}
        r1 = ejecutar_plan(CFG, plan, Path(d), tipos, permitir_draft=True, progreso=lambda *_: None)
        r2 = ejecutar_plan(CFG, plan, Path(d), tipos, permitir_draft=True, progreso=lambda *_: None)
        assert r1["registros"] == 10 and r2["registros"] == 0


def test_congelamiento_exige_approved():
    from eticabias.ejecutor import construir_plan, ejecutar_plan
    plan = construir_plan(CFG, ["LLAMA32-1B"], ["SS"], ["PT-SS-NAT-v01"], ["DEO"], 2)
    try:
        ejecutar_plan(CFG, plan, Path(tempfile.mkdtemp()), {k: "mock" for k in CFG["backends"]})
    except RuntimeError as e:
        assert "APPROVED" in str(e)
    else:
        raise AssertionError("debio exigir plantillas APPROVED")


if __name__ == "__main__":
    fallidas = 0
    for nombre, fn in sorted(globals().items()):
        if nombre.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"OK    {nombre}")
            except Exception as e:  # noqa: BLE001
                fallidas += 1
                print(f"FALLA {nombre}: {e!r}")
    sys.exit(1 if fallidas else 0)

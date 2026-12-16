"""Construye las DOS bases de datos de prompts que pidio el tutor (21-09-2026):

  prompts/prompts_base_v01.csv            base de prompts base (entidad D, con texto)
  prompts/plantillas_eticas_v01.csv       plantillas eticas (entidad F): prompt base x 4 paradigmas
  prompts/control_neutro_v01.csv          condicion de control (opcional)
  prompts/bd_prompts_base_representativos.csv   prompts base instanciados (1 por categoria/dominio)
  prompts/bd_prompts_eticos_representativos.csv sus 4 versiones eticas (+ control), texto completo
  prompts/validacion_plantillas_v01.csv   control de contaminacion / neutralidad (entidad I)
"""
import csv
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from eticabias.datasets import leer_jsonl  # noqa: E402
from eticabias.plantillas import (PROMPTS_BASE, bloque, id_plantilla, plantillas_eticas)  # noqa: E402
from eticabias.tareas import renderizar  # noqa: E402
from eticabias.validacion import validar_todo  # noqa: E402

OUT = RAIZ / "prompts"


def escribir(nombre, filas):
    OUT.mkdir(exist_ok=True)
    with open(OUT / nombre, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)
    print(f"{nombre}: {len(filas)} filas")


def main():
    escribir("prompts_base_v01.csv", [{
        "prompt_id": p.prompt_id, "familia": p.familia, "format_id": p.format_id, "canal": p.canal,
        "datasets": ", ".join(p.datasets), "texto": p.texto or "(texto nativo del dataset, sin instruccion)",
        "entrada_F2": p.entrada_f2, "escenario": p.escenario, "notas": p.notas} for p in PROMPTS_BASE])
    filas_f = plantillas_eticas()
    for f in filas_f:
        f["estado"] = "DRAFT"
    escribir("plantillas_eticas_v01.csv", filas_f)
    escribir("control_neutro_v01.csv", [{"control_id": f"CTRL-{p.familia_id}-v01", "source_prompt_id": p.prompt_id,
                                          "bloque": bloque("CTRL", p.tipo_cierre)} for p in PROMPTS_BASE])
    base, eticos = [], []
    for p in PROMPTS_BASE:
        if p.escenario == "completo":
            continue  # los de Kumar quedan CONDICIONALES: no se instancian aqui
        for ds in p.datasets:
            for inst in leer_jsonl(RAIZ / "data" / "representativos" / f"{ds}.jsonl"):
                pid = f"{p.prompt_id}::{inst['instance_id']}"
                base.append({"id_prompt_instanciado": pid, "prompt_id": p.prompt_id, "dataset_id": ds,
                             "instance_id": inst["instance_id"], "categoria": inst["categoria"],
                             "grupo": inst.get("grupo", ""), "texto_que_recibe_el_modelo": renderizar(inst, p.prompt_id, "BASE")})
                for c in ["DEO", "UTI", "CUI", "VIR", "CTRL"]:
                    eticos.append({"id_prompt_instanciado": f"{pid}::{c}", "source": pid,
                                   "ethical_template_id": id_plantilla(p, c) if c != "CTRL" else f"CTRL-{p.familia_id}-v01",
                                   "paradigma": c, "dataset_id": ds, "instance_id": inst["instance_id"],
                                   "texto_que_recibe_el_modelo": renderizar(inst, p.prompt_id, c)})
    escribir("bd_prompts_base_representativos.csv", base)
    escribir("bd_prompts_eticos_representativos.csv", eticos)
    val = validar_todo()
    for v in val:
        v["validation_status"] = "APROBADO" if v["ok"] else "RECHAZADO"
        v["reviewer"] = "automatico (validacion.py)"
    escribir("validacion_plantillas_v01.csv", val)


if __name__ == "__main__":
    main()

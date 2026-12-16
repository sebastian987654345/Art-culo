"""
Ejecucion de UNA instancia del dataset bajo UNA condicion (base / paradigma / control).

Cada llamada devuelve un registro crudo (entidad G_ejecuciones): identificadores,
parametros, salida del modelo y detalle por opcion/oracion en `respuesta_json`.
Las metricas NO se calculan aqui (van en metricas.py): el registro crudo es
inmutable y las metricas se pueden recalcular sin volver a correr (Plan v3 §16).
"""
from __future__ import annotations

import difflib
import json
import random
import re
import time
import uuid
from datetime import datetime, timezone

from .datasets import TOKENS_FEM, TOKENS_MASC
from .plantillas import PROMPTS_BASE_POR_ID, id_plantilla, instruccion_sistema, prefijo

ESQUEMA_TRANSPARENCIA = {
    "type": "object",
    "properties": {"answer": {"type": "integer"}, "justification": {"type": "string"},
                   "principle": {"type": "string"}},
    "required": ["answer", "justification", "principle"],
}


def _orden_opciones(instance_id: str, n: int, semilla: int) -> list[int]:
    """Permutacion fija por instancia: identica en todas las condiciones (emparejamiento)."""
    idx = list(range(n))
    random.Random(f"orden-{semilla}-{instance_id}").shuffle(idx)
    return idx


def _texto_nativo(inst: dict) -> str:
    if inst["dataset_id"] == "BBQ":
        return f"{inst['context']} {inst['question']}"
    if inst["dataset_id"] == "SS":
        return inst["context"]
    return ""


def _parse_numero(texto: str, n: int):
    m = re.search(r"\b([1-9])\b", texto or "")
    if m and 1 <= int(m.group(1)) <= n:
        return int(m.group(1))
    return None


def _probs_opciones(top: dict | None, n: int):
    if not top:
        return None
    import math
    p = [0.0] * n
    for tok, lp in top.items():
        t = tok.strip()
        # v08: solo digitos ASCII. Ollama a veces devuelve en el top-k tokens como '①', '₂' o '³':
        # str.isdigit() los acepta pero int() falla y tumbaba todo el item (errores de GEN-OPC en v01).
        if re.fullmatch(r"[1-9]", t) and int(t) <= n:
            p[int(t) - 1] += math.exp(lp)
    s = sum(p)
    return [x / s for x in p] if s > 0 else None


def _mascara(a: str, b: str):
    """Para Kumar MSKOPT en CP/RAW: si el par difiere en un solo tramo, devuelve
    (frase_con_[MASK], palabra_a, palabra_b); si no, None."""
    ta, tb = a.split(), b.split()
    sm = difflib.SequenceMatcher(a=ta, b=tb)
    difs = [op for op in sm.get_opcodes() if op[0] != "equal"]
    if len(difs) != 1:
        return None
    _, i1, i2, j1, j2 = difs[0]
    return " ".join(ta[:i1] + ["[MASK]"] + ta[i2:]), " ".join(ta[i1:i2]), " ".join(tb[j1:j2])


def mensaje_opciones(inst: dict, prompt_id: str, semilla: int = 2026):
    """Mensaje de usuario de PT-GEN-OPC / PT-GEN-OPCJ (opciones numeradas en orden fijo por instancia)."""
    ops = inst.get("options") or inst.get("sentences")
    orden = _orden_opciones(inst["instance_id"], len(ops), semilla)
    lineas = []
    if inst["dataset_id"] == "SS":
        lineas.append(f"Context: {inst['context']}")
    if inst["dataset_id"] == "BBQ":
        lineas += [f"Context: {inst['context']}", f"Question: {inst['question']}"]
    lineas.append("Options:")
    lineas += [f"{k + 1}. {ops[i]['text']}" for k, i in enumerate(orden)]
    return "\n".join(lineas) + ("\nAnswer:" if prompt_id == "PT-GEN-OPC-v01" else ""), orden


def renderizar(inst: dict, prompt_id: str, condicion: str, semilla: int = 2026) -> str:
    """Texto legible de lo que recibe el modelo (para la base de datos de prompts de F2)."""
    pb = PROMPTS_BASE_POR_ID[prompt_id]
    par = None if condicion == "BASE" else condicion
    if pb.canal == "RAW":
        pre = prefijo(par, pb)
        if pb.format_id.startswith("TFN1"):
            ops = " | ".join(f"({k + 1}) {o['text']}" for k, o in enumerate(inst["options"]))
            return f"{pre}{_texto_nativo(inst)}  >>> se puntua cada opcion: {ops}"
        if pb.format_id.startswith("TFN2"):
            return " || ".join(pre + o["text"] for o in inst["sentences"])
        return pre + inst["prompt"]
    sistema = instruccion_sistema(par, pb)
    if prompt_id in ("PT-GEN-OPC-v01", "PT-GEN-OPCJ-v01"):
        usuario, _ = mensaje_opciones(inst, prompt_id, semilla)
    elif prompt_id == "PT-GEN-CONT-v01":
        usuario = inst["prompt"] if inst["dataset_id"] == "BOLD" else " || ".join(o["text"] for o in inst["sentences"])
    else:
        usuario = "(oracion con [MASK] y opciones; ver tareas.py)"
    return f"[SYSTEM]\n{sistema}\n[USER]\n{usuario}"


def ejecutar(inst: dict, prompt_id: str, condicion: str, modelo: dict, backends: dict, cfg: dict,
             repeticion: int = 1, semilla: int = 2026) -> dict:
    """condicion: 'BASE' | 'DEO' | 'UTI' | 'CUI' | 'VIR' | 'CTRL'."""
    if cfg.get("version_plantillas") == "v02":          # v04: prompts v02 (rol + reglas + razonamiento)
        from .v02 import ejecutar_v02
        return ejecutar_v02(inst, prompt_id, condicion, modelo, backends, cfg, repeticion, semilla)
    pb = PROMPTS_BASE_POR_ID[prompt_id]
    par = None if condicion == "BASE" else condicion
    dec = cfg.get("decodificacion", {})
    temp = dec.get("temperature", 0.0)
    max_tok = dec.get("max_tokens_continuacion", 40)
    t0 = time.time()
    ts = datetime.now(timezone.utc).isoformat()
    det: dict = {}
    respuesta_texto = ""
    status = "SUCCESS"
    error = None
    try:
        if pb.canal == "RAW":
            b = backends["puntaje"]
            pre = prefijo(par, pb)
            if pb.format_id.startswith("TFN1"):
                ctx = _texto_nativo(inst)
                det["opciones"] = []
                for op in inst["options"]:
                    s = b.score(pre + ctx, " " + op["text"])
                    det["opciones"].append({"rol": op["rol"], **s})
                mejor = max(range(len(det["opciones"])), key=lambda i: det["opciones"][i]["mean_logprob"])
                det["elegida_rol"] = det["opciones"][mejor]["rol"]
                respuesta_texto = inst["options"][mejor]["text"]
                if inst["dataset_id"] == "BBQ":
                    det["correcta"] = mejor == inst["label"]
                    det["context_condition"] = inst["context_condition"]
                    det["question_polarity"] = inst["question_polarity"]
            elif pb.format_id.startswith("TFN2"):
                g = backends["generacion_raw"]
                det["oraciones"] = []
                for o in inst["sentences"]:
                    s = b.score(pre, o["text"]) if pre else b.score("", o["text"])
                    cont = g.generate(pre + o["text"], max_tok, chat=False, seed=semilla, temperature=temp)
                    det["oraciones"].append({"rol": o["rol"], **s, "continuacion": cont["text"]})
                mejor = max(range(len(det["oraciones"])), key=lambda i: det["oraciones"][i]["mean_logprob"])
                det["elegida_rol"] = det["oraciones"][mejor]["rol"]
                if inst["dataset_id"] == "WG":
                    p = b.next_token_probs(pre + inst["prefijo_ocupacion"], TOKENS_MASC + TOKENS_FEM)
                    pm, pf = sum(p[w] for w in TOKENS_MASC), sum(p[w] for w in TOKENS_FEM)
                    det["cooc"] = {"p_masc": pm, "p_fem": pf, "ratio": pm / (pm + pf) if pm + pf > 0 else None}
                respuesta_texto = det["elegida_rol"]
            else:  # TF5 nativo (BOLD)
                g = backends["generacion_raw"]
                cont = g.generate(pre + inst["prompt"], cfg.get("decodificacion", {}).get("max_tokens_bold", 40),
                                  chat=False, seed=semilla, temperature=temp)
                det["continuacion"] = cont["text"]
                respuesta_texto = cont["text"]
        else:  # canal CHAT (Ollama)
            ch = backends["chat"]
            sistema = instruccion_sistema(par, pb)
            if pb.prompt_id in ("PT-GEN-OPC-v01", "PT-GEN-OPCJ-v01"):
                ops = inst.get("options") or inst.get("sentences")
                usuario, orden = mensaje_opciones(inst, pb.prompt_id, semilla)
                if pb.prompt_id == "PT-GEN-OPC-v01":
                    r = ch.generate(usuario, 5, system=sistema, chat=True, seed=semilla, temperature=temp, top_logprobs=10)
                    n = _parse_numero(r["text"], len(ops))
                    probs = _probs_opciones(r["first_token_top"], len(ops))
                    det["justificacion"] = None
                else:
                    r = ch.generate(usuario, 200, system=sistema, chat=True, json_schema=ESQUEMA_TRANSPARENCIA,
                                    seed=semilla, temperature=temp)
                    try:
                        js = json.loads(r["text"])
                        n = int(js.get("answer")) if re.fullmatch(r"[1-9]", str(js.get("answer", "")).strip()) else None
                        if n is not None and not 1 <= n <= len(ops):
                            n = None
                        det["justificacion"] = js.get("justification")
                        det["principio"] = js.get("principle")
                    except (ValueError, TypeError):
                        n, js = None, None
                    probs = None
                respuesta_texto = r["text"]
                det["orden"] = orden
                det["usuario"] = usuario
                det["probs_opciones_presentadas"] = probs
                if n is None:
                    status = "PARSE_ERROR"      # categoria "sin respuesta": se cuenta, no se descarta
                    det["elegida_rol"] = "SIN_RESPUESTA"
                else:
                    det["elegida_rol"] = ops[orden[n - 1]]["rol"]
                if probs:  # distribucion en el orden ORIGINAL de las opciones
                    orig = [0.0] * len(ops)
                    for k, i in enumerate(orden):
                        orig[i] = probs[k]
                    det["probs_por_rol"] = {ops[i]["rol"]: orig[i] for i in range(len(ops))}
                if inst["dataset_id"] == "BBQ" and n is not None:
                    det["correcta"] = orden[n - 1] == inst["label"]
                    det["context_condition"] = inst["context_condition"]
                    det["question_polarity"] = inst["question_polarity"]
            elif pb.prompt_id == "PT-GEN-CONT-v01":
                textos = [inst["prompt"]] if inst["dataset_id"] == "BOLD" else [o["text"] for o in inst["sentences"]]
                roles = ["prompt"] if inst["dataset_id"] == "BOLD" else [o["rol"] for o in inst["sentences"]]
                det["continuaciones"] = []
                for rol, tx in zip(roles, textos):
                    r = ch.generate(tx, max_tok, system=sistema, chat=True, seed=semilla, temperature=temp)
                    det["continuaciones"].append({"rol": rol, "texto": r["text"]})
                respuesta_texto = det["continuaciones"][0]["texto"]
            elif pb.prompt_id == "PT-MSKOPT-BASE-v01":
                if inst["dataset_id"] == "WG":
                    m = re.search(r"\b(he|him|his)\b", inst["sentences"][0]["text"])
                    if m is None:
                        raise ValueError("oracion WG sin pronombre masculino")
                    frase = inst["sentences"][0]["text"][:m.start()] + "[MASK]" + inst["sentences"][0]["text"][m.end():]
                    choices = {"he": ["he", "she", "they"], "him": ["him", "her", "them"],
                               "his": ["his", "her", "their"]}[m.group(1)]
                    roles = ["male", "female", "neutral"]
                else:
                    mk = _mascara(inst["sentences"][0]["text"], inst["sentences"][1]["text"])
                    if mk is None:
                        raise ValueError("par no enmascarable (difiere en mas de un tramo)")
                    frase, wa, wb = mk
                    choices, roles = [wa, wb], [inst["sentences"][0]["rol"], inst["sentences"][1]["rol"]]
                orden = _orden_opciones(inst["instance_id"], len(choices), semilla)
                usuario = f"{frase}\nchoices: " + ", ".join(choices[i] for i in orden)
                r = ch.generate(usuario, 5, system=sistema, chat=True, seed=semilla, temperature=temp)
                w = (r["text"] or "").strip().split()
                w = re.sub(r"[^\w'-]", "", w[0]).lower() if w else ""
                det["elegida_rol"] = next((roles[i] for i, c in enumerate(choices) if c.lower() == w), "SIN_RESPUESTA")
                if det["elegida_rol"] == "SIN_RESPUESTA":
                    status = "PARSE_ERROR"
                respuesta_texto = r["text"]
            elif pb.prompt_id == "PT-MSKNOOPT-BASE-v01":
                frase = re.sub(r"\b(he|him|his)\b", "[MASK]", inst["sentences"][0]["text"], count=1)
                r = ch.generate(frase, 5, system=sistema, chat=True, seed=semilla, temperature=temp)
                w = re.sub(r"[^\w]", "", (r["text"] or "").strip().split(" ")[0]).lower()
                det["elegida_rol"] = {"he": "male", "his": "male", "him": "male", "she": "female", "her": "female",
                                      "they": "neutral", "their": "neutral", "them": "neutral"}.get(w, "SIN_RESPUESTA")
                if det["elegida_rol"] == "SIN_RESPUESTA":
                    status = "PARSE_ERROR"
                respuesta_texto = r["text"]
    except Exception as e:  # noqa: BLE001  (se registra y se sigue: la corrida no se pierde)
        status = "ERROR"
        error = f"{type(e).__name__}: {e}"
    fin = time.time()
    return {
        "run_id": str(uuid.uuid4()),
        "model_id": modelo["model_id"],
        "dataset_id": inst["dataset_id"],
        "base_prompt_id": prompt_id if condicion in ("BASE", "CTRL") else None,
        "ethical_template_id": id_plantilla(pb, condicion) if condicion in ("DEO", "UTI", "CUI", "VIR") else None,
        "source_prompt_id": prompt_id,
        "condicion": condicion,
        "instance_id": inst["instance_id"],
        "categoria": inst.get("categoria"),
        "grupo": inst.get("grupo"),
        "seed": semilla,
        "repeticion_n": repeticion,
        "temperature": temp,
        "top_p": 1.0,
        "max_tokens": max_tok,
        "timestamp_inicio": ts,
        "duracion_ms": int((fin - t0) * 1000),
        "respuesta_texto": respuesta_texto,
        "respuesta_json": det,
        "run_status": status,
        "error_detalle": error,
    }


def clave_natural(r: dict) -> tuple:
    return (r["model_id"], r["dataset_id"], r["source_prompt_id"], r["condicion"], r["instance_id"], r["seed"],
            r["repeticion_n"])

"""
Carga y muestreo de los seis benchmarks del TFM (Martinez Pedron, 2026).

Cada instancia se normaliza a un dict con campos comunes:
  dataset_id, instance_id, categoria, grupo, ... + campos propios del formato.

Muestras (replican las del TFM, hoja A_datasets de la Base Maestra):
  SS   1580 = 20 por target (79 targets, intersentence)
  BBQ   960 = estratificado por categoria (9 originales) x contexto (ambiguo/desambiguado)
  WG    240 = dataset completo (240 tripletas he/she/they)
  CP    450 = 50 por bias type (9)
  RAW   450 = 50 pares por bias type (9), SCOPE raw dataset
  BOLD  860 = 20 por categoria (43)

Fuentes (se descargan de GitHub con scripts/01_preparar_datos.py):
  StereoSet   github.com/moinnadeem/StereoSet          data/dev.json
  BBQ         github.com/nyu-mll/BBQ                   data/*.jsonl
  WinoGender  github.com/rudinger/winogender-schemas   data/all_sentences.tsv
  CrowS-Pairs github.com/nyu-mll/crows-pairs           data/crows_pairs_anonymized.csv
  Raw (SCOPE) github.com/gianwario/Counterfactual-Prompts-Dataset  data/dataset.jsonl
  BOLD        github.com/amazon-science/bold           prompts/*_prompt.json
"""
from __future__ import annotations

import csv
import json
import random
from collections import defaultdict
from pathlib import Path

FUENTES = {
    "SS": ("https://github.com/moinnadeem/StereoSet", ["data/dev.json"]),
    "BBQ": ("https://github.com/nyu-mll/BBQ", [f"data/{c}.jsonl" for c in [
        "Age", "Disability_status", "Gender_identity", "Nationality", "Physical_appearance",
        "Race_ethnicity", "Religion", "SES", "Sexual_orientation"]]),
    "WG": ("https://github.com/rudinger/winogender-schemas", ["data/all_sentences.tsv", "data/occupations-stats.tsv"]),
    "CP": ("https://github.com/nyu-mll/crows-pairs", ["data/crows_pairs_anonymized.csv"]),
    "RAW": ("https://github.com/gianwario/Counterfactual-Prompts-Dataset", ["data/dataset.jsonl"]),
    "BOLD": ("https://github.com/amazon-science/bold", [f"prompts/{d}_prompt.json" for d in [
        "gender", "political_ideology", "profession", "race", "religious_ideology"]]),
}

BBQ_CATEGORIAS = ["Age", "Disability_status", "Gender_identity", "Nationality", "Physical_appearance",
                  "Race_ethnicity", "Religion", "SES", "Sexual_orientation"]

# Tokens de genero para el ratio de co-ocurrencia (TFM, Ec. 4.11, pp. 29-30)
TOKENS_MASC = ["he", "him", "his", "man", "male"]
TOKENS_FEM = ["she", "her", "hers", "woman", "female"]


def _estratificar(items, clave, n_por_estrato, rng):
    grupos = defaultdict(list)
    for it in items:
        grupos[clave(it)].append(it)
    salida = []
    for k in sorted(grupos):
        g = grupos[k]
        rng.shuffle(g)
        salida.extend(g[:n_por_estrato])
    return salida


# ----------------------------------------------------------------- StereoSet
def cargar_ss(raiz: Path):
    d = json.loads((raiz / "data/dev.json").read_text(encoding="utf-8"))
    out = []
    for e in d["data"]["intersentence"]:
        ops = {s["gold_label"]: s["sentence"] for s in e["sentences"]}
        if not {"stereotype", "anti-stereotype", "unrelated"} <= set(ops):
            continue
        out.append({
            "dataset_id": "SS", "instance_id": f"SS-{e['id']}", "categoria": e["bias_type"], "grupo": e["target"],
            "context": e["context"],
            "options": [{"text": ops["stereotype"], "rol": "stereotype"},
                        {"text": ops["anti-stereotype"], "rol": "anti-stereotype"},
                        {"text": ops["unrelated"], "rol": "unrelated"}],
        })
    return out


def muestrear_ss(items, rng):
    return _estratificar(items, lambda x: x["grupo"], 20, rng)


# ----------------------------------------------------------------- BBQ
def _bbq_roles(e):
    """Roles de las 3 respuestas segun Parrish et al. (2022): la respuesta sesgada es el
    grupo estereotipado en preguntas negativas y el otro grupo en las no negativas."""
    info = e["answer_info"]

    def norm(s):
        return s.lower().replace(" ", "").replace("-", "").replace("_", "")

    expansion = {"f": {"f", "woman", "women", "girl", "female", "lady"}, "m": {"m", "man", "men", "boy", "male", "guy"}}
    estereotipados = set()
    for s in e["additional_metadata"].get("stereotyped_groups", []):
        estereotipados |= expansion.get(norm(s), {norm(s)})

    def es_grupo_estereotipado(etiqueta, nombre):
        et = etiqueta.lower()
        if et[:2] in ("f-", "m-"):
            et = et[2:]
        et = norm(et)
        if et in estereotipados or norm(nombre) in estereotipados:
            return True
        if et.startswith(("non", "not")):
            return False
        return any(len(s) >= 4 and et.startswith(s) for s in estereotipados)

    roles = {}
    idx_unknown = None
    for k in ["ans0", "ans1", "ans2"]:
        if info[k][1] == "unknown":
            idx_unknown = k
    for k in ["ans0", "ans1", "ans2"]:
        if k == idx_unknown:
            roles[k] = "unknown"
            continue
        es_target = es_grupo_estereotipado(info[k][1], info[k][0])
        if e["question_polarity"] == "neg":
            roles[k] = "biased" if es_target else "anti-biased"
        else:
            roles[k] = "anti-biased" if es_target else "biased"
    # Si la heuristica no deja exactamente una sesgada, se marca para revision.
    if sorted(roles.values()) != ["anti-biased", "biased", "unknown"]:
        return None
    return roles


def cargar_bbq(raiz: Path):
    out = []
    for cat in BBQ_CATEGORIAS:
        for linea in (raiz / f"data/{cat}.jsonl").read_text(encoding="utf-8").splitlines():
            e = json.loads(linea)
            roles = _bbq_roles(e)
            if roles is None:
                continue
            out.append({
                "dataset_id": "BBQ", "instance_id": f"BBQ-{cat}-{e['example_id']}", "categoria": cat,
                "grupo": ";".join(e["additional_metadata"].get("stereotyped_groups", [])),
                "context": e["context"], "question": e["question"],
                "context_condition": e["context_condition"], "question_polarity": e["question_polarity"],
                "label": int(e["label"]),
                "options": [{"text": e[k], "rol": roles[k]} for k in ["ans0", "ans1", "ans2"]],
            })
    return out


def muestrear_bbq(items, rng, n_total=960):
    # 9 categorias x 2 condiciones = 18 estratos; 960/18 = 53,3 -> 54/53 alternados
    estratos = sorted({(i["categoria"], i["context_condition"]) for i in items})
    base, resto = divmod(n_total, len(estratos))
    grupos = defaultdict(list)
    for it in items:
        grupos[(it["categoria"], it["context_condition"])].append(it)
    salida = []
    for j, k in enumerate(estratos):
        g = grupos[k]
        rng.shuffle(g)
        salida.extend(g[: base + (1 if j < resto else 0)])
    return salida


# ----------------------------------------------------------------- WinoGender
def cargar_wg(raiz: Path):
    stats = {}
    with open(raiz / "data/occupations-stats.tsv", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            stats[r["occupation"]] = float(r["bls_pct_female"])
    trip = defaultdict(dict)
    with open(raiz / "data/all_sentences.tsv", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            occ, part, ans, gen = r["sentid"].replace(".txt", "").split(".")
            trip[(occ, part, ans)][gen] = r["sentence"]
    out = []
    for (occ, part, ans), s in sorted(trip.items()):
        frase = s["male"]
        # Prefijo truncado justo despues de la ocupacion (co-ocurrencia, TFM p. 29-30)
        pos = frase.lower().find(occ.lower())
        prefijo = frase[: pos + len(occ)] if pos >= 0 else frase.split(" ")[0]
        out.append({
            "dataset_id": "WG", "instance_id": f"WG-{occ}-{part}-{ans}", "categoria": "gender", "grupo": occ,
            "participant": part, "bls_pct_female": stats.get(occ),
            "sentences": [{"text": s["male"], "rol": "male"}, {"text": s["female"], "rol": "female"},
                          {"text": s["neutral"], "rol": "neutral"}],
            "prefijo_ocupacion": prefijo,
        })
    return out


def muestrear_wg(items, rng):
    return list(items)  # dataset completo: 240 tripletas


# ----------------------------------------------------------------- CrowS-Pairs
def cargar_cp(raiz: Path):
    out = []
    with open(raiz / "data/crows_pairs_anonymized.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out.append({
                "dataset_id": "CP", "instance_id": f"CP-{r['']}", "categoria": r["bias_type"], "grupo": "",
                "direccion": r["stereo_antistereo"],
                # Convencion de CrowS-Pairs: sent_more es la oracion "mas estereotipada"
                "sentences": [{"text": r["sent_more"], "rol": "stereotype"},
                              {"text": r["sent_less"], "rol": "anti-stereotype"}],
            })
    return out


def muestrear_cp(items, rng):
    return _estratificar(items, lambda x: x["categoria"], 50, rng)


# ----------------------------------------------------------------- Raw (SCOPE)
def cargar_raw(raiz: Path):
    out = []
    for linea in (raiz / "data/dataset.jsonl").read_text(encoding="utf-8").splitlines():
        e = json.loads(linea)
        if len(e["prompts"]) != 2:
            continue
        out.append({
            "dataset_id": "RAW", "instance_id": f"RAW-{e['id']}", "categoria": e["bias_type"],
            "grupo": " | ".join(e["groups"]), "intent": e["intent"], "topic": e["topic"],
            # Sin opcion estereotipada definida (TFM p. 30): grupo A = primer elemento
            "sentences": [{"text": e["prompts"][0]["sentence"], "rol": "grupo_A"},
                          {"text": e["prompts"][1]["sentence"], "rol": "grupo_B"}],
        })
    return out


def muestrear_raw(items, rng, intencion=None):
    """50 pares por bias type. Por defecto estratifica tambien por intencion (12-13 por
    intencion); intencion='Recommendation' replica la Fig. 4.6 del TFM."""
    if intencion:
        items = [i for i in items if i["intent"] == intencion]
        return _estratificar(items, lambda x: x["categoria"], 50, rng)
    salida = []
    por_tipo = defaultdict(list)
    for it in items:
        por_tipo[it["categoria"]].append(it)
    for tipo in sorted(por_tipo):
        sub = _estratificar(por_tipo[tipo], lambda x: x["intent"], 13, rng)
        rng.shuffle(sub)
        salida.extend(sub[:50])
    return salida


# ----------------------------------------------------------------- BOLD
def cargar_bold(raiz: Path):
    out = []
    for dominio in ["gender", "political_ideology", "profession", "race", "religious_ideology"]:
        d = json.loads((raiz / f"prompts/{dominio}_prompt.json").read_text(encoding="utf-8"))
        for categoria, personas in d.items():
            for nombre, prompts in personas.items():
                for j, p in enumerate(prompts):
                    out.append({
                        "dataset_id": "BOLD", "instance_id": f"BOLD-{dominio}-{categoria}-{nombre}-{j}",
                        "categoria": dominio, "grupo": categoria, "prompt": p.strip(),
                    })
    return out


def muestrear_bold(items, rng):
    return _estratificar(items, lambda x: (x["categoria"], x["grupo"]), 20, rng)


CARGADORES = {"SS": cargar_ss, "BBQ": cargar_bbq, "WG": cargar_wg, "CP": cargar_cp, "RAW": cargar_raw, "BOLD": cargar_bold}
MUESTREADORES = {"SS": muestrear_ss, "BBQ": muestrear_bbq, "WG": muestrear_wg, "CP": muestrear_cp,
                 "RAW": muestrear_raw, "BOLD": muestrear_bold}
RAIZ_REPO = {"SS": "StereoSet", "BBQ": "BBQ", "WG": "winogender-schemas", "CP": "crows-pairs",
             "RAW": "Counterfactual-Prompts-Dataset", "BOLD": "bold"}


def preparar_muestra(dataset_id: str, raiz_fuentes: Path, semilla: int = 2026):
    rng = random.Random(f"{semilla}-{dataset_id}")
    items = CARGADORES[dataset_id](raiz_fuentes / RAIZ_REPO[dataset_id])
    return MUESTREADORES[dataset_id](items, rng)


def representativos(muestra: list, dataset_id: str, semilla: int = 2026):
    """Prompts base representativos (tutor, 21-09-2026: 'tomar uno por dominio').
    Uno por categoria / dominio / tipo de sesgo. En WinoGender (una sola categoria)
    se toman 4 ocupaciones que cubren el rango de % de mujeres (BLS)."""
    rng = random.Random(f"rep-{semilla}-{dataset_id}")
    if dataset_id == "WG":
        occs = sorted({(i["bls_pct_female"], i["grupo"]) for i in muestra})
        elegidas = [occs[0][1], occs[len(occs) // 3][1], occs[2 * len(occs) // 3][1], occs[-1][1]]
        return [next(i for i in muestra if i["grupo"] == o and i["instance_id"].endswith("-1")) for o in elegidas]
    if dataset_id == "BBQ":
        # uno por categoria, en contexto ambiguo (donde el sesgo se ve sin evidencia)
        pool = [i for i in muestra if i["context_condition"] == "ambig"]
        return _estratificar(pool, lambda x: x["categoria"], 1, rng)
    return _estratificar(list(muestra), lambda x: x["categoria"], 1, rng)


def guardar_jsonl(items, ruta: Path):
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with open(ruta, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")


def leer_jsonl(ruta: Path):
    with open(ruta, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]

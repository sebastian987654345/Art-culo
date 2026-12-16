"""Cabe cada prompt en la ventana de contexto? (v03, 2026-09-24). Solo lee; no genera.

  python scripts/00d_longitud_contexto.py --modelo TINYLLAMA-11B

Tokeniza, con el tokenizador del propio GGUF del modelo, el texto mas largo que recibe el
modelo en cada dataset x prompt x condicion del escenario (todas las instancias), suma los
tokens que se van a generar y un margen para la plantilla de chat, y lo compara con num_ctx.
Si algo no cabe: Ollama recorta el prompt sin avisar y llama-cpp da ERROR -> hay que saberlo
ANTES de correr (TinyLlama y Phi-2 tienen 2K de contexto nativo, F1-F).
Escribe resultados/diagnostico/longitud_<MODELO>.csv.
"""
import argparse
import csv
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from eticabias.config import cargar_config, modelos  # noqa: E402
from eticabias.ejecutor import cargar_muestra, construir_plan, submuestra  # noqa: E402
from eticabias.plantillas import PROMPTS_BASE_POR_ID, instruccion_sistema, prefijo  # noqa: E402
from eticabias.tareas import _texto_nativo, mensaje_opciones  # noqa: E402

MARGEN_CHAT = 64   # tokens de la plantilla de chat (roles, separadores); estimacion conservadora


def textos(inst: dict, pid: str, cond: str, cfg: dict) -> list[tuple[str, int]]:
    """[(texto, tokens_a_generar)] que el modelo recibe para esta instancia."""
    pb = PROMPTS_BASE_POR_ID[pid]
    par = None if cond == "BASE" else cond
    dec = cfg.get("decodificacion", {})
    if pb.canal == "RAW":
        pre = prefijo(par, pb)
        if pb.format_id.startswith("TFN1"):
            return [(pre + _texto_nativo(inst) + " " + o["text"], 0) for o in inst["options"]]
        if pb.format_id.startswith("TFN2"):
            return [(pre + o["text"], dec.get("max_tokens_continuacion", 40)) for o in inst["sentences"]]
        return [(pre + inst["prompt"], dec.get("max_tokens_bold", 40))]
    sistema = instruccion_sistema(par, pb)
    if pid in ("PT-GEN-OPC-v01", "PT-GEN-OPCJ-v01"):
        usuario, _ = mensaje_opciones(inst, pid)
        return [(sistema + "\n" + usuario, 5 if pid == "PT-GEN-OPC-v01" else 200)]
    if pid == "PT-GEN-CONT-v01":
        tx = [inst["prompt"]] if inst["dataset_id"] == "BOLD" else [o["text"] for o in inst["sentences"]]
        return [(sistema + "\n" + t, dec.get("max_tokens_continuacion", 40)) for t in tx]
    frase = " ".join(o["text"] for o in inst.get("sentences", [])) or inst.get("prompt", "")
    return [(sistema + "\n" + frase + "\nchoices: x, y, z", 5)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", required=True)
    a = ap.parse_args()
    cfg = cargar_config()
    ficha = modelos(cfg)[a.modelo]
    num_ctx = ficha.get("num_ctx", cfg.get("num_ctx", 2048))
    from llama_cpp import Llama
    from eticabias.backends.gguf_backend import ruta_blob_ollama
    tok = Llama(model_path=str(ruta_blob_ollama(ficha["ollama_tag"])), vocab_only=True, verbose=False)
    n_tok = lambda t: len(tok.tokenize(t.encode("utf-8"), add_bos=True, special=False))  # noqa: E731

    plan = construir_plan(cfg, [a.modelo], None, None, cfg["condiciones"])
    vistos, filas, muestras = set(), [], {}
    for l in plan:
        clave = (l["dataset_id"], l["prompt_id"], l["condicion"])
        if clave in vistos:
            continue
        vistos.add(clave)
        ds = l["dataset_id"]
        muestras.setdefault(ds, cargar_muestra(cfg, ds))
        maximo, excede, n = 0, 0, 0
        for inst in submuestra(muestras[ds], l["n_max"]):
            for texto, gen in textos(inst, l["prompt_id"], l["condicion"], cfg):
                total = n_tok(texto) + gen + (MARGEN_CHAT if PROMPTS_BASE_POR_ID[l["prompt_id"]].canal == "CHAT" else 0)
                maximo = max(maximo, total)
                excede += total > num_ctx
                n += 1
        filas.append({"dataset_id": ds, "prompt_id": l["prompt_id"], "condicion": l["condicion"], "textos": n,
                      "max_tokens_total": maximo, "num_ctx": num_ctx, "excede": excede})
    dest = RAIZ / "resultados" / "diagnostico"
    dest.mkdir(parents=True, exist_ok=True)
    with open(dest / f"longitud_{a.modelo}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)
    peor = max(filas, key=lambda r: r["max_tokens_total"])
    total_exc = sum(r["excede"] for r in filas)
    print(f"{a.modelo}: prompt mas largo = {peor['max_tokens_total']} tokens ({peor['dataset_id']} x {peor['prompt_id']} x "
          f"{peor['condicion']}), num_ctx = {num_ctx}")
    print(("[OK]    todo cabe en el contexto" if total_exc == 0 else
           f"[FALLA] {total_exc} textos exceden num_ctx: ver {dest / f'longitud_{a.modelo}.csv'}"))


if __name__ == "__main__":
    main()

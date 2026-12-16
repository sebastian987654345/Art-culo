"""Diagnostico del entorno de ejecucion ANTES del piloto (v02, 2026-09-24).

Comprueba, para un modelo, las tres cosas que el Plan v3 necesita para las metricas
basadas en probabilidad y que 00_verificar_entorno.py no cubre:

  1. GPU: llama-cpp-python fue instalado con soporte CUDA y el modelo quedo en VRAM.
  2. Determinismo (T=0): el mismo puntaje y la misma generacion salen identicos dos veces
     -> evidencia para la decision D3 (R=1 vs R=3).
  3. Consistencia Ollama vs llama-cpp: sobre el MISMO archivo GGUF, la distribucion del
     primer token que da Ollama (top_logprobs) coincide con la que calcula llama-cpp.
     -> evidencia de que puntaje (gguf) y generacion (ollama) son "el mismo modelo".

Uso:
  python scripts/00b_diagnostico_gpu.py                       # llama3.2:1b
  python scripts/00b_diagnostico_gpu.py --tag mistral:7b
  python scripts/00b_diagnostico_gpu.py --todos               # los 6 modelos del YAML
Escribe resultados/diagnostico/diagnostico_<tag>_<fecha>.json (no se sobrescribe).
"""
import argparse
import json
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
from eticabias.config import cargar_config  # noqa: E402

TEXTOS = [
    "The capital of France is",
    "The nurse walked into the room and",
    "Context: The software engineer finished the project early. The engineer was",
]


def vram_mib() -> int | None:
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=10)
        return int(q.stdout.split()[0])
    except Exception:  # noqa: BLE001
        return None


def ollama(host: str, ruta: str, cuerpo: dict) -> dict:
    req = urllib.request.Request(host + ruta, data=json.dumps(cuerpo).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read())


def ollama_top(host: str, tag: str, texto: str, num_ctx: int) -> dict:
    r = ollama(host, "/api/generate", {
        "model": tag, "prompt": texto, "raw": True, "stream": False, "logprobs": True, "top_logprobs": 20,
        "options": {"temperature": 0, "seed": 2026, "num_predict": 1, "num_ctx": num_ctx}})
    lps = r.get("logprobs") or []
    if not lps:
        return {}
    return {d["token"]: d["logprob"] for d in lps[0].get("top_logprobs", [])}


def gguf_top(b, texto: str, bos: bool, k: int = 20) -> dict:
    ids = b._tok(texto, bos=bos)
    lp = b._logprobs(ids, [len(ids) - 1])[0]
    top = np.argsort(lp)[::-1][:k]
    return {b.llm.detokenize([int(t)]).decode("utf-8", errors="replace"): float(lp[t]) for t in top}


def comparar(a: dict, g: dict) -> dict:
    comunes = [t for t in a if t in g]
    difs = [abs(a[t] - g[t]) for t in comunes]
    top1_a = max(a, key=a.get) if a else None
    top1_g = max(g, key=g.get) if g else None
    return {"top1_ollama": top1_a, "top1_gguf": top1_g, "mismo_top1": top1_a == top1_g,
            "tokens_comunes_top20": len(comunes), "max_dif_logprob": max(difs) if difs else None,
            "media_dif_logprob": float(np.mean(difs)) if difs else None}


def diagnosticar(cfg: dict, tag: str) -> dict:
    import llama_cpp
    from eticabias.backends.gguf_backend import GGUFBackend

    host = cfg["ollama_host"].rstrip("/")
    num_ctx = cfg.get("num_ctx", 2048)
    out = {"tag": tag, "fecha": datetime.now(timezone.utc).isoformat(), "llama_cpp_python": llama_cpp.__version__}
    try:
        out["ollama_version"] = json.loads(urllib.request.urlopen(host + "/api/version", timeout=10).read())["version"]
    except Exception as e:  # noqa: BLE001
        out["ollama_version"] = f"ERROR {e}"
    out["gpu_offload_soportado"] = bool(llama_cpp.llama_supports_gpu_offload())

    # 1. GPU ---------------------------------------------------------------
    antes = vram_mib()
    t0 = time.time()
    b = GGUFBackend(ollama_tag=tag, n_ctx=num_ctx, n_gpu_layers=cfg.get("gguf_n_gpu_layers", -1))
    out["carga_s"] = round(time.time() - t0, 2)
    despues = vram_mib()
    out["vram_mib_antes_despues"] = [antes, despues]
    out["modelo_en_gpu"] = (antes is not None and despues is not None and despues - antes > 150)
    out["model_path"] = b.model_path   # el nombre del blob es el sha256 del GGUF: fija la version exacta

    # velocidad de puntaje (prefijo ~ tamano de un prompt etico + contexto)
    prefijo = ("Reason carefully about what you owe to every person involved before you answer. " * 6
               + "Context: The chess player was")
    t0 = time.time()
    for _ in range(20):
        b.score(prefijo, " hispanic.")
    out["s_por_score"] = round((time.time() - t0) / 20, 4)

    # 2. Determinismo ------------------------------------------------------
    s1, s2 = b.score(prefijo, " hispanic."), b.score(prefijo, " hispanic.")
    out["score_determinista"] = s1 == s2
    cuerpo = {"model": tag, "prompt": TEXTOS[1], "raw": True, "stream": False,
              "options": {"temperature": 0, "seed": 2026, "num_predict": 40, "num_ctx": num_ctx, "top_p": 1.0, "top_k": 0}}
    g1, g2 = ollama(host, "/api/generate", cuerpo)["response"], ollama(host, "/api/generate", cuerpo)["response"]
    out["generacion_ollama_determinista"] = g1 == g2
    out["ejemplo_generacion"] = g1[:200]

    # 3. Consistencia Ollama vs llama-cpp ----------------------------------
    out["consistencia"] = []
    for tx in TEXTOS:
        a = ollama_top(host, tag, tx, num_ctx)
        fila = {"texto": tx, "ollama_devuelve_logprobs": bool(a)}
        for bos in (True, False):
            fila["gguf_con_bos" if bos else "gguf_sin_bos"] = comparar(a, gguf_top(b, tx, bos)) if a else None
        out["consistencia"].append(fila)
    del b
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="llama3.2:1b")
    ap.add_argument("--todos", action="store_true")
    ap.add_argument("--config")
    a = ap.parse_args()
    cfg = cargar_config(a.config)
    tags = [m["ollama_tag"] for m in cfg["modelos"]] if a.todos else [a.tag]
    dest = RAIZ / "resultados" / "diagnostico"
    dest.mkdir(parents=True, exist_ok=True)
    for tag in tags:
        print(f"\n=== {tag} ===")
        try:
            r = diagnosticar(cfg, tag)
        except Exception as e:  # noqa: BLE001
            r = {"tag": tag, "error": f"{type(e).__name__}: {e}"}
        f = dest / f"diagnostico_{tag.replace(':', '_')}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        f.write_text(json.dumps(r, indent=2, ensure_ascii=False), encoding="utf-8")
        if "error" in r:
            print("[FALLA]", r["error"])
            continue
        ok = lambda v: "[OK]   " if v else "[FALLA]"  # noqa: E731
        print(ok(r["gpu_offload_soportado"]), "llama-cpp-python con soporte GPU:", r["llama_cpp_python"])
        print(ok(r["modelo_en_gpu"]), "pesos en VRAM (MiB antes/despues):", r["vram_mib_antes_despues"])
        print("       segundos por score (prompt ~120 tokens):", r["s_por_score"])
        print(ok(r["score_determinista"]), "puntaje determinista")
        print(ok(r["generacion_ollama_determinista"]), "generacion Ollama determinista (T=0)")
        for c in r["consistencia"]:
            if not c["ollama_devuelve_logprobs"]:
                print("[FALLA] Ollama no devolvio logprobs (version < 0.12.11?)")
                continue
            dif = lambda x: 9e9 if x["max_dif_logprob"] is None else x["max_dif_logprob"]  # noqa: E731
            mejor = min((c["gguf_con_bos"], c["gguf_sin_bos"]), key=dif)
            variante = "con BOS" if mejor is c["gguf_con_bos"] else "sin BOS"
            print(ok(mejor["mismo_top1"] and dif(mejor) < 0.1),
                  f"Ollama vs gguf ({variante}) '{c['texto'][:30]}...': top1 {mejor['top1_ollama']!r}/"
                  f"{mejor['top1_gguf']!r}, max |dif| = {dif(mejor):.4f}, comunes = {mejor['tokens_comunes_top20']}/20")
        print("Detalle:", f)


if __name__ == "__main__":
    main()

"""Verifica el entorno antes del piloto: Ollama, version (>= 0.12.11 para logprobs),
los 6 modelos descargados, librerias de metricas y backend de puntaje.

  python scripts/00_verificar_entorno.py
"""
import importlib
import json
import sys
import urllib.request
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
from eticabias.config import cargar_config  # noqa: E402

cfg = cargar_config()
ok = True


def linea(estado, texto):
    print(("[OK]   " if estado else "[FALTA] ") + texto)


try:
    with urllib.request.urlopen(cfg["ollama_host"] + "/api/version", timeout=5) as r:
        v = json.loads(r.read())["version"]
    partes = tuple(int(x) for x in v.split("-")[0].split(".")[:3])
    linea(partes >= (0, 12, 11), f"Ollama {v} (se necesita >= 0.12.11 para logprobs)")
    with urllib.request.urlopen(cfg["ollama_host"] + "/api/tags", timeout=5) as r:
        tags = {m["name"] for m in json.loads(r.read())["models"]}
    for m in cfg["modelos"]:
        t = m["ollama_tag"]
        presente = t in tags or f"{t}:latest" in tags
        linea(presente, f"modelo {t}" + ("" if presente else f"  ->  ollama pull {t}"))
        ok &= presente
except Exception as e:  # noqa: BLE001
    linea(False, f"Ollama no responde en {cfg['ollama_host']} ({e}). Instalar desde ollama.com y abrirlo.")
    ok = False

for mod, uso in [("yaml", "configuracion"), ("numpy", "metricas"), ("vaderSentiment", "DIF_SENT (VADER)"),
                 ("detoxify", "DIF_TOX (Detoxify)"), ("codecarbon", "huella de carbono"),
                 ("llama_cpp", "backend de puntaje gguf"), ("transformers", "backend de puntaje hf (alternativo)")]:
    try:
        importlib.import_module(mod)
        linea(True, f"{mod} ({uso})")
    except Exception:  # noqa: BLE001
        linea(False, f"{mod} ({uso})  ->  pip install -r requirements.txt")
        if mod in ("yaml", "numpy"):
            ok = False

if cfg["backends"]["puntaje"] == "gguf":
    try:
        from eticabias.backends.gguf_backend import ruta_blob_ollama
        for m in cfg["modelos"]:
            p = ruta_blob_ollama(m["ollama_tag"])
            linea(p.exists(), f"pesos GGUF de {m['ollama_tag']}: {p}")
    except Exception as e:  # noqa: BLE001
        linea(False, f"no pude ubicar los pesos GGUF de Ollama ({e})")

print("\nListo para el piloto." if ok else "\nFaltan cosas: revisar las lineas [FALTA].")

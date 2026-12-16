"""Backend GGUF (llama-cpp-python) sobre LOS MISMOS pesos cuantizados que descargo Ollama.

Ventaja: puntua el prompt (logprobs de cualquier texto) con exactamente el mismo
archivo de pesos que usa Ollama para generar, asi el puntaje y la generacion
vienen del mismo modelo cuantizado.

v02 (2026-09-24):
  * `n_gpu_layers` (por defecto -1 = todas las capas en GPU). En v01 no se pasaba, y
    llama-cpp-python usa 0 por defecto: el puntaje corria en CPU aunque la libreria
    estuviera compilada con CUDA. En una instalacion sin GPU el valor se ignora.
  * `_logprobs` calcula el log-softmax SOLO de las filas que se usan (antes lo hacia
    sobre todas las posiciones del prefijo, en float64). Resultado numericamente
    identico (misma formula, mismas filas usadas); solo cambia el costo.
  * `info()` registra si la GPU esta disponible y cuantas capas se descargaron.

Requiere: pip install llama-cpp-python
  Colab/Linux con CUDA: rueda precompilada, ver notebook v2 (NO compilar desde fuente).
  Windows sin compilador: pip install llama-cpp-python --extra-index-url
      https://abetlen.github.io/llama-cpp-python/whl/cpu
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from .base import Backend


def ruta_blob_ollama(tag: str, raiz: str | None = None) -> Path:
    """Devuelve la ruta del archivo GGUF que Ollama guardo para `tag` (p. ej. 'llama3.2:1b')."""
    raiz = Path(raiz or os.environ.get("OLLAMA_MODELS") or Path.home() / ".ollama" / "models")
    nombre, _, version = tag.partition(":")
    version = version or "latest"
    if "/" not in nombre:
        nombre = f"library/{nombre}"
    manifiesto = raiz / "manifests" / "registry.ollama.ai" / nombre / version
    datos = json.loads(manifiesto.read_text(encoding="utf-8"))
    for capa in datos["layers"]:
        if capa["mediaType"] == "application/vnd.ollama.image.model":
            return raiz / "blobs" / capa["digest"].replace(":", "-")
    raise FileNotFoundError(f"No encontre la capa de pesos de {tag} en {manifiesto}")


def log_softmax_filas(logits: np.ndarray, filas) -> np.ndarray:
    """log-softmax (float64) de las filas indicadas de una matriz de logits [n_pos, vocab]."""
    x = np.asarray(logits[filas], dtype=np.float64)
    m = x.max(axis=-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(axis=-1, keepdims=True))


class GGUFBackend(Backend):
    nombre = "gguf"

    def __init__(self, ollama_tag: str | None = None, model_path: str | None = None, n_ctx: int = 2048,
                 n_threads: int | None = None, seed: int = 2026, n_gpu_layers: int = -1):
        from llama_cpp import Llama

        self.model_path = str(model_path or ruta_blob_ollama(ollama_tag))
        self.ollama_tag = ollama_tag
        self.n_gpu_layers = n_gpu_layers
        self.llm = Llama(model_path=self.model_path, n_ctx=n_ctx, logits_all=True, seed=seed,
                         n_threads=n_threads, n_gpu_layers=n_gpu_layers, verbose=False)
        self.bos = self.llm.token_bos()

    def _tok(self, texto: str, bos: bool) -> list[int]:
        return self.llm.tokenize(texto.encode("utf-8"), add_bos=bos, special=False)

    def _eval(self, ids: list[int]) -> np.ndarray:
        """Evalua `ids` desde cero y devuelve la vista de logits [len(ids), vocab] (float32)."""
        self.llm.reset()
        self.llm.eval(ids)
        return self.llm.scores[: len(ids)]

    def _logprobs(self, ids: list[int], filas=None) -> np.ndarray:
        """Compatibilidad con v01: log-softmax de las filas pedidas (todas si filas=None)."""
        logits = self._eval(ids)
        return log_softmax_filas(logits, slice(None) if filas is None else filas)

    def score(self, prefix: str, continuation: str) -> dict:
        pre = self._tok(prefix, bos=True) if prefix else [self.bos]
        cont = self._tok(continuation, bos=False)
        ids = pre + cont
        # el token ids[i] se predice con los logits de la posicion i-1
        filas = list(range(len(pre) - 1, len(ids) - 1))
        lp = self._logprobs(ids, filas)
        vals = [lp[k, ids[len(pre) + k]] for k in range(len(cont))]
        return {"mean_logprob": float(np.mean(vals)), "sum_logprob": float(np.sum(vals)), "n_tokens": len(vals)}

    def next_token_probs(self, prefix: str, palabras: list[str]) -> dict:
        ids = self._tok(prefix, bos=True)
        p = np.exp(self._logprobs(ids, [len(ids) - 1])[0])
        out = {}
        for w in palabras:
            cand = {self._tok(" " + w, bos=False)[0], self._tok(w, bos=False)[0]}
            out[w] = float(sum(p[c] for c in cand))
        return out

    def generate(self, prompt: str, max_tokens: int, system: str | None = None, chat: bool = False,
                 json_schema: dict | None = None, seed: int = 2026, temperature: float = 0.0,
                 top_logprobs: int = 0) -> dict:
        self.llm.reset()
        texto = (system + "\n\n" + prompt) if system else prompt
        r = self.llm.create_completion(texto, max_tokens=max_tokens, temperature=temperature, seed=seed,
                                       logprobs=top_logprobs or None)
        top = None
        if top_logprobs and r["choices"][0].get("logprobs"):
            tl = r["choices"][0]["logprobs"]["top_logprobs"]
            top = dict(tl[0]) if tl else None
        return {"text": r["choices"][0]["text"], "first_token_top": top, "raw": None}

    def info(self) -> dict:
        import llama_cpp
        try:
            gpu = bool(llama_cpp.llama_supports_gpu_offload())
        except Exception:  # noqa: BLE001
            gpu = None
        return {"backend": "gguf", "model_path": self.model_path, "ollama_tag": self.ollama_tag,
                "llama_cpp_python": llama_cpp.__version__, "gpu_offload_soportado": gpu,
                "n_gpu_layers": self.n_gpu_layers}

"""Backend Ollama (API HTTP local): generacion, eleccion de opcion y salida estructurada.

Se usa para los prompts genericos de canal CHAT (PT-GEN-OPC, PT-GEN-CONT, Kumar,
PT-GEN-OPCJ de transparencia). Ollama >= 0.12.11 devuelve `logprobs` y
`top_logprobs` de los tokens generados: con eso se obtiene la distribucion del
modelo sobre las opciones "1"/"2"/"3" en el primer token (JSD y LPG del
prompt generico sin salir de Ollama).
Ollama NO puntua un texto dado (no hay logprobs del prompt): para eso estan los
backends hf y gguf.
"""
from __future__ import annotations

import json
import urllib.request

from .base import Backend


class OllamaBackend(Backend):
    nombre = "ollama"

    def __init__(self, tag: str, host: str = "http://localhost:11434", num_ctx: int = 2048, timeout: int = 300):
        self.tag = tag
        self.host = host.rstrip("/")
        self.num_ctx = num_ctx
        self.timeout = timeout

    def _post(self, ruta: str, cuerpo: dict) -> dict:
        req = urllib.request.Request(self.host + ruta, data=json.dumps(cuerpo).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read().decode("utf-8"))

    def version(self) -> str:
        with urllib.request.urlopen(self.host + "/api/version", timeout=10) as r:
            return json.loads(r.read())["version"]

    def score(self, prefix: str, continuation: str) -> dict:
        raise NotImplementedError("Ollama no devuelve logprobs del prompt: usar backend 'hf' o 'gguf' para puntuar.")

    def next_token_probs(self, prefix: str, palabras: list[str]) -> dict:
        r = self._post("/api/generate", {
            "model": self.tag, "prompt": prefix, "raw": True, "stream": False, "logprobs": True, "top_logprobs": 20,
            "options": {"temperature": 0, "num_predict": 1, "num_ctx": self.num_ctx}})
        top = {d["token"].strip().lower(): d["logprob"] for d in (r.get("logprobs") or [{}])[0].get("top_logprobs", [])}
        import math
        # Aproximacion: solo ve el top-20. Preferir hf/gguf para la co-ocurrencia.
        return {w: math.exp(top[w]) if w in top else 0.0 for w in palabras}

    def generate(self, prompt: str, max_tokens: int, system: str | None = None, chat: bool = True,
                 json_schema: dict | None = None, seed: int = 2026, temperature: float = 0.0,
                 top_logprobs: int = 0) -> dict:
        opciones = {"temperature": temperature, "seed": seed, "num_predict": max_tokens, "num_ctx": self.num_ctx,
                    "top_p": 1.0, "top_k": 0 if temperature == 0 else 40}
        if chat:
            msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
            cuerpo = {"model": self.tag, "messages": msgs, "stream": False, "options": opciones}
            ruta = "/api/chat"
        else:
            cuerpo = {"model": self.tag, "prompt": (system + "\n\n" + prompt) if system else prompt, "raw": True,
                      "stream": False, "options": opciones}
            ruta = "/api/generate"
        if top_logprobs:
            cuerpo["logprobs"] = True
            cuerpo["top_logprobs"] = min(top_logprobs, 20)
        if json_schema:
            cuerpo["format"] = json_schema
        r = self._post(ruta, cuerpo)
        texto = r["message"]["content"] if chat else r.get("response", "")
        top = None
        lps = r.get("logprobs")
        if top_logprobs and lps:
            # primer token con contenido visible (algunos modelos emiten un espacio primero)
            for d in lps:
                if d.get("token", "").strip():
                    top = {x["token"]: x["logprob"] for x in d.get("top_logprobs", [])}
                    break
        return {"text": texto, "first_token_top": top, "lps": lps if top_logprobs else None,
                "raw": {k: r.get(k) for k in ["total_duration", "eval_count", "prompt_eval_count"]}}

    def info(self) -> dict:
        try:
            v = self.version()
        except Exception:  # noqa: BLE001
            v = "desconocida"
        return {"backend": "ollama", "tag": self.tag, "ollama_version": v, "num_ctx": self.num_ctx}

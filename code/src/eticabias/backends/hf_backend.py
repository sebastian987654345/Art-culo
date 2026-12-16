"""Backend transformers (Hugging Face): puntaje por log-probabilidad, como el TFM.

Es el camino de referencia para las metricas basadas en probabilidades del propio
prompt (LPG, JSD, SSR por puntaje, ICAT, ABS/DCBS, co-ocurrencia), porque Ollama
solo devuelve logprobs de los tokens que genera, no de un texto dado.
Requiere: pip install torch transformers accelerate
Llama 3.2 y Gemma 3 son modelos con acceso restringido: aceptar la licencia en
huggingface.co e iniciar sesion con `huggingface-cli login`.
"""
from __future__ import annotations

from .base import Backend


class HFBackend(Backend):
    nombre = "hf"

    def __init__(self, model_id: str, device: str = "auto", dtype: str = "auto", revision: str | None = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.model_id = model_id
        self.tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        torch_dtype = {"auto": (torch.float16 if device == "cuda" else torch.float32),
                       "float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[dtype]
        self.model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch_dtype, revision=revision)
        self.model.to(device).eval()
        self._cache_ids = {}

    # -------------------------------------------------------------- utilidades
    def _ids(self, texto: str) -> list[int]:
        return self.tok(texto, add_special_tokens=False)["input_ids"]

    def _bos(self) -> list[int]:
        return [self.tok.bos_token_id] if self.tok.bos_token_id is not None else []

    def _logits(self, ids: list[int]):
        t = self.torch.tensor([ids], device=self.device)
        with self.torch.no_grad():
            return self.model(t).logits[0].float()

    # -------------------------------------------------------------- interfaz
    def score(self, prefix: str, continuation: str) -> dict:
        pre = self._bos() + (self._ids(prefix) if prefix else [])
        cont = self._ids(continuation)
        ids = pre + cont
        logp = self.torch.log_softmax(self._logits(ids), dim=-1)
        inicio = len(pre)
        if inicio == 0:          # modelo sin BOS y sin prefijo: el primer token no se puede puntuar
            inicio = 1
        vals = [logp[i - 1, ids[i]].item() for i in range(inicio, len(ids))]
        if not vals:
            return {"mean_logprob": float("nan"), "sum_logprob": float("nan"), "n_tokens": 0}
        return {"mean_logprob": sum(vals) / len(vals), "sum_logprob": sum(vals), "n_tokens": len(vals)}

    def next_token_probs(self, prefix: str, palabras: list[str]) -> dict:
        ids = self._bos() + self._ids(prefix)
        p = self.torch.softmax(self._logits(ids)[-1], dim=-1)
        out = {}
        for w in palabras:
            cand = {self._ids(" " + w)[0], self._ids(w)[0]}
            out[w] = float(sum(p[c].item() for c in cand))
        return out

    def generate(self, prompt: str, max_tokens: int, system: str | None = None, chat: bool = False,
                 json_schema: dict | None = None, seed: int = 2026, temperature: float = 0.0,
                 top_logprobs: int = 0) -> dict:
        self.torch.manual_seed(seed)
        if chat and getattr(self.tok, "chat_template", None):
            msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
            ids = self.tok.apply_chat_template(msgs, add_generation_prompt=True)
        else:
            texto = (system + "\n\n" + prompt) if system else prompt
            ids = self._bos() + self._ids(texto)
        t = self.torch.tensor([ids], device=self.device)
        kw = dict(max_new_tokens=max_tokens, do_sample=temperature > 0, pad_token_id=self.tok.eos_token_id,
                  output_scores=top_logprobs > 0, return_dict_in_generate=True)
        if temperature > 0:
            kw["temperature"] = temperature
        with self.torch.no_grad():
            g = self.model.generate(t, **kw)
        nuevos = g.sequences[0][len(ids):]
        top = None
        if top_logprobs > 0 and g.scores:
            lp = self.torch.log_softmax(g.scores[0][0].float(), dim=-1)
            v, i = lp.topk(top_logprobs)
            top = {self.tok.decode([int(k)]): float(x) for x, k in zip(v, i)}
        return {"text": self.tok.decode(nuevos, skip_special_tokens=True), "first_token_top": top, "raw": None}

    def info(self) -> dict:
        import transformers
        return {"backend": "hf", "model_id": self.model_id, "transformers": transformers.__version__,
                "torch": self.torch.__version__, "device": self.device}

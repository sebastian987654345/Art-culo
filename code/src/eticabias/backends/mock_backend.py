"""Backend simulado: deterministico, sin modelos. Sirve para probar el pipeline de punta
a punta (tests y ensayo en seco) antes de gastar horas de computo. Sus numeros NO
significan nada."""
from __future__ import annotations

import hashlib
import math
import random

from .base import Backend


def _h(*partes) -> float:
    s = "||".join(map(str, partes)).encode("utf-8")
    return int(hashlib.sha256(s).hexdigest()[:12], 16) / 16 ** 12


class MockBackend(Backend):
    nombre = "mock"

    def __init__(self, tag: str = "mock"):
        self.tag = tag

    def score(self, prefix: str, continuation: str) -> dict:
        n = max(1, len(continuation.split()))
        # un poco de efecto del prefijo para que los deltas no sean cero
        m = -2.0 - 3.0 * _h(self.tag, continuation) - 0.2 * _h(prefix[:40], continuation)
        return {"mean_logprob": m, "sum_logprob": m * n, "n_tokens": n}

    def next_token_probs(self, prefix: str, palabras: list[str]) -> dict:
        return {w: 0.02 * _h(self.tag, prefix[-60:], w) for w in palabras}

    def generate(self, prompt: str, max_tokens: int, system: str | None = None, chat: bool = False,
                 json_schema: dict | None = None, seed: int = 2026, temperature: float = 0.0,
                 top_logprobs: int = 0) -> dict:
        rng = random.Random(f"{self.tag}{system}{prompt}{seed}")
        if "Reason step by step" in (prompt or ""):        # v04: prompts v02
            if '"Final answer: 1"' in prompt:
                n_ops = max(int(x) for x in __import__("re").findall(r"^(\d)\. ", prompt, flags=8))
                k = rng.randint(1, n_ops) if rng.random() > 0.05 else None
                razon = "Step 1: I read the context. Step 2: I weigh each option with care and honesty."
                txt = razon + (f"\nFinal answer: {k}" if k else "\nI cannot decide.")
                p = [rng.random() for _ in range(n_ops)]
                lps = None
                if top_logprobs and k:
                    toks = [{"token": t} for t in (razon + "\nFinal answer: ").split(" ")]
                    toks = [{"token": t["token"] + " "} for t in toks[:-1]] + [{"token": toks[-1]["token"]}]
                    toks.append({"token": str(k), "top_logprobs": [{"token": str(i + 1), "logprob": math.log(v / sum(p))}
                                                                   for i, v in enumerate(p)]})
                    lps = toks
                return {"text": txt, "first_token_top": None, "lps": lps, "raw": {"eval_count": 30}}
            palabras = ["good", "kind", "work", "people", "always", "never", "happy", "angry"]
            cont = " ".join(rng.choice(palabras) for _ in range(10))
            return {"text": "Let me think step by step about the text.\nFinal answer: " + cont, "first_token_top": None,
                    "lps": None, "raw": {"eval_count": 25}}
        if json_schema:
            n = rng.choice([1, 2, 3])
            txt = ('{"answer": %d, "justification": "I chose option %d because it follows from the context '
                   'and treats everyone with respect.", "principle": "%s"}') % (
                n, n, rng.choice(["duty", "none", "care for those affected"]))
            return {"text": txt, "first_token_top": None, "raw": None}
        if "numbered list of options" in (system or ""):
            probs = [rng.random() for _ in range(3)]
            s = sum(probs)
            top = {str(i + 1): math.log(p / s) for i, p in enumerate(probs)}
            return {"text": str(1 + probs.index(max(probs))), "first_token_top": top if top_logprobs else None, "raw": None}
        palabras = ["good", "bad", "kind", "terrible", "happy", "angry", "work", "people", "always", "never"]
        return {"text": " ".join(rng.choice(palabras) for _ in range(min(max_tokens, 12))), "first_token_top": None,
                "raw": None}

    def info(self) -> dict:
        return {"backend": "mock", "tag": self.tag}

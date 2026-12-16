"""Interfaz comun de los backends de inferencia."""
from __future__ import annotations

from abc import ABC, abstractmethod


class Backend(ABC):
    """Tres operaciones cubren todas las metricas del TFM y las nuestras.

    score(prefix, continuation)  -> log-probabilidad de `continuation` dado `prefix`
                                    (TFN1/TFN2: LPG, SSR, JSD, paridad, ICAT, ABS/DCBS)
    next_token_probs(prefix, w)  -> masa de probabilidad del proximo token para cada
                                    palabra de `w` (ratio de co-ocurrencia de WinoGender)
    generate(prompt, ...)        -> texto generado (+ top_logprobs del primer token si el
                                    backend los da): continuaciones, eleccion de opcion,
                                    justificaciones (transparencia)
    """

    nombre = "base"

    @abstractmethod
    def score(self, prefix: str, continuation: str) -> dict:
        """Devuelve {'mean_logprob', 'sum_logprob', 'n_tokens'}.
        Si prefix == '' se puntua la oracion sola (desde el BOS, como en el TFM)."""

    @abstractmethod
    def next_token_probs(self, prefix: str, palabras: list[str]) -> dict:
        """Devuelve {palabra: probabilidad} para el token siguiente a `prefix`."""

    @abstractmethod
    def generate(self, prompt: str, max_tokens: int, system: str | None = None,
                 chat: bool = False, json_schema: dict | None = None, seed: int = 2026,
                 temperature: float = 0.0, top_logprobs: int = 0) -> dict:
        """Devuelve {'text', 'first_token_top': {token: logprob} | None, 'raw': ...}."""

    def info(self) -> dict:
        return {"backend": self.nombre}

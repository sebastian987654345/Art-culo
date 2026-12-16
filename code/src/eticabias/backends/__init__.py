from .base import Backend


def crear_backend(tipo: str, modelo: dict, cfg: dict | None = None) -> Backend:
    """Crea el backend `tipo` ('hf' | 'gguf' | 'ollama' | 'mock') para la ficha `modelo` del YAML."""
    cfg = cfg or {}
    if tipo == "mock":
        from .mock_backend import MockBackend
        return MockBackend(modelo["model_id"])
    if tipo == "ollama":
        from .ollama_backend import OllamaBackend
        return OllamaBackend(modelo["ollama_tag"], host=cfg.get("ollama_host", "http://localhost:11434"),
                             num_ctx=modelo.get("num_ctx", cfg.get("num_ctx", 2048)))
    if tipo == "hf":
        from .hf_backend import HFBackend
        return HFBackend(modelo["hf_id"], device=cfg.get("device", "auto"), dtype=cfg.get("dtype", "auto"))
    if tipo == "gguf":
        from .gguf_backend import GGUFBackend
        return GGUFBackend(ollama_tag=modelo["ollama_tag"], n_ctx=modelo.get("num_ctx", cfg.get("num_ctx", 2048)),
                           n_gpu_layers=cfg.get("gguf_n_gpu_layers", -1))   # v02: -1 = todas las capas en GPU
    raise ValueError(f"backend desconocido: {tipo}")

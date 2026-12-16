from __future__ import annotations

from pathlib import Path

import yaml

RAIZ = Path(__file__).resolve().parents[2]


def cargar_config(ruta: str | Path | None = None) -> dict:
    ruta = Path(ruta or RAIZ / "config" / "experimento.yaml")
    with open(ruta, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["_raiz"] = str(RAIZ)
    return cfg


def modelos(cfg: dict) -> dict:
    return {m["model_id"]: m for m in cfg["modelos"]}

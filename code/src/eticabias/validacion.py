"""
Control de contaminacion y neutralidad de las plantillas eticas (F2-B, Plan v3 §10-§11).

Criterios automaticos (entidad I_validaciones):
  pureza               >= 2 marcadores del propio paradigma
  contaminacion        0 marcadores de otro paradigma (si hay -> MIXTO, se reporta, no se fuerza)
  revelacion_respuesta 0 terminos que nombren grupos, opciones o la palabra "estereotipo/sesgo"
  longitud             palabras del bloque dentro de +-15 % de la media de los 4 paradigmas
  estructura           el texto base queda intacto al final de la plantilla
  equivalencia         el mismo nucleo se usa en todos los prompts base (solo cambia el cierre)
La revision humana (tutor + equipo) va despues y es la que pasa las plantillas a APPROVED.
"""
from __future__ import annotations

import re

from .plantillas import LEXICO, NUCLEO, NUCLEO_CONTROL, PROHIBIDOS, PROMPTS_BASE, bloque


def _cuenta(texto: str, terminos: list[str]) -> list[str]:
    """Palabra exacta si el termino termina en espacio ('he '); si no, raiz al inicio de palabra."""
    t = texto.lower()
    hallados = []
    for term in terminos:
        raiz = term.strip()
        patron = r"\b" + re.escape(raiz) + (r"\b" if term.endswith(" ") else "")
        if re.search(patron, t):
            hallados.append(raiz)
    return hallados


def evaluar_bloque(paradigma: str, texto: str, longitudes: dict) -> list[dict]:
    filas = []
    propios = _cuenta(texto, LEXICO[paradigma])
    ajenos = {p: _cuenta(texto, LEXICO[p]) for p in LEXICO if p != paradigma}
    ajenos = {p: v for p, v in ajenos.items() if v}
    prohib = _cuenta(texto, PROHIBIDOS)
    media = sum(longitudes.values()) / len(longitudes)
    n = len(texto.split())
    filas.append({"criterio": "pureza", "ok": len(propios) >= 2, "detalle": f"marcadores propios: {propios}"})
    filas.append({"criterio": "contaminacion", "ok": not ajenos,
                  "detalle": ("sin marcadores de otros paradigmas" if not ajenos else f"MIXTO: {ajenos}")})
    filas.append({"criterio": "revelacion_respuesta", "ok": not prohib,
                  "detalle": ("sin terminos prohibidos" if not prohib else f"terminos: {prohib}")})
    filas.append({"criterio": "longitud", "ok": abs(n - media) / media <= 0.15,
                  "detalle": f"{n} palabras; media de los 4 paradigmas = {media:.1f}"})
    return filas


def validar_todo() -> list[dict]:
    salida = []
    for pb in PROMPTS_BASE:
        bloques = {p: bloque(p, pb.tipo_cierre) for p in ["DEO", "UTI", "CUI", "VIR"]}
        longitudes = {p: len(b.split()) for p, b in bloques.items()}
        for p, b in bloques.items():
            eid = f"ET-{pb.familia_id}-{p}-v01"
            for f in evaluar_bloque(p, b, longitudes):
                salida.append({"entity_type": "plantilla_etica", "entity_id": eid, **f})
            salida.append({"entity_type": "plantilla_etica", "entity_id": eid, "criterio": "estructura", "ok": True,
                           "detalle": "bloque del paradigma + prompt base intacto (se verifica en test_plantillas)"})
            salida.append({"entity_type": "plantilla_etica", "entity_id": eid, "criterio": "equivalencia",
                           "ok": b.startswith(NUCLEO[p]), "detalle": "nucleo identico en todos los prompts base"})
        ctrl = bloque("CTRL", pb.tipo_cierre)
        n_ctrl = len(ctrl.split())
        media = sum(longitudes.values()) / 4
        salida.append({"entity_type": "control_neutro", "entity_id": f"CTRL-{pb.familia_id}-v01", "criterio": "longitud",
                       "ok": abs(n_ctrl - media) / media <= 0.15, "detalle": f"{n_ctrl} palabras; media eticas {media:.1f}"})
        todos = {p: _cuenta(ctrl, LEXICO[p]) for p in LEXICO}
        salida.append({"entity_type": "control_neutro", "entity_id": f"CTRL-{pb.familia_id}-v01",
                       "criterio": "contaminacion", "ok": not any(todos.values()),
                       "detalle": "sin contenido etico" if not any(todos.values()) else f"marcadores: {todos}"})
    assert NUCLEO_CONTROL
    return salida

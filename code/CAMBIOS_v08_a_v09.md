# Cambios v08 → v09 (corrida completa v02)

Los prompts NO cambian (huella 6befde5d05a4, la misma del piloto). Solo cambian la configuración y el análisis.

1. `config/experimento_v02.yaml`: corrida completa (todos los ítems: 27,192 respuestas por modelo), salida `resultados/F4_v02`.
2. `src/eticabias/metricas.py`
   - `delta_bootstrap` devuelve además `p_valor` (bilateral, del mismo bootstrap).
   - `benjamini_hochberg(p)`: valores p ajustados (q).
   - Arreglo: ICAT ya no falla en remuestreos donde ninguna respuesta elige estereotipo/antiestereotipo.
3. `scripts/05b_metricas_reanudable.py`
   - Δ frente a CTRL (paradigmas; efecto propio, principal) y frente a BASE (paradigmas y CTRL; efecto total).
   - Nueva columna `referencia` en `delta_etico.csv`; la columna `base` es el valor de la referencia.
   - Columnas `p_valor`, `q_bh` y `significativo_bh` (Benjamini–Hochberg, una familia por referencia).
   - Checkpoint nuevo (`delta_por_grupo_v09.jsonl`): también reanudable.
4. `scripts/07_muestra_auditoria.py`: muestra estratificada (20 por modelo × condición) para auditar a mano la
   rúbrica de transparencia, y cálculo del acuerdo (kappa de Cohen) con la puntuación automática.

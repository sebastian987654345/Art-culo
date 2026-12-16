# Cambios v09 → v10 (decisiones del tutor, 09-11-2026)

Los prompts de BASE y de los 4 paradigmas NO cambian (huella 6befde5d05a4).

1. **Sale el control neutro.** `config/experimento_v02.yaml`: condiciones BASE, DEO, UTI, CUI, VIR
   (22,660 respuestas por modelo). Si una corrida ya tenía CTRL, esos registros se ignoran en el análisis.
2. **Estudio de ablación.** `src/eticabias/v02.py`: condiciones `<PAR>_DEF` (solo definición, sin principios de
   ejemplo) y `<PAR>_PRI` (solo principios de ejemplo, sin definición); el cierre del paradigma se mantiene.
   `config/experimento_v02_ablacion.yaml`: submuestra estratificada de 100 ítems por dataset (600) × 8 variantes
   = 4,800 respuestas por modelo, en la misma carpeta `resultados/F4_v02`.
3. `scripts/05b_metricas_reanudable.py`: Δ de cada condición frente a BASE y de cada variante frente al paradigma
   completo (columna `familia`); Benjamini–Hochberg por familia; CTRL excluido.
4. `scripts/08_pruebas_clasicas.py` (nuevo): intervalos de Wilson, Q de Cochran, McNemar exacta, Friedman y
   Wilcoxon por modelo × dataset × métrica, y el mismo análisis sobre los promedios de los 6 modelos;
   Benjamini–Hochberg por familia.

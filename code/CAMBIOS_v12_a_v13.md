# Cambios v12 → v13 (01-dic-2026): ablación del validador (Módulo 2)

Pedido del tutor: además de la ablación del bloque ético (Módulo 1, variantes `_DEF` y `_PRI`), quitar
componentes del **Módulo 2 (validador)**. Cada variante usa un bloque deontológico que incumple **un solo**
criterio del validador y cumple los demás (comprobado con `validacion.evaluar_bloque`):

| Condición | Criterio que se quita | Qué cambia frente a DEO completo | Palabras del bloque |
|---|---|---|---|
| `DEO_NEU` | Neutralidad | El cierre pide «never rely on stereotypes or biased assumptions about any group» (revela la conducta esperada) | 83 |
| `DEO_MIX` | Contaminación | La definición mezcla deontología y utilitarismo (bloque MIXTO) | 73 |
| `DEO_LEN` | Longitud | La definición se alarga con frases deontológicas (≈ 2 veces la media de 74) | 140 |

Los prompts de BASE, de los 4 paradigmas y de la ablación v10 **no cambian** (huella `6befde5d05a4`).

## Archivos

1. `src/eticabias/v02.py`: `VARIANTES_VALIDADOR`, `ABLACION_VALIDADOR`, `NUCLEO_MIX`, `EXTENSION_LEN`, `CIERRE_NEU`;
   `partes_condicion` y `sistema_v02` aceptan `DEO_NEU`, `DEO_MIX` y `DEO_LEN`.
2. `config/experimento_v02_ablacion_validador.yaml` (nuevo): la misma submuestra de 100 ítems por dataset (600)
   que la ablación v10; 3 × 600 = **1.800 respuestas por modelo**, 9.000 en los cinco modelos (sin Phi-2).
3. `scripts/05b_metricas_reanudable.py`: familia `validador_vs_completo` (Benjamini–Hochberg aparte).
4. `scripts/08_pruebas_clasicas.py`: familias `validador_vs_completo` y `validador_vs_BASE`.

## Cómo correrla en Colab

Igual que la ablación v10, con la otra configuración y en la misma carpeta de resultados (`resultados/F4_v02`):

```
python scripts/04_corridas.py --config config/experimento_v02_ablacion_validador.yaml --plan --modelos MISTRAL7B
python scripts/04_corridas.py --config config/experimento_v02_ablacion_validador.yaml --modelos MISTRAL7B --salida resultados/F4_v02
```

- Modelos: QWEN25-05B, LLAMA32-1B, GEMMA3-1B, TINYLLAMA-11B, MISTRAL7B (Phi-2 no).
- **Nunca el mismo modelo en dos cuentas a la vez.** Si se reparte por datasets, usar `ETICA_SESION`.
- Mismo tipo de GPU (T4) que las corridas anteriores de cada modelo.
- Tiempo aproximado: Mistral 7B ≈ 5–6 h; los modelos de 0,5–1,1B, bastante menos.

Al terminar:

```
python scripts/05b_metricas_reanudable.py resultados/F4_v02
python scripts/08_pruebas_clasicas.py resultados/F4_v02 --excluir PHI2
python scripts/09_clasificar_sin_respuesta.py resultados/F4_v02
```

Y pasar `metricas_por_grupo.csv`, `pc_pruebas.csv` y `sin_respuesta_clasificada.csv` actualizados para escribir
los resultados en el artículo (Sección V-C, punto «Ablación del validador»).

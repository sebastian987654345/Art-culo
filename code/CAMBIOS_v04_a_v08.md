# Cambios v08 (2026-11-08): correccion de lectura de digitos + reintento de v01

- Error encontrado en el piloto con Llama y confirmado en los crudos de v01 (Mistral, WG GEN-OPC: 5,590
  ERROR, todos "invalid literal for int() with base 10: '₂' / '³' / '¹'"): Ollama devuelve entre las
  alternativas del top-k tokens como '①', '₂' o '³'; str.isdigit() los acepta, int() falla y el item
  entero quedaba en ERROR aunque el modelo hubiera respondido bien. Es la causa de los ERROR persistentes
  de GEN-OPC en v01 (Mistral 7,043; probablemente Gemma 5,121).
  Correccion: solo se aceptan digitos ASCII 1-9 (tareas._probs_opciones y v02.probs_token_final), y en
  v02 un fallo al calcular probabilidades ya no anula la respuesta.
  No cambia ningun texto de prompt, muestra, modelo ni decodificacion: la huella de prompts v02 es la misma.
- config/experimento_v01_reintento.yaml: reintenta SOLO los ERROR de v01 (prompts por chat), sin llama-cpp.
- scripts/05b_metricas_reanudable.py: Paso 12 con barra de avance y guardado; recalcula los grupos cuyos
  ERROR se reintentaron.

# Cambios v03 del pipeline `etica-llm-bias` (2026-09-24)

Acumulativo: incluye todo lo de v02 (ver `CAMBIOS_v02.md`) mas lo siguiente. Motivo: correr la
bateria F4 con **un notebook por modelo**, posiblemente en sesiones paralelas (Colab/Kaggle), con
las plantillas tratadas como aprobadas (`--permitir-draft`) mientras se formaliza D1.
Ningun cambio toca plantillas, prompts, muestras, metricas ni la logica de las tareas.

| Archivo | Cambio | Efecto |
|---|---|---|
| `scripts/00c_congelar.py` | `--modelo X`: congelamiento por modelo en `resultados/congelamiento/F4_<X>.json`. Al crear, exige que prompts, muestras, codigo y config sean identicos a los ya congelados para los otros modelos. La columna `estado` de `plantillas_eticas_*.csv` se excluye de la huella (metadato de gobernanza, no estimulo). | Si el tutor aprueba despues sin cambiar textos, lo ya corrido sigue valido; si cambia un texto, `--verificar` falla. Verificado con pruebas. |
| `src/eticabias/ejecutor.py` | `entorno/<MODELO>.jsonl` registra ademas `estado_plantillas` (p. ej. `{"DRAFT": 44}`) y `permitir_draft` en cada arranque de modelo. | Trazabilidad: queda escrito que la bateria se corrio con plantillas en DRAFT. |
| `src/eticabias/almacen.py` | `emisiones/<MODELO>.csv` en vez de un `emisiones.csv` compartido. | Dos sesiones en paralelo no escriben el mismo archivo. |
| `scripts/05_metricas_y_delta.py` | Consolida `emisiones/*.csv` en `emisiones_consolidado.csv` y reporta kWh totales. | Ninguno sobre metricas de sesgo. |
| `scripts/04b_progreso.py` | `--modelos X` para ver solo un modelo. | Solo lectura. |
| `scripts/00d_longitud_contexto.py` | NUEVO. Tokeniza con el GGUF del modelo el texto mas largo de cada dataset x prompt x condicion (todas las instancias) + tokens a generar, y lo compara con `num_ctx`. | Detecta antes de correr si algun prompt se recortaria (TinyLlama y Phi-2 tienen 2K). |

Las 14 pruebas de `tests/test_pipeline.py` siguen pasando.

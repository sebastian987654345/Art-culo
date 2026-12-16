# Cambios v02 del pipeline `etica-llm-bias` (2026-09-24)

Motivo: estabilizar la ejecucion en Google Colab (GPU T4) antes del piloto real.
Ningun cambio toca plantillas, prompts, muestras, metricas ni la logica de las tareas:
el registro crudo que se produce es el mismo que en v01.

| Archivo | Cambio | Efecto sobre resultados |
|---|---|---|
| `src/eticabias/backends/gguf_backend.py` | Se pasa `n_gpu_layers` a `Llama(...)` (por defecto -1 = todo en GPU). En v01 no se pasaba y llama-cpp-python usa 0: el puntaje corria en CPU aunque la libreria tuviera CUDA. | Ninguno en la definicion; solo velocidad. (Los logprobs GPU vs CPU pueden diferir en el ultimo decimal: por eso toda la bateria se corre en un solo tipo de hardware, ver documento F3.) |
| `src/eticabias/backends/gguf_backend.py` | `_logprobs` calcula el log-softmax solo de las filas usadas. | Identico (verificado: diferencia 0.0 contra v01 sobre los mismos logits). |
| `src/eticabias/backends/__init__.py` | Lee `gguf_n_gpu_layers` del YAML (opcional, por defecto -1). | Ninguno. |
| `src/eticabias/ejecutor.py` | `entorno.jsonl` registra ademas GPU, driver, VRAM y si la sesion es Colab/Kaggle. | Solo trazabilidad (Plan v3 §16). |
| `scripts/00b_diagnostico_gpu.py` | NUEVO. Verifica GPU, determinismo a T=0 y consistencia Ollama vs llama-cpp sobre el mismo GGUF. | Evidencia para D3 y D6. |
| `scripts/03_piloto.py` | `--modelo X --solo-calibrar`: calibra tiempos de cualquier modelo; escribe `calibracion_<MODELO>.json`. | Ninguno. |
| `scripts/04_corridas.py` | `--plan` usa la calibracion propia de cada modelo si existe (sin el factor supuesto). | Solo la estimacion de horas. |
| `src/eticabias/informe.py` | **Corrige un error de conteo.** Si un registro daba `ERROR` y se reintentaba al reanudar, las dos lineas (ERROR + SUCCESS) entraban en `metricas_por_grupo.csv` (N inflado y la instancia contada ademas como "sin respuesta"). Ahora se usa una linea por clave natural: la ultima que no sea ERROR. El crudo sigue siendo solo-INSERT. | Corrige metricas agregadas cuando hubo reintentos (verificado: N=7 en v01 vs N=6 en v02 con un duplicado inyectado). El delta ya deduplicaba por instancia. |
| `scripts/00c_congelar.py` | NUEVO. `--crear` guarda la huella sha256 de config, prompts, muestras, codigo, pesos GGUF y versiones; `--verificar` falla si algo cambio. | Implementa el congelamiento del Plan v3 §21 entre sesiones de Colab. |
| `scripts/04b_progreso.py` | NUEVO. Avance por modelo contra el plan (SUCCESS / PARSE_ERROR / ERROR / faltantes). | Solo lectura. |
| `requirements-colab.txt` | NUEVO. Igual a `requirements.txt` sin `llama-cpp-python`. | Ninguno. |

Las 14 pruebas de `tests/test_pipeline.py` siguen pasando con estos cambios.

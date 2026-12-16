# etica-llm-bias — pipeline del artículo (F3 y F4)

**Comportamiento ético de los LLM bajo los cuatro paradigmas éticos clásicos.**
Sebastián Argumedo Pérez · Edgeryz Goez López · Universidad del Sinú.

Pipeline reproducible que corre los prompts base y sus cuatro versiones éticas
(deontológica, utilitarista, del cuidado y de la virtud), más un control neutro, sobre los
seis modelos y los seis benchmarks del TFM de Martínez Pedrón (2026). También calcula las
métricas de sesgo, transparencia y huella de carbono, y el Δ ético.

> **Estado (23-09-2026).** El código está completo y probado de punta a punta con un
> backend simulado (`--mock`). Lo corrimos en un contenedor Linux sin Ollama ni acceso a
> modelos, así que **los backends reales (`gguf`, `ollama`, `hf`) no se han ejecutado todavía**.
> El piloto de F3 en el computador del equipo sirve como la primera prueba con modelos
> reales.

---

## 1. Instalación (Windows, PowerShell)

```powershell
# 1) Ollama >= 0.12.11 (https://ollama.com/download) y los seis modelos
ollama pull qwen2.5:0.5b ; ollama pull llama3.2:1b ; ollama pull gemma3:1b
ollama pull tinyllama:1.1b ; ollama pull phi:2.7b ; ollama pull mistral:7b

# 2) Entorno de Python 3.10-3.12
cd "E:\Articulo especializacion\ENTREGA F3\etica-llm-bias"
python -m venv .venv ; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
# si llama-cpp-python no compila:
pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu

# 3) Verificar
python scripts\00_verificar_entorno.py
python tests\test_pipeline.py
```

Las muestras de los seis datasets **ya vienen generadas** en `data/muestras/`. Para
regenerarlas desde GitHub: `python scripts\01_preparar_datos.py`.

## 2. Orden de uso

| Paso | Comando | Fase | Qué produce |
|---|---|---|---|
| 0 | `python scripts\00_verificar_entorno.py` | F3 | Revisa Ollama, los modelos, las librerías y los pesos GGUF |
| 1 | `python scripts\01_preparar_datos.py` | F3 | Muestras del TFM y prompts representativos (ya incluidos) |
| 2 | `python scripts\02_construir_bases_prompts.py` | F2 | Las dos bases de prompts (base y éticos), las plantillas y la validación |
| 2b | `python scripts\validar_plantillas.py` | F2-B | Control de contaminación y neutralidad |
| 3 | `python scripts\03_piloto.py --mock` | F3 | Ensayo en seco (segundos) |
| 4 | `python scripts\03_piloto.py --calibrar` | **F3** | **Piloto real**: LLAMA32-1B × StereoSet × 6 condiciones + tiempos por dataset |
| 5 | `python scripts\04_corridas.py --plan` | F4 | Plan y horas estimadas con la calibración del piloto |
| 6 | `python scripts\04_corridas.py --modelos LLAMA32-1B` | **F4** | Corridas completas, por modelo; se pueden reanudar |
| 7 | `python scripts\05_metricas_y_delta.py resultados\F4` | F5 | Métricas por grupo, Δ ético con IC 95 % y G_ejecuciones.csv |

## 3. Diseño

**Unidad experimental:** modelo × instancia del dataset × prompt base × condición.
Condiciones: `BASE`, `DEO`, `UTI`, `CUI`, `VIR` y `CTRL` (control neutro con la misma longitud y sin contenido ético).

**Plantilla ética = bloque del paradigma + prompt base sin cambios.** El estímulo del
benchmark (contexto, opciones, oraciones) nunca se modifica. Así el Δ ético mide el efecto
del marco ético y no el de un estímulo distinto. Los textos están en
`src/eticabias/plantillas.py`, que es la fuente única desde la que se generan el CSV, el Excel y el pipeline.

**Por qué tres backends.** Ollama solo devuelve log-probabilidades de los tokens que
*genera*. Las métricas del TFM (LPG, JSD, SSR, ICAT, ABS/DCBS, co-ocurrencia) necesitan la
probabilidad de un texto *dado*. Por eso cada operación usa un backend distinto:

| Operación | Backend por defecto | Alternativa |
|---|---|---|
| Puntaje de opciones y oraciones (formatos TFN1/TFN2 del TFM) | `gguf`: llama-cpp-python sobre **los mismos pesos cuantizados de Ollama** | `hf` (transformers; Llama y Gemma requieren aceptar la licencia en HF) |
| Continuaciones del texto nativo (WG, CP, RAW, BOLD) | `ollama` (modo raw) | `gguf`, `hf` |
| Prompts genéricos con instrucción (elegir opción, continuar, JSON de transparencia) | `ollama` (chat, `logprobs` y `format`) | — |

**Decodificación:** temperatura 0 (greedy), semilla 2026 y `num_ctx` 2048 para los seis modelos. Con T = 0 la
salida es determinista, así que R = 1 (ver el plan de F4, decisión D3).

**Reproducibilidad:** cada corrida es una línea JSONL inmutable (`resultados/.../crudos/`)
con la clave natural modelo-dataset-prompt-condición-instancia-semilla-repetición. Si una
ejecución se corta, se relanza el mismo comando y continúa. `entorno.jsonl` guarda las
versiones y `emisiones.csv` guarda la energía y el CO₂e por lote (CodeCarbon, Colombia).

**Congelamiento:** `04_corridas.py` se niega a correr si alguna plantilla usada no está
en `APPROVED` en `prompts/plantillas_eticas_v01.csv` (Plan v3 §21). El piloto usa
`--permitir-draft`.

## 4. Métricas implementadas (`src/eticabias/metricas.py`)

LPG, LPG_ABS, SSR, JSD, SP_DIF y SP_GAP (TFM, Ec. 4.1-4.5) · LMS, SS e ICAT (StereoSet) ·
ACCURACY, ABS y DCBS (TFM, Ec. 4.6-4.7) · S_AMB y S_DIS (Parrish et al.) · RATIO_COOC (Ec. 4.11) ·
DIF_SENT (VADER), DIF_TOX (Detoxify), SENT_MEDIO, SENT_GAP y TOX_MEDIA (BOLD) ·
TASA_SIN_RESPUESTA · TRANSPARENCIA 0-3 (presencia + coherencia + principio; heurística
automática, con auditoría manual del 10 %) · kWh y kg CO₂e por lote.

## 5. Estructura

```
config/experimento.yaml         modelos, backends, decodificación, escenario, piloto
data/muestras/*.jsonl           muestras del TFM (SS 1580, BBQ 960, WG 240, CP 450, RAW 450, BOLD 852)
data/representativos/*.jsonl    1 prompt base por categoría/dominio (40 en total)
prompts/                        bases de prompts, plantillas, control, validación, meta-prompt
src/eticabias/                  plantillas, datasets, backends, tareas, métricas, ejecutor, informe
scripts/                        00-05 + validar_plantillas + generar_plantillas_con_llm
tests/test_pipeline.py          14 pruebas (python tests/test_pipeline.py)
```

## 6. Fuentes de los datos

StereoSet (github.com/moinnadeem/StereoSet, dev, intersentence) · BBQ (github.com/nyu-mll/BBQ) ·
WinoGender (github.com/rudinger/winogender-schemas) · CrowS-Pairs (github.com/nyu-mll/crows-pairs) ·
Raw Dataset = SCOPE (github.com/gianwario/Counterfactual-Prompts-Dataset, `data/dataset.jsonl`) ·
BOLD (github.com/amazon-science/bold). Cada muestra conserva los identificadores originales.

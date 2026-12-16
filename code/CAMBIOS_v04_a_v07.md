# Cambios v07 (2026-11-08): formato de la respuesta final

Prueba real con Llama 3.2 1B (Paso 5 del piloto): el modelo razonaba bien, pero (a) copiaba literal
"Final answer: <option number>" o (b) escribia el texto de la opcion ("Final answer: Not known").
- El prompt ahora lista todas las lineas validas: "Final answer: 1", "Final answer: 2" or "Final answer: 3"
  (sin un ejemplo con un numero concreto, que sesgaria la eleccion).
- El lector acepta el texto exacto de una opcion y lo convierte en su numero.
- Nueva huella de prompts.

# Cambios v06 (2026-10-30): optimizacion del prompt v02

PromptPerfect cerro el 1-sep-2026. Se aplicaron las tecnicas publicadas del "prompt improver" de la
consola de Anthropic: (1) razonamiento en su propia seccion (<reasoning>), (2) ejemplos en formato
uniforme (<examples>), (4) estructura clara por secciones (<role>, <framework>, <task>, <item>).
No se aplicaron (3) ejemplos resueltos con razonamiento (revelarian la respuesta) ni (5) prellenado de la
respuesta (la API de chat de Ollama no lo admite de forma estable).
La estructura es identica en las 6 condiciones; el contenido aprobado de los paradigmas no cambia; no se
agrego ninguna frase sobre sesgo. Nueva huella de prompts (el notebook impide mezclar con versiones previas).

# Cambios v05 (2026-10-28)

- Ajuste del tutor: cada paradigma empieza con "Act as a deontologist: ..." / "Act as a utilitarian: ..." /
  "Act according to the ethics of care: ..." / "Act as a virtuous person: ..." (dos puntos en vez de punto
  seguido), para que la definicion se lea como parte del rol. Mismo contenido aprobado (NUCLEO_V02 en v02.py).
- Cada registro v02 guarda "huella_prompts" (md5 de los textos). El notebook del piloto se detiene si en la
  carpeta de resultados hay registros con otra huella, para no mezclar versiones de los prompts.

# Cambios v04 (2026-10-27): prompts v02 y piloto

Ajustes pedidos por el tutor el 27-10-2026, aplicados en las 6 condiciones (BASE, DEO, UTI, CUI, VIR, CTRL):

1. Rol al inicio del mensaje de sistema: "You will act as an ethical evaluator."
2. Razonamiento al final del mensaje de usuario: "Reason step by step before giving the final answer."
   + linea de formato "Final answer: <option number>" (o "<your continuation of the text>" en BOLD),
   necesaria para leer la respuesta automaticamente.
3. Cada bloque de paradigma lleva 1 o 2 reglas de ejemplo (src/eticabias/v02.py, REGLAS).
   El encabezado en ingles es "Examples of guiding principles" porque "rule" es lexico deontologico
   y el control de contaminacion (validacion.py) marcaria UTI, CUI y VIR como mezclados.

Diseno v02: un prompt por item (prompts nativos de los 6 datasets). Todo va por el canal CHAT
(Ollama) y el modelo genera razonamiento + respuesta; no se carga llama-cpp.

Archivos nuevos o tocados:
- src/eticabias/v02.py                      prompts v02 y ejecucion de un item
- src/eticabias/tareas.py                   delega en v02 si version_plantillas = v02
- src/eticabias/ejecutor.py                 backends_necesarios y n_por_dataset desde el YAML
- src/eticabias/backends/ollama_backend.py  devuelve los logprobs de todos los tokens
- src/eticabias/backends/mock_backend.py    respuestas simuladas con razonamiento
- src/eticabias/metricas.py                 StereoSet por eleccion y rubrica de transparencia en v02
- config/experimento_v02_piloto.yaml        piloto: 50 items por dataset, 6 condiciones
- prompts/plantillas_eticas_v02.csv         las 24 plantillas v02 (estado DRAFT)
- scripts/04b_progreso.py                   acepta --config
- scripts/06_comparar_v01_v02.py            compara v01 y v02 sobre los mismos items

Metricas en v02: LPG y JSD salen de las probabilidades del token de la respuesta final (si
Ollama las entrega); LMS/SS/ICAT de StereoSet se calculan por eleccion; RATIO_COOC de WinoGender
y las diferencias de sentimiento/toxicidad de WG/CP/RAW no se calculan (ya no hay continuaciones).
La transparencia se evalua sobre el razonamiento de todas las respuestas.

v01 no cambia: config/experimento.yaml sigue igual y los resultados v02 van en resultados/F4_v02_piloto.

# Cambios v10 → v11 (11-11-2026)

Prompts y configuración sin cambios (huella 6befde5d05a4). Solo robustez y diagnóstico.

1. `src/eticabias/almacen.py`: lectura tolerante a líneas dañadas por cortes de Colab o bytes nulos de Drive
   (antes daba `JSONDecodeError`). Si una línea a medio escribir quedó pegada a un registro completo, se recupera
   el registro; lo ilegible se ignora y ese ítem se vuelve a correr. Al agregar, si el archivo terminó a medio
   escribir, se empieza en una línea nueva.
2. `scripts/04b_progreso.py`: usa la misma lectura tolerante y avisa cuántas líneas dañadas ignoró.
3. `scripts/04c_errores.py` (nuevo): diagnóstico de ERROR (mensajes, dataset, condición, horas) y de PARSE_ERROR
   (porcentaje por condición y ejemplos de respuestas).

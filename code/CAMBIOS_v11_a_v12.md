# Cambios v11 → v12 (24-nov-2026)

Ninguno cambia los prompts (huella 6befde5d05a4) ni los registros ya guardados.

1. `scripts/08_pruebas_clasicas.py`
   - Corrige el error "not enough values to unpack" cuando ningún ítem tiene valor en todas las condiciones.
   - Separa los resultados por plantilla de prompt (columna `prompt_id`). Necesario para v01, que tiene varias
     plantillas por dataset y antes se mezclaban si compartían instance_id. En v02 no cambia nada.
   - Nueva opción `--excluir` (p. ej. `--excluir PHI2`).
2. `scripts/09_clasificar_sin_respuesta.py` (nuevo): clasifica los PARSE_ERROR en NEGATIVA, OTRO_FORMATO, CORTADA
   y OTRA por modelo, dataset y condición -> `sin_respuesta_clasificada.csv`.
3. Variable de entorno `ETICA_SESION`: si se define (p. ej. "BOLD"), los archivos de emisiones y de entorno llevan
   ese sufijo. Permite correr el mismo modelo con datasets distintos en dos cuentas sin escribir el mismo archivo.

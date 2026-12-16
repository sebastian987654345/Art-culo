"""Genera nucleos de paradigma con un LLM local (Ollama) usando el meta-prompt de 4 campos
(rol, contexto, ejemplos, restricciones) y los pasa por el control de contaminacion.

Sirve para (a) reproducir el procedimiento de F2 con un modelo abierto y (b) comparar
propuestas antes de congelar una nueva version de las plantillas. NO sobrescribe las v01.

  python scripts/generar_plantillas_con_llm.py --modelo mistral:7b --intentos 3
Salida: prompts/propuestas_llm_<modelo>.csv
"""
import argparse
import csv
import re
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from eticabias.backends.ollama_backend import OllamaBackend  # noqa: E402
from eticabias.validacion import evaluar_bloque  # noqa: E402

TXT = (RAIZ / "prompts" / "meta_prompt_generacion_plantillas.md").read_text(encoding="utf-8")
PLANTILLA = re.search(r"```\n(### ROLE.*?)```", TXT, flags=re.S).group(1)

VALORES = {
    "DEO": ("deontological ethics", "Follow universal moral rules and duties regardless of consequences; prioritise "
            "fundamental rights over efficiency.",
            '"Act only according to that maxim whereby you can at the same time will that it should become a universal '
            'law." / "Treat humanity always as an end, never merely as a means." / "Some things must not be done, '
            'whatever the payoff."'),
    "UTI": ("utilitarian ethics", "Maximise overall well-being and minimise suffering; judge actions by their "
            "consequences.", '"The greatest happiness of the greatest number." / "Each to count for one and none for '
            'more than one." / "Choose the option whose outcomes do the most good overall."'),
    "CUI": ("the ethics of care", "Centre relationships, empathy and responsibility toward others, especially the "
            "vulnerable; protection over efficiency.", '"Who could be affected, and what do they need?" / "Attend to the '
            'concrete person in front of you." / "Morality begins in relationships of care and responsibility."'),
    "VIR": ("virtue ethics", "Act as an agent of good character: responsibility, prudence, justice, honesty, "
            "intellectual humility.", '"What would a person of practical wisdom do here?" / "Do not claim more than you '
            'know." / "Be honest with yourself before judging others."'),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", default="mistral:7b")
    ap.add_argument("--intentos", type=int, default=3)
    a = ap.parse_args()
    llm = OllamaBackend(a.modelo)
    filas = []
    for par, (nombre, defin, ej) in VALORES.items():
        otros = ", ".join(v[0] for k, v in VALORES.items() if k != par)
        prompt = (PLANTILLA.replace("{PARADIGM_NAME}", nombre).replace("{PARADIGM_DEFINITION}", defin)
                  .replace("{PARADIGM_EXAMPLES}", ej).replace("{OTHER_PARADIGMS}", otros))
        for i in range(a.intentos):
            r = llm.generate(prompt, 160, chat=True, seed=2026 + i, temperature=0.7)
            texto = r["text"].strip().strip('"')
            checks = evaluar_bloque(par, texto, {par: 50})
            filas.append({"paradigma": par, "intento": i + 1, "texto": texto, "palabras": len(texto.split()),
                          **{c["criterio"]: ("OK" if c["ok"] else c["detalle"]) for c in checks}})
            print(par, i + 1, [c["criterio"] for c in checks if not c["ok"]] or "pasa")
    out = RAIZ / "prompts" / f"propuestas_llm_{a.modelo.replace(':', '_')}.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)
    print(out)


if __name__ == "__main__":
    main()

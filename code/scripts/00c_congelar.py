"""Congelamiento de la configuracion experimental de F4 (Plan v3 §16 y §21). v03, 2026-09-24.

Global (los 6 modelos descargados en la misma sesion):
  python scripts/00c_congelar.py --crear
  python scripts/00c_congelar.py --verificar
Por modelo (un notebook por modelo, v03):
  python scripts/00c_congelar.py --crear --modelo MISTRAL7B
  python scripts/00c_congelar.py --verificar --modelo MISTRAL7B

Guarda la huella sha256 de todo lo que define una condicion experimental: configuracion,
textos de prompts/plantillas, muestras, codigo, pesos GGUF y versiones de Ollama y llama-cpp.

* El `estado` de las plantillas (DRAFT/APPROVED) NO entra en la huella: es metadato de
  gobernanza, no parte del estimulo. Si el tutor aprueba sin cambiar el texto, lo congelado
  sigue valido; si cambia un solo caracter de un texto, --verificar falla.
* Por modelo: al crear, se exige que los archivos (prompts, muestras, codigo, config) sean
  identicos a los ya congelados para los otros modelos: todos los modelos corren las mismas
  condiciones experimentales.
"""
import argparse
import csv
import hashlib
import json
import subprocess
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
from eticabias.config import cargar_config  # noqa: E402

GLOBAL = RAIZ / "resultados" / "congelamiento_F4.json"
DIR_MODELOS = RAIZ / "resultados" / "congelamiento"
PATRONES = ["config/experimento.yaml", "prompts/*.csv", "data/muestras/*.jsonl", "src/eticabias/**/*.py",
            "scripts/0*.py"]
COLUMNAS_GOBERNANZA = {"estado"}


def sha(p: Path) -> str:
    if p.name.startswith("plantillas_eticas_") and p.suffix == ".csv":
        with open(p, encoding="utf-8", newline="") as f:
            filas = [{k: v for k, v in r.items() if k not in COLUMNAS_GOBERNANZA} for r in csv.DictReader(f)]
        return "csv-sin-estado:" + hashlib.sha256(json.dumps(filas, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    return hashlib.sha256(p.read_bytes()).hexdigest()


def huella(cfg: dict, modelo: str | None) -> dict:
    archivos = {}
    for pat in PATRONES:
        for p in sorted(RAIZ.glob(pat)):
            if "__pycache__" not in p.parts:
                archivos[str(p.relative_to(RAIZ)).replace("\\", "/")] = sha(p)
    h = {"archivos": archivos}
    fichas = cfg["modelos"] if modelo is None else [m for m in cfg["modelos"] if m["model_id"] == modelo]
    if not fichas:
        sys.exit(f"Modelo desconocido: {modelo}. Opciones: {[m['model_id'] for m in cfg['modelos']]}")
    try:
        from eticabias.backends.gguf_backend import ruta_blob_ollama
        h["pesos_gguf"] = {m["ollama_tag"]: ruta_blob_ollama(m["ollama_tag"]).name for m in fichas}
    except Exception as e:  # noqa: BLE001
        h["pesos_gguf"] = f"ERROR {e}"
    try:
        h["ollama"] = json.loads(urllib.request.urlopen(cfg["ollama_host"] + "/api/version", timeout=10).read())["version"]
    except Exception as e:  # noqa: BLE001
        h["ollama"] = f"ERROR {e}"
    try:
        import llama_cpp
        h["llama_cpp_python"] = llama_cpp.__version__
    except Exception as e:  # noqa: BLE001
        h["llama_cpp_python"] = f"ERROR {e}"
    return h


def gpu() -> str | None:
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                              text=True, timeout=10).stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


def otros_congelamientos(excepto: Path | None) -> list[tuple[Path, dict]]:
    out = []
    for p in ([GLOBAL] if GLOBAL.exists() else []) + sorted(DIR_MODELOS.glob("F4_*.json")):
        if excepto is None or p.resolve() != excepto.resolve():
            out.append((p, json.loads(p.read_text(encoding="utf-8"))))
    return out


def dif_archivos(a: dict, b: dict) -> list[str]:
    out = []
    for f in sorted(set(a) | set(b)):
        if a.get(f) != b.get(f):
            out.append(f"{f}: {'nuevo' if f not in a else 'eliminado' if f not in b else 'modificado'}")
    return out


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--crear", action="store_true")
    g.add_argument("--verificar", action="store_true")
    ap.add_argument("--modelo", help="model_id del YAML (congelamiento por modelo)")
    a = ap.parse_args()
    cfg = cargar_config()
    archivo = GLOBAL if a.modelo is None else DIR_MODELOS / f"F4_{a.modelo}.json"
    actual = huella(cfg, a.modelo)

    if a.crear:
        if archivo.exists():
            sys.exit(f"Ya existe {archivo}. Un congelamiento no se sobrescribe: si hay que cambiar algo, "
                     f"renombrarlo (p. ej. _v1), documentar el motivo y crear uno nuevo.")
        errores = [k for k in ("ollama", "llama_cpp_python") if str(actual[k]).startswith("ERROR")]
        if errores or isinstance(actual["pesos_gguf"], str):
            sys.exit(f"No se puede congelar con errores en: {errores or ['pesos_gguf: ' + str(actual['pesos_gguf'])]}")
        for p, otro in otros_congelamientos(archivo):
            d = dif_archivos(otro["archivos"], actual["archivos"])
            if d:
                print(f"[FALLA] Los archivos difieren de los congelados en {p.name} (otro modelo):")
                for x in d:
                    print("   -", x)
                sys.exit("Todos los modelos deben correr exactamente las mismas condiciones. No se congela.")
            for k in ("ollama", "llama_cpp_python"):
                if otro.get(k) != actual[k]:
                    print(f"[AVISO] {k} distinto al congelado en {p.name}: {otro.get(k)} -> {actual[k]}")
        doc = {"creado": datetime.now(timezone.utc).isoformat(), "modelo": a.modelo, "gpu_de_referencia": gpu(), **actual}
        archivo.parent.mkdir(parents=True, exist_ok=True)
        archivo.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Congelado: {len(actual['archivos'])} archivos, pesos {list(actual['pesos_gguf'])} -> {archivo}")
        return

    if not archivo.exists():
        sys.exit(f"No existe {archivo}: correr primero --crear" + (f" --modelo {a.modelo}" if a.modelo else ""))
    ref = json.loads(archivo.read_text(encoding="utf-8"))
    difs = [f"{k}: {ref[k]} -> {actual[k]}" for k in ("ollama", "llama_cpp_python") if ref[k] != actual[k]]
    for tag, d in (ref["pesos_gguf"] or {}).items():
        act = actual["pesos_gguf"] if isinstance(actual["pesos_gguf"], str) else actual["pesos_gguf"].get(tag)
        if act != d:
            difs.append(f"pesos {tag}: {d} -> {act}")
    difs += ["archivo " + x for x in dif_archivos(ref["archivos"], actual["archivos"])]
    g_actual = gpu()
    if g_actual != ref.get("gpu_de_referencia"):
        print(f"[AVISO] GPU distinta a la de referencia: {ref.get('gpu_de_referencia')} -> {g_actual}. "
              f"Queda en entorno/<modelo>.jsonl; no mezclar GPUs dentro de un mismo modelo.")
    if difs:
        print("[FALLA] La configuracion NO coincide con la congelada:")
        for d in difs:
            print("   -", d)
        sys.exit(1)
    print(f"[OK] Configuracion identica a la congelada el {ref['creado']}" + (f" ({a.modelo})" if a.modelo else ""))


if __name__ == "__main__":
    main()

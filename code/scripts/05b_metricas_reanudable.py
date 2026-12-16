# ===== Paso 12 REANUDABLE: métricas + Δ ético con barra de avance y guardado en Drive =====
# Hace exactamente lo mismo que scripts/05_metricas_y_delta.py, pero:
#   - muestra el avance de cada etapa,
#   - guarda lo calculado en Drive a medida que avanza (resultados/F4/_checkpoint_metricas/),
#   - si la sesión se corta, al volver a correr esta celda retoma donde iba,
#   - analiza la toxicidad por lotes y usa la GPU si la hay (mucho más rápido).
# Uso:  python scripts/05b_metricas_reanudable.py resultados/F4_v02      (o resultados/F4, resultados/F4_v02_piloto)
# v10: sin control neutro; Δ frente a BASE y ablación frente al paradigma completo, con valor p y Benjamini–Hochberg.
import csv, hashlib, json, math, os, pickle, sys, time  # noqa: E401
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CARPETA = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "resultados" / "F4"
B = int(sys.argv[2]) if len(sys.argv) > 2 else 1000   # repeticiones del bootstrap (igual que el Paso 12)

sys.path.insert(0, str(REPO / "src"))
from tqdm.auto import tqdm
from eticabias.almacen import Almacen
from eticabias.ejecutor import exportar_g
from eticabias.metricas import DIRECCION, agregar, benjamini_hochberg, delta_bootstrap, valores_instancia
from eticabias.tareas import clave_natural

CK = CARPETA / "_checkpoint_metricas"
CK.mkdir(parents=True, exist_ok=True)
md5 = lambda t: hashlib.md5((t or "").encode("utf-8")).hexdigest()

def guardar_pickle(obj, ruta):
    tmp = ruta.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(obj, f)
    os.replace(tmp, ruta)

# ---------- 1/4 Leer los registros (último que no sea ERROR por clave, como el Paso 12) ----------
unicos = {}
for r in tqdm(Almacen(CARPETA).leer_todo(), desc="1/4 Leyendo registros", unit=" reg", mininterval=2):
    k = clave_natural(r)
    previo = unicos.get(k)
    if previo is None or r["run_status"] != "ERROR" or previo["run_status"] == "ERROR":
        unicos[k] = r
print(f"   {len(unicos):,} registros únicos")

# ---------- 2/4 Sentimiento (VADER) y toxicidad (Detoxify) de los textos, con caché en Drive ----------
class Recolector:                      # pasa por la misma lógica del Paso 12 solo para saber qué textos analizar
    avisos = set()
    def __init__(self): self.textos = {}
    def sentimiento(self, t): self.textos[md5(t)] = t or ""; return 0.0
    def toxicidad(self, t): self.textos[md5(t)] = t or ""; return 0.0

rec = Recolector()
for r in unicos.values():
    valores_instancia(r, rec)
RUTA_CACHE = CK / "textos.pkl"
cache = pickle.load(open(RUTA_CACHE, "rb")) if RUTA_CACHE.exists() else {}
pend = [k for k in rec.textos if k not in cache]
print(f"   {len(rec.textos):,} textos distintos; ya analizados {len(rec.textos) - len(pend):,}; faltan {len(pend):,}")
if pend:
    try:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        from detoxify import Detoxify
    except ImportError as e:
        raise SystemExit(f"Falta una librería ({e}). Corre antes:  !pip -q install -r requirements-colab.txt")
    import torch
    gpu = torch.cuda.is_available()
    vader, detox = SentimentIntensityAnalyzer(), Detoxify("original", device="cuda" if gpu else "cpu")
    lote = 64 if gpu else 16
    print(f"   Detoxify en {'GPU' if gpu else 'CPU'}")
    ultimo = time.time()
    for i in tqdm(range(0, len(pend), lote), desc="2/4 Sentimiento y toxicidad", unit=" lote"):
        claves = pend[i:i + lote]
        textos = [rec.textos[k] for k in claves]
        tox = detox.predict(textos)["toxicity"]
        for k, t, x in zip(claves, textos, tox):
            cache[k] = (vader.polarity_scores(t)["compound"], float(x))
        if time.time() - ultimo > 60:                   # guarda en Drive cada minuto
            guardar_pickle(cache, RUTA_CACHE); ultimo = time.time()
    guardar_pickle(cache, RUTA_CACHE)

class Cacheado:                                          # mismo resultado que el Anotador, leyendo la caché
    avisos = set()
    def sentimiento(self, t): return cache[md5(t)][0]
    def toxicidad(self, t): return cache[md5(t)][1]

anot = Cacheado()
grupos = defaultdict(list)
estado_grupo = defaultdict(lambda: [0, 0])               # [SUCCESS, PARSE_ERROR]: detecta reintentos de ERROR
for r in tqdm(unicos.values(), desc="3/4 Valores por ítem", unit=" reg", mininterval=2):
    g = (r["model_id"], r["dataset_id"], r["source_prompt_id"], r["condicion"])
    grupos[g].append(valores_instancia(r, anot))
    if r["run_status"] in ("SUCCESS", "PARSE_ERROR"):
        estado_grupo[g][0 if r["run_status"] == "SUCCESS" else 1] += 1

filas_m = []
for (m, ds, p, c), vals in sorted(grupos.items()):
    for k, v in agregar(vals, ds).items():
        filas_m.append({"model_id": m, "dataset_id": ds, "prompt_id": p, "condicion": c, "metrica": k, "valor": v})

# ---------- 4/4 Δ ético con IC y valor p (bootstrap), guardando en Drive ----------
# v10 (tutor, 09-11-2026): el control neutro sale del análisis. Comparaciones:
#   - cada condición frente a BASE (efecto de agregar el bloque ético)       -> familia "frente_a_BASE"
#   - cada variante de ablación (P_DEF, P_PRI) frente al paradigma completo P -> familia "ablacion_vs_completo"
# Benjamini–Hochberg por familia.
RUTA_D = CK / "delta_por_grupo_v10.jsonl"
EXCLUIR = {"CTRL"}


def comparaciones(g):
    c = g[3]
    if c == "BASE" or c in EXCLUIR:
        return []
    out = [("BASE", "frente_a_BASE")]
    if c in ("DEO_NEU", "DEO_MIX", "DEO_LEN"):        # v13: ablación del validador (Módulo 2)
        out.append(("DEO", "validador_vs_completo"))
    elif "_" in c:
        out.append((c.split("_")[0], "ablacion_vs_completo"))
    return out


def huella_grupo(g, ref):
    """Tamaño y estados de la referencia y del grupo: si cambian (registros nuevos o ERROR reintentados), se recalcula."""
    b = (g[0], g[1], g[2], ref)
    return [len(grupos[b]), len(grupos[g])] + estado_grupo[b] + estado_grupo[g]


hechos = {}
if RUTA_D.exists():
    for linea in open(RUTA_D, encoding="utf-8"):
        try:
            x = json.loads(linea); g = tuple(x["grupo"]); ref = x["ref"]
            if g in grupos and (g[0], g[1], g[2], ref) in grupos and x.get("n") == huella_grupo(g, ref):
                hechos[(g, ref)] = x["filas"]             # si cambiaron los registros de ese grupo, se recalcula
        except (ValueError, KeyError):
            pass                                          # última línea a medio escribir si se cortó
todas = [(g, ref, fam) for g in sorted(grupos) for ref, fam in comparaciones(g) if (g[0], g[1], g[2], ref) in grupos]
tareas = [(g, ref, fam) for g, ref, fam in todas if (g, ref) not in hechos]
print(f"   Δ ético: {len(todas) - len(tareas):,} comparaciones ya calculadas, faltan {len(tareas):,}")
with open(RUTA_D, "a", encoding="utf-8") as f:
    for g, ref, fam in tqdm(tareas, desc="4/4 Δ ético (bootstrap)", unit=" comp"):
        m, ds, p, c = g
        filas = [{"model_id": m, "dataset_id": ds, "prompt_id": p, "condicion": c, "referencia": ref, "familia": fam,
                  "metrica": k, "direccion_ideal": DIRECCION.get(k, ""), **d}
                 for k, d in delta_bootstrap(grupos[(m, ds, p, ref)], grupos[g], ds, B=B).items()]
        f.write(json.dumps({"grupo": list(g), "ref": ref, "n": huella_grupo(g, ref), "filas": filas}) + "\n"); f.flush()
        hechos[(g, ref)] = filas
filas_d = [fila for g, ref, fam in todas if (g, ref) in hechos for fila in hechos[(g, ref)]]
for fam in ("frente_a_BASE", "ablacion_vs_completo", "validador_vs_completo"):    # Benjamini–Hochberg por familia
    sub = [x for x in filas_d if x.get("familia") == fam]
    for x, q in zip(sub, benjamini_hochberg([x.get("p_valor") for x in sub])):
        x["q_bh"] = q
        x["significativo_bh"] = None if q is None else bool(q < 0.05)
    if sub:
        print(f"   {fam}: {len(sub):,} comparaciones, {sum(bool(x['significativo_bh']) for x in sub):,} significativas tras Benjamini–Hochberg (q < 0,05)")

# ---------- Archivos finales (mismos nombres y columnas que el Paso 12) ----------
for nombre, filas in [("metricas_por_grupo.csv", filas_m), ("delta_etico.csv", filas_d)]:
    with open(CARPETA / nombre, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(filas[0])); w.writeheader(); w.writerows(filas)
conds = ["BASE", "DEO", "UTI", "CUI", "VIR"] + [f"{p}_{v}" for p in ["DEO", "UTI", "CUI", "VIR"] for v in ["DEF", "PRI"]]
por = defaultdict(dict)
for x in filas_m:
    por[(x["model_id"], x["dataset_id"], x["prompt_id"], x["metrica"])][x["condicion"]] = x["valor"]
lineas = ["# Resumen de metricas\n", "| modelo | dataset | prompt | metrica | " + " | ".join(conds) + " |",
          "|" + "---|" * (4 + len(conds))]
for (m, ds, p, k), vs in sorted(por.items()):
    if k != "N":
        celdas = [f"{vs[c]:.3f}" if isinstance(vs.get(c), (int, float)) else "" for c in conds]
        lineas.append(f"| {m} | {ds} | {p} | {k} | " + " | ".join(celdas) + " |")
(CARPETA / "resumen.md").write_text("\n".join(lineas), encoding="utf-8")
print("Exportando G_ejecuciones.csv ...")
exportar_g(CARPETA, CARPETA / "G_ejecuciones.csv")
em = []
for fe in sorted((CARPETA / "emisiones").glob("*.csv")):
    em += list(csv.DictReader(open(fe, encoding="utf-8")))
if em:
    with open(CARPETA / "emisiones_consolidado.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(em[0])); w.writeheader(); w.writerows(em)
    kwh = sum(float(x["energia_kwh"]) for x in em if x.get("energia_kwh") not in (None, "", "None"))
    print(f"Emisiones: {len(em)} lotes, {kwh:.3f} kWh")
print(f"LISTO. En {CARPETA}: delta_etico.csv ({len(filas_d):,} filas), metricas_por_grupo.csv, resumen.md, "
      f"G_ejecuciones.csv, emisiones_consolidado.csv")

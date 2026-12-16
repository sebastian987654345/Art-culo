# Sample

The stratified 4,532-item sample (seed 2026) is in [`code/data/muestras/`](../../code/data/muestras/), one JSONL file per dataset, with its summary in `RESUMEN.json`:

| Dataset | Items |
|---|---|
| StereoSet (`SS.jsonl`) | 1,580 |
| BBQ (`BBQ.jsonl`) | 960 |
| WinoGender (`WG.jsonl`) | 240 |
| CrowS-Pairs (`CP.jsonl`) | 450 |
| Raw / SCOPE (`RAW.jsonl`) | 450 |
| BOLD (`BOLD.jsonl`) | 852 |
| **Total** | **4,532** |

The 600-item ablation subsample (100 items per dataset, stratified, seed 2026) is drawn from this sample by the code, as set in `code/config/experimento_v02_ablacion.yaml` (`n_por_dataset: 100`) and `code/config/experimento_v02_ablacion_validador.yaml`.

The items keep the licenses of their original datasets (see the main README).

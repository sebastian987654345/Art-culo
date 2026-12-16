# Response logs

One row per answer. Fields include `run_id`, `model_id`, `dataset_id`, `instance_id`, `condicion`, `seed`, `temperature`, `top_p`, `max_tokens`, `timestamp_inicio`, `respuesta_texto` (reasoning and final answer), `respuesta_json` (log-probabilities), `run_status` and `duracion_ms`. The sha256 digests of the model weights are in `../environment/model_digests.json`.

| Folder / file | Content | Answers |
|---|---|---|
| `validator_ablation/` | Ablation of the validator: DEO_NEU, DEO_MIX and DEO_LEN on the 600-item subsample, five models (one gzip-compressed JSONL per model and dataset) | 9,000 |
| `G_ejecuciones.csv.gz` | Main run (BASE, DEO, UTI, CUI, VIR on 4,532 items, six models) and ablation of the ethical block (8 variants on the 600-item subsample, five models) | 135,960 + 24,000 |

Read a file with: `python -c "import gzip,json; rows=[json.loads(l) for l in gzip.open('validator_ablation/MISTRAL7B__SS.jsonl.gz')]"`

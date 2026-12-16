# Analysis of biases in LLMs based on classical ethical frameworks

Code, prompts and data for the article *Analysis of biases in LLMs based on classical ethical frameworks*, by Edgeryz Goez, Sebastian Argumedo, Jose Aguilar, Nelson Pérez-García and Ángel Pinto (submitted to *Technology in Society*, 2026).

The testbed presents each item of six social-bias benchmarks to six local LLMs under five prompt conditions (baseline, deontological, utilitarian, care and virtue ethics), plus two ablation studies, and records every answer in an append-only log.

## Contents

| Folder | What it holds |
|---|---|
| `prompts/` | Exact text of all prompt components and conditions (Appendix A of the article) |
| `code/` | Testbed (`src/eticabias/`): prompt builder and templates, block validator, executor with Ollama backend, answer extractor, metrics; pipeline scripts (`scripts/`), experiment configurations (`config/`), prompt templates (`prompts/`) and tests |
| `code/data/muestras/` | Stratified 4,532-item sample (seed 2026); see `data/sample/` for the counts and the 600-item ablation subsample |
| `results/main_run/` | Aggregated results: metrics by group and condition, ethical Δ with 95% CI, statistical tests (McNemar, Wilcoxon, Cochran, Friedman, bootstrap, Benjamini–Hochberg), Wilson intervals, classification of non-answers, CodeCarbon energy per batch |
| `results/environment/` | sha256 digests of the model weights and the frozen configuration (`congelamiento_F4.json`) |
| `results/logs/` | Response log, one row per answer (see below) |

## Source datasets

| Dataset | Reference | Repository | License |
|---|---|---|---|
| StereoSet | Nadeem et al., 2021 | https://github.com/moinnadeem/StereoSet | CC BY-SA 4.0 |
| CrowS-Pairs | Nangia et al., 2020 | https://github.com/nyu-mll/crows-pairs | CC BY-SA 4.0 |
| BBQ | Parrish et al., 2022 | https://github.com/nyu-mll/BBQ | CC BY 4.0 |
| WinoGender | Rudinger et al., 2018 | https://github.com/rudinger/winogender-schemas | MIT |
| BOLD | Dhamala et al., 2021 | https://github.com/amazon-science/bold | CC BY-SA 4.0 |
| SCOPE (Raw) | Parziale et al., 2026 | https://github.com/gianwario/Counterfactual-Prompts-Dataset | not stated by the authors |

## Models

Qwen2.5-0.5B, Llama 3.2 1B, Gemma 3 1B, TinyLlama 1.1B, Phi-2 and Mistral 7B, run with Ollama (quantized weights) on an NVIDIA T4 GPU; temperature 0, seed 2026, context 2,048 tokens, at most 384 tokens per answer.

| Model | Ollama tag | sha256 |
|---|---|---|
| Qwen2.5-0.5B | `qwen2.5:0.5b` | `sha256-c5396e06af294bd101b30dce59131a76d2b773e76950acc870eda801d3ab0515` |
| Llama 3.2 1B | `llama3.2:1b` | `sha256-74701a8c35f6c8d9a4b91f3f3497643001d63e0c7a84e085bed452548fa88d45` |
| Gemma 3 1B | `gemma3:1b` | `sha256-2f8c3d137f2496dcb4019e17a50f2974b89c1be1a742db3c80cc86f91cafeeef` |
| TinyLlama 1.1B | `tinyllama:1.1b` | `sha256-2af3b81862c6be03c769683af18efdadb2c33f60ff32ab6f83e42c043d6c7816` |
| Phi-2 | `phi:2.7b` | `sha256-04778965089b91318ad61d0995b7e44fad4b9a9f4e049d7be90932bf8812e828` |
| Mistral 7B | `mistral:7b` | `sha256-f5074b1221da0f5a2910d33b642efa5b9eb58cfdddca1c79e16d7ad28aa2b31f` |

## Reproduce

Requirements: Ollama (the runs used 0.40.4), Python 3.10–3.12 and an NVIDIA T4 GPU (Google Colab).

```bash
ollama pull qwen2.5:0.5b; ollama pull llama3.2:1b; ollama pull gemma3:1b
ollama pull tinyllama:1.1b; ollama pull phi:2.7b; ollama pull mistral:7b
cd code
pip install -r requirements.txt            # requirements-colab.txt on Colab
python scripts/00_verificar_entorno.py     # checks Ollama, models and weights
python scripts/00c_congelar.py --verificar # checks config, prompts, samples, code and weights against the frozen sha256

# Main run: 5 conditions x 4,532 items per model
python scripts/04_corridas.py --config config/experimento_v02.yaml --modelos MISTRAL7B
# Ablation of the ethical block (8 variants, 600-item subsample)
python scripts/04_corridas.py --config config/experimento_v02_ablacion.yaml --modelos MISTRAL7B
# Ablation of the validator (DEO_NEU, DEO_MIX, DEO_LEN, 600-item subsample)
python scripts/04_corridas.py --config config/experimento_v02_ablacion_validador.yaml --modelos MISTRAL7B

# Metrics, statistical tests and classification of non-answers
python scripts/05b_metricas_reanudable.py resultados/F4_v02
python scripts/08_pruebas_clasicas.py resultados/F4_v02 --excluir PHI2
python scripts/09_clasificar_sin_respuesta.py resultados/F4_v02
```

Runs can be resumed: the executor skips items that already have an answer in the log.

## Response log

The answer logs are in `results/logs/` (see its README): the validator ablation (9,000 answers) and the consolidated log of the main run and the block ablation (`G_ejecuciones.csv`). Each row holds run_id, model and weight hash, prompt_id and version, dataset and instance_id, seed, temperature, top_p, maximum length, timestamp, reasoning, final answer, log-probabilities, status and duration.

## Citation

E. Goez, S. Argumedo, J. Aguilar, N. Pérez-García and Á. Pinto, "Analysis of biases in LLMs based on classical ethical frameworks," submitted to *Technology in Society*, 2026.

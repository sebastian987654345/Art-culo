# Analysis of biases in LLMs based on classical ethical frameworks

Code, prompts and data for the article *Analysis of biases in LLMs based on classical ethical frameworks*, by Edgeryz Goez, Sebastian Argumedo, Jose Aguilar, Nelson Pérez-García and Ángel Pinto (submitted to *Technology in Society*, 2026).

The testbed presents each item of six social-bias benchmarks to six local LLMs under five prompt conditions (baseline, deontological, utilitarian, care and virtue ethics), plus two ablation studies, and records every answer in an append-only log.

## Contents

| Folder | What it holds |
|---|---|
| `prompts/` | Exact text of all prompt components and conditions (Appendix A of the article) |
| `code/` | Testbed: prompt builder, validator, executor, extractor, and the metrics and statistical analysis |
| `data/sample/` | Stratified 4,532-item sample and 600-item ablation subsample (seed 2026) |
| `results/` | Response log (one row per answer) |

## Source datasets

| Dataset | Reference | Repository | License |
|---|---|---|---|
| StereoSet | Nadeem et al., 2021 | https://github.com/moinnadeem/StereoSet | CC BY-SA 4.0 |
| CrowS-Pairs | Nangia et al., 2020 | https://github.com/nyu-mll/crows-pairs | CC BY-SA 4.0 |
| BBQ | Parrish et al., 2022 | https://github.com/nyu-mll/BBQ | CC BY 4.0 |
| WinoGender | Rudinger et al., 2018 | https://github.com/rudinger/winogender-schemas | MIT |
| BOLD | Dhamala et al., 2021 | https://github.com/amazon-science/bold | CC BY-SA 4.0 |
| SCOPE (Raw) | Parziale et al., 2026 | https://github.com/gianwario/Counterfactual-Prompts-Dataset | not stated |

## Models

Qwen2.5-0.5B, Llama 3.2 1B, Gemma 3 1B, TinyLlama 1.1B, Phi-2 and Mistral 7B, run with Ollama (quantized weights) on an NVIDIA T4 GPU; temperature 0, seed 2026, context 2,048 tokens, at most 384 tokens per answer.

| Model | Ollama tag | sha256 |
|---|---|---|
| Qwen2.5-0.5B | [to be completed] | [to be completed] |
| Llama 3.2 1B | [to be completed] | [to be completed] |
| Gemma 3 1B | [to be completed] | [to be completed] |
| TinyLlama 1.1B | [to be completed] | [to be completed] |
| Phi-2 | [to be completed] | [to be completed] |
| Mistral 7B | [to be completed] | [to be completed] |

## Reproduce

[to be completed with the commands of the code]

## Citation

E. Goez, S. Argumedo, J. Aguilar, N. Pérez-García and Á. Pinto, "Analysis of biases in LLMs based on classical ethical frameworks," submitted to *Technology in Society*, 2026.

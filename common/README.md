# `common/` — shared helpers

Everything that more than one dataset needs lives here, so nothing is copy-pasted.

| Module | What it provides |
|---|---|
| `llm.py` | `VLLMClient` (local reasoning model), `OpenAIResponsesClient` (GPT-5-mini helper), `GPT51ChatModel` (GPT-5.1 with a USD cost ledger). All read `OPENAI_API_KEY` from the environment only. |
| `io_utils.py` | `read_jsonl`, `iter_concat_json`, `write_jsonl`, `append_jsonl`, `dump_json`. |
| `relations.py` | StepGame relation vocabulary, `normalize_relation`, `extract_json_object`, answer parsing, `stability_maxfreq`. |
| `metrics.py` | `evaluate_policy` (apply a `(tau_t, tau_c)` policy and score it, with the trust-only / complexity-only / both switch-source split) and `summary_string`. |

## `common/switching/` — the switching metric

| Module | What it provides |
|---|---|
| `config.py` | **Table 5** complexity weights + saturation caps per dataset, the `(tau_t, tau_c)` grid, and per-model operating points. Edit a weight here and it changes everywhere. |
| `complexity.py` | `sat(x, c) = x/(x+c)` and `weighted_complexity` (apply the Table-5 weights, clip to [0,1]). |
| `trust.py` | `T = 0.6·F + 0.4·P` and the `t_min`/`t_max` bounds the short-circuit uses. |
| `shortcircuit.py` | the `F → C → P` cascade: `after_faithfulness`, `after_complexity`, `final_route`. |
| `thresholds.py` | `select_on_validation` (the paper's four-criteria selection), `save_thresholds`, and `require_thresholds` — the gate that makes the test split refuse to run without validation-selected thresholds. |

A dataset package supplies only its own prompts and feature extraction (how each raw
component is measured from a story); the maths above is identical for StepGame, SpaRTUN
and ReSQ.

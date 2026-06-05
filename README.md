# Spatial Reasoning via Modality Switching Between Language and Symbolic Representation

This repository contains the code for our work on **adaptive modality selection for
spatial reasoning**.

---

## Repository layout

```
final_code/
├── common/                  shared, dataset-agnostic helpers (NO duplication)
│   ├── llm.py               vLLM + OpenAI clients with token/cost logging
│   ├── io_utils.py          jsonl / concatenated-json readers + writers
│   ├── relations.py         relation vocab, normalisation, JSON extraction
│   ├── metrics.py           switching-policy evaluation + summaries
│   └── switching/           the switching metric
│       ├── config.py        Table-5 complexity weights + caps; per-model thresholds
│       ├── complexity.py    sat(x,c) + weighted aggregation of C
│       ├── trust.py         T = 0.6F + 0.4P
│       ├── shortcircuit.py  the F → C → P cascade
│       └── thresholds.py    validation grid-search + the test-time gate
│
├── stepgame/
│   ├── switching/           ONE runner for every model (run_switching.py)
│   ├── grid_experiments/    grid / relation-extraction / mode runners
│   └── shared/              LLM clients + prompt builders for the grid modes
│
├── spartun/
│   ├── switching/           SpaRTUN switching runner (runner.py) + analysis
│   └── grid_experiments/    grid construction, relation extraction, QA runners
│
├── resq/
│   └── grid_experiments/    ReSQ end-to-end pipeline (resq_md.py) + test_resq.json
│
├── requirements.txt
└── README.md (this file)
```

Each dataset folder has its own `README.md` with exact commands.

---

## Datasets

We do **not** redistribute the datasets. Download them from the original releases and
point the runners at them (via `--data` / `--input` or the environment variables noted in
each dataset README).

| Dataset  | Source |
|----------|--------|
| StepGame | `correct_clean` split from <https://github.com/Fangjun-Li/SpatialLM-StepGame/tree/main/data/correct_clean> |
| SpaRTUN  | <https://github.com/HLR/SpaRTUN> |
| ReSQ     | <https://github.com/HLR/SpaRTUN> (ReSQ is released alongside SpaRTUN) |

Please cite the dataset paper when you use any of these:

```bibtex
@inproceedings{mirzaee-kordjamshidi-2022-transfer,
    title     = "Transfer Learning with Synthetic Corpora for Spatial Role Labeling and Reasoning",
    author    = "Mirzaee, Roshanak  and Kordjamshidi, Parisa",
    booktitle = "Proceedings of the 2022 Conference on Empirical Methods in Natural Language Processing",
    month     = dec,
    year      = "2022",
    address   = "Abu Dhabi, United Arab Emirates",
    publisher = "Association for Computational Linguistics",
    url       = "https://aclanthology.org/2022.emnlp-main.413",
    pages     = "6148--6165",
}
```

---

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Configuration (environment variables)

| Variable          | Used for | Default |
|-------------------|----------|---------|
| `OPENAI_API_KEY`  | GPT-5-mini helper calls (paraphrase / hard-language / coref) and GPT-5.1 reasoning | *(required for those calls)* |
| `VLLM_BASE_URL`   | local reasoning model endpoint (OpenAI-compatible vLLM) | `http://localhost:8016/v1` |
| `VLLM_MODEL`      | served model id | per `--model` |
| `STEPGAME_REPORTS`| `:`-separated StepGame report files (alternative to `--data`) | — |
| `STEPGAME_SAMPLES`| `:`-separated raw StepGame sample files (for question text) | — |

**No API keys are stored in the source.** They are read from the environment only.

## Quickstart — the switching experiment

```bash
# 1) Tune thresholds on the validation split (this SAVES thresholds.json):
python -m stepgame.switching.run_switching --model qwen8b --split val \
    --data /path/to/stepgame_reports.jsonl --out-dir runs/qwen8b

# 2) Evaluate on the test split. This REQUIRES the validation thresholds and
#    runs with the short-circuit cascade for efficiency:
python -m stepgame.switching.run_switching --model qwen8b --split test \
    --data /path/to/stepgame_reports.jsonl --out-dir runs/qwen8b

# (or do both in order with --split all)
```

SpaRTUN follows the same protocol:

```bash
python -m spartun.switching.runner --input /path/to/spartun_switch_input.json \
    --split all --out-dir runs/spartun
```

See [`stepgame/README.md`](stepgame/README.md) and [`spartun/README.md`](spartun/README.md)
for the full list of models, flags, and the grid experiments.

---

## Reproducibility notes

* **Thresholds are never hard-coded for the main models.** They are selected on validation
  and the test split is gated on them. Smaller-model operating points reported in the paper
  (`(0.85, 0.45)` for Qwen3-8B/14B, `(0.75, 0.30)` for Llama-3.1-8B) live in
  `common/switching/config.py` and `stepgame/switching/models.py`.
* **The short-circuit changes cost, not accuracy.** It only skips a signal once the route is
  already determined, so the routing decision (and therefore accuracy) is identical to the
  full computation; only token/time cost drops.
* **Complexity weights are the single source of truth** in `common/switching/config.py`
  (paper Table 5). StepGame and SpaRTUN differ only in those weights and the saturation caps.
* Auxiliary grid/analysis scripts read their input/output locations from constants near the
  top of each file (or from environment variables where noted); set them to your paths.

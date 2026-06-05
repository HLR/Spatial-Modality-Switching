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
| SpaRTUN & ReSQ | <https://github.com/HLR/SpaRTUN> |


```

---

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Configuration (environment variables)

| Variable          | Used for |
|-------------------|----------|
| `OPENAI_API_KEY`  | GPT-5-mini helper calls and GPT-5.1 reasoning |
| `VLLM_BASE_URL`   | local reasoning model endpoint (OpenAI-compatible vLLM) | 
| `VLLM_MODEL`      | served model id |
| `STEPGAME_REPORTS`| `:`-separated StepGame report files (alternative to `--data`) |
| `STEPGAME_SAMPLES`| `:`-separated raw StepGame sample files (for question text) | 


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

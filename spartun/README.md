# SpaRTUN experiments

SpaRTUN is a spatial-reasoning benchmark with richer spatial language, logical
quantifiers, mixed topological/directional (RCC8) relations, and coreference. Data:
<https://github.com/HLR/SpaRTUN> (cite Mirzaee & Kordjamshidi, 2022 — see the top-level
README).

```
spartun/
├── switching/
│   ├── runner.py         switching runner + CLI (val tunes thresholds, test is gated)
│   └── analysis.py       threshold-selection / cost / correlation analysis
└── grid_experiments/
    ├── relation_extraction/  extract relations from stories → cor2ef_*.json
    ├── gridfix/              grid construction package (FG pruned grid + prompts);
    │                         imported as `gridfix.*` by the QA runners
    ├── grid_qa_runners/      pruned & full grid QA (model-agnostic --model CLI)
    ├── text_qa_runner/       text-only / triples-only / text+relations QA
    └── cos_runners/          Chain-of-Symbol QA
```

## How the switching core is shared

The switching maths is **not** duplicated — `runner.py` imports it from
[`common/switching/`](../common/switching/):

| Piece | Source of truth | Value |
|---|---|---|
| Trust formula | `common/switching/trust.py` | `T = 0.6·F + 0.4·P` |
| Complexity weights (Table 5) | `common/switching/config.py` (`SPARTUN`) | `SB .11 / SD 0 / CL .11 / HL .33 / DB 0 / EL .11 / CF .33` |
| Saturation caps | `common/switching/config.py` | `SB c=3, CL c=3, EL c=10` |
| Routing rule | `common/switching/shortcircuit.py` | keep text iff `T ≥ tau_t AND C < tau_c` |
| Short-circuit | `common/switching/shortcircuit.py` | skip the Q2 paraphrase wave once F (or F+C) fixes the route |
| Threshold selection | `common/switching/thresholds.py` | the paper's 4-criteria grid search on validation |

Two non-paper heuristics that were in the old code have been **removed** to match the
paper: the `k_hop ≥ 4` forced switch and the complexity calibration-scale multiplier
(which was already `1.0`).

## Running the switching experiment

```bash
# val tunes + SAVES thresholds; test is gated on them and runs with the short-circuit
python -m spartun.switching.runner --input cor2ef_<model>.json --split all --out-dir runs/spartun

# or separately:
python -m spartun.switching.runner --input cor2ef_<model>.json --split val  --out-dir runs/spartun
python -m spartun.switching.runner --input cor2ef_<model>.json --split test --out-dir runs/spartun
```

Validation uses the first `--val-frac` (default 0.2) of contexts with the **full** pipeline
(every signal computed, so the grid-search is valid); the test split uses the rest **with
the short-circuit on**, at the validation-selected thresholds. The test split refuses to run
without `thresholds.json` (or explicit `--tau-t/--tau-c`).

### Useful environment variables

* `VLLM_MODEL`, `VLLM_BASE_URL`, `VLLM_ENABLE_THINKING` — local reasoning model config.
* `OPENAI_API_KEY` — GPT-5-mini auxiliary signals (paraphrase / hard-language / coref).
* `SWITCH_GPT_AS_LLAMA=1` — **self-signal mode**: route the auxiliary calls back through the
  reasoning model so Q1, Q2 and Q3 all run on `VLLM_MODEL` with no external API.
* `SWITCH_Q3_CACHE=<path>` — reuse complexity from a prior trust file (skips the Q3 call).

## Grid experiments (end-to-end)

1. **Relation extraction** — `relation_extraction/extract_relations_pipeline.py` →
   `cor2ef_all_173_<model>.json`.
2. **Grid QA** — `grid_qa_runners/run_pruned_grid.py` / `run_full_grid.py`
   (`--model --input cor2ef_*.json --output ...`).
3. **Text / triples QA** — `text_qa_runner/run_text_triples_qa.py`.
4. **(optional) CoS** — `cos_runners/run_cos.py`.

Grid scripts take input/output locations from flags or constants at the top of each file.

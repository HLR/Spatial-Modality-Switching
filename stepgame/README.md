# StepGame experiments

StepGame is a multi-hop spatial-reasoning benchmark of controlled relation chains with
distractor sentences. We use the **`correct_clean`** split from
<https://github.com/Fangjun-Li/SpatialLM-StepGame/tree/main/data/correct_clean>
(cite Mirzaee & Kordjamshidi, 2022 — see the top-level README).

```
stepgame/
├── switching/            adaptive trust+complexity switching — ONE runner for all models
│   ├── run_switching.py  CLI entry point  (replaces the 5 old per-model drivers)
│   ├── models.py         per-model config table (vLLM id, token caps, thresholds)
│   ├── prompts.py        the switching prompts (verbatim)
│   ├── pipeline.py       per-instance F / C / P pipeline with the short-circuit cascade
│   ├── data.py           data loading + stratified validation/test split
│   └── analysis/         accuracy/cost tables, plots, ablations, correlations
├── grid_experiments/     grid / relation / mode runners
│   ├── run_phase1_5k.py   line-by-line extraction -> grid -> 4 reasoning modes (the grid pipeline)
│   ├── run_fullgrid_unified_only.py / run_coords_modes.py / run_totcot_4000.py
│   └── zeroshot_baseline/ relation-extraction 0-shot single-call baselines
└── shared/               grid_pipeline.py (core vLLM client + prompts + extraction + grid solver),
                          gpt51_lm.py (GPT-5.1 shim), sentence_to_relation.py (regex GT)
```

## Switching experiment

The five near-identical `run_switchstep_<model>.py` drivers are gone; pick a model with
`--model` instead. The dataset-agnostic switching maths lives in
[`common/switching/`](../common/switching/); this package only adds StepGame's prompts,
feature extraction, and data loading.

```bash
# validation: run the full pipeline, grid-search + SAVE thresholds (thresholds.json)
python -m stepgame.switching.run_switching --model qwen8b --split val \
    --data reports.jsonl --samples raw_samples.jsonl --out-dir runs/qwen8b

# test: gated on the validation thresholds, runs with the short-circuit cascade
python -m stepgame.switching.run_switching --model qwen8b --split test \
    --data reports.jsonl --out-dir runs/qwen8b

# both at once, or a 5-record smoke test:
python -m stepgame.switching.run_switching --model qwen8b --split all  --data reports.jsonl --out-dir runs/qwen8b
python -m stepgame.switching.run_switching --model qwen8b --split smoke --data reports.jsonl --out-dir runs/qwen8b
```

Models: `qwen8b`, `qwen14b`, `qwen32b`, `llama8b`, `llama70b`, `gpt51`. Validation tunes
`(tau_t, tau_c)`; the test split **will not run** without them (pass `--tau-t/--tau-c` to
override). Outputs land in `--out-dir`: `validation_results.jsonl`, `test_results.jsonl`,
`thresholds.json`, `validation_sweep.json`, `test_summary.json`, `sample_manifest.json`.

**Complexity weights** (paper Table 5, StepGame row): `SB .20 / SD .15 / CL .20 / HL .25 /
DB .10 / EL .10 / CF 0`, caps `SB c=5, CL c=5, EL c=6`. Defined once in
[`common/switching/config.py`](../common/switching/config.py).

### Input format

A "report" record is a pre-gridded StepGame instance carrying `meta.dataset_id`,
`meta.k_hop`, the story (`story` or `story_sentences`), the ground-truth relation, and a
grid-solver result (`reasoning_modes.grid_unified.correct`). The runner samples 125 records
per hop (1–10), splits a stratified validation set, and recovers the question text from raw
sample files when needed (`--samples` / `STEPGAME_SAMPLES`).

## Grid experiments

`shared/grid_pipeline.py` is the core LM module: it owns the OpenAI-compatible vLLM client,
the thread-safe `lm2` model object, every reasoning-mode prompt builder, and the
line-by-line `extract_relations_with_sources`. Mode scripts do `import grid_pipeline as rq`
and use `rq.lm2`. Swap models with `VLLM_MODEL`; swap to GPT-5.1 by assigning
`rq.lm2 = gpt51_lm.GPT51ChatModel()`. `shared/sentence_to_relation.py` is the regex ground
truth used by the F1 / extraction-quality comparisons.

Grid/analysis scripts take their input/output locations from constants near the top of each
file — set them to your paths before running.

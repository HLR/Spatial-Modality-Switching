# StepGame experiments

StepGame is a multi-hop spatial-reasoning benchmark of controlled relation chains with
distractor sentences. We use the **`correct_clean`** split from
<https://github.com/Fangjun-Li/SpatialLM-StepGame/tree/main/data/correct_clean> .

```
stepgame/
├── switching/            
│   ├── run_switching.py  main runner
│   ├── models.py         
│   ├── prompts.py      
│   ├── pipeline.py       
│   ├── data.py           
│   └── analysis/         analysis files
├── grid_experiments/     grid runners
│   ├── run_phase1.py   relation extraction
│   ├── run_fullgrid_unified_only.py / run_coords_modes.py / run_totcot.py
└── shared/               grid_pipeline.py
```

## Switching experiment

```bash
# validation: run the full pipeline, grid-search + SAVE thresholds (thresholds.json)
python -m stepgame.switching.run_switching --model qwen8b --split val \
    --data reports.jsonl --samples raw_samples.jsonl --out-dir runs/qwen8b

# test: gated on the validation thresholds, runs with the short-circuit cascade
python -m stepgame.switching.run_switching --model qwen8b --split test \
    --data reports.jsonl --out-dir runs/qwen8b


```




## Grid experiments

`shared/grid_pipeline.py` is the core LM module: it owns the OpenAI-compatible vLLM client,
every reasoning-mode prompt builder, and the
line-by-line `extract_relations_with_sources`.


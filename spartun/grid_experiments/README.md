# SpaRTUN grid experiments

Grid-based reasoning pipeline. Serve a model with vLLM and set `VLLM_MODEL` / `VLLM_BASE_URL`,
then run (paths are relative to this folder):

```bash
# 1) extract relation triples from the stories
python relation_extraction/extract_relations_pipeline.py \
    --input stories.json --output relations.json --model <served-model>

# 2) answer with a grid (pruned; use run_full_grid.py for the full grid)
python grid_qa_runners/run_pruned_grid.py \
    --model <served-model> --input relations.json --output grid_preds.jsonl

# 3) or answer from story / triples
python text_qa_runner/run_text_triples_qa.py \
    --input relations.json --model <served-model> --run-text-only --run-triples-only

# 4) or Chain-of-Symbol
python cos_runners/run_cos.py \
    --model <served-model> --input relations.json --output cos_preds.jsonl
```

Grid construction lives in `gridfix/` (imported by the QA runners, not run directly).

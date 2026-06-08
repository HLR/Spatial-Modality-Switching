# Grid QA runners

Answer each question on a grid built from the extracted relations. `--input` is the
`relations.json` from the extractor; `<served-model>` is a vLLM-served model.

```bash
python run_pruned_grid.py --model <served-model> --input relations.json --output preds.jsonl
# run_full_grid.py for the full (unpruned) grid; run_gpt_pipelines.py to run on GPT instead
```

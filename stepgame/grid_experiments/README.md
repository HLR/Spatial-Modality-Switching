# StepGame grid experiments

Grid pipeline: extract relations, build the grid, run the reasoning modes. Core logic is in
`../shared/grid_pipeline.py`. Serve a model with vLLM, then:

```bash
VLLM_MODEL=<served-model> PYTHONPATH=../shared python run_phase1.py samples.jsonl out.jsonl
```
The other runners (`run_coords_modes.py`, `run_totcot.py`, `run_fullgrid_unified_only.py`)
take the same `VLLM_MODEL` and input arguments.

## Pruned-grid path-composition construction + CoT reader

Two-stage pruned-grid pipeline that reuses the existing `predicted_relations`.

```bash
# vLLM serving the model on :8016
# Stage 1 (no LM): path-composition grid construction
python run_gridrebuild_pathcomp.py samples_flat.jsonl grids.jsonl 5000
# Stage 2 (LM): single-call CoT grid reader
VLLM_MODEL=<served-model> GRID_FIELD=pruned_grid python run_prunedgrid_cot_70b.py grids.jsonl reads.jsonl 5000 12
# Score
python score_grid.py reads.jsonl
```

- **`run_gridrebuild_pathcomp.py`** — Stage 1, no LM. Builds the pruned grid by path
  composition: cleans relations (drops self-loops and spurious `overlap`), sums the
  direction vectors along the path between the two queried agents to get their relative
  position, and renders a minimal two-agent grid. Falls back to greedy `place_relations`
  when the agents are disconnected.
- **`run_prunedgrid_cot_70b.py`** — Stage 2 reader (`build_cot_prompt`). The prompt ends
  with `Reasoning:`, so the model writes each agent's Row/Col and applies the decision rule
  before emitting the JSON answer. Textual row/column rules, a "different row and column ⇒
  diagonal" rule, and a perspective rule (X = first agent relative to Y = second), with 9
  worked examples. The flat input carries `pruned_grid`, `predicted_relations`, `label`,
  `story`, `question`; `label` is used for scoring only and is never put in the prompt.
- **`score_grid.py`** — `python score_grid.py <reads.jsonl>` → accuracy, per-hop, diagonal, empties.

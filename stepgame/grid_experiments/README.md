# StepGame grid experiments

Grid pipeline: extract relations, build the grid, run the reasoning modes. Core logic is in
`../shared/grid_pipeline.py`. Serve a model with vLLM, then:

```bash
VLLM_MODEL=<served-model> PYTHONPATH=../shared python run_phase1.py samples.jsonl out.jsonl
```
The other runners (`run_coords_modes.py`, `run_totcot.py`, `run_fullgrid_unified_only.py`)
take the same `VLLM_MODEL` and input arguments.

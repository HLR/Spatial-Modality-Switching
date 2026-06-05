# `stepgame/grid_experiments/`

Grid pipeline runners (extraction → grid → reasoning modes) plus zero-shot baselines.
Each script reads `VLLM_MODEL` / `VLLM_BASE_URL` and its input/output paths from flags or
constants at the top of the file. The core logic lives in `../shared/grid_pipeline.py`.

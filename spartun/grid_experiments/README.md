# SpaRTUN grid experiments

Grid-based reasoning pipeline. Every runner answers on a vLLM-served model — start one and
set `VLLM_MODEL` and `VLLM_BASE_URL` first.

Order: `relation_extraction/` (story → relations) → `grid_qa_runners/` (answer with a grid),
`text_qa_runner/` (answer from story/triples), or `cos_runners/` (Chain-of-Symbol).
Grid construction lives in `gridfix/`.

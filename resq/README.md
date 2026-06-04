# resq — end-to-end pipeline

End-to-end code for the ReSQ (`SpRLQA-YN-test`) spatial-reasoning evaluation,
covering both **self-grid** (the QA model builds its own grid) and
**grid-creation by gpt-5.1**.

**Data.** ReSQ is released alongside SpaRTUN at <https://github.com/HLR/SpaRTUN>; cite
Mirzaee & Kordjamshidi, 2022 (see the top-level README). The 153-context / 610-question
test split used here is bundled as `grid_experiments/test_resq.json`.

The complexity weights for ReSQ reuse the SpaRTUN configuration in
[`common/switching/config.py`](../common/switching/config.py).

```
final_code/resq/
└── grid_experiments/
    ├── resq_md.py        single canonical pipeline (toggleable backend)
    └── test_resq.json    the dataset (153 contexts / 610 YN questions)
```

## What the pipeline does, per context

1. **Relation extraction** — one call to the local vLLM model: pulls
   `{head, relation, tail}` triples from the story.
2. **Story analysis** — one call to the grid backend: produces a structured
   scene-summary JSON used to ground the grid, including an
   `extra_relations` field that gets merged into the triple set.
3. **Grid generation (+repair)** — one call to the grid backend: emits a
   5×5 markdown table with `#left / #right / #above / #below / #front /
   #behind / #near` tags, followed by a `Details` block listing each entity
   at its `(Row, Col)`.
4. **Per question** — runs the **6 QA modes in parallel**:
   `text_only`, `relations_only`, `text_relations`, `grid_only_full`,
   `grid_only_pruned`, plus an `ensemble` synthesizer that reads the five
   per-mode (answer, justification) pairs. The `grid_only_pruned` mode
   first asks the grid backend to drop entities irrelevant to the question.

## The one toggle that matters

```python
GRID_BACKEND = "openai"    # gpt-5.1 builds story_analysis + grid + prune
GRID_BACKEND = "vllm"      # the loaded vLLM model builds them itself (self-grid)
```

Switching this is the only difference between the **"self"** and
**"grid-creation"** variants — everything else (relation extraction,
QA, ensemble) stays on the local vLLM model named in `VLLM_MODEL`.

## Other config (top of `resq_md.py`)

| key | meaning |
|---|---|
| `VLLM_MODEL` | HF id of the local model (Qwen3-{8B,14B,32B}-FP8 / Llama-3.1-{8B,70B} all tested) |
| `VLLM_BASE_URL` | OpenAI-compatible URL of the vLLM server (default `http://localhost:8016/v1`) |
| `ENABLE_THINKING` | only respected by Qwen3 (passed via `chat_template_kwargs`); set to `False` for Llama |
| `VLLM_TEMPERATURE` / `VLLM_MAX_TOKENS` | `0.0` / `5000` |
| `OPENAI_GRID_MODEL` / `OPENAI_GRID_REASONING` | `gpt-5.1` / `none` — used only when `GRID_BACKEND="openai"` |
| `NUM_CONTEXT_WORKERS` | contexts processed in parallel (13 for vLLM, 6 was used for OpenAI-only runs) |
| `INPUT_JSON` / `OUTPUT_JSON` | dataset and result file paths |
| `SAVE_EVERY` | partial-save granularity (every N contexts) |

## How to run

```bash
# 1. start a vLLM OpenAI-compatible server with the model named in VLLM_MODEL,
#    e.g. for Qwen3 (with thinking + reasoning parser):
VLLM_USE_DEEP_GEMM=0 vllm serve Qwen/Qwen3-32B-FP8 \
  --host 0.0.0.0 --port 8016 \
  --gpu-memory-utilization 0.9 \
  --max-model-len 20000 --max-num-batched-tokens 20000 \
  --max-num-seqs 20 \
  --trust-remote-code \
  --reasoning-parser qwen3 \
  --reasoning-config '{"reasoning_start_str": "<think>", "reasoning_end_str": "</think>"}'

# 2. (only if GRID_BACKEND="openai") export your key
export OPENAI_API_KEY=sk-...

# 3. run the pipeline
python3 resq_md.py
```

Output JSON contains per-context `relations`, `story_analysis`, `grid`,
`per_question_records` (per mode: `raw`, `answer`, `justification`,
`lm_correct`), plus a `global_summary` and a per-call token-usage block.

## Notes

- All 5 base QA modes are computed in a 5-way thread pool inside each
  context-worker; the ensemble call runs after them sequentially.
- Determinism caveat: vLLM at `temperature=0.0` is greedy but not
  bit-reproducible under continuous batching, so accuracy on modes that
  don't depend on the grid (e.g. `text_only`) can drift ±~2 pp between
  runs depending on concurrent engine load.
- Saves are atomic: the run is resumable — contexts whose `Context_id`
  is already present in the output JSON are skipped on restart.

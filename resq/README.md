# ReSQ


**Data.** ReSQ is released alongside SpaRTUN at <https://github.com/HLR/SpaRTUN>; cite
Mirzaee & Kordjamshidi, 2022 (see the top-level README). The 610-question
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
2. **Grid construction** — one call to the grid backend: emits a
   5×5 markdown table with `#left / #right / #above / #below / #front /
   #behind / #near` tags.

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
| `VLLM_MODEL` | HF id of the local model |
| `VLLM_BASE_URL` | OpenAI-compatible URL of the vLLM server (default `http://localhost:8016/v1`) |
| `ENABLE_THINKING` | only respected by Qwen3 (passed via `chat_template_kwargs`); set to `False` for Llama |
| `VLLM_TEMPERATURE` / `VLLM_MAX_TOKENS` | `0.0`or `0.7` / `5000` |
| `OPENAI_GRID_MODEL` / `OPENAI_GRID_REASONING` | `gpt-5.1` / `none` — used only when `GRID_BACKEND="openai"` |
| `NUM_CONTEXT_WORKERS` | contexts processed in parallel |
| `INPUT_JSON` / `OUTPUT_JSON` | dataset and result file paths |

## How to run

```bash
# 1. start a vLLM OpenAI-compatible server with the model named in VLLM_MODEL,
#    e.g. for Qwen3 : vllm serve Qwen/Qwen3-32B-FP8 

# 2. (only if GRID_BACKEND="openai") export your key
export OPENAI_API_KEY=sk-...

# 3. run the pipeline
python3 resq_md.py
```

Output JSON contains per-context `relations`, `story_analysis`, `grid`,
`per_question_records` (per mode: `raw`, `answer`, `justification`,
`lm_correct`), plus a `global_summary` and a per-call token-usage block.


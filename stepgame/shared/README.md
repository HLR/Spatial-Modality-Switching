# shared/

Files imported by everything else.

- **`grid_pipeline.py`** — the core LM module. Owns:
  - OpenAI-compatible vLLM client at `localhost:8016/v1` (env-tunable via `VLLM_BASE_URL` / `VLLM_MODEL`).
  - `lm2` (a thread-safe `VLLMChatModel`) with per-call token logging.
  - All reasoning-mode prompt builders (`build_text_only_prompt`, `build_text_rels_prompt`, `build_rels_only_prompt`, `build_grid_unified_prompt`, …).
  - `extract_relations_with_sources(paragraph)` — the multi-call line-by-line relation extractor used by every mode pipeline and switchstep.
- **`gpt51_lm.py`** — drop-in replacement for `lm2` that calls gpt-5.1 via OpenAI chat.completions, with:
  - cache-aware shared cost ledger (`GPT51_LEDGER`),
  - hard $-cap (`GPT51_USD_CAP`) enforced before every call,
  - thread-local token log compatible with `lm2.summarize` / `lm2.log_slice`.
- **`sentence_to_relation.py`** — regex ground truth (closed template set, ~200 patterns). Every F1 / GT-comparison script in `modes/relation_extraction/` imports it.

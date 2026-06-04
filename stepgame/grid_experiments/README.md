# grid_experiments/

Reasoning-mode pipelines (text / text+rels / rels-triples / grid-pruned / grid-full / coords-pruned / coords-full / ToT-CoT). Despite the name, this folder covers **all** representations — "grid_experiments" matches the spartun naming convention.

## Top-level `.py`
Stage scripts that import `shared/grid_pipeline.py` and run a mode over a JSONL input:

- **`run_phase1_5k.py`** — phase 1: line-by-line relation extraction (`extract_relations_with_sources`) + the four "phase-1 modes" `text_only`, `text_rels`, `rels_only`, `grid_unified` (pruned). Writes one record per input with `predicted_relations`, the generated grids, all four modes' answers + correctness + token usage, and `usage.by_section` (per-stage cost).
- **`prepare_phase2_input.py`** — deterministic: takes phase-1 output and produces phase-2 input.
- **`build_prolog_coords.py`** — deterministic: solves the prolog placement to add `prolog_layout` for coords modes.
- **`run_fullgrid_unified_only.py`** — phase 2: `grid_unified_full` (full ASCII grid).
- **`run_coords_modes.py`** — phase 2: `coords_pruned` and `coords_full`.
- **`run_totcot_4000.py`** — phase 2: ToT-CoT (visible chain-of-thought).

## `prompt_builders/`
Alternative prompts. Canonical phase-1 grid prompt lives in `shared/grid_pipeline.py:build_grid_unified_prompt`; orchestrators monkey-patch it with one of these when needed:

- `rerun_grid_llama8b_fixed.py` / `_fixed2.py` — v1-fix that recovered LLaMA grid accuracy.
- `grid_prompt_v2.py` — frame-pinned LOCATE/COMPARE/COMBINE reasoning prompt.
- `grid_prompt_light.py` — lighter 5-shot variant.
- `fair_prompts.py` — "method vs baselines" parity prompts.
- `coords_prompt_fewshot.py` — coords with 0/1/2/3-shot variants.

## `orchestrators/`
End-to-end per-model "all 7 modes" drivers:

- `run_llama70b_5k_all7modes.py` — Llama-3.1-70B on 5k.
- `run_qwen8b_5k_all7modes.py` — Qwen3-8B on 5k.
- `run_qwen8b_1250_allmodes.py` — Qwen3-8B on the 1250 switchstep set.
- `run_gpt51_1250_allmodes.py` — GPT-5.1 on the 1250 set (`lm2 = GPT51ChatModel`).
- `run_gpt51_modes2.py` — GPT-5.1 reasoning=none, balanced 100/hop=1000, reuses existing extraction.
- `run_v3_modes_final.py`, `run_grids_v2.py`, `run_coords_variants.py` — dev-sweep variants.

## `zeroshot_baseline/`
Basic single-call relation extraction (no per-sentence extraction), compared to my method:

- `run_relext_0shot_compare.py` — runs both 0-shot and my method on 250 samples; F1 vs regex GT.
- `run_relext_0shot_qwen.py` — 0-shot baseline + my-method F1 from existing Qwen reports.

## `relation_extraction/`
Line-by-line extractor variants + audits + regex-GT comparisons:

- `run_relext_v3.py`, `run_relext_v3_5k.py`, `run_relext_v4.py`, `run_relext_v2_2pass.py`, `run_relext_improved.py` — extraction-prompt variants.
- `compare_5k_relext.py` — v3 vs old per-sentence vs regex-GT F1.
- `hardcheck_relext.py` — difficulty-tiered accuracy + lexical baseline floor.
- `leakage_audit.py` — bucketed sentences (trivial / shown / novel) for prompt-leakage check.
- `rescore_vs_regex_gt.py` — utility re-scorer against regex GT.

## `launchers/`
Bash launchers for long/overnight runs (env + `nohup` + log file).

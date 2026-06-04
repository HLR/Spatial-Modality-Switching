"""
Phase 1 runner: end-to-end LM (default Qwen3-14B via VLLM_MODEL env var) on
the 5000-sample input.

Per sample:
  - Relation extraction (LM, two-stage per sentence)
  - Build pruned_grid + full_grid from extracted relations (no LM)
  - Run 4 reasoning modes via vLLM:
      text_only, text_rels, rels_only, grid_unified (pruned grid)

Skips the 3-step grid solver entirely (per user — too expensive).

Per-call tokens + elapsed_s are tracked everywhere by the VLLMChatModel
thread-local log. Output preserves all of that.

Usage:
    VLLM_MODEL=Qwen/Qwen3-14B-FP8 python3 run_phase1_5k.py \\
        <input.jsonl> [output.jsonl] [limit] [workers=12]
"""

import os
import sys
import json
import time
import threading
from typing import Any, Dict, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import grid_pipeline as rq  # noqa: E402

lm2 = rq.lm2
timed_invoke = rq.timed_invoke
extract_relations_with_sources = rq.extract_relations_with_sources
place_relations = rq.place_relations
render_full_grid_str = rq.render_full_grid_str
render_pruned_grid_str = rq.render_pruned_grid_str
normalize_pruned_grid = rq.normalize_pruned_grid
parse_question_agents = rq.parse_question_agents
parse_reasoning_label = rq.parse_reasoning_label
build_text_only_prompt = rq.build_text_only_prompt
build_text_rels_prompt = rq.build_text_rels_prompt
build_rels_only_prompt = rq.build_rels_only_prompt
build_grid_unified_prompt = rq.build_grid_unified_prompt
_canon_rel = rq._canon_rel


def process_sample(sample: Dict[str, Any], timeout_s: int = 890) -> Dict[str, Any]:
    lm2.reset_log()
    t0 = time.time()
    _t_section: Dict[str, tuple] = {}

    story = sample.get("story", "") or ". ".join(sample.get("story_sentences", []) or []) + "."
    question = sample.get("question", "")
    label_gt = _canon_rel(sample.get("label", ""))

    # --- Relation extraction (multi-call) -------------------------------
    _t_section["relation_extraction"] = (lm2.log_size(),)
    extracted = extract_relations_with_sources(story)
    _t_section["relation_extraction"] = (_t_section["relation_extraction"][0], lm2.log_size())
    rels_pred = extracted["relations"]

    # --- Build grids from those relations (no LM calls) ----------------
    q_head, q_tail = parse_question_agents(question)
    coords = place_relations(rels_pred)
    full_grid_gen = render_full_grid_str(coords)
    pruned_grid_gen = render_pruned_grid_str(coords, (q_head or "", q_tail or ""))
    pruned_grid_norm = normalize_pruned_grid(pruned_grid_gen) if pruned_grid_gen else ""

    # --- 4 reasoning modes ---------------------------------------------
    def run_mode(name, prompt):
        before = lm2.log_size()
        raw = timed_invoke(lm2, prompt, timeout_s=timeout_s)
        calls = lm2.log_slice(before)
        pred = (parse_reasoning_label(raw) or "").lower()
        _t_section[name] = (before, lm2.log_size())
        return {
            "prompt": prompt,
            "raw": raw,
            "predicted": pred,
            "correct": (pred == label_gt) if pred else False,
            "usage": lm2.summarize(calls),
            "per_call": calls,
        }

    text_only_mode = run_mode("text_only", build_text_only_prompt(story, question))
    text_rels_mode = run_mode("text_rels", build_text_rels_prompt(story, rels_pred, question))
    rels_only_mode = run_mode("rels_only", build_rels_only_prompt(rels_pred, question))
    grid_unified_mode = run_mode(
        "grid_unified", build_grid_unified_prompt(pruned_grid_norm or pruned_grid_gen, question)
    )

    record_wall_clock_s = round(time.time() - t0, 4)

    return {
        "meta": {
            "id": sample.get("id"),
            "dataset_id": sample.get("dataset_id"),
            "index": sample.get("index"),
            "k_hop": sample.get("k_hop"),
            "source": sample.get("source"),
            "label_gold": label_gt,
            "model": rq.VLLM_MODEL,
        },
        "story": story,
        "story_sentences": [s["sentence"] for s in extracted["by_sentence"] if s.get("sentence")],
        "question": question,
        "predicted_relations": rels_pred,
        "pruned_grid_generated": pruned_grid_gen,
        "pruned_grid_generated_normalized": pruned_grid_norm,
        "full_grid_generated": full_grid_gen,
        "modes": {
            "text_only": text_only_mode,
            "text_rels": text_rels_mode,
            "rels_only": rels_only_mode,
            "grid_unified": grid_unified_mode,
        },
        "usage": {
            "total": {
                **lm2.summarize(lm2.log_slice(0)),
                "record_wall_clock_s": record_wall_clock_s,
            },
            "by_section": {
                name: lm2.summarize(lm2.log_slice(span[0], span[1]))
                for name, span in _t_section.items() if len(span) == 2
            },
        },
    }


def _load_completed_ids(path):
    if not os.path.exists(path):
        return set()
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    dec = json.JSONDecoder()
    i, n, done = 0, len(text), set()
    while i < n:
        while i < n and text[i].isspace():
            i += 1
        if i >= n:
            break
        try:
            obj, end = dec.raw_decode(text, i)
        except json.JSONDecodeError:
            break
        sid = obj.get("meta", {}).get("id")
        if sid is not None:
            done.add(sid)
        i = end
    return done


def run(input_jsonl, output_jsonl, limit=None, max_workers=12, timeout_s=890):
    done_ids = _load_completed_ids(output_jsonl)
    if done_ids:
        print(f"  resume: found {len(done_ids)} completed ids in {output_jsonl}")
    samples = []
    skipped = 0
    with open(input_jsonl) as f:
        for line in f:
            line = line.strip()
            if not line: continue
            d = json.loads(line)
            if d.get("id") in done_ids:
                skipped += 1
                continue
            samples.append(d)
            if limit is not None and len(samples) >= limit:
                break

    print(f"  processing {len(samples)} new samples (skipped {skipped}) with {max_workers} workers")
    write_lock = threading.Lock()
    done = 0
    total = len(samples)

    def worker(s):
        try:
            return process_sample(s, timeout_s=timeout_s)
        except Exception as e:
            return {"error": str(e), "meta": {"id": s.get("id"), "k_hop": s.get("k_hop"),
                                              "dataset_id": s.get("dataset_id")}}

    with open(output_jsonl, "a", encoding="utf-8") as fout, \
            ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = {ex.submit(worker, s): s for s in samples}
        for f in as_completed(futures):
            report = f.result()
            with write_lock:
                fout.write(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
                fout.flush()
                done += 1
                if done % 25 == 0 or done == total:
                    print(f"  done {done}/{total}")
    print(f"✅ wrote {done} reports → {output_jsonl}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: python3 run_phase1_5k.py <input.jsonl> [output.jsonl] [limit] [workers]")
        sys.exit(1)
    inp = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(
        HERE, os.path.splitext(os.path.basename(inp))[0] + "_phase1.jsonl",
    )
    lim = int(sys.argv[3]) if len(sys.argv) > 3 else None
    wks = int(sys.argv[4]) if len(sys.argv) > 4 else 12
    print(f"backend=vLLM model={rq.VLLM_MODEL} temp={rq.VLLM_TEMPERATURE} max_tokens={rq.VLLM_MAX_TOKENS}")
    print(f"input={inp}  output={out}  limit={lim}  workers={wks}")
    run(inp, out, limit=lim, max_workers=wks, timeout_s=890)

"""
Run two coordinate-based reasoning modes on a samples file that has been
enriched with `prolog_layout` (via build_prolog_coords.py):

  coords_full   — model is told every agent's (x, y) coordinates and the
                  question; it picks the direction
  coords_pruned — model is told ONLY the two query agents' (x, y) coordinates
                  and the question

Backend: vLLM only (Qwen/Qwen3-32B-FP8 via grid_pipeline.lm2). No fallback to
story, no triples, no grid — just raw coordinates.

Coordinate convention (matches SWI-Prolog StepGame.pl):
  smaller x = LEFT;   larger x = RIGHT
  smaller y = ABOVE;  larger y = BELOW

Usage:
    python3 run_coords_modes.py <input_with_coords.jsonl> [output.jsonl] [limit] [workers]
"""

import os
import re
import sys
import json
import time
import threading
from typing import Optional, Dict, Any, List
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import grid_pipeline as rq  # noqa: E402

lm2 = rq.lm2
timed_invoke = rq.timed_invoke
parse_reasoning_label = rq.parse_reasoning_label
_canon_rel = rq._canon_rel
REASONING_LABELS = rq.REASONING_LABELS


# Use the existing spatial_question_prompt from coordinates/prompt.py verbatim.
# Loaded once at import.
_PROMPT_FILE = os.path.join(os.path.dirname(HERE), "coordinates", "prompt.py")
if os.path.exists(_PROMPT_FILE):
    _ns = {}
    with open(_PROMPT_FILE) as _f:
        exec(_f.read(), _ns)
    SPATIAL_QA_PROMPT = _ns["spatial_question_prompt"]
else:
    # Fallback inline copy (verbatim) if the user runs this elsewhere
    SPATIAL_QA_PROMPT = """# Your Role: Excellent Spatial Question Answering

## Objective: Analyze scene descriptions to answer question with explanation

## Process Steps
1. Read the user prompt (scene description) in the tag "Context:"
2. Comprehend the scene based on the context description
3. Read the user questions after the tag "Question:"
4. Explain your understanding and reasoning.
5. Provide the answer and explanation in the following format, "<explanation>Explanation</explanation>\\n<answer>Answer</answer>"
6. Answer must be one of candidate answer from "Candidate Answers:".
"""


def _format_coords(layout: Dict[str, List[int]], keep: Optional[set] = None) -> str:
    """Format coords in the Row(N)/Col(N) convention used everywhere else in
    this pipeline. Prolog's screen-style (smaller y = above, smaller x = left)
    maps directly: Prolog y → Row, Prolog x → Col, both 1-indexed."""
    items = []
    for name in sorted(layout.keys()):
        if keep is not None and name not in keep:
            continue
        x, y = layout[name]
        items.append(f"{name} at Row({y + 1}), Col({x + 1})")
    return "; ".join(items) if items else "(no coordinates available)"


def build_coords_prompt(layout, question, pruned=False):
    if pruned:
        qh, qt = _q_agents(question)
        keep = {a for a in (qh, qt) if a}
        coords = _format_coords(layout, keep=keep)
    else:
        coords = _format_coords(layout)
    return (
        f"{SPATIAL_QA_PROMPT}\n\n"
        f"Context: {coords}\n"
        f"Question: {question}\n"
        f"Candidate Answers: {', '.join(REASONING_LABELS)}\n"
    )


# Parse the <answer>...</answer> tag from the model's response.
_ANSWER_TAG_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.IGNORECASE | re.DOTALL)
_LABEL_RE = re.compile(
    r"\b(upper-left|upper-right|lower-left|lower-right|left|right|above|below|overlap)\b",
    re.IGNORECASE,
)


def parse_answer(text: str) -> str:
    if not text:
        return ""
    m = _ANSWER_TAG_RE.search(text)
    if m:
        cand = m.group(1).strip()
        lbl = _LABEL_RE.search(cand)
        if lbl:
            return lbl.group(1).lower()
        return cand.lower().strip(".\"' ")
    # Fall back: any allowed label in the output
    matches = _LABEL_RE.findall(text)
    return matches[-1].lower() if matches else ""


def _q_agents(q):
    m = re.search(r"agent\s+([A-Z][A-Z0-9_]*)\s+to\s+the\s+agent\s+([A-Z][A-Z0-9_]*)", q or "")
    return (m.group(1), m.group(2)) if m else (None, None)


def process_sample(sample, timeout_s=890):
    lm2.reset_log()
    t0 = time.time()
    question = sample.get("question", "")
    label_gt = _canon_rel(sample.get("label", ""))
    layout = sample.get("prolog_layout") or {}

    def run_mode(name, prompt):
        before = lm2.log_size()
        raw = timed_invoke(lm2, prompt, timeout_s=timeout_s)
        calls = lm2.log_slice(before)
        pred = parse_answer(raw)
        return {
            "prompt": prompt,
            "raw": raw,
            "predicted": pred,
            "correct": (pred == label_gt),
            "usage": lm2.summarize(calls),
            "per_call": calls,
        }

    full = run_mode("coords_full",
                    build_coords_prompt(layout, question, pruned=False))
    pruned = run_mode("coords_pruned",
                      build_coords_prompt(layout, question, pruned=True))

    return {
        "meta": {
            "id": sample.get("id"),
            "dataset_id": sample.get("dataset_id"),
            "index": sample.get("index"),
            "k_hop": sample.get("k_hop"),
            "source": sample.get("source"),
            "label_gold": label_gt,
            "prolog_solved": bool(layout),
        },
        "question": question,
        "prolog_layout": layout,
        "modes": {
            "coords_full": full,
            "coords_pruned": pruned,
        },
        "usage": {
            "total": {
                **lm2.summarize(lm2.log_slice(0)),
                "record_wall_clock_s": round(time.time() - t0, 4),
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
            if limit is not None and len(samples) >= limit: break

    print(f"  processing {len(samples)} new samples (skipped {skipped}) with {max_workers} workers...")
    write_lock = threading.Lock()
    done = 0
    total = len(samples)

    def worker(s):
        try: return process_sample(s, timeout_s=timeout_s)
        except Exception as e:
            return {"error": str(e), "meta": {"id": s.get("id"),
                                              "k_hop": s.get("k_hop"),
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
        print("usage: python3 run_coords_modes.py <input_with_coords.jsonl> [output] [limit] [workers]")
        sys.exit(1)
    inp = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(
        HERE, os.path.splitext(os.path.basename(inp))[0] + "_coordsmodes.jsonl",
    )
    lim = int(sys.argv[3]) if len(sys.argv) > 3 else None
    wks = int(sys.argv[4]) if len(sys.argv) > 4 else 12
    print(f"backend=vLLM model={rq.VLLM_MODEL} temp={rq.VLLM_TEMPERATURE} max_tokens={rq.VLLM_MAX_TOKENS}")
    print(f"input={inp}  output={out}  limit={lim}  workers={wks}")
    run(inp, out, limit=lim, max_workers=wks, timeout_s=890)

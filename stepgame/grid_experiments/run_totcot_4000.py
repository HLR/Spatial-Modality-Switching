"""
Run ONLY the ToT-CoT pipeline (their 2-stage: cot_prompt → chain, then
ToT_CoT.txt with the chain → final answer) on the 4000 evaluation samples.

Designed to complement the existing per-sample reports that already have
grid_3step / grid_unified / text_only / text_rels / rels_only — this just
adds the ToT-CoT result so the four can be compared head-to-head.

Per sample we record per-call tokens + elapsed_s, chain text, and the
predicted label vs gold.

Usage:
    python3 run_totcot_4000.py [input.jsonl=new_4000_samples.jsonl] \\
                               [output.jsonl=totcot_4000_reports.jsonl] \\
                               [limit] [workers=12]

Supports resume: if the output file already has reports, samples with the
same `id` are skipped and the file is appended-to.
"""

import os
import re
import sys
import json
import time
import threading
from typing import Optional
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

# Reuse the vLLM client + ToT-CoT helpers we already built.
import grid_pipeline as rq                     # noqa: E402
import run_gt_qwen32b as rg                  # noqa: E402

lm2 = rq.lm2
_canon_rel = rq._canon_rel
run_tot_cot_mode = rg.run_tot_cot_mode  # 2-stage ToT-CoT


def process_sample(sample, timeout_s=890):
    lm2.reset_log()
    t0 = time.time()

    sid = sample.get("id")
    sentences = sample.get("story_sentences") or []
    question = sample.get("question", "")
    label_gt = _canon_rel(sample.get("label", ""))

    # If we somehow have no sentences, fall back to splitting story on '.'
    if not sentences:
        story = (sample.get("story") or "").rstrip(".")
        sentences = [s.strip() for s in story.split(".") if s.strip()]

    tot_cot_mode = run_tot_cot_mode(sentences, question, label_gt, timeout_s)
    record_wall_clock_s = round(time.time() - t0, 4)

    return {
        "meta": {
            "id": sid,
            "dataset_id": sample.get("dataset_id"),
            "index": sample.get("index"),
            "k_hop": sample.get("k_hop"),
            "source": sample.get("source"),
            "label_gold": label_gt,
        },
        "story": sample.get("story", ""),
        "story_sentences": sentences,
        "question": question,
        "tot_cot": tot_cot_mode,
        "usage": {
            "total": {
                **lm2.summarize(lm2.log_slice(0)),
                "record_wall_clock_s": record_wall_clock_s,
            },
        },
    }


def _load_completed_ids(output_jsonl):
    if not os.path.exists(output_jsonl):
        return set()
    with open(output_jsonl, "r", encoding="utf-8") as f:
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
    with open(input_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            if d.get("id") in done_ids:
                skipped += 1
                continue
            samples.append(d)
            if limit is not None and len(samples) >= limit:
                break

    print(f"  processing {len(samples)} new samples (skipped {skipped}) with {max_workers} workers...")
    write_lock = threading.Lock()
    done = 0
    total = len(samples)

    def worker(s):
        try:
            return process_sample(s, timeout_s=timeout_s)
        except Exception as e:
            return {
                "error": str(e),
                "meta": {"id": s.get("id"), "dataset_id": s.get("dataset_id"),
                         "k_hop": s.get("k_hop")},
            }

    with open(output_jsonl, "a", encoding="utf-8") as fout, \
            ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = {ex.submit(worker, s): s for s in samples}
        for f in as_completed(futures):
            report = f.result()
            with write_lock:
                fout.write(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
                fout.flush()
                done += 1
                if done % 10 == 0 or done == total:
                    print(f"  done {done}/{total}")

    print(f"✅ wrote {done} new reports → {output_jsonl}")


if __name__ == "__main__":
    inp = sys.argv[1] if len(sys.argv) > 1 else "/home/ubuntu/stepgame/new_4000_samples.jsonl"
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "totcot_4000_reports.jsonl")
    lim = int(sys.argv[3]) if len(sys.argv) > 3 else None
    wks = int(sys.argv[4]) if len(sys.argv) > 4 else 12
    print(f"backend=vLLM model={rq.VLLM_MODEL} temp={rq.VLLM_TEMPERATURE} max_tokens={rq.VLLM_MAX_TOKENS}")
    print(f"input={inp}")
    print(f"output={out}")
    print(f"limit={lim}  workers={wks}")
    run(inp, out, limit=lim, max_workers=wks, timeout_s=890)

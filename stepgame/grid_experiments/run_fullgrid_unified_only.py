"""
Phase 2 — grid_unified_full ONLY.

Reuses run_fullgrid_modes.run_grid_unified_full but skips the expensive
3-step pipeline. Input format must already contain `full_grid` per record.

Usage:
    python3 run_fullgrid_unified_only.py <phase2_input.jsonl> [out.jsonl] [limit] [workers]
"""

import os
import sys
import json
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import grid_pipeline as rq                       # noqa: E402
import run_fullgrid_modes as rfgm              # noqa: E402

lm2 = rq.lm2
_canon_rel = rq._canon_rel
run_grid_unified_full = rfgm.run_grid_unified_full


def process_sample(sample, timeout_s=890):
    lm2.reset_log()
    t0 = time.time()
    gu = run_grid_unified_full(sample, timeout_s=timeout_s)
    return {
        "meta": {
            "id": sample.get("id"),
            "dataset_id": sample.get("dataset_id"),
            "index": sample.get("index"),
            "k_hop": sample.get("k_hop"),
            "source": sample.get("source"),
            "label_gold": _canon_rel(sample.get("label", "")),
            "model": rq.VLLM_MODEL,
        },
        "question": sample.get("question", ""),
        "full_grid": sample.get("full_grid", ""),
        "modes": {"grid_unified_full": gu},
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


def run(inp, out, limit=None, max_workers=12, timeout_s=890):
    done_ids = _load_completed_ids(out)
    if done_ids:
        print(f"  resume: found {len(done_ids)} completed ids in {out}")
    samples, skipped = [], 0
    with open(inp) as f:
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

    with open(out, "a", encoding="utf-8") as fout, \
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
    print(f"wrote {done} reports -> {out}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: run_fullgrid_unified_only.py <in.jsonl> [out] [limit] [workers]")
        sys.exit(1)
    inp = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(
        HERE, os.path.splitext(os.path.basename(inp))[0] + "_fullgrid_unified.jsonl"
    )
    lim = int(sys.argv[3]) if len(sys.argv) > 3 else None
    wks = int(sys.argv[4]) if len(sys.argv) > 4 else 20
    print(f"backend=vLLM model={rq.VLLM_MODEL} temp={rq.VLLM_TEMPERATURE} max_tokens={rq.VLLM_MAX_TOKENS}")
    print(f"input={inp} output={out} limit={lim} workers={wks}")
    run(inp, out, limit=lim, max_workers=wks, timeout_s=890)

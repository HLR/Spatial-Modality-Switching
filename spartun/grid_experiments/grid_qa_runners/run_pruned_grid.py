"""Unified pruned-grid QA runner for SpaRTUN — model-agnostic.

Reads cor2ef_*.json (predicted_relations_coref_fixed), builds the pruned FG
grid per question via gridfix.pruned_grid_fg, and calls the vLLM model.

Replaces the per-model run_pruned_grid_fg_<model>.py files.

Example:
  python run_pruned_grid.py \
    --model Qwen/Qwen3-32B-FP8 \
    --input  /home/ubuntu/spartun/cor2ef_all_173_combined_qwen332b.json \
    --output /home/ubuntu/spartun/gridfix/qwen32b_pruned_grid_fg.jsonl \
    --base-url http://localhost:8016/v1 \
    --temperature 0.0 --max-tokens 6000 --thinking --workers 12
"""
from __future__ import annotations
import argparse, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor


def parse_json(raw):
    if not raw: return None
    s = raw
    et = s.rfind("</think>")
    if et != -1: s = s[et+len("</think>"):]
    s = s.strip()
    try: return json.loads(s)
    except Exception: pass
    last_close = s.rfind("}")
    while last_close != -1:
        depth = 0
        for i in range(last_close, -1, -1):
            ch = s[i]
            if ch == "}": depth += 1
            elif ch == "{":
                depth -= 1
                if depth == 0:
                    try: return json.loads(s[i:last_close+1])
                    except Exception: break
        last_close = s.rfind("}", 0, last_close)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="vLLM model id (sets VLLM_MODEL)")
    ap.add_argument("--input", required=True, help="cor2ef_*.json with predicted_relations_coref_fixed")
    ap.add_argument("--output", required=True, help="output .jsonl")
    ap.add_argument("--base-url", default=os.environ.get("VLLM_BASE_URL", "http://localhost:8016/v1"))
    ap.add_argument("--subset-keys", default=None, help="optional .jsonl with {identifier,q_id} to restrict")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=6000)
    ap.add_argument("--thinking", action="store_true", help="enable thinking mode (Qwen3)")
    ap.add_argument("--no-thinking", dest="thinking", action="store_false")
    ap.set_defaults(thinking=True)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--gridfix-path", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."),
                    help="dir containing the gridfix/ package (defaults to live tree)")
    args = ap.parse_args()

    os.environ["VLLM_MODEL"]    = args.model
    os.environ["VLLM_BASE_URL"] = args.base_url
    sys.path.insert(0, args.gridfix_path)
    from gridfix.pruned_grid_fg import build_pruned_fg_grid_for_question
    from gridfix.pruned_grid import _call_vllm, get_last_usage
    from gridfix.prompts_direct import build_direct_yn, build_direct_fr

    keep = None
    if args.subset_keys:
        keep = set()
        with open(args.subset_keys) as f:
            for L in f:
                d = json.loads(L); keep.add((d["identifier"], d["q_id"]))
        print(f"subset keys: {len(keep)}", flush=True)

    with open(args.input) as f: data = json.load(f)
    recs = data.get("data", data) if isinstance(data, dict) else data
    items = []
    for r in recs:
        rid = r["identifier"]
        for q in r.get("questions", []) or []:
            qid = q.get("q_id")
            if keep is not None and (rid, qid) not in keep: continue
            items.append({
                "identifier": rid, "q_id": qid, "q_type": q.get("q_type"),
                "question": q.get("question"),
                "candidate_answers": q.get("candidate_answers") or ["Yes","No","Do Not Know"],
                "gold": q.get("answer"), "_rec": r,
            })
    print(f"items: {len(items)} | model={args.model} temp={args.temperature} max_tok={args.max_tokens} thinking={args.thinking}", flush=True)

    def process_one(args2):
        idx, it = args2
        rec = it["_rec"]
        t0 = time.time()
        try:
            pruned_grid, meta = build_pruned_fg_grid_for_question(rec, it["question"])
            is_yn = set(c.lower() for c in (it["candidate_answers"] or [])) <= {
                "yes","no","dont know","don't know"}
            if is_yn: prompt = build_direct_yn(pruned_grid, it["question"], it["candidate_answers"])
            else:     prompt = build_direct_fr(pruned_grid, it["question"], it["candidate_answers"])
            raw = _call_vllm(prompt, max_tokens=args.max_tokens,
                             temperature=args.temperature, thinking=args.thinking)
            usage = get_last_usage()
            parsed = parse_json(raw)
            raw_keep = raw[-4000:] if len(raw) > 4000 else raw
            return idx, {
                "identifier": it["identifier"], "q_id": it["q_id"], "q_type": it["q_type"],
                "question": it["question"], "gold": it["gold"],
                "pruned_grid": {
                    "raw": raw_keep, "parsed": parsed,
                    "raw_len": len(raw), "time_s": time.time() - t0,
                    "tokens": usage,
                    "n_entities": meta["n_entities"],
                    "selected_ids": meta.get("selected_ids"),
                    "is_quantifier": meta.get("is_quantifier"),
                    "used_fallback_all": meta.get("used_fallback_all"),
                    "full_grid_source": meta.get("full_grid_source"),
                },
            }
        except Exception as e:
            return idx, {"identifier": it["identifier"], "q_id": it["q_id"], "error": str(e)}

    t0 = time.time()
    results = [None] * len(items)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(process_one, (i, it)) for i, it in enumerate(items)]
        completed = 0
        with open(args.output, "w") as fo:
            for fut in futs:
                idx, r = fut.result()
                results[idx] = r
                completed += 1
                fo.write(json.dumps(r, ensure_ascii=False) + "\n"); fo.flush()
                if completed % 50 == 0 or completed == len(items):
                    el = time.time() - t0
                    print(f"  [progress] {completed}/{len(items)}  elapsed={el:.0f}s  "
                          f"eta={(len(items)-completed)*el/max(completed,1):.0f}s", flush=True)
    print(f"saved {len(results)} rows to {args.output}")


if __name__ == "__main__":
    main()

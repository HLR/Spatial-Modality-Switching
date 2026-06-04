"""Unified full-grid QA runner for SpaRTUN — model-agnostic.

Reads cor2ef_*.json, builds the FULL FG grid per question (no pruning), and
calls the vLLM model. Replaces per-model run_full_grid_<model>.py files.

Example:
  python run_full_grid.py \
    --model Qwen/Qwen3-32B-FP8 \
    --input /home/ubuntu/spartun/cor2ef_all_173_combined_qwen332b.json \
    --output /home/ubuntu/spartun/gridfix/qwen32b_full_grid.jsonl \
    --temperature 0.0 --max-tokens 6000 --thinking --workers 12
"""
from __future__ import annotations
import argparse, json, os, sys, time
from collections import defaultdict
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
    ap.add_argument("--model", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--base-url", default=os.environ.get("VLLM_BASE_URL", "http://localhost:8016/v1"))
    ap.add_argument("--subset-keys", default=None)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=6000)
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--no-thinking", dest="thinking", action="store_false")
    ap.set_defaults(thinking=True)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--gridfix-path", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    args = ap.parse_args()

    os.environ["VLLM_MODEL"]    = args.model
    os.environ["VLLM_BASE_URL"] = args.base_url
    sys.path.insert(0, args.gridfix_path)
    from gridfix.pruned_grid_fg import get_fg_grid, prune_grid_from_full_grid
    from gridfix.pruned_grid import _call_vllm, assign_disambig_labels, get_last_usage
    from gridfix.prompts_direct import build_direct_yn, build_direct_fr

    INV_DIR = {"above":"below","below":"above","north":"south","south":"north",
               "left":"right","right":"left","east":"west","west":"east",
               "front":"behind","behind":"front",
               "tpp":"tppi","tppi":"tpp","ntpp":"ntppi","ntppi":"ntpp"}
    SYMMETRIC = {"dc","ec","po","near","far"}
    is_container_ = lambda n: n and (n.lower().startswith("box ") or n.lower().startswith("block ") or n.lower() in ("box","block"))

    def build_full_fg_grid(record, question):
        objects_info = record.get("objects_info") or {}
        relations = record.get("predicted_relations_coref_fixed") or []
        full_grid = get_fg_grid(record)
        labels = assign_disambig_labels(objects_info)
        keep_names = set()
        for oid in objects_info:
            info = objects_info.get(oid, {}) or {}
            nm = (info.get("full_name") or info.get("name") or "").strip()
            if nm: keep_names.add(nm)
            lbl = labels.get(oid)
            if lbl: keep_names.add(lbl)
        pruned_text = prune_grid_from_full_grid(full_grid, list(keep_names))
        pair_labels = defaultdict(list)
        for r in relations:
            h = (r.get("head") or "").strip(); t = (r.get("tail") or "").strip()
            rel = (r.get("relation") or "").lower()
            if not h or not t or not rel: continue
            if not is_container_(h) or not is_container_(t): continue
            if rel in INV_DIR:
                pair_labels[(h, t)].append(rel.upper())
                pair_labels[(t, h)].append(INV_DIR[rel].upper())
            elif rel in SYMMETRIC:
                pair_labels[(h, t)].append(rel.upper()); pair_labels[(t, h)].append(rel.upper())
        summary_lines = []
        if pair_labels:
            summary_lines.append("")
            summary_lines.append("CONTAINER-PAIR SUMMARY  (every label that holds from source's perspective vs target):")
            for (s, t), labs in sorted(pair_labels.items()):
                uniq = []
                for L in labs:
                    if L not in uniq: uniq.append(L)
                summary_lines.append(f"  {s}  →  {t}:  {', '.join(uniq)}")
        full_text = pruned_text + ("\n" + "\n".join(summary_lines) if summary_lines else "")
        return full_text, {"n_entities": len(objects_info), "is_full": True}

    keep = None
    if args.subset_keys:
        keep = set()
        with open(args.subset_keys) as f:
            for L in f:
                d = json.loads(L); keep.add((d["identifier"], d["q_id"]))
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
        rec = it["_rec"]; t0 = time.time()
        try:
            full_grid, meta = build_full_fg_grid(rec, it["question"])
            is_yn = set(c.lower() for c in (it["candidate_answers"] or [])) <= {"yes","no","dont know","don't know"}
            prompt = build_direct_yn(full_grid, it["question"], it["candidate_answers"]) if is_yn \
                     else build_direct_fr(full_grid, it["question"], it["candidate_answers"])
            raw = _call_vllm(prompt, max_tokens=args.max_tokens,
                             temperature=args.temperature, thinking=args.thinking)
            usage = get_last_usage(); parsed = parse_json(raw)
            return idx, {
                "identifier": it["identifier"], "q_id": it["q_id"], "q_type": it["q_type"],
                "question": it["question"], "gold": it["gold"],
                "full_grid_direct": {
                    "raw": raw[-4000:] if len(raw) > 4000 else raw,
                    "parsed": parsed, "time_s": time.time() - t0,
                    "tokens": usage, "n_entities": meta["n_entities"],
                },
            }
        except Exception as e:
            return idx, {"identifier": it["identifier"], "q_id": it["q_id"], "error": str(e)}

    t0 = time.time(); results = [None] * len(items)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(process_one, (i, it)) for i, it in enumerate(items)]
        completed = 0
        with open(args.output, "w") as fo:
            for fut in futs:
                idx, r = fut.result(); results[idx] = r; completed += 1
                fo.write(json.dumps(r, ensure_ascii=False) + "\n"); fo.flush()
                if completed % 50 == 0 or completed == len(items):
                    el = time.time() - t0
                    print(f"  [progress] {completed}/{len(items)}  elapsed={el:.0f}s  eta={(len(items)-completed)*el/max(completed,1):.0f}s", flush=True)
    print(f"saved {len(results)} rows to {args.output}")


if __name__ == "__main__":
    main()

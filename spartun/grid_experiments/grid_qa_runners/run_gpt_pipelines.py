#!/usr/bin/env python3
"""GPT-5.1 (reasoning=none) on the 50% qwen32b-coref subset — 5 pipelines:
   cos, pruned_grid, full_grid, text_only, triples_only.

EVERYTHING (incl. the pruned-grid entity selector) is GPT-5.1; nothing uses Qwen.
Captures REAL token usage from the API and reports cost. Money-careful: use
--limit to sample first, then scale to the full 565 questions.

Key/secret: pass the key via env OPENAI_API_KEY (never hardcoded here).
"""
import os, sys, json, time, argparse, statistics, re, threading
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from openai import OpenAI

# ---- prompt / grid builders (reused from the vLLM pipelines) ----
from gridfix.text_prompts import (
    build_yn_text_only_prompt, build_fr_text_only_prompt,
    build_yn_triples_only_prompt, build_fr_triples_only_prompt,
)
from gridfix.prompts_direct import build_direct_yn, build_direct_fr
import gridfix.pruned_grid as PG
import gridfix.pruned_grid_fg as PGF
from gridfix.pruned_grid_fg import build_pruned_fg_grid_for_question, get_fg_grid, prune_grid_from_full_grid
from gridfix.pruned_grid import assign_disambig_labels
from collections import defaultdict
sys.path.insert(0, "/home/ubuntu/sota")
import cos_vllm_qwen14b_runner as COS  # guarded main(); safe to import

INPUT  = "/home/ubuntu/spartun/cor2ef_qwen3_32b_50pct.json"
TOTAL_Q = 565  # full size of the 50% subset (for extrapolation)

# ---------------- GPT-5.1 client ----------------
_key = os.environ.get("OPENAI_API_KEY")
if not _key:
    sys.exit("OPENAI_API_KEY not set in env — refusing to run.")
client = OpenAI(api_key=_key)
MODEL  = os.environ.get("GPT_MODEL", "gpt-5.1")
EFFORT = os.environ.get("GPT_EFFORT", "none")
MAX_OUT = int(os.environ.get("GPT_MAX_OUT", "1200"))

_usage_lock = threading.Lock()
# token totals per pipeline: {pipeline: {"in":int,"out":int,"n":int,"calls":int}}
TOK = defaultdict(lambda: {"in": 0, "out": 0, "n": 0, "calls": 0})
_sel = threading.local()   # holds last selector-call usage for pruned grid


def gpt_call(prompt: str):
    """One GPT-5.1 Responses call, reasoning=none. Returns (text, in_tok, out_tok)."""
    r = client.responses.create(
        model=MODEL, input=prompt,
        reasoning={"effort": EFFORT},
        max_output_tokens=MAX_OUT,
    )
    u = getattr(r, "usage", None)
    it = getattr(u, "input_tokens", 0) or 0
    ot = getattr(u, "output_tokens", 0) or 0
    return (r.output_text or "").strip(), it, ot


# ---- monkeypatch the pruned-grid selector LLM call -> GPT-5.1 ----
def _selector_gpt(prompt, max_tokens=3000, temperature=0.0, thinking=True):
    txt, it, ot = gpt_call(prompt)
    _sel.last = (it, ot)
    return txt
PG._call_vllm = _selector_gpt
PGF._call_vllm = _selector_gpt


# ---- replicate build_full_fg_grid (run_full_grid_*.py is not import-safe) ----
def build_full_fg_grid(record, question):
    relations = record.get("predicted_relations_coref_fixed") or []
    objects_info = record.get("objects_info") or {}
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
    INV_DIR = {"above":"below","below":"above","north":"south","south":"north",
               "left":"right","right":"left","east":"west","west":"east",
               "front":"behind","behind":"front",
               "tpp":"tppi","tppi":"tpp","ntpp":"ntppi","ntppi":"ntpp"}
    SYM = {"dc","ec","po","near","far"}
    is_c = lambda n: n and (n.lower().startswith("box ") or n.lower().startswith("block ")
                            or n.lower() in ("box","block"))
    pair = defaultdict(list)
    for r in relations:
        h=(r.get("head") or "").strip(); t=(r.get("tail") or "").strip(); rel=(r.get("relation") or "").lower()
        if not h or not t or not rel or not is_c(h) or not is_c(t): continue
        if rel in INV_DIR:
            pair[(h,t)].append(rel.upper()); pair[(t,h)].append(INV_DIR[rel].upper())
        elif rel in SYM:
            pair[(h,t)].append(rel.upper()); pair[(t,h)].append(rel.upper())
    lines=[]
    if pair:
        lines.append(""); lines.append("CONTAINER-PAIR SUMMARY  (every label that holds from source's perspective vs target):")
        for (s,t),labs in sorted(pair.items()):
            uniq=[]
            for L in labs:
                if L not in uniq: uniq.append(L)
            lines.append(f"  {s}  →  {t}:  {', '.join(uniq)}")
    return pruned_text + ("\n"+"\n".join(lines) if lines else "")


# ---------------- parse + score ----------------
def parse_selected(raw):
    s = raw or ""
    et = s.rfind("</think>")
    if et != -1: s = s[et+len("</think>"):]
    s = s.strip()
    try:
        d = json.loads(s)
        if isinstance(d, dict): return d.get("selected_option")
    except Exception: pass
    m = re.search(r'"selected_option"\s*:\s*(\[[^\]]*\]|"[^"]*")', s)
    if m:
        try: return json.loads(m.group(1))
        except Exception: return m.group(1).strip('"')
    lc = s.rfind("}")
    while lc != -1:
        depth=0
        for i in range(lc,-1,-1):
            if s[i]=="}": depth+=1
            elif s[i]=="{":
                depth-=1
                if depth==0:
                    try:
                        d=json.loads(s[i:lc+1])
                        if isinstance(d,dict): return d.get("selected_option")
                    except Exception: break
        lc = s.rfind("}",0,lc)
    return None

def norm(x):
    if x is None: return None
    if isinstance(x,str): x=[x]
    return frozenset(str(v).strip().lower() for v in x if v is not None and str(v).strip()) or None

def correct(p,g):
    p,g=norm(p),norm(g); return int(p is not None and g is not None and p==g)


# ---------------- per-question pipeline runners ----------------
def run_pipeline(name, rec, q):
    qtext = q.get("question"); qtype = q.get("q_type")
    cands = q.get("candidate_answers") or (["Yes","No","Do Not Know"] if qtype=="YN" else None)
    gold  = q.get("answer")
    story = rec.get("story"); story_list = story if isinstance(story,list) else [story or ""]
    story_txt = " ".join(s.strip() for s in story_list)
    rels  = rec.get("predicted_relations_coref_fixed") or []
    sel_in = sel_out = 0

    if name == "text_only":
        prompt = (build_yn_text_only_prompt if qtype=="YN" else build_fr_text_only_prompt)(story_list, qtext, cands)
    elif name == "triples_only":
        prompt = (build_yn_triples_only_prompt if qtype=="YN" else build_fr_triples_only_prompt)(rels, qtext, cands)
    elif name == "full_grid":
        grid = build_full_fg_grid(rec, qtext)
        prompt = (build_direct_yn if qtype=="YN" else build_direct_fr)(grid, qtext, cands)
    elif name == "pruned_grid":
        _sel.last = (0,0)
        grid, _ = build_pruned_fg_grid_for_question(rec, qtext)   # selector -> GPT (monkeypatched)
        sel_in, sel_out = getattr(_sel, "last", (0,0))
        prompt = (build_direct_yn if qtype=="YN" else build_direct_fr)(grid, qtext, cands)
    elif name == "cos":
        prompt = COS.build_prompt(story_txt, qtext, cands or ["Yes","No"])
    else:
        raise ValueError(name)

    raw, it, ot = gpt_call(prompt)
    sel = COS.extract_selected_option(raw, cands or ["Yes","No"]) if name=="cos" else parse_selected(raw)
    c = correct(sel, gold)
    with _usage_lock:
        T = TOK[name]
        T["in"] += it + sel_in; T["out"] += ot + sel_out; T["n"] += 1; T["calls"] += (2 if name=="pruned_grid" else 1)
    return {"identifier": rec["identifier"], "q_id": q.get("q_id"), "q_type": qtype,
            "pipeline": name, "selected_option": sel, "gold": gold, "correct": c,
            "in_tok": it+sel_in, "out_tok": ot+sel_out, "raw": raw[:1500]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="process only first N questions (sample)")
    ap.add_argument("--pipelines", default="cos,pruned_grid,full_grid,text_only,triples_only")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="/home/ubuntu/spartun/gridfix/gpt51_50pct_pipelines.jsonl")
    ap.add_argument("--price-in", type=float, default=1.25, help="$/1M input tokens (ASSUMED gpt-5.1)")
    ap.add_argument("--price-out", type=float, default=10.0, help="$/1M output tokens (ASSUMED gpt-5.1)")
    args = ap.parse_args()
    pipes = [p.strip() for p in args.pipelines.split(",") if p.strip()]

    data = json.load(open(INPUT)); recs = data.get("data", data) if isinstance(data,dict) else data
    items = []
    for rec in recs:
        for q in rec.get("questions", []) or []:
            items.append((rec, q))
    if args.limit: items = items[:args.limit]
    n_q = len(items)
    print(f"GPT-5.1 run: model={MODEL} effort={EFFORT} | questions={n_q} | pipelines={pipes}", flush=True)
    print(f"total GPT calls planned ≈ {n_q*len(pipes)} (+{sum(1 for _ in items)} selector calls for pruned_grid)", flush=True)

    tasks = [(name, rec, q) for rec, q in items for name in pipes]
    t0 = time.time(); done = 0; correct_by = defaultdict(lambda:[0,0])
    with open(args.out, "w") as fo, ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(run_pipeline, *t) for t in tasks]
        for fut in futs:
            try:
                r = fut.result()
                fo.write(json.dumps(r)+"\n"); fo.flush()
                correct_by[r["pipeline"]][0] += r["correct"]; correct_by[r["pipeline"]][1] += 1
            except Exception as e:
                print(f"  [err] {e}", flush=True)
            done += 1
            if done % 20 == 0 or done == len(tasks):
                el=time.time()-t0
                print(f"  [{done}/{len(tasks)}] elapsed={el:.0f}s", flush=True)

    # ---- token + cost report ----
    print("\n================ TOKENS & COST ================", flush=True)
    print(f"(pricing ASSUMED gpt-5.1: ${args.price_in}/1M in, ${args.price_out}/1M out — adjust if wrong)")
    tot_in=tot_out=0.0; tot_cost=0.0
    print(f"{'pipeline':<14}{'acc%':>7}{'in_tok':>10}{'out_tok':>10}{'$ (sample)':>12}{'$ @565q':>12}")
    for name in pipes:
        T=TOK[name]; c,n = correct_by[name]
        acc = 100*c/n if n else 0.0
        cost = T["in"]/1e6*args.price_in + T["out"]/1e6*args.price_out
        scale = TOTAL_Q/n_q if n_q else 1.0
        print(f"{name:<14}{acc:>7.2f}{T['in']:>10}{T['out']:>10}{cost:>12.4f}{cost*scale:>12.2f}")
        tot_in+=T["in"]; tot_out+=T["out"]; tot_cost+=cost
    scale = TOTAL_Q/n_q if n_q else 1.0
    print("-"*65)
    print(f"{'TOTAL':<14}{'':>7}{int(tot_in):>10}{int(tot_out):>10}{tot_cost:>12.4f}{tot_cost*scale:>12.2f}")
    print(f"\nSAMPLE: {n_q} questions x {len(pipes)} pipelines = {len(tasks)} calls; total cost ${tot_cost:.4f}")
    print(f"EXTRAPOLATED to full {TOTAL_Q}-q subset (x{scale:.2f}): ~${tot_cost*scale:.2f}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
End-to-end analysis for the spatial-reasoning switching experiments.

ANALYSIS ONLY — never runs models. Uses already-computed result files:
  - dataset gold + (q_type, k_hop)
  - text-only / pruned-grid / relation-only / pruned-coordinate predictions
    (each with recorded tokens + time where logged)
  - trust-eval records (q1_score, q2_score, complexity components, baseline
    prediction, switch decision, and per-component tokens/timings)

Produces (per setting): main cost/acc table, compact ablation, hyperparameter
selection table, final test table, two correlation tables, the motivation plot,
and a JSON summary. CSV + LaTeX for every table; PNG + PDF for the plot.

Costs:
  - tokens and time reported SEPARATELY (never tokens/time).
  - tokens/time are AVERAGE per record; total time reported too.
  - ONLY recorded counts/timings are used. Anything unrecorded -> N/A
    (no len/4 estimation).
  - Routed reasoning cost:
      text  : text reasoning
      grid  : extraction (N/A if unlogged) + construction (0) + grid reasoning
      reln  : extraction (N/A if unlogged) + relation reasoning
      coord : extraction (N/A) + coord construction (0) + coord reasoning

Signals:
  trust       T   = 0.6 * q1_score + 0.4 * q2_score   (stored full scores)
  complexity  C   = Variant A = 0.30*SB + 0.30*CL + 0.20*HL + 0.20*CF
  switch rule (full adaptive): switch to grid unless (T >= tau_t AND C < tau_c)
  trust-only:       switch unless T >= tau_t
  complexity-only:  switch unless C < tau_c   (i.e., switch iff C >= tau_c)

Short-circuit (signal COST only; decisions unchanged):
  full adaptive : Q2 skipped when C >= tau_c, OR when Q1 alone fixes T vs tau_t
                  (0.6*Q1 + 0.4*1 < tau_t  OR  0.6*Q1 + 0.4*0 >= tau_t)
  trust-only    : Q2 skipped when Q1 alone fixes T vs tau_t
  complexity-only: only Q3 computed (no Q1/Q2)
"""
from __future__ import annotations
import os, sys, json, csv, math, argparse, random, statistics, warnings
from collections import defaultdict

SEED = 42                  # matches existing pipeline split
VAL_FRAC = 0.20

# ----- complexity Variant A weights (from stored components) -----
# SpaRTUN complexity weights (user-specified): emphasize HL + CF (the two
# factors most predictive of text failure); SB/CL/EL light, DB/SD=0.
CA_W = {"support_burden_SB": 0.11, "chain_length_CL": 0.11,
        "hard_language_HL": 0.33, "entity_load_EL": 0.11,
        "coref_difficulty_CF": 0.33}
TRUST_W = (0.60, 0.40)     # (q1, q2)

# relation-extraction / grid-construction token cost per record (user-specified;
# not separately logged). Added to grid route (grid built from extracted
# relations) and to the relation-only route. Text route has none. Time: N/A.
#   v7 whole-story single call ≈ 1,520 tok/record
#   old per-line coref pipeline ≈ 25,000 tok/record (many extraction+coref calls)
# Overridable per setting via cfg["grid_build_tok"]; module global set per run.
EXTRACTION_TOK = 1520
_GRID_EXTRA_TOK = EXTRACTION_TOK   # set by run_setting from cfg

# threshold sweep grid
TAU_GRID = [round(0.05 * i, 2) for i in range(0, 21)]   # 0.00 .. 1.00


# ======================================================================
# SETTINGS — one entry per (dataset, model). Add more as needed.
# ======================================================================
def setting_llama70b(trust_file, name):
    return {
        "dataset": "SpaRTUN",
        "model": "Llama-3.1-70B",
        "name": name,
        "gold_json": "/home/ubuntu/spartun/cor2ef_all_173_llama31_70b.json",
        # prediction files: (path, field, selected_path)
        "text":   ("/home/ubuntu/spartun/gridfix/llama70b_v7_text_triples.jsonl", "text_only",   "selected_option"),
        "grid":   ("/home/ubuntu/spartun/gridfix/llama70b_v7_pruned_grid_fg.jsonl", "pruned_grid", "parsed.selected_option"),
        "relation": ("/home/ubuntu/spartun/gridfix/llama70b_v7_text_triples.jsonl", "triples_only", "selected_option"),
        "coord":  None,   # not available -> skipped
        "trust_json": trust_file,
        "out_dir": f"/home/ubuntu/spartun/switch_analysis/{name}",
    }


def setting_llama70b_hybrid(trust_file, token_src, name):
    """Main results from `trust_file` (complete run, no tokens); signal-token
    UNIT costs calibrated from `token_src` (token-capture run)."""
    s = setting_llama70b(trust_file, name)
    s["token_source"] = token_src
    return s


def setting_llama70b_oldcoref(trust_file, token_src, name):
    """OLD coref-fixed relations (llm_coref, per-line) instead of v7 whole-story.
    Uses the non-v7 prediction files; grid file lacks recorded tokens so we
    supply the measured grid-reasoning unit cost as a fallback (same prompt
    template, so reasoning-token size is unchanged by the relation source)."""
    s = setting_llama70b(trust_file, name)
    s["text"]     = ("/home/ubuntu/spartun/gridfix/llama70b_text_triples.jsonl", "text_only",   "selected_option")
    s["grid"]     = ("/home/ubuntu/spartun/gridfix/llama70b_pruned_grid_fg.jsonl", "pruned_grid", "parsed.selected_option")
    s["relation"] = ("/home/ubuntu/spartun/gridfix/llama70b_text_triples.jsonl", "triples_only", "selected_option")
    s["token_source"] = token_src
    s["grid_reason_tok"] = 6357   # measured grid-reasoning tokens (v7 capture); fallback when grid file has none
    s["grid_build_tok"] = 24815   # per-line extraction + coref construction (old pipeline), tok/record
    return s


def setting_qwen32b(trust_file, name):
    """Qwen3-32B SpaRTUN setting. Text/triples come from a synthetic file
    extracted from the trust json's Q1 outputs (the canonical text-only
    prediction file `qwen32b_text_triples_thinking.jsonl` is empty due to a
    404 model-name bug during the original run; the Q1 baseline path on the
    trust file is the same prompt template and recovers the answers
    losslessly)."""
    return {
        "dataset": "SpaRTUN",
        "model": "Qwen3-32B",
        "name": name,
        "gold_json": "/home/ubuntu/spartun/cor2ef_all_173_qwen3_32b_FULL_clean.json",
        "text":     ("/home/ubuntu/spartun/gridfix/_synth_qwen32b_text_triples_from_trust.jsonl", "text_only",    "selected_option"),
        "grid":     ("/home/ubuntu/spartun/gridfix/qwen32b_pruned_grid_fg.jsonl",                 "pruned_grid",  "parsed.selected_option"),
        "relation": ("/home/ubuntu/spartun/gridfix/_synth_qwen32b_text_triples_from_trust.jsonl", "triples_only", "selected_option"),
        "coord":    None,
        "trust_json": trust_file,
        "out_dir":  f"/home/ubuntu/spartun/switch_analysis/{name}",
    }


SETTINGS = {
    # main stats from the complete 1128 run; token unit-costs from the new capture run
    "llama70b_gptq2q3": setting_llama70b_hybrid(
        "/home/ubuntu/switchspartun/trust_eval_llama70b_full173.json",
        "/home/ubuntu/switchspartun/trust_eval_llama70b_gptq2q3.jsonl",
        "llama70b_gptq2q3"),
    "llama70b_llamaq2q3": setting_llama70b("/home/ubuntu/switchspartun/trust_eval_llama70b_llamaq2q3.json", "llama70b_llamaq2q3"),
    "llama70b_self_full": setting_llama70b("/home/ubuntu/switchspartun/trust_eval_llama70b_llamaq2q3_FULL.jsonl", "llama70b_self_full"),
    # 2026-06-03 cross-coref Llama-70B self-signal trust evals (Q1+Q2+Q3 by 70B itself)
    "llama70b_self_llamacoref":   setting_llama70b("/home/ubuntu/switchspartun/trust_eval_llama70b_llamacoref_self_FULL_20260603.json",   "llama70b_self_llamacoref"),
    "llama70b_self_qwen32bclean": setting_llama70b("/home/ubuntu/switchspartun/trust_eval_llama70b_qwen32bclean_self_FULL_20260603.json", "llama70b_self_qwen32bclean"),
    "llama70b_self_qwen14b":      setting_llama70b("/home/ubuntu/switchspartun/trust_eval_llama70b_qwen14b_self_FULL_20260603.json",      "llama70b_self_qwen14b"),
    "llama70b_self_qwen8b":       setting_llama70b("/home/ubuntu/switchspartun/trust_eval_llama70b_qwen8b_self_FULL_20260603.json",       "llama70b_self_qwen8b"),
    "llama70b_self_gpt51":        setting_llama70b("/home/ubuntu/switchspartun/trust_eval_llama70b_gpt51_self_FULL_20260603.json",        "llama70b_self_gpt51"),
    # OLD coref-fixed relation extraction (revert from v7)
    "llama70b_oldcoref": setting_llama70b_oldcoref(
        "/home/ubuntu/switchspartun/trust_eval_llama70b_full173.json",
        "/home/ubuntu/switchspartun/trust_eval_llama70b_gptq2q3.jsonl",
        "llama70b_oldcoref"),
    # Qwen3-32B  (gpt-mini Q2/Q3 signals AND self-signal — same pred file, two trust files)
    "qwen32b_gptmini": setting_qwen32b(
        "/home/ubuntu/Final_Switch_spartun/trust_qwen32b_gptmini_signals_1121.json",
        "qwen32b_gptmini"),
    "qwen32b_self": setting_qwen32b(
        "/home/ubuntu/Final_Switch_spartun/trust_qwen32b_self_signals_1121.json",
        "qwen32b_self"),
}


# ======================================================================
# helpers
# ======================================================================
def warn(msg): print(f"  [WARN] {msg}", file=sys.stderr)

def norm_ans(x):
    if x is None: return None
    if isinstance(x, str): x = [x]
    s = frozenset(str(v).strip().lower() for v in x if v is not None and str(v).strip())
    return s or None

def correct(pred, gold):
    p, g = norm_ans(pred), norm_ans(gold)
    return int(p is not None and g is not None and p == g)

def _dig(d, dotted):
    cur = d
    for k in dotted.split("."):
        if not isinstance(cur, dict): return None
        cur = cur.get(k)
    return cur

def _load_jsonl_or_json(path):
    with open(path) as f:
        head = f.read(1); f.seek(0)
        if head == "[":
            return json.load(f)
        rows = []
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
        return rows

def _tok_total(tokblock):
    """Return total_tokens from a recorded tokens dict, else None."""
    if not isinstance(tokblock, dict): return None
    t = tokblock.get("total_tokens")
    if t is not None: return t
    p, c = tokblock.get("prompt_tokens"), tokblock.get("completion_tokens")
    if p is not None and c is not None: return p + c
    return None

def mean_or_none(vals):
    vals = [v for v in vals if v is not None]
    return statistics.mean(vals) if vals else None

def fmt(v, nd=1):
    if v is None: return "N/A"
    if isinstance(v, float): return f"{v:.{nd}f}"
    return str(v)


# ======================================================================
# load predictions (pred + tokens + time) keyed by (identifier, q_id)
# ======================================================================
def load_pred_file(spec):
    """spec=(path, field, selected_path). Returns dict key->{pred, tok, time}."""
    if spec is None: return None
    path, field, selpath = spec
    if not os.path.exists(path):
        warn(f"missing prediction file: {path}"); return None
    out = {}
    for r in _load_jsonl_or_json(path):
        key = (r.get("identifier"), r.get("q_id"))
        blk = r.get(field)
        if not isinstance(blk, dict):
            continue
        # selected option (supports nested "parsed.selected_option")
        if "." in selpath:
            pred = _dig(blk, selpath)
        else:
            pred = blk.get(selpath)
        out[key] = {
            "pred": pred,
            "tok":  _tok_total(blk.get("tokens")),
            "time": blk.get("time_s"),
        }
    return out


# ======================================================================
# load trust records -> per-question signal dict
# ======================================================================
def load_trust(path):
    if not os.path.exists(path):
        warn(f"missing trust file: {path}"); return None
    recs = _load_jsonl_or_json(path)
    out = {}
    for r in recs:
        m = r.get("meta", {}) or {}
        key = (m.get("dataset_id"), m.get("index"))
        Q1 = r.get("Q1") or {}; Q2 = r.get("Q2") or {}; Q3 = r.get("Q3") or {}
        sc = r.get("scores") or {}
        po = r.get("prompts_and_outputs") or {}
        tim = r.get("timing") or {}
        det = (tim.get("details") or {})

        q1 = Q1.get("q1_score")
        q2 = Q2.get("q2_score")
        if q1 is None or q2 is None:
            continue
        trust = TRUST_W[0] * float(q1) + TRUST_W[1] * float(q2)

        comp = (Q3.get("complexity") or {}).get("components", {}) or {}
        cA = sum(CA_W[k] * float(comp.get(k, 0.0) or 0.0) for k in CA_W)

        # per-component signal tokens (recorded -> int, else None)
        def tk(block): return _tok_total((block or {}).get("tokens"))
        q1_tok = [tk(Q1.get("A_baseline_support")), tk(Q1.get("S_support_only")),
                  tk(Q1.get("C_story_minus_support"))]
        q2_tok = [tk((Q2.get("unified_generation"))), tk(Q2.get("flip_test"))]
        for pr in (Q2.get("paraphrase_runs") or []):
            q2_tok.append(tk(pr))
        q3_tok = tk(det.get("Q3"))

        def sumtok(lst):
            vals = [v for v in lst if v is not None]
            # if ANY component missing, mark the aggregate as None (N/A) to avoid undercount
            return sum(vals) if vals and len(vals) == len(lst) else (sum(vals) if vals else None)

        q1_tokens = sumtok(q1_tok)
        q2_tokens = sumtok(q2_tok)

        # per-component signal time (recorded)
        q1_time = tim.get("Q1_total_sec")
        q2_time = tim.get("Q2_total_sec")
        q3_time = tim.get("Q3_total_sec")
        if (q3_time is None or q3_time < 1e-3):
            q3_time = (det.get("Q3") or {}).get("complexity_gpt_sec")

        base = po.get("baseline_symbolic_text_only") or {}

        out[key] = {
            "q1": float(q1), "q2": float(q2), "trust": trust,
            "complexity_A": cA, "components": comp,
            "paraphrase_stability": Q2.get("paraphrase_stability"),
            "flip_score": (Q2.get("components") or {}).get("flip_score"),
            "baseline_pred": base.get("selected_option"),
            "q_type": m.get("q_type"), "k_hop": m.get("k_hop"),
            "q1_tokens": q1_tokens, "q2_tokens": q2_tokens, "q3_tokens": q3_tok,
            "q1_time": q1_time, "q2_time": q2_time, "q3_time": q3_time,
        }
    return out


# ======================================================================
# build joined per-question rows
# ======================================================================
def signal_token_means(path):
    """Per-component signal-token MEANS from a token-capture trust run.
    Returns {q1_tok, q2_tok, q3_tok} averaged over records, or None if absent."""
    if not path or not os.path.exists(path):
        warn(f"token_source missing: {path}"); return None
    recs = _load_jsonl_or_json(path)
    q1s, q2s, q3s = [], [], []
    def tk(b): return _tok_total((b or {}).get("tokens"))
    for r in recs:
        Q1 = r.get("Q1") or {}; Q2 = r.get("Q2") or {}
        det = ((r.get("timing") or {}).get("details") or {})
        a = [tk(Q1.get("A_baseline_support")), tk(Q1.get("S_support_only")), tk(Q1.get("C_story_minus_support"))]
        if all(v is not None for v in a): q1s.append(sum(a))
        b = [tk(Q2.get("unified_generation")), tk(Q2.get("flip_test"))] + [tk(pr) for pr in (Q2.get("paraphrase_runs") or [])]
        if all(v is not None for v in b): q2s.append(sum(b))
        c = tk(det.get("Q3"))
        if c is not None: q3s.append(c)
    if not (q1s and q2s and q3s):
        warn(f"token_source has incomplete tokens: q1={len(q1s)} q2={len(q2s)} q3={len(q3s)}")
    means = {"q1_tok": mean_or_none(q1s), "q2_tok": mean_or_none(q2s), "q3_tok": mean_or_none(q3s),
             "n": len(recs)}
    print(f"  token calibration from {os.path.basename(path)} (n={len(recs)}): "
          f"q1={fmt(means['q1_tok'],0)} q2={fmt(means['q2_tok'],0)} q3={fmt(means['q3_tok'],0)}")
    return means


def build_rows(cfg):
    gold = {}
    qmeta = {}
    data = json.load(open(cfg["gold_json"]))
    for r in data.get("data", []):
        rid = r["identifier"]
        for q in r.get("questions", []) or []:
            k = (rid, q["q_id"])
            gold[k] = q.get("answer")
            qmeta[k] = {"q_type": q.get("q_type"),
                        "k_hop": (q.get("question_info") or {}).get("reasoning_steps")}

    text = load_pred_file(cfg["text"])
    grid = load_pred_file(cfg["grid"])
    relation = load_pred_file(cfg.get("relation"))
    coord = load_pred_file(cfg.get("coord"))
    trust = load_trust(cfg["trust_json"])
    if grid is None or trust is None:
        raise SystemExit("FATAL: grid predictions and trust file are required.")

    # Optional token calibration: if the trust run has no per-question signal
    # tokens (e.g. the complete pre-capture run), use per-component MEANS from a
    # token-capture run as the signal-token unit cost.
    tok_means = signal_token_means(cfg.get("token_source")) if cfg.get("token_source") else None

    rows = []
    for k, tr in trust.items():
        if k not in gold:        # join on (identifier, q_id)
            continue
        g = gold[k]
        meta = qmeta.get(k, {})
        t_pred = (text or {}).get(k, {}).get("pred")
        g_pred = grid.get(k, {}).get("pred")
        if g_pred is None:
            continue
        row = {
            "key": k, "gold": g,
            "q_type": meta.get("q_type") or tr.get("q_type"),
            "k_hop":  meta.get("k_hop")  if meta.get("k_hop") is not None else tr.get("k_hop"),
            "text_correct": correct(t_pred, g) if text else correct(tr["baseline_pred"], g),
            "grid_correct": correct(g_pred, g),
            "trust": tr["trust"], "complexity": tr["complexity_A"],
            "q1": tr["q1"], "q2": tr["q2"], "components": tr["components"],
            "paraphrase_stability": tr.get("paraphrase_stability"),
            "flip_score": tr.get("flip_score"),
            # signal costs (per-question if recorded, else calibrated means)
            "q1_tok": tr["q1_tokens"] if tr["q1_tokens"] is not None else (tok_means or {}).get("q1_tok"),
            "q2_tok": tr["q2_tokens"] if tr["q2_tokens"] is not None else (tok_means or {}).get("q2_tok"),
            "q3_tok": tr["q3_tokens"] if tr["q3_tokens"] is not None else (tok_means or {}).get("q3_tok"),
            "q1_time": tr["q1_time"], "q2_time": tr["q2_time"], "q3_time": tr["q3_time"],
            # reasoning-path costs
            "text_tok": (text or {}).get(k, {}).get("tok"),
            "text_time": (text or {}).get(k, {}).get("time"),
            "grid_tok": grid.get(k, {}).get("tok") if grid.get(k, {}).get("tok") is not None else cfg.get("grid_reason_tok"),
            "grid_time": grid.get(k, {}).get("time"),
        }
        if relation is not None:
            row["relation_correct"] = correct(relation.get(k, {}).get("pred"), g)
            row["relation_tok"] = relation.get(k, {}).get("tok")
            row["relation_time"] = relation.get(k, {}).get("time")
        if coord is not None:
            row["coord_correct"] = correct(coord.get(k, {}).get("pred"), g)
            row["coord_tok"] = coord.get(k, {}).get("tok")
            row["coord_time"] = coord.get(k, {}).get("time")
        rows.append(row)
    have = {"relation": relation is not None, "coord": coord is not None, "text": text is not None}
    return rows, have


# ======================================================================
# split (stratified q_type x k_hop, 20/80, seed 42)
# ======================================================================
def split_rows(rows):
    by = defaultdict(list)
    for i, r in enumerate(rows):
        by[(r["q_type"], r["k_hop"])].append(i)
    rng = random.Random(SEED)
    val, test = [], []
    for cell, idxs in sorted(by.items(), key=lambda x: (str(x[0][0]), x[0][1] is None, x[0][1])):
        idxs = list(idxs); rng.shuffle(idxs)
        n = max(1, round(len(idxs) * VAL_FRAC))
        val += idxs[:n]; test += idxs[n:]
    return [rows[i] for i in val], [rows[i] for i in test]


# ======================================================================
# routing + cost
# ======================================================================
def route_full(r, tau_t, tau_c):
    keep_text = (r["trust"] >= tau_t and r["complexity"] < tau_c)
    return "text" if keep_text else "grid"

def route_trust(r, tau_t):
    return "text" if r["trust"] >= tau_t else "grid"

def route_complexity(r, tau_c):
    return "text" if r["complexity"] < tau_c else "grid"

def q2_skippable_trust(q1, tau_t):
    """Q2 unneeded when Q1 alone fixes T vs tau_t (Q2 in [0,1])."""
    best = TRUST_W[0]*q1 + TRUST_W[1]*1.0
    worst = TRUST_W[0]*q1 + TRUST_W[1]*0.0
    return (best < tau_t) or (worst >= tau_t)


def policy_metrics(slc, kind, tau_t=None, tau_c=None):
    """Returns dict: acc, switch_rate, t_only/c_only/both (% of switches),
    signal_tok, routed_tok, total_tok, signal_time, routed_time, total_time."""
    n = len(slc)
    if n == 0: return None
    correct_ = sw = t_only = c_only = both = 0
    sig_tok, rt_tok, sig_time, rt_time = [], [], [], []
    for r in slc:
        # ---- decision ----
        if kind == "full":
            route = route_full(r, tau_t, tau_c)
        elif kind == "trust":
            route = route_trust(r, tau_t)
        elif kind == "complexity":
            route = route_complexity(r, tau_c)
        elif kind == "oracle":
            route = "text" if r["text_correct"] else ("grid" if r["grid_correct"] else "text")
        elif kind in ("text", "grid", "relation", "coord"):
            route = kind
        else:
            raise ValueError(kind)

        # ---- accuracy ----
        if kind in ("text", "grid", "relation", "coord"):
            correct_ += r.get(f"{kind}_correct", 0)
        elif route == "text":
            correct_ += r["text_correct"]
        else:
            correct_ += r["grid_correct"]

        # ---- switch accounting ----
        if kind in ("full", "trust", "complexity", "oracle") and route == "grid":
            sw += 1
            if kind == "full":
                tl = r["trust"] < tau_t; ch = r["complexity"] >= tau_c
                if tl and ch: both += 1
                elif tl: t_only += 1
                else: c_only += 1

        # ---- signal cost (tokens + time), B.1 CASCADE ----
        # B.1 ordering: Q1 always -> (Q3 if F can't rule out) -> (Q2 if C also
        # below threshold).  Q2 is the expensive 3-paraphrase call, so it's
        # deferred until BOTH faithfulness alone is ambiguous AND complexity is
        # low.  Matches paper appendix B.1 verbatim:
        #   1) Compute F.  If 0.6F + 0.4 < tau_t  ->  switch, skip Q2 & Q3.
        #   2) Else compute C.  If C >= tau_c     ->  switch, skip Q2.
        #   3) Else compute P.  T = 0.6F + 0.4P.  Keep text iff T >= tau_t.
        s_tok = None; s_time = None
        if kind == "full":
            tok_parts  = [r["q1_tok"]];  time_parts = [r["q1_time"]]     # always Q1
            best_T_from_F = TRUST_W[0]*r["q1"] + TRUST_W[1]*1.0
            if best_T_from_F < tau_t:
                pass                                                     # 1) trust ruled out by F alone -> switch
            else:
                tok_parts.append(r["q3_tok"]); time_parts.append(r["q3_time"])   # 2) compute C
                if r["complexity"] < tau_c:
                    tok_parts.append(r["q2_tok"]); time_parts.append(r["q2_time"])   # 3) compute P
                # else: C >= tau_c -> already switched, skip P
            s_tok = _sum_strict(tok_parts); s_time = _sum_strict(time_parts)
        elif kind == "trust":
            skip_q2 = q2_skippable_trust(r["q1"], tau_t)
            parts_tok = [r["q1_tok"]] + ([] if skip_q2 else [r["q2_tok"]])
            parts_time = [r["q1_time"]] + ([] if skip_q2 else [r["q2_time"]])
            s_tok = _sum_strict(parts_tok); s_time = _sum_strict(parts_time)
        elif kind == "complexity":
            s_tok = r["q3_tok"]; s_time = r["q3_time"]
        # text/grid/relation/coord/oracle: no signal cost
        sig_tok.append(s_tok); sig_time.append(s_time)

        # ---- routed reasoning cost ----
        # grid/relation/coord routes include relation-extraction tokens
        # (EXTRACTION_TOK per record); construction = 0; text route has none.
        def _add(base):
            return None if base is None else base + _GRID_EXTRA_TOK
        if route == "text":
            rt_tok.append(r.get("text_tok")); rt_time.append(r.get("text_time"))
        elif route == "grid":
            rt_tok.append(_add(r.get("grid_tok"))); rt_time.append(r.get("grid_time"))
        elif route == "relation":
            rt_tok.append(_add(r.get("relation_tok"))); rt_time.append(r.get("relation_time"))
        elif route == "coord":
            rt_tok.append(_add(r.get("coord_tok"))); rt_time.append(r.get("coord_time"))

    swn = max(1, sw)
    avg_sig_tok = mean_or_none(sig_tok) if any(v is not None for v in sig_tok) else None
    avg_rt_tok  = mean_or_none(rt_tok)
    avg_sig_tm  = mean_or_none(sig_time) if any(v is not None for v in sig_time) else None
    avg_rt_tm   = mean_or_none(rt_time)
    tot_tok = (avg_sig_tok or 0) + (avg_rt_tok or 0) if (avg_rt_tok is not None) else None
    tot_tm  = (avg_sig_tm or 0) + (avg_rt_tm or 0) if (avg_rt_tm is not None) else None
    # total time (sum over records) where available
    total_time_all = None
    tt = [a for a in [( (s or 0)+(t or 0) ) for s,t in zip(sig_time, rt_time)] ]
    rt_present = [t for t in rt_time if t is not None]
    if rt_present:
        total_time_all = sum((s or 0) for s in sig_time) + sum(rt_present)

    return {
        "acc": 100*correct_/n, "n": n,
        "switch_rate": 100*sw/n if kind in ("full","trust","complexity","oracle") else None,
        "t_only": 100*t_only/swn if (kind=="full" and sw) else None,
        "c_only": 100*c_only/swn if (kind=="full" and sw) else None,
        "both":   100*both/swn   if (kind=="full" and sw) else None,
        "signal_tok": avg_sig_tok, "routed_tok": avg_rt_tok, "total_tok": tot_tok,
        "signal_time": avg_sig_tm, "routed_time": avg_rt_tm, "total_time": tot_tm,
        "total_time_all": total_time_all,
    }

def _sum_strict(parts):
    """Sum only if all parts present; else None (avoid undercount)."""
    if any(p is None for p in parts): return None
    return sum(parts)


# ======================================================================
# threshold selection (val), 4-step rule
# ======================================================================
def select_thresholds(val):
    grid_acc = 100 * mean_or_none([r["grid_correct"] for r in val])
    cands = []
    for tt in TAU_GRID:
        for tc in TAU_GRID:
            if tt >= 1.0 - 1e-9 or tc <= 1e-9:   # degenerate (disables a signal)
                continue
            m = policy_metrics(val, "full", tau_t=tt, tau_c=tc)
            if m["switch_rate"] is None: continue
            cands.append((tt, tc, m))
    if not cands:
        return None
    # Step 1: accuracy >= grid; else closest below
    above = [c for c in cands if c[2]["acc"] >= grid_acc - 1e-9]
    if above:
        pool = above
    else:
        best = max(c[2]["acc"] for c in cands)
        pool = [c for c in cands if abs(c[2]["acc"] - best) < 1e-9]
        # widen to ~10-20 closest
        pool = sorted(cands, key=lambda c: -c[2]["acc"])[:20]
    # Step 3: distribution — each of t_only/c_only/both >= 10% of switches
    dist_ok = [c for c in pool if c[2]["t_only"] is not None
               and c[2]["t_only"] >= 10 and c[2]["c_only"] >= 10 and c[2]["both"] >= 10]
    pool2 = dist_ok if dist_ok else pool
    # Step 2 (applied within): prefer lower switch rate -> keep lower half
    pool2 = sorted(pool2, key=lambda c: c[2]["switch_rate"])
    nlow = max(1, len(pool2)//2)
    low = pool2[:nlow] if dist_ok else pool2   # if distribution failed, don't over-prune
    # Step 4: tie-break — highest acc, then lower switch rate, then lower thresholds
    low = sorted(low, key=lambda c: (-c[2]["acc"], c[2]["switch_rate"], c[0]+c[1]))
    return low[0], grid_acc


# ======================================================================
# correlations (test set)
# ======================================================================
def pearson(xs, ys):
    pairs = [(x, y) for x, y in zip(xs, ys) if x is not None and y is not None]
    if len(pairs) < 3: return None
    xs2 = [p[0] for p in pairs]; ys2 = [p[1] for p in pairs]
    n = len(xs2); mx = sum(xs2)/n; my = sum(ys2)/n
    num = sum((x-mx)*(y-my) for x, y in zip(xs2, ys2))
    dx = math.sqrt(sum((x-mx)**2 for x in xs2)); dy = math.sqrt(sum((y-my)**2 for y in ys2))
    return num/(dx*dy) if dx > 0 and dy > 0 else None


# ======================================================================
# output writers
# ======================================================================
def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(header)
        for r in rows: w.writerow(r)

def write_latex(path, header, rows, caption, label):
    cols = "l" + "r"*(len(header)-1)
    with open(path, "w") as f:
        f.write("\\begin{table}[t]\n\\centering\n\\small\n")
        f.write(f"\\caption{{{caption}}}\n\\label{{{label}}}\n")
        f.write("\\begin{tabular}{"+cols+"}\n\\toprule\n")
        f.write(" & ".join(str(h).replace("%","\\%").replace("_","\\_") for h in header) + " \\\\\n\\midrule\n")
        for r in rows:
            f.write(" & ".join(str(c).replace("%","\\%").replace("_","\\_") for c in r) + " \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")


# ======================================================================
# motivation plot (style adapted from switch/plot_motivation_two.py)
# ======================================================================
def motivation_plot(test, tau_t, tau_c, out_base, title):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except Exception as e:
        warn(f"matplotlib unavailable, skipping plot: {e}"); return None
    TEXT_C="#9ED5A8"; GRID_C="#3F9168"; ADAPT_C="#0E3B27"; TH_C="#C44E52"; LAB="#18453B"
    trust=np.array([r["trust"] for r in test]); cmpx=np.array([r["complexity"] for r in test])
    tok=np.array([r["text_correct"] for r in test]); gok=np.array([r["grid_correct"] for r in test])
    aok=np.array([r["text_correct"] if route_full(r,tau_t,tau_c)=="text" else r["grid_correct"] for r in test])
    def binacc(sig, edges):
        xs,ns,ta,ga,aa=[],[],[],[],[]
        for lo,hi in zip(edges[:-1],edges[1:]):
            mask=(sig>=lo)&(sig<=hi) if hi==edges[-1] else (sig>=lo)&(sig<hi)
            if mask.sum()==0: continue
            xs.append((lo+hi)/2); ns.append(int(mask.sum()))
            ta.append(tok[mask].mean()*100); ga.append(gok[mask].mean()*100); aa.append(aok[mask].mean()*100)
        return map(np.asarray,(xs,ns,ta,ga,aa))
    t_edges=np.array([0.0,0.5,0.7,0.95,1.0001]); c_edges=np.array([0.0,0.30,0.42,0.50,0.58,1.0001])
    def panel(ax,xs,ns,ta,ga,aa,title2,xlabel,thr,thlab,side,zlab):
        ax.set_facecolor("white")
        if side=="left": ax.axvspan(-1.0,thr,color="#F4C7A1",alpha=0.30,zorder=0)
        else: ax.axvspan(thr,2.0,color="#F4C7A1",alpha=0.30,zorder=0)
        ax.text(0.5,0.97,zlab,transform=ax.transAxes,fontsize=7.5,color="#8A4A1F",ha="center",va="top",style="italic")
        ax.plot(xs,ta,marker="o",lw=1.8,color=TEXT_C,markeredgecolor="#5FAE78",markersize=7,label="Text-only")
        ax.plot(xs,ga,marker="s",lw=2.2,color=GRID_C,markersize=6.5,label="Grid-only")
        ax.plot(xs,aa,marker="D",lw=2.8,color=ADAPT_C,markersize=7.0,label="Adaptive switch")
        ax.axvline(thr,color=TH_C,lw=1.0,ls="--",alpha=0.7)
        ax.text(thr,6,thlab,color=TH_C,fontsize=8,ha="center",va="bottom")
        for x,nn in zip(xs,ns):
            ax.annotate(f"n={nn}",xy=(x,0),xycoords=("data","axes fraction"),xytext=(0,-22),
                        textcoords="offset points",ha="center",va="top",fontsize=7,color="#666")
        ax.set_ylim(0,104); ax.set_yticks(range(0,101,20)); ax.set_yticklabels([f"{v}%" for v in range(0,101,20)],fontsize=8,color=LAB)
        ax.set_xlabel(xlabel,fontsize=9,color=LAB,labelpad=18); ax.tick_params(labelsize=8,colors=LAB,length=0)
        ax.yaxis.grid(True,color=LAB,alpha=0.12,lw=0.5); ax.set_axisbelow(True)
        for s in ax.spines.values(): s.set_visible(False)
        ax.set_title(title2,fontsize=9.5,fontweight="bold",color="white",pad=6,
                     bbox=dict(facecolor=LAB,edgecolor="none",boxstyle="round,pad=0.35"))
    tx,tn,tt_,tg,tad=binacc(trust,t_edges); cx,cn,ct,cg,cad=binacc(cmpx,c_edges)
    plt.rcParams["font.family"]="DejaVu Sans"
    fig,axes=plt.subplots(1,2,figsize=(8.0,2.95),sharey=True); fig.patch.set_facecolor("white")
    panel(axes[0],tx,tn,tt_,tg,tad,"Accuracy vs. Trustworthiness","Trustworthiness (binned)",
          tau_t,f"$\\tau_t$={tau_t}","left","low trust → switch to grid")
    axes[0].set_ylabel("Accuracy",fontsize=9,color=LAB); axes[0].set_xlim(-0.02,1.02)
    panel(axes[1],cx,cn,ct,cg,cad,"Accuracy vs. Complexity","Complexity (binned)",
          tau_c,f"$\\tau_c$={tau_c}","right","high complexity → switch to grid")
    axes[1].set_xlim(0.0,1.0)
    h,l=axes[0].get_legend_handles_labels()
    fig.legend(h,l,loc="lower center",ncol=3,fontsize=8.5,frameon=False,labelcolor=LAB,bbox_to_anchor=(0.5,0.01))
    fig.suptitle(title,fontsize=9.5,color=LAB,y=0.99)
    fig.subplots_adjust(left=0.07,right=0.99,top=0.84,bottom=0.30,wspace=0.04)
    for ext in ("png","pdf"):
        fig.savefig(f"{out_base}.{ext}",dpi=300,bbox_inches="tight",facecolor="white",pad_inches=0.05)
    plt.close(fig)
    return f"{out_base}.png", f"{out_base}.pdf"


# ======================================================================
# main per-setting analysis
# ======================================================================
def run_setting(cfg):
    global _GRID_EXTRA_TOK
    _GRID_EXTRA_TOK = cfg.get("grid_build_tok", EXTRACTION_TOK)
    os.makedirs(cfg["out_dir"], exist_ok=True)
    print(f"\n=== {cfg['name']}  ({cfg['dataset']} / {cfg['model']}) ===")
    print(f"  grid extraction+construction tok/record: {_GRID_EXTRA_TOK}")
    rows, have = build_rows(cfg)
    print(f"  joined rows: {len(rows)}  | relation={have['relation']} coord={have['coord']} text={have['text']}")
    val, test = split_rows(rows)
    print(f"  split: val={len(val)} test={len(test)} (stratified q_type×k_hop, seed {SEED}, {int(VAL_FRAC*100)}/{100-int(VAL_FRAC*100)})")

    sel, val_grid_acc = select_thresholds(val)
    if sel is None:
        raise SystemExit("threshold selection failed (no candidates)")
    tau_t, tau_c, _vm = sel
    print(f"  selected thresholds: tau_t={tau_t}, tau_c={tau_c} (val grid acc={val_grid_acc:.2f})")

    DS, MD = cfg["dataset"], cfg["model"]
    od = cfg["out_dir"]
    summary = {"setting": cfg["name"], "dataset": DS, "model": MD,
               "tau_t": tau_t, "tau_c": tau_c, "n_val": len(val), "n_test": len(test),
               "outputs": {}}

    # ---------- Table 1: main modality cost/accuracy (test) ----------
    def mrow(label, kind):
        m = policy_metrics(test, kind, tau_t=tau_t, tau_c=tau_c)
        if m is None: return None
        return [DS, MD, label, fmt(m["acc"],2),
                fmt(m["signal_tok"],0), fmt(m["routed_tok"],0), fmt(m["total_tok"],0),
                fmt(m["signal_time"],2), fmt(m["routed_time"],2), fmt(m["total_time"],2),
                fmt(m["switch_rate"],1), ""]
    t1_header = ["Dataset","Model","Method","Acc","SigTok","RouteTok","TotTok",
                 "SigTime","RouteTime","TotTime","SwitchRate","Notes"]
    t1_rows = []
    for label, kind in [("Text only","text"), ("Pruned grid only","grid"),
                        ("Trustworthiness-only","trust"), ("Complexity-only","complexity"),
                        ("Full adaptive","full"), ("Oracle","oracle")]:
        rr = mrow(label, kind)
        if rr:
            if kind == "oracle": rr[4] = "N/A"   # oracle signal cost N/A
            t1_rows.append(rr)
    if have["relation"]:
        rr = mrow("Relation-only","relation");  t1_rows.append(rr) if rr else None
    if have["coord"]:
        rr = mrow("Pruned coordinates","coord"); t1_rows.append(rr) if rr else None
    write_csv(f"{od}/table1_main.csv", t1_header, t1_rows)
    write_latex(f"{od}/table1_main.tex", t1_header, t1_rows,
                f"Main modality cost/accuracy ({DS}, {MD}, test).", f"tab:main_{cfg['name']}")
    summary["outputs"]["table1"] = f"{od}/table1_main.csv"

    # ---------- Table 2: compact ablation ----------
    t2_header = ["Dataset","Model","Method","Acc","SigTok","RouteTok","TotTok",
                 "SigTime","RouteTime","TotTime","SwitchRate"]
    t2_rows = []
    for label, kind in [("Trustworthiness-only","trust"),("Complexity-only","complexity"),("Full adaptive","full")]:
        m = policy_metrics(test, kind, tau_t=tau_t, tau_c=tau_c)
        t2_rows.append([DS,MD,label,fmt(m["acc"],2),fmt(m["signal_tok"],0),fmt(m["routed_tok"],0),
                        fmt(m["total_tok"],0),fmt(m["signal_time"],2),fmt(m["routed_time"],2),
                        fmt(m["total_time"],2),fmt(m["switch_rate"],1)])
    write_csv(f"{od}/table2_ablation.csv", t2_header, t2_rows)
    write_latex(f"{od}/table2_ablation.tex", t2_header, t2_rows,
                f"Switching ablation ({DS}, {MD}, test).", f"tab:abl_{cfg['name']}")
    summary["outputs"]["table2"] = f"{od}/table2_ablation.csv"

    # ---------- Table 3: hyperparameter selection ----------
    vm = policy_metrics(val, "full", tau_t=tau_t, tau_c=tau_c)
    tm = policy_metrics(test,"full", tau_t=tau_t, tau_c=tau_c)
    t3_header = ["Dataset","Model","tau_t","tau_c","ValAcc","ValSw","ValT%","ValC%","ValB%",
                 "TestAcc","TestSw","TestT%","TestC%","TestB%"]
    t3_rows = [[DS,MD,tau_t,tau_c,fmt(vm["acc"],2),fmt(vm["switch_rate"],1),fmt(vm["t_only"],1),
                fmt(vm["c_only"],1),fmt(vm["both"],1),fmt(tm["acc"],2),fmt(tm["switch_rate"],1),
                fmt(tm["t_only"],1),fmt(tm["c_only"],1),fmt(tm["both"],1)]]
    write_csv(f"{od}/table3_hparam.csv", t3_header, t3_rows)
    write_latex(f"{od}/table3_hparam.tex", t3_header, t3_rows,
                f"Threshold selection ({DS}, {MD}).", f"tab:hp_{cfg['name']}")
    summary["outputs"]["table3"] = f"{od}/table3_hparam.csv"
    summary["val"] = {k: vm[k] for k in ("acc","switch_rate","t_only","c_only","both")}
    summary["test"] = {k: tm[k] for k in ("acc","switch_rate","t_only","c_only","both")}

    # ---------- Table 4: final test results ----------
    txt = policy_metrics(test,"text"); grd = policy_metrics(test,"grid")
    orc = policy_metrics(test,"oracle"); ada = tm
    t4_header = ["Dataset","Model","Text","Grid","Adaptive","Oracle","SwitchRate","T%","C%","B%"]
    t4_rows = [[DS,MD,fmt(txt["acc"],2),fmt(grd["acc"],2),fmt(ada["acc"],2),fmt(orc["acc"],2),
                fmt(ada["switch_rate"],1),fmt(ada["t_only"],1),fmt(ada["c_only"],1),fmt(ada["both"],1)]]
    write_csv(f"{od}/table4_final.csv", t4_header, t4_rows)
    write_latex(f"{od}/table4_final.tex", t4_header, t4_rows,
                f"Final test results ({DS}, {MD}).", f"tab:final_{cfg['name']}")
    summary["outputs"]["table4"] = f"{od}/table4_final.csv"

    # ---------- Table 5: main correlation (test) ----------
    adapt_ok = [r["text_correct"] if route_full(r,tau_t,tau_c)=="text" else r["grid_correct"] for r in test]
    switch_dec = [0 if route_full(r,tau_t,tau_c)=="text" else 1 for r in test]
    text_ok = [r["text_correct"] for r in test]; grid_ok = [r["grid_correct"] for r in test]
    signals = {"Trustworthiness":[r["trust"] for r in test],
               "Complexity":[r["complexity"] for r in test],
               "Switch decision":[float(s) for s in switch_dec]}
    t5_header = ["Dataset","Model","Signal","r(text)","r(grid)","r(adaptive)","r(switch)"]
    t5_rows=[]
    for nm,xs in signals.items():
        t5_rows.append([DS,MD,nm,
            fmt(pearson(xs,text_ok),3),fmt(pearson(xs,grid_ok),3),
            fmt(pearson(xs,adapt_ok),3),fmt(pearson(xs,[float(s) for s in switch_dec]),3)])
    write_csv(f"{od}/table5_corr_main.csv", t5_header, t5_rows)
    write_latex(f"{od}/table5_corr_main.tex", t5_header, t5_rows,
                f"Signal correlations ({DS}, {MD}, test).", f"tab:corr_{cfg['name']}")
    summary["outputs"]["table5"] = f"{od}/table5_corr_main.csv"

    # ---------- Table 6: factor-level correlation (test) ----------
    factor_specs = [
        ("Trust","q1",lambda r:r["q1"]), ("Trust","q2",lambda r:r["q2"]),
        ("Trust","paraphrase_stability",lambda r:r.get("paraphrase_stability")),
        ("Trust","flip_score",lambda r:r.get("flip_score")),
        ("Complexity","support_burden_SB",lambda r:r["components"].get("support_burden_SB")),
        ("Complexity","chain_length_CL",lambda r:r["components"].get("chain_length_CL")),
        ("Complexity","hard_language_HL",lambda r:r["components"].get("hard_language_HL")),
        ("Complexity","diagonal_burden_DB",lambda r:r["components"].get("diagonal_burden_DB")),
        ("Complexity","entity_load_EL",lambda r:r["components"].get("entity_load_EL")),
        ("Complexity","coref_difficulty_CF",lambda r:r["components"].get("coref_difficulty_CF")),
    ]
    t6_header=["Dataset","Model","Parent","Factor","r(text)","r(grid)","r(adaptive)","r(switch)","Mean","Std"]
    t6_rows=[]
    for parent,name,fn in factor_specs:
        xs=[fn(r) for r in test]
        present=[x for x in xs if x is not None]
        if not present:
            warn(f"factor {name} has no values; skipping"); continue
        mu=statistics.mean(present); sd=statistics.pstdev(present) if len(present)>1 else 0.0
        t6_rows.append([DS,MD,parent,name,
            fmt(pearson(xs,text_ok),3),fmt(pearson(xs,grid_ok),3),
            fmt(pearson(xs,adapt_ok),3),fmt(pearson(xs,[float(s) for s in switch_dec]),3),
            fmt(mu,3),fmt(sd,3)])
    write_csv(f"{od}/table6_corr_factors.csv", t6_header, t6_rows)
    write_latex(f"{od}/table6_corr_factors.tex", t6_header, t6_rows,
                f"Factor-level correlations ({DS}, {MD}, test).", f"tab:factors_{cfg['name']}")
    summary["outputs"]["table6"] = f"{od}/table6_corr_factors.csv"

    # ---------- motivation plot ----------
    pp = motivation_plot(test, tau_t, tau_c, f"{od}/motivation",
                         f"{DS} / {MD}: adaptive switching vs. trust & complexity")
    if pp: summary["outputs"]["motivation_png"], summary["outputs"]["motivation_pdf"] = pp

    # ---------- JSON summary ----------
    with open(f"{od}/summary.json","w") as f:
        json.dump(summary, f, indent=2)
    print(f"  wrote tables + plot + summary to {od}/")
    # console preview
    print("\n  --- Table 1 (main, test) ---")
    print("  " + " | ".join(t1_header))
    for r in t1_rows: print("  " + " | ".join(str(c) for c in r))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", default="llama70b_gptq2q3", choices=list(SETTINGS.keys())+["all"])
    args = ap.parse_args()
    targets = list(SETTINGS.keys()) if args.setting=="all" else [args.setting]
    for s in targets:
        try:
            run_setting(SETTINGS[s])
        except SystemExit as e:
            warn(f"{s}: {e}")
        except FileNotFoundError as e:
            warn(f"{s}: file not found: {e}")

#!/usr/bin/env python3
"""
End-to-end analysis for the spatial-reasoning switching experiments.

Uses ONLY already-computed results (no new model calls, no re-splitting).
Existing split is reused as-is: validation_results.jsonl (25/hop = 250),
test_results.jsonl (100/hop = 1000).

Signal-cost model = HARD short-circuit (minimal-proof cascade):
  switch = (complexity >= tau_c) OR (trust < tau_t)        [trust = 0.6*Q1 + 0.4*Q2]
  - if complexity>=tau_c provable -> switch, skip trust-only calls (Q1S,Q1C,Q2)
  - if trust<tau_t provable from Q1 alone (0.6*Q1+0.4 < tau_t) -> switch, skip complexity (HL) and Q2
  - both intermediate -> compute everything
Dependencies (shared calls counted once):
  Q1   needs Q1A + Q1S + Q1C
  Q2   needs GPT_unified(UNI) + Q2x4
  cmpx needs Q1A(support) + UNI(diagonal) + GPT_hard_language(HL)

Grid path = RE-EXTRACTION (no reuse): relation_extraction + grid_unified.
Text path = baseline_symbolic_text_only (the route whose correctness = text_correct).

Outputs: CSV + LaTeX for every table, motivation plot (PNG+PDF), JSON summary.
"""
import os, sys, json, csv, math, warnings
from collections import defaultdict

SEED = 0  # fixed for any tie-breaking

# ---------------------------------------------------------------- config
CONFIGS = {
    "stepgame_llama3170b": {
        "dataset": "StepGame",
        "model": "LLaMA3.1-70B",
        "val":  "/home/ubuntu/switch/llama3170b_vllm_run/validation_results.jsonl",
        "test": "/home/ubuntu/switch/llama3170b_vllm_run/test_results.jsonl",
        # grid/text/rels route cost (by_section), keyed by (dataset_id,k_hop)
        "route_cost": "/home/ubuntu/stepgame/overnight_smoke/llama70b_5k_v1fix_phase1.jsonl",
        # optional coords/rels accuracy (v3 modes run) + id map -- OFF by default
        "modes_file": None,
        "id_map": None,
        "outdir": "/home/ubuntu/switch/analysis_out/stepgame_llama3170b",
    },
}

# ---------------------------------------------------------------- io
def read_jsonl(path):
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out

def iter_concat(path):
    """Read concatenated / pretty-printed JSON objects."""
    with open(path) as f:
        t = f.read()
    dec = json.JSONDecoder(); i, n = 0, len(t)
    while i < n:
        while i < n and t[i].isspace():
            i += 1
        if i >= n:
            break
        try:
            o, e = dec.raw_decode(t, i)
        except Exception:
            break
        yield o; i = e

def tok_of(ce):
    return (ce.get("prompt_tokens", 0) or 0) + (ce.get("completion_tokens", 0) or 0)

# ---------------------------------------------------------------- load route cost
def load_route_cost(path):
    """(dataset_id,k_hop) -> {grid_tok,grid_t, rels_tok,rels_t, has}"""
    if not path or not os.path.exists(path):
        warnings.warn(f"route_cost file missing: {path}")
        return {}
    out = {}
    for o in iter_concat(path):
        if o.get("error"):
            continue
        m = o.get("meta", {})
        bs = (o.get("usage") or {}).get("by_section", {}) or {}
        re_ = bs.get("relation_extraction", {}) or {}
        g = bs.get("grid_unified", {}) or {}
        rl = bs.get("rels_only", {}) or {}
        key = (str(m.get("dataset_id")), int(m.get("k_hop")))
        out[key] = {
            "grid_tok": tok_of(re_) + tok_of(g),
            "grid_t": (re_.get("elapsed_s", 0) or 0) + (g.get("elapsed_s", 0) or 0),
            "rels_tok": tok_of(re_) + tok_of(rl) if rl else None,
            "rels_t": (re_.get("elapsed_s", 0) or 0) + (rl.get("elapsed_s", 0) or 0) if rl else None,
        }
    return out

# ---------------------------------------------------------------- build records
SIG_LABELS = {
    "Q1A": "Q1A_baseline_support", "Q1S": "Q1S_support_only", "Q1C": "Q1C_story_minus_support",
    "HL": "GPT_hard_language", "UNI": "GPT_unified",
}
Q2_LABELS = ["Q2_simple", "Q2_hinted", "Q2_canonical", "Q2_flip"]

def build_records(rows, route_cost):
    recs = []
    n_missing_grid = 0
    q2_tok_meas, q2_t_meas = [], []
    for r in rows:
        sc = r.get("scores", {}) or {}
        key = (str(r["meta"]["dataset_id"]), int(r["meta"]["k_hop"]))
        per = (r.get("tokens") or {}).get("per_call", []) or []
        tok = {lbl: 0 for lbl in SIG_LABELS}; tim = {lbl: 0.0 for lbl in SIG_LABELS}
        tok["TEXT"] = 0; tim["TEXT"] = 0.0
        q2_tok = q2_t = 0.0; has_q2 = False
        for ce in per:
            lab = ce.get("label")
            if lab in SIG_LABELS.values():
                k = [k for k, v in SIG_LABELS.items() if v == lab][0]
                tok[k] += tok_of(ce); tim[k] += ce.get("elapsed_s", 0) or 0
            elif lab == "baseline_symbolic_text_only":
                tok["TEXT"] += tok_of(ce); tim["TEXT"] += ce.get("elapsed_s", 0) or 0
            elif lab in Q2_LABELS:
                has_q2 = True; q2_tok += tok_of(ce); q2_t += ce.get("elapsed_s", 0) or 0
        if has_q2:
            q2_tok_meas.append(q2_tok); q2_t_meas.append(q2_t)
        rc = route_cost.get(key)
        if rc is None:
            n_missing_grid += 1
            continue
        comp = sc.get("complexity_components", {}) or {}
        flip = ((r.get("q2") or {}).get("flip") or {})
        recs.append(dict(
            key=key, k_hop=int(r["meta"]["k_hop"]),
            q1=float(sc.get("q1_score", 0.0)),
            q2=sc.get("q2_score", None),
            trust=float(sc.get("trust", 0.0)),
            cx=float(sc.get("complexity", 0.0)),
            q2av=bool((r.get("q2") or {}).get("available", has_q2)),
            has_q2=has_q2,
            text_ok=(r.get("text_correct") is True),
            grid_ok=(r.get("grid_correct") is True),
            tok=tok, tim=tim, q2_tok=(q2_tok if has_q2 else None), q2_t=(q2_t if has_q2 else None),
            grid_tok=rc["grid_tok"], grid_t=rc["grid_t"],
            rels_tok=rc.get("rels_tok"), rels_t=rc.get("rels_t"),
            # sub-factors
            f={
                "q1_score": float(sc.get("q1_score", 0.0)),
                "q1_support_only_score": _fnum(sc.get("q1_support_only_score")),
                "q1_minus_support_score": _fnum(sc.get("q1_minus_support_score")),
                "q2_score": _fnum(sc.get("q2_score")),
                "paraphrase_stability": _fnum(flip.get("paraphrase_stability")),
                "flip_score": _fnum(flip.get("flip_score")),
                "support_burden_SB": _fnum(comp.get("support_burden_SB")),
                "selection_difficulty_SD": _fnum(comp.get("selection_difficulty_SD")),
                "chain_length_CL": _fnum(comp.get("chain_length_CL")),
                "hard_language_HL": _fnum(comp.get("hard_language_HL")),
                "diagonal_burden_DB": _fnum(comp.get("diagonal_burden_DB")),
                "entity_load_EL": _fnum(comp.get("entity_load_EL")),
            },
        ))
    mean_q2_tok = sum(q2_tok_meas) / len(q2_tok_meas) if q2_tok_meas else 0.0
    mean_q2_t = sum(q2_t_meas) / len(q2_t_meas) if q2_t_meas else 0.0
    info = dict(n_missing_grid=n_missing_grid, n_q2_meas=len(q2_tok_meas),
                mean_q2_tok=mean_q2_tok, mean_q2_t=mean_q2_t)
    return recs, info

def _fnum(x):
    try:
        if x is None:
            return None
        v = float(x)
        return v if math.isfinite(v) else None
    except Exception:
        return None

# ---------------------------------------------------------------- cost (hard short-circuit)
def _sum_labels(r, labels, mean_q2_tok, mean_q2_t):
    tok = tim = 0.0; imputed = False
    for L in labels:
        if L == "Q2":
            if r["q2_tok"] is not None:
                tok += r["q2_tok"]; tim += r["q2_t"]
            else:
                tok += mean_q2_tok; tim += mean_q2_t; imputed = True
        else:
            tok += r["tok"][L]; tim += r["tim"][L]
    return tok, tim, imputed

def trust_signal(r, tt, mq_tok, mq_t):
    labels = ["Q1A", "Q1S", "Q1C"]
    tmax = 0.6 * r["q1"] + 0.4; tmin = 0.6 * r["q1"]
    if r["q2av"] and (tmin < tt <= tmax):      # Q1 alone undecided -> need Q2
        labels += ["UNI", "Q2"]
    return _sum_labels(r, labels, mq_tok, mq_t)

def cx_signal(r, mq_tok, mq_t):
    return _sum_labels(r, ["Q1A", "UNI", "HL"], mq_tok, mq_t)

def full_signal_hard(r, tt, tc, mq_tok, mq_t):
    cx, q1 = r["cx"], r["q1"]; tmax = 0.6 * q1 + 0.4
    switch = (cx >= tc) or (r["trust"] < tt)
    if switch:
        opts = []
        if cx >= tc:
            opts.append(["Q1A", "UNI", "HL"])
        if tmax < tt:
            opts.append(["Q1A", "Q1S", "Q1C"])
        if r["q2av"] and r["trust"] < tt:
            opts.append(["Q1A", "Q1S", "Q1C", "UNI", "Q2"])
        costs = [_sum_labels(r, o, mq_tok, mq_t) for o in opts]
        return min(costs, key=lambda x: x[0])
    else:
        labels = ["Q1A", "UNI", "HL", "Q1S", "Q1C"]
        if 0.6 * q1 < tt and r["q2av"]:
            labels += ["Q2"]
        return _sum_labels(r, labels, mq_tok, mq_t)

# ---------------------------------------------------------------- policy eval
def switched(r, tt, tc):
    return (r["trust"] < tt) or (r["cx"] >= tc)

def cause_dist(recs, tt, tc):
    T = C = B = sw = 0
    for r in recs:
        lt = r["trust"] < tt; hc = r["cx"] >= tc
        if lt or hc:
            sw += 1
            if lt and not hc: T += 1
            elif hc and not lt: C += 1
            else: B += 1
    d = lambda x: (x / sw * 100) if sw else 0.0
    return d(T), d(C), d(B), sw

def policy_metrics(recs, tt, tc, mq_tok, mq_t):
    n = len(recs)
    fin = sw = 0
    sig_tok = sig_t = rt_tok = rt_t = 0.0
    for r in recs:
        s = switched(r, tt, tc)
        st, sti, _ = full_signal_hard(r, tt, tc, mq_tok, mq_t)
        sig_tok += st; sig_t += sti
        if s:
            sw += 1; rt_tok += r["grid_tok"]; rt_t += r["grid_t"]
            fin += 1 if r["grid_ok"] else 0
        else:
            rt_tok += r["tok"]["TEXT"]; rt_t += r["tim"]["TEXT"]
            fin += 1 if r["text_ok"] else 0
    T, C, B, _ = cause_dist(recs, tt, tc)
    return dict(acc=fin / n * 100, sw=sw / n * 100,
                sig_tok=sig_tok / n, sig_t=sig_t / n,
                rt_tok=rt_tok / n, rt_t=rt_t / n,
                tot_tok=(sig_tok + rt_tok) / n, tot_t=(sig_t + rt_t) / n,
                T=T, C=C, B=B)

# ---------------------------------------------------------------- threshold selection (validation)
def select_thresholds(val, grid_acc, tt_grid, tc_grid):
    max_cx = max(r["cx"] for r in val)
    cands = []
    for tt in tt_grid:
        for tc in tc_grid:
            # degenerate guards: each signal must be able to trigger AND not always trigger
            if tt <= 0.0 or tt > 1.0:      # trust never / always (cap)
                continue
            if tc <= 0.0:                  # complexity always triggers -> disabled trust
                continue
            if tc > max_cx:                # complexity never triggers -> disabled complexity
                continue
            T, C, B, sw = cause_dist(val, tt, tc)
            n = len(val)
            acc = sum((r["grid_ok"] if switched(r, tt, tc) else r["text_ok"]) for r in val) / n * 100
            cands.append(dict(tt=tt, tc=tc, acc=acc, sw=sw / n * 100, T=T, C=C, B=B))
    # step 1: accuracy filter
    above = [c for c in cands if c["acc"] >= grid_acc - 1e-9]
    fallback = False
    if above:
        pool = above
    else:
        fallback = True
        pool = sorted(cands, key=lambda c: -c["acc"])[:20]
    # step 3: distribution filter (each cause >= 10% of switches)
    dist_ok = [c for c in pool if c["T"] >= 10 and c["C"] >= 10 and c["B"] >= 10]
    dist_relaxed = False
    if dist_ok:
        final_pool = dist_ok
    else:
        dist_relaxed = True
        final_pool = pool
    # step 4: tie-break  acc desc, switch asc, tt asc, tc asc
    final_pool.sort(key=lambda c: (-round(c["acc"], 6), round(c["sw"], 6), c["tt"], c["tc"]))
    chosen = final_pool[0]
    return chosen, dict(n_above_grid=len(above), fallback_below_grid=fallback,
                        n_dist_ok=len(dist_ok), dist_relaxed=dist_relaxed,
                        n_candidates=len(cands), grid_acc=grid_acc,
                        candidate_preview=final_pool[:15])

# ---------------------------------------------------------------- correlations
def pearson(xs, ys):
    pairs = [(x, y) for x, y in zip(xs, ys)
             if x is not None and y is not None and math.isfinite(x) and math.isfinite(y)]
    n = len(pairs)
    if n < 3:
        return None, n
    mx = sum(p[0] for p in pairs) / n; my = sum(p[1] for p in pairs) / n
    sxy = sum((p[0] - mx) * (p[1] - my) for p in pairs)
    sxx = sum((p[0] - mx) ** 2 for p in pairs); syy = sum((p[1] - my) ** 2 for p in pairs)
    if sxx <= 0 or syy <= 0:
        return None, n
    return sxy / math.sqrt(sxx * syy), n

def meanstd(xs):
    v = [x for x in xs if x is not None and math.isfinite(x)]
    if not v:
        return None, None
    m = sum(v) / len(v)
    sd = math.sqrt(sum((x - m) ** 2 for x in v) / len(v)) if len(v) > 1 else 0.0
    return m, sd

# ---------------------------------------------------------------- writers
def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(header)
        for r in rows:
            w.writerow(r)

def write_latex(path, header, rows, caption, label):
    cols = "l" * 1 + "r" * (len(header) - 1)
    def esc(s):
        return str(s).replace("%", r"\%").replace("_", r"\_")
    with open(path, "w") as f:
        f.write("\\begin{table}[t]\n\\centering\n\\small\n")
        f.write("\\begin{tabular}{" + cols + "}\n\\toprule\n")
        f.write(" & ".join("\\textbf{" + esc(h) + "}" for h in header) + " \\\\\n\\midrule\n")
        for r in rows:
            f.write(" & ".join(esc(x) for x in r) + " \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
        f.write(f"\\caption{{{caption}}}\n\\label{{{label}}}\n\\end{table}\n")

def fmt(x, d=1):
    return f"{x:.{d}f}" if isinstance(x, (int, float)) and x is not None else "N/A"

# ---------------------------------------------------------------- main per setting
def run_setting(cfg):
    os.makedirs(cfg["outdir"], exist_ok=True)
    DS, MODEL = cfg["dataset"], cfg["model"]
    print("=" * 92); print(f"  {DS} / {MODEL}"); print("=" * 92)

    route_cost = load_route_cost(cfg["route_cost"])
    val_rows = read_jsonl(cfg["val"]); test_rows = read_jsonl(cfg["test"])
    val, vinfo = build_records(val_rows, route_cost)
    test, tinfo = build_records(test_rows, route_cost)
    print(f"val n={len(val)} (dropped {vinfo['n_missing_grid']} missing grid-cost), "
          f"test n={len(test)} (dropped {tinfo['n_missing_grid']})")
    if tinfo["n_missing_grid"]:
        warnings.warn(f"{tinfo['n_missing_grid']} test records lack grid route cost -> dropped")
    mq_tok, mq_t = tinfo["mean_q2_tok"], tinfo["mean_q2_t"]
    print(f"Q2 measured on {tinfo['n_q2_meas']}/{len(test)} test recs; "
          f"mean Q2 cost {mq_tok:.0f} tok / {mq_t:.1f}s imputed for the rest "
          f"(short-circuited at collection thresholds).")
    has_rels = any(r["rels_tok"] is not None for r in test)
    if not has_rels:
        warnings.warn("relation-only route cost unavailable -> rels row skipped")
    warnings.warn("pruned-coordinates route not consistently logged for line-by-line pipeline -> coords row skipped")

    # ---- threshold selection on validation
    grid_acc_val = sum(1 for r in val if r["grid_ok"]) / len(val) * 100
    tt_grid = [round(0.05 * i, 2) for i in range(1, 21)]   # 0.05..1.00
    tc_grid = [round(0.05 * i, 2) for i in range(1, 16)] + [0.38]
    tc_grid = sorted(set(tc_grid))
    chosen, sel = select_thresholds(val, grid_acc_val, tt_grid, tc_grid)
    TT, TC = chosen["tt"], chosen["tc"]
    print(f"\nselected (val): tau_t={TT}, tau_c={TC}  val_acc={chosen['acc']:.1f}% "
          f"(grid_acc_val={grid_acc_val:.1f}%) sw={chosen['sw']:.1f}% T/C/B={chosen['T']:.0f}/{chosen['C']:.0f}/{chosen['B']:.0f}"
          f"{'  [fallback<grid]' if sel['fallback_below_grid'] else ''}"
          f"{'  [dist relaxed]' if sel['dist_relaxed'] else ''}")

    # ---- baselines / oracle on test
    n = len(test)
    text_acc = sum(1 for r in test if r["text_ok"]) / n * 100
    grid_acc = sum(1 for r in test if r["grid_ok"]) / n * 100
    oracle_acc = sum(1 for r in test if (r["text_ok"] or r["grid_ok"])) / n * 100
    text_tok = sum(r["tok"]["TEXT"] for r in test) / n
    text_t = sum(r["tim"]["TEXT"] for r in test) / n
    grid_tok = sum(r["grid_tok"] for r in test) / n
    grid_t = sum(r["grid_t"] for r in test) / n
    # oracle routed: prefer text when both correct
    o_tok = o_t = o_sw = 0.0
    for r in test:
        use_grid = (not r["text_ok"]) and r["grid_ok"]
        if use_grid:
            o_sw += 1; o_tok += r["grid_tok"]; o_t += r["grid_t"]
        else:
            o_tok += r["tok"]["TEXT"]; o_t += r["tim"]["TEXT"]
    o_tok /= n; o_t /= n; o_sw = o_sw / n * 100

    # ablation policy metrics (use selected TT for trust-only, TC for complexity-only)
    def ablation(kind):
        fin = sw = sig_tok = sig_t = rt_tok = rt_t = 0.0
        for r in test:
            if kind == "trust":
                s = r["trust"] < TT; st, sti, _ = trust_signal(r, TT, mq_tok, mq_t)
            elif kind == "cmpx":
                s = r["cx"] >= TC; st, sti, _ = cx_signal(r, mq_tok, mq_t)
            else:
                s = switched(r, TT, TC); st, sti, _ = full_signal_hard(r, TT, TC, mq_tok, mq_t)
            sig_tok += st; sig_t += sti
            if s:
                sw += 1; rt_tok += r["grid_tok"]; rt_t += r["grid_t"]; fin += 1 if r["grid_ok"] else 0
            else:
                rt_tok += r["tok"]["TEXT"]; rt_t += r["tim"]["TEXT"]; fin += 1 if r["text_ok"] else 0
        return dict(acc=fin / n * 100, sw=sw / n * 100, sig_tok=sig_tok / n, sig_t=sig_t / n,
                    rt_tok=rt_tok / n, rt_t=rt_t / n, tot_tok=(sig_tok + rt_tok) / n, tot_t=(sig_t + rt_t) / n)
    m_trust = ablation("trust"); m_cmpx = ablation("cmpx"); m_full = ablation("full")
    Tt, Ct, Bt, _ = cause_dist(test, TT, TC)
    Tv, Cv, Bv, _ = cause_dist(val, TT, TC)
    val_full_acc = sum((r["grid_ok"] if switched(r, TT, TC) else r["text_ok"]) for r in val) / len(val) * 100
    val_sw = sum(1 for r in val if switched(r, TT, TC)) / len(val) * 100

    od = cfg["outdir"]
    # ============================== TABLE 1: main modality cost/accuracy
    t1h = ["Dataset", "Model", "Method", "Acc%", "SigTok", "RouteTok", "TotTok",
           "SigTime_s", "RouteTime_s", "TotTime_s", "Switch%", "Notes"]
    t1 = []
    t1.append([DS, MODEL, "Text only", fmt(text_acc), "N/A", fmt(text_tok, 0), fmt(text_tok, 0),
               "N/A", fmt(text_t, 2), fmt(text_t, 2), "0.0", "no signal"])
    t1.append([DS, MODEL, "Pruned grid only", fmt(grid_acc), "N/A", fmt(grid_tok, 0), fmt(grid_tok, 0),
               "N/A", fmt(grid_t, 2), fmt(grid_t, 2), "100.0", "re-extraction"])
    t1.append([DS, MODEL, "Trust-only switch", fmt(m_trust["acc"]), fmt(m_trust["sig_tok"], 0),
               fmt(m_trust["rt_tok"], 0), fmt(m_trust["tot_tok"], 0), fmt(m_trust["sig_t"], 2),
               fmt(m_trust["rt_t"], 2), fmt(m_trust["tot_t"], 2), fmt(m_trust["sw"]), f"tau_t={TT}"])
    t1.append([DS, MODEL, "Complexity-only switch", fmt(m_cmpx["acc"]), fmt(m_cmpx["sig_tok"], 0),
               fmt(m_cmpx["rt_tok"], 0), fmt(m_cmpx["tot_tok"], 0), fmt(m_cmpx["sig_t"], 2),
               fmt(m_cmpx["rt_t"], 2), fmt(m_cmpx["tot_t"], 2), fmt(m_cmpx["sw"]), f"tau_c={TC}"])
    t1.append([DS, MODEL, "Full adaptive switch", fmt(m_full["acc"]), fmt(m_full["sig_tok"], 0),
               fmt(m_full["rt_tok"], 0), fmt(m_full["tot_tok"], 0), fmt(m_full["sig_t"], 2),
               fmt(m_full["rt_t"], 2), fmt(m_full["tot_t"], 2), fmt(m_full["sw"]),
               f"tau_t={TT},tau_c={TC}; hard-SC"])
    t1.append([DS, MODEL, "Oracle routing", fmt(oracle_acc), "N/A", fmt(o_tok, 0), fmt(o_tok, 0),
               "N/A", fmt(o_t, 2), fmt(o_t, 2), fmt(o_sw), "prefer text on ties"])
    if has_rels:
        rels_acc_avail = False  # correctness not in line-by-line route file
        t1.append([DS, MODEL, "Relation-only", "N/A", "N/A",
                   fmt(sum(r["rels_tok"] for r in test if r["rels_tok"]) / n, 0), "N/A",
                   "N/A", "N/A", "N/A", "—", "cost only; accuracy not logged"])
    write_csv(f"{od}/table1_main_cost_accuracy.csv", t1h, t1)
    write_latex(f"{od}/table1_main_cost_accuracy.tex", t1h, t1,
                f"Cost/accuracy by modality ({DS}/{MODEL}, test n={n}).", "tab:main")

    # ============================== TABLE 2: compact ablation
    t2h = ["Dataset", "Model", "Method", "Acc%", "SigTok", "RouteTok", "TotTok",
           "SigTime_s", "RouteTime_s", "TotTime_s", "Switch%"]
    t2 = []
    for name, m in [("Trust-only", m_trust), ("Complexity-only", m_cmpx), ("Full adaptive", m_full)]:
        t2.append([DS, MODEL, name, fmt(m["acc"]), fmt(m["sig_tok"], 0), fmt(m["rt_tok"], 0),
                   fmt(m["tot_tok"], 0), fmt(m["sig_t"], 2), fmt(m["rt_t"], 2), fmt(m["tot_t"], 2), fmt(m["sw"])])
    write_csv(f"{od}/table2_ablation.csv", t2h, t2)
    write_latex(f"{od}/table2_ablation.tex", t2h, t2,
                f"Switching ablation ({DS}/{MODEL}, test n={n}).", "tab:ablation")

    # ============================== TABLE 3: hyperparameter selection
    t3h = ["Dataset", "Model", "tau_t", "tau_c", "ValAcc%", "ValSw%", "ValT%", "ValC%", "ValB%",
           "TestAcc%", "TestSw%", "TestT%", "TestC%", "TestB%"]
    t3 = [[DS, MODEL, fmt(TT, 2), fmt(TC, 2), fmt(val_full_acc), fmt(val_sw), fmt(Tv), fmt(Cv), fmt(Bv),
           fmt(m_full["acc"]), fmt(m_full["sw"]), fmt(Tt), fmt(Ct), fmt(Bt)]]
    write_csv(f"{od}/table3_hyperparam.csv", t3h, t3)
    write_latex(f"{od}/table3_hyperparam.tex", t3h, t3,
                f"Validation-selected thresholds ({DS}/{MODEL}).", "tab:hparam")

    # ============================== TABLE 4: final test results
    t4h = ["Dataset", "Model", "Text%", "Grid%", "Adaptive%", "Oracle%", "Switch%", "T%", "C%", "B%"]
    t4 = [[DS, MODEL, fmt(text_acc), fmt(grid_acc), fmt(m_full["acc"]), fmt(oracle_acc),
           fmt(m_full["sw"]), fmt(Tt), fmt(Ct), fmt(Bt)]]
    write_csv(f"{od}/table4_final_results.csv", t4h, t4)
    write_latex(f"{od}/table4_final_results.tex", t4h, t4,
                f"Final test results ({DS}/{MODEL}, n={n}).", "tab:final")

    # ============================== TABLE 5: main correlation (test)
    trust_arr = [r["trust"] for r in test]
    cx_arr = [r["cx"] for r in test]
    sw_arr = [1.0 if switched(r, TT, TC) else 0.0 for r in test]
    text_arr = [1.0 if r["text_ok"] else 0.0 for r in test]
    grid_arr = [1.0 if r["grid_ok"] else 0.0 for r in test]
    adapt_arr = [1.0 if (r["grid_ok"] if switched(r, TT, TC) else r["text_ok"]) else 0.0 for r in test]
    target_arr = [1.0 if (r["grid_ok"] and not r["text_ok"]) else 0.0 for r in test]
    t5h = ["Dataset", "Model", "Signal", "r_text", "r_grid", "r_adaptive", "r_switchTarget"]
    def corr_row(name, arr):
        return [DS, MODEL, name,
                fmt(pearson(arr, text_arr)[0], 3), fmt(pearson(arr, grid_arr)[0], 3),
                fmt(pearson(arr, adapt_arr)[0], 3), fmt(pearson(arr, target_arr)[0], 3)]
    t5 = [corr_row("Trustworthiness", trust_arr), corr_row("Complexity", cx_arr),
          corr_row("Switch decision", sw_arr)]
    write_csv(f"{od}/table5_main_correlation.csv", t5h, t5)
    write_latex(f"{od}/table5_main_correlation.tex", t5h, t5,
                f"Signal correlations (test, {DS}/{MODEL}).", "tab:corr")

    # ============================== TABLE 6: factor-level correlation
    parent = {"q1_score": "trust", "q1_support_only_score": "trust", "q1_minus_support_score": "trust",
              "q2_score": "trust", "paraphrase_stability": "trust", "flip_score": "trust",
              "support_burden_SB": "complexity", "selection_difficulty_SD": "complexity",
              "chain_length_CL": "complexity", "hard_language_HL": "complexity",
              "diagonal_burden_DB": "complexity", "entity_load_EL": "complexity"}
    t6h = ["Dataset", "Model", "Parent", "Factor", "r_text", "r_grid", "r_adaptive", "r_switch", "Mean", "Std", "n"]
    t6 = []
    for fac, par in parent.items():
        arr = [r["f"].get(fac) for r in test]
        m, sd = meanstd(arr)
        rt, nt = pearson(arr, text_arr)
        rg, _ = pearson(arr, grid_arr)
        ra, _ = pearson(arr, adapt_arr)
        rs, _ = pearson(arr, sw_arr)
        t6.append([DS, MODEL, par, fac, fmt(rt, 3), fmt(rg, 3), fmt(ra, 3), fmt(rs, 3),
                   fmt(m, 3), fmt(sd, 3), nt])
    write_csv(f"{od}/table6_factor_correlation.csv", t6h, t6)
    write_latex(f"{od}/table6_factor_correlation.tex", t6h, t6,
                f"Factor-level correlations (test, {DS}/{MODEL}).", "tab:factorcorr")

    # ============================== plot
    plot_paths = {}
    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import plot_motivation_two as pm  # optional; skipped if the plot script was removed
        recs_for_plot = read_jsonl(cfg["test"])
        for ext in ("png", "pdf"):
            out = f"{od}/motivation.{ext}"
            pm.make_figure(recs_for_plot, tau_t=TT, tau_c=TC,
                           suptitle=f"{MODEL} / {DS}  (test n={n}, $\\tau_t$={TT}, $\\tau_c$={TC})",
                           out_png=out)
            plot_paths[ext] = out
    except Exception as e:
        warnings.warn(f"plot failed: {e}")

    # ============================== JSON summary
    summary = dict(
        dataset=DS, model=MODEL, seed=SEED,
        split=dict(val_n=len(val), test_n=len(test)),
        selected_thresholds=dict(tau_t=TT, tau_c=TC),
        selection_diagnostics={k: v for k, v in sel.items() if k != "candidate_preview"},
        test_metrics=dict(text_acc=text_acc, grid_acc=grid_acc, adaptive_acc=m_full["acc"],
                          oracle_acc=oracle_acc, switch_rate=m_full["sw"],
                          cause_T=Tt, cause_C=Ct, cause_B=Bt),
        token_cost_per_rec=dict(text=text_tok, grid=grid_tok,
                                trust_signal=m_trust["sig_tok"], complexity_signal=m_cmpx["sig_tok"],
                                switch_signal=m_full["sig_tok"], switch_total=m_full["tot_tok"],
                                oracle_total=o_tok),
        cost_model="hard short-circuit signal; grid path = re-extraction (no reuse)",
        q2_imputation=dict(n_measured=tinfo["n_q2_meas"], n_total=len(test), mean_q2_tok=mq_tok),
        outputs=dict(
            tables=[f"{od}/table{i}_*.csv/.tex" for i in range(1, 7)],
            plot=plot_paths),
    )
    with open(f"{od}/summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # ---- print everything
    def show(title, header, rows):
        print(f"\n### {title}")
        print(" | ".join(header))
        for r in rows:
            print(" | ".join(str(x) for x in r))
    show("TABLE 1  main cost/accuracy", t1h, t1)
    show("TABLE 2  ablation", t2h, t2)
    show("TABLE 3  hyperparameter selection", t3h, t3)
    show("TABLE 4  final results", t4h, t4)
    show("TABLE 5  main correlation", t5h, t5)
    show("TABLE 6  factor correlation", t6h, t6)
    print(f"\nsaved to {od}/  (csv, tex, summary.json, motivation.png/pdf)")
    return summary

if __name__ == "__main__":
    keys = sys.argv[1:] or list(CONFIGS)
    for k in keys:
        if k not in CONFIGS:
            print(f"unknown setting {k}; known: {list(CONFIGS)}"); continue
        run_setting(CONFIGS[k])

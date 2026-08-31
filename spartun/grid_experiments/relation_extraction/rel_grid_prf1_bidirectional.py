#!/usr/bin/env python3
"""Merged Relation-Extraction / Grid-Encoding P/R/F1 table (tab:merged-rel-grid-results).

Three column groups, each scored the way the paper reports it:

  Relation Extraction   : set(predicted_relations)       vs RAW gold triples   (lenient)
  Gold  Rel. with Grid  : grid_implied(grid(gold))       vs CLOSED gold        (exact)  -> ceiling
  Pred  Rel. with Grid  : derive_relations(grid(pred))   vs RAW gold triples   (lenient)

Why the two grid columns use different references (this is intentional, and is
how the paper's numbers were produced):

  * The GOLD ceiling asks "does the grid faithfully encode everything gold
    implies?" -> the fair reference is the TRANSITIVELY-CLOSED gold set
    (`gt_relation_set`), because a grid necessarily materialises the transitive
    closure. Scored this way the gold grid hits 91.24 / 99.42 / 95.16 (the
    check_grid_bidirectional ceiling). Scoring it against raw gold would unfairly
    count the grid's transitive implications as false positives.

  * The PRED column asks "how well do the *predicted* relations, once gridded,
    recover the annotated relations?" -> the reference is the RAW annotated
    `ground_truth_relations`, with lenient inverse/symmetric matching, exactly
    like baseline_relation_extraction.score(). This is the ~72-78 F1 regime and
    is directly comparable to the Relation-Extraction column (same raw-gold
    reference, same lenient matching) so the reader can see what the grid step
    adds on top of raw extraction.

Precision = TP / |predicted set|,  Recall = TP / |reference set|,  F1 = 2PR/(P+R).

NOTE ON DEPENDENCIES: the verified grid builder / parser / gold-closure live in
the working tree at /home/ubuntu/spartun/gridfix. This script imports them from
there so the numbers are byte-identical to check_grid_bidirectional.py. Point
SPARTUN_SRC at that tree (or a copy of it) to run.

Run:
    cd /home/ubuntu/final_code/spartun/grid_experiments/relation_extraction
    python3 rel_grid_prf1_bidirectional.py
"""

import json
import os
import sys

# ---- locate the verified spartun source tree (grid builder, parser, closure) ----
SPARTUN_SRC = os.environ.get("SPARTUN_SRC", "/home/ubuntu/spartun")
sys.path.insert(0, SPARTUN_SRC)

from baseline_relation_extraction import score as re_score            # RE P/R/F1 (lenient)
from baseline_relation_extraction import INV, SYM                      # inverse / symmetric maps
from gridfix.template_fixed import build_grid_from_relations as build_grid
from gridfix.check_grid_encodes_GT import parse_grid as parse_grid_gg  # ceiling parser (bidir)
from gridfix.check_grid_bidirectional import grid_implied_relations, gt_relation_set
from gridfix.grid_parser import parse_grid as parse_grid_full          # full-grid parser (pred)
from gridfix.grid_parser import derive_relations
from gridfix.template_from_triplets import _id_to_relations

# ------------------------------- configuration -------------------------------

DATA_DIR = SPARTUN_SRC   # the cor2ef_*.json relation files live here

MODELS = [
    # (display name, relation-extraction json, predicted-relation field)
    ("Qwen3-32B",    "cor2ef_all_173_combined_qwen332b.json", "predicted_relations_coref_fixed"),
    ("LLaMA3.1-70B", "cor2ef_all_173_llama31_70b.json",       "predicted_relations_coref_fixed"),
    ("GPT-5.1",      "cor2ef_all_173_gpt51.json",             "predicted_relations_coref_fixed"),
]

# ------------------------------- helpers -------------------------------------

def _norm_set(triples):
    """Lower/strip a set of (h, r, t) triples."""
    return {(h.strip().lower(), r.strip().lower(), t.strip().lower())
            for (h, r, t) in triples}


def closed_gold(rec):
    """Transitively-closed gold relation set (the ceiling reference)."""
    return _norm_set(gt_relation_set(rec))


def raw_gold(rec):
    """Raw annotated relations (un-closed) -- the reference for RE and Pred."""
    return _norm_set(((r.get("head", "") or ""), (r.get("relation", "") or ""),
                      (r.get("tail", "") or ""))
                     for r in (rec.get("ground_truth_relations") or []))


def _synth_oi(relations):
    names = {r["head"] for r in relations} | {r["tail"] for r in relations}
    return {n: {"full_name": n, "general_name": n, "name": n} for n in names}


def _lenient_hit(triple, ref):
    """Match allowing inverse (above<->below ...) and symmetric (dc, ec ...)."""
    h, r, t = triple
    if (h, r, t) in ref:
        return True
    if r in INV and (t, INV[r], h) in ref:
        return True
    if r in SYM and (t, r, h) in ref:
        return True
    return False


# ---- Gold ceiling: grid_implied(grid(gold)) vs CLOSED gold, exact ----
def gold_ceiling(items):
    TP = FP = FN = 0
    for rec in items:
        if not rec.get("story_triplets"):
            continue
        gold = closed_gold(rec)
        if not gold:
            continue
        rels, _ = _id_to_relations(rec)
        grid = _norm_set(grid_implied_relations(parse_grid_gg(
            build_grid(rec.get("identifier") or "", rels, _synth_oi(rels)))))
        TP += len(grid & gold); FP += len(grid - gold); FN += len(gold - grid)
    return _prf(TP, FP, FN)


# ---- Pred column: derive_relations(grid(pred)) vs RAW gold, lenient ----
def pred_full_grid(items, field):
    TP = FP = FN = 0
    for rec in items:
        gold = raw_gold(rec)
        if not gold:
            continue
        rels = rec.get(field) or []
        oi = rec.get("objects_info") or {}
        derived = _norm_set(
            ((x["head"] or ""), (x["relation"] or ""), (x["tail"] or ""))
            for x in derive_relations(parse_grid_full(
                build_grid(rec.get("identifier") or "", rels, oi))))
        tp = sum(1 for x in derived if _lenient_hit(x, gold))
        TP += tp
        FP += len(derived) - tp
        FN += sum(1 for g in gold if not _lenient_hit(g, derived))
    return _prf(TP, FP, FN)


def _prf(TP, FP, FN):
    P = TP / (TP + FP) if (TP + FP) else 0.0
    R = TP / (TP + FN) if (TP + FN) else 0.0
    F = 2 * P * R / (P + R) if (P + R) else 0.0
    return 100 * P, 100 * R, 100 * F


# --------------------------------- driver ------------------------------------

def evaluate(path, field):
    d = json.load(open(path))
    items = d.get("data", d) if isinstance(d, dict) else d

    # Relation Extraction: raw predicted triples vs raw gold triples (lenient)
    re_items = [r for r in items if r.get("ground_truth_relations")]
    re_p, re_r, re_f = [100 * x for x in re_score(re_items, field, lenient=True)]

    # Gold Rel. with Grid: closed-gold ceiling (91.24 / 99.42 / 95.16)
    gg_p, gg_r, gg_f = gold_ceiling(items)

    # Pred Rel. with Grid: full grid from predicted rels vs raw gold, lenient
    gp_p, gp_r, gp_f = pred_full_grid(items, field)

    return {"n": len(re_items),
            "re": (re_p, re_r, re_f),
            "gg": (gg_p, gg_r, gg_f),
            "gp": (gp_p, gp_r, gp_f)}


def main():
    rows = []
    print("=" * 100)
    print("SpaRTUN  —  merged Relation-Extraction / Grid P/R/F1  (bidirectional / closed-gold method)")
    print("=" * 100)
    hdr = (f"  {'Model':<14} | {'RE P':>5} {'RE R':>5} {'RE F1':>6} | "
           f"{'GG P':>6} {'GG R':>6} {'GG F1':>6} | {'GP P':>6} {'GP R':>6} {'GP F1':>6}")
    print(hdr)
    print("  " + "-" * 96)
    for name, fname, field in MODELS:
        path = os.path.join(DATA_DIR, fname)
        if not os.path.exists(path):
            print(f"  {name:<14} MISSING {path}")
            continue
        m = evaluate(path, field)
        rows.append((name, m))
        re_, gg, gp = m["re"], m["gg"], m["gp"]
        print(f"  {name:<14} | {re_[0]:5.1f} {re_[1]:5.1f} {re_[2]:6.2f} | "
              f"{gg[0]:6.2f} {gg[1]:6.2f} {gg[2]:6.2f} | "
              f"{gp[0]:6.2f} {gp[1]:6.2f} {gp[2]:6.2f}")

    print("\n--- LaTeX rows (paste into tab:merged-rel-grid-results) ---")
    for name, m in rows:
        re_, gg, gp = m["re"], m["gg"], m["gp"]
        print(f"& {name:<12} "
              f"& {re_[0]:.1f} & {re_[1]:.1f} & {re_[2]:.1f} "
              f"& {gg[0]:.2f} & {gg[1]:.2f} & {gg[2]:.2f} "
              f"& {gp[0]:.2f} & {gp[1]:.2f} & {gp[2]:.2f} \\\\")


if __name__ == "__main__":
    main()

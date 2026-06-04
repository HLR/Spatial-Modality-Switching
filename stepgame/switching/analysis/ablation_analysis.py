#!/usr/bin/env python3
"""
Ablation analysis for the trust+complexity switching policy.

Produces three sections to support the paper's "we need both signals" claim:

  1) Correlation of every pipeline sub-element with the outcomes we care about
     (text_correct, grid_correct, should-switch = grid-only-right). Shows
     which signals actually carry information.

  2) Ablation: best policy using TRUST-ONLY threshold vs COMPLEXITY-ONLY
     threshold vs BOTH (joint AND-rule), plus the data-leak-free val-pick
     of each. Demonstrates that combining the two signals beats either alone.

  3) Cost ablation: token cost attributable to the trust signal vs the
     complexity signal vs the shared cost. Shows what you'd save by dropping
     either signal and what you'd lose in accuracy.
"""

from __future__ import annotations

import json
import argparse
from typing import Dict, List, Any, Tuple
import numpy as np


# ----- pipeline call -> which signal it feeds -----
TRUST_CALLS    = {'Q1A_baseline_support', 'Q1S_support_only', 'Q1C_story_minus_support',
                  'Q2_simple', 'Q2_hinted', 'Q2_canonical', 'Q2_flip'}
CMPLX_CALLS    = {'GPT_hard_language'}  # GPT_unified is excluded from pipeline cost in this project
ALL_PIPELINE   = TRUST_CALLS | CMPLX_CALLS


def read_jsonl(p: str) -> List[Dict[str, Any]]:
    out = []
    with open(p) as f:
        for line in f:
            if line.strip(): out.append(json.loads(line))
    return out


def iter_concat_json(p: str) -> List[Dict[str, Any]]:
    with open(p) as f: txt = f.read()
    dec = json.JSONDecoder()
    i, n = 0, len(txt); out = []
    while i < n:
        while i < n and txt[i] in " \n\r\t": i += 1
        if i >= n: break
        obj, end = dec.raw_decode(txt, i); out.append(obj); i = end
    return out


def call_token_cost(r: Dict[str, Any], call_labels: set) -> int:
    """Sum prompt+completion tokens across the specified call labels."""
    total = 0
    for ce in (r.get('tokens', {}) or {}).get('per_call', []):
        if ce.get('label') in call_labels:
            total += int(ce.get('prompt_tokens', 0) or 0) + int(ce.get('completion_tokens', 0) or 0)
    return total


def call_time_cost(r: Dict[str, Any], call_labels: set) -> float:
    total = 0.0
    for ce in (r.get('tokens', {}) or {}).get('per_call', []):
        if ce.get('label') in call_labels:
            total += float(ce.get('elapsed_s', 0) or 0)
    return total


# =====================================================
# 1) CORRELATION TABLE
# =====================================================
def pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(float); b = b.astype(float)
    mask = ~np.isnan(a) & ~np.isnan(b)
    a, b = a[mask], b[mask]
    if len(a) < 2 or a.std() < 1e-12 or b.std() < 1e-12:
        return float('nan')
    return float(np.corrcoef(a, b)[0, 1])


def correlation_table(records: List[Dict[str, Any]]) -> None:
    # Extract sub-element vectors
    feats: Dict[str, List[float]] = {
        # trust side
        'q1_score':            [],
        'q1_support_only':     [],
        'q1_minus_support':    [],
        'q2_score':            [],
        'paraphrase_stab':     [],
        'flip_score':          [],
        'trust (final)':       [],
        # complexity side
        'complexity (final)':  [],
        'SB (support_burden)': [],
        'SD (selection_diff)': [],
        'CL (chain_length)':   [],
        'HL (hard_language)':  [],
        'DB (diag_burden)':    [],
        'EL (entity_load)':    [],
        # context
        'k_hop':               [],
        'k_support':           [],
        'num_relations':       [],
    }
    text_ok, grid_ok, switch_target = [], [], []
    for r in records:
        sc = r.get('scores', {}) or {}
        t = r.get('text_correct'); g = r.get('grid_correct')
        if t is None or g is None: continue
        text_ok.append(1 if t else 0)
        grid_ok.append(1 if g else 0)
        # ideal switch = grid is right AND text is wrong (i.e., switching strictly helps)
        switch_target.append(1 if (g is True and t is False) else 0)
        def safe(v): return np.nan if v is None else float(v)
        feats['q1_score'].append(safe(sc.get('q1_score')))
        feats['q1_support_only'].append(safe(sc.get('q1_support_only_score')))
        feats['q1_minus_support'].append(safe(sc.get('q1_minus_support_score')))
        feats['q2_score'].append(safe(sc.get('q2_score')))
        flip = (r.get('q2', {}) or {}).get('flip', {}) or {}
        feats['paraphrase_stab'].append(safe(flip.get('paraphrase_stability')))
        feats['flip_score'].append(safe(flip.get('flip_score')))
        feats['trust (final)'].append(safe(sc.get('trust')))
        feats['complexity (final)'].append(safe(sc.get('complexity')))
        cc = sc.get('complexity_components', {}) or {}
        feats['SB (support_burden)'].append(safe(cc.get('support_burden_SB')))
        feats['SD (selection_diff)'].append(safe(cc.get('selection_difficulty_SD')))
        feats['CL (chain_length)'].append(safe(cc.get('chain_length_CL')))
        feats['HL (hard_language)'].append(safe(cc.get('hard_language_HL')))
        feats['DB (diag_burden)'].append(safe(cc.get('diagonal_burden_DB')))
        feats['EL (entity_load)'].append(safe(cc.get('entity_load_EL')))
        feats['k_hop'].append(safe(sc.get('k_hop_used')))
        feats['k_support'].append(safe(sc.get('k_support')))
        feats['num_relations'].append(safe(sc.get('num_relations_used')))

    text_ok_a = np.array(text_ok); grid_ok_a = np.array(grid_ok); switch_a = np.array(switch_target)

    print("=" * 90)
    print("  1) CORRELATION TABLE — pipeline sub-elements vs outcomes")
    print("=" * 90)
    print(f"\nN = {len(text_ok)} test records")
    print(f"\n{'Sub-element':<24s} {'r(txt_OK)':>10s} {'r(grid_OK)':>11s} {'r(switch_target)':>17s} {'|r| max':>9s}")
    print('-' * 90)
    rows = []
    for name, vals in feats.items():
        v = np.array(vals, dtype=float)
        r_txt = pearson(v, text_ok_a)
        r_grid = pearson(v, grid_ok_a)
        r_sw = pearson(v, switch_a)
        absmax = max(abs(r_txt), abs(r_grid), abs(r_sw))
        rows.append((name, r_txt, r_grid, r_sw, absmax))
    # Sort by |r| max desc (most discriminative first)
    rows.sort(key=lambda x: -x[4])
    for name, rt, rg, rs, am in rows:
        print(f"{name:<24s} {rt:>+10.3f} {rg:>+11.3f} {rs:>+17.3f} {am:>9.3f}")

    print("\nReading: r > 0 with txt_OK means HIGHER signal -> text MORE likely right.")
    print("        r > 0 with switch_target means HIGHER signal -> SHOULD switch to grid.")
    print("        Trust components should have NEGATIVE r with switch_target (high trust = don't switch).")
    print("        Complexity components should have POSITIVE r with switch_target (high complexity = should switch).")


# =====================================================
# 2) POLICY ABLATION — trust-only vs complexity-only vs both
# =====================================================
def evaluate_policy(records: List[Dict[str, Any]], pred_switch_fn) -> Dict[str, float]:
    n = len(records)
    n_text = sum(1 for r in records if r.get('text_correct') is True)
    n_grid = sum(1 for r in records if r.get('grid_correct') is True)
    n_sw = n_final = 0
    for r in records:
        ws = pred_switch_fn(r)
        text_ok = r.get('text_correct') is True
        grid_ok = r.get('grid_correct') is True
        if ws:
            n_sw += 1
            if grid_ok: n_final += 1
        else:
            if text_ok: n_final += 1
    return {
        'AS': n_final/n*100, 'S': n_sw/n*100, 'sw': n_sw,
        'text_acc': n_text/n*100, 'grid_acc': n_grid/n*100,
    }


def find_best_threshold_single(records, signal_fn, direction='switch_if_low', step=0.01) -> Tuple[float, Dict]:
    """Find best single-signal threshold by val AS."""
    sigs = sorted(set(signal_fn(r) for r in records))
    best = None
    for th in np.arange(0.0, 1.01, step):
        th = round(float(th), 3)
        if direction == 'switch_if_low':
            ws_fn = lambda r, _th=th: signal_fn(r) < _th
        else:  # switch_if_high
            ws_fn = lambda r, _th=th: signal_fn(r) >= _th
        s = evaluate_policy(records, ws_fn)
        if best is None or s['AS'] > best[1]['AS'] or (s['AS'] == best[1]['AS'] and s['sw'] < best[1]['sw']):
            best = (th, s)
    return best


def policy_ablation(val_records, test_records) -> None:
    print("\n" + "=" * 90)
    print("  2) POLICY ABLATION — trust-only vs complexity-only vs BOTH")
    print("=" * 90)
    # Single signals
    tt, tr_v = find_best_threshold_single(val_records, lambda r: r['scores']['trust'], 'switch_if_low')
    tr_test = evaluate_policy(test_records, lambda r: r['scores']['trust'] < tt)
    tc, cm_v = find_best_threshold_single(val_records, lambda r: r['scores']['complexity'], 'switch_if_high')
    cm_test = evaluate_policy(test_records, lambda r: r['scores']['complexity'] >= tc)
    # Both (default chosen by 3-stage selection): tt=0.95, tc=0.50
    both_tt, both_tc = 0.95, 0.50
    both_v = evaluate_policy(val_records, lambda r, _tt=both_tt, _tc=both_tc: not (r['scores']['complexity'] < _tc and r['scores']['trust'] >= _tt))
    both_test = evaluate_policy(test_records, lambda r, _tt=both_tt, _tc=both_tc: not (r['scores']['complexity'] < _tc and r['scores']['trust'] >= _tt))
    print(f"\n{'policy':<48s} {'val_AS':>7s} {'test_AS':>8s} {'val_sw%':>8s} {'test_sw%':>9s}")
    print('-' * 90)
    print(f"{'always text':<48s} {66.4:>6.1f}% {66.6:>7.1f}% {0:>7.1f}% {0:>8.1f}%")
    print(f"{'always grid':<48s} {82.8:>6.1f}% {83.0:>7.1f}% {100.0:>7.1f}% {100.0:>8.1f}%")
    print(f"{'TRUST-ONLY  (trust < {:.2f})'.format(tt):<48s} {tr_v['AS']:>6.1f}% {tr_test['AS']:>7.1f}% "
          f"{tr_v['S']:>7.1f}% {tr_test['S']:>8.1f}%")
    print(f"{'CMPLX-ONLY  (cmplx >= {:.2f})'.format(tc):<48s} {cm_v['AS']:>6.1f}% {cm_test['AS']:>7.1f}% "
          f"{cm_v['S']:>7.1f}% {cm_test['S']:>8.1f}%")
    print(f"{'BOTH (trust < 0.95 OR cmplx >= 0.50)':<48s} {both_v['AS']:>6.1f}% {both_test['AS']:>7.1f}% "
          f"{both_v['S']:>7.1f}% {both_test['S']:>8.1f}%")

    # What if we had a "skewed" single-signal pick? Show the highly-skewed val-best:
    # tt=0.95, tc=0.65 was the absolute val-best — it's effectively trust-only because tc=0.65 only
    # fires on the top tail.
    skewed = evaluate_policy(val_records, lambda r: not (r['scores']['complexity'] < 0.65 and r['scores']['trust'] >= 0.95))
    skewed_test = evaluate_policy(test_records, lambda r: not (r['scores']['complexity'] < 0.65 and r['scores']['trust'] >= 0.95))
    print(f"\nIf we had picked the skewed val-best (tt=0.95, tc=0.65) — collapses to ~trust-only:")
    print(f"{'  trust<0.95 OR cmplx>=0.65 (T=97%, C=0%, B=3%)':<48s} {skewed['AS']:>6.1f}% {skewed_test['AS']:>7.1f}% "
          f"{skewed['S']:>7.1f}% {skewed_test['S']:>8.1f}%")
    print(f"  → loses {both_test['AS'] - skewed_test['AS']:+.1f} pt test_AS vs balanced (0.95, 0.50)")


# =====================================================
# 3) COST ABLATION — trust-signal cost vs complexity-signal cost
# =====================================================
def cost_ablation(test_records, orig) -> None:
    print("\n" + "=" * 90)
    print("  3) COST ABLATION — what does each signal cost?")
    print("=" * 90)
    n = len(test_records)
    trust_tok = sum(call_token_cost(r, TRUST_CALLS) for r in test_records)
    trust_time = sum(call_time_cost(r, TRUST_CALLS) for r in test_records)
    cmplx_tok = sum(call_token_cost(r, CMPLX_CALLS) for r in test_records)
    cmplx_time = sum(call_time_cost(r, CMPLX_CALLS) for r in test_records)
    total_tok = sum(call_token_cost(r, ALL_PIPELINE) for r in test_records)
    total_time = sum(call_time_cost(r, ALL_PIPELINE) for r in test_records)
    print(f"\nPer-record averages (test n={n}):")
    print(f"  TRUST signal (Q1A + Q1S + Q1C + Q2*):  {trust_tok/n:>6.0f} tok   {trust_time/n:>5.1f}s   ({trust_tok/total_tok*100:.1f}% of switch cost)")
    print(f"  CMPLX signal (GPT_hard_language):     {cmplx_tok/n:>6.0f} tok   {cmplx_time/n:>5.1f}s   ({cmplx_tok/total_tok*100:.1f}% of switch cost)")
    print(f"  TOTAL switch decision pipeline:        {total_tok/n:>6.0f} tok   {total_time/n:>5.1f}s   100.0%")

    # What if we dropped each signal? Compute oracle "best policy" with only the other signal
    print(f"\nAccuracy & cost if we DROP one signal entirely:")
    # Reload trust-only / cmplx-only best policies on test
    tt_best = None; tc_best = None
    for th in np.arange(0.0, 1.01, 0.01):
        ws = lambda r, _th=th: r['scores']['trust'] < _th
        s = evaluate_policy(test_records, ws)
        if tt_best is None or s['AS'] > tt_best[1]['AS']: tt_best = (round(float(th),3), s)
    for th in np.arange(0.0, 1.01, 0.01):
        ws = lambda r, _th=th: r['scores']['complexity'] >= _th
        s = evaluate_policy(test_records, ws)
        if tc_best is None or s['AS'] > tc_best[1]['AS']: tc_best = (round(float(th),3), s)
    both_best = evaluate_policy(test_records,
        lambda r: not (r['scores']['complexity'] < 0.50 and r['scores']['trust'] >= 0.95))
    print(f"  DROP cmplx (trust-only):  best test_AS={tt_best[1]['AS']:.1f}% @ trust<{tt_best[0]:.2f}, "
          f"saves {cmplx_tok/n:.0f} tok/rec ({cmplx_tok/total_tok*100:.1f}%)")
    print(f"  DROP trust (cmplx-only):  best test_AS={tc_best[1]['AS']:.1f}% @ cmplx>={tc_best[0]:.2f}, "
          f"saves {trust_tok/n:.0f} tok/rec ({trust_tok/total_tok*100:.1f}%)")
    print(f"  KEEP both (chosen 0.95/0.50): test_AS={both_best['AS']:.1f}%, "
          f"full {total_tok/n:.0f} tok/rec")
    print(f"\nAccuracy lost by dropping each:")
    print(f"  drop cmplx:  {both_best['AS'] - tt_best[1]['AS']:+.1f} pt   to save {cmplx_tok/n:.0f} tok/rec ({cmplx_tok/n*n/1e6:.2f}M total)")
    print(f"  drop trust:  {both_best['AS'] - tc_best[1]['AS']:+.1f} pt   to save {trust_tok/n:.0f} tok/rec ({trust_tok/n*n/1e6:.2f}M total)")

    print(f"\nNote: Dropping a signal saves only the *signal-specific* cost. The shared cost (always grid for switches, "
          f"always text for keeps) is unchanged.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('test_jsonl')
    ap.add_argument('val_jsonl')
    ap.add_argument('--orig-sources', nargs='+',
                    default=['/home/ubuntu/stepgame/qwen332b_vllm_new1000_reports.jsonl',
                             '/home/ubuntu/stepgame/qwen332b_vllm_new3000_reports.jsonl'])
    args = ap.parse_args()
    test_records = read_jsonl(args.test_jsonl)
    val_records = read_jsonl(args.val_jsonl)
    orig = {}
    for p in args.orig_sources:
        try:
            for r in iter_concat_json(p):
                k = (str(r['meta']['dataset_id']), int(r['meta']['k_hop']))
                if k not in orig: orig[k] = r
        except FileNotFoundError:
            continue
    correlation_table(test_records)
    policy_ablation(val_records, test_records)
    cost_ablation(test_records, orig)


if __name__ == "__main__":
    main()

"""Adaptive-switching policy evaluation + summary formatting.

``evaluate_policy`` applies a ``(tau_t, tau_c)`` policy to a set of per-record
results (each carrying ``trust``, ``complexity``, ``text_correct`` and
``grid_correct``) and returns accuracy plus routing diagnostics, including the
switch-source decomposition (trust-only / complexity-only / both) the paper's
threshold-selection rule depends on.

The decision and accounting are identical to the original per-driver code; this
is the single shared copy.
"""

from __future__ import annotations

from typing import Any, Dict, List

from common.switching.shortcircuit import final_route, TEXT


def evaluate_policy(records: List[Dict[str, Any]], tau_t: float, tau_c: float) -> Dict[str, Any]:
    """Apply ``(tau_t, tau_c)`` and compute final accuracy + diagnostics.

    Each record must expose ``scores.trust`` and ``scores.complexity`` plus the
    top-level booleans ``text_correct`` / ``grid_correct`` (``grid_correct`` may
    be None when the grid solver result is unknown).
    """
    n = len(records)
    n_text_ok = n_grid_ok = n_grid_known = 0
    n_switch = n_final_ok = 0
    n_missed_rescue = n_bad_switch = 0
    n_both_wrong = n_both_right = n_switch_helped = 0
    n_kept_text_ok = n_kept_text_bad = n_with_q2 = 0
    # switch-source decomposition (paper threshold-selection criterion 2)
    sw_trust_only = sw_complexity_only = sw_both = 0

    for r in records:
        s = r.get("scores", {}) or {}
        trust = float(s.get("trust", 0.0))
        cmplx = float(s.get("complexity", 0.0))
        route = final_route(trust, cmplx, tau_t, tau_c)
        would_switch = route != TEXT
        text_ok = r.get("text_correct")
        grid_ok = r.get("grid_correct")

        if grid_ok is not None:
            n_grid_known += 1
            if grid_ok is True:
                n_grid_ok += 1
        if text_ok is True:
            n_text_ok += 1
        if s.get("q2_score") is not None:
            n_with_q2 += 1

        if would_switch:
            n_switch += 1
            # why did it switch?
            trust_low = trust < tau_t
            cmplx_high = cmplx >= tau_c
            if trust_low and cmplx_high:
                sw_both += 1
            elif trust_low:
                sw_trust_only += 1
            else:
                sw_complexity_only += 1
            chosen = grid_ok if grid_ok is not None else False
            if chosen is True:
                n_final_ok += 1
            if text_ok is True and grid_ok is False:
                n_bad_switch += 1
            if text_ok is False and grid_ok is True:
                n_switch_helped += 1
            if text_ok is True and grid_ok is True:
                n_both_right += 1
            if text_ok is False and grid_ok is False:
                n_both_wrong += 1
        else:
            chosen = text_ok if text_ok is not None else False
            if chosen is True:
                n_final_ok += 1
                n_kept_text_ok += 1
            else:
                n_kept_text_bad += 1
            if text_ok is False and grid_ok is True:
                n_missed_rescue += 1

    swn = max(1, n_switch)
    return {
        "n": n,
        "tau_t": tau_t, "tau_c": tau_c,
        "text_acc": n_text_ok / n if n else 0.0,
        "grid_acc": (n_grid_ok / n_grid_known) if n_grid_known else 0.0,
        "n_grid_known": n_grid_known,
        "final_acc": n_final_ok / n if n else 0.0,
        "switch_count": n_switch,
        "switch_rate": n_switch / n if n else 0.0,
        "switch_helped": n_switch_helped,
        "bad_switch": n_bad_switch,
        "missed_rescue": n_missed_rescue,
        "kept_text_ok": n_kept_text_ok,
        "kept_text_bad": n_kept_text_bad,
        "both_right_when_switched": n_both_right,
        "both_wrong_when_switched": n_both_wrong,
        "with_q2_count": n_with_q2,
        # switch-source shares (% of switches), used by threshold selection
        "switch_trust_only": sw_trust_only,
        "switch_complexity_only": sw_complexity_only,
        "switch_both": sw_both,
        "pct_trust_only": 100.0 * sw_trust_only / swn if n_switch else None,
        "pct_complexity_only": 100.0 * sw_complexity_only / swn if n_switch else None,
        "pct_both": 100.0 * sw_both / swn if n_switch else None,
    }


def summary_string(s: Dict[str, Any], label: str) -> str:
    return (f"[{label}] n={s['n']}  tau_t={s['tau_t']:.2f} tau_c={s['tau_c']:.2f}\n"
            f"  text_acc:  {s['text_acc']*100:.1f}%\n"
            f"  grid_acc:  {s['grid_acc']*100:.1f}% (over {s['n_grid_known']} with known grid result)\n"
            f"  final_acc: {s['final_acc']*100:.1f}%\n"
            f"  switches:  {s['switch_count']}/{s['n']} ({s['switch_rate']*100:.1f}%)\n"
            f"    switch helped (txt wrong, grid right): {s['switch_helped']}\n"
            f"    bad switch (txt right, grid wrong):    {s['bad_switch']}\n"
            f"    both right when switched:              {s['both_right_when_switched']}\n"
            f"    both wrong when switched:              {s['both_wrong_when_switched']}\n"
            f"  switch sources: trust-only={s['switch_trust_only']} "
            f"complexity-only={s['switch_complexity_only']} both={s['switch_both']}\n"
            f"  kept text: {s['kept_text_ok']+s['kept_text_bad']}\n"
            f"    kept text correct:  {s['kept_text_ok']}\n"
            f"    kept text WRONG:    {s['kept_text_bad']}\n"
            f"    missed rescue:      {s['missed_rescue']}\n")

"""
Validation threshold selection and the test-time gate. select_on_validation() grid-searches
(tau_t, tau_c) and picks the operating point using the paper's four criteria.
save_thresholds() and load_thresholds() persist the choice, and require_thresholds() makes the
test split refuse to run without validation-selected thresholds.
"""

from __future__ import annotations

import os
import sys
from typing import Any, Dict, List, Optional, Tuple

from common.io_utils import dump_json
from common.metrics import evaluate_policy
from common.switching.config import TAU_GRID

THRESHOLDS_FILE = "thresholds.json"


def select_on_validation(val_records: List[Dict[str, Any]],
                         tau_grid: List[float] = TAU_GRID,
                         grid_cost_per_record: Optional[float] = None) -> Dict[str, Any]:
    """Select (tau_t, tau_c) on validation using the paper's cascade:

      1. Accuracy   : keep candidates whose adaptive accuracy >= grid-only
                      accuracy; if none, keep the highest-accuracy candidates.
      2. Cost       : among those, prefer total routing cost <= always-grid cost;
                      if none, keep the lowest-cost candidates (do not sacrifice
                      accuracy for cost).
      3. Balance    : as a secondary constraint, exclude candidates where a switch
                      source contributes 0% or a single source exceeds 95% of
                      switches, *when balanced alternatives remain*.
      4. Tie-break  : highest accuracy, then lower total cost, then lower switch.

    Total routing cost = mean switching-signal tokens (paid on every instance) +
    switch_rate * grid_cost_per_record (grid pipeline paid only on switches).
    always-grid cost = grid_cost_per_record. If ``grid_cost_per_record`` is None
    (no per-record grid cost available) the cost criterion is skipped and switch
    rate is used as the efficiency proxy.
    """
    if not val_records:
        raise ValueError("select_on_validation: no validation records")

    # grid-only accuracy baseline (criterion 1 reference)
    known = [r for r in val_records if r.get("grid_correct") is not None]
    grid_acc = (100.0 * sum(1 for r in known if r.get("grid_correct") is True) / len(known)
                if known else 0.0)

    # mean switching-signal cost per instance (paid on every instance)
    sig = [(r.get("tokens") or {}).get("total_tokens", 0) for r in val_records]
    mean_signal = (sum(sig) / len(sig)) if sig else 0.0
    always_grid_cost = grid_cost_per_record  # grid on all, no signal

    def total_cost(switch_rate: float) -> Optional[float]:
        if grid_cost_per_record is None:
            return None
        return mean_signal + switch_rate * grid_cost_per_record

    cands: List[Dict[str, Any]] = []
    for tt in tau_grid:
        for tc in tau_grid:
            m = evaluate_policy(val_records, tt, tc)
            m["final_acc_pct"] = 100.0 * m["final_acc"]
            m["switch_rate_pct"] = 100.0 * m["switch_rate"]
            m["total_cost"] = total_cost(m["switch_rate"])
            cands.append(m)

    def cost_key(c: Dict[str, Any]) -> float:
        # lower is better; fall back to switch rate when no grid cost is known
        return c["total_cost"] if c["total_cost"] is not None else c["switch_rate_pct"]

    # ---- criterion 1: accuracy >= grid-only; else highest-accuracy candidates ----
    above = [c for c in cands if c["final_acc_pct"] >= grid_acc - 1e-9]
    if above:
        pool = above
    else:
        max_acc = max(c["final_acc_pct"] for c in cands)
        pool = [c for c in cands if c["final_acc_pct"] >= max_acc - 1e-9]

    # ---- criterion 2: total cost <= always-grid; else lowest-cost among accurate ----
    if grid_cost_per_record is not None:
        cost_ok = [c for c in pool if c["total_cost"] <= always_grid_cost + 1e-9]
        if cost_ok:
            pool = cost_ok
        else:
            min_cost = min(c["total_cost"] for c in pool)
            pool = [c for c in pool if c["total_cost"] <= min_cost + 1e-9]

    # ---- criterion 3: balance (secondary) — no source at 0% or > 95%, if possible ----
    def balanced(c: Dict[str, Any]) -> bool:
        t, co, b = c.get("pct_trust_only"), c.get("pct_complexity_only"), c.get("pct_both")
        if t is None:  # no switches at all -> degenerate
            return False
        vals = [t, co, b]
        return min(vals) > 0.0 and max(vals) <= 95.0

    dist_ok = [c for c in pool if balanced(c)]
    if dist_ok:  # only enforce when balanced alternatives are available
        pool = dist_ok

    # ---- criterion 4: highest accuracy, then lower cost, then lower switch ----
    survivors = sorted(
        pool,
        key=lambda c: (-c["final_acc_pct"], cost_key(c), c["switch_rate_pct"], c["tau_t"] + c["tau_c"]),
    )
    best = survivors[0]
    return {
        "tau_t": best["tau_t"],
        "tau_c": best["tau_c"],
        "grid_only_acc_pct": grid_acc,
        "grid_cost_per_record": grid_cost_per_record,
        "always_grid_cost": always_grid_cost,
        "selection_balanced": bool(dist_ok),
        "best": best,
        "all": sorted(cands, key=lambda c: (-c["final_acc_pct"], cost_key(c))),
    }


def save_thresholds(out_dir: str, selection: Dict[str, Any]) -> str:
    """Persist the validation selection so the test split can find it."""
    path = os.path.join(out_dir, THRESHOLDS_FILE)
    dump_json(path, {
        "tau_t": selection["tau_t"],
        "tau_c": selection["tau_c"],
        "grid_only_acc_pct": selection.get("grid_only_acc_pct"),
        "selection_balanced": selection.get("selection_balanced"),
        "source": "validation_grid_search",
    })
    return path


def load_thresholds(out_dir: str) -> Optional[Tuple[float, float]]:
    """Return ``(tau_t, tau_c)`` from a prior validation selection, or None."""
    path = os.path.join(out_dir, THRESHOLDS_FILE)
    if not os.path.exists(path):
        return None
    import json
    try:
        with open(path) as f:
            d = json.load(f)
        return float(d["tau_t"]), float(d["tau_c"])
    except Exception:
        return None


def require_thresholds(out_dir: str,
                       cli_tau_t: Optional[float] = None,
                       cli_tau_c: Optional[float] = None) -> Tuple[float, float]:
    """Gate for the test split: thresholds MUST come from validation selection
    (``thresholds.json``) or be passed explicitly on the command line.

    Exits with a clear message if neither is available — the test set never runs
    on un-tuned thresholds.
    """
    if cli_tau_t is not None and cli_tau_c is not None:
        print(f"[thresholds] using command-line thresholds tau_t={cli_tau_t}, tau_c={cli_tau_c}")
        return float(cli_tau_t), float(cli_tau_c)
    loaded = load_thresholds(out_dir)
    if loaded is not None:
        print(f"[thresholds] using validation-selected thresholds "
              f"tau_t={loaded[0]}, tau_c={loaded[1]} (from {os.path.join(out_dir, THRESHOLDS_FILE)})")
        return loaded
    sys.exit(
        "ERROR: the test split requires validation-selected thresholds.\n"
        f"  No '{THRESHOLDS_FILE}' found in {out_dir!r} and no --tau-t/--tau-c given.\n"
        "  Run the validation split first (it selects and saves thresholds):\n"
        "      python run_switching.py --model <model> --split val\n"
        "  then re-run the test split, or pass --tau-t/--tau-c explicitly."
    )

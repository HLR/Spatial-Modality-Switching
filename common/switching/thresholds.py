"""Validation-set threshold selection, persistence, and the test-time gate.

Two responsibilities:

1. :func:`select_on_validation` — grid-search ``(tau_t, tau_c)`` on the
   validation split and pick the operating point using the paper's four
   criteria (in order):

     1. Prefer candidates whose adaptive accuracy matches or exceeds the
        grid-only validation accuracy; if none do, keep the top-accuracy ones.
     2. Prefer thresholds where all three switch sources (trust-only,
        complexity-only, both) each contribute >= 10% of switches; if none
        satisfy this balance, skip the criterion rather than over-prune.
     3. Among the survivors, prefer a lower switch rate (less grid usage).
     4. Break ties by higher accuracy, then lower switch rate, then smaller
        ``tau_t + tau_c``.

2. :func:`require_thresholds` — the gate the test split calls.  The test set
   **refuses to run** unless thresholds were either selected on validation
   (persisted to ``thresholds.json``) or passed explicitly on the command line.
   This enforces the paper's protocol: tune on validation, report on a disjoint
   test split.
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
                         tau_grid: List[float] = TAU_GRID) -> Dict[str, Any]:
    """Run the four-criteria selection and return the chosen point + trace."""
    if not val_records:
        raise ValueError("select_on_validation: no validation records")

    # grid-only accuracy baseline (criterion 1 reference)
    known = [r for r in val_records if r.get("grid_correct") is not None]
    grid_acc = (100.0 * sum(1 for r in known if r.get("grid_correct") is True) / len(known)
                if known else 0.0)

    cands: List[Dict[str, Any]] = []
    for tt in tau_grid:
        for tc in tau_grid:
            m = evaluate_policy(val_records, tt, tc)
            m["final_acc_pct"] = 100.0 * m["final_acc"]
            m["switch_rate_pct"] = 100.0 * m["switch_rate"]
            cands.append(m)

    # ---- criterion 1: accuracy >= grid-only; else top-accuracy pool ----
    above = [c for c in cands if c["final_acc_pct"] >= grid_acc - 1e-9]
    if above:
        pool = above
    else:
        pool = sorted(cands, key=lambda c: -c["final_acc_pct"])[:20]

    # ---- criterion 2: all three switch sources >= 10% ----
    def balanced(c: Dict[str, Any]) -> bool:
        return (c["pct_trust_only"] is not None
                and c["pct_trust_only"] >= 10.0
                and c["pct_complexity_only"] >= 10.0
                and c["pct_both"] >= 10.0)

    dist_ok = [c for c in pool if balanced(c)]
    pool2 = dist_ok if dist_ok else pool

    # ---- criterion 3: prefer lower switch rate (keep lower half) ----
    pool2 = sorted(pool2, key=lambda c: c["switch_rate_pct"])
    if dist_ok:
        nlow = max(1, len(pool2) // 2)
        survivors = pool2[:nlow]
    else:
        survivors = pool2

    # ---- criterion 4: tie-break ----
    survivors = sorted(
        survivors,
        key=lambda c: (-c["final_acc_pct"], c["switch_rate_pct"], c["tau_t"] + c["tau_c"]),
    )
    best = survivors[0]
    return {
        "tau_t": best["tau_t"],
        "tau_c": best["tau_c"],
        "grid_only_acc_pct": grid_acc,
        "selection_balanced": bool(dist_ok),
        "best": best,
        "all": sorted(cands, key=lambda c: (-c["final_acc_pct"], c["switch_rate_pct"])),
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

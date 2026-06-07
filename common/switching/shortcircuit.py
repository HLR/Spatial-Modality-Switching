"""
The short-circuit routing cascade, which avoids computing signals it does not need.
after_faithfulness() decides from the faithfulness score alone when possible,
after_complexity() decides once complexity is known, and final_route() applies the full
rule (keep text iff T >= tau_t and C < tau_c). Stage and Route hold a step's outcome.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from common.switching.trust import TRUST_W, trust_bounds

TEXT = "text"
GRID = "grid"


class Route:
    TEXT = TEXT
    GRID = GRID


@dataclass
class Stage:
    """Outcome of one cascade step."""
    route: Optional[str]          # decided route, or None if more signals needed
    need_complexity: bool         # must compute C next?
    need_plausibility: bool       # must compute P next?
    reason: str


def after_faithfulness(faithfulness: float, tau_t: float, tau_c: float,
                       plausibility_available: bool = True) -> Stage:
    """Step 1.  Decide using F alone if possible."""
    _, t_max = trust_bounds(faithfulness)
    if t_max < tau_t:
        return Stage(GRID, False, False,
                     f"t_max {t_max:.2f} < tau_t {tau_t} -> switch (skip C, P)")
    if not plausibility_available:
        # P can never be computed; trust collapses to F.  We still need C to
        # know whether the (C < tau_c) half of the keep-text rule holds.
        return Stage(None, True, False, "plausibility_unavailable -> trust=F, need C")
    return Stage(None, True, False, "F inconclusive -> need C")


def after_complexity(faithfulness: float, complexity: float, tau_t: float, tau_c: float,
                     plausibility_available: bool = True) -> Stage:
    """Step 2.  C is now known; decide or fall through to P."""
    if complexity >= tau_c:
        return Stage(GRID, False, False,
                     f"C {complexity:.2f} >= tau_c {tau_c} -> switch (skip P)")
    if not plausibility_available:
        # trust = F; keep text iff F >= tau_t (C < tau_c already holds here).
        keep = faithfulness >= tau_t
        return Stage(TEXT if keep else GRID, False, False,
                     f"no P; trust=F {faithfulness:.2f} vs tau_t {tau_t}")
    t_min, t_max = trust_bounds(faithfulness)
    if t_min >= tau_t:
        return Stage(TEXT, False, False,
                     f"t_min {t_min:.2f} >= tau_t {tau_t} and C < tau_c -> keep text (skip P)")
    if t_max < tau_t:
        return Stage(GRID, False, False,
                     f"t_max {t_max:.2f} < tau_t {tau_t} -> switch (skip P)")
    return Stage(None, False, True, "C < tau_c but trust ambiguous -> need P")


def final_route(trust: float, complexity: float, tau_t: float, tau_c: float) -> str:
    """The full rule once T and C are both known."""
    keep_text = (complexity < tau_c) and (trust >= tau_t)
    return TEXT if keep_text else GRID


def decide(faithfulness: float, complexity: float, trust: float,
           tau_t: float, tau_c: float) -> str:
    """Convenience wrapper for offline evaluation when all signals are present."""
    return final_route(trust, complexity, tau_t, tau_c)

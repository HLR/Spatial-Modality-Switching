"""Short-circuit cascade for the switching decision.

The routing rule keeps natural-language reasoning iff ``T >= tau_t`` and
``C < tau_c``; otherwise it switches to grid-based reasoning.  Computing every
signal for every instance is wasteful, so we compute them in the order
F -> C -> P and stop as soon as the route is fixed (paper §"Short-Circuit
Computation for Switching"):

  1. Compute F.  Since ``T = 0.6F + 0.4P`` and ``P in [0, 1]``, the best
     possible trust is ``t_max = 0.6F + 0.4``.  If ``t_max < tau_t`` the
     instance is already untrustworthy -> **switch, skip C and P**.
  2. Otherwise compute C.  If ``C >= tau_c`` the instance is too complex ->
     **switch, skip P**.
  3. Otherwise compute P, form ``T = 0.6F + 0.4P``, and keep text iff
     ``T >= tau_t`` (``C < tau_c`` already holds), else switch.

A symmetric optimisation: once C is known and ``t_min = 0.6F >= tau_t``, the
instance stays text regardless of P, so P can be skipped there too.

The same three predicates drive both the live runner (to skip LLM calls) and
the offline cost model in the analysis scripts, so reported cost matches the run.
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

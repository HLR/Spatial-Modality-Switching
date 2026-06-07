"""
The trustworthiness score. trustworthiness(F, P) returns T = 0.6F + 0.4P, or F alone when
plausibility is unavailable, and trust_bounds(F) returns the lowest and highest T reachable
over P, which the short-circuit uses to decide early.
"""

from __future__ import annotations

from typing import Optional, Tuple

# (w_F, w_P) — faithfulness gets 0.6, plausibility 0.4.
TRUST_W: Tuple[float, float] = (0.60, 0.40)


def trustworthiness(faithfulness: float, plausibility: Optional[float]) -> float:
    """T = 0.6*F + 0.4*P.  If ``plausibility`` is None (P was short-circuited),
    fall back to faithfulness alone."""
    f = float(faithfulness)
    if plausibility is None:
        return f
    return TRUST_W[0] * f + TRUST_W[1] * float(plausibility)


def trust_bounds(faithfulness: float) -> Tuple[float, float]:
    """Given F, the reachable range of T over all P in [0, 1].

    ``t_min = 0.6*F`` (P = 0), ``t_max = 0.6*F + 0.4`` (P = 1).  These bounds are
    what let the short-circuit skip the plausibility computation.
    """
    f = float(faithfulness)
    return TRUST_W[0] * f, TRUST_W[0] * f + TRUST_W[1]

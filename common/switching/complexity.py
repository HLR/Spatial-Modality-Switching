"""
Computes the complexity score C. sat(x, c) is the saturating ratio x/(x+c) used to squash
raw counts, clip01() clamps a value to [0, 1], and weighted_complexity() combines the
per-component scores with a dataset's Table-5 weights and returns the final C.
"""

from __future__ import annotations

from typing import Any, Dict

from common.switching.config import COMPONENTS, ComplexityConfig


def clip01(x: float) -> float:
    try:
        x = float(x)
    except Exception:
        return 0.0
    return 0.0 if x < 0 else (1.0 if x > 1 else x)


def sat(x: float, c: float) -> float:
    """Saturating ratio ``sat(x, c) = x / (x + c)`` — bounded in [0, 1), with
    ``c`` the half-saturation point (``sat(c, c) = 0.5``)."""
    x = float(max(0.0, x))
    c = float(max(1e-9, c))
    return x / (x + c)


def weighted_complexity(components: Dict[str, float], cfg: ComplexityConfig) -> Dict[str, Any]:
    """Combine per-component scores into the final ``C`` in [0, 1].

    ``components`` maps component keys (a subset of :data:`COMPONENTS`) to their
    [0, 1] scores; missing components count as 0.  Returns the score plus the
    weights actually applied (handy for logging / reproducibility).
    """
    comp = {k: clip01(components.get(k, 0.0)) for k in COMPONENTS}
    score = sum(cfg.weights[k] * comp[k] for k in COMPONENTS)
    return {
        "complexity_score_0_1": clip01(score),
        "components": comp,
        "weights": dict(cfg.weights),
        "config": cfg.name,
    }

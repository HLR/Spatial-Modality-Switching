"""
The switching-metric package. It exposes the per-dataset complexity weights (config), the
complexity aggregation (complexity), the trust formula T = 0.6F + 0.4P (trust), the
short-circuit routing cascade (shortcircuit), and the validation threshold selection
(thresholds).
"""

from common.switching.config import (  # noqa: F401
    COMPLEXITY_CONFIGS, ComplexityConfig, MODEL_THRESHOLDS,
    DEFAULT_THRESHOLDS, TAU_GRID,
)
from common.switching.complexity import sat, weighted_complexity, clip01  # noqa: F401
from common.switching.trust import TRUST_W, trustworthiness  # noqa: F401
from common.switching.shortcircuit import Route, decide  # noqa: F401

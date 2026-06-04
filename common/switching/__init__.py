"""The paper's switching metric, dataset-agnostic.

Pieces:
  - ``config``       Table-5 complexity weights + saturation caps per dataset,
                     and the per-model (tau_t, tau_c) thresholds.
  - ``complexity``   sat(x,c) + weighted aggregation of the C components.
  - ``trust``        T = 0.6*F + 0.4*P.
  - ``shortcircuit`` the cost-saving cascade (skip C and/or P when the route is
                     already decided) — the run-time efficiency described in the
                     paper's "Short-Circuit Computation for Switching".
  - ``thresholds``   validation grid-search with the paper's 4-criteria
                     selection, plus persistence + the "test refuses to run
                     without validation-selected thresholds" gate.

Dataset-specific *feature extraction* (how each raw component is measured from a
story) stays in each dataset's package; only the maths that is identical across
datasets lives here.
"""

from common.switching.config import (  # noqa: F401
    COMPLEXITY_CONFIGS, ComplexityConfig, MODEL_THRESHOLDS,
    DEFAULT_THRESHOLDS, TAU_GRID,
)
from common.switching.complexity import sat, weighted_complexity, clip01  # noqa: F401
from common.switching.trust import TRUST_W, trustworthiness  # noqa: F401
from common.switching.shortcircuit import Route, decide  # noqa: F401

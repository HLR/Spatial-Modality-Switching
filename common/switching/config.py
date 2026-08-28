"""
Configuration for the switching metric. ComplexityConfig holds one dataset's Table-5
component weights and saturation caps, and COMPLEXITY_CONFIGS maps each dataset to its
config. It also defines the tau search grid and the per-model default thresholds.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

# Component keys, in the order they appear in Table 5.
#   SB = Support Burden       SD = Selection Difficulty   CL = Chain Length
#   HL = Hard Language        DB = Diagonal Burden        EL = Entity Load
#   CF = Coreference Difficulty
COMPONENTS: List[str] = ["SB", "SD", "CL", "HL", "DB", "EL", "CF"]


@dataclass(frozen=True)
class ComplexityConfig:
    """Weights + saturation caps for one dataset's complexity score ``C``.

    ``weights`` maps each component in :data:`COMPONENTS` to its Table-5 weight
    (they sum to 1; a 0 weight means the component is inactive for that dataset).
    ``caps`` holds the half-saturation point ``c`` for the components that use
    ``sat(x, c) = x / (x + c)`` (SB, CL, EL).
    """

    name: str
    weights: Dict[str, float]
    caps: Dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        missing = [k for k in COMPONENTS if k not in self.weights]
        if missing:
            raise ValueError(f"{self.name}: missing weights for {missing}")
        # The Table-5 weights are used verbatim (no renormalisation). SpaRTUN's
        # row sums to 0.99 because of rounding in the paper; warn only if a
        # config drifts far from a proper distribution.
        total = sum(self.weights.values())
        if abs(total - 1.0) > 0.05:
            import warnings
            warnings.warn(f"{self.name}: weights sum to {total:.4f} (expected ~1.0)")

    def active(self) -> List[str]:
        return [k for k in COMPONENTS if self.weights.get(k, 0.0) > 0.0]


# ---------------------------------------------------------------------------
# Table 5 — C weight configurations per dataset.
# ---------------------------------------------------------------------------
# StepGame: controlled relation chains with distractor sentences and explicit
# directional composition -> structural multi-hop difficulty (SB, SD, CL, DB,
# EL active).  CF = 0 (entities are explicitly named).
STEPGAME = ComplexityConfig(
    name="stepgame",
    # EL dropped: nearly collinear with CL (r ~ 1.0) so it adds no independent
    # signal; removing it leaves adaptive accuracy unchanged.  Its 0.10 mass is
    # redistributed proportionally to the surviving components (sum stays 1.0).
    weights={"SB": 0.222, "SD": 0.167, "CL": 0.222, "HL": 0.278, "DB": 0.111, "EL": 0.00, "CF": 0.00},
    # SB and CL: difficulty rises sharply up to 5 hops, diminishing beyond.
    caps={"SB": 5.0, "CL": 5.0, "EL": 6.0},
)

# SpaRTUN: richer spatial language, quantifiers, mixed topological/directional
# relations, coreference -> linguistic + grounding difficulty (HL, CF largest).
# SD = 0 (no hidden support chain among controlled distractors); DB = 0 (RCC8 /
# directional primitives, no diagonal labels).
SPARTUN = ComplexityConfig(
    name="spartun",
    # SB dropped: near-zero correlation with correctness (~-0.03); removing it
    # sharpens C (-0.196 -> -0.224).  Its 0.11 mass is redistributed proportionally
    # to the surviving components (CL/HL/EL/CF) so C stays on [0, 1].
    weights={"SB": 0.00, "SD": 0.00, "CL": 0.124, "HL": 0.371, "DB": 0.00, "EL": 0.124, "CF": 0.371},
    # EL: c = median entity count (~10).  CL uses the shorter-chain cap.
    caps={"SB": 3.0, "CL": 3.0, "EL": 10.0},
)

COMPLEXITY_CONFIGS: Dict[str, ComplexityConfig] = {
    "stepgame": STEPGAME,
    "spartun": SPARTUN,
    "resq": SPARTUN,  # ReSQ shares SpaRTUN's relation inventory and difficulty profile
}


# ---------------------------------------------------------------------------
# Threshold grid + per-model operating points.
# ---------------------------------------------------------------------------
# Grid search over tau_t, tau_c in {0.05, 0.10, ..., 0.95}.
TAU_GRID: List[float] = [round(0.05 * i, 2) for i in range(1, 20)]

# Suggested default starting point for a new dataset/model ((0.85, 0.50)
# is a reasonable default across datasets and models).
DEFAULT_THRESHOLDS: Tuple[float, float] = (0.85, 0.50)

# Thresholds reported for the smaller-model experiments.  Main-model thresholds
# are *selected on validation* at run time (see thresholds.select_on_validation)
# and are therefore not hard-coded here.
MODEL_THRESHOLDS: Dict[str, Tuple[float, float]] = {
    # (tau_t, tau_c)
    "qwen8b": (0.85, 0.45),
    "qwen14b": (0.85, 0.45),
    "llama8b": (0.75, 0.30),   # lower tau_c reflects weaker text-only robustness
}

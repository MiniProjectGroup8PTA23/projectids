"""
IDS detection model package.

Exports:
    GaussianHMM          — 3-state HMM detector (BENIGN/PROBING/ATTACK) [new]
    GameTheoreticThreshold — Nash-equilibrium adaptation threshold [new]
    DetectionLifecycle   — finite-state detection lifecycle (WARMUP→COOLDOWN) [new]
    OnlineDDoSDetector   — original River logistic-regression detector (kept)
    FeatureReducer       — ExtraTrees feature selection (kept)

Note: OnlineDDoSDetector and FeatureReducer require `river`/`scikit-learn`.
They are imported lazily so the package loads without them.
"""

from .detection_state import (
    ALL_STATES,
    DetectionLifecycle,
    DetectionState,
)
from .game_theoretic import GameTheoreticThreshold
from .hmm_detector import (
    ATTACK,
    BENIGN,
    DEFAULT_PI,
    DEFAULT_TRANSITION,
    GaussianHMM,
    N_STATES,
    PROBING,
    STATES,
    State,
)

__all__ = [
    # New HMM core
    "GaussianHMM",
    "State",
    "STATES",
    "BENIGN",
    "PROBING",
    "ATTACK",
    "N_STATES",
    "DEFAULT_PI",
    "DEFAULT_TRANSITION",
    # Game theory
    "GameTheoreticThreshold",
    # Finite-state lifecycle
    "DetectionLifecycle",
    "DetectionState",
    "ALL_STATES",
]


def _legacy() -> tuple[type, type]:
    from .online_detector import FeatureReducer, OnlineDDoSDetector
    return OnlineDDoSDetector, FeatureReducer


# Lazy attribute access for legacy classes
def __getattr__(name):
    if name in ("OnlineDDoSDetector", "FeatureReducer"):
        OnlineDDoSDetector, FeatureReducer = _legacy()
        if name == "OnlineDDoSDetector":
            return OnlineDDoSDetector
        return FeatureReducer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

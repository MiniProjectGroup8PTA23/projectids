"""
IDS detection model package.

Exports:
    AGHMMDetector        — Adversarial Game-Theoretic HMM orchestrator [new]
    DetectionResult      — output of detect_batch() [new]
    GaussianHMM          — 6-state HMM detector (BENIGN/PROBING/4 attack types)
    GameTheoreticThreshold — per-type Nash-equilibrium adaptation threshold
    HedgeThresholdAdapter  — online regret-minimizing threshold adapter [new]
    MovingTargetFeatureSelector — randomized feature subspace per batch [new]
    AttackerStrategyInference — infers attacker's mixed strategy [new]
    DetectionLifecycle   — multi-type finite-state lifecycle (WARMUP→COOLDOWN)
    OnlineDDoSDetector   — original River logistic-regression detector (kept)
    FeatureReducer       — ExtraTrees feature selection (kept)

Note: OnlineDDoSDetector and FeatureReducer require `river`/`scikit-learn`.
They are imported lazily so the package loads without them.
"""

from .adversarial import (
    AttackerStrategyInference,
    HedgeThresholdAdapter,
    MovingTargetFeatureSelector,
)
from .aghmm_detector import AGHMMDetector, DetectionResult
from .detection_state import (
    ALL_STATES,
    DetectionLifecycle,
    DetectionState,
)
from .game_theoretic import (
    ALL_ATTACK_TYPES,
    AttackType,
    GameTheoreticThreshold,
)
from .hmm_detector import (
    ATTACK_APPLICATION_IDX,
    ATTACK_PROTOCOL_IDX,
    ATTACK_REFLECTION_IDX,
    ATTACK_STATE_IDXS,
    ATTACK_VOLUMETRIC_IDX,
    BENIGN_IDX,
    DEFAULT_PI,
    DEFAULT_TRANSITION,
    GaussianHMM,
    N_STATES,
    PROBING_IDX,
    STATES,
    State,
)

__all__ = [
    # Revolutionary AGHMM core
    "AGHMMDetector",
    "DetectionResult",
    "GaussianHMM",
    "State",
    "STATES",
    "BENIGN_IDX",
    "PROBING_IDX",
    "ATTACK_VOLUMETRIC_IDX",
    "ATTACK_PROTOCOL_IDX",
    "ATTACK_APPLICATION_IDX",
    "ATTACK_REFLECTION_IDX",
    "ATTACK_STATE_IDXS",
    "N_STATES",
    "DEFAULT_PI",
    "DEFAULT_TRANSITION",
    # Adversarial components
    "HedgeThresholdAdapter",
    "MovingTargetFeatureSelector",
    "AttackerStrategyInference",
    # Game theory (per-type)
    "GameTheoreticThreshold",
    "AttackType",
    "ALL_ATTACK_TYPES",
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

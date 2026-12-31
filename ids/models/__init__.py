"""
IDS detection model package — Group 4.

Modules:
    models.ghmm_detector      — Adversarial Game-Theoretic HMM (Module 4: Sidharth)
    models.online_detector    — Online SGD detector (Module 3: Kartik Anil)
    models.feature_reduction  — Mutual information feature selection (Module 3: Kartik Anil)
    models.game_theoretic     — Game-theoretic adaptation threshold (Module 4: Sidharth)
    models.detection_state    — Finite-state lifecycle (Module 4: Sidharth)
    models.adversarial        — Hedge, moving target, attacker inference (Module 4: Sidharth)

All modules are numpy/stdlib-only — no river, scikit-learn, or pandas required.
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
from .feature_reduction import FeatureReducer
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
from .online_detector import OnlineDDoSDetector

__all__ = [
    # AGHMM core (Module 4)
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
    # Adversarial components (Module 4)
    "HedgeThresholdAdapter",
    "MovingTargetFeatureSelector",
    "AttackerStrategyInference",
    # Game theory (Module 4)
    "GameTheoreticThreshold",
    "AttackType",
    "ALL_ATTACK_TYPES",
    # Finite-state lifecycle (Module 4)
    "DetectionLifecycle",
    "DetectionState",
    "ALL_STATES",
    # ML (Module 3)
    "OnlineDDoSDetector",
    "FeatureReducer",
]

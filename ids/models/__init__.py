"""
IDS detection model package — Module 4 (IDS Engine)
Group 4 | DDoS-Specific Online IDS with Explainable Concept Drift
Member: Sidharth Dileep (PTA23CC054)

Exports:
    AGHMMDetector        — Adversarial Game-Theoretic HMM orchestrator
    DetectionResult      — output of detect_batch()
    GaussianHMM          — 6-state HMM detector (BENIGN/PROBING/4 attack types)
    GameTheoreticThreshold — per-type Nash-equilibrium adaptation threshold
    HedgeThresholdAdapter  — online regret-minimizing threshold adapter
    MovingTargetFeatureSelector — randomized feature subspace per batch
    AttackerStrategyInference — infers attacker's mixed strategy
    DetectionLifecycle   — finite-state lifecycle (WARMUP→COOLDOWN)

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

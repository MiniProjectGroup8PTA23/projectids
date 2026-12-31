"""
Adversarial Game-Theoretic HMM (AGHMM) Detector.

The main entry point for the `ids` component. Combines:

1.  **GaussianHMM** — 6-state detector classifying BENIGN / PROBING /
    ATTACK_VOLUMETRIC / ATTACK_PROTOCOL / ATTACK_APPLICATION /
    ATTACK_REFLECTION
2.  **HedgeThresholdAdapter** — per-type, regret-minimizing adaptation
    thresholds that evolve online (no fixed p*)
3.  **MovingTargetFeatureSelector** — random feature subspace per batch to
    prevent attacker overfitting
4.  **AttackerStrategyInference** — infers attacker's mixed strategy from
    observed state sequences
5.  **DetectionLifecycle** — finite-state WARMUP→COOLDOWN with per-type
    cooldown tracking

Usage
-----
```python
detector = AGHMMDetector(n_features=20)
detector.fit_warmup(X_warmup, y_warmup)

for batch_id, (X_batch, y_batch) in enumerate(stream):
    result = detector.detect_batch(X_batch, batch_id)
    # result.adapted -> tell ml part to retrain
    # result.predicted_type -> tell ui+testing what to display
```
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .adversarial import (
    AttackerStrategyInference,
    HedgeThresholdAdapter,
    MovingTargetFeatureSelector,
)
from .detection_state import (
    DetectionLifecycle,
    DetectionState,
    ALL_STATES as LIFECYCLE_STATES,
)
from .game_theoretic import AttackType, ALL_ATTACK_TYPES
from .hmm_detector import (
    ATTACK_STATE_IDXS,
    ATTACK_VOLUMETRIC_IDX,
    BENIGN_IDX,
    GaussianHMM,
    N_STATES,
    STATES,
    State,
)

ATTACK_IDX_TO_TYPE: dict[int, AttackType] = {
    ATTACK_VOLUMETRIC_IDX: "ATTACK_VOLUMETRIC",
    3: "ATTACK_PROTOCOL",
    4: "ATTACK_APPLICATION",
    5: "ATTACK_REFLECTION",
}

ATTACK_IDX_TO_TYPE_inv: dict[str, int] = {v: k for k, v in ATTACK_IDX_TO_TYPE.items()}


@dataclass
class DetectionResult:
    """
    Output of AGHMMDetector.detect_batch().

    Attributes
    ----------
    batch_id : int
    predicted_label : int
        0 = BENIGN/PROBING, 1 = any ATTACK type
    predicted_type : str | None
        Attack type name if predicted state is an attack, else None
    state : DetectionState
        Current lifecycle state
    p_attack : float
        P(any ATTACK state | batch)
    p_by_type : dict[str, float]
        P(specific attack type | batch), keyed by attack type
    adapted : bool
        Whether adaptation fired this batch
    adapted_type : str | None
        Which attack type triggered adaptation
    feature_subset : np.ndarray
        Feature indices used (moving target)
    transition_matrix : np.ndarray
        Current HMM transition matrix (for audit)
    """

    batch_id: int
    predicted_label: int
    predicted_type: Optional[str]
    state: DetectionState
    p_attack: float
    p_by_type: dict[str, float]
    adapted: bool
    adapted_type: Optional[str]
    feature_subset: np.ndarray
    transition_matrix: np.ndarray


@dataclass
class AGHMMDetector:
    """
    Adversarial Game-Theoretic HMM detector.

    Parameters
    ----------
    n_features : int
        Total features after ExtraTrees reduction (expected 20).
    subset_size : int
        Features presented to HMM per batch (moving target).
    hedge_eta : float
        Learning rate for threshold adaptation.
    confirm_batches : int
        Consecutive batches above threshold for confirmation.
    cooldown_batches : int
        Post-adaptation suppression batches.
    """

    n_features: int = 20
    subset_size: int = 15
    hedge_eta: float = 0.1
    confirm_batches: int = 2
    cooldown_batches: int = 5

    # Sub-components (initialized in setup())
    hmm: Optional[GaussianHMM] = None
    lifecycle: Optional[DetectionLifecycle] = None
    threshold_adapters: dict[str, HedgeThresholdAdapter] = field(
        default_factory=dict
    )
    feature_selector: Optional[MovingTargetFeatureSelector] = None
    strategy_inference: Optional[AttackerStrategyInference] = None

    # State
    fitted: bool = False
    batch_id_counter: int = 0
    detection_history: list[DetectionResult] = field(default_factory=list)

    def setup(self) -> "AGHMMDetector":
        """Initialize all sub-components with default parameters."""
        self.hmm = GaussianHMM(n_features=self.n_features,
                               feature_names=None)
        self.lifecycle = DetectionLifecycle(
            confirm_batches=self.confirm_batches,
            cooldown_batches=self.cooldown_batches,
        )
        self.feature_selector = MovingTargetFeatureSelector(
            n_features=self.n_features,
            subset_size=self.subset_size,
        )
        self.strategy_inference = AttackerStrategyInference()

        # One Hedge adapter per attack type with type-specific candidate grids
        candidate_grids = {
            "ATTACK_VOLUMETRIC": [0.05, 0.09, 0.12, 0.15],
            "ATTACK_PROTOCOL": [0.06, 0.10, 0.13, 0.16],
            "ATTACK_APPLICATION": [0.08, 0.12, 0.16, 0.20],
            "ATTACK_REFLECTION": [0.07, 0.11, 0.14, 0.18],
        }
        for at in ALL_ATTACK_TYPES:
            self.threshold_adapters[at] = HedgeThresholdAdapter(
                attack_type=at,
                candidates=candidate_grids.get(at, [0.05, 0.10, 0.15]),
                eta=self.hedge_eta,
            )
        return self

    def fit_warmup(self, X: np.ndarray, y: np.ndarray,
                   feature_names: Optional[list[str]] = None) -> "AGHMMDetector":
        """
        Fit the HMM on the warm-up batch.

        Parameters
        ----------
        X : np.ndarray
            Warm-up observations, shape (n_samples, n_features).
        y : np.ndarray
            State labels per sample, values in {0..5}.
        feature_names : list[str] | None
        """
        if self.hmm is None:
            self.setup()
        assert self.hmm is not None
        assert self.feature_selector is not None
        # Fit on every feature; each batch then uses its own subset of them.
        self.hmm.fit(X, y, feature_names=feature_names)
        self.fitted = True
        return self

    def detect_batch(self, X_batch: np.ndarray,
                     batch_id: Optional[int] = None) -> DetectionResult:
        """
        Run one batch through the full AGHMM pipeline.

        Parameters
        ----------
        X_batch : np.ndarray
            Batch observations, shape (n_samples, n_features).
        batch_id : int | None
            Batch counter. Auto-incremented if None.

        Returns
        -------
        DetectionResult
        """
        if not self.fitted:
            raise RuntimeError("Detector not fitted. Call fit_warmup() first.")
        assert self.hmm is not None
        assert self.lifecycle is not None
        assert self.feature_selector is not None
        assert self.strategy_inference is not None

        if batch_id is None:
            batch_id = self.batch_id_counter
            self.batch_id_counter += 1

        # 1. Moving target: select random feature subset
        feature_subset = self.feature_selector.select(batch_id)
        X_sub = X_batch[:, feature_subset]

        # 2. HMM forward pass on subset
        alpha, _ = self.hmm.forward(X_sub, feature_subset)
        idx_to_name = {2: "ATTACK_VOLUMETRIC", 3: "ATTACK_PROTOCOL",
                       4: "ATTACK_APPLICATION", 5: "ATTACK_REFLECTION"}
        p_by_type_named: dict[str, float] = {}
        for idx, name in idx_to_name.items():
            p_by_type_named[name] = float(alpha[:, idx].mean())
        p_attack = float(alpha[:, ATTACK_STATE_IDXS].sum(axis=1).mean())

        # 3. Viterbi state prediction
        path = self.hmm.viterbi(X_sub, feature_subset)
        self.last_path = path
        pred_label = int(np.isin(path, ATTACK_STATE_IDXS).any())
        pred_type_idx = int(path[-1]) if len(path) > 0 else -1
        pred_type: Optional[str] = None
        if pred_type_idx in ATTACK_IDX_TO_TYPE:
            pred_type = ATTACK_IDX_TO_TYPE[pred_type_idx]

        # 4. Attacker strategy inference
        self.strategy_inference.update(batch_id, path)
        dominant = self.strategy_inference.dominant_attack_type()

        # 5. Per-type thresholds from Hedge adapters
        thresholds: dict[str, float] = {}
        chosen_indices: dict[str, int] = {}
        for at in ALL_ATTACK_TYPES:
            adapter = self.threshold_adapters[at]
            idx = int(np.random.choice(len(adapter.candidates),
                                       p=adapter.weights / adapter.weights.sum()))
            chosen_indices[at] = idx
            thresholds[at] = float(adapter.candidates[idx])

        # 6. Lifecycle update
        lifecycle_info = self.lifecycle.update(p_by_type_named, thresholds)

        # 7. Online transition matrix adaptation (track attacker behavior)
        if len(path) > 1:
            trans_counts = np.zeros((N_STATES, N_STATES))
            for t in range(len(path) - 1):
                trans_counts[path[t], path[t + 1]] += 1
            self.hmm.adapt_transition_matrix(trans_counts,
                                             learning_rate=0.02)

        # 8. Hedge loss update: penalize thresholds that led to bad outcomes
        # Loss = false_adaptation_cost if adapted unnecessarily,
        #        missed_detection_cost if attack present but not adapted
        was_attack = pred_label == 1
        adapted = lifecycle_info["adapted"]
        adapted_type = lifecycle_info["adapted_type"]

        for at in ALL_ATTACK_TYPES:
            adapter = self.threshold_adapters[at]
            idx = chosen_indices[at]
            if adapted and adapted_type == at and was_attack:
                loss = 0.1  # correct adaptation — low loss
            elif adapted and adapted_type == at and not was_attack:
                loss = 1.0  # false adaptation — high loss
            elif not adapted and was_attack and at == dominant:
                loss = 0.8  # missed attack on dominant type — high loss
            else:
                loss = 0.2  # neutral — low loss
            adapter.update(idx, loss)

        result = DetectionResult(
            batch_id=batch_id,
            predicted_label=pred_label,
            predicted_type=pred_type,
            state=lifecycle_info["new_state"],
            p_attack=p_attack,
            p_by_type=p_by_type_named,
            adapted=adapted,
            adapted_type=adapted_type,
            feature_subset=feature_subset,
            transition_matrix=self.hmm.A.copy(),
        )
        self.detection_history.append(result)
        return result

    def learn_batch(self, X: np.ndarray, y: np.ndarray,
                    rate: float = 0.5) -> None:
        """Learn from a labelled batch. Call it after ``detect_batch``.

        ``y`` is binary (0 benign, 1 DDoS). Each DDoS flow updates whichever
        trained attack state explains it best.
        """
        if not self.fitted:
            raise RuntimeError("Detector not fitted. Call fit_warmup() first.")
        assert self.hmm is not None
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        states = np.full(len(y), BENIGN_IDX)
        attack = y == 1
        known = [k for k in ATTACK_STATE_IDXS if self.hmm.trained[k]]
        if attack.any():
            if not known:
                known = [ATTACK_VOLUMETRIC_IDX]
                states[attack] = known[0]
            else:
                log_b = self.hmm._emission_log_probs(X[attack])
                states[attack] = np.array(known)[log_b[:, known].argmax(axis=1)]
        self.hmm.partial_fit(X, states, rate)

    def adapt(self, X: np.ndarray, y: np.ndarray,
              rate: float = 1.0) -> None:
        """Full model reset + relearn after confirmed drift.

        Resets the HMM transition matrix to uniform and re-fits emission
        parameters on the current batch with a high learning rate, so the
        model's predictions change measurably after adaptation.
        """
        if not self.fitted:
            raise RuntimeError("Detector not fitted. Call fit_warmup() first.")
        assert self.hmm is not None
        # Reset transition matrix to uniform (erase old attack patterns)
        self.hmm.A = np.full((N_STATES, N_STATES), 1.0 / N_STATES)
        # Re-fit on the adaptation batch with high learning rate
        self.learn_batch(X, y, rate=rate)

    def get_report(self) -> dict:
        """Return an audit report suitable for documentation/march report."""
        return {
            "fitted": self.fitted,
            "batches_processed": len(self.detection_history),
            "adaptation_count": self.lifecycle.adaptation_count
            if self.lifecycle else 0,
            "adaptations_by_type": dict(self.lifecycle.adaptations_by_type)
            if self.lifecycle else {},
            "attacker_strategy": self.strategy_inference.summary()
            if self.strategy_inference else {},
            "threshold_adapters": {
                at: adapter.summary()
                for at, adapter in self.threshold_adapters.items()
            },
            "feature_selector": self.feature_selector.summary()
            if self.feature_selector else {},
            "detection_history": [
                {
                    "batch_id": r.batch_id,
                    "predicted_type": r.predicted_type,
                    "state": r.state,
                    "adapted": r.adapted,
                    "adapted_type": r.adapted_type,
                    "p_attack": r.p_attack,
                }
                for r in self.detection_history
            ],
        }


# Inverse mapping: state index -> attack type string (for internal use)
ATTACK_IDX_TO_TYPE_inv: dict[str, int] = {v: k for k, v in ATTACK_IDX_TO_TYPE.items()}

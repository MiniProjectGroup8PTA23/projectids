"""
Adversarial game-theoretic components for the AGHMM IDS.

Implements:
1. Hedge regret-minimization for online per-type threshold adaptation
2. Moving-target feature subspace randomization
3. Attacker mixed-strategy inference from observed state transitions

Math (for your report):
- Hedge: w_i(t+1) = w_i(t) * exp(-eta * loss_i(t)), sample threshold ∝ weights
- Regret bound: O(sqrt(T * log(N))) where T = batches, N = threshold candidates
- Moving target: feature subset S_t ~ Uniform({S ⊆ {1..20} : |S| = k})
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal, Optional

import numpy as np

from .game_theoretic import AttackType, ALL_ATTACK_TYPES


@dataclass
class HedgeThresholdAdapter:
    """
    Online regret-minimizing adapter for per-type adaptation thresholds.

    Instead of a fixed p*, the defender maintains weights over a discrete set
    of candidate thresholds per attack type. After each batch, the observed
    loss (false adaptation cost vs missed detection cost) updates the weights
    multiplicatively. The next threshold is sampled from the weight
    distribution, making the defender's behavior unpredictable to an adaptive
    attacker.

    Parameters
    ----------
    attack_type : str
        The DDoS type this adapter serves.
    candidates : list[float]
        Discrete candidate p* values.
    eta : float
        Learning rate. Higher = faster adaptation, higher variance.
    """

    attack_type: AttackType
    candidates: list[float]
    eta: float = 0.1

    def __post_init__(self) -> None:
        self.weights = np.ones(len(self.candidates))
        self.cumulative_loss = np.zeros(len(self.candidates))
        self.t = 0
        self.history: list[dict] = []

    def sample_threshold(self) -> float:
        """Sample a candidate threshold proportional to current weights."""
        probs = self.weights / self.weights.sum()
        idx = int(np.random.choice(len(self.candidates), p=probs))
        self.history.append({
            "t": self.t,
            "attack_type": self.attack_type,
            "threshold": self.candidates[idx],
            "index": idx,
            "weights": dict(self.weights),
        })
        return float(self.candidates[idx])

    def update(self, chosen_index: int, loss: float) -> None:
        """
        Update weights after observing loss for the chosen threshold.

        Parameters
        ----------
        chosen_index : int
            Index of the threshold that was used.
        loss : float
            Observed loss in [0, 1]. Higher = worse outcome for that threshold.
        """
        self.t += 1
        # Clip loss to [0, 1] for Hedge stability
        loss = float(np.clip(loss, 0.0, 1.0))
        self.cumulative_loss[chosen_index] += loss

        # Multiplicative weights update
        self.weights[chosen_index] *= math.exp(-self.eta * loss)
        # Renormalize to prevent underflow
        total = self.weights.sum()
        if total > 0:
            self.weights /= total
        else:
            self.weights = np.ones(len(self.candidates))

    def regret(self, best_fixed_loss: float) -> float:
        """
        Regret relative to the best fixed threshold in hindsight.

        Regret = cumulative_loss(algorithm) - best_fixed_loss
        """
        return float(self.cumulative_loss.sum() - best_fixed_loss)

    def summary(self) -> dict:
        return {
            "attack_type": self.attack_type,
            "t": self.t,
            "weights": self.weights.tolist(),
            "candidates": list(self.candidates),
            "cumulative_loss": self.cumulative_loss.tolist(),
        }


@dataclass
class MovingTargetFeatureSelector:
    """
    Randomly rotates feature subsets per batch to break attacker adaptation.

    The attacker cannot overfit to a fixed 20-feature subspace because the
    IDS presents a different random subset each batch. The seed is derived
    from the batch ID so the receiver (ml/drift parts) can reproduce the
    same subset if needed.

    Parameters
    ----------
    n_features : int
        Total available features (20 after ExtraTrees reduction).
    subset_size : int
        Number of features presented to the HMM each batch.
    seed : int
        Base seed for reproducibility.
    """

    n_features: int
    subset_size: int = 15
    seed: int = 42

    def __post_init__(self) -> None:
        if self.subset_size > self.n_features:
            raise ValueError("subset_size cannot exceed n_features")

    def select(self, batch_id: int) -> np.ndarray:
        """
        Return indices of features to use for this batch.

        Parameters
        ----------
        batch_id : int
            Monotonically increasing batch counter.

        Returns
        -------
        indices : np.ndarray
            Sorted feature indices, shape (subset_size,).
        """
        rng = np.random.RandomState(self.seed + batch_id)
        return np.sort(rng.choice(self.n_features, size=self.subset_size, replace=False))

    def summary(self) -> dict:
        return {
            "n_features": self.n_features,
            "subset_size": self.subset_size,
            "seed": self.seed,
            "rule": "S_t ~ Uniform({S subseteq {1..n} : |S| = k})",
        }


@dataclass
class AttackerStrategyInference:
    """
    Infers the attacker's mixed strategy from observed HMM state sequences.

    Tracks the empirical frequency of each attack type over a sliding window
    of batches. The defender can best-respond by allocating more adaptation
    budget to the type the attacker is currently favoring.

    Parameters
    ----------
    window_size : int
        Number of batches to keep in the inference window.
    """

    window_size: int = 20

    def __post_init__(self) -> None:
        self.history: list[dict] = []  # list of {batch_id, state_counts}
        self.strategy: dict[str, float] = {at: 1.0 / len(ALL_ATTACK_TYPES) for at in ALL_ATTACK_TYPES}

    def update(self, batch_id: int, state_path: np.ndarray) -> None:
        """
        Record observed state sequence for one batch.

        Parameters
        ----------
        batch_id : int
        state_path : np.ndarray
            Viterbi state indices for samples in this batch.
        """
        counts: dict[str, int] = {at: 0 for at in ALL_ATTACK_TYPES}
        total_attack = 0
        for idx in state_path:
            if idx in {2, 3, 4, 5}:
                total_attack += 1
                name_map = {2: "ATTACK_VOLUMETRIC", 3: "ATTACK_PROTOCOL",
                            4: "ATTACK_APPLICATION", 5: "ATTACK_REFLECTION"}
                counts[name_map[int(idx)]] += 1

        if total_attack > 0:
            for at in ALL_ATTACK_TYPES:
                self.strategy[at] = counts[at] / total_attack
        else:
            # No attack observed — decay toward uniform
            for at in ALL_ATTACK_TYPES:
                self.strategy[at] *= 0.9
            s = sum(self.strategy.values())
            self.strategy = {at: v / s for at, v in self.strategy.items()}

        self.history.append({
            "batch_id": batch_id,
            "counts": dict(counts),
            "total_attack": total_attack,
            "strategy": dict(self.strategy),
        })

        # Trim window
        if len(self.history) > self.window_size:
            self.history.pop(0)

    def dominant_attack_type(self) -> Optional[str]:
        """Return the attack type the attacker is currently favoring."""
        if not self.strategy:
            return None
        return max(self.strategy.items(), key=lambda kv: kv[1])[0]

    def summary(self) -> dict:
        return {
            "strategy": dict(self.strategy),
            "dominant": self.dominant_attack_type(),
            "window_size": self.window_size,
            "batches_observed": len(self.history),
        }

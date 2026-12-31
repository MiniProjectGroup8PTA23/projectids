"""
Module 1 — Explainable Concept Drift and Confirmation (numpy-only)
Group 4 | DDoS-Specific Online IDS with Explainable Concept Drift
Member: Abhinandh Biju Mathew (PTA23CC002), Drift Head

UME_CDD-inspired feature-importance displacement monitor (no river/sklearn).
Tracks how feature importance evolves over a sliding window; distributional
change first appears as shifts in feature importance.
"""

from __future__ import annotations

from collections import deque
from typing import Callable, Optional

import numpy as np


class FeatureImportanceMonitor:
    """
    Tracks feature importance evolution using permutation-based scoring.

    UME_CDD hypothesis: distributional change first appears as shifts in
    feature importance. We compute importance via permutation on a sliding
    window and return a normalised importance profile.
    """

    def __init__(self, n_features: int, window_size: int = 1000,
                 n_permutations: int = 3, random_state: int = 42):
        self.n_features = n_features
        self.window_size = window_size
        self.n_permutations = n_permutations
        self.rng = np.random.RandomState(random_state)

        self.X_window: deque = deque(maxlen=window_size)
        self.y_window: deque = deque(maxlen=window_size)
        self.baseline_score: Optional[float] = None
        self.importance_history: list[np.ndarray] = []

    def update(self, X: np.ndarray, y: np.ndarray,
               model_score_fn: Callable[[np.ndarray, np.ndarray], float]
               ) -> Optional[np.ndarray]:
        """
        Update window and compute feature importance profile.

        Parameters
        ----------
        X : np.ndarray, shape (n_samples, n_features)
        y : np.ndarray, shape (n_samples,)
        model_score_fn : callable(X, y) -> float
            E.g., accuracy of the current model on the window.

        Returns
        -------
        profile : np.ndarray | None
            Normalised feature importance profile (sums to 1), or None
            if the window is not yet full.
        """
        for i in range(len(X)):
            self.X_window.append(X[i])
            self.y_window.append(y[i])

        if len(self.X_window) < self.window_size:
            return None

        X_w = np.array(self.X_window)
        y_w = np.array(self.y_window)

        if self.baseline_score is None:
            self.baseline_score = model_score_fn(X_w, y_w)

        importances = np.zeros(self.n_features)
        for j in range(self.n_features):
            scores = []
            for _ in range(self.n_permutations):
                X_perm = X_w.copy()
                X_perm[:, j] = self.rng.permutation(X_perm[:, j])
                scores.append(self.baseline_score - model_score_fn(X_perm, y_w))
            importances[j] = np.mean(scores)

        imp_sum = importances.sum()
        if imp_sum > 0:
            profile = importances / imp_sum
        else:
            profile = np.ones(self.n_features) / self.n_features

        self.importance_history.append(profile)
        return profile


class DriftConfirmation:
    """
    Persistence gate: confirm drift only after P consecutive alarms,
    followed by a cooldown period to avoid retraining on short-lived spikes.
    """

    def __init__(self, persistence_threshold: int = 3,
                 cooldown_batches: int = 5):
        self.persistence_threshold = persistence_threshold
        self.cooldown_batches = cooldown_batches
        self.cooldown_counter = 0
        self.consecutive_detections = 0
        self.confirmed = False

    def update(self, drift_detected: bool) -> bool:
        """
        Feed one drift alarm. Returns True only when drift is confirmed.

        Logic:
        - If in cooldown, decrement and return False.
        - If alarm: increment consecutive counter.
        - If no alarm: reset counter.
        - When counter >= persistence_threshold: confirm, start cooldown.
        """
        if self.cooldown_counter > 0:
            self.cooldown_counter -= 1
            self.confirmed = False
            return False

        if drift_detected:
            self.consecutive_detections += 1
        else:
            self.consecutive_detections = 0

        if self.consecutive_detections >= self.persistence_threshold:
            self.confirmed = True
            self.cooldown_counter = self.cooldown_batches
            self.consecutive_detections = 0
            return True
        self.confirmed = False
        return False

    def reset(self):
        self.cooldown_counter = 0
        self.consecutive_detections = 0
        self.confirmed = False


__all__ = ["FeatureImportanceMonitor", "DriftConfirmation"]

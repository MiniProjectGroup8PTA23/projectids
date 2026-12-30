"""
Module 1 — Explainable Concept Drift and Confirmation
Group 4 | DDoS-Specific Online IDS with Explainable Concept Drift
Member: Abhinandh Biju Mathew (PTA23CC002), Drift Head

KSWIN and ADWIN drift detectors (River) on feature-importance profiles.
"""

from __future__ import annotations

import numpy as np
from river import drift

# Re-exported: the streaming and experiment scripts import these from here.
from ids.drift.feature_importance_monitor import (
    DriftConfirmation,
    FeatureImportanceMonitor,
)


class _ProfileDetector:
    """Runs one River detector per feature of the importance profile."""

    def __init__(self, detectors: list):
        self.detectors = detectors
        self.n_features = len(detectors)
        self.profile_history: list[np.ndarray] = []
        self.drift_count = 0

    def update(self, profile: np.ndarray) -> dict:
        """
        Update detectors with a new importance profile.

        Returns:
            dict with keys: drift_detected, drift_features, profile_distance
        """
        if profile is None:
            return {"drift_detected": False, "drift_features": [],
                    "profile_distance": 0.0}

        self.profile_history.append(profile.copy())

        dist = 0.0
        if len(self.profile_history) >= 2:
            dist = float(np.linalg.norm(profile - self.profile_history[-2]))

        drift_features = []
        for j, det in enumerate(self.detectors):
            det.update(float(profile[j]))
            if det.drift_detected:
                drift_features.append(j)

        drift_detected = len(drift_features) > 0
        if drift_detected:
            self.drift_count += 1

        return {
            "drift_detected": drift_detected,
            "drift_features": drift_features,
            "profile_distance": dist,
        }


class KSWINDriftDetector(_ProfileDetector):
    """Kolmogorov-Smirnov windowing. ``alpha`` is the significance level."""

    def __init__(self, alpha: float = 0.05, window_size: int = 1000,
                 stat_size: int = 30, n_features: int = 20,
                 random_state: int = 42):
        self.alpha = alpha
        self.window_size = window_size
        self.stat_size = stat_size
        # Seeded so that repeated runs raise the same alarms.
        super().__init__([
            drift.KSWIN(alpha=alpha, window_size=window_size,
                        stat_size=stat_size, seed=random_state + j)
            for j in range(n_features)
        ])


class ADWINDriftDetector(_ProfileDetector):
    """Adaptive windowing (Bifet and Gavalda, 2007)."""

    def __init__(self, delta: float = 0.002, n_features: int = 20):
        self.delta = delta
        super().__init__([drift.ADWIN(delta=delta) for _ in range(n_features)])


class DriftEvaluator:
    """
    Evaluates drift detector quality against known ground-truth drift points.

    When true drift batch indices are known (e.g. synthetic dataset),
    computes detection delay, false positive rate, precision/recall.
    """

    def __init__(self, true_drift_batches: list | None = None,
                 tolerance: int = 5):
        self.true_drift_batches = list(true_drift_batches or [])
        self.tolerance = tolerance
        self._matched: set = set()
        self.alarm_batches: list = []
        self.true_positives: list = []
        self.false_positives: list = []
        self.detection_delays: list = []

    def update(self, batch: int, alarm: bool) -> dict:
        if not alarm:
            return {"tp": False, "fp": False, "delay": None}

        self.alarm_batches.append(batch)

        best_delay = None
        best_true = None
        for true_b in self.true_drift_batches:
            if true_b in self._matched:
                continue
            delay = batch - true_b
            if 0 <= delay <= self.tolerance:
                if best_delay is None or delay < best_delay:
                    best_delay = delay
                    best_true = true_b

        if best_true is not None:
            self._matched.add(best_true)
            self.true_positives.append(batch)
            self.detection_delays.append(best_delay)
            return {"tp": True, "fp": False, "delay": best_delay}

        self.false_positives.append(batch)
        return {"tp": False, "fp": True, "delay": None}

    def summary(self) -> dict:
        n_alarms = len(self.alarm_batches)
        n_true = len(self.true_drift_batches)
        n_tp = len(self.true_positives)
        n_fp = len(self.false_positives)

        precision = n_tp / n_alarms if n_alarms else 0.0
        recall = n_tp / n_true if n_true else 0.0
        fpr = n_fp / n_alarms if n_alarms else 0.0
        mean_delay = (float(np.mean(self.detection_delays))
                      if self.detection_delays else None)

        return {
            "n_alarms": n_alarms,
            "n_true_drift": n_true,
            "true_positives": n_tp,
            "false_positives": n_fp,
            "drift_precision": round(precision, 4),
            "drift_recall": round(recall, 4),
            "false_positive_rate": round(fpr, 4),
            "mean_detection_delay_batches": mean_delay,
        }


__all__ = ["KSWINDriftDetector", "ADWINDriftDetector", "DriftEvaluator",
           "DriftConfirmation", "FeatureImportanceMonitor"]

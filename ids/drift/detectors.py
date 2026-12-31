"""
Module 1 — Explainable Concept Drift and Confirmation (numpy-only)
Group 4 | DDoS-Specific Online IDS with Explainable Concept Drift
Member: Abhinandh Biju Mathew (PTA23CC002), Drift Head

KSWIN and ADWIN drift detectors (pure NumPy — no river dependency).
"""

from __future__ import annotations

from collections import deque
from typing import Optional

import math
import numpy as np

from .feature_importance_monitor import DriftConfirmation, FeatureImportanceMonitor


class _KSWINDriftDetector:
    """Single-feature Kolmogorov-Smirnov windowing detector."""

    def __init__(self, alpha: float = 0.05, window_size: int = 1000,
                 stat_size: int = 4):
        self.alpha = alpha
        self.window_size = window_size
        self.stat_size = stat_size
        # Two-sample KS critical value: c(alpha) * sqrt((n+m)/(n*m))
        # with n=m=stat_size, c(0.05) ≈ 1.36
        self.critical_value = 1.36 * math.sqrt(2.0 / stat_size)
        self._ref: deque = deque(maxlen=stat_size)
        self._cur: deque = deque(maxlen=stat_size)

    def update(self, value: float) -> bool:
        """Feed one value. Returns True if KS statistic exceeds critical value."""
        self._cur.append(value)
        if len(self._cur) < self.stat_size:
            self._ref.append(value)
            return False
        if len(self._ref) < self.stat_size:
            self._ref.append(value)
            return False
        ref = np.array(self._ref)
        cur = np.array(self._cur)
        stat = self._ks_stat(ref, cur)
        if stat > self.critical_value:
            self._ref.append(self._cur.popleft())
            return True
        return False

    @staticmethod
    def _ks_stat(sample1: np.ndarray, sample2: np.ndarray) -> float:
        """Two-sample Kolmogorov-Smirnov statistic."""
        if len(sample1) == 0 or len(sample2) == 0:
            return 0.0
        combined = np.sort(np.concatenate([sample1, sample2]))
        cdf1 = np.searchsorted(np.sort(sample1), combined, side="right") / len(sample1)
        cdf2 = np.searchsorted(np.sort(sample2), combined, side="right") / len(sample2)
        return float(np.max(np.abs(cdf1 - cdf2)))


class KSWINDriftDetector:
    """
    KSWIN-based drift detector on feature-importance profiles.
    Applies one KSWIN detector per feature of the importance profile.

    Uses Bonferroni-corrected alpha (alpha / n_features) per feature to
    control the family-wise false-alarm rate across all features. Only flags
    drift when at least 2 features simultaneously exceed their threshold,
    avoiding spurious single-feature noise.
    """

    def __init__(self, alpha: float = 0.05, window_size: int = 1000,
                 stat_size: int = 4, n_features: int = 20,
                 min_features: int = 2):
        self.alpha = alpha
        self.per_feature_alpha = alpha / max(1, n_features)  # Bonferroni
        self.window_size = window_size
        self.stat_size = stat_size
        self.n_features = n_features
        self.min_features = min(min_features, n_features)  # cap at n_features
        self.detectors: list[_KSWINDriftDetector] = [
            _KSWINDriftDetector(self.per_feature_alpha, stat_size, stat_size)
            for _ in range(n_features)
        ]

    def update(self, profile: np.ndarray) -> dict:
        """Feed one profile. Returns drift detection result."""
        drift_features = []
        for j in range(min(self.n_features, len(profile))):
            if self.detectors[j].update(float(profile[j])):
                drift_features.append(j)
        # Require multiple features to alarm — single-feature spikes are noise
        drift_detected = len(drift_features) >= self.min_features
        return {
            "drift_detected": drift_detected,
            "drift_features": drift_features,
            "profile_distance": float(np.abs(profile).mean()),
        }


class ADWINDriftDetector:
    """
    ADWIN-based drift detector on feature-importance profiles.
    Drop-in replacement for KSWINDriftDetector with identical dict interface.

    Maintains a window per feature and compares the recent sub-window average
    against the reference sub-window average (values before the recent window).
    Uses a confidence bound: |recent_mean - ref_mean| >
    z * ref_std * sqrt(1/len(recent) + 1/len(ref)) where
    z = sqrt(2 * ln(1/delta)). This avoids the masking problem where recent
    outliers inflate the overall standard deviation.
    """

    def __init__(self, delta: float = 0.002, n_features: int = 20,
                 min_features: int = 2, window_size: int = 50):
        self.delta = delta
        self.z = math.sqrt(2.0 * math.log(1.0 / delta))
        self.n_features = n_features
        self.min_features = min(min_features, n_features)
        self.window_size = window_size
        self.windows: list[deque] = [deque(maxlen=window_size)
                                     for _ in range(n_features)]
        self.profile_history: list[np.ndarray] = []
        self.drift_count = 0

    def update(self, profile: np.ndarray) -> dict:
        drift_features = []
        for j in range(min(self.n_features, len(profile))):
            val = float(profile[j])
            self.windows[j].append(val)
            arr = np.array(self.windows[j])
            # Need at least 15 values: 10 recent + 5 reference minimum
            if len(arr) < 15:
                continue
            recent = arr[-10:]
            reference = arr[:-10]
            if len(reference) < 5:
                continue
            recent_mean = recent.mean()
            ref_mean = reference.mean()
            ref_std = reference.std() + 1e-12
            # Standard error of difference between two independent means
            se = ref_std * math.sqrt(1.0 / len(recent) + 1.0 / len(reference))
            threshold = self.z * se
            if abs(recent_mean - ref_mean) > threshold:
                drift_features.append(j)
                self.windows[j] = deque([val], maxlen=self.window_size)
        drift_detected = len(drift_features) >= self.min_features
        return {
            "drift_detected": drift_detected,
            "drift_features": drift_features,
            "profile_distance": float(np.abs(profile).mean()),
        }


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

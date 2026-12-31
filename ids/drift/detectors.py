"""
Module 1 — Explainable Concept Drift and Confirmation (numpy-only)
Group 4 | DDoS-Specific Online IDS with Explainable Concept Drift
Member: Abhinandh Biju Mathew (PTA23CC002), Drift Head

KSWIN-based drift detector on feature-importance profiles.
Pure NumPy implementation — no river dependency.
"""

from __future__ import annotations

from collections import deque
from typing import Optional

import numpy as np


class KSWINDriftDetector:
    """
    KSWIN-based drift detector on feature-importance profiles.

    Replaces river.drift.KSWIN with a pure NumPy sliding-window Kolmogorov-
    Smirnov test. Tracks per-feature importance distributions and flags when
    the distribution shifts significantly from a reference window.
    """

    def __init__(self, alpha: float = 0.05, window_size: int = 1000,
                 stat_size: int = 30, n_features: int = 20):
        self.alpha = alpha
        self.window_size = window_size
        self.stat_size = stat_size
        self.n_features = n_features

        # Per-feature reference and current windows
        self.reference_windows: list[deque] = [
            deque(maxlen=stat_size) for _ in range(n_features)
        ]
        self.current_windows: list[deque] = [
            deque(maxlen=stat_size) for _ in range(n_features)
        ]
        self.profile_history: list[np.ndarray] = []
        self.drift_count = 0
        self.detection_delays: list[int] = []

    @staticmethod
    def _ks_statistic(sample1: np.ndarray, sample2: np.ndarray) -> float:
        """Two-sample Kolmogorov-Smirnov statistic."""
        if len(sample1) == 0 or len(sample2) == 0:
            return 0.0
        combined = np.sort(np.concatenate([sample1, sample2]))
        cdf1 = np.searchsorted(np.sort(sample1), combined, side="right") / len(sample1)
        cdf2 = np.searchsorted(np.sort(sample2), combined, side="right") / len(sample2)
        return float(np.max(np.abs(cdf1 - cdf2)))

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
        for j in range(self.n_features):
            val = float(profile[j])
            self.current_windows[j].append(val)

            if len(self.current_windows[j]) < self.stat_size:
                continue

            if len(self.reference_windows[j]) < self.stat_size:
                self.reference_windows[j].append(val)
                continue

            # Two-sample KS test between reference and current window
            ref = np.array(self.reference_windows[j])
            cur = np.array(self.current_windows[j])
            ks_stat = self._ks_statistic(ref, cur)

            if ks_stat > self.alpha:
                drift_features.append(j)

            # Slide: move oldest from current to reference
            self.reference_windows[j].append(self.current_windows[j][0])

        drift_detected = len(drift_features) > 0
        if drift_detected:
            self.drift_count += 1

        return {
            "drift_detected": drift_detected,
            "drift_features": drift_features,
            "profile_distance": dist,
        }


class ADWINDriftDetector:
    """
    ADWIN-based drift detector on feature-importance profiles.

    Drop-in replacement for KSWINDriftDetector with identical dict interface.
    Tracks per-feature variance-based windows and flags abrupt shifts.
    """

    def __init__(self, delta: float = 0.002, n_features: int = 20):
        self.delta = delta
        self.n_features = n_features
        self.windows: list[deque] = [deque() for _ in range(n_features)]
        self.profile_history: list[np.ndarray] = []
        self.drift_count = 0

    def update(self, profile: np.ndarray) -> dict:
        if profile is None:
            return {"drift_detected": False, "drift_features": [],
                    "profile_distance": 0.0}

        self.profile_history.append(profile.copy())

        dist = 0.0
        if len(self.profile_history) >= 2:
            dist = float(np.linalg.norm(profile - self.profile_history[-2]))

        drift_features = []
        for j in range(self.n_features):
            val = float(profile[j])
            self.windows[j].append(val)

            # Simple variance-based shift detection: if recent window mean
            # deviates from overall mean by more than delta * std, flag drift
            if len(self.windows[j]) < 10:
                continue
            arr = np.array(self.windows[j])
            recent = arr[-10:]
            overall_mean = arr.mean()
            recent_mean = recent.mean()
            overall_std = arr.std() + 1e-12

            if abs(recent_mean - overall_mean) > self.delta * overall_std:
                drift_features.append(j)
                # Reset window on drift
                self.windows[j] = deque([val])

        drift_detected = len(drift_features) > 0
        if drift_detected:
            self.drift_count += 1

        return {
            "drift_detected": drift_detected,
            "drift_features": drift_features,
            "profile_distance": dist,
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


__all__ = ["KSWINDriftDetector", "ADWINDriftDetector", "DriftEvaluator"]

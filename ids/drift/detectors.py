"""
Concept drift detection: KSWIN + UME_CDD-inspired feature-importance monitoring.
Adapted from Drago et al. 2026 for DDoS-specific online IDS.
"""
import numpy as np
from river import drift
from collections import deque


class FeatureImportanceMonitor:
    """Tracks feature importance evolution using permutation-based scoring.
    
    UME_CDD hypothesis: distributional change first appears as shifts in
    feature importance. We compute importance via permutation on a sliding
    window and feed the importance profile to KSWIN.
    """
    
    def __init__(self, n_features: int, window_size: int = 1000,
                 n_permutations: int = 3, random_state: int = 42):
        self.n_features = n_features
        self.window_size = window_size
        self.n_permutations = n_permutations
        self.rng = np.random.RandomState(random_state)
        
        self.X_window = deque(maxlen=window_size)
        self.y_window = deque(maxlen=window_size)
        self.baseline_score = None
        self.importance_history = []
        
    def update(self, X: np.ndarray, y: np.ndarray, model_score_fn):
        """Update window and compute feature importance.
        
        Args:
            X: Feature matrix (n_samples, n_features)
            y: Labels (n_samples,)
            model_score_fn: callable(X, y) -> float (e.g., accuracy)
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
        
        # Normalize to profile (sums to 1)
        imp_sum = importances.sum()
        if imp_sum > 0:
            profile = importances / imp_sum
        else:
            profile = np.ones(self.n_features) / self.n_features
        
        self.importance_history.append(profile)
        return profile


class KSWINDriftDetector:
    """KSWIN-based drift detector on the feature-importance profile.
    
    Uses river.drift.KSWIN on each feature's importance signal, or
    on the L2 distance between consecutive profiles.
    """
    
    def __init__(self, alpha: float = 0.005, window_size: int = 1000,
                 stat_size: int = 30, n_features: int = 20):
        self.alpha = alpha
        self.window_size = window_size
        self.stat_size = stat_size
        self.n_features = n_features
        
        # One KSWIN per feature importance signal
        self.detectors = [
            drift.KSWIN(alpha=alpha, window_size=window_size,
                       stat_size=stat_size)
            for _ in range(n_features)
        ]
        self.profile_history = []
        self.drift_count = 0
        self.detection_delays = []
        
    def update(self, profile: np.ndarray) -> dict:
        """Update detectors with a new importance profile.
        
        Returns:
            dict with keys: drift_detected, drift_features, profile_distance
        """
        if profile is None:
            return {'drift_detected': False, 'drift_features': [],
                    'profile_distance': 0.0}
        
        self.profile_history.append(profile.copy())
        
        # Compute L2 distance from previous profile
        dist = 0.0
        if len(self.profile_history) >= 2:
            prev = self.profile_history[-2]
            dist = np.linalg.norm(profile - prev)
        
        # Update per-feature KSWIN detectors
        drift_features = []
        for j, det in enumerate(self.detectors):
            det.update(float(profile[j]))
            if det.drift_detected:
                drift_features.append(j)
        
        drift_detected = len(drift_features) > 0
        if drift_detected:
            self.drift_count += 1
        
        return {
            'drift_detected': drift_detected,
            'drift_features': drift_features,
            'profile_distance': dist
        }


class DriftConfirmation:
    """Persistence-based confirmation before adaptation.
    
    Adaptation only triggers when drift is confirmed across consecutive
    batches, filtering transient fluctuations (FeDrift-inspired).
    """
    
    def __init__(self, persistence_threshold: int = 3,
                 cooldown_batches: int = 5):
        self.persistence_threshold = persistence_threshold
        self.cooldown_batches = cooldown_batches
        self.consecutive_detections = 0
        self.cooldown_counter = 0
        self.confirmed = False
        
    def update(self, drift_detected: bool) -> bool:
        """Update confirmation state.
        
        Returns:
            True if drift is confirmed (persistent), False otherwise
        """
        if self.cooldown_counter > 0:
            self.cooldown_counter -= 1
            self.consecutive_detections = 0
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


class ADWINDriftDetector:
    """ADWIN-based drift detector on the feature-importance profile.

    Drop-in replacement for KSWINDriftDetector with identical dict interface.
    ADWIN (Bifet & Gavalda 2007) uses a variable-length sliding window and is
    more sensitive to abrupt shifts than KSWIN.
    """

    def __init__(self, delta: float = 0.002, n_features: int = 20):
        self.delta = delta
        self.n_features = n_features
        self.detectors = [
            drift.ADWIN(delta=delta) for _ in range(n_features)
        ]
        self.profile_history = []
        self.drift_count = 0

    def update(self, profile: np.ndarray) -> dict:
        """Update detectors with a new importance profile.

        Returns:
            dict with keys: drift_detected, drift_features, profile_distance
        """
        if profile is None:
            return {'drift_detected': False, 'drift_features': [],
                    'profile_distance': 0.0}

        self.profile_history.append(profile.copy())

        dist = 0.0
        if len(self.profile_history) >= 2:
            dist = np.linalg.norm(profile - self.profile_history[-2])

        drift_features = []
        for j, det in enumerate(self.detectors):
            det.update(float(profile[j]))
            if det.drift_detected:
                drift_features.append(j)

        drift_detected = len(drift_features) > 0
        if drift_detected:
            self.drift_count += 1

        return {
            'drift_detected': drift_detected,
            'drift_features': drift_features,
            'profile_distance': dist,
        }


class DriftEvaluator:
    """Evaluates drift detector quality against known ground-truth drift points.

    When the true batch indices at which concept drift occurs are known
    (e.g. from the synthetic dataset or a labelled benchmark), this class
    computes detection delay, false positive rate, and drift precision/recall.

    If ``true_drift_batches`` is empty the evaluator still tracks all alarms
    but cannot compute TP/FP/delay.
    """

    def __init__(self, true_drift_batches: list = None, tolerance: int = 5):
        """
        Args:
            true_drift_batches: Batch indices where concept drift truly occurs.
            tolerance: An alarm within this many batches *after* a true drift
                point is counted as a true positive.
        """
        self.true_drift_batches = list(true_drift_batches or [])
        self.tolerance = tolerance
        self._matched: set = set()  # true drift points already claimed by a TP

        self.alarm_batches: list = []
        self.true_positives: list = []
        self.false_positives: list = []
        self.detection_delays: list = []

    def update(self, batch: int, alarm: bool) -> dict:
        """Record one batch observation.

        Returns:
            dict with keys: tp (bool), fp (bool), delay (int | None)
        """
        if not alarm:
            return {'tp': False, 'fp': False, 'delay': None}

        self.alarm_batches.append(batch)

        # Claim the nearest unclaimed true drift point within tolerance.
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
            return {'tp': True, 'fp': False, 'delay': best_delay}

        self.false_positives.append(batch)
        return {'tp': False, 'fp': True, 'delay': None}

    def summary(self) -> dict:
        """Return aggregated drift detector quality metrics."""
        n_alarms = len(self.alarm_batches)
        n_true   = len(self.true_drift_batches)
        n_tp     = len(self.true_positives)
        n_fp     = len(self.false_positives)

        precision  = n_tp / n_alarms if n_alarms else 0.0
        recall     = n_tp / n_true   if n_true   else 0.0
        fpr        = n_fp / n_alarms if n_alarms else 0.0
        mean_delay = float(np.mean(self.detection_delays)) \
            if self.detection_delays else None

        return {
            'n_alarms': n_alarms,
            'n_true_drift': n_true,
            'true_positives': n_tp,
            'false_positives': n_fp,
            'drift_precision': round(precision, 4),
            'drift_recall': round(recall, 4),
            'false_positive_rate': round(fpr, 4),
            'mean_detection_delay_batches': mean_delay,
        }

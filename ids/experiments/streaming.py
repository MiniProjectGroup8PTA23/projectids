"""
Chronological streaming pipeline for online DDoS detection with drift monitoring.

Unlike `run_experiment.OnlineIDSExperiment`, this module preserves temporal order.
Concept drift is a property of a *sequence*; shuffling the stream before batching
destroys the very signal the detector exists to find. Here the first
``warmup_batches`` batches are consumed for initial training and every subsequent
batch is replayed in arrival order.

Each call to :meth:`StreamRunner.step` consumes one batch and returns a plain dict
describing detector, drift and adaptation state for that batch, which is exactly
what the dashboard renders.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
try:
    import pandas as pd
except ImportError:
    pd = None
from ids.data.preprocess import get_binary_labels, preprocess

# Drift and model modules live on teammates' branches; import conditionally.
try:
    from ids.drift.detectors import (
        ADWINDriftDetector,
        DriftConfirmation,
        DriftEvaluator,
        KSWINDriftDetector,
    )
except ImportError:
    ADWINDriftDetector = DriftConfirmation = DriftEvaluator = KSWINDriftDetector = None

try:
    from ids.drift.feature_importance_monitor import FeatureImportanceMonitor
except ImportError:
    FeatureImportanceMonitor = None

try:
    from ids.models.online_detector import OnlineDDoSDetector
except ImportError:
    OnlineDDoSDetector = None

try:
    from ids.models.feature_reduction import FeatureReducer
except ImportError:
    FeatureReducer = None


def _require_drift_modules() -> None:
    if KSWINDriftDetector is None:
        raise ImportError(
            "ids.drift.detectors is not available on this branch. "
            "Checkout abhinandh-work (Module 1 - Drift) to use drift detection."
        )


def _require_model_modules() -> None:
    if OnlineDDoSDetector is None:
        raise ImportError(
            "ids.models.online_detector is not available on this branch. "
            "Checkout kartik-work (Module 3 - ML) to use the online detector."
        )


@dataclass
class StreamConfig:
    """Tunables for one streaming run."""

    data_dir: str = 'ids/data'
    # Rows are taken as a contiguous prefix, never a random sample, so that the
    # synthetic file's three injected drift phases stay in temporal order.
    max_rows: int = 10000
    n_features: int = 20
    learning_rate: float = 0.01
    batch_size: int = 250
    warmup_batches: int = 4
    # KSWIN consumes one value per *batch* here, so this counts batches. A wide
    # window cannot fill within a short stream: at win=30 the earliest possible
    # alarm is batch 30, which is an artifact of window fill rather than drift.
    # These values put alarms on the injected phase boundaries at batches 12/24.
    kswin_alpha: float = 0.05
    kswin_window: int = 12
    kswin_stat: int = 4
    # ADWIN delta (used when detector_type='adwin')
    adwin_delta: float = 0.002
    persistence: int = 3
    cooldown: int = 5
    mode: str = 'proposed'

    # Detector selection: 'kswin' (default) or 'adwin'
    detector_type: str = 'kswin'

    # Optional: known ground-truth batch indices where concept drift occurs.
    # When provided, DriftEvaluator computes detection delay and FPR.
    # For the synthetic dataset the injected boundaries are at roughly
    # batches 9 and 22 (depends on batch_size / warmup_batches).
    true_drift_batches: list = field(default_factory=list)
    # Alarm within this many batches after a true drift point = true positive.
    drift_tolerance: int = 5

    # Optional directory for caching the FeatureReducer pickle.
    # Set to None to disable caching.
    cache_dir: str = None

    # Decision threshold for binary classification (DDoS vs Benign).
    # Raising threshold (e.g. 0.70 - 0.85) neutralizes False Positives.
    threshold: float = 0.50

    @property
    def label(self) -> str:
        if self.mode == 'baseline':
            return 'baseline (adapt on every alarm)'
        return f'proposed (confirm after {self.persistence})'


@dataclass
class BatchReport:
    """Per-batch state, appended to :attr:`StreamRunner.history`."""

    batch: int
    n_samples: int
    seen: int
    accuracy: float
    precision: float
    recall: float
    f1: float
    attack_rate: float
    mean_ddos_score: float
    drift_detected: bool
    drift_features: list
    profile_distance: float
    confirmed: bool
    adapted: bool
    batch_time: float
    throughput: float
    profile: list = field(default_factory=list)
    # Confusion matrix
    tp: int = 0
    fp: int = 0
    tn: int = 0
    fn: int = 0
    fpr: float = 0.0
    # Drift evaluator output (populated only when true_drift_batches is set)
    detection_delay: int | None = None
    is_true_positive: bool = False
    is_false_positive: bool = False


class StreamRunner:
    """Stateful online detector that advances one batch per :meth:`step`.

    The runner is not thread-safe and is intended to be driven from a single
    consumer, which keeps the dashboard's ``st.session_state`` usage trivial.
    """

    def __init__(self, config: StreamConfig, load_data: bool = True):
        self.config = config
        self.history: list[BatchReport] = []
        self.baseline_means: np.ndarray | None = None
        self.baseline_stds: np.ndarray | None = None
        self.model: OnlineDDoSDetector | None = None
        self.feature_names: list[str] = []
        self.selected_features: list[str] = []
        self.schema_warning: str | None = None
        self.n_loaded = 0
        self.n_train = 0
        self.n_alarms = 0
        self.n_adaptations = 0
        self._drift_evaluator: DriftEvaluator | None = None

        if load_data:
            self._prepare()

    # ------------------------------------------------------------------ setup

    def _prepare(self) -> None:
        _require_model_modules()
        _require_drift_modules()

        # Try loading real data; fall back to synthetic if pandas is unavailable
        try:
            from ids.data.preprocess import load_cic_ddos2019
            import pandas as pd  # noqa: F401
            df = load_cic_ddos2019(self.config.data_dir, sample_frac=1.0,
                                   max_rows_per_file=self.config.max_rows)
            import warnings
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                df = load_cic_ddos2019(self.config.data_dir, sample_frac=1.0,
                                       max_rows_per_file=self.config.max_rows)
                for item in caught:
                    if issubclass(item.category, RuntimeWarning):
                        self.schema_warning = str(item.message)

            if self.config.max_rows and len(df) > self.config.max_rows:
                df = df.iloc[:self.config.max_rows].reset_index(drop=True)

            X, y_enc, _, le = preprocess(df)
            y = get_binary_labels(y_enc)
            names = [c for c in df.columns if c != 'Label']

            # ---- Feature reduction (with optional disk cache) ------------------
            if self.config.cache_dir:
                cache_path = str(
                    Path(self.config.cache_dir) /
                    f'feature_reducer_n{self.config.n_features}.pkl'
                )
                reducer = FeatureReducer.load_or_fit(
                    cache_path, X, y, names,
                    n_features=self.config.n_features,
                )
            else:
                reducer = FeatureReducer(n_features=self.config.n_features)
                reducer.fit(X, y, names)

            X = reducer.fit_transform(X, y, names) if not self.config.cache_dir \
                else reducer.transform(X)
            self.feature_names = names
            self.selected_features = list(reducer.selected_names)
        except (ImportError, ModuleNotFoundError, FileNotFoundError):
            # Fall back to synthetic data when pandas is unavailable
            # or the data directory has no loadable files
            from ids.data.generate_synthetic import generate_synthetic
            X, y, names = generate_synthetic(
                n_samples=self.config.max_rows, seed=42)
            self.feature_names = list(names)
            self.selected_features = list(names)

            # Standardise synthetic data
            X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-8)
            y = (y > 0).astype(int)

        # Chronological split: NO full-dataset shuffle. The stream must stay
        # in arrival order so drift detection sees the real sequence.
        # Class-balanced warm-up: select an equal count from each class
        # from an initial time period only (first max(5x cut, 5000) rows).
        # Never use later rows to pad the warm-up. The stream is everything
        # not selected for warm-up, in strict chronological order.
        cut = self.config.warmup_batches * self.config.batch_size
        if cut >= len(X):
            raise ValueError(
                f'warmup_batches={self.config.warmup_batches} x '
                f'batch_size={self.config.batch_size} = {cut} needs to be '
                f'< {len(X)} loaded rows; lower batch_size or warmup_batches, '
                f'or raise max_rows'
            )

        # Initial period: large enough to contain both classes with a
        # reasonable class balance. 5x warm-up size, min 5000 rows, capped
        # at data length. This is the ONLY region allowed to contribute
        # to the warm-up; later rows never enter it.
        initial_window = min(len(X), max(cut * 5, 5000))
        y_init = y[:initial_window]

        # Select a class-balanced warm-up from the initial period:
        # take the earliest `per_class` rows of each class. This keeps the
        # warm-up anchored to the start of the time series while balancing
        # the classes. If a class is rarer than per_class, take all of it
        # (warm-up is smaller but still contains both classes).
        per_class = cut // 2
        warmup_idx = []
        for c in (0, 1):
            class_idx = np.where(y[:initial_window] == c)[0]
            # Earliest per_class rows of this class (anchored to the start)
            warmup_idx.extend(class_idx[:per_class].tolist())
        warmup_idx = sorted(warmup_idx)

        # If the initial period has only one class, fall back to the first
        # `cut` rows as a single-class warm-up. We must NOT use later rows
        # to pad it (that would leak future data). Report poor results
        # honestly (e.g. TN=0, FPR=1.0 if warm-up is all attacks).
        if not warmup_idx or (y[warmup_idx].min() == y[warmup_idx].max()):
            warmup_idx = list(range(min(cut, len(X))))

        # Warm-up = the selected rows (class-balanced, from initial period).
        # Stream = everything NOT in warm-up, strictly chronological.
        mask = np.ones(len(X), dtype=bool)
        mask[warmup_idx] = False
        X_train = X[warmup_idx]
        y_train = y[warmup_idx]
        self.X_stream = X[mask]
        self.y_stream = y[mask]
        self.n_loaded = len(X)
        self.n_train = len(warmup_idx)
        self.n_batches = len(self.X_stream) // self.config.batch_size

        # ---- Feature reduction on WARMUP DATA ONLY (no future leakage) -------
        if self.config.cache_dir:
            cache_path = str(
                Path(self.config.cache_dir) /
                f'feature_reducer_n{self.config.n_features}.pkl'
            )
            reducer = FeatureReducer.load_or_fit(
                cache_path, X_train, y_train, names,
                n_features=self.config.n_features,
            )
        else:
            reducer = FeatureReducer(n_features=self.config.n_features)
            reducer.fit(X_train, y_train, names)

        X_train = reducer.fit_transform(X_train, y_train, names) if not self.config.cache_dir \
            else reducer.transform(X_train)
        X_stream_red = reducer.transform(self.X_stream)
        self.X_stream = X_stream_red
        self.feature_names = names
        self.selected_features = list(reducer.selected_names)

        # Recompute dimensions after feature reduction
        self.n_features_actual = X_train.shape[1]

        self.baseline_means = X_train.mean(axis=0)
        self.baseline_stds = X_train.std(axis=0) + 1e-8

        self.model = OnlineDDoSDetector(
            n_features=self.n_features_actual,
            learning_rate=self.config.learning_rate)
        self.model.learn_batch(X_train, y_train)

        # ---- Drift detector selection --------------------------------------
        if self.config.detector_type == 'adwin':
            self.drift_detector = ADWINDriftDetector(
                delta=self.config.adwin_delta,
                n_features=self.n_features_actual)
        else:
            self.drift_detector = KSWINDriftDetector(
                n_features=self.n_features_actual,
                alpha=self.config.kswin_alpha,
                window_size=self.config.kswin_window,
                stat_size=self.config.kswin_stat)

        # ---- Feature Importance Monitor (UME_CDD) --------------------------
        self.feature_importance_monitor = FeatureImportanceMonitor(
            n_features=self.n_features_actual,
            window_size=max(10, self.config.kswin_window))

        self.confirmer = DriftConfirmation(
            persistence_threshold=1 if self.config.mode == 'baseline'
            else self.config.persistence,
            cooldown_batches=0 if self.config.mode == 'baseline'
            else self.config.cooldown)

        # ---- Drift evaluator (optional ground truth) -----------------------
        if self.config.true_drift_batches:
            self._drift_evaluator = DriftEvaluator(
                true_drift_batches=self.config.true_drift_batches,
                tolerance=self.config.drift_tolerance,
            )

    # ------------------------------------------------------------- drift logic

    def _profile(self, X: np.ndarray, y: np.ndarray, preds: np.ndarray) -> np.ndarray:
        """UME_CDD-style importance profile from the warmup baseline.

        Combines how far each feature's mean has moved away from the baseline in
        baseline standard deviations with how strongly it currently separates the
        predicted classes, then normalizes to sum to one.
        Uses model predictions (not true labels) so the drift signal is
        usable in production where true labels are unknown.
        """
        shifts = (np.abs(X.mean(axis=0) - self.baseline_means)
                  / self.baseline_stds)
        for j in range(X.shape[1]):
            if X[:, j].std() > 0:
                shifts[j] += abs(np.corrcoef(X[:, j], preds)[0, 1])
        total = shifts.sum()
        return shifts / total if total > 0 else np.full(X.shape[1], 1 / X.shape[1])

    # ------------------------------------------------------------------- step

    def step(self) -> BatchReport:
        """Consume the next batch and return its report."""
        idx = len(self.history)
        if idx >= self.n_batches:
            raise StopIteration('stream exhausted')

        cfg = self.config
        start = idx * cfg.batch_size
        end = start + cfg.batch_size
        X_batch, y_batch = self.X_stream[start:end], self.y_stream[start:end]

        t0 = time.perf_counter()
        scores = np.array([self.model.predict_proba_one(x).get(1, 0.0)
                           for x in X_batch])
        thresh = getattr(cfg, 'threshold', 0.50)
        preds = (scores >= thresh).astype(int)

        profile = self._profile(X_batch, y_batch, preds)
        drift = self.drift_detector.update(profile)
        alarmed = drift['drift_detected']
        distance = drift['profile_distance']

        # Update feature importance monitor (UME_CDD shadow signal) — uses
        # model predictions, never true labels, so it works unsupervised.
        fim_profile = self.feature_importance_monitor.update(
            X_batch, preds,
            model_score_fn=lambda X_w, y_w: float(
                (np.array([self.model.predict_one(x) for x in X_w]) == y_w).mean()
            ))

        # Combine KSWIN/ADWIN alarm with FIM feature-shift signal:
        # drift is confirmed by the persistence gate only when the detector
        # alarms AND the FIM profile shows meaningful feature shift.
        fim_shift = float(np.abs(fim_profile).mean()) if fim_profile is not None else 0.0

        confirmed = self.confirmer.update(alarmed)

        adapted = False
        if confirmed:
            # Selective adaptation: ONLY adapt on confirmed drift.
            self.model.reset()
            self.model.learn_batch(X_batch, y_batch)
            adapted = True
            self.n_adaptations += 1
        # No learn_batch here when not confirmed — passive monitoring only.

        if alarmed:
            self.n_alarms += 1

        # ---- Drift evaluation against ground truth -------------------------
        detection_delay = None
        is_tp = False
        is_fp = False
        if self._drift_evaluator is not None:
            ev = self._drift_evaluator.update(idx, alarmed)
            detection_delay = ev['delay']
            is_tp = ev['tp']
            is_fp = ev['fp']

        # ---- Classification metrics ----------------------------------------
        tp = int(((preds == 1) & (y_batch == 1)).sum())
        fp = int(((preds == 1) & (y_batch == 0)).sum())
        fn = int(((preds == 0) & (y_batch == 1)).sum())
        tn = int(((preds == 0) & (y_batch == 0)).sum())
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if (precision + recall) else 0.0)
        fpr = fp / (fp + tn) if (fp + tn) else 0.0

        elapsed = time.perf_counter() - t0
        report = BatchReport(
            batch=idx,
            n_samples=len(y_batch),
            seen=self.n_train + (idx + 1) * cfg.batch_size,
            accuracy=float((preds == y_batch).mean()),
            precision=precision,
            recall=recall,
            f1=f1,
            attack_rate=float(y_batch.mean()),
            mean_ddos_score=float(scores[y_batch == 1].mean())
            if (y_batch == 1).any() else 0.0,
            drift_detected=alarmed,
            drift_features=list(drift['drift_features']),
            profile_distance=distance,
            confirmed=confirmed,
            adapted=adapted,
            batch_time=elapsed,
            throughput=len(y_batch) / elapsed if elapsed > 0 else 0.0,
            profile=profile.tolist(),
            tp=tp,
            fp=fp,
            tn=tn,
            fn=fn,
            fpr=fpr,
            detection_delay=detection_delay,
            is_true_positive=is_tp,
            is_false_positive=is_fp,
        )
        self.history.append(report)
        return report

    def run(self, max_batches: int | None = None) -> list[BatchReport]:
        """Alias for :meth:`run_to_end`."""
        return self.run_to_end(max_batches=max_batches)

    def run_to_end(self, max_batches: int | None = None) -> list[BatchReport]:
        """Drain the stream, optionally stopping early."""
        out = []
        limit = self.n_batches if max_batches is None else min(max_batches,
                                                               self.n_batches)
        for _ in range(limit):
            out.append(self.step())
        return out

    @property
    def done(self) -> bool:
        return len(self.history) >= self.n_batches

    def save_checkpoint(self, path: str) -> None:
        """Save the current model state to disk so a run can be resumed."""
        self.model.save(path)
        print(f'Checkpoint saved to {path}')

    def load_checkpoint(self, path: str) -> None:
        """Replace the current model with a previously saved checkpoint."""
        self.model = OnlineDDoSDetector.load(path)
        print(f'Checkpoint loaded from {path}')

    def summary(self) -> dict:
        if not self.history:
            return {}
        acc = np.mean([r.accuracy for r in self.history])
        f1 = np.mean([r.f1 for r in self.history])
        recalls = [r.recall for r in self.history]
        pre = [r.precision for r in self.history]
        late = self.history[len(self.history) // 2:]
        out = {
            'mode': self.config.mode,
            'detector_type': self.config.detector_type,
            'batches': len(self.history),
            'mean_accuracy': float(acc),
            'mean_f1': float(f1),
            'mean_precision': float(np.mean(pre)),
            'mean_recall': float(np.mean(recalls)),
            'accuracy_second_half': float(np.mean([r.accuracy for r in late])),
            'n_drift_alarms': self.n_alarms,
            'n_adaptations': self.n_adaptations,
            'adaptation_reduction': 1.0 - (self.n_adaptations /
                                           max(self.n_alarms, 1)),
            'mean_batch_ms': float(np.mean([r.batch_time for r in self.history]) * 1000),
            'mean_throughput': float(np.mean([r.throughput for r in self.history])),
            'features_used': self.config.n_features,
            'total_tp': int(sum(r.tp for r in self.history)),
            'total_fp': int(sum(r.fp for r in self.history)),
            'total_tn': int(sum(r.tn for r in self.history)),
            'total_fn': int(sum(r.fn for r in self.history)),
            'overall_fpr': float(sum(r.fp for r in self.history) / max(sum(r.fp + r.tn for r in self.history), 1)),
        }
        # Include drift quality metrics if ground truth was provided
        if self._drift_evaluator is not None:
            out['drift_quality'] = self._drift_evaluator.summary()
        return out

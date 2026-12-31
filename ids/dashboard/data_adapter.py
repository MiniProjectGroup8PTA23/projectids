"""Module 2 data layer: the only dashboard file that calls other modules.

It replays a dataset through ``StreamRunner`` and keeps each flow's score, so
the decision threshold can be changed without restarting the replay. This works
because model training and drift detection do not depend on the threshold.

Nothing here modifies the detection, drift or ML code.
"""
from __future__ import annotations

import hashlib
import sys
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ids.drift.detectors import ADWINDriftDetector, KSWINDriftDetector  # noqa: E402
from ids.experiments.streaming import StreamConfig, StreamRunner  # noqa: E402
from ids.models.feature_reduction import FeatureReducer  # noqa: E402

DATA_DIR = ROOT / 'ids' / 'data'
N_FEATURES = 20
DETECTORS = ('kswin', 'adwin')
# Threshold handed to StreamRunner. The dashboard recomputes every metric from
# the stored scores, so this value never reaches the screen.
RUNNER_THRESHOLD = 0.5

PRESETS = {
    'Synthetic sample (in repository)': DATA_DIR / 'generate_synthetic.py',
    'Parquet shards (CIC-DDoS2019)': DATA_DIR / 'raw',
    'Raw CSV files (ids/data/real_csv)': DATA_DIR / 'real_csv',
}


@dataclass(frozen=True)
class DataSource:
    path: str
    files: tuple
    synthetic: bool
    problem: str = ''

    @property
    def available(self) -> bool:
        return not self.problem

    @property
    def label(self) -> str:
        if not self.available:
            return 'No data'
        names = ', '.join(Path(f).name for f in self.files[:3])
        if len(self.files) > 3:
            names += f' and {len(self.files) - 3} more'
        kind = 'SYNTHETIC data' if self.synthetic else 'Recorded dataset'
        return f'{kind}: {names}'


def describe_source(path) -> DataSource:
    """List the files ``load_cic_ddos2019`` would read for ``path``.

    The loader falls back to the synthetic CSV when a folder has no other data,
    so the dashboard labels the source by the files, not by the preset name.
    """
    p = Path(path)
    if p.is_file():
        if p.suffix in ('.csv', '.parquet'):
            files = [p]
        elif p.name == 'generate_synthetic.py':
            # Synthetic generator — available, no files to list
            return DataSource(str(p), (), True, '')
        else:
            files = []
    elif p.is_dir():
        files = sorted(p.glob('*.parquet'))
        if not files:
            files = sorted(p.rglob('*.csv'))
            real = [f for f in files if 'synthetic' not in f.name.lower()]
            files = real or files
    else:
        files = []
    if not files:
        return DataSource(str(p), (), False, f'No CSV or Parquet files found at {p}')
    synthetic = all('synthetic' in f.name.lower() for f in files)
    return DataSource(str(p), tuple(str(f) for f in files), synthetic)


@dataclass(frozen=True)
class Settings:
    path: str
    policy: str = 'proposed'
    detector: str = 'kswin'
    batch_size: int = 250
    warmup: int = 4
    max_rows: int = 10000
    persistence: int = 3
    cooldown: int = 5
    kswin_alpha: float = 0.05
    kswin_window: int = 12


def _cache_dir(source: DataSource, max_rows: int) -> Path:
    """One feature-selector cache per dataset, so a stale one is never reused."""
    parts = [str(max_rows)]
    for f in source.files:
        stat = Path(f).stat()
        parts.append(f'{f}:{stat.st_size}:{stat.st_mtime_ns}')
    digest = hashlib.sha1('|'.join(parts).encode()).hexdigest()[:12]
    return DATA_DIR / '.cache' / 'dashboard' / digest


def confusion(scores: np.ndarray, labels: np.ndarray, threshold: float) -> dict:
    pred = scores >= threshold
    true = labels == 1
    return {'tp': int((pred & true).sum()), 'fp': int((pred & ~true).sum()),
            'tn': int((~pred & ~true).sum()), 'fn': int((~pred & true).sum())}


def rates(c: dict) -> dict:
    """Rates from confusion counts. NaN means the rate is undefined."""
    def div(a, b):
        return a / b if b else float('nan')

    total = sum(c[k] for k in ('tp', 'fp', 'tn', 'fn'))
    return {
        'accuracy': div(c['tp'] + c['tn'], total),
        'precision': div(c['tp'], c['tp'] + c['fp']),
        'recall': div(c['tp'], c['tp'] + c['fn']),
        'f1': div(2 * c['tp'], 2 * c['tp'] + c['fp'] + c['fn']),
        'fpr': div(c['fp'], c['fp'] + c['tn']),
    }


def threat_level(predicted_share: float, alert_share: float) -> str:
    """Banner level, based on what the model predicts, never on true labels."""
    if predicted_share >= alert_share:
        return 'attack'
    return 'suspicious' if predicted_share > 0 else 'normal'


class ReplaySession:
    """One replay of a dataset, plus everything the dashboard needs from it."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.source = describe_source(settings.path)
        if not self.source.available:
            raise FileNotFoundError(self.source.problem)
        self.cache_dir = _cache_dir(self.source, settings.max_rows)
        self.runner = StreamRunner(StreamConfig(
            data_dir=settings.path, max_rows=settings.max_rows,
            n_features=N_FEATURES, batch_size=settings.batch_size,
            warmup_batches=settings.warmup, mode=settings.policy,
            detector_type=settings.detector, persistence=settings.persistence,
            cooldown=settings.cooldown, kswin_alpha=settings.kswin_alpha,
            kswin_window=settings.kswin_window, threshold=RUNNER_THRESHOLD,
            cache_dir=str(self.cache_dir)))
        if self.runner.n_batches < 1:
            raise ValueError('Not enough rows left after warm-up for one batch. '
                             'Lower the batch size or warm-up, or raise max rows.')
        # A Streamlit rerun can start while the previous one is still stepping.
        self._lock = threading.Lock()
        self.scores: list = []
        self.labels: list = []
        self.processed_at: list = []
        # The detector that is not driving retraining watches the same signal.
        self.shadow_name = 'adwin' if settings.detector == 'kswin' else 'kswin'
        self.shadow = self._new_detector(self.shadow_name)
        self.detector_log = {name: [] for name in DETECTORS}

    def _new_detector(self, name: str):
        if name == 'adwin':
            return ADWINDriftDetector(delta=self.runner.config.adwin_delta,
                                      n_features=N_FEATURES)
        s = self.settings
        return KSWINDriftDetector(n_features=N_FEATURES, alpha=s.kswin_alpha,
                                  window_size=s.kswin_window,
                                  stat_size=self.runner.config.kswin_stat)

    # ------------------------------------------------------------- replay
    @property
    def n_done(self) -> int:
        return len(self.runner.history)

    @property
    def n_total(self) -> int:
        return self.runner.n_batches

    @property
    def done(self) -> bool:
        return self.runner.done

    def step(self) -> bool:
        """Replay one batch. Safe to call from overlapping reruns."""
        with self._lock:
            return self._step()

    def _step(self) -> bool:
        if self.done:
            return False
        size = self.settings.batch_size
        start = self.n_done * size
        X = self.runner.X_stream[start:start + size]
        # Score before step(): these are the scores step() itself computes,
        # taken before the model learns from the batch.
        scores = np.array([self.runner.model.predict_proba_one(x).get(1, 0.0)
                           for x in X])
        labels = np.asarray(self.runner.y_stream[start:start + size])
        report = self.runner.step()
        shadow = self.shadow.update(np.asarray(report.profile))
        self.scores.append(scores)
        self.labels.append(labels)
        self.processed_at.append(datetime.now(timezone.utc))
        self.detector_log[self.settings.detector].append(
            (bool(report.drift_detected), list(report.drift_features)))
        self.detector_log[self.shadow_name].append(
            (bool(shadow['drift_detected']), list(shadow['drift_features'])))
        return True

    def advance(self, n: int) -> None:
        for _ in range(n):
            if not self.step():
                break

    def run_to_end(self) -> None:
        self.advance(self.n_total - self.n_done)

    # ------------------------------------------------------------ results
    def table(self, threshold: float) -> pd.DataFrame:
        """One row per replayed batch, evaluated at ``threshold``."""
        rows = []
        for h, scores, labels, at in zip(self.runner.history, self.scores,
                                         self.labels, self.processed_at):
            c = confusion(scores, labels, threshold)
            flagged = c['tp'] + c['fp']
            rows.append({
                'batch': h.batch + 1, 'flows': len(scores),
                'predicted_attack': flagged,
                'predicted_benign': len(scores) - flagged,
                'actual_attack': int((labels == 1).sum()),
                'predicted_share': flagged / len(scores),
                'mean_score': float(scores.mean()),
                'p95_score': float(np.percentile(scores, 95)),
                **c, **rates(c),
                'shift_distance': float(h.profile_distance),
                'drift_alarm': bool(h.drift_detected),
                'retrained': bool(h.adapted),
                'throughput': float(h.throughput),
                'processed_at_utc': at.strftime('%Y-%m-%d %H:%M:%S'),
            })
        return pd.DataFrame(rows)

    def totals(self, threshold: float) -> dict:
        if not self.scores:
            return {}
        c = confusion(np.concatenate(self.scores), np.concatenate(self.labels),
                      threshold)
        return {**c, **rates(c), 'flows': sum(c.values()),
                'predicted_attack': c['tp'] + c['fp'],
                'alarms': self.runner.n_alarms,
                'retrains': self.runner.n_adaptations}

    def feature_name(self, index: int) -> str:
        names = self.runner.selected_features
        return names[index] if index < len(names) else f'feature {index}'

    def detector_status(self, name: str) -> dict:
        log = self.detector_log[name]
        alarms = [i + 1 for i, (alarm, _) in enumerate(log) if alarm]
        if not log:
            state = 'idle'
        elif log[-1][0]:
            state = 'alarm'
        elif name == 'kswin' and len(log) < self.settings.kswin_window:
            state = 'collecting'
        else:
            state = 'stable'
        return {
            'name': name.upper(), 'state': state,
            'role': ('Drives retraining' if name == self.settings.detector
                     else 'Monitoring only'),
            'alarms': len(alarms), 'last_alarm': alarms[-1] if alarms else None,
            'features': [self.feature_name(i) for i in log[-1][1]] if log else [],
        }

    def feature_ranking(self) -> pd.DataFrame:
        """ExtraTrees importances from the selector StreamRunner saved."""
        path = self.cache_dir / f'feature_reducer_n{N_FEATURES}.pkl'
        if not path.exists():
            return pd.DataFrame(columns=['feature', 'importance'])
        reducer = FeatureReducer.load(str(path))
        return pd.DataFrame({
            'feature': list(reducer.selected_names),
            'importance': [float(reducer.importances[i])
                           for i in reducer.selected_indices],
        })

    def profile_matrix(self):
        """(feature names, batch numbers, features x batches shift scores)."""
        history = self.runner.history
        z = np.array([h.profile for h in history]).T
        return (list(self.runner.selected_features),
                [h.batch + 1 for h in history], z)

    def alerts(self, threshold: float, alert_share: float) -> pd.DataFrame:
        """Attack, drift and retraining alerts, newest first."""
        rows = []
        table = self.table(threshold)
        for r in table.itertuples():
            def add(severity, kind, detail):
                rows.append({'batch': r.batch, 'severity': severity, 'type': kind,
                             'detail': detail,
                             'processed_at_utc': r.processed_at_utc})

            if threat_level(r.predicted_share, alert_share) == 'attack':
                add('Critical', 'Predicted DDoS',
                    f'{r.predicted_attack} of {r.flows} flows flagged '
                    f'({r.predicted_share:.0%})')
            if r.drift_alarm:
                features = self.detector_log[self.settings.detector][r.batch - 1][1]
                add('Warning', f'{self.settings.detector.upper()} drift alarm',
                    ', '.join(self.feature_name(i) for i in features[:5]))
            if r.retrained:
                add('Info', 'Model retrained', 'Drift confirmed; model reset '
                    'and retrained on this batch')
        columns = ['batch', 'severity', 'type', 'detail', 'processed_at_utc']
        return pd.DataFrame(rows[::-1], columns=columns)

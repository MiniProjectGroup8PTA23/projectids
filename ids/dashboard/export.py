"""CSV and JSON exports. Every file records its data source and settings."""
from __future__ import annotations

import json
import math
from dataclasses import asdict
from datetime import datetime, timezone

import pandas as pd

DISCLAIMER = ('Offline replay of a dataset. These are not detections from a live '
              'network.')


def to_csv(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode()


def _clean(value):
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


def summary_json(session, threshold: float, alert_share: float) -> bytes:
    report = {
        'generated_at_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'notice': DISCLAIMER,
        'data_source': session.source.label,
        'synthetic': session.source.synthetic,
        'batches_replayed': session.n_done,
        'batches_total': session.n_total,
        'decision_threshold': threshold,
        'alert_share': alert_share,
        'settings': asdict(session.settings),
        'results': {k: _clean(v) for k, v in session.totals(threshold).items()},
    }
    return json.dumps(report, indent=2).encode()

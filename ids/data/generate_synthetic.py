"""
Module 4 — IDS Engine: Synthetic Drift Generator
Group 4 | DDoS-Specific Online IDS with Explainable Concept Drift
Member: Sidharth Dileep (PTA23CC054)

NumPy-only synthetic network flow generator with 3 injected concept drift phases:
  Phase 1 (0-40%):  benign + DDoS, original feature distribution
  Phase 2 (40-70%): DDoS pattern shifts to different features
  Phase 3 (70-100%): benign distribution also shifts (critical test case)

Returns numpy arrays (no pandas dependency).
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

FEATURE_NAMES = [
    "Flow Duration", "Total Fwd Packets", "Total Backward Packets",
    "Total Length of Fwd Packets", "Fwd Packet Length Max",
    "Fwd Packet Length Min", "Fwd Packet Length Mean", "Fwd Packet Length Std",
    "Bwd Packet Length Max", "Bwd Packet Length Min", "Bwd Packet Length Mean",
    "Bwd Packet Length Std", "Flow Bytes/s", "Flow Packets/s",
    "Flow IAT Mean", "Flow IAT Std", "Flow IAT Max", "Flow IAT Min",
    "Fwd IAT Total", "Fwd IAT Mean",
]

MEAN_SHIFTS = [0.0, 1.0, 3.0, 2.0, 0.5, 4.0]  # BENIGN, PROBING, 4 attack types


def generate_synthetic(
    out_path: str | Path | None = None,
    n_samples: int = 10000,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Generate synthetic network flow dataset with 3 injected concept drift phases.

    Parameters
    ----------
    out_path : str | Path | None
        Optional CSV output path to save to disk.
    n_samples : int
        Total number of rows to generate.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    X : np.ndarray, shape (n_samples, 20)
    y : np.ndarray, shape (n_samples,) — binary labels (1 = DDoS, 0 = BENIGN)
    feature_names : list[str]
    """
    rng = np.random.RandomState(seed)
    n_features = len(FEATURE_NAMES)

    # --- Phase 1 (first 40%): benign + DDoS, original distribution ---
    n1 = int(n_samples * 0.4)
    X1_benign = rng.normal(0.5, 0.3, size=(n1 // 2, n_features))
    X1_ddos = rng.normal(2.0, 0.5, size=(n1 // 2, n_features))
    X1_ddos[:, 0] = np.abs(X1_ddos[:, 0]) * 5
    X1_ddos[:, 1] = np.abs(X1_ddos[:, 1]) * 10
    X1_ddos[:, 4] = np.abs(X1_ddos[:, 4]) * 8
    X1_ddos[:, 7] = np.abs(X1_ddos[:, 7]) * 3
    X1 = np.vstack([X1_benign, X1_ddos])
    y1 = np.hstack([np.zeros(n1 // 2, dtype=int), np.ones(n1 // 2, dtype=int)])

    # --- Phase 2 (next 30%): concept drift — DDoS pattern shifts ---
    n2 = int(n_samples * 0.3)
    X2_benign = rng.normal(0.5, 0.3, size=(n2 // 2, n_features))
    X2_ddos = rng.normal(2.0, 0.5, size=(n2 // 2, n_features))
    X2_ddos[:, 2] = np.abs(X2_ddos[:, 2]) * 12  # was feature 1
    X2_ddos[:, 5] = np.abs(X2_ddos[:, 5]) * 9   # was feature 4
    X2_ddos[:, 8] = np.abs(X2_ddos[:, 8]) * 6   # was feature 7
    X2_ddos[:, 0] = np.abs(X2_ddos[:, 0]) * 2   # reduced
    X2_ddos[:, 1] = np.abs(X2_ddos[:, 1]) * 3   # reduced
    X2 = np.vstack([X2_benign, X2_ddos])
    y2 = np.hstack([np.zeros(n2 // 2, dtype=int), np.ones(n2 // 2, dtype=int)])

    # --- Phase 3 (last 30%): benign also shifts ---
    n3 = n_samples - n1 - n2
    X3_benign = rng.normal(0.8, 0.4, size=(n3 // 2, n_features))  # benign drifts too
    X3_ddos = rng.normal(2.5, 0.6, size=(n3 // 2, n_features))
    X3_ddos[:, 3] = np.abs(X3_ddos[:, 3]) * 15
    X3_ddos[:, 6] = np.abs(X3_ddos[:, 6]) * 10
    X3_ddos[:, 9] = np.abs(X3_ddos[:, 9]) * 7
    X3 = np.vstack([X3_benign, X3_ddos])
    y3 = np.hstack([np.zeros(n3 // 2, dtype=int), np.ones(n3 // 2, dtype=int)])

    X = np.vstack([X1, X2, X3])
    y = np.hstack([y1, y2, y3])

    # Shuffle within each phase to preserve phase boundaries while mixing samples
    for start, end in [(0, n1), (n1, n1 + n2), (n1 + n2, n_samples)]:
        idx = rng.permutation(end - start) + start
        X[start:end] = X[idx]
        y[start:end] = y[idx]

    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        header = ",".join(FEATURE_NAMES + ["Label"])
        with open(p, "w") as f:
            f.write(header + "\n")
            for i in range(len(X)):
                row = ",".join(f"{v:.6f}" for v in X[i])
                f.write(f"{row},{'DDoS' if y[i] == 1 else 'BENIGN'}\n")
        print(f"Generated {len(X)} synthetic samples -> {p}")

    return X, y, FEATURE_NAMES


if __name__ == "__main__":
    default_out = Path(__file__).resolve().parent / "synthetic_ddos.csv"
    generate_synthetic(out_path=default_out)

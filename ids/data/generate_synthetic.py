"""Generate synthetic DDoS-like data with concept drift to test the pipeline."""
from pathlib import Path
import numpy as np
import pandas as pd


def generate_synthetic(out_path: str | Path | None = None, n_samples: int = 10000, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic network flow dataset with 3 injected concept drift phases.

    Args:
        out_path: Optional CSV output path to save to disk.
        n_samples: Total number of rows to generate.
        seed: Random seed for reproducibility.

    Returns:
        DataFrame containing 20 features and 'Label' column.
    """
    np.random.seed(seed)
    n_features = 20

    # --- Phase 1 (first 40%): benign + DDoS with original distribution
    n1 = int(n_samples * 0.4)
    X1_benign = np.random.randn(n1 // 2, n_features) * 0.3 + 0.5
    X1_ddos = np.random.randn(n1 // 2, n_features) * 0.5 + 2.0
    X1_ddos[:, 0] = np.abs(X1_ddos[:, 0]) * 5
    X1_ddos[:, 1] = np.abs(X1_ddos[:, 1]) * 10
    X1_ddos[:, 4] = np.abs(X1_ddos[:, 4]) * 8
    X1_ddos[:, 7] = np.abs(X1_ddos[:, 7]) * 3
    X1 = np.vstack([X1_benign, X1_ddos])
    y1 = np.hstack([np.zeros(n1 // 2, dtype=int), np.ones(n1 // 2, dtype=int)])

    # --- Phase 2 (next 30%): concept drift — DDoS pattern shifts
    n2 = int(n_samples * 0.3)
    X2_benign = np.random.randn(n2 // 2, n_features) * 0.3 + 0.5
    X2_ddos = np.random.randn(n2 // 2, n_features) * 0.5 + 2.0
    X2_ddos[:, 2] = np.abs(X2_ddos[:, 2]) * 12   # was feature 1
    X2_ddos[:, 5] = np.abs(X2_ddos[:, 5]) * 9    # was feature 4
    X2_ddos[:, 8] = np.abs(X2_ddos[:, 8]) * 6    # was feature 7
    X2_ddos[:, 0] = np.abs(X2_ddos[:, 0]) * 2    # reduced
    X2_ddos[:, 1] = np.abs(X2_ddos[:, 1]) * 3    # reduced
    X2 = np.vstack([X2_benign, X2_ddos])
    y2 = np.hstack([np.zeros(n2 // 2, dtype=int), np.ones(n2 // 2, dtype=int)])

    # --- Phase 3 (last 30%): another drift — benign also shifts
    n3 = n_samples - n1 - n2
    X3_benign = np.random.randn(n3 // 2, n_features) * 0.4 + 0.8  # benign drifts too
    X3_ddos = np.random.randn(n3 // 2, n_features) * 0.6 + 2.5
    X3_ddos[:, 3] = np.abs(X3_ddos[:, 3]) * 15
    X3_ddos[:, 6] = np.abs(X3_ddos[:, 6]) * 10
    X3_ddos[:, 9] = np.abs(X3_ddos[:, 9]) * 7
    X3 = np.vstack([X3_benign, X3_ddos])
    y3 = np.hstack([np.zeros(n3 // 2, dtype=int), np.ones(n3 // 2, dtype=int)])

    X = np.vstack([X1, X2, X3])
    y = np.hstack([y1, y2, y3])

    # Shuffle within each phase to preserve phase boundaries while mixing samples
    for start, end in [(0, n1), (n1, n1 + n2), (n1 + n2, n_samples)]:
        idx = np.random.permutation(end - start) + start
        X[start:end] = X[idx]
        y[start:end] = y[idx]

    feature_names = [
        'Flow Duration', 'Total Fwd Packets', 'Total Backward Packets',
        'Total Length of Fwd Packets', 'Fwd Packet Length Max',
        'Fwd Packet Length Min', 'Fwd Packet Length Mean', 'Fwd Packet Length Std',
        'Bwd Packet Length Max', 'Bwd Packet Length Min', 'Bwd Packet Length Mean',
        'Bwd Packet Length Std', 'Flow Bytes/s', 'Flow Packets/s',
        'Flow IAT Mean', 'Flow IAT Std', 'Flow IAT Max', 'Flow IAT Min',
        'Fwd IAT Total', 'Fwd IAT Mean',
    ]

    df = pd.DataFrame(X, columns=feature_names)
    df['Label'] = np.where(y == 1, 'DDoS', 'BENIGN')

    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(p, index=False)
        print(f"Generated {len(df)} synthetic samples -> {p}")

    return df


if __name__ == '__main__':
    default_out = Path(__file__).resolve().parent / 'synthetic_ddos.csv'
    generate_synthetic(out_path=default_out)

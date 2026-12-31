"""
pandas loader used by the streaming and experiment scripts (from main).

Kept separate so that preprocess.py stays NumPy-only.
CIC-DDoS2019 data loader and preprocessor.
Handles both CSV and Parquet formats, column-name normalisation,
missing/infinite values, and class imbalance.
"""
import warnings

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import MinMaxScaler, LabelEncoder


# ---------------------------------------------------------------------------
# Column-name aliases
# The Kaggle parquet release uses slightly different names from the raw CSV.
# This map translates parquet names -> canonical names used throughout the code.
# ---------------------------------------------------------------------------
_COL_ALIASES = {
    # packet-length totals
    'Fwd Packets Length Total':    'Total Length of Fwd Packets',
    'Bwd Packets Length Total':    'Total Length of Bwd Packets',
    # packet-length min/max
    'Packet Length Min':           'Min Packet Length',
    'Packet Length Max':           'Max Packet Length',
    # average packet size
    'Avg Packet Size':             'Average Packet Size',
    # init window bytes
    'Init Fwd Win Bytes':          'Init_Win_bytes_forward',
    'Init Bwd Win Bytes':          'Init_Win_bytes_backward',
    # forward act data / seg size
    'Fwd Act Data Packets':        'act_data_pkt_fwd',
    'Fwd Seg Size Min':            'min_seg_size_forward',
    # duplicate header length column (CSV has both; parquet has one)
    'Fwd Header Length':           'Fwd Header Length',   # keep as-is
}

# CIC-DDoS2019 feature columns (canonical names, 88 total)
FEATURE_COLS = [
    'Flow Duration', 'Total Fwd Packets', 'Total Backward Packets',
    'Total Length of Fwd Packets', 'Total Length of Bwd Packets',
    'Fwd Packet Length Max', 'Fwd Packet Length Min',
    'Fwd Packet Length Mean', 'Fwd Packet Length Std',
    'Bwd Packet Length Max', 'Bwd Packet Length Min',
    'Bwd Packet Length Mean', 'Bwd Packet Length Std',
    'Flow Bytes/s', 'Flow Packets/s', 'Flow IAT Mean', 'Flow IAT Std',
    'Flow IAT Max', 'Flow IAT Min', 'Fwd IAT Total', 'Fwd IAT Mean',
    'Fwd IAT Std', 'Fwd IAT Max', 'Fwd IAT Min', 'Bwd IAT Total',
    'Bwd IAT Mean', 'Bwd IAT Std', 'Bwd IAT Max', 'Bwd IAT Min',
    'Fwd PSH Flags', 'Bwd PSH Flags', 'Fwd URG Flags', 'Bwd URG Flags',
    'Fwd Header Length', 'Bwd Header Length', 'Fwd Packets/s',
    'Bwd Packets/s', 'Min Packet Length', 'Max Packet Length',
    'Packet Length Mean', 'Packet Length Std', 'Packet Length Variance',
    'FIN Flag Count', 'SYN Flag Count', 'RST Flag Count', 'PSH Flag Count',
    'ACK Flag Count', 'URG Flag Count', 'CWE Flag Count', 'ECE Flag Count',
    'Down/Up Ratio', 'Average Packet Size', 'Avg Fwd Segment Size',
    'Avg Bwd Segment Size', 'Fwd Header Length.1', 'Fwd Avg Bytes/Bulk',
    'Fwd Avg Packets/Bulk', 'Fwd Avg Bulk Rate', 'Bwd Avg Bytes/Bulk',
    'Bwd Avg Packets/Bulk', 'Bwd Avg Bulk Rate', 'Subflow Fwd Packets',
    'Subflow Fwd Bytes', 'Subflow Bwd Packets', 'Subflow Bwd Bytes',
    'Init_Win_bytes_forward', 'Init_Win_bytes_backward',
    'act_data_pkt_fwd', 'min_seg_size_forward', 'Active Mean', 'Active Std',
    'Active Max', 'Active Min', 'Idle Mean', 'Idle Std', 'Idle Max', 'Idle Min',
    'SimillarHTTP', 'Inbound',
]

# DDoS-relevant features identified by Kayambu et al. (top-20 from Extra Trees)
DDOS_CORE_FEATURES = [
    'SYN Flag Count', 'URG Flag Count', 'Active Min', 'Idle Mean',
    'Fwd Packet Length Max', 'Flow Duration', 'Flow Packets/s',
    'Total Fwd Packets', 'Packet Length Mean', 'Flow Bytes/s',
    'Init_Win_bytes_forward', 'Init_Win_bytes_backward',
    'min_seg_size_forward', 'Fwd IAT Mean', 'Bwd IAT Mean',
    'Flow IAT Mean', 'Flow IAT Std', 'Packet Length Std',
    'Down/Up Ratio', 'Average Packet Size',
]


def _normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace from column names and apply alias map."""
    df.columns = df.columns.str.strip()
    df = df.rename(columns=_COL_ALIASES)
    return df



# Columns present in the raw CIC CSV that are not flow features —
# drop them so they don't confuse the scaler or feature selector.
_META_COLS = {
    'Unnamed: 0', 'Flow ID', 'Source IP', 'Source Port',
    'Destination IP', 'Destination Port', 'Protocol', 'Timestamp',
}


def _read_file(path: Path, max_rows: int | None) -> pd.DataFrame:
    """Read a single CSV or Parquet file, normalise columns, drop metadata."""
    if path.suffix == '.parquet':
        df = pd.read_parquet(path)
        if max_rows and len(df) > max_rows:
            df = df.iloc[:max_rows]
    else:
        df = pd.read_csv(path, low_memory=False, nrows=max_rows)
    df = _normalise_columns(df)
    # Drop raw metadata columns that are not network-flow features.
    drop = [c for c in df.columns if c in _META_COLS]
    if drop:
        df = df.drop(columns=drop)
    return df


def load_cic_ddos2019(data_dir: str, sample_frac: float = 1.0,
                      max_rows_per_file: int = None) -> pd.DataFrame:
    """Load and concatenate CIC-DDoS2019 files (CSV or Parquet).

    Args:
        data_dir: Path to directory containing CIC-DDoS2019 files.
        sample_frac: Fraction of rows to sample (for quick experiments).
        max_rows_per_file: Read at most this many rows from each file.
            Rows are taken as a prefix so within-file temporal order is kept.

    Returns:
        DataFrame with features and 'Label' column.
    """
    data_path = Path(data_dir)

    if data_path.is_file():
        files = [data_path]
    else:
        # Prefer parquet if available, fall back to CSV.
        # Use rglob so files inside subdirectories (e.g. 01-12/, 03-11/) are found.
        files = sorted(data_path.glob('*.parquet'))
        if not files:
            files = sorted(data_path.rglob('*.csv'))
            # Exclude the synthetic fallback file when real data is present.
            non_synth = [f for f in files if 'synthetic' not in f.name.lower()]
            if non_synth:
                files = non_synth
    if not files:
        raise FileNotFoundError(
            f'No .parquet or .csv files found at {data_dir}. '
            'Drop CIC-DDoS2019 files there and retry.')

    # Keep only the canonical feature columns + Label to drop metadata early
    # and avoid carrying wide intermediate frames through concat.
    keep_cols = set(FEATURE_COLS) | {'Label'}

    dfs = []
    for f in files:
        try:
            df = _read_file(f, max_rows_per_file)
            # Per-file cleaning — avoids accumulating inf/NaN across all files
            df = df.replace([np.inf, -np.inf], np.nan)
            df = df.dropna(axis=1, how='all')
            # Drop irrelevant columns early so we don't carry them into concat
            present = [c for c in df.columns if c in keep_cols]
            df = df[present]
            # Sample per-file so peak RAM = one file, not all files summed
            if sample_frac < 1.0:
                df = df.sample(frac=sample_frac, random_state=42)
            dfs.append(df)
            del df  # release memory before reading next file
        except Exception as e:
            warnings.warn(f'Skipping {f.name}: {e}', RuntimeWarning, stacklevel=2)

    combined = pd.concat(dfs, ignore_index=True)
    del dfs  # release list

    # Keep only known feature columns + Label
    available = set(combined.columns)
    cols = [c for c in FEATURE_COLS if c in available]
    missing = [c for c in FEATURE_COLS if c not in available]

    if missing:
        combined.attrs['missing_features'] = missing
        warnings.warn(
            f'Loaded {len(cols)} of {len(FEATURE_COLS)} CIC-DDoS2019 features; '
            f'{len(missing)} absent: {missing[:6]}'
            f'{" ..." if len(missing) > 6 else ""}. '
            'Results may not be fully comparable to the 88-feature benchmark.',
            RuntimeWarning, stacklevel=2)

    if 'Label' not in combined.columns:
        raise KeyError('No "Label" column found. Check your data files.')

    combined = combined[cols + ['Label']]
    combined = combined.dropna(subset=cols)

    if sample_frac < 1.0:
        combined = combined.sample(frac=sample_frac, random_state=42)

    return combined.reset_index(drop=True)


def preprocess(df: pd.DataFrame, fit_scaler: bool = True,
               scaler: MinMaxScaler = None):
    """Preprocess: encode labels, scale features.

    Returns:
        X_scaled, y_encoded, scaler, label_encoder
    """
    feature_cols = [c for c in df.columns if c != 'Label']
    # Coerce to numeric — raw CIC CSVs contain stray string values in some
    # columns (e.g. URLs in SimillarHTTP). errors='coerce' turns them into NaN.
    X_df = df[feature_cols].apply(pd.to_numeric, errors='coerce')
    # Drop rows where any feature is still NaN after coercion.
    valid = X_df.notna().all(axis=1)
    X_df = X_df[valid]
    y = df.loc[valid, 'Label'].values
    X = X_df.values.astype(np.float64)

    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    if fit_scaler or scaler is None:
        scaler = MinMaxScaler()
        X_scaled = scaler.fit_transform(X)
    else:
        X_scaled = scaler.transform(X)

    return X_scaled, y_enc, scaler, le


def get_binary_labels(y_encoded: np.ndarray) -> np.ndarray:
    """Convert multiclass to binary: 0=benign, 1=DDoS."""
    return (y_encoded > 0).astype(int)


def select_features(X: pd.DataFrame, feature_names: list,
                    selected: list) -> np.ndarray:
    """Select a subset of features by name."""
    idx = [feature_names.index(f) for f in selected if f in feature_names]
    return X[:, idx]

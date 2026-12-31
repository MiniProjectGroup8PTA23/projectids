"""
Module 4 — IDS Engine: Data Preprocessing
Group 4 | DDoS-Specific Online IDS with Explainable Concept Drift
Member: Sidharth Dileep (PTA23CC054)

NumPy/stdlib-only CSV loader and preprocessor (no pandas/sklearn).
Column normalisation, Infinity/NaN cleanup, SimilarHTTP coercion,
binary labelling for DDoS vs BENIGN, min-max scaling, chronological split.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Optional

import numpy as np


# Canonical CIC-DDoS2019 flow attribute aliases -> normalised names
COL_ALIASES: dict[str, str] = {
    # Flow basics
    "flow_id": "flow_id",
    "src_ip": "src_ip",
    "dst_ip": "dst_ip",
    "src_port": "src_port",
    "dst_port": "dst_port",
    "protocol": "protocol",
    "timestamp": "timestamp",
    # Flow statistics (79+ features mapped to canonical names)
    "flow_duration": "flow_duration",
    "tot_fwd_pkts": "tot_fwd_pkts",
    "tot_bwd_pkts": "tot_bwd_pkts",
    "totlen_fwd_pkts": "totlen_fwd_pkts",
    "totlen_bwd_pkts": "totlen_bwd_pkts",
    "fwd_pkt_len_max": "fwd_pkt_len_max",
    "fwd_pkt_len_min": "fwd_pkt_len_min",
    "fwd_pkt_len_mean": "fwd_pkt_len_mean",
    "fwd_pkt_len_std": "fwd_pkt_len_std",
    "bwd_pkt_len_max": "bwd_pkt_len_max",
    "bwd_pkt_len_min": "bwd_pkt_len_min",
    "bwd_pkt_len_mean": "bwd_pkt_len_mean",
    "bwd_pkt_len_std": "bwd_pkt_len_std",
    "flow_byts_s": "flow_byts_s",
    "flow_pkts_s": "flow_pkts_s",
    "flow_iat_mean": "flow_iat_mean",
    "flow_iat_std": "flow_iat_std",
    "flow_iat_max": "flow_iat_max",
    "flow_iat_min": "flow_iat_min",
    "fwd_iat_tot": "fwd_iat_tot",
    "fwd_iat_mean": "fwd_iat_mean",
    "fwd_iat_std": "fwd_iat_std",
    "fwd_iat_max": "fwd_iat_max",
    "fwd_iat_min": "fwd_iat_min",
    "bwd_iat_tot": "bwd_iat_tot",
    "bwd_iat_mean": "bwd_iat_mean",
    "bwd_iat_std": "bwd_iat_std",
    "bwd_iat_max": "bwd_iat_max",
    "bwd_iat_min": "bwd_iat_min",
    "fwd_psh_flags": "fwd_psh_flags",
    "bwd_psh_flags": "bwd_psh_flags",
    "fwd_urg_flags": "fwd_urg_flags",
    "bwd_urg_flags": "bwd_urg_flags",
    "fwd_header_len": "fwd_header_len",
    "bwd_header_len": "bwd_header_len",
    "fwd_pkts_s": "fwd_pkts_s",
    "bwd_pkts_s": "bwd_pkts_s",
    "pkt_len_min": "pkt_len_min",
    "pkt_len_max": "pkt_len_max",
    "pkt_len_mean": "pkt_len_mean",
    "pkt_len_std": "pkt_len_std",
    "pkt_len_var": "pkt_len_var",
    "fin_flag_cnt": "fin_flag_cnt",
    "syn_flag_cnt": "syn_flag_cnt",
    "rst_flag_cnt": "rst_flag_cnt",
    "psh_flag_cnt": "psh_flag_cnt",
    "ack_flag_cnt": "ack_flag_cnt",
    "urg_flag_cnt": "urg_flag_cnt",
    "cmp_flag_cnt": "cmp_flag_cnt",
    "down_up_ratio": "down_up_ratio",
    "avg_pkt_size": "avg_pkt_size",
    "avg_fwd_segment_size": "avg_fwd_segment_size",
    "avg_bwd_segment_size": "avg_bwd_segment_size",
    "fwd_avg_bytes_bulk": "fwd_avg_bytes_bulk",
    "fwd_avg_packets_bulk": "fwd_avg_packets_bulk",
    "fwd_avg_bulk_rate": "fwd_avg_bulk_rate",
    "bwd_avg_bytes_bulk": "bwd_avg_bytes_bulk",
    "bwd_avg_packets_bulk": "bwd_avg_packets_bulk",
    "bwd_avg_bulk_rate": "bwd_avg_bulk_rate",
    "subflow_fwd_pkts": "subflow_fwd_pkts",
    "subflow_fwd_byts": "subflow_fwd_byts",
    "subflow_bwd_pkts": "subflow_bwd_pkts",
    "subflow_bwd_byts": "subflow_bwd_byts",
    "init_fwd_win_byts": "init_fwd_win_byts",
    "init_bwd_win_byts": "init_bwd_win_byts",
    "fwd_seg_size_min": "fwd_seg_size_min",
    "active_mean": "active_mean",
    "active_std": "active_std",
    "active_max": "active_max",
    "active_min": "active_min",
    "idle_mean": "idle_mean",
    "idle_std": "idle_std",
    "idle_max": "idle_max",
    "idle_min": "idle_min",
    # Labels
    "label": "label",
    "class": "label",
    "attack_type": "label",
    "similarhttp": "similarhttp",
    "similar_http": "similarhttp",
}

# Attack family keywords for binary labelling (kept for backward compat)
DDOS_FAMILIES: set[str] = {
    "ddos", "ddos_attack", "ddos_flood", "ddos-slowloris", "ddos-synflood",
    "ddos-udpflood", "ddos-httpflood", "ddos-reflection",
    "volumetric", "protocol", "application", "reflection",
    "dos", "dos_attack", "denial of service",
    "attack", "malicious",
}

# Metadata columns (non-feature, non-label) used by split_raw_dataset.py
_META_COLS: set[str] = {
    "flow_id", "src_ip", "dst_ip", "src_port", "dst_port",
    "protocol", "timestamp",
}

# Label column names
_LABEL_COLS: set[str] = {"label", "class", "attack_type", "similarhttp", "similar_http"}

# Feature columns: all canonical names that aren't metadata or labels
_FEATURE_COLS: list[str] = sorted(
    {v for v in COL_ALIASES.values()
     if v not in _META_COLS and v not in _LABEL_COLS}
)

# Public alias for FEATURE_COLS
FEATURE_COLS: list[str] = _FEATURE_COLS

# Backward-compat alias for COL_ALIASES
_COL_ALIASES: dict[str, str] = COL_ALIASES

# Core DDoS features (subset used by experiments)
DDOS_CORE_FEATURES: list[str] = [
    "flow_duration", "tot_fwd_pkts", "tot_bwd_pkts",
    "flow_byts_s", "flow_pkts_s",
    "flow_iat_mean", "flow_iat_std",
    "fwd_pkt_len_max", "fwd_pkt_len_mean",
    "bwd_pkt_len_max", "bwd_pkt_len_mean",
    "syn_flag_cnt", "ack_flag_cnt",
]


def load_cic_ddos2019(
    data_dir: str | Path = "ids/data",
    sample_frac: float = 1.0,
    max_rows_per_file: int | None = None,
) -> pd.DataFrame:
    """
    Load CIC-DDoS2019 CSV or Parquet files from a directory.

    Reads all CSV and Parquet files recursively from ``data_dir``,
    concatenates them, and optionally samples or limits rows. Returns a single
    DataFrame with raw column names as found in the files.

    Parameters
    ----------
    data_dir : str | Path
        Directory containing raw CSV or Parquet files.
    sample_frac : float
        Fraction of rows to sample (0 < sample_frac <= 1). Default 1.0.
    max_rows_per_file : int | None
        Maximum rows to read from each file. None = read all.

    Returns
    -------
    pd.DataFrame
        Concatenated raw flow data.
    """
    import pandas as pd

    data_path = Path(data_dir)
    csv_files = sorted(data_path.rglob("*.csv"))
    parquet_files = sorted(data_path.rglob("*.parquet"))
    all_files = csv_files + parquet_files
    if not all_files:
        raise FileNotFoundError(f"No CSV or Parquet files found in {data_path}")

    frames = []
    for f in csv_files:
        df = pd.read_csv(f, nrows=max_rows_per_file, low_memory=False)
        frames.append(df)
    for f in parquet_files:
        df = pd.read_parquet(f)
        if max_rows_per_file is not None:
            df = df.head(max_rows_per_file)
        frames.append(df)

    if not frames:
        return pd.DataFrame()

    df = pd.concat(frames, ignore_index=True)

    if 0.0 < sample_frac < 1.0:
        df = df.sample(frac=sample_frac, random_state=42).reset_index(drop=True)

    return df


def preprocess(
    df: pd.DataFrame,
    label_column: str | None = None,
    feature_columns: list[str] | None = None,
    max_rows: int | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str], object]:
    """
    Preprocess a raw flow DataFrame into feature matrix and labels.

    Wrapper around :func:`load_csv` that accepts a DataFrame instead of a
    file path. Converts the DataFrame to CSV in memory and loads it.

    Parameters
    ----------
    df : pd.DataFrame
        Raw flow data with canonical column names.
    label_column : str | None
        Name of the label column. Auto-detected if None.
    feature_columns : list[str] | None
        Feature columns to use. All non-label columns if None.
    max_rows : int | None
        Maximum rows to use.

    Returns
    -------
    X : np.ndarray
        Feature matrix.
    y : np.ndarray
        Binary labels (1 = DDoS, 0 = BENIGN).
    feature_names : list[str]
        Feature column names.
    le : object
        Placeholder label encoder (None, kept for API compatibility).
    """
    import io
    import csv

    buf = io.StringIO()
    df.to_csv(buf, index=False)
    buf.seek(0)

    reader = csv.reader(buf)
    header = next(reader, None)
    if header is None:
        raise ValueError("Empty DataFrame")

    norm_header = [map_column(h) for h in header]

    if label_column is None:
        for cand in ("label", "class", "attack_type"):
            if cand in norm_header:
                label_column = cand
                break
    label_idx = norm_header.index(label_column) if label_column in norm_header else -1

    if feature_columns is not None:
        feat_idx = [norm_header.index(fc) for fc in feature_columns if fc in norm_header]
        feature_names = [norm_header[i] for i in feat_idx]
    else:
        feat_idx, feature_names = [], []
        for i, name in enumerate(norm_header):
            if i == label_idx:
                continue
            feat_idx.append(i)
            feature_names.append(name)

    rows, labels = [], []
    for row in reader:
        if max_rows is not None and len(rows) >= max_rows:
            break
        if len(row) != len(header):
            continue
        rows.append([clean_value(row[i]) for i in feat_idx])
        if label_idx >= 0:
            labels.append(1 if is_ddos_label(row[label_idx]) else 0)
        else:
            labels.append(0)

    X = np.array(rows, dtype=float) if rows else np.zeros((0, len(feature_names)))
    y = np.array(labels, dtype=int) if labels else np.zeros(X.shape[0], dtype=int)
    return X, y, feature_names, None


def normalise_column_name(name: str) -> str:
    """Lowercase, strip, replace spaces/slashes/dashes with underscores."""
    name = name.strip().lower()
    name = name.replace(" ", "_").replace("/", "_").replace("-", "_")
    name = name.replace("(", "").replace(")", "").replace("[", "").replace("]", "")
    while "__" in name:
        name = name.replace("__", "_")
    return name.strip("_")


def map_column(name: str) -> str:
    """Map a raw column name to its canonical form, or return normalised name."""
    norm = normalise_column_name(name)
    return COL_ALIASES.get(norm, norm)


def is_ddos_label(raw) -> bool:
    """Return True if a raw label cell indicates DDoS/attack.

    Treats every non-benign label as an attack. CIC-DDoS2019 labels like
    'DDoS', 'Portscan', 'Brute Force', 'Web Attack', etc. are all attacks.
    Only explicitly benign labels are treated as non-attacks.
    """
    if raw is None:
        return False
    cell = str(raw).strip().lower()
    # Explicitly benign values are not attacks
    if cell in ("benign", "normal", "0", "false", "n", "no", "-", ""):
        return False
    # Everything else is treated as an attack
    return True


def get_binary_labels(y) -> np.ndarray:
    """Convert multi-class labels to binary (1 = DDoS/attack, 0 = BENIGN).

    Works on label arrays of strings or integers. Anything that is not
    explicitly benign is treated as an attack.
    """
    if isinstance(y, np.ndarray):
        return np.array([1 if is_ddos_label(v) else 0 for v in y], dtype=int)
    return np.array([1 if is_ddos_label(v) else 0 for v in y], dtype=int)


def coerce_similarhttp(raw) -> float:
    """Coerce SimilarHTTP column to a numeric score in [0, 1]."""
    if raw is None or str(raw).strip() == "":
        return 0.0
    cell = str(raw).strip().lower()
    if cell in ("similar", "sim", "yes", "1", "true"):
        return 1.0
    if cell in ("not similar", "nonsimilar", "no", "0", "false"):
        return 0.0
    try:
        return float(cell)
    except ValueError:
        return 0.0


def clean_value(raw) -> float:
    """Coerce a cell to float, handling Infinity/NaN/empty."""
    if raw is None:
        return 0.0
    cell = str(raw).strip()
    if cell == "" or cell.lower() in ("nan", "na", "null", "none"):
        return 0.0
    if cell.lower() in ("inf", "infinity", "+inf", "-inf"):
        return 1e9
    try:
        val = float(cell)
        if math.isinf(val):
            return 1e9 if val > 0 else -1e9
        if math.isnan(val):
            return 0.0
        return val
    except ValueError:
        return 0.0


def load_csv(
    path: str | Path,
    label_column: Optional[str] = None,
    feature_columns: Optional[list[str]] = None,
    max_rows: Optional[int] = None,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Load a CSV flow file into numpy arrays.

    Returns
    -------
    X : np.ndarray, shape (n_samples, n_features)
    y : np.ndarray, shape (n_samples,) — binary labels (1 = DDoS, 0 = BENIGN)
    feature_names : list[str]
    """
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if header is None:
            raise ValueError(f"Empty CSV: {path}")

        norm_header = [map_column(h) for h in header]

        if label_column is None:
            for cand in ("label", "class", "attack_type"):
                if cand in norm_header:
                    label_column = cand
                    break
        label_idx = norm_header.index(label_column) if label_column in norm_header else -1

        if feature_columns is not None:
            feat_idx = [norm_header.index(fc) for fc in feature_columns if fc in norm_header]
            feature_names = [norm_header[i] for i in feat_idx]
        else:
            feat_idx, feature_names = [], []
            for i, name in enumerate(norm_header):
                if i == label_idx:
                    continue
                feat_idx.append(i)
                feature_names.append(name)

        rows, labels = [], []
        for row in reader:
            if max_rows is not None and len(rows) >= max_rows:
                break
            if len(row) != len(header):
                continue
            rows.append([clean_value(row[i]) for i in feat_idx])
            if label_idx >= 0:
                labels.append(1 if is_ddos_label(row[label_idx]) else 0)
            else:
                labels.append(0)

    X = np.array(rows, dtype=float) if rows else np.zeros((0, len(feature_names)))
    y = np.array(labels, dtype=int) if labels else np.zeros(X.shape[0], dtype=int)
    return X, y, feature_names


def normalise_minmax(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Min-max normalise X to [0, 1] per feature. Returns (Xn, mins, maxs)."""
    mins = X.min(axis=0)
    maxs = X.max(axis=0)
    range_ = np.where(maxs - mins == 0, 1.0, maxs - mins)
    return (X - mins) / range_, mins, maxs


def standardise(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Standardise X to zero mean, unit variance per feature. Returns (Xs, means, stds)."""
    means = X.mean(axis=0)
    stds = X.std(axis=0)
    stds = np.where(stds == 0, 1.0, stds)
    return (X - means) / stds, means, stds


def split_train_test(
    X: np.ndarray, y: np.ndarray, test_ratio: float = 0.2, seed: int = 42
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Chronological split — first (1-test_ratio) for train, rest for test."""
    n = X.shape[0]
    n_train = int(n * (1.0 - test_ratio))
    return X[:n_train], X[n_train:], y[:n_train], y[n_train:]


__all__ = [
    "COL_ALIASES", "DDOS_FAMILIES", "normalise_column_name", "map_column",
    "is_ddos_label", "coerce_similarhttp", "clean_value", "load_csv",
    "normalise_minmax", "standardise", "split_train_test",
]


# ── Names used by experiments/streaming.py and run_experiment.py ────────────
_PANDAS_NAMES = ("load_cic_ddos2019", "preprocess", "get_binary_labels",
                 "select_features", "FEATURE_COLS", "DDOS_CORE_FEATURES")


def __getattr__(name):
    """Load the pandas-based pipeline only when one of its names is asked for."""
    if name in _PANDAS_NAMES:
        from ids.data import pipeline_compat
        return getattr(pipeline_compat, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

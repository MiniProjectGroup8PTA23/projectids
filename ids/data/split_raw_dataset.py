"""Split the large raw CIC-DDoS2019 CSV dataset into multiple manageable versioned shards.

This script reads the raw 18 CSV files (28.9 GB total) in bounded slices, normalizes
column names, drops non-feature metadata, and saves clean, high-performance Parquet
version files (e.g. version_1.parquet, version_2.parquet, ...).

Each version contains an equal, balanced sample from all 18 attack types and benign traffic,
making them fast to load, RAM-safe, and ideal for incremental multi-phase online learning.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
try:
    import pandas as pd
except ImportError:
    pd = None
from ids.data.preprocess import FEATURE_COLS, _COL_ALIASES, _META_COLS


def _require_pandas() -> None:
    if pd is None:
        raise ImportError(
            "pandas is not installed. Install it to use split_raw_dataset.py."
        )


def split_raw_dataset(
    raw_dir: str | Path = 'ids/data/real_csv',
    output_dir: str | Path = 'ids/data/manageable_versions',
    n_versions: int = 4,
    rows_per_file_per_version: int = 35000,
) -> list[Path]:
    """Extract and split raw CSVs into multiple manageable Parquet versions.

    Args:
        raw_dir: Directory containing raw CSV files (e.g. 01-12/ and 03-11/ subfolders).
        output_dir: Destination directory for generated version files.
        n_versions: Number of manageable versions to create (default 4).
        rows_per_file_per_version: Number of rows to slice per file per version (default 35k).

    Returns:
        List of Paths to the generated versioned Parquet files.
    """
    _require_pandas()
    raw_path = Path(raw_dir)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    csv_files = sorted(raw_path.rglob('*.csv'))
    # Exclude synthetic files if any
    csv_files = [f for f in csv_files if 'synthetic' not in f.name.lower()]

    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {raw_dir}")

    print("=" * 70)
    print("SPLITTING RAW CIC-DDoS2019 DATASET INTO MANAGEABLE VERSIONS")
    print("=" * 70)
    print(f"Source: {raw_path} ({len(csv_files)} files)")
    print(f"Target: {out_path}")
    print(f"Configuration: {n_versions} versions, {rows_per_file_per_version:,} rows/file/version")
    expected_per_version = len(csv_files) * rows_per_file_per_version
    print(f"Expected ~{expected_per_version:,} flows per version (~{expected_per_version * n_versions:,} total)")
    print("-" * 70)

    keep_features = set(FEATURE_COLS) | {'Label'}
    generated_files: list[Path] = []
    metadata = {}

    for v_idx in range(n_versions):
        v_num = v_idx + 1
        v_name = f"version_{v_num}.parquet"
        v_file = out_path / v_name
        skip = v_idx * rows_per_file_per_version

        print(f"\n[Version {v_num}/{n_versions}] Slicing rows {skip:,} to {skip + rows_per_file_per_version:,} from each file...")
        t0 = time.time()
        dfs = []

        for f in csv_files:
            try:
                # Read specific slice
                if skip == 0:
                    df = pd.read_csv(f, nrows=rows_per_file_per_version, low_memory=False)
                else:
                    # Skip previous rows (header is row 0, so skiprows=1..skip)
                    # We pass header names from the first row to preserve column names
                    header_df = pd.read_csv(f, nrows=0)
                    df = pd.read_csv(
                        f,
                        skiprows=range(1, skip + 1),
                        nrows=rows_per_file_per_version,
                        header=0,
                        names=header_df.columns,
                        low_memory=False
                    )

                # Clean column whitespace and aliases
                df.columns = df.columns.str.strip()
                df = df.rename(columns=_COL_ALIASES)

                # Drop metadata columns
                drop = [c for c in df.columns if c in _META_COLS]
                if drop:
                    df = df.drop(columns=drop)

                # Keep known features + label
                present = [c for c in df.columns if c in keep_features]
                df = df[present]

                # Drop infinities and empty columns
                df = df.replace([np.inf, -np.inf], np.nan)
                df = df.dropna(axis=1, how='all')

                if not df.empty:
                    dfs.append(df)
            except Exception as e:
                print(f"  Warning on {f.name}: {e}")

        if not dfs:
            print(f"  Warning: No rows could be read for Version {v_num}. Skipping.")
            continue

        v_df = pd.concat(dfs, ignore_index=True)
        del dfs

        # Coerce numeric feature columns to float64, converting any corrupted strings to NaN
        feat_cols = [c for c in v_df.columns if c != 'Label']
        v_df[feat_cols] = v_df[feat_cols].apply(pd.to_numeric, errors='coerce')

        # Drop rows with NaN
        v_df = v_df.dropna(subset=feat_cols + (['Label'] if 'Label' in v_df.columns else []))
        v_df = v_df.reset_index(drop=True)

        # Save to Parquet
        v_df.to_parquet(v_file, index=False)
        elapsed = time.time() - t0
        size_mb = v_file.stat().st_size / (1024 * 1024)

        labels = sorted(v_df['Label'].unique().tolist())
        benign_count = int((v_df['Label'].astype(str).str.upper() == 'BENIGN').sum())
        attack_count = len(v_df) - benign_count

        print(f"  -> Saved {v_name}: {len(v_df):,} flows ({size_mb:.2f} MB) in {elapsed:.2f}s")
        print(f"     Classes ({len(labels)}): {benign_count:,} benign / {attack_count:,} attack flows")

        metadata[f"version_{v_num}"] = {
            'file': v_name,
            'rows': len(v_df),
            'size_mb': round(size_mb, 2),
            'n_classes': len(labels),
            'classes': labels,
            'benign_flows': benign_count,
            'attack_flows': attack_count,
            'elapsed_sec': round(elapsed, 2),
        }
        generated_files.append(v_file)

    # Save summary metadata
    with open(out_path / 'metadata.json', 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2)

    print("\n" + "=" * 70)
    print("SPLITTING COMPLETE!")
    print(f"Generated {len(generated_files)} manageable versions in: {out_path}")
    print("=" * 70)
    return generated_files


if __name__ == '__main__':
    split_raw_dataset()

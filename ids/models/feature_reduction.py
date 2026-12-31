"""
Module 3: Feature reduction using mutual information (numpy-only).
Group 4 | DDoS-Specific Online IDS with Explainable Concept Drift
Member: Kartik Anil (PTA23CC036)

Pure NumPy mutual-information feature selection — no sklearn dependency.
"""

from __future__ import annotations

import math
import pickle
from pathlib import Path
from typing import Optional

import numpy as np


def _mutual_information(X: np.ndarray, y: np.ndarray, n_bins: int = 10) -> np.ndarray:
    """
    Estimate mutual information between each feature and the binary label
    using histogram binning (no sklearn dependency).
    """
    n_features = X.shape[1]
    mi = np.zeros(n_features)
    y_unique = np.unique(y)
    if len(y_unique) < 2:
        return mi

    for j in range(n_features):
        x_col = X[:, j]
        x_min, x_max = x_col.min(), x_col.max()
        if x_max == x_min:
            continue
        x_bins = np.digitize(x_col, np.linspace(x_min, x_max, n_bins + 1)[1:-1])

        # Joint histogram p(x, y)
        joint = np.zeros((n_bins, len(y_unique)))
        for i, y_val in enumerate(y_unique):
            mask = y == y_val
            if mask.any():
                counts = np.bincount(x_bins[mask], minlength=n_bins)
                joint[:, i] = counts

        joint = joint / joint.sum()
        px = joint.sum(axis=1, keepdims=True)
        py = joint.sum(axis=0, keepdims=True)
        px_py = px @ py
        # MI = sum p(x,y) * log(p(x,y) / (p(x)*p(y)))
        with np.errstate(divide="ignore", invalid="ignore"):
            mi_j = np.where(
                joint > 0,
                joint * np.log(joint / np.maximum(px_py, 1e-12)),
                0.0,
            )
        mi[j] = mi_j.sum()
    return mi


class FeatureReducer:
    """
    Feature selection using mutual information (numpy-only replacement
    for ExtraTrees-based selection).
    """

    def __init__(self, n_features: int = 20):
        self.n_features = n_features
        self.selected_indices: list[int] | None = None
        self.selected_names: list[str] | None = None
        self.importances: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray,
            feature_names: list[str] | None = None) -> "FeatureReducer":
        """Compute mutual information per feature and select top-n."""
        self.importances = _mutual_information(X, y)
        n_sel = min(self.n_features, X.shape[1])
        self.selected_indices = list(
            np.argsort(self.importances)[-n_sel:][::-1]
        )
        if feature_names is not None:
            self.selected_names = [feature_names[i] for i in self.selected_indices]
        else:
            self.selected_names = [f"f{i}" for i in self.selected_indices]
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.selected_indices is None:
            raise RuntimeError("FeatureReducer not fitted")
        return X[:, self.selected_indices]

    def fit_transform(self, X: np.ndarray, y: np.ndarray,
                      feature_names: list[str] | None = None) -> np.ndarray:
        self.fit(X, y, feature_names)
        return self.transform(X)

    def save(self, path: str) -> None:
        """Cache fitted reducer to disk."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: str) -> "FeatureReducer":
        """Load cached reducer from disk."""
        with open(path, 'rb') as f:
            return pickle.load(f)

    @classmethod
    def load_or_fit(cls, cache_path: str, X: np.ndarray, y: np.ndarray,
                    feature_names: list[str] | None = None,
                    n_features: int = 20) -> "FeatureReducer":
        """Return a cached reducer if one exists, otherwise fit and cache."""
        p = Path(cache_path)
        if p.exists():
            try:
                obj = cls.load(cache_path)
                if (obj.n_features == n_features
                        and len(obj.importances) == X.shape[1]
                        and (feature_names is None
                             or obj.selected_names ==
                             [feature_names[i] for i in obj.selected_indices])):
                    print(f'  [cache] FeatureReducer loaded from {cache_path}')
                    return obj
            except Exception:
                pass  # corrupted cache: refit
        reducer = cls(n_features=n_features)
        reducer.fit(X, y, feature_names)
        reducer.save(cache_path)
        print(f'  [cache] FeatureReducer saved to {cache_path}')
        return reducer


__all__ = ["FeatureReducer", "_mutual_information"]

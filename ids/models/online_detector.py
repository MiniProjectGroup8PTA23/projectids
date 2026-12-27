"""
Module 3 — Online Machine Learning Detector (numpy-only)
Group 4 | DDoS-Specific Online IDS with Explainable Concept Drift
Member: Kartik Anil (PTA23CC036)

NumPy-based incremental SGD logistic regression with standardisation.
No river/sklearn dependency. Keeps the same API as the original
River-based OnlineDDoSDetector.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Optional

import numpy as np


class OnlineDDoSDetector:
    """
    Online logistic regression classifier trained with incremental SGD.

    Supports partial_fit style updates (learn_one / learn_batch) so the
    model adapts to streaming traffic without full retraining.
    """

    def __init__(self, n_features: int, learning_rate: float = 0.01,
                 feature_subset: Optional[list[int]] = None):
        self.n_features = n_features
        self.feature_subset = feature_subset
        self.learning_rate = learning_rate
        self.weights = np.zeros(n_features)
        self.bias = 0.0
        self.x_mean = np.zeros(n_features)
        self.x_std = np.ones(n_features)
        self.n_samples_seen = 0
        self.n_resets = 0
        self.is_fitted = False

    def _select(self, X: np.ndarray) -> np.ndarray:
        if self.feature_subset is not None:
            return X[:, self.feature_subset]
        return X

    def _standardise(self, X: np.ndarray, fit: bool = False) -> np.ndarray:
        if fit:
            self.x_mean = X.mean(axis=0)
            self.x_std = X.std(axis=0)
            self.x_std = np.where(self.x_std == 0, 1.0, self.x_std)
        return (X - self.x_mean) / self.x_std

    def _sigmoid(self, z: np.ndarray) -> np.ndarray:
        z = np.clip(z, -500, 500)
        return 1.0 / (1.0 + np.exp(-z))

    def _predict_proba(self, X: np.ndarray) -> np.ndarray:
        z = X @ self.weights + self.bias
        return self._sigmoid(z)

    def predict_one(self, x: np.ndarray) -> int:
        """Predict label for a single sample."""
        x_sel = self._select(x.reshape(1, -1))
        if not self.is_fitted:
            return 0
        proba = self._predict_proba(self._standardise(x_sel))[0]
        return int(proba >= 0.5)

    def predict_proba_one(self, x: np.ndarray) -> dict:
        """Predict probability for a single sample."""
        x_sel = self._select(x.reshape(1, -1))
        if not self.is_fitted:
            return {0: 0.5, 1: 0.5}
        proba = float(self._predict_proba(self._standardise(x_sel))[0])
        return {0: 1.0 - proba, 1: proba}

    def learn_one(self, x: np.ndarray, y: int):
        """Incremental learning on a single sample (SGD step)."""
        x_sel = self._select(x.reshape(1, -1))
        if not self.is_fitted:
            self._standardise(x_sel, fit=True)
        x_std = self._standardise(x_sel)
        y = int(y)
        proba = self._predict_proba(x_std)[0]
        error = proba - y
        self.weights -= self.learning_rate * error * x_std[0]
        self.bias -= self.learning_rate * error
        self.n_samples_seen += 1
        self.is_fitted = True

    def learn_batch(self, X: np.ndarray, y: np.ndarray):
        """Batch learning (for initial training or adaptation)."""
        X_sel = self._select(X)
        if not self.is_fitted:
            self._standardise(X_sel, fit=True)
            self.is_fitted = True
        X_std = self._standardise(X_sel)
        n = len(X_std)
        for i in range(n):
            x = X_std[i].reshape(1, -1)
            yi = int(y[i])
            proba = self._predict_proba(x)[0]
            error = proba - yi
            self.weights -= self.learning_rate * error * x[0]
            self.bias -= self.learning_rate * error
            self.n_samples_seen += 1

    def reset(self):
        """Reset model for full reinitialization after confirmed drift."""
        self.weights = np.zeros(self.n_features)
        self.bias = 0.0
        self.x_mean = np.zeros(self.n_features)
        self.x_std = np.ones(self.n_features)
        self.is_fitted = False
        self.n_resets += 1

    def save(self, path: str) -> None:
        """Persist model state to a pickle file."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: str) -> "OnlineDDoSDetector":
        """Restore model state from a pickle file."""
        with open(path, "rb") as f:
            return pickle.load(f)


__all__ = ["OnlineDDoSDetector"]

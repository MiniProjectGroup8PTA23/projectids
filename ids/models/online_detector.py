"""
Online DDoS detection model with incremental learning and feature reduction.
"""
import pickle
from pathlib import Path

import numpy as np
from river import linear_model, preprocessing, metrics, optim

# Re-exported so that `from ids.models.online_detector import FeatureReducer`
# (used by the streaming and experiment scripts) keeps working.
from ids.models.feature_reduction import FeatureReducer


__all__ = ['OnlineDDoSDetector', 'FeatureReducer']


class OnlineDDoSDetector:
    """Online classifier for DDoS detection using River.
    
    Supports incremental learning (partial_fit) for adaptation after drift.
    """
    
    def __init__(self, n_features: int, learning_rate: float = 0.01,
                 feature_subset: list = None):
        self.n_features = n_features
        self.feature_subset = feature_subset
        self.learning_rate = learning_rate
        self._build()
        self.is_fitted = False
        self.n_samples_seen = 0
        self.n_resets = 0

    def _build(self):
        self.model = preprocessing.StandardScaler() | linear_model.LogisticRegression(
            optimizer=optim.SGD(lr=self.learning_rate)
        )
        
    def _select(self, X: np.ndarray) -> np.ndarray:
        if self.feature_subset is not None:
            return X[:, self.feature_subset]
        return X
    
    def predict_one(self, x: np.ndarray) -> int:
        """Predict label for a single sample."""
        x_sel = self._select(x.reshape(1, -1))
        if not self.is_fitted:
            return 0
        return int(self.model.predict_one(dict(enumerate(x_sel[0]))))
    
    def predict_proba_one(self, x: np.ndarray) -> dict:
        """Predict probability for a single sample."""
        x_sel = self._select(x.reshape(1, -1))
        if not self.is_fitted:
            return {0: 0.5, 1: 0.5}
        return self.model.predict_proba_one(dict(enumerate(x_sel[0])))
    
    def learn_one(self, x: np.ndarray, y: int):
        """Incremental learning on a single sample."""
        x_sel = self._select(x.reshape(1, -1))
        self.model.learn_one(dict(enumerate(x_sel[0])), int(y))
        self.is_fitted = True
        self.n_samples_seen += 1
    
    def learn_batch(self, X: np.ndarray, y: np.ndarray):
        """Batch learning (for initial training or adaptation)."""
        X_sel = self._select(X)
        for i in range(len(X_sel)):
            self.model.learn_one(dict(enumerate(X_sel[i])), int(y[i]))
        self.is_fitted = True
        self.n_samples_seen += len(X_sel)
    
    def reset(self):
        """Reset model (for full reinitialization after confirmed drift)."""
        self._build()
        self.is_fitted = False
        self.n_resets += 1

    def save(self, path: str) -> None:
        """Persist model state to a pickle file."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: str) -> 'OnlineDDoSDetector':
        """Restore model state from a pickle file."""
        with open(path, 'rb') as f:
            return pickle.load(f)

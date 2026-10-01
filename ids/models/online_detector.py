"""
Online DDoS detection model with incremental learning and feature reduction.
"""
import pickle
from pathlib import Path

import numpy as np
from river import linear_model, preprocessing, metrics, optim
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_selection import mutual_info_classif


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


class FeatureReducer:
    """Feature selection using Extra Trees importance (Kayambu et al. method)."""
    
    def __init__(self, n_features: int = 20):
        self.n_features = n_features
        self.selected_indices = None
        self.selected_names = None
        self.importances = None
        
    def fit(self, X: np.ndarray, y: np.ndarray, feature_names: list = None):
        """Fit Extra Trees and select top-n features."""
        clf = ExtraTreesClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        clf.fit(X, y)
        self.importances = clf.feature_importances_
        
        # Select top-n
        self.selected_indices = np.argsort(self.importances)[-self.n_features:][::-1]
        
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
                      feature_names: list = None) -> np.ndarray:
        self.fit(X, y, feature_names)
        return self.transform(X)

    def save(self, path: str) -> None:
        """Cache fitted reducer to disk."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: str) -> 'FeatureReducer':
        """Load cached reducer from disk."""
        with open(path, 'rb') as f:
            return pickle.load(f)

    @classmethod
    def load_or_fit(cls, cache_path: str, X: np.ndarray, y: np.ndarray,
                    feature_names: list = None,
                    n_features: int = 20) -> 'FeatureReducer':
        """Return a cached reducer if one exists, otherwise fit and cache.

        Avoids re-running the expensive ExtraTreesClassifier on every startup.
        The cache is keyed only on the file path; delete the file to force a
        fresh fit.
        """
        p = Path(cache_path)
        if p.exists():
            try:
                obj = cls.load(cache_path)
                print(f'  [cache] FeatureReducer loaded from {cache_path}')
                return obj
            except Exception:
                pass  # corrupted cache — refit
        reducer = cls(n_features=n_features)
        reducer.fit(X, y, feature_names)
        reducer.save(cache_path)
        print(f'  [cache] FeatureReducer saved to {cache_path}')
        return reducer

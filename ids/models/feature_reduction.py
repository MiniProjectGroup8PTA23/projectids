"""
Module 3: DDoS feature reduction with Extra Trees (Kayambu et al.), cached to disk.
"""
import pickle
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier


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
        """Return the cached reducer if it matches this request, else fit and cache.

        The cache is refitted when the number of features, the number of input
        columns or the column names differ from the ones it was fitted on.
        Delete the file to force a refit on new data with the same columns.
        """
        p = Path(cache_path)
        if p.exists():
            try:
                obj = cls.load(cache_path)
                if (obj.n_features == n_features
                        and len(obj.importances) == X.shape[1]
                        and (feature_names is None or obj.selected_names ==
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

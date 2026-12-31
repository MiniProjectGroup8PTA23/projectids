"""
Experiment runner: online DDoS detection with drift-aware adaptation.
Ties together preprocessing, feature reduction, drift detection, and
confirmation-gated adaptation into a runnable pipeline.
"""
import numpy as np
try:
    import pandas as pd
except ImportError:
    pd = None
from pathlib import Path
try:
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
except ImportError:
    accuracy_score = precision_score = recall_score = f1_score = roc_auc_score = None
try:
    from sklearn.model_selection import train_test_split
except ImportError:
    train_test_split = None
import time
import json
from collections import defaultdict

from ids.data.preprocess import load_cic_ddos2019, preprocess, get_binary_labels, DDOS_CORE_FEATURES

# Drift and model modules live on teammates' branches; import conditionally.
try:
    from ids.models.online_detector import OnlineDDoSDetector, FeatureReducer
except ImportError:
    OnlineDDoSDetector = FeatureReducer = None

try:
    from ids.drift.detectors import KSWINDriftDetector, DriftConfirmation, FeatureImportanceMonitor
except ImportError:
    KSWINDriftDetector = DriftConfirmation = FeatureImportanceMonitor = None


def _require_pandas() -> None:
    if pd is None:
        raise ImportError(
            "pandas is not installed. Install it to use run_experiment.py."
        )


def _require_model_modules() -> None:
    if OnlineDDoSDetector is None:
        raise ImportError(
            "ids.models.online_detector is not available on this branch. "
            "Checkout kartik-work (Module 3 - ML) to use the online detector."
        )


def _require_drift_modules() -> None:
    if KSWINDriftDetector is None:
        raise ImportError(
            "ids.drift.detectors is not available on this branch. "
            "Checkout abhinandh-work (Module 1 - Drift) to use drift detection."
        )


class OnlineIDSExperiment:
    """Main experiment: online DDoS IDS with drift monitoring and adaptation.
    
    Pipeline:
    1. Load and preprocess CIC-DDoS2019
    2. Feature reduction (Extra Trees top-K)
    3. Train initial model on first batch
    4. Stream remaining data, monitor drift (UME_CDD + KSWIN)
    5. Confirm drift (persistence check), adapt only on confirmed drift
    6. Evaluate: detection metrics, adaptation frequency, compute cost
    """
    
    def __init__(self, config: dict):
        self.config = config
        self.results = defaultdict(list)
        self.adaptations = []
        self.drift_alarms = []
        self.metrics_history = []
        
    def run(self):
        """Execute the full experiment."""
        _require_model_modules()
        _require_drift_modules()
        _require_pandas()
        print("=" * 70)
        print("ONLINE DDoS IDS EXPERIMENT")
        print("=" * 70)
        
        # 1. Load data
        print("\n[1/6] Loading CIC-DDoS2019...")
        data_dir = self.config.get('data_dir', 'ids/data')
        df = load_cic_ddos2019(
            data_dir,
            sample_frac=self.config.get('sample_frac', 0.1),
            max_rows_per_file=self.config.get('max_rows_per_file', None),
        )
        print(f"  Loaded {len(df):,} samples, {df.shape[1]-1} features")
        
        # 2. Preprocess
        print("\n[2/6] Preprocessing...")
        X, y, scaler, le = preprocess(df)
        y_bin = get_binary_labels(y)
        feature_names = [c for c in df.columns if c != 'Label']
        print(f"  Features: {X.shape[1]}, Classes: {len(le.classes_)}")

        # 3. Split into initial training + stream (chronological, no shuffle,
        #    so the 30% warmup prefix trains and the 70% tail streams in order)
        split_idx = int(len(X) * 0.3)

        # 4. Feature reduction on TRAINING DATA ONLY (no future leakage)
        print(f"\n[3/6] Feature reduction (top-{self.config['n_features']})...")
        reducer = FeatureReducer(n_features=self.config['n_features'])
        X_red = reducer.fit_transform(X[:split_idx], y_bin[:split_idx], feature_names)
        print(f"  Selected: {reducer.selected_names}")

        # Apply the same reduction to the stream (transform only, no refit)
        X_stream_all = reducer.transform(X[split_idx:])

        # 4b. Split reduced data into train + stream
        X_train, X_stream = X_red, X_stream_all
        y_train, y_stream = y_bin[:split_idx], y_bin[split_idx:]
        
        # 5. Initial training
        print("\n[4/6] Initial model training...")
        detector = OnlineDDoSDetector(
            n_features=self.config['n_features'],
            learning_rate=self.config.get('lr', 0.01)
        )
        t0 = time.time()
        detector.learn_batch(X_train, y_train)
        train_time = time.time() - t0
        print(f"  Trained on {len(X_train)} samples in {train_time:.3f}s")
        
        # 6. Stream with drift monitoring
        print("\n[5/6] Streaming with drift monitoring...")
        kswin = KSWINDriftDetector(
            n_features=self.config['n_features'],
            alpha=self.config.get('kswin_alpha', 0.005),
            window_size=self.config.get('window_size', 1000),
            stat_size=self.config.get('stat_size', 30)
        )
        confirmer = DriftConfirmation(
            persistence_threshold=self.config.get('persistence', 3),
            cooldown_batches=self.config.get('cooldown', 5)
        )
        fim = FeatureImportanceMonitor(
            n_features=self.config['n_features'],
            window_size=self.config.get('window_size', 1000)
        )
        
        batch_size = self.config.get('batch_size', 1000)
        n_batches = len(X_stream) // batch_size
        
        y_true_all = []
        y_pred_all = []
        y_prob_all = []
        batch_times = []
        
        for b in range(n_batches):
            start = b * batch_size
            end = start + batch_size
            X_batch = X_stream[start:end]
            y_batch = y_stream[start:end]
            
            t0 = time.time()
            
            # Predict
            y_pred = np.array([detector.predict_one(x) for x in X_batch])
            y_prob = np.array([detector.predict_proba_one(x).get(1, 0.0)
                               for x in X_batch])
            
            # Compute feature importance profile using predictions (not true labels)
            # so drift detection works unsupervised in production.
            profile = self._compute_profile(X_batch, y_pred, detector)
            
            # Update drift detectors
            drift_result = kswin.update(profile)
            
            # Confirm drift
            confirmed = confirmer.update(drift_result['drift_detected'])
            
            # Adapt only on confirmed drift; otherwise passive monitoring only.
            if confirmed:
                self.adaptations.append({
                    'batch': b,
                    'drift_features': drift_result['drift_features'],
                    'profile_distance': drift_result['profile_distance']
                })
                detector.reset()
                detector.learn_batch(X_batch, y_batch)
            # No learn_batch when not confirmed — avoids unnecessary retraining
            
            batch_time = time.time() - t0
            batch_times.append(batch_time)
            
            y_true_all.extend(y_batch)
            y_pred_all.extend(y_pred)
            y_prob_all.extend(y_prob)
            
            if drift_result['drift_detected']:
                self.drift_alarms.append(b)
            
            if (b + 1) % 10 == 0:
                acc = accuracy_score(y_true_all, y_pred_all)
                print(f"  Batch {b+1}/{n_batches}: acc={acc:.4f}, "
                      f"drift_alarms={len(self.drift_alarms)}, "
                      f"adaptations={len(self.adaptations)}")
        
        # 7. Final evaluation
        print("\n[6/6] Final evaluation...")
        y_true_arr = np.array(y_true_all)
        y_pred_arr = np.array(y_pred_all)
        y_prob_arr = np.array(y_prob_all)
        
        final_metrics = {
            'accuracy': accuracy_score(y_true_arr, y_pred_arr),
            'precision': precision_score(y_true_arr, y_pred_arr, zero_division=0),
            'recall': recall_score(y_true_arr, y_pred_arr, zero_division=0),
            'f1': f1_score(y_true_arr, y_pred_arr, zero_division=0),
            'roc_auc': roc_auc_score(y_true_arr, y_prob_arr) if len(np.unique(y_true_arr)) > 1 else 0.5,
            'train_time': train_time,
            'mean_batch_time': np.mean(batch_times),
            'total_stream_time': sum(batch_times),
            'n_adaptations': len(self.adaptations),
            'n_drift_alarms': len(self.drift_alarms),
            'adaptation_reduction': 1.0 - (len(self.adaptations) / max(len(self.drift_alarms), 1)),
            'features_used': self.config['n_features'],
            'selected_features': reducer.selected_names
        }
        
        print(f"\n{'='*70}")
        print("RESULTS")
        print(f"{'='*70}")
        for k, v in final_metrics.items():
            if isinstance(v, float):
                print(f"  {k}: {v:.4f}")
            else:
                print(f"  {k}: {v}")
        
        self.results = final_metrics
        return final_metrics
    
    def _compute_profile(self, X, y, detector):
        """Compute feature importance profile using mean-shift sensitivity.
        
        UME_CDD hypothesis: distributional change first appears as shifts in
        feature importance. We track how much each feature's mean shifts
        relative to the running baseline, normalized to a profile.
        """
        n_feat = X.shape[1]
        if not hasattr(self, '_baseline_means'):
            self._baseline_means = X.mean(axis=0)
            self._baseline_stds = X.std(axis=0) + 1e-8
        
        current_means = X.mean(axis=0)
        # Sensitivity = how much each feature has shifted from baseline
        shifts = np.abs(current_means - self._baseline_means) / self._baseline_stds
        
        # Also add correlation with label for discriminative power
        for j in range(n_feat):
            if np.std(X[:, j]) > 0:
                shifts[j] += abs(np.corrcoef(X[:, j], y)[0, 1])
        
        s = shifts.sum()
        if s > 0:
            return shifts / s
        return np.ones(n_feat) / n_feat
    
    def save_results(self, path: str):
        """Save results to JSON."""
        with open(path, 'w') as f:
            json.dump(self.results, f, indent=2, default=str)
        print(f"\nResults saved to {path}")


def run_baseline_comparison(data_dir: str, sample_frac: float = 0.1,
                            max_rows_per_file: int = None):
    """Run baseline: same model without drift confirmation (adapts on every alarm)."""
    print("\n" + "=" * 70)
    print("BASELINE: No drift confirmation (adapt on every alarm)")
    print("=" * 70)
    
    config = {
        'data_dir': data_dir,
        'sample_frac': sample_frac,
        'max_rows_per_file': max_rows_per_file,
        'n_features': 20,
        'lr': 0.01,
        'batch_size': 1000,
        # KSWIN here receives one value per *batch* (not per row).
        # window_size and stat_size count batches, not rows.
        # With ~90 batches total, window=1000 would never fill.
        'window_size': 15,
        'stat_size': 4,
        'kswin_alpha': 0.05,
        'persistence': 1,  # No confirmation
        'cooldown': 0
    }

    exp = OnlineIDSExperiment(config)
    results = exp.run()
    return results


def run_proposed(data_dir: str, sample_frac: float = 0.1,
                 max_rows_per_file: int = None):
    """Run proposed: with drift confirmation (persistence-based)."""
    print("\n" + "=" * 70)
    print("PROPOSED: With drift confirmation (persistence-based)")
    print("=" * 70)

    config = {
        'data_dir': data_dir,
        'sample_frac': sample_frac,
        'max_rows_per_file': max_rows_per_file,
        'n_features': 20,
        'lr': 0.01,
        'batch_size': 1000,
        # KSWIN here receives one value per *batch* (not per row).
        'window_size': 15,
        'stat_size': 4,
        'kswin_alpha': 0.05,
        'persistence': 3,
        'cooldown': 5
    }

    exp = OnlineIDSExperiment(config)
    results = exp.run()
    return results


if __name__ == '__main__':
    import sys
    from pathlib import Path
    _root = Path(__file__).resolve().parents[2]
    if str(_root) not in sys.path:
        sys.path.insert(0, str(_root))

    data_dir = sys.argv[1] if len(sys.argv) > 1 else str(_root / 'ids' / 'data')
    sample_frac = float(sys.argv[2]) if len(sys.argv) > 2 else 0.1
    # Optional: max rows per file — use to avoid OOM on large raw CSVs.
    # e.g. python -m ids.experiments.run_experiment ids/data/real_csv 1.0 50000
    max_rows_per_file = int(sys.argv[3]) if len(sys.argv) > 3 else None

    # Run both
    baseline = run_baseline_comparison(data_dir, sample_frac, max_rows_per_file)
    proposed = run_proposed(data_dir, sample_frac, max_rows_per_file)
    
    # Compare
    print("\n" + "=" * 70)
    print("COMPARISON: Baseline vs Proposed")
    print("=" * 70)
    print(f"{'Metric':<30} {'Baseline':>12} {'Proposed':>12} {'Change':>12}")
    print("-" * 70)
    for key in ['accuracy', 'f1', 'n_adaptations', 'n_drift_alarms', 'adaptation_reduction']:
        b = baseline.get(key, 0)
        p = proposed.get(key, 0)
        if isinstance(b, float):
            print(f"{key:<30} {b:>12.4f} {p:>12.4f} {p-b:>+12.4f}")
        else:
            print(f"{key:<30} {b:>12} {p:>12} {p-b:>+12}")

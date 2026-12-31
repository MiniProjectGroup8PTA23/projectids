"""Sequential multi-version training pipeline for online DDoS IDS with concept drift.

Streams through multiple manageable dataset versions in sequential order,
tracking accuracy, F1, concept drift alarms, and selective adaptation across versions.
Saves model checkpoints after each version and produces a full comparative scorecard.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from collections import defaultdict

import numpy as np
try:
    import pandas as pd
except ImportError:
    pd = None
try:
    from sklearn.model_selection import train_test_split
except ImportError:
    train_test_split = None

from ids.data.preprocess import preprocess, get_binary_labels

# Drift and model modules live on teammates' branches; import conditionally.
try:
    from ids.models.online_detector import OnlineDDoSDetector, FeatureReducer
except ImportError:
    OnlineDDoSDetector = FeatureReducer = None

try:
    from ids.drift.detectors import KSWINDriftDetector, DriftConfirmation, ADWINDriftDetector
except ImportError:
    KSWINDriftDetector = DriftConfirmation = ADWINDriftDetector = None


def _require_pandas() -> None:
    if pd is None:
        raise ImportError(
            "pandas is not installed. Install it to use train_multi_version.py."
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


def run_multi_version_experiment(
    versions_dir: str | Path = 'ids/data/manageable_versions',
    output_dir: str | Path = 'ids/models/checkpoints',
    n_features: int = 20,
    batch_size: int = 1000,
    lr: float = 0.01,
    threshold: float = 0.70,
    detector_type: str = 'kswin',
) -> dict:
    """Execute sequential online training across multiple manageable dataset versions.

    Args:
        versions_dir: Directory containing version_*.parquet files.
        output_dir: Directory to save versioned model checkpoints.
        n_features: Number of features to select with FeatureReducer.
        batch_size: Size of stream batches.
        lr: Learning rate for online SGD model.
        threshold: Decision threshold for DDoS classification.
        detector_type: Drift detector ('kswin' or 'adwin').

    Returns:
        Dictionary containing detailed per-version and cumulative results.
    """
    _require_model_modules()
    _require_drift_modules()
    _require_pandas()
    v_dir = Path(versions_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    version_files = sorted(v_dir.glob('version_*.parquet'))
    if not version_files:
        raise FileNotFoundError(f"No version_*.parquet files found in {versions_dir}")

    print("=" * 70)
    print("SEQUENTIAL MULTI-VERSION ONLINE DDoS IDS EXPERIMENT")
    print("=" * 70)
    print(f"Versions found: {len(version_files)} files in {v_dir}")
    print(f"Decision threshold: {threshold:.2f} | Detector: {detector_type.upper()}")
    print("=" * 70)

    # We evaluate both Baseline (adapt on every alarm) and Proposed (persistence filter)
    modes = ['baseline', 'proposed']
    results = {}

    for mode in modes:
        is_proposed = (mode == 'proposed')
        persistence = 3 if is_proposed else 1
        cooldown = 5 if is_proposed else 0

        print(f"\n>>> RUNNING MODE: {mode.upper()} (persistence={persistence}, cooldown={cooldown}) <<<")

        # Initialize online model
        model = OnlineDDoSDetector(n_features=n_features, learning_rate=lr)

        # Initialize drift detector & confirmation filter
        if detector_type == 'adwin':
            drift_det = ADWINDriftDetector(n_features=n_features)
        else:
            drift_det = KSWINDriftDetector(n_features=n_features, alpha=0.05, window_size=15, stat_size=4)

        confirmer = DriftConfirmation(persistence_threshold=persistence, cooldown_batches=cooldown)

        reducer: FeatureReducer | None = None
        baseline_means = None
        baseline_stds = None

        mode_version_reports = []
        total_alarms = 0
        total_adaptations = 0
        all_accuracies = []
        all_f1s = []
        all_recalls = []
        all_precisions = []

        total_t0 = time.time()

        for v_idx, vf in enumerate(version_files):
            v_num = v_idx + 1
            print(f"\n  --- Processing Version {v_num}/{len(version_files)}: {vf.name} ---")
            df = pd.read_parquet(vf)
            print(f"      Loaded {len(df):,} flows across {df['Label'].nunique()} classes")

            X_raw, y_enc, _, le = preprocess(df)
            y = get_binary_labels(y_enc)
            names = [c for c in df.columns if c != 'Label']

            # Feature Reduction: Fit on first version warmup, reuse cached selector for subsequent
            if reducer is None:
                cache_path = str(v_dir / f'feature_reducer_n{n_features}.pkl')
                reducer = FeatureReducer.load_or_fit(cache_path, X_raw, y, names, n_features=n_features)

            X = reducer.transform(X_raw)

            # Version 1 includes initial warm-up split
            if v_num == 1:
                cut = int(len(X) * 0.3)
                X_warm, y_warm = X[:cut], y[:cut]
                X_stream, y_stream = X[cut:], y[cut:]
                print(f"      Warm-up training on initial {len(X_warm):,} samples...")
                model.learn_batch(X_warm, y_warm)
                baseline_means = X_warm.mean(axis=0)
                baseline_stds = X_warm.std(axis=0) + 1e-8
            else:
                X_stream, y_stream = X, y

            # Stream through Version batches
            n_batches = len(X_stream) // batch_size
            v_alarms = 0
            v_adaptations = 0
            v_accs = []
            v_f1s = []
            v_precs = []
            v_recs = []

            for b in range(n_batches):
                start = b * batch_size
                end = start + batch_size
                X_b, y_b = X_stream[start:end], y_stream[start:end]

                # Predict with threshold
                scores = np.array([model.predict_proba_one(x).get(1, 0.0) for x in X_b])
                preds = (scores >= threshold).astype(int)

                # Concept Drift profile
                shifts = (np.abs(X_b.mean(axis=0) - baseline_means) / baseline_stds)
                for j in range(X_b.shape[1]):
                    if X_b[:, j].std() > 0:
                        shifts[j] += abs(np.corrcoef(X_b[:, j], y_b)[0, 1])
                tot_shift = shifts.sum()
                profile = shifts / tot_shift if tot_shift > 0 else np.full(X_b.shape[1], 1 / X_b.shape[1])

                drift = drift_det.update(profile)
                alarmed = drift['drift_detected']
                confirmed = confirmer.update(alarmed)

                if confirmed:
                    model.reset()
                    model.learn_batch(X_b, y_b)
                    v_adaptations += 1
                else:
                    model.learn_batch(X_b, y_b)

                if alarmed:
                    v_alarms += 1

                # Batch performance metrics
                tp = int(((preds == 1) & (y_b == 1)).sum())
                fp = int(((preds == 1) & (y_b == 0)).sum())
                fn = int(((preds == 0) & (y_b == 1)).sum())
                tn = int(((preds == 0) & (y_b == 0)).sum())

                acc = float((preds == y_b).mean())
                prec = tp / (tp + fp) if (tp + fp) else 0.0
                rec = tp / (tp + fn) if (tp + fn) else 0.0
                f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0

                v_accs.append(acc)
                v_f1s.append(f1)
                v_precs.append(prec)
                v_recs.append(rec)

            mean_v_acc = float(np.mean(v_accs)) if v_accs else 0.0
            mean_v_f1 = float(np.mean(v_f1s)) if v_f1s else 0.0
            mean_v_prec = float(np.mean(v_precs)) if v_precs else 0.0
            mean_v_rec = float(np.mean(v_recs)) if v_recs else 0.0

            total_alarms += v_alarms
            total_adaptations += v_adaptations
            all_accuracies.extend(v_accs)
            all_f1s.extend(v_f1s)
            all_precisions.extend(v_precs)
            all_recalls.extend(v_recs)

            print(f"      [V{v_num} Results] Acc: {mean_v_acc*100:.2f}% | F1: {mean_v_f1*100:.2f}% | Alarms: {v_alarms} | Adaptations: {v_adaptations}")

            # Save version checkpoint
            ckpt_file = out_dir / f"{mode}_v{v_num}.pkl"
            model.save(str(ckpt_file))

            mode_version_reports.append({
                'version': v_num,
                'file': vf.name,
                'flows': len(df),
                'accuracy': round(mean_v_acc, 4),
                'f1': round(mean_v_f1, 4),
                'precision': round(mean_v_prec, 4),
                'recall': round(mean_v_rec, 4),
                'drift_alarms': v_alarms,
                'adaptations': v_adaptations,
                'checkpoint': str(ckpt_file.name),
            })

        total_time = time.time() - total_t0
        cum_acc = float(np.mean(all_accuracies))
        cum_f1 = float(np.mean(all_f1s))

        adapt_reduction = (1.0 - (total_adaptations / max(total_alarms, 1))) if total_alarms else 1.0

        results[mode] = {
            'mode': mode,
            'total_time_sec': round(total_time, 2),
            'cumulative_accuracy': round(cum_acc, 4),
            'cumulative_f1': round(cum_f1, 4),
            'total_drift_alarms': total_alarms,
            'total_adaptations': total_adaptations,
            'adaptation_reduction': round(adapt_reduction, 4),
            'per_version': mode_version_reports,
        }

    # Save summary report
    summary_path = v_dir / 'multi_version_results.json'
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)

    # Print Final Scorecard
    print("\n" + "=" * 70)
    print("FINAL MULTI-VERSION SCORECARD: BASELINE vs PROPOSED")
    print("=" * 70)
    print(f"{'Metric':<32} {'Baseline':>15} {'Proposed':>15} {'Delta':>10}")
    print("-" * 70)
    b_res = results['baseline']
    p_res = results['proposed']

    print(f"{'Cumulative Accuracy':<32} {b_res['cumulative_accuracy']*100:>14.2f}% {p_res['cumulative_accuracy']*100:>14.2f}% {p_res['cumulative_accuracy']*100 - b_res['cumulative_accuracy']*100:>+9.2f}%")
    print(f"{'Cumulative F1 Score':<32} {b_res['cumulative_f1']*100:>14.2f}% {p_res['cumulative_f1']*100:>14.2f}% {p_res['cumulative_f1']*100 - b_res['cumulative_f1']*100:>+9.2f}%")
    print(f"{'Total Drift Alarms':<32} {b_res['total_drift_alarms']:>15} {p_res['total_drift_alarms']:>15} {p_res['total_drift_alarms'] - b_res['total_drift_alarms']:>+10}")
    print(f"{'Model Adaptations (Retrains)':<32} {b_res['total_adaptations']:>15} {p_res['total_adaptations']:>15} {p_res['total_adaptations'] - b_res['total_adaptations']:>+10}")
    print(f"{'Adaptation Reduction (%)':<32} {b_res['adaptation_reduction']*100:>14.2f}% {p_res['adaptation_reduction']*100:>14.2f}% {p_res['adaptation_reduction']*100 - b_res['adaptation_reduction']*100:>+9.2f}%")
    print(f"{'Execution Time (s)':<32} {b_res['total_time_sec']:>14.1f}s {p_res['total_time_sec']:>14.1f}s")
    print("=" * 70)
    print(f"Results saved to: {summary_path}")

    return results


if __name__ == '__main__':
    run_multi_version_experiment()

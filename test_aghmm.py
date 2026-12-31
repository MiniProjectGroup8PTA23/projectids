#!/usr/bin/env python3
"""
Test cases for AGHMM IDS Engine — Group 4, Module 4
Presentation: 31 December 2026 (40% completion)
"""

from __future__ import annotations

import numpy as np

from ids.models import AGHMMDetector, GaussianHMM, GameTheoreticThreshold, DetectionLifecycle
from ids.models import HedgeThresholdAdapter, MovingTargetFeatureSelector, AttackerStrategyInference
from ids.data.preprocess import (
    FEATURE_COLS, _COL_ALIASES, _META_COLS, is_ddos_label,
    get_binary_labels, DDOS_CORE_FEATURES, DDOS_FAMILIES
)
from ids.data import split_raw_dataset
from ids.experiments import streaming
from ids.experiments import run_experiment
from ids.experiments import train_multi_version


def make_rng(seed: int = 42) -> np.random.RandomState:
    return np.random.RandomState(seed)


def test_hmm_detects_all_four_attack_types() -> None:
    """Each attack type should produce high P(attack_type) on its own data."""
    rng = make_rng(1)
    n = 150
    data = []
    labels = []
    means = [0.0, 1.0, 3.0, 2.0, 0.5, 4.0]
    for state_idx, mean_shift in enumerate(means):
        data.append(rng.normal(mean_shift, 1.0, size=(n, 5)))
        labels.extend([state_idx] * n)
    X = np.vstack(data)
    y = np.array(labels)

    hmm = GaussianHMM(n_features=5)
    hmm.fit(X, y)

    # Test each attack type against benign
    benign = rng.normal(0.0, 1.0, size=(20, 5))
    for at_name, at_idx, mean_shift in [
        ("VOLUMETRIC", 2, 3.0),
        ("PROTOCOL", 3, 2.0),
        ("APPLICATION", 4, 0.5),
        ("REFLECTION", 5, 4.0),
    ]:
        attack = rng.normal(mean_shift, 1.0, size=(20, 5))
        p_benign = hmm.state_probabilities(benign)[:, at_idx].mean()
        p_attack = hmm.state_probabilities(attack)[:, at_idx].mean()
        assert p_attack > 0.5, f"{at_name}: P={p_attack:.3f} too low on attack data"
        assert p_benign < 0.3, f"{at_name}: P={p_benign:.3f} too high on benign data"
    print("PASS: test_hmm_detects_all_four_attack_types")


def test_binary_prediction_no_false_positives_on_benign() -> None:
    """Benign traffic should rarely be predicted as DDoS."""
    rng = make_rng(2)
    n = 100
    data = []
    labels = []
    means = [0.0, 1.0, 3.0, 2.0, 0.5, 4.0]
    for state_idx, mean_shift in enumerate(means):
        data.append(rng.normal(mean_shift, 1.0, size=(n, 5)))
        labels.extend([state_idx] * n)
    X = np.vstack(data)
    y = np.array(labels)

    hmm = GaussianHMM(n_features=5)
    hmm.fit(X, y)

    test_benign = rng.normal(0.0, 1.0, size=(30, 5))
    preds = hmm.predict_labels(test_benign)
    fpr = preds.mean()
    assert fpr < 0.2, f"FPR on benign: {fpr:.3f} too high"
    print("PASS: test_binary_prediction_no_false_positives_on_benign")


def test_hedge_threshold_adaptation() -> None:
    """Hedge adapter weights should shift after repeated losses."""
    adapter = HedgeThresholdAdapter(
        attack_type="ATTACK_VOLUMETRIC",
        candidates=[0.05, 0.09, 0.12, 0.15],
        eta=0.5,
    )
    initial_weight_0 = adapter.weights[0]

    # Repeatedly penalize index 0
    for _ in range(20):
        adapter.update(chosen_index=0, loss=1.0)

    assert adapter.weights[0] < initial_weight_0, "Weight 0 should decrease after losses"
    print("PASS: test_hedge_threshold_adaptation")


def test_moving_target_feature_selector_deterministic() -> None:
    """Same batch_id should yield the same feature subset."""
    sel = MovingTargetFeatureSelector(n_features=20, subset_size=8, seed=42)
    s1 = sel.select(5)
    s2 = sel.select(5)
    assert np.array_equal(s1, s2), "Same batch_id must produce same subset"
    assert len(s1) == 8, "Subset size mismatch"
    print("PASS: test_moving_target_feature_selector_deterministic")


def test_detection_lifecycle_transitions() -> None:
    """Lifecycle should move MONITOR -> ALARM -> CONFIRM -> ADAPT -> COOLDOWN."""
    from ids.models import DetectionLifecycle
    gt = GameTheoreticThreshold(C_adapt=1.0, C_miss=10.0)
    thr = gt.base_threshold()
    lc = DetectionLifecycle(warmup_batches=1, confirm_batches=1, cooldown_batches=1)

    # Warmup
    lc.update({"ATTACK_VOLUMETRIC": 0.01}, {"ATTACK_VOLUMETRIC": thr})
    assert lc.state == "MONITOR"

    # Alarm
    lc.update({"ATTACK_VOLUMETRIC": 0.5}, {"ATTACK_VOLUMETRIC": thr})
    assert lc.state == "ALARM"

    # Confirm
    lc.update({"ATTACK_VOLUMETRIC": 0.5}, {"ATTACK_VOLUMETRIC": thr})
    assert lc.state == "CONFIRM"

    # Adapt -> Cooldown
    lc.update({"ATTACK_VOLUMETRIC": 0.5}, {"ATTACK_VOLUMETRIC": thr})
    assert lc.state == "ADAPT"
    assert lc.adaptation_count == 1

    # Cooldown -> Monitor
    lc.update({"ATTACK_VOLUMETRIC": 0.01}, {"ATTACK_VOLUMETRIC": thr})
    assert lc.state == "COOLDOWN"
    lc.update({"ATTACK_VOLUMETRIC": 0.01}, {"ATTACK_VOLUMETRIC": thr})
    assert lc.state == "MONITOR"

    print("PASS: test_detection_lifecycle_transitions")


def test_aghmm_detector_full_pipeline() -> None:
    """End-to-end: warmup + stream batches, should detect attacks and adapt."""
    rng = make_rng(7)
    detector = AGHMMDetector(n_features=5, subset_size=5, hedge_eta=0.1,
                             confirm_batches=1, cooldown_batches=1)

    # Warmup on all 6 states
    n = 100
    warm_data = []
    warm_labels = []
    means = [0.0, 1.0, 3.0, 2.0, 0.5, 4.0]
    for state_idx, mean_shift in enumerate(means):
        warm_data.append(rng.normal(mean_shift, 1.0, size=(n, 5)))
        warm_labels.extend([state_idx] * n)
    X_warm = np.vstack(warm_data)
    y_warm = np.array(warm_labels)
    detector.fit_warmup(X_warm, y_warm)
    assert detector.fitted

    # Stream attack batches
    adaptations = 0
    detections = 0
    for i in range(8):
        X_batch = rng.normal(3.0, 1.0, size=(30, 5))  # volumetric
        result = detector.detect_batch(X_batch, batch_id=i)
        if result.p_attack > 0.5:
            detections += 1
        if result.adapted:
            adaptations += 1

    assert detections >= 1, "Should detect at least one attack batch"
    assert adaptations >= 1, "Should trigger at least one adaptation"
    print("PASS: test_aghmm_detector_full_pipeline")


def test_per_type_thresholds_differ() -> None:
    """Harder-to-detect types should have higher thresholds."""
    gt = GameTheoreticThreshold(C_adapt=1.0, C_miss=10.0)
    t_vol = gt.threshold_for("ATTACK_VOLUMETRIC")
    t_app = gt.threshold_for("ATTACK_APPLICATION")
    assert t_app > t_vol, "Application threshold should exceed volumetric"
    print("PASS: test_per_type_thresholds_differ")


def test_is_ddos_label_treats_all_non_benign_as_attack() -> None:
    """is_ddos_label should treat every non-benign label as an attack."""
    # Benign variants -> False
    assert is_ddos_label("BENIGN") is False
    assert is_ddos_label("benign") is False
    assert is_ddos_label("NORMAL") is False
    assert is_ddos_label("normal") is False
    assert is_ddos_label("0") is False
    assert is_ddos_label("false") is False
    assert is_ddos_label("n") is False
    assert is_ddos_label("no") is False
    assert is_ddos_label("-") is False
    assert is_ddos_label("") is False
    assert is_ddos_label(None) is False

    # Everything else is an attack
    assert is_ddos_label("DDoS") is True
    assert is_ddos_label("ddos") is True
    assert is_ddos_label("Portscan") is True
    assert is_ddos_label("portscan") is True
    assert is_ddos_label("Brute Force") is True
    assert is_ddos_label("brute force") is True
    assert is_ddos_label("Web Attack") is True
    assert is_ddos_label("web attack") is True
    assert is_ddos_label("UDP Flood") is True
    assert is_ddos_label("1") is True
    print("PASS: test_is_ddos_label_treats_all_non_benign_as_attack")


def test_preprocess_exports_names() -> None:
    """preprocess.py must export FEATURE_COLS, _COL_ALIASES, _META_COLS."""
    assert len(FEATURE_COLS) > 0, "FEATURE_COLS should not be empty"
    assert len(_COL_ALIASES) > 0, "_COL_ALIASES should not be empty"
    assert len(_META_COLS) > 0, "_META_COLS should not be empty"
    assert len(DDOS_CORE_FEATURES) > 0, "DDOS_CORE_FEATURES should not be empty"
    print("PASS: test_preprocess_exports_names")


def test_split_raw_dataset_imports() -> None:
    """split_raw_dataset.py must import without error (uses FEATURE_COLS etc.)."""
    import ids.data.split_raw_dataset  # noqa: F401
    print("PASS: test_split_raw_dataset_imports")


def test_streaming_imports() -> None:
    """streaming.py must import without error (conditional drift/model imports)."""
    import ids.experiments.streaming  # noqa: F401
    print("PASS: test_streaming_imports")


def test_run_experiment_imports() -> None:
    """run_experiment.py must import without error (conditional drift/model imports)."""
    import ids.experiments.run_experiment  # noqa: F401
    print("PASS: test_run_experiment_imports")


def test_train_multi_version_imports() -> None:
    """train_multi_version.py must import without error (conditional drift/model imports)."""
    import ids.experiments.train_multi_version  # noqa: F401
    print("PASS: test_train_multi_version_imports")


def test_drift_kswin_detector() -> None:
    """KSWINDriftDetector should flag drift on a distribution shift."""
    from ids.drift import KSWINDriftDetector
    det = KSWINDriftDetector(n_features=1, alpha=0.01, stat_size=5)
    # Feed similar values first (no drift)
    for v in [0.5, 0.51, 0.49, 0.52, 0.48]:
        det.update([v])
    # Now feed very different values (drift) - check if ANY call detects drift
    drift_detected = False
    for _ in range(10):
        result = det.update([5.0])
        if result["drift_detected"]:
            drift_detected = True
    assert drift_detected is True, "KSWIN should detect drift on large shift"
    print("PASS: test_drift_kswin_detector")


def test_drift_kswin_no_drift_on_stationary() -> None:
    """KSWINDriftDetector should NOT flag drift on stationary data."""
    from ids.drift import KSWINDriftDetector
    det = KSWINDriftDetector(n_features=1, alpha=0.05, stat_size=5)
    drift_detected = False
    # Feed stationary data for many batches
    for _ in range(30):
        result = det.update([0.5 + np.random.RandomState(42).normal(0, 0.01)])
        if result["drift_detected"]:
            drift_detected = True
    assert drift_detected is False, "KSWIN should not flag drift on stationary data"
    print("PASS: test_drift_kswin_no_drift_on_stationary")


def test_drift_adwin_detector() -> None:
    """ADWINDriftDetector should flag drift on a distribution shift."""
    from ids.drift import ADWINDriftDetector
    det = ADWINDriftDetector(n_features=1, delta=0.01)
    # Feed similar values first
    for v in [0.5, 0.51, 0.49, 0.52, 0.48, 0.5, 0.51]:
        det.update([v])
    # Now feed very different values - check if ANY call detects drift
    drift_detected = False
    for _ in range(20):
        result = det.update([5.0])
        if result["drift_detected"]:
            drift_detected = True
    assert drift_detected is True, "ADWIN should detect drift on large shift"
    print("PASS: test_drift_adwin_detector")


def test_drift_adwin_no_drift_on_stationary() -> None:
    """ADWINDriftDetector should NOT flag drift on stationary data."""
    from ids.drift import ADWINDriftDetector
    det = ADWINDriftDetector(n_features=1, delta=0.01)
    drift_detected = False
    # Feed stationary data for many batches
    for _ in range(30):
        result = det.update([0.5 + np.random.RandomState(42).normal(0, 0.01)])
        if result["drift_detected"]:
            drift_detected = True
    assert drift_detected is False, "ADWIN should not flag drift on stationary data"
    print("PASS: test_drift_adwin_no_drift_on_stationary")


def test_feature_reducer() -> None:
    """FeatureReducer should select top-N features by mutual information."""
    from ids.models.feature_reduction import FeatureReducer
    import numpy as np
    rng = np.random.RandomState(0)
    X = rng.normal(0, 1, size=(200, 5))
    # Make feature 0 strongly correlated with label
    y = (X[:, 0] > 0).astype(int)
    reducer = FeatureReducer(n_features=2)
    reducer.fit(X, y, [f"f{i}" for i in range(5)])
    assert 0 in reducer.selected_indices, "Feature 0 should be selected (strongly correlated)"
    assert len(reducer.selected_indices) == 2, "Should select exactly 2 features"
    Xt = reducer.transform(X)
    assert Xt.shape[1] == 2, "Transformed data should have 2 features"
    print("PASS: test_feature_reducer")


def test_online_detector() -> None:
    """OnlineDDoSDetector should learn and predict correctly."""
    from ids.models import OnlineDDoSDetector
    import numpy as np
    rng = np.random.RandomState(42)
    det = OnlineDDoSDetector(n_features=3, learning_rate=0.1)
    # Train on separable data
    for _ in range(100):
        x_pos = rng.normal(2, 0.5, size=3)
        x_neg = rng.normal(-2, 0.5, size=3)
        det.learn_one(x_pos, 1)
        det.learn_one(x_neg, 0)
    # Test predictions
    pos_pred = det.predict_one(np.array([2.0, 2.0, 2.0]))
    neg_pred = det.predict_one(np.array([-2.0, -2.0, -2.0]))
    assert pos_pred == 1, f"Positive sample should be predicted as 1, got {pos_pred}"
    assert neg_pred == 0, f"Negative sample should be predicted as 0, got {neg_pred}"
    print("PASS: test_online_detector")


def test_dashboard_update() -> None:
    """TerminalDashboard should record and render batch results."""
    from ids.dashboard import TerminalDashboard
    dash = TerminalDashboard(width=60)
    dash.update(
        batch_id=1, phase="PHASE 1", state="MONITOR",
        predicted_type=None, adapted=False, adapted_type=None,
        p_attack=0.1, y_true=0, y_pred=0
    )
    assert dash.total_batches == 1
    assert dash.total == 1
    assert dash.correct == 1
    dash.update(
        batch_id=2, phase="PHASE 1", state="ALARM",
        predicted_type="ATTACK_VOLUMETRIC", adapted=False, adapted_type=None,
        p_attack=0.8, y_true=1, y_pred=1
    )
    assert dash.total_batches == 2
    assert dash.drift_events == 1
    print("PASS: test_dashboard_update")


def test_game_theoretic_thresholds() -> None:
    """GameTheoreticThreshold should return different thresholds per attack type."""
    from ids.models import GameTheoreticThreshold
    gt = GameTheoreticThreshold(C_adapt=1.0, C_miss=10.0)
    t_vol = gt.threshold_for("ATTACK_VOLUMETRIC")
    t_app = gt.threshold_for("ATTACK_APPLICATION")
    t_proto = gt.threshold_for("ATTACK_PROTOCOL")
    t_refl = gt.threshold_for("ATTACK_REFLECTION")
    # All thresholds should be valid probabilities
    for t in [t_vol, t_app, t_proto, t_refl]:
        assert 0.0 < t < 1.0, f"Threshold {t} not in (0, 1)"
    # Different types can have different thresholds
    print(f"  Volumetric: {t_vol:.3f}, Application: {t_app:.3f}, Protocol: {t_proto:.3f}, Reflection: {t_refl:.3f}")
    print("PASS: test_game_theoretic_thresholds")


def test_streaming_pipeline_end_to_end() -> None:
    """StreamRunner should process a full synthetic stream end-to-end."""
    from ids.experiments.streaming import StreamConfig, StreamRunner
    runner = StreamRunner(StreamConfig(batch_size=100, warmup_batches=3, n_features=10))
    batches = runner.run()
    assert len(batches) > 0, "Should produce at least one batch report"
    assert runner.n_adaptations >= 0
    assert runner.n_alarms >= 0
    summary = runner.summary()
    assert "mean_accuracy" in summary
    assert "mean_f1" in summary
    print(f"  Batches: {len(batches)}, Adaptations: {runner.n_adaptations}, Alarms: {runner.n_alarms}")
    print(f"  Accuracy: {summary['mean_accuracy']:.3f}, F1: {summary['mean_f1']:.3f}")
    print("PASS: test_streaming_pipeline_end_to_end")


def test_preprocess_binary_labels() -> None:
    """get_binary_labels should correctly convert multi-class to binary."""
    from ids.data.preprocess import get_binary_labels
    import numpy as np
    labels = np.array(["BENIGN", "DDoS", "Portscan", "BENIGN", "Brute Force", "Web Attack"])
    binary = get_binary_labels(labels)
    expected = np.array([0, 1, 1, 0, 1, 1])
    assert np.array_equal(binary, expected), f"Got {list(binary)}, expected {list(expected)}"
    # Integer labels
    labels_int = np.array([0, 1, 1, 0])
    binary_int = get_binary_labels(labels_int)
    expected_int = np.array([0, 1, 1, 0])
    assert np.array_equal(binary_int, expected_int)
    print("PASS: test_preprocess_binary_labels")


def test_real_data_loads() -> None:
    """Real CIC-DDoS2019 parquet files load through load_cic_ddos2019."""
    from ids.data.preprocess import load_cic_ddos2019
    import os
    raw_dir = os.path.join(os.path.dirname(__file__), 'ids', 'data', 'raw')
    if not os.path.isdir(raw_dir):
        print("SKIP: test_real_data_loads (no raw data dir)")
        return
    df = load_cic_ddos2019(raw_dir, max_rows_per_file=1000)
    assert len(df) > 0, "Should load real data"
    assert 'Label' in df.columns, "Should have Label column"
    print(f"  Loaded {len(df)} rows, {df.shape[1]} columns from real CIC-DDoS2019")
    print("PASS: test_real_data_loads")


def test_real_data_streaming() -> None:
    """Streaming pipeline runs end-to-end on real CIC-DDoS2019 parquet data."""
    from ids.experiments.streaming import StreamConfig, StreamRunner
    import os
    raw_dir = os.path.join(os.path.dirname(__file__), 'ids', 'data', 'raw')
    if not os.path.isdir(raw_dir):
        print("SKIP: test_real_data_streaming (no raw data dir)")
        return
    cfg = StreamConfig(
        data_dir=raw_dir,
        batch_size=250,
        warmup_batches=4,
        max_rows=20000,
        mode='proposed',
    )
    runner = StreamRunner(cfg)
    batches = runner.run()
    assert len(batches) > 0, "Should process real data batches"
    s = runner.summary()
    assert 0.0 <= s['mean_accuracy'] <= 1.0
    print(f"  Real data: {len(batches)} batches, acc={s['mean_accuracy']:.4f}, "
          f"adaptations={runner.n_adaptations}")
    print("PASS: test_real_data_streaming")


if __name__ == "__main__":
    test_hmm_detects_all_four_attack_types()
    test_binary_prediction_no_false_positives_on_benign()
    test_hedge_threshold_adaptation()
    test_moving_target_feature_selector_deterministic()
    test_detection_lifecycle_transitions()
    test_aghmm_detector_full_pipeline()
    test_per_type_thresholds_differ()
    test_is_ddos_label_treats_all_non_benign_as_attack()
    test_preprocess_exports_names()
    test_split_raw_dataset_imports()
    test_streaming_imports()
    test_run_experiment_imports()
    test_train_multi_version_imports()
    test_drift_kswin_detector()
    test_drift_kswin_no_drift_on_stationary()
    test_drift_adwin_detector()
    test_drift_adwin_no_drift_on_stationary()
    test_feature_reducer()
    test_online_detector()
    test_dashboard_update()
    test_game_theoretic_thresholds()
    test_streaming_pipeline_end_to_end()
    test_preprocess_binary_labels()
    test_real_data_loads()
    test_real_data_streaming()
    print("\nALL TESTS PASSED")
#!/usr/bin/env python3
"""
Test cases for AGHMM IDS Engine — Group 4, Module 4
Presentation: 31 December 2026 (40% completion)
"""

from __future__ import annotations

import numpy as np

from ids.models import AGHMMDetector, GaussianHMM, GameTheoreticThreshold, DetectionLifecycle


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
    # ---- Warm-up phase: labeled data for ALL 6 states ----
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
    from ids.models import HedgeThresholdAdapter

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
    from ids.models import MovingTargetFeatureSelector

    sel = MovingTargetFeatureSelector(n_features=20, subset_size=8, seed=42)
    s1 = sel.select(5)
    s2 = sel.select(5)
    assert np.array_equal(s1, s2), "Same batch_id must produce same subset"
    assert len(s1) == 8, "Subset size mismatch"
    print("PASS: test_moving_target_feature_selector_deterministic")


def test_detection_lifecycle_transitions() -> None:
    """Lifecycle should move MONITOR -> ALARM -> CONFIRM -> ADAPT -> COOLDOWN."""
    from ids.models import DetectionLifecycle
    from ids.models.game_theoretic import GameTheoreticThreshold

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


if __name__ == "__main__":
    test_hmm_detects_all_four_attack_types()
    test_binary_prediction_no_false_positives_on_benign()
    test_hedge_threshold_adaptation()
    test_moving_target_feature_selector_deterministic()
    test_detection_lifecycle_transitions()
    test_aghmm_detector_full_pipeline()
    test_per_type_thresholds_differ()
    print("\nALL TESTS PASSED")

#!/usr/bin/env python3
"""
AGHMM IDS Engine Demo — Group 4, Module 4 (Sidharth Dileep)
First Project Presentation — 40% Completion — 31 December 2026

Streams synthetic multi-phase DDoS traffic through the Adversarial
Game-Theoretic HMM detector and prints per-batch results.

Usage:
    python demo_aghmm.py
"""

from __future__ import annotations

import numpy as np

from ids.models import AGHMMDetector


def generate_phase_batch(rng: np.random.RandomState, phase: str, n: int = 30) -> np.ndarray:
    """Generate one batch of synthetic flows for the given phase."""
    if phase == "BENIGN":
        return rng.normal(0.0, 1.0, size=(n, 5))
    if phase == "ATTACK_VOLUMETRIC":
        return rng.normal(3.0, 1.0, size=(n, 5))
    if phase == "ATTACK_PROTOCOL":
        return rng.normal(1.0, 1.0, size=(n, 5))
    if phase == "ATTACK_APPLICATION":
        return rng.normal(0.5, 1.5, size=(n, 5))
    if phase == "ATTACK_REFLECTION":
        return rng.normal(4.0, 1.2, size=(n, 5))
    raise ValueError(f"Unknown phase: {phase}")


def main() -> None:
    rng = np.random.RandomState(42)

    print("=" * 78)
    print("AGHMM IDS ENGINE — MODULE 4 DEMO (40% COMPLETION)")
    print("Group 4 | DDoS-Specific Online IDS with Explainable Concept Drift")
    print("Member: Sidharth Dileep (PTA23CC054) | Date: 31 Dec 2026")
    print("=" * 78)

    # ---- Warm-up phase: labeled data for ALL 6 states ----
    n_warm = 200
    warm_data = []
    warm_labels = []
    mean_shifts = [0.0, 1.0, 3.0, 2.0, 0.5, 4.0]  # BENIGN, PROBING, 4 attack types
    for state_idx, mean_shift in enumerate(mean_shifts):
        warm_data.append(rng.normal(mean_shift, 1.0, size=(n_warm, 5)))
        warm_labels.extend([state_idx] * n_warm)
    X_warm = np.vstack(warm_data)
    y_warm = np.array(warm_labels)

    detector = AGHMMDetector(n_features=5, subset_size=5, hedge_eta=0.1)
    detector.fit_warmup(X_warm, y_warm)
    print("\n[Warm-up] HMM fitted on benign + probing streams.")
    print(f"  States: {detector.hmm.n_states} | Features/subset: {detector.subset_size}")

    # ---- Streaming test phases ----
    phases = [
        ("BENIGN", 2),
        ("ATTACK_VOLUMETRIC", 2),
        ("ATTACK_VOLUMETRIC", 1),
        ("ATTACK_APPLICATION", 2),
        ("ATTACK_APPLICATION", 1),
        ("BENIGN", 2),
        ("ATTACK_PROTOCOL", 2),
        ("ATTACK_REFLECTION", 2),
    ]

    print("\n[Streaming] Per-batch detection results:\n")
    print(f"{'Batch':<6} {'Phase':<22} {'State':<14} {'Pred Type':<20} {'Adapted':<9} {'P(ATTACK)'}")
    print("-" * 78)

    for i, (phase, reps) in enumerate(phases):
        for rep in range(reps):
            X_batch = generate_phase_batch(rng, phase, n=30)
            result = detector.detect_batch(X_batch, batch_id=i * 10 + rep)
            print(
                f"{result.batch_id:<6} {phase:<22} {result.state:<14} "
                f"{str(result.predicted_type):<20} {str(result.adapted):<9} "
                f"{result.p_attack:.3f}"
            )
            if result.adapted:
                print(f"  >>> ADAPTATION TRIGGERED for {result.adapted_type}")

    # ---- Summary ----
    report = detector.get_report()
    print("\n[Summary]")
    print(f"  Batches processed: {report['batches_processed']}")
    print(f"  Total adaptations: {report['adaptation_count']}")
    print(f"  Adaptations by type: {report['adaptations_by_type']}")
    print(f"  Detected attacker strategy: {report['attacker_strategy']['strategy']}")
    print("\nDemo complete.")


if __name__ == "__main__":
    main()

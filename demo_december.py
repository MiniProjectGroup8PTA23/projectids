#!/usr/bin/env python3
"""
December 2026 Unified Demo — Module 4: IDS Engine (Sidharth Dileep)
First Project Presentation — 40% Completion — 31 December 2026

Demonstrates the AGHMM (Adversarial Game-Theoretic HMM) detector streaming
through synthetic multi-phase DDoS traffic.

Run: python demo_december.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ids.data.generate_synthetic import generate_synthetic
from ids.data.preprocess import normalise_minmax
from ids.models.aghmm_detector import AGHMMDetector


def main() -> None:
    print("=" * 78)
    print("AGHMM IDS ENGINE — MODULE 4 DEMO (40% COMPLETION)")
    print("Group 4 | DDoS-Specific Online IDS with Explainable Concept Drift")
    print("Member: Sidharth Dileep (PTA23CC054) | Date: 31 Dec 2026")
    print("=" * 78)

    # ------------------------------------------------------------------
    # Module 4: Generate synthetic data with 3 drift phases
    # ------------------------------------------------------------------
    print("\n[Module 4] Generating synthetic drift stream (10,000 flows, 3 phases)...")
    X, y, feature_names = generate_synthetic(n_samples=10000, seed=42)
    print(f"  Generated {len(X)} flows, {X.shape[1]} features")
    print(f"  Label distribution: BENIGN={int((y == 0).sum())}, DDoS={int((y == 1).sum())}")

    # ------------------------------------------------------------------
    # Module 4: Preprocess — min-max normalisation
    # ------------------------------------------------------------------
    print("\n[Module 4] Preprocessing — min-max normalisation...")
    Xn, mins, maxs = normalise_minmax(X)
    print(f"  Features normalised to [0, 1]. Shape: {Xn.shape}")

    # ------------------------------------------------------------------
    # Module 4: AGHMM detector warm-up
    # ------------------------------------------------------------------
    print("\n[Module 4] AGHMM detector — warm-up training...")
    n_warm = 1000
    # Map binary labels to 6 HMM states: BENIGN=0, PROBING=1,
    # DDoS samples distributed across 4 attack types
    y_warm_binary = y[:n_warm]
    y_warm = np.zeros(n_warm, dtype=int)
    ddos_mask = y_warm_binary == 1
    attack_types = [2, 3, 4, 5]  # VOLUMETRIC, PROTOCOL, APPLICATION, REFLECTION
    ddos_indices = np.where(ddos_mask)[0]
    for k, idx in enumerate(ddos_indices):
        y_warm[idx] = attack_types[k % len(attack_types)]

    detector = AGHMMDetector(
        n_features=Xn.shape[1],
        subset_size=Xn.shape[1],
        hedge_eta=0.1,
        confirm_batches=2,
        cooldown_batches=3,
    )
    detector.fit_warmup(Xn[:n_warm], y_warm)
    print(f"  AGHMM fitted. States: {detector.hmm.n_states}")

    # ------------------------------------------------------------------
    # Stream remaining batches through the AGHMM detector
    # ------------------------------------------------------------------
    batch_size = 50
    n_batches = (len(X) - n_warm) // batch_size
    print(f"\nStreaming {n_batches} batches of {batch_size} flows each...\n")

    # Row ranges match generate_synthetic(): drift starts at 40% and 70%.
    first, second = int(len(X) * 0.4), int(len(X) * 0.7)
    attack_phases = [
        (0, first, "PHASE 1 — BENIGN/DDoS"),
        (first, second, "PHASE 2 — DRIFT (pattern shift)"),
        (second, len(X), "PHASE 3 — DRIFT (benign also shifts)"),
    ]

    def get_phase(start: int) -> str:
        for s, e, name in attack_phases:
            if s <= start < e:
                return name
        return "UNKNOWN"

    print(f"{'Batch':<6} {'Phase':<26} {'State':<14} {'Pred Type':<22} {'Adapted':<8} {'P(ATTACK)'}")
    print("-" * 78)

    key_events = []
    counts = {}  # phase -> [tp, fn, fp, tn]

    for b in range(n_batches):
        start = n_warm + b * batch_size
        end = start + batch_size
        X_batch = Xn[start:end]
        y_batch = y[start:end]

        result = detector.detect_batch(X_batch, batch_id=b)

        phase_label = get_phase(start)
        pred = np.isin(detector.last_path, [2, 3, 4, 5])
        c = counts.setdefault(phase_label, [0, 0, 0, 0])
        for i, m in enumerate([(pred & (y_batch == 1)), (~pred & (y_batch == 1)),
                               (pred & (y_batch == 0)), (~pred & (y_batch == 0))]):
            c[i] += int(m.sum())
        # Learn only after scoring, so no flow is scored with its own label.
        # On confirmed drift: full reset + relearn (adaptation).
        # Otherwise: passive monitoring — no learning, no retraining cost.
        if result.adapted:
            detector.adapt(X_batch, y_batch, rate=1.0)
        # No learn_batch when not confirmed — demonstrates reduced retraining
        p_str = f"{result.p_attack:.3f}"
        adapted_mark = "YES" if result.adapted else "no"

        line = (
            f"{result.batch_id:<6} {phase_label:<26} {result.state:<14} "
            f"{str(result.predicted_type):<22} {adapted_mark:<8} {p_str}"
        )

        if result.adapted:
            line += f"   >>> DRIFT CONFIRMED — ADAPT SIGNAL for {result.adapted_type}"
            key_events.append(f"Batch {result.batch_id}: ADAPT SIGNAL for {result.adapted_type} (P={result.p_attack:.3f})")

        print(line)

        # Show progress summary every 20 batches
        if b % 20 == 0:
            print()  # blank line for readability

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    report = detector.get_report()
    print("\n" + "=" * 78)
    print("DECEMBER SUMMARY — MODULE 4 (IDS ENGINE)")
    print("=" * 78)
    print(f"  Batches processed: {report['batches_processed']}")
    print(f"  Total adapt signals: {report['adaptation_count']}")
    print(f"  Adapt signals by type: {report['adaptations_by_type']}")
    print(f"  Attacker strategy:   {report['attacker_strategy']['strategy']}")
    print("  Detection by phase (synthetic data, scored before learning):")
    for name, (tp, fn, fp, tn) in counts.items():
        print(f"    {name:<36} recall {tp / max(tp + fn, 1):.1%}   "
              f"false positives {fp / max(fp + tn, 1):.1%}")
    if key_events:
        print(f"\n  Key events ({len(key_events)}):")
        for ev in key_events[:10]:
            print(f"    - {ev}")
        if len(key_events) > 10:
            print(f"    ... and {len(key_events) - 10} more")
    print("=" * 78)


if __name__ == "__main__":
    main()

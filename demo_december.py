#!/usr/bin/env python3
"""
December 2026 Unified Demo — Group 4, All 4 Modules
First Project Presentation — 40% Completion — 31 December 2026

Demonstrates the complete pipeline:
  Module 4 (Sidharth): preprocess + generate_synthetic + AGHMM detector
  Module 3 (Kartik):   FeatureReducer + OnlineDDoSDetector
  Module 1 (Abhinandh): FeatureImportanceMonitor + DriftConfirmation
  Module 2 (Amrutha):  TerminalDashboard + HTML report export

Run: python demo_december.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ids.data.generate_synthetic import generate_synthetic
from ids.data.preprocess import normalise_minmax, split_train_test
from ids.models.feature_reduction import FeatureReducer
from ids.models.online_detector import OnlineDDoSDetector
from ids.models.aghmm_detector import AGHMMDetector
from ids.drift.feature_importance_monitor import (
    FeatureImportanceMonitor,
    DriftConfirmation,
)
from ids.dashboard.terminal_dashboard import TerminalDashboard


def main() -> None:
    print("=" * 78)
    print("GROUP 4 — DDoS-SPECIFIC ONLINE IDS — DECEMBER UNIFIED DEMO")
    print("First Project Presentation — 40% Completion — 31 December 2026")
    print("Modules: 1-Drift (Abhinandh) | 2-UI (Amrutha) | 3-ML (Kartik) | 4-IDS (Sidharth)")
    print("=" * 78)

    # ------------------------------------------------------------------
    # Module 4: Generate synthetic data with 3 drift phases
    # ------------------------------------------------------------------
    print("\n[Module 4 — Sidharth] Generating synthetic drift stream (10,000 flows, 3 phases)...")
    X, y, feature_names = generate_synthetic(n_samples=10000, seed=42)
    print(f"  Generated {len(X)} flows, {X.shape[1]} features")
    print(f"  Label distribution: BENIGN={int((y == 0).sum())}, DDoS={int((y == 1).sum())}")

    # ------------------------------------------------------------------
    # Module 4: Preprocess — min-max normalisation
    # ------------------------------------------------------------------
    print("\n[Module 4 — Sidharth] Preprocessing — min-max normalisation...")
    Xn, mins, maxs = normalise_minmax(X)
    print(f"  Features normalised to [0, 1]. Shape: {Xn.shape}")

    # ------------------------------------------------------------------
    # Module 3 (Kartik): Feature reduction — mutual information top-10
    # ------------------------------------------------------------------
    print("\n[Module 3 — Kartik] Feature reduction — mutual information selection...")
    reducer = FeatureReducer(n_features=10)
    reducer.fit(Xn, y, feature_names=feature_names)
    X_red = reducer.transform(Xn)
    print(f"  Selected {len(reducer.selected_indices)} features:")
    for name in reducer.selected_names:
        print(f"    - {name}")

    # ------------------------------------------------------------------
    # Module 3 (Kartik): Online DDoS detector (numpy SGD)
    # ------------------------------------------------------------------
    print("\n[Module 3 — Kartik] Initialising OnlineDDoSDetector (numpy SGD)...")
    online_detector = OnlineDDoSDetector(n_features=X_red.shape[1], learning_rate=0.01)

    # Warm-up on first 1000 flows with 6-state labels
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

    online_detector.learn_batch(X_red[:n_warm], y_warm_binary)
    print(f"  Warm-up complete on {n_warm} flows.")

    # ------------------------------------------------------------------
    # Module 4 (Sidharth): AGHMM detector
    # ------------------------------------------------------------------
    print("\n[Module 4 — Sidharth] Initialising AGHMM (Adversarial Game-Theoretic HMM)...")
    aghmm = AGHMMDetector(n_features=X_red.shape[1], subset_size=X_red.shape[1],
                          hedge_eta=0.1, confirm_batches=2, cooldown_batches=3)
    aghmm.fit_warmup(X_red[:n_warm], y_warm)
    print(f"  AGHMM fitted on warm-up data. States: {aghmm.hmm.n_states}")

    # ------------------------------------------------------------------
    # Module 1 (Abhinandh): Drift detection components
    # ------------------------------------------------------------------
    print("\n[Module 1 — Abhinandh] FeatureImportanceMonitor + DriftConfirmation...")
    fim = FeatureImportanceMonitor(n_features=X_red.shape[1], window_size=200,
                                   n_permutations=2, random_state=42)
    drift_conf = DriftConfirmation(persistence_threshold=3, cooldown_batches=3)

    # ------------------------------------------------------------------
    # Module 2 (Amrutha): Terminal dashboard
    # ------------------------------------------------------------------
    print("\n[Module 2 — Amrutha] Terminal dashboard initialised.\n")
    dashboard = TerminalDashboard(width=78)

    # ------------------------------------------------------------------
    # Stream remaining batches through the full pipeline
    # ------------------------------------------------------------------
    batch_size = 50
    n_batches = (len(X) - n_warm) // batch_size
    print(f"Streaming {n_batches} batches of {batch_size} flows each...\n")

    attack_phases = [
        (n_warm, n_warm + 1200, "PHASE 1 — BENIGN/DDoS"),
        (n_warm + 1200, n_warm + 3000, "PHASE 2 — DRIFT (pattern shift)"),
        (n_warm + 3000, len(X), "PHASE 3 — DRIFT (benign also shifts)"),
    ]

    def get_phase(start: int) -> str:
        for s, e, name in attack_phases:
            if s <= start < e:
                return name
        return "UNKNOWN"

    key_events = []

    for b in range(n_batches):
        start = n_warm + b * batch_size
        end = start + batch_size
        X_batch = X_red[start:end]
        y_batch = y[start:end]

        # --- Module 4: AGHMM detection ---
        result = aghmm.detect_batch(X_batch, batch_id=b)

        # --- Module 3: Online detector learn ---
        online_detector.learn_batch(X_batch, y_batch)

        # --- Module 1: Drift monitoring ---
        profile = fim.update(X_batch, y_batch, lambda X, y: float((y == 1).mean()))
        drift_alarm = False
        if profile is not None and len(fim.importance_history) > 1:
            prev = fim.importance_history[-2]
            curr = fim.importance_history[-1]
            drift_score = float(np.abs(curr - prev).mean())
            drift_alarm = drift_score > 0.05

        confirmed = drift_conf.update(drift_alarm)

        # --- Module 2: Dashboard update ---
        y_pred = int(result.predicted_label)
        y_true = int(y_batch.mean() >= 0.5)
        dashboard.update(
            batch_id=b,
            phase=get_phase(start),
            state=result.state,
            predicted_type=result.predicted_type,
            adapted=result.adapted,
            adapted_type=result.adapted_type,
            p_attack=result.p_attack,
            y_true=y_true,
            y_pred=y_pred,
        )

        # Record key events for summary
        if result.adapted:
            key_events.append(f"Batch {b}: ADAPTATION for {result.adapted_type} (P={result.p_attack:.3f})")
        if confirmed:
            key_events.append(f"Batch {b}: DRIFT CONFIRMED")
        elif drift_alarm and not confirmed:
            key_events.append(f"Batch {b}: drift alarm (p={drift_score:.3f})")

        # Show progress every 20 batches
        if b % 20 == 0 or result.adapted or confirmed:
            acc = (dashboard.correct / dashboard.total * 100) if dashboard.total > 0 else 0.0
            print(f"  Batch {b:4d} | {get_phase(start):<28} | {result.state:<12} | "
                  f"P(ATTACK)={result.p_attack:.3f} | acc={acc:.1f}% | "
                  f"{'ADAPT!' if result.adapted else ''}")

    # ------------------------------------------------------------------
    # Module 2: Export HTML report
    # ------------------------------------------------------------------
    print("\n[Module 2 — Amrutha] Exporting HTML report...")
    dashboard.export_html("ids/dashboard/soc_report.html")

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    report = aghmm.get_report()
    print("\n" + "=" * 78)
    print("DECEMBER SUMMARY — ALL 4 MODULES")
    print("=" * 78)
    print(f"  Module 4 (IDS/Sidharth):   AGHMM detector — {report['batches_processed']} batches, "
          f"{report['adaptation_count']} adaptations")
    print(f"  Module 3 (ML/Kartik):      FeatureReducer ({len(reducer.selected_indices)} features) "
          f"+ OnlineDDoSDetector (numpy SGD)")
    print(f"  Module 1 (Drift/Abhinandh): FeatureImportanceMonitor + DriftConfirmation "
          f"(P>=3 alarms, {drift_conf.cooldown_batches}-batch cooldown)")
    print(f"  Module 2 (UI/Amrutha):     TerminalDashboard + soc_report.html")
    print(f"  Adaptations by type:       {report['adaptations_by_type']}")
    print(f"  Attacker strategy:         {report['attacker_strategy']['strategy']}")
    if key_events:
        print(f"\n  Key events ({len(key_events)}):")
        for ev in key_events[:10]:
            print(f"    - {ev}")
        if len(key_events) > 10:
            print(f"    ... and {len(key_events) - 10} more")
    print("=" * 78)


if __name__ == "__main__":
    main()

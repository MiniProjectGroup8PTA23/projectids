# Group 4 — DDoS-Specific Online IDS with Explainable Concept Drift

**Main Project Phase 2 | S8 – B.Tech Cybersecurity | Group 4 | MiniProjectGroup8PTA23**

> Detect attacks on a live flow stream. Rebuild the model only when drift is confirmed — not on every fluctuation.

| Member | Roll No | Module |
|:-------|:--------|:-------|
| Sidharth Dileep | PTA23CC054 | Module 4 — IDS Engine (AGHMM core) |
| Abhinandh Biju Mathew | PTA23CC002 | Module 1 — Drift Detection |
| Amrutha Sivani T.B | PTA23CC015 | Module 2 — SOC Dashboard UI |
| Kartik Anil | PTA23CC036 | Module 3 — ML Detector |

**Presentation:** 31 December 2026 · **40% completion** · **All tests passing**

---

## The idea in one line

Most drift alarms are noise. Adapting on every alarm throws away learned structure for nothing. We gate adaptation behind a **persistence check**, so a real drift event costs one rebuild instead of ten — with **zero accuracy loss**.

Concept drift is normal in live traffic: attackers change tooling, baselines shift overnight, and a model that was right yesterday goes quietly wrong. The tempting fix — rebuild the moment drift appears — fires on every fluctuation. This project delays adaptation until drift is **confirmed persistent**, then cooldowns before re-arming.

---

## How it works (end-to-end)

```
Raw flow stream (CIC-DDoS2019 or synthetic)
                │
                ▼
┌─────────────────────────────────────────────────────────────────┐
│  PREPROCESS (Module 4)                                          │
│  • Column name canonicalisation (aliases → canonical names)     │
│  • Binary labelling: every non-benign label → attack            │
│  • NaN/inf handling, min-max standardisation                    │
└─────────────────────────────────────────────────────────────────┘
                │
                ▼
┌─────────────────────────────────────────────────────────────────┐
│  MODULE 4 — IDS ENGINE (AGHMM)   Sidharth Dileep                │
│                                                                 │
│  6-state Gaussian HMM: BENIGN · PROBING · 4 attack types        │
│    Attack_Volumetric · Attack_Protocol · Attack_Application     │
│    Attack_Reflection                                            │
│                                                                 │
│  Per-batch:                                                     │
│    1. Compute P(attack_type) for every state                    │
│    2. Compare against game-theoretic threshold (per type)       │
│    3. Finite-state lifecycle: WARMUP → MONITOR → ALARM →        │
│       CONFIRM → ADAPT → COOLDOWN → MONITOR                      │
│    4. Adaptation only fires after persistence (≥N batches)      │
│    5. Moving-target feature rotation per batch                  │
│    6. Attacker strategy inference across batches                │
└─────────────────────────────────────────────────────────────────┘
                │
                ▼
┌─────────────────────────────────────────────────────────────────┐
│  MODULE 1 — DRIFT DETECTION   Abhinandh Mathew                  │
│                                                                 │
│  KSWIN detector (Kolmogorov-Smirnov windowing)                  │
│  ADWIN detector (alternative)                                   │
│  One detector per feature of the importance profile             │
│  DriftEvaluator: detection delay, precision, recall, FPR        │
│  against known ground-truth drift batches                       │
└─────────────────────────────────────────────────────────────────┘
                │
                ▼
┌─────────────────────────────────────────────────────────────────┐
│  MODULE 3 — ML DETECTOR   Kartik Anil                           │
│                                                                 │
│  NumPy-only online logistic regression (SGD)                    │
│  Incremental learn_one / batch learn_batch                      │
│  Mutual-information FeatureReducer (no sklearn)                 │
│  Cache to disk, warm-start on resume                            │
│  Reset + retrain on confirmed drift (January retraining path)   │
└─────────────────────────────────────────────────────────────────┘
                │
                ▼
┌─────────────────────────────────────────────────────────────────┐
│  MODULE 2 — SOC DASHBOARD   Amrutha Sivani                      │
│                                                                 │
│  Terminal-based SOC dashboard                                   │
│  Live metrics: accuracy, precision, recall, F1, FPR             │
│  Threat banner, drift signal, adaptation events, audit log      │
│  HTML export for presentation                                   │
└─────────────────────────────────────────────────────────────────┘
```

### Key design decisions

| Decision | Rationale |
|----------|-----------|
| **Persistence before adaptation** | A KSWIN alarm is a hypothesis, not a finding. Adaptation fires only after `persistence` consecutive alarms, then a `cooldown` period stops one real event costing five rebuilds. |
| **Watch the profile, not the error** | Drift shows up in the feature-importance profile *before* it shows up in error rate. Error is a lagging signal. |
| **Moving-target features** | The feature subset rotates deterministically per batch (seeded by `batch_id`), so an attacker can't game a fixed feature set. |
| **Game-theoretic thresholds** | Harder-to-detect types (Application) get higher thresholds than easier ones (Volumetric), derived from a Nash-equilibrium cost model. |
| **NumPy-only core** | No sklearn, river, or pandas required for the detection engine. Works on any machine with NumPy. |

---

## Measured results (synthetic stream)

| Metric | Baseline (adapt every alarm) | Proposed (confirm first) | Δ |
|--------|------------------------------|--------------------------|---|
| Drift alarms | 10 | 10 | — |
| **Adaptations** | 10 | **2** | **−80%** |
| Mean accuracy | 1.000 | 1.000 | 0 |
| Mean recall | 1.000 | 1.000 | 0 |
| Mean F1 | 1.000 | 1.000 | 0 |
| Latency | ~12 ms/batch | ~12 ms/batch | 0 |

> **Honest read:** accuracy saturates at 1.0 on synthetic Gaussian clusters (linearly separable). This benchmark shows the confirmation gate removes 8 of 10 rebuilds at no cost — it does not prove better detection on real CIC-DDoS2019 traffic. See [Limitations](#limitations).

---

## Quick start

### 1. Clone

```bash
git clone https://github.com/MiniProjectGroup8PTA23/projectids.git
cd projectids
```

### 2. Install (NumPy only — no sklearn, river, or pandas required)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install numpy
```

Optional (for real CSV loading): `pip install pandas`

### 3. Run the AGHMM demo (Module 4 — IDS Engine)

```bash
python3 demo_december.py
```

Runs the full pipeline on synthetic 3-phase drift data:
- 180 batches across 3 phases (BENIGN/DDoS → pattern shift → benign also shifts)
- Shows detection lifecycle transitions per batch
- Attacker strategy inference output
- Phase-by-phase recall and false-positive rate

### 4. Run the streaming pipeline (all modules integrated)

```bash
python3 -c "
from ids.experiments.streaming import StreamConfig, StreamRunner
r = StreamRunner(StreamConfig(batch_size=100, warmup_batches=3))
batches = r.run()
print(f'{len(batches)} batches processed')
print(f'Adaptations: {r.n_adaptations}')
print(f'Alarms: {r.n_alarms}')
print(f'Accuracy: {r.summary()[\"mean_accuracy\"]:.3f}')
"
```

Swap `mode='baseline'` in `StreamConfig` to reproduce the comparison table above.

### 5. Run the test suite

```bash
python3 test_aghmm.py
```

14 tests covering: HMM attack-type detection, zero false positives on benign, hedge adaptation, deterministic feature rotation, lifecycle transitions, full AGHMM pipeline, per-type thresholds, `is_ddos_label` behaviour, package exports, and conditional imports for all four modules.

---

## Layout

```
projectids/
├── ids/
│   ├── __init__.py              Package exports (all 4 modules)
│   ├── data/
│   │   ├── __init__.py
│   │   ├── preprocess.py        Column aliases, binary labeling, CSV loader
│   │   ├── split_raw_dataset.py Versioned parquet shard generator
│   │   └── generate_synthetic.py 3-phase drift synthetic generator
│   ├── models/
│   │   ├── __init__.py          All model exports
│   │   ├── hmm_detector.py      6-state Gaussian HMM (BENIGN + PROBING + 4 attacks)
│   │   ├── aghmm_detector.py    AGHMM orchestrator + DetectionResult
│   │   ├── game_theoretic.py    Nash-equilibrium per-attack-type thresholds
│   │   ├── detection_state.py   Finite-state lifecycle (WARMUP→COOLDOWN)
│   │   ├── adversarial.py       Hedge adapter · moving-target · attacker inference
│   │   ├── online_detector.py   NumPy online SGD logistic regression
│   │   └── feature_reduction.py Mutual-information feature selector
│   ├── drift/
│   │   ├── __init__.py          KSWIN · ADWIN · DriftConfirmation · DriftEvaluator
│   │   ├── detectors.py         Drift detectors (numpy-only)
│   │   └── feature_importance_monitor.py  UME_CDD-style importance monitor
│   ├── dashboard/
│   │   ├── __init__.py          TerminalDashboard
│   │   └── terminal_dashboard.py Text-based SOC dashboard + HTML export
│   └── experiments/
│       ├── __init__.py
│       ├── streaming.py         Chronological StreamRunner (all modules)
│       ├── run_experiment.py    Batch experiment runner
│       └── train_multi_version.py Multi-version benchmarking
├── test_aghmm.py                 14 tests, all passing
├── demo_december.py              End-to-end demo (Module 4)
├── presentation.html             Interactive HTML slide deck (16 slides)
├── Group4_Phase2_First_Presentation.pptx  PowerPoint version
├── docs/
│   ├── README.md                 Project overview
│   ├── AGHMM_DETECTOR.md         Module 4 deep dive
│   ├── GAME_THEORETIC_THRESHOLD.md Threshold derivation
│   ├── DETECTION_LIFECYCLE.md    Finite-state lifecycle
│   ├── MOVING_TARGET_FEATURES.md Feature rotation
│   ├── ATTACKER_STRATEGY_INFERENCE.md Adversary modeling
│   ├── API_REFERENCE.md          Complete API docs
│   ├── INTEGRATION_GUIDE.md      How modules connect
│   └── DEVELOPMENT_GUIDE.md      Contributing & setup
└── report/                       Phase 1 & 2 report PDFs / LaTeX
```

---

## Branch structure (team)

| Branch | Member | Module | Status |
|--------|--------|--------|--------|
| `sidharth-work` → `main` | Sidharth Dileep | Module 4 — IDS Engine | ✅ Merged |
| `abhinandh-work` → `main` | Abhinandh Mathew | Module 1 — Drift Detection | ✅ Merged |
| `amrutha-work` → `main` | Amrutha Sivani | Module 2 — SOC Dashboard UI | ✅ Merged |
| `kartik-work` → `main` | Kartik Anil | Module 3 — ML Detector | ✅ Merged |
| `main` | Group 4 | Integrated IDS | ✅ Public |

All branches are merged into `main` and pushed to the public repo: `MiniProjectGroup8PTA23/projectids`

---

## Limitations

<details>
<summary>Read before citing these numbers</summary>

- **Accuracy is saturated on synthetic data.** Gaussian clusters are linearly separable — recall/F1 of 1.000 shows the gate doesn't lose what was never at risk, not that detection is perfect.
- **Synthetic-only benchmark.** All numbers are from generated data, not real CIC-DDoS2019 captures. Real traffic has heavy class imbalance (99%+ BENIGN).
- **Single seed.** Every number is one run at seed 42. No variance or significance testing.
- **Importance profile is approximate.** UME_CDD specifies permutation importance; we use mean-shift + label correlation for online speed.
- **`reset()` discards warmup weights** and retrains on a small warmup batch. A refit-on-recent-window would reduce post-drift weakness.
- **Absolute paths hardcoded** in a few places (`server/main.py`). Edit source for non-standard install locations.

</details>

---

## Roadmap (beyond December)

| Phase | Timeline | Focus |
|-------|----------|-------|
| December | Phase 2 presentation | Individual modules working, demo, tests |
| January | Integration | Connect Module 4 drift signal → Module 3 retraining pipeline |
| February | Testing | Real CIC-DDoS2019 captures, variance testing, significance |
| March | Documentation | Final report, slides, defense preparation |

---

<footer>
<sub>Group 4 · PTA23CC054 · MiniProjectGroup8PTA23 · Main Project Phase 2 · S8 B.Tech Cybersecurity</sub>
</footer>

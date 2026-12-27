# Group 4 — DDoS-Specific Online IDS — Documentation

> **Course:** S8 B.Tech Cyber Security — Project Phase 2  
> **College:** College of Engineering Kallooppara, APJ Abdul Kalam Technological University  
> **Repository:** MiniProjectGroup8PTA23/projectids  
> **Branch:** `sidharth-work` (Module 4 — IDS Engine, Sidharth Dileep / PTA23CC054)

---

## Table of Contents

1. [Overview](#overview)
2. [Repository Structure](#repository-structure)
3. [Branch Guide](#branch-guide)
4. [Module 4 — IDS Engine (Sidharth)](#module-4-ids-engine)
   - [AGHMM Detector](#aghmm-detector)
   - [Preprocessing](#preprocessing)
   - [Synthetic Drift Generator](#synthetic-drift-generator)
5. [Module 3 — ML Detector (Kartik)](#module-3-ml-detector)
6. [Module 1 — Drift Detection (Abhinandh)](#module-1-drift-detection)
7. [Module 2 — SOC Dashboard UI (Amrutha)](#module-2-soc-dashboard-ui)
8. [Game-Theoretic Adaptation](#game-theoretic-adaptation)
9. [Detection State Machine](#detection-state-machine)
10. [Moving-Target Feature Selection](#moving-target-feature-selection)
11. [Attacker Strategy Inference](#attacker-strategy-inference)
12. [Installation & Setup](#installation--setup)
13. [Running the Demo](#running-the-demo)
14. [Running Tests](#running-tests)
15. [Integration Guide (January)](#integration-guide-january)
16. [API Reference](#api-reference)
17. [Roadmap](#roadmap)

---

## Overview

This project is an **online DDoS-specific Intrusion Detection System** built as a four-module team project for the S8 B.Tech Cyber Security capstone (APJ AKTU, College of Engineering Kallooppara).

The core innovation is the **Adversarial Game-Theoretic HMM (AGHMM)** detector, which:
- Classifies traffic into **6 hidden states**: BENIGN, PROBING, ATTACK_VOLUMETRIC, ATTACK_PROTOCOL, ATTACK_APPLICATION, ATTACK_REFLECTION
- Adapts only when drift is **confirmed** (P ≥ 3 consecutive alarms + cooldown), not on every spike
- Uses **game-theoretic thresholds** (Nash equilibrium) derived from defender/attacker costs
- Employs **moving-target feature selection** (random subspace per batch) to prevent attacker overfitting
- Infers the attacker's mixed strategy via **Hedge regret-minimization**

The entire stack is **NumPy/stdlib-only** — no `river`, `scikit-learn`, `pandas`, or `streamlit` dependencies — so the demo runs on any machine.

---

## Repository Structure

```
projectids/
├── ids/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── hmm_detector.py          # 6-state Gaussian HMM detector
│   │   ├── game_theoretic.py        # Nash-equilibrium adaptation thresholds
│   │   ├── detection_state.py       # Finite-state lifecycle (WARMUP→COOLDOWN)
│   │   ├── aghmm_detector.py        # AGHMM orchestrator (all components)
│   │   ├── adversarial.py           # Hedge adapter, MovingTargetFeatureSelector, AttackerStrategyInference
│   │   ├── online_detector.py       # NumPy incremental SGD detector (Module 3)
│   │   └── feature_reduction.py     # Mutual information feature selection (Module 3)
│   ├── drift/
│   │   ├── __init__.py
│   │   └── feature_importance_monitor.py   # UME_CDD + DriftConfirmation (Module 1)
│   └── dashboard/
│       ├── __init__.py
│       └── terminal_dashboard.py    # Terminal SOC dashboard + HTML export (Module 2)
├── demo_december.py                 # Unified 4-module presentation demo
├── test_aghmm.py                    # 7 test cases — all passing
├── presentation.html                # Interactive HTML presentation (with live demo)
├── requirements.txt
└── README.md
```

---

## Branch Guide

| Branch | Owner | Module | Purpose |
|--------|-------|--------|---------|
| `main` / `master` | Group | Base | Clean baseline (committed prototype: River SGD + KSWIN) |
| `sidharth-work` | Sidharth Dileep (PTA23CC054) | Module 4 — IDS Engine | AGHMM detector, preprocessing, synthetic data, unified demo |
| `abhinandh-work` | Abhinandh Mathew (PTA23CC002) | Module 1 — Drift | Feature importance monitoring, drift confirmation gate |
| `amrutha-work` | Amrutha Sivani (PTA23CC015) | Module 2 — SOC UI | Terminal dashboard, HTML reports, visualizations |
| `kartik-work` | Kartik Anil (PTA23CC036) | Module 3 — ML | Feature reduction, online detector, training pipeline |

Each branch is based on `main` and is ready for its owner to add their module-specific code. Collaborator access must be granted by the repo owner (`MiniProjectGroup8PTA23`) before teammates can push.

---

## Module 4 — IDS Engine (Sidharth Dileep)

**Branch:** `sidharth-work`  
**Files:** `ids/data/preprocess.py`, `ids/data/generate_synthetic.py`, `ids/models/aghmm_detector.py`, `ids/models/hmm_detector.py`, `ids/models/game_theoretic.py`, `ids/models/detection_state.py`, `ids/models/adversarial.py`, `demo_december.py`, `test_aghmm.py`

### AGHMM Detector

The **Adversarial Game-Theoretic HMM** is the core detection model. It combines five components:

| Component | File | Purpose |
|-----------|------|---------|
| GaussianHMM | `hmm_detector.py` | 6-state HMM with forward algorithm, Viterbi decoding, per-attack probabilities |
| GameTheoreticThreshold | `game_theoretic.py` | Per-type Nash-equilibrium adaptation thresholds |
| DetectionLifecycle | `detection_state.py` | Finite-state WARMUP→MONITOR→ALARM→CONFIRM→ADAPT→COOLDOWN |
| HedgeThresholdAdapter | `adversarial.py` | Regret-minimizing online threshold adaptation |
| MovingTargetFeatureSelector | `adversarial.py` | Random feature subspace per batch |
| AttackerStrategyInference | `adversarial.py` | Infers attacker's mixed strategy from state sequences |
| AGHMMDetector | `aghmm_detector.py` | Orchestrates all components into one detection pipeline |

#### Gaussian HMM (6 States)

```
BENIGN        → normal background traffic
PROBING       → reconnaissance / low-volume attack precursors
ATTACK_VOLUMETRIC   → UDP / ICMP flood (bandwidth saturation)
ATTACK_PROTOCOL     → SYN / ACK flood (connection table exhaustion)
ATTACK_APPLICATION  → HTTP / Slowloris (low-and-slow, application layer)
ATTACK_REFLECTION   → DNS / NTP / SSDP amplification (spoofed source)
```

Each hidden state emits observations from a Gaussian with diagonal covariance. The forward algorithm computes P(hidden_state \| observation_sequence) per batch, giving a principled probability distribution over attack types.

#### Usage

```python
from ids.models import AGHMMDetector
import numpy as np

detector = AGHMMDetector(n_features=20, subset_size=15, hedge_eta=0.1,
                         confirm_batches=2, cooldown_batches=3)

# Warm-up on labeled training data
detector.fit_warmup(X_warmup, y_warmup)

# Stream batches
for batch_id, X_batch in enumerate(stream):
    result = detector.detect_batch(X_batch, batch_id=batch_id)
    # result.predicted_label  → 0 (BENIGN/PROBING) or 1 (ATTACK)
    # result.predicted_type   → 'ATTACK_VOLUMETRIC', etc. or None
    # result.state            → 'WARMUP' / 'MONITOR' / 'ALARM' / 'CONFIRM' / 'ADAPT' / 'COOLDOWN'
    # result.p_attack         → P(any ATTACK state)
    # result.p_by_type        → dict of P per attack type
    # result.adapted          → whether adaptation fired
    # result.adapted_type     → which attack type triggered adaptation
```

---

## Module 3 — ML Detector (Kartik Anil)

**Branch:** `kartik-work`  
**Files:** `ids/models/online_detector.py`, `ids/models/feature_reduction.py`

### OnlineDDoSDetector

NumPy-based incremental SGD logistic regression. No `river` dependency.

- `learn_one(x, y)` — single-sample SGD update
- `learn_batch(X, y)` — batch training (initial training or post-drift retraining)
- `predict_one(x)` / `predict_proba_one(x)` — streaming inference
- `reset()` — hard reinitialization after confirmed drift
- `save(path)` / `load(path)` — checkpoint persistence

### FeatureReducer

Mutual-information-based feature selection (replaces ExtraTrees). Selects top-k features most informative of the label.

- `fit(X, y, feature_names)` — compute MI per feature, select top-k
- `transform(X)` — project to selected features
- `fit_transform(X, y, feature_names)` — fit + transform
- `save(path)` / `load(path)` / `load_or_fit(cache_path, ...)` — disk caching

### Integration Point

The `ml` module receives `adapted=True` + `adapted_type` from the `ids` module and calls `model.reset()` + `learn_batch()` on the recent window.

---

## Module 1 — Drift Detection (Abhinandh Mathew)

**Branch:** `abhinandh-work`  
**File:** `ids/drift/feature_importance_monitor.py`

### FeatureImportanceMonitor

UME_CDD-inspired permutation-importance monitor. Tracks how feature importance evolves over a sliding window; distributional change first appears as shifts in feature importance.

- `update(X, y, model_score_fn)` — update sliding window, compute normalized importance profile
- Returns `None` until window is full, then returns the importance profile (sums to 1)

### DriftConfirmation

Persistence gate: confirm drift only after P consecutive alarms, followed by a cooldown period.

- `update(drift_detected)` — feed one alarm; returns `True` only when confirmed
- `reset()` — reset to initial state
- Parameters: `persistence_threshold` (default 3), `cooldown_batches` (default 5)

### Integration Point

The `drift` module consumes `ids` output (state probabilities, feature importance) and emits `drift_confirmed: bool` + `adapt_recommended: bool` to the `ml` module.

---

## Module 2 — SOC Dashboard UI (Amrutha Sivani)

**Branch:** `amrutha-work`  
**File:** `ids/dashboard/terminal_dashboard.py`

### TerminalDashboard

Text-based SOC dashboard for the December presentation (no `streamlit` dependency).

- `update(batch_id, phase, state, predicted_type, adapted, adapted_type, p_attack, y_true, y_pred)` — record one batch result and redraw
- `export_html(path)` — export current state as an HTML report
- Shows: threat banner, live metrics (batches, adaptations, drift events, accuracy), recent activity table, adaptation alerts

### Integration Point

The `ui+testing` module reads `ids` output and `drift` events to render the dashboard and compute test metrics.

---

## Game-Theoretic Adaptation

**File:** `ids/models/game_theoretic.py`

Instead of a hardcoded "P ≥ 3 alarms" gate, the adaptation threshold is derived from a Nash-equilibrium defender–attacker game:

```
Defender:   ADAPT (cost C_adapt) vs WAIT (risk C_miss)
Attacker:   ATTACK (benefit B_attack) vs EVADE (0)

p* = C_adapt / (C_adapt + C_miss)
```

Default: `C_adapt=1.0, C_miss=10.0` → `p* ≈ 0.091` (volumetric, easy to detect)

Per-type multipliers make harder-to-detect attacks (e.g., application-layer) require higher certainty:
- VOLUMETRIC: 1.0× → p* ≈ 0.091
- PROTOCOL: 1.1× → p* ≈ 0.100
- APPLICATION: 1.5× → p* ≈ 0.136
- REFLECTION: 1.2× → p* ≈ 0.109

### Hedge Regret-Minimization

Instead of fixed thresholds, `HedgeThresholdAdapter` maintains weights over candidate thresholds and updates them multiplicatively based on observed loss (false adaptation vs missed detection). Regret bound: O(√(T · log N)).

---

## Detection State Machine

**File:** `ids/models/detection_state.py`

```
WARMUP   → MONITOR → ALARM → CONFIRM → ADAPT → COOLDOWN → MONITOR
```

| State | Entry Condition | Exit Condition |
|-------|----------------|----------------|
| WARMUP | Initial state | warmup_batches elapsed |
| MONITOR | After warmup | P(attack) ≥ p* → ALARM |
| ALARM | First alarm | P sustained ≥ confirm_batches → CONFIRM; else → MONITOR |
| CONFIRM | Persistent alarm | → ADAPT |
| ADAPT | Confirmed drift | → COOLDOWN (model reset fires) |
| COOLDOWN | Post-adaptation | cooldown_batches elapsed → MONITOR |

Per-type cooldown tracking allows a different attack type to trigger adaptation while another type is in cooldown.

---

## Moving-Target Feature Selection

**File:** `ids/models/adversarial.py`

The IDS randomly rotates which subset of features it presents to the HMM each batch:

```
S_t ~ Uniform({S ⊆ {1..n} : |S| = k})
```

The seed is derived from the batch ID so the receiver can reproduce the same subset. This prevents the attacker from overfitting to a fixed feature subspace.

---

## Attacker Strategy Inference

**File:** `ids/models/adversarial.py`

Tracks the empirical frequency of each attack type over a sliding window of batches:

```
strategy[attack_type] = count(type) / total_attacks
```

The defender can best-respond by allocating more adaptation budget to the type the attacker is currently favoring. `dominant_attack_type()` returns the currently favored type.

---

## Installation & Setup

```bash
# Clone the repository
git clone git@github-college:MiniProjectGroup8PTA23/projectids.git
cd projectids

# Switch to the IDS engine branch (Sidharth's work)
git checkout sidharth-work

# No pip install needed — NumPy/stdlib only
python3 --version  # 3.10+

# Verify all modules import
python3 -c "from ids.models import AGHMMDetector; print('OK')"
```

### Dependencies

| Package | Required? | Purpose |
|---------|-----------|---------|
| Python | 3.10+ | Runtime |
| NumPy | Optional* | Numerical operations |
| stdlib (csv, math, pickle, etc.) | Yes | Core functionality |

\* NumPy is used for array operations but the code is written to degrade gracefully if unavailable.

---

## Running the Demo

```bash
# Unified 4-module demo (all modules integrated)
python3 demo_december.py

# Standalone AGHMM demo (Module 4 only)
python3 demo_aghmm.py

# Run all 7 test cases
python3 test_aghmm.py

# Export HTML report (Module 2)
python3 demo_december.py  # exports ids/dashboard/soc_report.html
```

### Expected Demo Output

```
Module 4 — Sidharth:   AGHMM detector — 180 batches, 24 adaptations
Module 3 — Kartik:     FeatureReducer (10 features) + OnlineDDoSDetector (numpy SGD)
Module 1 — Drift/Abhinandh: FeatureImportanceMonitor + DriftConfirmation
Module 2 — UI/Amrutha: TerminalDashboard + soc_report.html
Adaptations by type: {'ATTACK_VOLUMETRIC': 1, 'ATTACK_PROTOCOL': 13, 'ATTACK_APPLICATION': 9, 'ATTACK_REFLECTION': 1}
```

---

## Integration Guide (January)

### Interface Contract

```
ids.detect(batch) -> DetectionResult:
    p_attack          : float          # P(any DDoS)
    p_by_type         : dict[str, float]  # P per attack type
    predicted_label   : int            # 0 = benign/probing, 1 = attack
    predicted_type    : str or None    # attack type name
    state             : DetectionState # WARMUP/MONITOR/ALARM/CONFIRM/ADAPT/COOLDOWN
    adapted           : bool           # whether adaptation fired
    adapted_type      : str or None    # which attack type triggered it
    feature_subset    : np.ndarray     # moving-target feature indices
    transition_matrix : np.ndarray     # current HMM transition matrix (audit)
```

### Consumers

| Module | Consumes from `ids` | Produces for |
|--------|--------------------|--------------|
| ml | `adapted=True`, `adapted_type` | `model.reset()`, `learn_batch()`, checkpoint |
| drift | `p_by_type`, `feature_subset` | `drift_confirmed`, `adapt_recommended` |
| ui+testing | All result fields | Dashboard, metrics, HTML report |

### Integration Checklist

- [ ] Define exact output schema (above)
- [ ] Agree on batch format (20 features, numpy array)
- [ ] Agree on label encoding (0 = BENIGN/PROBING, 1 = DDoS)
- [ ] Agree on adaptation trigger semantics (`adapted` flag)
- [ ] Agree on checkpoint format and storage path

---

## API Reference

### `AGHMMDetector`

- `setup()` — initialize sub-components
- `fit_warmup(X, y, feature_names)` — fit HMM on warm-up data
- `detect_batch(X_batch, batch_id)` → `DetectionResult`
- `get_report()` → audit report dict

### `DetectionResult`

| Field | Type | Description |
|-------|------|-------------|
| batch_id | int | Batch counter |
| predicted_label | int | 0 = benign/probing, 1 = attack |
| predicted_type | str or None | Attack type name |
| state | DetectionState | Current lifecycle state |
| p_attack | float | P(any ATTACK) |
| p_by_type | dict | P per attack type |
| adapted | bool | Whether adaptation fired |
| adapted_type | str or None | Which type triggered adaptation |
| feature_subset | np.ndarray | Feature indices used |
| transition_matrix | np.ndarray | HMM transition matrix |

### `GaussianHMM`

- `fit(X, labels, feature_names)` — supervised MLE or unsupervised init
- `forward(X)` → (alpha, log_likelihood)
- `viterbi(X)` → state indices
- `state_probabilities(X)` → P(state \| obs) per sample
- `attack_type_probabilities(X)` → P per attack type
- `total_attack_probability(X)` → P(any attack)
- `predict_labels(X)` → binary DDoS/benign
- `predict_attack_types(X)` → per-sample attack type
- `adapt_transition_matrix(observed, learning_rate)` — online update
- `explain_drift(X)` → feature contribution scores

### `GameTheoreticThreshold`

- `base_threshold()` → p*
- `threshold_for(attack_type)` → per-type p*
- `should_adapt(p_attack, attack_type)` → bool
- `summary()` → dict

### `DetectionLifecycle`

- `update(attack_probs, thresholds)` → lifecycle info dict
- `reset()` — reset to WARMUP
- `summary()` → dict

### `FeatureImportanceMonitor`

- `update(X, y, model_score_fn)` → importance profile or None

### `DriftConfirmation`

- `update(drift_detected)` → bool (confirmed?)
- `reset()`

### `OnlineDDoSDetector`

- `learn_one(x, y)` / `learn_batch(X, y)`
- `predict_one(x)` / `predict_proba_one(x)`
- `reset()` / `save(path)` / `load(path)`

### `FeatureReducer`

- `fit(X, y, feature_names)` / `transform(X)` / `fit_transform(X, y, feature_names)`
- `save(path)` / `load(path)` / `load_or_fit(cache_path, ...)`

### `TerminalDashboard`

- `update(batch_id, phase, state, predicted_type, adapted, adapted_type, p_attack, y_true, y_pred)`
- `export_html(path)`

---

## Roadmap

| Month | Focus | Deliverables |
|-------|-------|-------------|
| **December 2026** | Module 4 (IDS Engine) | AGHMM detector, all 4 modules, demo + tests |
| **January 2027** | Integration | StreamRunner, connect all 4 modules, initial results |
| **February 2027** | Benchmarking | Multi-version shards, Baseline vs Proposed, cross-dataset |
| **March 2027** | Documentation | Final report, paper, presentation, viva prep |

---

## Collaborator Access

Branches `abhinandh-work`, `amrutha-work`, and `kartik-work` have been created on `origin` but are empty (based on `main`). Collaborator access must be granted by the repo owner (`MiniProjectGroup8PTA23`) via GitHub.com → Settings → Collaborators before teammates can push.

**To add a collaborator:**
1. Log in to GitHub.com as `MiniProjectGroup8PTA23`
2. Go to `MiniProjectGroup8PTA23/projectids` → Settings → Collaborators
3. Add each teammate's GitHub username
4. Teammates accept the invite, then can push to their branch

---

*Documentation generated for Phase 2 First Presentation — 31 December 2026*

# Group 4 — DDoS-Specific Online IDS — Project Overview

> **Branch:** `main` / `master` (baseline)  
> **Repository:** MiniProjectGroup8PTA23/projectids  
> **Course:** S8 B.Tech Cyber Security — Project Phase 2  
> **College:** College of Engineering Kallooppara, APJ Abdul Kalam Technological University

---

## Overview

This project is an **online DDoS-specific Intrusion Detection System** built as a four-module team project. The system detects DDoS attacks in streaming network traffic, classifies the attack type, and adapts the detection model only when concept drift is confirmed — reducing unnecessary model retraining by up to 80%.

**Core innovation:** Adversarial Game-Theoretic HMM (AGHMM) detector with per-attack-type game-theoretic thresholds, moving-target feature selection, and attacker strategy inference.

**Stack:** NumPy/stdlib-only — no `river`, `scikit-learn`, `pandas`, or `streamlit` dependencies.

---

## Team & Module Distribution

| Module | Owner | Roll No. | Branch | Responsibility |
|--------|-------|----------|--------|----------------|
| Module 4 — IDS Engine | Sidharth Dileep | PTA23CC054 | `sidharth-work` | AGHMM detector, preprocessing, synthetic data, demo + tests |
| Module 3 — ML Detector | Kartik Anil | PTA23CC036 | `kartik-work` | Feature reduction, online SGD detector, training pipeline |
| Module 1 — Drift Detection | Abhinandh Mathew | PTA23CC002 | `abhinandh-work` | Feature importance monitor, drift confirmation gate |
| Module 2 — SOC Dashboard | Amrutha Sivani | PTA23CC015 | `amrutha-work` | Terminal dashboard, HTML reports, testing |

---

## Architecture

```
┌─────────────────┐      ┌──────────────────────┐      ┌─────────────────────┐
│  Network Traffic│─────▶│ Module 4: IDS Engine │─────▶│ Module 3: ML        │
│    Stream       │      │   (Sidharth Dileep)  │      │   (Kartik Anil)     │
│                 │      │ Preprocess + AGHMM   │      │ Feature Reducer +   │
│                 │      │ 6-state HMM detector │      │ Online SGD Detector │
└─────────────────┘      └──────────┬───────────┘      └──────────┬──────────┘
                                   │                             │
                                   ▼                             ▼
                          ┌──────────────────────┐      ┌─────────────────────┐
                          │ Module 1: Drift      │      │ Module 2: SOC UI    │
                          │   (Abhinandh Mathew) │      │   (Amrutha Sivani)  │
                          │ FeatureImportance    │      │ Terminal Dashboard  │
                          │ Monitor +            │      │ + HTML Report       │
                          │ DriftConfirmation    │      │                     │
                          └──────────────────────┘      └─────────────────────┘
```

**Data flow per batch:**
1. Raw flows → preprocess (normalise, binary label) → feature reduction (top-20 MI)
2. AGHMM detection → per-attack-type probabilities + binary prediction
3. Drift confirmation → persistence gate (P ≥ 3 alarms + cooldown)
4. Online retraining → only on confirmed drift
5. Dashboard alert → threat banner, metrics, audit log
6. HTML report → export for documentation

---

## Timeline

| Month | Focus | Key Work |
|-------|-------|---------|
| **December 2026** | Module 4 (IDS Engine) | AGHMM detector, all 4 modules standalone, demo + tests |
| **January 2027** | Integration | StreamRunner, connect all 4 modules, initial results |
| **February 2027** | Benchmarking | Multi-version shards, Baseline vs Proposed, cross-dataset |
| **March 2027** | Documentation | Final report, paper, PPT, live demo rehearsal |

**Milestones:**
- Dec 31: 40% (First presentation)
- Jan 31: 55%
- Feb 28: 90%
- Mar 2nd week: 100%

---

## Branch Guide

Each team member works on their own branch:

```bash
# Clone
git clone git@github-college:MiniProjectGroup8PTA23/projectids.git
cd projectids

# View all branches
git branch -a

# Checkout a specific module branch
git checkout sidharth-work      # Module 4 — IDS Engine
git checkout kartik-work        # Module 3 — ML
git checkout abhinandh-work     # Module 1 — Drift
git checkout amrutha-work       # Module 2 — SOC UI
git checkout main               # Base / overview
```

**Collaborator access:** Must be granted by the repo owner (`MiniProjectGroup8PTA23`) via GitHub.com → Settings → Collaborators before teammates can push.

---

## Documentation

Each branch contains module-specific documentation:

| Branch | Documentation |
|--------|--------------|
| `sidharth-work` | `docs/README.md` (overview), `docs/AGHMM_DETECTOR.md`, `docs/GAME_THEORETIC_THRESHOLD.md`, `docs/DETECTION_LIFECYCLE.md`, `docs/MOVING_TARGET_FEATURES.md`, `docs/ATTACKER_STRATEGY_INFERENCE.md`, `docs/API_REFERENCE.md`, `docs/INTEGRATION_GUIDE.md`, `docs/DEVELOPMENT_GUIDE.md` |
| `abhinandh-work` | `docs/ABHINANDH_DRIFT.md` |
| `amrutha-work` | `docs/AMRUTHA_UI.md` |
| `kartik-work` | `docs/KARTIK_ML.md` |
| `main` | `docs/PROJECT_OVERVIEW.md` (this file) |

---

## Quick Start (sidharth-work branch)

```bash
# Clone and switch to the IDS engine branch (has all working code)
git clone git@github-college:MiniProjectGroup8PTA23/projectids.git
cd projectids
git checkout sidharth-work

# Verify installation
python3 -c "from ids.models import AGHMMDetector; print('OK')"

# Run the unified demo (all 4 modules)
python3 demo_december.py

# Run all 7 test cases
python3 test_aghmm.py
```

---

## Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| NumPy/stdlib-only | No `river`/`scikit-learn`/`pandas`/`streamlit` — runs anywhere |
| 6-state HMM | BENIGN/PROBING/4 attack types — multi-type classification, not binary |
| Game-theoretic threshold | `p* = C_adapt / (C_adapt + C_miss)` — principled, cost-aware |
| Persistence gate | P ≥ 3 alarms + cooldown — reduces adaptations by 80% |
| Moving-target features | Random subspace per batch — attacker can't overfit |
| Attacker strategy inference | Hedge regret-minimization — defender best-responds |

---

## License

Academic project — College of Engineering Kallooppara, APJ Abdul Kalam Technological University.

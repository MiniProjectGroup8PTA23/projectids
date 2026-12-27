# Development Guide — Group 4 IDS Project

> **Module:** All (Group 4)  
> **Branch:** `sidharth-work`  
> **Timeline:** December 2026 (build) → January 2027 (integration) → February 2027 (testing) → March 2027 (documentation)

---

## Table of Contents

1. [Repository & Branches](#repository--branches)
2. [Setup & Installation](#setup--installation)
3. [Running the Demo](#running-the-demo)
4. [Running Tests](#running-tests)
5. [Code Conventions](#code-conventions)
6. [Git Workflow](#git-workflow)
7. [Module Responsibilities](#module-responsibilities)
8. [Troubleshooting](#troubleshooting)

---

## Repository & Branches

**Repo:** `MiniProjectGroup8PTA23/projectids` (private)

| Branch | Owner | Module | Status |
|--------|-------|--------|--------|
| `main` / `master` | Group | Base | Committed prototype (River SGD + KSWIN) |
| `sidharth-work` | Sidharth Dileep | Module 4 — IDS Engine | AGHMM + all modules (current dev) |
| `abhinandh-work` | Abhinandh Mathew | Module 1 — Drift | Empty, ready for drift code |
| `amrutha-work` | Amrutha Sivani | Module 2 — SOC UI | Empty, ready for dashboard code |
| `kartik-work` | Kartik Anil | Module 3 — ML | Empty, ready for ML pipeline code |

**Remote:** `origin` → `git@github-college:MiniProjectGroup8PTA23/projectids.git`

---

## Setup & Installation

### Prerequisites

- Python 3.10+
- NumPy (optional but recommended)
- Git with SSH access to github-college

### Clone

```bash
# SSH (uses github-college host config)
git clone git@github-college:MiniProjectGroup8PTA23/projectids.git
cd projectids
```

### Verify Installation

```bash
# Check Python version
python3 --version

# Verify all modules import
python3 -c "
from ids.models import AGHMMDetector, OnlineDDoSDetector, FeatureReducer
from ids.models import GaussianHMM, GameTheoreticThreshold, DetectionLifecycle
from ids.models import HedgeThresholdAdapter, MovingTargetFeatureSelector, AttackerStrategyInference
from ids.drift import FeatureImportanceMonitor, DriftConfirmation
from ids.dashboard import TerminalDashboard
from ids.data import preprocess, generate_synthetic
print('All imports OK')
"
```

### No pip install required

The stack is **NumPy/stdlib-only**. No `river`, `scikit-learn`, `pandas`, or `streamlit` needed.

If NumPy is not installed:
```bash
pip install --break-system-packages numpy
# or use your preferred package manager
```

---

## Running the Demo

### Unified Demo (All 4 Modules)

```bash
python3 demo_december.py
```

Output:
- Per-batch detection results with state, predicted type, P(ATTACK)
- Adaptation triggers when drift is confirmed
- HTML report exported to `ids/dashboard/soc_report.html`

### Standalone AGHMM Demo (Module 4 Only)

```bash
python3 demo_aghmm.py
```

### Run All Tests

```bash
python3 test_aghmm.py
```

Expected: 7/7 tests pass.

---

## Running Tests

| Test File | Description |
|-----------|-------------|
| `test_aghmm.py` | 7 test cases for AGHMM detector (all pass) |

Test cases:
- TC-01: HMM detects all four attack types
- TC-02: No false positives on benign traffic
- TC-03: Hedge threshold adaptation
- TC-04: Moving-target feature selector deterministic
- TC-05: Detection lifecycle transitions
- TC-06: Full pipeline detection + adaptation
- TC-07: Per-type thresholds differ

---

## Code Conventions

### Style

- Follow PEP 8 where practical
- Use type hints (`->`, `Optional`, `list[...]`, `dict[...]`)
- Use dataclasses for result objects
- Docstrings for all public classes and methods

### Naming

| Element | Convention | Example |
|---------|-----------|---------|
| Classes | PascalCase | `AGHMMDetector`, `OnlineDDoSDetector` |
| Functions | snake_case | `detect_batch`, `fit_warmup` |
| Variables | snake_case | `p_attack`, `adapted_type` |
| Constants | UPPER_CASE | `N_STATES`, `DEFAULT_PI` |
| State types | Literal strings | `"WARMUP"`, `"MONITOR"`, `"ALARM"` |

### File Headers

Every source file should include:
```python
"""
> **Module:** Module N — Name  
> **Owner:** Name (PTA23CCxxx)  
> **Branch:** `branch-name`  
> **File:** `path/to/file.py`
"""
```

---

## Git Workflow

### Standing Rules

1. **Always pull before pushing** (`git pull` → `git push`)
2. **Only push with explicit permission** — never push without being told
3. **Commit on feature branches** — never on `main` directly
4. **Descriptive commit messages**

### Workflow for Each Module Owner

```bash
# 1. Pull latest
git pull origin main

# 2. Checkout your branch
git checkout your-branch-work

# 3. Make changes, test locally
python3 test_aghmm.py  # or your module's tests

# 4. Commit
git add your-changed-files
git commit -m "Descriptive commit message"

# 5. Push (only when told to)
git push origin your-branch-work
```

### Current Branch Status

| Branch | Commit | Status |
|--------|--------|--------|
| `main` | 70387f4 | Baseline prototype |
| `sidharth-work` | 9f19386 | AGHMM + all modules + demo + tests |
| `abhinandh-work` | 70387f4 | Empty (from main) |
| `amrutha-work` | 70387f4 | Empty (from main) |
| `kartik-work` | 70387f4 | Empty (from main) |

---

## Module Responsibilities

### Module 4 — IDS Engine (Sidharth) — `sidharth-work`

**December deliverable:** Core detection model
- `ids/models/aghmm_detector.py` — AGHMM orchestrator
- `ids/models/hmm_detector.py` — 6-state Gaussian HMM
- `ids/models/game_theoretic.py` — Nash-equilibrium thresholds
- `ids/models/detection_state.py` — Finite-state lifecycle
- `ids/models/adversarial.py` — Hedge, moving target, strategy inference
- `ids/models/online_detector.py` — NumPy SGD detector
- `ids/models/feature_reduction.py` — MI feature selection
- `ids/data/preprocess.py` — CSV loader, normalisation, labelling
- `ids/data/generate_synthetic.py` — 3-phase drift generator
- `demo_december.py` — Unified demo
- `test_aghmm.py` — 7 test cases

### Module 3 — ML (Kartik) — `kartik-work`

**December deliverable:** Training pipeline
- `ids/models/online_detector.py` — Incremental SGD classifier
- `ids/models/feature_reduction.py` — Mutual information selection
- Training pipeline, retraining on confirmed drift
- Checkpoint registry (per-version model saves)
- Evaluation metrics (accuracy, F1, precision, recall, FPR)

### Module 1 — Drift (Abhinandh) — `abhinandh-work`

**December deliverable:** Drift detection engine
- `ids/drift/feature_importance_monitor.py` — UME_CDD importance monitor
- `ids/drift/detectors.py` — KSWIN/ADWIN detectors (to implement)
- Persistence gate (P ≥ 3 alarms + cooldown)
- Drift event logging

### Module 2 — SOC UI (Amrutha) — `amrutha-work`

**December deliverable:** Dashboard + testing
- `ids/dashboard/terminal_dashboard.py` — Terminal SOC dashboard
- HTML report export
- Confusion matrices, heatmaps
- Test cases, evaluation report

---

## Troubleshooting

### Import Errors

**Problem:** `ModuleNotFoundError: No module named 'ids'`

**Solution:** Run from the repo root directory:
```bash
cd /mnt/windows/AIMODEL/ids
python3 demo_december.py
```

**Problem:** `ModuleNotFoundError: No module named 'numpy'`

**Solution:** Install numpy:
```bash
pip install --break-system-packages numpy
```

### Git Errors

**Problem:** `git push` rejected (non-fast-forward)

**Solution:** Pull first, then push:
```bash
git pull origin your-branch
git push origin your-branch
```

**Problem:** `git commit` fails (author identity unknown)

**Solution:** Set git identity:
```bash
git config user.email "your-email@example.com"
git config user.name "Your Name"
```

### Test Failures

If `test_aghmm.py` fails:
1. Verify NumPy is installed
2. Run from repo root directory
3. Check that all `ids/` module files exist and are not corrupted

---

## Collaborator Access

Teammates need collaborator access to push to their branches:

1. Repo owner (`MiniProjectGroup8PTA23`) logs into GitHub.com
2. Go to `Settings → Collaborators → Add people`
3. Add each teammate's GitHub username
4. Teammates accept the invite
5. Teammates can push to `abhinandh-work`, `amrutha-work`, `kartik-work`

Branches are already created on `origin` (based on `main`).

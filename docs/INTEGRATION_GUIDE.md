# Integration Guide — January (All 4 Modules)

> **Module:** All (Group 4)  
> **Branch:** `sidharth-work` (authoritative interface contract)  
> **Timeline:** January 2027 — integration month

---

## Overview

This document defines the interface contract between the 4 modules for January integration. Each module owns a Git branch:

| Module | Owner | Branch | Responsibility |
|--------|-------|--------|----------------|
| Module 1 — Drift | Abhinandh Mathew | `abhinandh-work` | Drift detection engine, consume `ids` probabilities |
| Module 2 — UI | Amrutha Sivani | `amrutha-work` | SOC dashboard, testing, metrics |
| Module 3 — ML | Kartik Anil | `kartik-work` | Training pipeline, retraining, checkpoints |
| Module 4 — IDS | Sidharth Dileep | `sidharth-work` | Core detection model (HMM + game theory) |

---

## Interface Contract: `ids` → All Modules

### `ids.detect(batch)` → `DetectionResult`

The `ids` component exposes one method per batch:

```python
from ids.models import AGHMMDetector

detector = AGHMMDetector(n_features=20)
detector.fit_warmup(X_warmup, y_warmup)

result = detector.detect_batch(X_batch, batch_id=i)
```

**`DetectionResult` fields:**

| Field | Type | Description | Consumer |
|-------|------|-------------|----------|
| `batch_id` | int | Batch counter | All (logging) |
| `predicted_label` | int | 0 = BENIGN/PROBING, 1 = ATTACK | ml (training label) |
| `predicted_type` | str \| None | Attack type name or None | drift, ui |
| `state` | DetectionState | WARMUP/MONITOR/ALARM/CONFIRM/ADAPT/COOLDOWN | ui (dashboard) |
| `p_attack` | float | P(any ATTACK state) | drift (input signal) |
| `p_by_type` | dict[str, float] | P per attack type | drift (per-type signal) |
| `adapted` | bool | Whether adaptation fired | ml (trigger retrain) |
| `adapted_type` | str \| None | Which attack type triggered it | ml (which model to retrain) |
| `feature_subset` | np.ndarray | Feature indices used | drift (which features consumed) |
| `transition_matrix` | np.ndarray | Current HMM transition matrix | audit, drift |

---

## Module 1 — Drift (Abhinandh)

**Branch:** `abhinandh-work`

### Consumes from `ids`:
- `p_by_type` — per-attack-type probabilities (drift signal input)
- `feature_subset` — which features were used (for explainability)
- `adapted` / `adapted_type` — when adaptation happened (for audit)

### Produces for `ml`:
- `drift_confirmed: bool` — KSWIN/persistence gate confirmed drift
- `adapt_recommended: bool` — whether `ml` should retrain
- `drift_event: dict` — batch_id, timestamp, attack_type, p_values, ks_statistic

### Suggested Interface

```python
# ids/drift/detectors.py (to be implemented by Abhinandh)

class DriftEngine:
    def __init__(self, persistence_threshold=3, cooldown_batches=5):
        ...
    
    def update(self, p_by_type: dict, feature_subset: np.ndarray,
               ids_adapted: bool, ids_adapted_type: str) -> dict:
        """
        Returns:
            {
                "drift_confirmed": bool,
                "adapt_recommended": bool,
                "drift_event": {...},
            }
        """
        ...
```

### KSWIN Detector (to implement)
- Per-feature KSWIN on importance profiles
- Alpha = 0.05, window = 12 batches
- Drop-in replacement for ADWIN

### Persistence Gate (to implement)
- P ≥ 3 consecutive alarms
- Cooldown window (5 batches)
- Mirror `ids/models/detection_state.py` logic

---

## Module 3 — ML (Kartik)

**Branch:** `kartik-work`

### Consumes from `ids`:
- `adapted: bool` — trigger retraining
- `adapted_type: str` — which attack type triggered it
- `predicted_label: int` — ground truth proxy for online learning
- `p_by_type: dict` — confidence scores

### Produces:
- Updated model weights (checkpoint per version)
- Evaluation metrics (accuracy, F1, precision, recall, FPR)
- Adaptation count (baseline vs proposed comparison)

### Suggested Interface

```python
# ids/models/online_detector.py (exists — numpy SGD)
# ids/models/feature_reduction.py (exists — MI selection)

class MLTrainer:
    def __init__(self, feature_reducer, online_detector):
        ...
    
    def on_adaptation(self, adapted_type: str, recent_window: tuple):
        """
        Called when ids signals adapted=True.
        Reset model + relearn on recent window.
        """
        ...
    
    def on_batch(self, X_batch, y_batch):
        """Passive learn_batch during MONITOR."""
        ...
    
    def evaluate(self) -> dict:
        """Return accuracy, F1, precision, recall, FPR, adaptation_count."""
        ...
```

### Checkpointing

Save models per version (`ids/models/checkpoints/v{int}.pkl`):
- One checkpoint per adaptation
- Track which `ids` batch triggered each checkpoint
- Support rollback to previous version

### Evaluation Metrics

| Metric | Definition |
|--------|------------|
| Accuracy | (TP + TN) / (TP + TN + FP + FN) |
| Precision | TP / (TP + FP) |
| Recall | TP / (TP + FN) |
| F1 | 2 × Precision × Recall / (Precision + Recall) |
| FPR | FP / (FP + TN) |
| Detection Latency | Batches from attack start to first alarm |
| Adaptation Count | Number of model rebuilds |
| Adaptation Reduction | 1 - (proposed_adaptations / baseline_adaptations) |

---

## Module 2 — UI + Testing (Amrutha)

**Branch:** `amrutha-work`

### Consumes from `ids`:
- All `DetectionResult` fields (for dashboard display)
- `drift_event` from `drift` module (for alert timeline)

### Produces:
- SOC dashboard (terminal + HTML)
- Confusion matrices, heatmaps
- Test cases, evaluation report

### Suggested Interface

```python
# ids/dashboard/terminal_dashboard.py (exists — TerminalDashboard)

class TestingFramework:
    def __init__(self):
        ...
    
    def record_result(self, result: DetectionResult, drift_event: dict):
        """Log result for metrics computation."""
        ...
    
    def compute_metrics(self) -> dict:
        """Return accuracy, F1, confusion matrix, etc."""
        ...
    
    def export_report(self, path: str):
        """Export HTML report."""
        ...
```

### Dashboard Elements

| Element | Source |
|---------|--------|
| Threat banner | `state` in (ALARM, CONFIRM, ADAPT) → "THREAT DETECTED" |
| Batches processed | `batch_id` |
| Adaptations triggered | `adapted == True` count |
| Drift events | `drift_confirmed` from drift module |
| Running accuracy | TP/TN comparison against ground truth |
| Per-type adaptation breakdown | `adaptations_by_type` from `ids` |

### HTML Report

Export via `dashboard.export_html("soc_report.html")`:
- Threat banner (normal / threat)
- Metrics cards (batches, adaptations, drift events, accuracy)
- Recent activity table (batch, phase, state, pred type, adapted, P(ATTACK))
- Adaptation alerts table (time, batch, type, P(ATTACK))

---

## Integration Sequence Diagram

```
Batch t arrives
    │
    ▼
ids.detect(batch) ─────────────────────────────┐
    │                                          │
    ├─► P(attack_type) ───────────────────────►│ drift module
    ├─► adapted=True, adapted_type ────────────┼─► ml module: reset + retrain
    ├─► state, p_attack ───────────────────────┼─► ui module: dashboard update
    ├─► feature_subset ────────────────────────┼─► drift module: which features
    └─► result logged ─────────────────────────┼─► ui: audit log, HTML report
                                               │
    ml learns on batch (passive) ──────────────┘
    drift evaluates (KS window) ───────────────┘
    ui renders (threat banner, metrics) ────────┘
```

---

## January Checklist

### Week 1: Interface Freeze
- [ ] Agree on `DetectionResult` schema (done — see above)
- [ ] Agree on batch format (20 features, numpy float32 array)
- [ ] Agree on label encoding (0 = benign/probing, 1 = DDoS)
- [ ] Agree on checkpoint format and path

### Week 2: Module Integration
- [ ] `ml` consumes `ids.adapted` → triggers `model.reset()` + `learn_batch()`
- [ ] `drift` consumes `ids.p_by_type` → emits `drift_confirmed`
- [ ] `ui` consumes all `ids` fields → dashboard + HTML report
- [ ] End-to-end stream test on synthetic data

### Week 3: Benchmarking
- [ ] Baseline (adapt on every alarm) vs Proposed (persistence gate)
- [ ] Multi-version shards v1-v4
- [ ] Cross-dataset (CIC-DDoS2019, LSNM2024, DDoS-Sandbox)

### Week 4: Documentation & Demo
- [ ] Final report, paper, presentation
- [ ] Rehearse live demo
- [ ] Viva preparation

---

## Collaborator Access

Before January integration can begin, collaborator access must be granted:

1. Log in to GitHub.com as `MiniProjectGroup8PTA23` (repo owner)
2. Go to `Settings → Collaborators → Add people`
3. Add: `IhaveNoName03` (Sidharth), plus Abhinandh, Amrutha, Kartik's GitHub usernames
4. Each teammate accepts the invite
5. Teammates can then push to their branch (`abhinandh-work`, `amrutha-work`, `kartik-work`)

Branches are already created on `origin` (based on `main`) and waiting.

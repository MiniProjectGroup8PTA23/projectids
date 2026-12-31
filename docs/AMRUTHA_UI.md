# Module 2 — SOC Dashboard UI, Visualization and Integration

> **Branch:** `amrutha-work`  
> **Owner:** Amrutha Sivani T.B (PTA23CC015)  
> **Repository:** MiniProjectGroup8PTA23/projectids  
> **Based on:** `main` (empty branch, ready for implementation)

---

## Overview

Module 2 owns the **SOC dashboard, visualization, and integration**. The responsibility is to present detection results, drift events, and adaptation events to a security analyst in real time, and to produce test reports for evaluation.

This branch is currently **empty**. All December deliverables below need to be implemented here.

---

## December Deliverables

### 1. Terminal Dashboard (`ids/dashboard/terminal_dashboard.py`)

**Text-based SOC dashboard** for the December presentation (no `streamlit` dependency — guaranteed to run on any machine).

```
┌─────────────────────────────────────────────────────────────────┐
│              SOC DASHBOARD — DDoS ONLINE IDS (Module 2)         │
├─────────────────────────────────────────────────────────────────┤
│ THREAT BANNER           [THREAT DETECTED — ADAPTATION ACTIVE]   │
├─────────────────────────────────────────────────────────────────┤
│ Batches processed       180                                     │
│ Adaptations triggered   24                                      │
│ Drift events            10                                      │
│ Running accuracy        99.85% (179/180)                        │
├─────────────────────────────────────────────────────────────────┤
│ Batch   Phase                      State          Pred Type     │
│ 6       PHASE 1 — BENIGN/DDoS      ALARM           ATTACK_PROTO  │
│ 7       PHASE 1 — BENIGN/DDoS      CONFIRM         -             │
│ 8       PHASE 1 — BENIGN/DDoS      ADAPT           ATTACK_PROTO  │ YES  0.500
│ ...
│
│ RECENT ADAPTATION ALERTS:                                       │
│  [16:46:45] Batch 8     Type: ATTACK_PROTOCOL   P(ATTACK): 0.500│
└─────────────────────────────────────────────────────────────────┘
```

### 2. HTML Report Export

`dashboard.export_html("ids/dashboard/soc_report.html")` — exports the current dashboard state as a standalone HTML report for documentation and viva presentation.

**Report sections:**
- Threat banner (normal / threat)
- Metrics cards (batches processed, adaptations, drift events, accuracy)
- Recent activity table (batch, phase, state, pred type, adapted, P(ATTACK))
- Adaptation alerts table (time, batch, type, P(ATTACK))

---

## Interface Contract: What Module 2 Receives from `ids`

```python
result = ids.detect_batch(X_batch, batch_id)

# UI module consumes all DetectionResult fields:
result.batch_id           # int — batch counter
result.predicted_label    # int — 0 = benign/probing, 1 = attack
result.predicted_type     # str or None — attack type name
result.state              # DetectionState — WARMUP/MONITOR/ALARM/CONFIRM/ADAPT/COOLDOWN
result.p_attack           # float — P(any ATTACK)
result.p_by_type          # dict[str, float] — P per attack type
result.adapted            # bool — whether adaptation fired
result.adapted_type       # str or None — which attack type triggered it
```

### Drift Module Output (also consumed by UI)

```python
drift_event = {
    "batch_id": int,
    "timestamp": str,
    "attack_type": str,
    "p_values": dict,
    "ks_statistic": float,
    "drift_confirmed": bool,
    "adapt_recommended": bool,
}
```

---

## Suggested File Structure

```
ids/dashboard/
├── __init__.py              # Package exports
├── terminal_dashboard.py    # Terminal SOC dashboard + HTML report export
└── testing.py               # Test cases, confusion matrix, metrics computation (optional)
```

**Note:** `terminal_dashboard.py` already exists on `sidharth-work` (commit c09e5da) as a reference implementation. You can copy/adapt it here.

---

## Testing

Suggested test cases for Module 2:

| Test | Description |
|------|-------------|
| UI-01 | Dashboard renders all metrics correctly |
| UI-02 | Threat banner shows alert during attack |
| UI-03 | HTML report exports without errors |
| UI-04 | Adaptation alerts are logged correctly |
| UI-05 | Accuracy calculation matches ground truth |

---

## Git Workflow for This Branch

```bash
# On amrutha-work
git checkout amrutha-work

# Implement dashboard code
git add ids/dashboard/
git commit -m "Add SOC dashboard terminal UI + HTML export"

# Push (only when told to)
git push origin amrutha-work
```

---

## Integration Points

### With Module 4 (IDS — Sidharth)
- Consumes: all `DetectionResult` fields from `ids.detect_batch()`
- `p_attack` → threat level display
- `predicted_type` → attack type in dashboard
- `adapted` / `adapted_type` → adaptation alert

### With Module 1 (Drift — Abhinandh)
- Consumes: `drift_confirmed`, `drift_event` from drift module
- Shows drift detection events in alert timeline
- Shows KS statistic values

### With Module 3 (ML — Kartik)
- Consumes: accuracy, F1, precision, recall metrics from ML module
- Displays running accuracy in dashboard metrics
- Shows confusion matrix in HTML report

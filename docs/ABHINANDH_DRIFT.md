# Module 1 — Drift Detection (Abhinandh Mathew)

> **Branch:** `abhinandh-work`  
> **Owner:** Abhinandh Biju Mathew (PTA23CC002) — Drift Head  
> **Repository:** MiniProjectGroup8PTA23/projectids  
> **Based on:** `main` (empty branch, ready for implementation)

---

## Overview

Module 1 owns the **drift detection engine**. The responsibility is to detect when traffic statistics have structurally changed (concept drift) and confirm that the change is real before triggering model adaptation.

This branch is currently **empty**. All December deliverables below need to be implemented here.

---

## December Deliverables

### 1. Feature Importance Monitor

**UME_CDD-inspired permutation-importance monitor.** The hypothesis: distributional change first appears as shifts in feature importance profiles, not raw values.

```
Input:  sliding window of (X, y) pairs
Output: normalised feature importance profile (sums to 1)
```

### 2. Drift Confirmation Gate

**Persistence gate:** Confirm drift only after P consecutive alarms, followed by a cooldown period. Prevents retraining on short-lived traffic spikes.

### 3. KSWIN / ADWIN Drift Detectors

Per-feature drift detectors on importance profiles.

---

## Interface Contract: What Module 1 Receives from `ids`

The `ids` component (Sidharth's branch `sidharth-work`) exposes per-batch:

```python
result = ids.detect_batch(X_batch, batch_id)

# Drift module consumes:
result.p_by_type          # dict: P(attack_type | batch) per type — drift signal input
result.feature_subset     # np.ndarray: which features were used (for explainability)
result.adapted            # bool: whether ids adapted (for audit)
result.adapted_type       # str: which attack type triggered adaptation (for audit)
```

### Drift Module Output (to ML)

```python
{
    "drift_confirmed": bool,      # KSWIN + persistence gate confirmed drift
    "adapt_recommended": bool,    # whether ML should retrain
    "drift_event": {
        "batch_id": int,
        "timestamp": str,
        "attack_type": str,       # which type was dominant
        "p_values": dict,         # P per attack type at detection
        "ks_statistic": float,    # KS test statistic
    },
}
```

---

## Integration Points

### With Module 4 (IDS — Sidharth)
- Consumes: `p_by_type`, `feature_subset`, `adapted`, `adapted_type` from `ids.detect_batch()`
- The HMM in `ids` already outputs state probabilities; drift module uses these as the detection signal

### With Module 3 (ML — Kartik)
- Produces: `drift_confirmed`, `adapt_recommended`, `drift_event`
- ML module listens for `adapt_recommended=True` and triggers `model.reset()` + `learn_batch()`

### With Module 2 (UI — Amrutha)
- Produces: drift events for the dashboard alert timeline
- UI shows: drift detection events, KS statistic values, confirmation status

---

## Suggested File Structure

```
ids/drift/
├── __init__.py              # Package exports
├── feature_importance_monitor.py   # UME_CDD importance monitor
├── detectors.py             # KSWIN/ADWIN detectors + DriftConfirmation
└── drift_evaluator.py       # Ground-truth evaluation: delay, precision, recall, FPR (optional)
```

**Note:** `feature_importance_monitor.py` and `DriftConfirmation` already exist on `sidharth-work` (commit c09e5da) as reference implementations. You can copy/adapt them here.

---

## Testing

Suggested test cases for Module 1:

| Test | Description |
|------|-------------|
| Drift-01 | KSWIN detects abrupt distribution shift |
| Drift-02 | Persistence gate confirms after P alarms |
| Drift-03 | Cooldown suppresses rapid re-adaptation |
| Drift-04 | Feature importance profile shifts before raw values |
| Drift-05 | No false confirmation on benign variance |

---

## Git Workflow for This Branch

```bash
# On abhinandh-work
git checkout abhinandh-work

# Implement drift detection code
git add ids/drift/
git commit -m "Add drift detection: FIM + KSWIN + persistence gate"

# Push (only when told to)
git push origin abhinandh-work
```

---

## References

- UME_CDD: Drago et al. 2026 (feature importance drift detection)
- KSWIN: Frías-Blanco et al. (Kolmogorov-Smirnov Windowing)
- ADWIN: Bifet & Gavaldà (Adaptive Windowing)
- KS test: Kolmogorov-Smirnov two-sample test

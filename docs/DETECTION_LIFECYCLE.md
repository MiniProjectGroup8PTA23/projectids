# Detection State Machine — Technical Reference

> **Module:** Module 4 — IDS Engine  
> **Owner:** Sidharth Dileep (PTA23CC054)  
> **Branch:** `sidharth-work`  
> **File:** `ids/models/detection_state.py`

---

## Overview

Replaces the ad-hoc streaming loop with an explicit **finite-state machine** governing the detection/adaptation lifecycle:

```
WARMUP   → MONITOR → ALARM → CONFIRM → ADAPT → COOLDOWN → MONITOR
```

## States

| State | Entry Condition | Exit Condition | Action |
|-------|----------------|----------------|--------|
| **WARMUP** | Initial state | `batch_in_state ≥ warmup_batches` | → MONITOR |
| **MONITOR** | After warmup | P(attack) ≥ threshold → ALARM | Monitor, compute P(attack) |
| **ALARM** | First alarm above threshold | P sustained ≥ confirm_batches → CONFIRM; else → MONITOR | Candidate detection |
| **CONFIRM** | Persistent alarm | → ADAPT | Confirmed attack |
| **ADAPT** | Confirmed attack | → COOLDOWN | Model adaptation fires |
| **COOLDOWN** | Post-adaptation | `batch_in_state ≥ cooldown_batches` → MONITOR | Suppress new alarms |

## Default Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| warmup_batches | 4 | Batches in WARMUP before MONITOR |
| confirm_batches | 2 | Consecutive batches above threshold for CONFIRM |
| cooldown_batches | 5 | Batches in COOLDOWN before MONITOR |
| per_type_cooldown | True | Track cooldown per attack type |

## State Transition Details

### WARMUP → MONITOR
After collecting `warmup_batches` batches, no detection occurs during warmup.

### MONITOR → ALARM
In MONITOR, if `P(attack_type) ≥ threshold` for any type:
- Select the highest-probability attack type as the alarm candidate
- Enter ALARM with that type
- Increment `alarm_count`

If nothing is above threshold, reset all consecutive counters to 0.

### ALARM → CONFIRM
If the same attack type stays above threshold:
- Increment `consecutive_above_threshold[type]`
- When count ≥ `confirm_batches`: enter CONFIRM

If a different type is now above threshold:
- Switch to that type's alarm

If nothing is above threshold:
- Reset all counters, return to MONITOR

### CONFIRM → ADAPT
Immediately on entering CONFIRM, move to ADAPT:
- `adaptation_count += 1`
- `adaptations_by_type[type] += 1`
- `cooldown_remaining[type] = cooldown_batches`

### ADAPT → COOLDOWN
Immediately on entering ADAPT:
- Enter COOLDOWN with the adapted type

### COOLDOWN → MONITOR
After `cooldown_batches` batches in COOLDOWN:
- Reset all consecutive counters
- Return to MONITOR

## Per-Type Cooldown

When `per_type_cooldown=True` (default), cooldown is tracked per attack type:
- `cooldown_remaining[type]` counts down independently
- A different attack type can trigger adaptation while another type is in cooldown
- This prevents one attack type from blocking detection of another

## Lifecycle Info Return

`update(attack_probs, thresholds)` returns:

```python
{
    "previous_state": str,           # Previous state name
    "new_state": str,                # New state name
    "transitioned": bool,            # Whether state changed
    "adapted": bool,                 # Whether adaptation fired
    "adapted_type": str | None,      # Which attack type triggered adaptation
    "cooldown_remaining": dict,      # Per-type cooldown counts
    "confirmed_attack_type": str | None,
    "consecutive_above_threshold": dict,
    "batches_seen": int,
    "adaptation_count": int,
    "alarm_count": int,
}
```

## Example Usage

```python
from ids.models import DetectionLifecycle, GameTheoreticThreshold

gt = GameTheoreticThreshold(C_adapt=1.0, C_miss=10.0)
lc = DetectionLifecycle(warmup_batches=4, confirm_batches=2, cooldown_batches=3)

thresholds = {
    "ATTACK_VOLUMETRIC": gt.threshold_for("ATTACK_VOLUMETRIC"),
    "ATTACK_PROTOCOL": gt.threshold_for("ATTACK_PROTOCOL"),
    "ATTACK_APPLICATION": gt.threshold_for("ATTACK_APPLICATION"),
    "ATTACK_REFLECTION": gt.threshold_for("ATTACK_REFLECTION"),
}

# Per batch
attack_probs = {
    "ATTACK_VOLUMETRIC": 0.02,
    "ATTACK_PROTOCOL": 0.85,
    "ATTACK_APPLICATION": 0.01,
    "ATTACK_REFLECTION": 0.01,
}

info = lc.update(attack_probs, thresholds)

if info["adapted"]:
    print(f"Adapted for {info['adapted_type']}")
    # → ml module: model.reset() + learn_batch()
```

## Audit Trail

`lc.summary()` returns:
- `state` — current state
- `batches_seen` — total batches processed
- `adaptation_count` — total adaptations
- `alarm_count` — total alarms
- `adaptations_by_type` — per-type adaptation counts
- `cooldown_remaining` — per-type cooldown values
- `state_history` — list of (batch_id, state, attack_type) tuples

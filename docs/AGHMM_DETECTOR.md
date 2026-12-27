# AGHMM Detector — Technical Reference

> **Module:** Module 4 — IDS Engine  
> **Owner:** Sidharth Dileep (PTA23CC054)  
> **Branch:** `sidharth-work`  
> **File:** `ids/models/aghmm_detector.py`  
> **Depends on:** `hmm_detector.py`, `game_theoretic.py`, `detection_state.py`, `adversarial.py`

---

## Overview

The **AGHMMDetector** (Adversarial Game-Theoretic Hidden Markov Model) is the orchestrator that combines all detection components into a single pipeline. It is the main entry point for the `ids` component.

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    AGHMMDetector                            │
│  ┌─────────────┐  ┌──────────────┐  ┌─────────────────┐    │
│  │ GaussianHMM │  │ GameTheoretic│  │ DetectionLifecycle│    │
│  │ (6 states)  │  │ Threshold    │  │ (WARMUP→COOLDOWN) │    │
│  └──────┬──────┘  └──────┬───────┘  └────────┬────────┘    │
│         │                │                   │              │
│         ▼                ▼                   ▼              │
│  ┌─────────────────────────────────────────────────────┐    │
│  │       MovingTargetFeatureSelector                   │    │
│  │         (random feature subspace per batch)         │    │
│  └─────────────────────────────────────────────────────┘    │
│         │                                                   │
│         ▼                                                   │
│  ┌─────────────────────────────────────────────────────┐    │
│  │       AttackerStrategyInference                     │    │
│  │         (Hedge-based mixed-strategy inference)      │    │
│  └─────────────────────────────────────────────────────┘    │
│         │                                                   │
│         ▼                                                   │
│  ┌─────────────────────────────────────────────────────┐    │
│  │         HedgeThresholdAdapter (per type)            │    │
│  │         (regret-minimizing adaptation thresholds)   │    │
│  └─────────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────┘
```

## Data Flow Per Batch

```
1. MovingTargetFeatureSelector.select(batch_id)
   → Returns random feature subset S_t (deterministic given batch_id)

2. X_sub = X_batch[:, S_t]
   → Project batch to selected features

3. GaussianHMM.forward(X_sub)
   → Returns alpha (per-sample state probabilities)
   → P(attack_type) = mean over samples per type

4. Viterbi decoding
   → Most likely state per sample
   → predicted_label = 1 if any attack state, else 0
   → predicted_type = state name if attack, else None

5. AttackerStrategyInference.update(batch_id, path)
   → Update empirical attack-type frequencies
   → dominant_attack_type() = currently favored type

6. HedgeThresholdAdapter.sample_threshold() per type
   → Sample p* from weight distribution per attack type

7. DetectionLifecycle.update(p_by_type, thresholds)
   → State transition (WARMUP→MONITOR→ALARM→CONFIRM→ADAPT→COOLDOWN)
   → Returns adapted flag + adapted_type

8. GaussianHMM.adapt_transition_matrix(observed_transitions)
   → Online update of transition matrix from observed states

9. HedgeThresholdAdapter.update(chosen_index, loss)
   → Update weights based on observed loss
   → Loss: 0.1 (correct adapt), 1.0 (false adapt), 0.8 (missed attack), 0.2 (neutral)
```

## GaussianHMM States

| State Index | State Name | Description |
|-------------|------------|-------------|
| 0 | BENIGN | Normal background traffic |
| 1 | PROBING | Reconnaissance / low-volume precursors |
| 2 | ATTACK_VOLUMETRIC | UDP / ICMP flood (bandwidth saturation) |
| 3 | ATTACK_PROTOCOL | SYN / ACK flood (connection table exhaustion) |
| 4 | ATTACK_APPLICATION | HTTP / Slowloris (low-and-slow) |
| 5 | ATTACK_REFLECTION | DNS / NTP / SSDP amplification (spoofed source) |

## DetectionResult Schema

```python
@dataclass
class DetectionResult:
    batch_id: int                    # Batch counter
    predicted_label: int             # 0 = BENIGN/PROBING, 1 = any ATTACK
    predicted_type: str | None       # Attack type name or None
    state: DetectionState            # WARMUP/MONITOR/ALARM/CONFIRM/ADAPT/COOLDOWN
    p_attack: float                  # P(any ATTACK state | batch)
    p_by_type: dict[str, float]      # P per attack type
    adapted: bool                    # Whether adaptation fired
    adapted_type: str | None         # Which attack type triggered adaptation
    feature_subset: np.ndarray       # Feature indices used (moving target)
    transition_matrix: np.ndarray    # Current HMM transition matrix (audit)
```

## Example Usage

```python
from ids.models import AGHMMDetector
import numpy as np

# Initialize
detector = AGHMMDetector(
    n_features=20,
    subset_size=15,
    hedge_eta=0.1,
    confirm_batches=2,
    cooldown_batches=3
)

# Warm-up on labeled data (labels: 0=BENIGN, 1=PROBING, 2-5=attack types)
detector.fit_warmup(X_warmup, y_warmup)

# Stream detection
for batch_id, X_batch in enumerate(stream):
    result = detector.detect_batch(X_batch, batch_id=batch_id)

    if result.adapted:
        print(f"Batch {result.batch_id}: ADAPT for {result.adapted_type}")
        # → ml module: model.reset() + learn_batch(recent_window)

    print(f"  P(ATTACK)={result.p_attack:.3f}, type={result.predicted_type}")
    print(f"  State={result.state}, batches={result.batch_id}")

# Get audit report
report = detector.get_report()
print(f"Total adaptations: {report['adaptation_count']}")
print(f"By type: {report['adaptations_by_type']}")
print(f"Attacker strategy: {report['attacker_strategy']['strategy']}")
```

## Hedge Regret-Minimization Details

Each attack type has its own `HedgeThresholdAdapter` with a candidate grid of thresholds:

| Attack Type | Candidates | Default Multiplier |
|-------------|-----------|-------------------|
| VOLUMETRIC | [0.05, 0.09, 0.12, 0.15] | 1.0 |
| PROTOCOL | [0.06, 0.10, 0.13, 0.16] | 1.1 |
| APPLICATION | [0.08, 0.12, 0.16, 0.20] | 1.5 |
| REFLECTION | [0.07, 0.11, 0.14, 0.18] | 1.2 |

Loss function (per batch, per type):
- `0.1` — correct adaptation (adapted + was attack + correct type)
- `1.0` — false adaptation (adapted + was not attack)
- `0.8` — missed attack (not adapted + was attack + dominant type)
- `0.2` — neutral (otherwise)

Weight update: `w_i *= exp(-eta * loss_i)`, renormalized.

Regret bound: `O(sqrt(T * log N))` where T = batches, N = candidates.

## Online Transition Matrix Adaptation

After each batch, the HMM transition matrix `A` is updated toward empirical transition frequencies:

```
A = (1 - lr) * A + lr * empirical_transitions
row_normalize(A)
```

Default `learning_rate = 0.02`. This lets the HMM track changes in attacker behavior (e.g., switching from volumetric to application-layer floods).

## Feature Explainability

`GaussianHMM.explain_drift(X)` returns per-attack-type feature contribution scores using standardized effect size:

```
effect[j] = |mu_attack[j] - mu_benign[j]| / std_benign[j]
```

Higher values = more discriminative feature for that attack type. Useful for explaining drift to SOC analysts.

---

## Testing

All 7 tests in `test_aghmm.py` pass:

| Test | Description |
|------|-------------|
| TC-01 | HMM detects all four attack types (P > 0.5 on attack, < 0.3 on benign) |
| TC-02 | No false positives on benign (FPR < 0.2) |
| TC-03 | Hedge weights shift after repeated losses |
| TC-04 | Moving-target selector is deterministic per batch_id |
| TC-05 | Lifecycle transitions correctly |
| TC-06 | Full pipeline detects and adapts |
| TC-07 | Per-type thresholds differ (APPLICATION > VOLUMETRIC) |

Run: `python3 test_aghmm.py`

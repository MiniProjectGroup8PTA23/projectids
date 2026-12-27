# Attacker Strategy Inference — Technical Reference

> **Module:** Module 4 — IDS Engine  
> **Owner:** Sidharth Dileep (PTA23CC054)  
> **Branch:** `sidharth-work`  
> **File:** `ids/models/adversarial.py` (class: `AttackerStrategyInference`)

---

## Overview

Infers the attacker's **mixed strategy** (probability distribution over attack types) from observed HMM state sequences. The defender can best-respond by allocating more adaptation budget to the type the attacker is currently favoring.

## Algorithm

For each batch, the Viterbi state sequence is analyzed:

```
counts[type] = number of samples in that attack state
total_attack = sum of counts across all attack types

strategy[type] = counts[type] / total_attack   (if total_attack > 0)
```

If no attack is observed in a batch, the strategy decays toward uniform:
```
strategy[type] *= 0.9
normalize(strategy)
```

A sliding window of the last `window_size` batches (default 20) is maintained.

## Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| window_size | 20 | Number of batches in inference window |

## Output

`strategy` dict — probability distribution over attack types:

```python
{
    "ATTACK_VOLUMETRIC": 0.25,
    "ATTACK_PROTOCOL": 0.50,
    "ATTACK_APPLICATION": 0.20,
    "ATTACK_REFLECTION": 0.05,
}
```

`dominant_attack_type()` — returns the attack type with the highest probability.

## State Index Mapping

| Index | State |
|-------|-------|
| 0 | BENIGN |
| 1 | PROBING |
| 2 | ATTACK_VOLUMETRIC |
| 3 | ATTACK_PROTOCOL |
| 4 | ATTACK_APPLICATION |
| 5 | ATTACK_REFLECTION |

Only indices 2-5 (attack states) contribute to the strategy inference.

## Example Usage

```python
from ids.models.adversarial import AttackerStrategyInference

inference = AttackerStrategyInference(window_size=20)

# Per batch, after Viterbi decoding:
inference.update(batch_id, viterbi_path)

dominant = inference.dominant_attack_type()
print(f"Attacker is favoring: {dominant}")
print(f"Strategy: {inference.strategy}")

# Allocate more adaptation budget to dominant type
if dominant == "ATTACK_APPLICATION":
    # Lower threshold for application attacks
    pass
```

## Integration Point

The `ids` module calls `strategy_inference.update()` inside `detect_batch()`. The dominant attack type can be used by the `ml` module to prioritize which model weights to protect or retrain.

# Moving-Target Feature Selection — Technical Reference

> **Module:** Module 4 — IDS Engine  
> **Owner:** Sidharth Dileep (PTA23CC054)  
> **Branch:** `sidharth-work`  
> **File:** `ids/models/adversarial.py` (class: `MovingTargetFeatureSelector`)

---

## Overview

**Moving-target defense** for feature space: the IDS randomly rotates which subset of features it presents to the HMM each batch, preventing the attacker from overfitting to a fixed feature set.

## Algorithm

```
S_t ~ Uniform({S ⊆ {1..n} : |S| = k})
```

Where:
- `n` = total features after ExtraTrees reduction (typically 20)
- `k` = subset size presented to HMM each batch (default 15)
- `S_t` = feature subset used at batch t

## Deterministic Reproducibility

The random seed is derived from the batch ID:

```python
rng = np.random.RandomState(seed + batch_id)
indices = rng.choice(n_features, size=subset_size, replace=False)
return np.sort(indices)
```

This means:
- Same `batch_id` → same feature subset (deterministic)
- Different `batch_id` → different subset (moving target)
- Both sender (IDS) and receiver (ML/Drift) can reproduce the same subset if needed

## Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| n_features | 20 | Total features after reduction |
| subset_size | 15 | Features presented to HMM per batch |
| seed | 42 | Base seed for reproducibility |

## Why Moving Target?

**Without moving target:** Attacker observes which features the IDS uses and crafts evasion attacks that manipulate only those features while keeping others benign-looking.

**With moving target:** The feature subset changes every batch. An attacker cannot reliably manipulate the right features because they don't know which ones will be used next. This forces the attacker to perturb more features, increasing their cost and detection risk.

## Integration

Used inside `AGHMMDetector.detect_batch()`:

```python
feature_selector = MovingTargetFeatureSelector(n_features=20, subset_size=15)

# Per batch:
feature_subset = feature_selector.select(batch_id)
X_sub = X_batch[:, feature_subset]  # Only these features go to HMM
```

The `feature_subset` is included in `DetectionResult` for auditability — the ML and Drift modules know exactly which features were used.

## Limitations

- Reduces the effective feature dimensionality seen by the HMM (k < n)
- May slightly reduce detection sensitivity if k is too small
- Recommended: k ≈ 70-80% of n (e.g., 15 of 20)

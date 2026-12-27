# Module 3 — Feature Reduction and Online Machine Learning

> **Branch:** `kartik-work`  
> **Owner:** Kartik Anil (PTA23CC036)  
> **Repository:** MiniProjectGroup8PTA23/projectids  
> **Based on:** `main` (empty branch, ready for implementation)

---

## Overview

Module 3 owns the **training pipeline and model lifecycle**. The responsibility is to train the initial model, perform incremental learning on streaming data, and retrain only when drift is confirmed by the `ids` + `drift` modules.

This branch is currently **empty**. All December deliverables below need to be implemented here.

---

## December Deliverables

### 1. Feature Reduction (`ids/models/feature_reduction.py`)

**Feature selection using mutual information** (NumPy-only, no `sklearn`/`ExtraTrees` dependency).

```
Input:  feature matrix X (n_samples, n_features), labels y
Output: top-k features ranked by mutual information with label
```

**API:**
```python
from ids.models.feature_reduction import FeatureReducer

reducer = FeatureReducer(n_features=20)
reducer.fit(X_train, y_train, feature_names=feature_names)
X_reduced = reducer.transform(X_test)

# Disk caching
reducer.save("cache/reducer.pkl")
reducer = FeatureReducer.load("cache/reducer.pkl")
# or:
reducer = FeatureReducer.load_or_fit("cache/reducer.pkl", X, y, feature_names)
```

### 2. Online DDoS Detector (`ids/models/online_detector.py`)

**NumPy-based incremental SGD logistic regression** (no `river` dependency).

```
Input:  feature vectors (streaming)
Output: binary predictions (BENIGN/DDoS) + probabilities
```

**API:**
```python
from ids.models.online_detector import OnlineDDoSDetector

detector = OnlineDDoSDetector(n_features=20, learning_rate=0.01)

# Initial training
detector.learn_batch(X_warmup, y_warmup)

# Streaming: passive learn on every batch
detector.learn_batch(X_batch, y_batch)

# Inference
pred = detector.predict_one(x)
proba = detector.predict_proba_one(x)

# On confirmed drift: hard reset + relearn
detector.reset()
detector.learn_batch(X_recent_window, y_recent_window)

# Checkpoint
detector.save("checkpoints/v1.pkl")
detector = OnlineDDoSDetector.load("checkpoints/v1.pkl")
```

**Key design decisions:**
- SGD logistic regression with standardisation
- `learn_batch()` does SGD updates per sample (no full retrain)
- `reset()` discards weights and reinitialises
- `save()`/`load()` via pickle for checkpointing

### 3. Training Pipeline & Evaluation

**ML Trainer** (to implement):
- Warm-up training on first N batches
- Passive `learn_batch()` during MONITOR (no reset)
- Full retrain on CONFIRMED drift (from `ids` + `drift`)
- Checkpoint registry (one checkpoint per adaptation)
- Evaluation metrics: accuracy, F1, precision, recall, FPR, detection latency, adaptation count

---

## Interface Contract: What Module 3 Receives from `ids`

The `ids` component (Sidharth's branch `sidharth-work`) exposes per-batch:

```python
result = ids.detect_batch(X_batch, batch_id)

# ML module consumes:
result.adapted            # bool — whether adaptation fired (trigger retrain)
result.adapted_type       # str or None — which attack type triggered it
result.predicted_label    # int — 0 = benign/probing, 1 = attack (training label)
result.predicted_type     # str or None — attack type name
result.p_attack           # float — P(any ATTACK)
result.p_by_type          # dict[str, float] — P per attack type (confidence scores)
```

### ML Module Output (to UI)

```python
{
    "accuracy": float,
    "f1": float,
    "precision": float,
    "recall": float,
    "fpr": float,
    "adaptation_count": int,
    "adaptations_by_type": dict,
    "detection_latency": int,  # batches from attack start to first alarm
    "checkpoint_version": int,
}
```

---

## Suggested File Structure

```
ids/models/
├── online_detector.py         # NumPy incremental SGD classifier
├── feature_reduction.py       # Mutual information feature selection
├── trainer.py                 # MLTrainer class (to implement)
├── checkpoint_registry.py     # Per-version model checkpoints (to implement)
└── evaluator.py               # Evaluation metrics (to implement)
```

**Note:** `online_detector.py` and `feature_reduction.py` already exist on `sidharth-work` (commit c09e5da) as reference implementations. You can copy/adapt them here.

---

## Testing

Suggested test cases for Module 3:

| Test | Description |
|------|-------------|
| ML-01 | OnlineDDoSDetector learns and predicts correctly |
| ML-02 | FeatureReducer selects top-k features |
| ML-03 | Reset + relearn works after drift |
| ML-04 | Checkpoint save/load round-trip |
| ML-05 | Evaluation metrics computed correctly |
| ML-06 | Adaptation count matches ids adaptations |

---

## Git Workflow for This Branch

```bash
# On kartik-work
git checkout kartik-work

# Implement ML pipeline code
git add ids/models/
git commit -m "Add ML pipeline: online detector + feature reducer + trainer"

# Push (only when told to)
git push origin kartik-work
```

---

## Integration Points

### With Module 4 (IDS — Sidharth)
- Consumes: `adapted`, `adapted_type`, `predicted_label`, `p_by_type` from `ids.detect_batch()`
- On `adapted=True`: `model.reset()` + `learn_batch(recent_window)`

### With Module 1 (Drift — Abhinandh)
- Consumes: `drift_confirmed`, `adapt_recommended` from drift module
- These should align with `ids.adapted` (both confirm drift)

### With Module 2 (UI — Amrutha)
- Produces: accuracy, F1, precision, recall, FPR, adaptation count
- UI shows: running accuracy in metrics dashboard
- Produces: confusion matrix data for HTML report

---

## References

- River: online ML library (reference for SGD logistic regression API)
- Kayambu et al.: DDoS-relevant feature selection via ExtraTrees
- Mutual information: feature selection for high-dimensional data

# API Reference — Complete Module Index

> **Module:** All (Group 4)  
> **Branch:** `sidharth-work` (authoritative)

---

## ids.models.aghmm_detector — AGHMM Orchestrator

### Classes

#### `AGHMMDetector(n_features=20, subset_size=15, hedge_eta=0.1, confirm_batches=2, cooldown_batches=5)`

Main entry point for the `ids` component.

**Methods:**
- `setup()` — Initialize all sub-components with default parameters
- `fit_warmup(X, y, feature_names=None)` — Fit HMM on warm-up batch
- `detect_batch(X_batch, batch_id=None)` → `DetectionResult` — Run one batch through full pipeline

**Attributes:**
- `hmm` — `GaussianHMM` instance
- `lifecycle` — `DetectionLifecycle` instance
- `feature_selector` — `MovingTargetFeatureSelector` instance
- `strategy_inference` — `AttackerStrategyInference` instance
- `threshold_adapters` — dict[str, `HedgeThresholdAdapter`]
- `fitted` — bool
- `batch_id_counter` — int
- `detection_history` — list[`DetectionResult`]

#### `DetectionResult`

| Field | Type | Description |
|-------|------|-------------|
| batch_id | int | Batch counter |
| predicted_label | int | 0 = BENIGN/PROBING, 1 = any ATTACK |
| predicted_type | str \| None | Attack type name |
| state | DetectionState | Current lifecycle state |
| p_attack | float | P(any ATTACK) |
| p_by_type | dict[str, float] | P per attack type |
| adapted | bool | Whether adaptation fired |
| adapted_type | str \| None | Which type triggered adaptation |
| feature_subset | np.ndarray | Feature indices used |
| transition_matrix | np.ndarray | HMM transition matrix |

---

## ids.models.hmm_detector — Gaussian HMM

### Class: `GaussianHMM(n_states=6, n_features=0, ...)`

**States:** BENIGN(0), PROBING(1), ATTACK_VOLUMETRIC(2), ATTACK_PROTOCOL(3), ATTACK_APPLICATION(4), ATTACK_REFLECTION(5)

**Methods:**
- `fit(X, labels=None, feature_names=None)` — Fit parameters (supervised MLE or unsupervised init)
- `forward(X)` → (alpha, log_likelihood) — Forward algorithm
- `viterbi(X)` → state indices — Most likely state sequence
- `state_probabilities(X)` → P(state \| obs) per sample
- `attack_type_probabilities(X)` → P per attack type (4 columns)
- `total_attack_probability(X)` → P(any ATTACK) per sample
- `predict_states(X)` → Viterbi state indices
- `predict_labels(X)` → binary DDoS/benign (0/1)
- `predict_attack_types(X)` → per-sample attack type index (-1 if non-attack)
- `adapt_transition_matrix(observed, learning_rate=0.05)` — Online transition update
- `explain_drift(X, reference=None)` → feature contribution scores per attack type
- `state_names(path)` → list of state names
- `attack_type_names(path)` → list of attack type names

**Class Attributes:**
- `STATES` = ["BENIGN", "PROBING", "ATTACK_VOLUMETRIC", "ATTACK_PROTOCOL", "ATTACK_APPLICATION", "ATTACK_REFLECTION"]
- `N_STATES` = 6
- `ATTACK_STATE_IDXS` = [2, 3, 4, 5]

---

## ids.models.game_theoretic — Game-Theoretic Threshold

### Class: `GameTheoreticThreshold(C_adapt=1.0, C_miss=10.0, B_attack=5.0, C_attack=2.0, type_cost_multipliers={...})`

**Methods:**
- `base_threshold()` → float — p* = C_adapt / (C_adapt + C_miss)
- `threshold_for(attack_type)` → float — Per-type threshold with multiplier
- `should_adapt(p_attack, attack_type)` → bool — Adapt decision
- `attacker_attack_probability()` → float — q* = C_adapt / B_attack
- `defender_expected_payoff(p_attack, adapt)` → float
- `summary()` → dict

**Default Per-Type Multipliers:**
- VOLUMETRIC: 1.0, PROTOCOL: 1.1, APPLICATION: 1.5, REFLECTION: 1.2

### Class: `HedgeThresholdAdapter(attack_type, candidates, eta=0.1)`

**Methods:**
- `sample_threshold()` → float — Sample candidate proportional to weights
- `update(chosen_index, loss)` — Multiplicative weights update
- `regret(best_fixed_loss)` → float — Regret vs best fixed threshold
- `summary()` → dict

---

## ids.models.detection_state — Finite-State Lifecycle

### Class: `DetectionLifecycle(warmup_batches=4, confirm_batches=2, cooldown_batches=5, per_type_cooldown=True)`

**States:** WARMUP, MONITOR, ALARM, CONFIRM, ADAPT, COOLDOWN

**Methods:**
- `update(attack_probs, thresholds)` → dict — Advance one batch
- `reset()` — Reset to WARMUP
- `is_monitoring()` → bool
- `is_adapting()` → bool
- `summary()` → dict

**Update Return:**
- previous_state, new_state, transitioned, adapted, adapted_type
- cooldown_remaining (dict), confirmed_attack_type
- consecutive_above_threshold (dict)
- batches_seen, adaptation_count, alarm_count

---

## ids.models.feature_reduction — Feature Selection

### Class: `FeatureReducer(n_features=20)`

Mutual-information-based feature selection (NumPy-only, no sklearn).

**Methods:**
- `fit(X, y, feature_names=None)` — Compute MI, select top-k
- `transform(X)` → np.ndarray — Project to selected features
- `fit_transform(X, y, feature_names=None)` → np.ndarray — Fit + transform
- `save(path)` / `load(path)` — Pickle persistence
- `load_or_fit(cache_path, X, y, feature_names, n_features=20)` — Cache-aware fit

**Attributes:**
- `selected_indices` — list[int]
- `selected_names` — list[str]
- `importances` — np.ndarray

---

## ids.models.online_detector — Online SGD Detector

### Class: `OnlineDDoSDetector(n_features, learning_rate=0.01, feature_subset=None)`

NumPy incremental SGD logistic regression.

**Methods:**
- `learn_one(x, y)` — Single-sample SGD update
- `learn_batch(X, y)` — Batch training
- `predict_one(x)` → int — Binary prediction
- `predict_proba_one(x)` → dict — {0: prob, 1: prob}
- `reset()` — Hard reinitialization
- `save(path)` / `load(path)` — Pickle persistence

**Attributes:**
- `weights`, `bias` — Model parameters
- `x_mean`, `x_std` — Standardization statistics
- `n_samples_seen`, `n_resets`, `is_fitted`

---

## ids.drift.feature_importance_monitor — Drift Detection

### Class: `FeatureImportanceMonitor(n_features, window_size=1000, n_permutations=3, random_state=42)`

**Methods:**
- `update(X, y, model_score_fn)` → np.ndarray \| None — Importance profile or None

### Class: `DriftConfirmation(persistence_threshold=3, cooldown_batches=5)`

**Methods:**
- `update(drift_detected)` → bool — True when drift confirmed
- `reset()`

---

## ids.dashboard.terminal_dashboard — SOC UI

### Class: `TerminalDashboard(width=78)`

**Methods:**
- `update(batch_id, phase, state, predicted_type, adapted, adapted_type, p_attack, y_true=None, y_pred=None)` — Record batch + redraw
- `export_html(path="ids/dashboard/soc_report.html")` — HTML report export

---

## Module-Level Exports (`ids.models.__init__`)

```
AGHMMDetector, DetectionResult,
GaussianHMM, State, STATES, BENIGN_IDX, PROBING_IDX,
ATTACK_VOLUMETRIC_IDX, ATTACK_PROTOCOL_IDX, ATTACK_APPLICATION_IDX,
ATTACK_REFLECTION_IDX, ATTACK_STATE_IDXS, N_STATES,
DEFAULT_PI, DEFAULT_TRANSITION,
HedgeThresholdAdapter, MovingTargetFeatureSelector,
AttackerStrategyInference, GameTheoreticThreshold,
AttackType, ALL_ATTACK_TYPES,
DetectionLifecycle, DetectionState, ALL_STATES,
OnlineDDoSDetector, FeatureReducer
```

Legacy classes (lazy-loaded): `OnlineDDoSDetector`, `FeatureReducer`

# Technical Whitepaper: Online DDoS Intrusion Detection System
## Drift-Aware Adaptation and Performance Optimization
**Version:** 1.2.0
**Status:** Alpha
**Target:** Engineering Review

---

## 1. Abstract
The increasing frequency and sophistication of Distributed Denial of Service (DDoS) attacks necessitates Intrusion Detection Systems (IDS) that can operate in real-time on high-throughput traffic streams. A primary challenge in online IDS is *concept drift*—where the statistical properties of benign and malicious traffic evolve, causing static models to degrade rapidly. This whitepaper details an online IDS architecture that mitigates concept drift through feature-importance-based monitoring and a persistence-gated adaptation mechanism. We demonstrate that this approach reduces unnecessary model retraining cycles by 80% while maintaining classification parity.

---

## 2. Introduction
### 2.1 The Concept Drift Problem
In live network environments, traffic baselines shift due to new applications, infrastructure changes, and evolving attacker behavior. Most existing online IDS models are static; when they fail, they are either retrained manually (high latency) or automatically on every alarm (high resource cost, prone to noise).

### 2.2 Our Solution
This project introduces a "confirm-before-adapt" paradigm. Instead of reacting to every statistical alarm, we monitor the *feature importance profile*. We confirm drift using a persistence gate, ensuring that the model only resets when it is statistically certain that the underlying traffic distribution has structurally changed.

---

## 3. System Architecture & Pipeline
The IDS operates as a streaming pipeline, processing traffic in chronological batches to respect the temporal structure of concept drift.

### 3.1 Pipeline Topology
```mermaid
graph TD
    A[Network Flow Stream] --> B[MinMax Scaling & Label Encoding]
    B --> C[ExtraTrees Feature Reduction - top 20]
    C --> D[River Logistic Regression SGD]
    D --> E[Batch Processing - 250 flows/batch]
    E --> F[Inference & Metric Calculation]
    E --> G[FIM: Importance Profiling]
    G --> H[KSWIN Drift Detector]
    H --> I{Persistence Confirmation >= 3 Batches}
    I -- YES --> J[model.reset + relearn]
    I -- NO --> K[passive learn_batch]
    J --> E
    K --> E
```

### 3.2 Component Specifications
| Component | Technique | Role |
| :--- | :--- | :--- |
| **Model** | River Logistic Regression | Online classification |
| **Reduction** | Extra Trees Classifier | Top-k (20) feature selection |
| **Drift Monitor** | FIM (Feature Importance Monitor) | Leading drift indicator |
| **Detection** | KSWIN | KS-test based change detection |
| **Adaptation** | Persistence Gating | False-positive noise reduction |

---

## 4. Mathematical Foundation: The Drift Detection Strategy

### 4.1 Feature Importance Monitoring (FIM)
Inspired by UME_CDD, our monitor assumes that distributional change is first observable in the feature importance profile.
1.  **Importance Score**: Computed as the difference in model performance (e.g., accuracy) between the baseline and permuted versions of a specific feature.
2.  **Normalization**: Scores are mapped to a probability distribution (sum = 1) to form the "Profile."

### 4.2 KSWIN (Kolmogorov-Smirnov Windowing)
We apply individual KSWIN detectors to the importance signal of each selected feature.
*   **Detector Configuration**: $\alpha=0.05, \text{window}=12 \text{ batches}$.
*   **Decision Criterion**: If the distribution of importance scores in the current window deviates significantly from the baseline distribution (based on the KS statistic), the detector flags an alarm.

---

## 5. Experimental Evaluation

### 5.1 Methodology
Tests were conducted using synthetic DDoS streams with three injected drift phases, comparing two policies:
*   **Baseline**: Adapt on every alarm (High adaptation, high noise).
*   **Proposed**: Confirm drift with a persistence threshold of 3 batches (Low adaptation, high noise filtering).

### 5.2 Comparative Scorecard (Representative Results)

| Metric | Baseline | Proposed | Δ Change |
| :--- | :--- | :--- | :--- |
| Cumulative Accuracy | 99.85% | 99.85% | 0.00% |
| F1 Score | 99.82% | 99.82% | 0.00% |
| Drift Alarms | 10 | 10 | 0 |
| Total Adaptations | 10 | 2 | -80% |

*The adaptation gate successfully filtered 8 false-positive adaptation events without compromising classification accuracy.*

---

## 6. Challenges and Future Research

### 6.1 Computational Complexity
The FIM permutation-importance calculation is expensive.
*   *Mitigation Strategy*: Implement a gradient-based importance approximation (using the magnitude of the model's weights) for $O(1)$ batch processing.

### 6.2 Adaptation Penalty
The `model.reset()` strategy is destructive, discarding valuable historical knowledge.
*   *Mitigation Strategy*: Shift to a "Weight Decay" or "Sliding Window" retraining mechanism where the new model is initialized as an ensemble or a weighted blend of the old and retrained models.

---

## 7. Configuration Reference

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `batch_size` | 250 | Flows per detection step |
| `persistence` | 3 | Consecutive batches to confirm drift |
| `kswin_alpha` | 0.05 | False alarm tolerance |
| `threshold` | 0.50 | Classification decision boundary |

---

## 8. Appendix: Core Drift Detection Loop

```python
# drift/detectors.py - The Confirmation Gate
def update(self, drift_detected: bool) -> bool:
    if self.cooldown_counter > 0:
        self.cooldown_counter -= 1
        return False
        
    if drift_detected:
        self.consecutive_detections += 1
    else:
        self.consecutive_detections = 0
    
    if self.consecutive_detections >= self.persistence_threshold:
        self.confirmed = True
        self.cooldown_counter = self.cooldown_batches
        self.consecutive_detections = 0
        return True
    return False
```

---

## 9. Detailed Module Reference

### 9.1 Data Pipeline (`data/preprocess.py`)
Handles the CIC-DDoS2019 dataset with robust schema normalization:
*   **Column Alias Mapping**: Translates Kaggle Parquet schema differences to canonical 88-feature format.
*   **Memory Management**: Per-file processing with early column dropping to avoid OOM on large datasets.
*   **Robust Coercion**: `pd.to_numeric(errors='coerce')` handles stray strings in raw CSVs.

### 9.2 Synthetic Data Generator (`data/generate_synthetic.py`)
Generates reproducible 10k-sample streams with three injected drift phases:
*   Phase 1 (0-40%): Baseline signatures in features 0,1,4,7
*   Phase 2 (40-70%): Shift to features 2,5,8; original features weakened
*   Phase 3 (70-100%): New features 3,6,9; **benign distribution also shifts** (critical test case)

### 9.3 Online Detector (`models/online_detector.py`)
River-based logistic regression with SGD:
*   `predict_one()` / `predict_proba_one()` for streaming inference
*   `learn_batch()` for incremental updates
*   `reset()` for hard reinitialization after confirmed drift
*   `save()` / `load()` for checkpointing

### 9.4 Feature Reducer (`models/online_detector.py`)
ExtraTreesClassifier (100 estimators) selecting top-20 features by importance, with disk caching via `load_or_fit()`.

### 9.5 Drift Detectors (`drift/detectors.py`)
*   **KSWINDriftDetector**: Per-feature KSWIN on importance profiles
*   **ADWINDriftDetector**: Drop-in replacement using ADWIN for abrupt shifts
*   **DriftConfirmation**: Persistence gate (3 consecutive alarms) + cooldown (5 batches)
*   **DriftEvaluator**: Ground-truth evaluation (delay, precision, recall, FPR)

### 9.6 Streaming Runner (`experiments/streaming.py`)
Chronological streaming preserving temporal order:
*   `StreamConfig` dataclass with all tunables
*   `StreamRunner` with `step()` returning comprehensive `BatchReport`
*   Supports configurable threshold, ground-truth evaluation, checkpointing

---

## 10. Code Consolidation Status
**Current State**: Duplicate logic exists in root/ and ids/ directories.
**Recommended Action**: Promote `ids/` content to root, remove `ids/` subdirectory, update imports from `ids.module` to `module`.
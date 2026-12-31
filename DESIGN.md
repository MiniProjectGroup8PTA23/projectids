# Design Specification: Online DDoS IDS with Drift-Aware Adaptation

## 1. Introduction
This document defines the architecture, data flow, and adaptation logic of the Online DDoS IDS. The system is designed to operate on non-stationary flow streams by gating model adaptation behind a statistical confirmation process.

## 2. System Architecture

The IDS pipeline consists of four main functional stages:

1.  **Ingestion & Preprocessing**: Normalizes incoming flow data using `MinMaxScaler` and encodes labels.
2.  **Inference**: An online Logistic Regression model trained via Stochastic Gradient Descent (`River` library).
3.  **Drift Monitoring**: Implements a feature-importance-based drift detection loop.
4.  **Adaptation Engine**: A state-machine-based controller that gates model `reset()` calls.

## 3. Drift & Adaptation Logic (Formalized)

Let $\mathcal{X}_t$ be the feature vector at time $t$. Let $\mathcal{I}_t$ be the feature importance profile, derived from permutation-based scoring.

### 3.1. Drift Detection
We compute $\mathcal{I}_t$ using a sliding window $W$:
$$\mathcal{I}_{t,j} = \mathbb{E}_{\pi \in \Pi} [ \text{Score}(X_W, y_W) - \text{Score}(X_W^{\pi_j}, y_W) ]$$
Where $X_W^{\pi_j}$ is the matrix $X_W$ with column $j$ permuted.

The drift alarm $D_t \in \{0, 1\}$ is triggered if the KSWIN test on any $j \in \{1...n\}$ indicates a distributional shift:
$$D_t = \bigvee_{j=1}^n \text{KSWIN}(\mathcal{I}_{t,j})$$

### 3.2. Persistence Gate
Adaptation $A_t \in \{0, 1\}$ is triggered if $D_t$ remains persistent over a window of $k$ batches, respecting a cooldown period $c$:

$$A_t = \begin{cases} 
1 & \text{if } \sum_{\tau=t-k+1}^t D_\tau \ge k \text{ AND } \text{cooldown} = 0 \\
0 & \text{otherwise} 
\end{cases}$$

If $A_t=1$, the detector triggers `model.reset()` and retrains on the most recent batch. Otherwise, it performs a passive `learn_one()`.

## 4. Configuration
Tunables are defined in `StreamConfig` within `experiments/streaming.py`.

| Parameter | Symbol | Purpose |
| :--- | :--- | :--- |
| `kswin_alpha` | $\alpha$ | False positive rate per feature. |
| `persistence` | $k$ | Consecutive alarms required for reset. |
| `cooldown` | $c$ | Batches suppressed after adaptation. |

## 5. Experimental Infrastructure

The project now supports automated, reproducible benchmarking across versioned dataset shards.

### 5.1 Dataset Versioning (`ids/data/split_raw_dataset.py`)
To handle the large raw CIC-DDoS2019 dataset, we partition the data into $N$ versioned Parquet shards. This process ensures:
- **Consistency**: Each version contains balanced attack/benign flow samples.
- **Speed**: Parquet format enables rapid I/O during online training.
- **Reproducibility**: `metadata.json` tracks statistics per version.

### 5.2 Multi-Version Benchmarking (`ids/experiments/train_multi_version.py`)
This script automates the comparison between adaptation policies (`baseline` vs `proposed`) by streaming through all versioned shards sequentially.

- **Checkpointing**: Models are saved per-version (`ids/models/checkpoints/`), allowing for retrospective analysis of weight evolution.
- **Comparative Scorecard**: Produces a summary table analyzing:
  - Cumulative Accuracy & F1-Score
  - Adaptation Reduction (confirming the ~80% rebuild reduction claim)
  - Execution Latency per batch.

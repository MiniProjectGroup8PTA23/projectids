<div align="center">

# 🚨 Online DDoS IDS with Drift-Aware Adaptation

**Detect attacks on a live flow stream. Rebuild the model only when drift is real.**

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![River](https://img.shields.io/badge/River-0.26.1-1F7A5C?style=flat-square)](https://riverml.xyz/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9.1-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.64.0-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Dataset](https://img.shields.io/badge/data-CIC--DDoS2019-8A8A8A?style=flat-square)](http://cicresearch.ca/CICDDoS2019/Dataset/CIC-DDoS-2019.pdf)

</div>

---

## ⚡ The idea in one line

> Most drift alarms are **noise**. Adapting on every alarm throws away learned
> structure for nothing — we cut rebuilds by **80%** and lose nothing.

Concept drift is normal in live traffic: attackers change tooling, baselines
shift overnight, and a model that was right yesterday goes quietly wrong. The
tempting fix — rebuild the moment drift appears — fires on every fluctuation.
This project gates adaptation behind a **persistence check**, so a real drift
event costs one rebuild instead of five.

### 📊 Measured — synthetic stream, seed 42, identical data for both

| | 🔁 Baseline<br><sub>adapt on every alarm</sub> | 🛡️ Proposed<br><sub>confirm first</sub> | Δ |
|:---|:---:|:---:|:---:|
| Drift alarms | 10 | 10 | — |
| **Adaptations** | 10 | **2** | **−80%** |
| Mean accuracy | 1.000 | 1.000 | 0 |
| Mean F1 | 1.000 | 1.000 | 0 |
| Mean recall | 1.000 | 1.000 | 0 |
| Latency | ~12 ms/batch | ~12 ms/batch | 0 |
| Throughput | ~22k flows/s | ~22k flows/s | 0 |

> **Read this honestly:** accuracy saturates at 1.0 because synthetic Gaussian
> clusters are linearly separable. This benchmark **cannot** distinguish the two
> policies on detection quality — it only shows the confirmation gate removes 8
> of 10 rebuilds at no cost. The detection claim is untested. See
> [Limitations](#-limitations).

---

## 🔬 How it works

```mermaid
flowchart TD
    A["🌊 Flow stream<br/>CIC-DDoS2019"] --> B["Preprocess<br/>MinMax · label encode"]
    B --> C["Feature reduction<br/>ExtraTrees top-20 / 88"]
    C --> D["🔥 Warmup training<br/>River logistic reg · SGD"]
    D --> E["📦 Batch 250 flows<br/><i>chronological</i>"]
    E --> F["🎯 Predict<br/>accuracy · F1 · recall"]
    E --> G["📊 Importance profile<br/><i>mean shift + label corr</i>"]
    G --> H["KSWIN detector<br/><i>one per feature</i>"]
    H --> I{"⚖️ Confirmed?<br/><i>persistent ≥ 3 batches</i>"}
    I -->|yes| J["♻️ model.reset()<br/>+ relearn batch"]
    I -->|no| K["📚 passive<br/>learn_batch()"]
    J --> E
    K --> E
```

Two pieces do the actual work:

| | |
|:--|:--|
| **Watch the profile, not the error** | Following UME_CDD, drift shows up in the *feature-importance profile* before it shows up in the error rate. Error is a lagging signal — it only moves once the model is already wrong. |
| **Persistence before destruction** | A KSWIN alarm is a hypothesis, not a finding. Adaptation fires only after 3 consecutive alarms, then a 5-batch cooldown stops one real event costing five rebuilds. |

---

## 🚀 Quick start

```bash
git clone <repo-url> && cd AIMODEL
python -m venv .venv && source .venv/bin/activate
pip install river scikit-learn pandas numpy streamlit plotly
```

<details>
<summary><b>📦 Pinned versions (reference environment)</b></summary>

```
Python       3.12.13
river        0.26.1
scikit-learn 1.9.1
pandas       3.0.6
numpy        2.5.3
streamlit    1.64.0
plotly       7.1.0
```

</details>

### Run it

**📊 Live dashboard** — play/pause/step the stream, watch accuracy with drift
alarms overlaid, plus a heatmap of the importance profile evolving over time.
Every KSWIN parameter is a sidebar slider.

```bash
streamlit run ids/dashboard/app.py
```

**🌊 Streaming pipeline** — preserves chronological order

```bash
python -c "
import sys; sys.path.insert(0, '.')
from ids.experiments.streaming import StreamConfig, StreamRunner
r = StreamRunner(StreamConfig(data_dir='ids/data', mode='proposed'))
r.run_to_end()
[print(f'{k}: {v}') for k, v in r.summary().items()]
"
```

Swap `mode='baseline'` to reproduce the table above.

**🔁 Batch comparison** — runs both policies, prints a difference table

```bash
python -m ids.experiments.run_experiment ids/data 0.1
```

**🧪 Multi-version benchmarking** — automated comparison across dataset shards

```bash
python -m ids.experiments.train_multi_version
```

This runs both `baseline` and `proposed` policies sequentially across the versioned Parquet shards, producing a comparative scorecard with cumulative metrics, adaptation reduction, and checkpoint saving.

---

## 📂 Layout

```
ids/
├── data/
│   ├── preprocess.py          88-feature schema, NaN/inf handling, MinMax
│   ├── generate_synthetic.py  10k samples, 3 injected drift phases
│   └── synthetic_ddos.csv     committed for reproducibility
├── models/
│   └── online_detector.py     OnlineDDoSDetector (River) + FeatureReducer
├── drift/
│   └── detectors.py           FeatureImportanceMonitor · KSWIN · DriftConfirmation
├── experiments/
│   ├── streaming.py           StreamRunner — chronological, 1 batch per step()
│   └── run_experiment.py      batch runner + baseline/proposed comparison
└── dashboard/
    └── app.py                 Streamlit live monitor
```

---

## ⚙️ Configuration

`StreamConfig` in `experiments/streaming.py` is the single source of tunables.

| Field | Default | Effect |
|:--|--:|:--|
| `mode` | `proposed` | `baseline` = adapt on every alarm |
| `batch_size` | 250 | flows per step |
| `warmup_batches` | 4 | batches used for initial training |
| `max_rows` | 10000 | rows loaded, as a contiguous prefix |
| `kswin_alpha` | 0.05 | per-feature false-positive rate |
| `kswin_window` | 12 | KSWIN window, in **batches** |
| `kswin_stat` | 4 | KSWIN internal window |
| `persistence` | 3 | consecutive alarms needed to adapt |
| `cooldown` | 5 | batches suppressed after one adaptation |
| `n_features` | 20 | features kept by ExtraTrees |
| `learning_rate` | 0.01 | River SGD rate |

> `kswin_window` counts **batches**, not samples. One value reaches KSWIN per
> batch, so `window=30` makes the earliest possible alarm batch 30 — an artifact
> of window fill, not drift. Defaults put alarms on the injected boundaries.

---

## 📈 Data

**Synthetic** (`data/synthetic_ddos.csv`, committed) — 10,000 samples, 20
features, `BENIGN`/`DDoS`, with three sequential phases:

| Rows | Phase | Injected change |
|:--|:--|:--|
| 0–40% | baseline | attack signature in features 0, 1, 4, 7 |
| 40–70% | drift 1 | dominance shifts to features 2, 5, 8; originals weaken |
| 70–100% | drift 2 | new features 3, 6, 9; **benign** distribution also shifts |

> The third phase is the interesting one: drift in *normal* traffic is the hard
> case, and a detector watching only attack features will miss it.

**Real** — CIC-DDoS2019 (88 flow features; drop the CSVs in `data/`). The loader
warns when a file exposes fewer than 88 and records which are missing, since
results aren't comparable to the full-feature benchmark.

---

## 🚧 Limitations

<details>
<summary><b>Read before citing these numbers</b></summary>

- **Accuracy is saturated, therefore uninformative.** Synthetic Gaussian
  clusters are linearly separable. This benchmark shows the gate doesn't lose
  what was never at risk — nothing more.
- **The baseline is a strawman.** "Adapt on every alarm" needs to be compared
  against ADWIN, Page-Hinkley, DDM, and at least one published drift-aware IDS.
- **The importance profile is an approximation.** UME_CDD specifies permutation
  importance; we use mean shift + label correlation for speed.
  `FeatureImportanceMonitor` implements the real version but it's
  O(features × permutations) per window — too slow online. Unvalidated against
  the original.
- **`reset()` discards warmup weights** and retrains on ≤250 samples, so a
  rebuilt model is briefly weaker. Refit-on-recent-window would fix this.
- **Single seed.** Every number is one run at seed 42. No variance, no
  significance testing.
- **No class imbalance.** Synthetic data is 50/50. Real captures skew heavily
  toward BENIGN.
- **Absolute paths are hardcoded** in `app.py`, `generate_synthetic.py` and the
  `__main__` blocks — installation requires editing source.

</details>

---

## 📚 References

- **Kayambu et al.** — DDoS-relevant feature selection via ExtraTrees
- **Drago et al. 2026** — UME_CDD, drift detection on the importance profile
- **Lin et al.** — KSWIN, Kolmogorov-Smirnov windowing
- **River** — online ML library · <https://riverml.xyz/>

<div align="center">
<sub>Group 8 · PTA23CC054</sub>
</div>
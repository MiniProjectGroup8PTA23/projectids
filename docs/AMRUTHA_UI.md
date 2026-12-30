# Module 2: SOC Dashboard UI, Visualization and Integration

Owner: Amrutha Sivani T.B (PTA23CC015). Branch: `amrutha-work`.

## Run

From the repository root:

```bash
pip install -r requirements.txt
streamlit run ids/dashboard/app.py
python -m unittest tests.test_module2 -v
```

## What it is

A dashboard that **replays a recorded dataset** through `StreamRunner`. It is not
connected to a live network. The only data in the repository is synthetic.

| Tab | Shows |
|---|---|
| Overview | Predicted benign and attack flows, attack probability |
| Detection | Confusion matrix, precision, recall, false positive rate |
| Concept drift | KSWIN and ADWIN status, feature-profile shift |
| Features | ExtraTrees top-20 ranking, shift heatmap |
| Alerts and export | Alerts, audit log, CSV and JSON downloads |
| Compare | Baseline and proposed retraining |

## Files (`ids/dashboard/`)

| File | Purpose |
|---|---|
| `app.py` | Layout and controls |
| `data_adapter.py` | Only file that calls other modules |
| `components.py`, `theme.py`, `charts.py` | Appearance |
| `export.py` | Downloads |
| `terminal_dashboard.py` | Earlier text dashboard, unchanged |

## Behaviour to know

- The threshold slider rescores stored probabilities, so the replay is not
  restarted. Training and drift detection do not depend on the threshold.
- The banner follows the model's predictions, not the dataset labels.
- Only the selected detector triggers retraining. The other one only watches.
- The audit log lasts for one browser session. Export it to keep it.

## Limits to state in the report

- The synthetic classes are very easy to separate, so 100% accuracy is not
  evidence of real detection performance.
- The drift signal uses true labels, so it is not unsupervised.
- KSWIN is not seeded, so alarm counts differ between runs.
- The feature selector is fitted on rows that are replayed later.
- There is no live packet capture.

## For integration

If another module's interface changes, update `data_adapter.py`. It depends on
`StreamRunner`, `StreamConfig`, `KSWINDriftDetector`, `ADWINDriftDetector` and
`FeatureReducer`.

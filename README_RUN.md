# Running the DDoS Online IDS dashboard

## Layout

```
ids/                          Python package (the project)
  data/generate_synthetic.py  builds the synthetic 3-phase drift CSV
  data/preprocess.py          CIC-DDoS2019 loader + scaler/label encoder
  drift/detectors.py          FeatureImportanceMonitor, KSWINDriftDetector,
                              DriftConfirmation
  models/online_detector.py   River online logistic regression + FeatureReducer
  experiments/streaming.py    chronological streaming runner (one batch per step)
  experiments/run_experiment.py  offline baseline-vs-proposed comparison
  dashboard/app.py            the Streamlit live monitor
  data/synthetic_ddos.csv     10,000 synthetic flows, 20 features + Label
Desktop/                      slide deck, diagrams, literature survey, papers
requirements.txt              pinned direct dependencies
```

The dashboard lives inside the package at `ids/dashboard/app.py`; it is not a
separate top-level directory.

## Setup

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Python 3.12 specifically: scikit-learn and river have no wheels for 3.14 yet.

## Launch the dashboard

```bash
cd /mnt/windows/AIMODEL
.venv/bin/streamlit run ids/dashboard/app.py
```

Then open http://127.0.0.1:8501 and press **Play** in the sidebar.

## Run the offline comparison

```bash
cd /mnt/windows/AIMODEL
.venv/bin/python -m ids.experiments.run_experiment
```

## Verify without a browser

```bash
.venv/bin/python -c "
from streamlit.testing.v1 import AppTest
at = AppTest.from_file('ids/dashboard/app.py', default_timeout=300)
at.run()
print('exceptions:', len(at.exception))
"
```

## Known limitations — read before trusting any number

**Accuracy is 1.000 on every batch and that is not evidence of anything.**
`data/generate_synthetic.py` draws benign from `N(0.5, 0.3)` and DDoS from
`N(2.0, 0.5)` over 20 features. The classes are trivially separable, so the
linear model never errs and drift has nothing to degrade. The
adaptation-*frequency* result is real; the detection-*accuracy* result is not.

**The data is not CIC-DDoS2019.** `ids/data/` holds the synthetic CSV with 20 of
the 79 columns in `FEATURE_COLS`. The loader now raises a `RuntimeWarning`
naming the 59 absent features, and the dashboard shows it in its header.
`DDOS_CORE_FEATURES` (the Kayambu top-20 list) shares only ~10 names with the
synthetic schema.

**Real CIC-DDoS2019 is not included.** The portal at
`cicresearch.ca//CICDataset/CICDDoS2019/` gates `browse.php` behind a
registration form; the server sends no `Content-Length` and ignores `Range`, so
file sizes cannot be checked without a full transfer. Drop the real CSVs into
`ids/data/` and re-run — the schema warning should disappear.

**Ordering matters.** The streaming runner takes a contiguous prefix and never a
random sample. Shuffling destroys concept drift, which is the entire signal
under study. If you add sampling, sample within contiguous blocks instead.

## Tuned defaults and why

`kswin_window=12`, `kswin_stat=4`, `kswin_alpha=0.05` in `StreamConfig`. KSWIN
consumes one value per *batch*, so `window_size` counts batches. The synthetic
CSV's injected phase boundaries fall at stream batches 12 and 24 (verified
against raw inter-batch mean-shift spikes of 16.7 and 24.7). A wider window
cannot fill within a 36-batch stream: at `window_size=30` the earliest possible
alarm is batch 30, which is an artifact of window fill rather than detected
drift. The upstream defaults of `alpha=0.005, window_size=1000` fire never.

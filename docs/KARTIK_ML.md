# Module 3: Feature Reduction and Online Machine Learning

Owner: Kartik Anil (PTA23CC036). Branch: `kartik-work`.

## December deliverables

| Item | Where |
|---|---|
| `FeatureReducer`: Extra Trees top-20, pickle cache (`load_or_fit`) | `ids/models/feature_reduction.py` |
| `OnlineDDoSDetector`: River logistic regression with SGD, probability scoring, checkpoint save/load | `ids/models/online_detector.py` |
| Tests | `tests/test_module3.py` |

```bash
pip install -r requirements.txt
python -m unittest tests.test_module3 -v
```

```python
from ids.models import FeatureReducer, OnlineDDoSDetector

reducer = FeatureReducer.load_or_fit('ids/data/.cache/reducer.pkl', X, y, names)
model = OnlineDDoSDetector(n_features=20)
model.learn_batch(reducer.transform(X), y)
model.save('ids/models/checkpoints/v1.pkl')
```

## Limits to state in the report

- The committed synthetic CSV has only 20 features, so "top 20" keeps all of
  them. Selection from the full CIC-DDoS2019 features needs the real data.
- The streaming and multi-version scripts fit the selector on data that includes
  rows they later test on. Fit it on warm-up rows only before reporting results.

## Still to do

- January: connect retraining to confirmed drift; run initial experiments.
- February: multi-version training, Baseline vs. Proposed, feature ablations.
- March: final tables and confusion matrices.

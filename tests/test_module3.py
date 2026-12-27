"""Module 3 tests. Run: python -m unittest tests.test_module3 -v"""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from ids.models import FeatureReducer, OnlineDDoSDetector


def make_data(n=2000, n_cols=40, seed=0):
    """Only columns 3 and 7 carry information about the label."""
    rng = np.random.RandomState(seed)
    y = rng.randint(0, 2, n)
    X = rng.normal(size=(n, n_cols))
    X[:, 3] += 3 * y
    X[:, 7] -= 3 * y
    return X, y


class TestFeatureReducer(unittest.TestCase):
    def test_keeps_top_20_including_informative_columns(self):
        X, y = make_data()
        reducer = FeatureReducer(n_features=20)
        self.assertEqual(reducer.fit_transform(X, y).shape, (2000, 20))
        self.assertEqual(set(reducer.selected_indices[:2]), {3, 7})

    def test_load_or_fit_reuses_and_invalidates_cache(self):
        X, y = make_data()
        names = [f'col{i}' for i in range(X.shape[1])]
        with tempfile.TemporaryDirectory() as d:
            path = str(Path(d) / 'reducer.pkl')
            first = FeatureReducer.load_or_fit(path, X, y, names, n_features=20)
            again = FeatureReducer.load_or_fit(path, X, 1 - y, names, n_features=20)
            np.testing.assert_array_equal(first.importances, again.importances)
            smaller = FeatureReducer.load_or_fit(path, X, y, names, n_features=10)
            self.assertEqual(len(smaller.selected_indices), 10)
            renamed = FeatureReducer.load_or_fit(
                path, X, y, [n + '_new' for n in names], n_features=10)
            self.assertTrue(renamed.selected_names[0].endswith('_new'))


class TestOnlineDetector(unittest.TestCase):
    def setUp(self):
        X, y = make_data(n=3000)
        X = X[:, [3, 7]]
        self.X_train, self.y_train = X[:2000], y[:2000]
        self.X_test, self.y_test = X[2000:], y[2000:]
        self.model = OnlineDDoSDetector(n_features=2)
        self.model.learn_batch(self.X_train, self.y_train)

    def accuracy(self, model):
        preds = [model.predict_one(x) for x in self.X_test]
        return np.mean(np.array(preds) == self.y_test)

    def test_learns_and_scores(self):
        self.assertGreater(self.accuracy(self.model), 0.9)
        proba = self.model.predict_proba_one(self.X_test[0])
        self.assertAlmostEqual(proba[0] + proba[1], 1.0)

    def test_checkpoint_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            path = str(Path(d) / 'ckpt' / 'v1.pkl')
            self.model.save(path)
            loaded = OnlineDDoSDetector.load(path)
        for x in self.X_test[:50]:
            self.assertEqual(loaded.predict_proba_one(x),
                             self.model.predict_proba_one(x))
        self.assertEqual(loaded.n_samples_seen, 2000)

    def test_reset_then_relearn(self):
        self.model.reset()
        self.assertEqual(self.model.predict_proba_one(self.X_test[0]),
                         {0: 0.5, 1: 0.5})
        self.model.learn_batch(self.X_train, self.y_train)
        self.assertGreater(self.accuracy(self.model), 0.9)


if __name__ == '__main__':
    unittest.main()

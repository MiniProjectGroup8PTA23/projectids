"""Module 4 fixes. Run: python -m unittest tests.test_module4 -v"""
import unittest

import numpy as np

from ids.data.generate_synthetic import generate_synthetic
from ids.data.preprocess import normalise_minmax
from ids.models.aghmm_detector import AGHMMDetector
from ids.models.hmm_detector import GaussianHMM


class TestForward(unittest.TestCase):
    def test_probabilities_survive_an_outlier(self):
        rng = np.random.RandomState(0)
        X = rng.normal(0, 0.01, size=(600, 5))
        labels = np.arange(600) % 6
        hmm = GaussianHMM(n_features=5).fit(X, labels)
        probe = X[:10].copy()
        probe[3] = 50.0  # far from every state
        alpha, log_likelihood = hmm.forward(probe)
        np.testing.assert_allclose(alpha.sum(axis=1), 1.0)
        self.assertTrue(np.isfinite(log_likelihood))


class TestDrift(unittest.TestCase):
    def check(self, subset_size):
        np.random.seed(0)
        X, y, _ = generate_synthetic(n_samples=10000, seed=42)
        X = normalise_minmax(X)[0]
        states = y[:1000] * 2  # benign -> 0, DDoS -> one attack state
        d = AGHMMDetector(n_features=20, subset_size=subset_size)
        d.fit_warmup(X[:1000], states)
        hits = []
        for start in range(1000, 10000, 50):
            d.detect_batch(X[start:start + 50])
            hits.append((d.last_path >= 2) == (y[start:start + 50] == 1))
            d.learn_batch(X[start:start + 50], y[start:start + 50])
        self.assertGreater(np.concatenate(hits[60:]).mean(), 0.95)

    def test_detects_after_drift_with_all_features(self):
        self.check(20)

    def test_detects_after_drift_with_rotating_subset(self):
        self.check(15)


class TestPipelineNames(unittest.TestCase):
    def test_streaming_imports_resolve(self):
        from ids.data.preprocess import (get_binary_labels,
                                         load_cic_ddos2019, preprocess)
        self.assertTrue(all(map(callable, (get_binary_labels,
                                           load_cic_ddos2019, preprocess))))


if __name__ == '__main__':
    unittest.main()

"""Module 4 fixes. Run: python -m unittest tests.test_module4 -v"""
import unittest

import numpy as np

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


class TestPipelineNames(unittest.TestCase):
    def test_streaming_imports_resolve(self):
        from ids.data.preprocess import (get_binary_labels,
                                         load_cic_ddos2019, preprocess)
        self.assertTrue(all(map(callable, (get_binary_labels,
                                           load_cic_ddos2019, preprocess))))


if __name__ == '__main__':
    unittest.main()

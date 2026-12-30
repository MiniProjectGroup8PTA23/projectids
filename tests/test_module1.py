"""Module 1 tests. Run: python -m unittest tests.test_module1 -v"""
import unittest

import numpy as np

from ids.drift.detectors import (ADWINDriftDetector, DriftConfirmation,
                                 KSWINDriftDetector)
from ids.experiments.streaming import StreamConfig, StreamRunner


def alarms(detector, shift_at=None, n=200):
    rng = np.random.RandomState(0)
    out = []
    for i in range(n):
        profile = np.full(20, 0.05) + rng.normal(0, 0.002, 20)
        if shift_at is not None and i >= shift_at:
            profile[:5] += 0.1
        if detector.update(profile)['drift_detected']:
            out.append(i)
    return out


def kswin():
    return KSWINDriftDetector(alpha=0.05, window_size=12, stat_size=4)


class TestDetectors(unittest.TestCase):
    def test_kswin_notices_a_shift(self):
        self.assertTrue(any(100 <= i <= 105 for i in alarms(kswin(), shift_at=100)))

    def test_kswin_is_mostly_quiet_without_drift(self):
        # 20 features are tested separately, so some false alarms remain.
        self.assertLess(len(alarms(kswin())), 100)

    def test_kswin_repeats_between_runs(self):
        self.assertEqual(alarms(kswin()), alarms(kswin()))

    def test_adwin_is_quiet_without_drift(self):
        self.assertEqual(alarms(ADWINDriftDetector()), [])


class TestConfirmation(unittest.TestCase):
    def test_persistence_and_cooldown(self):
        gate = DriftConfirmation(3, 5)
        self.assertEqual([i for i in range(20) if gate.update(True)], [2, 10, 18])

    def test_confirmed_flag_clears(self):
        gate = DriftConfirmation(1, 0)
        gate.update(True)
        gate.update(False)
        self.assertFalse(gate.confirmed)


class TestIntegration(unittest.TestCase):
    def test_streaming_runs_with_this_module(self):
        runner = StreamRunner(StreamConfig(
            data_dir='ids/data/synthetic_ddos.csv'))
        runner.run_to_end()
        self.assertEqual(len(runner.history), runner.n_batches)


if __name__ == '__main__':
    unittest.main()

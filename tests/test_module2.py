"""Module 2 tests. Run: python -m unittest tests.test_module2 -v"""
import json
import threading
import unittest

import numpy as np
from streamlit.testing.v1 import AppTest

from ids.dashboard import export
from ids.dashboard.data_adapter import (DATA_DIR, RUNNER_THRESHOLD, ROOT,
                                        ReplaySession, Settings, confusion,
                                        describe_source, threat_level)

SAMPLE = str(DATA_DIR / 'synthetic_ddos.csv')


class TestDataLayer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.session = ReplaySession(Settings(path=SAMPLE))
        cls.session.run_to_end()

    def test_stored_scores_match_the_streaming_module(self):
        for h, scores, labels in zip(self.session.runner.history,
                                     self.session.scores, self.session.labels):
            self.assertEqual(confusion(scores, labels, RUNNER_THRESHOLD),
                             {'tp': h.tp, 'fp': h.fp, 'tn': h.tn, 'fn': h.fn})

    def test_threshold_changes_results_without_replaying(self):
        low, high = self.session.totals(0.05), self.session.totals(0.95)
        self.assertGreaterEqual(low['predicted_attack'], high['predicted_attack'])
        self.assertEqual(low['flows'], high['flows'])
        self.assertEqual(self.session.n_done, self.session.n_total)

    def test_banner_uses_predictions(self):
        self.assertEqual(threat_level(0.0, 0.4), 'normal')
        self.assertEqual(threat_level(0.1, 0.4), 'suspicious')
        self.assertEqual(threat_level(0.4, 0.4), 'attack')

    def test_both_detectors_report(self):
        for name in ('kswin', 'adwin'):
            self.assertEqual(len(self.session.detector_log[name]),
                             self.session.n_total)

    def test_feature_ranking_matches_streaming_selection(self):
        ranking = self.session.feature_ranking()
        self.assertEqual(list(ranking.feature),
                         self.session.runner.selected_features)

    def test_export_states_source(self):
        report = json.loads(export.summary_json(self.session, 0.7, 0.4))
        self.assertTrue(report['synthetic'])
        self.assertIn('not detections from a live network', report['notice'])

    def test_folder_with_only_the_sample_is_labelled_synthetic(self):
        self.assertTrue(describe_source(DATA_DIR).synthetic)
        self.assertFalse(describe_source(DATA_DIR / 'real_csv_missing').available)


class TestOverlappingReruns(unittest.TestCase):
    def test_no_batch_is_replayed_twice(self):
        session = ReplaySession(Settings(path=SAMPLE))
        threads = [threading.Thread(target=session.run_to_end) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual([h.batch for h in session.runner.history],
                         list(range(session.n_total)))
        self.assertEqual(len(session.scores), session.n_total)


class TestApp(unittest.TestCase):
    def test_app_runs_and_replays(self):
        app = AppTest.from_file(str(ROOT / 'ids/dashboard/app.py'),
                                default_timeout=300).run()
        self.assertEqual(len(app.exception), 0)
        next(b for b in app.button if b.label == 'Run to end').click().run()
        self.assertEqual(len(app.exception), 0)
        metrics = {m.label: m.value for m in app.metric}
        self.assertEqual(metrics['Flows replayed'], '9,000')
        next(b for b in app.button if b.label == 'Run comparison').click().run()
        self.assertEqual(len(app.exception), 0)
        next(b for b in app.button if b.label.endswith('Reset')).click().run()
        self.assertEqual(len(app.exception), 0)


if __name__ == '__main__':
    unittest.main()

import importlib.util
import unittest
import numpy as np

from cloudmind.data import MACHINES, PILOT, windows, split_and_scale, training_subset, machine_names
from cloudmind.metrics import evaluate, point_adjust, threshold_from_calibration, segments
from cloudmind.models import make_detector


class DataTests(unittest.TestCase):
    def test_machine_count(self):
        self.assertEqual(len(MACHINES), 28)
        self.assertEqual(len(set(MACHINES)), 28)
        self.assertTrue(set(PILOT) <= set(MACHINES))
        self.assertEqual(len(machine_names("full")), 28)

    def test_causal_windows(self):
        a = np.arange(24).reshape(8, 3)
        w = windows(a, 3)
        self.assertEqual(w.shape, (6, 3, 3))
        for i in range(len(w)):
            np.testing.assert_array_equal(w[i], a[i:i+3])
        np.testing.assert_array_equal(w[-1, -1], a[-1])

    def test_scaler_is_fit_only(self):
        train = np.arange(300, dtype=np.float32).reshape(100, 3)
        test = np.full((30, 3), 999999, dtype=np.float32)
        fit, cal, scaled, scaler, split = split_and_scale(train, test)
        self.assertEqual(split, 80)
        np.testing.assert_allclose(scaler.mean_, train[:80].mean(axis=0))
        np.testing.assert_allclose(fit.mean(axis=0), 0, atol=1e-6)
        self.assertGreater(cal.mean(), 0)
        self.assertGreater(scaled.mean(), 0)

    def test_training_limit(self):
        a = windows(np.ones((100, 3), dtype=np.float32), 10)
        sub = training_subset(a, stride=2, limit=12)
        self.assertEqual(sub.shape, (12, 10, 3))
        self.assertTrue(sub.flags.c_contiguous)


class MetricsTests(unittest.TestCase):
    def test_segments_and_pa(self):
        y = np.array([0, 1, 1, 0, 1, 1, 1, 0])
        p = np.array([0, 0, 1, 1, 0, 0, 0, 0])
        self.assertEqual(segments(y), [(1, 3), (4, 7)])
        np.testing.assert_array_equal(point_adjust(y, p), [0, 1, 1, 1, 0, 0, 0, 0])
        self.assertEqual(p.sum(), 2)

    def test_all_normal(self):
        result = evaluate(np.zeros(5), np.arange(5), 3)
        self.assertEqual(result["f1"], 0)
        self.assertTrue(np.isnan(result["average_precision"]))
        self.assertEqual(result["false_positives"], 1)

    def test_threshold(self):
        self.assertAlmostEqual(threshold_from_calibration(np.array([0, 1, 2, 3]), .5), 1.5)

    def test_perfect_detection(self):
        y = np.array([0, 1, 1, 0])
        r = evaluate(y, np.array([.1, 3, 4, .2]), 1)
        self.assertEqual(r["f1"], 1)
        self.assertEqual(r["average_precision"], 1)
        self.assertEqual(r["mean_detection_delay_steps"], 0)


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(42).normal(size=(50, 6, 4)).astype(np.float32)

    def test_isolation_forest(self):
        m = make_detector("isolation_forest", 6, 4, trees=5, threads=1)
        m.fit(self.x)
        score, feature = m.score(self.x)
        self.assertEqual(score.shape, (50,))
        self.assertTrue(np.isfinite(score).all())
        self.assertIsNone(feature)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch absent")
    def test_neural(self):
        for name in ["dense_ae", "lstm_ae"]:
            with self.subTest(model=name):
                m = make_detector(name, 6, 4, epochs=1, batch_size=16, threads=1)
                loss = m.fit(self.x)
                score, feature = m.score(self.x)
                self.assertEqual(len(loss), 1)
                self.assertEqual(score.shape, (50,))
                self.assertEqual(feature.shape, (50, 4))
                self.assertTrue(np.isfinite(score).all())
                np.testing.assert_allclose(score, feature.mean(axis=1), atol=1e-6)


if __name__ == "__main__":
    unittest.main()

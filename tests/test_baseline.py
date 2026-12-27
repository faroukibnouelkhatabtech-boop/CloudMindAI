import unittest
from pathlib import Path
import numpy as np
import pandas as pd

from cloudmind.baseline import window_scores


class BaselineTests(unittest.TestCase):
    def test_window_mean_square(self):
        z = np.array([[1, 2], [3, 4], [5, 6]], dtype=np.float32)
        np.testing.assert_allclose(window_scores(z, 2), [7.5, 21.5])

    def test_invalid_windows(self):
        with self.assertRaises(ValueError):
            window_scores(np.ones((2, 2)), 3)

    def test_published_results(self):
        ref = Path(__file__).resolve().parents[1] / "public_results" / "full"
        b = pd.read_csv(ref / "baseline" / "results.csv")
        original = pd.read_csv(ref / "results.csv")
        s = pd.read_csv(ref / "baseline" / "summary.csv")
        self.assertEqual(len(b), 28)
        self.assertEqual(len(original), 84)
        self.assertEqual(set(b.machine), set(original.machine))
        self.assertEqual(int(b.test_points.sum()), int(original.test_points.sum()) // 3)
        self.assertAlmostEqual(b.f1.mean(), float(s.f1_mean.iloc[0]), places=12)
        self.assertAlmostEqual(b.average_precision.mean(), float(s.average_precision_mean.iloc[0]), places=12)
        self.assertAlmostEqual(b.roc_auc.mean(), float(s.roc_auc_mean.iloc[0]), places=12)


if __name__ == "__main__":
    unittest.main()

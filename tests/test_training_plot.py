import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from plot_training import per_query_metrics


class TrainingPlotMetricsTest(unittest.TestCase):
    def test_rank_cutoffs_and_padding(self):
        pred = np.full((5, 100), -1)
        targets = np.arange(1, 6)
        for row, col in enumerate([0, 9, 10, 99]):
            pred[row, col] = targets[row]
        values = per_query_metrics(pred, targets)
        np.testing.assert_array_equal(values["recall_at_10"], [1, 1, 0, 0, 0])
        np.testing.assert_array_equal(values["recall_at_100"], [1, 1, 1, 1, 0])
        np.testing.assert_allclose(values["ndcg_at_10"], [1, 1 / np.log2(11), 0, 0, 0])


if __name__ == "__main__":
    unittest.main()

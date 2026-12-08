import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from benchmark_rerank import ExpandedRerank


class ExpandedRerankTest(unittest.TestCase):
    def test_expanding_candidates_recovers_hidden_best_then_truncates(self):
        class FakeApproximate:
            def search(self, queries, k):
                # Approximate scores rank the truly best item third.
                ids = np.tile(np.array([0, 2, 1])[:k], (len(queries), 1))
                return np.zeros_like(ids, dtype=np.float32), ids
        vectors = np.array([[.1, np.sqrt(.99)], [.9, np.sqrt(.19)], [.5, np.sqrt(.75)]], dtype=np.float32)
        query = np.array([[1., 0.]], dtype=np.float32)
        small = ExpandedRerank(FakeApproximate(), vectors, 1).search(query, 1)
        expanded = ExpandedRerank(FakeApproximate(), vectors, 3).search(query, 1)
        self.assertEqual(small[1].tolist(), [[0]])
        self.assertEqual(expanded[1].tolist(), [[1]])
        self.assertEqual(expanded[1].shape, (1, 1))
        self.assertAlmostEqual(float(expanded[0][0, 0]), .9, places=6)


if __name__ == "__main__":
    unittest.main()

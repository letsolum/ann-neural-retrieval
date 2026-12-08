import importlib.util
import unittest
import sys
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("analyze", Path(__file__).parents[1] / "scripts" / "analyze.py")
a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a)


class BootstrapTest(unittest.TestCase):
    def test_pq_cross_model_matching_uses_subvector_dimension(self):
        sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
        import analyze_recsys as recsys
        def record(m):
            return {"config": f"pq{m}", "family": "ivfpq", "parameters": {"m": m, "bits": 8, "nprobe": 16, "rerank": True}}
        first = {"metadata": {"d": 128, "actual_nlist": 256}, "records": [record(8), record(16)]}
        second = {"metadata": {"d": 256, "actual_nlist": 256}, "records": [record(16), record(32)]}
        pairs = recsys.matched_pairs(first, second)
        self.assertEqual([(a["config"], b["config"]) for a, b, _ in pairs], [("pq8", "pq16"), ("pq16", "pq32")])

    def test_constant_paired_shift_and_missing_pair(self):
        result = a.paired_bootstrap(np.array([1., 2., np.nan]), np.array([0., 1., 5.]), 2000, 42)
        self.assertEqual(result["n_queries"], 2)
        self.assertEqual(result["delta"], 1.)
        self.assertEqual(result["ci95_low"], 1.)
        self.assertEqual(result["ci95_high"], 1.)

    def test_identical_vectors_have_zero_width_delta_interval(self):
        values = np.array([0., .2, .7, 1.])
        result = a.paired_bootstrap(values, values)
        self.assertEqual(result["delta"], 0.)
        self.assertEqual(result["ci95_low"], 0.)
        self.assertEqual(result["ci95_high"], 0.)


if __name__ == "__main__":
    unittest.main()

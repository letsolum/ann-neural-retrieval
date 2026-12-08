import importlib.util
import unittest
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("benchmark", Path(__file__).parents[1] / "scripts" / "benchmark.py")
b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b)


class MetricsTest(unittest.TestCase):
    def test_padding_and_duplicates_are_not_hits(self):
        predicted = np.array([[2, 2, -1], [4, 5, 6]])
        exact = np.array([[1, 2, 3], [4, 5, -1]])
        np.testing.assert_allclose(b.ann_recall(predicted, exact, 3), [1 / 3, 1])

    def test_graded_ndcg_and_recall(self):
        pred = np.array([[9, 2, 1], [2, 1, -1]])
        ndcg, recall = b.relevance_metrics(pred, [0, 1], {"0": {"1": 1, "2": .1}}, 3, 2)
        expected = (.1 / np.log2(3) + 1 / np.log2(4)) / (1 + .1 / np.log2(3))
        self.assertAlmostEqual(ndcg[0], expected)
        self.assertAlmostEqual(recall[0], 0)
        self.assertTrue(np.isnan(ndcg[1]))
        self.assertTrue(np.isnan(recall[1]))

    def test_normalization_is_required(self):
        with self.assertRaises(ValueError):
            b.audit_vectors(np.array([[2, 0]], dtype=np.float32), "test")

    def test_judged_fraction_includes_explicit_irrelevant_labels(self):
        pred = np.array([[1, 2, 3, -1]])
        np.testing.assert_allclose(b.judged_fraction(pred, [0], {"0": {"1": 1, "2": 0}}, 4), [.5])

    def test_selection_does_not_consult_test(self):
        rows = [dict(config="A", validation={"ann_recall_at_10": .96, "latency_mean_ms": 2}, test={"ann_recall_at_10": .5}, total_storage_bytes=1),
                dict(config="B", validation={"ann_recall_at_10": .94, "latency_mean_ms": 1}, test={"ann_recall_at_10": 1}, total_storage_bytes=1)]
        selected = b.selection_results(rows)
        self.assertEqual(selected[0]["selected"], "B")
        self.assertEqual(selected[1]["selected"], "A")
        self.assertIsNone(selected[2]["selected"])

    def test_ivf_full_probe_matches_exact_and_rerank_handles_padding(self):
        try:
            import faiss
        except ImportError:
            self.skipTest("faiss unavailable")
        faiss.omp_set_num_threads(1)
        rng = np.random.default_rng(77)
        x = rng.normal(size=(1000, 16)).astype("float32")
        q = rng.normal(size=(10, 16)).astype("float32")
        faiss.normalize_L2(x); faiss.normalize_L2(q)
        flat = faiss.IndexFlatIP(16); flat.add(x)
        ivf = faiss.IndexIVFFlat(faiss.IndexFlatIP(16), 16, 8, faiss.METRIC_INNER_PRODUCT)
        ivf.train(x); ivf.add(x); ivf.nprobe = 8
        np.testing.assert_array_equal(flat.search(q, 10)[1], ivf.search(q, 10)[1])
        class Fake:
            def search(self, q, k):
                return np.array([[0., 0., -np.inf]], dtype="float32"), np.array([[1, 2, -1]])
        _, ids = b.search(Fake(), q[:1], 3, x, True)
        self.assertEqual(ids[0, -1], -1)
        self.assertEqual(set(ids[0]), {1, 2, -1})


if __name__ == "__main__":
    unittest.main()

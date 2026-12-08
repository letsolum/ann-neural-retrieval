import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import benchmark_recsys as r


class RecsysTest(unittest.TestCase):
    def test_scaling_options_control_pq_and_hnsw(self):
        configs = r.specs(128, 256, pq_bits=8, pq_m=[8, 16], hnsw_ef=[64, 256, 512])
        pq = [x for x in configs if x["family"] == "ivfpq"]
        self.assertEqual({x["bits"] for x in pq}, {8})
        self.assertEqual({x["m"] for x in pq}, {8, 16})
        self.assertIn(256, {s["nprobe"] for s in pq[0]["settings"]})
        hnsw = next(x for x in configs if x["family"] == "hnsw")
        self.assertEqual([x["efSearch"] for x in hnsw["settings"]], [64, 256, 512])

    def test_audit_preserves_raw_norms(self):
        vectors = np.array([[3., 0.], [0., .5]], dtype=np.float32)
        before = vectors.copy()
        audit = r.audit_raw(vectors, "item")
        self.assertEqual(audit["norm_max"], 3.)
        self.assertFalse(audit["normalization_applied"])
        np.testing.assert_array_equal(vectors, before)

    def test_exclusion_and_padding(self):
        scores, ids = r.filter_seen(np.array([1, 2, -1, 3, 4]), np.array([9., 8., 7., 6., 5.]), np.array([1, 3]), 4)
        self.assertEqual(ids.tolist(), [2, 4, -1, -1])
        self.assertEqual(scores[:2].tolist(), [8., 5.])
        self.assertTrue(np.isneginf(scores[2:]).all())

    def test_raw_ip_ranking_and_history_aware_overfetch(self):
        class FakeExact:
            def search(self, queries, k):
                self.requested = k
                scores = queries @ vectors.T
                ids = np.argsort(-scores, axis=1)[:, :k]
                return np.take_along_axis(scores, ids, axis=1), ids
        vectors = np.array([[10., 9.], [1., 0.], [.5, 0.], [.2, 0.]], dtype=np.float32)
        index = FakeExact()
        # Unit normalization would incorrectly promote item1 above item0.
        _, ids, raw = r.retrieve(index, np.array([[1., 0.]], dtype=np.float32), vectors, np.array([0, 1]), k=2)
        self.assertEqual(index.requested, 4)
        self.assertEqual(raw.tolist(), [0, 1])
        self.assertEqual(ids.tolist(), [2, 3])

    def test_multiple_withheld_targets(self):
        pred = np.full((1, 100), -1)
        pred[0, :3] = [8, 2, 1]
        ndcg, recall10, recall100 = r.recommendation_metrics(pred, [{1: 1, 2: 1, 3: 1}])
        expected = (1 / np.log2(3) + 1 / np.log2(4)) / (1 + 1 / np.log2(3) + 1 / np.log2(4))
        self.assertAlmostEqual(ndcg[0], expected)
        self.assertAlmostEqual(recall10[0], 2 / 3)
        self.assertAlmostEqual(recall100[0], 2 / 3)

    def test_full_seen_catalog_returns_only_padding(self):
        scores, ids = r.filter_seen(np.arange(4), np.arange(4, dtype=np.float32), np.arange(4), 3)
        self.assertTrue((ids == -1).all())
        self.assertTrue(np.isneginf(scores).all())

    def test_full_probe_raw_ip_and_filtered_reference_match(self):
        try:
            import faiss
        except ImportError:
            self.skipTest("faiss unavailable")
        faiss.omp_set_num_threads(1)
        rng = np.random.default_rng(2026)
        vectors = rng.normal(size=(500, 16)).astype(np.float32)
        vectors *= rng.uniform(.1, 5, size=(500, 1)).astype(np.float32)
        queries = rng.normal(size=(4, 16)).astype(np.float32)
        flat = faiss.IndexFlatIP(16); flat.add(vectors)
        ivf = faiss.IndexIVFFlat(faiss.IndexFlatIP(16), 16, 8, faiss.METRIC_INNER_PRODUCT)
        ivf.train(vectors); ivf.add(vectors); ivf.nprobe = 8
        histories = [np.arange(50), np.arange(100), np.arange(200), np.arange(450)]
        exact_filtered, exact_raw = r.quality(flat, queries, vectors, histories)
        filtered, raw = r.quality(ivf, queries, vectors, histories)
        np.testing.assert_array_equal(filtered, exact_filtered)
        np.testing.assert_array_equal(raw, exact_raw)
        self.assertEqual(int((filtered[-1] >= 0).sum()), 50)


if __name__ == "__main__":
    unittest.main()

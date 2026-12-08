import sys
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import train_sasrec_ml32m as s


class SASRecTrainingTest(unittest.TestCase):
    def test_cache_manifest_requires_exact_cohort_and_sequence_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cache.json"
            identity = {"query_records_sha256": "v2", "sequence_length": 100, "catalog_sha256": "catalog"}
            self.assertFalse(s.cache_matches(path, identity))
            path.write_text(json.dumps(identity))
            self.assertTrue(s.cache_matches(path, identity))
            self.assertFalse(s.cache_matches(path, {**identity, "query_records_sha256": "v3"}))

    def test_export_copy_preserves_source_and_never_copies_query_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, target = Path(tmp) / "trained", Path(tmp) / "export"
            source.mkdir()
            for name in ["best_state.pt", "training_config.json", "model_selection.json", "training_log.jsonl", "training_complete.json", "query_inputs.npz"]:
                (source / name).write_bytes(b"source")
            s.copy_frozen_training(source, target)
            self.assertEqual((target / "best_state.pt").read_bytes(), b"source")
            self.assertFalse((target / "query_inputs.npz").exists())
            self.assertEqual((source / "query_inputs.npz").read_bytes(), b"source")
            with self.assertRaises(ValueError):
                s.copy_frozen_training(source, target)

    def test_shifted_tail_has_no_future_target_in_inputs(self):
        x, y = s.tail_training_pairs(np.array([0, 0, 0, 0, 1, 1]), np.array([0, 1, 2, 3, 4, 5]), 6, 2)
        self.assertEqual(x.tolist(), [[2, 3], [7, 5]])
        self.assertEqual(y.tolist(), [[3, 4], [5, 6]])

    def test_positive_history_cutoff_is_strict(self):
        result = s.encode_positive_history([10, 11, 12, 13], [1, 2, 3, 4], 3, {10: 0, 11: 1, 12: 2, 13: 3}, 4, 3)
        self.assertEqual(result.tolist(), [5, 1, 2])

    def test_supplied_positive_history_keeps_newest_only(self):
        records = {"test": [{"positive_history": [0, 2, 3], "seen": [0, 1, 2, 3]}]}
        encoded = s.query_inputs(None, records, np.arange(5), 2)
        self.assertEqual(encoded["test"].tolist(), [[3, 4]])

    def test_padding_backward_is_finite_and_attention_is_causal(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch unavailable")
        source = Path(__file__).parents[1] / "external/gsasrec"
        model = s.build_model(source, 8, {"length": 5, "dimension": 8, "heads": 2, "blocks": 2, "dropout": 0.})
        model.train()
        first = torch.tensor([[9, 9, 1, 2, 3]])
        output, _ = model(first)
        output[0, -1].square().sum().backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
        model.eval()
        with torch.no_grad():
            a, _ = model(torch.tensor([[1, 2, 3, 4, 5]]))
            b, _ = model(torch.tensor([[1, 2, 3, 4, 6]]))
        torch.testing.assert_close(a[:, :4], b[:, :4], atol=1e-6, rtol=1e-6)


if __name__ == "__main__":
    unittest.main()

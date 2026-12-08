import sys
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))


class GPUFilterSemanticsTest(unittest.TestCase):
    def test_isolation_guard_ignores_own_pid_and_other_gpu(self):
        try:
            import benchmark_recsys_gpu as gpu
        except ImportError:
            self.skipTest("torch unavailable")
        uuid = "GPU-aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
        own = f"{uuid}, {os.getpid()}, python\n"
        other_gpu = "GPU-bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb, 999999, other\n"
        with patch.object(gpu.torch.cuda, "get_device_properties", return_value=SimpleNamespace(uuid=uuid)):
            with patch.object(gpu.subprocess, "check_output", return_value=own + other_gpu):
                self.assertEqual(gpu.competing_processes(None), [])
            with patch.object(gpu.subprocess, "check_output", return_value=own + f"{uuid}, 999999, competitor\n"):
                self.assertEqual(gpu.competing_processes(None)[0]["process"], "competitor")

    def test_raw_scores_seen_exclusion_and_short_output_padding(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch unavailable")
        from benchmark_recsys_gpu import filtered_gpu_search
        corpus = torch.tensor([[10., 9.], [1., 0.], [.5, 0.], [.2, 0.]])
        queries = torch.tensor([[1., 0.], [1., 0.]])
        # Row0 excludes first two; row1 excludes the complete catalog.
        mr = torch.tensor([0, 0, 1, 1, 1, 1]); mi = torch.tensor([0, 1, 0, 1, 2, 3])
        scores, ids = filtered_gpu_search(queries, corpus, mr, mi, k=5)
        self.assertEqual(ids.tolist(), [[2, 3, -1, -1, -1], [-1, -1, -1, -1, -1]])
        self.assertAlmostEqual(float(scores[0, 0]), .5)
        self.assertTrue(torch.isneginf(scores[1]).all())


if __name__ == "__main__":
    unittest.main()

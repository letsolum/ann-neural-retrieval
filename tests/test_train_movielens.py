import importlib.util
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location("train_movielens", Path(__file__).parents[1] / "scripts/train_movielens.py")
t = importlib.util.module_from_spec(spec)
spec.loader.exec_module(t)


class MovieLensProtocolTests(unittest.TestCase):
    def fixture(self):
        rows = []
        for uid in range(1, 10):
            # Targets warm because a different user's training contains each.
            base = [1, 2, 3, 4, 5] if uid % 2 else [4, 5, 6, 1, 2]
            rows.extend((uid, item, 5., ts) for ts, item in enumerate(base, 1))
            rows.append((uid, 99, 1., 2))  # negative feedback must be seen-filtered
        return pd.DataFrame(rows, columns=["userId", "movieId", "rating", "timestamp"])

    def test_strict_holdout_and_train_only_catalog(self):
        ratings = self.fixture()
        ratings.loc[len(ratings)] = [1, 999, 5., 5]  # same-time test, never train
        train, heldout, catalog, audit = t.prepare_split(ratings)
        self.assertTrue(audit["strict_train_before_val_all"])
        self.assertNotIn(999, catalog)
        self.assertNotIn(99, catalog)
        row = heldout[heldout.userId == 1].iloc[0]
        self.assertEqual(row.val_time, 4)
        self.assertEqual(row.test_time, 5)
        self.assertEqual(row.test_item, 5)  # lowest ID tie rule
        self.assertTrue((train[train.userId == 1].timestamp < 4).all())

    def test_disjoint_query_users_and_seen_all_ratings(self):
        ratings = self.fixture()
        train, heldout, catalog, audit = t.prepare_split(ratings)
        groups, _ = t.make_query_groups(ratings, heldout, np.r_[catalog, 99], 42, 2, 2, 2)
        ids = [{r["raw_user"] for r in rows} for rows in groups.values()]
        self.assertFalse(ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
        low_rating_index = len(catalog)
        for rows in groups.values():
            for row in rows:
                self.assertIn(low_rating_index, row["seen"])
                self.assertNotIn(row["target"], row["seen"])

    def test_unretrieved_target_is_never_hit(self):
        result = t.metrics(np.array([[0, 1], [1, 0]]), np.array([4, 4]))
        self.assertEqual(result["recall_at_10"], 0)
        self.assertEqual(result["recall_at_100"], 0)
        self.assertEqual(result["ndcg_at_10"], 0)

    def test_popularity_filters_history_and_breaks_ties(self):
        result = t.popularity_predictions(np.array([5, 4, 4, 1]), [{"seen": [0]}], 3)
        np.testing.assert_array_equal(result, [[1, 2, 3]])

    def test_negatives_reject_train_positives_but_not_unseen_future(self):
        try:
            import torch
        except ImportError:
            self.skipTest("нужен torch")
        keys = torch.tensor([1, 3, 8])  # user0:item1,3; user1:item2, catalog6
        mask = t.valid_negative_mask(torch, keys, torch.tensor([0, 1]),
                                     torch.tensor([[1, 2, 3], [2, 4, 0]]), 6)
        # user0:item2 may later become held-out target: sampler must not know that.
        np.testing.assert_array_equal(mask.numpy(), [[False, True, False], [False, True, True]])

    def test_model_train_step_and_raw_inner_product_scoring(self):
        try:
            import torch
        except ImportError:
            self.skipTest("нужен torch")
        model = t.build_model(torch, 3, 8, 4)
        optimizer = torch.optim.Adam(model.parameters(), lr=.002)
        users, pos_ids, neg_ids = torch.tensor([0, 1]), torch.tensor([2, 3]), torch.tensor([[4, 5], [6, 7]])
        u, pos, neg = model.user(users), model.item(pos_ids), model.item(neg_ids)
        loss = torch.nn.functional.softplus(-((u * pos).sum(-1)[:, None] - (u[:, None] * neg).sum(-1))).mean()
        loss.backward()
        optimizer.step()
        self.assertTrue(torch.isfinite(loss))
        with torch.no_grad():
            query, items = model.user(users), model.item(torch.arange(8))
            direct = (query[0] * model.item(torch.tensor([2]))[0]).sum()
            self.assertTrue(torch.allclose((query @ items.T)[0, 2], direct))


if __name__ == "__main__":
    unittest.main()

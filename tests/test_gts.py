import importlib.util
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location("prepare_gts", Path(__file__).parents[1] / "scripts/prepare_gts.py")
gts = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gts)


class GlobalTemporalTests(unittest.TestCase):
    def fixture(self):
        rows = []
        for user in range(1, 10):
            rows.extend([(user, 1, 5., 1), (user, 2, 5., 2), (user, 3, 5., 3),
                         (user, 4, 5., 10), (user, 5, 5., 11), (user, 999, 5., 12),
                         (user, 6, 1., 9)])
        # Low-activity users and items must remain in training/catalog.
        rows.extend([(20, 4, 5., 1), (21, 5, 5., 1), (22, 6, 5., 1)])
        return pd.DataFrame(rows, columns=["userId", "movieId", "rating", "timestamp"])

    def test_strict_cutoff_and_train_only_catalog_keep_small_users(self):
        ratings = self.fixture()
        positives = ratings[ratings.rating >= 4][["userId", "movieId", "timestamp"]]
        train, targets, catalog, info = gts.cutoff_candidate(ratings, positives, .5)
        cutoff = info["cutoff_timestamp"]
        self.assertTrue((train.timestamp < cutoff).all())
        self.assertTrue((targets.target_time >= cutoff).all())
        self.assertNotIn(999, catalog)
        self.assertIn(20, set(train.userId))
        self.assertGreater(info["training_users_under3_kept"], 0)
        self.assertTrue(set(targets.raw_target).issubset(set(catalog)))

    def test_disjoint_groups_full_seen_post_cut_history_and_no_target(self):
        ratings = self.fixture()
        positives = ratings[ratings.rating >= 4][["userId", "movieId", "timestamp"]]
        # T between the3rd train positive and later positives.
        train, targets, catalog, info = gts.cutoff_candidate(ratings, positives, .6)
        groups, omitted = gts.build_groups(ratings, targets, catalog, seed=42, group_sizes=(2, 2, 2))
        ids = [{r["raw_user"] for r in rows} for rows in groups.values()]
        self.assertFalse(ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
        map_items = {raw: i for i, raw in enumerate(catalog)}
        for rows in groups.values():
            for record in rows:
                self.assertNotIn(record["target"], record["seen"])
                self.assertNotIn(record["target"], record["positive_history"])
                self.assertIn(map_items[6], record["seen"])
                self.assertNotIn(map_items[6], record["positive_history"])
                self.assertIn(map_items[4], record["positive_history"])

    def test_latest_warm_target_ties_choose_lowest_movie(self):
        ratings = self.fixture()
        ratings.loc[len(ratings)] = [1, 4, 5., 11]
        # Earlier item4 makes its tied target invalid: choose lower4 and exclude
        # this user rather than silently select a more convenient target5.
        positives = ratings[ratings.rating >= 4][["userId", "movieId", "timestamp"]]
        train, targets, catalog, info = gts.cutoff_candidate(ratings, positives, .6)
        self.assertNotIn(1, set(targets.userId))
        self.assertEqual(info["excluded_selected_target_already_seen"], 1)


if __name__ == "__main__":
    unittest.main()

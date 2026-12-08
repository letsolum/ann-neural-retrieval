#!/usr/bin/env python3
"""Freeze a global-temporal ML32M protocol using data counts only.

Cutoff candidates are .95/.925/.90 quantiles of POSITIVE interaction timestamps.
Train contains every rating>=4 with timestamp<T, including low-activity users.
Only evaluation requires >=3 training positives and a warm positive at/after T.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

RATINGS_MD5 = "cf12b74f9ad4b94a011f079e26d4270a"


def dump_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def hashes(path):
    sha, md5 = hashlib.sha256(), hashlib.md5()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            sha.update(block); md5.update(block)
    return {"sha256": sha.hexdigest(), "md5": md5.hexdigest(), "bytes": path.stat().st_size}


def cutoff_candidate(ratings, positives, quantile):
    cutoff = int(np.quantile(positives.timestamp.to_numpy(), quantile, method="linear"))
    train = positives[positives.timestamp < cutoff]
    post = positives[positives.timestamp >= cutoff]
    catalog = np.sort(train.movieId.unique())
    train_counts = train.groupby("userId", sort=False).size()
    good_users = set(map(int, train_counts[train_counts >= 3].index))
    post_users = set(map(int, post.userId.unique()))
    warm = post[post.movieId.isin(catalog)]
    # Last warm positive; lowest original movie ID breaks a timestamp tie.
    targets = warm.sort_values(["userId", "timestamp", "movieId"], ascending=[True, False, True], kind="stable").drop_duplicates("userId", keep="first")
    warm_users = set(map(int, targets.userId))
    targets = targets[targets.userId.isin(good_users)].copy()
    targets = targets.rename(columns={"movieId": "raw_target", "timestamp": "target_time"})
    prior_target_rows = ratings[["userId", "movieId", "timestamp"]].merge(
        targets[["userId", "raw_target", "target_time"]], left_on=["userId", "movieId"],
        right_on=["userId", "raw_target"], how="inner", validate="many_to_one")
    already_seen = set(map(int, prior_target_rows.loc[prior_target_rows.timestamp < prior_target_rows.target_time, "userId"].unique()))
    targets = targets[~targets.userId.isin(already_seen)].sort_values("userId").reset_index(drop=True)
    candidate = {"positive_timestamp_quantile": float(quantile), "quantile_method": "linear_then_integer_floor",
                 "raw_users": int(ratings.userId.nunique()),
                 "excluded_no_positive_anytime": int(ratings.userId.nunique() - positives.userId.nunique()),
                 "cutoff_timestamp": cutoff, "cutoff_utc": datetime.fromtimestamp(cutoff, timezone.utc).isoformat(),
                 "training_positive_interactions": len(train), "training_users": int(train.userId.nunique()),
                 "training_items": len(catalog), "training_users_under3_kept": int((train_counts < 3).sum()),
                 "post_cut_positive_interactions": len(post), "post_cut_cold_item_positive_interactions": len(post) - len(warm),
                 "post_cut_positive_users": len(post_users), "post_cut_warm_positive_users": len(warm_users),
                 "excluded_no_post_cut_positive": int(positives.userId.nunique()) - len(post_users),
                 "excluded_post_users_under3_train_positives": len(post_users - good_users),
                 "excluded_good_train_users_without_post_warm_positive": len((post_users & good_users) - warm_users),
                 "excluded_selected_target_already_seen": len(already_seen), "eligible_users": len(targets)}
    return train, targets, catalog, candidate


def build_groups(ratings, targets, catalog, seed=42, group_sizes=(500, 1000, 5000)):
    required = sum(group_sizes)
    if len(targets) < required:
        raise ValueError(f"Need {required} eligible users, got {len(targets)}")
    selected = targets.iloc[np.random.default_rng(seed).permutation(len(targets))[:required]]
    chosen_users = set(map(int, selected.userId))
    relevant = ratings[ratings.userId.isin(chosen_users)].sort_values(["userId", "timestamp", "movieId"], kind="stable")
    histories = {int(uid): frame for uid, frame in relevant.groupby("userId", sort=False)}
    itemmap = {int(raw): i for i, raw in enumerate(catalog)}
    groups, offset = {}, 0
    omitted = {"rated_events": 0, "positive_events": 0, "queries_with_cold_rated_context": 0, "queries_with_cold_positive_context": 0}
    for group, size in zip(("model_validation", "validation", "test"), group_sizes):
        rows = []
        for target in selected.iloc[offset:offset + size].itertuples():
            uid, timestamp, raw_target = int(target.userId), int(target.target_time), int(target.raw_target)
            history = histories[uid]
            history = history[history.timestamp < timestamp]
            raw_seen = set(map(int, history.movieId))
            if raw_target in raw_seen:
                raise ValueError("Target leaked into prior rated history")
            positive = history[history.rating >= 4]
            cold_rated = int((~history.movieId.isin(catalog)).sum())
            cold_positive = int((~positive.movieId.isin(catalog)).sum())
            positive_history = [itemmap[int(item)] for item in positive.movieId if int(item) in itemmap]
            target_index = itemmap[raw_target]
            if target_index in positive_history:
                raise ValueError("Target leaked into positive history")
            rows.append({"raw_user": uid, "raw_target": raw_target, "target": target_index, "timestamp": timestamp,
                         "seen": sorted(itemmap[item] for item in raw_seen if item in itemmap),
                         "positive_history": positive_history,
                         "cold_rated_context_events_omitted": cold_rated,
                         "cold_positive_context_events_omitted": cold_positive})
            omitted["rated_events"] += cold_rated
            omitted["positive_events"] += cold_positive
            omitted["queries_with_cold_rated_context"] += int(cold_rated > 0)
            omitted["queries_with_cold_positive_context"] += int(cold_positive > 0)
        groups[group] = rows
        offset += size
    user_groups = [{r["raw_user"] for r in rows} for rows in groups.values()]
    if any(user_groups[i] & user_groups[j] for i in range(3) for j in range(i + 1, 3)):
        raise ValueError("Evaluation user groups overlap")
    return groups, omitted


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ratings", type=Path, default=Path("data/ml32m/ml-32m/ratings.csv"))
    ap.add_argument("--out", type=Path, default=Path("data/recsys_ml32m/gts_source"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        ap.error("Use a new/empty output directory; frozen decisions must not be overwritten")
    args.out.mkdir(parents=True, exist_ok=True)
    source_hash = hashes(args.ratings)
    if source_hash["md5"] != RATINGS_MD5:
        raise ValueError("Source ratings.csv does not match the official MovieLens32M MD5")
    ratings = pd.read_csv(args.ratings, dtype={"userId": "int32", "movieId": "int32", "rating": "float32", "timestamp": "int64"})
    positive = ratings.loc[ratings.rating >= 4, ["userId", "movieId", "timestamp"]]
    scan, chosen = [], None
    for quantile in (.95, .925, .90):
        train, targets, catalog, candidate = cutoff_candidate(ratings, positive, quantile)
        candidate["feasible"] = candidate["eligible_users"] >= 6500
        scan.append(candidate)
        print(json.dumps(candidate), flush=True)
        if candidate["feasible"]:
            chosen = candidate
            break
    if chosen is None:
        dump_json(args.out / "decisions.json", {"protocol": "global_temporal", "candidate_scan": scan,
                  "selection_uses_model_quality": False, "status": "no_feasible_cutoff", "source": source_hash})
        raise ValueError("No cutoff among positive .95/.925/.90 quantiles yields6500 eligible users")
    cutoff = chosen["cutoff_timestamp"]
    train = train.sort_values(["userId", "timestamp", "movieId"], kind="stable").reset_index(drop=True)
    raw_users = np.sort(train.userId.unique())
    usermap = {int(raw): i for i, raw in enumerate(raw_users)}
    itemmap = {int(raw): i for i, raw in enumerate(catalog)}
    train_u = train.userId.map(usermap).to_numpy(dtype=np.int64)
    train_i = train.movieId.map(itemmap).to_numpy(dtype=np.int64)
    train_ts = train.timestamp.to_numpy(dtype=np.int64)
    groups, omitted = build_groups(ratings, targets, catalog, args.seed)
    if not np.all(train_ts < cutoff) or not all(r["timestamp"] >= cutoff for rows in groups.values() for r in rows):
        raise ValueError("Global cutoff invariants failed")
    query_counts = {group: len(rows) for group, rows in groups.items()}
    decisions = {"protocol": "global_temporal", "status": "frozen", "source": {
                    "dataset": "MovieLens32M", "official_url": "https://files.grouplens.org/datasets/movielens/ml-32m.zip",
                    "ratings_filename": "ratings.csv", "official_md5_expected": RATINGS_MD5,
                    "official_md5_verified": True, **source_hash},
                 "positive_threshold": 4, "cutoff_quantile_base": "positive interaction timestamps only",
                 "candidate_scan": scan, "selected": chosen, "seed": args.seed, "group_counts": query_counts,
                 "selection_rule": "First feasible candidate in [.95,.925,.90], latest cutoff; only data availability counts used",
                 "selection_uses_model_quality": False, "frozen_before_model_training": True,
                 "training_rule": "ALL positive interactions timestamp<T; do not filter low-activity training users",
                 "evaluation_rule": ">=3 train positives, >=1 warm positive timestamp>=T; last warm positive selected",
                 "target_tie_rule": "lowest original movieId at maximum warm-positive timestamp",
                 "query_context_rule": "all ratings strictly before target time for seen; positives strictly before target time for SASRec, including post-cut observations",
                 "timestamp_ties_in_context": "All interactions at target timestamp are excluded from context",
                 "cold_context_omitted": omitted, "disjoint_query_users": True,
                 "train_max_timestamp": int(train_ts.max()), "query_min_timestamp": min(r["timestamp"] for rows in groups.values() for r in rows)}
    dump_json(args.out / "decisions.json", decisions)
    np.savez_compressed(args.out / "training_split.npz", user_indices=train_u, item_indices=train_i,
                        timestamps=train_ts, raw_user_ids=raw_users, raw_item_ids=catalog)
    np.save(args.out / "item_ids.npy", catalog)
    np.save(args.out / "raw_user_ids.npy", raw_users)
    np.save(args.out / "train_item_counts.npy", np.bincount(train_i, minlength=len(catalog)))
    dump_json(args.out / "query_records.json", groups)
    targets.to_csv(args.out / "eligible_targets.csv", index=False)
    dump_json(args.out / "dataset_audit.json", {"protocol": "global_temporal", "raw_ratings": len(ratings),
        "positive_interactions": len(positive), "selected_cutoff": chosen, "query_groups": query_counts,
        "cold_context_omitted": omitted, "train_all_positive_before_cutoff": True,
        "low_activity_training_users_retained": True, "all_targets_after_or_at_cutoff": True,
        "target_absent_from_seen_and_positive_history": True})
    manifest = {"protocol": "global_temporal", "dataset": "MovieLens32M", "model": "none_data_preparation_only",
                "training_performed": False, "cutoff_timestamp": cutoff, "cutoff_positive_quantile": chosen["positive_timestamp_quantile"],
                "source": decisions["source"], "selection_uses_model_quality": False,
                "counts": {"training_users": len(raw_users), "items": len(catalog), "training_positive_interactions": len(train),
                           "model_validation": 500, "validation": 1000, "test": 5000, "queries": 6000},
                "filtering": "all rated warm catalog items with timestamp strictly before each target time",
                "index_ids": "zero-based catalog row; item_ids.npy maps to original movieId",
                "query_ids": "group:raw_userId; disjoint model-development/ANN-validation/test users",
                "qrels_format": "query row -> catalog target row ->1.0; generated at model export",
                "seen_format": "query row -> sorted unique zero-based catalog rows; query_records carries per-record seen lists",
                "positive_history": "zero-based warm catalog positives rating>=4 strictly before target timestamp, ordered timestamp/movieId, including post-cut interactions",
                "query_records_sha256": hashes(args.out / "query_records.json")["sha256"],
                "decisions_sha256": hashes(args.out / "decisions.json")["sha256"],
                "notes": ["One global cutoff for all training data; no model-specific or per-user training cutoffs.",
                          "Only evaluation user eligibility requires>=3 training positives; all training users/interactions are retained.",
                          "Warm-target evaluation excludes post-cut cold items; exclusion counts retained in cutoff scan.",
                          "SASRec may consume post-cut positive context; frozen user-factor controls do not update factors."],
                "artifacts": {p.name: hashes(p) for p in sorted(args.out.iterdir()) if p.is_file()}}
    dump_json(args.out / "manifest.json", manifest)
    print(json.dumps({"complete": True, "protocol": "global_temporal", "cutoff": cutoff,
                      "counts": manifest["counts"], "query_records_sha256": manifest["query_records_sha256"]}), flush=True)


if __name__ == "__main__":
    main()

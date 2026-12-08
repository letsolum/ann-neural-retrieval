#!/usr/bin/env python3
"""Train-only Popularity/DecayPop and optional fixed ALS on the frozen GTS split.

Default/--defer-test fits and selects on model_validation only. --evaluate loads
the frozen selection and exports ANN-validation/test predictions without fitting.
Metadata uses relative artifact names and hashes, never private host paths.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
from train_movielens import dump_json, file_hashes, metrics, popularity_predictions

HALF_LIFE_DAYS = (30, 90, 180, 365, 730)


def decay_counts(items, timestamps, n_items, half_life_days):
    reference = int(np.max(timestamps))
    ages_days = (reference - np.asarray(timestamps, dtype=np.float64)) / 86400.
    weights = np.exp(-np.log(2.) * ages_days / float(half_life_days))
    return np.bincount(items, weights=weights, minlength=n_items)


def evaluate_counts(counts, rows):
    predictions = popularity_predictions(counts, rows)
    return metrics(predictions, [row["target"] for row in rows]), predictions


def evaluate_als(users, items, user_map, rows, batch_size=64):
    """CPU exact scores, stable item-ID tie-break; no ANN for this control."""
    predictions = np.full((len(rows), min(100, len(items))), -1, dtype=np.int64)
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        q = users[[user_map[int(row["raw_user"])] for row in batch]]
        scores = q @ items.T
        for i, row in enumerate(batch):
            scores[i, row["seen"]] = -np.inf
        # Stable argsort is inexpensive for the diagnostic cohort and defines ties.
        ids = np.argsort(-scores, axis=1, kind="stable")[:, :predictions.shape[1]]
        chosen = np.take_along_axis(scores, ids, axis=1)
        predictions[start:start + len(batch)] = np.where(np.isfinite(chosen), ids, -1)
    return metrics(predictions, [row["target"] for row in rows]), predictions


def read_source(source):
    with np.load(source / "training_split.npz", allow_pickle=False) as archive:
        users, items, timestamps, raw_users, raw_items = [archive[key] for key in
            ["user_indices", "item_indices", "timestamps", "raw_user_ids", "raw_item_ids"]]
    if not len(items) or users.shape != items.shape or timestamps.shape != items.shape:
        raise ValueError("invalid training split shapes")
    if (users < 0).any() or (users >= len(raw_users)).any() or (items < 0).any() or (items >= len(raw_items)).any():
        raise ValueError("training IDs outside supplied catalog/user mappings")
    records = json.loads((source / "query_records.json").read_text())
    if any(not records.get(group) for group in ["model_validation", "validation", "test"]):
        raise ValueError("all three query groups are required")
    max_train = int(timestamps.max())
    user_sets = [{int(row["raw_user"]) for row in records[group]} for group in ["model_validation", "validation", "test"]]
    if any(user_sets[a] & user_sets[b] for a, b in [(0, 1), (0, 2), (1, 2)]):
        raise ValueError("query groups must contain disjoint users")
    for rows in records.values():
        for row in rows:
            if int(row["timestamp"]) <= max_train:
                raise ValueError("not a global temporal split: query occurs before/at the latest training event")
            target = int(row["target"])
            row["seen"] = sorted(set(map(int, row["seen"])))
            if not 0 <= target < len(raw_items) or target in row["seen"]:
                raise ValueError("invalid or already-seen target")
            if any(x < 0 or x >= len(raw_items) for x in row["seen"]):
                raise ValueError("seen item outside catalog")
            if "raw_target" in row and int(raw_items[target]) != int(row["raw_target"]):
                raise ValueError("target/catalog row mapping mismatch")
    audit = {"training_interactions": len(items), "training_users": len(raw_users), "catalog_items": len(raw_items),
             "training_timestamp_min": int(timestamps.min()), "training_timestamp_max": max_train,
             "global_train_before_all_queries": True, "disjoint_query_users": True,
             "input_sorted_by_timestamp": bool((np.diff(timestamps) >= 0).all()),
             "input_sorted_by_user_then_timestamp": bool((np.diff(users) >= 0).all() and not ((np.diff(users) == 0) & (np.diff(timestamps) < 0)).any()),
             "query_counts": {group: len(records[group]) for group in ["model_validation", "validation", "test"]},
             "source_sha256": {name: file_hashes(source / name)["sha256"] for name in ["training_split.npz", "query_records.json"]}}
    manifest_path = source / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        audit["source_sha256"]["manifest.json"] = file_hashes(manifest_path)["sha256"]
        if "cutoff_timestamp" in manifest:
            cutoff = int(manifest["cutoff_timestamp"])
            if max_train >= cutoff or any(int(row["timestamp"]) < cutoff for rows in records.values() for row in rows):
                raise ValueError("source events disagree with declared global cutoff")
            audit["global_cutoff_timestamp"] = cutoff
    return users, items, timestamps, raw_users, raw_items, records, audit


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--als", action="store_true", help="also fit fixed ALS128 alpha10 reg0.1 iterations20; no grid")
    p.add_argument("--cpu-threads", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--defer-test", action="store_true", help="explicit default: fit on train, choose DecayPop on modeldev, stop")
    mode.add_argument("--evaluate", action="store_true", help="evaluate already-frozen baselines; no training or selection")
    args = p.parse_args(argv)
    if args.cpu_threads < 1:
        p.error("--cpu-threads must be positive")
    if args.source.resolve() == args.out.resolve():
        p.error("baseline output must differ from source")
    args.out.mkdir(parents=True, exist_ok=True)
    users, items, timestamps, raw_users, raw_items, records, audit = read_source(args.source)
    counts = np.bincount(items, minlength=len(raw_items)).astype(np.float64)
    user_map = {int(raw): i for i, raw in enumerate(raw_users)}
    selection_path = args.out / "selected_baselines.json"
    if args.evaluate:
        selected = json.loads(selection_path.read_text())
        if selected["source_audit"]["source_sha256"] != audit["source_sha256"]:
            raise ValueError("source changed since model-validation selection")
        if (args.out / "baseline_reference.json").exists():
            p.error("final baseline evaluation already exists; preserve the frozen evaluation")
    else:
        if selection_path.exists():
            p.error("choose a fresh output directory for a new selection")
        started = time.perf_counter()
        pop_metrics, _ = evaluate_counts(counts, records["model_validation"])
        trials = []
        for half_life in HALF_LIFE_DAYS:
            scores = decay_counts(items, timestamps, len(raw_items), half_life)
            quality, _ = evaluate_counts(scores, records["model_validation"])
            trials.append({"half_life_days": half_life, "model_validation": quality})
        chosen = max(trials, key=lambda row: row["model_validation"]["ndcg_at_10"])
        selected = {"baselines": {"popularity": {"model_validation": pop_metrics}, "decay_popularity": chosen},
                    "decay_trials": trials, "source_audit": audit, "seed": args.seed,
                    "selection": "maximum model_validation nDCG10 only; ties keep the first half-life in30,90,180,365,730",
                    "decay_reference_timestamp": int(timestamps.max()), "decay_formula": "exp(-ln(2)*(max_train_timestamp-event_timestamp)/(86400*half_life_days))",
                    "popularity_counts": "training-positive interactions only; no validation/test updates",
                    "als_enabled": args.als, "test_evaluated": False,
                    "notes": ["No test metrics are computed during fitting/selection.",
                              "All baselines use the same train-only catalog and exclude all query.seen items, including low ratings.",
                              "Ties in popularity/decay ranking use ascending catalog row.",
                              "Metadata contains relative artifact names and content hashes, no private host paths."]}
        if args.als:
            from scipy.sparse import csr_matrix
            import implicit
            from implicit.als import AlternatingLeastSquares
            from threadpoolctl import threadpool_limits
            threadpool_limits(1, user_api="blas")
            if any(int(row["raw_user"]) not in user_map for rows in records.values() for row in rows):
                raise ValueError("fixed ALS control requires warm users in supplied training mapping")
            matrix = csr_matrix((np.ones(len(items), dtype=np.float32), (users, items)), shape=(len(raw_users), len(raw_items)))
            matrix.sum_duplicates(); duplicates = len(items) - matrix.nnz; matrix.data[:] = 1.; matrix.sort_indices()
            model = AlternatingLeastSquares(factors=128, alpha=10., regularization=.1, iterations=20,
                                            num_threads=args.cpu_threads, random_state=args.seed, use_gpu=False)
            print("Fitting fixed CPU ALS128, alpha10, regularization0.1, iterations20", flush=True)
            t0 = time.perf_counter(); model.fit(matrix, show_progress=False); fit_seconds = time.perf_counter() - t0
            uf, vf = np.asarray(model.user_factors, dtype=np.float32), np.asarray(model.item_factors, dtype=np.float32)
            if not np.isfinite(uf).all() or not np.isfinite(vf).all():
                raise ValueError("nonfinite ALS factors")
            threadpool_limits(args.cpu_threads, user_api="blas")
            quality, _ = evaluate_als(uf, vf, user_map, records["model_validation"])
            np.savez_compressed(args.out / "als_factors.npz", user_factors=uf, item_factors=vf, raw_user_ids=raw_users, raw_item_ids=raw_items)
            selected["baselines"]["als"] = {"model_validation": quality, "factors": 128, "alpha": 10., "regularization": .1,
                "iterations": 20, "cpu_threads": args.cpu_threads, "fit_seconds": fit_seconds,
                "duplicate_training_pairs_binarized": int(duplicates), "implicit_version": implicit.__version__,
                "confidence_semantics": "implicit alpha multiplies observed binary1 entries; missing preference0 confidence1; no external+1",
                "factor_artifact": "als_factors.npz", "factor_sha256": file_hashes(args.out / "als_factors.npz")["sha256"],
                "selection": "fixed hyperparameters, no grid; diagnostic matrix factorization, not neural/ANN"}
        selected["fit_and_dev_seconds"] = time.perf_counter() - started
        dump_json(selection_path, selected)
        dump_json(args.out / "deferred_status.json", {"complete": True, "test_evaluated": False, "next_step": "--evaluate after main model selection"})
        print(json.dumps({"selection_complete": True, "baselines": selected["baselines"], "test_evaluated": False}), flush=True)
        return
    # Evaluation only: selection is loaded and never changed based on final test.
    half_life = selected["baselines"]["decay_popularity"]["half_life_days"]
    decayed = decay_counts(items, timestamps, len(raw_items), half_life)
    benchmark_records = records["validation"] + records["test"]
    split = np.asarray(["validation"] * len(records["validation"]) + ["test"] * len(records["test"]))
    targets = np.asarray([row["target"] for row in benchmark_records], dtype=np.int64)
    pred = {"popularity": popularity_predictions(counts, benchmark_records), "decay_popularity": popularity_predictions(decayed, benchmark_records)}
    if selected["als_enabled"]:
        factors_path = args.out / "als_factors.npz"
        if file_hashes(factors_path)["sha256"] != selected["baselines"]["als"]["factor_sha256"]:
            raise ValueError("frozen ALS factors changed")
        from threadpoolctl import threadpool_limits
        threadpool_limits(args.cpu_threads, user_api="blas")
        with np.load(factors_path, allow_pickle=False) as archive:
            _, pred["als"] = evaluate_als(archive["user_factors"], archive["item_factors"], user_map, benchmark_records)
    report = {"model": "gts_train_only_baselines", "source_audit": audit, "selected_half_life_days": half_life,
              "selection_artifact": "selected_baselines.json", "selection_sha256": file_hashes(selection_path)["sha256"],
              "metrics": {}, "prediction_artifacts": {}, "test_evaluated": True}
    for name, predictions in pred.items():
        filename = f"{name}_top100.npy"; np.save(args.out / filename, predictions)
        report["prediction_artifacts"][name] = {"file": filename, "sha256": file_hashes(args.out / filename)["sha256"]}
        report["metrics"][name] = {group: metrics(predictions[split == group], targets[split == group]) for group in ["validation", "test"]}
    np.save(args.out / "targets.npy", targets); np.save(args.out / "splits.npy", split)
    np.save(args.out / "query_ids.npy", np.asarray([f"{group}:{row['raw_user']}" for group, row in zip(split, benchmark_records)]))
    dump_json(args.out / "baseline_reference.json", report)
    print(json.dumps({"evaluation_complete": True, "metrics": report["metrics"]}), flush=True)


if __name__ == "__main__":
    main()

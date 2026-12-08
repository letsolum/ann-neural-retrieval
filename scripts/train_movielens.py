#!/usr/bin/env python3
"""Train a residual neural two-tower recommender on chronological ML-32M splits.

Rating >=4 is positive. For each retained user, last two distinct positive
timestamps define validation and test; train positives must strictly precede the
validation timestamp. All rated items strictly preceding a query are excluded.
Only training-positive items enter the catalog. No pretrained model is used.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import shutil
import socket
import time

import numpy as np

MIRROR = "hazemessam/ml-32m"
REVISION = "42dc8193d723e5de13316f4b663ee5024d87f573"
OFFICIAL = "https://files.grouplens.org/datasets/movielens/ml-32m.zip"
RATINGS_MD5 = "cf12b74f9ad4b94a011f079e26d4270a"


def dump_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def file_hashes(path):
    sha, md5 = hashlib.sha256(), hashlib.md5()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            sha.update(block); md5.update(block)
    return {"sha256": sha.hexdigest(), "md5": md5.hexdigest(), "bytes": path.stat().st_size}


def get_ratings(data_root):
    for candidate in (data_root / "ml-32m/ratings.csv", data_root / "ratings.csv"):
        if candidate.exists():
            return candidate
    from huggingface_hub import hf_hub_download
    source = hf_hub_download(MIRROR, "ratings.csv", repo_type="dataset", revision=REVISION)
    destination = data_root / "ml-32m/ratings.csv"
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)
    return destination


def prepare_split(ratings, minimum_positives=5, minimum_train=3):
    """Return raw-ID training positives and held-out targets, never future-fit items."""
    positive = ratings.loc[ratings.rating >= 4, ["userId", "movieId", "timestamp"]].copy()
    positive = positive.sort_values(["userId", "timestamp", "movieId"], kind="stable")
    initial_count = len(positive)
    counts = positive.groupby("userId", sort=False).size()
    eligible = counts[counts >= minimum_positives].index
    positive = positive[positive.userId.isin(eligible)]
    # One deterministic target per timestamp (lowest raw movie ID). All other
    # same-time interactions are excluded from training by the strict cutoff.
    times = positive.drop_duplicates(["userId", "timestamp"], keep="first")
    enough_times = times.groupby("userId", sort=False).size()
    times = times[times.userId.isin(enough_times[enough_times >= 3].index)]
    times = times.copy()
    times["reverse_rank"] = times.groupby("userId", sort=False).cumcount(ascending=False)
    heldout = times[times.reverse_rank == 1][["userId", "movieId", "timestamp"]].rename(
        columns={"movieId": "val_item", "timestamp": "val_time"})
    test = times[times.reverse_rank == 0][["userId", "movieId", "timestamp"]].rename(
        columns={"movieId": "test_item", "timestamp": "test_time"})
    heldout = heldout.merge(test, on="userId", validate="one_to_one")
    linked = positive.merge(heldout[["userId", "val_time"]], on="userId", validate="many_to_one")
    train = linked[linked.timestamp < linked.val_time].drop(columns="val_time")
    train_counts = train.groupby("userId", sort=False).size()
    keep = train_counts[train_counts >= minimum_train].index
    train = train[train.userId.isin(keep)].copy()
    heldout = heldout[heldout.userId.isin(keep)].sort_values("userId").reset_index(drop=True)
    train = train.sort_values(["userId", "timestamp", "movieId"], kind="stable").reset_index(drop=True)
    if not len(train) or not len(heldout):
        raise ValueError("No valid users after chronological split")
    if not (heldout.val_time < heldout.test_time).all():
        raise ValueError("Validation/test time ordering failed")
    maximum_train_time = train.groupby("userId").timestamp.max()
    strict = maximum_train_time.reindex(heldout.userId).to_numpy() < heldout.val_time.to_numpy()
    if not strict.all():
        raise ValueError("Training contains validation/future timestamps")
    catalog = np.sort(train.movieId.unique())
    heldout["val_warm"] = heldout.val_item.isin(catalog)
    heldout["test_warm"] = heldout.test_item.isin(catalog)
    audit = {"raw_ratings": len(ratings), "raw_users": int(ratings.userId.nunique()),
             "raw_items": int(ratings.movieId.nunique()), "positive_ratings_ge4": initial_count,
             "retained_users": len(heldout), "training_positive_interactions": len(train),
             "catalog_items_train_only": len(catalog), "strict_train_before_val_all": bool(strict.all()),
             "strict_val_before_test_all": bool((heldout.val_time < heldout.test_time).all()),
             "cold_validation_targets": int((~heldout.val_warm).sum()),
             "cold_test_targets": int((~heldout.test_warm).sum()),
             "validation_catalog_coverage": float(heldout.val_warm.mean()),
             "test_catalog_coverage": float(heldout.test_warm.mean()),
             "positive_duplicate_user_item_pairs_train": int(train.duplicated(["userId", "movieId"]).sum()),
             "timestamp_tie_policy": "Targets: lowest movieId at each of last2 DISTINCT positive timestamps. Train strictly before val timestamp; other same-time ratings never moved into train.",
             "notes": ["Per-user temporal split, NOT a global chronological deployment simulation.",
                       "Positive threshold >=4 is fixed; full rated history is used only for seen filtering.",
                       "Catalog derives only from retained-user training positives; cold held-out targets excluded with coverage reported.",
                       "All retained users have >=5 positive ratings, >=3 distinct positive timestamps and >=3 strictly earlier training positives."]}
    return train, heldout, catalog, audit


def make_query_groups(ratings, heldout, catalog, seed, dev_count, ann_val_count, test_count):
    """Use disjoint users for model validation, ANN validation, and final test."""
    import pandas as pd
    rng = np.random.default_rng(seed)
    users = heldout.userId.to_numpy()
    permutation = rng.permutation(len(users))
    by_user = heldout.set_index("userId")
    ordered_users = users[permutation]
    dev_users = [int(u) for u in ordered_users if bool(by_user.loc[u, "val_warm"])][:dev_count]
    used = set(dev_users)
    val_users = [int(u) for u in ordered_users if int(u) not in used and bool(by_user.loc[u, "val_warm"])][:ann_val_count]
    used.update(val_users)
    test_users = [int(u) for u in ordered_users if int(u) not in used and bool(by_user.loc[u, "test_warm"])][:test_count]
    groups = {"model_validation": dev_users, "validation": val_users, "test": test_users}
    if any(not v for v in groups.values()):
        raise ValueError("Insufficient disjoint eligible users for modeldev/ANNval/test")
    selected_users = set(sum(groups.values(), []))
    rated = ratings[ratings.userId.isin(selected_users)].sort_values(["userId", "timestamp", "movieId"])
    history = {int(uid): (frame.movieId.to_numpy(), frame.timestamp.to_numpy()) for uid, frame in rated.groupby("userId", sort=False)}
    mapped_items = {int(raw): i for i, raw in enumerate(catalog)}
    records, seen_target = {}, {}
    for group, group_users in groups.items():
        rows, excluded = [], 0
        for uid in group_users:
            source = by_user.loc[uid]
            target_col, time_col = ("test_item", "test_time") if group == "test" else ("val_item", "val_time")
            target, timestamp = int(source[target_col]), int(source[time_col])
            items, ts = history[uid]
            raw_seen = set(map(int, items[ts < timestamp]))
            if target in raw_seen:
                excluded += 1
                continue
            seen = sorted(mapped_items[item] for item in raw_seen if item in mapped_items)
            rows.append({"raw_user": uid, "target": mapped_items[target], "raw_target": target,
                         "timestamp": timestamp, "seen": seen})
        records[group] = rows
        seen_target[group] = excluded
    if any(not v for v in records.values()):
        raise ValueError("No evaluable queries after target-already-seen exclusion")
    group_users = {name: {r["raw_user"] for r in rows} for name, rows in records.items()}
    assert not (group_users["model_validation"] & group_users["validation"])
    assert not (group_users["model_validation"] & group_users["test"])
    assert not (group_users["validation"] & group_users["test"])
    return records, {"requested_counts": {"model_validation": dev_count, "validation": ann_val_count, "test": test_count},
                     "actual_counts": {g: len(v) for g, v in records.items()}, "disjoint_users": True,
                     "target_already_seen_excluded": seen_target,
                     "sampling": "Seeded user permutation; modeldev first val-warm users, ANNdev next val-warm users, test next test-warm users. Exclude target-already-seen after sampling."}


def metrics(predictions, targets):
    hits = predictions == np.asarray(targets)[:, None]
    rank = np.where(hits.any(axis=1), hits.argmax(axis=1) + 1, np.inf)
    return {"n_queries": len(targets), "recall_at_1": float(np.mean(rank <= 1)),
            "recall_at_10": float(np.mean(rank <= 10)), "recall_at_100": float(np.mean(rank <= 100)),
            "ndcg_at_10": float(np.mean(np.where(rank <= 10, 1 / np.log2(rank + 1), 0)))}


def popularity_predictions(counts, records, k=100):
    order = np.lexsort((np.arange(len(counts)), -counts))
    predictions = np.full((len(records), min(k, len(counts))), -1, dtype=np.int64)
    for row, record in enumerate(records):
        valid = order[~np.isin(order, record["seen"], assume_unique=True)][:predictions.shape[1]]
        predictions[row, :len(valid)] = valid
    return predictions


def norm_stats(vectors):
    norms = np.linalg.norm(vectors, axis=1)
    return {"min": float(norms.min()), "max": float(norms.max()), "mean": float(norms.mean()),
            "std": float(norms.std()), "p05": float(np.percentile(norms, 5)), "p95": float(np.percentile(norms, 95))}


def build_model(torch, n_users, n_items, dimension):
    class TwoTower(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.user_embedding = torch.nn.Embedding(n_users, dimension)
            self.item_embedding = torch.nn.Embedding(n_items, dimension)
            self.user_mlp = torch.nn.Sequential(torch.nn.Linear(dimension, dimension), torch.nn.ReLU(), torch.nn.Linear(dimension, dimension))
            self.item_mlp = torch.nn.Sequential(torch.nn.Linear(dimension, dimension), torch.nn.ReLU(), torch.nn.Linear(dimension, dimension))
            torch.nn.init.normal_(self.user_embedding.weight, std=.05)
            torch.nn.init.normal_(self.item_embedding.weight, std=.05)
            for mlp in (self.user_mlp, self.item_mlp):
                torch.nn.init.xavier_uniform_(mlp[0].weight)
                torch.nn.init.zeros_(mlp[0].bias)
                torch.nn.init.zeros_(mlp[2].weight)
                torch.nn.init.zeros_(mlp[2].bias)

        def user(self, ids):
            v = self.user_embedding(ids)
            return v + self.user_mlp(v)

        def item(self, ids):
            v = self.item_embedding(ids)
            return v + self.item_mlp(v)
    return TwoTower()


def valid_negative_mask(torch, keys, users, items, n_items):
    pairs = users[:, None] * n_items + items
    positions = torch.searchsorted(keys, pairs)
    return (positions == len(keys)) | (keys[positions.clamp(max=len(keys) - 1)] != pairs)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, default=Path("data/ml32m"))
    ap.add_argument("--out", type=Path, default=Path("data/recsys_ml32m/twotower"))
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", "--batchsize", type=int, default=8192)
    ap.add_argument("--negatives", type=int, default=16)
    ap.add_argument("--dimension", type=int, default=128)
    ap.add_argument("--learning-rate", type=float, default=.002)
    ap.add_argument("--regularization", type=float, default=1e-4)
    ap.add_argument("--max-training-seconds", type=float, default=900)
    ap.add_argument("--model-val-users", type=int, default=500)
    ap.add_argument("--ann-val-users", type=int, default=1000)
    ap.add_argument("--test-users", type=int, default=5000)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    import pandas as pd
    import torch
    import torch.nn.functional as F
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        ap.error("CUDA requested but unavailable")
    if min(args.epochs, args.batch_size, args.negatives, args.dimension) < 1:
        ap.error("Training counts must be positive")
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("highest")
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if (out / "training_log.jsonl").exists():
        ap.error("Choose a fresh --out: training_log.jsonl already exists")
    path = get_ratings(args.data_root)
    hashes = file_hashes(path)
    if hashes["md5"] != RATINGS_MD5:
        raise ValueError(f"ratings.csv differs from official ML32M MD5: {hashes['md5']}")
    print("Reading verified MovieLens32M ratings", flush=True)
    ratings = pd.read_csv(path, dtype={"userId": "int32", "movieId": "int32", "rating": "float32", "timestamp": "int64"})
    train, heldout, catalog, audit = prepare_split(ratings)
    records, query_audit = make_query_groups(ratings, heldout, catalog, args.seed,
                                           args.model_val_users, args.ann_val_users, args.test_users)
    audit["query_groups"] = query_audit
    audit["ratings_source"] = {"official_url": OFFICIAL, "mirror_repo": MIRROR, "mirror_revision": REVISION,
                                "official_ratings_md5_expected": RATINGS_MD5, "official_md5_verified": True, **hashes}
    dump_json(out / "dataset_audit.json", audit)
    raw_users = heldout.userId.to_numpy()
    user_map = {int(raw): i for i, raw in enumerate(raw_users)}
    item_map = {int(raw): i for i, raw in enumerate(catalog)}
    train_u = train.userId.map(user_map).to_numpy(dtype=np.int64)
    train_i = train.movieId.map(item_map).to_numpy(dtype=np.int64)
    train_timestamps = train.timestamp.to_numpy(dtype=np.int64)
    train_counts = np.bincount(train_i, minlength=len(catalog))
    # Persist exact membership/chronology needed to independently reproduce/audit.
    np.savez_compressed(out / "training_split.npz", user_indices=train_u, item_indices=train_i,
                        timestamps=train_timestamps, raw_user_ids=raw_users, raw_item_ids=catalog)
    heldout.to_csv(out / "heldout_all_users.csv", index=False)
    dump_json(out / "query_records.json", records)
    del ratings, train, heldout, train_timestamps
    n_users, n_items = len(raw_users), len(catalog)
    device = torch.device(args.device)
    model = build_model(torch, n_users, n_items, args.dimension).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    train_u_gpu = torch.from_numpy(train_u).to(device)
    train_i_gpu = torch.from_numpy(train_i).to(device)
    train_keys = torch.from_numpy(np.unique(train_u * n_items + train_i)).to(device)
    del train_u, train_i

    @torch.inference_mode()
    def item_vectors():
        model.eval()
        return torch.cat([model.item(torch.arange(s, min(s + 8192, n_items), device=device))
                          for s in range(0, n_items, 8192)])

    @torch.inference_mode()
    def evaluate(group_records, items=None, export_queries=False):
        model.eval()
        if items is None:
            items = item_vectors()
        predictions, query_vectors = [], []
        k = min(100, n_items)
        for offset in range(0, len(group_records), 128):
            batch = group_records[offset:offset + 128]
            q = model.user(torch.tensor([user_map[r["raw_user"]] for r in batch], device=device))
            scores = q @ items.T
            for j, r in enumerate(batch):
                scores[j, r["seen"]] = -torch.inf
            vals, ids = torch.topk(scores, k, dim=1)
            ids = ids.masked_fill(~torch.isfinite(vals), -1)
            predictions.append(ids.cpu().numpy())
            if export_queries:
                query_vectors.append(q.cpu().numpy())
        ids = np.vstack(predictions)
        return metrics(ids, [r["target"] for r in group_records]), ids, np.vstack(query_vectors) if export_queries else None

    # Record the random-initialization control, but it is not eligible as "trained" best.
    initial, _, _ = evaluate(records["model_validation"])
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config.update({"model": "residual_neural_two_tower", "n_users": n_users, "n_items": n_items,
                   "architecture": "ID embedding d -> Linear(d,d),ReLU,Linear(d,d) + residual embedding; separate user/item towers",
                   "loss": "mean softplus(-(user·positive - user·negative)) over valid uniform negatives + mean squared output-vector norms penalty",
                   "negative_filter": "training-positive user-item pairs only, GPU searchsorted, up to10 rejection resamples then invalid mask",
                   "checkpoint_selection": "maximum full-catalog filtered model-validation nDCG@10; no test evaluation during training",
                   "model_validation_initial": initial})
    dump_json(out / "training_config.json", config)
    print(json.dumps({"audit": audit, "initial_model_validation": initial}), flush=True)
    training_start = time.perf_counter()
    best_metric, best_epoch, stale = -1.0, None, 0
    stop_reason = "max_epochs"
    for epoch in range(1, args.epochs + 1):
        model.train()
        start = time.perf_counter()
        permutation = torch.randperm(len(train_u_gpu), device=device)
        losses, seen_examples, remaining_invalid = 0.0, 0, 0
        for offset in range(0, len(permutation), args.batch_size):
            idx = permutation[offset:offset + args.batch_size]
            users, positives = train_u_gpu[idx], train_i_gpu[idx]
            negatives = torch.randint(n_items, (len(idx), args.negatives), device=device)
            valid = valid_negative_mask(torch, train_keys, users, negatives, n_items)
            for _ in range(10):
                if bool(valid.all()):
                    break
                negatives = torch.where(valid, negatives, torch.randint(n_items, negatives.shape, device=device))
                valid = valid_negative_mask(torch, train_keys, users, negatives, n_items)
            optimizer.zero_grad(set_to_none=True)
            u, pos, neg = model.user(users), model.item(positives), model.item(negatives)
            margin = (u * pos).sum(dim=-1)[:, None] - (u[:, None, :] * neg).sum(dim=-1)
            bpr = (F.softplus(-margin) * valid).sum() / valid.sum().clamp(min=1)
            penalty = u.square().sum(-1).mean() + pos.square().sum(-1).mean() + neg.square().sum(-1).mean()
            loss = bpr + args.regularization * penalty
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            losses += float(loss.detach()) * len(idx)
            seen_examples += len(idx)
            remaining_invalid += int((~valid).sum())
            if time.perf_counter() - training_start >= args.max_training_seconds:
                stop_reason = "training_time_budget"
                break
        dev_metrics, _, _ = evaluate(records["model_validation"])
        better = dev_metrics["ndcg_at_10"] > best_metric
        if better:
            best_metric, best_epoch, stale = dev_metrics["ndcg_at_10"], epoch, 0
            # Only tensors in the state dictionary; no pickled model class.
            torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, out / "best_state.pt")
        else:
            stale += 1
        log = {"epoch": epoch, "mean_loss": losses / seen_examples, "examples": seen_examples,
               "epoch_fraction": seen_examples / len(train_u_gpu), "epoch_seconds_including_validation": time.perf_counter() - start,
               "total_training_seconds": time.perf_counter() - training_start, "remaining_invalid_negatives_masked": remaining_invalid,
               "model_validation": dev_metrics, "new_best": better, "best_epoch": best_epoch}
        with (out / "training_log.jsonl").open("a") as f:
            f.write(json.dumps(log, allow_nan=False) + "\n")
        print(json.dumps(log), flush=True)
        if stop_reason == "training_time_budget":
            break
        if stale >= args.patience:
            stop_reason = "early_stopping"
            break
        if epoch % 5 == 0:
            for param_group in optimizer.param_groups:
                param_group["lr"] *= .5
    model.load_state_dict(torch.load(out / "best_state.pt", map_location=device, weights_only=True))
    model.eval()
    final_items_gpu = item_vectors()
    final_items = final_items_gpu.cpu().numpy().astype(np.float32)
    benchmark_records = records["validation"] + records["test"]
    _, exact, queries = evaluate(benchmark_records, final_items_gpu, True)
    popular = popularity_predictions(train_counts, benchmark_records)
    splits = np.asarray(["validation"] * len(records["validation"]) + ["test"] * len(records["test"]))
    targets = np.asarray([r["target"] for r in benchmark_records], dtype=np.int64)
    query_ids = np.asarray([f"{s}:{r['raw_user']}" for s, r in zip(splits, benchmark_records)])
    ref = {"model": "trained_two_tower_ml32m", "all_queries": len(benchmark_records), "exact": {}, "popularity": {},
           "model_selection": {"best_epoch": best_epoch, "selection_metric": "model_validation_ndcg_at_10",
                               "best_metric": best_metric, "initial_metrics": initial, "stop_reason": stop_reason,
                               "training_seconds": time.perf_counter() - training_start,
                               "model_validation_users": len(records["model_validation"]), "test_used_for_selection": False},
           "notes": ["Metrics use deterministic disjoint warm-target query user samples, not all held-out users.",
                     "Model and ANN validation users are disjoint from test users; all retained users have training data.",
                     "Popularity counts only training-positive interactions and uses the same full rated-history exclusions."]}
    for split_name in ("validation", "test"):
        mask = splits == split_name
        ref["exact"][split_name] = metrics(exact[mask], targets[mask])
        ref["popularity"][split_name] = metrics(popular[mask], targets[mask])
    # Independent exported-vector score reconstruction on16 benchmark queries.
    sample = np.linspace(0, len(queries) - 1, min(16, len(queries)), dtype=int)
    reconstructed = torch.from_numpy(queries[sample]).to(device) @ torch.from_numpy(final_items).to(device).T
    for j, qi in enumerate(sample):
        reconstructed[j, benchmark_records[qi]["seen"]] = -torch.inf
    verify_ids = reconstructed.topk(min(100, n_items), dim=1).indices.cpu().numpy()
    ref["export_verification"] = {"sample_rows": sample.tolist(), "top100_overlap": float(np.mean([
        len(set(a) & set(b)) / len(a) for a, b in zip(verify_ids, exact[sample])]))}
    if ref["export_verification"]["top100_overlap"] < .999:
        raise ValueError("Exported raw MIPS embeddings disagree with model ranking")
    arrays = {"embeddings.npy": final_items, "queries.npy": queries.astype(np.float32), "splits.npy": splits,
              "query_ids.npy": query_ids, "targets.npy": targets, "item_ids.npy": catalog,
              "raw_user_ids.npy": raw_users, "train_item_counts.npy": train_counts,
              "exact_filtered_top100.npy": exact, "popularity_top100.npy": popular}
    for filename, array in arrays.items():
        if np.issubdtype(array.dtype, np.floating) and not np.isfinite(array).all():
            raise ValueError(f"Nonfinite {filename}")
        np.save(out / filename, array)
    dump_json(out / "seen.json", {str(i): r["seen"] for i, r in enumerate(benchmark_records)})
    dump_json(out / "qrels.json", {str(i): {str(int(target)): 1.0} for i, target in enumerate(targets)})
    dump_json(out / "model_reference.json", ref)
    manifest = {"created_utc": datetime.now(timezone.utc).isoformat(), "model": "trained_two_tower_ml32m",
                "training_performed": True, "pretrained_model_used": False, "dataset": "MovieLens32M",
                "ratings_source": audit["ratings_source"], "architecture": config["architecture"],
                "metric": "inner_product", "normalization": "NONE: raw learned dot-product scores", "dtype": "float32",
                "embedding_dim": args.dimension, "counts": {"items": n_items, "training_users": n_users,
                "training_positive_interactions": len(train_u_gpu), "queries": len(queries),
                "validation": len(records["validation"]), "test": len(records["test"])},
                "item_norms": norm_stats(final_items), "query_norms": norm_stats(queries),
                "item_vectors": "trained item_embedding + item_mlp(item_embedding)",
                "query_vectors": "trained user_embedding + user_mlp(user_embedding)",
                "filtering": "all ratings strictly before each query timestamp, regardless of rating value",
                "index_ids": "zero-based catalog row, item_ids.npy maps to original movieId",
                "query_ids": "validation:raw_userId or test:raw_userId; groups have disjoint users",
                "qrels_format": "query row -> catalog row -> 1.0", "seen_format": "query row -> sorted unique catalog rows",
                "checkpoint_sha256": file_hashes(out / "best_state.pt")["sha256"],
                "training_config": config, "model_selection": ref["model_selection"],
                "host": socket.gethostname(), "device": str(device),
                "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                "torch": torch.__version__, "numpy": np.__version__, "pandas": pd.__version__, "python": platform.python_version(),
                "limitations": ["ID-based collaborative two-tower; not a sequential recommender or cold-start model.",
                                "Per-user chronological holdout is not a globally time-consistent deployment split.",
                                "No history updates/retraining between validation and test; filtering does include newly rated items.",
                                "Warm-target evaluation excludes catalog cold-start cases; coverage is reported.",
                                "Timing-budget training can stop mid-epoch; exact processed fraction is logged."],
                "artifacts": {p.name: file_hashes(p) for p in sorted(out.iterdir()) if p.is_file() and p.name != "manifest.json"}}
    dump_json(out / "manifest.json", manifest)
    print(json.dumps({"done": str(out), "reference": ref}, indent=2), flush=True)


if __name__ == "__main__":
    main()

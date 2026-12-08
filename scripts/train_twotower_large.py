#!/usr/bin/env python3
"""From-scratch larger residual two-tower ablation on the frozen ML32M split.

Training ALWAYS stops before final test evaluation. Use --export-only after all
candidate models have been selected/compared on model-development validation.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import socket
import time

import numpy as np

from train_movielens import dump_json, file_hashes, metrics, norm_stats, popularity_predictions, valid_negative_mask


def build_large_model(torch, users, items, dimension=256, hidden=512):
    class LargeTwoTower(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.user_embedding = torch.nn.Embedding(users, dimension)
            self.item_embedding = torch.nn.Embedding(items, dimension)
            def tower():
                return torch.nn.Sequential(torch.nn.Linear(dimension, hidden), torch.nn.ReLU(),
                    torch.nn.Linear(hidden, hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, dimension))
            self.user_mlp, self.item_mlp = tower(), tower()
            torch.nn.init.normal_(self.user_embedding.weight, std=.05)
            torch.nn.init.normal_(self.item_embedding.weight, std=.05)
            for mlp in (self.user_mlp, self.item_mlp):
                for layer in (mlp[0], mlp[2]):
                    torch.nn.init.xavier_uniform_(layer.weight)
                    torch.nn.init.zeros_(layer.bias)
                torch.nn.init.zeros_(mlp[4].weight)
                torch.nn.init.zeros_(mlp[4].bias)

        def user(self, ids):
            embedding = self.user_embedding(ids)
            return embedding + self.user_mlp(embedding)

        def item(self, ids):
            embedding = self.item_embedding(ids)
            return embedding + self.item_mlp(embedding)
    return LargeTwoTower()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source-data", type=Path, default=Path("data/recsys_ml32m/twotower"))
    ap.add_argument("--query-records", type=Path, default=Path("data/recsys_ml32m/evaluation_v3/query_records.json"))
    ap.add_argument("--out", type=Path, default=Path("data/recsys_ml32m/twotower_large"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--dimension", type=int, default=256)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--batch", "--batch-size", type=int, default=8192)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--negatives", type=int, default=16)
    ap.add_argument("--learning-rate", type=float, default=.002)
    ap.add_argument("--regularization", type=float, default=1e-4)
    ap.add_argument("--max-training-seconds", type=float, default=900)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--defer-export", action="store_true", default=True, help="Training always defers export; accepted explicitly for clarity")
    ap.add_argument("--export-only", action="store_true")
    args = ap.parse_args()
    if args.source_data.resolve() == args.out.resolve():
        ap.error("Larger model output must differ from source experiment")
    if min(args.dimension, args.hidden, args.batch, args.epochs, args.negatives, args.patience) < 1:
        ap.error("All dimension/count arguments must be positive")
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("highest")
    device = torch.device(args.device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda:0")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            ap.error("CUDA requested but unavailable")
        torch.cuda.set_device(device)
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.export_only and (args.out / "training_log.jsonl").exists():
        ap.error("Use a new --out; existing training will not be overwritten")
    source_manifest = json.loads((args.source_data / "manifest.json").read_text())
    source_hashes = {name: file_hashes(args.source_data / name) for name in (
        "training_split.npz", "item_ids.npy", "raw_user_ids.npy", "train_item_counts.npy", "query_records.json", "manifest.json")}
    for name, hashes in source_hashes.items():
        expected = source_manifest.get("artifacts", {}).get(name, {}).get("sha256")
        if expected and expected != hashes["sha256"]:
            raise ValueError(f"Source changed: {name}")
    with np.load(args.source_data / "training_split.npz", allow_pickle=False) as archive:
        train_u, train_i, train_ts = archive["user_indices"], archive["item_indices"], archive["timestamps"]
        raw_users, catalog = archive["raw_user_ids"], archive["raw_item_ids"]
    if not np.array_equal(catalog, np.load(args.source_data / "item_ids.npy", allow_pickle=False)):
        raise ValueError("Training catalog does not match source item map")
    if not np.array_equal(raw_users, np.load(args.source_data / "raw_user_ids.npy", allow_pickle=False)):
        raise ValueError("Training user map does not match source")
    n_users, n_items = len(raw_users), len(catalog)
    user_map = {int(uid): i for i, uid in enumerate(raw_users)}
    records = json.loads(args.query_records.read_text())
    original_records = json.loads((args.source_data / "query_records.json").read_text())
    core_keys = ("raw_user", "raw_target", "target", "timestamp", "seen")
    for group in ("model_validation", "validation"):
        if [{k: r[k] for k in core_keys} for r in records[group]] != [{k: r[k] for k in core_keys} for r in original_records[group]]:
            raise ValueError(f"Fixed {group} differs from source")
    groups = {name: {r["raw_user"] for r in rows} for name, rows in records.items()}
    for a, b in (("model_validation", "validation"), ("model_validation", "test"), ("validation", "test")):
        if groups[a] & groups[b]:
            raise ValueError("Query user groups overlap")
    is_gts = source_manifest.get("protocol") == "global_temporal"
    if is_gts:
        cutoff = int(source_manifest["cutoff_timestamp"])
        if not (train_ts < cutoff).all():
            raise ValueError("GTS train must strictly precede the global cutoff")
        if any(r["timestamp"] < cutoff for rows in records.values() for r in rows):
            raise ValueError("GTS targets must be at or after the global cutoff")
    if not is_gts and groups["test"] & {r["raw_user"] for rows in original_records.values() for r in rows}:
        raise ValueError("Fresh final test overlaps original diagnostic query users")
    max_train_ts = np.full(n_users, -1, dtype=np.int64)
    np.maximum.at(max_train_ts, train_u, train_ts)
    for group, rows in records.items():
        for r in rows:
            if max_train_ts[user_map[r["raw_user"]]] >= r["timestamp"]:
                raise ValueError(f"Training chronology mismatch in {group}")
            if int(catalog[r["target"]]) != int(r["raw_target"]) or r["target"] in r["seen"]:
                raise ValueError("Query target/catalog/seen mismatch")
    del train_ts
    counts = np.bincount(train_i, minlength=n_items)
    if not np.array_equal(counts, np.load(args.source_data / "train_item_counts.npy", allow_pickle=False)):
        raise ValueError("Training interaction counts changed")
    if args.export_only:
        config = json.loads((args.out / "training_config.json").read_text())
        if config["source_hashes"]["training_split.npz"]["sha256"] != source_hashes["training_split.npz"]["sha256"]:
            raise ValueError("Export training source differs from fitted model")
        dimension, hidden = config["dimension"], config["hidden"]
    else:
        dimension, hidden = args.dimension, args.hidden
    # This constructor uses fresh random weights; no source checkpoint is loaded.
    model = build_large_model(torch, n_users, n_items, dimension, hidden).to(device)
    n_parameters = sum(p.numel() for p in model.parameters())

    @torch.inference_mode()
    def item_vectors():
        model.eval()
        return torch.cat([model.item(torch.arange(i, min(i + 8192, n_items), device=device))
                          for i in range(0, n_items, 8192)])

    @torch.inference_mode()
    def evaluate(group_records, items=None, export_queries=False):
        model.eval()
        if items is None:
            items = item_vectors()
        predictions, queries = [], []
        for offset in range(0, len(group_records), 128):
            batch = group_records[offset:offset + 128]
            q = model.user(torch.tensor([user_map[r["raw_user"]] for r in batch], device=device))
            scores = q @ items.T
            for j, r in enumerate(batch):
                scores[j, r["seen"]] = -torch.inf
            values, ids = torch.topk(scores, min(100, n_items), dim=1)
            predictions.append(ids.masked_fill(~torch.isfinite(values), -1).cpu().numpy())
            if export_queries:
                queries.append(q.cpu().numpy())
        ids = np.vstack(predictions)
        return metrics(ids, np.array([r["target"] for r in group_records])), ids, np.vstack(queries) if export_queries else None

    if not args.export_only:
        config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
        config.update({"model": "large_residual_two_tower", "n_users": n_users, "n_items": n_items,
                       "training_positive_interactions": len(train_u), "parameter_count": n_parameters,
                       "architecture": f"Separate ID Embedding({dimension}) + [Linear({dimension},{hidden}),ReLU,Linear({hidden},{hidden}),ReLU,Linear({hidden},{dimension})] residual towers",
                       "source_hashes": source_hashes, "query_records_sha256": file_hashes(args.query_records)["sha256"],
                       "fresh_random_initialization": True, "pretrained_or_source_weights_used": False,
                       "selection": "max model_validation nDCG10 only; no test evaluation during training",
                       "loss": "BPR16 uniform negatives, train-positive rejection; mean softplus(-margin) + regularization times sum of mean squared user/positive/negative output norms",
                       "tf32_allowed": False, "torch": torch.__version__, "host": socket.gethostname(),
                       "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None})
        initial, _, _ = evaluate(records["model_validation"])
        config["initial_model_validation"] = initial
        dump_json(args.out / "training_config.json", config)
        print(json.dumps({"start": "large_twotower", "parameters": n_parameters, "initial_validation": initial}), flush=True)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
        train_u_gpu = torch.from_numpy(train_u).to(device)
        train_i_gpu = torch.from_numpy(train_i).to(device)
        keys = torch.from_numpy(np.unique(train_u * n_items + train_i)).to(device)
        del train_u, train_i
        started = time.perf_counter()
        best_metric, best_epoch, stale = -1., None, 0
        stop_reason = "max_epochs"
        for epoch in range(1, args.epochs + 1):
            model.train()
            epoch_started = time.perf_counter()
            order = torch.randperm(len(train_u_gpu), device=device)
            loss_sum, processed, invalid_count = 0., 0, 0
            for offset in range(0, len(order), args.batch):
                idx = order[offset:offset + args.batch]
                users, positive_ids = train_u_gpu[idx], train_i_gpu[idx]
                negative_ids = torch.randint(n_items, (len(idx), args.negatives), device=device)
                valid = valid_negative_mask(torch, keys, users, negative_ids, n_items)
                for _ in range(10):
                    if bool(valid.all()):
                        break
                    negative_ids = torch.where(valid, negative_ids, torch.randint(n_items, negative_ids.shape, device=device))
                    valid = valid_negative_mask(torch, keys, users, negative_ids, n_items)
                optimizer.zero_grad(set_to_none=True)
                u, p, n = model.user(users), model.item(positive_ids), model.item(negative_ids)
                margin = (u * p).sum(-1)[:, None] - (u[:, None, :] * n).sum(-1)
                bpr = (F.softplus(-margin) * valid).sum() / valid.sum().clamp(min=1)
                regularization = u.square().sum(-1).mean() + p.square().sum(-1).mean() + n.square().sum(-1).mean()
                loss = bpr + args.regularization * regularization
                if not bool(torch.isfinite(loss)):
                    raise ValueError("Nonfinite loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
                optimizer.step()
                loss_sum += float(loss.detach()) * len(idx)
                processed += len(idx)
                invalid_count += int((~valid).sum())
                if time.perf_counter() - started >= args.max_training_seconds:
                    stop_reason = "training_time_budget"
                    break
            dev, _, _ = evaluate(records["model_validation"])
            better = dev["ndcg_at_10"] > best_metric
            if better:
                best_metric, best_epoch, stale = dev["ndcg_at_10"], epoch, 0
                torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, args.out / "best_state.pt")
            else:
                stale += 1
            log = {"epoch": epoch, "mean_loss": loss_sum / processed, "examples": processed,
                   "epoch_fraction": processed / len(train_u_gpu), "epoch_seconds_including_validation": time.perf_counter() - epoch_started,
                   "total_training_seconds": time.perf_counter() - started, "model_validation": dev,
                   "new_best": better, "best_epoch": best_epoch, "invalid_negatives_masked": invalid_count}
            with (args.out / "training_log.jsonl").open("a") as f:
                f.write(json.dumps(log) + "\n")
            print(json.dumps(log), flush=True)
            if stop_reason == "training_time_budget":
                break
            if stale >= args.patience:
                stop_reason = "early_stopping"
                break
            if epoch % 5 == 0:
                for group in optimizer.param_groups:
                    group["lr"] *= .5
        selection = {"best_epoch": best_epoch, "best_model_validation_ndcg10": best_metric,
                     "stop_reason": stop_reason, "training_seconds": time.perf_counter() - started,
                     "test_used_for_selection": False, "parameter_count": n_parameters,
                     "checkpoint_sha256": file_hashes(args.out / "best_state.pt")["sha256"]}
        dump_json(args.out / "model_selection.json", selection)
        dump_json(args.out / "training_complete.json", {"complete": True, "export_deferred": True,
                   "test_evaluated": False, "model_selection": selection})
        print(json.dumps({"training_complete": True, "test_evaluated": False, "selection": selection}), flush=True)
        return

    # This branch is explicit and must only be invoked after all model choices.
    selection = json.loads((args.out / "model_selection.json").read_text())
    if file_hashes(args.out / "best_state.pt")["sha256"] != selection["checkpoint_sha256"]:
        raise ValueError("Selected checkpoint changed")
    model.load_state_dict(torch.load(args.out / "best_state.pt", map_location=device, weights_only=True), strict=True)
    model.eval()
    item_tensor = item_vectors()
    items = item_tensor.cpu().numpy().astype(np.float32)
    combined_records = records["validation"] + records["test"]
    _, exact, queries = evaluate(combined_records, item_tensor, True)
    queries = queries.astype(np.float32)
    splits = np.array(["validation"] * len(records["validation"]) + ["test"] * len(records["test"]))
    targets = np.array([r["target"] for r in combined_records], dtype=np.int64)
    query_ids = np.array([f"{s}:{r['raw_user']}" for s, r in zip(splits, combined_records)])
    popular = popularity_predictions(counts, combined_records)
    reference = {"model": "trained_large_two_tower_ml32m", "all_queries": len(queries), "exact": {}, "popularity": {},
                 "model_selection": selection, "parameter_count": n_parameters,
                 "notes": ["Fresh random initialization; same training positives/objective/negative sampling as smaller MLP.",
                           "Larger hidden layers and item/user dimension change capacity and compute together.",
                           "Modeldev alone selects checkpoint; export/test occurs only by explicit export-only call.",
                           "MLP uses frozen user-ID factors; unlike SASRec it does not encode newer query-time positive history."]}
    for split_name in ("validation", "test"):
        mask = splits == split_name
        reference["exact"][split_name] = metrics(exact[mask], targets[mask])
        reference["popularity"][split_name] = metrics(popular[mask], targets[mask])
    arrays = {"embeddings.npy": items, "queries.npy": queries, "splits.npy": splits, "targets.npy": targets,
              "query_ids.npy": query_ids, "item_ids.npy": catalog, "raw_user_ids.npy": raw_users,
              "train_item_counts.npy": counts, "exact_filtered_top100.npy": exact, "popularity_top100.npy": popular}
    for name, array in arrays.items():
        if np.issubdtype(array.dtype, np.floating) and not np.isfinite(array).all():
            raise ValueError(f"Nonfinite {name}")
        np.save(args.out / name, array)
    dump_json(args.out / "seen.json", {str(i): r["seen"] for i, r in enumerate(combined_records)})
    dump_json(args.out / "qrels.json", {str(i): {str(int(target)): 1.} for i, target in enumerate(targets)})
    if is_gts:
        reference["notes"][0] = "Fresh random initialization on GTS training positives; unchanged architecture, BPR16 and negative filtering."
    dump_json(args.out / "model_reference.json", reference)
    shutil.copyfile(args.query_records, args.out / "query_records.json")
    manifest = {"created_utc": datetime.now(timezone.utc).isoformat(), "model": reference["model"],
                "training_performed": True, "pretrained_model_used": False, "dataset": "MovieLens32M",
                "architecture": config["architecture"], "parameter_count": n_parameters, "training_config": config,
                "source_hashes": source_hashes, "query_records_sha256": file_hashes(args.query_records)["sha256"],
                "metric": "inner_product", "normalization": "NONE: raw learned dot-product scores", "dtype": "float32",
                "embedding_dim": dimension, "counts": {"items": n_items, "training_users": n_users,
                    "queries": len(queries), "validation": len(records["validation"]), "test": len(records["test"])},
                "item_norms": norm_stats(items), "query_norms": norm_stats(queries),
                "filtering": source_manifest["filtering"], "index_ids": source_manifest["index_ids"],
                "qrels_format": source_manifest["qrels_format"], "seen_format": source_manifest["seen_format"],
                "model_selection": selection, "checkpoint_sha256": selection["checkpoint_sha256"],
                "notes": reference["notes"], "torch": torch.__version__, "host": socket.gethostname(),
                "artifacts": {p.name: file_hashes(p) for p in sorted(args.out.iterdir()) if p.is_file() and p.name != "manifest.json"}}
    if is_gts:
        manifest["protocol"] = "global_temporal"
        manifest["cutoff_timestamp"] = cutoff
    dump_json(args.out / "manifest.json", manifest)
    print(json.dumps({"export_complete": str(args.out), "reference": reference}), flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Train SASRec-style causal retrieval from scratch; test export is explicitly deferred.

Uses pinned official GSASRec architecture with independent output embeddings and
sampled-softmax training. This is NOT a reproduction of the gSASRec loss/paper.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import types

import numpy as np
from train_movielens import dump_json, file_hashes, metrics, norm_stats, popularity_predictions

SOURCE_COMMIT = "7e350285fb4721377c96e20ace7c74bf19bea57b"


def copy_frozen_training(source, destination):
    source, destination = Path(source), Path(destination)
    if source.resolve() == destination.resolve():
        raise ValueError("--export-dir must differ from the trained checkpoint directory")
    if destination.exists() and any(destination.iterdir()):
        raise ValueError("--export-dir must be new or empty; prior exports are never overwritten")
    filenames = ["best_state.pt", "training_config.json", "model_selection.json", "training_log.jsonl", "training_complete.json"]
    for name in filenames:
        if not (source / name).is_file():
            raise ValueError(f"missing frozen training artifact: {name}")
    destination.mkdir(parents=True, exist_ok=True)
    for name in filenames:
        shutil.copyfile(source / name, destination / name)
    if (source / "query_records.json").exists():
        shutil.copyfile(source / "query_records.json", destination / "training_query_records.json")


def cache_matches(manifest_path, expected):
    try:
        return json.loads(Path(manifest_path).read_text()) == expected
    except (OSError, ValueError):
        return False


def tail_training_pairs(users, items, n_items, length):
    users, items = np.asarray(users), np.asarray(items)
    if users.shape != items.shape or len(users) < 1 or (np.diff(users) < 0).any():
        raise ValueError("training interactions must be nonempty and grouped by sorted user index")
    if (items < 0).any() or (items >= n_items).any():
        raise ValueError("training item row out of range")
    starts = np.r_[0, np.flatnonzero(np.diff(users)) + 1]
    ends = np.r_[starts[1:], len(users)]
    tails = np.full((len(starts), length + 1), n_items + 1, dtype=np.int64)
    for row, (start, end) in enumerate(zip(starts, ends)):
        sequence = items[max(start, end - length - 1):end] + 1
        tails[row, -len(sequence):] = sequence
    return tails[:, :-1].copy(), tails[:, 1:].copy()


def encode_positive_history(raw_items, timestamps, cutoff, item_map, n_items, length):
    sequence = [item_map[int(item)] + 1 for item, timestamp in zip(raw_items, timestamps)
                if int(timestamp) < int(cutoff) and int(item) in item_map]
    result = np.full(length, n_items + 1, dtype=np.int64)
    if sequence:
        sequence = sequence[-length:]
        result[-len(sequence):] = sequence
    return result


def safe_attention_forward(self, queries, keys, causality=False):
    """Official attention semantics with defined softmax for fully masked rows."""
    import torch
    q, k, v = self.query_proj(queries), self.key_proj(keys), self.val_proj(keys)
    q = torch.cat(q.chunk(self.num_heads, dim=2), dim=0)
    k = torch.cat(k.chunk(self.num_heads, dim=2), dim=0)
    v = torch.cat(v.chunk(self.num_heads, dim=2), dim=0)
    logits = q @ k.transpose(1, 2) / k.size(-1) ** .5
    valid_keys = torch.sign(torch.sum(torch.abs(keys), dim=-1)).repeat(self.num_heads, 1).unsqueeze(1)
    allowed = valid_keys != 0
    if causality:
        allowed = allowed & torch.ones(logits.shape[-2:], dtype=torch.bool, device=logits.device).tril()[None]
    logits = logits.masked_fill(~allowed, -torch.inf)
    any_allowed = allowed.any(dim=-1, keepdim=True)
    logits = torch.where(any_allowed, logits, torch.zeros_like(logits))
    attention = torch.softmax(logits, dim=-1)
    attention = attention.masked_fill(~any_allowed, 0.)
    query_mask = torch.sign(torch.sum(torch.abs(queries), dim=-1)).repeat(self.num_heads, 1).unsqueeze(-1)
    attention = attention * query_mask
    weights = torch.stack(attention.chunk(self.num_heads, dim=0), dim=1)
    output = self.dropout(attention) @ v
    return torch.cat(output.chunk(self.num_heads, dim=0), dim=2), weights


def build_model(source, n_items, config):
    import torch
    commit = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if commit != SOURCE_COMMIT:
        raise ValueError(f"expected official source commit {SOURCE_COMMIT}, found {commit}")
    subprocess.run(["git", "-C", str(source), "diff", "--exit-code", "HEAD", "--", "gsasrec.py", "transformer_decoder.py"], check=True, capture_output=True)
    sys.path.insert(0, str(source.resolve()))
    from gsasrec import GSASRec
    model = GSASRec(n_items, sequence_length=config["length"], embedding_dim=config["dimension"],
                    num_heads=config["heads"], num_blocks=config["blocks"], dropout_rate=config["dropout"], reuse_item_embeddings=False)
    for module in model.modules():
        if isinstance(module, torch.nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0., std=.02)
        elif isinstance(module, torch.nn.Linear):
            torch.nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
    for block in model.transformer_blocks:
        block.multihead_attention.forward = types.MethodType(safe_attention_forward, block.multihead_attention)
    return model


def query_inputs(ratings_path, records, catalog, length):
    n_items = len(catalog)
    if all("positive_history" in row for rows in records.values() for row in rows):
        result = {}
        for group, rows in records.items():
            tokens = np.full((len(rows), length), n_items + 1, dtype=np.int64)
            for i, row in enumerate(rows):
                history = np.asarray(row["positive_history"], dtype=np.int64)
                if not len(history) or (history < 0).any() or (history >= n_items).any():
                    raise ValueError(f"invalid supplied positive_history for {group} row{i}")
                if not set(history).issubset(set(row["seen"])):
                    raise ValueError("positive history includes an item outside strictly-before-query seen history")
                history = history[-length:] + 1
                tokens[i, -len(history):] = history
            result[group] = tokens
        return result
    if ratings_path is None:
        raise ValueError("--ratings required unless every query record supplies positive_history")
    import pandas as pd
    users = {int(r["raw_user"]) for rows in records.values() for r in rows}
    pieces = []
    for chunk in pd.read_csv(ratings_path, chunksize=1000000, dtype={"userId": "int32", "movieId": "int32", "rating": "float32", "timestamp": "int64"}):
        piece = chunk[(chunk.rating >= 4) & chunk.userId.isin(users)]
        if len(piece):
            pieces.append(piece[["userId", "movieId", "timestamp"]])
    if not pieces:
        raise ValueError("no query-user positive history in ratings")
    frame = pd.concat(pieces).sort_values(["userId", "timestamp", "movieId"], kind="stable")
    histories = {int(uid): (group.movieId.to_numpy(), group.timestamp.to_numpy()) for uid, group in frame.groupby("userId", sort=False)}
    item_map = {int(raw): i for i, raw in enumerate(catalog)}
    result = {}
    for group, rows in records.items():
        arrays = []
        for record in rows:
            raw_items, timestamps = histories[int(record["raw_user"])]
            arrays.append(encode_positive_history(raw_items, timestamps, record["timestamp"], item_map, len(catalog), length))
        result[group] = np.asarray(arrays, dtype=np.int64)
        if (result[group][:, -1] == len(catalog) + 1).any():
            raise ValueError(f"empty positive history for {group} query")
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-data", type=Path, required=True)
    p.add_argument("--query-records", type=Path, required=True)
    p.add_argument("--ratings", type=Path, help="fallback only; not needed with positive_history in query records")
    p.add_argument("--source", type=Path, default=Path("external/gsasrec"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--export-dir", type=Path, help="with --export-only, copy frozen training artifacts and export a fresh cohort here")
    p.add_argument("--device", default="cuda")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--negatives", type=int, default=64)
    p.add_argument("--dimension", type=int, default=128)
    p.add_argument("--length", type=int, default=100)
    p.add_argument("--heads", type=int, default=2)
    p.add_argument("--blocks", type=int, default=2)
    p.add_argument("--dropout", type=float, default=.2)
    p.add_argument("--learning-rate", type=float, default=.001)
    p.add_argument("--max-training-seconds", type=float, default=1200)
    p.add_argument("--patience", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--export-only", action="store_true", help="explicit final test evaluation/export of frozen best checkpoint")
    p.add_argument("--defer-export", action=argparse.BooleanOptionalAction, default=True)
    args = p.parse_args(argv)
    if args.export_dir is not None and not args.export_only:
        p.error("--export-dir requires --export-only")
    import torch
    import torch.nn.functional as F
    if min(args.epochs, args.batch_size, args.negatives, args.dimension, args.length, args.heads, args.blocks) < 1 or args.dimension % args.heads:
        p.error("invalid dimensions or training controls")
    args.out.mkdir(parents=True, exist_ok=True)
    config_path = args.out / "training_config.json"
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    frozen_training_dir = args.out
    export_query_sha256 = file_hashes(args.query_records)["sha256"]
    if args.export_only:
        config = json.loads(config_path.read_text())
        if export_query_sha256 != config["query_records_sha256"] and args.export_dir is None:
            p.error("query records changed: use --export-dir to preserve prior cohort outputs")
        if file_hashes(args.source_data / "training_split.npz")["sha256"] != config["training_split_sha256"]:
            p.error("training/catalog source changed since training")
        if args.export_dir is not None:
            copy_frozen_training(args.out, args.export_dir)
            args.out = args.export_dir
            config_path = args.out / "training_config.json"
            shutil.copyfile(args.query_records, args.out / "query_records.json")
    elif (args.out / "training_log.jsonl").exists():
        p.error("choose a fresh output directory for a new training run")
    torch.manual_seed(config["seed"]); np.random.seed(config["seed"])
    torch.set_num_threads(4)
    device = torch.device(args.device)
    with np.load(args.source_data / "training_split.npz", allow_pickle=False) as archive:
        train_users, train_items, catalog = (archive[key] for key in ["user_indices", "item_indices", "raw_item_ids"])
        timestamps = archive["timestamps"]
    if (np.diff(train_users) < 0).any() or ((np.diff(train_users) == 0) & (np.diff(timestamps) < 0)).any():
        raise ValueError("training input must retain original user/time ordering")
    n_items = len(catalog)
    records = json.loads(args.query_records.read_text())
    for group in ["model_validation", "validation", "test"]:
        if not records.get(group):
            raise ValueError(f"missing {group} query records")
    user_groups = [{r["raw_user"] for r in records[group]} for group in ["model_validation", "validation", "test"]]
    if any(user_groups[i] & user_groups[j] for i in range(3) for j in range(i)):
        raise ValueError("model-validation/ANN-validation/test users must be disjoint")
    for rows in records.values():
        for row in rows:
            if row["target"] in row["seen"]:
                raise ValueError("withheld query target is marked seen")
    cache = args.out / "query_inputs.npz"
    cache_manifest = args.out / "query_inputs_manifest.json"
    cache_identity = {"query_records_sha256": export_query_sha256, "sequence_length": config["length"],
                      "catalog_sha256": hashlib.sha256(catalog.tobytes()).hexdigest()}
    if cache.exists() and args.export_only and cache_matches(cache_manifest, cache_identity):
        with np.load(cache, allow_pickle=False) as archive:
            inputs = {group: archive[group] for group in records}
    else:
        print("Preparing strictly-before-query positive histories (no test metrics)", flush=True)
        inputs = query_inputs(args.ratings, records, catalog, config["length"])
        np.savez_compressed(cache, **inputs)
        dump_json(cache_manifest, cache_identity)
    model = build_model(args.source, n_items, config).to(device)

    @torch.inference_mode()
    def evaluate(group):
        model.eval()
        item_vectors = model.get_output_embeddings().weight[1:n_items + 1]
        predictions, vectors = [], []
        for start in range(0, len(records[group]), 128):
            rows = records[group][start:start + 128]
            tokens = torch.from_numpy(inputs[group][start:start + 128]).to(device)
            hidden, _ = model(tokens)
            query = hidden[:, -1, :]
            scores = query @ item_vectors.T
            for i, row in enumerate(rows):
                scores[i, row["seen"]] = -torch.inf
            values, ids = scores.topk(min(100, n_items), dim=1)
            ids = ids.masked_fill(~torch.isfinite(values), -1)
            predictions.append(ids.cpu().numpy()); vectors.append(query.cpu().numpy())
        predicted = np.vstack(predictions)
        return metrics(predicted, [r["target"] for r in records[group]]), predicted, np.vstack(vectors)

    if not args.export_only:
        x, y = tail_training_pairs(train_users, train_items, n_items, config["length"])
        x_gpu = torch.from_numpy(x).to(device); y_gpu = torch.from_numpy(y).to(device)
        initial, _, _ = evaluate("model_validation")
        config.update({"model": "sasrec_sampled_softmax_from_scratch", "n_items": n_items, "source_commit": SOURCE_COMMIT,
                       "pretrained_weights_used": False, "source_url": "https://github.com/asash/gSASRec-pytorch",
                       "training_split_sha256": file_hashes(args.source_data / "training_split.npz")["sha256"],
                       "query_records_sha256": file_hashes(args.query_records)["sha256"],
                       "model_validation_initial": initial, "training_users": len(x), "training_positive_interactions_source": len(train_items),
                       "training_position_targets_per_epoch": int(((x != n_items + 1) & (y != n_items + 1)).sum()),
                       "loss": "sampled-softmax cross-entropy, positive+64(default) uniform negatives per valid position; collisions with that target masked",
                       "negative_limitation": "Other known user positives may be sampled as negatives; no future targets are consulted.",
                       "sequence_policy": "Last length+1 train-positive items per user; shift by1; padding N+1, valid items1..N; same-time training ties follow raw item order.",
                       "attention_safety_patch": "Fully-masked padding rows receive zero logits before softmax, then zero attention, preventing NaN backward; valid-row architecture unchanged.",
                       "checkpoint_selection": "Highest model-validation filtered full-catalog nDCG10 only. Test evaluation deferred by default."})
        dump_json(config_path, config); shutil.copyfile(args.query_records, args.out / "query_records.json")
        optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
        best, best_epoch, stale = -1., None, 0
        start_training = time.perf_counter(); stop_reason = "max_epochs"
        print(json.dumps({"initial_model_validation": initial, "config": config}), flush=True)
        for epoch in range(1, config["epochs"] + 1):
            model.train(); permutation = torch.randperm(len(x_gpu), device=device)
            total_loss, positions, seen_users = 0., 0, 0
            start_epoch = time.perf_counter()
            for offset in range(0, len(x_gpu), config["batch_size"]):
                batch = permutation[offset:offset + config["batch_size"]]
                source, target = x_gpu[batch], y_gpu[batch]
                hidden, _ = model(source)
                valid = (source != n_items + 1) & (target != n_items + 1)
                hidden, positive = hidden[valid], target[valid]
                if not len(positive):
                    continue
                negatives = torch.randint(1, n_items + 1, (len(positive), config["negatives"]), device=device)
                output = model.get_output_embeddings()
                pos_score = (hidden * output(positive)).sum(-1, keepdim=True)
                neg_score = torch.einsum("pd,pnd->pn", hidden, output(negatives))
                neg_score = neg_score.masked_fill(negatives == positive[:, None], -torch.inf)
                logits = torch.cat([pos_score, neg_score], dim=1)
                loss = F.cross_entropy(logits, torch.zeros(len(positive), dtype=torch.long, device=device))
                if not torch.isfinite(loss):
                    raise ValueError("nonfinite training loss")
                optimizer.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
                optimizer.step()
                total_loss += float(loss.detach()) * len(positive); positions += len(positive); seen_users += len(batch)
                if time.perf_counter() - start_training >= config["max_training_seconds"]:
                    stop_reason = "training_time_budget"; break
            dev_metrics, _, _ = evaluate("model_validation")
            improved = dev_metrics["ndcg_at_10"] > best
            if improved:
                best, best_epoch, stale = dev_metrics["ndcg_at_10"], epoch, 0
                torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, args.out / "best_state.pt")
            else:
                stale += 1
            log = {"epoch": epoch, "mean_loss": total_loss / max(1, positions), "examples": positions,
                   "users_processed": seen_users, "epoch_fraction": seen_users / len(x_gpu),
                   "epoch_seconds_including_validation": time.perf_counter() - start_epoch,
                   "total_training_seconds": time.perf_counter() - start_training,
                   "model_validation": dev_metrics, "new_best": improved, "best_epoch": best_epoch}
            with (args.out / "training_log.jsonl").open("a") as f:
                f.write(json.dumps(log) + "\n")
            print(json.dumps(log), flush=True)
            if stop_reason == "training_time_budget":
                break
            if stale >= config["patience"]:
                stop_reason = "early_stopping"; break
        selection = {"best_epoch": best_epoch, "selection_metric": "model_validation_ndcg_at_10", "best_metric": best,
                     "initial_metrics": initial, "stop_reason": stop_reason, "training_seconds": time.perf_counter() - start_training,
                     "model_validation_users": len(records["model_validation"]), "test_used_for_selection": False}
        dump_json(args.out / "model_selection.json", selection)
        dump_json(args.out / "training_complete.json", {"complete": True, "model_selection": selection,
                  "test_evaluated": False, "export_deferred": args.defer_export, "checkpoint_sha256": file_hashes(args.out / "best_state.pt")["sha256"]})
        if args.defer_export:
            print("Training complete; final test remains untouched. Run --export-only after model selection.", flush=True)
            return
    selection = json.loads((args.out / "model_selection.json").read_text())
    model.load_state_dict(torch.load(args.out / "best_state.pt", map_location=device, weights_only=True))
    exact, queries = [], []
    ref = {"model": "sasrec_sampled_softmax_ml32m", "exact": {}, "popularity": {}, "model_selection": selection,
           "export_query_records_sha256": export_query_sha256, "frozen_training_directory": str(frozen_training_dir),
           "notes": ["Trained from scratch; SASRec-style architecture with sampled-softmax, not gSASRec loss reproduction.",
                     "Positive histories strictly precede query time; test histories may legally include earlier validation-time positives."]}
    for group in ["validation", "test"]:
        scores, ids, query = evaluate(group)
        ref["exact"][group] = scores; exact.append(ids); queries.append(query)
    benchmark_records = records["validation"] + records["test"]
    exact = np.vstack(exact); queries = np.vstack(queries).astype(np.float32)
    items = model.get_output_embeddings().weight[1:n_items + 1].detach().cpu().numpy().astype(np.float32)
    counts = np.bincount(train_items, minlength=n_items)
    popular = popularity_predictions(counts, benchmark_records)
    splits = np.asarray(["validation"] * len(records["validation"]) + ["test"] * len(records["test"]))
    targets = np.asarray([row["target"] for row in benchmark_records])
    for group in ["validation", "test"]:
        mask = splits == group
        ref["popularity"][group] = metrics(popular[mask], targets[mask])
    ref["all_queries"] = len(targets)
    arrays = {"embeddings.npy": items, "queries.npy": queries, "splits.npy": splits, "targets.npy": targets,
              "query_ids.npy": np.asarray([f"{s}:{row['raw_user']}" for s, row in zip(splits, benchmark_records)]),
              "item_ids.npy": catalog, "exact_filtered_top100.npy": exact, "popularity_top100.npy": popular}
    for filename, values in arrays.items():
        if np.issubdtype(values.dtype, np.floating) and not np.isfinite(values).all():
            raise ValueError(f"nonfinite export: {filename}")
        np.save(args.out / filename, values)
    dump_json(args.out / "seen.json", {str(i): row["seen"] for i, row in enumerate(benchmark_records)})
    dump_json(args.out / "qrels.json", {str(i): {str(int(target)): 1.} for i, target in enumerate(targets)})
    dump_json(args.out / "model_reference.json", ref)
    manifest = {"created_utc": datetime.now(timezone.utc).isoformat(), "model": ref["model"], "training_performed": True,
                "pretrained_model_used": False, "dataset": "MovieLens32M", "source_commit": SOURCE_COMMIT,
                "export_query_records_sha256": export_query_sha256, "frozen_training_directory": str(frozen_training_dir),
                "metric": "inner_product", "normalization": "NONE: raw sequential hidden/output embedding inner product",
                "embedding_dim": items.shape[1], "counts": {"items": n_items, "queries": len(targets),
                    "validation": len(records["validation"]), "test": len(records["test"])},
                "item_norms": norm_stats(items), "query_norms": norm_stats(queries), "training_config": config,
                "model_selection": selection, "checkpoint_sha256": file_hashes(args.out / "best_state.pt")["sha256"],
                "limitations": ["Latest100 train-positive transitions per user; no long-range history beyond100 inputs.",
                                "Sampled-softmax negatives exclude the target only; other known positives can be false negatives.",
                                "Per-user chronological warm-target benchmark, not a global chronological deployment simulation."]}
    source_protocol = json.loads((args.source_data / "manifest.json").read_text())
    if source_protocol.get("protocol") == "global_temporal":
        manifest["protocol"] = "global_temporal"
        manifest["cutoff_timestamp"] = source_protocol["cutoff_timestamp"]
        manifest["limitations"] = [s for s in manifest["limitations"] if not s.startswith("Per-user chronological")]
        manifest["limitations"].append("Global temporal train cutoff; disjoint validation/test users share the post-cut period.")
    dump_json(args.out / "manifest.json", manifest)
    print(json.dumps({"export_complete": str(args.out), "reference": ref}), flush=True)


if __name__ == "__main__":
    main()

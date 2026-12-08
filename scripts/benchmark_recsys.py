#!/usr/bin/env python3
"""Full-catalog ANN recommendation benchmark on fixed trained model scores.

No vector normalization: scores are the model's original inner products.
Input arrays: embeddings.npy [items,d], queries.npy [queries,d], splits.npy with
validation/test strings, optional query_ids.npy. qrels.json and seen.json are
keyed by original query ROW index; item IDs are embedding ROW indices.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import shutil
import socket
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import benchmark as common


def audit_raw(x, name):
    if x.ndim != 2 or x.dtype != np.float32 or not len(x):
        raise ValueError(f"{name} must be a nonempty float32 matrix")
    if not np.isfinite(x).all():
        raise ValueError(f"{name} contains nonfinite values")
    norms = np.linalg.norm(x, axis=1)
    return {"shape": list(x.shape), "dtype": str(x.dtype), "norm_min": float(norms.min()),
            "norm_max": float(norms.max()), "norm_mean": float(norms.mean()), "norm_std": float(norms.std()),
            "norm_p05": float(np.percentile(norms, 5)), "norm_p50": float(np.percentile(norms, 50)),
            "norm_p95": float(np.percentile(norms, 95)), "zero_vectors": int((norms == 0).sum()),
            "normalization_applied": False}


def filter_seen(ids, scores, seen, k):
    """Keep ranking order, remove seen/-1, and pad short outputs explicitly."""
    valid = (ids >= 0) & ~np.isin(ids, seen)
    retained = np.flatnonzero(valid)[:k]
    out_ids = np.full(k, -1, dtype=np.int64)
    out_scores = np.full(k, -np.inf, dtype=np.float32)
    out_ids[:len(retained)] = ids[retained]
    out_scores[:len(retained)] = scores[retained]
    return out_scores, out_ids


def retrieve(index, query, vectors, seen, k=100, rerank=False):
    fetch = min(len(vectors), k + len(seen))
    scores, ids = common.search(index, query, fetch, vectors, rerank)
    filtered_scores, filtered_ids = filter_seen(ids[0], scores[0], seen, k)
    # Unfiltered recall is calculated on the same candidate search, before exclusion.
    raw_ids = np.full(k, -1, dtype=np.int64)
    raw_ids[:min(k, len(ids[0]))] = ids[0, :k]
    return filtered_scores, filtered_ids, raw_ids


def quality(index, queries, vectors, seen_lists, rerank=False):
    filtered, raw = [], []
    for row, seen in enumerate(seen_lists):
        _, ids, raw_ids = retrieve(index, queries[row:row + 1], vectors, seen, 100, rerank)
        filtered.append(ids); raw.append(raw_ids)
    return np.asarray(filtered), np.asarray(raw)


def recommendation_metrics(predicted, relevance):
    ndcg10, recall10, recall100 = [], [], []
    for row, rel in zip(predicted, relevance):
        positive = {int(doc): float(gain) for doc, gain in rel.items() if float(gain) > 0}
        if not positive:
            ndcg10.append(np.nan); recall10.append(np.nan); recall100.append(np.nan); continue
        gains = np.asarray([positive.get(int(doc), 0.) if doc >= 0 else 0. for doc in row[:10]])
        ideal = np.asarray(sorted(positive.values(), reverse=True)[:10])
        idcg = (ideal / np.log2(np.arange(len(ideal)) + 2)).sum()
        ndcg10.append(float((gains / np.log2(np.arange(len(gains)) + 2)).sum() / idcg))
        recall10.append(len({int(x) for x in row[:10] if x >= 0} & positive.keys()) / len(positive))
        recall100.append(len({int(x) for x in row[:100] if x >= 0} & positive.keys()) / len(positive))
    return np.asarray(ndcg10), np.asarray(recall10), np.asarray(recall100)


def timing(index, queries, vectors, seen_lists, timing_rows, seed, repeats, rerank=False):
    rng = np.random.default_rng(seed)
    for row in timing_rows[:min(20, len(timing_rows))]:
        retrieve(index, queries[row:row + 1], vectors, seen_lists[row], 100, rerank)
    samples = np.zeros((repeats, len(timing_rows)), dtype=np.float64)
    for repeat in range(repeats):
        for pos in rng.permutation(len(timing_rows)):
            row = timing_rows[pos]
            start = time.perf_counter_ns()
            retrieve(index, queries[row:row + 1], vectors, seen_lists[row], 100, rerank)
            samples[repeat, pos] = (time.perf_counter_ns() - start) / 1e6
    # Group only identical fetch sizes. Max-overfetch batching would change HNSW
    # search effort and PQ-rerank candidates relative to singleton quality.
    buckets = defaultdict(list)
    for row in timing_rows:
        buckets[min(len(vectors), 100 + len(seen_lists[row]))].append(int(row))
    batches = []
    for fetch, rows in buckets.items():
        for start in range(0, len(rows), 32):
            ids = rows[start:start + 32]
            batches.append((fetch, ids, np.ascontiguousarray(queries[ids])))
    qps = []
    for _ in range(repeats):
        order = rng.permutation(len(batches))
        start = time.perf_counter()
        for pos in order:
            fetch, rows, batch = batches[pos]
            scores, ids = common.search(index, batch, fetch, vectors, rerank)
            for i, row in enumerate(rows):
                filter_seen(ids[i], scores[i], seen_lists[row], 100)
        qps.append(len(timing_rows) / (time.perf_counter() - start))
    return samples, qps, [len(rows) for _, rows, _ in batches]


def specs(d, nlist, pq_bits=6, pq_m=(8, 16), hnsw_ef=(16, 32, 64, 128, 256, 512)):
    result = [{"family": "flat", "name": "flat", "settings": [{}]}]
    for m in [16, 32]:
        result.append({"family": "hnsw", "name": f"hnsw_m{m}", "m": m,
                       "settings": [{"efSearch": ef} for ef in sorted(set(hnsw_ef))]})
    probes = sorted(set(min(p, nlist) for p in [1, 4, 16, 64, 128, nlist]))
    result.append({"family": "ivfflat", "name": "ivfflat", "settings": [{"nprobe": p} for p in probes]})
    for m in sorted(set(pq_m)):
        if m < 1 or d % m:
            raise ValueError(f"PQ subspace count m={m} must be a positive divisor of d={d}")
        result.append({"family": "ivfpq", "name": f"ivfpq_m{m}_b{pq_bits}", "m": m, "bits": pq_bits,
                       "settings": [{"nprobe": p, "rerank": r} for p in probes for r in [False, True]]})
    return result


def make_index(faiss, spec, d, nlist, seed):
    if spec["family"] != "ivfpq":
        return common.create_index(faiss, spec, d, nlist, seed)
    index = faiss.IndexIVFPQ(faiss.IndexFlatIP(d), d, nlist, spec["m"], spec["bits"], faiss.METRIC_INNER_PRODUCT)
    index.cp.seed = seed; index.cp.niter = 20
    index.pq.cp.seed = seed; index.pq.cp.niter = 20
    return index


def choose_on_validation(records):
    selections = []
    for target in [.9, .95, .99]:
        eligible = [r for r in records if r["validation"]["filtered_ann_recall_at_10"] >= target]
        winner = min(eligible, key=lambda r: (r["validation"]["latency_mean_ms"], r["config"])) if eligible else None
        selections.append({"target_validation_recall_at_10": target,
                           "target_metric": "filtered_ann_recall_at_10",
                           "selected": winner["config"] if winner else None,
                           "validation": winner["validation"] if winner else None,
                           "test": winner["test"] if winner else None,
                           "selection_rule": "min validation filtered end-to-end mean latency subject to filtered ANN Recall@10 threshold"})
    return selections


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--nlist", type=int, default=64)
    p.add_argument("--pq-bits", type=int, default=6)
    p.add_argument("--pq-m", type=int, nargs="+", default=[8, 16])
    p.add_argument("--hnsw-ef", type=int, nargs="+", default=[16, 32, 64, 128, 256, 512])
    p.add_argument("--train-size", type=int, default=100000)
    p.add_argument("--max-per-split", type=int, default=2000, help="0 uses all available validation/test queries")
    p.add_argument("--timing-per-split", type=int, default=100)
    p.add_argument("--repeats", type=int, default=3)
    args = p.parse_args(argv)
    if min(args.threads, args.nlist, args.timing_per_split, args.repeats, args.train_size, *args.pq_m, *args.hnsw_ef) < 1 or args.max_per_split < 0:
        p.error("invalid integer parameter")
    if args.pq_bits not in [4, 5, 6, 7, 8]:
        p.error("--pq-bits must be between4 and8")
    import faiss
    from threadpoolctl import threadpool_limits
    threadpool_limits(args.threads); faiss.omp_set_num_threads(args.threads)
    vectors = np.load(args.data / "embeddings.npy", mmap_mode="r")
    all_queries = np.load(args.data / "queries.npy", mmap_mode="r")
    all_split = np.load(args.data / "splits.npy", allow_pickle=False)
    audit = {"embeddings": audit_raw(vectors, "embeddings"), "queries": audit_raw(all_queries, "queries")}
    if vectors.shape[1] != all_queries.shape[1] or all_split.shape != (len(all_queries),):
        p.error("dimension/split shape mismatch")
    if not set(all_split.tolist()) <= {"validation", "test"}:
        p.error("splits.npy must contain only validation/test strings")
    all_qids = np.load(args.data / "query_ids.npy", allow_pickle=False) if (args.data / "query_ids.npy").exists() else np.arange(len(all_queries))
    if all_qids.shape != (len(all_queries),):
        p.error("query_ids.npy shape mismatch")
    qrels = json.loads((args.data / "qrels.json").read_text())
    seen = json.loads((args.data / "seen.json").read_text())
    n, d = vectors.shape
    rng = np.random.default_rng(args.seed)
    query_rows = []
    for label in ["validation", "test"]:
        pool = np.flatnonzero(all_split == label)
        if not len(pool):
            p.error(f"no {label} queries")
        selected = rng.permutation(pool)
        if args.max_per_split:
            selected = selected[:args.max_per_split]
        query_rows.extend(selected.tolist())
    query_rows = np.asarray(query_rows)
    query_ids, split = all_qids[query_rows], all_split[query_rows]
    queries = np.ascontiguousarray(all_queries[query_rows])
    seen_lists, relevance = [], []
    for original_row in query_rows:
        key = str(int(original_row))
        if key not in seen or key not in qrels:
            p.error(f"missing seen/qrels for query row {key}")
        viewed = np.asarray(sorted(set(int(x) for x in seen[key])), dtype=np.int64)
        rel = {int(doc): float(gain) for doc, gain in qrels[key].items() if float(gain) > 0}
        if not rel or any(doc < 0 or doc >= n for doc in rel) or any(x < 0 or x >= n for x in viewed):
            p.error(f"invalid item IDs or empty positive qrels for query row {key}")
        if set(viewed) & rel.keys():
            p.error(f"withheld positive is marked seen for query row {key}")
        seen_lists.append(viewed); relevance.append(rel)
    timing_rows = []
    for label in ["validation", "test"]:
        pool = np.flatnonzero(split == label)
        timing_rows.extend(rng.choice(pool, min(args.timing_per_split, len(pool)), replace=False).tolist())
    timing_rows = np.asarray(timing_rows)
    args.out.mkdir(parents=True, exist_ok=True)
    records_path = args.out / "results.jsonl"
    if records_path.exists():
        p.error("choose a fresh --out; existing results are not overwritten")
    np.savez_compressed(args.out / "splits.npz", query_ids=query_ids, original_query_rows=query_rows, split=split,
                        timing_rows=timing_rows, corpus_ids=np.arange(n), seen_counts=np.asarray([len(x) for x in seen_lists]))
    for filename in ["manifest.json", "model_manifest.json", "model_reference.json"]:
        if (args.data / filename).exists():
            shutil.copyfile(args.data / filename, args.out / filename)
    independent_metrics = None
    independent_path = args.data / "exact_filtered_top100.npy"
    if independent_path.exists():
        independent_all = np.load(independent_path, mmap_mode="r")
        if independent_all.ndim != 2 or len(independent_all) != len(all_queries):
            p.error("independent exact_filtered_top100.npy query count mismatch")
        independent = np.asarray(independent_all[query_rows])
        np.save(args.out / "independent_reference_neighbors.npy", independent)
        ref_ndcg, ref_r10, ref_r100 = recommendation_metrics(independent, relevance)
        independent_metrics = {label: {"n_queries": int((split == label).sum()),
                              "ndcg_at_10": common.mean_or_none(ref_ndcg[split == label]),
                              "relevance_recall_at_10": common.mean_or_none(ref_r10[split == label]),
                              "relevance_recall_at_100": common.mean_or_none(ref_r100[split == label])}
                               for label in ["validation", "test"]}
    nlist = min(args.nlist, max(1, n // 39))
    if min(n, args.train_size) < max(nlist, 2 ** args.pq_bits):
        p.error("training sample must contain at least max(nlist, 2**pq_bits) vectors")
    if any(d % m for m in args.pq_m):
        p.error("all --pq-m values must divide the embedding dimension")
    train_rows = rng.permutation(n)[:min(n, args.train_size)]
    training = np.ascontiguousarray(vectors[train_rows])
    np.save(args.out / "training_rows.npy", train_rows)
    input_files = ["embeddings.npy", "queries.npy", "splits.npy", "qrels.json", "seen.json"]
    if (args.data / "query_ids.npy").exists():
        input_files.append("query_ids.npy")
    for filename in ["manifest.json", "model_manifest.json", "model_reference.json", "exact_filtered_top100.npy"]:
        if (args.data / filename).exists():
            input_files.append(filename)
    metadata = {"experiment": "trained_recommendation_ann", "n": n, "d": d,
                "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                "host": socket.gethostname(), "platform": platform.platform(), "python": sys.version,
                "numpy": np.__version__, "faiss": faiss.__version__, "faiss_compile_options": faiss.get_compile_options(),
                "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
                "audit": audit, "actual_nlist": nlist, "loadavg_start": list(os.getloadavg()),
                "pq_bits": args.pq_bits, "pq_subspace_counts": args.pq_m, "hnsw_ef_search": args.hnsw_ef,
                "train_sample_count": len(train_rows),
                "quality_query_count": len(queries), "timing_query_count": len(timing_rows),
                "sha256": {name: common.hash_file(args.data / name) for name in input_files},
                "seen_count_min": min(len(x) for x in seen_lists), "seen_count_max": max(len(x) for x in seen_lists),
                "seen_count_mean": float(np.mean([len(x) for x in seen_lists])),
                "independent_reference_metrics": independent_metrics,
                "notes": ["RAW inner product. Never normalize trained recommender vectors; doing so changes model scores.",
                          "Validation/test histories and withheld labels supplied by dataset, not randomly mixed.",
                          "Per-query fetch=min(catalog_size,100+unique_seen_count), same for exact and every ANN configuration.",
                          "Quality and singleton timing use identical per-query fetch. Timing includes exclusion, padding and rerank where applicable.",
                          "Unfiltered ANN Recall@10/100 is measured before seen exclusion from the SAME overfetched search.",
                          "Filtered ANN Recall@10/100 is fidelity to filtered exact top-k. Relevance Recall@10/100 and nDCG10 use withheld positives.",
                          "Batch<=32 groups identical fetch sizes; actual batch sizes may be much smaller than32.",
                          "Sparse implicit withheld relevance is not exhaustive human judgment. Metrics evaluate the fixed recommendation protocol.",
                          f"PQ uses{args.pq_bits}bits ({2 ** args.pq_bits}centroids/subspace); trained on{len(train_rows)} item vectors.",
                          "Index bytes are serialized storage, not peak resident RAM. Rerank retains the original item vectors.",
                          "Catalog size and history-aware overfetch affect ANN's speed advantage; exact Flat remains a candidate.",
                          "HNSW efSearch below requested fetch does not imply only efSearch total neighbors; large k materially increases work."]}
    common.dump_json(args.out / "metadata.json", metadata)
    flat = faiss.IndexFlatIP(d); flat.add(vectors)
    t0 = time.perf_counter()
    exact_filtered, exact_raw = quality(flat, queries, vectors, seen_lists)
    metadata["ground_truth_seconds"] = time.perf_counter() - t0
    np.save(args.out / "exact_neighbors.npy", exact_raw)
    np.save(args.out / "exact_filtered_neighbors.npy", exact_filtered)
    del flat
    configurations = specs(d, nlist, args.pq_bits, args.pq_m, args.hnsw_ef)
    random.Random(args.seed).shuffle(configurations)
    records = []
    for spec in configurations:
        print(f"Building {spec['name']}", flush=True)
        index = make_index(faiss, spec, d, nlist, args.seed)
        t0 = time.perf_counter()
        if not index.is_trained:
            index.train(training)
        train_s = time.perf_counter() - t0
        coarse_hash = None
        if spec["family"] in ["ivfflat", "ivfpq"]:
            coarse_hash = hashlib.sha256(index.quantizer.reconstruct_n(0, nlist).tobytes()).hexdigest()
        t0 = time.perf_counter(); index.add(vectors); add_s = time.perf_counter() - t0
        storage = int(faiss.serialize_index(index).nbytes)
        settings_list = list(spec["settings"]); random.Random(args.seed + 1).shuffle(settings_list)
        for settings in settings_list:
            if "efSearch" in settings:
                index.hnsw.efSearch = settings["efSearch"]
            if "nprobe" in settings:
                index.nprobe = settings["nprobe"]
            rerank = settings.get("rerank", False)
            suffix = "_".join(f"{key}{value}" for key, value in settings.items())
            name = spec["name"] + ("_" + suffix if suffix else "")
            load_start = list(os.getloadavg())
            predictions, raw_predictions = quality(index, queries, vectors, seen_lists, rerank)
            raw10, raw100 = common.ann_recall(raw_predictions, exact_raw, 10), common.ann_recall(raw_predictions, exact_raw, 100)
            filtered10, filtered100 = common.ann_recall(predictions, exact_filtered, 10), common.ann_recall(predictions, exact_filtered, 100)
            ndcg10, rel10, rel100 = recommendation_metrics(predictions, relevance)
            samples, throughput, batch_sizes = timing(index, queries, vectors, seen_lists, timing_rows, args.seed + 123, args.repeats, rerank)
            record = {"config": name, "family": spec["family"], "parameters": {**{k: v for k, v in spec.items() if k != "settings"}, **settings},
                      "train_seconds": train_s, "add_seconds": add_s, "build_seconds": train_s + add_s,
                      "coarse_centroids_sha256": coarse_hash, "index_bytes": storage,
                      "rerank_raw_vectors_bytes": int(vectors.nbytes) if rerank else 0,
                      "total_storage_bytes": storage + (int(vectors.nbytes) if rerank else 0),
                      "batch32_qps_repeats": throughput, "batch32_qps_median": float(np.median(throughput)),
                      "actual_batch_sizes": batch_sizes, "batch_policy": "same-fetch groups, size<=32",
                      "loadavg_before": load_start, "loadavg_after": list(os.getloadavg())}
            for label in ["validation", "test"]:
                mask = split == label
                times = samples[:, split[timing_rows] == label]
                record[label] = {"n_queries": int(mask.sum()), "n_timed_queries": int(times.shape[1]),
                                 "ann_recall_at_10": float(raw10[mask].mean()), "ann_recall_at_100": float(raw100[mask].mean()),
                                 "filtered_ann_recall_at_10": float(filtered10[mask].mean()), "filtered_ann_recall_at_100": float(filtered100[mask].mean()),
                                 "ndcg_at_10": common.mean_or_none(ndcg10[mask]), "relevance_recall_at_10": common.mean_or_none(rel10[mask]),
                                 "relevance_recall_at_100": common.mean_or_none(rel100[mask]), "judged_queries": int(np.isfinite(ndcg10[mask]).sum()),
                                 "returned_count_mean": float((predictions[mask] >= 0).sum(axis=1).mean()),
                                 "latency_mean_ms": float(times.mean()), "latency_p50_ms": float(np.median(times)), "latency_p95_ms": float(np.percentile(times, 95)),
                                 "latency_mean_ms_repeats": times.mean(axis=1).tolist()}
            np.savez_compressed(args.out / (name + ".npz"), query_ids=query_ids, original_query_rows=query_rows,
                                predictions=predictions, raw_predictions=raw_predictions, ann_recall10=raw10, ann_recall100=raw100,
                                filtered_ann_recall10=filtered10, filtered_ann_recall100=filtered100,
                                ndcg10=ndcg10, relevance_recall10=rel10, relevance_recall100=rel100,
                                latency_ms=samples, timing_rows=timing_rows, split=split)
            with records_path.open("a") as f:
                f.write(json.dumps(record, allow_nan=False) + "\n")
            records.append(record)
            common.dump_json(args.out / "selected.json", choose_on_validation(records))
            print(json.dumps({"config": name, "test": record["test"]}), flush=True)
        del index
    metadata["completed_configurations"] = len(records)
    metadata["loadavg_finish"] = list(os.getloadavg())
    common.dump_json(args.out / "metadata.json", metadata)
    print(f"Complete: {len(records)} configurations saved in {args.out}", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Controlled CPU ANN benchmark for fixed, unit-normalized neural embeddings.

Input: embeddings.npy [N,D], queries.npy [Q,D], optional qrels.json mapping
original query row -> {original corpus row: positive graded relevance}.
Outputs are incremental; no fitted parameters are selected using test queries.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import resource
import socket
import sys
import time
from pathlib import Path

import numpy as np


def ann_recall(predicted, exact, k):
    """Set recall; -1 padding is never a retrieved neighbour."""
    values = []
    for pred, truth in zip(predicted, exact):
        target = set(int(x) for x in truth[:k] if x >= 0)
        found = set(int(x) for x in pred[:k] if x >= 0)
        values.append(len(target & found) / len(target) if target else 0.0)
    return np.asarray(values, dtype=np.float64)


def relevance_metrics(predicted, query_ids, qrels, k_ndcg=10, k_recall=100):
    """Linear supplied gains for nDCG; Recall uses exact (gain >=1) products.

    Missing/unjudged queries are NaN; exclude these from aggregate means.
    """
    ndcg, recall = [], []
    for pred, qid in zip(predicted, query_ids):
        rel = {int(doc): float(v) for doc, v in qrels.get(str(int(qid)), {}).items() if float(v) > 0}
        if not rel:
            ndcg.append(float("nan")); recall.append(float("nan")); continue
        gains = np.asarray([rel.get(int(doc), 0.0) if doc >= 0 else 0 for doc in pred[:k_ndcg]])
        dcg = (gains / np.log2(np.arange(len(gains)) + 2)).sum()
        ideal = np.asarray(sorted(rel.values(), reverse=True)[:k_ndcg])
        idcg = (ideal / np.log2(np.arange(len(ideal)) + 2)).sum()
        ndcg.append(dcg / idcg)
        exact_relevant = {doc for doc, gain in rel.items() if gain >= 1}
        recall.append(len(set(int(x) for x in pred[:k_recall] if x >= 0) & exact_relevant) / len(exact_relevant) if exact_relevant else float("nan"))
    return np.asarray(ndcg), np.asarray(recall)


def judged_fraction(predicted, query_ids, qrels, k):
    """Share of top-k slots with any judgment, including explicit irrelevant labels."""
    values = []
    width = min(k, predicted.shape[1])
    for row, qid in zip(predicted, query_ids):
        judged = {int(doc) for doc in qrels.get(str(int(qid)), {})}
        values.append(sum(int(doc) in judged for doc in row[:width] if doc >= 0) / width)
    return np.asarray(values, dtype=np.float64)


def dump_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def mean_or_none(values):
    finite = np.asarray(values)[np.isfinite(values)]
    return float(finite.mean()) if len(finite) else None


def hash_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(8 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def audit_vectors(x, name, require_unit=True):
    if x.ndim != 2 or x.dtype != np.float32 or not len(x):
        raise ValueError(f"{name} must be a nonempty 2D float32 array")
    lo, hi, max_error = float("inf"), 0.0, 0.0
    for start in range(0, len(x), 16384):
        block = x[start:start + 16384]
        if not np.isfinite(block).all():
            raise ValueError(f"{name} contains nonfinite values")
        norms = np.linalg.norm(block, axis=1)
        lo = min(lo, float(norms.min())); hi = max(hi, float(norms.max()))
        max_error = max(max_error, float(np.max(np.abs(norms - 1))))
    if require_unit and max_error > 1e-3:
        raise ValueError(f"{name} must already be L2-normalized (norm range {lo}, {hi}); do not silently change metric")
    return {"shape": list(x.shape), "dtype": str(x.dtype), "norm_min": lo, "norm_max": hi, "norm_max_error": max_error}


def search(index, q, k, vectors, rerank=False):
    distances, ids = index.search(np.ascontiguousarray(q), k)
    if not rerank:
        return distances, ids
    # Exactly rerank the returned candidate set. Raw vectors count toward memory.
    valid = ids >= 0
    safe_ids = np.maximum(ids, 0)
    scores = np.einsum("qkd,qd->qk", vectors[safe_ids], q, optimize=False)
    scores[~valid] = -np.inf
    order = np.argsort(-scores, axis=1, kind="stable")
    return np.take_along_axis(scores, order, axis=1), np.take_along_axis(ids, order, axis=1)


def evaluate_search(index, q, k, vectors, rerank):
    out = []
    for start in range(0, len(q), 128):
        out.append(search(index, q[start:start + 128], k, vectors, rerank)[1])
    return np.vstack(out)


def time_search(index, queries, k, vectors, rerank, timing_rows, seed, repeats):
    rng = np.random.default_rng(seed)
    warm = timing_rows[:min(20, len(timing_rows))]
    for row in warm:
        search(index, queries[row:row + 1], k, vectors, rerank)
    samples = np.zeros((repeats, len(timing_rows)), dtype=np.float64)
    for repeat in range(repeats):
        for pos in rng.permutation(len(timing_rows)):
            row = timing_rows[pos]
            start = time.perf_counter_ns()
            search(index, queries[row:row + 1], k, vectors, rerank)
            samples[repeat, pos] = (time.perf_counter_ns() - start) / 1e6
    batch_qps = []
    for repeat in range(repeats):
        order = rng.permutation(timing_rows)
        batches = [np.ascontiguousarray(queries[order[start:start + 32]]) for start in range(0, len(order), 32)]
        t0 = time.perf_counter()
        for batch in batches:
            search(index, batch, k, vectors, rerank)
        elapsed = time.perf_counter() - t0
        batch_qps.append(len(order) / elapsed)
    return samples, batch_qps


def make_specs(d, families, nlist):
    specs = [{"family": "flat", "name": "flat", "settings": [{}]}]
    if "hnsw" in families:
        for m in [16, 32]:
            specs.append({"family": "hnsw", "name": f"hnsw_m{m}", "m": m,
                          "settings": [{"efSearch": ef} for ef in [32, 64, 128, 256, 512]]})
    probes = sorted(set(min(x, nlist) for x in [1, 4, 16, 64, 128, 256, nlist]))
    if "ivfflat" in families:
        specs.append({"family": "ivfflat", "name": "ivfflat", "settings": [{"nprobe": n} for n in probes]})
    if "ivfpq" in families:
        choices = sorted(set(max(1, d // divisor) for divisor in [16, 8]))
        choices = [m for m in choices if d % m == 0]
        if not choices:
            choices = [1]
        for m in choices:
            settings = [{"nprobe": n, "rerank": r} for n in probes for r in [False, True]]
            specs.append({"family": "ivfpq", "name": f"ivfpq_m{m}", "m": m, "settings": settings})
    return specs


def create_index(faiss, spec, d, nlist, seed):
    family = spec["family"]
    if family == "flat":
        return faiss.IndexFlatIP(d)
    if family == "hnsw":
        index = faiss.IndexHNSWFlat(d, spec["m"], faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = 200
        index.hnsw.rng = faiss.RandomGenerator(seed)
        return index
    quantizer = faiss.IndexFlatIP(d)
    if family == "ivfflat":
        index = faiss.IndexIVFFlat(quantizer, d, nlist, faiss.METRIC_INNER_PRODUCT)
    else:
        index = faiss.IndexIVFPQ(quantizer, d, nlist, spec["m"], 8, faiss.METRIC_INNER_PRODUCT)
        index.pq.cp.seed = seed
        index.pq.cp.niter = 20
    index.cp.seed = seed
    index.cp.niter = 20
    return index


def selection_results(records):
    selected = []
    for target in [.9, .95, .99]:
        # Flat remains a candidate: ANN is not presumed to win.
        eligible = [r for r in records if r["validation"]["ann_recall_at_10"] >= target]
        if not eligible:
            selected.append({"target_validation_recall_at_10": target, "selected": None})
            continue
        winner = min(eligible, key=lambda r: (r["validation"]["latency_mean_ms"], r["config"]))
        selected.append({"target_validation_recall_at_10": target, "selected": winner["config"],
                         "validation": winner["validation"], "test": winner["test"],
                         "total_storage_bytes": winner["total_storage_bytes"],
                         "selection_rule": "min validation mean singleton latency among configurations meeting validation ANN Recall@10"})
    return selected


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--metric", choices=["cosine", "inner_product"], default="cosine", help="inner_product preserves original vector norms; never normalizes inputs")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-queries", type=int, default=1000)
    p.add_argument("--timing-queries", type=int, default=200, help="balanced validation/test subset; quality uses all selected queries")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--nlist", type=int, default=256)
    p.add_argument("--train-size", type=int, default=100000)
    p.add_argument("--families", nargs="+", default=["hnsw", "ivfflat", "ivfpq"], choices=["flat", "hnsw", "ivfflat", "ivfpq"])
    p.add_argument("--max-items", type=int, default=0, help="deterministic corpus subset; qrels outside subset are removed")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args(argv)
    if min(args.threads, args.max_queries, args.timing_queries, args.repeats, args.nlist, args.train_size) < 1:
        p.error("integer controls must be positive")
    if args.max_queries < 4 or args.timing_queries < 2:
        p.error("need --max-queries >=4 and --timing-queries >=2 for validation/test")
    import faiss
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(args.threads)
    except ImportError:
        pass
    faiss.omp_set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=True)
    records_path = args.out / "results.jsonl"
    if records_path.exists() and not args.overwrite:
        p.error("output already contains results; choose a fresh --out or explicitly --overwrite")
    records_path.write_text("")
    vectors = np.load(args.data / "embeddings.npy", mmap_mode="r")
    all_queries = np.load(args.data / "queries.npy", mmap_mode="r")
    audit = {"embeddings": audit_vectors(vectors, "embeddings", args.metric == "cosine"), "queries": audit_vectors(all_queries, "queries", args.metric == "cosine")}
    if vectors.shape[1] != all_queries.shape[1] or len(all_queries) < 4:
        p.error("dimension mismatch or fewer than four queries")
    qrels_path = args.data / "qrels.json"
    qrels = json.loads(qrels_path.read_text()) if qrels_path.exists() else {}
    rng = np.random.default_rng(args.seed)
    corpus_ids = np.arange(len(vectors))
    if args.max_items and args.max_items < len(vectors):
        corpus_ids = np.sort(rng.choice(len(vectors), args.max_items, replace=False))
        vectors = np.ascontiguousarray(vectors[corpus_ids])
        reverse = {int(old): i for i, old in enumerate(corpus_ids)}
        qrels = {qid: {str(reverse[int(doc)]): v for doc, v in rel.items() if int(doc) in reverse} for qid, rel in qrels.items()}
    # Only judged queries when relevance labels exist; otherwise ANN-only query sample.
    pool = np.asarray([i for i in range(len(all_queries)) if not qrels or any(float(v) > 0 for v in qrels.get(str(i), {}).values())])
    if len(pool) < 4:
        p.error("fewer than four evaluable queries after corpus/qrels filtering")
    query_ids = rng.permutation(pool)[:args.max_queries]
    queries = np.ascontiguousarray(all_queries[query_ids])
    n_validation = len(queries) // 2
    split = np.asarray(["validation"] * n_validation + ["test"] * (len(queries) - n_validation))
    timing_n = min(args.timing_queries, len(queries))
    val_n = min(n_validation, max(1, timing_n // 2))
    test_n = min(len(queries) - n_validation, max(1, timing_n - val_n))
    timing_rows = np.concatenate([rng.choice(n_validation, val_n, replace=False), rng.choice(np.arange(n_validation, len(queries)), test_n, replace=False)])
    np.savez_compressed(args.out / "splits.npz", query_ids=query_ids, split=split, timing_rows=timing_rows, corpus_ids=corpus_ids)
    n, d = vectors.shape
    nlist = min(args.nlist, max(1, n // 39))
    train_rows = rng.choice(n, min(n, args.train_size), replace=False)
    training = np.ascontiguousarray(vectors[train_rows])
    np.save(args.out / "training_rows.npy", train_rows)
    k = min(100, n)
    meta = {"arguments": {key: str(v) if isinstance(v, Path) else v for key, v in vars(args).items()},
            "host": socket.gethostname(), "platform": platform.platform(), "python": sys.version,
            "numpy": np.__version__, "faiss": faiss.__version__, "faiss_compile_options": faiss.get_compile_options(),
            "cpu_count": os.cpu_count(), "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
            "loadavg_start": list(os.getloadavg()), "audit": audit, "n": n, "d": d,
            "actual_nlist": nlist, "quality_query_count": len(queries), "timing_query_count": len(timing_rows),
            "sha256": {name: hash_file(args.data / name) for name in ["embeddings.npy", "queries.npy"]},
            "metric": args.metric,
            "notes": ["Cosine via unit vectors." if args.metric == "cosine" else "Raw inner product; original norms preserved. No normalization.",
                      "Singleton timing requests top100 for every method, including rerank; recall also evaluated at10.",
                      "Serialized index storage is not peak RAM; rerank adds full float32 raw vector storage.",
                      "Whole-process RSS includes dataset, exact index, training vectors and temporary allocations; not isolated per-index memory.",
                      "nDCG uses linear supplied qrels gains; relevance Recall@100 uses only gain>=1 (ESCI Exact products).",
                      "Multi-thread HNSW construction can differ despite fixed seed; record this limitation.",
                      "Shared server timing is observational; inspect load and repeat variability."]}
    if qrels_path.exists():
        meta["sha256"]["qrels.json"] = hash_file(qrels_path)
    dump_json(args.out / "metadata.json", meta)
    flat = faiss.IndexFlatIP(d)
    flat.add(vectors)
    t0 = time.perf_counter()
    exact = evaluate_search(flat, queries, k, vectors, False)
    meta["ground_truth_seconds"] = time.perf_counter() - t0
    np.save(args.out / "exact_neighbors.npy", exact)
    del flat
    specs = make_specs(d, args.families, nlist)
    # Shuffle build groups and search settings to avoid always timing one family first.
    random.Random(args.seed).shuffle(specs)
    records = []
    for spec in specs:
        print(f"Building {spec['name']}", flush=True)
        index = create_index(faiss, spec, d, nlist, args.seed)
        t0 = time.perf_counter()
        if not index.is_trained:
            index.train(training)
        train_s = time.perf_counter() - t0
        coarse_centroids_sha256 = None
        if spec["family"] in ["ivfflat", "ivfpq"]:
            centroids = index.quantizer.reconstruct_n(0, nlist)
            coarse_centroids_sha256 = hashlib.sha256(centroids.tobytes()).hexdigest()
        t0 = time.perf_counter(); index.add(vectors); add_s = time.perf_counter() - t0
        storage = int(faiss.serialize_index(index).nbytes)
        settings_list = list(spec["settings"])
        random.Random(args.seed + 1).shuffle(settings_list)
        for settings in settings_list:
            if "efSearch" in settings:
                index.hnsw.efSearch = settings["efSearch"]
            if "nprobe" in settings:
                index.nprobe = settings["nprobe"]
            rerank = settings.get("rerank", False)
            suffix = "_".join(f"{key}{value}" for key, value in settings.items())
            name = spec["name"] + ("_" + suffix if suffix else "")
            load_start = list(os.getloadavg())
            predictions = evaluate_search(index, queries, k, vectors, rerank)
            recall10, recall100 = ann_recall(predictions, exact, 10), ann_recall(predictions, exact, 100)
            ndcg10, relrecall100 = relevance_metrics(predictions, query_ids, qrels)
            judged10 = judged_fraction(predictions, query_ids, qrels, 10)
            judged100 = judged_fraction(predictions, query_ids, qrels, 100)
            samples, batch_qps = time_search(index, queries, k, vectors, rerank, timing_rows, args.seed + 123, args.repeats)
            record = {"config": name, "family": spec["family"], "parameters": {**{key: v for key, v in spec.items() if key != "settings"}, **settings},
                      "train_seconds": train_s, "add_seconds": add_s, "build_seconds": train_s + add_s,
                      "coarse_centroids_sha256": coarse_centroids_sha256,
                      "index_bytes": storage, "rerank_raw_vectors_bytes": int(vectors.nbytes) if rerank else 0,
                      "total_storage_bytes": storage + (int(vectors.nbytes) if rerank else 0),
                      "batch32_qps_repeats": batch_qps, "batch32_qps_median": float(np.median(batch_qps)),
                      "loadavg_before": load_start, "loadavg_after": list(os.getloadavg()),
                      "process_peak_rss_platform_units": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
            for label in ["validation", "test"]:
                mask = split == label
                times = samples[:, split[timing_rows] == label]
                record[label] = {"n_queries": int(mask.sum()), "n_timed_queries": int(times.shape[1]),
                                 "ann_recall_at_10": float(recall10[mask].mean()), "ann_recall_at_100": float(recall100[mask].mean()),
                                 "ndcg_at_10": mean_or_none(ndcg10[mask]), "relevance_recall_at_100": mean_or_none(relrecall100[mask]),
                                 "judged_queries": int(np.isfinite(ndcg10[mask]).sum()),
                                 "n_exact_relevance_queries": int(np.isfinite(relrecall100[mask]).sum()),
                                 "judged_fraction_at_10": float(judged10[mask].mean()),
                                 "judged_fraction_at_100": float(judged100[mask].mean()),
                                 "returned_count_mean": float((predictions[mask] >= 0).sum(axis=1).mean()),
                                 "latency_mean_ms": float(times.mean()), "latency_p50_ms": float(np.median(times)),
                                 "latency_p95_ms": float(np.percentile(times, 95)),
                                 "latency_mean_ms_repeats": times.mean(axis=1).tolist()}
            np.savez_compressed(args.out / (name + ".npz"), query_ids=query_ids, predictions=predictions,
                                ann_recall10=recall10, ann_recall100=recall100, ndcg10=ndcg10, relevance_recall100=relrecall100,
                                judged_fraction10=judged10, judged_fraction100=judged100,
                                latency_ms=samples, timing_rows=timing_rows, split=split)
            with records_path.open("a") as f:
                f.write(json.dumps(record, allow_nan=False) + "\n")
            records.append(record)
            dump_json(args.out / "selected.json", selection_results(records))
            print(json.dumps({"config": name, "test": record["test"], "index_MiB": storage / 2**20}), flush=True)
        del index
    meta["loadavg_finish"] = list(os.getloadavg())
    meta["completed_configurations"] = len(records)
    dump_json(args.out / "metadata.json", meta)
    dump_json(args.out / "selected.json", selection_results(records))
    print(f"Complete: {len(records)} configurations saved in {args.out}", flush=True)


if __name__ == "__main__":
    main()

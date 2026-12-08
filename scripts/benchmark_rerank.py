#!/usr/bin/env python3
"""Exploratory candidate-depth extension using the main benchmark's fixed split.

Rebuild PQ using exactly the original training rows and seeds. Search L candidates,
rescore with original float32 vectors, then return top100. L is NOT a new output k.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import socket
import time
from pathlib import Path

import numpy as np
import benchmark as b
from analyze import paired_bootstrap, csv_write


class ExpandedRerank:
    def __init__(self, index, vectors, candidates):
        self.index, self.vectors, self.candidates = index, vectors, candidates

    def search(self, queries, k):
        scores, ids = b.search(self.index, queries, self.candidates, self.vectors, True)
        return scores[:, :k], ids[:, :k]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--cpu-results", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--repeats", type=int, default=3)
    args = p.parse_args(argv)
    import faiss
    from threadpoolctl import threadpool_limits
    threadpool_limits(args.threads); faiss.omp_set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "results.jsonl"
    if path.exists():
        p.error("choose a fresh --out; existing results will not be overwritten")
    original = json.loads((args.cpu_results / "metadata.json").read_text())
    seed = original["arguments"]["seed"]
    vectors = np.load(args.data / "embeddings.npy", mmap_mode="r")
    all_queries = np.load(args.data / "queries.npy", mmap_mode="r")
    with np.load(args.cpu_results / "splits.npz") as s:
        query_ids, split, timing_rows, corpus_ids = (s[k] for k in ["query_ids", "split", "timing_rows", "corpus_ids"])
    if not np.array_equal(corpus_ids, np.arange(len(vectors))):
        p.error("this extension requires the complete main corpus, not --max-items")
    for name in ["embeddings.npy", "queries.npy", "qrels.json"]:
        if name in original["sha256"] and b.hash_file(args.data / name) != original["sha256"][name]:
            p.error(f"data hash mismatch: {name}")
    queries = np.ascontiguousarray(all_queries[query_ids])
    exact = np.load(args.cpu_results / "exact_neighbors.npy")
    training = np.ascontiguousarray(vectors[np.load(args.cpu_results / "training_rows.npy")])
    qrels = json.loads((args.data / "qrels.json").read_text())
    n, d = vectors.shape
    nlist = original["actual_nlist"]
    original_records = [json.loads(line) for line in (args.cpu_results / "results.jsonl").read_text().splitlines() if line.strip()]
    original_hashes = {r["parameters"]["name"]: r.get("coarse_centroids_sha256") for r in original_records if r["family"] == "ivfpq"}
    meta = {"experiment": "exploratory_rerank_candidate_depth", "parent_run": str(args.cpu_results), "host": socket.gethostname(),
            "n": n, "d": d, "faiss": faiss.__version__, "threads": args.threads, "seed": seed, "actual_nlist": nlist,
            "loadavg_start": list(os.getloadavg()), "sha256": original["sha256"],
            "notes": ["Follow-up hypothesis prompted by main test curves; exploratory, not a fresh confirmatory test.",
                      "Same original training rows, query IDs, validation/test split and timing query subset.",
                      "Retrieve L approximate candidates, exactly rerank them, truncate returned list to100.",
                      "All latency includes candidate search, raw-vector fetch, exact scores, sort and truncation.",
                      "Rebuilt PQ; coarse-centroid hash checked against original. Retained raw vectors included in memory."]}
    b.dump_json(args.out / "metadata.json", meta)
    shutil.copyfile(args.cpu_results / "splits.npz", args.out / "splits.npz")
    choices = [(m, probe, candidates) for m in sorted(set([d // 16, d // 8])) if d % m == 0
               for probe in sorted(set([min(16, nlist), min(64, nlist), nlist])) for candidates in [100, 1000]]
    groups = sorted(set(m for m, _, _ in choices)); random.Random(seed).shuffle(groups)
    records, arrays = [], {}
    for m in groups:
        spec = {"family": "ivfpq", "name": f"ivfpq_m{m}", "m": m}
        print(f"Building rerank extension PQ m={m}", flush=True)
        index = b.create_index(faiss, spec, d, nlist, seed)
        t0 = time.perf_counter(); index.train(training); train_s = time.perf_counter() - t0
        centroid_hash = hashlib.sha256(index.quantizer.reconstruct_n(0, nlist).tobytes()).hexdigest()
        if original_hashes.get(spec["name"]) and centroid_hash != original_hashes[spec["name"]]:
            raise ValueError(f"coarse centroids differ from original for {spec['name']}")
        t0 = time.perf_counter(); index.add(vectors); add_s = time.perf_counter() - t0
        storage = int(faiss.serialize_index(index).nbytes)
        configurations = [(probe, candidates) for mm, probe, candidates in choices if mm == m]
        random.Random(seed + 1).shuffle(configurations)
        for probe, candidates in configurations:
            index.nprobe = probe
            wrapped = ExpandedRerank(index, vectors, min(candidates, n))
            name = f"ivfpq_m{m}_nprobe{probe}_rerankL{candidates}"
            before = list(os.getloadavg())
            predictions = b.evaluate_search(wrapped, queries, min(100, n), vectors, False)
            r10, r100 = b.ann_recall(predictions, exact, 10), b.ann_recall(predictions, exact, 100)
            ndcg, relevance = b.relevance_metrics(predictions, query_ids, qrels)
            j10, j100 = b.judged_fraction(predictions, query_ids, qrels, 10), b.judged_fraction(predictions, query_ids, qrels, 100)
            samples, throughput = b.time_search(wrapped, queries, min(100, n), vectors, False, timing_rows, seed + 123, args.repeats)
            record = {"config": name, "family": "ivfpq", "parameters": {**spec, "nprobe": probe, "rerank": True, "candidate_L": candidates},
                      "train_seconds": train_s, "add_seconds": add_s, "build_seconds": train_s + add_s,
                      "index_bytes": storage, "rerank_raw_vectors_bytes": int(vectors.nbytes), "total_storage_bytes": storage + int(vectors.nbytes),
                      "coarse_centroids_sha256": centroid_hash, "batch32_qps_repeats": throughput, "batch32_qps_median": float(np.median(throughput)),
                      "loadavg_before": before, "loadavg_after": list(os.getloadavg())}
            for label in ["validation", "test"]:
                mask = split == label
                times = samples[:, split[timing_rows] == label]
                record[label] = {"n_queries": int(mask.sum()), "n_timed_queries": int(times.shape[1]),
                                 "ann_recall_at_10": float(r10[mask].mean()), "ann_recall_at_100": float(r100[mask].mean()),
                                 "ndcg_at_10": b.mean_or_none(ndcg[mask]), "relevance_recall_at_100": b.mean_or_none(relevance[mask]),
                                 "judged_queries": int(np.isfinite(ndcg[mask]).sum()), "n_exact_relevance_queries": int(np.isfinite(relevance[mask]).sum()),
                                 "judged_fraction_at_10": float(j10[mask].mean()), "judged_fraction_at_100": float(j100[mask].mean()),
                                 "returned_count_mean": float((predictions[mask] >= 0).sum(axis=1).mean()),
                                 "latency_mean_ms": float(times.mean()), "latency_p50_ms": float(np.median(times)), "latency_p95_ms": float(np.percentile(times, 95)),
                                 "latency_mean_ms_repeats": times.mean(axis=1).tolist()}
            values = dict(query_ids=query_ids, predictions=predictions, split=split, timing_rows=timing_rows,
                          ann_recall10=r10, ann_recall100=r100, ndcg10=ndcg, relevance_recall100=relevance,
                          judged_fraction10=j10, judged_fraction100=j100, latency_ms=samples)
            np.savez_compressed(args.out / (name + ".npz"), **values)
            arrays[name] = values; records.append(record)
            with path.open("a") as f:
                f.write(json.dumps(record, allow_nan=False) + "\n")
            print(json.dumps({"config": name, "test": record["test"]}), flush=True)
        del index
    table, comparisons = [], []
    test = split == "test"
    for record in records:
        table.append({"config": record["config"], "m": record["parameters"]["m"], "nprobe": record["parameters"]["nprobe"],
                      "candidate_L": record["parameters"]["candidate_L"], "total_storage_MiB": record["total_storage_bytes"] / 2**20,
                      **{k: v for k, v in record["test"].items() if not isinstance(v, list)}})
        name = record["config"]
        if record["parameters"]["candidate_L"] == 1000:
            reference = name.replace("rerankL1000", "rerankL100")
            for metric in ["ann_recall10", "ann_recall100", "ndcg10", "relevance_recall100"]:
                comparisons.append({"config": name, "reference": reference, "metric": metric,
                                    **paired_bootstrap(arrays[name][metric][test], arrays[reference][metric][test], 2000, seed)})
    csv_write(args.out / "summary.csv", table)
    csv_write(args.out / "paired_L1000_vs_L100.csv", comparisons)
    flat_comparisons = []
    flat_path = args.cpu_results / "flat.npz"
    if flat_path.exists():
        with np.load(flat_path) as flat:
            if not np.array_equal(flat["query_ids"], query_ids) or not np.array_equal(flat["split"], split):
                raise ValueError("flat query IDs/splits differ")
            for record in records:
                for metric in ["ann_recall10", "ann_recall100", "ndcg10", "relevance_recall100"]:
                    flat_comparisons.append({"config": record["config"], "reference": "flat", "metric": metric,
                        **paired_bootstrap(arrays[record["config"]][metric][test], flat[metric][test], 2000, seed)})
        csv_write(args.out / "paired_quality_vs_flat.csv", flat_comparisons)
    b.dump_json(args.out / "summary.json", {"test_results": table, "paired_L1000_vs_L100": comparisons,
                "paired_quality_vs_flat": flat_comparisons,
                "status": "exploratory follow-up, no independent new test split", "bootstrap_resamples": 2000, "seed": seed})
    meta["completed_configurations"] = len(records); meta["loadavg_finish"] = list(os.getloadavg())
    b.dump_json(args.out / "metadata.json", meta)
    print(f"Complete: {len(records)} rerank depth configurations", flush=True)


if __name__ == "__main__":
    main()

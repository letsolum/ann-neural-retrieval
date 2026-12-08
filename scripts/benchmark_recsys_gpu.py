#!/usr/bin/env python3
"""Separate exact GPU baseline for raw-IP, seen-filtered recommendation.

Run only after CPU benchmarks and model selection finish, with no competing job
on the selected GPU. Batch throughput is not singleton request latency.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import torch
from benchmark_gpu_exact import sha256, save_json, gpu_status, memory, summarize
from benchmark_recsys import recommendation_metrics
from benchmark import ann_recall


@torch.inference_mode()
def filtered_gpu_search(queries, corpus, mask_rows, mask_items, k=100):
    scores = queries @ corpus.T
    scores[mask_rows, mask_items] = -torch.inf
    values, ids = torch.topk(scores, min(k, len(corpus)), dim=1, sorted=True)
    ids = ids.masked_fill(~torch.isfinite(values), -1)
    if ids.shape[1] < k:
        extra = k - ids.shape[1]
        ids = torch.nn.functional.pad(ids, (0, extra), value=-1)
        values = torch.nn.functional.pad(values, (0, extra), value=-torch.inf)
    return values, ids


def competing_processes(device):
    """Never silently accept a failed isolation check."""
    raw_uuid = getattr(torch.cuda.get_device_properties(device), "uuid", "")
    uuid = raw_uuid.hex() if isinstance(raw_uuid, bytes) and len(raw_uuid) == 16 else str(raw_uuid)
    uuid = uuid.lower().replace("gpu-", "").replace("-", "")
    if len(uuid) != 32 or any(ch not in "0123456789abcdef" for ch in uuid):
        uuid = ""  # Unknown mapping: conservatively inspect all visible compute jobs.
    output = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name",
                                      "--format=csv,noheader,nounits"], text=True, timeout=10)
    others = []
    for line in output.splitlines():
        parts = [x.strip() for x in line.split(",", 2)]
        if len(parts) != 3:
            continue
        gpu, pid, name = parts
        if uuid and gpu.lower().replace("gpu-", "").replace("-", "") != uuid:
            continue
        if int(pid) != os.getpid():
            others.append({"gpu_uuid": gpu, "pid": int(pid), "process": name})
    return others


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--cpu-results", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 32, 128])
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tie-atol", type=float, default=1e-5)
    args = p.parse_args(argv)
    if min(args.repeats, args.warmup, *args.batch_sizes) < 1:
        p.error("counts must be positive")
    if not torch.cuda.is_available():
        p.error("CUDA required")
    device = torch.device(args.device)
    if device.type != "cuda":
        p.error("CUDA device required")
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / "results.json").exists():
        p.error("choose a fresh --out")
    torch.cuda.set_device(device); torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    others = competing_processes(device)
    if others:
        raise RuntimeError(f"selected GPU has competing compute jobs; defer timing: {others}")
    metadata = json.loads((args.cpu_results / "metadata.json").read_text())
    with np.load(args.cpu_results / "splits.npz", allow_pickle=False) as archive:
        query_rows, query_ids, split, timing_rows, corpus_ids = [archive[key] for key in
            ["original_query_rows", "query_ids", "split", "timing_rows", "corpus_ids"]]
    corpus = np.load(args.data / "embeddings.npy", allow_pickle=False)
    all_queries = np.load(args.data / "queries.npy", allow_pickle=False)
    if corpus.dtype != np.float32 or all_queries.dtype != np.float32:
        raise ValueError("original raw float32 vectors required; no implicit normalization/casting")
    if not np.array_equal(corpus_ids, np.arange(len(corpus))):
        raise ValueError("GPU baseline requires the same complete corpus as the CPU run")
    queries = np.ascontiguousarray(all_queries[query_rows])
    exact = np.load(args.cpu_results / "exact_filtered_neighbors.npy", allow_pickle=False)
    if exact.shape != (len(queries), 100):
        raise ValueError("filtered CPU oracle shape mismatch")
    seen_json = json.loads((args.data / "seen.json").read_text())
    qrels = json.loads((args.data / "qrels.json").read_text())
    seen = [np.asarray(sorted(set(seen_json[str(int(row))])), dtype=np.int64) for row in query_rows]
    relevance = [{int(k): float(v) for k, v in qrels[str(int(row))].items()} for row in query_rows]
    input_hashes = {name: sha256(args.data / name) for name in ["embeddings.npy", "queries.npy", "seen.json", "qrels.json"]}
    for name, digest in input_hashes.items():
        if digest != metadata["sha256"][name]:
            raise ValueError(f"CPU/GPU input hash differs: {name}")
    if not np.isfinite(corpus).all() or not np.isfinite(queries).all():
        raise ValueError("nonfinite input")
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    xb = torch.from_numpy(corpus).to(device)
    qg = torch.from_numpy(queries).to(device)
    torch.cuda.synchronize(device)
    vector_upload_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    seen_gpu = [torch.from_numpy(items).to(device) for items in seen]
    torch.cuda.synchronize(device)
    filter_upload_s = time.perf_counter() - t0
    result = {"experiment": "exact_gpu_raw_ip_seen_filtered", "cpu_results": str(args.cpu_results),
              "device": str(device), "gpu": torch.cuda.get_device_name(device), "torch": torch.__version__, "cuda": torch.version.cuda,
              "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "tf32_allowed": False,
              "corpus_shape": list(corpus.shape), "all_quality_query_count": len(queries), "timing_query_count": len(timing_rows),
              "timing_cpu_rows": timing_rows.tolist(), "timing_original_query_rows": query_rows[timing_rows].tolist(),
              "timing_query_ids": query_ids[timing_rows].tolist(), "sha256": input_hashes,
              "initial_vector_upload_seconds": vector_upload_s, "initial_ragged_filter_upload_seconds": filter_upload_s,
              "corpus_bytes": int(corpus.nbytes), "resident_query_bytes": int(queries.nbytes),
              "ragged_filter_gpu_bytes": int(sum(items.nbytes for items in seen)),
              "resident_memory": memory(device), "nvidia_smi_start": gpu_status(), "cases": [],
              "notes": ["Exact raw inner product; no normalization. Every rated/seen item is masked before top100.",
                        "Primary quality uses all CPU-run queries. Timing uses exactly the CPU timing_rows subset; string query IDs are never array indices.",
                        "Both regimes retain corpus and ragged history filters on GPU. Resident mode retains queries/results on GPU.",
                        "Transfer-inclusive includes pageable host-query upload and scores+IDs download; initial corpus/history uploads are separate.",
                        "Per-request query gathering and batch filter-coordinate construction are included in request latency; initial ragged history upload is separate.",
                        "Timed request includes dense dot products, scatter-masking seen items and top100, plus transfers in the inclusive regime.",
                        "Model encoding, network and queueing are excluded. Batched amortized time is not singleton latency.",
                        "TF32 disabled. FP32 CPU/GPU near-ties can change IDs; score-tolerant membership uses FP64 dot products against CPU cutoff.",
                        "Isolation checks reject competing compute processes on the selected GPU before/after each timing case.",
                        "Process allocated/reserved/peak GPU memory includes transient score matrices; corpus bytes alone are not complete memory." ]}

    def batch_filter(rows):
        cols = torch.cat([seen_gpu[int(row)] for row in rows])
        coords = torch.cat([torch.full((len(seen[int(row)]),), i, dtype=torch.int64, device=device) for i, row in enumerate(rows)])
        return coords, cols

    def compare(predictions, rows):
        oracle = exact[rows]
        leaks = sum(int(np.isin(pred[pred >= 0], seen[int(row)]).sum()) for pred, row in zip(predictions, rows))
        if leaks:
            raise ValueError(f"GPU returned {leaks} seen items")
        report = {"seen_leaks": leaks, "score_tolerance_absolute": args.tie_atol}
        for k in [10, 100]:
            report[f"raw_id_overlap_at_{k}"] = float(ann_recall(predictions, oracle, k).mean())
            tolerant = []
            for pred, truth, row in zip(predictions[:, :k], oracle[:, :k], rows):
                truth = truth[truth >= 0]; pred = pred[pred >= 0]
                if not len(truth):
                    tolerant.append(float(not len(pred))); continue
                query = queries[int(row)].astype(np.float64)
                threshold = float((corpus[truth].astype(np.float64) @ query).min())
                good = ((corpus[pred].astype(np.float64) @ query) >= threshold - args.tie_atol).sum()
                tolerant.append(float(good / len(truth)))
            report[f"score_tolerant_membership_at_{k}"] = float(np.mean(tolerant))
        ndcg, hr10, hr100 = recommendation_metrics(predictions, [relevance[int(row)] for row in rows])
        ref_ndcg, ref10, ref100 = recommendation_metrics(oracle, [relevance[int(row)] for row in rows])
        for label in ["validation", "test"]:
            mask = split[rows] == label
            if mask.any():
                report[label] = {"n_queries": int(mask.sum()), "ndcg_at_10": float(np.mean(ndcg[mask])),
                                 "relevance_recall_at_10": float(np.mean(hr10[mask])), "relevance_recall_at_100": float(np.mean(hr100[mask])),
                                 "ndcg10_delta_vs_cpu_exact": float(np.mean(ndcg[mask] - ref_ndcg[mask])),
                                 "recall10_delta_vs_cpu_exact": float(np.mean(hr10[mask] - ref10[mask])),
                                 "recall100_delta_vs_cpu_exact": float(np.mean(hr100[mask] - ref100[mask]))}
        return report

    # Full-cohort quality is an untimed pass after the model/cohort were frozen.
    full_predictions = np.empty_like(exact)
    for start in range(0, len(queries), 128):
        rows = np.arange(start, min(start + 128, len(queries)))
        mr, mi = batch_filter(rows)
        _, ids = filtered_gpu_search(qg[start:start + len(rows)], xb, mr, mi)
        full_predictions[rows] = ids.cpu().numpy()
    result["full_cohort_quality"] = compare(full_predictions, np.arange(len(queries)))
    np.save(args.out / "full_cohort_predictions.npy", full_predictions)
    np.savez_compressed(args.out / "query_alignment.npz", original_query_rows=query_rows, query_ids=query_ids, split=split, timing_rows=timing_rows)
    for batch_size in args.batch_sizes:
        for mode in ["device_resident", "transfer_inclusive"]:
            others = competing_processes(device)
            if others:
                raise RuntimeError(f"competing GPU jobs before timing: {others}")
            warm_rows = timing_rows[:min(batch_size, len(timing_rows))]
            mr, mi = batch_filter(warm_rows)
            warm_host = torch.from_numpy(queries[warm_rows].copy())
            warm_device = qg[torch.as_tensor(warm_rows, device=device)]
            for _ in range(args.warmup):
                values, ids = filtered_gpu_search(warm_device if mode == "device_resident" else warm_host.to(device), xb, mr, mi)
                if mode == "transfer_inclusive":
                    values, ids = values.cpu(), ids.cpu()
            torch.cuda.synchronize(device); del values, ids, mr, mi
            torch.cuda.reset_peak_memory_stats(device)
            measurements, repeats, prep_seconds = [], [], 0.
            filter_batch_bytes_max = 0
            predictions = np.empty((len(timing_rows), 100), dtype=np.int64)
            for repeat in range(args.repeats):
                order = np.random.default_rng(args.seed + repeat).permutation(len(timing_rows))
                total_ms = 0.
                for start in range(0, len(order), batch_size):
                    positions = order[start:start + batch_size]; rows = timing_rows[positions]
                    torch.cuda.synchronize(device)
                    request_start = time.perf_counter_ns()
                    preparation_start = time.perf_counter()
                    mr, mi = batch_filter(rows)
                    qb = qg[torch.as_tensor(rows, device=device)] if mode == "device_resident" else torch.from_numpy(queries[rows].copy())
                    prep_seconds += time.perf_counter() - preparation_start
                    filter_batch_bytes_max = max(filter_batch_bytes_max, (mr.numel() + mi.numel()) * 8)
                    values, ids = filtered_gpu_search(qb if mode == "device_resident" else qb.to(device), xb, mr, mi)
                    if mode == "transfer_inclusive":
                        values, ids = values.cpu(), ids.cpu()
                    torch.cuda.synchronize(device)
                    elapsed = (time.perf_counter_ns() - request_start) / 1e6
                    total_ms += elapsed
                    measurements.append({"repeat": repeat, "query_count": len(rows), "wall_ms": elapsed,
                                         "timing_subset_positions": positions.tolist()})
                    if repeat == 0:
                        predictions[positions] = ids.cpu().numpy()
                    del values, ids, qb, mr, mi
                repeats.append({"repeat": repeat, "request_sum_ms": total_ms,
                                "qps": len(timing_rows) * 1000 / total_ms, "amortized_ms_per_query": total_ms / len(timing_rows)})
            others = competing_processes(device)
            case = {"batch_size_requested": batch_size, "mode": mode, "actual_batch_sizes": [m["query_count"] for m in measurements],
                    "batch_wall_ms": summarize([m["wall_ms"] for m in measurements]), "repeat_stats": repeats,
                    "qps_median": float(np.median([r["qps"] for r in repeats])), "measurements": measurements,
                    "included_preparation_host_seconds": prep_seconds, "filter_preparation_included_in_latency": True,
                    "temporary_batch_filter_coordinate_bytes_max": filter_batch_bytes_max,
                    "memory": memory(device), "quality_on_timing_subset": compare(predictions, timing_rows),
                    "competing_processes_after": others, "isolation_check_passed": not others}
            if batch_size == 1:
                case["singleton_latency_ms"] = case["batch_wall_ms"]
            result["cases"].append(case)
            np.save(args.out / f"predictions_b{batch_size}_{mode}.npy", predictions)
            save_json(args.out / "results.json", result)
            if others:
                raise RuntimeError(f"timing invalidated by competing GPU jobs: {others}")
            print(json.dumps({"batch": batch_size, "mode": mode, "qps": case["qps_median"]}), flush=True)
    result["completed"] = True; result["nvidia_smi_finish"] = gpu_status()
    save_json(args.out / "results.json", result)
    print(f"Complete: {args.out}", flush=True)


if __name__ == "__main__":
    main()

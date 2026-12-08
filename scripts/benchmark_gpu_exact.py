#!/usr/bin/env python3
"""GPU exact inner-product search extension; run after CPU benchmarks finish.

Measures device-resident search and H2D-search-D2H requests separately. The
corpus stays on GPU in both modes. Model encoding and initial corpus upload are
excluded. Batch throughput is not directly comparable to singleton latency.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import socket
import subprocess
import time

import numpy as np
import torch


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_json(path, obj):
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def gpu_status():
    try:
        return subprocess.check_output([
            "nvidia-smi", "--query-gpu=index,name,uuid,driver_version,memory.total,memory.used,utilization.gpu",
            "--format=csv"], text=True, timeout=10).strip()
    except (OSError, subprocess.SubprocessError) as exc:
        return str(exc)


def memory(device):
    free, total = torch.cuda.mem_get_info(device)
    return {"allocated_bytes": torch.cuda.memory_allocated(device),
            "reserved_bytes": torch.cuda.memory_reserved(device),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
            "device_free_bytes": free, "device_total_bytes": total}


def summarize(samples):
    a = np.asarray(samples, dtype=np.float64)
    return {"mean": float(a.mean()), "p50": float(np.median(a)),
            "p95": float(np.percentile(a, 95)), "min": float(a.min()), "max": float(a.max())}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data/esci"))
    ap.add_argument("--cpu-results", type=Path, default=Path("results/esci"))
    ap.add_argument("--out", type=Path, default=Path("results/gpu_exact"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--timing-queries", type=int, default=200)
    ap.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 32, 128])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tie-atol", type=float, default=1e-5)
    args = ap.parse_args()
    if not torch.cuda.is_available():
        ap.error("CUDA is unavailable")
    if min(args.timing_queries, args.repeats, args.warmup, *args.batch_sizes) < 1:
        ap.error("Counts must be positive")
    device = torch.device(args.device)
    if device.type != "cuda":
        ap.error("This extension requires a CUDA device")
    torch.cuda.set_device(device)
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("highest")
    args.out.mkdir(parents=True, exist_ok=True)
    splits = np.load(args.cpu_results / "splits.npz")
    exact_all = np.load(args.cpu_results / "exact_neighbors.npy", mmap_mode="r")
    query_ids, split = splits["query_ids"], splits["split"]
    corpus_ids = splits["corpus_ids"]
    # Preserve the actual CPU timing query set whenever it fits the budget.
    available = splits["timing_rows"]
    rng = np.random.default_rng(args.seed)
    if len(available) <= args.timing_queries:
        rows = available.copy()
    else:
        val = available[split[available] == "validation"]
        test = available[split[available] == "test"]
        nv = min(len(val), args.timing_queries // 2)
        nt = min(len(test), args.timing_queries - nv)
        rows = np.concatenate([rng.choice(val, nv, replace=False), rng.choice(test, nt, replace=False)])
    if not len(rows):
        ap.error("No timed queries")
    base = np.load(args.data / "embeddings.npy", mmap_mode="r")
    all_queries = np.load(args.data / "queries.npy", mmap_mode="r")
    corpus = np.ascontiguousarray(base[corpus_ids], dtype=np.float32)
    queries = np.ascontiguousarray(all_queries[query_ids[rows]], dtype=np.float32)
    exact = np.asarray(exact_all[rows])
    k = min(100, len(corpus), exact.shape[1])
    if not np.isfinite(corpus).all() or not np.isfinite(queries).all():
        raise ValueError("Nonfinite vectors")
    initial_status = gpu_status()
    torch.cuda.synchronize(device)
    upload_start = time.perf_counter()
    xb = torch.from_numpy(corpus).to(device)
    qg = torch.from_numpy(queries).to(device)
    torch.cuda.synchronize(device)
    upload_s = time.perf_counter() - upload_start
    resident_memory = memory(device)
    properties = torch.cuda.get_device_properties(device)
    result = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "host": socket.gethostname(), "platform": platform.platform(), "python": platform.python_version(),
        "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
        "gpu": {"name": properties.name, "total_memory": properties.total_memory,
                "compute_capability": [properties.major, properties.minor],
                "multiprocessors": properties.multi_processor_count},
        "device": str(device), "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "nvidia_smi_start": initial_status, "loadavg_start": list(os.getloadavg()),
        "corpus_shape": list(corpus.shape), "query_shape": list(queries.shape), "k": k,
        "query_ids": query_ids[rows].tolist(), "cpu_result_rows": rows.tolist(),
        "split_counts": {s: int(np.sum(split[rows] == s)) for s in ("validation", "test")},
        "dtype": "float32", "tf32_allowed": False, "cpu_threads": 4,
        "initial_corpus_and_query_upload_seconds": upload_s,
        "resident_memory": resident_memory,
        "sha256": {str(p): sha256(p) for p in (args.data / "embeddings.npy", args.data / "queries.npy",
                                               args.cpu_results / "splits.npz", args.cpu_results / "exact_neighbors.npy")},
        "notes": [
            "Run separately from CPU benchmark; shared-server GPU/CPU activity remains a limitation.",
            "Device-resident: queries and corpus already on GPU; synchronized wall time includes matmul, topk and Python dispatch.",
            "Transfer-inclusive: corpus resident; pageable CPU query tensor -> GPU -> matmul/topk -> CPU scores and int64 IDs; synchronized wall time.",
            "Both modes exclude query neural encoding, initial corpus upload, network, queuing and JSON serialization.",
            "Each repeat randomizes query order; last batch may be smaller. Per-query amortized cost is not singleton response latency.",
            "Kernel profile uses CUDA events in a separate pass; timing overhead does not enter primary wall-clock latency.",
            "Exact CPU/GPU FP32 reductions and tied vectors can produce different IDs near rank boundaries. Raw ID overlap is not an ANN error rate.",
            "Tolerance-adjusted membership uses FP64 reference dot products of returned IDs against CPU boundary scores, fixed absolute tolerance.",
            "Batch p95 has few samples at large batch sizes; raw measurements and actual sizes are retained.",
            "Allocated/reserved memory describes this PyTorch process, device-wide free memory includes other workloads."
        ],
        "cases": [],
    }

    @torch.inference_mode()
    def search_gpu(q):
        return torch.topk(q @ xb.T, k=k, dim=1, largest=True, sorted=True)

    def compare_ids(pred):
        report = {}
        for cutoff in sorted(set([min(10, k), k])):
            overlaps, tolerant = [], []
            for qi, ids in enumerate(pred[:, :cutoff]):
                target = set(int(i) for i in exact[qi, :cutoff])
                overlaps.append(len(target.intersection(map(int, ids))) / cutoff)
                query64 = queries[qi].astype(np.float64)
                ref_scores = corpus[exact[qi, :cutoff]].astype(np.float64) @ query64
                pred_scores = corpus[ids].astype(np.float64) @ query64
                threshold = float(ref_scores.min())
                tolerant.append(float(np.mean(pred_scores >= threshold - args.tie_atol)))
            report[f"id_overlap_at_{cutoff}"] = float(np.mean(overlaps))
            report[f"score_tolerant_membership_at_{cutoff}"] = float(np.mean(tolerant))
        report["score_tolerance_absolute"] = args.tie_atol
        return report

    for batch_size in args.batch_sizes:
        for mode in ("device_resident", "transfer_inclusive"):
            print(f"Timing GPU exact batch={batch_size} mode={mode}", flush=True)
            warm_q = qg[:min(batch_size, len(qg))]
            warm_host = torch.from_numpy(queries[:min(batch_size, len(queries))].copy())
            for _ in range(args.warmup):
                if mode == "device_resident":
                    values, ids = search_gpu(warm_q)
                else:
                    values, ids = search_gpu(warm_host.to(device))
                    values, ids = values.cpu(), ids.cpu()
            torch.cuda.synchronize(device)
            del values, ids
            torch.cuda.reset_peak_memory_stats(device)
            measurements, repeat_stats = [], []
            predictions = np.empty((len(queries), k), dtype=np.int64)
            for repeat in range(args.repeats):
                order = np.random.default_rng(args.seed + repeat).permutation(len(queries))
                repeat_ms = 0.0
                for start in range(0, len(order), batch_size):
                    positions = order[start:start + batch_size]
                    # Prepare host indexing / device gather outside the timed request.
                    if mode == "device_resident":
                        qb = qg[torch.as_tensor(positions, device=device)]
                    else:
                        qb = torch.from_numpy(queries[positions].copy())
                    torch.cuda.synchronize(device)
                    t0 = time.perf_counter_ns()
                    if mode == "device_resident":
                        values, ids = search_gpu(qb)
                        torch.cuda.synchronize(device)
                    else:
                        values, ids = search_gpu(qb.to(device))
                        values, ids = values.cpu(), ids.cpu()
                        torch.cuda.synchronize(device)
                    elapsed_ms = (time.perf_counter_ns() - t0) / 1e6
                    repeat_ms += elapsed_ms
                    measurements.append({"repeat": repeat, "batch_start": start,
                                         "query_count": len(positions), "wall_ms": elapsed_ms})
                    if repeat == 0:
                        predictions[positions] = ids.cpu().numpy()
                    del values, ids, qb
                repeat_stats.append({"repeat": repeat, "sum_request_ms": repeat_ms,
                                     "qps": len(queries) * 1000 / repeat_ms,
                                     "amortized_ms_per_query": repeat_ms / len(queries)})
            stats = {"mode": mode, "batch_size": batch_size, "repeats": args.repeats,
                     "memory": memory(device), "quality": compare_ids(predictions),
                     "batch_wall_ms": summarize([m["wall_ms"] for m in measurements]),
                     "qps_repeats": [r["qps"] for r in repeat_stats],
                     "qps_median": float(np.median([r["qps"] for r in repeat_stats])),
                     "repeat_stats": repeat_stats, "measurements": measurements}
            np.save(args.out / f"predictions_b{batch_size}_{mode}.npy", predictions)
            result["cases"].append(stats)
            save_json(args.out / "results.json", result)
        # Profile actual GPU matmul/topk execution separately, without copies.
        profiles = []
        for repeat in range(args.repeats):
            for start in range(0, len(qg), batch_size):
                qb = qg[start:start + batch_size]
                begin, middle, end = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
                torch.cuda.synchronize(device)
                with torch.inference_mode():
                    begin.record()
                    scores = qb @ xb.T
                    middle.record()
                    values, ids = torch.topk(scores, k, dim=1, sorted=True)
                    end.record()
                end.synchronize()
                profiles.append({"repeat": repeat, "query_count": len(qb),
                                 "matmul_ms": begin.elapsed_time(middle),
                                 "topk_ms": middle.elapsed_time(end),
                                 "combined_kernel_ms": begin.elapsed_time(end)})
                del scores, values, ids
        result.setdefault("kernel_profiles", []).append({"batch_size": batch_size, "measurements": profiles,
            "matmul_ms": summarize([p["matmul_ms"] for p in profiles]),
            "topk_ms": summarize([p["topk_ms"] for p in profiles]),
            "combined_ms": summarize([p["combined_kernel_ms"] for p in profiles])})
        save_json(args.out / "results.json", result)
    result["nvidia_smi_finish"] = gpu_status()
    result["loadavg_finish"] = list(os.getloadavg())
    result["completed"] = True
    save_json(args.out / "results.json", result)
    print(f"Complete: {args.out / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()

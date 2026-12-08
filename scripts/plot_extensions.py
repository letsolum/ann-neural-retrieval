#!/usr/bin/env python3
"""Plot measured GPU batching and exploratory PQ candidate-depth extensions."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def save(fig, path):
    fig.savefig(path, dpi=180, bbox_inches="tight")
    fig.savefig(path.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def gpu_plot(gpu, records, out):
    cases = gpu["cases"]
    batches = sorted({c["batch_size"] for c in cases})
    locations = {b: i for i, b in enumerate(batches)}
    fig, ax = plt.subplots(figsize=(11.5, 7.3))
    colors = {"device_resident": "#2563eb", "transfer_inclusive": "#d97706"}
    labels = {"device_resident": "GPU Exact: device-resident", "transfer_inclusive": "GPU Exact: CPU → GPU → CPU"}
    table = []
    for mode in ("device_resident", "transfer_inclusive"):
        group = sorted([c for c in cases if c["mode"] == mode], key=lambda c: c["batch_size"])
        y = np.array([c["qps_median"] for c in group])
        lower = y - np.array([min(c["qps_repeats"]) for c in group])
        upper = np.array([max(c["qps_repeats"]) for c in group]) - y
        ax.errorbar([locations[c["batch_size"]] for c in group], y,
                    yerr=np.maximum(0, [lower, upper]), marker="o", markersize=7,
                    capsize=4, linewidth=2, color=colors[mode], label=labels[mode])
        for c in group:
            table.append({"implementation": "PyTorch Exact FP32", "device": gpu["gpu"]["name"],
                          "mode": mode, "batch_size": c["batch_size"],
                          "qps_median": c["qps_median"], "qps_min": min(c["qps_repeats"]),
                          "qps_max": max(c["qps_repeats"]), "repeats": c["repeats"],
                          "batch_wall_mean_ms": c["batch_wall_ms"]["mean"],
                          "peak_allocated_MiB": c["memory"]["peak_allocated_bytes"] / 2**20,
                          **c["quality"]})
    by_name = {r["config"]: r for r in records}
    refs = [("flat", "CPU Exact Flat, batch 32", "#475569", "D"),
            ("hnsw_m32_efSearch128", "CPU HNSW M=32, ef=128, batch 32", "#059669", "s")]
    if 32 in locations:
        for name, label, color, marker in refs:
            if name not in by_name:
                continue
            r = by_name[name]
            repeats = r["batch32_qps_repeats"]
            value = r["batch32_qps_median"]
            ax.errorbar([locations[32]], [value], yerr=[[value - min(repeats)], [max(repeats) - value]],
                        fmt=marker, markersize=9, capsize=4, color=color, label=label)
            table.append({"implementation": name, "device": "CPU, 4 threads", "mode": "CPU batch32",
                          "batch_size": 32, "qps_median": value, "qps_min": min(repeats),
                          "qps_max": max(repeats), "repeats": len(repeats),
                          "test_ann_recall_at_10": r["test"]["ann_recall_at_10"]})
    ax.set_xticks(range(len(batches)), [str(b) for b in batches])
    ax.set_yscale("log")
    ax.set_xlabel("Nominal batch size (queries)")
    ax.set_ylabel("Queries per second · median of 3 repeats (log scale)")
    ax.set_title("Exact GPU search benefits strongly from batching\n"
                 f"{gpu['corpus_shape'][0]:,} products · {gpu['corpus_shape'][1]}d · {gpu['gpu']['name']} · top 100")
    ax.set_xlim(-.15, len(batches) - .85)
    ax.legend(loc="upper left", fontsize=10, framealpha=.95)
    ax.grid(which="both", axis="y", alpha=.2)
    fig.text(.10, .08, "Different hardware and implementations: CPU points are descriptive references, not an algorithm-only speedup.", fontsize=9, color="#475569")
    fig.text(.10, .055, "200 fixed queries; nominal batch 128 is 128 + 72 (batch 32 ends with 8). Error bars: min/max repeat throughput.", fontsize=9, color="#475569")
    fig.text(.10, .03, "Corpus stays on GPU in both modes. FP32, TF32 off. Query encoding, network and initial corpus upload excluded.", fontsize=9, color="#475569")
    fig.tight_layout(rect=(0, .12, 1, 1))
    save(fig, out / "gpu_batching_throughput.png")
    write_csv(out / "gpu_batching_summary.csv", table)


def rerank_plot(main_records, rerank_records, out):
    baseline = next(r for r in main_records if r["config"] == "flat")
    stages = ["Raw PQ", "Rerank L=100", "Rerank L=1000"]
    colors = {24: "#2563eb", 48: "#d97706"}
    groups, table = {}, []
    for m in (24, 48):
        raw = next((r for r in main_records if r["family"] == "ivfpq"
                    and r["parameters"].get("m") == m and r["parameters"].get("nprobe") == 256
                    and not r["parameters"].get("rerank")), None)
        rows = [raw]
        for depth in (100, 1000):
            rows.append(next((r for r in rerank_records if r["parameters"].get("m") == m
                              and r["parameters"].get("nprobe") == 256
                              and r["parameters"].get("candidate_L") == depth), None))
        if any(r is None for r in rows):
            print(f"Rerank plot: incomplete m={m}, waiting for all depth measurements", flush=True)
            return
        groups[m] = rows
        for stage, r in zip(stages, rows):
            table.append({"config": r["config"], "m": m, "stage": stage, "nprobe": 256,
                          "ann_recall_at_10": r["test"]["ann_recall_at_10"],
                          "ndcg_at_10": r["test"]["ndcg_at_10"],
                          "singleton_latency_mean_ms": r["test"]["latency_mean_ms"],
                          "index_MiB": r["index_bytes"] / 2**20,
                          "raw_vectors_MiB": r["rerank_raw_vectors_bytes"] / 2**20,
                          "total_storage_MiB": r["total_storage_bytes"] / 2**20})
    fig, axes = plt.subplots(2, 2, figsize=(12, 9.2))
    panels = [(axes[0, 0], "ann_recall_at_10", "ANN Recall@10", False),
              (axes[0, 1], "ndcg_at_10", "nDCG@10 · linear ESCI gains", False),
              (axes[1, 0], "latency_mean_ms", "Mean singleton latency (ms)", False),
              (axes[1, 1], "total_storage_bytes", "Index + retained raw vectors (MiB)", True)]
    for ax, metric, ylabel, memory_metric in panels:
        for m, rows in groups.items():
            values = [r[metric] / 2**20 if memory_metric else r["test"][metric] for r in rows]
            ax.plot(range(3), values, "o-", color=colors[m], linewidth=2, markersize=7, label=f"PQ m={m}")
            if metric in ("latency_mean_ms", "total_storage_bytes"):
                for x, val in enumerate(values):
                    ax.annotate(f"{val:.2f}" if metric == "latency_mean_ms" else f"{val:.1f}",
                                (x, val), xytext=(0, 9 if m == 48 else -17), textcoords="offset points",
                                fontsize=9, color=colors[m], ha="center")
        ref = baseline[metric] / 2**20 if memory_metric else baseline["test"][metric]
        ax.axhline(ref, color="#475569", linestyle="--", linewidth=1.3, label="Exact Flat reference")
        ax.set_xticks(range(3), stages)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=.2)
        ax.margins(x=.12, y=.18)
        if metric == "ann_recall_at_10":
            ax.set_ylim(0, 1.06)
        if metric == "latency_mean_ms":
            ax.set_ylim(bottom=0)
        if memory_metric:
            ax.set_ylim(bottom=-20)
    axes[0, 0].legend(loc="lower right", fontsize=10)
    fig.suptitle("How reranking depth changes quality and cost\n"
                 f"All 256 IVF lists scanned · same {baseline['test']['n_queries']:,} test queries · final output always top 100", fontsize=16)
    fig.text(.10, .065, "L is the number of PQ candidates rescored with original vectors. Full raw vectors remain necessary for exact reranking.", fontsize=9, color="#475569")
    fig.text(.10, .04, "Exploratory follow-up on the existing split; raw PQ and rerank measured in separate runs. Sparse judgments limit absolute nDCG.", fontsize=9, color="#475569")
    fig.tight_layout(rect=(0, .095, 1, .94))
    save(fig, out / "pq_rerank_candidate_depth.png")
    table.append({"config": "flat", "stage": "Exact reference", "ann_recall_at_10": baseline["test"]["ann_recall_at_10"],
                  "ndcg_at_10": baseline["test"]["ndcg_at_10"],
                  "singleton_latency_mean_ms": baseline["test"]["latency_mean_ms"],
                  "index_MiB": baseline["index_bytes"] / 2**20,
                  "raw_vectors_MiB": 0, "total_storage_MiB": baseline["total_storage_bytes"] / 2**20})
    write_csv(out / "pq_rerank_candidate_depth.csv", table)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--main", type=Path, default=Path("results/esci"))
    ap.add_argument("--gpu", type=Path, default=Path("results/gpu_exact"))
    ap.add_argument("--rerank", type=Path, default=Path("results/rerank"))
    ap.add_argument("--out", type=Path, default=Path("results/figures"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.titlesize": 15,
                         "axes.spines.top": False, "axes.spines.right": False})
    records = read_jsonl(args.main / "results.jsonl")
    if (args.gpu / "results.json").exists():
        gpu_plot(json.loads((args.gpu / "results.json").read_text()), records, args.out)
    if (args.rerank / "results.jsonl").exists():
        rerank_plot(records, read_jsonl(args.rerank / "results.jsonl"), args.out)
    else:
        print("Rerank results not present yet: GPU plot saved; rerun after copying rerank results", flush=True)


if __name__ == "__main__":
    main()

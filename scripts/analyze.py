#!/usr/bin/env python3
"""Analyze completed benchmark runs; test curves are exploratory, selection is dev-only."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def paired_bootstrap(candidate, reference, resamples=2000, seed=42):
    candidate, reference = np.asarray(candidate), np.asarray(reference)
    finite = np.isfinite(candidate) & np.isfinite(reference)
    delta = candidate[finite] - reference[finite]
    if not len(delta):
        return {"n_queries": 0, "candidate_mean": None, "reference_mean": None, "delta": None, "ci95_low": None, "ci95_high": None}
    rng = np.random.default_rng(seed)
    means = np.empty(resamples)
    for start in range(0, resamples, 256):
        size = min(256, resamples - start)
        means[start:start + size] = delta[rng.integers(0, len(delta), size=(size, len(delta)))].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return {"n_queries": int(len(delta)), "candidate_mean": float(candidate[finite].mean()),
            "reference_mean": float(reference[finite].mean()), "delta": float(delta.mean()),
            "ci95_low": float(low), "ci95_high": float(high)}


def csv_write(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader(); w.writerows(rows)


def load_arrays(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def label(record):
    family, params = record["family"], record["parameters"]
    if family == "flat":
        return "Exact Flat"
    if family == "hnsw":
        return f"HNSW M={params['m']}"
    if family == "ivfflat":
        return "IVF-Flat"
    return f"IVF-PQ m={params['m']}" + (" + rerank" if params.get("rerank") else "")


def build_figures(records, selected_names, baseline, metadata, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.titlesize": 15,
                         "axes.labelsize": 12, "figure.dpi": 150, "savefig.dpi": 180,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": .2, "legend.fontsize": 9})
    groups = {}
    for record in records:
        groups.setdefault(label(record), []).append(record)
    names = sorted(groups, key=lambda x: (x != "Exact Flat", x))
    colors = {name: plt.get_cmap("tab10")(i) for i, name in enumerate(names)}
    context = f"{metadata.get('n', '?'):,} items · {metadata.get('d', '?')} dimensions · test queries only"

    def finish(fig, ax, name, footer="All curves exploratory; stars mark configurations selected on validation."):
        ax.legend(loc="best", framealpha=.95, ncol=2)
        fig.text(.12, .025, footer, fontsize=9, color="#555555")
        fig.tight_layout(rect=(0, .055, 1, 1))
        fig.savefig(out / name, bbox_inches="tight")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(10.5, 6.7))
    for name in names:
        rows = sorted(groups[name], key=lambda r: r["test"]["latency_mean_ms"])
        ax.plot([r["test"]["latency_mean_ms"] for r in rows], [r["test"]["ann_recall_at_10"] for r in rows],
                "o-", label=name, color=colors[name], alpha=.85, markersize=5)
        for r in rows:
            if r["config"] in selected_names:
                ax.scatter(r["test"]["latency_mean_ms"], r["test"]["ann_recall_at_10"], marker="*", s=210,
                           color=colors[name], edgecolors="black", linewidths=1.1, zorder=10)
    ax.set(xscale="log", xlabel="Mean singleton latency (ms; retrieving 100 candidates)", ylabel="ANN Recall@10 vs exact search",
           title="Accuracy–latency trade-off\n" + context, ylim=(-.015, 1.025))
    finish(fig, ax, "accuracy_latency.png", "Shared-server measurements; latency includes reranking. Stars: validation-selected configurations.")

    fig, ax = plt.subplots(figsize=(10.5, 6.7))
    for name in names:
        rows = sorted([r for r in groups[name] if "nprobe" in r["parameters"]], key=lambda r: r["parameters"]["nprobe"])
        if not rows:
            continue
        ax.plot([r["parameters"]["nprobe"] for r in rows], [r["test"]["ann_recall_at_10"] for r in rows], "o-",
                label=name, color=colors[name], markersize=5)
    nlist = metadata.get("actual_nlist")
    if nlist:
        ax.axvline(nlist, color="#888888", linewidth=1, linestyle="--")
        ax.text(nlist, .02, "  all lists", rotation=90, color="#666666", va="bottom")
    ax.set(xscale="log", xlabel="nprobe (number of scanned inverted lists)", ylabel="ANN Recall@10 vs exact search",
           title="Search coverage and quantization ceiling\n" + context, ylim=(-.015, 1.025))
    finish(fig, ax, "pq_ceiling.png", "Full probing removes coarse-list pruning; PQ scoring and the top-100 candidate cutoff still remain.")

    fig, ax = plt.subplots(figsize=(10.5, 6.7))
    for name in names:
        rows = groups[name]
        ax.scatter([r["total_storage_bytes"] / 2**20 for r in rows], [r["test"]["ann_recall_at_10"] for r in rows],
                   label=name, color=colors[name], s=48, alpha=.7)
        for r in rows:
            if r["config"] in selected_names:
                ax.scatter(r["total_storage_bytes"] / 2**20, r["test"]["ann_recall_at_10"], marker="*", s=210,
                           color=colors[name], edgecolors="black", linewidths=1.1, zorder=10)
    ax.set(xscale="log", xlabel="Retained index + rerank vector storage (MiB)", ylabel="ANN Recall@10 vs exact search",
           title="Accuracy–storage trade-off\n" + context, ylim=(-.015, 1.025))
    finish(fig, ax, "accuracy_storage.png", "Serialized index storage, not peak RAM. Reranking includes the complete original float32 vector store.")

    if baseline["test"]["ndcg_at_10"] is not None:
        fig, ax = plt.subplots(figsize=(10.5, 6.7))
        for name in names:
            rows = sorted(groups[name], key=lambda r: r["test"]["ann_recall_at_10"])
            ax.plot([r["test"]["ann_recall_at_10"] for r in rows],
                    [100 * (r["test"]["ndcg_at_10"] - baseline["test"]["ndcg_at_10"]) for r in rows],
                    "o-", label=name, color=colors[name], markersize=5)
        ax.axhline(0, color="#444444", linewidth=1, linestyle="--")
        ax.set(xlabel="ANN Recall@10 vs exact search", ylabel="nDCG@10 difference from exact search (percentage points)",
               title="Neighbour fidelity vs labeled product relevance\n" + context)
        finish(fig, ax, "relevance_vs_ann.png", "Linear ESCI gains: E=1, S=0.1, C=0.01, I=0. Labels are incomplete for full-corpus retrieval.")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--out", type=Path, help="default: RESULTS/analysis")
    p.add_argument("--resamples", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-plots", action="store_true")
    args = p.parse_args(argv)
    if args.resamples < 1:
        p.error("--resamples must be positive")
    out = args.out or args.results / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    records = [json.loads(line) for line in (args.results / "results.jsonl").read_text().splitlines() if line.strip()]
    by_name = {r["config"]: r for r in records}
    if "flat" not in by_name:
        p.error("completed flat baseline is required")
    baseline = by_name["flat"]
    metadata = json.loads((args.results / "metadata.json").read_text())
    selected = json.loads((args.results / "selected.json").read_text())
    selected_names = {r["selected"] for r in selected if r.get("selected")}
    arrays = {name: load_arrays(args.results / (name + ".npz")) for name in by_name}
    reference = arrays["flat"]
    test = reference["split"] == "test"
    for name, data in arrays.items():
        if not np.array_equal(data["query_ids"], reference["query_ids"]) or not np.array_equal(data["split"], reference["split"]):
            raise ValueError(f"query order/split differs: {name}; cannot pair bootstrap")
    metric_names = ["ann_recall10", "ann_recall100", "ndcg10", "relevance_recall100"]
    comparisons = []
    for name, data in arrays.items():
        for metric in metric_names:
            stats = paired_bootstrap(data[metric][test], reference[metric][test], args.resamples, args.seed)
            comparisons.append({"config": name, "reference": "flat", "metric": metric, "selected_on_validation": name in selected_names, **stats})
    csv_write(out / "paired_quality_vs_flat.csv", comparisons)
    stats_lookup = {(r["config"], r["metric"]): r for r in comparisons}

    table = []
    for record in records:
        row = {"config": record["config"], "family": record["family"], "label": label(record), "selected_on_validation": record["config"] in selected_names,
               "m": record["parameters"].get("m"), "nprobe": record["parameters"].get("nprobe"), "efSearch": record["parameters"].get("efSearch"),
               "rerank": record["parameters"].get("rerank", False), "index_MiB": record["index_bytes"] / 2**20,
               "total_storage_MiB": record["total_storage_bytes"] / 2**20,
               "build_seconds": record["build_seconds"], "train_seconds": record["train_seconds"], "add_seconds": record["add_seconds"],
               "batch32_qps_median": record["batch32_qps_median"],
               "speedup_vs_flat_singleton": baseline["test"]["latency_mean_ms"] / record["test"]["latency_mean_ms"]}
        row.update({"test_" + key: value for key, value in record["test"].items() if not isinstance(value, list)})
        row.update({"validation_" + key: record["validation"][key] for key in ["ann_recall_at_10", "latency_mean_ms"]})
        for metric in ["ndcg10", "relevance_recall100"]:
            row.update({metric + "_" + field: stats_lookup[(record["config"], metric)][field] for field in ["delta", "ci95_low", "ci95_high"]})
        table.append(row)
    csv_write(out / "all_configurations.csv", table)
    table_lookup = {r["config"]: r for r in table}
    selected_rows = []
    for selection in selected:
        if selection.get("selected"):
            selected_rows.append({"target_validation_recall_at_10": selection["target_validation_recall_at_10"], **table_lookup[selection["selected"]]})
    csv_write(out / "selected_configurations.csv", selected_rows)

    rerank_comparisons, candidate_checks = [], []
    for name, record in by_name.items():
        if record["family"] != "ivfpq" or not record["parameters"].get("rerank"):
            continue
        raw_name = name.replace("rerankTrue", "rerankFalse")
        if raw_name not in arrays:
            continue
        data, raw = arrays[name], arrays[raw_name]
        candidate_equal = np.array_equal(np.sort(data["predictions"], axis=1), np.sort(raw["predictions"], axis=1))
        candidate_checks.append({"rerank": name, "raw": raw_name, "identical_candidate_sets": candidate_equal,
                                 "identical_ann_recall100": bool(np.array_equal(data["ann_recall100"], raw["ann_recall100"]))})
        if not candidate_equal:
            raise ValueError(f"rerank changed top100 candidate set for {name}; investigate before interpreting")
        for metric in metric_names:
            rerank_comparisons.append({"config": name, "reference": raw_name, "metric": metric,
                                       **paired_bootstrap(data[metric][test], raw[metric][test], args.resamples, args.seed)})
    csv_write(out / "paired_rerank_vs_raw.csv", rerank_comparisons)
    centroid_hashes = {r["parameters"]["name"]: r.get("coarse_centroids_sha256") for r in records if r["family"] in ["ivfflat", "ivfpq"]}
    summary = {"run_complete": metadata.get("completed_configurations") == len(records), "n_configurations": len(records),
               "n_test_queries": int(test.sum()), "flat_test": baseline["test"], "selected_configurations": selected_rows,
               "candidate_set_checks": candidate_checks,
               "coarse_centroids_sha256": centroid_hashes,
               "identical_ivf_coarse_centroids": bool(centroid_hashes and all(centroid_hashes.values()) and len(set(centroid_hashes.values())) == 1),
               "bootstrap": {"method": "paired percentile bootstrap over test queries", "resamples": args.resamples, "seed": args.seed,
                             "confidence": .95, "multiple_comparisons_adjusted": False,
                             "scope": "Fixed embeddings and fitted indices; excludes training/build variability and shared-host timing noise."},
               "interpretation": ["Configurations are chosen on validation; test curves for every configuration are exploratory.",
                                  "Quality intervals use paired differences on identical test query IDs, omitting only nonfinite metric pairs.",
                                  "Full-corpus ESCI qrels are incomplete; unjudged products receive zero gain, so this is not exhaustive human relevance.",
                                  "ANN Recall@100 for PQ rerank is unchanged by construction; Recall@10 may improve.",
                                  "Memory figures measure retained serialized index plus raw vectors for rerank, not resident or peak RAM.",
                                  "Batch throughput combines validation/test timing queries and is descriptive, not a held-out selection criterion."]}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    if not args.no_plots:
        build_figures(records, selected_names, baseline, metadata, out)
    print(f"Analyzed {len(records)} configurations, {int(test.sum())} test queries: {out}")


if __name__ == "__main__":
    main()

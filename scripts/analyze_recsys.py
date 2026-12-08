#!/usr/bin/env python3
"""Analyze raw-inner-product, seen-filtered trained recommender ANN runs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from analyze import paired_bootstrap, csv_write, label as config_label


def load_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def matching_key(record, metadata):
    """Match PQ by subvector width, not m when model dimensions differ."""
    family, params = record["family"], record["parameters"]
    if family == "flat":
        return ("flat",)
    if family == "hnsw":
        return ("hnsw", params["m"], params["efSearch"])
    if family == "ivfflat":
        return ("ivfflat", metadata["actual_nlist"], params["nprobe"])
    if family == "ivfpq":
        d, m = metadata["d"], params["m"]
        if d % m:
            raise ValueError("PQ subspace count does not divide model dimension")
        return ("ivfpq", d // m, params.get("bits", metadata.get("pq_bits", 8)),
                metadata["actual_nlist"], params["nprobe"], params.get("rerank", False))
    raise ValueError(f"unsupported comparison family: {family}")


def matched_pairs(first, second):
    lookup = {matching_key(record, first["metadata"]): record for record in first["records"]}
    if len(lookup) != len(first["records"]):
        raise ValueError("duplicate comparison keys in first model")
    return [(lookup[key], record, key) for record in second["records"]
            if (key := matching_key(record, second["metadata"])) in lookup]


def matching_label(record, key):
    if record["family"] == "ivfpq":
        return f"IVF-PQ subdim={key[1]}, {key[2]} bits" + (" + rerank" if key[-1] else "")
    return config_label(record)


def analyze_model(directory, resamples, seed):
    model = directory.name
    records = [json.loads(line) for line in (directory / "results.jsonl").read_text().splitlines() if line.strip()]
    lookup = {r["config"]: r for r in records}
    if "flat" not in lookup:
        raise ValueError(f"{directory} has no completed flat baseline")
    metadata = json.loads((directory / "metadata.json").read_text())
    selected = json.loads((directory / "selected.json").read_text())
    selected_names = {r["selected"] for r in selected if r.get("selected")}
    baseline = lookup["flat"]
    flat = load_npz(directory / "flat.npz")
    split = flat["split"]; test = split == "test"
    split_arrays = load_npz(directory / "splits.npz")
    available = metadata["n"] - split_arrays["seen_counts"]
    rows, comparisons, checks = [], [], []
    for record in records:
        name = record["config"]
        data = load_npz(directory / (name + ".npz"))
        if not np.array_equal(data["original_query_rows"], flat["original_query_rows"]) or not np.array_equal(data["split"], split):
            raise ValueError(f"inconsistent query order/split in {model}/{name}")
        returned = (data["predictions"] >= 0).sum(axis=1)
        checks.append({"model": model, "config": name,
                       "test_output_less_than_10": int(((returned < 10) & test).sum()),
                       "test_output_less_than_100": int(((returned < 100) & test).sum()),
                       "test_unexpected_shortage": int(((returned < np.minimum(100, available)) & test).sum())})
        row = {"model": model, "config": name, "family": record["family"], "label": config_label(record),
               "selected_on_validation": name in selected_names,
               "m": record["parameters"].get("m"), "bits": record["parameters"].get("bits"),
               "nprobe": record["parameters"].get("nprobe"), "efSearch": record["parameters"].get("efSearch"),
               "rerank": record["parameters"].get("rerank", False),
               "index_MiB": record["index_bytes"] / 2**20, "total_storage_MiB": record["total_storage_bytes"] / 2**20,
               "train_seconds": record["train_seconds"], "add_seconds": record["add_seconds"], "build_seconds": record["build_seconds"],
               "speedup_vs_flat": baseline["test"]["latency_mean_ms"] / record["test"]["latency_mean_ms"],
               "same_fetch_batch_le32_qps": record["batch32_qps_median"],
               "actual_batch_size_mean": float(np.mean(record.get("actual_batch_sizes", [32]))),
               "actual_batch_size_max": max(record.get("actual_batch_sizes", [32])),
               **{f"test_{key}": value for key, value in record["test"].items() if not isinstance(value, list)},
               "validation_filtered_ann_recall_at_10": record["validation"]["filtered_ann_recall_at_10"],
               "validation_latency_mean_ms": record["validation"]["latency_mean_ms"]}
        row.update({key: value for key, value in checks[-1].items() if key not in ["model", "config"]})
        for key in ["ndcg_at_10", "relevance_recall_at_10", "relevance_recall_at_100"]:
            row["test_" + key + "_delta_vs_flat"] = record["test"][key] - baseline["test"][key]
        rows.append(row)
        if name in selected_names:
            for metric in ["ndcg10", "relevance_recall10", "relevance_recall100"]:
                comparisons.append({"model": model, "config": name, "reference": "flat", "metric": metric,
                                    **paired_bootstrap(data[metric][test], flat[metric][test], resamples, seed)})
    row_lookup = {r["config"]: r for r in rows}
    ci_lookup = {(r["config"], r["metric"]): r for r in comparisons}
    selected_rows = []
    for selection in selected:
        if not selection.get("selected"):
            continue
        name = selection["selected"]
        row = {"target_validation_filtered_ann_recall_at_10": selection["target_validation_recall_at_10"], **row_lookup[name]}
        for metric in ["ndcg10", "relevance_recall10", "relevance_recall100"]:
            for field in ["delta", "ci95_low", "ci95_high", "n_queries"]:
                row[f"{metric}_{field}"] = ci_lookup[(name, metric)][field]
        selected_rows.append(row)
    coarse = {r["parameters"]["name"]: r.get("coarse_centroids_sha256") for r in records if r["family"] in ["ivfflat", "ivfpq"]}
    invariant = {"flat_matches_cpu_filtered_reference": bool(np.array_equal(flat["predictions"], np.load(directory / "exact_filtered_neighbors.npy"))),
                 "identical_ivf_coarse_centroids": bool(coarse and all(coarse.values()) and len(set(coarse.values())) == 1),
                 "coarse_centroids_sha256": coarse,
                 "test_query_count": int(test.sum()), "flat_test": baseline["test"],
                 "independent_model_reference": {"available": False}, "output_shortages": checks}
    independent = directory / "independent_reference_neighbors.npy"
    if independent.exists():
        reference = np.load(independent)
        if reference.shape != flat["predictions"].shape:
            raise ValueError("independent model reference shape mismatch")
        same_positions = reference[test] == flat["predictions"][test]
        overlaps = [len(set(a[a >= 0]) & set(b[b >= 0])) / max(1, len(set(b[b >= 0])))
                    for a, b in zip(flat["predictions"][test], reference[test])]
        independent_summary = {"available": True, "top100_exact_rank_agreement": float(same_positions.mean()),
                               "top100_set_recall": float(np.mean(overlaps)),
                               "queries_with_any_rank_difference": int((~same_positions).any(axis=1).sum()),
                               "note": "GPU/PyTorch and Faiss CPU may reorder float32 near-ties; quality tolerance is absolute1e-5."}
        reference_metrics = metadata.get("independent_reference_metrics")
        if reference_metrics:
            deltas = {key: baseline["test"][key] - reference_metrics["test"][key]
                      for key in ["ndcg_at_10", "relevance_recall_at_10", "relevance_recall_at_100"]}
            independent_summary.update({"test_metric_delta_cpu_minus_model": deltas,
                                        "test_metrics_match_at_1e_5": all(abs(x) <= 1e-5 for x in deltas.values()),
                                        "reference_test": reference_metrics["test"]})
        invariant["independent_model_reference"] = independent_summary
    manifests = {name: json.loads((directory / name).read_text()) for name in ["manifest.json", "model_manifest.json", "model_reference.json"] if (directory / name).exists()}
    norms = [{"model": model, "vectors": key, **{k: v for k, v in stats.items() if not isinstance(v, list)}}
             for key, stats in metadata["audit"].items()]
    storage = []
    done = set()
    for record in records:
        index_name = record["parameters"]["name"]
        if index_name in done:
            continue
        done.add(index_name)
        storage.append({"model": model, "index": index_name, "family": record["family"],
                        "index_MiB": record["index_bytes"] / 2**20, "raw_vectors_for_optional_rerank_MiB": metadata["n"] * metadata["d"] * 4 / 2**20,
                        "train_seconds": record["train_seconds"], "add_seconds": record["add_seconds"], "build_seconds": record["build_seconds"]})
    return {"model": model, "records": records, "metadata": metadata, "rows": rows, "selected_rows": selected_rows,
            "comparisons": comparisons, "invariants": invariant, "norms": norms, "storage": storage,
            "manifests": manifests, "selected_names": selected_names,
            "original_query_rows": flat["original_query_rows"], "split": split}


def figures(models, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 13,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": .2,
                         "savefig.dpi": 180, "legend.fontsize": 8})
    group_names = sorted({config_label(record) for model in models for record in model["records"]})
    colors = {name: plt.get_cmap("tab10")(i) for i, name in enumerate(group_names)}

    def finish(fig, axes, filename, footer):
        legend = {}
        for ax in axes:
            handles, labels = ax.get_legend_handles_labels()
            legend.update(zip(labels, handles))
            if ax.get_xscale() == 'log':
                lo, hi = ax.get_xlim()
                ticks = [v for v in [.05, .1, .2, .5, 1, 2, 5, 10, 20, 50, 100, 200] if lo <= v <= hi]
                ax.xaxis.set_major_locator(FixedLocator(ticks))
                ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:g}'))
                ax.xaxis.set_minor_formatter(NullFormatter())
        fig.legend(list(legend.values()), list(legend), loc="lower center", bbox_to_anchor=(.5, .04), ncol=4, frameon=False)
        fig.text(.5, .012, footer, ha="center", fontsize=8, color="#555555")
        fig.tight_layout(rect=(0, .17, 1, .95))
        fig.savefig(out / filename, bbox_inches="tight")
        plt.close(fig)

    fig, axes = plt.subplots(1, len(models), figsize=(7 * len(models), 6), squeeze=False)
    axes = list(axes[0]); fig.suptitle("Filtered ANN fidelity vs recommendation retrieval latency")
    for ax, model in zip(axes, models):
        groups = {}
        for record in model["records"]:
            groups.setdefault(config_label(record), []).append(record)
        for name in group_names:
            rows = sorted(groups.get(name, []), key=lambda r: r["test"]["latency_mean_ms"])
            if not rows:
                continue
            ax.plot([r["test"]["latency_mean_ms"] for r in rows], [r["test"]["filtered_ann_recall_at_10"] for r in rows],
                    "o-", label=name, color=colors[name], alpha=.85, markersize=4)
            for record in rows:
                if record["config"] in model["selected_names"]:
                    ax.scatter(record["test"]["latency_mean_ms"], record["test"]["filtered_ann_recall_at_10"],
                               marker="*", s=160, color=colors[name], edgecolors="black", linewidths=1, zorder=10)
        ax.set(xscale="log", xlabel="Mean filtered singleton latency (ms)", ylabel="Filtered ANN Recall@10 vs exact IP",
               title=f"{model['model']} · {model['metadata']['n']:,} items", ylim=(-.015, 1.025))
    finish(fig, axes, "filtered_accuracy_latency.png", "Raw inner product; retrieve top100 after excluding history. Fetch100+seen; stars are validation-selected. Shared-server timings.")

    fig, axes = plt.subplots(1, len(models), figsize=(7 * len(models), 6), squeeze=False)
    axes = list(axes[0]); fig.suptitle("Filtered ANN fidelity vs retained storage")
    for ax, model in zip(axes, models):
        for name in group_names:
            rows = [r for r in model["records"] if config_label(r) == name]
            if not rows:
                continue
            ax.scatter([r["total_storage_bytes"] / 2**20 for r in rows],
                       [r["test"]["filtered_ann_recall_at_10"] for r in rows],
                       label=name, color=colors[name], s=34, alpha=.75)
            for record in rows:
                if record["config"] in model["selected_names"]:
                    ax.scatter(record["total_storage_bytes"] / 2**20, record["test"]["filtered_ann_recall_at_10"],
                               marker="*", s=160, color=colors[name], edgecolors="black", linewidths=1, zorder=10)
        ax.set(xscale="log", xlabel="Retained index + rerank vector storage (MiB)", ylabel="Filtered ANN Recall@10 vs exact IP",
               title=f"{model['model']} · {model['metadata']['n']:,} items", ylim=(-.015, 1.025))
    finish(fig, axes, "storage_accuracy.png", "Serialized index storage, not peak RAM. Reranking includes the full raw float32 item-vector store. Stars: validation-selected.")

    fig, axes = plt.subplots(1, len(models), figsize=(7 * len(models), 6), squeeze=False)
    axes = list(axes[0]); fig.suptitle("Raw neighbor fidelity does not fully describe filtered recommendations")
    for ax, model in zip(axes, models):
        for name in group_names:
            rows = [r for r in model["records"] if config_label(r) == name]
            if rows:
                ax.scatter([r["test"]["ann_recall_at_10"] for r in rows], [r["test"]["filtered_ann_recall_at_10"] for r in rows],
                           label=name, color=colors[name], s=30, alpha=.8)
        ax.plot([0, 1], [0, 1], "--", color="#888888", linewidth=1)
        ax.set(xlabel="Unfiltered ANN Recall@10", ylabel="Filtered ANN Recall@10", title=model["model"], xlim=(-.015, 1.025), ylim=(-.015, 1.025))
    finish(fig, axes, "raw_vs_filtered_fidelity.png", "Both fidelities use the same search and overfetch budget; filtered reference excludes every previously seen item.")

    fig, axes = plt.subplots(1, len(models), figsize=(7 * len(models), 6), squeeze=False)
    axes = list(axes[0]); fig.suptitle("Approximation impact on held-out recommendation quality")
    for ax, model in zip(axes, models):
        flat = next(r for r in model["records"] if r["family"] == "flat")
        for name in group_names:
            rows = sorted([r for r in model["records"] if config_label(r) == name], key=lambda r: r["test"]["filtered_ann_recall_at_10"])
            if rows:
                ax.plot([r["test"]["filtered_ann_recall_at_10"] for r in rows],
                        [100 * (r["test"]["ndcg_at_10"] - flat["test"]["ndcg_at_10"]) for r in rows],
                        "o-", label=name, color=colors[name], markersize=4)
        ax.axhline(0, color="#666666", linewidth=1, linestyle="--")
        ax.set(xlabel="Filtered ANN Recall@10", ylabel="nDCG@10 difference vs Flat (percentage points)", title=model["model"])
    finish(fig, axes, "relevance_delta.png", "All curves exploratory. Selected configurations' paired95% bootstrap intervals are in selected_configurations.csv.")

    if len(models) >= 2:
        first, second = models[:2]
        matched = matched_pairs(first, second)
        match_groups = sorted({matching_label(a, key) for a, b, key in matched})
        fig, ax = plt.subplots(figsize=(8, 7))
        for color_index, name in enumerate(match_groups):
            pairs = [(a, b) for a, b, key in matched if matching_label(a, key) == name]
            if pairs:
                ax.scatter([a["test"]["filtered_ann_recall_at_10"] for a, _ in pairs], [b["test"]["filtered_ann_recall_at_10"] for _, b in pairs],
                           label=name, color=plt.get_cmap("tab10")(color_index), s=40, alpha=.8)
        ax.plot([0, 1], [0, 1], "--", color="#888888", linewidth=1)
        ax.set(xlabel=f"{first['model']} (d={first['metadata']['d']}): filtered ANN Recall@10", ylabel=f"{second['model']} (d={second['metadata']['d']}): filtered ANN Recall@10",
               title="Matched search settings and PQ subvector dimensions", xlim=(-.015, 1.025), ylim=(-.015, 1.025))
        ax.legend(loc="best", fontsize=9)
        fig.text(.5, .015, "PQ matches d/m, bits, nlist, nprobe and rerank. Model dimensions and query encoding differ; no causal model-family claim.", ha="center", fontsize=8)
        fig.tight_layout(rect=(0, .045, 1, 1)); fig.savefig(out / "matched_parameter_geometry.png", bbox_inches="tight"); plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", "--models", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--resamples", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-plots", action="store_true")
    args = p.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    models = [analyze_model(path, args.resamples, args.seed) for path in args.results]
    for key, filename in [("rows", "all_configurations.csv"), ("selected_rows", "selected_configurations.csv"),
                          ("comparisons", "selected_paired_quality_vs_flat.csv"), ("storage", "storage_build.csv"), ("norms", "vector_norms.csv")]:
        csv_write(args.out / filename, [row for model in models for row in model[key]])
    geometry = []
    if len(models) >= 2:
        first, second = models[:2]
        for a, b, key in matched_pairs(first, second):
            first_d, second_d = first["metadata"]["d"], second["metadata"]["d"]
            row = {"matching_key": json.dumps(key), "first_config": a["config"], "second_config": b["config"],
                   "first_model": first["model"], "second_model": second["model"], "family": a["family"],
                   "first_dimension": first_d, "second_dimension": second_d, "dimension_ratio_second_over_first": second_d / first_d,
                   "subvector_dimension": key[1] if a["family"] == "ivfpq" else None}
            if a["family"] == "ivfpq":
                first_code, second_code = a["parameters"]["m"] * key[2] / 8, b["parameters"]["m"] * key[2] / 8
                row.update({"pq_bits": key[2], "first_pq_code_bytes": first_code, "second_pq_code_bytes": second_code,
                            "first_raw_to_pq_code_compression": first_d * 4 / first_code,
                            "second_raw_to_pq_code_compression": second_d * 4 / second_code,
                            "pq_code_byte_ratio_second_over_first": second_code / first_code})
            for metric in ["ann_recall_at_10", "filtered_ann_recall_at_10", "filtered_ann_recall_at_100", "ndcg_at_10", "relevance_recall_at_10", "relevance_recall_at_100", "latency_mean_ms"]:
                row["first_" + metric] = a["test"][metric]
                row["second_" + metric] = b["test"][metric]
                row["second_minus_first_" + metric] = b["test"][metric] - a["test"][metric]
            geometry.append(row)
    csv_write(args.out / "matched_parameter_models.csv", geometry)
    shared_query_rows = all(np.array_equal(models[0]["original_query_rows"], m["original_query_rows"]) and np.array_equal(models[0]["split"], m["split"]) for m in models[1:])
    summary = {"protocol": "Raw IP, full catalog, all seen items excluded; retrieve100 with history-aware overfetch; primary fidelity at10.",
               "cross_model_matching": {"hnsw": "M and efSearch", "ivfflat": "nlist and nprobe",
                                        "ivfpq": "subvector_dimension=d/m, bits, nlist, nprobe, rerank; m may differ",
                                        "model_dimensions": {m["model"]: m["metadata"]["d"] for m in models},
                                        "interpretation": "Dimensions and query encoding differ; comparison is descriptive, not a causal model-family effect."},
               "shared_original_query_rows_and_split": shared_query_rows,
               "models": {m["model"]: {"complete": m["metadata"].get("completed_configurations") == len(m["records"]),
                                        "configurations": len(m["records"]), "invariants": m["invariants"],
                                        "selected": m["selected_rows"], "vector_norms": m["norms"], "source_manifests": m["manifests"]} for m in models},
               "statistics": {"bootstrap": "paired percentile bootstrap over identical test query rows", "resamples": args.resamples,
                              "seed": args.seed, "confidence": .95, "multiple_comparisons_adjusted": False,
                              "scope": "Fixed checkpoints and index builds; no training seed uncertainty and no timing confidence claim."},
               "notes": ["Configuration selection uses validation filtered ANN Recall@10 and filtered end-to-end singleton latency.",
                         "All test-parameter curves are exploratory; selected tables use the predeclared validation selection rule.",
                         "PQ matches subvector width and bits rather than literal m. Dimensions and query encoding differ, so comparisons are descriptive, not causal architecture effects.",
                         "Latency excludes model encoding and includes ANN search, exact rerank when enabled, history exclusion and padding.",
                         "Batch throughput is for groups with identical fetch sizes and maximum32, often much smaller than32.",
                         "Retained serialized index storage and optional raw vectors are not peak RAM.",
                         "There is no raw/rerank top100-set invariant after overfetch and history exclusion.",
                         "Independent GPU/PyTorch reference may reorder float32 near-ties; reference metric tolerance is absolute1e-5."]}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    if not args.no_plots:
        figures(models, args.out)
    print(f"Analyzed {len(models)} recommendation models into {args.out}")


if __name__ == "__main__":
    main()

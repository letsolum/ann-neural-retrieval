#!/usr/bin/env python3
"""Compare already selected models on identical fresh queries; never select here."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from analyze import paired_bootstrap
from train_movielens import dump_json, file_hashes


def csv_write(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)


def per_query_metrics(predictions, targets):
    hits = predictions == targets[:, None]
    rank = np.where(hits.any(1), hits.argmax(1) + 1, np.inf)
    return {"recall_at_1": (rank <= 1).astype(float), "recall_at_10": (rank <= 10).astype(float),
            "recall_at_100": (rank <= 100).astype(float),
            "ndcg_at_10": np.where(rank <= 10, 1 / np.log2(rank + 1), 0.)}


def model_label(name, blocks=None):
    lowered = name.lower()
    if "sasrec" in lowered:
        return f"SASRec-{blocks}" if blocks is not None else "SASRec"
    if "als" in lowered:
        return "ALS"
    if "large" in lowered and ("two_tower" in lowered or "twotower" in lowered):
        return "Two-tower large"
    if "two_tower" in lowered or "twotower" in lowered:
        return "Two-tower MLP"
    return name


def validate_predictions(predictions, seen, catalog_size):
    if predictions.ndim != 2 or not np.issubdtype(predictions.dtype, np.integer):
        raise ValueError("Predictions must be a 2D integer array")
    if np.any((predictions < -1) | (predictions >= catalog_size)):
        raise ValueError("Prediction ID outside catalog")
    for i, row in enumerate(predictions):
        valid = row[row >= 0]
        if len(set(map(int, valid))) != len(valid):
            raise ValueError(f"Duplicate recommended IDs in row{i}")
        if set(map(int, valid)) & set(seen[str(i)]):
            raise ValueError(f"Seen item recommended in row{i}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", nargs="+", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("results/ml32m/model_comparison"))
    ap.add_argument("--anchor", default="SASRec")
    ap.add_argument("--resamples", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--selection-file", type=Path, help="Optional model-selection decision saved before test export")
    args = ap.parse_args()
    if args.resamples < 1:
        ap.error("resamples must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    baseline, model_arrays, source_metadata, metric_arrays = None, {}, {}, {}
    for folder in args.models:
        manifest = json.loads((folder / "manifest.json").read_text())
        reference = json.loads((folder / "model_reference.json").read_text())
        label = model_label(reference.get("model", manifest["model"]), manifest.get("training_config", {}).get("blocks"))
        if label in model_arrays:
            raise ValueError(f"Duplicate model label {label}")
        arrays = {k: np.load(folder / f"{k}.npy", allow_pickle=False)
                  for k in ("query_ids", "splits", "targets", "item_ids", "exact_filtered_top100", "popularity_top100")}
        seen = json.loads((folder / "seen.json").read_text())
        qrels = json.loads((folder / "qrels.json").read_text())
        if len(set(arrays["query_ids"].tolist())) != len(arrays["query_ids"]):
            raise ValueError("Query IDs are not unique")
        if len(arrays["targets"]) != len(arrays["query_ids"]):
            raise ValueError("Query/target row-count mismatch")
        if baseline is None:
            baseline = {**arrays, "seen": seen, "qrels": qrels}
        else:
            for key in ("query_ids", "splits", "targets", "item_ids", "popularity_top100"):
                if not np.array_equal(arrays[key], baseline[key]):
                    raise ValueError(f"{label}: differing {key}; comparison would not use identical protocol")
            if seen != baseline["seen"] or qrels != baseline["qrels"]:
                raise ValueError(f"{label}: differing seen exclusions or qrels")
        if arrays["exact_filtered_top100"].shape != baseline["popularity_top100"].shape:
            raise ValueError("Prediction row count/output depth differs")
        validate_predictions(arrays["exact_filtered_top100"], seen, len(arrays["item_ids"]))
        for i, target in enumerate(arrays["targets"]):
            if qrels.get(str(i)) != {str(int(target)): 1.0} or int(target) in seen[str(i)]:
                raise ValueError(f"Invalid target/qrels/seen for query{i}")
        model_arrays[label] = arrays["exact_filtered_top100"]
        metric_arrays[label] = per_query_metrics(arrays["exact_filtered_top100"], arrays["targets"])
        source_metadata[label] = {"path": str(folder), "model": reference["model"],
                                  "manifest_sha256": file_hashes(folder / "manifest.json")["sha256"],
                                  "predictions_sha256": file_hashes(folder / "exact_filtered_top100.npy")["sha256"],
                                  "model_selection": reference.get("model_selection", {}),
                                  "counts": manifest.get("counts", {})}
    if baseline is None or args.anchor not in metric_arrays:
        ap.error(f"Anchor {args.anchor!r} is absent")
    validate_predictions(baseline["popularity_top100"], baseline["seen"], len(baseline["item_ids"]))
    metric_arrays["Popularity"] = per_query_metrics(baseline["popularity_top100"], baseline["targets"])
    table, comparisons = [], []
    for split_name in ("validation", "test"):
        mask = baseline["splits"] == split_name
        if not mask.any():
            raise ValueError(f"Missing {split_name} queries")
        for label, values in metric_arrays.items():
            row = {"split": split_name, "model": label, "n_queries": int(mask.sum()),
                   **{key: float(value[mask].mean()) for key, value in values.items()},
                   "hits_at_1": int(values["recall_at_1"][mask].sum()),
                   "hits_at_10": int(values["recall_at_10"][mask].sum()),
                   "hits_at_100": int(values["recall_at_100"][mask].sum())}
            table.append(row)
        for other in metric_arrays:
            if other == args.anchor:
                continue
            for metric in ("recall_at_10", "recall_at_100", "ndcg_at_10"):
                comparisons.append({"split": split_name, "candidate": args.anchor, "reference": other, "metric": metric,
                    **paired_bootstrap(metric_arrays[args.anchor][metric][mask], metric_arrays[other][metric][mask], args.resamples, args.seed)})
    csv_write(args.out / "model_quality.csv", table)
    csv_write(args.out / "paired_bootstrap.csv", comparisons)
    capacity = []
    for candidate, reference_name in [('SASRec-4', 'SASRec-2'), ('Two-tower large', 'Two-tower MLP')]:
        if candidate in metric_arrays and reference_name in metric_arrays:
            test_mask = baseline['splits'] == 'test'
            for metric in ('recall_at_10', 'recall_at_100', 'ndcg_at_10'):
                capacity.append({'candidate': candidate, 'reference': reference_name, 'metric': metric,
                    **paired_bootstrap(metric_arrays[candidate][metric][test_mask], metric_arrays[reference_name][metric][test_mask], args.resamples, args.seed)})
    csv_write(args.out / 'capacity_comparisons.csv', capacity)
    np.savez_compressed(args.out / "per_query_metrics.npz", query_ids=baseline["query_ids"], splits=baseline["splits"],
                        **{f"{label.replace(' ', '_')}__{metric}": values for label, group in metric_arrays.items() for metric, values in group.items()})
    notes = ["All models were selected using the frozen model-development validation group before this fresh test comparison.",
             "Queries, targets, item catalog, full seen exclusions, qrels and Popularity predictions are checked identical.",
             "SASRec consumes the latest positive history before query time; ALS and MLP use frozen training-time user factors.",
             "This is an end-to-end serving comparison, NOT a pure architecture ablation with identical query information.",
             "Paired bootstrap resamples query/user rows together across models. CIs are marginal 95%, not corrected for multiple comparisons.",
             "Metrics rank the full eligible catalog, not sampled negatives; each query has one positive held-out target.",
             "The original weaker-model test cohort motivated model development; the present fresh cohort must not be used for further model selection."]
    summary = {"sources": source_metadata, "protocol_checks_passed": True, "anchor": args.anchor,
               "table": table, "paired_bootstrap": comparisons, "bootstrap_resamples": args.resamples,
               "seed": args.seed, "notes": notes}
    if args.selection_file:
        summary["pre_test_selection"] = {"path": str(args.selection_file), "sha256": file_hashes(args.selection_file)["sha256"],
                                         "content": json.loads(args.selection_file.read_text())}
    dump_json(args.out / "summary.json", summary)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    order = [label for label in ("Popularity", "Two-tower MLP", "Two-tower large", "ALS", "SASRec", "SASRec-2", "SASRec-4") if label in metric_arrays]
    order += [label for label in metric_arrays if label not in order]
    colors = {"Popularity": "#94a3b8", "Two-tower MLP": "#2563eb", "Two-tower large": "#0891b2", "ALS": "#8b5cf6", "SASRec": "#059669", "SASRec-2": "#059669", "SASRec-4": "#d97706"}
    test = {r["model"]: r for r in table if r["split"] == "test"}
    fig, axes = plt.subplots(1, 3, figsize=(14, 6.1))
    for ax, metric, title in zip(axes, ("recall_at_10", "recall_at_100", "ndcg_at_10"), ("Recall@10", "Recall@100", "nDCG@10")):
        values = [test[label][metric] for label in order]
        bars = ax.bar(range(len(order)), values, color=[colors.get(label, "#64748b") for label in order], width=.68)
        for bar, value in zip(bars, values):
            ax.annotate(f"{value:.4f}", (bar.get_x() + bar.get_width() / 2, value), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=10)
        display = {"Two-tower MLP": "MLP\n128", "Two-tower large": "MLP\n256", "SASRec-2": "SASRec\n2 blocks", "SASRec-4": "SASRec\n4 blocks"}
        ax.set_xticks(range(len(order)), [display.get(label, label) for label in order], fontsize=9)
        ax.set_ylim(0, max(.01, max(values)) * 1.22)
        ax.set_title(title)
        ax.grid(axis="y", alpha=.15)
        ax.set_axisbelow(True)
    fig.suptitle(f"Full-catalog recommendation quality on the same fresh cohort\n{int(np.sum(baseline['splits'] == 'test')):,} test users · {len(baseline['item_ids']):,} training-catalog items", fontsize=16)
    fig.text(.07, .075, "SASRec uses recent positive history; ALS and MLP retain training-time user factors. This compares serving pipelines, not architecture alone.", fontsize=9, color="#475569")
    fig.text(.07, .045, "Models selected on separate model-validation users. Identical targets and full seen filtering; paired 95% bootstrap intervals are in the CSV.", fontsize=9, color="#475569")
    fig.tight_layout(rect=(0, .13, 1, .87))
    fig.savefig(args.out / "model_comparison.png", dpi=180, bbox_inches="tight")
    fig.savefig(args.out / "model_comparison.svg", bbox_inches="tight")
    plt.close(fig)
    print(json.dumps({"complete": str(args.out), "test_results": [r for r in table if r["split"] == "test"]}, indent=2))


if __name__ == "__main__":
    main()

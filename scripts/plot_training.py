#!/usr/bin/env python3
"""Plot actual recommender training and paired held-out quality vs train popularity.

No torch dependency; reads exported predictions, targets and training logs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from analyze import paired_bootstrap, csv_write


def per_query_metrics(predictions, targets):
    predictions, targets = np.asarray(predictions), np.asarray(targets)
    if predictions.ndim != 2 or targets.shape != (len(predictions),):
        raise ValueError("prediction/target shapes do not match")
    if (targets < 0).any():
        raise ValueError("targets must be valid nonnegative item row IDs")
    hits = (predictions >= 0) & (predictions == targets[:, None])
    ranks = np.where(hits.any(axis=1), hits.argmax(axis=1) + 1, np.inf)
    return {"recall_at_10": (ranks <= 10).astype(np.float64),
            "recall_at_100": (ranks <= 100).astype(np.float64),
            "ndcg_at_10": np.where(ranks <= 10, 1 / np.log2(ranks + 1), 0.)}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--resamples", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)
    if args.resamples < 1:
        p.error("--resamples must be positive")
    reference = json.loads((args.data / "model_reference.json").read_text())
    model_label = "SASRec" if "sasrec" in reference["model"].lower() else "Two-tower"
    logs = [json.loads(line) for line in (args.data / "training_log.jsonl").read_text().splitlines() if line.strip()]
    if not logs:
        p.error("training log has no completed checkpoints")
    exact = np.load(args.data / "exact_filtered_top100.npy", allow_pickle=False)
    popular = np.load(args.data / "popularity_top100.npy", allow_pickle=False)
    targets = np.load(args.data / "targets.npy", allow_pickle=False)
    split = np.load(args.data / "splits.npy", allow_pickle=False)
    if exact.shape != popular.shape or split.shape != targets.shape:
        p.error("prediction arrays/splits have incompatible shapes")
    test = split == "test"
    if not test.any():
        p.error("no test queries")
    exact_values = per_query_metrics(exact[test], targets[test])
    popular_values = per_query_metrics(popular[test], targets[test])
    rows = []
    agreement = {}
    for metric in ["recall_at_10", "recall_at_100", "ndcg_at_10"]:
        stats = paired_bootstrap(exact_values[metric], popular_values[metric], args.resamples, args.seed)
        rows.append({"metric": metric, "n_test_queries": int(test.sum()),
                     "trained_model": stats["candidate_mean"], "model": reference["model"], "train_popularity": stats["reference_mean"],
                     "delta": stats["delta"], "delta_ci95_low": stats["ci95_low"], "delta_ci95_high": stats["ci95_high"],
                     "delta_percentage_points": 100 * stats["delta"],
                     "relative_improvement": stats["delta"] / stats["reference_mean"] if stats["reference_mean"] else None,
                     "paired_ci_excludes_zero_in_positive_direction": stats["ci95_low"] > 0})
        exact_delta = stats["candidate_mean"] - reference["exact"]["test"][metric]
        popularity_delta = stats["reference_mean"] - reference["popularity"]["test"][metric]
        agreement[metric] = {"exact_delta_from_reference": exact_delta, "popularity_delta_from_reference": popularity_delta}
        if abs(exact_delta) > 1e-8 or abs(popularity_delta) > 1e-8:
            raise ValueError(f"exported prediction metrics disagree with model_reference.json: {metric}")
    counts = {"model_selection_validation": reference["model_selection"]["model_validation_users"],
              "ann_validation": int((split == "validation").sum()), "test": int(test.sum())}
    best_epoch = reference["model_selection"]["best_epoch"]
    matching = [i for i, log in enumerate(logs) if log["epoch"] == best_epoch]
    if len(matching) != 1:
        raise ValueError("best checkpoint must occur exactly once in training log")
    best_index = matching[0]
    args.out.mkdir(parents=True, exist_ok=True)
    csv_write(args.out / "baseline_comparison.csv", rows)
    summary = {"model": reference["model"], "query_counts": counts, "best_epoch": best_epoch,
               "best_model_validation_ndcg_at_10": logs[best_index]["model_validation"]["ndcg_at_10"],
               "initial_model_validation": reference["model_selection"]["initial_metrics"],
               "stop_reason": reference["model_selection"]["stop_reason"],
               "processed_epochs": float(sum(log.get("epoch_fraction", 1.) for log in logs)),
               "baseline_comparison": rows, "reference_agreement": agreement,
               "statistics": {"method": "paired percentile bootstrap over identical test users", "resamples": args.resamples,
                              "seed": args.seed, "confidence": .95, "multiple_comparisons_adjusted": False,
                              "scope": "Fixed trained checkpoint; intervals do not include training-seed uncertainty."},
               "notes": ["Checkpoint selection uses model-validation users only; ANN tuning uses a separate validation group.",
                         "Test queries are excluded from checkpoint selection and ANN tuning.",
                         "Popularity counts training-positive interactions only. Both methods exclude the same full rated histories.",
                         "Comparison uses exact model scores before ANN approximation.",
                         "Training objective follows training_config.json; plotted means are weighted by processed examples.",
                         "An epoch interrupted by the time budget is shown at its actual processed fraction."]}
    (args.out / "baseline_comparison.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.titlesize": 14,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": .2, "savefig.dpi": 180})
    caption = (f"Disjoint users: model-selection dev {counts['model_selection_validation']:,} · "
               f"ANN validation {counts['ann_validation']:,} · test {counts['test']:,}. Test never selects checkpoints.")
    epochs = np.cumsum([log.get("epoch_fraction", 1.) for log in logs])
    dev = np.asarray([log["model_validation"]["ndcg_at_10"] for log in logs])
    initial = reference["model_selection"]["initial_metrics"]["ndcg_at_10"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    axes[0].plot(np.r_[0., epochs], np.r_[initial, dev] * 100, "o-", color="#2376b5", label="Model-validation nDCG@10")
    axes[0].scatter(epochs[best_index], dev[best_index] * 100, marker="*", s=230, color="#f0aa35", edgecolors="#333333", zorder=5,
                    label=f"Selected checkpoint (epoch {best_epoch})")
    axes[0].set(xlabel="Processed training epochs", ylabel="nDCG@10 (%)", title="Validation quality during actual training")
    axes[0].legend(fontsize=9, loc="best")
    axes[1].plot(epochs, [log["mean_loss"] for log in logs], "o-", color="#bd4c3a")
    axes[1].axvline(epochs[best_index], color="#777777", linestyle="--", linewidth=1)
    axes[1].set(xlabel="Processed training epochs", ylabel="Mean training objective", title="Training loss")
    fig.text(.5, .015, caption, ha="center", fontsize=9, color="#555555")
    fig.tight_layout(rect=(0, .06, 1, 1)); fig.savefig(args.out / "training_curve.png", bbox_inches="tight"); plt.close(fig)

    labels = ["Recall@10", "Recall@100", "nDCG@10"]
    x = np.arange(len(rows)); width = .34
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    axes[0].bar(x - width / 2, [100 * row["train_popularity"] for row in rows], width, color="#a2aab2", label="Train popularity")
    axes[0].bar(x + width / 2, [100 * row["trained_model"] for row in rows], width, color="#2376b5", label=model_label + " (exact IP)")
    axes[0].set(xticks=x, xticklabels=labels, ylabel="Metric (%)", title="Held-out recommendation quality")
    axes[0].legend(fontsize=9)
    delta = np.asarray([100 * row["delta"] for row in rows])
    low = np.asarray([100 * row["delta_ci95_low"] for row in rows]); high = np.asarray([100 * row["delta_ci95_high"] for row in rows])
    # Draw percentile intervals explicitly: the point estimate need not lie inside
    # its percentile interval in every possible small-sample distribution.
    axes[1].vlines(x, low, high, color="#2376b5", linewidth=2)
    axes[1].scatter(x, delta, color="#2376b5", s=50, zorder=3)
    axes[1].hlines(low, x - .07, x + .07, color="#2376b5"); axes[1].hlines(high, x - .07, x + .07, color="#2376b5")
    axes[1].axhline(0, color="#777777", linestyle="--", linewidth=1)
    axes[1].set(xticks=x, xticklabels=labels, ylabel=model_label + " minus popularity (percentage points)",
                title="Paired improvement with 95% intervals")
    fig.text(.5, .015, caption + f" Bootstrap: {args.resamples:,} resamples.", ha="center", fontsize=8, color="#555555")
    fig.tight_layout(rect=(0, .06, 1, 1)); fig.savefig(args.out / "quality_baseline.png", bbox_inches="tight"); plt.close(fig)
    print(f"Training and paired baseline analysis saved in {args.out}")


if __name__ == "__main__":
    main()

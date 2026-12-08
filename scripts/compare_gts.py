#!/usr/bin/env python3
"""Short descriptive old per-user versus GTS comparison; no model selection.

Requires completed models/model_quality.csv and analysis/selected_configurations.csv
under each result root. Reuses within-protocol paired CIs; cross-protocol CIs
resample OLD and NEW query distributions independently. No figures are created.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

MODELS = ("SASRec-4", "Two-tower large")
METRICS = ("ndcg_at_10", "recall_at_10", "recall_at_100")
DATA_DIRS = {"SASRec-4": "gts_sasrec4", "Two-tower large": "gts_twotower_large"}


def canonical(name):
    value = name.lower().replace("-", "").replace("_", "").replace(" ", "")
    if "sasrec4" in value:
        return "SASRec-4"
    if "twotowerlarge" in value:
        return "Two-tower large"
    return name


def read_csv(path):
    if not path.is_file():
        raise ValueError(f"Missing completed input: {path.name} in {path.parent.name}")
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def unpaired_bootstrap(new, old, resamples=2000, seed=42):
    new, old = np.asarray(new, dtype=float), np.asarray(old, dtype=float)
    if new.ndim != 1 or old.ndim != 1 or not len(new) or not len(old):
        raise ValueError("Cross-protocol bootstrap requires two nonempty query arrays")
    if not np.isfinite(new).all() or not np.isfinite(old).all():
        raise ValueError("Nonfinite per-query metric")
    rng = np.random.default_rng(seed)
    draws = np.empty(resamples)
    # Separate independent draws even when cohorts happen to have equal lengths.
    for i in range(resamples):
        draws[i] = new[rng.integers(len(new), size=len(new))].mean() - old[rng.integers(len(old), size=len(old))].mean()
    low, high = np.quantile(draws, [.025, .975])
    return {"delta_new_minus_old": float(new.mean() - old.mean()),
            "unpaired_ci95_low": float(low), "unpaired_ci95_high": float(high),
            "n_old": len(old), "n_new": len(new), "resamples": resamples}


def per_query_from_predictions(folder, filename="exact_filtered_top100.npy"):
    split = np.load(folder / "splits.npy", allow_pickle=False)
    targets = np.load(folder / "targets.npy", allow_pickle=False)
    predictions = np.load(folder / filename, allow_pickle=False)
    if len(split) != len(targets) or predictions.shape[0] != len(targets):
        raise ValueError("Prediction/target/split shape mismatch")
    hits = predictions == targets[:, None]
    rank = np.where(hits.any(1), hits.argmax(1) + 1, np.inf)
    test = split == "test"
    return {"ndcg_at_10": np.where(rank[test] <= 10, 1 / np.log2(rank[test] + 1), 0.),
            "recall_at_10": (rank[test] <= 10).astype(float), "recall_at_100": (rank[test] <= 100).astype(float)}


def read_quality(root, data=None):
    table = {canonical(row["model"]): row for row in read_csv(root / "models/model_quality.csv") if row["split"] == "test"}
    arrays = {}
    path = root / "models/per_query_metrics.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as archive:
            test = archive["splits"] == "test"
            for key in archive.files:
                if "__" in key:
                    model, metric = key.rsplit("__", 1)
                    label = canonical(model.replace("_", " "))
                    if metric in METRICS:
                        arrays.setdefault(label, {})[metric] = np.asarray(archive[key][test], dtype=float)
    for model in MODELS:
        if model not in table:
            raise ValueError(f"Completed quality table lacks {model}")
        if model not in arrays and data is not None:
            arrays[model] = per_query_from_predictions(data / DATA_DIRS[model])
        if model not in arrays or any(metric not in arrays[model] for metric in METRICS):
            raise ValueError(f"Missing per-query quality arrays for {model}")
    for model, values in arrays.items():
        if model in table:
            for metric, array in values.items():
                if len(array) != int(table[model]["n_queries"]) or not np.isclose(array.mean(), float(table[model][metric]), atol=1e-8, rtol=0):
                    raise ValueError(f"Per-query arrays disagree with quality table: {model}/{metric}")
    return table, arrays


def merge_baselines(root, table, arrays):
    folder = root / "baselines"
    report = json.loads((folder / "baseline_reference.json").read_text())
    names = {"popularity": "Popularity", "als": "ALS", "decay_popularity": "DecayPop"}
    for key, label in names.items():
        if key not in report["metrics"]:
            continue
        test = report["metrics"][key]["test"]
        values = per_query_from_predictions(folder, f"{key}_top100.npy")
        for metric in METRICS:
            if len(values[metric]) != int(test["n_queries"]) or not np.isclose(values[metric].mean(), float(test[metric]), atol=1e-8, rtol=0):
                raise ValueError(f"Baseline predictions disagree with reported {label}/{metric}")
            if label in table and not np.isclose(float(table[label][metric]), float(test[metric]), atol=1e-8, rtol=0):
                raise ValueError(f"Baseline {label} differs from model comparison on the same GTS cohort")
        table[label] = {"model": label, **test}
        arrays[label] = values
    return report, json.loads((folder / "selected_baselines.json").read_text())


def read_selected(root, protocol):
    rows = []
    for record in read_csv(root / "analysis/selected_configurations.csv"):
        model = canonical(record["model"])
        if model not in MODELS:
            continue
        rows.append({"protocol": protocol, "model": model,
            "validation_fidelity_target": float(record["target_validation_filtered_ann_recall_at_10"]),
            "config": record["config"], "family": record["family"],
            "test_filtered_ann_recall10": float(record["test_filtered_ann_recall_at_10"]),
            "test_relevance_recall10": float(record["test_relevance_recall_at_10"]),
            "test_relevance_recall100": float(record["test_relevance_recall_at_100"]),
            "test_ndcg10": float(record["test_ndcg_at_10"]),
            "test_latency_ms": float(record["test_latency_mean_ms"]),
            "speedup_vs_own_flat": float(record["speedup_vs_flat"]),
            "ndcg10_delta_vs_own_flat": float(record["ndcg10_delta"]),
            "within_protocol_paired_ci95_low": float(record["ndcg10_ci95_low"]),
            "within_protocol_paired_ci95_high": float(record["ndcg10_ci95_high"])})
    for model in MODELS:
        if not any(row["model"] == model for row in rows):
            raise ValueError(f"Completed ANN selection table lacks {model}")
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--old", type=Path, default=Path("results/final"))
    p.add_argument("--new", type=Path, default=Path("results/final_gts"))
    p.add_argument("--data", type=Path, default=Path("data/recsys_ml32m"))
    p.add_argument("--out", type=Path, default=Path("FINDINGS_GTS.md"))
    p.add_argument("--resamples", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)
    if args.resamples < 1:
        p.error("resamples must be positive")
    old, old_arrays = read_quality(args.old)
    new, new_arrays = read_quality(args.new, args.data)
    baseline_report, baseline_selection = merge_baselines(args.new, new, new_arrays)
    decisions = json.loads((args.data / "gts_source/decisions.json").read_text())
    if decisions.get("status") != "frozen" or decisions.get("selection_uses_model_quality") is not False:
        raise ValueError("GTS cutoff decision must be frozen without consulting model quality")
    chosen = decisions["selected"]
    quality_models = [model for model in (*MODELS, "Popularity", "ALS", "DecayPop") if model in new]
    quality = []
    for model in quality_models:
        for metric in METRICS:
            row = {"model": model, "metric": metric, "old": float(old[model][metric]) if model in old else None,
                   "gts": float(new[model][metric]), "old_measured": model in old,
                   "cutoff_timestamp": chosen["cutoff_timestamp"], "cutoff_positive_quantile": chosen["positive_timestamp_quantile"]}
            if model in old:
                if model not in old_arrays:
                    raise ValueError(f"Missing old per-query baseline arrays: {model}")
                row.update(unpaired_bootstrap(new_arrays[model][metric], old_arrays[model][metric], args.resamples, args.seed))
            else:
                row.update({"delta_new_minus_old": None, "unpaired_ci95_low": None, "unpaired_ci95_high": None,
                            "n_old": None, "n_new": int(new[model]["n_queries"]), "resamples": None})
            quality.append(row)
    selected = read_selected(args.old, "old_per_user") + read_selected(args.new, "global_temporal")
    # Copy only scalar statistical fields; do not propagate source manifests,
    # hostname, path or environment metadata from existing analysis files.
    paired = []
    for protocol, root in (("old_per_user", args.old), ("global_temporal", args.new)):
        for row in read_csv(root / "models/paired_bootstrap.csv"):
            if row["split"] == "test" and row["metric"] in METRICS:
                paired.append({"protocol": protocol, **{key: row[key] for key in
                    ("candidate", "reference", "metric", "delta", "ci95_low", "ci95_high", "n_queries")}})
    lines = ["# GTS: краткое сравнение протоколов", "",
        "Сравнение описательное: изменились разбиение, обучающие данные и состав пользователей/каталога. "
        "Разность качества не является изолированным эффектом устранения временной утечки. "
        "Между протоколами использован независимый bootstrap запросов; внутри каждого — существующие paired-интервалы. "
        "Интервалы условны на фиксированных моделях и индексах, без неопределённости обучения и поправки на множественные сравнения.", "",
        "| Модель | Старый nDCG@10 | GTS nDCG@10 | Δ GTS−старый, 95% CI | Recall@10 старый → GTS | Recall@100 старый → GTS |",
        "|---|---:|---:|---:|---:|---:|"]
    for model in quality_models:
        if model not in old:
            lines.append(f"| {model} | — | {float(new[model]['ndcg_at_10']):.4f} | — | — → {float(new[model]['recall_at_10']):.4f} | — → {float(new[model]['recall_at_100']):.4f} |")
            continue
        change = next(row for row in quality if row["model"] == model and row["metric"] == "ndcg_at_10")
        lines.append(f"| {model} | {float(old[model]['ndcg_at_10']):.4f} | {float(new[model]['ndcg_at_10']):.4f} | "
            f"{change['delta_new_minus_old']:+.4f} [{change['unpaired_ci95_low']:+.4f}; {change['unpaired_ci95_high']:+.4f}] | "
            f"{float(old[model]['recall_at_10']):.4f} → {float(new[model]['recall_at_10']):.4f} | "
            f"{float(old[model]['recall_at_100']):.4f} → {float(new[model]['recall_at_100']):.4f} |")
    half_life = baseline_report["selected_half_life_days"]
    lambda_day = float(np.log(2) / half_life)
    lines += ["", f"Единый T={chosen['cutoff_timestamp']} ({chosen['cutoff_utc']}), квантиль положительных событий "
              f"{chosen['positive_timestamp_quantile']:.3f}. Выбран по доступности данных до обучения: "
              f"{chosen['eligible_users']} допустимых пользователей; группы modeldev/ANN-validation/test — "
              f"{decisions['group_counts']['model_validation']}/{decisions['group_counts']['validation']}/{decisions['group_counts']['test']}. "
              f"Train: {chosen['training_positive_interactions']} положительных событий, {chosen['training_users']} пользователей, "
              f"{chosen['training_items']} объектов. Решение зафиксировано в gts_source/decisions.json.", "",
              f"DecayPop: half-life={half_life} дней, λ=ln(2)/half-life={lambda_day:.6f} в день; "
              "half-life выбран только на modeldev. В старом протоколе DecayPop не измерялся; разность и CI для него не вычисляются."]
    if "als" in baseline_selection["baselines"]:
        als = baseline_selection["baselines"]["als"]
        lines += [f"ALS: alpha={als['alpha']:g}, regularization={als['regularization']:g}, factors={als['factors']}; "
                  "фиксированные параметры, без выбора по test."]
    old_rank = sorted(MODELS, key=lambda model: float(old[model]["ndcg_at_10"]), reverse=True)
    new_rank = sorted(MODELS, key=lambda model: float(new[model]["ndcg_at_10"]), reverse=True)
    common = [model for model in quality_models if model in old]
    old_all_rank = sorted(common, key=lambda model: float(old[model]['ndcg_at_10']), reverse=True)
    new_all_rank = sorted(common, key=lambda model: float(new[model]['ndcg_at_10']), reverse=True)
    lines += ['', f"Порядок всех общих моделей: {' > '.join(old_all_rank)} → {' > '.join(new_all_rank)}."]
    lines += [f"GTS с новым baseline: {' > '.join(sorted(quality_models, key=lambda model: float(new[model]['ndcg_at_10']), reverse=True))}."]
    lines += ["", f"Порядок двух нейронных моделей по точечной оценке nDCG@10: {' > '.join(old_rank)} → {' > '.join(new_rank)}. "
              + ("Порядок сохранился." if old_rank == new_rank else "Порядок изменился."), "",
              "| Протокол / модель | Цель fidelity на validation | Выбранная конфигурация | Test fidelity@10 | Latency, мс | Ускорение к своему Flat | Δ nDCG@10 к своему Flat, paired 95% CI |",
              "|---|---:|---|---:|---:|---:|---:|"]
    for row in selected:
        protocol = "GTS" if row["protocol"] == "global_temporal" else "Старый"
        lines.append(f"| {protocol} / {row['model']} | {row['validation_fidelity_target']:.2f} | {row['config']} | "
            f"{row['test_filtered_ann_recall10']:.4f} | {row['test_latency_ms']:.3f} | {row['speedup_vs_own_flat']:.2f}× | "
            f"{row['ndcg10_delta_vs_own_flat']:+.4f} [{row['within_protocol_paired_ci95_low']:+.4f}; {row['within_protocol_paired_ci95_high']:+.4f}] |")
    lines += ["", "Конфигурации выбирались на validation; достижение порога на test отдельно видно в таблице. "
              "Fidelity — совпадение с exact-соседями после seen-фильтра, не качество рекомендаций. "
              "Latency включает поиск и фильтрацию top100, исключает кодирование запроса; сравнение скорости между протоколами описательное."]
    for model in MODELS:
        candidates = [row for row in selected if row["protocol"] == "global_temporal" and row["model"] == model]
        row = min(candidates, key=lambda r: abs(r["validation_fidelity_target"] - .95))
        old_row = min([r for r in selected if r['protocol']=='old_per_user' and r['model']==model], key=lambda r: abs(r['validation_fidelity_target']-.95))
        lines += ['', f"{model}, цель0.95: {old_row['config']} → {row['config']}; ускорение {old_row['speedup_vs_own_flat']:.2f}× → {row['speedup_vs_own_flat']:.2f}×. " + ('Вывод о выигрыше в задержке сохранился.' if row['speedup_vs_own_flat']>1 else 'Выигрыш в задержке не сохранился.')]
        status = "интервал Δ nDCG включает ноль" if row["within_protocol_paired_ci95_low"] <= 0 <= row["within_protocol_paired_ci95_high"] else "интервал Δ nDCG не включает ноль"
        lines += ["", f"GTS, {model}, цель {row['validation_fidelity_target']:.2f}: "
                  f"ускорение {row['speedup_vs_own_flat']:.2f}×, test fidelity {row['test_filtered_ann_recall10']:.4f}; {status}. "
                  "Включение нуля не доказывает эквивалентность качества."]
    omitted = decisions['cold_context_omitted']
    lines += ['', 'Отличия и ограничения исполнения:',
              f"- Холодные ID в контексте нельзя представить прежней обученной таблицей SASRec: пропущено {omitted['positive_events']} положительных событий у {omitted['queries_with_cold_positive_context']} запросов из6500. Таргеты только тёплые; события с timestamp равным таргету в контекст не входят.",
              '- Архитектуры, seed, loss и бюджеты прежние; число параметров ID-таблиц изменяется вместе с новым каталогом/числом train-пользователей.',
              '- Старые результаты не изменялись. ANN-код использован без изменений; нейтральное имя машины задаётся отдельной оболочкой.',
              '- В train сохранены все положительные события доT, включая пользователей с менее3 событиями; требование3 применяется только к оценочным группам.']
    args.new.mkdir(parents=True, exist_ok=True)
    write_csv(args.new / "gts_quality_comparison.csv", quality)
    write_csv(args.new / "gts_selected_ann_comparison.csv", selected)
    write_csv(args.new / "gts_within_protocol_paired.csv", paired)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n")
    print("Wrote GTS findings and comparison CSVs; original findings unchanged.")


if __name__ == "__main__":
    main()

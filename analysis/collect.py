#!/usr/bin/env python3
"""Собирает все числа для слайдов и отчёта в один numbers.json.

Слайды и отчёт — шаблоны с подстановками {{ключ}}: после новых результатов достаточно
перезапустить этот скрипт и сборку. Числа хранятся уже отформатированными (десятичная запятая,
минус «−»), сырые значения — в разделе "raw".

Пример:
  python analysis/collect.py --ml RecSys_ANN_for_Egor/results/final \
      --esci RecSys_ANN_for_Egor/results \
      --dataset-audit RecSys_ANN_for_Egor/data/recsys_ml32m/twotower/dataset_audit.json \
      --protocol loo --out analysis/numbers.json
"""
import argparse
import csv
import json
from pathlib import Path

MODELS = {"sasrec4": "SASRec", "twotower_large": "BPR-MF"}
# короткие ключи для шаблонов
KEY = {"sasrec4": "sas", "twotower_large": "mf"}
QUALITY_NAMES = {"SASRec-4": "SASRec", "Two-tower large": "BPR-MF", "ALS": "ALS",
                 "Popularity": "Popularity", "DecayPop": "DecayPop",
                 "SASRec-2": "SASRec-2", "Two-tower MLP": "BPR-MF-128"}


def num(x, d=1):
    s = f"{x:,.{d}f}".replace(",", " ").replace(".", ",")
    return s.replace("-", "−")


def pct(x, d=1):
    return num(100 * x, d) + "%"


def signed(x, d=4):
    s = num(x, d)
    return s if s.startswith("−") else "+" + s


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def fl(row, key):
    v = row.get(key, "")
    return float(v) if v not in ("", None) else None


def ml_numbers(root, out, raw):
    root = Path(root)
    allc = read_csv(root / "analysis" / "all_configurations.csv")
    sel = read_csv(root / "analysis" / "selected_configurations.csv")
    norms = read_csv(root / "analysis" / "vector_norms.csv")
    for model, k in KEY.items():
        rows = [r for r in allc if r["model"] == model]
        flat = next(r for r in rows if r["config"] == "flat")
        meta = json.loads((root / model / "metadata.json").read_text())
        out[f"{k}_dim"] = str(meta["d"])
        out[f"{k}_items"] = num(meta["n"], 0)
        out[f"{k}_seen_mean"] = num(meta["seen_count_mean"], 0)
        out[f"{k}_configs"] = str(len(rows))
        out[f"{k}_flat_ms"] = num(fl(flat, "test_latency_mean_ms"), 2)
        out[f"{k}_flat_mib"] = num(fl(flat, "index_MiB"), 1)
        out[f"{k}_flat_ndcg"] = num(fl(flat, "test_ndcg_at_10"), 4)
        out[f"{k}_flat_hr10"] = pct(fl(flat, "test_relevance_recall_at_10"))
        raw[f"{k}_flat_ms"] = fl(flat, "test_latency_mean_ms")
        # выбранные на ANN-validation конфигурации
        for s in (r for r in sel if r["model"] == model):
            t = {"0.9": "90", "0.95": "95", "0.99": "99"}[s["target_validation_filtered_ann_recall_at_10"]]
            p = f"{k}_sel{t}"
            out[p + "_label"] = s["label"] + (f", efSearch={int(float(s['efSearch']))}" if s["efSearch"] else "") + \
                (f", nprobe={int(float(s['nprobe']))}" if s["nprobe"] else "")
            out[p + "_short"] = s["label"].replace(" M=", " M") + (f", ef{int(float(s['efSearch']))}" if s["efSearch"] else "") + \
                (f", nprobe {int(float(s['nprobe']))}" if s["nprobe"] else "")
            out[p + "_family"] = {"hnsw": "HNSW", "ivfflat": "IVF-Flat", "ivfpq": "IVF-PQ", "flat": "точный"}[s["family"]]
            raw[p + "_family"] = s["family"]
            out[p + "_recall"] = pct(fl(s, "test_filtered_ann_recall_at_10"))
            out[p + "_ms"] = num(fl(s, "test_latency_mean_ms"), 2)
            out[p + "_speedup"] = num(fl(s, "speedup_vs_flat"), 1)
            out[p + "_mib"] = num(fl(s, "total_storage_MiB"), 1)
            out[p + "_ndcg"] = num(fl(s, "test_ndcg_at_10"), 4)
            out[p + "_hr10"] = pct(fl(s, "test_relevance_recall_at_10"))
            out[p + "_dndcg"] = signed(fl(s, "ndcg10_delta"), 4)
            out[p + "_dndcg_lo"] = signed(fl(s, "ndcg10_ci95_low"), 4)
            out[p + "_dndcg_hi"] = signed(fl(s, "ndcg10_ci95_high"), 4)
            out[p + "_dndcg5"] = signed(fl(s, "ndcg10_delta"), 5)
            out[p + "_dndcg_lo5"] = signed(fl(s, "ndcg10_ci95_low"), 5)
            out[p + "_dndcg_hi5"] = signed(fl(s, "ndcg10_ci95_high"), 5)
            out[p + "_dndcg_rel"] = signed(100 * fl(s, "ndcg10_delta") / fl(flat, "test_ndcg_at_10"), 1) + "%"
            raw[p + "_speedup"] = fl(s, "speedup_vs_flat")
            # точность индекса по квартилям длины истории
            import numpy as np
            seen_q = np.load(root / model / "splits.npz")["seen_counts"]
            rq = np.load(root / model / f"{s['config']}.npz")["filtered_ann_recall10"]
            qb = np.digitize(seen_q, np.quantile(seen_q, [0.25, 0.5, 0.75]))
            out[p + "_recall_q1"] = pct(rq[qb == 0].mean())
            out[p + "_recall_q4"] = pct(rq[qb == 3].mean())
            raw[p + "_ci_has_zero"] = fl(s, "ndcg10_ci95_low") <= 0 <= fl(s, "ndcg10_ci95_high")
        # raw против filtered: самая «дешёвая» HNSW-настройка
        h = next(r for r in rows if r["config"] == "hnsw_m32_efSearch16")
        out[f"{k}_hnsw16_raw"] = pct(fl(h, "test_ann_recall_at_10"))
        out[f"{k}_hnsw16_filt"] = pct(fl(h, "test_filtered_ann_recall_at_10"))
        # PQ при полном просмотре кластеров
        pq = [r for r in rows if r["family"] == "ivfpq" and r["nprobe"] and int(float(r["nprobe"])) == 256]
        nore = [r for r in pq if r["rerank"] == "False"]
        rer = [r for r in pq if r["rerank"] == "True"]
        rec = sorted(fl(r, "test_filtered_ann_recall_at_10") for r in nore)
        comp = sorted(fl(flat, "index_MiB") / fl(r, "index_MiB") for r in nore)
        out[f"{k}_pq_recall_lo"], out[f"{k}_pq_recall_hi"] = pct(rec[0]), pct(rec[-1])
        out[f"{k}_pq_recall_lo_n"], out[f"{k}_pq_recall_hi_n"] = num(100 * rec[0], 0), num(100 * rec[-1], 0)
        out[f"{k}_pq_comp_lo"], out[f"{k}_pq_comp_hi"] = num(comp[0], 0), num(comp[-1], 0)
        best_rer = max(rer, key=lambda r: fl(r, "test_filtered_ann_recall_at_10"))
        out[f"{k}_pqrr_recall"] = pct(fl(best_rer, "test_filtered_ann_recall_at_10"))
        out[f"{k}_pqrr_mib"] = num(fl(best_rer, "total_storage_MiB"), 1)
        out[f"{k}_pq_m"] = "/".join(sorted({str(int(float(r["m"]))) for r in nore}, key=int))
        # нормы векторов
        for r in (r for r in norms if r["model"] == model):
            w = "item" if r["vectors"] == "embeddings" else "query"
            out[f"{k}_{w}_norm_min"] = num(fl(r, "norm_min"), 2)
            out[f"{k}_{w}_norm_max"] = num(fl(r, "norm_max"), 2)
            out[f"{k}_{w}_norm_p05"] = num(fl(r, "norm_p05"), 2)
            out[f"{k}_{w}_norm_p95"] = num(fl(r, "norm_p95"), 2)
        # время поиска и длина истории (запрос просит 100 + |seen| кандидатов)
        import numpy as np
        sp_ = np.load(root / model / "splits.npz")
        seen_all = sp_["seen_counts"]
        tr = sp_["timing_rows"]
        out[f"{k}_seen_median"] = num(np.median(seen_all), 0)
        out[f"{k}_seen_p90"] = num(np.percentile(seen_all, 90), 0)
        cors = []
        for cfg in ["flat"] + [r["config"] for r in sel if r["model"] == model]:
            lat = np.load(root / model / f"{cfg}.npz")["latency_ms"].mean(0)
            cors.append(np.corrcoef(seen_all[tr], lat)[0, 1])
            if cfg == "flat":
                short = seen_all[tr] <= np.median(seen_all[tr])
                out[f"{k}_flat_ms_short"] = num(lat[short].mean(), 2)
                out[f"{k}_flat_ms_long"] = num(lat[~short].mean(), 2)
                out[f"{k}_flat_long_ratio"] = num(lat[~short].mean() / lat[short].mean(), 1)
        out[f"{k}_seen_corr_min"] = num(min(cors), 2)
        # GPU: точный поиск
        g = root / f"gpu_{model}" / "results.json"
        if g.exists():
            gd = json.loads(g.read_text())
            cases = {(c["batch_size_requested"], c["mode"]): c for c in gd["cases"]}
            out[f"{k}_gpu_b1_ms"] = num(cases[(1, "transfer_inclusive")]["batch_wall_ms"]["mean"], 2)
            out[f"{k}_gpu_b32_qps"] = num(cases[(32, "transfer_inclusive")]["qps_median"], 0)
            out[f"{k}_gpu_b128_qps"] = num(cases[(128, "transfer_inclusive")]["qps_median"], 0)
            fq = gd["full_cohort_quality"]
            out[f"{k}_gpu_same"] = "да" if fq["score_tolerant_membership_at_100"] == 1.0 and fq["seen_leaks"] == 0 else "нет"
    # PQ по обеим моделям: общий диапазон
    pq_all = [r for r in allc if r["family"] == "ivfpq" and r["nprobe"] and int(float(r["nprobe"])) == 256 and r["rerank"] == "False"]
    flats = {r["model"]: r for r in allc if r["config"] == "flat"}
    comp = [fl(flats[r["model"]], "index_MiB") / fl(r, "index_MiB") for r in pq_all]
    rec = [fl(r, "test_filtered_ann_recall_at_10") for r in pq_all]
    out["pq_comp_lo"], out["pq_comp_hi"] = num(min(comp), 0), num(max(comp), 0)
    out["pq_recall_lo_n"], out["pq_recall_hi_n"] = num(100 * min(rec), 0), num(100 * max(rec), 0)
    # общие
    m = json.loads((root / "sasrec4" / "metadata.json").read_text())
    import numpy as np
    sp = np.load(root / "sasrec4" / "splits.npz")
    out["ml_n_annval"] = num(int((sp["split"] == "validation").sum()), 0)
    out["ml_n_test"] = num(int((sp["split"] == "test").sum()), 0)
    out["ml_threads"] = str(m["arguments"]["threads"])
    out["faiss_version"] = m["faiss"]
    out["ml_timing_n"] = num(2 * m["arguments"]["timing_per_split"], 0)
    out["ml_repeats"] = str(m["arguments"]["repeats"])
    for model, k in KEY.items():
        man = json.loads((root / model / "manifest.json").read_text())
        sel_ = man["model_selection"]
        tc = man["training_config"]
        out[f"{k}_best_epoch"] = str(sel_["best_epoch"])
        out[f"{k}_train_min"] = num(sel_["training_seconds"] / 60, 1)
        out[f"{k}_stop"] = {"early_stopping": "ранняя остановка", "training_time_budget": "лимит времени",
                            "max_epochs": "лимит эпох"}[sel_["stop_reason"]]
        out[f"{k}_neg"] = str(tc["negatives"])
        out[f"{k}_lr"] = num(tc["learning_rate"], 3)
    if (root / "models" / "model_sizes.csv").exists():
        sizes = {r["model"]: int(r["parameters"]) for r in read_csv(root / "models" / "model_sizes.csv")}
        n_sas, n_mf = sizes["SASRec-4"], sizes["Two-tower large"]
    else:
        # В выгрузке GTS нет model_sizes.csv. BPR-MF: parameter_count из manifest. SASRec: две таблицы фильмов
        # (n + 2) × d плюс 345 344 параметра блоков и позиций — сверено со старой выгрузкой (14 322 432 при n = 54 596).
        n_mf = json.loads((root / "twotower_large" / "manifest.json").read_text())["parameter_count"]
        msas = json.loads((root / "sasrec4" / "metadata.json").read_text())
        n_sas = 2 * (msas["n"] + 2) * msas["d"] + 345_344
    out["sas_params"] = num(n_sas / 1e6, 1) + " млн"
    out["mf_params"] = num(n_mf / 1e6, 1) + " млн"
    out["ml_nlist"] = str(m["actual_nlist"])
    # качество моделей
    q = read_csv(root / "models" / "model_quality.csv")
    order = ["Popularity", "DecayPop", "ALS", "BPR-MF-128", "BPR-MF", "SASRec-2", "SASRec"]
    rows = []
    for r in q:
        if r["split"] != "test" or r["model"] not in QUALITY_NAMES:
            continue
        name = QUALITY_NAMES[r["model"]]
        rows.append({"name": name, "r10": float(r["recall_at_10"]), "r100": float(r["recall_at_100"]),
                     "ndcg": float(r["ndcg_at_10"]), "n": int(r["n_queries"])})
    rows.sort(key=lambda r: order.index(r["name"]))
    raw["quality"] = rows
    by = {r["name"]: r for r in rows}
    for name, k in [("Popularity", "pop"), ("ALS", "als"), ("BPR-MF", "mf"), ("SASRec", "sas"), ("DecayPop", "dpop")]:
        if name in by:
            out[f"q_{k}_r10"] = pct(by[name]["r10"])
            out[f"q_{k}_r100"] = pct(by[name]["r100"])
            out[f"q_{k}_ndcg"] = num(by[name]["ndcg"], 4)
    out["q_sas_vs_pop"] = num(by["SASRec"]["r10"] / by["Popularity"]["r10"], 1)
    out["q_n_test"] = num(by["SASRec"]["n"], 0)


def esci_numbers(root, out, raw):
    root = Path(root)
    a = read_csv(root / "esci" / "analysis" / "all_configurations.csv")
    by = {r["config"]: r for r in a}
    flat = by["flat"]
    meta = json.loads((root / "esci" / "metadata.json").read_text()) if (root / "esci" / "metadata.json").exists() else {}
    out["es_items"] = num(meta.get("n", 164900), 0)
    out["es_dim"] = str(meta.get("d", 384))
    out["es_n_test"] = num(int(fl(flat, "test_n_queries")), 0)
    out["es_flat_ms"] = num(fl(flat, "test_latency_mean_ms"), 1)
    out["es_flat_ndcg"] = num(fl(flat, "test_ndcg_at_10"), 4)
    out["es_flat_mib"] = num(fl(flat, "index_MiB"), 0)
    sel = {r["target_validation_recall_at_10"]: r for r in read_csv(root / "esci" / "analysis" / "selected_configurations.csv")}
    s = sel["0.95"]
    out["es_sel95_label"] = f"{s['label']}, efSearch={int(float(s['efSearch']))}"
    out["es_sel95_recall"] = pct(fl(s, "test_ann_recall_at_10"))
    out["es_sel95_ms"] = num(fl(s, "test_latency_mean_ms"), 2)
    out["es_sel95_speedup"] = num(fl(s, "speedup_vs_flat_singleton"), 1)
    out["es_sel95_dndcg"] = signed(fl(s, "ndcg10_delta"), 4)
    out["es_sel95_dndcg_lo"] = signed(fl(s, "ndcg10_ci95_low"), 4)
    out["es_sel95_dndcg_hi"] = signed(fl(s, "ndcg10_ci95_high"), 4)
    out["es_sel95_dndcg_rel"] = signed(100 * fl(s, "ndcg10_delta") / fl(flat, "test_ndcg_at_10"), 1) + "%"
    out["es_sel99"] = sel["0.99"]["label"]
    for m in (24, 48):
        r = by[f"ivfpq_m{m}_nprobe256_rerankFalse"]
        out[f"es_pq{m}_recall"] = pct(fl(r, "test_ann_recall_at_10"))
        out[f"es_pq{m}_comp"] = num(fl(flat, "index_MiB") / fl(r, "index_MiB"), 1)
    rr = {r["config"]: r for r in read_csv(root / "rerank" / "summary.csv")}
    l100, l1000 = rr["ivfpq_m48_nprobe256_rerankL100"], rr["ivfpq_m48_nprobe256_rerankL1000"]
    out["es_rr100_recall"] = pct(fl(l100, "ann_recall_at_10"))
    out["es_rr1000_recall"] = pct(fl(l1000, "ann_recall_at_10"))
    out["es_rr1000_ndcg"] = num(fl(l1000, "ndcg_at_10"), 4)
    out["es_rr1000_mib"] = num(fl(l1000, "total_storage_MiB"), 0)
    pq = read_csv(root / "rerank" / "paired_quality_vs_flat.csv")
    d = next(r for r in pq if r["config"] == "ivfpq_m48_nprobe256_rerankL1000" and r["metric"] == "ndcg10")
    out["es_rr1000_dndcg"] = signed(fl(d, "delta"), 4)
    out["es_rr1000_dndcg_lo"] = signed(fl(d, "ci95_low"), 4)
    out["es_rr1000_dndcg_hi"] = signed(fl(d, "ci95_high"), 4)
    g = json.loads((root / "gpu_exact" / "results.json").read_text())
    cases = {(c["batch_size"], c["mode"]): c for c in g["cases"]}
    out["es_gpu_b1_ms"] = num(cases[(1, "transfer_inclusive")]["batch_wall_ms"]["mean"], 2)
    out["es_gpu_b128_qps"] = num(cases[(128, "transfer_inclusive")]["qps_median"], 0)


MONTHS = ["января", "февраля", "марта", "апреля", "мая", "июня", "июля", "августа", "сентября", "октября",
          "ноября", "декабря"]


def dataset_numbers(audit_path, protocol, out, raw_audit=None):
    a = json.loads(Path(audit_path).read_text())
    if protocol == "gts":
        from datetime import datetime, timezone
        sc = a["selected_cutoff"]
        r0 = json.loads(Path(raw_audit).read_text()) if raw_audit else {}
        out["ds_users"] = num(sc["training_users"], 0)
        out["ds_items"] = num(sc["training_items"], 0)
        out["ds_train"] = num(sc["training_positive_interactions"] / 1e6, 1) + " млн"
        out["ds_raw_ratings"] = num(a["raw_ratings"] / 1e6, 1) + " млн"
        out["ds_raw_users"] = num(sc["raw_users"], 0)
        out["ds_raw_items"] = num(r0.get("raw_items", 0), 0)
        d = datetime.fromtimestamp(sc["cutoff_timestamp"], tz=timezone.utc)
        out["ds_cutoff"] = f"{d.day} {MONTHS[d.month - 1]} {d.year}"
        out["ds_cutoff_q"] = num(100 * sc["positive_timestamp_quantile"], 0) + "%"
        out["ds_eligible"] = num(sc["eligible_users"], 0)
        out["ds_post_users"] = num(sc["post_cut_warm_positive_users"], 0)
        out["ds_new_users_excl"] = num(sc["excluded_post_users_under3_train_positives"], 0)
        cc = a.get("cold_context_omitted", {})
        out["ds_cold_ctx_events"] = num(cc.get("positive_events", 0), 0)
        out["ds_cold_ctx_queries"] = num(cc.get("queries_with_cold_positive_context", 0), 0)
    else:
        out["ds_users"] = num(a["retained_users"], 0)
        out["ds_items"] = num(a["catalog_items_train_only"], 0)
        out["ds_train"] = num(a["training_positive_interactions"] / 1e6, 1) + " млн"
        out["ds_raw_ratings"] = num(a["raw_ratings"] / 1e6, 1) + " млн"
        out["ds_raw_users"] = num(a["raw_users"], 0)
        out["ds_raw_items"] = num(a["raw_items"], 0)
    out["protocol"] = protocol
    out["draft_banner"] = ("> **Черновик.** Числа по MovieLens посчитаны на первой версии разбиения (leave-one-out) "
                           "и будут заменены результатами на глобальном временном сплите.\n") if protocol == "loo" else ""
    out["protocol_name"] = {"loo": "leave-one-out (черновик)", "gts": "глобальный временной сплит"}[protocol]
    out["cmp_section"] = ("Сравнение результатов первой версии разбиения (leave-one-out) и глобального сплита "
                          "будет добавлено после пересчёта.") if protocol == "loo" else ""
    if protocol == "gts":
        out["split_line"] = (f"Один порог по времени для всех — {out['ds_cutoff']}: обучение строго до порога, "
                             "таргет — последний положительный фильм пользователя после порога")
    else:
        out["ds_cutoff"] = "—"
        out["split_line"] = "Черновик: тест — последнее событие каждого пользователя (leave-one-out). Переделываем на глобальный сплит"


def comparison_numbers(gts_root, loo_root, out):
    """Раздел отчёта «leave-one-out против глобального сплита» — таблицы из выгрузки GTS."""
    gts_root, loo_root = Path(gts_root), Path(loo_root)
    q = read_csv(gts_root / "gts_quality_comparison.csv")
    names = {"SASRec-4": "SASRec", "Two-tower large": "BPR-MF", "ALS": "ALS", "Popularity": "Popularity",
             "DecayPop": "DecayPop"}
    by = {}
    for r in q:
        by.setdefault(r["model"], {})[r["metric"]] = r
    lines = ["| Модель | nDCG@10, leave-one-out | nDCG@10, глобальный сплит | HitRate@10, leave-one-out → глобальный |",
             "|---|---:|---:|---:|"]
    for m in ["SASRec-4", "DecayPop", "ALS", "Two-tower large", "Popularity"]:
        if m not in by:
            continue
        nd, r10 = by[m]["ndcg_at_10"], by[m]["recall_at_10"]
        old_nd = num(float(nd["old"]), 4) if nd["old_measured"] == "True" else "—"
        old_r = pct(float(r10["old"])) if r10["old_measured"] == "True" else "—"
        lines.append(f"| {names[m]} | {old_nd} | {num(float(nd['gts']), 4)} | {old_r} → {pct(float(r10['gts']))} |")
    a = read_csv(gts_root / "gts_selected_ann_comparison.csv")
    lab = {"hnsw": "HNSW", "ivfflat": "IVF-Flat", "ivfpq": "IVF-PQ", "flat": "точный"}
    lines2 = ["| Модель, порог 95% | Индекс | Ускорение | ANN Recall@10 |", "|---|---|---:|---:|"]
    for m in ["SASRec-4", "Two-tower large"]:
        old = next(r for r in a if r["protocol"].startswith("old") and r["model"] == m and r["validation_fidelity_target"] == "0.95")
        new = next(r for r in a if not r["protocol"].startswith("old") and r["model"] == m and r["validation_fidelity_target"] == "0.95")
        lines2.append(f"| {names[m]} | {lab[old['family']]} → {lab[new['family']]} | {num(float(old['speedup_vs_own_flat']), 1)}× → "
                      f"{num(float(new['speedup_vs_own_flat']), 1)}× | {pct(float(old['test_filtered_ann_recall10']))} → "
                      f"{pct(float(new['test_filtered_ann_recall10']))} |")
    out["cmp_quality_table"] = "\n".join(lines)
    out["cmp_ann_table"] = "\n".join(lines2)
    out["loo_seen_mean"] = num(json.loads((loo_root / "sasrec4" / "metadata.json").read_text())["seen_count_mean"], 0)
    sas = by["SASRec-4"]["ndcg_at_10"]
    out["cmp_sas_dndcg"] = signed(float(sas["delta_new_minus_old"]), 4)
    out["cmp_sas_dndcg_lo"] = signed(float(sas["unpaired_ci95_low"]), 4)
    out["cmp_sas_dndcg_hi"] = signed(float(sas["unpaired_ci95_high"]), 4)


def leak_numbers(split_npz, records_json, ml_loo_root, out):
    """Сколько «будущего» в обучении при leave-one-out (первая версия протокола)."""
    import numpy as np
    z = np.load(split_npz)
    it, ts = z["item_indices"], z["timestamps"]
    test = json.loads(Path(records_json).read_text())["test"]
    qt = np.array([r["timestamp"] for r in test])
    tsort = np.sort(ts)
    later = 1 - np.searchsorted(tsort, qt, side="right") / len(ts)
    first = np.full(it.max() + 1, np.iinfo(np.int64).max)
    np.minimum.at(first, it, ts)
    fs = np.sort(first)
    fut_items = len(fs) - np.searchsorted(fs, qt, side="right")
    years = np.array([np.datetime64(int(t), "s").astype("datetime64[Y]").astype(int) + 1970 for t in qt])
    out["leak_year_min"], out["leak_year_max"] = str(years.min()), str(years.max())
    out["leak_year_med"] = str(int(np.median(years)))
    out["leak_later_mean"] = pct(later.mean(), 0)
    out["leak_future_items_med"] = num(np.median(fut_items), 0)
    out["leak_items"] = num(len(first), 0)
    tmap = {f"test:{r['raw_user']}": r["timestamp"] for r in test}
    for model, k in KEY.items():
        d = np.load(Path(ml_loo_root) / model / "flat.npz")
        m = d["split"] == "test"
        pred = d["predictions"][m][:, :10]
        q = np.array([tmap[x] for x in d["query_ids"][m]])
        out[f"leak_{k}_top10_future"] = pct((first[pred] > q[:, None]).mean(), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ml", required=True)
    ap.add_argument("--esci", required=True)
    ap.add_argument("--dataset-audit", required=True)
    ap.add_argument("--protocol", choices=["loo", "gts"], required=True)
    ap.add_argument("--out", default="analysis/numbers.json")
    ap.add_argument("--loo-split", help="training_split.npz первой версии (leave-one-out)")
    ap.add_argument("--loo-records", help="query_records.json первой версии")
    ap.add_argument("--loo-ml", help="results/final первой версии")
    ap.add_argument("--raw-audit", help="dataset_audit первой версии: общие числа исходного датасета")
    args = ap.parse_args()
    out, raw = {}, {}
    dataset_numbers(args.dataset_audit, args.protocol, out, args.raw_audit)
    ml_numbers(args.ml, out, raw)
    esci_numbers(args.esci, out, raw)
    if args.loo_split:
        leak_numbers(args.loo_split, args.loo_records, args.loo_ml, out)
    elif Path(args.out).exists():  # без данных первой версии берём сохранённые числа об утечке
        prev = json.loads(Path(args.out).read_text())["values"]
        out.update({k: v for k, v in prev.items() if k.startswith("leak_")})
    if args.protocol == "gts":
        comparison_numbers(args.ml, args.loo_ml, out)
    res = {"values": out, "raw": raw, "sources": {"ml": args.ml, "esci": args.esci, "dataset_audit": args.dataset_audit}}
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n")
    for k, v in out.items():
        print(f"{k:28s} {v}")


if __name__ == "__main__":
    main()

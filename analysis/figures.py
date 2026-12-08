#!/usr/bin/env python3
"""Рисунки для слайдов (тёмная тема, SVG) и отчёта (светлая тема, PDF) из одних и тех же результатов.

  python analysis/figures.py --theme dark  --out slides/figs  [пути к результатам]
  python analysis/figures.py --theme light --out report/figs [пути к результатам]
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
MODELS = [("sasrec4", "SASRec"), ("twotower_large", "BPR-MF")]


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def f(r, k):
    v = r.get(k, "")
    return float(v) if v not in ("", None) else None


def comma(v, d=0):
    return f"{v:.{d}f}".replace(".", ",").replace("-", "−")


# ── темы ──────────────────────────────────────────────────────────────────────────────
class Theme:
    pass


def dark_theme(out):
    sys.path.insert(0, str(PROJECT / "slides"))
    import figstyle as fs
    fs.FIGS = Path(out)
    t = Theme()
    t.plt = fs.plt
    t.C = dict(fs.C)
    t.text, t.muted, t.grid = fs.C["text"], fs.C["muted"], fs.C["line"]
    t.exact = fs.C["cream"]
    t.new = fs.new
    t.save = lambda fig, name: fs.save(fig, name)
    t.mono = fs.MONO
    t.ext = "svg"
    return t


def light_theme(out):
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    tl = Path.home() / "texlive/2026/texmf-dist/fonts/opentype/public/stix2-otf"
    for name in ["STIXTwoText-Regular.otf", "STIXTwoText-SemiBold.otf", "STIXTwoText-Italic.otf"]:
        p = tl / name
        if p.exists():
            font_manager.fontManager.addfont(str(p))
    C = {"pink": "#B83A62", "blue": "#3C6E9F", "green": "#4F8A5B", "gold": "#A07C2C", "cream": "#222222",
         "dim": "#A39A9A", "muted": "#5E5555", "text": "#1E1A1B", "line": "#E4DEDC", "subtle": "#8A8080"}
    mpl.rcParams.update({
        "font.family": ["STIX Two Text", "DejaVu Serif"], "font.size": 10, "pdf.fonttype": 42,
        "mathtext.fontset": "stix",
        "axes.edgecolor": "#8A8080", "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": C["line"], "grid.linewidth": 0.7, "axes.axisbelow": True,
        "axes.labelcolor": C["muted"], "xtick.color": C["muted"], "ytick.color": C["muted"],
        "xtick.major.size": 0, "ytick.major.size": 0, "axes.titlesize": 11, "axes.titleweight": "semibold",
        "axes.titlelocation": "left", "lines.linewidth": 1.8, "lines.markersize": 5, "legend.frameon": False,
        "text.color": C["text"],
    })
    t = Theme()
    t.plt = plt
    t.C = C
    t.text, t.muted, t.grid = C["text"], C["muted"], C["line"]
    t.exact = "#222222"
    t.mono = "DejaVu Sans Mono"
    t.ext = "pdf"

    def new(w=6.4, h=4.0, nrows=1, ncols=1, **kw):
        # слайдовые размеры (дюймы при 72 dpi) переводим в размеры страницы отчёта
        fig, ax = plt.subplots(nrows, ncols, figsize=(w * 0.62, h * 0.62), **kw)
        return fig, ax

    def save(fig, name):
        from matplotlib.ticker import FuncFormatter, ScalarFormatter
        for a in fig.axes:
            for axis in (a.xaxis, a.yaxis):
                if type(axis.get_major_formatter()) is ScalarFormatter:
                    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",").replace("-", "−")))
        Path(out).mkdir(parents=True, exist_ok=True)
        fig.tight_layout(pad=0.4)
        fig.savefig(Path(out) / f"{name}.pdf", bbox_inches="tight", pad_inches=0.05)
        fig.savefig(Path(out) / f"{name}.png", bbox_inches="tight", pad_inches=0.05, dpi=200)
        plt.close(fig)
    t.new, t.save = new, save
    return t


# ── данные ────────────────────────────────────────────────────────────────────────────
def configs(ml_root, model):
    rows = [r for r in read_csv(Path(ml_root) / "analysis" / "all_configurations.csv") if r["model"] == model]
    return rows


def series(rows):
    """Кривые точность–время по семействам; PQ — только самый длинный код, с пересчётом и без."""
    flat = next(r for r in rows if r["family"] == "flat")
    out = {"flat": flat}
    for m in (16, 32):
        out[f"hnsw{m}"] = sorted([r for r in rows if r["family"] == "hnsw" and int(float(r["m"])) == m],
                                 key=lambda r: f(r, "efSearch"))
    out["ivfflat"] = sorted([r for r in rows if r["family"] == "ivfflat"], key=lambda r: f(r, "nprobe"))
    pq = [r for r in rows if r["family"] == "ivfpq"]
    mmax = max(int(float(r["m"])) for r in pq)
    out["pq_m"] = mmax
    out["pq"] = sorted([r for r in pq if int(float(r["m"])) == mmax and r["rerank"] == "False"], key=lambda r: f(r, "nprobe"))
    out["pqrr"] = sorted([r for r in pq if int(float(r["m"])) == mmax and r["rerank"] == "True"], key=lambda r: f(r, "nprobe"))
    return out


# ── рисунки ───────────────────────────────────────────────────────────────────────────
def logx(ax, ticks):
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, NullLocator
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_formatter(NullFormatter())


def endlabel(ax, x, y, text, color, dx=6, dy=0, ha="left"):
    ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", color=color,
                fontsize=ax.xaxis.label.get_size() * 0.95, va="center", ha=ha, fontweight="semibold")


def fig_pareto(t, ml_root):
    C = t.C
    big = t.ext == "svg"
    fig, axes = t.new(11.2, 4.9, 1, 2, sharey=True)
    for i, (ax, (model, title)) in enumerate(zip(axes, MODELS)):
        s = series(configs(ml_root, model))
        x = lambda rs: [f(r, "test_latency_mean_ms") for r in rs]
        y = lambda rs: [100 * f(r, "test_filtered_ann_recall_at_10") for r in rs]
        lines = [("hnsw16", "HNSW", C["pink"], "o"), ("ivfflat", "IVF-Flat", C["blue"], "s"),
                 ("pq", "IVF-PQ", C["green"], "^"), ("pqrr", "IVF-PQ + пересчёт", C["gold"], "D")]
        for key, lab, col, mk in lines:
            rs = s[key]
            ax.plot(x(rs), y(rs), color=col, marker=mk, lw=2.4 if big else 1.4, ms=7 if big else 3.5, label=lab)
        fl = s["flat"]
        ax.plot([f(fl, "test_latency_mean_ms")], [100], marker="*", ms=22 if big else 10, color=t.exact, lw=0, label="точный")
        ax.axhline(95, color=C["muted"], lw=1.2, ls=(0, (4, 4)), zorder=0)
        ax.set_title(title)
        ax.set_xlabel("время на запрос, мс")
        ax.set_ylim(0, 104)
        ax.set_xlim(0.12, 8)
        logx(ax, [0.2, 0.5, 1, 2, 5])
        if i == 1:
            leg = ax.legend(loc="lower right", handlelength=1.4, borderaxespad=0.2)
            for txt, line in zip(leg.get_texts(), leg.get_lines()):
                txt.set_color(line.get_color())
    axes[0].set_ylabel("ANN Recall@10, %")
    t.save(fig, "pareto")


def fig_ndcg_vs_recall(t, ml_root):
    C = t.C
    fig, ax = t.new(10.6, 4.6) if t.ext == "svg" else t.new(6.4, 5.0)  # в отчёте — рядом с raw_vs_filtered
    cols = {"sasrec4": C["pink"], "twotower_large": C["blue"]}
    for model, title in MODELS:
        rows = configs(ml_root, model)
        flat = next(r for r in rows if r["family"] == "flat")
        xs = [100 * f(r, "test_filtered_ann_recall_at_10") for r in rows if r["family"] != "flat"]
        ys = [100 * f(r, "test_ndcg_at_10") / f(flat, "test_ndcg_at_10") for r in rows if r["family"] != "flat"]
        ax.scatter(xs, ys, s=70 if t.ext == "svg" else 14, color=cols[model], alpha=0.9, label=title, zorder=3)
    ax.axhline(100, color=C["muted"], lw=1.2, ls=(0, (4, 4)), zorder=1)
    ax.set_xlabel("ANN Recall@10: доля точного top-10, найденная индексом, %" if t.ext == "svg" else "ANN Recall@10, %")
    ax.set_ylabel("nDCG@10, % от точного поиска")
    ax.set_xlim(20, 101)
    ax.set_ylim(40, 106)
    ax.legend(loc="lower right", handletextpad=0.2, labelcolor=[cols[m] for m, _ in MODELS])
    t.save(fig, "ndcg_vs_recall")


def fig_raw_vs_filtered(t, ml_root):
    C = t.C
    fig, ax = t.new(6.4, 5.0)
    cols = {"sasrec4": C["pink"], "twotower_large": C["blue"]}
    for model, title in MODELS:
        rows = [r for r in configs(ml_root, model) if r["family"] in ("hnsw", "ivfflat") and f(r, "test_ann_recall_at_10") > 0.75]
        ax.scatter([100 * f(r, "test_ann_recall_at_10") for r in rows],
                   [100 * f(r, "test_filtered_ann_recall_at_10") for r in rows],
                   s=70 if t.ext == "svg" else 14, color=cols[model], label=title, zorder=3)
    allr = [r for model, _ in MODELS for r in configs(ml_root, model) if r["family"] in ("hnsw", "ivfflat")]
    lo = min(100 * min(f(r, "test_ann_recall_at_10"), f(r, "test_filtered_ann_recall_at_10")) for r in allr if f(r, "test_ann_recall_at_10") > 0.75)
    lo = 5 * int(lo // 5)
    ax.plot([lo, 100], [lo, 100], color=C["muted"], lw=1.2, ls=(0, (4, 4)), zorder=1)
    ax.set_xlim(lo, 100.8)
    ax.set_ylim(lo, 100.8)
    ax.set_xlabel("до фильтра, %")
    ax.set_ylabel("после фильтра, %")
    ax.legend(loc="upper left", handletextpad=0.2, labelcolor=[cols[m] for m, _ in MODELS])
    t.save(fig, "raw_vs_filtered")


def fig_storage(t, ml_root):
    C = t.C
    fig, axes = t.new(11.2, 4.6, 1, 2, sharey=True)
    for ax, (model, title) in zip(axes, MODELS):
        rows = configs(ml_root, model)
        best = {}
        for r in rows:  # для каждого индекса — лучшая точность
            key = (r["family"], r["m"], r["rerank"])
            if key not in best or f(r, "test_filtered_ann_recall_at_10") > f(best[key], "test_filtered_ann_recall_at_10"):
                best[key] = r
        groups = [("flat", "точный", t.exact, "*"), ("hnsw", "HNSW", C["pink"], "o"), ("ivfflat", "IVF-Flat", C["blue"], "s")]
        for fam, lab, col, mk in groups:
            pts = [r for k, r in best.items() if k[0] == fam]
            ax.scatter([f(r, "total_storage_MiB") for r in pts], [100 * f(r, "test_filtered_ann_recall_at_10") for r in pts],
                       s=(260 if mk == "*" else 90) if t.ext == "svg" else (60 if mk == "*" else 18), color=col, marker=mk, zorder=3)
        pq = [r for k, r in best.items() if k[0] == "ivfpq" and k[2] == "False"]
        rr = [r for k, r in best.items() if k[0] == "ivfpq" and k[2] == "True"]
        ax.scatter([f(r, "total_storage_MiB") for r in pq], [100 * f(r, "test_filtered_ann_recall_at_10") for r in pq],
                   s=90 if t.ext == "svg" else 18, color=C["green"], marker="^", zorder=3)
        ax.scatter([f(r, "total_storage_MiB") for r in rr], [100 * f(r, "test_filtered_ann_recall_at_10") for r in rr],
                   s=90 if t.ext == "svg" else 18, color=C["gold"], marker="D", zorder=3)
        for a, b in zip(sorted(pq, key=lambda r: r["m"]), sorted(rr, key=lambda r: r["m"])):
            ax.annotate("", xy=(f(b, "total_storage_MiB"), 100 * f(b, "test_filtered_ann_recall_at_10")),
                        xytext=(f(a, "total_storage_MiB"), 100 * f(a, "test_filtered_ann_recall_at_10")),
                        arrowprops=dict(arrowstyle="->", color=C["gold"], lw=1.4, alpha=0.8, shrinkA=6, shrinkB=6))
        logx(ax, [1, 3, 10, 30, 100])
        ax.set_title(title)
        ax.set_xlabel("размер индекса, МиБ")
        ax.set_ylim(0, 105)
        lo = min(f(r, "total_storage_MiB") for r in pq)
        ax.set_xlim(lo * 0.6, 140)
        p = min(pq, key=lambda r: f(r, "total_storage_MiB"))
        endlabel(ax, f(p, "total_storage_MiB"), 100 * f(p, "test_filtered_ann_recall_at_10"), "IVF-PQ", C["green"], dx=0, dy=-22, ha="center")
        q = max(rr, key=lambda r: f(r, "test_filtered_ann_recall_at_10"))
        endlabel(ax, f(q, "total_storage_MiB"), 100 * f(q, "test_filtered_ann_recall_at_10"), "+ пересчёт", C["gold"], dx=-10, dy=-24, ha="right")
    axes[0].set_ylabel("лучший ANN Recall@10, %")
    t.save(fig, "storage")


def fig_quality(t, numbers):
    C = t.C
    rows = numbers["raw"]["quality"]
    keep = [r for r in rows if r["name"] in ("Popularity", "DecayPop", "ALS", "BPR-MF", "SASRec")]
    fig, ax = t.new(6.4, 5.0)
    ys = np.arange(len(keep))
    cols = [C["dim"] if r["name"] in ("Popularity", "DecayPop", "ALS") else
            (C["blue"] if r["name"] == "BPR-MF" else C["pink"]) for r in keep]
    vals = [100 * r["r10"] for r in keep]
    ax.barh(ys, vals, color=cols, height=0.62)
    for y, v in zip(ys, vals):
        ax.text(v + 0.4, y, comma(v, 1) + "%", va="center", color=t.text, fontsize=ax.xaxis.label.get_size())
    ax.set_yticks(ys)
    ax.set_yticklabels([r["name"] for r in keep])
    ax.set_xlabel("HitRate@10 на тесте, %")
    ax.set_xlim(0, max(vals) * 1.22)
    ax.grid(axis="y", visible=False)
    t.save(fig, "quality")


def fig_norms(t, emb_sas, emb_mf):
    C = t.C
    fig, axes = t.new(11.0, 4.4, 1, 2)
    for ax, (path, title, col, side) in zip(axes, [(emb_sas, "SASRec, векторы фильмов", C["pink"], "left"),
                                                  (emb_mf, "BPR-MF, векторы фильмов", C["blue"], "right")]):
        e = np.load(path)
        n = np.linalg.norm(e, axis=1)
        ax.hist(n, bins=60, color=col, alpha=0.9)
        ax.set_title(title)
        ax.set_xlabel("длина вектора ‖v‖")
        ax.set_yticks([])
        ax.grid(axis="y", visible=False)
        r = n.max() / n.min()
        ax.text(0.04 if side == "left" else 0.97, 0.88, f"max / min = {comma(r, 1)}", transform=ax.transAxes, ha=side, color=t.text,
                fontsize=ax.xaxis.label.get_size())
    t.save(fig, "norms")


def fig_esci(t, esci_root):
    C = t.C
    rows = read_csv(Path(esci_root) / "esci" / "analysis" / "all_configurations.csv")
    flat = next(r for r in rows if r["family"] == "flat")
    fig, ax = t.new(6.4, 5.0)
    hn = sorted([r for r in rows if r["family"] == "hnsw" and int(float(r["m"])) == 32], key=lambda r: f(r, "efSearch"))
    iv = sorted([r for r in rows if r["family"] == "ivfflat"], key=lambda r: f(r, "nprobe"))
    for rs, col, mk, lab in [(hn, C["pink"], "o", "HNSW"), (iv, C["blue"], "s", "IVF-Flat")]:
        ax.plot([f(r, "test_latency_mean_ms") for r in rs], [100 * f(r, "test_ndcg_at_10") / f(flat, "test_ndcg_at_10") for r in rs],
                color=col, marker=mk, lw=2.4 if t.ext == "svg" else 1.6, ms=7 if t.ext == "svg" else 4)
        r0 = rs[1] if lab == "IVF-Flat" else rs[0]
        endlabel(ax, f(r0, "test_latency_mean_ms"), 100 * f(r0, "test_ndcg_at_10") / f(flat, "test_ndcg_at_10"),
                 lab, col, dx=14, dy=-8 if lab == "IVF-Flat" else -20, ha="left")
    ax.plot([f(flat, "test_latency_mean_ms")], [100], marker="*", ms=20 if t.ext == "svg" else 11, color=t.exact, lw=0)
    endlabel(ax, f(flat, "test_latency_mean_ms"), 100, "точный", t.exact, dx=-10, dy=14, ha="right")
    ax.axhline(100, color=C["muted"], lw=1.2, ls=(0, (4, 4)), zorder=0)
    logx(ax, [0.2, 0.5, 1, 2, 5, 10])
    ax.set_xlabel("время на запрос, мс")
    ax.set_ylabel("nDCG@10, % от точного")
    t.save(fig, "esci")


def fig_latency_seen(t, ml_root):
    """Время на запрос против числа просмотренных: индекс просит 100 + |seen| кандидатов."""
    C = t.C
    big = t.ext == "svg"
    sel = read_csv(Path(ml_root) / "analysis" / "selected_configurations.csv")
    fig, axes = t.new(11.2, 4.6, 1, 2, sharey=True)
    lab = {"hnsw": "HNSW", "ivfflat": "IVF-Flat"}
    for i, (ax, (model, title)) in enumerate(zip(axes, MODELS)):
        sp = np.load(Path(ml_root) / model / "splits.npz")
        seen = sp["seen_counts"][sp["timing_rows"]]
        s95 = next(r for r in sel if r["model"] == model and r["target_validation_filtered_ann_recall_at_10"] == "0.95")
        for cfg, col, name in [("flat", t.exact, "точный"), (s95["config"], C["pink"], lab.get(s95["family"], s95["family"]) + ", 95%")]:
            lat = np.load(Path(ml_root) / model / f"{cfg}.npz")["latency_ms"].mean(0)
            ax.scatter(seen, lat, s=36 if big else 8, color=col, alpha=0.85, label=name, zorder=3)
        ax.set_xscale("log")
        logx(ax, [10, 30, 100, 300, 1000, 3000])
        ax.set_title(title)
        ax.set_xlabel("просмотрено фильмов до запроса")
        leg = ax.legend(loc="upper left", handletextpad=0.2, borderaxespad=0.2)
        for txt, h in zip(leg.get_texts(), leg.legend_handles):
            txt.set_color(h.get_facecolor()[0])
    axes[0].set_ylabel("время на запрос, мс")
    t.save(fig, "latency_seen")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--theme", choices=["dark", "light"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ml", required=True)
    ap.add_argument("--esci", required=True)
    ap.add_argument("--numbers", default=str(HERE / "numbers.json"))
    ap.add_argument("--emb-sas", help="векторы фильмов SASRec: только для рисунка норм")
    ap.add_argument("--emb-mf", help="векторы фильмов BPR-MF: только для рисунка норм")
    a = ap.parse_args()
    t = dark_theme(a.out) if a.theme == "dark" else light_theme(a.out)
    numbers = json.loads(Path(a.numbers).read_text())
    fig_pareto(t, a.ml)
    fig_ndcg_vs_recall(t, a.ml)
    fig_raw_vs_filtered(t, a.ml)
    fig_storage(t, a.ml)
    fig_quality(t, numbers)
    if a.emb_sas and a.emb_mf:
        fig_norms(t, a.emb_sas, a.emb_mf)
    fig_esci(t, a.esci)
    fig_latency_seen(t, a.ml)
    print("рисунки:", a.out)


if __name__ == "__main__":
    main()

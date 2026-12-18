"""I007's figures, from the JSON of analysis/i007_duplicates.py only (no run, no data, no test split).

    python analysis/i007_figures.py [--json reports/I007-.../data/i007_duplicates.json]

In reports/I007-uci-higgs-repeats-background-events-acro/figures/ (PNG and PDF):
  i007-where     a. share of the backgrounds that have a byte-identical row elsewhere in [0, 10.5M), per 100,000-row
                    window, with the 95% binomial band around the overall share; b. offsets between the two rows of
                    each pair against uniform placement of the copies.
  i007-auc-nodup a. val AUC on all rows minus without training twins at each model's kept checkpoint (dots: seeds);
                 b. AUC of the validation positives against training backgrounds seen 0-3 times per epoch, minus
                    against never-seen ones, and against the validation rows with one training twin, for the four main
                    models' kept checkpoints; c. all minus without twins against w x (AUC against training backgrounds
                    seen once per epoch minus never seen), every checkpoint read except the one-epoch runs.
  i007-features  a.-b. Kolmogorov-Smirnov distance per column between repeated and other backgrounds (validation rows;
                    all visible rows, one row per group against the backgrounds that appear once), with the 5% and
                    Bonferroni critical values; c. each column alone as a score (oriented to separate the positives
                    from the other backgrounds): AUC of the positives against the repeated backgrounds minus against
                    the others, with 95% intervals (DeLong), on both sets of rows.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from labmind import plots  # noqa: E402

REPORT = ROOT / "reports" / "I007-uci-higgs-repeats-background-events-acro"
JSON = REPORT / "data" / "i007_duplicates.json"
TRAIN_END, VISIBLE = 10_000_000, 10_500_000
MAIN = ("E003", "E022", "E028", "E029")
ORDER = ("E003", "E022", "E028", "E029", "E035", "E036", "E037", "E038", "E039")
COLOR = {"E003": plots.BASELINE_COLOR, **{k: plots.PALETTE[i] for i, k in enumerate(ORDER[1:])}}
GROUP_OF = {"baldi2014-dn-all-published": "E003", "i002-final": "E022", "i003-final": "E028",  # runs/<name>/...
            "i003-final-wd4e-2": "E029", "i006-control": "E035", "i006-wd8e-2": "E036", "i006-wd8e-2-hidden": "E037",
            "i006-wd8e-2-output": "E038", "i006-adamc-hidden": "E039"}


def where(d: dict, out: Path) -> dict:
    a = d["a"]
    win = a["windows"]
    bg, rep = np.array(win["backgrounds"], dtype=float), np.array(win["repeated"], dtype=float)
    p = win["share"]
    x = (np.arange(bg.size) + 0.5) * win["size"] / 1e6
    band = 1.96 * np.sqrt(p * (1 - p) / bg)
    off = a["offsets"]
    edges = np.array(off["hist_edges"], dtype=float)
    hist = np.array(off["hist"], dtype=float)
    cdf = 1.0 - (1.0 - np.clip(edges / VISIBLE, 0, 1)) ** 2
    expect = off["n"] * np.diff(cdf)
    with plots.style() as Figure:
        fig = Figure(figsize=(10.4, 3.7), layout="constrained")
        ax, bx = fig.subplots(1, 2)
        ax.fill_between(x, 100 * (p - band), 100 * (p + band), color=plots.BASELINE_COLOR, alpha=0.18, lw=0,
                        label="95% band, same share everywhere")
        ax.axhline(100 * p, color=plots.BASELINE_COLOR, lw=0.9)
        ax.plot(x, 100 * rep / bg, "o", ms=3.2, color=plots.PALETTE[0], mew=0, label="one 100,000-row window")
        ax.axvline(TRAIN_END / 1e6, color="0.35", lw=0.8, ls=":")
        ax.text(TRAIN_END / 1e6 - 0.1, ax.get_ylim()[1], "validation rows ->", fontsize=7.5, ha="right", va="top",
                color="0.35")
        ax.set_xlabel("row of the file (millions; the test rows from 10.5M on are not read)")
        ax.set_ylabel("backgrounds with an identical row\nelsewhere in [0, 10.5M) (%)")
        ax.set_title("a. where the repeated rows sit", fontsize=9.5, loc="left")
        ax.legend(fontsize=7.5, loc="lower left")
        mid = 0.5 * (edges[1:] + edges[:-1]) / 1e6
        bx.bar(mid, hist, width=np.diff(edges) / 1e6, color=plots.PALETTE[0], alpha=0.55, lw=0,
               label=f"{off['n']:,} pairs")
        bx.plot(mid, expect, color=plots.BASELINE_COLOR, lw=1.4, label="copies at uniformly random rows")
        bx.set_xlabel("offset between the two rows of a pair (millions of rows)")
        bx.set_ylabel("pairs per 100,000 rows of offset")
        bx.set_title("b. offsets between twins", fontsize=9.5, loc="left")
        bx.legend(fontsize=7.5)
        return plots.save(fig, out)


def auc_nodup(d: dict, out: Path) -> dict:
    c = d["c"]
    w = c["categories"]["w"]
    kept = c["kept"]
    with plots.style() as Figure:
        fig = Figure(figsize=(13.2, 4.0), layout="constrained")
        ax, bx, cx = fig.subplots(1, 3, width_ratios=[1.35, 1.0, 1.0])
        rng = np.random.default_rng(0)
        for i, k in enumerate(ORDER):
            v = np.array([s["all_minus_nodup"] for s in kept[k]])
            ax.plot(i + rng.uniform(-0.1, 0.1, v.size), v, "o", ms=4.2, color=COLOR[k], mew=0, alpha=0.8)
            ax.hlines(v.mean(), i - 0.25, i + 0.25, color=COLOR[k], lw=2.0)
        ax.axhline(0.0, color=plots.BASELINE_COLOR, lw=0.8, ls=(0, (3, 2)))
        ax.set_xticks(range(len(ORDER)), ORDER)
        ax.set_ylabel("val AUC, all rows minus\nrows without a training twin")
        ax.set_title("a. kept checkpoints (dots: seeds; bars: mean)", fontsize=9.5, loc="left")
        for k in MAIN:
            D = c["dose"][f"{k}@{'final' if k == 'E003' else 'ema1_best'}"]
            m = lambda n: float(np.mean(D[n]))  # noqa: E731
            bx.plot([0, 1, 2, 3], [0.0, m("s1_minus_v0"), m("s2_minus_v0"), m("s3_minus_v0")], "-o", ms=4.5,
                    color=COLOR[k], lw=1.3, label=f"{k}: training backgrounds")
            bx.plot([1], [m("v1_minus_v0")], "s", ms=6.5, mfc="white", mew=1.4, color=COLOR[k])
        bx.plot([], [], "s", ms=6.5, mfc="white", mew=1.4, color=plots.INK,
                label="validation rows with one training twin")
        bx.set_xticks([0, 1, 2, 3])
        bx.set_xlabel("times the event is seen per training epoch")
        bx.set_ylabel("AUC (val positives against these\nbackgrounds) minus against unseen ones")
        bx.set_title("b. memorization by exposure (kept, seed means)", fontsize=9.5, loc="left")
        bx.legend(fontsize=7, loc="upper left")
        xs, ys, cs = [], [], []
        raw = c["raw"]
        for run, cks in raw.items():
            k = GROUP_OF.get(run.split("/")[0])
            if k is None:
                continue
            for ck, r in cks.items():
                c0 = r["copies"][0]
                if "s1" not in c0:
                    continue
                xs.append(w * (c0["s1"] - c0["nodup"]))
                ys.append(c0["all"] - c0["nodup"])
                cs.append(COLOR[k])
        xs, ys = np.array(xs), np.array(ys)
        cx.scatter(xs, ys, s=14, c=cs, lw=0, alpha=0.8)
        lim = [min(xs.min(), ys.min(), 0) * 1.05, max(xs.max(), ys.max()) * 1.05]
        cx.plot(lim, lim, color=plots.BASELINE_COLOR, lw=0.9, ls=(0, (3, 2)), label="equal")
        cx.set_xlabel("w × (AUC against training backgrounds seen once\nper epoch minus against unseen ones)")
        cx.set_ylabel("val AUC, all rows minus without twins")
        cx.set_title(f"c. {xs.size} checkpoints", fontsize=9.5, loc="left")
        for k in ORDER:
            cx.plot([], [], "o", ms=4.5, color=COLOR[k], label=k)
        cx.legend(fontsize=6.5, ncol=2, loc="upper left")
        return plots.save(fig, out)


def features(d: dict, out: Path) -> dict:
    b = d["b"]
    names = list(b["ks"]["validation"])
    y = np.arange(len(names))[::-1]
    with plots.style() as Figure:
        fig = Figure(figsize=(12.6, 6.2), layout="constrained")
        ax, bx, cx = fig.subplots(1, 3, sharey=True, width_ratios=[1.0, 1.0, 1.2])
        cv = b["crit"]["validation"]
        for axis, name, title in ((ax, "validation", f"a. validation rows: {cv['n']:,} against {cv['m']:,}"),
                                  (bx, "distinct", "b. all visible rows, one per group")):
            D = np.array([b["ks"][name][f][0] for f in names])
            cr = b["crit"][name]
            axis.plot(D, y, "o", ms=4.2, color=plots.PALETTE[0], mew=0)
            axis.axvline(cr["5%"], color=plots.BASELINE_COLOR, lw=0.9, ls=(0, (3, 2)), label="5% critical value")
            axis.axvline(cr["bonferroni_5%"], color=plots.BASELINE_COLOR, lw=0.9, label="5%, Bonferroni for 28")
            axis.set_xlim(0, max(D.max(), cr["bonferroni_5%"]) * 1.15)
            axis.xaxis.set_major_locator(MaxNLocator(4))
            axis.set_xlabel("Kolmogorov-Smirnov distance,\nrepeated against other backgrounds")
            axis.set_title(title, fontsize=9, loc="left")
            axis.legend(fontsize=7, loc="lower right")
        ax.set_yticks(y, names, fontsize=7)
        ax.set_ylim(-2.6, len(names) - 0.4)  # room for the legends below the last column
        fa = b["feature_auc"]
        for dy, scope, color, label in ((0.17, "validation", plots.PALETTE[0], "validation rows"),
                                        (-0.17, "visible", plots.PALETTE[1], "all visible rows, one per group")):
            v = np.array([fa[scope][f]["diff"] for f in names])
            se = np.array([fa[scope][f]["se"] for f in names])
            cx.errorbar(v, y + dy, xerr=1.96 * se, fmt="o", ms=3.6, color=color, mew=0, elinewidth=0.9, capsize=0,
                        label=label)
        cx.axvline(0.0, color=plots.BASELINE_COLOR, lw=0.9)
        cx.xaxis.set_major_locator(MaxNLocator(5))
        cx.set_xlabel("AUC of the positives against the repeated backgrounds\nminus against the others (95% interval)")
        cx.set_title("c. each column alone as a score", fontsize=9, loc="left")
        cx.legend(fontsize=7, loc="lower right")
        return plots.save(fig, out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--json", type=Path, default=JSON)
    args = ap.parse_args(argv)
    d = json.loads(args.json.read_text())
    figs = REPORT / "figures"
    for fn, name in ((where, "i007-where"), (auc_nodup, "i007-auc-nodup"), (features, "i007-features")):
        print("\n".join(fn(d, figs / name).values()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""E047's figures, from the readout JSON of analysis/e047_learning_curve.py only (no run folder, no data, no test split).

    python analysis/e047_figures.py [--json reports/E047-.../tables/e047_readout.json]

Both figures use the twin-free validation AUC: the kept 1-epoch EMA of each run read on the 477,163 validation rows
without a twin among the 10M training rows (E047, rule 1). Written to
reports/E047-validation-auc-against-the-number-of-tra/figures/ as PNG and PDF:

e047-learning-curves: 1 - AUC against the number of training rows n, both axes logarithmic, for the three arms
  (primary MLP and transformer with the weight decay scaled by 10M/n, secondary MLP with the decay unscaled). Each seed is
  a small filled marker and each point's mean over its seeds a larger open one; the 10M point of the two MLP arms is
  E035's three runs, drawn once. Each primary arm carries the fit its verdict uses, 1 - AUC = A (n/10M)^-b + c: the free
  fit for the transformer, the fit with c = 0 for the MLP (rules 5 and 6), solid over the sizes fitted and dashed beyond
  10M rows to 1e9 rows. The MLP's free fit (b at its bound, c not identified) is drawn dotted over the whole range,
  because the choice between the MLP's two fits moves the rows needed for 0.95 more than the bootstrap does (rigor
  review). A dash-dot line marks 1 - AUC = 0.05, the target AUC 0.95. The verdicts' numbers are given in the report's
  text with their qualifiers, not on the figure.
e047-transformer-lead: the transformer's twin-free AUC minus the MLP's (primary arms) at the four sizes both arms have,
  the difference of the point means (larger markers, joined) and the difference for every pair of a transformer seed
  and an MLP seed at that size (small markers).

The script checks the JSON before drawing: each point's mean against its runs, each fit's sum of squared errors against
the points, and the c = 0 fit's multiple of 10M rows for AUC 0.95 against the readout's.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

from labmind import plots

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "E047-validation-auc-against-the-number-of-tra"
JSON = REPORT / "tables" / "e047_readout.json"
OUT = REPORT / "figures"
FULL = 10_000_000  # the paper protocol's training rows; the fits use x = n / FULL
TARGET = 0.05  # 1 - AUC at the target AUC 0.95
X_MAX = 1.0e9  # right end of the extrapolations
METRIC = "twin_free"

# arm: colour, marker, legend label, which fit the verdict uses (None: no fit drawn)
ARMS = {
    "mlp": dict(color=plots.BASELINE_COLOR, marker="o", fit="fit_c0",
                label="MLP, weight decay 2e-2 × 10M/n: fit with c = 0"),
    "objformer": dict(color=plots.PALETTE[0], marker="s", fit="fit",
                      label="transformer, weight decay 2e-2 × 10M/n: fit with a floor c"),
    "mlp-wdfixed": dict(color=plots.PALETTE[1], marker="^", fit=None,
                        label="MLP, weight decay 2e-2 unscaled (secondary arm): no fit"),
}


def load(path: Path) -> dict:
    d = json.loads(path.read_text())
    runs = d["runs"]
    arms = {}
    for key in ARMS:
        arm = d["arms"][key]
        m = arm[METRIC]
        pts = []
        for p in m["points"]:
            ids = arm["runs"][str(p["n"])]
            seeds = np.array([runs[r]["auc_" + METRIC] for r in ids])
            if len(seeds) != p["seeds"] or abs(seeds.mean() - p["auc"]) > 1e-12:
                raise SystemExit(f"{key} n={p['n']}: the point's mean disagrees with its runs")
            pts.append({"n": p["n"], "auc": p["auc"], "seeds": seeds, "runs": ids})
        arms[key] = {"points": pts, "fit": m["fit"], "fit_c0": m["fit_c0"], "boot": m["bootstrap"],
                     "verdict": m["verdict"], "primary": arm["primary"]}
    check_fits(arms)
    return arms


def curve(fit: dict, n, floor: bool) -> np.ndarray:
    x = np.asarray(n, dtype=float) / FULL
    return fit["A"] * x ** (-fit["b"]) + (fit["c"] if floor else 0.0)


def check_fits(arms: dict) -> None:
    for key, a in arms.items():
        n = np.array([p["n"] for p in a["points"]], dtype=float)
        err = 1.0 - np.array([p["auc"] for p in a["points"]])
        for name, floor in (("fit", True), ("fit_c0", False)):
            sse = float(((curve(a[name], n, floor) - err) ** 2).sum())
            if not math.isclose(sse, a[name]["sse"], rel_tol=1e-6, abs_tol=1e-15):
                raise SystemExit(f"{key} {name}: SSE {sse:.6e} against the readout's {a[name]['sse']:.6e}")
        f0 = a["fit_c0"]
        multiple = (f0["A"] / TARGET) ** (1.0 / f0["b"])
        if not math.isclose(math.log10(multiple), f0["log10_multiple"], rel_tol=1e-9):
            raise SystemExit(f"{key}: the c = 0 fit's multiple disagrees with the readout's")


def _fmt_rows(v: float) -> str:
    return f"{v / 1e6:g}M" if v < 1e9 else f"{v / 1e9:g}B"


def figure_curves(arms: dict, out: Path) -> dict:
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, NullLocator

    with plots.style() as Figure:
        fig = Figure(figsize=(7.2, 5.0), layout="constrained")
        ax = fig.subplots()
        ax.set_xscale("log")
        ax.set_yscale("log")

        # the whole training split, and the target
        ax.axvline(FULL, color=plots.AXIS, lw=0.8, zorder=1)
        ax.text(FULL / 1.12, 0.066, "10M rows:\nthe whole training split", fontsize=7.5, color=plots.INK_2,
                va="center", ha="right")
        ax.axhline(TARGET, color=plots.INK, lw=0.9, ls=(0, (6, 2, 1, 2)), zorder=1)
        ax.text(2.4e5, TARGET * 1.015, "1 − AUC = 0.05: the target AUC 0.95", fontsize=7.5, color=plots.INK,
                va="bottom", ha="left")

        for key, spec in ARMS.items():
            a = arms[key]
            color, marker = spec["color"], spec["marker"]
            for p in a["points"]:
                if key == "mlp-wdfixed" and p["n"] == FULL:
                    continue  # E035's runs, the 10M point of both MLP arms, drawn once with the primary MLP
                ax.plot(np.full(p["seeds"].size, p["n"]), 1.0 - p["seeds"], marker, ms=3.2, color=color, mew=0,
                        alpha=0.9, zorder=4)
                ax.plot(p["n"], 1.0 - p["auc"], marker, ms=8.5, mfc="none", mec=color, mew=1.4, zorder=5)
            if spec["fit"] is None:
                continue
            floor = spec["fit"] == "fit"
            n_lo = min(p["n"] for p in a["points"])
            inside = np.geomspace(n_lo, FULL, 60)
            beyond = np.geomspace(FULL, X_MAX, 80)
            ax.plot(inside, curve(a[spec["fit"]], inside, floor), color=color, lw=1.5, zorder=3)
            ax.plot(beyond, curve(a[spec["fit"]], beyond, floor), color=color, lw=1.5, ls=(0, (4, 3)), zorder=3)

        # the MLP's free fit, the other curve through the same six points (b at its bound, c not identified)
        mlp = arms["mlp"]
        whole = np.geomspace(min(p["n"] for p in mlp["points"]), X_MAX, 120)
        ax.plot(whole, curve(mlp["fit"], whole, True), color=ARMS["mlp"]["color"], lw=1.2, ls=(0, (1, 1.6)),
                zorder=3)

        ax.set_xlim(2.2e5, X_MAX * 1.15)
        ax.set_ylim(0.036, 0.168)
        ax.xaxis.set_major_locator(FixedLocator([1e6, 1e7, 1e8, 1e9]))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: _fmt_rows(v)))
        ax.xaxis.set_minor_locator(FixedLocator([3.125e5, 6.25e5, 1.25e6, 2.5e6, 5e6]))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_major_locator(FixedLocator([0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10, 0.12, 0.14, 0.16]))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f}"))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.grid(which="minor", axis="x", visible=False)
        ax.set_xlabel("training rows n (the first n rows of the training split; log scale)")
        ax.set_ylabel("1 − validation AUC, twin-free rows (log scale; lower is better)")

        handles = [Line2D([], [], color=s["color"], marker=s["marker"], mfc="none", mew=1.4, ms=7,
                          lw=1.5 if s["fit"] else 0, label=s["label"]) for s in ARMS.values()]
        handles.append(Line2D([], [], color=ARMS["mlp"]["color"], lw=1.2, ls=(0, (1, 1.6)),
                              label="MLP, free fit: b at its bound 0.01, c not identified"))
        handles.append(Line2D([], [], color=plots.INK_2, lw=1.5, ls=(0, (4, 3)),
                              label="fit extrapolated beyond the 10M rows that exist"))
        fig.legend(handles=handles, loc="outside lower center", ncols=2, fontsize=7.5, handlelength=2.6)
        return plots.save(fig, out)


def figure_lead(arms: dict, out: Path) -> dict:
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    mlp = {p["n"]: p for p in arms["mlp"]["points"]}
    tf = {p["n"]: p for p in arms["objformer"]["points"]}
    sizes = sorted(set(mlp) & set(tf))
    color = plots.PALETTE[0]
    with plots.style() as Figure:
        fig = Figure(figsize=(6.4, 3.4), layout="constrained")
        ax = fig.subplots()
        ax.set_xscale("log")
        leads = []
        for n in sizes:
            pairs = [t - m for t, m in itertools.product(tf[n]["seeds"], mlp[n]["seeds"])]
            ax.plot(np.full(len(pairs), n), pairs, "o", ms=3.2, color=color, mew=0, alpha=0.6, zorder=4)
            lead = tf[n]["auc"] - mlp[n]["auc"]
            leads.append(lead)
            k = f"{tf[n]['seeds'].size} × {mlp[n]['seeds'].size}"
            ax.annotate(f"+{lead:.5f}\n(seeds {k})", (n, lead), xytext=(9, 0), textcoords="offset points",
                        fontsize=7.5, color=plots.INK, va="center", ha="left")
        ax.plot(sizes, leads, "-", color=color, lw=1.2, zorder=3)
        ax.plot(sizes, leads, "o", ms=8, mfc="none", mec=color, mew=1.4, zorder=5)
        ax.axhline(0.0, color=plots.AXIS, lw=0.8, zorder=1)
        ax.set_xlim(sizes[0] / 1.35, sizes[-1] * 1.75)
        ax.set_ylim(0.0, 0.03)
        ax.xaxis.set_major_locator(FixedLocator(sizes))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: _fmt_rows(v)))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlabel("training rows n (log scale)")
        ax.set_ylabel("transformer minus MLP,\ntwin-free validation AUC")
        return plots.save(fig, out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--json", type=Path, default=JSON)
    args = ap.parse_args()
    arms = load(args.json)
    for f in (figure_curves(arms, OUT / "e047-learning-curves"), figure_lead(arms, OUT / "e047-transformer-lead")):
        print("written:", f["png"], f["pdf"])


if __name__ == "__main__":
    main()

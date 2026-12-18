"""E033's figure, from the JSON of analysis/e033_symmetry_average.py only (no run, no data, no test split).

    python analysis/e033_figures.py [--json reports/E033-.../data/e033_symmetry_average.json]

copies-by-slice (reports/E033-eight-copy-symmetry-averaging-of-e028-at/figures/copies-by-slice.png and .pdf):
  a. each of the seven single copies' val AUC change from the events as given, per seed (dots) with the mean over the
     five seeds (bar), on all 500,000 validation rows and on the 477,163 rows without a byte-identical training row;
  b. the gain of the mean over the eight copies (val AUC of the mean minus that of the events as given), per seed, on
     the same two slices, with E033's rule-1 threshold of +0.0003 (applied on all rows).
E028's five seeds (runs/i003-final/1732524321-s4 ... -s8) at ema1_best.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from labmind import plots  # noqa: E402

REPORT = ROOT / "reports" / "E033-eight-copy-symmetry-averaging-of-e028-at"
JSON = REPORT / "data" / "e033_symmetry_average.json"
SUPPORT = 3e-4  # E033's rule 1, on the mean gain over the five seeds (all rows)
SLICES = (("all", "all 500,000 validation rows"), ("without", "rows without a training twin (477,163)"))


def load(path: Path) -> dict:
    d = json.loads(path.read_text())
    labels = d["section_2"]["labels"]
    per = d["section_5"]["slices_per_seed"]
    seeds = sorted(per, key=int)
    copies = labels[1:]
    change = {"all": np.array([[per[s]["copy_change_all"][c] for c in copies] for s in seeds]),
              "without": np.array([[per[s]["copy_change_without"][c] for c in copies] for s in seeds])}
    gain = {"all": np.array([per[s]["gain_all"] for s in seeds]),
            "without": np.array([per[s]["gain_without"] for s in seeds])}
    if abs(gain["all"].mean() - d["rule"]["mean"]) > 1e-12:
        raise SystemExit("the JSON's slices disagree with its rule section")
    return {"seeds": seeds, "copies": copies, "change": change, "gain": gain}


def figure(D: dict, out: Path) -> dict:
    colors = {"all": plots.PALETTE[0], "without": plots.PALETTE[1]}
    rng = np.random.default_rng(0)  # horizontal jitter of the seed dots only
    with plots.style() as Figure:
        fig = Figure(figsize=(10.4, 3.9), layout="constrained")
        ax, bx = fig.subplots(1, 2, width_ratios=[2.6, 1.0])
        x = np.arange(len(D["copies"]))
        for i, (key, label) in enumerate(SLICES):
            off = (i - 0.5) * 0.3
            v = D["change"][key]
            for row in v:
                ax.plot(x + off + rng.uniform(-0.05, 0.05, x.size), row, "o", ms=3.6, color=colors[key], alpha=0.55,
                        mew=0)
            ax.hlines(v.mean(0), x + off - 0.12, x + off + 0.12, color=colors[key], lw=2.2, label=label)
        ax.axhline(0.0, color=plots.BASELINE_COLOR, lw=0.9, ls=(0, (3, 2)))
        ax.set_xticks(x, D["copies"])
        ax.set_xlabel("transformed copy (R: azimuths rotated by pi; Fphi: azimuths reflected; Feta: "
                      "pseudorapidities reflected)", fontsize=8.5)
        ax.set_ylabel("val AUC of the copy minus\nthe events as given")
        ax.set_title("a. single copies (dots: seeds 4-8; bars: mean)", fontsize=9.5, loc="left")
        ax.legend(fontsize=8, loc="lower left")
        for i, (key, label) in enumerate(SLICES):
            g = D["gain"][key]
            bx.plot(i + rng.uniform(-0.08, 0.08, g.size), g, "o", ms=4.5, color=colors[key], alpha=0.75, mew=0)
            bx.hlines(g.mean(), i - 0.22, i + 0.22, color=colors[key], lw=2.2)
        bx.axhline(SUPPORT, color=plots.BASELINE_COLOR, lw=0.9, ls=(0, (3, 2)))
        bx.text(1.45, SUPPORT, "rule 1: +0.0003", fontsize=7.5, color=plots.BASELINE_COLOR, va="bottom", ha="right")
        bx.set_xticks([0, 1], ["all rows", "without\ntraining twins"])
        bx.set_xlim(-0.55, 1.55)
        bx.set_ylim(0.0, max(D["gain"]["without"].max(), D["gain"]["all"].max()) * 1.15)
        bx.set_ylabel("val AUC of the mean of 8 copies\nminus the events as given")
        bx.set_title("b. eight-copy gain (dots: seeds)", fontsize=9.5, loc="left")
        return plots.save(fig, out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--json", type=Path, default=JSON)
    args = ap.parse_args(argv)
    D = load(args.json)
    paths = figure(D, REPORT / "figures" / "copies-by-slice")
    print("\n".join(paths.values()))
    for key, _ in SLICES:
        print(f"{key}: mean change per copy " + ", ".join(f"{c} {m:+.5f}" for c, m in zip(D["copies"],
                                                                                         D["change"][key].mean(0)))
              + f"; gain {D['gain'][key].mean():+.6f} (seeds {D['gain'][key].min():+.6f} to {D['gain'][key].max():+.6f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

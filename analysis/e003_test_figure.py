"""E003 (I001 final model): figure of the registered test result, from stored evaluations only.

    python analysis/e003_test_figure.py [figures_dir]

Default output: reports/I001-dn-complete-below-table-1/figures/e003-test-result (PNG and PDF).
  (a) test AUC per seed with its 95% DeLong interval: the final weights at the 2014-rule stop (E003's registered
      evaluation, the five runs baldi2014-dn-all-published/21642f2c1e-s1..s5) and, for seeds 1 and 2, the
      epoch-200 weights of the same seeds (E001's registered evaluation, baldi2014-dn-all-200/e5ba492053-s1, -s2);
      Table 1's 0.885 with its published SD (band) and the pre-registered tolerance 0.881-0.889 (dashed);
  (b) the registered comparison: five-seed mean test AUC minus 0.885 with the 95% (thin) and 90% (thick) Welch
      intervals against 0.885 +- 0.002 (n = 5), for all five seeds (the registered rule) and, descriptively, for
      seeds 3-5 alone (the sensitivity readout), with the tolerance +-0.004.
It reads eval/test.json files written by those registered evaluations and the statistics of
analysis/e003_test_readout.py; it evaluates nothing and computes no new statistic on the test split.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e003_test_readout import LO, HI, NEW, PUBLISHED, PUBLISHED_SD, ROOT, RUNS, SEEDS, TOL, load_inputs, readout  # noqa: E402

from labmind import plots  # noqa: E402

OUT = ROOT / "reports/I001-dn-complete-below-table-1/figures"
E001 = {s: f"baldi2014-dn-all-200/e5ba492053-{s}" for s in ("s1", "s2")}


def main(out: Path) -> None:
    test, val, info = load_inputs(ROOT)
    r = readout(test, val)
    e001 = {s: json.loads((ROOT / "runs" / rid / "eval/test.json").read_text()) for s, rid in E001.items()}
    assert all(d.get("checkpoint") == "final" and d.get("epoch") == 200 for d in e001.values())
    color = {s: plots.PALETTE[i] for i, s in enumerate(SEEDS)}
    grey = plots.BASELINE_COLOR

    with plots.style() as Figure:
        fig = Figure(figsize=(6.4, 6.4), layout="constrained")
        ax_a, ax_b = fig.subplots(2, 1, height_ratios=[1.6, 1.0])

        # (a) per seed
        ax_a.axhspan(PUBLISHED - PUBLISHED_SD, PUBLISHED + PUBLISHED_SD, color=grey, alpha=0.12, lw=0)
        ax_a.axhline(PUBLISHED, color=grey, lw=1.0)
        for b in (LO, HI):
            ax_a.axhline(b, color=grey, lw=0.9, ls="--")
        m = r["five_seed"]["mean"]
        ax_a.axhline(m, color="black", lw=0.9, ls=":")
        for i, s in enumerate(SEEDS, start=1):
            t = test[s]
            ax_a.errorbar([i + 0.12], [t["auc"]], yerr=[[t["auc"] - t["auc_ci_low"]], [t["auc_ci_high"] - t["auc"]]],
                          fmt="o", ms=5, color=color[s], capsize=2.5, lw=1.2)
            if s in e001:
                d = e001[s]
                ax_a.errorbar([i - 0.12], [d["auc"]], yerr=[[d["auc"] - d["auc_ci_low"]], [d["auc_ci_high"] - d["auc"]]],
                              fmt="o", ms=5, mfc="white", mec=color[s], color=color[s], capsize=2.5, lw=1.2)
                ax_a.plot([i - 0.12, i + 0.12], [d["auc"], t["auc"]], color=color[s], lw=0.8, alpha=0.6)
        ax_a.set_xticks(range(1, 6), [f"seed {i}" for i in range(1, 6)])
        ax_a.set_xlim(0.5, 5.5)
        ax_a.set_ylim(0.858, 0.892)
        ax_a.set_ylabel("test AUC\n(95% DeLong interval)")
        ax_a.legend(handles=[
            Line2D([], [], ls="none", marker="o", ms=5, color=grey, label="2014-rule stop, epochs 843-893 (E003)"),
            Line2D([], [], ls="none", marker="o", ms=5, mfc="white", mec=grey,
                   label="epoch 200, seeds 1-2 only (E001, registered)"),
            Line2D([], [], color="black", lw=0.9, ls=":", label=f"five-seed mean at the stop, {m:.4f}"),
            Line2D([], [], color=grey, lw=1.0, label="Table 1, DN complete: 0.885 (band: ±0.002, SD)"),
            Line2D([], [], color=grey, lw=0.9, ls="--", label="pre-registered tolerance, 0.881-0.889"),
        ], loc="lower right", fontsize=7, ncol=1)
        ax_a.set_title("(a)", loc="left", fontweight="bold")

        # (b) the registered comparison
        rows = [("five seeds\n(registered rule)", r["five_seed"]), ("seeds 3-5 alone\n(descriptive)", r["seeds35"])]
        for k, (_, w) in enumerate(rows):
            yk = len(rows) - 1 - k
            ax_b.plot(w["ci95"], [yk, yk], color="black", lw=1.0)
            ax_b.plot(w["ci90"], [yk, yk], color="black", lw=3.2, solid_capstyle="butt")
            ax_b.plot([w["diff"]], [yk], "o", ms=5.5, color="white", mec="black", mew=1.2)
            ax_b.annotate(f"{w['diff']:+.5f}  [90%: {w['ci90'][0]:+.5f}, {w['ci90'][1]:+.5f}]", (w["diff"], yk + 0.22),
                          ha="center", fontsize=7)
        ax_b.axvline(0.0, color=grey, lw=1.0)
        for b in (-TOL, TOL):
            ax_b.axvline(b, color=grey, lw=0.9, ls="--")
        ax_b.set_yticks(range(len(rows)), [lab for lab, _ in reversed(rows)])
        ax_b.set_ylim(-0.6, len(rows) - 0.4)
        ax_b.set_xlim(-0.0065, 0.0065)
        ax_b.set_xlabel("mean test AUC minus 0.885 (Welch intervals: 95% thin, 90% thick)")
        ax_b.set_title("(b)", loc="left", fontweight="bold")
        print(plots.save(fig, out / "e003-test-result"))
    print(f"seeds 3-5 = {', '.join(RUNS[s] for s in NEW)}; flags: {info['flags'] or 'none'}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else OUT)

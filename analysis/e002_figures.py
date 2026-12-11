"""E002 (q004) figures for the I001 report, from validation data and the run logs only (read-only).

    python analysis/e002_figures.py [figures_dir]

Default output: reports/I001-dn-complete-below-table-1/figures/. Writes PNG and PDF of:
  e002-annealing-curves     by epoch, epochs 1-200 from E001 and 201-stop from E002, per seed:
                            (a) validation AUC of the live weights, with the first MonitorBased trigger, the
                                post-April-2015 stop, the lr floor and the 2014-rule stop marked;
                            (b) the effective step lr/(1-momentum) (same schedule for both seeds);
                            (c) EMA minus live validation AUC at the 5-epoch readouts, windows of 1 and 20 epochs;
                            (d) validation loss minus running training loss (BCE, no L2 term);
  e002-stopping-and-seed-spread
                            (a) cumulative MonitorBased stop signals on the val objective (the 2014 rule stops on
                                the 200th);
                            (b) seed 2 minus seed 1 validation AUC: per epoch (live), and paired DeLong estimates
                                with 95% intervals at the 25-epoch snapshots and at the stop;
  e002-error-by-region      (a) AUC within deciles of m_wwbb, E001 epoch 200 vs E002 stop, per seed;
                            (b) AUC gain within each decile of the 13 continuous inputs, E002 stop minus E001
                                epoch 200, one dot per decile and seed; lines: whole-split gain per seed;
  e002-score-region-and-calibration
                            (a) gain in signal efficiency at fixed background efficiency, E002 stop minus E001
                                epoch 200, per seed;
                            (b) mean predicted probability minus observed signal fraction in 20 equal-count score
                                bins, E001 epoch 200 and E002 stop, per seed.
The test split is never read; nothing is written into run directories.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e001_val_slices import F, ROOT, load_state, load_val, reliability, scores_from_state  # noqa: E402
from e002_curves import joined  # noqa: E402
from e002_val_slices import CONTINUOUS, E001, E002, SEEDS, SNAPSHOTS, saved_scores, tpr_at  # noqa: E402
from i001_evidence_figures import LABEL, decile_auc  # noqa: E402

from labmind import plots  # noqa: E402
from labmind.metrics import roc_auc  # noqa: E402
from labmind.stats import delong_test  # noqa: E402

OUT = ROOT / "reports/I001-dn-complete-below-table-1/figures"
LR_FLOOR_EPOCH = 541


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    R = {s: joined(s) for s in SEEDS}
    color = {s: plots.PALETTE[i] for i, s in enumerate(SEEDS)}

    # ------------------------------------------------------------ figure 1: annealing curves
    with plots.style() as Figure:
        fig = Figure(figsize=(6.4, 9.0), layout="constrained")
        ax_a, ax_b, ax_c, ax_d = fig.subplots(4, 1, sharex=True)
        for s, r in R.items():
            ep, st = r["ep"], r["summary"]["stopping"]
            ax_a.plot(ep, r["auc"], color=color[s], lw=1.0, label=f"seed {s[1:]}")
            marks = [(st["first_trigger_epoch"], "v"), (st["post2015_stop_epoch"], "s"), (st["stop_epoch"], "o")]
            for e, mk in marks:
                ax_a.plot([e], [r["auc"][e - 1]], ls="none", marker=mk, ms=7, mfc="white", mec=color[s], mew=1.5,
                          zorder=5)
            m = ~np.isnan(r["auc_ema1"])
            gap1, gap20 = r["auc_ema1"][m] - r["auc"][m], r["auc_ema20"][m] - r["auc"][m]
            ax_c.plot(ep[m][gap1 > 0], gap1[gap1 > 0], color=color[s], lw=1.0, label=f"seed {s[1:]}, 1-epoch EMA")
            ax_c.plot(ep[m][gap20 > 0], gap20[gap20 > 0], color=color[s], lw=1.0, ls="--",
                      label=f"seed {s[1:]}, 20-epoch EMA")
            ax_d.plot(ep, r["loss"] - r["train_loss"], color=color[s], lw=0.8, label=f"seed {s[1:]}")
        eff = R["s1"]["lr"] / (1 - R["s1"]["mom"])
        ax_b.plot(R["s1"]["ep"], eff, color=plots.INK, lw=1.2)
        ax_b.set_yscale("log")
        ax_c.set_yscale("log")
        ax_a.axhline(0.881, color=plots.BASELINE_COLOR, lw=0.9, ls="--")
        ax_a.annotate("E002 threshold 0.881 (2-seed mean)", (560, 0.881), xytext=(0, 3),
                      textcoords="offset points", fontsize=7, color=plots.BASELINE_COLOR)
        from matplotlib.lines import Line2D
        for mk, lab in (("v", "first MonitorBased trigger"), ("s", "post-April-2015 stop"), ("o", "2014-rule stop")):
            ax_a.add_line(Line2D([], [], ls="none", marker=mk, ms=6, mfc="white", mec=plots.BASELINE_COLOR, mew=1.3,
                                 label=lab))
        ax_a.set_ylim(0.84, 0.89)
        for ax in (ax_a, ax_b, ax_c, ax_d):
            for e in (200, LR_FLOOR_EPOCH):
                ax.axvline(e, color=plots.BASELINE_COLOR, lw=0.7, ls=":")
        ax_b.annotate("continuation from epoch 200", (200, eff[199]), xytext=(4, 18), textcoords="offset points",
                      fontsize=7, color=plots.BASELINE_COLOR)
        ax_b.annotate("lr floor 1e-6 (epoch 541)", (LR_FLOOR_EPOCH, 1.0e-4), xytext=(4, 8), textcoords="offset points",
                      fontsize=7, color=plots.BASELINE_COLOR)
        ax_a.set_ylabel("validation AUC\n(higher is better)")
        ax_b.set_ylabel("effective step\nlr / (1 - momentum)")
        ax_c.set_ylabel("EMA minus live\nvalidation AUC")
        ax_d.set_ylabel("val loss minus\nrunning train loss")
        ax_d.set_xlabel("epoch")
        ax_a.legend(fontsize=7, loc="lower right", ncol=2)
        ax_c.legend(fontsize=6.5, loc="upper right", ncol=2)
        ax_d.legend(fontsize=7, loc="upper left")
        ax_d.set_ylim(-0.004, 0.012)
        for ax, lab in zip((ax_a, ax_b, ax_c, ax_d), "abcd"):
            ax.set_title(f"({lab})", loc="left", fontsize=9)
        print(plots.save(fig, out / "e002-annealing-curves"))

    # ------------------------------------------------------------ validation scores
    X, y = load_val()
    S = {}
    for s in SEEDS:
        S[s] = {"control": saved_scores(E001[s], "val", y), "arm": saved_scores(E002[s], "val", y)}
        for e in SNAPSHOTS:
            S[s][f"ep{e}"] = scores_from_state(E002[s], load_state(E002[s], f"epoch_{e:04d}")["model"], X)

    # ------------------------------------------------------------ figure 2: stop signals and seed spread
    with plots.style() as Figure:
        fig = Figure(figsize=(6.4, 5.6), layout="constrained")
        ax_a, ax_b = fig.subplots(2, 1, sharex=True)
        from higgs import stopping
        for s, r in R.items():
            rep = stopping.replay(r["obj"], patience=10, rel=1e-5, rule="pylearn2_2014", max_signals=200)
            cum = np.cumsum(np.array(rep["countdowns"]) <= 0)
            ax_a.plot(r["ep"], cum, color=color[s], lw=1.2, label=f"seed {s[1:]} (stops at epoch {rep['stop_epoch']})")
        ax_a.axhline(200, color=plots.BASELINE_COLOR, lw=0.9, ls="--")
        ax_a.annotate("200th signal: the 2014 rule stops", (10, 200), xytext=(0, -11), textcoords="offset points",
                      fontsize=7, color=plots.BASELINE_COLOR)
        ax_a.set_ylabel("MonitorBased stop signals\n(cumulative)")
        ax_a.legend(fontsize=7, loc="upper left", bbox_to_anchor=(0.0, 0.85))
        n = min(len(R["s1"]["auc"]), len(R["s2"]["auc"]))
        d = R["s2"]["auc"][:n] - R["s1"]["auc"][:n]
        ax_b.plot(np.arange(1, n + 1), d, color=plots.BASELINE_COLOR, lw=0.7, label="per epoch (live weights)")
        pts = [(e, delong_test(y, S["s1"][f"ep{e}"], S["s2"][f"ep{e}"])) for e in SNAPSHOTS]
        pts.append((int(R["s2"]["val_final"]["epoch"]), delong_test(y, S["s1"]["arm"], S["s2"]["arm"])))
        ax_b.errorbar([e for e, _ in pts], [t["diff"] for _, t in pts], yerr=[1.96 * t["se"] for _, t in pts],
                      ls="none", marker="o", ms=3.5, color=plots.PALETTE[2], elinewidth=1.0, capsize=2,
                      label="25-epoch snapshots and the stop (paired DeLong, 95% CI)")
        ax_b.axhline(0.0, color=plots.BASELINE_COLOR, lw=0.8)
        for ax in (ax_a, ax_b):
            for e in (200, LR_FLOOR_EPOCH):
                ax.axvline(e, color=plots.BASELINE_COLOR, lw=0.7, ls=":")
        ax_b.set_ylim(-0.004, 0.010)
        ax_b.set_ylabel("validation AUC,\nseed 2 minus seed 1")
        ax_b.set_xlabel("epoch")
        ax_b.legend(fontsize=7, loc="lower right")
        for ax, lab in zip((ax_a, ax_b), "ab"):
            ax.set_title(f"({lab})", loc="left", fontsize=9)
        print(plots.save(fig, out / "e002-stopping-and-seed-spread"))

    # ------------------------------------------------------------ figure 3: error by region
    with plots.style() as Figure:
        fig = Figure(figsize=(6.4, 6.4), layout="constrained")
        ax_a, ax_b = fig.subplots(2, 1)
        x = X[:, F["m_wwbb"]]
        for s in SEEDS:
            ax_a.plot(range(1, 11), decile_auc(y, S[s]["arm"], x), color=color[s], lw=1.5, marker="o", ms=3,
                      label=f"seed {s[1:]}, 2014-rule stop (epoch {R[s]['val_final']['epoch']})")
            ax_a.plot(range(1, 11), decile_auc(y, S[s]["control"], x), color=color[s], lw=1.2, ls="--", marker="o",
                      ms=3, mfc="white", label=f"seed {s[1:]}, epoch 200 (E001 final)")
        ax_a.set_xticks(range(1, 11))
        ax_a.set_xlabel("decile of m_wwbb (1 = lowest)")
        ax_a.set_ylabel("validation AUC within decile\n(higher is better)")
        ax_a.legend(fontsize=7, loc="lower right")
        ax_a.set_title("(a)", loc="left", fontsize=9)
        rng = np.random.default_rng(0)
        for j, v in enumerate(CONTINUOUS):
            xv = X[:, F[v]]
            for i, s in enumerate(SEEDS):
                gain = decile_auc(y, S[s]["arm"], xv) - decile_auc(y, S[s]["control"], xv)
                ax_b.plot(j + (i - 0.5) * 0.3 + rng.uniform(-0.06, 0.06, 10), gain, ls="none", marker="o", ms=3,
                          color=color[s], alpha=0.8, label=f"seed {s[1:]}" if j == 0 else None)
        for s in SEEDS:
            whole = roc_auc(y, S[s]["arm"]) - roc_auc(y, S[s]["control"])
            ax_b.axhline(whole, color=color[s], lw=0.9, ls="--")
        ax_b.axhline(0.0, color=plots.BASELINE_COLOR, lw=0.8)
        ax_b.set_xticks(range(len(CONTINUOUS)), [LABEL.get(v, v) for v in CONTINUOUS], rotation=45, ha="right",
                        fontsize=8)
        ax_b.set_ylabel("AUC gain within decile,\nstop minus epoch 200")
        ax_b.legend(fontsize=7, loc="lower right")
        ax_b.set_title("(b)", loc="left", fontsize=9)
        print(plots.save(fig, out / "e002-error-by-region"))

    # ------------------------------------------------------------ figure 4: score region and calibration
    with plots.style() as Figure:
        fig = Figure(figsize=(6.4, 6.0), layout="constrained")
        ax_a, ax_b = fig.subplots(2, 1)
        grid = np.logspace(-3, 0, 301)
        for s in SEEDS:
            dt = tpr_at(y, S[s]["arm"], grid) - tpr_at(y, S[s]["control"], grid)
            ax_a.plot(grid, dt, color=color[s], lw=1.3, label=f"seed {s[1:]}")
        ax_a.set_xscale("log")
        ax_a.axhline(0.0, color=plots.BASELINE_COLOR, lw=0.8)
        ax_a.set_xlabel("background efficiency (false-positive rate)")
        ax_a.set_ylabel("gain in signal efficiency,\nstop minus epoch 200")
        ax_a.legend(fontsize=7, loc="upper left")
        ax_a.set_title("(a)", loc="left", fontsize=9)
        for s in SEEDS:
            for k, ls, mfc, lab in (("arm", "-", None, f"stop (epoch {R[s]['val_final']['epoch']})"),
                                    ("control", "--", "white", "epoch 200 (E001 final)")):
                r = reliability(y, S[s][k])
                pm = np.array([b[0] for b in r["bins"]])
                dev = np.array([b[0] - b[1] for b in r["bins"]])
                ax_b.plot(pm, dev, color=color[s], lw=1.2, ls=ls, marker="o", ms=3, mfc=mfc or color[s],
                          label=f"seed {s[1:]}, {lab}, ECE {r['ece']:.4f}")
        ax_b.axhline(0.0, color=plots.BASELINE_COLOR, lw=0.8)
        ax_b.set_xlabel("mean predicted probability in the bin (20 equal-count bins)")
        ax_b.set_ylabel("predicted minus observed\nsignal fraction")
        ax_b.legend(fontsize=7, loc="lower center", ncol=1)
        ax_b.set_ylim(-0.06, 0.04)
        ax_b.set_title("(b)", loc="left", fontsize=9)
        print(plots.save(fig, out / "e002-score-region-and-calibration"))


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else OUT)

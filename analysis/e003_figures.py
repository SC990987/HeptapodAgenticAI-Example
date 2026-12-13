"""E003 (q005) figures for the I001 report: the five final runs on validation (read-only; no test data).

    python analysis/e003_figures.py [figures_dir]

Default output: reports/I001-dn-complete-below-table-1/figures/. PNG and PDF of two figures that extend E002's four
(e002-*) from two seeds to five; they replace none of them. Seeds keep E002's colours (seed 1 blue, seed 2 orange).
  e003-five-seed-curves     by epoch, epochs 1-200 from baldi2014-dn-all-200/e5ba492053-sN and 201-stop from
                            baldi2014-dn-all-published/21642f2c1e-sN:
                            (a) validation AUC of the live weights, with the first MonitorBased trigger, the
                                post-April-2015 stop and the 2014-rule stop marked;
                            (b) each seed's validation AUC minus the five-seed mean (epochs all five reached);
                            (c) cumulative MonitorBased stop signals (the 2014 rule stops on the 200th);
                            (d) validation AUC at epoch 200 and at the 2014-rule stop (the protocol checkpoint), per
                                seed with 95% DeLong intervals, and the five-seed mean +- SD at the stop;
  e003-five-seed-regions    (a) AUC gain within each decile of the 13 continuous inputs, stop minus epoch 200, one
                                dot per decile and seed; dashed lines: whole-split gain per seed;
                            (b) within-bin validation AUC at the stop minus the five-seed mean of that bin, for the
                                130 deciles and the 3 b-tag bins, per seed;
                            (c) mean predicted probability minus observed signal fraction in 20 equal-count score
                                bins at the stop, per seed (ECE in the legend; epoch-200 ECE in brackets).
The test split is never read; nothing is written into run directories.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e001_val_slices import F, ROOT, load_val, quantile_bins, reliability  # noqa: E402
from e002_val_slices import CONTINUOUS, saved_scores  # noqa: E402
from e003_curves import ARM, CTRL, SEEDS, joined  # noqa: E402
from i001_evidence_figures import LABEL, decile_auc  # noqa: E402

from labmind import plots  # noqa: E402
from labmind.metrics import roc_auc  # noqa: E402
from labmind.stats import auc_ci  # noqa: E402

from higgs import stopping  # noqa: E402

OUT = ROOT / "reports/I001-dn-complete-below-table-1/figures"
LR_FLOOR_EPOCH = 541


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    R = {s: joined(s) for s in SEEDS}
    color = {s: plots.PALETTE[i] for i, s in enumerate(SEEDS)}
    X, y = load_val()
    S = {s: {"control": saved_scores(CTRL[s], "val", y), "arm": saved_scores(ARM[s], "val", y)} for s in SEEDS}

    # ------------------------------------------------------------ figure 1: curves, spread, stopping, protocol values
    with plots.style() as Figure:
        fig = Figure(figsize=(6.4, 10.2), layout="constrained")
        gs = fig.add_gridspec(4, 1, height_ratios=[1.25, 1.0, 1.0, 1.05])
        ax_a = fig.add_subplot(gs[0])
        ax_b = fig.add_subplot(gs[1], sharex=ax_a)
        ax_c = fig.add_subplot(gs[2], sharex=ax_a)
        ax_d = fig.add_subplot(gs[3])
        n = min(len(R[s]["auc"]) for s in SEEDS)
        mean_curve = np.mean([R[s]["auc"][:n] for s in SEEDS], axis=0)
        for s, r in R.items():
            ep, st = r["ep"], r["summary"]["stopping"]
            ax_a.plot(ep, r["auc"], color=color[s], lw=0.9, label=f"seed {s[1:]} (stop: epoch {st['stop_epoch']})")
            for e, mk in ((st["first_trigger_epoch"], "v"), (st["post2015_stop_epoch"], "s"), (st["stop_epoch"], "o")):
                ax_a.plot([e], [r["auc"][e - 1]], ls="none", marker=mk, ms=6, mfc="white", mec=color[s], mew=1.3,
                          zorder=5)
            ax_b.plot(np.arange(1, n + 1), r["auc"][:n] - mean_curve, color=color[s], lw=0.9, label=f"seed {s[1:]}")
            rep = stopping.replay(r["obj"], patience=10, rel=1e-5, rule="pylearn2_2014", max_signals=200)
            ax_c.plot(ep, np.cumsum(np.array(rep["countdowns"]) <= 0), color=color[s], lw=1.2, label=f"seed {s[1:]}")
        for mk, lab in (("v", "first MonitorBased trigger"), ("s", "post-April-2015 stop"), ("o", "2014-rule stop")):
            ax_a.add_line(Line2D([], [], ls="none", marker=mk, ms=5.5, mfc="white", mec=plots.BASELINE_COLOR, mew=1.2,
                                 label=lab))
        ax_a.set_ylim(0.84, 0.89)
        ax_a.set_ylabel("validation AUC\n(higher is better)")
        ax_a.legend(fontsize=6.5, loc="lower right", ncol=2)
        ax_b.axhline(0.0, color=plots.BASELINE_COLOR, lw=0.8)
        ax_b.set_ylim(-0.006, 0.006)
        ax_b.set_ylabel("validation AUC minus\nthe five-seed mean")
        ax_b.annotate(f"epochs 1-{n} (reached by all five seeds)", (0.62, 0.90), xycoords="axes fraction", fontsize=7,
                      color=plots.BASELINE_COLOR)
        ax_c.axhline(200, color=plots.BASELINE_COLOR, lw=0.9, ls="--")
        ax_c.annotate("200th signal: the 2014 rule stops", (10, 200), xytext=(0, -11), textcoords="offset points",
                      fontsize=7, color=plots.BASELINE_COLOR)
        ax_c.set_ylabel("MonitorBased stop signals\n(cumulative)")
        ax_c.set_xlabel("epoch")
        ax_c.legend(fontsize=7, loc="upper left", bbox_to_anchor=(0.0, 0.88))
        for ax in (ax_a, ax_b, ax_c):
            for e in (200, LR_FLOOR_EPOCH):
                ax.axvline(e, color=plots.BASELINE_COLOR, lw=0.7, ls=":")
        ax_a.annotate("epoch 200", (200, 0.8875), xytext=(3, 0), textcoords="offset points", fontsize=7,
                      color=plots.BASELINE_COLOR)
        ax_a.annotate("lr floor (epoch 541)", (LR_FLOOR_EPOCH, 0.8875), xytext=(3, 0), textcoords="offset points",
                      fontsize=7, color=plots.BASELINE_COLOR)
        # (d) protocol values per seed
        stop_aucs = []
        for i, s in enumerate(SEEDS):
            c0, c1 = auc_ci(y, S[s]["control"]), auc_ci(y, S[s]["arm"])
            stop_aucs.append(c1["auc"])
            x0, x1 = i + 1 - 0.15, i + 1 + 0.15
            ax_d.plot([x0, x1], [c0["auc"], c1["auc"]], color=color[s], lw=0.8, alpha=0.6)
            ax_d.errorbar([x0], [c0["auc"]], yerr=[[c0["auc"] - c0["ci_low"]], [c0["ci_high"] - c0["auc"]]], ls="none",
                          marker="o", ms=4.5, mfc="white", mec=color[s], ecolor=color[s], elinewidth=1.0, capsize=2)
            ax_d.errorbar([x1], [c1["auc"]], yerr=[[c1["auc"] - c1["ci_low"]], [c1["ci_high"] - c1["auc"]]], ls="none",
                          marker="o", ms=4.5, color=color[s], elinewidth=1.0, capsize=2)
        m, sd = float(np.mean(stop_aucs)), float(np.std(stop_aucs, ddof=1))
        ax_d.axhspan(m - sd, m + sd, color=plots.BASELINE_COLOR, alpha=0.10, lw=0)
        ax_d.axhline(m, color=plots.BASELINE_COLOR, lw=0.9)
        ax_d.set_xticks(range(1, 6), [f"seed {s[1:]}" for s in SEEDS])
        ax_d.set_xlim(0.5, 5.5)
        ax_d.set_ylim(0.8535, 0.888)
        ax_d.set_ylabel("validation AUC\n(95% DeLong interval)")
        ax_d.add_line(Line2D([], [], ls="none", marker="o", ms=4.5, mfc="white", mec=plots.BASELINE_COLOR,
                             label="epoch 200 (dn_all_200, final)"))
        ax_d.add_line(Line2D([], [], ls="none", marker="o", ms=4.5, color=plots.BASELINE_COLOR,
                             label="2014-rule stop (protocol checkpoint)"))
        ax_d.add_line(Line2D([], [], color=plots.BASELINE_COLOR, lw=0.9,
                             label=f"five-seed mean at the stop, {m:.4f} (band: +- SD {sd:.4f})"))
        ax_d.legend(fontsize=7, loc="lower center", ncol=2)
        for ax, lab in zip((ax_a, ax_b, ax_c, ax_d), "abcd"):
            ax.set_title(f"({lab})", loc="left", fontsize=9)
        print(plots.save(fig, out / "e003-five-seed-curves"))

    # ------------------------------------------------------------ figure 2: regions and calibration
    btag = np.minimum((X[:, [F[f"jet{j}_btag"] for j in range(1, 5)]] > 0).sum(axis=1), 3)
    with plots.style() as Figure:
        fig = Figure(figsize=(6.4, 9.0), layout="constrained")
        ax_a, ax_b, ax_c = fig.subplots(3, 1)
        rng = np.random.default_rng(0)
        within = {s: [] for s in SEEDS}  # within-bin AUC at the stop, 130 deciles then the b-tag bins
        for j, v in enumerate(CONTINUOUS):
            xv = X[:, F[v]]
            for i, s in enumerate(SEEDS):
                arm = decile_auc(y, S[s]["arm"], xv)
                gain = arm - decile_auc(y, S[s]["control"], xv)
                within[s].extend(arm.tolist())
                ax_a.plot(j + (i - 2) * 0.16 + rng.uniform(-0.03, 0.03, 10), gain, ls="none", marker="o", ms=2.4,
                          color=color[s], alpha=0.85, label=f"seed {s[1:]}" if j == 0 else None)
        for s in SEEDS:
            within[s].extend(roc_auc(y[btag == b], S[s]["arm"][btag == b]) for b in np.unique(btag))
            ax_a.axhline(roc_auc(y, S[s]["arm"]) - roc_auc(y, S[s]["control"]), color=color[s], lw=0.8, ls="--")
        ax_a.set_xticks(range(len(CONTINUOUS)), [LABEL.get(v, v) for v in CONTINUOUS], rotation=45, ha="right",
                        fontsize=8)
        ax_a.set_ylim(0.008, 0.032)
        ax_a.set_ylabel("AUC gain within decile,\nstop minus epoch 200")
        ax_a.legend(fontsize=7, loc="upper left", ncol=5)
        W = np.array([within[s] for s in SEEDS])
        D = W - W.mean(axis=0)
        for i, s in enumerate(SEEDS):
            ax_b.plot(i + 1 + rng.uniform(-0.22, 0.22, D.shape[1]), D[i], ls="none", marker="o", ms=2.0,
                      color=color[s], alpha=0.6)
            ax_b.plot([i + 1 - 0.3, i + 1 + 0.3], [roc_auc(y, S[s]["arm"]) - np.mean([roc_auc(y, S[t]["arm"]) for t in SEEDS])] * 2,
                      color=plots.INK, lw=1.4)
        ax_b.axhline(0.0, color=plots.BASELINE_COLOR, lw=0.8)
        ax_b.set_xticks(range(1, 6), [f"seed {s[1:]}" for s in SEEDS])
        ax_b.set_xlim(0.5, 5.5)
        ax_b.set_ylabel("within-bin AUC at the stop\nminus the five-seed mean")
        ax_b.annotate(f"{D.shape[1]} bins per seed (130 deciles, {D.shape[1] - 130} b-tag bins); black bar: whole split",
                      (0.40, 0.93), xycoords="axes fraction", fontsize=7, color=plots.BASELINE_COLOR)
        for s in SEEDS:
            r1, r0 = reliability(y, S[s]["arm"]), reliability(y, S[s]["control"])
            pm = np.array([b[0] for b in r1["bins"]])
            dev = np.array([b[0] - b[1] for b in r1["bins"]])
            ax_c.plot(pm, dev, color=color[s], lw=1.1, marker="o", ms=2.6,
                      label=f"seed {s[1:]}: ECE {r1['ece']:.4f} (epoch 200: {r0['ece']:.4f})")
        ax_c.axhline(0.0, color=plots.BASELINE_COLOR, lw=0.8)
        ax_c.set_ylim(-0.03, 0.012)
        ax_c.set_xlabel("mean predicted probability in the bin (20 equal-count bins), 2014-rule stop")
        ax_c.set_ylabel("predicted minus observed\nsignal fraction")
        ax_c.legend(fontsize=6.5, loc="lower center", ncol=2)
        for ax, lab in zip((ax_a, ax_b, ax_c), "abc"):
            ax.set_title(f"({lab})", loc="left", fontsize=9)
        print(plots.save(fig, out / "e003-five-seed-regions"))


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else OUT)

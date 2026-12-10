"""I001 evidence figures, from validation data only (checkpoints are read; nothing is written into run dirs).

    python analysis/i001_evidence_figures.py [figures_dir]

Default output: reports/I001-dn-complete-below-table-1/figures/. Writes PNG and PDF of:
  error-by-region   (a) AUC within deciles of m_wwbb for the es_trigger (epoch 67/92) and final (epoch 200)
                        checkpoints of both seeds;
                    (b) the AUC gain from es_trigger to final within each decile of the 13 continuous inputs
                        (7 high-level masses, lepton pT, missing-energy magnitude, jet 1-4 pT), one dot per
                        decile and seed;
  noise-floor-probe validation AUC of the es_trigger, final and val-selected best checkpoints, and of the
                    weight average of best and final, one dot per seed, against the 0.881 threshold.
Uses the loaders of analysis/e001_val_slices.py. The test split is never read.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e001_val_slices import F, ROOT, RUNS, load_state, load_val, quantile_bins, scores_from_state  # noqa: E402

from labmind import plots  # noqa: E402
from labmind.metrics import roc_auc  # noqa: E402

OUT = ROOT / "reports/I001-dn-complete-below-table-1/figures"
CONTINUOUS = ["m_jj", "m_jjj", "m_lv", "m_jlv", "m_bb", "m_wbb", "m_wwbb", "lepton_pt",
              "missing_energy_magnitude", "jet1_pt", "jet2_pt", "jet3_pt", "jet4_pt"]
LABEL = {"missing_energy_magnitude": "MET", "lepton_pt": "lepton pT"} | {f"jet{i}_pt": f"jet{i} pT" for i in range(1, 5)}


def decile_auc(y: np.ndarray, p: np.ndarray, x: np.ndarray) -> np.ndarray:
    idx, _ = quantile_bins(x, 10)
    return np.array([roc_auc(y[idx == b], p[idx == b]) for b in range(10)])


def main(out: Path) -> None:
    X, y = load_val()
    S = {}
    for s, d in RUNS.items():
        best, last = load_state(d, "best")["model"], load_state(d, "last")["model"]
        avg = {k: (best[k] + last[k]) / 2 for k in best}
        S[s] = {"es_trigger": scores_from_state(d, load_state(d, "es_trigger")["model"], X),
                "final": scores_from_state(d, last, X),
                "best": scores_from_state(d, best, X),
                "avg": scores_from_state(d, avg, X)}
        print(s, {k: round(roc_auc(y, v), 5) for k, v in S[s].items()})
    out.mkdir(parents=True, exist_ok=True)
    seeds = list(RUNS)

    with plots.style() as Figure:
        fig = Figure(figsize=(6.4, 6.4), layout="constrained")
        ax_a, ax_b = fig.subplots(2, 1)
        x = X[:, F["m_wwbb"]]
        for i, s in enumerate(seeds):
            c = plots.PALETTE[i]
            ax_a.plot(range(1, 11), decile_auc(y, S[s]["final"], x), color=c, lw=1.5, marker="o", ms=3,
                      label=f"seed {s[1:]}, epoch 200 (final)")
            ax_a.plot(range(1, 11), decile_auc(y, S[s]["es_trigger"], x), color=c, lw=1.2, ls="--", marker="o",
                      ms=3, mfc="white", label=f"seed {s[1:]}, first trigger (es_trigger)")
        ax_a.set_xticks(range(1, 11))
        ax_a.set_xlabel("decile of m_wwbb (1 = lowest)")
        ax_a.set_ylabel("validation AUC within decile\n(higher is better)")
        ax_a.legend(fontsize=7, loc="lower right")
        ax_a.set_title("(a)", loc="left", fontsize=9)

        for s in seeds:
            fa, ea = decile_auc(y, S[s]["final"], x), decile_auc(y, S[s]["es_trigger"], x)
            print(f"{s} m_wwbb decile AUC: final {fa.min():.4f}-{fa.max():.4f} (decile 1: {fa[0]:.4f}, 10: {fa[-1]:.4f});"
                  f" es_trigger {ea.min():.4f}-{ea.max():.4f}")
        rng = np.random.default_rng(0)
        gains = {s: [] for s in seeds}
        for j, v in enumerate(CONTINUOUS):
            xv = X[:, F[v]]
            for i, s in enumerate(seeds):
                gain = decile_auc(y, S[s]["final"], xv) - decile_auc(y, S[s]["es_trigger"], xv)
                gains[s].append(gain)
                ax_b.plot(j + (i - 0.5) * 0.3 + rng.uniform(-0.06, 0.06, 10), gain, ls="none", marker="o", ms=3,
                          color=plots.PALETTE[i], alpha=0.8, label=f"seed {s[1:]}" if j == 0 else None)
        for s in seeds:
            g = np.concatenate(gains[s])
            print(f"{s} per-decile AUC gain epoch 200 - es_trigger over {len(g)} bins: min {g.min():+.4f}, "
                  f"median {np.median(g):+.4f}, max {g.max():+.4f}; whole-split gain "
                  f"{roc_auc(y, S[s]['final']) - roc_auc(y, S[s]['es_trigger']):+.4f}")
        ax_b.axhline(0.0, color=plots.BASELINE_COLOR, lw=0.8)
        ax_b.set_xticks(range(len(CONTINUOUS)), [LABEL.get(v, v) for v in CONTINUOUS], rotation=45, ha="right",
                        fontsize=8)
        ax_b.set_ylabel("AUC gain within decile,\nepoch 200 minus es_trigger")
        ax_b.legend(fontsize=7, loc="lower right")
        ax_b.set_title("(b)", loc="left", fontsize=9)
        print(plots.save(fig, out / "error-by-region"))

    with plots.style() as Figure:
        fig = Figure(figsize=(6.4, 3.4), layout="constrained")
        ax = fig.subplots()
        cats = [("es_trigger", "first trigger\n(epoch 67 / 92)"), ("final", "epoch 200\n(final)"),
                ("best", "val-selected best\n(epoch 181 / 195)"), ("avg", "weight average\nof best and final")]
        for i, s in enumerate(seeds):
            ax.plot([k + (i - 0.5) * 0.12 for k in range(len(cats))], [roc_auc(y, S[s][c]) for c, _ in cats],
                    ls="none", marker="o", ms=6, color=plots.PALETTE[i], label=f"seed {s[1:]}")
        ax.axhline(0.881, color=plots.BASELINE_COLOR, lw=1.0, ls="--")
        ax.annotate("reproduction threshold 0.881 (E001 rule, test AUC)", (-0.3, 0.881), xytext=(0, -11),
                    textcoords="offset points", fontsize=8, color=plots.BASELINE_COLOR)
        ax.set_xticks(range(len(cats)), [lab for _, lab in cats], fontsize=8)
        ax.set_xlim(-0.4, len(cats) - 0.6)
        ax.set_ylim(0.850, 0.885)
        ax.set_ylabel("validation AUC\n(higher is better)")
        ax.legend(loc="lower right")
        print(plots.save(fig, out / "noise-floor-probe"))


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else OUT)

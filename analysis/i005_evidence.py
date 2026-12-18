"""I005's evidence figure: logged weight-EMA val AUC minus the live weights' val AUC at the same evaluation.

Issue I005 (memory/issues/I005-batchnorm-ema-readouts-use-live-statistics.md): before the fix, the code read each
weight EMA with the live network's BatchNorm running statistics. This script reads only what the runs logged
(metrics.jsonl of I003's screen, queue q012, full training data, 40 epochs, seeds 1-3) and plots, for the BatchNorm
arms (E025) and the LayerNorm arms (E024) of beds A (dropout 0.1, weight decay 1e-4), C (weight decay 4e-2) and D
(weight decay 2e-2), the logged EMA readout minus the live val AUC at every epoch, for the 1-epoch and the 5-epoch EMA.
LayerNorm keeps no running statistics, so its EMA readouts are correct by construction and show what averaging alone
does. The code reads the EMAs every 5 epochs, at every new best of the live weights and at the stop
(src/higgs/train.py), so an epoch enters the figure when all three seeds logged a readout there; epochs 5, 10, ..., 40
always do. The script also prints the means over the three seeds at those epochs (the numbers in I005's Symptom, from
analysis/i003_screen_diagnosis.py section 4).

No model is evaluated and no test file is opened: only runs/<group>-s<seed>/metrics.jsonl is read.

Usage: python analysis/i005_evidence.py
Writes reports/I005-batchnorm-ema-readouts-use-live-statistics/figures/i005-ema-readout-gap.{png,pdf}.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from labmind import plots

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (1, 2, 3)
GROUPS = {  # (record, bed): run group of q012
    ("E025", "C"): "i003-wd4e-2-bn/66abf80829",
    ("E025", "D"): "i003-wd2e-2-bn/92e932d6a4",
    ("E025", "A"): "i003-dropout01-bn/a19bd4bd39",
    ("E024", "C"): "i003-wd4e-2-ln/e70557712c",
    ("E024", "D"): "i003-wd2e-2-ln/489c1e4dce",
    ("E024", "A"): "i003-dropout01-ln/e195d658fc",
}
BED_LABEL = {"C": "bed C, weight decay 4e-2", "D": "bed D, weight decay 2e-2", "A": "bed A, dropout 0.1"}
BED_COLOR = {"C": plots.PALETTE[0], "D": plots.PALETTE[1], "A": plots.PALETTE[2]}
NORM = {"E025": "BatchNorm", "E024": "LayerNorm"}
FIG = ROOT / "reports/I005-batchnorm-ema-readouts-use-live-statistics/figures/i005-ema-readout-gap"


def evals(group: str, seed: int) -> list[dict]:
    path = ROOT / "runs" / f"{group}-s{seed}" / "metrics.jsonl"
    rows = [json.loads(line) for line in open(path) if line.strip()]
    assert not any(r.get("kind") == "event" and r.get("event") == "resume" for r in rows), path
    ev = sorted((r for r in rows if r.get("kind") == "eval" and r.get("split", "val") == "val"), key=lambda r: r["epoch"])
    assert [r["epoch"] for r in ev] == list(range(1, len(ev) + 1)), path
    return ev


def gaps(group: str) -> dict[str, np.ndarray]:
    """Per window, an array (seeds x epochs) of the logged EMA val AUC minus the live val AUC."""
    out = {}
    per_seed = [evals(group, s) for s in SEEDS]
    n = min(len(ev) for ev in per_seed)
    for k in ("ema1", "ema5"):
        out[k] = np.array([[r[f"auc_{k}"] - r["auc"] if f"auc_{k}" in r else np.nan for r in ev[:n]]
                           for ev in per_seed])
    out["epoch"] = np.arange(1, n + 1)
    out["all"] = ~np.isnan(out["ema1"]).any(axis=0) & ~np.isnan(out["ema5"]).any(axis=0)  # all seeds read the EMAs
    assert out["all"][4::5].all()  # epochs 5, 10, ..., 40
    return out


def main() -> int:
    data = {key: gaps(g) for key, g in GROUPS.items()}
    print("Logged EMA val AUC minus live val AUC, mean over seeds 1-3, at epochs 5, 10, ..., 40 (min to max over these "
          "epochs; negative: the EMA reads below the live weights)")
    print("| arm | bed | 1-epoch EMA | 5-epoch EMA | at epoch 40: 1-epoch / 5-epoch |")
    print("|---|---|---|---|---|")
    for (rec, bed), d in data.items():
        cells = []
        for k in ("ema1", "ema5"):
            m = d[k].mean(axis=0)
            sel = m[4::5]  # epochs 5, 10, ..., 40
            cells.append(f"{sel.min():+.4f} to {sel.max():+.4f}")
        last = [d[k].mean(axis=0)[39] for k in ("ema1", "ema5")]
        print(f"| {rec} {NORM[rec]} | {bed} | {cells[0]} | {cells[1]} | {last[0]:+.4f} / {last[1]:+.4f} |")
    print("\nEpoch 1 (the EMA has seen one epoch of weights), mean over seeds: "
          + "; ".join(f"{rec} {bed}: {d['ema1'].mean(axis=0)[0]:+.4f} / {d['ema5'].mean(axis=0)[0]:+.4f}"
                      for (rec, bed), d in data.items()))

    with plots.style() as Figure:
        fig = Figure(figsize=(7.2, 4.3), layout="constrained")
        axes = fig.subplots(1, 2, sharex=True)
        for ax, k, title in zip(axes, ("ema1", "ema5"), ("(a) 1-epoch EMA", "(b) 5-epoch EMA")):
            ax.axhline(0.0, color=plots.BASELINE_COLOR, lw=0.8)
            for (rec, bed), d in data.items():
                g, ep = d[k][:, d["all"]], d["epoch"][d["all"]]
                ls = "-" if rec == "E025" else "--"
                ax.plot(ep, g.mean(axis=0), color=BED_COLOR[bed], lw=1.5, ls=ls,
                        label=f"{NORM[rec]}, {BED_LABEL[bed]}")
                if rec == "E025":
                    ax.fill_between(ep, g.min(axis=0), g.max(axis=0), color=BED_COLOR[bed], alpha=0.18, lw=0)
            ax.set_title(title)
            ax.set_xlabel("epoch")
        axes[0].set_ylabel("logged EMA val AUC minus live val AUC")
        h, lab = axes[0].get_legend_handles_labels()
        fig.legend(h, lab, loc="outside lower center", ncol=2, fontsize=7)
        plots.save(fig, str(FIG))
    print(f"\nFigure: {FIG.relative_to(ROOT)}.png and .pdf")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

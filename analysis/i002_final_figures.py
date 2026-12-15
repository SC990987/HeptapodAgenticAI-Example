"""Figures of I002's final model (E022) for reports/I002-modern-mlp-peaks-early-then-memorizes/figures/.

1. i002-final-ema-curves: val AUC by epoch of the five E022 runs (seeds 4-8), live weights and 1-epoch weight EMA,
   with the epoch rule 4 kept (`summary.json` ema.best.ema1) marked on the EMA panel. From each run's `metrics.jsonl`
   'eval' records (the EMA is read at every epoch, `runtime.ema_eval_every_epochs: 1`).
2. i002-final-test: test AUC per seed with its DeLong 95% interval for E022's registered checkpoint (`ema1_best`,
   `eval/test@ema1_best.json`) and E003's DN at its final weights (`eval/test.json`), the val AUC of the same
   checkpoints beside them, and the two published values (Baldi et al. 2014, card arxiv:1402.4735: Table 1
   DN/complete 0.885 ± 0.002; Suppl. Table 3 "DN 6 layers", complete features, 0.893).

It reads only files that the registered E022 and E003 readouts read and writes only the figures. CPU, no torch.
Run: .venv.nosync/bin/python analysis/i002_final_figures.py
"""
from __future__ import annotations

import json
import statistics as st
from pathlib import Path

from labmind import plots

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/I002-modern-mlp-peaks-early-then-memorizes/figures"
E022 = {s: ROOT / f"runs/i002-final/e436bf34ef-s{s}" for s in (4, 5, 6, 7, 8)}
E003 = {s: ROOT / f"runs/baldi2014-dn-all-published/21642f2c1e-s{s}" for s in (1, 2, 3, 4, 5)}
TABLE1 = (0.885, 0.002)  # card arxiv:1402.4735, Table 1, DN on complete features (mean, SD over 5 initializations)
SUPPL3 = 0.893  # card arxiv:1402.4735, Suppl. Table 3, "DN 6 layers" on complete features (one value)
YMIN = 0.85  # seed 7's collapse (epochs 40-44) falls below the axis; the caption says so


def evals(run: Path) -> dict[int, dict]:
    """The validation 'eval' records, one per epoch (the last if an epoch was logged twice)."""
    out = {}
    for line in (run / "metrics.jsonl").read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            if r.get("kind") == "eval" and r.get("split", "val") == "val":
                out[int(r["epoch"])] = r
    return out


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def ema_curves() -> None:
    with plots.style() as Figure:
        fig = Figure(figsize=(7.2, 3.4), layout="constrained")
        ax_live, ax_ema = fig.subplots(1, 2, sharey=True)
        for s, run in E022.items():
            ev = evals(run)
            ep = sorted(ev)
            color = plots.PALETTE[1] if s == 7 else plots.PALETTE[0]
            label = "seed 7" if s == 7 else ("seeds 4, 5, 6, 8" if s == 4 else None)
            ax_live.plot(ep, [ev[e]["auc"] for e in ep], color=color, lw=1.0, alpha=0.85, label=label)
            ax_ema.plot(ep, [ev[e]["auc_ema1"] for e in ep], color=color, lw=1.0, alpha=0.85)
            best = load(run / "summary.json")["ema"]["best"]["ema1"]
            kept = int(best["epoch"])
            ax_ema.plot([kept], [ev[kept]["auc_ema1"]], "o", color=color, ms=4)
        ax_live.set_title("live weights")
        ax_ema.set_title("1-epoch weight EMA")
        for ax in (ax_live, ax_ema):
            ax.set_xlabel("epoch")
            ax.set_xlim(0, 121)
            ax.set_ylim(YMIN, 0.896)
        ax_live.set_ylabel("validation AUC (higher is better)")
        ax_live.legend(loc="lower right")
        plots.save(fig, str(OUT / "i002-final-ema-curves"))


def test_comparison() -> None:
    groups = [("E003's DN\n(final weights)", E003, "test.json", "val.json", plots.BASELINE_COLOR),
              ("E022\n(ema1_best)", E022, "test@ema1_best.json", "val@ema1_best.json", plots.PALETTE[0])]
    with plots.style() as Figure:
        fig = Figure(figsize=(5.6, 3.8), layout="constrained")
        ax = fig.subplots()
        lo, hi = TABLE1[0] - TABLE1[1], TABLE1[0] + TABLE1[1]
        ax.axhspan(lo, hi, color=plots.GRID, alpha=0.6, lw=0)
        ax.axhline(TABLE1[0], color=plots.INK_2, lw=0.8, ls="--")
        ax.text(1.62, TABLE1[0], "Table 1 DN/complete\n0.885 ± 0.002", va="center", fontsize=7, color=plots.INK_2)
        ax.axhline(SUPPL3, color=plots.INK_2, lw=0.8, ls=":")
        ax.text(1.62, SUPPL3, "Suppl. Table 3\n\"DN 6 layers\" 0.893", va="center", fontsize=7, color=plots.INK_2)
        for x, (name, runs, test_file, val_file, color) in enumerate(groups):
            tests = []
            for k, run in enumerate(runs.values()):
                t = load(run / "eval" / test_file)
                v = load(run / "eval" / val_file)
                dx = (k - 2) * 0.06
                ax.errorbar([x + dx], [t["auc"]], yerr=[[t["auc"] - t["auc_ci_low"]], [t["auc_ci_high"] - t["auc"]]],
                            fmt="o", color=color, ms=4, lw=1.0, label="test, DeLong 95%" if k == 0 and x == 1 else None)
                ax.plot([x + dx + 0.025], [v["auc"]], "o", mfc="none", mec=color, ms=4,
                        label="validation, same checkpoint" if k == 0 and x == 1 else None)
                tests.append(t["auc"])
            m = st.mean(tests)
            ax.plot([x - 0.2, x + 0.2], [m, m], color=color, lw=1.6)
        ax.set_xticks([0, 1], [g[0] for g in groups])
        ax.set_xlim(-0.5, 2.3)
        ax.set_ylabel("AUC (higher is better)")
        ax.legend(loc="lower right", fontsize=7)
        plots.save(fig, str(OUT / "i002-final-test"))


if __name__ == "__main__":
    ema_curves()
    test_comparison()
    print("wrote", OUT / "i002-final-ema-curves.png", "and", OUT / "i002-final-test.png")

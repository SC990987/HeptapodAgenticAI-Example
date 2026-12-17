"""Figures of the I003 screen (E023-E027, queue q012) for section 4 of the I003 report. Validation only; reads run
files (metrics.jsonl, diagnostics.jsonl), never checkpoints or test data; CPU, no training.

    python analysis/i003_screen_figures.py

Writes PNG and PDF to reports/I003-deep-modern-mlp-collapses-to-constant/figures:
  i003-screen-curves     live val AUC after every epoch (metrics.jsonl 'eval' records), one column per bed (A dropout
                         0.1, C weight decay 4e-2, D weight decay 2e-2, B depth 8), the control and the arms, one line
                         per seed; the top row spans the collapses, the bottom row zooms on 0.84-0.90.
  i003-screen-auc-fall   auc_fall_max (the largest fall of the live val AUC between consecutive epochs, whole run;
                         I003's issue metric) of every seed, by bed and arm, log scale, with the failure bound 0.05;
                         filled markers fail (a collapse or auc_fall_max >= 0.05), open markers pass.
  i003-screen-steps      E023's replays at single steps (diagnostics.jsonl): the batch BCE of each step with the
                         onset bar of rule 2 (mean + 3.2 SD of the 10,000 batch losses before the step), and the
                         update RMS, sqrt(mean(g^2 / max(v_hat, eps^2))), of the first hidden layer's weight matrix and
                         the largest over the weight matrices, with the spike bound 2.3; around the onset step of each
                         replay (E015 s2, E020 s3, E022 s7 by rule 2's definition), around E022 s7's jump in the
                         unlogged steps that end epoch 40 (step 390,054, the first batch BCE there above the largest
                         of the 10,000 before it), and around the depth-8 seed 3's collapse (onset step 40,580 of the
                         onset group 40,576-41,525; rule 2's onset for that run, 35,887, precedes its best val AUC).
Run groups as in analysis/i003_screen_diagnosis.py.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "3")

import json  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from matplotlib.ticker import FuncFormatter, NullFormatter  # noqa: E402

from labmind import plots  # noqa: E402

PLAIN = FuncFormatter(lambda v, _: f"{v:g}")  # 0.5 rather than 5 x 10^-1 on the log axes

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
FIG = ROOT / "reports/I003-deep-modern-mlp-collapses-to-constant/figures"
SEEDS = (1, 2, 3)
GREY, P = plots.BASELINE_COLOR, plots.PALETTE
ARM_STYLE = {  # arm: (label, colour, marker)
    "control": ("control", GREY, "o"),
    "ln": ("LayerNorm (E024)", P[0], "s"),
    "bn": ("BatchNorm (E025)", P[1], "D"),
    "b2": ("beta2 0.95 (E026)", P[2], "^"),
    "lnres": ("LayerNorm + shortcuts (E027)", P[6], "s"),
}
BEDS = [  # bed, title, [(arm, run group, seeds)], control label
    ("A", "A: dropout 0.1 (control E015)", [("control", "i002-dropout01/8ee4930a6d", SEEDS),
                                             ("ln", "i003-dropout01-ln/e195d658fc", SEEDS),
                                             ("bn", "i003-dropout01-bn/a19bd4bd39", SEEDS),
                                             ("b2", "i003-dropout01-b2/4bebfc40a5", SEEDS)]),
    ("C", "C: weight decay 4e-2 (control E020)", [("control", "i002-wd4e-2/c7116377e7", SEEDS),
                                                   ("ln", "i003-wd4e-2-ln/e70557712c", SEEDS),
                                                   ("bn", "i003-wd4e-2-bn/66abf80829", SEEDS),
                                                   ("b2", "i003-wd4e-2-b2/d496aa2a64", SEEDS)]),
    ("D", "D: weight decay 2e-2 (control E014)", [("control", "i002-wd2e-2/87a97516e5", SEEDS),
                                                   ("ln", "i003-wd2e-2-ln/489c1e4dce", SEEDS),
                                                   ("bn", "i003-wd2e-2-bn/92e932d6a4", SEEDS),
                                                   ("b2", "i003-wd2e-2-b2/5cbf7157a0", SEEDS)]),
    ("B", "B: depth 8 (control E008, E023 s3)", [("control", "modern-mlp-adamw-8x512/313046bbf4", (1, 2)),
                                                       ("control", "i003-control-8x512/313046bbf4", (3,)),
                                                       ("lnres", "i003-8x512-ln-res/a21b1de519", SEEDS)]),
]
REPLAYS = [  # title, run, window of steps (first, last), the step marked as the onset
    ("E015 s2 (dropout 0.1)", "i003-replay-dropout01/8ee4930a6d-s2", (28_800, 28_900), 28_872),
    ("E020 s3 (weight decay 4e-2)", "i003-replay-wd4e-2/c7116377e7-s3", (40_000, 40_160), 40_117),
    ("E022 s7: rule 2's onset", "i003-replay-final/e436bf34ef-s7", (380_150, 380_300), 380_226),
    ("E022 s7: the jump, end of epoch 40", "i003-replay-final/e436bf34ef-s7", (389_950, 390_450), 390_054),
    ("depth 8, seed 3: collapse", "i003-control-8x512/313046bbf4-s3", (40_530, 40_630), 40_580),
]


def val_curve(d: Path) -> tuple[np.ndarray, np.ndarray]:
    ev = sorted([r for r in (json.loads(line) for line in open(d / "metrics.jsonl") if line.strip())
                 if r.get("kind") == "eval" and r.get("split", "val") == "val"], key=lambda r: r["epoch"])
    return np.array([r["epoch"] for r in ev]), np.array([r["auc"] for r in ev])


def fails(d: Path) -> tuple[float, bool]:
    rows = [json.loads(line) for line in open(d / "metrics.jsonl") if line.strip()]
    ep, auc = val_curve(d)
    fall = float((auc[:-1] - auc[1:]).max())
    hi = any(r["loss"] >= 0.68 for r in rows if r.get("kind") == "train" and r["epoch"] + 1 >= 2)
    low = bool(((ep >= 2) & (auc < 0.6)).any())
    return fall, bool(hi or low or fall >= 0.05)


def fig_curves() -> None:
    with plots.style() as Figure:
        fig = Figure(figsize=(12.4, 6.4), layout="constrained")
        axs = fig.subplots(2, 4, sharex=True)
        for col, (bed, title, items) in enumerate(BEDS):
            for row in (0, 1):
                ax = axs[row, col]
                seen = set()
                for arm, group, seeds in items:
                    lab, colr, _ = ARM_STYLE[arm]
                    for s in seeds:
                        ep, auc = val_curve(RUNS / f"{group}-s{s}")
                        ax.plot(ep, auc, color=colr, lw=1.2, alpha=0.9,
                                label=lab if (row == 0 and arm not in seen) else None)
                        seen.add(arm)
                if bed == "B":  # the 5x512 network at the same learning rate, for reference
                    for s in (1, 2):
                        ep, auc = val_curve(RUNS / f"modern-mlp-adamw/2e42d05b76-s{s}")
                        ax.plot(ep, auc, color=GREY, lw=1.0, ls=(0, (3, 2)), alpha=0.8,
                                label="5x512, lr 2e-3 (E006)" if row == 0 and s == 1 else None)
                if row == 0:
                    ax.axhline(0.6, color="0.6", lw=0.8, ls=":")
                    ax.set_ylim(0.45, 0.91)
                    ax.set_title(title, fontsize=9.5)
                else:
                    ax.set_ylim(0.84, 0.90)
                    ax.set_xlabel("epoch")
                if col == 0:
                    ax.set_ylabel("val AUC, live weights" + (" (zoom)" if row == 1 else ""))
        fig.legend(*_merge(axs[0, 0], axs[0, 3]), loc="outside lower center", ncol=6, fontsize=8.5)
        plots.save(fig, FIG / "i003-screen-curves")


def fig_auc_fall() -> None:
    with plots.style() as Figure:
        fig = Figure(figsize=(7.6, 5.4), layout="constrained")
        ax = fig.subplots()
        labels, y = [], 0
        for bed, title, items in BEDS:
            by_arm: dict[str, list[Path]] = {}
            for arm, group, seeds in items:
                by_arm.setdefault(arm, []).extend(RUNS / f"{group}-s{s}" for s in seeds)
            for arm, dirs in by_arm.items():
                lab, colr, mk = ARM_STYLE[arm]
                for i, d in enumerate(dirs):
                    fall, fail = fails(d)
                    ax.plot(max(fall, 1e-5), y + (i - (len(dirs) - 1) / 2) * 0.12, mk, ms=5.5,
                            color=colr, mfc=colr if fail else "white", mew=1.2)
                labels.append(f"bed {bed}: {lab}")
                y += 1
            y += 0.6
        pos, y = [], 0.0
        for bed, title, items in BEDS:
            n = len({arm for arm, *_ in items})
            pos.extend([y + k for k in range(n)])
            y += n + 0.6
        ax.set_yticks(pos, labels, fontsize=8)
        ax.invert_yaxis()
        ax.set_xscale("log")
        ax.axvline(0.05, color="0.6", lw=0.8, ls=":")
        ax.text(0.052, pos[0] - 0.4, "fails at 0.05", fontsize=7.5, color="0.4", va="bottom")
        ax.set_xlabel("auc_fall_max: largest fall of the live val AUC between two epochs (log scale)")
        ax.plot([], [], "o", color=GREY, mfc=GREY, label="fails (collapse or fall >= 0.05)")
        ax.plot([], [], "o", color=GREY, mfc="white", mew=1.2, label="passes")
        ax.legend(fontsize=8, loc="lower right")
        plots.save(fig, FIG / "i003-screen-auc-fall")


def load_steps(run: str, a: int, b: int) -> dict:
    """Batch BCE and update RMS of steps a..b, and the onset bar (mean + 3.2 SD of the 10,000 losses before each)."""
    loss, rms, names = [], [], None
    with open(RUNS / run / "diagnostics.jsonl") as fh:
        for line in fh:
            r = json.loads(line)
            if r["kind"] == "start":
                names = r["weight_matrices"]
            elif r["kind"] == "window":
                if r["step"] < a - 10_025:
                    continue
                if r["step"] - r["n_steps"] + 1 > b:
                    break
                loss.extend(zip(range(r["step"] - r["n_steps"] + 1, r["step"] + 1), r["loss_steps"]))
                rms.extend(zip(range(r["step"] - r["n_steps"] + 1, r["step"] + 1),
                               zip(*[r["update_rms_steps"][n] for n in names])))
    steps = np.array([s for s, _ in loss])
    lv = np.array([v for _, v in loss], dtype=np.float64)
    rv = np.array([v for _, v in rms], dtype=np.float64)
    keep = (steps >= a) & (steps <= b)
    bar = np.array([lv[(steps >= s - 10_000) & (steps < s)].mean() + 3.2 * lv[(steps >= s - 10_000) & (steps < s)].std(ddof=1)
                    for s in steps[keep]])
    return {"steps": steps[keep], "loss": lv[keep], "rms": rv[keep], "names": names, "bar": bar}


def fig_steps() -> None:
    with plots.style() as Figure:
        fig = Figure(figsize=(13.6, 5.2), layout="constrained")
        axs = fig.subplots(2, len(REPLAYS), sharex="col")
        for col, (title, run, (a, b), onset) in enumerate(REPLAYS):
            S = load_steps(run, a, b)
            ax, bx = axs[0, col], axs[1, col]
            for x in (ax, bx):
                x.axvspan(onset - 8.5, onset - 0.5, color=P[3], alpha=0.18, lw=0,
                          label="leads 1-8 before the onset" if col == 0 and x is ax else None)
                x.axvline(onset, color="0.35", lw=0.8, ls=":")
            ax.plot(S["steps"], S["loss"], color=INK, lw=0.9, label="batch BCE" if col == 0 else None)
            ax.plot(S["steps"], S["bar"], color=GREY, lw=0.8, ls=(0, (3, 2)),
                    label="bar: mean + 3.2 SD of the 10,000 before" if col == 0 else None)
            ax.set_yscale("log")
            ax.set_title(title, fontsize=9)
            bx.plot(S["steps"], S["rms"].max(1), color=P[1], lw=0.9,
                    label="largest over the weight matrices" if col == 0 else None)
            bx.plot(S["steps"], S["rms"][:, 0], color=P[0], lw=0.9, alpha=0.85,
                    label="first hidden layer (W1)" if col == 0 else None)
            bx.axhline(2.3, color="0.6", lw=0.8, ls=":", label="RMS spike bound 2.3" if col == 0 else None)
            bx.set_yscale("log")
            for x in (ax, bx):  # minor labels only where the axis spans about a decade or less
                lo, hi = x.get_ylim()
                x.yaxis.set_major_formatter(PLAIN)
                x.yaxis.set_minor_formatter(PLAIN if hi / lo < 12 else NullFormatter())
                x.tick_params(axis="y", which="minor", labelsize=7)
            bx.set_xlabel("step")
            bx.ticklabel_format(axis="x", style="plain", useOffset=False)
            for lab in bx.get_xticklabels():
                lab.set_rotation(30)
            if col == 0:
                ax.set_ylabel("batch BCE (log)")
                bx.set_ylabel("update RMS (log)")
        fig.legend(*_merge(axs[0, 0], axs[1, 0]), loc="outside lower center", ncol=6, fontsize=8)
        plots.save(fig, FIG / "i003-screen-steps")


INK = plots.INK


def _merge(*axes):
    """Legend handles and labels of several axes, each label once."""
    h, lab = [], []
    for ax in axes:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in lab:
                h.append(hh)
                lab.append(ll)
    return h, lab


def main() -> int:
    fig_curves()
    fig_auc_fall()
    fig_steps()
    for name in ("i003-screen-curves", "i003-screen-auc-fall", "i003-screen-steps"):
        print(FIG / f"{name}.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

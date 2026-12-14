"""q006 (E006-E010) figures: compute against validation AUC, the late decline, and the 8x512 collapse (validation only).

    python analysis/q006_figures.py [figures_dir] [--threads 3]

Default output: reports/E006-modern-mlp-baseline-5x512-silu-adamw-cos/figures/ (PNG and PDF, labmind.plots style).
  q006-val-auc-vs-active-hours   (a) validation AUC after every epoch against active hours since the run's start (log
                                 scale), every q006 run (two seeds per arm, one hue per arm, the control in grey), with
                                 E003's five DN seeds (epochs 1-200 from baldi2014-dn-all-200, then the continuation,
                                 its hours added) and q007's 6-layer DN seed 1 as it stands (dashed); dots: the
                                 registered readouts (final weights) and E003's stops; (b) validation BCE, the same runs.
  q006-overfitting               by epoch: (a) validation AUC, (b) learning rate, (c) running training BCE (mean of the
                                 epoch's 2000-step records), (d) validation BCE; (e) BCE at fixed weights on a 500,000-row
                                 training subset (rows drawn once from [0, 10M), seed 20261213) against validation BCE, at
                                 the peak (open) and final (filled) weights of every non-collapsed run and for E003's DN
                                 at its stop (diamonds); the diagonal is no generalization gap.
  q006-collapse-and-dead-units   (a) running training BCE per 2000-step record, epochs 1-12, of the two 8x512 runs and
                                 the control; (b) share of silent units per hidden layer at the final weights of every
                                 run, on the first 20,000 validation rows: dead (largest pre-activation below -10) or
                                 constant over the rows (output SD < 1e-6; only 8x512 s2's layer 8, fed by a dead layer);
                                 (c) median |pre-activation| per hidden layer, same weights (log scale, clipped at 0.1).
Checkpoints and logs are only read (on the CPU); nothing is written into run directories; the test split is never read.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from q006_checkpoints import SUBSET_N, SUBSET_SEED, bce, load_xy, logits_of, model_from  # noqa: E402

from labmind import plots  # noqa: E402

from higgs.data import PAPER_RANGES  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/E006-modern-mlp-baseline-5x512-silu-adamw-cos/figures"
SEEDS = ("s1", "s2")
ARMS = {  # label: run group; colours: control grey, the others in the palette's order
    "control 5x512, lr 2e-3 (E006)": "modern-mlp-adamw/2e42d05b76",
    "lr 1e-3 (E007)": "modern-mlp-adamw-lr1e-3/f036f28c2c",
    "lr 4e-3 (E007)": "modern-mlp-adamw-lr4e-3/b3b31322e2",
    "8x512 (E008)": "modern-mlp-adamw-8x512/313046bbf4",
    "120 epochs (E009)": "modern-mlp-adamw-120ep/6f10c8bd25",
    "5x1024, lr 1e-3 (E010)": "modern-mlp-adamw-5x1024-lr1e-3/da618b206c",
}
COLOR = dict(zip(ARMS, (plots.BASELINE_COLOR, plots.PALETTE[0], plots.PALETTE[1], plots.PALETTE[2], plots.PALETTE[6],
                         plots.PALETTE[4])))
DN_COLOR, Q007_COLOR = plots.PALETTE[5], plots.PALETTE[3]
DN_CTRL = {k: ROOT / f"runs/baldi2014-dn-all-200/e5ba492053-s{k}" for k in range(1, 6)}
DN_ARM = {k: ROOT / f"runs/baldi2014-dn-all-published/21642f2c1e-s{k}" for k in range(1, 6)}
Q007 = ROOT / "runs/baldi2014-dn6-all-published/0e71ceec0f-s1"


def iso(ts: str) -> float:
    return datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp()


def read(d: Path) -> dict:
    rows = [json.loads(line) for line in open(d / "metrics.jsonl")]
    ev = [r for r in rows if r.get("kind") == "eval" and r.get("split") == "val"]
    tr = [r for r in rows if r.get("kind") == "train"]
    t0 = iso(json.loads((d / "status.json").read_text())["started_at"])
    n = len(ev)
    by: dict[int, list[float]] = {}
    for r in tr:
        by.setdefault(r["epoch"] + 1, []).append(r["loss"])
    return {"epoch": np.array([r["epoch"] for r in ev]), "auc": np.array([r["auc"] for r in ev]),
            "loss": np.array([r["loss"] for r in ev]), "lr": np.array([r["lr"] for r in ev]),
            "hours": (np.array([r["t"] for r in ev]) - t0) / 3600,
            "train": np.array([np.mean(by.get(e, [np.nan])) for e in range(1, n + 1)]),
            "tr_step": np.array([r["step"] for r in tr]), "tr_loss": np.array([r["loss"] for r in tr]),
            "active_h": json.loads((d / "status.json").read_text())["active_seconds"] / 3600}


def dn_joined(k: int) -> dict:
    """E003 seed k: epochs 1-200 (control) then 201-stop (continuation), hours of the continuation offset by the
    control's active hours (no resumes in either stage, so wall time since each start is active time)."""
    a, b = read(DN_CTRL[k]), read(DN_ARM[k])
    return {"hours": np.concatenate([a["hours"], a["active_h"] + b["hours"]]),
            "auc": np.concatenate([a["auc"], b["auc"]]), "loss": np.concatenate([a["loss"], b["loss"]])}


def fig_hours(R: dict, out: Path) -> None:
    dn = {k: dn_joined(k) for k in DN_ARM}
    q7 = read(Q007)
    with plots.style() as Figure:
        fig = Figure(figsize=(11.0, 5.0), layout="constrained")
        axes = fig.subplots(1, 2)
        for ax, key, ylab, ylim in ((axes[0], "auc", "validation AUC (higher is better)", (0.83, 0.896)),
                                    (axes[1], "loss", "validation BCE (lower is better)", (0.42, 0.70))):
            for k, d in dn.items():
                ax.plot(d["hours"], d[key], color=DN_COLOR, lw=0.9, alpha=0.8,
                        label="DN, 4 hidden layers, 2014 rule (E003), 5 seeds" if k == 1 else None)
                ax.plot(d["hours"][-1], d[key][-1], "o", color=DN_COLOR, ms=4)
            ax.plot(q7["hours"], q7[key], color=Q007_COLOR, lw=1.0, ls="--",
                    label=f"DN, 5 hidden layers (E004), seed 1, running, epoch {int(q7['epoch'][-1])}")
            for lab, g in ARMS.items():
                for i, s in enumerate(SEEDS):
                    d = R[f"{g}-{s}"]
                    ax.plot(d["hours"], d[key], color=COLOR[lab], lw=1.3, label=lab if i == 0 else None)
                    if d[key][-1] > ylim[0] and d[key][-1] < ylim[1]:
                        ax.plot(d["hours"][-1], d[key][-1], "o", color=COLOR[lab], ms=4.5)
            ax.set_xscale("log")
            ax.set_xlim(0.008, 20)
            ax.set_ylim(*ylim)
            ax.set_xlabel("active hours since the run's start (log scale)")
            ax.set_ylabel(ylab)
        axes[0].axhline(0.893, color=plots.INK_2, lw=0.8, ls=":")
        axes[0].text(0.009, 0.8935, "paper's 6-layer DN (5 hidden layers), all features: test AUC 0.893 (Suppl. Table 3)", fontsize=7.5,
                     color=plots.INK_2, va="bottom")
        axes[0].text(17, 0.8312, "8x512: constant output,\nAUC 0.5 (off the axis),\nfrom epochs 4 and 10", fontsize=7.5,
                     color=COLOR["8x512 (E008)"], va="bottom", ha="right")  # lower right: no curve there
        axes[0].set_title("(a) validation AUC after each epoch", loc="left", fontsize=10)
        axes[1].set_title("(b) validation BCE after each epoch", loc="left", fontsize=10)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncol=4, fontsize=7.8)
        print(plots.save(fig, out / "q006-val-auc-vs-active-hours"))


def train_subset_points(R: dict, threads: int) -> dict:
    """Fixed-weight BCE on the 500k training subset and on validation, peak and final weights, and the DN."""
    torch.set_num_threads(threads)
    a, b = PAPER_RANGES["train"]
    rows = np.sort(np.random.default_rng(SUBSET_SEED).choice(np.arange(a, b), SUBSET_N, replace=False))
    Xt, yt = load_xy(rows)
    pts = {}
    for lab, g in ARMS.items():
        if lab.startswith("8x512"):
            continue
        for s in SEEDS:
            run = ROOT / "runs" / f"{g}-{s}"
            for ck, ev in (("best", "val@best.json"), ("last", "val.json")):
                saved = torch.load(run / "checkpoints" / f"{ck}.pt", map_location="cpu", weights_only=True)
                m = model_from(run, saved["model"], "cpu")
                pts[(lab, s, ck)] = (float(bce(yt, logits_of(m, Xt, "cpu")).mean()),
                                     json.loads((run / "eval" / ev).read_text())["loss"])
    for k, run in DN_ARM.items():
        saved = torch.load(run / "checkpoints/last.pt", map_location="cpu", weights_only=True)
        m = model_from(run, saved["model"], "cpu")
        pts[("DN", f"s{k}", "last")] = (float(bce(yt, logits_of(m, Xt, "cpu")).mean()),
                                        json.loads((run / "eval/val.json").read_text())["loss"])
    return pts


def fig_overfitting(R: dict, pts: dict, out: Path) -> None:
    with plots.style() as Figure:
        fig = Figure(figsize=(12.0, 7.2), layout="constrained")
        gs = fig.add_gridspec(2, 3)
        ax_auc, ax_lr, ax_tr = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 0])
        ax_vl, ax_sc = fig.add_subplot(gs[1, 1]), fig.add_subplot(gs[:, 2])
        for lab, g in ARMS.items():
            if lab.startswith("8x512"):
                continue
            for i, s in enumerate(SEEDS):
                d = R[f"{g}-{s}"]
                kw = {"color": COLOR[lab], "lw": 1.2, "label": lab if i == 0 else None}
                ax_auc.plot(d["epoch"], d["auc"], **kw)
                k = int(d["auc"].argmax())
                ax_auc.plot(d["epoch"][k], d["auc"][k], "^", color=COLOR[lab], ms=4)
                if i == 0:
                    ax_lr.plot(d["epoch"], d["lr"], color=COLOR[lab], lw=1.2)
                ax_tr.plot(d["epoch"], d["train"], color=COLOR[lab], lw=1.2)
                ax_vl.plot(d["epoch"], d["loss"], color=COLOR[lab], lw=1.2)
        ax_auc.set_ylim(0.835, 0.875)
        ax_auc.set_ylabel("validation AUC (higher is better)")
        ax_auc.set_title("(a) validation AUC (triangles: each run's peak)", loc="left", fontsize=10)
        ax_lr.set_ylabel("learning rate at the epoch's last step")
        ax_lr.set_title("(b) learning rate (cosine, 1 warm-up epoch)", loc="left", fontsize=10)
        ax_tr.set_ylabel("running training BCE (lower is better)")
        ax_tr.set_title("(c) training BCE, mean of the 2000-step records", loc="left", fontsize=10)
        dn_tr = np.mean([v[0] for kk, v in pts.items() if kk[0] == "DN"])
        ax_tr.axhline(dn_tr, color=DN_COLOR, lw=0.8, ls=":")
        ax_tr.text(122, dn_tr + 0.003, "E003's DN at its stop, 500k training rows", fontsize=7.2, color=DN_COLOR, ha="right")
        ax_vl.set_ylabel("validation BCE (lower is better)")
        ax_vl.set_title("(d) validation BCE", loc="left", fontsize=10)
        ax_vl.set_ylim(0.42, 0.70)
        dn_vl = np.mean([v[1] for kk, v in pts.items() if kk[0] == "DN"])
        ax_vl.axhline(dn_vl, color=DN_COLOR, lw=0.8, ls=":")
        ax_vl.text(122, dn_vl + 0.003, "DN (4 hidden layers) at its stop (E003)", fontsize=7.2, color=DN_COLOR, ha="right")
        for ax in (ax_auc, ax_lr, ax_tr, ax_vl):
            ax.set_xlabel("epoch")
        ax_auc.legend(fontsize=7.2, loc="lower right")
        for (lab, s, ck), (tb, vb) in pts.items():
            if lab == "DN":
                ax_sc.plot(tb, vb, "D", color=DN_COLOR, ms=5, label="DN (4 hidden layers) at its stop (E003)" if s == "s1" else None)
            else:
                ax_sc.plot(tb, vb, "o", ms=5.5, color=COLOR[lab], mfc=COLOR[lab] if ck == "last" else "none", mew=1.2)
        ax_sc.plot([0.27, 0.70], [0.27, 0.70], color=plots.INK_2, lw=0.8, ls="--")
        ax_sc.text(0.418, 0.4105, "no gap", fontsize=7.5, color=plots.INK_2)
        ax_sc.plot([], [], "o", color=plots.INK_2, mfc="none", mew=1.2, label="modern MLP, peak weights")
        ax_sc.plot([], [], "o", color=plots.INK_2, label="modern MLP, final weights")
        ax_sc.set_xlim(0.27, 0.45)
        ax_sc.set_ylim(0.40, 0.70)
        ax_sc.set_xlabel("training-subset BCE at fixed weights (500,000 rows)")
        ax_sc.set_ylabel("validation BCE at the same weights")
        ax_sc.set_title("(e) training subset against validation", loc="left", fontsize=10)
        ax_sc.legend(fontsize=7.2, loc="upper right")
        print(plots.save(fig, out / "q006-overfitting"))


@torch.no_grad()
def layer_stats(threads: int) -> dict:
    torch.set_num_threads(threads)
    Xv, _ = load_xy(PAPER_RANGES["val"])
    Xs = torch.from_numpy(Xv[:20_000])
    st = {}
    for lab, g in ARMS.items():
        for s in SEEDS:
            run = ROOT / "runs" / f"{g}-{s}"
            saved = torch.load(run / "checkpoints/last.pt", map_location="cpu", weights_only=True)
            m = model_from(run, saved["model"], "cpu")
            h, dead, scale = Xs, [], []
            for blk in m.blocks:
                pre = blk.linear(h)
                h = blk.act(pre)
                silent = (pre.max(dim=0).values < -10) | (h.std(dim=0) < 1e-6)  # dead, or constant over rows
                dead.append(silent.float().mean().item())
                scale.append(pre.abs().median().item())
            st[(lab, s)] = (dead, scale)
    return st


def fig_collapse(R: dict, st: dict, out: Path) -> None:
    with plots.style() as Figure:
        fig = Figure(figsize=(12.0, 3.9), layout="constrained")
        ax_c, ax_d, ax_s = fig.subplots(1, 3)
        for lab in ("control 5x512, lr 2e-3 (E006)", "8x512 (E008)"):
            for i, s in enumerate(SEEDS):
                d = R[f"{ARMS[lab]}-{s}"]
                x = d["tr_step"] / (10_000_000 // 1024)
                m = x <= 12
                ax_c.plot(x[m], d["tr_loss"][m], color=COLOR[lab], lw=1.2, ls="-" if i == 0 else "--",
                          label=f"{lab.split(' (')[0]} {s}")
        ax_c.set_xlabel("epoch (2000-step records)")
        ax_c.set_ylabel("running training BCE (lower is better)")
        ax_c.set_title("(a) the 8x512 collapse (solid s1, dashed s2)", loc="left", fontsize=10)
        # no legend in (a): seed 2's jump crossed it; the colours are in the figure legend below
        for (lab, s), (dead, scale) in st.items():
            layers = np.arange(1, len(dead) + 1)
            kw = {"color": COLOR[lab], "lw": 1.2, "marker": "o", "ms": 3, "ls": "-" if s == "s1" else "--",
                  "label": lab if s == "s1" else None}
            ax_d.plot(layers, 100 * np.array(dead), **kw)
            ax_s.plot(layers, scale, **kw)
        ax_d.set_xlabel("hidden layer")
        ax_d.set_ylabel("silent units, % (dead or constant over rows)")
        ax_d.set_title("(b) silent units at the final weights", loc="left", fontsize=10)
        ax_s.set_yscale("log")
        ax_s.set_ylim(0.1, 2e5)
        ax_s.text(6.9, 0.13, "8x512 s2, layer 8:\nconstant input (off the axis)", fontsize=7, ha="right",
                  color=COLOR["8x512 (E008)"])  # left of the dashed line's drop
        ax_s.set_xlabel("hidden layer")
        ax_s.set_ylabel("median |pre-activation| (log scale)")
        ax_s.set_title("(c) activation scale at the final weights", loc="left", fontsize=10)
        handles, labels = ax_d.get_legend_handles_labels()  # below the panels: inside, it covered lines of (b)
        fig.legend(handles, labels, loc="outside lower center", ncol=6, fontsize=7.4)
        print(plots.save(fig, out / "q006-collapse-and-dead-units"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("figures_dir", nargs="?", default=str(OUT))
    ap.add_argument("--threads", type=int, default=3)
    args = ap.parse_args()
    out = Path(args.figures_dir)
    R = {f"{g}-{s}": read(ROOT / "runs" / f"{g}-{s}") for g in ARMS.values() for s in SEEDS}
    fig_hours(R, out)
    fig_overfitting(R, train_subset_points(R, args.threads), out)
    fig_collapse(R, layer_stats(args.threads), out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

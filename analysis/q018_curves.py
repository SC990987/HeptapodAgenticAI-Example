"""q018: learning curves of the object transformers (E034, E041) against the MLP control E035 and E034's 10-epoch
learning-rate checks, from the run logs only (metrics.jsonl, summary.json; read only). Validation records only.

    .venv.nosync/bin/python analysis/q018_curves.py [--json OUT] [--no-figures]

Written 2026-12-19, after q018. The running training BCE of an epoch is the mean of its four 2,000-step 'train' records
(steps 1-8,000 of the epoch's 9,765; each batch's loss before its update, in training mode: for the transformers, which
have no BatchNorm and no dropout, the same function as evaluation mode; for E035's BatchNorm MLP, batch statistics).
Live val BCE, val AUC and the EMA readouts are the epoch's 'eval' record. The gap of an epoch is the live val BCE minus
the running training BCE (positive: the training rows are fitted better than held-out rows). The fixed-weight gap of
the checkpoints is analysis/q018_fit_gap.py.
Sections:
  1. per epoch, the mean over seeds: lr / peak, live, EMA-1 and EMA-5 val AUC, live and EMA-1 val BCE, running training
     BCE, gap;
  2. per run: peaks (epoch, value, lr / peak, share of the schedule's lr integral left after them) and the changes to
     epoch 40; the minimum of the live and EMA-1 val BCE; the running training BCE's fall after them;
  3. the gap at matched epochs and its growth; the 10-epoch checks at their epochs;
  4. post hoc, the observation of lesson batchnorm-mlp-memorizes-late-decay-moves-the-onset-keep-the-ema (the EMA-1 peaks
     about where the running training BCE reaches the run's lowest EMA-1 val BCE) read on the transformers;
  5. weight norms (the logged norms of the linear layers) at the EMA-1 peak and at epoch 40;
  6. time per epoch, and the slow epochs;
  7. the figure q018-learning-curves (PNG and PDF) in the E034 and E041 report folders; its panel (d) is the gap.
"""
from __future__ import annotations

import argparse
import json
import statistics as st
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from higgs.schedules import lr_at

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (1, 2, 3)
GROUPS = {
    "E034": [f"e034-objformer/b3446b2f12-s{s}" for s in SEEDS],
    "E041": [f"e041-objformer-pairs/da6f2828b5-s{s}" for s in SEEDS],
    "E035": [f"i006-control/92e932d6a4-s{s}" for s in SEEDS],
}
CHECKS = {"1e-3": "e034-lrcheck-1e-3/2c65c63894-s1", "2e-3": "e034-lrcheck-2e-3/8e71e8f048-s1",
          "4e-3": "e034-lrcheck-4e-3/1190a6fccd-s1"}
FIG_DIRS = [ROOT / "reports/E034-transformer-over-the-six-objects-with-th/figures",
            ROOT / "reports/E041-object-transformer-with-part-pair-featur/figures"]
CST = timezone(timedelta(hours=-6))
N_TRAIN, BATCH = 10_000_000, 1024


def read(run: str) -> dict:
    d = ROOT / "runs" / run
    cfg_lr = None
    import yaml

    cfg = yaml.safe_load((d / "config.yaml").read_text())
    ev, tr = {}, {}
    for line in (d / "metrics.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r.get("kind") == "eval" and r.get("split") == "val":
            ev[r["epoch"]] = r
        elif r.get("kind") == "train":
            tr.setdefault(r["epoch"] + 1, []).append(r)
    E = sorted(ev)
    assert E == list(range(1, len(E) + 1)), run
    out = {k: np.array([ev[e][k] for e in E], dtype=float) for k in
           ("auc", "loss", "auc_ema1", "loss_ema1", "auc_ema5", "loss_ema5", "lr", "t", "step")}
    out["train"] = np.array([np.mean([x["loss"] for x in tr[e]]) for e in E])
    out["train_last"] = np.array([tr[e][-1]["loss"] for e in E])  # steps 6,001-8,000 of the epoch
    out["n_train_records"] = [len(tr[e]) for e in E]
    wn = sorted(k for k in ev[E[0]] if k.startswith("weight_norm"))
    out["wn_keys"] = wn
    out["wn"] = {k: np.array([ev[e][k] for e in E]) for k in wn}
    out["epochs"] = len(E)
    out["base_lr"] = float(cfg["optim"]["lr"])
    out["sched"] = cfg["schedule"]["lr"]
    out["max_epochs"] = int(cfg["train"]["max_epochs"])
    out["summary"] = json.loads((d / "summary.json").read_text())
    out["gap"] = out["loss"] - out["train"]
    out["gap_ema1"] = out["loss_ema1"] - out["train"]
    del cfg_lr
    return out


def lr_share_after(run: dict) -> np.ndarray:
    """Share of the schedule's lr integral (sum over steps) left after each epoch's end, from the project's lr_at."""
    spe = N_TRAIN // BATCH
    steps = run["max_epochs"] * spe
    lrs = np.array([lr_at(s, s // spe, run["base_lr"], run["sched"], spe, run["max_epochs"]) for s in range(steps)])
    cum = np.cumsum(lrs)
    return 1.0 - cum[np.arange(1, run["max_epochs"] + 1) * spe - 1] / cum[-1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()
    R = {r: read(r) for g in GROUPS.values() for r in g}
    C = {k: read(r) for k, r in CHECKS.items()}
    share = {g: lr_share_after(R[GROUPS[g][0]]) for g in GROUPS}
    out: dict = {"runs": {}, "groups": {}}

    # ------------------------------------------------------------------ 1
    print("== 1. per epoch, mean over seeds 1-3 (gap = live val BCE - running training BCE)")
    for g, runs in GROUPS.items():
        print(f"\n  {g} ({runs[0].split('/')[0]}): epoch | lr/peak | AUC live, EMA-1, EMA-5 | val BCE live, EMA-1 | "
              f"train BCE (running) | gap live, EMA-1")
        peak = R[runs[0]]["base_lr"]
        for e in range(1, 41):
            i = e - 1

            def m(k):
                return float(np.mean([R[r][k][i] for r in runs]))
            if e in (1, 2, 3, 5, 10, 15, 20, 25) or e >= 26:
                print(f"   {e:2d} | {m('lr') / peak:.3f} | {m('auc'):.5f} {m('auc_ema1'):.5f} {m('auc_ema5'):.5f} | "
                      f"{m('loss'):.5f} {m('loss_ema1'):.5f} | {m('train'):.5f} | {m('gap'):+.5f} {m('gap_ema1'):+.5f}")

    # ------------------------------------------------------------------ 2
    print("\n== 2. per run: peaks, minima and the changes to epoch 40")
    print("  run | EMA-1 peak: epoch, AUC, lr/peak, lr integral left | drop to 40 | live peak: epoch, drop to 40 | "
          "EMA-5 peak: epoch, drop | live val BCE min: epoch, rise to 40 | EMA-1 val BCE min: epoch, rise to 40 | "
          "running train BCE: at EMA-1 peak, fall to 40, fall after live val BCE min")
    for g, runs in GROUPS.items():
        rows = []
        for r in runs:
            x = R[r]
            peak = x["base_lr"]
            e1 = int(np.argmax(x["auc_ema1"]))
            el = int(np.argmax(x["auc"]))
            e5 = int(np.argmax(x["auc_ema5"]))
            bl = int(np.argmin(x["loss"]))
            b1 = int(np.argmin(x["loss_ema1"]))
            rec = {"ema1_peak_epoch": e1 + 1, "ema1_peak": x["auc_ema1"][e1], "ema1_peak_lr": x["lr"][e1] / peak,
                   "ema1_peak_share_left": float(share[g][e1]), "ema1_drop": x["auc_ema1"][e1] - x["auc_ema1"][-1],
                   "live_peak_epoch": el + 1, "live_peak": x["auc"][el], "live_drop": x["auc"][el] - x["auc"][-1],
                   "live_peak_lr": x["lr"][el] / peak,
                   "ema5_peak_epoch": e5 + 1, "ema5_drop": x["auc_ema5"][e5] - x["auc_ema5"][-1],
                   "live_bce_min_epoch": bl + 1, "live_bce_min": x["loss"][bl], "live_bce_rise": x["loss"][-1] - x["loss"][bl],
                   "ema1_bce_min_epoch": b1 + 1, "ema1_bce_min": x["loss_ema1"][b1],
                   "ema1_bce_rise": x["loss_ema1"][-1] - x["loss_ema1"][b1],
                   "train_at_ema1_peak": x["train"][e1], "train_fall_after_ema1_peak": x["train"][e1] - x["train"][-1],
                   "train_fall_after_live_bce_min": x["train"][bl] - x["train"][-1], "train_40": x["train"][-1],
                   "live_bce_min_lr": x["lr"][bl] / peak, "live_bce_min_share_left": float(share[g][bl]),
                   "summary_peak": x["summary"]["auc_ema1_peak"], "summary_peak_epoch": x["summary"]["auc_ema1_peak_epoch"]}
            assert rec["ema1_peak_epoch"] == rec["summary_peak_epoch"] and abs(rec["ema1_peak"] - rec["summary_peak"]) < 1e-12
            rows.append(rec)
            out["runs"][r] = rec
            print(f"  {r:36s} | {rec['ema1_peak_epoch']:2d} {rec['ema1_peak']:.5f} {rec['ema1_peak_lr']:.3f} "
                  f"{rec['ema1_peak_share_left']:.4f} | {rec['ema1_drop']:.5f} | {rec['live_peak_epoch']:2d} "
                  f"{rec['live_drop']:.5f} | {rec['ema5_peak_epoch']:2d} {rec['ema5_drop']:.5f} | "
                  f"{rec['live_bce_min_epoch']:2d} {rec['live_bce_rise']:+.5f} | {rec['ema1_bce_min_epoch']:2d} "
                  f"{rec['ema1_bce_rise']:+.5f} | {rec['train_at_ema1_peak']:.5f} {rec['train_fall_after_ema1_peak']:+.5f} "
                  f"{rec['train_fall_after_live_bce_min']:+.5f}")
        agg = {k: (st.mean([rr[k] for rr in rows]), st.stdev([rr[k] for rr in rows])) for k in rows[0]
               if isinstance(rows[0][k], (int, float))}
        out["groups"][g] = agg
        print(f"  {g} mean ± SD: EMA-1 peak epoch {agg['ema1_peak_epoch'][0]:.1f} (lr/peak {agg['ema1_peak_lr'][0]:.3f}, "
              f"lr integral left {agg['ema1_peak_share_left'][0]:.4f}), drop {agg['ema1_drop'][0]:.5f} ± "
              f"{agg['ema1_drop'][1]:.5f}; live peak epoch {agg['live_peak_epoch'][0]:.1f}, drop {agg['live_drop'][0]:.5f}"
              f" ± {agg['live_drop'][1]:.5f}; live val BCE min at epoch {agg['live_bce_min_epoch'][0]:.1f} (lr/peak "
              f"{agg['live_bce_min_lr'][0]:.3f}), rise {agg['live_bce_rise'][0]:+.5f} ± {agg['live_bce_rise'][1]:.5f}; "
              f"running train BCE falls {agg['train_fall_after_live_bce_min'][0]:+.5f} after it and "
              f"{agg['train_fall_after_ema1_peak'][0]:+.5f} after the EMA-1 peak (to {agg['train_40'][0]:.5f})")

    print("\n  2b. the EMA-1 drop split as in lesson read-annealed-adamw-decline-on-a-weight-ema: drop = (lead of the "
          "EMA-1 over the live weights at its peak - lead at 40) - (live AUC at 40 - live AUC at the EMA-1 peak)")
    for g, runs in GROUPS.items():
        parts = []
        for r in runs:
            x, rec = R[r], out["runs"][r]
            e1 = rec["ema1_peak_epoch"] - 1
            lead_pk, lead_40 = x["auc_ema1"][e1] - x["auc"][e1], x["auc_ema1"][-1] - x["auc"][-1]
            live_change = x["auc"][-1] - x["auc"][e1]
            rec.update(lead_at_peak=lead_pk, lead_at_40=lead_40, lost_lead=lead_pk - lead_40,
                       live_change_after_ema1_peak=live_change)
            assert abs((lead_pk - lead_40) - live_change - rec["ema1_drop"]) < 1e-12
            parts.append((rec["ema1_drop"], lead_pk, lead_40, live_change))
            print(f"  {r:36s} drop {rec['ema1_drop']:.5f} = lost lead {lead_pk - lead_40:.5f} (lead {lead_pk:+.5f} at "
                  f"the peak, {lead_40:+.5f} at 40) - live change {live_change:+.5f}; lost lead / drop "
                  f"{(lead_pk - lead_40) / rec['ema1_drop']:.2f}")
        a = np.array(parts)
        print(f"  {g} mean: drop {a[:, 0].mean():.5f}, lost lead {(a[:, 1] - a[:, 2]).mean():.5f}, live change after "
              f"the EMA-1 peak {a[:, 3].mean():+.5f} (lost lead / drop {(a[:, 1] - a[:, 2]).mean() / a[:, 0].mean():.2f})")

    # ------------------------------------------------------------------ 3
    print("\n== 3. the gap (live val BCE - running training BCE), mean ± SD over seeds, at matched epochs")
    for g, runs in GROUPS.items():
        cells = []
        for e in (1, 5, 10, 15, 20, 25, 30, 33, 35, 38, 40):
            v = [R[r]["gap"][e - 1] for r in runs]
            cells.append(f"{e}: {np.mean(v):+.4f}±{np.std(v, ddof=1):.4f}")
        print(f"  {g}: " + "; ".join(cells))
        g30 = [R[r]["gap"][29] for r in runs]
        g40 = [R[r]["gap"][39] for r in runs]
        gp = [R[r]["gap"][out["runs"][r]["ema1_peak_epoch"] - 1] for r in runs]
        print(f"     at the EMA-1 peak {np.mean(gp):+.4f}; growth from the EMA-1 peak to 40 {np.mean(g40) - np.mean(gp):+.4f}"
              f" ({(np.mean(g40) - np.mean(gp)) / (40 - np.mean([out['runs'][r]['ema1_peak_epoch'] for r in runs])):+.5f} "
              f"per epoch); from 30 to 40 {np.mean(g40) - np.mean(g30):+.4f}")
        out["groups"][g]["gap_by_epoch"] = [float(np.mean([R[r]["gap"][e] for r in runs])) for e in range(40)]
        out["groups"][g]["gap_ema1_by_epoch"] = [float(np.mean([R[r]["gap_ema1"][e] for r in runs])) for e in range(40)]
    for k, x in C.items():
        print(f"  check {k} (10 epochs, cosine fitted to them): gap by epoch "
              + " ".join(f"{v:+.4f}" for v in x["gap"]) + f"; running train BCE at 10 {x['train'][-1]:.5f}, live val "
              f"BCE {x['loss'][-1]:.5f}, kept EMA-1 {x['summary']['ema']['best']['ema1']['auc']:.5f}")
    for g in ("E034", "E041"):
        runs = GROUPS[g]
        print(f"  {g} at epoch 10 (lr still {np.mean([R[r]['lr'][9] for r in runs]) / R[runs[0]]['base_lr']:.3f} of its "
              f"peak): gap {np.mean([R[r]['gap'][9] for r in runs]):+.4f}, running train BCE "
              f"{np.mean([R[r]['train'][9] for r in runs]):.5f}; the epoch whose running train BCE first falls below the "
              f"2e-3 check's at 10 ({C['2e-3']['train'][-1]:.5f}): "
              + ", ".join(str(int(np.argmax(R[r]['train'] < C['2e-3']['train'][-1])) + 1) for r in runs)
              + "; gap there " + ", ".join(f"{R[r]['gap'][int(np.argmax(R[r]['train'] < C['2e-3']['train'][-1]))]:+.4f}"
                                           for r in runs))

    # ------------------------------------------------------------------ 4
    print("\n== 4. post hoc: where the running training BCE meets the run's lowest EMA-1 val BCE (lesson's observation)")
    for g, runs in GROUPS.items():
        for r in runs:
            x, rec = R[r], out["runs"][r]
            lo = rec["ema1_bce_min"]
            cross = int(np.argmax(x["train"] < lo)) + 1 if (x["train"] < lo).any() else None
            rec["train_minus_lowest_ema1_bce_at_peak"] = rec["train_at_ema1_peak"] - lo
            rec["train_crosses_lowest_ema1_bce_epoch"] = cross
            print(f"  {r:36s} lowest EMA-1 val BCE {lo:.5f} (epoch {rec['ema1_bce_min_epoch']}); running train BCE at "
                  f"the EMA-1 peak (epoch {rec['ema1_peak_epoch']}) {rec['train_at_ema1_peak']:.5f} "
                  f"({rec['train_at_ema1_peak'] - lo:+.5f}); crosses it at epoch {cross}")

    # ------------------------------------------------------------------ 5
    print("\n== 5. weight norms (logged, live weights): total over the logged matrices and the head, EMA-1 peak -> 40")
    for g, runs in GROUPS.items():
        for r in runs:
            x, rec = R[r], out["runs"][r]
            e1 = rec["ema1_peak_epoch"] - 1
            tot = np.sqrt(sum(x["wn"][k] ** 2 for k in x["wn_keys"]))
            head = [k for k in x["wn_keys"] if k.endswith("head") or k.endswith("_5") or k.endswith("out")]
            hk = head[0] if head else x["wn_keys"][-1]
            print(f"  {r:36s} total {tot[e1]:.2f} -> {tot[-1]:.2f} ({tot[-1] / tot[e1]:.3f}); peak of the total at "
                  f"epoch {int(np.argmax(tot)) + 1}; {hk} {x['wn'][hk][e1]:.3f} -> {x['wn'][hk][-1]:.3f}")

    # ------------------------------------------------------------------ 6
    print("\n== 6. time per epoch (between validation records) and the slow epochs (> 1.10 x the run's median)")
    for g, runs in list(GROUPS.items()) + [("checks", list(CHECKS.values()))]:
        for r in runs:
            x = R[r] if r in R else C[[k for k, v in CHECKS.items() if v == r][0]]
            dt = np.diff(x["t"])
            med = float(np.median(dt))
            slow = [(int(i) + 2, float(dt[i])) for i in np.where(dt > 1.10 * med)[0]]
            when = [datetime.fromtimestamp(x["t"][e - 1], CST).strftime("%H:%M") for e, _ in slow]
            print(f"  {r:36s} median {med:.1f} s, max {dt.max():.1f}; slow epochs: "
                  + (", ".join(f"{e} ({s:.0f} s, ended {w} CST)" for (e, s), w in zip(slow, when)) or "none"))

    out["curves"] = {r: {k: R[r][k].tolist() for k in ("auc", "auc_ema1", "auc_ema5", "loss", "loss_ema1", "train", "gap",
                                                       "lr")} for r in R}
    out["checks"] = {k: {kk: x[kk].tolist() for kk in ("auc", "auc_ema1", "loss", "loss_ema1", "train", "gap", "lr")}
                     for k, x in C.items()}
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1, default=float))
    if not args.no_figures:
        figures(R, C, out)
    return 0


def _band(ax, x, V, color, label=None, ls="-", lw=1.6):
    V = np.asarray(V, dtype=np.float64)
    mu, sd = V.mean(0), V.std(0, ddof=1)
    ax.fill_between(x, mu - sd, mu + sd, color=color, alpha=0.18, lw=0)
    ax.plot(x, mu, color=color, lw=lw, ls=ls, label=label)


def figures(R: dict, C: dict, out: dict) -> None:
    from labmind import plots

    color = {"E034": plots.PALETTE[0], "E041": plots.PALETTE[1], "E035": plots.BASELINE_COLOR}
    label = {"E034": "E034 transformer", "E041": "E041 transformer + pair bias", "E035": "E035 MLP (control)"}
    ep = np.arange(1, 41)
    for d in FIG_DIRS:
        d.mkdir(parents=True, exist_ok=True)
    with plots.style() as Figure:
        fig = Figure(figsize=(10.0, 7.0), layout="constrained")
        axs = fig.subplots(2, 2)
        ax = axs[0, 0]
        for g, runs in GROUPS.items():
            _band(ax, ep, [R[r]["auc_ema1"] for r in runs], color[g], label[g])
            ks = [out["runs"][r]["ema1_peak_epoch"] for r in runs]
            ax.plot(ks, [R[r]["auc_ema1"][k - 1] for r, k in zip(runs, ks)], "o", ms=4, color=color[g])
        ax.set_title("(a) 1-epoch weight EMA, val AUC (dots: kept peaks)")
        ax.set_xlabel("epoch")
        ax.set_ylabel("validation AUC")
        ax.set_xlim(0, 41)
        ax.set_ylim(0.880, 0.912)
        ax.legend(loc="lower right", fontsize=7)
        ax = axs[0, 1]
        for g, runs in GROUPS.items():
            _band(ax, ep, [R[r]["auc_ema1"] - R[r]["auc_ema1"].max() for r in runs], color[g])
            _band(ax, ep, [R[r]["auc"] - R[r]["auc_ema1"].max() for r in runs], color[g], ls="--", lw=1.1)
        ax.axhline(0.0, color=plots.BASELINE_COLOR, lw=0.8, ls=":")
        ax.set_title("(b) val AUC minus the kept EMA-1 peak")
        ax.text(0.02, 0.04, "solid: 1-epoch EMA; dashed: live weights", transform=ax.transAxes, fontsize=7.5,
                color=plots.INK)
        ax.set_xlabel("epoch")
        ax.set_ylabel("AUC difference from the kept peak")
        ax.set_xlim(14, 41)
        ax.set_ylim(-0.012, 0.001)
        ax = axs[1, 0]
        for g, runs in GROUPS.items():
            _band(ax, ep, [R[r]["train"] for r in runs], color[g], label[g])
            _band(ax, ep, [R[r]["loss"] for r in runs], color[g], ls="--", lw=1.1)
        ax.set_title("(c) training and validation BCE")
        ax.text(0.02, 0.04, "solid: running training BCE; dashed: live val BCE", transform=ax.transAxes,
                fontsize=7.5, color=plots.INK)
        ax.set_xlabel("epoch")
        ax.set_ylabel("BCE (nats)")
        ax.set_xlim(0, 41)
        ax.set_ylim(0.345, 0.430)
        ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.07), fontsize=7)
        ax = axs[1, 1]
        for g, runs in GROUPS.items():
            _band(ax, ep, [R[r]["gap"] for r in runs], color[g], label[g])
        for i, k in enumerate(("1e-3", "2e-3", "4e-3")):
            ax.plot(np.arange(1, 11), C[k]["gap"], color=plots.PALETTE[2], ls=":", lw=1.2,
                    label="E034's 10-epoch checks (lr 1e-3, 2e-3, 4e-3)" if i == 0 else None)
        for g, runs in GROUPS.items():
            v = float(np.mean([R[r]["gap"][-1] for r in runs]))
            ax.annotate(f"{v:+.3f}", (40, v), xytext=(4, {"E034": -5, "E041": 5, "E035": 0}[g]),
                        textcoords="offset points", va="center", fontsize=7.5, color=plots.INK)
        ax.axhline(0.0, color=plots.BASELINE_COLOR, lw=0.8, ls=":")
        ax.set_title("(d) gap: live val BCE minus running training BCE")
        ax.set_xlabel("epoch")
        ax.set_ylabel("BCE gap (nats; > 0: training rows fitted better)")
        ax.set_xlim(0, 44)
        ax.legend(loc="upper left", fontsize=7)
        for d in FIG_DIRS:
            plots.save(fig, str(d / "q018-learning-curves"))
    print("\n== 7. figures: " + ", ".join(str((d / 'q018-learning-curves').relative_to(ROOT)) + ".png/.pdf"
                                         for d in FIG_DIRS))


if __name__ == "__main__":
    raise SystemExit(main())

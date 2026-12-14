"""q006 (E006-E010): learning curves, the late decline, the 8x512 collapse and throughput, from the run logs.

    python analysis/q006_curves.py [--json OUT]

Reads each run's metrics.jsonl ('eval' records: val AUC and BCE after every epoch, with the learning rate of the
epoch's last step; 'train' records: mean training BCE and samples/s over each 2000-step interval, i.e. a running
loss under the weights changing within the interval) and status.json. Nothing is written into run directories.

  1. per run: peak val AUC (epoch, value, lr there as a fraction of the peak lr, share of the schedule done), minimum
     val loss (epoch, value), final values, the drop from peak to final, the running train loss at the peak and at
     the end, the gap (val loss - running train loss) at the peak and at the end, and the decline's onset: the first
     epoch after which the 3-epoch running mean of the val AUC stays more than 0.001 below its maximum;
  2. the decline against the schedule: val AUC lost per epoch in successive quarters of the run, with the lr;
  3. the 8x512 collapse: the 2000-step train records around it (loss, lr), the largest rise of the running train
     loss before it, the val AUC / loss of the epochs around it, and the val AUC against the 5x512 control (same
     seed) in each epoch before it;
  4. cumulative AdamW decoupled decay: the product over steps of (1 - lr_t * wd) (the shrink factor of a weight
     with zero gradient) from the logged schedule, per arm;
  5. throughput: per run the median of the 'train' records' samples_per_s against the same network's solo
     one-epoch calibration (median of its 'train' records), seconds per epoch (median eval-to-eval interval), active
     hours; q007's seed 1 (runs/baldi2014-dn6-all-published/0e71ceec0f-s1, batch 100) by hour, beside q006 (until
     q006's last run finished) and alone after it, against its solo calibration, and its seconds per epoch beside
     q006 and alone (q007 was still running: its records are read up to --until, default 2026-12-14T05:45:00Z);
  6. active hours to each run's peak; the active hours at which each E003 DN seed (epochs 1-200 in
     runs/baldi2014-dn-all-200, then the continuation in runs/baldi2014-dn-all-published) first reaches the lowest and
     the highest peak of the modern runs (8x512 aside), and its last val AUC; q007 seed 1's val AUC when q006 ended and as it stands
     (validation, information only: E004's rule decides); training compute (added 2026-12-14 after the q006 rigor
     review): parameters (counted on the network built from each run's config), training samples (the last logged
     step times the batch size), training FLOPs estimated as 6 x parameters x training samples (evaluation passes
     excluded), and wall clock: the q006 runs' active hours beside q007 and an estimate alone (active hours times the
     throughput ratio of section 5), against the DN's active hours (seed 5 ran alone; seeds 1-4 in parallel pairs).
"""
from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from labmind.config import load_yaml

from higgs.model import build_model, count_params
from higgs.schedules import lr_at

ROOT = Path(__file__).resolve().parents[1]
SEEDS = ("s1", "s2")
ARMS = {  # label: (run group, solo calibration run of the same network)
    "control 5x512 lr 2e-3": ("modern-mlp-adamw/2e42d05b76", "calibrate/1a609792d6-s1"),
    "lr 1e-3": ("modern-mlp-adamw-lr1e-3/f036f28c2c", "calibrate/1a609792d6-s1"),
    "lr 4e-3": ("modern-mlp-adamw-lr4e-3/b3b31322e2", "calibrate/1a609792d6-s1"),
    "8x512": ("modern-mlp-adamw-8x512/313046bbf4", "calibrate/a3afab5705-s1"),
    "120 epochs": ("modern-mlp-adamw-120ep/6f10c8bd25", "calibrate/1a609792d6-s1"),
    "5x1024 lr 1e-3": ("modern-mlp-adamw-5x1024-lr1e-3/da618b206c", "calibrate/fd66f6dfbd-s1"),
}
Q007 = ROOT / "runs/baldi2014-dn6-all-published/0e71ceec0f-s1"
Q007_SOLO = "calibrate/7c633cfe84-s1"
WD = 1.0e-4  # optim.weight_decay of configs/modern/mlp_adamw.yaml (weight matrices only)


def iso(ts: str) -> float:
    return datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp()


def read(d: Path) -> tuple[list[dict], list[dict], list[dict]]:
    rows = [json.loads(line) for line in open(d / "metrics.jsonl")]
    return ([r for r in rows if r.get("kind") == "train"], [r for r in rows if r.get("kind") == "eval"],
            [r for r in rows if r.get("kind") == "event"])


def solo_median(run: str) -> float:
    tr, _, _ = read(ROOT / "runs" / run)
    return float(np.median([r["samples_per_s"] for r in tr]))


def epoch_train_loss(tr: list[dict], n_epochs: int) -> np.ndarray:
    """Mean of the running train loss over the 2000-step records of each epoch (index = epoch - 1)."""
    by: dict[int, list[float]] = {}
    for r in tr:
        by.setdefault(r["epoch"] + 1, []).append(r["loss"])
    return np.array([np.mean(by[e]) if e in by else np.nan for e in range(1, n_epochs + 1)])


def onset(auc: np.ndarray, drop: float = 0.001) -> int | None:
    """First epoch after which the 3-epoch running mean stays more than `drop` below its maximum."""
    rm = np.convolve(auc, np.ones(3) / 3, mode="same")
    rm[0], rm[-1] = auc[:2].mean(), auc[-2:].mean()
    below = rm < rm.max() - drop
    for i in range(int(rm.argmax()), len(rm)):
        if below[i:].all():
            return i + 1
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", help="write the numbers to this file")
    ap.add_argument("--until", default="2026-12-14T05:45:00Z",
                    help="read q007's records (still running at the analysis) up to this UTC time, so the numbers do "
                         "not move while it trains")
    args = ap.parse_args()
    until = iso(args.until)
    out: dict = {"runs": {}, "decay": {}, "throughput": {}}
    q006_end = 0.0

    print("1. Curves (val AUC and BCE after each epoch; running train BCE = mean of the epoch's 2000-step records)")
    print("| run | peak val AUC (epoch; lr/peak; share of schedule) | min val loss (epoch) | onset of decline | final val "
          "AUC (drop from peak) | final val loss | running train loss at peak / end | gap val - train at peak / end |")
    print("|---|---|---|---|---|---|---|---|")
    for label, (g, _) in ARMS.items():
        for s in SEEDS:
            d = ROOT / "runs" / f"{g}-{s}"
            tr, ev, events = read(d)
            n = len(ev)
            auc = np.array([r["auc"] for r in ev])
            vl = np.array([r["loss"] for r in ev])
            lr = np.array([r["lr"] for r in ev])
            tl = epoch_train_loss(tr, n)
            peak_lr = max(r["lr"] for r in tr)
            pk, mn = int(auc.argmax()), int(vl.argmin())
            on = onset(auc) if label != "8x512" else None
            q006_end = max(q006_end, ev[-1]["t"])
            rec = {"label": label, "epochs": n, "peak_auc": float(auc[pk]), "peak_epoch": pk + 1,
                   "peak_lr_frac": float(lr[pk] / peak_lr), "peak_share": (pk + 1) / n, "min_loss": float(vl[mn]),
                   "min_loss_epoch": mn + 1, "onset": on, "final_auc": float(auc[-1]), "final_loss": float(vl[-1]),
                   "drop": float(auc[pk] - auc[-1]), "train_at_peak": float(tl[pk]), "train_end": float(tl[-1]),
                   "gap_peak": float(vl[pk] - tl[pk]), "gap_end": float(vl[-1] - tl[-1]),
                   "train_at_min_loss": float(tl[mn]),
                   "onset_lr_frac": float(lr[on - 1] / peak_lr) if on else None,
                   "events": [(e["event"], e.get("epoch")) for e in events]}
            out["runs"][f"{g}-{s}"] = rec
            on_txt = f"{on} (lr/peak {rec['onset_lr_frac']:.2f})" if on else "-"
            print(f"| `{g}-{s}` | {auc[pk]:.5f} ({pk + 1}; {rec['peak_lr_frac']:.2f}; {rec['peak_share']:.2f}) | "
                  f"{vl[mn]:.4f} ({mn + 1}) | {on_txt} | {auc[-1]:.5f} "
                  f"({rec['drop']:+.4f}) | {vl[-1]:.4f} | {tl[pk]:.4f} / {tl[-1]:.4f} | "
                  f"{rec['gap_peak']:+.4f} / {rec['gap_end']:+.4f} |")

    print("\n2. The decline against the schedule: change of val AUC per epoch by quarter of the run (mean lr / peak lr)")
    for label, (g, _) in ARMS.items():
        if label == "8x512":
            continue
        for s in SEEDS:
            tr, ev, _ = read(ROOT / "runs" / f"{g}-{s}")
            auc = np.array([r["auc"] for r in ev])
            lr = np.array([r["lr"] for r in ev])
            peak_lr = max(r["lr"] for r in tr)
            n = len(auc)
            q = [(0, n // 4), (n // 4, n // 2), (n // 2, 3 * n // 4), (3 * n // 4, n)]
            parts = []
            for a, b in q:
                slope = np.polyfit(np.arange(a + 1, b + 1), auc[a:b], 1)[0]
                parts.append(f"epochs {a + 1}-{b}: {slope * 1e3:+.2f}e-3/epoch (lr {lr[a:b].mean() / peak_lr:.2f})")
            print(f"  {g}-{s}: " + "; ".join(parts))
            out["runs"][f"{g}-{s}"]["quarter_slopes"] = parts

    print("\n3. The 8x512 collapse (2000-step running train loss; val after each epoch)")
    for s in SEEDS:
        d = ROOT / "runs" / f"modern-mlp-adamw-8x512/313046bbf4-{s}"
        tr, ev, _ = read(d)
        auc = np.array([r["auc"] for r in ev])
        first_dead = int(np.argmax(auc < 0.51)) + 1  # s1 logged 0.5000019 in epochs 4-6 (a few tied scores), then 0.5
        loss = np.array([r["loss"] for r in tr])
        steps = np.array([r["step"] for r in tr])
        # after the network has learned (running loss first below 0.52), the first 2000-step record whose running
        # loss exceeds 0.60 (the dead network's 0.6913 is far above anything a learning network logs after epoch 1)
        i0 = int(np.argmax(loss < 0.52))
        k = i0 + int(np.argmax(loss[i0:] > 0.60))
        lo = max(0, k - 12)
        print(f"  {s}: val AUC {', '.join(f'e{e + 1} {auc[e]:.4f}' for e in range(max(0, first_dead - 4), first_dead + 1))}"
              f"; val loss {', '.join(f'e{e + 1} {ev[e]['loss']:.4f}' for e in range(max(0, first_dead - 4), first_dead + 1))}")
        print(f"     train records {lo}-{k + 3} (step, epoch, running loss, lr): " + "; ".join(
            f"{steps[i]} e{tr[i]['epoch'] + 1} {loss[i]:.4f} {tr[i]['lr']:.2e}" for i in range(lo, min(len(tr), k + 4))))
        rises = np.diff(loss[i0:k])  # rises of the running loss between learning and the jump record
        j = i0 + int(np.argmax(rises)) + 1
        best_before = float(loss[i0:k].min())
        print(f"     before the jump: running loss reached {best_before:.4f}; its largest rise between two records was "
              f"{rises.max():+.4f} (to step {steps[j]}, epoch {tr[j]['epoch'] + 1}); the jump: step {steps[k]} "
              f"({loss[k - 1]:.4f} -> {loss[k]:.4f}), epoch {tr[k]['epoch'] + 1} of 40, lr {tr[k]['lr']:.2e} "
              f"({tr[k]['lr'] / max(r['lr'] for r in tr):.2f} of peak); after it, running loss "
              f"{loss[k + 1:].min():.4f}-{loss[k + 1:].max():.4f}")
        out["runs"][f"modern-mlp-adamw-8x512/313046bbf4-{s}"]["collapse"] = {
            "first_dead_epoch": first_dead, "jump_step": int(steps[k]), "jump_epoch": tr[k]["epoch"] + 1,
            "loss_before": float(loss[k - 1]), "loss_after": float(loss[k]), "lr": tr[k]["lr"],
            "records": [(int(steps[i]), float(loss[i]), tr[i]["lr"]) for i in range(lo, min(len(tr), k + 4))]}
        _, ev_c, _ = read(ROOT / "runs" / f"modern-mlp-adamw/2e42d05b76-{s}")
        diff = [ev[e]["auc"] - ev_c[e]["auc"] for e in range(first_dead - 1)]
        print(f"     8x512 minus the 5x512 control (same seed) by epoch before the collapse: "
              + ", ".join(f"e{e + 1} {x:+.4f}" for e, x in enumerate(diff)))
        out["runs"][f"modern-mlp-adamw-8x512/313046bbf4-{s}"]["collapse"]["minus_control_by_epoch"] = diff

    print("\n4. Cumulative AdamW decoupled decay (wd 1e-4 on the weight matrices): prod(1 - lr_t wd) over the run")
    for label, (g, _) in ARMS.items():
        d = ROOT / "runs" / f"{g}-s1"
        cfg = load_yaml(d / "config.yaml")
        base, sched = float(cfg["optim"]["lr"]), cfg["schedule"]["lr"]
        spe, me = 10_000_000 // int(cfg["train"]["batch_size"]), int(cfg["train"]["max_epochs"])
        steps = np.arange(spe * me)
        lrs = np.array([lr_at(int(t), int(t // spe), base, sched, spe, me) for t in steps[::50]])
        s_lr = float(lrs.sum() * 50)
        wd = float(cfg["optim"]["weight_decay"])
        out["decay"][label] = {"sum_lr": s_lr, "wd": wd, "shrink": math.exp(-wd * s_lr),
                               "timescale_steps": 1 / (base * wd), "steps": spe * me}
        print(f"  {label}: sum of lr over {spe * me:,} steps {s_lr:.1f}; shrink factor exp(-wd sum lr) = "
              f"{math.exp(-wd * s_lr):.3f}; decay timescale 1/(lr_peak wd) = {1 / (base * wd):,.0f} steps = "
              f"{1 / (base * wd) / (spe * me):.1f} x the run")

    print("\n5. Throughput (median samples_per_s of the 2000-step 'train' records)")
    for label, (g, cal) in ARMS.items():
        solo = solo_median(cal)
        for s in SEEDS:
            d = ROOT / "runs" / f"{g}-{s}"
            tr, ev, _ = read(d)
            st = json.loads((d / "status.json").read_text())
            sps = np.array([r["samples_per_s"] for r in tr])
            t_ev = np.array([r["t"] for r in ev])
            sec_ep = float(np.median(np.diff(t_ev))) if len(t_ev) > 1 else float("nan")
            rec = {"median_sps": float(np.median(sps)), "p10_p90": [float(np.percentile(sps, 10)),
                                                                     float(np.percentile(sps, 90))],
                   "solo": solo, "ratio": float(np.median(sps) / solo), "sec_per_epoch": sec_ep,
                   "active_h": st["active_seconds"] / 3600, "start": st["started_at"], "end": st["finished_at"]}
            out["throughput"][f"{g}-{s}"] = rec
            print(f"  {g}-{s}: median {rec['median_sps'] / 1e3:.1f}k (10-90%: {rec['p10_p90'][0] / 1e3:.0f}-"
                  f"{rec['p10_p90'][1] / 1e3:.0f}k), solo {solo / 1e3:.1f}k -> {rec['ratio']:.0%}; {sec_ep:.1f} s per "
                  f"epoch; active {rec['active_h']:.2f} h ({st['started_at']} to {st['finished_at']})")
    ratios = [v["ratio"] for v in out["throughput"].values()]
    print(f"  q006 runs at {min(ratios):.0%}-{max(ratios):.0%} of their solo median")

    tr, ev, _ = read(Q007)
    tr = [r for r in tr if r["t"] <= until]
    ev = [r for r in ev if r["t"] <= until]
    solo7 = solo_median(Q007_SOLO)
    t0 = iso(json.loads((Q007 / "status.json").read_text())["started_at"])
    t = np.array([r["t"] for r in tr])
    sps = np.array([r["samples_per_s"] for r in tr])
    print(f"  q007 seed 1 (batch 100, 5x300 tanh), solo calibration median {solo7 / 1e3:.1f}k; q006's last eval at "
          f"{datetime.fromtimestamp(q006_end, tz=timezone.utc).isoformat()}")
    hours = []
    for h0 in np.arange(t0, t.max(), 3600):
        m = (t >= h0) & (t < h0 + 3600)
        if m.sum() < 10 or h0 + 3600 > until:  # whole hours only
            continue
        beside = h0 + 3600 <= q006_end
        alone = h0 >= q006_end
        tag = "beside q006" if beside else ("alone" if alone else "mixed")
        hours.append({"start": datetime.fromtimestamp(h0, tz=timezone.utc).isoformat(), "median": float(np.median(sps[m])),
                      "ratio": float(np.median(sps[m]) / solo7), "tag": tag, "n": int(m.sum())})
    for hrec in hours:
        print(f"    hour from {hrec['start'][11:16]}Z: median {hrec['median'] / 1e3:.1f}k ({hrec['ratio']:.0%} of solo; "
              f"{hrec['tag']})")
    bes = (t < q006_end)
    alo = (t >= q006_end)
    out["throughput"]["q007_s1"] = {"solo": solo7, "hours": hours,
                                   "beside_median": float(np.median(sps[bes])),
                                   "alone_median": float(np.median(sps[alo])) if alo.any() else None,
                                   "alone_records": int(alo.sum()),
                                   "alone_span_h": float((t[alo].max() - q006_end) / 3600) if alo.any() else 0.0,
                                   "epochs_beside": int(max(r["epoch"] for r in ev if r["t"] <= q006_end)),
                                   "epoch_now": int(ev[-1]["epoch"]), "until": args.until}
    t_ev = np.array([r["t"] for r in ev])
    dt = np.diff(t_ev)
    sb, sa = float(np.median(dt[t_ev[1:] <= q006_end])), float(np.median(dt[t_ev[:-1] >= q006_end]))
    n_b, n_a = int((t_ev[1:] <= q006_end).sum()), int((t_ev[:-1] >= q006_end).sum())
    ep_b = out["throughput"]["q007_s1"]["epochs_beside"]
    span_b = (q006_end - t0) / 3600
    out["throughput"]["q007_s1"].update({"sec_per_epoch_beside": sb, "sec_per_epoch_alone": sa,
                                         "work_share_beside": ep_b * sa / (span_b * 3600)})
    print(f"  q007 seed 1 seconds per epoch (median eval-to-eval interval): {sb:.1f} beside q006 ({n_b} intervals), "
          f"{sa:.1f} alone after it ({n_a} intervals, to {args.until}); {ep_b} epochs in {span_b:.2f} h beside q006 = "
          f"{ep_b * sa / (span_b * 3600):.2f} of the work alone")
    rb =[h["ratio"] for h in hours if h["tag"] == "beside q006"]
    print(f"  q007 seed 1 beside q006: median {np.median(sps[bes]) / 1e3:.1f}k over the whole overlap "
          f"({np.median(sps[bes]) / solo7:.0%} of solo; hourly medians {min(rb):.0%}-{max(rb):.0%}); alone after "
          f"q006: median {np.median(sps[alo]) / 1e3:.1f}k ({np.median(sps[alo]) / solo7:.0%}) over "
          f"{out['throughput']['q007_s1']['alone_span_h']:.1f} h")
    # combined work while both ran, in solo-run equivalents
    q006_rat = np.array([v["ratio"] for k, v in out["throughput"].items() if k != "q007_s1"])
    w = float(np.median(q006_rat) + np.median(sps[bes]) / solo7)
    out["throughput"]["combined_solo_equivalents"] = w
    print(f"  combined work while both ran (median q006 ratio + q007 ratio): {w:.2f} solo-run equivalents")

    print("\n6. Active hours to the peak; when the DN (E003, epochs 1-200 then the continuation) reaches the modern "
          "peaks; q007 seed 1 as it stands")
    out["hours"] = {"runs": {}, "dn": {}}
    for label, (g, _) in ARMS.items():
        for s in SEEDS:
            d = ROOT / "runs" / f"{g}-{s}"
            _, ev, _ = read(d)
            st = json.loads((d / "status.json").read_text())
            t0 = iso(st["started_at"])
            auc = np.array([r["auc"] for r in ev])
            i = int(auc.argmax())
            rec = {"peak_epoch": int(ev[i]["epoch"]), "peak_auc": float(auc[i]),
                   "h_at_peak": (ev[i]["t"] - t0) / 3600, "h_end": st["active_seconds"] / 3600,
                   "resumes": st.get("resumes")}
            out["hours"]["runs"][f"{g}-{s}"] = rec
            print(f"  {g}-{s}: peak {rec['peak_auc']:.5f} at epoch {rec['peak_epoch']}, {rec['h_at_peak']:.2f} active h "
                  f"(run {rec['h_end']:.2f} h; resumes {rec['resumes']})")
    peaks = [v["peak_auc"] for k, v in out["hours"]["runs"].items() if "8x512" not in k]  # the collapsed arm aside
    lo_pk, hi_pk = min(peaks), max(peaks)
    for k in range(1, 6):
        segs, off = [], 0.0
        for d in (ROOT / f"runs/baldi2014-dn-all-200/e5ba492053-s{k}",
                  ROOT / f"runs/baldi2014-dn-all-published/21642f2c1e-s{k}"):
            _, ev, _ = read(d)
            st = json.loads((d / "status.json").read_text())
            t0 = iso(st["started_at"])
            segs += [(off + (r["t"] - t0) / 3600, r["epoch"], r["auc"]) for r in ev if r.get("split", "val") == "val"]
            off += st["active_seconds"] / 3600
            assert not st.get("resumes"), f"{d} resumed: wall time is not active time"
        h = np.array([x[0] for x in segs])
        ep = np.array([x[1] for x in segs])
        a = np.array([x[2] for x in segs])
        cross = {}
        for thr in (lo_pk, hi_pk):
            j = int(np.argmax(a >= thr)) if (a >= thr).any() else None
            cross[f"{thr:.5f}"] = None if j is None else {"epoch": int(ep[j]), "hours": float(h[j])}
        rec = {"final_auc": float(a[-1]), "final_epoch": int(ep[-1]), "total_h": off, "first_reaches": cross}
        out["hours"]["dn"][f"s{k}"] = rec
        print(f"  DN s{k}: first val AUC >= {lo_pk:.5f} at epoch {cross[f'{lo_pk:.5f}']['epoch']} "
              f"({cross[f'{lo_pk:.5f}']['hours']:.2f} h), >= {hi_pk:.5f} at epoch {cross[f'{hi_pk:.5f}']['epoch']} "
              f"({cross[f'{hi_pk:.5f}']['hours']:.2f} h); last val AUC {rec['final_auc']:.5f} at epoch "
              f"{rec['final_epoch']}, {off:.2f} active h")
    _, ev7, _ = read(Q007)
    ev7 = [r for r in ev7 if r["t"] <= until]
    auc7 = np.array([r["auc"] for r in ev7])
    beside = [r for r in ev7 if r["t"] <= q006_end]
    j = int(auc7.argmax())
    out["hours"]["q007_s1"] = {"epoch_at_q006_end": int(beside[-1]["epoch"]), "auc_at_q006_end": float(beside[-1]["auc"]),
                               "last_epoch": int(ev7[-1]["epoch"]), "last_auc": float(ev7[-1]["auc"]),
                               "max_epoch": int(ev7[j]["epoch"]), "max_auc": float(auc7[j]),
                               "last_t": datetime.fromtimestamp(ev7[-1]["t"], tz=timezone.utc).isoformat()}
    q7 = out["hours"]["q007_s1"]
    print(f"  q007 seed 1 (running; validation, information only): val AUC {q7['auc_at_q006_end']:.5f} at epoch "
          f"{q7['epoch_at_q006_end']} when q006 ended; {q7['last_auc']:.5f} at epoch {q7['last_epoch']} "
          f"({q7['last_t'][:16]}Z), highest so far {q7['max_auc']:.5f} (epoch {q7['max_epoch']})")

    print("\n  Training compute: FLOPs estimated as 6 x parameters x training samples (samples = last logged step x batch "
          "size; evaluation passes excluded); wall clock")
    out["compute"] = {"runs": {}, "dn": {}}

    def compute(d: Path) -> dict:
        cfg = load_yaml(d / "config.yaml")
        _, ev, _ = read(d)
        n_par = count_params(build_model(28, cfg["model"]))
        samples = int(ev[-1]["step"]) * int(cfg["train"]["batch_size"])
        return {"params": n_par, "epochs": int(ev[-1]["epoch"]), "samples": samples, "flops": 6.0 * n_par * samples}

    for k in range(1, 6):
        c = compute(ROOT / f"runs/baldi2014-dn-all-published/21642f2c1e-s{k}")  # global step: epochs 1-200 included
        c["active_h"] = out["hours"]["dn"][f"s{k}"]["total_h"]
        out["compute"]["dn"][f"s{k}"] = c
        print(f"  DN s{k}: {c['params']:,} parameters, {c['epochs']} epochs, {c['samples']:.3e} samples, {c['flops']:.3e} "
              f"FLOPs; {c['active_h']:.2f} active h")
    dn_f = np.array([v["flops"] for v in out["compute"]["dn"].values()])
    dn5 = out["compute"]["dn"]["s5"]
    print(f"  DN, five seeds: {dn_f.min():.3e} to {dn_f.max():.3e} FLOPs (mean {dn_f.mean():.3e}); seed 5, which ran "
          f"alone: {dn5['flops']:.3e} FLOPs, {dn5['active_h']:.2f} active h")
    for label, (g, _) in ARMS.items():
        for s in SEEDS:
            c = compute(ROOT / "runs" / f"{g}-{s}")
            th = out["throughput"][f"{g}-{s}"]
            c["active_h"], c["solo_h_est"] = th["active_h"], th["active_h"] * th["ratio"]
            out["compute"]["runs"][f"{g}-{s}"] = c
            print(f"  {g}-{s}: {c['params']:,} parameters, {c['epochs']} epochs, {c['samples']:.3e} samples, "
                  f"{c['flops']:.3e} FLOPs = {c['flops'] / dn_f.max():.3f}-{c['flops'] / dn_f.min():.3f} of a DN seed's "
                  f"(mean {c['flops'] / dn_f.mean():.3f}; seed 5 {c['flops'] / dn5['flops']:.3f}), DN / this "
                  f"{dn_f.min() / c['flops']:.2f}-{dn_f.max() / c['flops']:.2f} (mean {dn_f.mean() / c['flops']:.2f}); "
                  f"{c['active_h']:.2f} active h beside q007, about {c['solo_h_est']:.2f} h alone = 1/"
                  f"{dn5['active_h'] / c['solo_h_est']:.0f} of DN seed 5's {dn5['active_h']:.2f} h")
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

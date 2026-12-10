"""E001 (q003) learning-curve checks from metrics.jsonl (read-only; no run directory is modified).

    python analysis/e001_curves.py [run_dir ...]

For each run: the L2 term (val objective - val loss), the released script's early-stopping
criterion (pylearn2 MonitorBased, prop_decrease=1e-5, N=10) replayed on the val objective and
on the val loss (first trigger, countdown at epoch 200, number of stop signals, and the earliest
epoch at which the 2014 pylearn2 rule, which stops on the 200th stop signal, could stop),
running train loss vs val loss, the effective step lr/(1-momentum), and the val-AUC trend and
noise at the end of training.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = [ROOT / "runs/baldi2014-dn-all-200/e5ba492053-s1", ROOT / "runs/baldi2014-dn-all-200/e5ba492053-s2"]


def load(run_dir: Path):
    train, val, events = {}, {}, []
    for line in open(run_dir / "metrics.jsonl"):
        r = json.loads(line)
        if r.get("kind") == "train":
            train.setdefault(r["epoch"] + 1, []).append(r["loss"])  # train epoch e (0-based) -> eval epoch e+1
        elif r.get("kind") == "eval" and r.get("split") == "val":
            val[r["epoch"]] = r
        elif r.get("kind") == "event":
            events.append(r)
    return train, val, events


def replay_es(values: list[float], patience: int = 10, rel: float = 1e-5):
    """pylearn2 MonitorBased: reset the countdown when value < (1-rel)*best; returns trigger epoch, countdowns, new-best epochs."""
    best, countdown, trigger, cds, bests = math.inf, patience, None, [], []
    for e, v in enumerate(values, start=1):
        if v < (1.0 - rel) * best:
            countdown = patience
            bests.append(e)
        else:
            countdown -= 1
        best = min(best, v)
        cds.append(countdown)
        if countdown <= 0 and trigger is None:
            trigger = e
    return trigger, cds, bests


def main(dirs):
    for d in dirs:
        d = Path(d)
        train, val, events = load(d)
        ep = sorted(val)
        vloss = np.array([val[e]["loss"] for e in ep])
        vobj = np.array([val[e]["objective"] for e in ep])
        vauc = np.array([val[e]["auc"] for e in ep])
        lr = np.array([val[e]["lr"] for e in ep])
        mom = np.array([val[e]["momentum"] for e in ep])
        tl = np.array([np.mean(train[e]) for e in ep])
        l2 = vobj - vloss
        eff = lr / (1.0 - mom)
        print(f"=== {d.name}  epochs {ep[0]}..{ep[-1]}")
        print(f"L2 term (obj - loss): min {l2.min():.4f} (ep {ep[int(l2.argmin())]}), max {l2.max():.4f} (ep {ep[int(l2.argmax())]}), "
              f"ep1 {l2[0]:.4f}, ep10 {l2[9]:.4f}, ep50 {l2[49]:.4f}, ep100 {l2[99]:.4f}, ep150 {l2[149]:.4f}, ep200 {l2[-1]:.4f}")
        for name, series in (("val_objective", vobj), ("val_loss", vloss)):
            trig, cds, bests = replay_es(list(series))
            last_best = bests[-1] if bests else None
            # pylearn2 of 2013-2014: Or(MonitorBased, EpochCounter(200)) with a lazy any() and an EpochCounter that
            # counts its own calls stops on the 200th epoch with a stop signal (paper card arxiv:1402.4735,
            # Ambiguities 2). Even if every later epoch signalled stop, it could not stop before this epoch.
            # pylearn2 from April 2015 (ea94944): EpochCounter counts epochs from an offset set on its first call,
            # which the lazy Or makes at the first stop signal, so it stops at the first stop signal at least 200
            # epochs after the first trigger.
            signals = sum(1 for c in cds if c <= 0)
            print(f"ES replay on {name}: first trigger epoch {trig}; countdown at ep200 = {cds[-1]}; "
                  f"last new-best epoch {last_best}; new bests after ep150: {[b for b in bests if b > 150]}; "
                  f"stop signals in epochs 1-{len(cds)}: {signals}; earliest stop under the 2014 pylearn2 rule: "
                  f"epoch {len(cds) + 200 - signals}; under the post-April-2015 rule: epoch {trig + 200}")
        print(f"min val loss {vloss.min():.5f} at ep {ep[int(vloss.argmin())]}; min val objective {vobj.min():.5f} at ep {ep[int(vobj.argmin())]}")
        print(f"best val AUC {vauc.max():.5f} at ep {ep[int(vauc.argmax())]}; final {vauc[-1]:.5f}")
        print(f"val AUC std ep181-200 {vauc[180:200].std(ddof=1):.5f} (mean {vauc[180:200].mean():.5f}); ep161-180 std {vauc[160:180].std(ddof=1):.5f} mean {vauc[160:180].mean():.5f}")
        for a, b in ((51, 100), (101, 150), (151, 200), (171, 200)):
            sl = slice(a - 1, b)
            k = np.polyfit(np.arange(a, b + 1), vauc[sl], 1)[0]
            kl = np.polyfit(np.arange(a, b + 1), tl[sl], 1)[0]
            kv = np.polyfit(np.arange(a, b + 1), vloss[sl], 1)[0]
            print(f"  slope ep{a}-{b}: val AUC {k*10:+.5f}/10ep, train loss {kl*10:+.5f}/10ep, val loss {kv*10:+.5f}/10ep")
        print(f"mean val AUC by block: " + ", ".join(f"{a}-{a+19}: {vauc[a-1:a+19].mean():.4f}" for a in range(1, 201, 20)))
        print(f"running train loss vs val loss: ep200 {tl[-1]:.4f} vs {vloss[-1]:.4f} (gap {vloss[-1]-tl[-1]:+.4f}); "
              f"ep100 {tl[99]:.4f} vs {vloss[99]:.4f}; ep50 {tl[49]:.4f} vs {vloss[49]:.4f}; max |gap| {np.abs(vloss-tl).max():.4f}, "
              f"mean gap ep150-200 {np.mean(vloss[149:]-tl[149:]):+.4f}")
        print(f"train loss by block: " + ", ".join(f"{a}-{a+9}: {tl[a-1:a+9].mean():.4f}" for a in range(141, 201, 10)))
        print(f"effective step lr/(1-m): ep1 {eff[0]:.3f}, min {eff.min():.4f} at ep {ep[int(eff.argmin())]}, ep200 {eff[-1]:.4f}; "
              f"lr ep200 {lr[-1]:.3g}, m ep200 {mom[-1]:.4f}")
        print("events:", [(e.get("event"), e.get("epoch")) for e in events])
        # Noise-floor check: from epoch 172 the effective step rises while training time still grows, which
        # separates "limited by the step size" from "limited by training time". Block means, then a rough
        # least-squares fit val_loss = a + c*eff + d*epoch over epochs 150-200 (a projection, not a measurement).
        blk = lambda arr, a, b: float(arr[a - 1:b].mean())
        print(f"block means ep163-177 (eff ~min {blk(eff, 163, 177):.4f}) vs ep191-200 (eff {blk(eff, 191, 200):.4f}): "
              f"val loss {blk(vloss, 163, 177):.5f} -> {blk(vloss, 191, 200):.5f}, train loss {blk(tl, 163, 177):.5f} -> "
              f"{blk(tl, 191, 200):.5f}, val AUC {blk(vauc, 163, 177):.5f} -> {blk(vauc, 191, 200):.5f}")
        sl = slice(149, 200)
        A = np.column_stack([np.ones(51), eff[sl], np.arange(150, 201)])
        coef, *_ = np.linalg.lstsq(A, vloss[sl], rcond=None)
        resid = vloss[sl] - A @ coef
        cov = np.linalg.inv(A.T @ A) * resid.var(ddof=3)
        k_auc = np.polyfit(vloss[49:], vauc[49:], 1)[0]
        d_loss = coef[1] * (eff[-1] - 0.0124)  # eff at ep200 -> eff the schedule reaches at ep300
        print(f"fit ep150-200: val_loss = {coef[0]:.4f} + {coef[1]:.4f}(±{np.sqrt(cov[1, 1]):.4f})*eff + "
              f"{coef[2] * 10:+.5f}(±{np.sqrt(cov[2, 2]) * 10:.5f})/10ep; dAUC/dloss over ep50-200 {k_auc:.3f}; "
              f"projected from eff 0.092 -> 0.012 at fixed time: val loss {-d_loss:+.4f}, val AUC {-d_loss * k_auc:+.4f}")
    # projection past 200 epochs with momentum held at 0.99 (schedule formula, not a measurement)
    print("projection, eff step at end of epoch E with m=0.99: " + ", ".join(
        f"{E}: {max(0.05 * 1.0000002 ** (-E * 100000), 1e-6) / 0.01:.4f}" for E in (200, 210, 250, 300, 400, 541, 1000)))


if __name__ == "__main__":
    main(sys.argv[1:] or DEFAULT)

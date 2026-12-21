"""E004 (q007): learning curves, stopping, losses, seed spread over epochs, events and throughput of the 6-layer DN
(5 hidden layers of 300) under the authors' 2014 rule, against E003's 4-hidden-layer DN under the same rule.

    python analysis/e004_curves.py [--json OUT]

E004's runs (baldi2014-dn6-all-published/0e71ceec0f-s1..s5) each train in one run directory (seeds 2-4 resumed from
checkpoints/last.pt after interruptions). E003's curves join baldi2014-dn-all-200/e5ba492053-sN (epochs 1-200) to
baldi2014-dn-all-published/21642f2c1e-sN (201 to the stop) with analysis/e003_curves.py's joined().
Sections:
  1. per seed: stop epoch and val AUC at the protocol checkpoint (eval/val.json); the 2014 rule replayed on the
     logged val objective (stop, first trigger and post-2015 stop must equal the logged ones);
  2. secondary readouts of the live weights: first trigger, epoch 200, post-2015 stop, lr floor, stop; pace of the
     gain from epoch 200 to the stop; the epoch each 6-layer seed first reaches E003's five-seed val AUC;
  3. stop signals: by epoch 200, from 201 to the lr floor, from the floor to the stop (rate per epoch);
  4. running train loss against val loss, the val-loss minimum, slopes at the floor; per-layer weight norms;
  5. depth gain over epochs: E004's five-seed mean live val AUC minus E003's, by block and at fixed epochs;
  6. seed spread over epochs for both depths: five-seed SD by block, each seed minus the five-seed mean by block,
     rankings; the stretches in which one seed stays above all others (E004's seed 5, E003's seed 2);
  7. events: resumes (step counts and continuity of the val curve across each resume), duplicate records,
     non-finite values, the end of every stdout.log; throughput: seconds per epoch from the eval timestamps, with
     each epoch marked shared when another queue's run was active (runs/_queue/*.jsonl) and alone otherwise.
Only metrics.jsonl, summary.json, status.json, meta.json, eval/val.json, stdout.log and the queue logs are read;
nothing is written into run directories and no test file is opened.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e002_curves import blk  # noqa: E402
from e003_curves import joined as e003_joined, log_tail  # noqa: E402

from higgs import stopping  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SEEDS = ("s1", "s2", "s3", "s4", "s5")
E004 = {s: ROOT / f"runs/baldi2014-dn6-all-published/0e71ceec0f-{s}" for s in SEEDS}
STEPS_PER_EPOCH = 100_000  # 10M training rows at batch 100
LR_FLOOR = 1e-6
E003_VAL_MEAN = 0.8830697338404798  # E003's five val AUCs at the protocol checkpoint (analysis/e004_test_readout.py)
BLOCKS = [(1, 50), (51, 100), (101, 150), (151, 200), (201, 250), (251, 300), (301, 400), (401, 541), (542, 700),
          (701, 783)]
FIXED = [1, 10, 25, 50, 100, 150, 200, 250, 300, 350, 400, 450, 500, 541, 600, 700, 783]


def iso(t: str) -> float:
    return datetime.fromisoformat(t.replace("Z", "+00:00")).timestamp()


def read_run(run_dir: Path) -> dict:
    """metrics.jsonl in file order; train records de-duplicated by step (a resume replays the steps after the last
    checkpoint: the later record of a step is kept), eval records by epoch (counted and compared if repeated)."""
    train_by_step: dict[int, dict] = {}
    dup_train = 0
    val: dict[int, dict] = {}
    dup_val: list[dict] = []
    events: list[dict] = []
    for line in open(run_dir / "metrics.jsonl"):
        r = json.loads(line)
        k = r.get("kind")
        if k == "train":
            dup_train += r["step"] in train_by_step
            train_by_step[r["step"]] = r
        elif k == "eval" and r.get("split") == "val":
            if r["epoch"] in val:
                dup_val.append({"epoch": r["epoch"], "auc_first": val[r["epoch"]]["auc"], "auc_again": r["auc"]})
            val[r["epoch"]] = r
        elif k == "event":
            events.append(r)
    eps = sorted(val)
    assert eps == list(range(1, eps[-1] + 1)), f"{run_dir.name}: eval epochs are not 1..{eps[-1]}"
    ep = np.arange(1, eps[-1] + 1)
    g = lambda key: np.array([val[e].get(key, np.nan) for e in ep], dtype=float)
    by_epoch: dict[int, list[float]] = {}
    for st, r in train_by_step.items():
        by_epoch.setdefault(r["epoch"] + 1, []).append(r["loss"])  # 0-based epoch in progress -> completed epoch
    tl = np.array([np.mean(by_epoch[e]) for e in ep])
    nonfinite_train = sum(1 for r in train_by_step.values() if not math.isfinite(r["loss"]))
    return {"ep": ep, "auc": g("auc"), "loss": g("loss"), "obj": g("objective"), "lr": g("lr"), "mom": g("momentum"),
            "signals": g("es_signals"), "t": g("t"), "step": g("step"), "train_loss": tl,
            "norms": {k: g(k) for k in sorted({k for v in val.values() for k in v}) if k.startswith("weight_norm_")},
            **{f"auc_ema{k}": g(f"auc_ema{k}") for k in (1, 5, 20)},
            "train_steps": sorted(train_by_step), "train_records": train_by_step, "dup_train": dup_train,
            "dup_val": dup_val, "events": events, "nonfinite_train": nonfinite_train,
            "summary": json.loads((run_dir / "summary.json").read_text()),
            "status": json.loads((run_dir / "status.json").read_text()),
            "meta": json.loads((run_dir / "meta.json").read_text()),
            "val_final": json.loads((run_dir / "eval/val.json").read_text())}


def secondary(r: dict, stop_auc: float) -> dict:
    ep, lr, auc, st = r["ep"], r["lr"], r["auc"], r["summary"]["stopping"]
    floor_ep = int(ep[np.argmax(lr <= LR_FLOOR * (1 + 1e-9))])
    tot = stop_auc - auc[199]
    sm5 = np.array([blk(auc, e - 2, e + 2) for e in range(203, len(ep) - 1)])
    reach = {str(f): 203 + int(np.argmax(sm5 - auc[199] >= f * tot)) for f in (0.5, 0.9, 0.99)}
    return {"lr_floor_epoch": floor_ep, "auc_lr_floor": float(auc[floor_ep - 1]), "first_trigger": st["first_trigger_epoch"],
            "auc_first_trigger": float(auc[st["first_trigger_epoch"] - 1]), "auc_200": float(auc[199]),
            "post2015_epoch": st["post2015_stop_epoch"], "auc_post2015": st["post2015"]["val_auc"],
            "stop_epoch": st["stop_epoch"], "auc_stop": stop_auc, "gain_200_to_stop": tot, "reach": reach,
            "floor_to_stop": stop_auc - float(auc[floor_ep - 1])}


def signal_counts(obj: np.ndarray, floor_ep: int) -> dict:
    rep = stopping.replay(obj, patience=10, rel=1e-5, rule="pylearn2_2014", max_signals=200)
    sig = np.array(rep["countdowns"]) <= 0
    bests = np.array(rep["bests"])
    last = len(obj)
    x = np.arange(floor_ep + 1, last + 1)
    fit = np.polyfit(x, obj[floor_ep:], 1)
    res = obj[floor_ep:] - np.polyval(fit, x)
    return {"replay": rep, "by_200": int(sig[:200].sum()), "anneal": int(sig[200:floor_ep].sum()),
            "bests_anneal": int(((bests >= 201) & (bests <= floor_ep)).sum()), "floor": int(sig[floor_ep:].sum()),
            "floor_epochs": last - floor_ep, "rate_floor": float(sig[floor_ep:].mean()),
            "bests_floor": int((bests > floor_ep).sum()), "floor_obj_resid_sd": float(res.std(ddof=2)),
            "floor_obj_slope_per_10": float(fit[0] * 10), "threshold": float(1e-5 * np.nanmin(obj))}


def lead_stretches(A: np.ndarray, i: int) -> dict:
    """Epochs (1-based, over the common epochs) where row i is above every other row; its longest run."""
    others = np.delete(A, i, axis=0).max(axis=0)
    top = A[i] > others
    best, cur, start, best_span = 0, 0, None, (None, None)
    for e, t in enumerate(top, start=1):
        if t:
            cur += 1
            start = e if cur == 1 else start
            if cur > best:
                best, best_span = cur, (start, e)
        else:
            cur = 0
    lead = A[i] - others
    return {"n_top": int(top.sum()), "longest": best, "longest_span": best_span,
            "first_top": int(np.argmax(top)) + 1 if top.any() else None, "lead": lead}


def step_z(a: np.ndarray, e: int, half: int = 20) -> tuple[float, float]:
    """Level shift of the live val AUC at epoch e: the step term of a line plus a step fitted to epochs e-20..e+19,
    with its standard error (ordinary least squares; the curve's noise is autocorrelated, so compare the z with the
    same statistic at epochs without a resume rather than with a normal table)."""
    x = np.arange(e - half, e + half)
    y = a[e - half - 1:e + half - 1]
    X = np.c_[np.ones_like(x), x, (x >= e)].astype(float)
    coef = np.linalg.lstsq(X, y, rcond=None)[0]
    r = y - X @ coef
    se = math.sqrt(r @ r / (len(y) - 3) * np.linalg.inv(X.T @ X)[2, 2])
    return float(coef[2]), float(se)


def queue_intervals() -> list[tuple[float, float, str, str]]:
    """(start, end, queue, run id) of every queue run (runs/_queue/*.jsonl start/end pairs)."""
    out = []
    for f in sorted((ROOT / "runs/_queue").glob("*.jsonl")):
        open_: dict[tuple, float] = {}
        for line in open(f):
            x = json.loads(line)
            key = (x.get("index"), x.get("run_id"))
            if x.get("event") == "start":
                open_[key] = iso(x["at"])
            elif x.get("event") == "end" and key in open_:
                out.append((open_.pop(key), iso(x["at"]), f.stem, str(x.get("run_id"))))
        for key, t0 in open_.items():
            out.append((t0, math.inf, f.stem, str(key[1])))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", help="write the numbers to this file")
    args = ap.parse_args()
    out: dict = {}
    R = {s: read_run(E004[s]) for s in SEEDS}
    Q = {s: e003_joined(s) for s in SEEDS}

    # ------------------------------------------------------------ 1. protocol checkpoint and rule replay
    print("1. protocol checkpoint (final weights at the 2014-rule stop, eval/val.json) and the rule replayed")
    for s, r in R.items():
        vf, st, summ = r["val_final"], r["summary"]["stopping"], r["summary"]
        assert vf["checkpoint"] == "final" and vf["epoch"] == st["stop_epoch"] == summ["epochs_completed"] == len(r["ep"])
        rep = stopping.replay(r["obj"], patience=10, rel=1e-5, rule="pylearn2_2014", max_signals=200)
        ok = (rep["stop_epoch"] == st["stop_epoch"] and rep["first_trigger"] == st["first_trigger_epoch"]
              and rep["es"]["post2015"] == st["post2015_stop_epoch"])
        live_last = float(r["auc"][-1])
        print(f"  {s}: stop epoch {vf['epoch']} ({summ['stop_reason']}), val AUC {vf['auc']:.6f} (live AUC logged at the "
              f"last epoch {live_last:.6f}); replay: stop {rep['stop_epoch']}, first trigger {rep['first_trigger']}, "
              f"post-2015 {rep['es']['post2015']}, signals {st['stop_signals']} -> "
              f"{'matches the run' if ok else 'MISMATCH'}")
        out.setdefault("decision", {})[s] = {"stop_epoch": vf["epoch"], "val_auc": vf["auc"], "replay_matches": ok,
                                            "live_last_equals_final": live_last == vf["auc"]}

    # ------------------------------------------------------------ 2. secondary readouts
    print("\n2. secondary readouts (live val AUC); E003 (4 hidden layers) below each block for the same seeds")
    for name, D, finals in (("E004", R, {s: R[s]["val_final"]["auc"] for s in SEEDS}),
                            ("E003", Q, {s: Q[s]["val_final"]["auc"] for s in SEEDS})):
        for s in SEEDS:
            rec = secondary(D[s], finals[s])
            out.setdefault("secondary", {}).setdefault(name, {})[s] = rec
            print(f"  {name} {s}: first trigger ep {rec['first_trigger']} {rec['auc_first_trigger']:.5f} | ep200 "
                  f"{rec['auc_200']:.5f} | post-2015 ep {rec['post2015_epoch']} {rec['auc_post2015']:.5f} | lr floor ep "
                  f"{rec['lr_floor_epoch']} {rec['auc_lr_floor']:.5f} | stop ep {rec['stop_epoch']} {rec['auc_stop']:.5f} | "
                  f"200->stop {rec['gain_200_to_stop']:+.5f}, floor->stop {rec['floor_to_stop']:+.5f} | 50/90/99% of the "
                  f"200->stop gain by epochs {rec['reach']['0.5']}/{rec['reach']['0.9']}/{rec['reach']['0.99']}")
        for k in ("auc_first_trigger", "auc_200", "auc_post2015", "auc_lr_floor", "auc_stop", "gain_200_to_stop"):
            v = np.array([out["secondary"][name][s][k] for s in SEEDS])
            print(f"  {name} {k:18s}: 5-seed mean {v.mean():.5f} +- {v.std(ddof=1):.5f}")
        for k in ("first_trigger", "post2015_epoch", "lr_floor_epoch", "stop_epoch"):
            v = [out["secondary"][name][s][k] for s in SEEDS]
            print(f"  {name} {k:18s}: {v} (range {min(v)}-{max(v)})")
    print(f"  first epoch whose 5-epoch mean live val AUC reaches E003's five-seed protocol value {E003_VAL_MEAN:.5f}:")
    reach003 = {}
    for s in SEEDS:
        a = R[s]["auc"]
        sm = np.array([blk(a, e - 2, e + 2) for e in range(3, len(a) - 1)])
        hit = np.nonzero(sm >= E003_VAL_MEAN)[0]
        reach003[s] = int(hit[0]) + 3 if len(hit) else None
    print("    E004 " + ", ".join(f"{s} epoch {e}" for s, e in reach003.items()))
    out["reach_e003_value"] = reach003

    # ------------------------------------------------------------ 3. stop signals
    print("\n3. stop signals on the val objective (MonitorBased 1e-5, N 10; the 2014 rule stops on the 200th)")
    for name, D in (("E004", R), ("E003", Q)):
        for s in SEEDS:
            fl = out["secondary"][name][s]["lr_floor_epoch"]
            x = signal_counts(D[s]["obj"], fl)
            if name == "E004":
                logged = D[s]["signals"].astype(int)
                assert np.array_equal(np.cumsum(np.array(x["replay"]["countdowns"]) <= 0), logged), f"{s}: signals differ"
            x.pop("replay")
            out.setdefault("signals", {}).setdefault(name, {})[s] = x
            need = 200 - x["by_200"] - x["anneal"]
            print(f"  {name} {s}: by 200: {x['by_200']}; 201-{fl}: {x['anneal']} (new bests {x['bests_anneal']}); floor "
                  f"{fl + 1}-stop: {x['floor']} in {x['floor_epochs']} epochs ({x['rate_floor']:.2f}/epoch, new bests "
                  f"{x['bests_floor']}); still needed at the floor {need}; val objective at the floor: slope "
                  f"{x['floor_obj_slope_per_10']:+.2e}/10 ep, residual sd {x['floor_obj_resid_sd']:.2e}, new-best "
                  f"threshold {x['threshold']:.2e}")

    # ------------------------------------------------------------ 4. losses and weight norms
    print("\n4. running train loss vs val loss (BCE, no L2 term); gap = val - train; val-loss minimum")
    for name, D in (("E004", R), ("E003", Q)):
        for s in SEEDS:
            tl, vl, last = D[s]["train_loss"], D[s]["loss"], len(D[s]["ep"])
            fl = out["secondary"][name][s]["lr_floor_epoch"]
            imin = int(np.nanargmin(vl))
            sl_v = float(np.polyfit(np.arange(fl + 1, last + 1), vl[fl:], 1)[0] * 100)
            sl_t = float(np.polyfit(np.arange(fl + 1, last + 1), tl[fl:], 1)[0] * 100)
            rec = {f"{a}-{b}": {"train": blk(tl, a, b), "val": blk(vl, a, b)} for a, b in [(191, 200), (391, 400), (532, 541)]}
            rec["last10"] = {"train": blk(tl, last - 9, last), "val": blk(vl, last - 9, last)}
            rec.update(min_val_loss=float(vl[imin]), min_val_loss_epoch=imin + 1, val_slope_per100_floor=sl_v,
                       train_slope_per100_floor=sl_t, stop=last)
            out.setdefault("loss_gap", {}).setdefault(name, {})[s] = rec
            print(f"  {name} {s}: " + " | ".join(f"{k}: {v['train']:.4f}/{v['val']:.4f} ({v['val'] - v['train']:+.4f})"
                                              for k, v in rec.items() if isinstance(v, dict))
                  + f" | min val loss {vl[imin]:.5f} at epoch {imin + 1} (stop {last}); floor slopes per 100 epochs: val "
                  f"{sl_v:+.6f}, train {sl_t:+.6f}")
        g = np.array([out["loss_gap"][name][s]["last10"]["val"] - out["loss_gap"][name][s]["last10"]["train"] for s in SEEDS])
        print(f"  {name}: running gap over the last 10 epochs, 5-seed mean {g.mean():+.5f} +- {g.std(ddof=1):.5f}")
    print("  per-layer weight norms (E004), epochs 1 / 200 / 541 / stop ('-': not logged; the code that logs them came "
          "after seeds 1-2 and after seed 3's start)")
    for s in SEEDS:
        n = R[s]["norms"]
        last = len(R[s]["ep"])
        logged = int(np.sum(np.isfinite(n["weight_norm_h1"]))) if n else 0
        print(f"    {s} (logged at {logged} of {last} epochs): " + ("; ".join(
            f"{k[12:]} " + "/".join("-" if not np.isfinite(n[k][e - 1]) else f"{n[k][e - 1]:.2f}" for e in (1, 200, 541, last))
            for k in n) or "none"))
        out.setdefault("weight_norms", {})[s] = {k: {str(e): float(n[k][e - 1]) for e in (1, 200, 541, last)} for k in n}

    # ------------------------------------------------------------ 5. depth gain over epochs
    print("\n5. depth gain over epochs: E004 five-seed mean live val AUC minus E003's (common epochs 1-783)")
    n = min(min(len(R[s]["auc"]) for s in SEEDS), min(len(Q[s]["auc"]) for s in SEEDS))
    A6 = np.vstack([R[s]["auc"][:n] for s in SEEDS])
    A4 = np.vstack([Q[s]["auc"][:n] for s in SEEDS])
    d = A6.mean(axis=0) - A4.mean(axis=0)
    from scipy import stats
    rows = []
    for e in FIXED:
        if e > n:
            continue
        w = stats.ttest_ind(A6[:, e - 1], A4[:, e - 1], equal_var=False)
        rows.append({"epoch": e, "e004": float(A6[:, e - 1].mean()), "e003": float(A4[:, e - 1].mean()),
                     "diff": float(d[e - 1]), "welch_p": float(w.pvalue),
                     "min6_minus_max4": float(A6[:, e - 1].min() - A4[:, e - 1].max())})
        print(f"  epoch {e:4d}: 6-layer {rows[-1]['e004']:.5f} +- {A6[:, e - 1].std(ddof=1):.5f}, 4-layer "
              f"{rows[-1]['e003']:.5f} +- {A4[:, e - 1].std(ddof=1):.5f}, diff {rows[-1]['diff']:+.5f} (Welch p "
              f"{rows[-1]['welch_p']:.2g}; lowest 6-layer seed minus highest 4-layer seed {rows[-1]['min6_minus_max4']:+.5f})")
    print("  by block: " + ", ".join(f"{a}-{b}: {blk(d, a, b):+.5f}" for a, b in BLOCKS))
    sep = [e for e in range(1, n + 1) if A6[:, e - 1].min() > A4[:, e - 1].max()]
    print(f"  epochs where every 6-layer seed is above every 4-layer seed: {len(sep)} of {n}; first {sep[0] if sep else None}; "
          f"from epoch {next((e for e in range(1, n + 1) if all(x in set(sep) for x in range(e, n + 1))), None)} on without a break")
    out["depth_gain"] = {"common_epochs": n, "fixed": rows, "blocks": {f"{a}-{b}": blk(d, a, b) for a, b in BLOCKS},
                         "n_separated": len(sep)}

    # ------------------------------------------------------------ 6. seed spread over epochs
    print("\n6. seed spread over epochs (live val AUC, common epochs of each depth)")
    for name, D in (("E004", R), ("E003", Q)):
        m = min(len(D[s]["auc"]) for s in SEEDS)
        A = np.vstack([D[s]["auc"][:m] for s in SEEDS])
        Dv = A - A.mean(axis=0)
        sd_ep = A.std(axis=0, ddof=1)
        blocks = [(a, min(b, m)) for a, b in BLOCKS + [(784, m)] if a <= m]
        print(f"  {name} (epochs 1-{m}) five-seed SD by block: " + ", ".join(f"{a}-{b}: {blk(sd_ep, a, b):.5f}" for a, b in blocks))
        for i, s in enumerate(SEEDS):
            print(f"    {s} minus the five-seed mean: " + ", ".join(f"{a}-{b}: {blk(Dv[i], a, b):+.5f}" for a, b in blocks))
        late = slice(600, m)
        print(f"    epochs 601-{m}: " + ", ".join(f"{s} {Dv[i, late].mean():+.5f} (sd {Dv[i, late].std(ddof=1):.5f})"
                                                for i, s in enumerate(SEEDS)))
        rank = lambda e: [int(x) + 1 for x in np.argsort(-A[:, e - 1])]
        print(f"    ranking (best first): " + ", ".join(f"ep{e} {rank(e)}" for e in (100, 200, 252, 300, 435, 541, 700, m)))
        tops = {}
        for i, s in enumerate(SEEDS):
            L = lead_stretches(A, i)
            tops[s] = L
        lead_seed = max(SEEDS, key=lambda s: tops[s]["n_top"])
        for s in SEEDS:
            L = tops[s]
            if L["n_top"]:
                sp = L["longest_span"]
                lead_in = L["lead"][sp[0] - 1:sp[1]]
                print(f"    {s} above all other seeds at {L['n_top']} of {m} epochs; longest unbroken stretch {L['longest']} "
                      f"epochs ({sp[0]}-{sp[1]}), lead over the next seed there {lead_in.min():+.5f} to {lead_in.max():+.5f} "
                      f"(median {np.median(lead_in):+.5f})")
        out.setdefault("spread_curves", {})[name] = {
            "common_epochs": m, "sd_by_block": {f"{a}-{b}": blk(sd_ep, a, b) for a, b in blocks},
            "dev_by_block": {s: {f"{a}-{b}": blk(Dv[i], a, b) for a, b in blocks} for i, s in enumerate(SEEDS)},
            "late_dev": {s: float(Dv[i, late].mean()) for i, s in enumerate(SEEDS)},
            "top": {s: {k: v for k, v in tops[s].items() if k != "lead"} for s in SEEDS}, "most_often_top": lead_seed}
    # seed 5 of E004 after epoch 783: against the seeds still training
    a5 = R["s5"]["auc"]
    beyond = []
    for e in range(784, len(a5) + 1):
        others = [R[s]["auc"][e - 1] for s in ("s1", "s2", "s3", "s4") if len(R[s]["auc"]) >= e]
        beyond.append(a5[e - 1] > max(others))
    print(f"  E004 s5 against the seeds still training at epochs 784-{len(a5)}: above all of them at {sum(beyond)} of "
          f"{len(beyond)} epochs")
    m6 = out["spread_curves"]["E004"]["common_epochs"]
    A = np.vstack([R[s]["auc"][:m6] for s in SEEDS])
    rest = A[:4].mean(axis=0)
    d5 = A[4] - rest
    print("  E004 s5 minus the mean of seeds 1-4 by block: " + ", ".join(
        f"{a}-{b}: {blk(d5, a, b):+.5f}" for a, b in BLOCKS))
    out["s5_minus_rest_by_block"] = {f"{a}-{b}": blk(d5, a, b) for a, b in BLOCKS}
    out["s5_beyond_783"] = {"epochs": len(beyond), "above_all_running": int(sum(beyond))}

    # ------------------------------------------------------------ 7. events, resumes, logs, throughput
    print("\n7. events, resumes, duplicate records, non-finite values, logs")
    for s, r in R.items():
        evs = [(e["event"], e.get("epoch")) for e in r["events"]]
        steps_ok = bool(np.all(r["step"] == r["ep"] * STEPS_PER_EPOCH))
        # train records every 2000 steps; after a resume they restart at the interruption step (from_step + 2000k)
        # until the next multiple of 2000 past an epoch boundary: monotonic, no step twice, no gap over 2000
        ts = np.array(r["train_steps"])
        gaps = [(int(a), int(b)) for a, b in zip(ts[:-1], ts[1:]) if b - a > 2000]
        res_steps = [e["from_step"] for e in r["events"] if e["event"] == "resume"]
        # a gap over 2,000 is expected only at the first epoch boundary after a resume (the resumed epoch's last
        # partial interval is not a record of its own)
        gaps_explained = all(any(rs < a and b // STEPS_PER_EPOCH * STEPS_PER_EPOCH > a and b - a < 4000 and
                                 a - rs < STEPS_PER_EPOCH for rs in res_steps) for a, b in gaps)
        steps_continuous = bool(np.all(np.diff(ts) > 0) and ts[0] == 2000 and ts[-1] == len(r["ep"]) * STEPS_PER_EPOCH
                                and gaps_explained)
        nonfinite_val = int(np.sum(~np.isfinite(r["auc"])) + np.sum(~np.isfinite(r["loss"])))
        lt = log_tail(E004[s])
        print(f"  {s}: events {evs}; status resumes {r['status']['resumes']}; eval step == epoch x 100,000 at every "
              f"epoch: {steps_ok}; train records from step 2,000 to the stop, increasing, gaps over 2,000 steps only at "
              f"the first epoch boundary after a resume: {steps_continuous} (gaps {gaps}; {r['dup_train']} repeated "
              f"steps); repeated eval epochs {r['dup_val']}; non-finite train losses "
              f"{r['nonfinite_train']}, non-finite val values {nonfinite_val}; launches in stdout.log {lt['launches']}, "
              f"suspicious lines {lt['n_suspicious']} {lt['suspicious'][:3]}")
        print(f"      log ends: {lt['last'][:160]}")
        res = []
        dA = np.abs(np.diff(r["auc"]))
        for e in r["events"]:
            if e["event"] != "resume":
                continue
            ep_in = e["epoch"] + 1  # the epoch in progress at the resume (1-based completed numbering)
            jump = float(abs(r["auc"][ep_in - 1] - r["auc"][ep_in - 2]))
            win = np.r_[dA[max(0, ep_in - 22):ep_in - 2], dA[ep_in:ep_in + 20]]
            pct = float((win < jump).mean())
            res.append({"epoch": ep_in, "from_step": e["from_step"], "jump": jump, "median_nearby": float(np.median(win)),
                        "pct_nearby_below": pct})
            print(f"      resume in epoch {ep_in} (from step {e['from_step']:,}): |val AUC change| into that epoch "
                  f"{jump:.6f}, median of the 40 nearest epochs {np.median(win):.6f} ({pct:.0%} of them smaller)")
        out.setdefault("events", {})[s] = {"events": evs, "resumes": res, "steps_ok": steps_ok, "dup_train": r["dup_train"],
                                           "dup_val": r["dup_val"], "nonfinite_train": r["nonfinite_train"],
                                           "nonfinite_val": nonfinite_val, "log_end": lt["last"],
                                           "suspicious": lt["suspicious"], "commit": r["meta"]["env"]["git"]["commit"]}

    print("\n   level shift of the live val AUC at each resume after epoch 30 (step term of a line plus a step over the 40 "
          "epochs around it), against the same statistic at every epoch without a resume in the same phase, all seeds")
    res_ep = {s: {e["epoch"] + 1 for e in R[s]["events"] if e["event"] == "resume"} for s in SEEDS}
    phases = {"anneal 100-449": (100, 450), "floor 560-759": (560, 760)}
    placebo = {}
    for ph, (lo, hi) in phases.items():
        z = [abs(b / se) for s in SEEDS for e in range(lo, hi) if e not in res_ep[s] for b, se in [step_z(R[s]["auc"], e)]]
        placebo[ph] = np.array(z)
    shifts = []
    for s in SEEDS:
        for e in sorted(res_ep[s]):
            if e < 30:
                continue
            b, se = step_z(R[s]["auc"], e)
            ph = next((p for p, (lo, hi) in phases.items() if lo <= e < hi), None)
            share = float((placebo[ph] >= abs(b / se)).mean()) if ph else None
            shifts.append({"seed": s, "epoch": e, "step": b, "se": se, "z": b / se, "phase": ph, "placebo_share": share})
            print(f"  {s} resume in epoch {e}: step {b:+.6f} +- {se:.6f} (z {b / se:+.2f}); non-resume epochs of the phase "
                  f"{ph} with |z| at least as large: {share if share is None else f'{share:.3f}'}")
    for ph, z in placebo.items():
        print(f"  placebo {ph}: {len(z)} epochs, 95th percentile |z| {np.percentile(z, 95):.2f}, share |z| >= 2: {(z >= 2).mean():.3f}")
    out["resume_shifts"] = shifts

    print("\n   throughput: seconds per epoch from consecutive eval timestamps (validation and EMA readouts included);")
    print("   an epoch is 'shared' when a run of another queue was active during it (runs/_queue/*.jsonl), else 'alone';")
    print("   epochs spanning an interruption are dropped")
    intervals = queue_intervals()
    for s in SEEDS:
        v = {**Q[s]["val1"], **Q[s]["val2"]}
        Q[s]["t"] = np.array([v[e]["t"] for e in Q[s]["ep"]], dtype=float)
    for name, D in (("E004", R), ("E003", Q)):
        for s in SEEDS:
            t = D[s]["t"]
            dt = np.diff(t)
            e_idx = np.arange(2, len(t) + 1)
            if name == "E004":
                bad = {e["epoch"] + 1 for e in D[s]["events"] if e["event"] == "resume"}
                own = {f"baldi2014-dn6-all-published/0e71ceec0f-{s}"}
            else:
                bad = {201}  # the join of the epoch-200 run and its continuation
                own = {f"baldi2014-dn-all-200/e5ba492053-{s}", f"baldi2014-dn-all-published/21642f2c1e-{s}"}
            others = [(a, b) for a, b, _, rid in intervals if rid not in own]
            keep = np.array([e not in bad for e in e_idx]) & (dt < 3600)
            shared = np.array([any(a < t[i + 1] and b > t[i] for a, b in others) for i in range(len(dt))])
            al, sh = dt[keep & ~shared], dt[keep & shared]
            rec = {"alone_epochs": int(len(al)), "alone_median_s": float(np.median(al)) if len(al) else None,
                   "shared_epochs": int(len(sh)), "shared_median_s": float(np.median(sh)) if len(sh) else None,
                   "active_h": float(dt[keep].sum() / 3600)}
            out.setdefault("throughput", {}).setdefault(name, {})[s] = rec
            print(f"  {name} {s}: alone {rec['alone_epochs']} epochs, median {rec['alone_median_s'] or float('nan'):.1f} "
                  f"s/epoch; shared {rec['shared_epochs']} epochs, median {rec['shared_median_s'] or float('nan'):.1f} s/epoch; "
                  f"summed epoch time {rec['active_h']:.2f} h")
    al6 = [out["throughput"]["E004"][s]["alone_median_s"] for s in SEEDS if out["throughput"]["E004"][s]["alone_epochs"] > 100]
    al4 = [out["throughput"]["E003"][s]["alone_median_s"] for s in SEEDS if out["throughput"]["E003"][s]["alone_epochs"] > 100]
    if al6 and al4:
        print(f"  alone, medians over seeds with >100 alone epochs: 6-layer {np.median(al6):.1f} s/epoch ({len(al6)} seeds), "
              f"4-layer {np.median(al4):.1f} s/epoch ({len(al4)} seeds): ratio {np.median(al6) / np.median(al4):.3f}")
        out["throughput_ratio_alone"] = float(np.median(al6) / np.median(al4))

    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1, default=float) + "\n")
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

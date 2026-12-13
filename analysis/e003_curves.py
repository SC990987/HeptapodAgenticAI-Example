"""E003 (q005): learning curves, start checks, stopping, losses, events and throughput of the five final runs.

    python analysis/e003_curves.py [--json OUT]

The five runs are baldi2014-dn-all-published/21642f2c1e-s1..s5. Seeds 1-2 are E002's continuations of E001's
runs (q004), seeds 3-5 ran in q005; each continues its own seed's baldi2014-dn-all-200/e5ba492053-sN (epochs 1-200,
its control) from epoch 200. A run's curve is the control's metrics.jsonl for epochs 1-200 joined to the
continuation's for epochs 201-stop (the method of analysis/e002_curves.py, generalized to five seeds).

For each seed it reports:
  0. start checks: the val AUC, loss and objective of the restored weights (init_from event) equal the source's
     epoch-200 values; checkpoints/epoch_0200.pt equals the source's last.pt in weights, momentum buffers,
     optimizer hyper-parameters, every RNG state and the step / epoch / early-stopping counters; the sha256 of
     the source's last.pt equals the one recorded at the start;
  1. the protocol checkpoint (final weights at the stop, eval/val.json) against the control (eval/val.json at
     epoch 200), and the 2014 rule replayed on the joined val objective (logged stop, first trigger, post-2015);
  2. secondary readouts: val AUC at the lr floor, at the post-April-2015 stop and at the stop; pace of the gain;
  3. EMA minus live val AUC by block of epochs (201-205, during the anneal, at the floor) and at the stop;
  4. running train loss against val loss by block, the val-loss minimum and slopes at the floor;
  5. stop signals: by epoch 200, per block, at the floor; why the stop epoch differs between seeds;
  6. seed spread over epochs: each seed's live val AUC minus the five-seed mean, by block;
  7. events, resumes, non-finite values, the end of every stdout.log, and throughput of both stages (wall clock
     with evaluations, and the training-only rate), with the overlaps of parallel processes.
Checkpoints and logs are only read; nothing is written into run directories. The test split is never read.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e002_curves import blk, read_metrics  # noqa: E402

from higgs import stopping  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SEEDS = ("s1", "s2", "s3", "s4", "s5")
CTRL = {s: ROOT / f"runs/baldi2014-dn-all-200/e5ba492053-{s}" for s in SEEDS}
ARM = {s: ROOT / f"runs/baldi2014-dn-all-published/21642f2c1e-{s}" for s in SEEDS}
SAMPLES_PER_EPOCH = 10_000_000
LR_FLOOR = 1e-6
BLOCKS = [(1, 100), (101, 200), (201, 250), (251, 300), (301, 350), (351, 400), (401, 450), (451, 500),
          (501, 541), (542, 600), (601, 700), (701, 800), (801, 900)]
EMA_BLOCKS = [(201, 205), (206, 225), (226, 250), (251, 275), (276, 300), (301, 350), (351, 400), (401, 450),
              (451, 500), (501, 541), (542, 600), (601, 700), (701, 800), (801, 900)]


def joined(seed: str) -> dict:
    """Epochs 1-200 from the control and 201-stop from the continuation, as arrays indexed by epoch - 1."""
    t1, v1, ev1 = read_metrics(CTRL[seed])
    t2, v2, ev2 = read_metrics(ARM[seed])
    assert sorted(v1) == list(range(1, 201)), f"{seed}: the control must hold eval epochs 1-200"
    assert min(v2) == 201 and sorted(v2) == list(range(201, max(v2) + 1)), f"{seed}: continuation must hold 201..stop"
    val, train = {**v1, **v2}, {**t1, **t2}
    ep = np.arange(1, max(val) + 1)
    g = lambda k: np.array([val[e].get(k, np.nan) for e in ep], dtype=float)
    tl = np.array([np.mean([r["loss"] for r in train[e]]) for e in ep])
    nonfinite_train = sum(1 for e in ep for r in train[e] if not math.isfinite(r["loss"]))
    return {"ep": ep, "auc": g("auc"), "loss": g("loss"), "obj": g("objective"), "lr": g("lr"), "mom": g("momentum"),
            "countdown": g("es_countdown"), "signals": g("es_signals"), "train_loss": tl,
            **{f"auc_ema{k}": g(f"auc_ema{k}") for k in (1, 5, 20)},
            "train1": t1, "train2": t2, "val1": v1, "val2": v2, "events1": ev1, "events2": ev2,
            "nonfinite_train": nonfinite_train,
            "summary": json.loads((ARM[seed] / "summary.json").read_text()),
            "status": json.loads((ARM[seed] / "status.json").read_text()),
            "status_ctrl": json.loads((CTRL[seed] / "status.json").read_text()),
            "val_final": json.loads((ARM[seed] / "eval/val.json").read_text()),
            "control_final": json.loads((CTRL[seed] / "eval/val.json").read_text())}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def same(a, b) -> bool:
    """Exact equality of nested checkpoint content (tensors bit for bit)."""
    if torch.is_tensor(a) or torch.is_tensor(b):
        return torch.is_tensor(a) and torch.is_tensor(b) and a.dtype == b.dtype and a.shape == b.shape and \
            bool(torch.equal(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b


def start_check(seed: str, r: dict) -> dict:
    src_path = CTRL[seed] / "checkpoints/last.pt"
    src = torch.load(src_path, map_location="cpu", weights_only=True)
    snap = torch.load(ARM[seed] / "checkpoints/epoch_0200.pt", map_location="cpu", weights_only=True)
    ev = next(e for e in r["events2"] if e["event"] == "init_from")
    rc = ev["restored_check"]
    ctl = r["control_final"]
    pg = lambda o: [{k: v for k, v in g.items() if k != "params"} for g in o["param_groups"]]
    out = {
        "restored_auc_equals_source": rc["auc"] == rc["source_auc"] == ctl["auc"] == r["val1"][200]["auc"],
        "restored_loss_equals_source": rc["loss"] == rc["source_loss"],
        "restored_objective_equals_source": rc["objective"] == rc["source_objective"] == r["val1"][200]["objective"],
        "restored_auc": rc["auc"], "control_auc": ctl["auc"],
        "weights": same(src["model"], snap["model"]),
        "momentum_buffers": same(src["optimizer"]["state"], snap["optimizer"]["state"]),
        "optimizer_hparams": same(pg(src["optimizer"]), pg(snap["optimizer"])),
        "rng": {k: same(src["rng"][k], snap["rng"][k]) for k in src["rng"]},
        "rng_keys_equal": src["rng"].keys() == snap["rng"].keys(),
        "counters": {k: src["state"][k] == snap["state"][k] for k in ("epoch", "batch", "step", "best_auc", "best_epoch")},
        "es_best_countdown": src["state"]["es"]["best"] == snap["state"]["es"]["best"] and
                             src["state"]["es"]["countdown"] == snap["state"]["es"]["countdown"],
        "replayed_signals_by_200": snap["state"]["es"].get("signals"),
        "first_trigger": snap["state"]["es"].get("first_trigger"),
        "sha256_now_equals_recorded": sha256(src_path) == ev["sha256"] == r["summary"]["init_from"]["sha256"],
        "copied": ev.get("copied"),
    }
    out["all_equal"] = bool(out["restored_auc_equals_source"] and out["restored_loss_equals_source"]
                            and out["restored_objective_equals_source"] and out["weights"]
                            and out["momentum_buffers"] and out["optimizer_hparams"] and all(out["rng"].values())
                            and out["rng_keys_equal"] and all(out["counters"].values()) and out["es_best_countdown"]
                            and out["sha256_now_equals_recorded"])
    return out


def iso(t: str) -> float:
    return datetime.fromisoformat(t.replace("Z", "+00:00")).timestamp()


def log_tail(run_dir: Path) -> dict:
    text = (run_dir / "stdout.log").read_text(errors="replace")
    lines = [ln for ln in text.splitlines() if ln.strip()]
    bad = [ln for ln in lines if re.search(r"warn|error|traceback|exception|\bnan\b|\binf\b|resum", ln, re.I)]
    launches = sum(1 for ln in lines if ln.startswith("===== "))
    return {"last": lines[-1], "suspicious": bad[:5], "n_suspicious": len(bad), "launches": launches}


def train_rate(recs: list[dict], mask: np.ndarray) -> float:
    """Training-only samples/s, time-weighted over the logged intervals (each record covers the same number of
    samples, 2000 steps x 100, so the time-weighted rate is the harmonic mean of the logged rates)."""
    sps = np.array([x["samples_per_s"] for x in recs], dtype=float)
    if not mask.any():
        return float("nan")
    return float(mask.sum() / np.sum(1.0 / sps[mask]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", help="write the numbers to this file")
    args = ap.parse_args()
    out: dict = {}
    R = {s: joined(s) for s in SEEDS}

    # ------------------------------------------------------------ 0. start checks
    print("0. start checks of each continuation (restored state vs the source's epoch-200 state)")
    for s, r in R.items():
        c = start_check(s, r)
        out.setdefault("start", {})[s] = c
        print(f"  {s}: restored val AUC {c['restored_auc']:.10f} == control eval/val.json {c['control_auc']:.10f}: "
              f"{c['restored_auc_equals_source']}; loss/objective equal: {c['restored_loss_equals_source']}/"
              f"{c['restored_objective_equals_source']} | epoch_0200.pt == source last.pt: weights {c['weights']}, "
              f"momentum buffers {c['momentum_buffers']}, optimizer hparams {c['optimizer_hparams']}, rng "
              f"{c['rng']}, counters {all(c['counters'].values())}, es best/countdown {c['es_best_countdown']} | "
              f"source sha256 unchanged {c['sha256_now_equals_recorded']} | replayed signals by 200: "
              f"{c['replayed_signals_by_200']}, first trigger {c['first_trigger']} -> ALL EQUAL {c['all_equal']}")

    # ------------------------------------------------------------ 1. decision numbers and rule replay
    print("\n1. protocol checkpoint (final weights at the 2014-rule stop) vs control (epoch-200 final), val AUC")
    fin, ctl = [], []
    for s, r in R.items():
        vf, cf, st = r["val_final"], r["control_final"], r["summary"]["stopping"]
        assert vf["checkpoint"] == "final" and cf["checkpoint"] == "final" and cf["epoch"] == 200
        assert vf["epoch"] == st["stop_epoch"] == r["summary"]["epochs_completed"]
        fin.append(vf["auc"]); ctl.append(cf["auc"])
        rep = stopping.replay(r["obj"], patience=10, rel=1e-5, rule="pylearn2_2014", max_signals=200)
        ok = (rep["stop_epoch"] == st["stop_epoch"] and rep["first_trigger"] == st["first_trigger_epoch"]
              and rep["es"]["post2015"] == st["post2015_stop_epoch"])
        print(f"  {s}: stop epoch {vf['epoch']} val AUC {vf['auc']:.6f} [{vf['auc_ci_low']:.4f}, {vf['auc_ci_high']:.4f}]"
              f" | control epoch 200 {cf['auc']:.6f} | gain {vf['auc'] - cf['auc']:+.6f} | replay: stop "
              f"{rep['stop_epoch']}, first trigger {rep['first_trigger']}, post2015 {rep['es']['post2015']} -> "
              f"{'matches the run' if ok else 'MISMATCH'}")
        out.setdefault("decision", {})[s] = {"stop_epoch": vf["epoch"], "final_auc": vf["auc"], "control_auc": cf["auc"],
                                            "gain": vf["auc"] - cf["auc"], "replay_matches": ok}
    fin, ctl = np.array(fin), np.array(ctl)
    print(f"  5-seed mean +- sd: arm {fin.mean():.6f} +- {fin.std(ddof=1):.6f}; control {ctl.mean():.6f} +- "
          f"{ctl.std(ddof=1):.6f}; gain {np.mean(fin - ctl):+.6f} +- {np.std(fin - ctl, ddof=1):.6f}")

    # ------------------------------------------------------------ 2. secondary readouts
    print("\n2. secondary readouts (val AUC of the live weights)")
    for s, r in R.items():
        ep, lr, auc, st = r["ep"], r["lr"], r["auc"], r["summary"]["stopping"]
        floor_ep = int(ep[np.argmax(lr <= LR_FLOOR * (1 + 1e-9))])
        tot = r["val_final"]["auc"] - auc[199]
        reach = {}
        sm5 = np.array([blk(auc, e - 2, e + 2) for e in range(203, len(ep) - 1)])
        for frac in (0.5, 0.9, 0.99):
            reach[str(frac)] = 203 + int(np.argmax(sm5 - auc[199] >= frac * tot))
        rec = {"lr_floor_epoch": floor_ep, "auc_lr_floor": float(auc[floor_ep - 1]),
               "auc_lr_floor_5ep": blk(auc, floor_ep - 2, floor_ep + 2),
               "first_trigger": st["first_trigger_epoch"], "auc_first_trigger": r["summary"]["es_trigger"]["val_auc"],
               "post2015_epoch": st["post2015_stop_epoch"], "auc_post2015": st["post2015"]["val_auc"],
               "stop_epoch": st["stop_epoch"], "auc_stop": r["val_final"]["auc"], "reach": reach,
               "floor_to_stop": r["val_final"]["auc"] - float(auc[floor_ep - 1])}
        out.setdefault("secondary", {})[s] = rec
        print(f"  {s}: first trigger ep {rec['first_trigger']} {rec['auc_first_trigger']:.5f} | ep200 {auc[199]:.5f} | "
              f"post-2015 stop ep {rec['post2015_epoch']} {rec['auc_post2015']:.5f} | lr floor ep {floor_ep} "
              f"{rec['auc_lr_floor']:.5f} (5-ep mean {rec['auc_lr_floor_5ep']:.5f}) | stop ep {rec['stop_epoch']} "
              f"{rec['auc_stop']:.5f} | floor->stop {rec['floor_to_stop']:+.5f} | 50/90/99% of the gain by epochs "
              f"{reach['0.5']}/{reach['0.9']}/{reach['0.99']}")
    for k in ("auc_first_trigger", "auc_post2015", "auc_lr_floor", "auc_stop"):
        v = np.array([out["secondary"][s][k] for s in SEEDS])
        v35 = v[2:]
        print(f"  {k:18s}: 5-seed mean {v.mean():.5f} +- {v.std(ddof=1):.5f}; seeds 3-5 {v35.mean():.5f} +- "
              f"{v35.std(ddof=1):.5f}")

    # ------------------------------------------------------------ 3. EMA minus live
    print("\n3. EMA minus live val AUC (5-epoch readouts and new bests; EMAs start at epoch 200)")
    for s, r in R.items():
        ep = r["ep"]
        rows = []
        for a, b in EMA_BLOCKS:
            b = min(b, len(ep))
            m = (ep >= a) & (ep <= b) & ~np.isnan(r["auc_ema1"])
            if not m.any():
                continue
            rows.append({"a": a, "b": b, "n": int(m.sum()),
                         **{f"gap{k}": float(np.mean(r[f"auc_ema{k}"][m] - r["auc"][m])) for k in (1, 5, 20)}})
        floor = (ep >= 542) & ~np.isnan(r["auc_ema1"])
        vf = r["val_final"]
        stop = {k: vf[f"auc_ema{k}"] - vf["auc"] for k in (1, 5, 20)}
        floor_gap = {k: float(np.mean(r[f"auc_ema{k}"][floor] - r["auc"][floor])) for k in (1, 5, 20)}
        out.setdefault("ema_gap", {})[s] = {"blocks": rows, "floor": floor_gap, "stop": stop,
                                            "n_floor": int(floor.sum())}
        b0 = rows[0]
        print(f"  {s}: 201-205 (n {b0['n']}) ema1/5/20 {b0['gap1']:+.5f}/{b0['gap5']:+.5f}/{b0['gap20']:+.5f} | "
              + " | ".join(f"{x['a']}-{x['b']} {x['gap1']:+.5f}" for x in rows[1:])
              + f" | floor 542-stop (n {int(floor.sum())}) ema1 {floor_gap[1]:+.6f} ema20 {floor_gap[20]:+.6f} | at the "
              f"stop ema1/5/20 {stop[1]:+.6f}/{stop[5]:+.6f}/{stop[20]:+.6f}")
        g0 = b0["gap1"]
        print(f"      share of the anneal's gain recovered by a 1-epoch EMA at 201-205: "
              f"{g0 / out['decision'][s]['gain']:.2f}")

    # ------------------------------------------------------------ 4. train vs val loss
    print("\n4. running train loss vs val loss (BCE, no L2 term); gap = val - train")
    for s, r in R.items():
        tl, vl, last = r["train_loss"], r["loss"], len(r["ep"])
        imin = int(np.nanargmin(vl))
        sl_v = float(np.polyfit(np.arange(542, last + 1), vl[541:], 1)[0] * 100)
        sl_t = float(np.polyfit(np.arange(542, last + 1), tl[541:], 1)[0] * 100)
        rec = {f"{a}-{b}": {"train": blk(tl, a, b), "val": blk(vl, a, b)} for a, b in
               [(191, 200), (291, 300), (391, 400), (532, 541), (691, 700)]}
        rec.update(last10={"train": blk(tl, last - 9, last), "val": blk(vl, last - 9, last)}, min_val_loss=float(vl[imin]),
                   min_val_loss_epoch=imin + 1, val_slope_per100_floor=sl_v, train_slope_per100_floor=sl_t)
        out.setdefault("loss_gap", {})[s] = rec
        print(f"  {s}: " + " | ".join(f"{k}: {v['train']:.4f}/{v['val']:.4f} ({v['val'] - v['train']:+.4f})"
                                      for k, v in rec.items() if isinstance(v, dict))
              + f" | min val loss {vl[imin]:.5f} at epoch {imin + 1} (stop {last}); slopes at the floor per 100 epochs:"
              f" val {sl_v:+.6f}, train {sl_t:+.6f}")

    # ------------------------------------------------------------ 5. stop signals
    print("\n5. stop signals on the val objective (MonitorBased 1e-5, N 10; the 2014 rule stops on the 200th)")
    for s, r in R.items():
        rep = stopping.replay(r["obj"], patience=10, rel=1e-5, rule="pylearn2_2014", max_signals=200)
        cd = np.array(rep["countdowns"])
        sig = cd <= 0
        bests = np.array(rep["bests"])
        logged = r["signals"][200:]
        assert np.array_equal(np.cumsum(sig)[200:], logged.astype(int)), f"{s}: replayed signals differ from the log"
        sig_ep = np.nonzero(sig)[0] + 1
        obj, last = r["obj"], len(r["obj"])
        x = np.arange(542, last + 1)
        fit = np.polyfit(x, obj[541:], 1)
        res = obj[541:] - np.polyval(fit, x)
        rec = {"by_200": int(sig[:200].sum()), "anneal_201_541": int(sig[200:541].sum()),
               "bests_201_541": int(((bests >= 201) & (bests <= 541)).sum()),
               "floor_542_stop": int(sig[541:].sum()), "bests_floor": int((bests > 541).sum()),
               "floor_epochs": last - 541, "rate_floor": float(sig[541:].mean()),
               "signal_epochs": {k: int(sig_ep[k - 1]) for k in (100, 150, 199, 200)},
               "last_best_before_stop": int(bests[bests <= sig_ep[199]][-1]),
               "floor_obj_slope_per_10": float(fit[0] * 10), "floor_obj_resid_sd": float(res.std(ddof=2)),
               "threshold": float(1e-5 * np.nanmin(obj))}
        # the post-April-2015 rule stops at the first signal at least 200 epochs after the first trigger: how long
        # the signal-free stretch of the anneal before that stop lasted
        ft = rep["first_trigger"]
        p15 = int(sig_ep[sig_ep >= ft + 200][0])
        before = sig_ep[(sig_ep > 200) & (sig_ep < p15)]
        rec["post2015"] = {"earliest": ft + 200, "epoch": p15,
                           "no_signal_from": int(before[-1]) + 1 if len(before) else 201}
        out.setdefault("signals", {})[s] = rec
        print(f"  {s}: post-2015 stop (first signal at or after epoch {ft + 200}) at epoch {p15}; no signal from epoch "
              f"{rec['post2015']['no_signal_from']} until then")
        print(f"  {s}: signals by 200: {rec['by_200']}; 201-541: {rec['anneal_201_541']} (new bests "
              f"{rec['bests_201_541']}); 542-stop: {rec['floor_542_stop']} in {rec['floor_epochs']} epochs "
              f"({rec['rate_floor']:.2f}/epoch; new bests {rec['bests_floor']}); signal 100/150/199/200 at epochs "
              f"{rec['signal_epochs'][100]}/{rec['signal_epochs'][150]}/{rec['signal_epochs'][199]}/"
              f"{rec['signal_epochs'][200]}; last new best {rec['last_best_before_stop']}; val objective at the floor:"
              f" slope {rec['floor_obj_slope_per_10']:+.2e}/10 ep, residual sd {rec['floor_obj_resid_sd']:.2e}, "
              f"new-best threshold {rec['threshold']:.2e}")
    # how far the stop epoch is explained by the signals carried into the floor and the floor's signal rate
    for s in SEEDS:
        x = out["signals"][s]
        need = 200 - x["by_200"] - x["anneal_201_541"]
        print(f"  {s}: signals still needed at the floor {need}, at {x['rate_floor']:.3f}/epoch -> "
              f"{need / x['rate_floor']:.0f} epochs (observed {x['floor_epochs']})")

    # ------------------------------------------------------------ 6. seed spread over epochs
    print("\n6. each seed's live val AUC minus the five-seed mean, block means (common epochs only)")
    n = min(len(R[s]["auc"]) for s in SEEDS)
    A = np.vstack([R[s]["auc"][:n] for s in SEEDS])
    D = A - A.mean(axis=0)
    blocks = [(151, 200), (201, 250), (251, 300), (301, 400), (401, 541), (542, 700), (701, n)]
    for i, s in enumerate(SEEDS):
        print(f"  {s}: " + ", ".join(f"{a}-{b}: {blk(D[i], a, b):+.5f}" for a, b in blocks))
    rank = lambda e: list(np.argsort(-A[:, e - 1]) + 1)
    sd_ep = A.std(axis=0, ddof=1)
    print(f"  ranking (best first, seed numbers): ep200 {rank(200)}, ep300 {rank(300)}, ep541 {rank(541)}, "
          f"ep700 {rank(700)}, ep{n} {rank(n)}")
    print(f"  five-seed SD of live val AUC by block: " + ", ".join(f"{a}-{b}: {blk(sd_ep, a, b):.5f}" for a, b in blocks))
    late = slice(600, n)
    for i, s in enumerate(SEEDS):
        print(f"  {s}: epochs 601-{n} minus the mean: mean {D[i, late].mean():+.5f}, sd {D[i, late].std(ddof=1):.5f}")
    out["seed_spread_curves"] = {"common_epochs": n, "sd_by_block": {f"{a}-{b}": blk(sd_ep, a, b) for a, b in blocks},
                                 "dev_by_block": {s: {f"{a}-{b}": blk(D[i], a, b) for a, b in blocks}
                                                  for i, s in enumerate(SEEDS)}}

    # ------------------------------------------------------------ 7. events, logs, throughput
    print("\n7. events, resumes, non-finite values, logs")
    for s, r in R.items():
        ev1 = [e["event"] for e in r["events1"]]
        ev2 = [(e["event"], e.get("epoch")) for e in r["events2"]]
        nonfinite_val = int(np.sum(~np.isfinite(r["auc"])) + np.sum(~np.isfinite(r["loss"])))
        lt1, lt2 = log_tail(CTRL[s]), log_tail(ARM[s])
        print(f"  {s}: control events {ev1}, resumes {r['status_ctrl']['resumes']}; continuation events {ev2}, resumes "
              f"{r['status']['resumes']}; non-finite train losses {r['nonfinite_train']}, non-finite val values "
              f"{nonfinite_val}; launches per log {lt1['launches']}/{lt2['launches']}; suspicious log lines "
              f"{lt1['n_suspicious']}/{lt2['n_suspicious']} {lt1['suspicious'] + lt2['suspicious']}")
        print(f"      control log ends: {lt1['last'][:150]}")
        print(f"      continuation log ends: {lt2['last'][:150]}")
        out.setdefault("events", {})[s] = {"control": ev1, "continuation": ev2, "nonfinite_train": r["nonfinite_train"],
                                           "nonfinite_val": nonfinite_val, "resumes": [r["status_ctrl"]["resumes"],
                                                                                       r["status"]["resumes"]],
                                           "log_ends": [lt1["last"], lt2["last"]],
                                           "suspicious": lt1["suspicious"] + lt2["suspicious"]}

    print("\n   throughput (wall clock from the first to the last record of each stage, evaluations included; "
          "training-only rate from the logged samples/s)")
    spans = {}
    for s, r in R.items():
        for stage, tr, val, d in (("stage1", r["train1"], r["val1"], CTRL[s]), ("cont", r["train2"], r["val2"], ARM[s])):
            recs = [t for e in sorted(tr) for t in tr[e]]
            t = np.array([x["t"] for x in recs])
            if stage == "stage1":
                t0, t1, epochs = iso(r["status_ctrl"]["started_at"]), val[200]["t"], 200
            else:
                t0 = next(e["t"] for e in r["events2"] if e["event"] == "init_from")
                t1 = next(e["t"] for e in r["events2"] if e["event"] == "early_stopping")
                epochs = r["val_final"]["epoch"] - 200
            spans[(s, stage)] = (t0, t1, t, recs)
            wall = t1 - t0
            gaps = np.diff(t)
            out.setdefault("throughput", {}).setdefault(s, {})[stage] = {
                "epochs": epochs, "wall_s": wall, "s_per_epoch": wall / epochs,
                "wall_sps": epochs * SAMPLES_PER_EPOCH / wall, "train_sps": train_rate(recs, np.ones(len(recs), bool)),
                "max_gap_s": float(gaps.max()), "max_gap_epoch": int(recs[int(np.argmax(gaps)) + 1]["epoch"]) + 1}
            x = out["throughput"][s][stage]
            print(f"  {s} {stage:6s}: {epochs} epochs in {wall:,.0f} s ({wall / 3600:.2f} h), {x['s_per_epoch']:.1f} s/epoch, "
                  f"{x['wall_sps']:,.0f} samples/s wall, {x['train_sps']:,.0f} training-only; largest gap between "
                  f"records {x['max_gap_s']:.1f} s (epoch {x['max_gap_epoch']})")
    # overlaps of the parallel processes (seeds 3 and 4: both stages; seeds 1 and 2: the continuation)
    print("  parallel overlaps (training-only rate inside / outside the overlap):")
    for pair, stage in ((("s3", "s4"), "stage1"), (("s3", "s4"), "cont"), (("s1", "s2"), "cont")):
        a0, a1 = spans[(pair[0], stage)][:2]
        b0, b1 = spans[(pair[1], stage)][:2]
        o0, o1 = max(a0, b0), min(a1, b1)
        agg = 0.0
        txt = []
        for s in pair:
            _, _, t, recs = spans[(s, stage)]
            inside = (t > o0) & (t <= o1)
            agg += train_rate(recs, inside)
            txt.append(f"{s} {train_rate(recs, inside):,.0f} in / {train_rate(recs, ~inside):,.0f} out "
                       f"({int((~inside).sum())} records out)")
        print(f"   {pair} {stage}: overlap {(o1 - o0) / 3600:.2f} h; " + "; ".join(txt) + f"; aggregate {agg:,.0f}")
        out.setdefault("overlaps", {})[f"{pair[0]}{pair[1]}_{stage}"] = {"hours": (o1 - o0) / 3600, "aggregate": agg}
    alone = out["throughput"]["s5"]
    print(f"  seed 5 alone: stage 1 {alone['stage1']['wall_sps']:,.0f} wall / {alone['stage1']['train_sps']:,.0f} "
          f"training-only; continuation {alone['cont']['wall_sps']:,.0f} / {alone['cont']['train_sps']:,.0f}")
    for stage in ("stage1", "cont"):
        agg = sum(out["throughput"][s][stage]["wall_sps"] for s in ("s3", "s4"))
        print(f"  {stage}: seeds 3+4 in parallel, aggregate wall-clock {agg:,.0f} samples/s = "
              f"{agg / out['throughput']['s5'][stage]['wall_sps']:.2f}x seed 5 alone")
    q = [json.loads(x) for x in open(ROOT / "runs/_queue/q005-i001-final-model.jsonl")]
    q0, q1 = iso(q[0]["at"]), iso(q[-1]["at"])
    idle = iso(next(x["at"] for x in q if x["event"] == "start" and x["index"] == 4)) - \
        iso(next(x["at"] for x in q if x["event"] == "end" and x["index"] == 1))
    print(f"  q005 wall clock {(q1 - q0) / 3600:.2f} h ({q[0]['at']} to {q[-1]['at']}), of which {idle / 3600:.2f} h "
          f"between the end of seed 3 and the start of seed 5; process-hours "
          f"{sum(x['seconds'] for x in q if x['event'] == 'end') / 3600:.2f}")
    out["queue"] = {"wall_h": (q1 - q0) / 3600, "idle_h": idle / 3600,
                    "process_h": sum(x["seconds"] for x in q if x["event"] == "end") / 3600}

    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1, default=float) + "\n")
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

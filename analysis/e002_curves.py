"""E002 (q004): learning curves of the paper-protocol DN trained to the authors' 2014 stopping rule (read-only).

    python analysis/e002_curves.py [--json OUT]

Each E002 run continues an E001 run from its epoch-200 state, so a run's curve is E001's metrics.jsonl for
epochs 1-200 joined to E002's for epochs 201-stop. Training records carry the 0-based index of the epoch in
progress; eval records carry the completed epoch number (train epoch e -> eval epoch e + 1).

For each seed it reports:
  1. the protocol checkpoint (final weights at the stop, eval/val.json) against the control (E001's epoch-200
     final, eval/val.json), and the 2014 rule replayed on the joined val objective (stopping.replay), which must
     give the logged stop, first trigger and post-April-2015 stop;
  2. secondary readouts: val AUC where the lr reaches its 1e-6 floor (from the logged lr), at the post-2015 stop
     (summary.stopping), at the 2014-rule stop; the EMA readouts (auc_ema1/5/20) against the live weights over
     the run, by block of epochs and against the effective step lr/(1-momentum);
  3. running train loss against val loss (generalization gap) by block of epochs;
  4. how the stop signals accumulated: signals and new bests of the val objective per block, countdown resets
     and the slope of the val objective at the lr floor;
  5. seed spread: seed 2 minus seed 1 per epoch (live) and at the EMA readouts, by block;
  6. throughput: sustained samples/s per run over the whole run (wall clock, evaluations included) and the
     training-only rate logged per 2000 steps, in the overlap of the two processes and after it.
The test split is never read; nothing is written into run directories.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from higgs import stopping

ROOT = Path(__file__).resolve().parents[1]
E001 = {s: ROOT / f"runs/baldi2014-dn-all-200/e5ba492053-{s}" for s in ("s1", "s2")}
E002 = {s: ROOT / f"runs/baldi2014-dn-all-published/21642f2c1e-{s}" for s in ("s1", "s2")}
SAMPLES_PER_EPOCH = 10_000_000
BLOCKS = [(1, 100), (101, 200), (201, 250), (251, 300), (301, 350), (351, 400), (401, 450), (451, 500),
          (501, 541), (542, 600), (601, 700), (701, 800), (801, 893)]


def read_metrics(run_dir: Path) -> tuple[dict[int, list[dict]], dict[int, dict], list[dict]]:
    train: dict[int, list[dict]] = {}
    val: dict[int, dict] = {}
    events: list[dict] = []
    for line in open(run_dir / "metrics.jsonl"):
        r = json.loads(line)
        if r.get("kind") == "train":
            train.setdefault(r["epoch"] + 1, []).append(r)  # 0-based epoch in progress -> completed epoch number
        elif r.get("kind") == "eval" and r.get("split") == "val":
            val[r["epoch"]] = r
        elif r.get("kind") == "event":
            events.append(r)
    return train, val, events


def joined(seed: str) -> dict:
    """Epochs 1-200 from E001 and 201-stop from E002 as arrays indexed by epoch - 1."""
    t1, v1, ev1 = read_metrics(E001[seed])
    t2, v2, ev2 = read_metrics(E002[seed])
    assert sorted(v1) == list(range(1, 201)), "E001 must hold eval epochs 1-200"
    assert min(v2) == 201 and sorted(v2) == list(range(201, max(v2) + 1)), "E002 must hold eval epochs 201..stop"
    val = {**v1, **v2}
    train = {**t1, **t2}
    ep = np.arange(1, max(val) + 1)
    g = lambda k: np.array([val[e].get(k, np.nan) for e in ep], dtype=float)
    tl = np.array([np.mean([r["loss"] for r in train[e]]) for e in ep])
    nan_train = sum(1 for e in ep for r in train[e] if not math.isfinite(r["loss"]))
    return {"ep": ep, "auc": g("auc"), "loss": g("loss"), "obj": g("objective"), "lr": g("lr"), "mom": g("momentum"),
            "countdown": g("es_countdown"), "signals": g("es_signals"), "train_loss": tl,
            **{f"auc_ema{k}": g(f"auc_ema{k}") for k in (1, 5, 20)},
            **{f"loss_ema{k}": g(f"loss_ema{k}") for k in (1, 5, 20)},
            "train_records": train, "events_e001": ev1, "events_e002": ev2, "nan_train": nan_train,
            "summary": json.loads((E002[seed] / "summary.json").read_text()),
            "status": json.loads((E002[seed] / "status.json").read_text()),
            "val_final": json.loads((E002[seed] / "eval/val.json").read_text()),
            "control_final": json.loads((E001[seed] / "eval/val.json").read_text())}


def blk(x: np.ndarray, a: int, b: int) -> float:
    b = min(b, len(x))
    return float(np.nanmean(x[a - 1:b])) if b >= a else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", help="write the numbers to this file")
    args = ap.parse_args()
    out: dict = {}
    R = {s: joined(s) for s in E002}

    # ------------------------------------------------------------ 1. decision numbers and rule replay
    print("1. protocol checkpoint (final weights at the 2014-rule stop) vs control (E001 epoch-200 final), val AUC")
    fin, ctl = [], []
    for s, r in R.items():
        vf, cf, sm = r["val_final"], r["control_final"], r["summary"]
        assert vf["checkpoint"] == "final" and cf["checkpoint"] == "final" and cf["epoch"] == 200
        fin.append(vf["auc"]); ctl.append(cf["auc"])
        rep = stopping.replay(r["obj"], patience=10, rel=1e-5, rule="pylearn2_2014", max_signals=200)
        st = sm["stopping"]
        ok = (rep["stop_epoch"] == st["stop_epoch"] == vf["epoch"] and rep["first_trigger"] == st["first_trigger_epoch"]
              and rep["es"]["post2015"] == st["post2015_stop_epoch"])
        print(f"  {s}: stop epoch {vf['epoch']} val AUC {vf['auc']:.6f} [{vf['auc_ci_low']:.4f}, {vf['auc_ci_high']:.4f}]"
              f" | control epoch 200 {cf['auc']:.6f} | gain {vf['auc'] - cf['auc']:+.6f} | replay of the 2014 rule on "
              f"the joined val objective: stop {rep['stop_epoch']}, first trigger {rep['first_trigger']}, post2015 "
              f"{rep['es']['post2015']} -> {'matches the run' if ok else 'MISMATCH'}")
        out.setdefault("decision", {})[s] = {"final_epoch": vf["epoch"], "final_auc": vf["auc"],
                                            "control_auc": cf["auc"], "gain": vf["auc"] - cf["auc"],
                                            "replay_matches": ok}
    fin, ctl = np.array(fin), np.array(ctl)
    gains = fin - ctl
    print(f"  2-seed mean +- sd: arm {fin.mean():.6f} +- {fin.std(ddof=1):.6f}; control {ctl.mean():.6f} +- "
          f"{ctl.std(ddof=1):.6f}; paired gain {gains.mean():+.6f} +- {gains.std(ddof=1):.6f} (sd over seeds)")
    out["decision"]["mean"] = {"arm": fin.mean(), "arm_sd": fin.std(ddof=1), "control": ctl.mean(),
                               "control_sd": ctl.std(ddof=1), "gain": gains.mean(), "gain_sd": gains.std(ddof=1)}

    # ------------------------------------------------------------ 2. secondary readouts
    print("\n2. secondary readouts (val AUC, live weights unless stated)")
    for s, r in R.items():
        ep, lr, mom, auc = r["ep"], r["lr"], r["mom"], r["auc"]
        floor_ep = int(ep[np.argmax(lr <= 1e-6 * (1 + 1e-9))])
        first_floor_step = min(t["step"] for e in r["train_records"] for t in r["train_records"][e] if t["lr"] <= 1e-6 * (1 + 1e-9))
        st = r["summary"]["stopping"]
        eff = lr / (1 - mom)
        print(f"  {s}: lr reaches 1e-6 in epoch {floor_ep} (first logged train record at the floor: step "
              f"{first_floor_step:,}); val AUC there {auc[floor_ep - 1]:.6f} (mean of epochs {floor_ep - 2}-{floor_ep + 2}: "
              f"{blk(auc, floor_ep - 2, floor_ep + 2):.6f}); EMA readouts nearest: " +
              ", ".join(f"ep{e} ema1/5/20 {r['auc_ema1'][e - 1]:.6f}/{r['auc_ema5'][e - 1]:.6f}/{r['auc_ema20'][e - 1]:.6f}"
                        for e in (floor_ep - 1, floor_ep + 4) if not np.isnan(r['auc_ema1'][e - 1])))
        print(f"      post-2015 stop epoch {st['post2015_stop_epoch']} val AUC {st['post2015']['val_auc']:.6f}; 2014-rule "
              f"stop epoch {st['stop_epoch']} val AUC {r['val_final']['auc']:.6f}; first trigger {st['first_trigger_epoch']} "
              f"{r['summary']['es_trigger']['val_auc']:.6f}; epoch 1000 not reached")
        print(f"      effective step lr/(1-m): ep200 {eff[199]:.4f}, ep250 {eff[249]:.4f}, ep300 {eff[299]:.4f}, ep345 "
              f"{eff[344]:.5f}, ep400 {eff[399]:.5f}, ep{floor_ep} {eff[floor_ep - 1]:.6f}")
        print(f"      val AUC milestones: " + ", ".join(f"ep{e} {auc[e - 1]:.5f}" for e in (200, 225, 250, 275, 300, 350, 400, 450, 500, 541, 600, 700, 800, len(ep))))
        # share of the total gain (epoch-200 final -> stop) reached by each epoch, from 5-epoch means
        tot = r["val_final"]["auc"] - auc[199]
        reach = {}
        for frac in (0.5, 0.8, 0.9, 0.95, 0.99):
            sm5 = np.array([blk(auc, e - 2, e + 2) for e in range(203, len(ep) - 1)])
            idx = np.argmax(sm5 - auc[199] >= frac * tot)
            reach[frac] = 203 + int(idx)
        print(f"      epoch where the 5-epoch mean first reaches x of the total gain ({tot:+.5f}): "
              + ", ".join(f"{int(k * 100)}%: {v}" for k, v in reach.items()))
        out.setdefault("secondary", {})[s] = {
            "lr_floor_epoch": floor_ep, "lr_floor_first_step": first_floor_step, "auc_at_lr_floor": auc[floor_ep - 1],
            "auc_lr_floor_5ep_mean": blk(auc, floor_ep - 2, floor_ep + 2),
            "post2015_epoch": st["post2015_stop_epoch"], "post2015_auc": st["post2015"]["val_auc"],
            "stop_epoch": st["stop_epoch"], "stop_auc": r["val_final"]["auc"], "first_trigger": st["first_trigger_epoch"],
            "milestones": {int(e): float(auc[e - 1]) for e in (200, 250, 300, 345, 400, 500, 541, 600, 700, 800)},
            "share_of_gain_reached": {str(k): v for k, v in reach.items()}}

    print("\n   EMA minus live val AUC (at the 5-epoch readouts; EMAs start at epoch 200 from the epoch-200 weights)")
    print("   block        eff step     n  ema1-live  ema5-live  ema20-live | live sd(ep-to-ep)")
    for s, r in R.items():
        ep, eff = r["ep"], r["lr"] / (1 - r["mom"])
        print(f"   {s}")
        rows = []
        for a, b in [(201, 205), (206, 225), (226, 250), (251, 275), (276, 300), (301, 350), (351, 400), (401, 450),
                     (451, 500), (501, 541), (542, 600), (601, 700), (701, 800), (801, 893)]:
            b = min(b, len(ep))
            m = (ep >= a) & (ep <= b) & ~np.isnan(r["auc_ema1"])
            if not m.any():
                continue
            g = {k: float(np.mean(r[f"auc_ema{k}"][m] - r["auc"][m])) for k in (1, 5, 20)}
            d = np.diff(r["auc"][a - 1:b])
            sd = float(np.std(d, ddof=1) / math.sqrt(2)) if len(d) > 2 else float("nan")
            rows.append({"a": a, "b": b, "eff": blk(eff, a, b), "n": int(m.sum()), **{f"gap{k}": v for k, v in g.items()},
                         "live_sd": sd})
            print(f"   {a:4d}-{b:<4d}  {blk(eff, a, b):.2e}  {int(m.sum()):3d}  {g[1]:+.5f}   {g[5]:+.5f}   {g[20]:+.5f}   | {sd:.5f}")
        out.setdefault("ema_gap", {})[s] = rows
        st = r["val_final"]
        print(f"   at the stop: ema1 {st['auc_ema1'] - st['auc']:+.6f}, ema5 {st['auc_ema5'] - st['auc']:+.6f}, ema20 "
              f"{st['auc_ema20'] - st['auc']:+.6f} (live {st['auc']:.6f})")
        # scaling of the ema1 gain with the effective step while the step anneals (epochs 201-400)
        m = (ep >= 201) & (ep <= 450) & ~np.isnan(r["auc_ema1"])
        gap = r["auc_ema1"][m] - r["auc"][m]
        pos = gap > 0
        k, c = np.polyfit(np.log(eff[m][pos]), np.log(gap[pos]), 1)
        print(f"   log-log fit of (ema1 - live) on eff over epochs 201-450 ({pos.sum()} of {m.sum()} readouts positive): "
              f"slope {k:.2f}")
        out["ema_gap"][s + "_loglog_slope"] = float(k)

    # ------------------------------------------------------------ 3. train vs val loss
    print("\n3. running train loss vs val loss (BCE, no L2 term); gap = val - train")
    for s, r in R.items():
        tl, vl = r["train_loss"], r["loss"]
        print(f"  {s}: " + " | ".join(f"{a}-{b}: {blk(tl, a, b):.4f}/{blk(vl, a, b):.4f} ({blk(vl - tl, a, b):+.4f})"
                                      for a, b in [(191, 200), (291, 300), (391, 400), (532, 541), (691, 700), (876, 885)]))
        last = len(r["ep"])
        print(f"      last 10 epochs {blk(tl, last - 9, last):.5f}/{blk(vl, last - 9, last):.5f} (gap "
              f"{blk(vl - tl, last - 9, last):+.5f}); min val loss {np.nanmin(vl):.5f} at epoch {int(np.nanargmin(vl)) + 1}; "
              f"val loss slope over epochs 542-{last}: {np.polyfit(np.arange(542, last + 1), vl[541:], 1)[0] * 100:+.6f}"
              f" per 100 epochs; train loss slope {np.polyfit(np.arange(542, last + 1), tl[541:], 1)[0] * 100:+.6f}")
        out.setdefault("loss_gap", {})[s] = {f"{a}-{b}": {"train": blk(tl, a, b), "val": blk(vl, a, b)}
                                             for a, b in BLOCKS}

    # ------------------------------------------------------------ 4. stop signals
    print("\n4. stop signals on the val objective (MonitorBased prop_decrease 1e-5, N 10; 2014 rule stops on the 200th)")
    for s, r in R.items():
        rep = stopping.replay(r["obj"], patience=10, rel=1e-5, rule="pylearn2_2014", max_signals=200)
        cd = np.array(rep["countdowns"])
        sig = cd <= 0
        bests = np.array(rep["bests"])
        logged = r["signals"][200:]
        assert np.array_equal(np.cumsum(sig)[200:], logged.astype(int)), "replayed signals differ from the logged ones"
        print(f"  {s}: signals by epoch 200: {int(sig[:200].sum())}; per block (signals / new bests): " +
              ", ".join(f"{a}-{b}: {int(sig[a - 1:b].sum())}/{int(((bests >= a) & (bests <= b)).sum())}" for a, b in BLOCKS))
        sig_ep = np.nonzero(sig)[0] + 1
        print(f"      signal 100 at epoch {sig_ep[99]}, 150 at {sig_ep[149]}, 190 at {sig_ep[189]}, 199 at {sig_ep[198]}, "
              f"200 at {sig_ep[199]}; last new best before the stop: epoch {bests[bests <= sig_ep[199]][-1]}; new bests "
              f"after epoch 541: {int((bests > 541).sum())}")
        obj = r["obj"]
        last = len(obj)
        sl = np.polyfit(np.arange(542, last + 1), obj[541:], 1)[0]
        res = obj[541:] - np.polyval(np.polyfit(np.arange(542, last + 1), obj[541:], 1), np.arange(542, last + 1))
        print(f"      val objective at the floor (epochs 542-{last}): slope {sl * 10:+.2e} per 10 epochs, residual sd "
              f"{res.std(ddof=2):.2e}; the 1e-5 relative threshold is {1e-5 * np.nanmin(obj):.2e}; best {np.nanmin(obj):.6f}")
        out.setdefault("signals", {})[s] = {"by_200": int(sig[:200].sum()),
                                            "per_block": {f"{a}-{b}": [int(sig[a - 1:b].sum()),
                                                                       int(((bests >= a) & (bests <= b)).sum())]
                                                          for a, b in BLOCKS},
                                            "signal_epochs": {"100": int(sig_ep[99]), "150": int(sig_ep[149]),
                                                              "190": int(sig_ep[189]), "199": int(sig_ep[198]),
                                                              "200": int(sig_ep[199])},
                                            "floor_obj_slope_per_10": float(sl * 10), "floor_obj_resid_sd": float(res.std(ddof=2))}

    # ------------------------------------------------------------ 5. seed spread over epochs
    print("\n5. seed 2 minus seed 1, val AUC")
    a1, a2 = R["s1"]["auc"], R["s2"]["auc"]
    n = min(len(a1), len(a2))
    d = a2[:n] - a1[:n]
    print("   live, block means: " + ", ".join(f"{a}-{b}: {blk(d, a, b):+.5f}" for a, b in
                                              [(101, 150), (151, 200), (201, 250), (251, 300), (301, 400), (401, 541),
                                               (542, 700), (701, 885)]))
    for k in (1, 20):
        e1, e2 = R["s1"][f"auc_ema{k}"][:n], R["s2"][f"auc_ema{k}"][:n]
        m = ~np.isnan(e1) & ~np.isnan(e2)
        de = e2[m] - e1[m]
        epm = np.arange(1, n + 1)[m]
        print(f"   ema{k} at common readouts: " + ", ".join(
            f"{a}-{b}: {de[(epm >= a) & (epm <= b)].mean():+.5f} (n {((epm >= a) & (epm <= b)).sum()})"
            for a, b in [(201, 250), (251, 300), (301, 400), (401, 541), (542, 700), (701, 885)]))
    late = slice(600, n)
    print(f"   live epochs 601-{n}: mean {d[late].mean():+.5f}, sd {d[late].std(ddof=1):.5f}, min {d[late].min():+.5f}, "
          f"max {d[late].max():+.5f}; epochs 181-200: mean {d[180:200].mean():+.5f}, sd {d[180:200].std(ddof=1):.5f}")
    print(f"   at the stops: {R['s2']['val_final']['auc'] - R['s1']['val_final']['auc']:+.6f} (s2 ep "
          f"{R['s2']['val_final']['epoch']}, s1 ep {R['s1']['val_final']['epoch']}); at epoch 200 {d[199]:+.6f}")
    for s, r in R.items():
        x = r["auc"]
        print(f"   {s} live val AUC epoch-to-epoch: sd of the first difference / sqrt 2 over 181-200 "
              f"{np.std(np.diff(x[180:200]), ddof=1) / math.sqrt(2):.6f}, over 801-{len(x)} "
              f"{np.std(np.diff(x[800:]), ddof=1) / math.sqrt(2):.6f}; range over 801-{len(x)} "
              f"{x[800:].min():.5f}-{x[800:].max():.5f}")
    out["seed_spread"] = {"live_late_mean": float(d[late].mean()), "live_late_sd": float(d[late].std(ddof=1)),
                          "at_stop": R['s2']['val_final']['auc'] - R['s1']['val_final']['auc'], "at_200": float(d[199]),
                          "e001_181_200_mean": float(d[180:200].mean())}

    # ------------------------------------------------------------ 6. events, NaNs, throughput
    print("\n6. events, NaNs and throughput")
    t_span = {}
    for s, r in R.items():
        ev = [(e["event"], e.get("epoch")) for e in r["events_e002"]]
        st = r["status"]
        recs = [t for e in sorted(r["train_records"]) if e > 200 for t in r["train_records"][e]]
        ts = np.array([t["t"] for t in recs])
        init_t = next(e["t"] for e in r["events_e002"] if e["event"] == "init_from")
        stop_t = next(e["t"] for e in r["events_e002"] if e["event"] == "early_stopping")
        t_span[s] = (init_t, stop_t)
        epochs = r["val_final"]["epoch"] - 200
        wall = stop_t - init_t
        sps_wall = epochs * SAMPLES_PER_EPOCH / wall
        gaps = np.diff(ts)
        print(f"  {s}: events {ev}; resumes {st['resumes']}; non-finite train losses {r['nan_train']}; "
              f"non-finite val AUC {int(np.isnan(r['auc']).sum())}; {epochs} epochs in {wall:,.0f} s "
              f"({wall / 3600:.2f} h): {wall / epochs:.1f} s per epoch, sustained {sps_wall:,.0f} samples/s with "
              f"evaluations; summary.samples_per_second {r['summary']['samples_per_second']:,.0f} (mean of the last 200 "
              f"logging intervals); largest gap between train records {gaps.max():.1f} s at epoch "
              f"{recs[int(np.argmax(gaps)) + 1]['epoch'] + 1}")
        out.setdefault("throughput", {})[s] = {"epochs": epochs, "wall_s": wall, "s_per_epoch": wall / epochs,
                                               "sustained_sps": sps_wall, "summary_sps": r["summary"]["samples_per_second"]}
    overlap_end = min(t_span["s1"][1], t_span["s2"][1])
    overlap_start = max(t_span["s1"][0], t_span["s2"][0])
    print(f"  overlap of the two processes: {(overlap_end - overlap_start) / 3600:.2f} h")
    agg = 0.0
    for s, r in R.items():
        recs = [t for e in sorted(r["train_records"]) if e > 200 for t in r["train_records"][e]]
        t = np.array([x["t"] for x in recs])
        sps = np.array([x["samples_per_s"] for x in recs], dtype=float)
        steps = np.array([x["step"] for x in recs])
        inside = (t > overlap_start) & (t <= overlap_end)
        after = t > overlap_end
        # training-only rate: samples per second of training time, time-weighted (2000 steps per record)
        tr_rate = lambda m: float((m.sum() * 200_000) / np.sum(200_000 / sps[m])) if m.any() else float("nan")
        # wall-clock rate inside the overlap, evaluations included
        m_in = np.nonzero(inside)[0]
        wall_rate = float((steps[m_in[-1]] - steps[m_in[0]]) * 100 / (t[m_in[-1]] - t[m_in[0]]))
        agg += wall_rate
        hourly = []
        for h in range(int((overlap_end - overlap_start) // 3600) + 1):
            mh = inside & (t > overlap_start + h * 3600) & (t <= overlap_start + (h + 1) * 3600)
            if mh.any():
                hourly.append(round(tr_rate(mh) / 1000))
        print(f"  {s}: in the overlap, training-only {tr_rate(inside):,.0f} samples/s, wall clock (with evaluations) "
              f"{wall_rate:,.0f}; after the overlap {tr_rate(after):,.0f} training-only ({after.sum()} records); "
              f"first 2 min {tr_rate(inside & (t <= overlap_start + 120)):,.0f}; training-only rate by hour of the overlap "
              f"(k samples/s): {hourly}")
        out["throughput"][s].update(overlap_train_sps=tr_rate(inside), overlap_wall_sps=wall_rate,
                                    after_train_sps=tr_rate(after), first2min_train_sps=tr_rate(inside & (t <= overlap_start + 120)),
                                    hourly_k=hourly)
    e001_wall = []
    for s in E001:
        _, v, _ = read_metrics(E001[s])
        tr, _, ev = read_metrics(E001[s])
        t0 = min(x["t"] for x in tr[1])
        t1 = v[200]["t"]
        e001_wall.append(200 * SAMPLES_PER_EPOCH / (t1 - t0))
    print(f"  aggregate wall-clock rate in the overlap {agg:,.0f} samples/s = {agg / np.mean(e001_wall):.2f}x E001's "
          f"single-process wall-clock rate ({np.mean(e001_wall):,.0f}, {[round(x) for x in e001_wall]}); the 41 s "
          f"benchmark measured 373k aggregate = 1.85x of 201.7k")
    out["throughput"]["aggregate_overlap_wall_sps"] = agg
    out["throughput"]["e001_wall_sps"] = e001_wall

    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1, default=float) + "\n")
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

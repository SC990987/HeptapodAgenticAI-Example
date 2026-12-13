"""Checks behind the 2026-12-12 memory consolidation (lesson statuses). Reads run directories, writes nothing.

1. Deferred early-stopping countdown at epoch 200, five seeds of `configs/baldi2014/dn_all_200.yaml`
   (lesson deferred-early-stopping-countdown-stops-at-min-epochs): the MonitorBased rule replayed on each run's
   logged val objective with `higgs.stopping.replay`, the countdown at epoch 200, the last new best before it,
   and whether `configs/baldi2014/dn_all.yaml` (rule monitor_based, min_epochs 200, max 1000) would have stopped
   at epoch 200 (countdown <= 0 there).
2. Cost of the first MonitorBased trigger, five seeds (lesson patience-10-early-stopping-fires-on-validation-noise):
   logged val AUC at the first trigger (`summary.es_trigger`) against the same run at epoch 200
   (`summary.final_val_auc`).
3. Seeded determinism at full scale on MPS (lesson device-resident-data-randperm): E001's interrupted first
   attempt at seed 1 (archived, commit 7102c7f, 22 epochs) against the reported seed 1 run (commit b9f1fdf; the
   same `src/higgs` and config, `git diff 7102c7f b9f1fdf -- src/higgs configs` is empty), record by record.
4. Mid-epoch resume on MPS with HIGGS rows (same lesson): run smoke-e002-cut (interrupted 100 steps into epoch 41
   by `runtime.max_hours=1e-12`, then resumed) against smoke-e002-cont (the same config hash 01d522282d and seed,
   uninterrupted): validation records and every tensor of `checkpoints/last.pt`.
5. What fires the first trigger, five seeds (lesson patience-10-early-stopping-fires-on-validation-noise; added
   after the rigor review of 2026-12-12, which ran the same check from the scratchpad): the rule replayed on the
   val loss alone, the L2 term (val objective minus val loss) over the 10 epochs before the trigger, the val AUC
   trend over the 50 epochs before it, and val AUC 50 epochs after it.
6. Throughput of the runs that trained alone (lessons device-resident-data-randperm and
   batch-100-sgd-is-overhead-bound-on-apple-m5): samples over `active_seconds` from `memory/experiments/runs.jsonl`,
   validation included; a run trained alone if no other run's [created_at, finished_at] overlaps its own.
   `samples_per_second` in the same records covers only the last few epochs and is not used.

Run: python analysis/consolidation_checks.py
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from higgs.stopping import replay

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"


def records(run: Path) -> list[dict]:
    return [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines() if line.strip()]


def val_records(run: Path) -> list[dict]:
    return [r for r in records(run) if r.get("kind") == "eval" and r.get("split") == "val"]


def section1_2() -> None:
    print("== 1-2. dn_all_200, five seeds: countdown at epoch 200 and the first trigger")
    print("seed  first_trigger(replay/summary)  last_best<=200  countdown@200  dn_all stops at 200?"
          "  val@trigger  val@200   gap")
    gaps = []
    for seed in range(1, 6):
        run = RUNS / "baldi2014-dn-all-200" / f"e5ba492053-s{seed}"
        summ = json.loads((run / "summary.json").read_text())
        vals = val_records(run)
        assert [r["epoch"] for r in vals] == list(range(1, 201)), f"s{seed}: val records are not epochs 1-200"
        res = replay([r["objective"] for r in vals], patience=10, rel=1e-5, rule="monitor_based")
        cd200 = res["countdowns"][199]
        last_best = max(b for b in res["bests"] if b <= 200)
        trig, trig_s = res["first_trigger"], summ["es_trigger"]["epoch"]
        v_trig, v200 = summ["es_trigger"]["val_auc"], summ["final_val_auc"]
        assert abs(vals[trig_s - 1]["auc"] - v_trig) < 1e-12, "summary.es_trigger does not match the log"
        gap = v200 - v_trig
        gaps.append(gap)
        print(f"s{seed}   {trig:>3} / {trig_s:<3}                      {last_best:>3}            {cd200:>4}"
              f"           {'yes' if cd200 <= 0 else 'no':<3}               {v_trig:.5f}     {v200:.5f}  "
              f"{gap:+.5f}  ({summ['stop_reason']} at epoch {summ['epochs_completed']})")
    print(f"gap (val@200 - val@first trigger): min {min(gaps):+.5f}, max {max(gaps):+.5f}, "
          f"mean {sum(gaps) / len(gaps):+.5f} over five seeds")


def section3() -> None:
    print("\n== 3. Seed 1 at full scale: archived interrupted attempt vs the reported run")
    arch = RUNS / "_archive" / "20261210T033537Z-q003-reproduce-dn-all" / "baldi2014-dn-all-200" / "e5ba492053-s1"
    fresh = RUNS / "baldi2014-dn-all-200" / "e5ba492053-s1"
    ra, rf = records(arch), records(fresh)
    va, vf = val_records(arch), val_records(fresh)
    n = len(va)
    same_val = all(va[i][k] == vf[i][k] for i in range(n) for k in ("epoch", "auc", "loss", "objective"))
    train_a = {r["step"]: r["loss"] for r in ra if r.get("kind") == "train"}
    train_f = {r["step"]: r["loss"] for r in rf if r.get("kind") == "train"}
    common = sorted(set(train_a) & set(train_f))
    same_train = all(train_a[s] == train_f[s] for s in common)
    print(f"validation epochs compared: {n} (1-{va[-1]['epoch']}); identical auc/loss/objective: {same_val}")
    print(f"train-loss log records compared: {len(common)} (steps {common[0]}-{common[-1]}); identical: {same_train}")
    print(f"epoch {va[-1]['epoch']}: archived auc {va[-1]['auc']!r}, reported auc {vf[n - 1]['auc']!r}")


def section4() -> None:
    print("\n== 4. Mid-epoch resume on MPS: smoke-e002-cut (resumed) vs smoke-e002-cont (uninterrupted)")
    cut = RUNS / "smoke-e002-cut" / "01d522282d-s1"
    cont = RUNS / "smoke-e002-cont" / "01d522282d-s1"
    resume = [r for r in records(cut) if r.get("event") == "resume"]
    print(f"resume events in the cut run: {[(r['epoch'], r['batch'], r['from_step']) for r in resume]}"
          " (epoch done, batch within the next epoch, step)")
    vc, vo = val_records(cut), val_records(cont)
    same_val = len(vc) == len(vo) and all(
        vc[i][k] == vo[i][k] for i in range(len(vc)) for k in ("epoch", "auc", "loss", "objective"))
    print(f"validation records: {len(vc)} vs {len(vo)}; identical: {same_val}")
    a = torch.load(cut / "checkpoints" / "last.pt", map_location="cpu", weights_only=False)
    b = torch.load(cont / "checkpoints" / "last.pt", map_location="cpu", weights_only=False)
    model_same = all(torch.equal(a["model"][k], b["model"][k]) for k in a["model"])
    print(f"last.pt model tensors: {len(a['model'])}; all identical: {model_same}")
    mom_a = [s["momentum_buffer"] for s in a["optimizer"]["state"].values()]
    mom_b = [s["momentum_buffer"] for s in b["optimizer"]["state"].values()]
    assert mom_a and len(mom_a) == len(mom_b)
    print(f"momentum buffers: {len(mom_a)}; identical: {all(torch.equal(x, y) for x, y in zip(mom_a, mom_b))}")
    ema_a = [t for key in ("anchor", "resid") for t in _tensors(a["ema"][key])]
    ema_b = [t for key in ("anchor", "resid") for t in _tensors(b["ema"][key])]
    assert ema_a and len(ema_a) == len(ema_b)
    print(f"weight-EMA tensors: {len(ema_a)} ({sum(t.numel() for t in ema_a):,} values); identical: "
          f"{all(torch.equal(x, y) for x, y in zip(ema_a, ema_b))}")
    print(f"state: epoch {a['state']['epoch']} / {b['state']['epoch']}, step {a['state']['step']} / "
          f"{b['state']['step']}, stop {a['state']['stop_reason']} / {b['state']['stop_reason']}")


def section5() -> None:
    print("\n== 5. dn_all_200, five seeds: what fires the first trigger")
    for seed in range(1, 6):
        run = RUNS / "baldi2014-dn-all-200" / f"e5ba492053-s{seed}"
        vals = val_records(run)
        obj = np.array([r["objective"] for r in vals])
        loss = np.array([r["loss"] for r in vals])
        auc = np.array([r["auc"] for r in vals])
        t = replay(obj, patience=10, rel=1e-5)["first_trigger"]
        t_loss = replay(loss, patience=10, rel=1e-5)["first_trigger"]
        l2 = obj - loss
        lo = max(0, t - 50)
        ep = np.arange(lo + 1, t + 1)
        slope = np.polyfit(ep, auc[lo:t], 1)[0] * 10
        print(f"s{seed}: first trigger on the val objective at epoch {t}, on the val loss alone at {t_loss}; "
              f"L2 term {l2[t - 11]:.5f} (epoch {t - 10}) -> {l2[t - 1]:.5f} (epoch {t}); val AUC slope over epochs "
              f"{lo + 1}-{t}: {slope:+.5f} per 10 epochs; val AUC {auc[t - 1]:.5f} at the trigger, "
              f"{auc[t + 49]:.5f} at epoch {t + 50} ({auc[t + 49] - auc[t - 1]:+.5f})")


def section6() -> None:
    print("\n== 6. Throughput of the runs that trained alone (samples / active_seconds, validation included)")
    recs = [json.loads(line) for line in (ROOT / "memory/experiments/runs.jsonl").read_text().splitlines() if line]
    span = {r["run_id"]: (datetime.fromisoformat(r["created_at"].replace("Z", "+00:00")),
                          datetime.fromisoformat(r["finished_at"].replace("Z", "+00:00"))) for r in recs}
    for r in recs:
        a, b = span[r["run_id"]]
        alone = not any(o != r["run_id"] and s < b and a < f for o, (s, f) in span.items())
        if not r["run_id"].startswith(("baldi2014", "calibrate")):
            continue
        cfg = (RUNS / r["run_id"] / "config.yaml").read_text()
        bs = int(next(line.split(":")[1] for line in cfg.splitlines() if line.strip().startswith("batch_size:")))
        # A continuation (train.init_from) counts steps from epoch 1 but its active_seconds from its own start.
        init = [e for e in records(RUNS / r["run_id"]) if e.get("event") == "init_from"]
        step0, epoch0 = (init[0]["step"], init[0]["epoch"]) if init else (0, 0)
        sps = (r["steps"] - step0) * bs / r["active_seconds"]
        print(f"  {r['run_id']:<42} {'alone' if alone else 'overlapping':<11} epochs {epoch0 + 1:>3}-{r['epochs']:<3} "
              f"{r['active_seconds'] / 3600:5.2f} h  {sps / 1e3:6.1f}k samples/s  "
              f"(summary samples_per_second {r['samples_per_second'] / 1e3:.1f}k)")


def _tensors(obj) -> list[torch.Tensor]:
    if isinstance(obj, torch.Tensor):
        return [obj]
    if isinstance(obj, dict):
        return [t for k in sorted(obj, key=str) for t in _tensors(obj[k])]
    if isinstance(obj, (list, tuple)):
        return [t for x in obj for t in _tensors(x)]
    return []


if __name__ == "__main__":
    section1_2()
    section3()
    section4()
    section5()
    section6()

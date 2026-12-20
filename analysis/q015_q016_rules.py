"""q015 and q016: the registered rules of E032, E040 (sequential design) and E034's learning-rate check, from the files.

    python analysis/q015_q016_rules.py [--json OUT]

Reads only files already in the run directories (nothing is written there, no network is run, the test split is never
read):
  - each run's summary.json (ema.best.ema1, the kept 1-epoch EMA as the run read it on MPS; timings; TabM's members);
  - each run's eval/val@ema1_best.json, the CPU readout of the same checkpoint
    (python -m higgs.evaluate <runs> --split val --checkpoint ema1_best --device cpu, 2026-12-19), the designed readout;
  - E028 (runs/i003-final/1732524321-s4..s8, eval/val@ema1_best.json) and E035 (runs/i006-control/92e932d6a4-s1..s3,
    summary.json ema.best.ema1) as the baselines the records name.
Rules, as written in the records:
  E032 (memory/experiments/E032-*.md): gain = mean student val AUC at ema1_best minus E028's 0.89878. 1: gain >= 0.0005
    and > 2 x the pooled seed SD of the students and E028's seeds: supported; 2: gain < 0.0002: refuted; 3: otherwise
    inconclusive. Recorded as well: the students against E031's 0.90116 and the share of E031's gain they keep.
  E040 (memory/experiments/E040-*.md, sequential design): seed 1's kept EMA-1 val AUC below Ens2 - 0.0003 = 0.89808:
    refuted under rule 2, seeds 2-3 not run.
  E034's check (memory/experiments/E034-*.md, Setup): the highest kept EMA-1 val AUC selects the rate, a difference
    below 0.0003 going to the lower rate; the 40-epoch screens only if the checks' time per epoch is under 270 s.
"""
from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STUDENTS = [f"e032-distill/00eeef66c9-s{s}" for s in (1, 2, 3)]
TABM = "e040-tabm/f0893afa0a-s1"
CHECKS = {"1e-3": "e034-lrcheck-1e-3/2c65c63894-s1", "2e-3": "e034-lrcheck-2e-3/8e71e8f048-s1",
          "4e-3": "e034-lrcheck-4e-3/1190a6fccd-s1"}
E028 = [f"i003-final/1732524321-s{s}" for s in (4, 5, 6, 7, 8)]
E035 = [f"i006-control/92e932d6a4-s{s}" for s in (1, 2, 3)]
E028_MEAN_REGISTERED = 0.89878  # E032's rule names this number (E028, Results)
E031_ENSEMBLE = 0.90116  # E031, Results: AUC of the five seeds' mean score at ema1_best
ENS2_E035 = 0.89838  # E040, Setup: mean probability of two E035 seeds, mean over the three pairs
E040_SEQUENTIAL_BAR = 0.89808  # E040, Setup: Ens2 - 0.0003
COMPUTE_BAR = {1: 0.89878, 2: 0.90026, 3: 0.90076, 4: 0.90101, 5: 0.90116}  # decision log 2026-12-17
TIE = 0.0003  # E034: a difference below it goes to the lower rate
MAX_SECONDS_PER_EPOCH = 270.0  # E034: the screens run only below it


def js(path: Path) -> dict:
    return json.loads(path.read_text())


def kept(run: str) -> dict:
    """The kept 1-epoch EMA: summary.json (MPS, at training) and eval/val@ema1_best.json (CPU readout)."""
    d = ROOT / "runs" / run
    s = js(d / "summary.json")
    out = {"run": run, "mps": s["ema"]["best"]["ema1"]["auc"], "epoch": s["ema"]["best"]["ema1"]["epoch"],
           "active_seconds": s.get("active_seconds"), "epochs": s.get("epochs_completed"),
           "samples_per_second": s.get("samples_per_second")}
    ev = d / "eval" / "val@ema1_best.json"
    if ev.is_file():
        e = js(ev)
        out.update(cpu=e["auc"], cpu_epoch=e["epoch"], auc_se=e["auc_se"], n=e["n"], pos=e["positive_fraction"])
    return out


def epoch_seconds(run: str) -> list[float]:
    """Wall time between consecutive validation records (training plus that epoch's readouts)."""
    t = [json.loads(line)["t"] for line in (ROOT / "runs" / run / "metrics.jsonl").read_text().splitlines()
         if '"kind":"eval"' in line]
    return [b - a for a, b in zip(t, t[1:])]


def pooled_sd(a: list[float], b: list[float]) -> float:
    na, nb = len(a), len(b)
    return (((na - 1) * st.variance(a) + (nb - 1) * st.variance(b)) / (na + nb - 2)) ** 0.5


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", help="write the numbers to this file")
    args = ap.parse_args()
    out: dict = {}

    print("== 0. kept 1-epoch EMA: summary.json (MPS) against the CPU readout eval/val@ema1_best.json")
    rows = {r: kept(r) for r in STUDENTS + [TABM] + list(CHECKS.values()) + E028}
    for r, k in rows.items():
        cpu = k.get("cpu")
        print(f"  {r:36s} epoch {k['epoch']:3d}  mps {k['mps']:.6f}  cpu {cpu:.6f}  cpu - mps {cpu - k['mps']:+.1e}"
              f"  n {k['n']}  positives {k['pos']:.6f}")
        assert k["cpu_epoch"] == k["epoch"], r
    out["kept"] = rows
    e035 = [kept(r) for r in E035]
    print("  E035 (summary.json only; no val@ema1_best file): "
          + ", ".join(f"{k['run'].split('-')[-1]} {k['mps']:.6f} (epoch {k['epoch']})" for k in e035))

    print("\n== 1. E032 (rules 1-3; CPU readouts, the summary.json values beside them)")
    e028 = [rows[r]["cpu"] for r in E028]
    for src in ("cpu", "mps"):
        stu = [rows[r][src] for r in STUDENTS]
        mean_s, sd_s = st.mean(stu), st.stdev(stu)
        gain = mean_s - E028_MEAN_REGISTERED
        psd = pooled_sd(stu, e028)
        rule = ("1 supported" if gain >= 0.0005 and gain > 2 * psd else "2 refuted" if gain < 0.0002
                else "3 inconclusive")
        share = (mean_s - E028_MEAN_REGISTERED) / (E031_ENSEMBLE - E028_MEAN_REGISTERED)
        print(f"  [{src}] students {', '.join(f'{v:.6f}' for v in stu)}: mean {mean_s:.6f} ± {sd_s:.6f} (SD, n 3); "
              f"E028 {st.mean(e028):.6f} ± {st.stdev(e028):.6f} (n 5)")
        print(f"  [{src}] gain over 0.89878: {gain:+.6f}; pooled seed SD {psd:.6f}, 2 x {2 * psd:.6f}; "
              f"gain >= 0.0005: {gain >= 0.0005}; gain > 2 x pooled SD: {gain > 2 * psd}  ->  rule {rule}")
        print(f"  [{src}] against E031's five-seed ensemble 0.90116: {mean_s - E031_ENSEMBLE:+.6f} "
              f"(students {', '.join(f'{v - E031_ENSEMBLE:+.6f}' for v in stu)}); share of E031's gain kept "
              f"{share:.3f} ({', '.join(f'{(v - E028_MEAN_REGISTERED) / (E031_ENSEMBLE - E028_MEAN_REGISTERED):.3f}' for v in stu)})")
        print(f"  [{src}] against the two-seed E028 ensemble 0.90026 (compute bar, c = 2): {mean_s - 0.90026:+.6f}")
        out[f"e032_{src}"] = {"students": stu, "mean": mean_s, "sd": sd_s, "gain": gain, "pooled_sd": psd,
                              "rule": rule, "vs_e031": mean_s - E031_ENSEMBLE, "share_kept": share}
    t_stu = [rows[r]["active_seconds"] for r in STUDENTS]
    t_e028 = [js(ROOT / "runs" / r / "summary.json")["session_seconds"] for r in E028]
    print(f"  training time: students {', '.join(f'{t:.0f}' for t in t_stu)} s active (seed 1 includes the 81.8 s "
          f"teacher pass); E028 {', '.join(f'{t:.0f}' for t in t_e028)} s (session; seed 7 wrote E023's diagnostics)")

    print("\n== 2. E040 (sequential rule: seed 1 against Ens2 - 0.0003 = 0.89808)")
    tb = rows[TABM]
    tabm = js(ROOT / "runs" / TABM / "summary.json")["tabm"]
    e035_mean = st.mean(k["mps"] for k in e035)
    verdict = "refuted under rule 2; seeds 2-3 not run" if tb["mps"] < E040_SEQUENTIAL_BAR else "seeds 2-3 follow"
    print(f"  seed 1 kept EMA-1 {tb['mps']:.6f} (epoch {tb['epoch']}; CPU {tb['cpu']:.6f}) against 0.89808: "
          f"{tb['mps'] - E040_SEQUENTIAL_BAR:+.6f}  ->  {verdict}")
    print(f"  against E035's mean {e035_mean:.6f}: {tb['mps'] - e035_mean:+.6f}; against Ens2 0.89838: "
          f"{tb['mps'] - ENS2_E035:+.6f}")
    for where in ("ema1_best", "ema5_best", "final"):
        m = tabm[where]
        print(f"  members at {where} (epoch {m['epoch']}): {', '.join(f'{a:.5f}' for a in m['auc'])}; mean "
              f"{m['auc_member_mean']:.5f}; their mean probability {m['auc_ensemble']:.5f} (+{m['auc_ensemble'] - m['auc_member_mean']:.5f}"
              f" over the mean member); logit spread {m['logit_spread']:.3f} against logit scale {m['logit_scale']:.3f}")
    sec_t = epoch_seconds(TABM)
    sec_c = [s for r in E035 for s in epoch_seconds(r)]
    c = tb["active_seconds"] / st.mean(k["active_seconds"] for k in e035)
    print(f"  time per epoch (between validation records): TabM median {st.median(sec_t):.1f} s, E035 median "
          f"{st.median(sec_c):.1f} s; whole run {tb['active_seconds']:.0f} s against E035's "
          f"{', '.join(f'{k['active_seconds']:.0f}' for k in e035)} s: c = {c:.2f}; samples/s "
          f"{tb['samples_per_second']:.0f} against {st.mean(k['samples_per_second'] for k in e035):.0f}")
    out["e040"] = {"seed1": tb["mps"], "bar": E040_SEQUENTIAL_BAR, "verdict": verdict, "c": c,
                   "sec_per_epoch": st.median(sec_t), "e035_sec_per_epoch": st.median(sec_c), "members": tabm}

    print("\n== 3. E034's learning-rate check (rate rule; time condition)")
    vals = {lr: rows[r]["mps"] for lr, r in CHECKS.items()}
    order = sorted(CHECKS, key=float)  # 1e-3, 2e-3, 4e-3
    best = max(order, key=lambda lr: vals[lr])
    chosen = best
    # "a difference below 0.0003 going to the lower rate": step down while the next lower rate is within 0.0003
    i = order.index(best)
    while i > 0 and vals[best] - vals[order[i - 1]] < TIE:
        i -= 1
        chosen = order[i]
    for lr in order:
        r = CHECKS[lr]
        sec = epoch_seconds(r)
        k = rows[r]
        print(f"  lr {lr}: kept EMA-1 {k['mps']:.6f} (epoch {k['epoch']}; CPU {k['cpu']:.6f}); "
              f"{k['active_seconds']:.0f} s active for {k['epochs']} epochs = {k['active_seconds'] / k['epochs']:.1f} s "
              f"per epoch (between validation records: median {st.median(sec):.1f}, max {max(sec):.1f}); "
              f"{k['samples_per_second']:.0f} samples/s")
    print(f"  highest: {best} ({vals[best]:.6f}); differences from it: "
          + ", ".join(f"{lr} {vals[lr] - vals[best]:+.6f}" for lr in order) + f"  ->  selected rate {chosen}")
    worst = max(rows[CHECKS[lr]]["active_seconds"] / rows[CHECKS[lr]]["epochs"] for lr in order)
    print(f"  time condition: slowest check {worst:.1f} s per epoch against 270 s: "
          f"{'met (screens may run)' if worst < MAX_SECONDS_PER_EPOCH else 'not met'}; a 40-epoch seed at that pace "
          f"{40 * worst / 3600:.2f} h")
    out["e034_check"] = {"kept": vals, "selected": chosen, "slowest_sec_per_epoch": worst}
    print("  for orientation only (not a rule): the checks against E035's mean "
          + ", ".join(f"{lr} {vals[lr] - e035_mean:+.5f}" for lr in order)
          + "; against the five-seed E028 ensemble 0.90116 "
          + ", ".join(f"{lr} {vals[lr] - E031_ENSEMBLE:+.5f}" for lr in order))
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

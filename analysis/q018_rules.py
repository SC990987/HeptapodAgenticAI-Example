"""q018: the registered rules of E034 and E041 (40-epoch screens at lr 2e-3), from the files. Validation only.

    OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 nice -n 10 .venv.nosync/bin/python analysis/q018_rules.py [--json OUT]

Written 2026-12-19, after q018 finished and after the CPU readouts of the kept 1-epoch EMAs; analysis/q015_q016_rules.py
is the model. Reads only files already in the run directories (nothing is written there; no network is trained; the
test split and every test@ file are never read):
  - each q018 run's summary.json: ema.best.ema1 (the kept 1-epoch EMA as the run read it on MPS during training: the
    number the rules read), session_seconds (the compute bar's c), state and stop reason;
  - each q018 run's eval/val@ema1_best.json and eval/val@ema1_best_scores.npz, the CPU readout of the same checkpoint
    (python -m higgs.evaluate <runs> --split val --checkpoint ema1_best --device cpu, 2026-12-19 22:00-22:05 CST);
  - metrics.jsonl (time per epoch between validation records);
  - E035 (runs/i006-control/92e932d6a4-s1..s3, summary.json ema.best.ema1), the control both rules name;
  - E028 (runs/i003-final/1732524321-s4..s8): summary.json session_seconds (seeds 4, 5, 6, 8: 5,421 s) and
    eval/val@ema1_best_scores.npz, whose mean probability is E031 (0.901158).
Rules, as written in memory/experiments/E034-*.md and E041-*.md ("Rule." and the amendments of 2026-12-19):
  rule (both): gain = mean kept EMA-1 val AUC of seeds 1-3 minus E035's mean (0.89668). 1: gain >= 0.0005 and more than
    twice the pooled seed SD: supported (the architecture helps; a 120-epoch run at three seeds follows, adopted only
    under the compute bar); 2: gain < 0.0002 or negative: refuted; 3: otherwise inconclusive. The pooled seed SD pools
    the two groups' sample variances, (n-1)-weighted, as analysis/q015_q016_rules.py did for E032's identical clause.
  amendment 1 (both; read only, no decision): the seeds against E031's 0.90116 by a two-sided one-sample t over seeds;
    each seed's paired DeLong difference from E031's mean probability on the 500,000 validation rows.
  amendment 2 (both): c = mean session_seconds per seed / 5,421 s; the bar is linear between the c-seed E028 ensembles
    (0.89878 at c = 1; 0.90026, 0.90076, 0.90101, 0.90116 at c = 2-5).
  amendment 3 (both): if rule 1 holds and the three-seed mean is above the bar at the measured c, the 40-epoch model may
    enter the final model as it is (E045, which also decides between E034 and E041).
  amendment 4 (E034): the mean of seeds 2-3 beside the three-seed mean (seed 1 probably shares its first epoch with the
    2e-3 check that chose the rate).
  E041, reported outside the rule: E041 minus E034 by Welch's test over seeds (and paired by seed); the training time
    per epoch against E035's; the inference cost.
No ensemble or mixture that contains a q018 run is scored here (E045 scores its candidates in its registered readout).
The inputs of E045's variant clause are printed from the single runs' numbers, as information only.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics as st
from pathlib import Path

import numpy as np
from scipy import stats as sps

from labmind.metrics import roc_auc
from labmind.stats import delong_test

from higgs.data import PAPER_RANGES

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (1, 2, 3)
ARMS = {"E034": "e034-objformer/b3446b2f12", "E041": "e041-objformer-pairs/da6f2828b5"}
E035 = [f"i006-control/92e932d6a4-s{s}" for s in SEEDS]
E028 = [f"i003-final/1732524321-s{s}" for s in (4, 5, 6, 7, 8)]
E028_TIMED = [f"i003-final/1732524321-s{s}" for s in (4, 5, 6, 8)]  # seed 7 wrote diagnostics (amendment 2)
E035_REGISTERED = 0.89668  # E041's rule: "kept EMA-1 val AUC 0.89668 ± 0.00012"
E031_REGISTERED = 0.90116  # amendment 1: the mean probability of E028's five networks at ema1_best
E028_SECONDS = 5421.0  # amendment 2: mean session_seconds of E028 seeds 4, 5, 6, 8
BAR = {1: 0.89878, 2: 0.90026, 3: 0.90076, 4: 0.90101, 5: 0.90116}  # decision log 2026-12-17
GAIN_MIN, GAIN_REFUTE = 0.0005, 0.0002
CPU_TOL = 1e-5  # the CPU readout must agree with summary.json within this


def js(p: Path) -> dict:
    return json.loads(p.read_text())


def run_dir(run: str) -> Path:
    return ROOT / "runs" / run


def pooled_sd(a: list[float], b: list[float]) -> float:
    na, nb = len(a), len(b)
    return math.sqrt(((na - 1) * st.variance(a) + (nb - 1) * st.variance(b)) / (na + nb - 2))


def rule(gain: float, psd: float) -> str:
    if gain >= GAIN_MIN and gain > 2 * psd:
        return "1 supported"
    if gain < GAIN_REFUTE:
        return "2 refuted"
    return "3 inconclusive"


def bar_at(c: float) -> float:
    """Linear interpolation of the c-seed E028 ensembles (c in [1, 5]); outside: None-like NaN."""
    if c < 1 or c > 5:
        return float("nan")
    lo = min(int(math.floor(c)), 4)
    return BAR[lo] + (c - lo) * (BAR[lo + 1] - BAR[lo])


def epoch_seconds(run: str) -> list[float]:
    """Wall time between consecutive validation records (training plus that epoch's readouts)."""
    t = [json.loads(line)["t"] for line in (run_dir(run) / "metrics.jsonl").read_text().splitlines()
         if '"kind":"eval"' in line]
    return [b - a for a, b in zip(t, t[1:])]


def events(run: str) -> list[str]:
    return [json.loads(line).get("event", "?")
            for line in (run_dir(run) / "metrics.jsonl").read_text().splitlines() if '"kind":"event"' in line]


def load_val_y() -> np.ndarray:
    a, b = PAPER_RANGES["val"]
    return np.asarray(np.load(ROOT / "data/processed/y.npy", mmap_mode="r")[a:b]).astype(np.uint8)


def scores(run: str, y: np.ndarray) -> np.ndarray:
    z = np.load(run_dir(run) / "eval" / "val@ema1_best_scores.npz")
    assert np.array_equal(z["y"].astype(np.uint8), y), run
    return z["score"].astype(np.float64)


def mac_count(run: str) -> dict:
    """Multiply-adds per event of the network as implemented (CPU, one batch of 64 validation rows): every nn.Linear
    call (rows x in x out, by forward hooks), the attention products q k^T and a v (heads x T x T x d_head each), and
    E041's placement product (heads x 15 x 64, a dense product with a 0/1 matrix that places the 15 pair biases)."""
    import torch

    from labmind.config import load_yaml

    from higgs.model import build_model

    d = run_dir(run)
    m = build_model(28, load_yaml(d / "config.yaml")["model"]).eval()
    lin = {"n": 0}

    def hook(mod, inp, out):
        x = inp[0]
        lin["n"] += x.numel() // x.shape[-1] * mod.in_features * mod.out_features

    hs = [mm.register_forward_hook(hook) for mm in m.modules() if isinstance(mm, torch.nn.Linear)]
    a, _ = PAPER_RANGES["val"]
    X = torch.from_numpy(np.array(np.load(ROOT / "data/processed/X.npy", mmap_mode="r")[a:a + 64], dtype=np.float32))
    with torch.no_grad():
        m(X)
    for h in hs:
        h.remove()
    blocks, heads, width = len(m.blocks), m.blocks[0].heads, m.blocks[0].qkv.in_features
    tokens = 8
    attn = blocks * 2 * heads * tokens * tokens * (width // heads)
    place = 0 if m.pairs is None else heads * m.pairs.placement.shape[0] * m.pairs.placement.shape[1]
    pair_linear = 0
    if m.pairs is not None:
        pair_linear = sum(mm.in_features * mm.out_features for mm in m.pairs.net if isinstance(mm, torch.nn.Linear)) \
            * m.pairs.placement.shape[0]
    return {"linear": lin["n"] / 64, "attention": attn, "placement": place, "pair_linear": pair_linear,
            "total": lin["n"] / 64 + attn + place, "params": sum(p.numel() for p in m.parameters())}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", help="write the numbers to this file")
    args = ap.parse_args()
    out: dict = {"inputs": {}, "arms": {}}
    y = load_val_y()

    # ------------------------------------------------------------------ 0. inputs
    print("== 0. inputs: run states, the kept 1-epoch EMA in summary.json (MPS, at training) against the CPU readout")
    rows: dict[str, dict] = {}
    for arm, base in ARMS.items():
        for s in SEEDS:
            r = f"{base}-s{s}"
            d = run_dir(r)
            sm, stt = js(d / "summary.json"), js(d / "status.json")
            ev = js(d / "eval" / "val@ema1_best.json")
            sc = scores(r, y)
            auc_file = roc_auc(y, sc)
            k = {"run": r, "arm": arm, "seed": s, "state": sm["state"], "stop_reason": sm["stop_reason"],
                 "status_state": stt.get("state"), "resumes": stt.get("resumes"), "epochs": sm["epochs_completed"],
                 "events": events(r),
                 "mps": sm["ema"]["best"]["ema1"]["auc"], "epoch": sm["ema"]["best"]["ema1"]["epoch"],
                 "mps_loss": sm["ema"]["best"]["ema1"]["loss"],
                 "cpu": ev["auc"], "cpu_epoch": ev["epoch"], "cpu_se": ev["auc_se"], "cpu_loss": ev["log_loss"],
                 "n": ev["n"], "pos": ev["positive_fraction"], "auc_scores_file": auc_file,
                 "session_seconds": sm["session_seconds"], "active_seconds": sm["active_seconds"],
                 "samples_per_second": sm["samples_per_second"], "peak": sm["auc_ema1_peak"],
                 "peak_epoch": sm["auc_ema1_peak_epoch"], "drop40": sm["auc_ema1_drop"]}
            assert k["cpu_epoch"] == k["epoch"], r
            assert abs(k["cpu"] - k["mps"]) < CPU_TOL, (r, k["cpu"], k["mps"])
            assert abs(auc_file - k["cpu"]) < 1e-6, (r, auc_file, k["cpu"])
            assert k["n"] == len(y) == 500_000
            rows[r] = k
            print(f"  {r:36s} {k['state']}/{k['stop_reason']} ({k['epochs']} epochs, {k['resumes']} resumes; events "
                  f"{k['events']}) | kept "
                  f"EMA-1 epoch {k['epoch']:2d}: mps {k['mps']:.6f}, cpu {k['cpu']:.6f} (cpu - mps "
                  f"{k['cpu'] - k['mps']:+.1e}; DeLong SE {k['cpu_se']:.5f}); from the score file {auc_file:.6f}; "
                  f"drop to epoch 40 {k['drop40']:.5f}")
    print(f"  every CPU readout agrees with summary.json within {CPU_TOL:g}: largest |cpu - mps| "
          f"{max(abs(k['cpu'] - k['mps']) for k in rows.values()):.1e}; every score file's labels equal y[10M:10.5M] "
          f"(n 500,000, signal share {y.mean():.6f})")
    e035 = []
    for r in E035:
        sm = js(run_dir(r) / "summary.json")
        e035.append({"run": r, "auc": sm["ema"]["best"]["ema1"]["auc"], "epoch": sm["ema"]["best"]["ema1"]["epoch"],
                     "session_seconds": sm["session_seconds"], "samples_per_second": sm["samples_per_second"]})
    e035_auc = [k["auc"] for k in e035]
    print(f"  E035 (summary.json ema.best.ema1): " + ", ".join(f"s{i + 1} {v:.6f} (epoch {k['epoch']})"
                                                             for i, (v, k) in enumerate(zip(e035_auc, e035)))
          + f"; mean {st.mean(e035_auc):.6f} ± {st.stdev(e035_auc):.6f} (SD, n 3; registered 0.89668 ± 0.00012)")
    assert abs(st.mean(e035_auc) - E035_REGISTERED) < 5e-6
    t028 = [js(run_dir(r) / "summary.json")["session_seconds"] for r in E028_TIMED]
    print(f"  E028 session_seconds, seeds 4, 5, 6, 8: {', '.join(f'{t:.1f}' for t in t028)}; mean {st.mean(t028):.1f} s "
          f"(registered 5,421 s)")
    assert abs(st.mean(t028) - E028_SECONDS) < 1.0
    e031 = np.mean([scores(r, y) for r in E028], axis=0)
    a031 = roc_auc(y, e031)
    print(f"  E031 (mean probability of E028's five ema1_best networks): val AUC {a031:.6f} (registered 0.90116)")
    assert abs(a031 - E031_REGISTERED) < 5e-6
    out["inputs"] = {"rows": rows, "e035": e035, "e028_seconds": t028, "e031_auc": a031}

    S = {r: scores(r, y) for r in rows}

    for arm, base in ARMS.items():
        runs = [f"{base}-s{s}" for s in SEEDS]
        res: dict = {}
        print(f"\n== 1. {arm}: the rule against E035 (summary.json values, as the rule reads; CPU readouts beside)")
        for src in ("mps", "cpu"):
            v = [rows[r][src] for r in runs]
            m, sd = st.mean(v), st.stdev(v)
            gain = m - st.mean(e035_auc)
            psd = pooled_sd(v, e035_auc)
            out_rule = rule(gain, psd)
            print(f"  [{src}] seeds {', '.join(f'{x:.6f}' for x in v)}: mean {m:.6f} ± {sd:.6f} (SD, n 3); "
                  f"E035 {st.mean(e035_auc):.6f} ± {st.stdev(e035_auc):.6f}")
            print(f"  [{src}] gain {gain:+.6f}; pooled seed SD {psd:.6f}, twice it {2 * psd:.6f}; gain >= 0.0005: "
                  f"{gain >= GAIN_MIN}; gain > 2 x pooled SD: {gain > 2 * psd}; gain < 0.0002: {gain < GAIN_REFUTE}"
                  f"  ->  rule {out_rule}")
            res[src] = {"seeds": v, "mean": m, "sd": sd, "gain": gain, "pooled_sd": psd, "rule": out_rule}
        v = res["mps"]["seeds"]
        se_diff = math.sqrt(st.variance(v) / 3 + st.variance(e035_auc) / 3)
        pop = math.sqrt((np.var(v) + np.var(e035_auc)) / 2)
        alt = {"pooled SD, population variances": pop, "larger of the two sample SDs": max(st.stdev(v),
                                                                                          st.stdev(e035_auc)),
               "SE of the difference of means": se_diff}
        print("  robustness of rule 1's second condition to the SD convention: " + "; ".join(
            f"{k} {x:.6f} (gain / it {res['mps']['gain'] / x:.0f})" for k, x in alt.items()))
        w = sps.ttest_ind(v, e035_auc, equal_var=False)
        print(f"  Welch over seeds (information): t {w.statistic:.1f}, p {w.pvalue:.1e}; the gain over E035 in units "
              f"of E035's own seed SD: {res['mps']['gain'] / st.stdev(e035_auc):.0f}")
        res["sd_alternatives"] = alt
        res["welch_vs_e035"] = {"t": float(w.statistic), "p": float(w.pvalue)}

        if arm == "E034":
            v23 = [rows[r]["mps"] for r in runs[1:]]
            m23 = st.mean(v23)
            psd23 = pooled_sd(v23, e035_auc)
            print(f"  amendment 4: seeds 2-3 mean {m23:.6f} (seed 1 {v[0]:.6f}) beside the three-seed mean "
                  f"{res['mps']['mean']:.6f}; seeds 2-3 gain over E035 {m23 - st.mean(e035_auc):+.6f} (pooled SD "
                  f"with two seeds {psd23:.6f}; the rule with seeds 2-3 alone: {rule(m23 - st.mean(e035_auc), psd23)}); "
                  f"against E031's 0.90116 {m23 - E031_REGISTERED:+.6f}")
            res["seeds23"] = {"mean": m23, "gain": m23 - st.mean(e035_auc), "pooled_sd": psd23,
                              "rule": rule(m23 - st.mean(e035_auc), psd23), "vs_e031": m23 - E031_REGISTERED}

        print(f"\n== 2. {arm}: against E031 (amendment 1; read only, no decision)")
        m, sd = res["mps"]["mean"], res["mps"]["sd"]
        se = sd / math.sqrt(3)
        t = (m - E031_REGISTERED) / se
        p = 2 * sps.t.sf(abs(t), df=2)
        q = sps.t.ppf(0.975, df=2)
        print(f"  one-sample t over seeds against 0.90116 (two-sided, df 2): mean - 0.90116 = {m - E031_REGISTERED:+.6f}"
              f" (SE {se:.6f}; 95% CI {m - E031_REGISTERED - q * se:+.6f} to {m - E031_REGISTERED + q * se:+.6f}); "
              f"t {t:.2f}, p {p:.2e}")
        dl = []
        for r in runs:
            d = delong_test(y, e031, S[r])
            dl.append(d)
            print(f"  {r} - E031 (paired DeLong, 500,000 validation rows): {d['diff']:+.6f} ± {d['se']:.6f} "
                  f"(z {d['z']:.1f}, p {d['p']:.1e}); AUCs {d['auc_b']:.6f} and {d['auc_a']:.6f}")
        print(f"  the paired DeLong SEs carry the validation rows' sampling only (no seed variance, no correction for "
              f"the rate and epoch chosen on these rows)")
        res["vs_e031"] = {"diff": m - E031_REGISTERED, "se": se, "t": t, "p": p,
                          "ci95": [m - E031_REGISTERED - q * se, m - E031_REGISTERED + q * se],
                          "delong": [{k: float(x) for k, x in d.items()} for d in dl]}

        print(f"\n== 3. {arm}: the compute bar (amendment 2) and adoption (amendment 3)")
        secs = [rows[r]["session_seconds"] for r in runs]
        c = st.mean(secs) / E028_SECONDS
        b = bar_at(c)
        cs = [x / E028_SECONDS for x in secs]
        above = m > b
        adopt = res["mps"]["rule"].startswith("1") and above
        print(f"  session_seconds {', '.join(f'{x:.1f}' for x in secs)} (mean {st.mean(secs):.1f} s; per seed c "
              f"{', '.join(f'{x:.3f}' for x in cs)}); c = {st.mean(secs):.1f} / 5,421 = {c:.4f}; bar at c "
              f"{b:.6f} (0.89878 + {c - 1:.4f} x 0.00148)")
        print(f"  three-seed mean {m:.6f} - bar {b:.6f} = {m - b:+.6f}: above the bar {above}; rule 1 holds "
              f"{res['mps']['rule'].startswith('1')}  ->  adoption clause: "
              + ("the 40-epoch model may enter the final model as it is (E045, which also decides between E034 and "
                 "E041); the 120-epoch run is optional" if adopt else "not met"))
        print(f"  the lowest seed {min(v):.6f} against the bar: {min(v) - b:+.6f}; at the slowest seed's c "
              f"({max(cs):.3f}) the bar is {bar_at(max(cs)):.6f}")
        res["compute"] = {"session_seconds": secs, "c": c, "c_seeds": cs, "bar": b, "above": above, "adopt": adopt}
        out["arms"][arm] = res

    # ------------------------------------------------------------------ E041 extras
    print("\n== 4. E041, reported outside the rule")
    a34 = [rows[f"{ARMS['E034']}-s{s}"]["mps"] for s in SEEDS]
    a41 = [rows[f"{ARMS['E041']}-s{s}"]["mps"] for s in SEEDS]
    w = sps.ttest_ind(a41, a34, equal_var=False)
    v1, v2 = st.variance(a41) / 3, st.variance(a34) / 3
    dfw = (v1 + v2) ** 2 / (v1 ** 2 / 2 + v2 ** 2 / 2)
    diff = st.mean(a41) - st.mean(a34)
    sew = math.sqrt(v1 + v2)
    qw = sps.t.ppf(0.975, dfw)
    print(f"  E041 - E034, Welch over seeds: {diff:+.6f} (SE {sew:.6f}, df {dfw:.2f}, 95% CI {diff - qw * sew:+.6f} to "
          f"{diff + qw * sew:+.6f}); t {w.statistic:.2f}, p {w.pvalue:.2e}")
    pd_ = [b - a for a, b in zip(a34, a41)]
    mp, sdp = st.mean(pd_), st.stdev(pd_)
    sep = sdp / math.sqrt(3)
    tp = mp / sep
    pp = 2 * sps.t.sf(abs(tp), df=2)
    q = sps.t.ppf(0.975, df=2)
    print(f"  paired by seed (s1, s2, s3): {', '.join(f'{x:+.6f}' for x in pd_)}; mean {mp:+.6f}, SD {sdp:.6f}, SE "
          f"{sep:.6f} (95% CI {mp - q * sep:+.6f} to {mp + q * sep:+.6f}); paired t {tp:.2f} (df 2), p {pp:.2e}")
    dls = []
    for s in SEEDS:
        ra, rb = f"{ARMS['E034']}-s{s}", f"{ARMS['E041']}-s{s}"
        d = delong_test(y, S[ra], S[rb])
        dls.append(d)
        print(f"  seed {s}: E041 - E034 by paired DeLong on the validation rows (CPU scores): {d['diff']:+.6f} ± "
              f"{d['se']:.6f} (z {d['z']:.1f})")
    q34 = out["arms"]["E034"]["mps"]["rule"].startswith("1") and out["arms"]["E034"]["compute"]["above"]
    q41 = out["arms"]["E041"]["mps"]["rule"].startswith("1") and out["arms"]["E041"]["compute"]["above"]
    print(f"  inputs of E045's variant clause (information only; E045's registered readout applies it): E034 qualifies "
          f"{q34}, E041 qualifies {q41}; E041's mean - E034's {diff:+.6f} (>= 0.0002: {diff >= 0.0002}); mean "
          f"seed-paired difference {mp:+.6f} against twice its SE {2 * sep:.6f} (exceeds: {mp > 2 * sep})")

    print("\n  training time per epoch (between validation records; training plus that epoch's readouts)")
    per = {}
    for name, runs in (("E034", [f"{ARMS['E034']}-s{s}" for s in SEEDS]),
                       ("E041", [f"{ARMS['E041']}-s{s}" for s in SEEDS]), ("E035", E035)):
        secs = {r: epoch_seconds(r) for r in runs}
        allv = [x for v in secs.values() for x in v]
        per[name] = {"median": st.median(allv), "mean": st.mean(allv),
                     "per_seed_median": [st.median(v) for v in secs.values()],
                     "per_seed_max": [max(v) for v in secs.values()],
                     "session_per_epoch": [js(run_dir(r) / "summary.json")["session_seconds"] / 40 for r in runs],
                     "samples_per_second": [js(run_dir(r) / "summary.json")["samples_per_second"] for r in runs]}
        print(f"  {name}: median {per[name]['median']:.1f} s (per seed {', '.join(f'{x:.1f}' for x in per[name]['per_seed_median'])}; "
              f"slowest epoch per seed {', '.join(f'{x:.1f}' for x in per[name]['per_seed_max'])}); session_seconds / 40 "
              f"{', '.join(f'{x:.1f}' for x in per[name]['session_per_epoch'])}; samples/s "
              f"{', '.join(f'{x:.0f}' for x in per[name]['samples_per_second'])}")
    print(f"  ratios of the medians: E041 / E035 {per['E041']['median'] / per['E035']['median']:.2f}, E034 / E035 "
          f"{per['E034']['median'] / per['E035']['median']:.2f}, E041 / E034 {per['E041']['median'] / per['E034']['median']:.3f}")

    print("\n  inference cost per event (as implemented; module higgs.objformer)")
    macs = {arm: mac_count(f"{base}-s1") for arm, base in ARMS.items()}
    for arm, mc in macs.items():
        print(f"  {arm}: {mc['total'] / 1e6:.4f}M multiply-adds (linear layers {mc['linear']:.0f}, of which the pair "
              f"network {mc['pair_linear']:.0f}; attention products {mc['attention']:.0f}; bias placement "
              f"{mc['placement']:.0f}); {mc['params']:,} parameters")
    print(f"  against one 5x512 MLP 1.06M (E028, E035) and E031's five 5.30M (E045, Setup); E041 / E034 "
          f"{macs['E041']['total'] / macs['E034']['total']:.3f}")
    out["e041_vs_e034"] = {"diff": diff, "welch_t": float(w.statistic), "welch_p": float(w.pvalue), "welch_df": dfw,
                           "welch_se": sew, "paired": pd_, "paired_mean": mp, "paired_sd": sdp, "paired_se": sep,
                           "paired_t": tp, "paired_p": pp, "delong": [{k: float(x) for k, x in d.items()} for d in dls],
                           "e045_inputs": {"e034_qualifies": q34, "e041_qualifies": q41}}
    out["time_per_epoch"] = per
    out["macs"] = macs
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

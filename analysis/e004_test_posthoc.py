"""E004, post hoc and descriptive (not registered): the test split beside E003, its margins and noise, and the
objective-2 context. Written on 2026-12-21 after E004's registered test look (08:10 CST); nothing here is a decision.

It reads only values already recorded: E004's registered readout (`tables/e004_test_readout.json`), the test ledger,
each run's `eval/val.json` and `summary.json`, E028's registered readout re-run after E004's evaluation
(`reports/I003-deep-modern-mlp-collapses-to-constant/tables/e028_test_readout_after_e004.json`) and E045's registered
readout (`reports/E045-final-ensemble-q018-s-transformer-seeds/data/e045_test_readout.json`). It makes no test
evaluation and adds nothing to the ledger.

1. Self-check: the ledger's E004 entries equal the readout's test AUCs; the readout's one-sample t, the record's
   validation check of the resumed seeds (seeds 2-4 against E003's five, +0.00537) and E028's registered E028 - E004
   are reproduced.
2. Depth on test. E004's registered depth rule is on validation; this Welch test on test is descriptive.
3. Validation to test, per seed for both depths, and whether the seeds keep their order.
4. Resume history (E004, Analysis, "Events and resumes" and Anomaly 1): seeds 1 and 5 ran in one launch each, seeds
   2-4 were stopped and resumed on MPS. Group means, descriptive: the registered interval applies to the five-seed
   mean only, and the test order repeats the validation order, so these means are not new evidence on the resumes.
5. Margins and evaluation noise: the five-seed mean's distance from 0.889 and 0.893 in seed SEs and in seed plus
   evaluation SEs (the evaluation SE of the mean bounded by the mean of the five DeLong SEs, since the five runs are
   scored on the same rows), and a Welch test with Table 1's DN spread given to 0.893.
6. Objective 2 context: E028 - E004 (registered in E028) with evaluation noise added; E045 - E004 (not registered
   for E045) with E045's seed jackknife SE; parameters, multiply-adds, training arithmetic and training time.

Usage: .venv.nosync/bin/python analysis/e004_test_posthoc.py [--json OUT]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e004_test_readout as R  # noqa: E402  (the registered readout: runs, reasons, interval, Welch)

ROOT = R.ROOT
REPORT = ROOT / "reports/E004-6-layer-dn-5-hidden-layers-of-300-under/tables"
READOUT = REPORT / "e004_test_readout.json"
E028_READOUT = ROOT / "reports/I003-deep-modern-mlp-collapses-to-constant/tables/e028_test_readout_after_e004.json"
E045_READOUT = ROOT / "reports/E045-final-ensemble-q018-s-transformer-seeds/data/e045_test_readout.json"
NO_RESUME = ("s1", "s5")  # one launch each (E004, Analysis, Events and resumes)
RESUMED = ("s2", "s3", "s4")  # stopped with SIGINT and resumed 4, 2 and 3 times
VAL_CHECK = 0.00537  # E004, Analysis, Anomaly 1: seeds 2-4 alone stand +0.00537 above E003's five (Welch p 0.0016)
TABLE1_SD = 0.002  # Table 1, DN/complete, 0.885 +- 0.002 over five initializations (card arxiv:1402.4735)
E028_RUNS = {s: f"i003-final/1732524321-s{s}" for s in range(4, 9)}
E028_EVAL_SE = 0.000417  # E028, Results (Test part): evaluation SE of its five-seed mean (i003_final_test_noise.py)
E041_RUNS = [f"e041-objformer-pairs/da6f2828b5-s{s}" for s in (1, 2, 3)]  # E045's three networks
ROWS = 10_000_000  # training rows per epoch (data.protocol: paper) for E004 and E028
PARAMS = {"E004": 370_201, "E028": 1_071_105, "E045": 619_791}  # E004 record; E028 disclosures; E045, Results


def ledger_rows() -> list[dict]:
    return [json.loads(line) for line in (ROOT / "memory/experiments/test_ledger.jsonl").open() if line.strip()]


def ledger_test(runs: dict, reason: str | None, checkpoint: str) -> dict:
    rows = ledger_rows()
    out = {}
    for s, run in runs.items():
        hits = [r for r in rows if r["run_id"] == run and r["split"] == "test" and r["checkpoint"] == checkpoint
                and (reason is None or r["reason"] == reason)]
        if len(hits) != 1:
            raise SystemExit(f"{run}: {len(hits)} ledger entries at checkpoint {checkpoint}, expected 1")
        out[s] = float(hits[0]["metrics"]["auc"])
    return out


def run_json(run: str, name: str) -> dict:
    return json.loads((ROOT / "runs" / run / name).read_text())


def find(o, key):
    """The first value stored under `key` anywhere in a nested JSON object."""
    if isinstance(o, dict):
        if key in o:
            return o[key]
        o = list(o.values())
    if isinstance(o, list):
        for v in o:
            hit = find(v, key)
            if hit is not None:
                return hit
    return None


def t_from_se(diff: float, parts: list[tuple[float, int]]) -> dict:
    """t of a difference whose SE has independent parts (se, df): Welch-Satterthwaite df, two-sided p."""
    var = sum(se * se for se, _ in parts)
    df = var * var / sum((se * se) ** 2 / d for se, d in parts)
    t = diff / math.sqrt(var)
    return {"diff": diff, "se": math.sqrt(var), "t": t, "df": df, "p": float(2 * stats.t.sf(abs(t), df))}


def mlp_macs(widths: list[int], n_in: int = 28) -> int:
    dims = [n_in, *widths, 1]
    return sum(a * b for a, b in zip(dims[:-1], dims[1:]))


def fmt_w(w: dict) -> str:
    return (f"{w['diff']:+.5f}, 95% CI [{w['ci95'][0]:+.5f}, {w['ci95'][1]:+.5f}]; Welch t = {w['t']:.2f}, "
            f"df = {w['df']:.2f}, two-sided p = {w['p']:.2g}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()

    ro = json.loads(READOUT.read_text())["readout"]
    per = {r["seed"]: r for r in ro["per_seed"]}
    e4_test = {s: per[s]["test_auc"] for s in R.SEEDS}
    e4_val = {s: per[s]["val_auc"] for s in R.SEEDS}
    e4_se = {s: per[s]["test_se"] for s in R.SEEDS}
    e3_test = ledger_test(R.E003_RUNS, R.E003_REASON, "final")
    e3_val = {s: float(run_json(R.E003_RUNS[s], "eval/val.json")["auc"]) for s in R.SEEDS}
    e28 = ledger_test(E028_RUNS, None, "ema1_best")
    e45 = json.loads(E045_READOUT.read_text())["result"]
    e28_reg = find(json.loads(E028_READOUT.read_text()), "vs_e004")

    # 1. self-check against the registered readouts and the record
    led = ledger_test(R.RUNS, R.REASON, "final")
    assert all(abs(led[s] - e4_test[s]) < 1e-12 for s in R.SEEDS), "ledger and readout differ"
    assert all(abs(float(run_json(R.RUNS[s], "eval/val.json")["auc"]) - e4_val[s]) < 1e-12 for s in R.SEEDS)
    one = R.one_sample_vs_published([e4_test[s] for s in R.SEEDS])
    assert abs(one["t"] - ro["five_seed"]["t"]) < 1e-9 and abs(one["p"] - ro["five_seed"]["p"]) < 1e-12
    vcheck = R.welch([e4_val[s] for s in RESUMED], [e3_val[s] for s in R.SEEDS])
    assert round(vcheck["diff"], 5) == VAL_CHECK, vcheck["diff"]
    w28 = R.welch(list(e28.values()), [e4_test[s] for s in R.SEEDS])
    assert e28_reg is not None and abs(w28["diff"] - e28_reg["diff"]) < 1e-12 and abs(w28["p"] - e28_reg["p"]) < 1e-12

    # 2. depth on test (descriptive) beside the registered validation difference
    t_all = R.welch([e4_test[s] for s in R.SEEDS], [e3_test[s] for s in R.SEEDS])
    v_all = R.welch([e4_val[s] for s in R.SEEDS], [e3_val[s] for s in R.SEEDS])
    # 3. validation to test
    shift = {g: np.array([t[s] - v[s] for s in R.SEEDS]) for g, (t, v) in
             {"E004": (e4_test, e4_val), "E003": (e3_test, e3_val)}.items()}
    same_order = sorted(R.SEEDS, key=e4_val.get) == sorted(R.SEEDS, key=e4_test.get)
    # 4. resume history (group means only)
    groups = {name: {"seeds": list(seeds), "test": [e4_test[s] for s in seeds],
                     "test_mean": float(np.mean([e4_test[s] for s in seeds]))}
              for name, seeds in (("no_resume", NO_RESUME), ("resumed", RESUMED))}
    t_resumed = R.welch([e4_test[s] for s in RESUMED], [e3_test[s] for s in R.SEEDS])
    # 5. margins and evaluation noise
    n, mean, sd = 5, ro["five_seed"]["mean"], ro["five_seed"]["sd"]
    se_seed = sd / math.sqrt(n)
    q = float(stats.t.ppf(0.975, n - 1))
    se_eval = float(np.mean(list(e4_se.values())))  # bound: the runs share the test rows
    se_tot = math.sqrt(se_seed ** 2 + se_eval ** 2)
    margin = {"above_0.889": mean - R.LO, "below_0.893": mean - R.PUBLISHED,
              "above_0.889_seed_se": (mean - R.LO) / se_seed, "ci95_mean": [mean - q * se_seed, mean + q * se_seed],
              "eval_se_bound": se_eval, "total_se_bound": se_tot,
              "above_0.889_total_se": (mean - R.LO) / se_tot, "vs_0.893_total_se": (mean - R.PUBLISHED) / se_tot}
    t1 = t_from_se(mean - R.PUBLISHED, [(se_seed, n - 1), (TABLE1_SD / math.sqrt(5), 4)])
    # 6. objective-2 context
    e28_sd = float(np.std(list(e28.values()), ddof=1))
    o28_noise = t_from_se(w28["diff"], [(e28_sd / math.sqrt(5), 4), (se_seed, 4), (E028_EVAL_SE, 10**6),
                                        (se_eval, 10**6)])
    e45_auc, e45_jk, e45_delong = e45["auc"], e45["jackknife"]["se"], e45["delong_se"]
    o45 = t_from_se(e45_auc - mean, [(e45_jk, 2), (se_seed, 4)])
    o45_noise = t_from_se(e45_auc - mean, [(e45_jk, 2), (se_seed, 4), (e45_delong, 10**6), (se_eval, 10**6)])
    macs = {"E004": mlp_macs([300] * 5), "E028": mlp_macs([512] * 5), "E045": int(e45["cost"]["inference_macs"])}
    epochs = [per[s]["epoch"] for s in R.SEEDS]
    arith = {"E028_over_E004_seed": [PARAMS["E028"] * 120 / (PARAMS["E004"] * max(epochs)),
                                     PARAMS["E028"] * 120 / (PARAMS["E004"] * min(epochs))]}
    e4_active = sorted(float(run_json(R.RUNS[s], "summary.json")["active_seconds"]) for s in R.SEEDS)
    e45_train = sum(float(run_json(r, "summary.json")["active_seconds"]) for r in E041_RUNS)
    cost = {"params": PARAMS, "macs": macs,
            "params_ratio": {k: PARAMS[k] / PARAMS["E004"] for k in ("E028", "E045")},
            "macs_ratio": {k: macs[k] / macs["E004"] for k in ("E028", "E045")}, "training_arithmetic": arith,
            "e004_active_seconds": e4_active, "e045_training_seconds": e45_train,
            "e045_over_e004_median_seed": e45_train / e4_active[2]}

    lines = ["E004 post hoc, descriptive (not registered; E004's registered rules are in its record). Reads the "
             "registered readouts, the test ledger and the run records; no test evaluation.", "",
             "1. Self-check: ledger = readout for E004's five test AUCs; one-sample t reproduced "
             f"(t = {one['t']:.2f}, p = {one['p']:.4f}); seeds 2-4 against E003's five on validation "
             f"{vcheck['diff']:+.5f} (Welch p = {vcheck['p']:.2g}), as in the record; E028 - E004 from the ledger "
             f"{w28['diff']:+.5f} (p = {w28['p']:.3g}), as E028's registered readout prints it.", "",
             "| seed | E004 val | E004 test | test - val | E003 val | E003 test | test - val |", "|---|---|---|---|---|---|---|"]
    for s in R.SEEDS:
        lines.append(f"| {s} | {e4_val[s]:.5f} | {e4_test[s]:.5f} | {e4_test[s] - e4_val[s]:+.5f} | {e3_val[s]:.5f} | "
                     f"{e3_test[s]:.5f} | {e3_test[s] - e3_val[s]:+.5f} |")
    ms = lambda d: (float(np.mean(list(d.values()))), float(np.std(list(d.values()), ddof=1)))  # noqa: E731
    lines += [f"| mean ± SD | {ms(e4_val)[0]:.5f} ± {ms(e4_val)[1]:.5f} | {ms(e4_test)[0]:.5f} ± {ms(e4_test)[1]:.5f} | "
              f"{shift['E004'].mean():+.5f} ± {shift['E004'].std(ddof=1):.5f} | {ms(e3_val)[0]:.5f} ± {ms(e3_val)[1]:.5f} | "
              f"{ms(e3_test)[0]:.5f} ± {ms(e3_test)[1]:.5f} | {shift['E003'].mean():+.5f} ± {shift['E003'].std(ddof=1):.5f} |",
              "",
              f"2. Depth, 6-layer - 4-layer. Validation (registered rule): {fmt_w(v_all)}.",
              f"   Test (descriptive, not registered): {fmt_w(t_all)}.", "",
              f"3. Validation to test: see the table. E004's seeds keep their validation order on test: {same_order}.", "",
              "4. Resume history (group means, descriptive; the registered interval applies to the five-seed mean only).",
              f"   Seeds without a resume ({', '.join(NO_RESUME)}): test "
              f"{', '.join(f'{x:.5f}' for x in groups['no_resume']['test'])}, mean {groups['no_resume']['test_mean']:.5f}.",
              f"   Resumed seeds ({', '.join(RESUMED)}): test {', '.join(f'{x:.5f}' for x in groups['resumed']['test'])}, "
              f"mean {groups['resumed']['test_mean']:.5f}.",
              f"   Resumed seeds against E003's five on test: {fmt_w(t_resumed)}.", "",
              f"5. Margins and noise. Five-seed mean {mean:.6f}, seed SE {se_seed:.6f}, 95% CI of the mean "
              f"[{margin['ci95_mean'][0]:.5f}, {margin['ci95_mean'][1]:.5f}].",
              f"   Above 0.889 by {margin['above_0.889']:+.5f} = {margin['above_0.889_seed_se']:.2f} seed SEs.",
              f"   Evaluation SE of the mean at most {se_eval:.6f} (mean of the five DeLong SEs); seed and evaluation "
              f"together at most {se_tot:.6f}: above 0.889 by {margin['above_0.889_total_se']:.2f} and from 0.893 by "
              f"{margin['vs_0.893_total_se']:.2f} of these SEs.",
              f"   If 0.893 were a mean over five runs with the SD of Table 1's DN with all 28 features (0.002): Welch t = {t1['t']:.2f}, df = {t1['df']:.2f}, "
              f"two-sided p = {t1['p']:.2g}.", "",
              "6. Objective 2 context (E028's comparison is registered in E028; the rest is post hoc).",
              f"   E028 - E004 {w28['diff']:+.5f}; with both evaluation SEs added as independent (conservative: the "
              f"runs share the test rows) SE {o28_noise['se']:.6f}, {o28_noise['t']:.1f} SEs.",
              f"   E045 - E004 {o45['diff']:+.6f}; with E045's seed jackknife SE ({e45_jk:.6f}, 2 df) and E004's seed SE: "
              f"t = {o45['t']:.1f}, df = {o45['df']:.2f}, two-sided p = {o45['p']:.1g}; with both evaluation SEs added "
              f"too: {o45_noise['t']:.1f} SEs.",
              f"   Parameters: E004 {PARAMS['E004']:,}, E028 {PARAMS['E028']:,} ({cost['params_ratio']['E028']:.2f}x), "
              f"E045 {PARAMS['E045']:,} ({cost['params_ratio']['E045']:.2f}x).",
              f"   Multiply-adds per event: E004 {macs['E004']:,}, E028 {macs['E028']:,} "
              f"({cost['macs_ratio']['E028']:.2f}x; weight matrices), E045 {macs['E045']:,} ({cost['macs_ratio']['E045']:.2f}x).",
              f"   Training arithmetic (parameters x rows seen), E028 over one E004 seed: "
              f"{arith['E028_over_E004_seed'][0]:.3f}-{arith['E028_over_E004_seed'][1]:.3f}.",
              f"   Training time: E045's three networks {e45_train:,.0f} s; E004's seeds "
              f"{', '.join(f'{x:,.0f}' for x in e4_active)} s (median {e4_active[2]:,.0f}); ratio "
              f"{cost['e045_over_e004_median_seed']:.3f}."]
    text = "\n".join(lines)
    print(text)
    out = {"e004": {"test": e4_test, "val": e4_val}, "e003": {"test": e3_test, "val": e3_val}, "e028_test": e28,
           "depth_val": v_all, "depth_test": t_all, "same_order": same_order,
           "test_minus_val": {g: {"mean": float(a.mean()), "sd": float(a.std(ddof=1))} for g, a in shift.items()},
           "resume_groups": groups, "resumed_vs_e003_test": t_resumed, "resumed_vs_e003_val": vcheck,
           "margins": margin, "vs_0.893_with_table1_sd": t1, "e028_minus_e004": w28, "e028_minus_e004_with_noise": o28_noise,
           "e045_minus_e004": o45, "e045_minus_e004_with_noise": o45_noise, "cost": cost}
    if args.json:
        args.json.write_text(json.dumps(out, indent=2) + "\n")
        args.json.with_suffix(".txt").write_text(text + "\n")
        print(f"\nwrote {args.json} and its .txt")
    return 0


if __name__ == "__main__":
    sys.exit(main())

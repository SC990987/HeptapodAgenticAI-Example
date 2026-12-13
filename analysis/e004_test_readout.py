"""E004 (6-layer DN under the authors' 2014 rule): the registered validation rule and test readout, written as code
before any run of the configuration exists.

    python analysis/e004_test_readout.py --validation   # the validation rule: after the five runs, before any test look
    python analysis/e004_test_readout.py [--json OUT]   # the test readout: only after the registered test evaluation
    python analysis/e004_test_readout.py --selftest     # synthetic numbers in a temporary directory; reads no run

Specified on 2026-12-13, before any run of configs/baldi2014/dn6_all_published.yaml existed. It computes exactly what
E004 registers (memory/experiments/E004-6-layer-dn-5-hidden-layers-of-300-under.md: "Validation rule", "Primary
rule" and its reporting rules). Protocol checkpoint: the final weights at the 200th MonitorBased stop signal on
valid_objective, or at epoch 1000 if the cap comes first (eval/val.json, and the test evaluation of --checkpoint
final; never a "best" column).
  --validation: Welch's t of E004's five val AUCs against E003's five (baldi2014-dn-all-published/21642f2c1e-s1..s5;
     0.8831 +- 0.0018 in E003, Results), the difference 6-layer minus 4-layer with its 95% CI; "Depth helps on
     validation" if the difference is positive with two-sided p < 0.05, "Depth hurts on validation" if it is negative
     with two-sided p < 0.05, otherwise "no depth effect detectable with 5 seeds" (the negative branch was added to the
     record on 2026-12-13, before any run). Reads summary.json and eval/val.json only, never a test file.
  default (test): per seed the test AUC with its DeLong 95% CI, the val AUC and test - val (descriptive); the
     one-sample t of the five test AUCs against 0.893 (df 4), its two-sided p and the 95% CI of the difference; the
     90% CI of the difference; the branch Reproduced (mean within 0.004 of 0.893: 0.889 to 0.897, bounds included),
     Below (< 0.889) or Above (> 0.897), and the wording the reporting rules allow ("consistent with Suppl. Table 3"
     only if within 0.004 and p >= 0.05; "within the pre-registered tolerance but significantly below/above the
     published single value (...)" if within 0.004 and p < 0.05; "equivalent within ±0.004" only if the 90% CI lies
     inside ±0.004); the seed spread, descriptive: the five-seed test SD with its 95% CI (chi-square, df 4); the
     registered disclosures, verbatim (--selftest compares them with the record). Suppl. Table 3 gives one value with
     no spread or run count, so there is no Welch test against it, no F test of the spread and no sensitivity readout.
Hygiene checks, which flag but do not change the readout: each run has exactly one test access in the ledger, with
checkpoint final and the registered reason, whose AUC equals eval/test.json; no run holds a non-final test
evaluation (eval/test@*.json); all five test files report the same rows (n, positive fraction); the ledger holds 14
test accesses (the 9 before this experiment, E001's 4 and E003's 5, and these 5) and none outside them; no other run
in the experiment's folder holds a test file; each run stopped by the 2014 rule or at the 1000-epoch cap.

It exits with an error, before computing anything, if any of the five eval/test.json files is missing, is not the
final checkpoint, or does not belong to the run's stop epoch; --validation exits with an error if any of the ten runs
(E004's and E003's) has not completed or its eval/val.json is not the final weights at its stop epoch. It never
evaluates anything: it reads JSON files only and imports neither torch nor higgs.evaluate. The registered
evaluation itself (E004, Primary rule: one call, after the validation part is analyzed, whatever its outcome):
  python -m higgs.evaluate baldi2014-dn6-all-published/0e71ceec0f-s1 baldi2014-dn6-all-published/0e71ceec0f-s2
      baldi2014-dn6-all-published/0e71ceec0f-s3 baldi2014-dn6-all-published/0e71ceec0f-s4
      baldi2014-dn6-all-published/0e71ceec0f-s5 --split test --checkpoint final --reason "<REASON below>"
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
SEEDS = ("s1", "s2", "s3", "s4", "s5")
EXPERIMENT = "baldi2014-dn6-all-published"
CONFIG = "configs/baldi2014/dn6_all_published.yaml"
HASH = "0e71ceec0f"  # labmind.config.config_hash of CONFIG, i.e. the run ids of queue q007 (--selftest recomputes it)
RUNS = {s: f"{EXPERIMENT}/{HASH}-{s}" for s in SEEDS}
E003_RUNS = {s: f"baldi2014-dn-all-published/21642f2c1e-{s}" for s in SEEDS}  # the 4-layer DN under the same rule
E003_VAL = (0.8831, 0.0018)  # E003, Results: five-seed val AUC mean, SD at the protocol checkpoint (as registered)
PUBLISHED = 0.893  # Suppl. Table 3, DN 6 layers, complete (benchmark higgs_baldi2014:dn6_all): one value, no spread
TOL = 0.004
LO, HI = PUBLISHED - TOL, PUBLISHED + TOL  # 0.889, 0.897
EPS = 1e-12  # float tolerance at the bounds (bounds are included)
ALPHA = 0.05
CAP = 1000  # train.max_epochs: the protocol checkpoint is the final weights at epoch 1000 if the cap comes first
REASON = ("E004: pre-registered 5-seed test evaluation of the 6-layer DN under the authors' 2014 stopping rule "
          "against Suppl. Table 3 DN 6 layers/complete (0.893)")
RECORD = "memory/experiments/E004-6-layer-dn-5-hidden-layers-of-300-under.md"
# "Disclosed with the result", verbatim from the record; --selftest compares them with that file.
DISCLOSE = [
    "Test history: 9 test accesses before this experiment (E001 4, E003 5); this evaluation adds 5. Every selection "
    "used validation only.",
    "Suppl. Table 3 gives no spread or run count; whether 0.893 is one run, a mean or a best of several is unknown "
    "(agenda, Open questions 3).",
    "370,201 parameters, computed for 28-300x5-1 (the table gives no counts); MPS float32, while the paper does not "
    "state its precision; the protocol differences that remain from E003 (precision, the unknown data file of the "
    "published runs, the published runs not being the released scripts unchanged; card Ambiguities 8-10).",
    "The weight EMAs and the snapshots every 10 epochs are diagnostics that do not change training (E005 uses the "
    "snapshots).",
]
# Phrases of the record that the wording below implements; --selftest checks that the record still says them.
REGISTERED_PHRASES = [
    '"Depth helps on validation" if the difference is positive with two-sided p < 0.05; "Depth hurts on validation" '
    'if it is negative with two-sided p < 0.05; otherwise "no depth effect detectable with 5 seeds". Report the '
    'difference with its 95% CI either way.',
    "**Reproduced** if the five-seed mean test AUC lies within 0.004 of 0.893 (0.889 to 0.897, bounds included).",
    "**Below 0.889:** not reproduced; the target for objective 2 stays the published 0.893, and our measured value "
    "is reported beside it in every comparison.",
    "**Above 0.897:** check the split and the protocol before believing it (E001's rule); no claim until checked.",
    "Always report the one-sample t of the five test AUCs against 0.893 (df 4), its two-sided p and the 95% CI of "
    "the difference.",
    'Say "consistent with Suppl. Table 3" only if the difference is within 0.004 and p >= 0.05. Within 0.004 but '
    'p < 0.05: "within the pre-registered tolerance but significantly below (or above) the published single value '
    '(p = ..., n = 5; the published value has no stated spread)".',
    'Say "equivalent within ±0.004" only if the 90% CI of the difference lies inside ±0.004.',
    "Seed spread, descriptive: the five-seed test SD with its 95% CI (chi-square, df 4).",
]
TESTS_BEFORE = 9
EXPECTED_TEST_ACCESSES = TESTS_BEFORE + len(SEEDS)  # 14
E001_REASON = "E001: reproduction of Table 1 DN/complete"
E003_REASON = ("E003 (I001 final model): pre-registered 5-seed test evaluation of the paper-protocol DN trained to the "
               "published length against Table 1 DN/complete (0.885 +- 0.002)")
# The test accesses made before E004, run -> registered reason: E001's 4 (final and es_trigger of seeds 1-2) and E003's 5.
PRIOR = {"baldi2014-dn-all-200/e5ba492053-s1": E001_REASON, "baldi2014-dn-all-200/e5ba492053-s2": E001_REASON,
         **{E003_RUNS[s]: E003_REASON for s in SEEDS}}


class ReadoutError(RuntimeError):
    pass


# ---------------------------------------------------------------- statistics (pure functions)
def one_sample_vs_published(values: list[float]) -> dict:
    """One-sample t of mean(values) - 0.893 (df n - 1): two-sided p, 95% and 90% CIs of the difference."""
    v = np.asarray(values, dtype=np.float64)
    n = len(v)
    mean, sd = float(v.mean()), float(v.std(ddof=1))
    se = sd / math.sqrt(n)
    diff = mean - PUBLISHED
    df = n - 1
    if se > 0:
        t = diff / se
        p = float(min(1.0, 2 * stats.t.sf(abs(t), df)))
    else:  # identical values: no spread, so no t statistic
        t, p = (math.copysign(math.inf, diff), 0.0) if diff else (0.0, 1.0)
    q95, q90 = float(stats.t.ppf(0.975, df)), float(stats.t.ppf(0.95, df))
    return {"n": n, "mean": mean, "sd": sd, "diff": diff, "se": se, "t": t, "df": df, "p": p,
            "ci95": [diff - q95 * se, diff + q95 * se], "ci90": [diff - q90 * se, diff + q90 * se]}


def welch(a: list[float], b: list[float]) -> dict:
    """Welch's t of mean(a) - mean(b): Welch-Satterthwaite df, two-sided p, 95% CI of the difference."""
    x, y = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    na, nb = len(x), len(y)
    ma, mb, sa, sb = float(x.mean()), float(y.mean()), float(x.std(ddof=1)), float(y.std(ddof=1))
    va, vb = sa * sa / na, sb * sb / nb
    se = math.sqrt(va + vb)
    diff = ma - mb
    df = (va + vb) ** 2 / (va * va / (na - 1) + vb * vb / (nb - 1))
    t = diff / se
    q = float(stats.t.ppf(0.975, df))
    return {"n": [na, nb], "mean": [ma, mb], "sd": [sa, sb], "diff": diff, "se": se, "t": t, "df": df,
            "p": float(min(1.0, 2 * stats.t.sf(abs(t), df))), "ci95": [diff - q * se, diff + q * se]}


def validation_rule(dn6: list[float], dn4: list[float]) -> dict:
    """E004's validation rule: Welch of the 6-layer val AUCs against the 4-layer ones (E003)."""
    w = welch(dn6, dn4)
    helps = w["diff"] > 0 and w["p"] < ALPHA
    hurts = w["diff"] < 0 and w["p"] < ALPHA
    text = ("Depth helps on validation" if helps else "Depth hurts on validation" if hurts
            else "no depth effect detectable with 5 seeds")
    return {**w, "helps": helps, "hurts": hurts, "text": text, "note": None}


def within_tolerance(mean: float) -> bool:
    return LO - EPS <= mean <= HI + EPS


def branch(mean: float) -> str:
    if mean < LO - EPS:
        return "below"
    if mean > HI + EPS:
        return "above"
    return "reproduced"


def wording(o: dict) -> dict:
    """The claims E004's reporting rules allow for one one-sample t against the published 0.893."""
    b = branch(o["mean"])
    direction = "below" if o["diff"] < 0 else "above"
    equivalent = o["ci90"][0] >= -TOL and o["ci90"][1] <= TOL
    if b == "reproduced":
        decision = ("Reproduced: the five-seed mean test AUC lies within 0.004 of 0.893 (0.889 to 0.897, bounds "
                    "included)")
        if o["p"] >= ALPHA:
            claim = "consistent with Suppl. Table 3"
        else:
            claim = (f"within the pre-registered tolerance but significantly {direction} the published single value "
                     f"(p = {o['p']:.3g}, n = 5; the published value has no stated spread)")
    elif b == "below":
        decision = ("Below 0.889: not reproduced; the target for objective 2 stays the published 0.893, and our "
                    "measured value is reported beside it in every comparison")
        claim = "not reproduced (below the pre-registered tolerance)"
    else:
        decision = ("Above 0.897: check the split and the protocol before believing it (E001's rule); no claim until "
                    "checked")
        claim = "no claim until the split and the protocol are checked"
    t_line = (f"one-sample t = {o['t']:.2f}, df = {o['df']}, two-sided p = {o['p']:.3g}; difference {o['diff']:+.4f}, "
              f"95% CI [{o['ci95'][0]:+.4f}, {o['ci95'][1]:+.4f}] against 0.893 (Suppl. Table 3: one value, no "
              f"stated spread or run count)")
    eq_line = (f"90% CI of the difference [{o['ci90'][0]:+.5f}, {o['ci90'][1]:+.5f}] (unrounded bounds; 0.893 is "
               f"published to three decimals) "
               + ("lies inside ±0.004: 'equivalent within ±0.004' may be said" if equivalent
                  else "does not lie inside ±0.004: do not say 'equivalent within ±0.004'"))
    return {"branch": b, "decision": decision, "claim": claim, "equivalent": equivalent, "t_line": t_line,
            "equivalence_line": eq_line}


def spread(values: list[float]) -> dict:
    """Descriptive: the SD over seeds with its 95% CI (chi-square, df n - 1)."""
    v = np.asarray(values, dtype=np.float64)
    n = len(v)
    sd = float(v.std(ddof=1))
    lo = sd * math.sqrt((n - 1) / stats.chi2.ppf(0.975, n - 1))
    hi = sd * math.sqrt((n - 1) / stats.chi2.ppf(0.025, n - 1))
    return {"sd": sd, "sd_ci95": [lo, hi], "df": n - 1}


def readout(test: dict[str, dict], val: dict[str, dict]) -> dict:
    """The registered test readout from the five eval/test.json and eval/val.json records (dicts keyed by seed)."""
    per = []
    for s in SEEDS:
        t, v = test[s], val[s]
        per.append({"seed": s, "run": RUNS[s], "epoch": t["epoch"], "test_auc": t["auc"], "test_se": t.get("auc_se"),
                    "test_ci95": [t["auc_ci_low"], t["auc_ci_high"]], "val_auc": v["auc"],
                    "test_minus_val": t["auc"] - v["auc"]})
    aucs = [p["test_auc"] for p in per]
    o = one_sample_vs_published(aucs)
    tv = np.array([p["test_minus_val"] for p in per])
    return {"per_seed": per, "five_seed": o, "wording": wording(o), "spread": spread(aucs),
            "test_minus_val": {"mean": float(tv.mean()), "sd": float(tv.std(ddof=1)), "min": float(tv.min()),
                               "max": float(tv.max())}}


def validation_readout(val: dict[str, dict], ref: dict[str, dict], stops: dict[str, dict]) -> dict:
    """The registered validation rule from E004's and E003's eval/val.json records (dicts keyed by seed)."""
    dn6, dn4 = [val[s]["auc"] for s in SEEDS], [ref[s]["auc"] for s in SEEDS]
    per = [{"seed": s, "run": RUNS[s], "epoch": stops["E004"][s], "val_auc": val[s]["auc"],
            "val_ci95": [val[s].get("auc_ci_low"), val[s].get("auc_ci_high")], "ref_run": E003_RUNS[s],
            "ref_epoch": stops["E003"][s], "ref_val_auc": ref[s]["auc"]} for s in SEEDS]
    return {"per_seed": per, "rule": validation_rule(dn6, dn4)}


# ---------------------------------------------------------------- inputs
def _read(path: Path) -> dict:
    return json.loads(path.read_text())


def _stop_flags(run: str, summ: dict) -> list[str]:
    """The 2014 rule, or the cap, must have ended the run."""
    st = summ.get("stopping") or {}
    flags = []
    if (st.get("rule"), st.get("max_stop_signals")) != ("pylearn2_2014", 200):
        flags.append(f"{run}: stopping rule {st.get('rule')!r} with max_stop_signals {st.get('max_stop_signals')!r}, "
                     f"not pylearn2_2014 with 200")
    reason, stop = summ.get("stop_reason"), summ.get("epochs_completed")
    if summ.get("state") != "completed" or not (reason == "early_stopping" or (reason == "max_epochs" and stop == CAP)):
        flags.append(f"{run}: state {summ.get('state')}, stop reason {reason} at epoch {stop} (registered: the 2014 "
                     f"rule's stop, or epoch {CAP} if the cap comes first)")
    return flags


def _final_at_stop(run: str, rec: dict, summ: dict, what: str) -> int:
    """The run's stop epoch; ReadoutError unless ``rec`` holds the final weights at that epoch."""
    if rec.get("checkpoint") != "final":
        raise ReadoutError(f"{run}: {what} holds checkpoint {rec.get('checkpoint')!r}, not 'final'")
    stop = summ.get("epochs_completed")
    if not (rec.get("epoch") == stop == (summ.get("stopping") or {}).get("stop_epoch")) or stop is None:
        raise ReadoutError(f"{run}: epochs differ ({what} {rec.get('epoch')}, summary {stop}, stopping.stop_epoch "
                           f"{(summ.get('stopping') or {}).get('stop_epoch')}); the readout needs the final weights at "
                           f"the 2014-rule stop")
    return int(stop)


def load_validation_inputs(root: Path) -> tuple[dict, dict, dict]:
    """E004's and E003's eval/val.json at the protocol checkpoint; reads no test file."""
    runs_dir = root / "runs"
    groups = {"E004": RUNS, "E003": E003_RUNS}
    missing = [runs[s] for runs in groups.values() for s in SEEDS
               if not ((runs_dir / runs[s] / "summary.json").is_file() and (runs_dir / runs[s] / "eval/val.json").is_file())]
    if missing:
        raise ReadoutError("summary.json or eval/val.json missing for " + ", ".join(missing) + ": the validation rule "
                           "is applied when all five runs have finished (E004, Validation rule); nothing was computed")
    vals: dict[str, dict] = {"E004": {}, "E003": {}}
    stops: dict[str, dict] = {"E004": {}, "E003": {}}
    flags: list[str] = []
    for g, runs in groups.items():
        for s in SEEDS:
            d = runs_dir / runs[s]
            summ = _read(d / "summary.json")
            if summ.get("state") != "completed":
                raise ReadoutError(f"{runs[s]}: state {summ.get('state')!r}; the validation rule is applied when all "
                                   f"five runs have finished")
            v = _read(d / "eval/val.json")
            stops[g][s] = _final_at_stop(runs[s], v, summ, "eval/val.json")
            flags += _stop_flags(runs[s], summ)
            vals[g][s] = v
    for s in SEEDS:  # E004's validation part comes before any test look
        found = sorted(p.name for p in (runs_dir / RUNS[s] / "eval").glob("test*.json"))
        if found:
            flags.append(f"{RUNS[s]}: test files exist already ({', '.join(found)}); E004 analyzes validation first")
    ref = np.array([vals["E003"][s]["auc"] for s in SEEDS])
    if (round(float(ref.mean()), 4), round(float(ref.std(ddof=1)), 4)) != E003_VAL:
        flags.append(f"E003's five val AUCs give {ref.mean():.4f} ± {ref.std(ddof=1):.4f}, not the registered "
                     f"{E003_VAL[0]} ± {E003_VAL[1]}")
    return vals, stops, {"flags": flags}


def load_test_inputs(root: Path) -> tuple[dict, dict, dict]:
    """Read the five runs' eval/test.json and eval/val.json; error if any test file is missing or wrong."""
    runs_dir = root / "runs"
    missing = [RUNS[s] for s in SEEDS if not (runs_dir / RUNS[s] / "eval/test.json").is_file()]
    if missing:
        raise ReadoutError("eval/test.json missing for " + ", ".join(missing) + ": the registered test evaluation of "
                           "all five runs must come first (E004, Primary rule); nothing was computed")
    test, val, flags = {}, {}, []
    for s in SEEDS:
        d = runs_dir / RUNS[s]
        t = _read(d / "eval/test.json")
        v = _read(d / "eval/val.json")
        summ = _read(d / "summary.json")
        if t.get("split", "test") != "test":
            raise ReadoutError(f"{RUNS[s]}: eval/test.json holds split {t.get('split')!r}")
        stop = _final_at_stop(RUNS[s], t, summ, "eval/test.json")
        if _final_at_stop(RUNS[s], v, summ, "eval/val.json") != stop:
            raise ReadoutError(f"{RUNS[s]}: eval/val.json and eval/test.json belong to different epochs")
        flags += _stop_flags(RUNS[s], summ)
        others = sorted(p.name for p in (d / "eval").glob("test@*.json"))
        if others:
            flags.append(f"{RUNS[s]}: non-final test evaluations exist ({', '.join(others)}); E004 registers none")
        test[s], val[s] = t, v
    rows = {(test[s].get("n"), test[s].get("positive_fraction")) for s in SEEDS}
    if len(rows) != 1:
        flags.append(f"the five test files report different rows (n, positive fraction): {sorted(rows)}")
    ledger = root / "memory/experiments/test_ledger.jsonl"
    entries = [json.loads(x) for x in ledger.read_text().splitlines() if x.strip()] if ledger.is_file() else []
    if not ledger.is_file():
        flags.append(f"no test ledger at {ledger}")
    norm = lambda x: " ".join(str(x).split())  # noqa: E731
    for s in SEEDS:
        mine = [e for e in entries if e.get("run_id") == RUNS[s] and e.get("split") == "test"]
        if len(mine) != 1:
            flags.append(f"{RUNS[s]}: {len(mine)} test accesses in the ledger (registered: exactly 1)")
        for e in mine:
            if e.get("checkpoint") != "final":
                flags.append(f"{RUNS[s]}: ledger entry at {e.get('at')} has checkpoint {e.get('checkpoint')!r}")
            if norm(e.get("reason")) != norm(REASON):
                flags.append(f"{RUNS[s]}: ledger reason differs from the registered one: {e.get('reason')!r}")
            led_auc = (e.get("metrics") or {}).get("auc")
            if led_auc is None or not abs(float(led_auc) - test[s]["auc"]) <= 1e-12:
                flags.append(f"{RUNS[s]}: ledger AUC {led_auc} != eval/test.json {test[s]['auc']} (entry at "
                             f"{e.get('at')})")
    total = sum(1 for e in entries if e.get("split") == "test")
    if total != EXPECTED_TEST_ACCESSES:
        flags.append(f"the ledger holds {total} test accesses, not the {EXPECTED_TEST_ACCESSES} expected ({TESTS_BEFORE} "
                     f"before this experiment, E001's 4 and E003's 5, and these 5)")
    for e in entries:
        if e.get("split") != "test" or e.get("run_id") in RUNS.values():
            continue
        if norm(e.get("reason")) != norm(PRIOR.get(e.get("run_id"), "")):
            flags.append(f"test access outside E001, E003 and the five registered runs: {e.get('run_id')} at "
                         f"{e.get('at')} (checkpoint {e.get('checkpoint')}, reason {e.get('reason')!r})")
    for d in sorted((runs_dir / EXPERIMENT).glob("*")) if (runs_dir / EXPERIMENT).is_dir() else []:
        if f"{EXPERIMENT}/{d.name}" in RUNS.values():
            continue
        found = sorted(p.name for p in (d / "eval").glob("test*.json"))
        if found:
            flags.append(f"{EXPERIMENT}/{d.name}: test files exist ({', '.join(found)}); E004 registers no test "
                         f"evaluation of it")
    info = {"flags": flags, "ledger_test_accesses": total, "rows": sorted(rows)}
    return test, val, info


# ---------------------------------------------------------------- reports
def report(r: dict, info: dict) -> str:
    o, wd, sp, tv = r["five_seed"], r["wording"], r["spread"], r["test_minus_val"]
    L = ["E004 registered test readout (protocol checkpoint: final weights at the 2014-rule stop, or at epoch 1000)",
         ""]
    if info.get("flags"):
        L += ["FLAGS (hygiene; the readout below is unchanged by them):"] + [f"  - {f}" for f in info["flags"]] + [""]
    L.append(f"test-set accesses in the ledger: {info.get('ledger_test_accesses')} (registered: {TESTS_BEFORE} before "
             f"this experiment + 5 = {EXPECTED_TEST_ACCESSES}); test rows (n, positive fraction): {info.get('rows')}")
    L += ["", "| seed | run | stop epoch | test AUC [95% DeLong CI] | val AUC | test - val |", "|---|---|---|---|---|---|"]
    for p in r["per_seed"]:
        L.append(f"| {p['seed'][1:]} | {p['run']} | {p['epoch']} | {p['test_auc']:.4f} [{p['test_ci95'][0]:.4f}, "
                 f"{p['test_ci95'][1]:.4f}] | {p['val_auc']:.4f} | {p['test_minus_val']:+.4f} |")
    L += [f"| 5-seed mean ± SD | | | {o['mean']:.4f} ± {o['sd']:.4f} | | {tv['mean']:+.4f} ± {tv['sd']:.4f} |", "",
          f"Five-seed mean test AUC {o['mean']:.5f} ± {o['sd']:.5f} (SD); difference from 0.893: {o['diff']:+.5f}.",
          f"  {wd['t_line']}.", f"  {wd['equivalence_line']}.", "",
          f"DECISION ({wd['branch']}): {wd['decision']}.", f"Allowed wording: {wd['claim']}.", "",
          f"Seed spread (descriptive): test SD {sp['sd']:.5f}, 95% CI [{sp['sd_ci95'][0]:.5f}, {sp['sd_ci95'][1]:.5f}] "
          f"(chi-square, df {sp['df']}); Suppl. Table 3 states no spread to compare it with.", "",
          "Disclosed with the result (registered in the E004 record, verbatim):"]
    L += [f"  - {d}" for d in DISCLOSE]
    return "\n".join(L)


def report_validation(r: dict, info: dict) -> str:
    w = r["rule"]
    L = ["E004 registered validation rule (protocol checkpoint: final weights at the 2014-rule stop; eval/val.json)", ""]
    if info.get("flags"):
        L += ["FLAGS (hygiene; the rule below is unchanged by them):"] + [f"  - {f}" for f in info["flags"]] + [""]
    L += ["| seed | 6-layer run (E004) | stop epoch | val AUC [95% DeLong CI] | 4-layer run (E003) | stop epoch | val AUC |",
          "|---|---|---|---|---|---|---|"]
    for p in r["per_seed"]:
        ci = p["val_ci95"]
        ci_txt = f" [{ci[0]:.4f}, {ci[1]:.4f}]" if None not in ci else ""
        L.append(f"| {p['seed'][1:]} | {p['run']} | {p['epoch']} | {p['val_auc']:.4f}{ci_txt} | {p['ref_run']} | "
                 f"{p['ref_epoch']} | {p['ref_val_auc']:.4f} |")
    L += [f"| 5-seed mean ± SD | | | {w['mean'][0]:.4f} ± {w['sd'][0]:.4f} | | | {w['mean'][1]:.4f} ± {w['sd'][1]:.4f} |",
          "",
          f"Difference (6-layer - 4-layer) {w['diff']:+.5f}, 95% CI [{w['ci95'][0]:+.5f}, {w['ci95'][1]:+.5f}]; Welch "
          f"t = {w['t']:.2f}, df = {w['df']:.2f}, two-sided p = {w['p']:.3g} (n = 5 against n = 5; E003 registered "
          f"{E003_VAL[0]} ± {E003_VAL[1]}).", "", f"RULE: {w['text']}."]
    if w["note"]:
        L.append(f"NOTE (not registered text): {w['note']}.")
    return "\n".join(L)


def _registered_block(text: str) -> list[str]:
    block = text.split("Disclosed with the result:\n", 1)[1].split("\n## ", 1)[0]
    items, cur = [], None
    for line in block.splitlines():
        if line.startswith("- "):
            cur = [line[2:].strip()]
            items.append(cur)
        elif line.strip() and cur is not None:
            cur.append(line.strip())
    return [" ".join(i) for i in items]


def registered_text(root: Path = ROOT) -> dict:
    """What the E004 record registers: its disclosures, the test reason, and the whole text (whitespace collapsed)."""
    text = (root / RECORD).read_text()
    m = re.search(r'Reason: "(.*?)"', text, re.S)
    return {"disclose": _registered_block(text), "reason": " ".join(m.group(1).split()) if m else None,
            "flat": " ".join(text.split())}


# ---------------------------------------------------------------- self-test (synthetic numbers only)
E003_FIVE = (0.880717, 0.885735, 0.882838, 0.882969, 0.883089)  # E003, Results table (val AUC at the stop)
E003_STOPS = (893, 885, 869, 843, 884)


def _summary(stop: int, reason: str | None = None) -> dict:
    reason = reason or ("max_epochs" if stop == CAP else "early_stopping")
    return {"epochs_completed": stop, "state": "completed", "stop_reason": reason,
            "stopping": {"rule": "pylearn2_2014", "max_stop_signals": 200, "stop_epoch": stop}}


def _fake_project(tmp: Path, aucs: list[float] | None, vals: list[float], epochs: list[int],
                  ref: tuple = E003_FIVE) -> Path:
    """E004's five runs (eval/test.json only if aucs), E003's five, and a ledger with the accesses made so far."""
    for s, v, e, i in zip(SEEDS, vals, epochs, range(5)):
        d = tmp / "runs" / RUNS[s]
        (d / "eval").mkdir(parents=True)
        (d / "summary.json").write_text(json.dumps(_summary(e)))
        (d / "eval/val.json").write_text(json.dumps({"auc": v, "auc_ci_low": v - 0.0009, "auc_ci_high": v + 0.0009,
                                                     "checkpoint": "final", "epoch": e}))
        if aucs is not None:
            a = aucs[i]
            (d / "eval/test.json").write_text(json.dumps({"auc": a, "auc_se": 0.00046, "auc_ci_low": a - 0.0009,
                                                          "auc_ci_high": a + 0.0009, "checkpoint": "final", "epoch": e,
                                                          "split": "test", "n": 500000, "positive_fraction": 0.529}))
    for s, v, e in zip(SEEDS, ref, E003_STOPS):
        d = tmp / "runs" / E003_RUNS[s]
        (d / "eval").mkdir(parents=True)
        (d / "summary.json").write_text(json.dumps(_summary(e)))
        (d / "eval/val.json").write_text(json.dumps({"auc": v, "checkpoint": "final", "epoch": e}))
    led = tmp / "memory/experiments"
    led.mkdir(parents=True)
    prior = [{"at": "e001", "run_id": r, "split": "test", "checkpoint": c, "reason": E001_REASON, "metrics": {"auc": 0.86}}
             for r in list(PRIOR)[:2] for c in ("final", "es_trigger")]  # E001's 4 accesses, made-up AUCs
    prior += [{"at": "e003", "run_id": E003_RUNS[s], "split": "test", "checkpoint": "final", "reason": E003_REASON,
               "metrics": {"auc": 0.88}} for s in SEEDS]  # E003's 5
    mine = [] if aucs is None else [{"at": "x", "run_id": RUNS[s], "split": "test", "checkpoint": "final",
                                     "reason": REASON, "metrics": {"auc": a}} for s, a in zip(SEEDS, aucs)]
    led.joinpath("test_ledger.jsonl").write_text("".join(json.dumps(e) + "\n" for e in prior + mine))
    return tmp


def _edit(path: Path, **changes) -> None:
    path.write_text(json.dumps({**json.loads(path.read_text()), **changes}))


def selftest() -> int:
    from labmind.stats import student_t_sf, welch_test

    ok = True

    def check(cond: bool, what: str) -> None:
        nonlocal ok
        ok &= bool(cond)
        print(f"  [{'ok' if cond else 'FAIL'}] {what}")

    def raises(fn, needle: str, what: str) -> None:
        try:
            fn()
            check(False, f"{what}: no error raised")
        except ReadoutError as e:
            check(needle in str(e), f"{what}: {e}")

    print("selftest: made-up numbers (and E003's five recorded val AUCs as the 4-layer reference); no run directory "
          "of the project is read")
    # 1. the statistics against scipy and labmind
    for vals in ([0.892, 0.894, 0.893, 0.891, 0.895], [0.8901, 0.8903, 0.8905, 0.8902, 0.8904],
                 [0.885, 0.899, 0.888, 0.897, 0.892]):
        o = one_sample_vs_published(vals)
        sp = stats.ttest_1samp(vals, PUBLISHED)
        ci = sp.confidence_interval(0.95)
        p_lm = 2 * student_t_sf(abs(o["t"]), 4)
        check(abs(o["t"] - sp.statistic) < 1e-9 and abs(o["p"] - sp.pvalue) < 1e-9 and abs(o["p"] - p_lm) < 1e-6
              and abs(o["ci95"][0] - (ci.low - PUBLISHED)) < 1e-12 and abs(o["ci95"][1] - (ci.high - PUBLISHED)) < 1e-12,
              f"one-sample t/p/95% CI equal scipy (p also labmind) for {vals}: t {o['t']:.3f}, p {o['p']:.4g}")
        ci90 = stats.ttest_1samp(vals, PUBLISHED).confidence_interval(0.90)
        check(abs(o["ci90"][0] - (ci90.low - PUBLISHED)) < 1e-12 and abs(o["ci90"][1] - (ci90.high - PUBLISHED)) < 1e-12
              and o["ci95"][0] < o["ci90"][0] < o["diff"] < o["ci90"][1] < o["ci95"][1],
              "90% CI equals scipy's and lies inside the 95% CI")
    for dn6 in ([0.8870, 0.8880, 0.8875, 0.8885, 0.8878], [0.8780, 0.8790, 0.8785, 0.8775, 0.8795]):
        w = welch(dn6, list(E003_FIVE))
        sp = stats.ttest_ind(dn6, list(E003_FIVE), equal_var=False)
        ci = sp.confidence_interval(0.95)
        lm = welch_test(float(np.mean(E003_FIVE)), float(np.std(E003_FIVE, ddof=1)), 5, float(np.mean(dn6)),
                        float(np.std(dn6, ddof=1)), 5)
        check(abs(w["t"] - sp.statistic) < 1e-9 and abs(w["p"] - sp.pvalue) < 1e-9 and abs(w["df"] - sp.df) < 1e-9
              and abs(w["ci95"][0] - ci.low) < 1e-12 and abs(w["ci95"][1] - ci.high) < 1e-12
              and abs(w["diff"] - lm["diff"]) < 1e-12 and abs(w["p"] - lm["p"]) < 1e-6 and abs(w["df"] - lm["df"]) < 1e-9,
              f"Welch t/df/p/95% CI equal scipy and labmind (6-layer minus 4-layer) for {dn6}: t {w['t']:.2f}, df "
              f"{w['df']:.2f}, p {w['p']:.3g}")
    ref = np.array(E003_FIVE)
    check((round(float(ref.mean()), 4), round(float(ref.std(ddof=1)), 4)) == E003_VAL,
          f"E003's five recorded val AUCs give the registered {E003_VAL[0]} ± {E003_VAL[1]}")
    # 2. the primary rule: branches and wording
    cases = {"consistent": [0.892, 0.894, 0.893, 0.891, 0.895],
             "significantly below, within": [0.8901, 0.8903, 0.8905, 0.8902, 0.8904],
             "significantly above, within": [0.8951, 0.8953, 0.8955, 0.8952, 0.8954],
             "below": [0.886, 0.887, 0.888, 0.887, 0.886],
             "above": [0.898, 0.899, 0.900, 0.898, 0.899]}
    r = {k: wording(one_sample_vs_published(v)) for k, v in cases.items()}
    c = r["consistent"]
    check(c["branch"] == "reproduced" and c["claim"] == "consistent with Suppl. Table 3" and c["equivalent"]
          and c["decision"].startswith("Reproduced: the five-seed mean test AUC lies within 0.004 of 0.893"),
          "mean 0.893: Reproduced, 'consistent with Suppl. Table 3', 'equivalent within ±0.004' allowed")
    sb = r["significantly below, within"]
    check(sb["branch"] == "reproduced" and re.fullmatch(
        r"within the pre-registered tolerance but significantly below the published single value \(p = [0-9.e-]+, "
        r"n = 5; the published value has no stated spread\)", sb["claim"]) is not None and sb["equivalent"],
          f"mean 0.8903, tiny SD: Reproduced, '{sb['claim']}', equivalence allowed (90% CI inside ±0.004)")
    sa = r["significantly above, within"]
    check(sa["branch"] == "reproduced" and sa["claim"].startswith("within the pre-registered tolerance but "
                                                                  "significantly above the published single value (p = "),
          f"mean 0.8953, tiny SD: Reproduced, '{sa['claim']}'")
    check(r["below"]["branch"] == "below" and r["below"]["decision"].startswith("Below 0.889: not reproduced; the "
                                                                                "target for objective 2 stays")
          and not r["below"]["equivalent"], "mean 0.8868: Below, not reproduced, no equivalence")
    check(r["above"]["branch"] == "above" and r["above"]["decision"].startswith("Above 0.897: check the split")
          and r["above"]["claim"] == "no claim until the split and the protocol are checked", "mean 0.8988: Above")
    check(branch(0.889) == "reproduced" and branch(0.897) == "reproduced" and branch(0.8889999) == "below"
          and branch(0.8970001) == "above" and branch(float(np.mean([0.889] * 5))) == "reproduced",
          "bounds 0.889 and 0.897 included, values just outside excluded")
    wide = [0.885, 0.899, 0.888, 0.897, 0.892]  # within, p >= 0.05, but a wide 90% CI
    ow = one_sample_vs_published(wide)
    ww = wording(ow)
    check(ww["branch"] == "reproduced" and ww["claim"] == "consistent with Suppl. Table 3" and not ww["equivalent"]
          and "do not say 'equivalent within ±0.004'" in ww["equivalence_line"],
          f"mean {ow['mean']:.4f}, SD {ow['sd']:.4f}: 'consistent' but 90% CI [{ow['ci90'][0]:+.4f}, "
          f"{ow['ci90'][1]:+.4f}] -> no equivalence claim")
    rng = np.random.default_rng(0)  # the decision logic against scipy's p and 90% CI on random five-seed sets
    agree, counts = True, {}
    for _ in range(400):
        v = list(rng.normal(rng.uniform(0.886, 0.900), rng.uniform(0.0002, 0.005), 5))
        sp = stats.ttest_1samp(v, PUBLISHED)
        ci90 = sp.confidence_interval(0.90)
        m = float(np.mean(v))
        b = "below" if m < LO - EPS else ("above" if m > HI + EPS else "reproduced")
        eq = ci90.low - PUBLISHED >= -TOL and ci90.high - PUBLISHED <= TOL
        consistent = b == "reproduced" and sp.pvalue >= ALPHA
        wd = wording(one_sample_vs_published(v))
        agree &= (wd["branch"], wd["equivalent"], wd["claim"] == "consistent with Suppl. Table 3") == (b, eq, consistent)
        key = (b, "consistent" if consistent else ("significant" if b == "reproduced" else "-"), eq)
        counts[key] = counts.get(key, 0) + 1
    check(agree and len(counts) >= 6, f"400 random five-seed sets: branch, 'consistent' and equivalence agree with "
                                      f"scipy's p and 90% CI ({len(counts)} combinations of branch, claim and "
                                      f"equivalence reached)")
    # 3. the validation rule
    helps = validation_rule([0.8870, 0.8880, 0.8875, 0.8885, 0.8878], list(E003_FIVE))
    check(helps["helps"] and helps["text"] == "Depth helps on validation" and helps["note"] is None
          and helps["ci95"][0] > 0, f"6-layer +{helps['diff']:.4f}, p {helps['p']:.3g}: 'Depth helps on validation'")
    flat = validation_rule([0.8830, 0.8845, 0.8820, 0.8838, 0.8842], list(E003_FIVE))
    check(not flat["helps"] and flat["text"] == "no depth effect detectable with 5 seeds" and flat["p"] >= ALPHA
          and flat["note"] is None, f"6-layer {flat['diff']:+.4f}, p {flat['p']:.3g}: 'no depth effect detectable "
                                    f"with 5 seeds'")
    lower = validation_rule([0.8825, 0.8815, 0.8830, 0.8820, 0.8810], list(E003_FIVE))
    check(not lower["helps"] and lower["diff"] < 0 and lower["p"] >= ALPHA and lower["note"] is None,
          f"6-layer {lower['diff']:+.4f}, p {lower['p']:.3g}: 'no depth effect detectable with 5 seeds', no note")
    worse = validation_rule([0.8780, 0.8790, 0.8785, 0.8775, 0.8795], list(E003_FIVE))
    check(not worse["helps"] and worse["hurts"] and worse["text"] == "Depth hurts on validation"
          and worse["p"] < ALPHA and worse["note"] is None,
          f"6-layer {worse['diff']:+.4f}, p {worse['p']:.3g}: 'Depth hurts on validation'")
    # 4. the spread
    s = spread([0.892, 0.894, 0.893, 0.891, 0.895])
    sd = float(np.std([0.892, 0.894, 0.893, 0.891, 0.895], ddof=1))
    check(abs(s["sd"] - sd) < 1e-15 and abs(s["sd_ci95"][0] - sd * math.sqrt(4 / stats.chi2.ppf(0.975, 4))) < 1e-15
          and abs(s["sd_ci95"][1] - sd * math.sqrt(4 / stats.chi2.ppf(0.025, 4))) < 1e-15
          and s["sd_ci95"][0] < s["sd"] < s["sd_ci95"][1] and s["df"] == 4,
          f"SD {s['sd']:.5f}, 95% CI [{s['sd_ci95'][0]:.5f}, {s['sd_ci95'][1]:.5f}] (chi-square, df 4)")
    # 5. files: a complete synthetic project, then broken ones (made-up round numbers, not results)
    aucs, vals, eps = [0.8900, 0.8960, 0.8930, 0.8940, 0.8950], [0.8890, 0.8950, 0.8920, 0.8930, 0.8940], \
        [900, 890, 880, 870, 1000]
    with tempfile.TemporaryDirectory() as td:
        root = _fake_project(Path(td), aucs, vals, eps)
        test, val, info = load_test_inputs(root)
        rr = readout(test, val)
        check(not info["flags"] and info["ledger_test_accesses"] == 14,
              f"complete synthetic project (E001's 4 + E003's 5 + 5 accesses; seed 5 stopped by the cap at {CAP}): "
              f"no flags {info['flags'] or ''}")
        check(abs(rr["five_seed"]["mean"] - np.mean(aucs)) < 1e-12 and
              all(abs(p["test_minus_val"] - (a - v)) < 1e-12 for p, a, v in zip(rr["per_seed"], aucs, vals)),
              f"mean {rr['five_seed']['mean']:.5f} and test - val per seed from the files")
        print("\n    SYNTHETIC NUMBERS (selftest), NOT A RESULT\n" + "\n".join("    | " + x for x in report(rr, info).splitlines())
              + "\n")
        vv, stops, vinfo = load_validation_inputs(root)
        vr = validation_readout(vv["E004"], vv["E003"], stops)
        check([p["val_auc"] for p in vr["per_seed"]] == vals and [p["ref_val_auc"] for p in vr["per_seed"]] ==
              list(E003_FIVE) and [p["epoch"] for p in vr["per_seed"]] == eps,
              "validation rule reads E004's and E003's eval/val.json at each run's stop epoch")
        check(any("test files exist already" in f for f in vinfo["flags"]),
              "--validation flags test files that already exist (here: the synthetic test evaluation)")
        print("    SYNTHETIC NUMBERS (selftest), NOT A RESULT\n" + "\n".join(
            "    | " + x for x in report_validation(vr, vinfo).splitlines()) + "\n")
        (root / "runs" / RUNS["s4"] / "eval/test.json").unlink()
        raises(lambda: load_test_inputs(root), f"{HASH}-s4", "missing eval/test.json raises")
    with tempfile.TemporaryDirectory() as td:  # before any test look: no test file, ledger at 9
        root = _fake_project(Path(td), None, vals, eps)
        for s in SEEDS:
            (root / "runs" / RUNS[s] / "eval/test.json").write_text("not json: --validation must not read it")
        vv, stops, vinfo = load_validation_inputs(root)
        check(validation_readout(vv["E004"], vv["E003"], stops)["rule"]["n"] == [5, 5],
              "--validation never reads eval/test.json (unparsable test files do not stop it)")
        for s in SEEDS:
            (root / "runs" / RUNS[s] / "eval/test.json").unlink()
        vv, stops, vinfo = load_validation_inputs(root)
        check(not vinfo["flags"], f"--validation before any test look: no flags {vinfo['flags'] or ''}")
        raises(lambda: load_test_inputs(root), "must come first", "the test readout refuses to run before the test "
                                                                  "evaluation")
        _edit(root / "runs" / RUNS["s3"] / "summary.json", state="running")
        raises(lambda: load_validation_inputs(root), "state 'running'", "--validation refuses an unfinished run")
    with tempfile.TemporaryDirectory() as td:
        root = _fake_project(Path(td), None, vals, eps)
        (root / "runs" / E003_RUNS["s2"] / "eval/val.json").unlink()
        raises(lambda: load_validation_inputs(root), "21642f2c1e-s2", "--validation refuses a missing E003 val.json")
    with tempfile.TemporaryDirectory() as td:
        root = _fake_project(Path(td), None, vals, eps)
        _edit(root / "runs" / RUNS["s1"] / "eval/val.json", checkpoint="best")
        raises(lambda: load_validation_inputs(root), "checkpoint 'best'", "--validation refuses a non-final val.json")
    with tempfile.TemporaryDirectory() as td:
        root = _fake_project(Path(td), None, vals, eps, ref=(0.8800, 0.8850, 0.8828, 0.8829, 0.8830))
        _edit(root / "runs" / RUNS["s2"] / "summary.json", stop_reason="max_epochs")  # at 890, before the cap
        _, _, vinfo = load_validation_inputs(root)
        check(any("stop reason max_epochs at epoch 890" in f for f in vinfo["flags"])
              and any("not the registered 0.8831" in f for f in vinfo["flags"]),
              f"a max_epochs stop before the cap and E003 values that are not the registered ones are flagged "
              f"({len(vinfo['flags'])} flags)")
    with tempfile.TemporaryDirectory() as td:
        root = _fake_project(Path(td), aucs, vals, eps)
        _edit(root / "runs" / RUNS["s2"] / "eval/test.json", checkpoint="ema20")
        raises(lambda: load_test_inputs(root), "checkpoint 'ema20'", "a non-final test checkpoint raises")
    with tempfile.TemporaryDirectory() as td:
        root = _fake_project(Path(td), aucs, vals, eps)
        _edit(root / "runs" / RUNS["s3"] / "eval/test.json", epoch=200)
        raises(lambda: load_test_inputs(root), "epochs differ", "a test file of another epoch raises")
    with tempfile.TemporaryDirectory() as td:
        root = _fake_project(Path(td), aucs, vals, eps)
        _edit(root / "runs" / RUNS["s5"] / "eval/val.json", epoch=990)
        raises(lambda: load_test_inputs(root), "epochs differ", "a val file of another epoch raises")
    with tempfile.TemporaryDirectory() as td:
        root = _fake_project(Path(td), aucs, vals, eps)
        led = root / "memory/experiments/test_ledger.jsonl"
        led.write_text(led.read_text() + json.dumps({"run_id": RUNS["s1"], "split": "test", "checkpoint": "best",
                                                     "reason": "again", "metrics": {"auc": 0.8911}}) + "\n")
        (root / "runs" / RUNS["s5"] / "eval/test@ema20.json").write_text("{}")
        _, _, info = load_test_inputs(root)
        check(any("2 test accesses" in f for f in info["flags"]) and any("test@ema20.json" in f for f in info["flags"])
              and any("15 test accesses" in f for f in info["flags"]) and any("checkpoint 'best'" in f for f in
                                                                              info["flags"])
              and any("reason differs" in f for f in info["flags"]) and any("ledger AUC 0.8911" in f for f in
                                                                             info["flags"]),
              f"a second access (non-final, other reason, other AUC), the ledger total and a non-final test file are "
              f"flagged ({len(info['flags'])} flags)")
    with tempfile.TemporaryDirectory() as td:
        root = _fake_project(Path(td), aucs, vals, eps)
        led = root / "memory/experiments/test_ledger.jsonl"
        led.write_text(led.read_text() + json.dumps({"at": "y", "run_id": f"{EXPERIMENT}/0000000000-s1",
                                                     "split": "test", "checkpoint": "final", "reason": "a look",
                                                     "metrics": {"auc": 0.89}}) + "\n")
        other = root / "runs" / EXPERIMENT / "0000000000-s1" / "eval"
        other.mkdir(parents=True)
        (other / "test.json").write_text("{}")
        p = root / "runs" / RUNS["s4"] / "eval/test.json"
        _edit(p, n=499999)
        _, _, info = load_test_inputs(root)
        check(any("outside E001, E003 and the five registered runs" in f for f in info["flags"])
              and any(f.startswith(f"{EXPERIMENT}/0000000000-s1: test files exist") for f in info["flags"])
              and any("different rows" in f for f in info["flags"]),
              f"a test access and a test file of another run in the folder, and differing test rows, are flagged "
              f"({len(info['flags'])} flags)")
    # 6. the registered text: disclosures, reason and wording are the record's; the run ids are the config's
    try:
        reg = registered_text()
        norm = lambda x: " ".join(x.split())  # noqa: E731
        check(len(reg["disclose"]) == len(DISCLOSE) and all(norm(a) == norm(b) for a, b in zip(reg["disclose"], DISCLOSE)),
              f"the {len(DISCLOSE)} disclosures equal the record's 'Disclosed with the result' ({RECORD})")
        check(reg["reason"] == REASON, "the test reason equals the record's registered reason")
        missing = [p for p in REGISTERED_PHRASES if norm(p) not in reg["flat"]]
        check(not missing, f"the record still words the {len(REGISTERED_PHRASES)} rules this code implements"
              + (f"; missing: {missing}" if missing else ""))
    except Exception as e:  # noqa: BLE001 - the record missing or unreadable
        check(False, f"could not read the registered text from {RECORD}: {e}")
    try:
        from labmind.config import config_hash, load_config

        h = config_hash(load_config(ROOT / CONFIG))
        check(h == HASH, f"run ids {EXPERIMENT}/{HASH}-s1..s5: the hash of {CONFIG} is {h}")
    except Exception as e:  # noqa: BLE001
        check(False, f"could not hash {CONFIG}: {e}")
    check("torch" not in sys.modules and "higgs.evaluate" not in sys.modules, "neither torch nor higgs.evaluate loaded")
    print(f"selftest {'PASSED' if ok else 'FAILED'}")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--selftest", action="store_true", help="run on synthetic numbers only (reads no run directory)")
    ap.add_argument("--validation", action="store_true",
                    help="the registered validation rule (E004 against E003 on eval/val.json); reads no test file")
    ap.add_argument("--json", help="also write the readout to this file")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    try:
        if args.validation:
            vals, stops, info = load_validation_inputs(ROOT)
            r = validation_readout(vals["E004"], vals["E003"], stops)
            text = report_validation(r, info)
        else:
            test, val, info = load_test_inputs(ROOT)
            r = readout(test, val)
            text = report(r, info)
    except ReadoutError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    print(text)
    if args.json:
        Path(args.json).write_text(json.dumps({"readout": r, "info": info, "reason": REASON,
                                               "mode": "validation" if args.validation else "test"},
                                              indent=1, default=float) + "\n")
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

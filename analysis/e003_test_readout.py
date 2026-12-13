"""E003 (I001 final model): the registered test readout, written as code before any test look.

    python analysis/e003_test_readout.py [--json OUT]   # only after the registered test evaluation of the five runs
    python analysis/e003_test_readout.py --selftest     # synthetic numbers in a temporary directory; reads no run

Specified on 2026-12-12, after E003's validation part and before any test evaluation of the five runs (no
eval/test.json existed in any of them). It computes exactly what E003 registers
(memory/experiments/E003-final-model-paper-protocol-dn-trained-to.md, "Primary rule", committed in f19504a):
  1. per seed: the test AUC of the final weights at the 2014-rule stop with its DeLong 95% CI (eval/test.json),
     the val AUC of the same weights (eval/val.json) and test minus val;
  2. the five-seed mean +- SD of the test AUC and its difference from 0.885; Welch's t, df, two-sided p and the 95%
     CI of the difference against Table 1's 0.885 +- 0.002 (n = 5); the 90% CI of the difference;
  3. the decision branch: Reproduced (mean within 0.004 of 0.885, 0.881 to 0.889, bounds included), Below (< 0.881)
     or Above (> 0.889), and the wording the reporting rules allow ("consistent with the published result" only if
     within 0.004 and Welch p >= 0.05; "within the pre-registered tolerance but significantly below/above ..." if
     within 0.004 and p < 0.05; "equivalent within +-0.004" only if the 90% CI lies inside +-0.004);
  4. the sensitivity readout: the same tolerance on seeds 3-5 alone (run after the decision that started E003);
  5. the seed spread: the test SD with its 95% CI (chi-square, df 4) and a one-sided F(4, 4) test against 0.002
     ("larger spread than published" only if p < 0.05, otherwise "not distinguishable with 5 seeds").
  6. the registered disclosures, verbatim (checked against the record at f19504a by --selftest), then the facts that
     arrived later as labelled updates.
Hygiene checks, which flag but do not change the readout: each run has exactly one test access in the ledger, with
checkpoint final and the registered reason, whose AUC equals eval/test.json; no run holds a non-final test
evaluation (eval/test@*.json); all five test files report the same rows (n, positive fraction); the ledger holds 9
test accesses, and none outside E001's 4 and these 5; the epoch-200 stage runs of seeds 3-5 hold no test file.
Revised on 2026-12-12 after the rigor review and still before any test look (disclosures verbatim, labelled
updates, the last two flags, the registered power note, the Below text verbatim).

It exits with an error, before computing anything, if any of the five eval/test.json files is missing, is not the
final checkpoint, or does not belong to the run's stop epoch. It never evaluates anything: it reads JSON files only
and imports neither torch nor higgs.evaluate. The registered evaluation itself is (E003, Setup):
  python -m higgs.evaluate baldi2014-dn-all-published/21642f2c1e-s1 ... -s5 --split test --checkpoint final
      --reason "<REASON below>"
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
SEEDS = ("s1", "s2", "s3", "s4", "s5")
NEW = ("s3", "s4", "s5")  # run in q005, after the decision that started E003 (sensitivity readout)
RUNS = {s: f"baldi2014-dn-all-published/21642f2c1e-{s}" for s in SEEDS}
PUBLISHED, PUBLISHED_SD, PUBLISHED_N = 0.885, 0.002, 5  # Table 1, DN complete (benchmark higgs_baldi2014:dn_all)
TOL = 0.004
LO, HI = PUBLISHED - TOL, PUBLISHED + TOL  # 0.881, 0.889
EPS = 1e-12  # float tolerance at the bounds (bounds are included)
ALPHA = 0.05
REASON = ("E003 (I001 final model): pre-registered 5-seed test evaluation of the paper-protocol DN trained to the "
          "published length against Table 1 DN/complete (0.885 +- 0.002)")
REGISTERED_AT = "f19504a"
RECORD = "memory/experiments/E003-final-model-paper-protocol-dn-trained-to.md"
# "Disclosed with the result", verbatim from the registration (f19504a); --selftest compares them with that file.
DISCLOSE = [
    "Test history: E001 evaluated seeds 1-2's epoch-200 and first-trigger weights on the test split (4 ledger "
    "entries, 2026-12-10). The protocol changed to `dn_all_published` after that look; the reason is the protocol "
    "itself (README l.10 and the pylearn2 source, card Ambiguities 2), and every selection used validation only. "
    "This evaluation adds 5 entries (9 in all).",
    "Go/no-go conditioning: this experiment exists because seeds 1-2 passed 0.881 on validation, and test tracks "
    "validation closely, so the expected five-seed test mean is biased upward by about +0.0001 to +0.0006 if the true "
    "mean is 0.882-0.885 (up to +0.0011 at 0.880) (rigor review); the sensitivity readout addresses it.",
    "With any Table 1 claim: 279,901 parameters as in the paper; single networks, no ensembling and no EMA in the "
    "primary result; 885-893 epochs in E002 against the README's ~1000 (at the lr floor val AUC rose about +0.00005 "
    "per 100 epochs); MPS float32, while the paper does not state its precision; and the protocol differences that "
    "remain: precision, the unknown data file of the published runs, the published runs not being the released "
    "scripts unchanged (card Ambiguities 8-10), and the 2014 rule against the README's \"full 1000 epochs\".",
]
# Facts that arrived after the registration, printed as labelled updates below the registered text.
UPDATES = [
    "Update after the runs: the five continuations stopped at epochs 893 / 885 / 869 / 843 / 884 (seeds 1-5), "
    "843-893 in all, against the README's ~1000.",
    "Update, post hoc and from validation only (rigor review, 2026-12-12; analysis/e003_conditioning_bias.py): with "
    "the five-seed val SD of 0.0018 instead of E002's 0.0035, the same conditioning model gives +0.0007 at a true "
    "mean of 0.880, +0.0002 at 0.882 and at most +0.0001 at 0.883-0.885; on validation, seeds 1-2's mean exceeds "
    "seeds 3-5's by +0.0003. No correction is applied.",
    "Update (rigor review, 2026-12-12): two of E001's four test accesses scored the exact epoch-200 weights from "
    "which seeds 1-2's final models continue, and I001 was opened after that look.",
]
SPREAD_POWER_NOTE = "power about 0.25 for the 1.75-fold SD ratio seen with two seeds (registered)"
EXPECTED_TEST_ACCESSES = 9
# Test accesses made before E003 (E001, 2026-12-10): the only ones allowed besides the five registered ones.
PRIOR_RUNS, PRIOR_REASON = ("baldi2014-dn-all-200/e5ba492053-s1", "baldi2014-dn-all-200/e5ba492053-s2"), \
    "E001: reproduction of Table 1 DN/complete"
NOT_EVALUATED = tuple(f"baldi2014-dn-all-200/e5ba492053-{s}" for s in NEW)  # E003: never on the test split


class ReadoutError(RuntimeError):
    pass


# ---------------------------------------------------------------- statistics (pure functions)
def welch_vs_published(values: list[float]) -> dict:
    """Welch's t of mean(values) - 0.885 against the published 0.885 +- 0.002 (n = 5), with 95% and 90% CIs."""
    v = np.asarray(values, dtype=np.float64)
    n = len(v)
    mean, sd = float(v.mean()), float(v.std(ddof=1))
    v1, v2 = sd * sd / n, PUBLISHED_SD ** 2 / PUBLISHED_N
    se = math.sqrt(v1 + v2)
    diff = mean - PUBLISHED
    df = (v1 + v2) ** 2 / (v1 * v1 / (n - 1) + v2 * v2 / (PUBLISHED_N - 1))
    t = diff / se
    q95, q90 = stats.t.ppf(0.975, df), stats.t.ppf(0.95, df)
    return {"n": n, "mean": mean, "sd": sd, "diff": diff, "se": se, "t": t, "df": df,
            "p": float(min(1.0, 2 * stats.t.sf(abs(t), df))),
            "ci95": [diff - q95 * se, diff + q95 * se], "ci90": [diff - q90 * se, diff + q90 * se]}


def within_tolerance(mean: float) -> bool:
    return LO - EPS <= mean <= HI + EPS


def branch(mean: float) -> str:
    if mean < LO - EPS:
        return "below"
    if mean > HI + EPS:
        return "above"
    return "reproduced"


def wording(w: dict) -> dict:
    """The claims E003's reporting rules allow for one Welch result against the published value."""
    b = branch(w["mean"])
    direction = "below" if w["diff"] < 0 else "above"
    equivalent = w["ci90"][0] >= -TOL and w["ci90"][1] <= TOL
    if b == "reproduced":
        decision = ("Reproduced: the five-seed mean test AUC lies within 0.004 of 0.885 (0.881 to 0.889); "
                    "I001 resolved")
        if w["p"] >= ALPHA:
            claim = "consistent with the published result"
        else:
            claim = (f"within the pre-registered tolerance but significantly {direction} the published value "
                     f"(p = {w['p']:.3g}, n = 5)")
    elif b == "below":
        decision = ("Below 0.881: not reproduced. I001 stays mitigated with the residual recorded; next, the cooldown "
                    "probe (which separates the step's fall from the extra epochs) and the remaining candidates of "
                    "cause 3 (precision, the data file of the published runs, the edited script copies)")
        claim = "not reproduced (below the pre-registered tolerance)"
    else:
        decision = ("Above 0.889: check the split and the protocol before believing it (E001's rule); no reproduction "
                    "claim until checked")
        claim = "no claim until the split and the protocol are checked"
    welch_line = (f"Welch t = {w['t']:.2f}, df = {w['df']:.2f}, p = {w['p']:.3g}; difference {w['diff']:+.4f}, 95% CI "
                  f"[{w['ci95'][0]:+.4f}, {w['ci95'][1]:+.4f}] against 0.885 +- 0.002 (n = 5; the published SD has one "
                  f"significant figure)")
    eq_line = (f"90% CI of the difference [{w['ci90'][0]:+.5f}, {w['ci90'][1]:+.5f}] (unrounded bounds; 0.885 is "
               f"published to three decimals and 0.002 to one significant figure) "
               + ("lies inside +-0.004: 'equivalent within +-0.004' may be said" if equivalent
                  else "does not lie inside +-0.004: do not say 'equivalent within +-0.004'"))
    return {"branch": b, "decision": decision, "claim": claim, "equivalent": equivalent, "welch_line": welch_line,
            "equivalence_line": eq_line}


def sensitivity(all5: dict, new3: dict) -> dict:
    w5, w3 = within_tolerance(all5["mean"]), within_tolerance(new3["mean"])
    if w5 and not w3:
        text = "within tolerance with all five seeds, not with the three run after the decision"
    elif w5 and w3:
        text = "within tolerance with all five seeds and with seeds 3-5 alone"
    elif not w5 and w3:
        text = "not within tolerance with all five seeds; seeds 3-5 alone are within it (the five-seed rule decides)"
    else:
        text = "within tolerance neither with all five seeds nor with seeds 3-5 alone"
    return {"all5_within": w5, "new3_within": w3, "text": text}


def spread(values: list[float]) -> dict:
    v = np.asarray(values, dtype=np.float64)
    n = len(v)
    sd = float(v.std(ddof=1))
    lo = sd * math.sqrt((n - 1) / stats.chi2.ppf(0.975, n - 1))
    hi = sd * math.sqrt((n - 1) / stats.chi2.ppf(0.025, n - 1))
    F = sd * sd / PUBLISHED_SD ** 2
    p = float(stats.f.sf(F, n - 1, PUBLISHED_N - 1))
    text = "larger spread than published" if p < ALPHA else "not distinguishable with 5 seeds"
    return {"sd": sd, "sd_ci95": [lo, hi], "F": F, "df": [n - 1, PUBLISHED_N - 1], "p_one_sided": p, "text": text}


def readout(test: dict[str, dict], val: dict[str, dict]) -> dict:
    """The registered readout from the five eval/test.json and eval/val.json records (dicts keyed by seed)."""
    per = []
    for s in SEEDS:
        t, v = test[s], val[s]
        per.append({"seed": s, "run": RUNS[s], "epoch": t["epoch"], "test_auc": t["auc"], "test_se": t.get("auc_se"),
                    "test_ci95": [t["auc_ci_low"], t["auc_ci_high"]], "val_auc": v["auc"],
                    "test_minus_val": t["auc"] - v["auc"]})
    aucs = [p["test_auc"] for p in per]
    w5 = welch_vs_published(aucs)
    w3 = welch_vs_published([p["test_auc"] for p in per if p["seed"] in NEW])
    tv = np.array([p["test_minus_val"] for p in per])
    return {"per_seed": per, "five_seed": w5, "wording": wording(w5), "seeds35": w3,
            "seeds35_within": within_tolerance(w3["mean"]), "sensitivity": sensitivity(w5, w3), "spread": spread(aucs),
            "test_minus_val": {"mean": float(tv.mean()), "sd": float(tv.std(ddof=1)), "min": float(tv.min()),
                               "max": float(tv.max())}}


# ---------------------------------------------------------------- inputs
def load_inputs(root: Path) -> tuple[dict, dict, dict]:
    """Read the five runs' eval/test.json and eval/val.json; error if any test file is missing or wrong."""
    runs_dir = root / "runs"
    missing = [RUNS[s] for s in SEEDS if not (runs_dir / RUNS[s] / "eval/test.json").is_file()]
    if missing:
        raise ReadoutError("eval/test.json missing for " + ", ".join(missing) + ": the registered test evaluation of "
                           "all five runs must come first (E003, Setup); nothing was computed")
    test, val, flags = {}, {}, []
    for s in SEEDS:
        d = runs_dir / RUNS[s]
        t = json.loads((d / "eval/test.json").read_text())
        v = json.loads((d / "eval/val.json").read_text())
        summ = json.loads((d / "summary.json").read_text())
        stop = summ.get("epochs_completed")
        if t.get("checkpoint") != "final":
            raise ReadoutError(f"{RUNS[s]}: eval/test.json holds checkpoint {t.get('checkpoint')!r}, not 'final'")
        if t.get("split", "test") != "test":
            raise ReadoutError(f"{RUNS[s]}: eval/test.json holds split {t.get('split')!r}")
        if v.get("checkpoint") != "final":
            raise ReadoutError(f"{RUNS[s]}: eval/val.json holds checkpoint {v.get('checkpoint')!r}, not 'final'")
        if not (t.get("epoch") == v.get("epoch") == stop == (summ.get("stopping") or {}).get("stop_epoch")):
            raise ReadoutError(f"{RUNS[s]}: epochs differ (test.json {t.get('epoch')}, val.json {v.get('epoch')}, "
                               f"summary {stop}); the readout needs the final weights at the 2014-rule stop")
        if summ.get("state") != "completed" or summ.get("stop_reason") != "early_stopping":
            flags.append(f"{RUNS[s]}: state {summ.get('state')}, stop reason {summ.get('stop_reason')}")
        others = sorted(p.name for p in (d / "eval").glob("test@*.json"))
        if others:
            flags.append(f"{RUNS[s]}: non-final test evaluations exist ({', '.join(others)}); E003 registers none")
        test[s], val[s] = t, v
    rows = {(test[s].get("n"), test[s].get("positive_fraction")) for s in SEEDS}
    if len(rows) != 1:
        flags.append(f"the five test files report different rows (n, positive fraction): {sorted(rows)}")
    ledger = root / "memory/experiments/test_ledger.jsonl"
    entries = [json.loads(x) for x in ledger.read_text().splitlines() if x.strip()] if ledger.is_file() else []
    if not ledger.is_file():
        flags.append(f"no test ledger at {ledger}")
    norm = lambda x: " ".join(str(x).split())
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
        flags.append(f"the ledger holds {total} test accesses, not the {EXPECTED_TEST_ACCESSES} expected (E001's 4 and "
                     f"these 5)")
    for e in entries:
        if e.get("split") != "test" or e.get("run_id") in RUNS.values():
            continue
        if not (e.get("run_id") in PRIOR_RUNS and norm(e.get("reason")) == norm(PRIOR_REASON)):
            flags.append(f"test access outside E001 and the five registered runs: {e.get('run_id')} at {e.get('at')} "
                         f"(checkpoint {e.get('checkpoint')}, reason {e.get('reason')!r})")
    for rid in NOT_EVALUATED:
        found = sorted(p.name for p in (runs_dir / rid / "eval").glob("test*.json")) if (runs_dir / rid).is_dir() else []
        if found:
            flags.append(f"{rid}: test files exist ({', '.join(found)}); E003 registers no test evaluation of it")
    info = {"flags": flags, "ledger_test_accesses": total, "rows": sorted(rows)}
    return test, val, info


# ---------------------------------------------------------------- report
def report(r: dict, info: dict) -> str:
    w5, w3, wd, sp = r["five_seed"], r["seeds35"], r["wording"], r["spread"]
    L = ["E003 registered test readout (protocol checkpoint: final weights at the 2014-rule stop)", ""]
    if info.get("flags"):
        L += ["FLAGS (hygiene; the readout below is unchanged by them):"] + [f"  - {f}" for f in info["flags"]] + [""]
    L.append(f"test-set accesses in the ledger: {info.get('ledger_test_accesses')} (registered expectation: 9); test "
             f"rows (n, positive fraction): {info.get('rows')}")
    L += ["", "| seed | run | stop epoch | test AUC [95% DeLong CI] | val AUC | test - val |", "|---|---|---|---|---|---|"]
    for p in r["per_seed"]:
        L.append(f"| {p['seed'][1:]} | {p['run']} | {p['epoch']} | {p['test_auc']:.4f} [{p['test_ci95'][0]:.4f}, "
                 f"{p['test_ci95'][1]:.4f}] | {p['val_auc']:.4f} | {p['test_minus_val']:+.4f} |")
    tv = r["test_minus_val"]
    L += [f"| 5-seed mean +- SD | | | {w5['mean']:.4f} +- {w5['sd']:.4f} | | {tv['mean']:+.4f} +- {tv['sd']:.4f} |", "",
          f"Five-seed mean test AUC {w5['mean']:.5f} +- {w5['sd']:.5f} (SD); difference from 0.885: {w5['diff']:+.5f}.",
          f"  {wd['welch_line']}.", f"  {wd['equivalence_line']}.", "",
          f"DECISION ({wd['branch']}): {wd['decision']}.", f"Allowed wording: {wd['claim']}.", "",
          f"Sensitivity (seeds 3-5 alone): mean {w3['mean']:.5f} +- {w3['sd']:.5f}, difference {w3['diff']:+.5f}, "
          f"within 0.881-0.889: {'yes' if r['seeds35_within'] else 'no'} (descriptive Welch against 0.885 +- 0.002: t "
          f"{w3['t']:.2f}, df {w3['df']:.2f}, p {w3['p']:.3g}, 95% CI [{w3['ci95'][0]:+.4f}, {w3['ci95'][1]:+.4f}]).",
          f"  Wording: {r['sensitivity']['text']}.", "",
          f"Seed spread (descriptive, not a gate): test SD {sp['sd']:.5f}, 95% CI [{sp['sd_ci95'][0]:.5f}, "
          f"{sp['sd_ci95'][1]:.5f}]; F = {sp['F']:.2f} against 0.002 (F(4, 4), one-sided p = {sp['p_one_sided']:.3g}; "
          f"{SPREAD_POWER_NOTE}).",
          f"  Wording: {sp['text']}.", "", f"Disclosed with the result (registered in {REGISTERED_AT}, verbatim):"]
    L += [f"  - {d}" for d in DISCLOSE] + ["Updates since the registration (labelled; not registered text):"]
    L += [f"  - {u}" for u in UPDATES]
    return "\n".join(L)


def registered_disclosures() -> list[str]:
    """The 'Disclosed with the result' items of the E003 record as committed at the registration (git)."""
    import subprocess

    text = subprocess.run(["git", "-C", str(ROOT), "show", f"{REGISTERED_AT}:{RECORD}"], check=True,
                          capture_output=True, text=True).stdout
    block = text.split("Disclosed with the result:\n", 1)[1].split("\n## ", 1)[0]
    items, cur = [], None
    for line in block.splitlines():
        if line.startswith("- "):
            cur = [line[2:].strip()]
            items.append(cur)
        elif line.strip() and cur is not None:
            cur.append(line.strip())
    return [" ".join(i) for i in items]


# ---------------------------------------------------------------- self-test (synthetic numbers only)
def _fake_project(tmp: Path, aucs: list[float], vals: list[float], epochs: list[int]) -> Path:
    for s, a, v, e in zip(SEEDS, aucs, vals, epochs):
        d = tmp / "runs" / RUNS[s]
        (d / "eval").mkdir(parents=True)
        (d / "summary.json").write_text(json.dumps({"epochs_completed": e, "state": "completed",
                                                    "stop_reason": "early_stopping", "stopping": {"stop_epoch": e}}))
        (d / "eval/val.json").write_text(json.dumps({"auc": v, "checkpoint": "final", "epoch": e}))
        (d / "eval/test.json").write_text(json.dumps({"auc": a, "auc_se": 0.00046, "auc_ci_low": a - 0.0009,
                                                      "auc_ci_high": a + 0.0009, "checkpoint": "final", "epoch": e,
                                                      "split": "test", "n": 500000, "positive_fraction": 0.5}))
    led = tmp / "memory/experiments"
    led.mkdir(parents=True)
    prior = [{"at": "e001", "run_id": r, "split": "test", "checkpoint": c, "reason": PRIOR_REASON, "metrics": {"auc": 0.86}}
             for r in PRIOR_RUNS for c in ("final", "es_trigger")]  # E001's 4 accesses, made-up AUCs
    led.joinpath("test_ledger.jsonl").write_text("".join(json.dumps(e) + "\n" for e in prior) + "".join(
        json.dumps({"at": "x", "run_id": RUNS[s], "split": "test", "checkpoint": "final", "reason": REASON,
                    "metrics": {"auc": a}}) + "\n" for s, a in zip(SEEDS, aucs)))
    return tmp


def selftest() -> int:
    from labmind.stats import welch_test

    ok = True

    def check(cond: bool, what: str) -> None:
        nonlocal ok
        ok &= bool(cond)
        print(f"  [{'ok' if cond else 'FAIL'}] {what}")

    print("selftest: made-up numbers only; no run directory of the project is read")
    # 1. Welch against two independent implementations
    for vals in ([0.884, 0.886, 0.885, 0.883, 0.887], [0.8813, 0.8815, 0.8817, 0.8814, 0.8816], [0.879, 0.8795, 0.880]):
        w = welch_vs_published(vals)
        sp = stats.ttest_ind_from_stats(np.mean(vals), np.std(vals, ddof=1), len(vals), PUBLISHED, PUBLISHED_SD,
                                        PUBLISHED_N, equal_var=False)
        lm = welch_test(PUBLISHED, PUBLISHED_SD, PUBLISHED_N, float(np.mean(vals)), float(np.std(vals, ddof=1)), len(vals))
        check(abs(w["t"] - sp.statistic) < 1e-9 and abs(w["p"] - sp.pvalue) < 1e-9 and abs(w["p"] - lm["p"]) < 1e-6
              and abs(w["df"] - lm["df"]) < 1e-9, f"Welch t/p/df equal scipy and labmind for {vals}: t {w['t']:.3f}, "
              f"df {w['df']:.2f}, p {w['p']:.4f}")
        check(w["ci95"][0] < w["ci90"][0] < w["diff"] < w["ci90"][1] < w["ci95"][1], "90% CI nested in the 95% CI")
    # 2. branches and wording
    cases = {
        "consistent": [0.884, 0.886, 0.885, 0.883, 0.887],
        "significantly below, within": [0.8813, 0.8815, 0.8817, 0.8814, 0.8816],
        "below": [0.878, 0.879, 0.880, 0.879, 0.880],
        "above": [0.890, 0.891, 0.889, 0.892, 0.890],
    }
    r = {k: wording(welch_vs_published(v)) for k, v in cases.items()}
    check(r["consistent"]["branch"] == "reproduced" and r["consistent"]["claim"] == "consistent with the published result"
          and r["consistent"]["equivalent"], "mean 0.885: Reproduced, 'consistent', equivalence allowed")
    check(r["significantly below, within"]["branch"] == "reproduced"
          and r["significantly below, within"]["claim"].startswith("within the pre-registered tolerance but significantly "
                                                                    "below the published value (p = ")
          and not r["significantly below, within"]["equivalent"],
          f"mean 0.8815 with a small SD: Reproduced, '{r['significantly below, within']['claim']}', no equivalence")
    check(r["below"]["branch"] == "below" and r["below"]["decision"].startswith("Below 0.881"), "mean 0.8792: Below")
    check(r["above"]["branch"] == "above" and r["above"]["decision"].startswith("Above 0.889"), "mean 0.8904: Above")
    check(branch(0.881) == "reproduced" and branch(0.889) == "reproduced" and branch(0.8809999) == "below"
          and branch(0.8890001) == "above", "bounds 0.881 and 0.889 included, values just outside excluded")
    w_wide = welch_vs_published([0.877, 0.891, 0.880, 0.889, 0.884])  # within, p >= 0.05, but a wide 90% CI
    ww = wording(w_wide)
    check(ww["branch"] == "reproduced" and ww["claim"] == "consistent with the published result"
          and not ww["equivalent"] and (w_wide["ci90"][0] < -TOL or w_wide["ci90"][1] > TOL),
          f"mean {w_wide['mean']:.4f}, SD {w_wide['sd']:.4f}: 'consistent' but 90% CI [{w_wide['ci90'][0]:+.4f}, "
          f"{w_wide['ci90'][1]:+.4f}] -> no equivalence claim")
    # 3. sensitivity
    five = [0.889, 0.888, 0.880, 0.8805, 0.8795]
    s = sensitivity(welch_vs_published(five), welch_vs_published(five[2:]))
    check(s["text"] == "within tolerance with all five seeds, not with the three run after the decision",
          f"five-seed mean {np.mean(five):.4f} within, seeds 3-5 {np.mean(five[2:]):.4f} not: '{s['text']}'")
    # 4. spread
    wide = [0.878, 0.884, 0.890, 0.876, 0.888]  # SD 0.0061 > 0.002 x sqrt(F(4, 4) 95th percentile 6.39) = 0.0051
    big, small = spread(wide), spread([0.884, 0.886, 0.885, 0.883, 0.887])
    sd_big = float(np.std(wide, ddof=1))
    check(big["text"] == "larger spread than published" and big["p_one_sided"] < 0.05 and
          abs(big["p_one_sided"] - stats.f.sf(sd_big ** 2 / 0.002 ** 2, 4, 4)) < 1e-12,
          f"SD {big['sd']:.4f}: F {big['F']:.2f}, p {big['p_one_sided']:.4f} -> '{big['text']}'")
    check(small["text"] == "not distinguishable with 5 seeds" and small["sd_ci95"][0] < small["sd"] < small["sd_ci95"][1],
          f"SD {small['sd']:.4f}: p {small['p_one_sided']:.3f} -> '{small['text']}', CI [{small['sd_ci95'][0]:.4f}, "
          f"{small['sd_ci95'][1]:.4f}]")
    # 5. files: a complete synthetic project, then broken ones
    # made-up round numbers, not results
    aucs, vals, eps = [0.8800, 0.8860, 0.8830, 0.8840, 0.8850], [0.8790, 0.8850, 0.8820, 0.8830, 0.8840], [900, 890, 880, 870, 860]
    with tempfile.TemporaryDirectory() as td:
        root = _fake_project(Path(td), aucs, vals, eps)
        test, val, info = load_inputs(root)
        rr = readout(test, val)
        check(not info["flags"] and info["ledger_test_accesses"] == 9, f"complete synthetic project (E001's 4 + 5 "
              f"accesses): no flags {info['flags'] or ''}")
        check(abs(rr["five_seed"]["mean"] - np.mean(aucs)) < 1e-12 and
              all(abs(p["test_minus_val"] - (a - v)) < 1e-12 for p, a, v in zip(rr["per_seed"], aucs, vals)),
              f"mean {rr['five_seed']['mean']:.5f} and test - val per seed from the files")
        print("\n    SYNTHETIC NUMBERS (selftest), NOT A RESULT\n" + "\n".join("    | " + x for x in report(rr, info).splitlines()) + "\n")
        (root / "runs" / RUNS["s4"] / "eval/test.json").unlink()
        try:
            load_inputs(root)
            check(False, "a missing eval/test.json must raise")
        except ReadoutError as e:
            check("21642f2c1e-s4" in str(e), f"missing eval/test.json raises: {e}")
    with tempfile.TemporaryDirectory() as td:
        root = _fake_project(Path(td), aucs, vals, eps)
        p = root / "runs" / RUNS["s2"] / "eval/test.json"
        p.write_text(json.dumps({**json.loads(p.read_text()), "checkpoint": "best"}))
        try:
            load_inputs(root)
            check(False, "a non-final checkpoint must raise")
        except ReadoutError as e:
            check("checkpoint 'best'" in str(e), f"non-final checkpoint raises: {e}")
    with tempfile.TemporaryDirectory() as td:
        root = _fake_project(Path(td), aucs, vals, eps)
        p = root / "runs" / RUNS["s3"] / "eval/test.json"
        p.write_text(json.dumps({**json.loads(p.read_text()), "epoch": 200}))
        try:
            load_inputs(root)
            check(False, "an epoch mismatch must raise")
        except ReadoutError as e:
            check("epochs differ" in str(e), f"epoch mismatch raises: {e}")
    with tempfile.TemporaryDirectory() as td:
        root = _fake_project(Path(td), aucs, vals, eps)
        led = root / "memory/experiments/test_ledger.jsonl"
        led.write_text(led.read_text() + json.dumps({"run_id": RUNS["s1"], "split": "test", "checkpoint": "final",
                                                     "reason": "again", "metrics": {"auc": 0.8811}}) + "\n")
        (root / "runs" / RUNS["s5"] / "eval/test@ema20.json").write_text("{}")
        _, _, info = load_inputs(root)
        check(any("2 test accesses" in f for f in info["flags"]) and any("test@ema20.json" in f for f in info["flags"])
              and any("10 test accesses" in f for f in info["flags"]),
              f"a second access, the ledger total and a non-final test file are flagged ({len(info['flags'])} flags)")
    with tempfile.TemporaryDirectory() as td:
        root = _fake_project(Path(td), aucs, vals, eps)
        led = root / "memory/experiments/test_ledger.jsonl"
        led.write_text(led.read_text() + json.dumps({"at": "y", "run_id": NOT_EVALUATED[0], "split": "test",
                                                     "checkpoint": "final", "reason": "E003 stage 1",
                                                     "metrics": {"auc": 0.865}}) + "\n")
        (root / "runs" / NOT_EVALUATED[0] / "eval").mkdir(parents=True)
        (root / "runs" / NOT_EVALUATED[0] / "eval" / "test.json").write_text("{}")
        _, _, info = load_inputs(root)
        check(any("outside E001 and the five registered runs" in f and NOT_EVALUATED[0] in f for f in info["flags"])
              and any(f.startswith(NOT_EVALUATED[0]) and "test files exist" in f for f in info["flags"]),
              f"a test access and a test file of an epoch-200 stage run are flagged ({len(info['flags'])} flags)")
    # 6. the disclosures are the registered text, verbatim
    try:
        reg = registered_disclosures()
        norm = lambda x: " ".join(x.split())
        check(len(reg) == len(DISCLOSE) and all(norm(a) == norm(b) for a, b in zip(reg, DISCLOSE)),
              f"the {len(DISCLOSE)} disclosures equal the registered text in {REGISTERED_AT}:{RECORD}")
    except Exception as e:  # git missing or the commit unavailable
        check(False, f"could not read the registered disclosures from git: {e}")
    check("torch" not in sys.modules and "higgs.evaluate" not in sys.modules, "neither torch nor higgs.evaluate loaded")
    print(f"selftest {'PASSED' if ok else 'FAILED'}")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--selftest", action="store_true", help="run on synthetic numbers only (reads no run directory)")
    ap.add_argument("--json", help="also write the readout to this file")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    try:
        test, val, info = load_inputs(ROOT)
    except ReadoutError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    r = readout(test, val)
    print(report(r, info))
    if args.json:
        Path(args.json).write_text(json.dumps({"readout": r, "info": info, "reason": REASON}, indent=1, default=float) + "\n")
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

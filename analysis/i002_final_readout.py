"""E022, the final model of I002 (queue q011): the registered validation readout (rules 1-4) and test readout.
Written with the registration on 2026-12-15, before any run of seeds 4-8 existed, and checked on fake run
directories (--selftest; tests/test_i002_final_readout.py).

    python analysis/i002_final_readout.py --validation [--threads 3] [--json OUT]  # rules 1-4, before any test look
    python analysis/i002_final_readout.py [--json OUT]    # the test readout: only after the registered evaluation
    python analysis/i002_final_readout.py --selftest      # fake runs in a temporary directory; reads no run

It computes what the E022 record registers (memory/experiments/E022-final-model-of-i002-weight-decay-2e-2-at.md,
"Decision rules" and "Test part"); --selftest checks that the record still words the rules as REGISTERED_PHRASES
quotes them, and that the two test reasons and the disclosures below are the record's, verbatim.

  --validation: per seed, the final weights (eval/val.json, epoch 120) and the 1-epoch EMA kept at its best val AUC
     (eval/val@ema1_best.json, written after the queue by `python -m higgs.evaluate <the five runs> --split val
     --checkpoint ema1_best`). Rule 1, the issue metric against E011's three seeds; rule 2, Welch's t of the five
     final val BCEs against E014's three (the same test on the val AUC beside it); rule 3, removal or delay read on
     the 1-epoch EMA (auc_ema1 and loss_ema1 of every epoch in metrics.jsonl; final: eval/val@ema1.json), with E019's
     rule on the live weights as a secondary result; rule 4, the checkpoint kept, with the optimism of the kept EMA's
     val AUC; I002's status. Reported beside them: the live weights' peak and lowest readings, the EMAs at epoch 120
     and at their best (summary.json ema.best), the isotonic-recalibrated val BCE and the fixed-weight training BCE
     and gap of checkpoints/last.pt and ema1_best.pt (500,000 training rows drawn with numpy's default_rng(20261213),
     network in eval mode, on the CPU), the five-seed means against E019's three, and the rule-4 checkpoint against
     E003's DN on validation. It reads no test file.
  default (test): rule 4 recomputed from the same validation files; the chosen checkpoint's five test files
     (eval/test.json at epoch 120, or eval/test@ema1_best.json at the kept epoch); per seed the test AUC with its
     DeLong 95% CI (labmind.stats.auc_ci, recomputed from the stored scores), the val AUC of the same checkpoint and
     test - val; Welch's t against E003's five test AUCs (the test rule); Table 1 as descriptive; the one-sample t
     against 0.893 with the binding wording; objective 2; the hygiene flags; the disclosures, the test history as the
     ledger records it, and the active hours per seed. It imports neither torch nor higgs.evaluate.

Exit codes: 0 readout printed; 2 inputs missing or inconsistent, nothing computed (ReadoutError); 3 no verdict (a
failed or diverged run, or final weights or a kept EMA with one score for every validation row or a val AUC of
0.5000): the experiment has no verdict and no test evaluation (E022, "No verdict").

Where the words leave room, they are read as follows (decided with this script, before any run of seeds 4-8):
  - "Within", "at least" and "no lower than" include their bound; "below", "exceeds", "more than", "lower" and
    "higher" exclude it. The rules use unrounded values; the numbers in parentheses in the record are those values
    rounded. The comparators are read from their runs, E011 (runs/i002-control/427d380b5e-s1..s3), E014
    (runs/i002-wd2e-2/87a97516e5-s1..s3), E019 (runs/i002-wd2e-2-120ep/e436bf34ef-s1..s3; its best 1-epoch EMA
    readout from metrics.jsonl) and E003 (runs/baldi2014-dn-all-published/21642f2c1e-s1..s5; eval/val.json, and in
    the test mode only eval/test.json), and the readout stops with an error unless they round to the values the
    record states (STATED).
  - A failed or diverged run gives no verdict whatever the other runs; a run not completed (running, interrupted, or
    no run directory) stops the readout with an error. "One score for every validation row (val AUC 0.5000)": the
    stored scores (eval/val_scores.npz for the final weights, eval/val@ema1_best_scores.npz for the kept EMA) take a
    single value, or the val AUC is 0.5000 at four decimals; either one gives no verdict. One score with a val AUC
    other than 0.5 means inconsistent files and stops the readout with an error.
  - Rule 3 and the secondary rule: peaks are the first epoch with the highest val AUC, lowest values the first epoch
    with the lowest val BCE. Rule 4 compares the AUC of eval/val@ema1_best.json with that of eval/val.json.
  - Optimism: numpy.polynomial.Polynomial.fit (least squares, degree 4) on auc_ema1 of epochs 61-120, its maximum on
    the grid 61.00, 61.01, ..., 120.00; the raw maximum is the highest auc_ema1 over epochs 1-120.
  - "The five-seed means against E019's three": the final val BCE, the final val AUC and the 1-epoch EMA's best val
    AUC (E019: its best among its 63-74 readouts, the post hoc reading the record quotes); the shrinkage is E022's
    mean minus E019's.
  - Test mode: a test file of the checkpoint rule 4 did not choose stops the readout with an error; any other test
    file in the five runs is flagged, as the record lists it among the checks that flag. The ledger is expected to
    hold 14 test accesses, or 19 when E004's registered evaluation (one access per E004 run, checkpoint final, E004's
    reason) is in it; the test history names the accesses before E022's first one, in the ledger's order, and says
    so if E004's evaluation came after. Objective 2 compares with E004 only when E004's five eval/test.json
    (checkpoint final) and their five registered ledger entries exist; an incomplete E004 evaluation is flagged and
    the claim waits.
  - Table 1: Welch's t from the published mean and SD, 0.885 +- 0.002 with n = 5, as analysis/e003_test_readout.py.

CPU only, with the thread count limited (--threads). Checkpoints are only read; it writes nothing into run
directories. --validation never reads a test file (it lists their names to flag them); the test mode reads only the
five registered test files and their scores, E003's and E004's eval/test.json, and the test ledger.
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
import io
import json
import math
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RECORD_ID = "E022-final-model-of-i002-weight-decay-2e-2-at"
RECORD = f"memory/experiments/{RECORD_ID}.md"
CONFIG = "configs/modern/i002_final.yaml"
QUEUE = "queue/q011-i002-final.yaml"
EXPERIMENT = "i002-final"
HASH = "e436bf34ef"  # labmind.config.config_hash of CONFIG: E019's training hash (--selftest recomputes it)
SEEDS = (4, 5, 6, 7, 8)
RUNS = {s: f"{EXPERIMENT}/{HASH}-s{s}" for s in SEEDS}
EPOCHS = 120
N_VAL = 500_000
FINAL, KEPT = "final", "ema1_best"
STOP_STATES = ("failed", "diverged")
KEPT_TOL = 1e-5  # eval/val@ema1_best.json against summary.json and that epoch's auc_ema1, loss_ema1 (Readouts)
EMA_FINAL_TOL = 1e-6  # eval/val@ema1.json against the epoch-120 readout
LOG_TOL = 1e-9  # eval/val.json against the epoch-120 'eval' record (as the screen readout)
SAME_TOL = 1e-12  # summary.json's ema.best.ema1 against metrics.jsonl: the same floats
ALPHA = 0.05
SEED_BCE_TOL, SEED_AUC_TOL = 0.002, 0.0005  # rule 3 (and E019's rule): removal if every seed is within these
MEAN_BCE_LIMIT, MEAN_AUC_LIMIT = 0.005, 0.001  # rule 3: delay if a five-seed mean exceeds one of these
SEED_GAIN, MEAN_GAIN = 0.001, 0.002  # rule 4: kept EMA - final val AUC, at least in every seed, more than on the mean
FIT_EPOCHS, FIT_DEGREE = (61, 120), 4  # rule 4's optimism: quartic least squares on epochs 61-120, 0.01-epoch grid
TABLE1 = (0.885, 0.002, 5)  # Table 1 DN/complete: mean, SD over five initializations (card arxiv:1402.4735)
SUPPL3 = 0.893  # Suppl. Table 3, "DN 6 layers", complete: one value, no stated spread or run count

E001_RUNS = {s: f"baldi2014-dn-all-200/e5ba492053-s{s}" for s in (1, 2)}
E003_RUNS = {s: f"baldi2014-dn-all-published/21642f2c1e-s{s}" for s in (1, 2, 3, 4, 5)}
E004_RUNS = {s: f"baldi2014-dn6-all-published/0e71ceec0f-s{s}" for s in (1, 2, 3, 4, 5)}
E011_RUNS = {s: f"i002-control/427d380b5e-s{s}" for s in (1, 2, 3)}
E014_RUNS = {s: f"i002-wd2e-2/87a97516e5-s{s}" for s in (1, 2, 3)}
E019_RUNS = {s: f"i002-wd2e-2-120ep/e436bf34ef-s{s}" for s in (1, 2, 3)}
COMPARATORS = {"E011": E011_RUNS, "E014": E014_RUNS, "E019": E019_RUNS, "E003": E003_RUNS}
# The registered reasons of the earlier test accesses (as analysis/e004_test_readout.py has them; --selftest compares)
E001_REASON = "E001: reproduction of Table 1 DN/complete"
E003_REASON = ("E003 (I001 final model): pre-registered 5-seed test evaluation of the paper-protocol DN trained to the "
               "published length against Table 1 DN/complete (0.885 +- 0.002)")
E004_REASON = ("E004: pre-registered 5-seed test evaluation of the 6-layer DN under the authors' 2014 stopping rule "
               "against Suppl. Table 3 DN 6 layers/complete (0.893)")
EXPECTED_ACCESSES = {False: 14, True: 19}  # E001 4, E003 5, these 5; and E004's 5 if its evaluation is in the ledger

# E022, Test part: the reason of each branch of rule 4, verbatim (--selftest compares them with the record)
REASONS = {
    KEPT: ("E022 (I002 final model): pre-registered 5-seed test evaluation of the 1-epoch weight EMA at its best "
           "validation AUC (checkpoint ema1_best), weight decay 2e-2 at 120 epochs, against E003's DN"),
    FINAL: ("E022 (I002 final model): pre-registered 5-seed test evaluation of the final weights (epoch 120), weight "
            "decay 2e-2 at 120 epochs, against E003's DN"),
}
# E022, Test part, "Disclosed with the result:", verbatim and in the record's order (--selftest compares them)
DISCLOSE_CHECKPOINT = {
    KEPT: ("Checkpoint, if rule 4 keeps the EMA: the final model is the 1-epoch weight EMA kept at its best validation "
           "AUC (checkpoint ema1_best), a weight average within one run selected on validation, not an ensemble; "
           "E003's DN and the paper's networks are evaluated at their final weights, and on E003's DN the same readout "
           "adds 0.00005-0.00009 to the val AUC."),
    FINAL: ("Checkpoint, if rule 4 keeps the final weights: the final model is the final weights at epoch 120 "
            "(checkpoint final), as for E003's DN and the paper's networks."),
}
DISCLOSE_OTHER = [
    ("Compute: 1,065,985 parameters against 279,901 for E003's DN and 370,201 for the \"DN 6 layers\" of Suppl. Table "
     "3 (five hidden layers of 300 in our count); 120 epochs at batch 1024 against 843-893 epochs at batch 100 for "
     "E003, whose active hours per seed were 12.6-17.9, epochs 1-200 included; the EMA readouts at every epoch add "
     "about 1-2% to a run."),
    ("Selection: E019's configuration was chosen on seeds 1-3 in two rounds (the I002 screen, seven fixes against a "
     "control, then its confirmation of four arms); seeds 4-8 chose nothing but the checkpoint, by rule 4 on "
     "validation, before the test look."),
    ("Post hoc: rule 3 on the EMA and the EMA checkpoint of rule 4 were added after a post hoc reading of the EMA that "
     "E019 logged on seeds 1-3."),
    "Suppl. Table 3 gives no spread or run count for 0.893; it is treated as exact.",
]
DISCLOSE = [DISCLOSE_CHECKPOINT[KEPT], DISCLOSE_CHECKPOINT[FINAL], *DISCLOSE_OTHER]
# The record's wording of what this code implements; --selftest checks that the record still says it
REGISTERED_PHRASES = [
    "must match `summary.json` and that epoch's `auc_ema1` and `loss_ema1` to 1e-5; the readout stops with an error "
    "otherwise. The EMA-1 at epoch 120 is `eval/val@ema1.json`.",
    "a run that fails or diverges, or whose final weights or kept EMA give one score for every validation row or a "
    "val AUC of 0.5000 at four decimals, leaves the experiment without a verdict and without a test evaluation",
    "Supported if the five-seed mean final-weights val BCE is below E011's mean (0.46016) by more than twice E011's "
    "seed SD (below 0.44739), each of the five seeds lies below E011's lowest seed (0.45469), and the five-seed mean "
    "final-weights val AUC is no lower than E011's mean minus one seed SD (0.87100); refuted if the mean val BCE is "
    "not below 0.46016; inconclusive otherwise.",
    "Welch's t-test, two-sided, of the five final-weights val BCEs against E014's three (0.42635, 0.42537, 0.42698). "
    "\"120 epochs confirmed\" if this experiment's mean is lower with p < 0.05, \"reversed\" if higher with p < 0.05, "
    "\"not detectable with these seeds\" otherwise; the difference with its 95% CI either way. The same test on the "
    "final-weights val AUC is reported beside it, not decisive.",
    "Per seed: the EMA's peak is the first epoch with the highest EMA-1 val AUC over epochs 1-120, its lowest the "
    "lowest EMA-1 val BCE over epochs 1-120, its final value the EMA-1 at epoch 120 (`eval/val@ema1.json`, which must "
    "equal the epoch-120 readout). Removal if in all five seeds the final EMA-1 val BCE is within 0.002 of its lowest "
    "and the final EMA-1 val AUC within 0.0005 of its peak; delay if the five-seed mean of final minus lowest EMA-1 "
    "val BCE exceeds 0.005, or the mean of peak minus final EMA-1 val AUC exceeds 0.001; inconclusive otherwise "
    "(E019's thresholds).",
    "(removal if in all five seeds the final-weights val BCE is within 0.002 of the run's lowest per-epoch val BCE and "
    "the final-weights val AUC within 0.0005 of the run's peak val AUC; delay if the five-seed mean of final minus "
    "lowest val BCE exceeds 0.005 or the mean of peak minus final val AUC exceeds 0.001; inconclusive otherwise).",
    "The kept EMA (`ema1_best`) is the final model if its val AUC exceeds the final weights' by at least 0.001 in "
    "every seed and by more than 0.002 on the five-seed mean; otherwise the final weights are. Only `ema1_best` and "
    "`final` are candidates",
    "its optimism is reported per seed as the raw maximum minus the maximum, on a 0.01-epoch grid over [61, 120], of "
    "a least-squares quartic fit to the EMA-1 val AUC of epochs 61-120",
    "resolved if rule 1 is supported and rule 3 finds removal; mitigated if rule 1 is supported and rule 3 finds delay "
    "or is inconclusive",
    "still investigating if rule 1 is refuted or inconclusive",
    "Welch's t-test, two-sided, of the five test AUCs against E003's five. \"Above E003's DN on test\" if the "
    "difference is positive with p < 0.05, \"below\" if negative with p < 0.05, \"no difference detectable with five "
    "seeds\" otherwise; the difference with its 95% CI either way.",
    "Table 1 DN/complete, 0.885 ± 0.002 over five initializations: Welch's t, as in E003, descriptive.",
    "the one-sample t of the five test AUCs against 0.893 (df 4), its two-sided p and the 95% CI of the difference. "
    "Binding wording: \"above 0.893\" only if the five-seed mean exceeds 0.893 with p < 0.05; \"below 0.893\" if it "
    "is below with p < 0.05; otherwise \"not distinguishable from 0.893\".",
    "is claimed only if the five-seed mean is above 0.893 with p < 0.05, it is above our own five-seed measurement of "
    "that network (E004's test AUCs, Welch's t two-sided p < 0.05) once E004's registered evaluation exists (until "
    "then the claim waits), and the rigor review accepts it.",
    "Per seed, descriptive: the test AUC with its DeLong 95% CI, the val AUC of the same checkpoint, and test minus "
    "val.",
    "each run has exactly one test access in the ledger, with the checkpoint rule 4 chose and that branch's reason, "
    "whose AUC equals the test file (`eval/test.json` for `final`, `eval/test@ema1_best.json` for `ema1_best`); the "
    "readout stops with an error on a test file of the other checkpoint; no run holds any other test file; the five "
    "test files report the same rows; the ledger holds 14 test accesses (E001 4, E003 5, these 5), or 19 once E004's "
    "registered evaluation is in the ledger too, before or after this one, and none outside E001's 4, E003's 5, "
    "E004's 5 registered runs and these 5; no "
    "other run in the experiment's folder holds a test file. The readout's test-history disclosure names the accesses "
    "before this one as it finds them in the ledger.",
]
# The record's numbers for the comparators, at the record's precision; the readout recomputes them from the runs
STATED: dict[str, Any] = {
    "E011 val BCE": ("0.45860", "0.45469", "0.46718"),  # Rule 1
    "E011 val BCE mean": "0.46016", "E011 val BCE mean - 2 SD": "0.44739", "E011 lowest val BCE": "0.45469",
    "E011 val AUC mean - SD": "0.87100",
    "E011 val BCE SD": "0.00638", "E011 val AUC mean": "0.87137", "E011 val AUC SD": "0.00037",  # Hypothesis
    "E014 val BCE": ("0.42635", "0.42537", "0.42698"),  # Rule 2
    "E014 val BCE mean": "0.42623", "E014 val BCE SD": "0.00081", "E014 val AUC mean": "0.88374",  # Hypothesis
    "E014 val AUC SD": "0.00038",
    "E019 val BCE mean": "0.42072", "E019 val BCE SD": "0.00327", "E019 val AUC mean": "0.88875",  # Hypothesis
    "E019 val AUC SD": "0.00183",
    "E019 EMA-1 best epoch": (88, 86, 85), "E019 EMA-1 best val AUC": ("0.89125", "0.89449", "0.89478"),
    "E019 EMA-1 best val AUC mean": "0.89351", "E019 EMA-1 best val AUC SD": "0.00196",
    "E003 val AUC mean": "0.88307", "E003 val AUC SD": "0.00178", "E003 val BCE mean": "0.42595",  # Reported beside
    "E003 val BCE SD": "0.00294",
    "E003 test AUC": ("0.8810", "0.8864", "0.8835", "0.8837", "0.8836"),  # Test rule (test mode only)
}


class ReadoutError(RuntimeError):
    """Inputs missing or inconsistent: nothing is computed (exit code 2)."""


class NoVerdict(RuntimeError):
    """E022's no-verdict case (exit code 3): no verdict and no test evaluation."""

    def __init__(self, reasons: list[str]):
        super().__init__("; ".join(reasons))
        self.reasons = reasons


def _screen_readout():
    """analysis/i002_screen_readout.py, whose data and checkpoint helpers the validation readout reuses."""
    name = "i002_screen_readout"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().with_name(f"{name}.py"))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod  # its dataclass looks the module up while the class is built
        spec.loader.exec_module(mod)
    return sys.modules[name]


def norm(text: Any) -> str:
    return " ".join(str(text).split())


# ---------------------------------------------------------------- statistics (pure functions)
def mean_sd(values) -> tuple[float, float]:
    """Mean and sample SD (ddof 1) in float64."""
    v = np.asarray(values, dtype=np.float64)
    return float(v.mean()), float(v.std(ddof=1))


def welch_from_stats(m1: float, s1: float, n1: int, m2: float, s2: float, n2: int) -> dict[str, Any]:
    """Welch's t of m1 - m2 from means, sample SDs and counts: Welch-Satterthwaite df, two-sided p, 95% CI."""
    v1, v2 = s1 * s1 / n1, s2 * s2 / n2
    se = math.sqrt(v1 + v2)
    diff = m1 - m2
    if se > 0:
        df = (v1 + v2) ** 2 / (v1 * v1 / (n1 - 1) + v2 * v2 / (n2 - 1))
        t = diff / se
        p = float(min(1.0, 2.0 * stats.t.sf(abs(t), df)))
        q = float(stats.t.ppf(1.0 - ALPHA / 2, df))
    else:  # no spread in either group: no t statistic
        df, q = float(n1 + n2 - 2), 0.0
        t, p = (math.copysign(math.inf, diff), 0.0) if diff else (0.0, 1.0)
    return {"n": [n1, n2], "mean": [m1, m2], "sd": [s1, s2], "diff": diff, "se": se, "t": t, "df": df, "p": p,
            "ci95": [diff - q * se, diff + q * se]}


def welch(a, b) -> dict[str, Any]:
    """Welch's t of mean(a) - mean(b), two-sided, from two samples."""
    ma, sa = mean_sd(a)
    mb, sb = mean_sd(b)
    return welch_from_stats(ma, sa, len(a), mb, sb, len(b))


def one_sample(values, mu: float) -> dict[str, Any]:
    """One-sample t of mean(values) - mu (df n - 1): two-sided p, 95% CI of the difference."""
    v = np.asarray(values, dtype=np.float64)
    n = len(v)
    m, s = float(v.mean()), float(v.std(ddof=1))
    se, diff, df = s / math.sqrt(n), m - mu, n - 1
    if se > 0:
        t = diff / se
        p = float(min(1.0, 2.0 * stats.t.sf(abs(t), df)))
    else:
        t, p = (math.copysign(math.inf, diff), 0.0) if diff else (0.0, 1.0)
    q = float(stats.t.ppf(1.0 - ALPHA / 2, df))
    return {"n": n, "mean": m, "sd": s, "diff": diff, "se": se, "t": t, "df": df, "p": p,
            "ci95": [diff - q * se, diff + q * se]}


def direction(test: dict) -> int:
    """+1 if the difference is positive with two-sided p < 0.05, -1 if negative with p < 0.05, else 0."""
    if test["p"] < ALPHA and test["diff"] != 0:
        return 1 if test["diff"] > 0 else -1
    return 0


# ---------------------------------------------------------------- the rules (pure functions, values ordered by seed)
def _five(*arrays) -> list[np.ndarray]:
    out = [np.asarray(a, dtype=np.float64) for a in arrays]
    if any(len(a) != len(SEEDS) for a in out):
        raise ValueError("the rule needs one value per seed (five)")
    return out


def rule1(bce, auc, ref_bce, ref_auc) -> dict[str, Any]:
    """Rule 1: E011's common rule, read unpaired against E011's three seeds."""
    b, a = _five(bce, auc)
    rm, rs = mean_sd(ref_bce)
    am, asd = mean_sd(ref_auc)
    lowest = float(np.min(ref_bce))
    threshold, floor = rm - 2.0 * rs, am - asd
    mb, ma = float(b.mean()), float(a.mean())
    cond = {"mean below E011's mean - 2 SD": mb < threshold, "every seed below E011's lowest": bool(np.all(b < lowest)),
            "mean val AUC no lower than E011's mean - SD": ma >= floor}
    verdict = "supported" if all(cond.values()) else ("refuted" if not mb < rm else "inconclusive")
    return {"verdict": verdict, "conditions": cond, "mean_bce": mb, "sd_bce": float(b.std(ddof=1)), "mean_auc": ma,
            "e011_bce_mean": rm, "e011_bce_sd": rs, "threshold": threshold, "e011_lowest": lowest,
            "e011_auc_mean": am, "e011_auc_sd": asd, "auc_floor": floor, "seed_bce": b.tolist()}


def rule2(bce, auc, ref_bce, ref_auc) -> dict[str, Any]:
    """Rule 2: Welch's t (two-sided) of the five final val BCEs against E014's three; the AUC beside it."""
    b, a = _five(bce, auc)
    w = welch(b, ref_bce)
    verdict = {-1: "120 epochs confirmed", 1: "reversed", 0: "not detectable with these seeds"}[direction(w)]
    return {"verdict": verdict, "bce": w, "auc": welch(a, ref_auc)}


def decline_rule(final_bce, lowest_bce, final_auc, peak_auc) -> dict[str, Any]:
    """Rule 3 (on the 1-epoch EMA) and E019's rule on the live weights, five seeds: removal, delay or inconclusive."""
    fb, lb, fa, pa = _five(final_bce, lowest_bce, final_auc, peak_auc)
    d_bce, d_auc = fb - lb, pa - fa  # >= 0: the lowest and the peak include epoch 120
    bce_ok, auc_ok = bool(np.all(d_bce <= SEED_BCE_TOL)), bool(np.all(d_auc <= SEED_AUC_TOL))
    m_bce, m_auc = float(d_bce.mean()), float(d_auc.mean())
    bce_over, auc_over = m_bce > MEAN_BCE_LIMIT, m_auc > MEAN_AUC_LIMIT
    verdict = "removal" if bce_ok and auc_ok else ("delay" if bce_over or auc_over else "inconclusive")
    return {"verdict": verdict, "bce_final_minus_lowest": d_bce.tolist(), "auc_peak_minus_final": d_auc.tolist(),
            "mean_bce_final_minus_lowest": m_bce, "mean_auc_peak_minus_final": m_auc,
            "conditions": {"every seed BCE within 0.002": bce_ok, "every seed AUC within 0.0005": auc_ok,
                           "mean BCE difference > 0.005": bce_over, "mean AUC difference > 0.001": auc_over}}


def rule4(kept_auc, final_auc) -> dict[str, Any]:
    """Rule 4: the kept EMA if its val AUC exceeds the final weights' by at least 0.001 in every seed and by more than
    0.002 on the five-seed mean; otherwise the final weights."""
    k, f = _five(kept_auc, final_auc)
    gain = k - f
    every, mean = bool(np.all(gain >= SEED_GAIN)), float(gain.mean())
    choice = KEPT if every and mean > MEAN_GAIN else FINAL
    return {"choice": choice, "gain": gain.tolist(), "mean_gain": mean,
            "conditions": {"every seed >= 0.001": every, "mean > 0.002": mean > MEAN_GAIN}}


def i002_status(rule1_verdict: str, rule3_verdict: str) -> str:
    if rule1_verdict != "supported":
        return "still investigating"
    return "resolved" if rule3_verdict == "removal" else "mitigated"


def optimism(epochs, aucs) -> dict[str, Any]:
    """The raw maximum of the EMA-1 val AUC minus the maximum of a least-squares quartic fit to epochs 61-120, on a
    0.01-epoch grid over [61, 120]."""
    e, a = np.asarray(epochs, dtype=np.float64), np.asarray(aucs, dtype=np.float64)
    lo, hi = FIT_EPOCHS
    win = (e >= lo) & (e <= hi)
    fit = np.polynomial.Polynomial.fit(e[win], a[win], FIT_DEGREE)
    grid = np.arange(lo * 100, hi * 100 + 1) / 100.0
    values = fit(grid)
    i = int(values.argmax())
    raw = float(a.max())
    return {"raw_max": raw, "fit_max": float(values[i]), "fit_max_epoch": float(grid[i]),
            "optimism": raw - float(values[i]), "points": int(win.sum())}


# ---------------------------------------------------------------- inputs
def _read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def _val_evals(d: Path) -> list[dict]:
    """The validation 'eval' records of metrics.jsonl, one per epoch (the last if a resume logged an epoch twice)."""
    rows = [json.loads(line) for line in (d / "metrics.jsonl").read_text().splitlines() if line.strip()]
    by_epoch = {r["epoch"]: r for r in rows if r.get("kind") == "eval" and r.get("split", "val") == "val"}
    return [by_epoch[e] for e in sorted(by_epoch)]


def _span(epochs: list[int]) -> str:
    return "none" if not epochs else f"{len(epochs)} records, epochs {epochs[0]}-{epochs[-1]}"


def expected_config() -> dict[str, Any]:
    """What each run's config.yaml must hold (dotted keys; None: absent): configs/modern/i002_final.yaml."""
    return {"data.protocol": "paper", "data.features": "all", "data.train_limit": None, "data.val_limit": None,
            "model.widths": [512] * 5, "model.activation": "silu", "model.dropout": 0.0, "optim.name": "adamw",
            "optim.lr": 4.0e-3, "optim.weight_decay": 2.0e-2, "train.batch_size": 1024, "train.max_epochs": EPOCHS,
            "train.early_stopping.min_epochs": EPOCHS, "train.select": "final", "train.final_test": False,
            "train.ema_windows_epochs": [1, 5], "train.augment.symmetry": None, "train.augment.cutout": None,
            "runtime.ema_eval_every_epochs": 1, "runtime.ema_keep_best": True}


def locate(runs_dir: Path, seed: int) -> Path | None:
    """runs/i002-final/*-s<seed>: exactly one, the queued configuration; None if there is none yet."""
    found = sorted(p for p in (runs_dir / EXPERIMENT).glob(f"*-s{seed}") if p.is_dir())
    if len(found) > 1:
        raise ReadoutError(f"seed {seed}: {len(found)} run directories, exactly one is required: "
                           + ", ".join(f"{EXPERIMENT}/{p.name}" for p in found))
    if not found:
        return None
    if found[0].name != f"{HASH}-s{seed}":
        raise ReadoutError(f"seed {seed}: run {EXPERIMENT}/{found[0].name} is not the queued configuration "
                           f"({RUNS[seed]}, {QUEUE})")
    return found[0]


def _state(d: Path | None) -> str:
    if d is None:
        return "pending (no run directory)"
    return (_read_json(d / "status.json") if (d / "status.json").is_file() else {}).get("state", "unknown")


def _no_score(path: Path, auc: float, what: str, whose: str, problems: list[str]) -> str | None:
    """E022's no-verdict reason for one checkpoint, or None: its stored validation scores take one value, or its val
    AUC is 0.5000 at four decimals. Constant scores with a val AUC other than 0.5 are inconsistent files (problems)."""
    with np.load(path) as z:
        s = np.asarray(z["score"])
    if s.shape != (N_VAL,):
        problems.append(f"{path.name} holds {s.shape} scores, not ({N_VAL},)")
        return None
    if s.min() == s.max():
        if auc != 0.5:
            problems.append(f"{path.name}: one score for every validation row, but val AUC {auc!r}")
        return f"the {what} one score for every validation row (val AUC 0.5000)"
    if format(auc, ".4f") == "0.5000":
        return f"the {whose} val AUC is {auc:.6f}, 0.5000 at four decimals ({len(np.unique(s)):,} distinct scores)"
    return None


def _first_extreme(epochs: list[int], values: np.ndarray, highest: bool) -> tuple[int, float]:
    i = int(values.argmax() if highest else values.argmin())  # the first epoch with the extreme value
    return epochs[i], float(values[i])


def read_run(d: Path, seed: int) -> dict[str, Any]:
    """A completed run's registered values, with every check of E022's Readouts; ReadoutError if one fails."""
    from labmind.config import config_hash, get_path, load_yaml

    run_id = RUNS[seed]
    need = ["summary.json", "config.yaml", "metrics.jsonl", "eval/val.json", "eval/val_scores.npz",
            "eval/val@ema1.json", "eval/val@ema5.json", "eval/val@ema1_best.json", "eval/val@ema1_best_scores.npz"]
    missing = [rel for rel in need if not (d / rel).is_file()]
    if missing:
        hint = ""
        if any("ema1_best" in m for m in missing):
            hint = (" (write it first, on the training device: python -m higgs.evaluate "
                    + " ".join(RUNS[s] for s in SEEDS) + f" --split val --checkpoint {KEPT})")
        raise ReadoutError(f"{run_id}: {', '.join(missing)} missing{hint}; nothing was computed")
    summ, val = _read_json(d / "summary.json"), _read_json(d / "eval" / "val.json")
    ema1, ema5 = _read_json(d / "eval" / "val@ema1.json"), _read_json(d / "eval" / "val@ema5.json")
    kept = _read_json(d / "eval" / "val@ema1_best.json")
    cfg = load_yaml(d / "config.yaml") or {}
    problems: list[str] = []
    if summ.get("state", "completed") != "completed" or summ.get("epochs_completed") != EPOCHS:
        problems.append(f"summary.json: state {summ.get('state')!r}, epochs_completed {summ.get('epochs_completed')!r} "
                        f"(registered: completed at epoch {EPOCHS})")
    for key, want in expected_config().items():
        got = get_path(cfg, key)
        if got != want or type(got) is not type(want):
            problems.append(f"config.yaml {key} is {got!r}, not {want!r}")
    if config_hash(cfg) != HASH:
        problems.append(f"config.yaml hashes to {config_hash(cfg)}, not {HASH}")
    if (val.get("checkpoint"), val.get("epoch"), val.get("n")) != (FINAL, EPOCHS, N_VAL):
        problems.append(f"eval/val.json is checkpoint {val.get('checkpoint')!r} at epoch {val.get('epoch')!r} on "
                        f"{val.get('n')!r} rows, not the final weights at epoch {EPOCHS} on {N_VAL:,}")
    evals = _val_evals(d)
    epochs = [int(r["epoch"]) for r in evals]
    if epochs != list(range(1, EPOCHS + 1)):
        problems.append(f"metrics.jsonl has {_span(epochs)}, not one 'eval' record for each epoch 1-{EPOCHS}")
        raise ReadoutError(f"{run_id}: " + "; ".join(problems))

    def finite(r: dict, key: str) -> bool:
        return isinstance(r.get(key), (int, float)) and not isinstance(r.get(key), bool) and math.isfinite(r[key])

    unread = [rel for rel, r in (("eval/val.json", val), ("eval/val@ema1.json", ema1), ("eval/val@ema5.json", ema5),
                                 ("eval/val@ema1_best.json", kept)) if not (finite(r, "auc") and finite(r, "loss"))]
    if unread:
        problems.append(f"no finite val AUC and BCE in {', '.join(unread)}")
    for keys, hint in ((("auc", "loss"), ""), (("auc_ema1", "loss_ema1"),
                                                " (runtime.ema_eval_every_epochs 1 reads every epoch)")):
        lacking = [e for e, r in zip(epochs, evals) if not all(finite(r, k) for k in keys)]
        if lacking:
            problems.append(f"metrics.jsonl has no finite {' and '.join(keys)} at epochs {lacking[:10]}"
                            + (" ..." if len(lacking) > 10 else "") + hint)
    if problems:
        raise ReadoutError(f"{run_id}: " + "; ".join(problems))
    last = evals[-1]
    if abs(last["loss"] - val["loss"]) > LOG_TOL or abs(last["auc"] - val["auc"]) > LOG_TOL:
        problems.append("eval/val.json differs from the epoch-120 'eval' record of metrics.jsonl")
    e_auc = np.array([r["auc_ema1"] for r in evals], dtype=np.float64)
    e_bce = np.array([r["loss_ema1"] for r in evals], dtype=np.float64)
    if (ema1.get("checkpoint"), ema1.get("epoch"), ema1.get("n")) != ("ema1", EPOCHS, N_VAL):
        problems.append(f"eval/val@ema1.json is {ema1.get('checkpoint')!r} at epoch {ema1.get('epoch')!r}, not the "
                        f"1-epoch EMA at epoch {EPOCHS}")
    elif abs(ema1["auc"] - e_auc[-1]) > EMA_FINAL_TOL or abs(ema1["loss"] - e_bce[-1]) > EMA_FINAL_TOL:
        problems.append(f"eval/val@ema1.json (AUC {ema1['auc']!r}, BCE {ema1['loss']!r}) differs from the epoch-120 "
                        f"readout (auc_ema1 {float(e_auc[-1])!r}, loss_ema1 {float(e_bce[-1])!r}) by more than "
                        f"{EMA_FINAL_TOL}")
    if (ema5.get("checkpoint"), ema5.get("epoch")) != ("ema5", EPOCHS):
        problems.append(f"eval/val@ema5.json is {ema5.get('checkpoint')!r} at epoch {ema5.get('epoch')!r}, not the "
                        f"5-epoch EMA at epoch {EPOCHS}")
    peak_epoch, peak_auc = _first_extreme(epochs, e_auc, highest=True)
    best = ((summ.get("ema") or {}).get("best") or {}).get("ema1")
    if not (isinstance(best, dict) and isinstance(best.get("epoch"), int) and finite(best, "auc")
            and finite(best, "loss")):
        problems.append(f"summary.json ema.best.ema1 is {best!r}, not an epoch with its val AUC and BCE "
                        "(runtime.ema_keep_best off?)")
        raise ReadoutError(f"{run_id}: " + "; ".join(problems))
    at_peak_bce = float(e_bce[peak_epoch - 1])
    if (best.get("epoch") != peak_epoch or not abs(float(best.get("auc")) - peak_auc) <= SAME_TOL
            or not abs(float(best.get("loss")) - at_peak_bce) <= SAME_TOL):
        problems.append(f"summary.json ema.best.ema1 {best} is not the first epoch with the highest auc_ema1 "
                        f"(epoch {peak_epoch}, AUC {peak_auc!r}, BCE {at_peak_bce!r})")
    k_epoch = best.get("epoch")
    if (kept.get("checkpoint"), kept.get("epoch"), kept.get("n")) != (KEPT, k_epoch, N_VAL):
        problems.append(f"eval/val@ema1_best.json is {kept.get('checkpoint')!r} at epoch {kept.get('epoch')!r} on "
                        f"{kept.get('n')!r} rows, not {KEPT} at epoch {k_epoch} (summary.json) on {N_VAL:,}")
    elif isinstance(k_epoch, int) and 1 <= k_epoch <= EPOCHS:
        logged = evals[k_epoch - 1]
        for what, x, ref in (("AUC", kept["auc"], best["auc"]), ("BCE", kept["loss"], best["loss"]),
                             ("AUC", kept["auc"], logged["auc_ema1"]), ("BCE", kept["loss"], logged["loss_ema1"])):
            if not abs(float(x) - float(ref)) <= KEPT_TOL:
                problems.append(f"eval/val@ema1_best.json {what} {x!r} differs from the readout at epoch {k_epoch} "
                                f"({ref!r}, summary.json and metrics.jsonl) by more than {KEPT_TOL}")
                break
    n_final = _no_score(d / "eval" / "val_scores.npz", val["auc"], "final weights give", "final weights'", problems)
    n_kept = _no_score(d / "eval" / "val@ema1_best_scores.npz", kept["auc"], "kept EMA gives", "kept EMA's", problems)
    if problems:
        raise ReadoutError(f"{run_id}: " + "; ".join(problems))
    live_auc = np.array([r["auc"] for r in evals], dtype=np.float64)
    live_bce = np.array([r["loss"] for r in evals], dtype=np.float64)
    lp_epoch, lp_auc = _first_extreme(epochs, live_auc, highest=True)
    ll_epoch, ll_bce = _first_extreme(epochs, live_bce, highest=False)
    el_epoch, el_bce = _first_extreme(epochs, e_bce, highest=False)
    best5 = ((summ.get("ema") or {}).get("best") or {}).get("ema5")
    active = summ.get("active_seconds")
    return {"seed": seed, "run_id": run_id, "dir": str(d), "state": "completed",
            "final": {"bce": float(val["loss"]), "auc": float(val["auc"]), "no_score": n_final},
            "kept": {"epoch": int(k_epoch), "bce": float(kept["loss"]), "auc": float(kept["auc"]), "no_score": n_kept},
            "live": {"peak_auc": lp_auc, "peak_epoch": lp_epoch, "lowest_bce": ll_bce, "lowest_epoch": ll_epoch},
            "ema1": {"peak_auc": peak_auc, "peak_epoch": peak_epoch, "lowest_bce": el_bce, "lowest_epoch": el_epoch,
                     "final_auc": float(ema1["auc"]), "final_bce": float(ema1["loss"]), "epochs": epochs,
                     "auc": e_auc.tolist(), "bce": e_bce.tolist()},
            "ema5": {"final_auc": float(ema5["auc"]), "final_bce": float(ema5["loss"]), "best": best5},
            "ema1_best_summary": dict(best),
            "active_hours": float(active) / 3600.0 if isinstance(active, (int, float)) else None,
            "test_files": sorted(p.name for p in (d / "eval").glob("test*"))}


def _stated_check(key: str, value: Any) -> str | None:
    want = STATED[key]
    if isinstance(want, tuple):
        if isinstance(want[0], int):
            ok = tuple(int(v) for v in value) == want
            got = tuple(int(v) for v in value)
        else:
            got = tuple(format(float(v), f".{len(w.split('.')[1])}f") for v, w in zip(value, want))
            ok = len(value) == len(want) and got == want
    else:
        got = format(float(value), f".{len(want.split('.')[1])}f")
        ok = got == want
    return None if ok else f"{key} {got} (record: {want})"


def read_comparators(root: Path, test: bool = False) -> dict[str, Any]:
    """E011's, E014's, E019's and E003's runs (eval/val.json; E019's EMA readouts; in the test mode E003's
    eval/test.json), checked against the values the record states."""
    runs_dir = root / "runs"
    comp: dict[str, list[dict]] = {}
    for key, runs in COMPARATORS.items():
        rows = []
        for s, rid in runs.items():
            d = runs_dir / rid
            if not ((d / "summary.json").is_file() and (d / "eval" / "val.json").is_file()):
                raise ReadoutError(f"{key}'s run {rid}: summary.json or eval/val.json missing; nothing was computed")
            summ, val = _read_json(d / "summary.json"), _read_json(d / "eval" / "val.json")
            if summ.get("state", "completed") != "completed" or val.get("checkpoint") != FINAL or \
                    val.get("epoch") != summ.get("epochs_completed"):
                raise ReadoutError(f"{key}'s run {rid}: eval/val.json is not the final weights of a completed run "
                                   f"(state {summ.get('state')!r}, checkpoint {val.get('checkpoint')!r}, epoch "
                                   f"{val.get('epoch')!r} of {summ.get('epochs_completed')!r})")
            active = summ.get("active_seconds")
            row = {"seed": s, "run_id": rid, "bce": float(val["loss"]), "auc": float(val["auc"]),
                   "epoch": int(val["epoch"]),
                   "active_hours": float(active) / 3600.0 if isinstance(active, (int, float)) else None}
            if key == "E019":
                reads = [(int(r["epoch"]), float(r["auc_ema1"]), float(r["loss_ema1"])) for r in _val_evals(d)
                         if isinstance(r.get("auc_ema1"), (int, float))]
                if not reads:
                    raise ReadoutError(f"E019's run {rid}: no EMA readout in metrics.jsonl")
                top = max(a for _, a, _ in reads)
                e, a, b = next(x for x in reads if x[1] == top)
                row["ema1_best"] = {"epoch": e, "auc": a, "bce": b, "readouts": len(reads)}
            if key == "E003" and test:
                p = d / "eval" / "test.json"
                if not p.is_file():
                    raise ReadoutError(f"E003's run {rid}: eval/test.json missing (the test rule's comparator)")
                t = _read_json(p)
                if (t.get("checkpoint"), t.get("epoch"), t.get("split", "test")) != (FINAL, row["epoch"], "test"):
                    raise ReadoutError(f"E003's run {rid}: eval/test.json is not the final weights' test evaluation")
                row["test_auc"] = float(t["auc"])
            rows.append(row)
        comp[key] = rows
    got = {}
    for key, sub in (("E011", "E011"), ("E014", "E014"), ("E019", "E019")):
        b, a = [r["bce"] for r in comp[sub]], [r["auc"] for r in comp[sub]]
        bm, bs = mean_sd(b)
        am, asd = mean_sd(a)
        got.update({f"{key} val BCE mean": bm, f"{key} val BCE SD": bs, f"{key} val AUC mean": am,
                    f"{key} val AUC SD": asd})
        if key != "E019":
            got[f"{key} val BCE"] = b
    got.update({"E011 val BCE mean - 2 SD": got["E011 val BCE mean"] - 2.0 * got["E011 val BCE SD"],
                "E011 lowest val BCE": min(r["bce"] for r in comp["E011"]),
                "E011 val AUC mean - SD": got["E011 val AUC mean"] - got["E011 val AUC SD"]})
    best = [r["ema1_best"] for r in comp["E019"]]
    bm, bs = mean_sd([x["auc"] for x in best])
    got.update({"E019 EMA-1 best epoch": [x["epoch"] for x in best],
                "E019 EMA-1 best val AUC": [x["auc"] for x in best],
                "E019 EMA-1 best val AUC mean": bm, "E019 EMA-1 best val AUC SD": bs})
    am, asd = mean_sd([r["auc"] for r in comp["E003"]])
    bm, bs = mean_sd([r["bce"] for r in comp["E003"]])
    got.update({"E003 val AUC mean": am, "E003 val AUC SD": asd, "E003 val BCE mean": bm, "E003 val BCE SD": bs})
    if test:
        got["E003 test AUC"] = [r["test_auc"] for r in comp["E003"]]
    differ = [m for k, v in got.items() if k in STATED and (m := _stated_check(k, v))]
    if differ:
        raise ReadoutError("the comparator runs differ from the values the E022 record states: " + "; ".join(differ)
                           + "; nothing was computed")
    return comp


def load_validation(root: Path, for_test: bool = False) -> dict[str, Any]:
    """The five runs and the comparators, every check applied; NoVerdict or ReadoutError before anything is computed.
    Reads no test file of the five runs (for_test: E003's eval/test.json too)."""
    runs_dir = root / "runs"
    located = {s: locate(runs_dir, s) for s in SEEDS}
    states = {s: _state(d) for s, d in located.items()}
    stopped = [f"{RUNS[s]} {st}" for s, st in states.items() if st in STOP_STATES]
    if stopped:
        raise NoVerdict([f"run {x}" for x in stopped])
    waiting = [f"{RUNS[s]} {st}" for s, st in states.items() if st != "completed"]
    if waiting:
        raise ReadoutError("not every run has completed (" + ", ".join(waiting) + "): the readout needs all five at "
                           f"epoch {EPOCHS}; nothing was computed")
    runs = {s: read_run(located[s], s) for s in SEEDS}
    comp = read_comparators(root, test=for_test)
    no_score = [f"{RUNS[s]}: {runs[s][key]['no_score']}" for s in SEEDS for key in ("final", "kept")
                if runs[s][key]["no_score"]]
    if no_score:
        raise NoVerdict(no_score)
    flags = []
    if not for_test:
        for s in SEEDS:
            if runs[s]["test_files"]:
                flags.append(f"{RUNS[s]}: test files exist already ({', '.join(runs[s]['test_files'])}); E022 applies "
                             "rules 1-4 on validation before any test look (they were not read)")
    return {"root": str(root), "runs": runs, "comparators": comp, "flags": flags}


# ---------------------------------------------------------------- the validation readout
def validation_rules(inp: dict[str, Any]) -> dict[str, Any]:
    runs, comp = inp["runs"], inp["comparators"]
    f_bce = [runs[s]["final"]["bce"] for s in SEEDS]
    f_auc = [runs[s]["final"]["auc"] for s in SEEDS]
    r1 = rule1(f_bce, f_auc, [r["bce"] for r in comp["E011"]], [r["auc"] for r in comp["E011"]])
    r2 = rule2(f_bce, f_auc, [r["bce"] for r in comp["E014"]], [r["auc"] for r in comp["E014"]])
    e = {s: runs[s]["ema1"] for s in SEEDS}
    r3 = decline_rule([e[s]["final_bce"] for s in SEEDS], [e[s]["lowest_bce"] for s in SEEDS],
                      [e[s]["final_auc"] for s in SEEDS], [e[s]["peak_auc"] for s in SEEDS])
    live = decline_rule(f_bce, [runs[s]["live"]["lowest_bce"] for s in SEEDS], f_auc,
                        [runs[s]["live"]["peak_auc"] for s in SEEDS])
    r4 = rule4([runs[s]["kept"]["auc"] for s in SEEDS], f_auc)
    opt = {s: optimism(e[s]["epochs"], e[s]["auc"]) for s in SEEDS}
    chosen = r4["choice"]
    sel = [runs[s]["kept" if chosen == KEPT else "final"] for s in SEEDS]
    e019 = comp["E019"]
    vs_e019 = {}
    for what, mine, theirs in (
            ("final val BCE", f_bce, [r["bce"] for r in e019]), ("final val AUC", f_auc, [r["auc"] for r in e019]),
            ("1-epoch EMA, best val AUC", [e[s]["peak_auc"] for s in SEEDS], [r["ema1_best"]["auc"] for r in e019])):
        m1, s1 = mean_sd(mine)
        m2, s2 = mean_sd(theirs)
        vs_e019[what] = {"e022": [m1, s1], "e019": [m2, s2], "fresh_minus_selection": m1 - m2}
    vs_e003 = {"auc": welch([x["auc"] for x in sel], [r["auc"] for r in comp["E003"]]),
               "bce": welch([x["bce"] for x in sel], [r["bce"] for r in comp["E003"]])}
    return {"rule1": r1, "rule2": r2, "rule3": r3, "live_rule": live, "rule4": r4, "optimism": opt,
            "i002": i002_status(r1["verdict"], r3["verdict"]), "vs_e019": vs_e019, "vs_e003": vs_e003}


def checkpoint_logits(d: Path, stem: str, X: np.ndarray, bs: int = 65536) -> np.ndarray:
    """Logits (float64) of checkpoints/<stem>.pt in eval mode (dropout off), on the CPU."""
    import torch

    from labmind.config import load_yaml
    from higgs.model import build_model

    saved = torch.load(d / "checkpoints" / f"{stem}.pt", map_location="cpu", weights_only=True)
    m = build_model(X.shape[1], load_yaml(d / "config.yaml")["model"])
    m.load_state_dict(saved["model"])
    m.eval()
    Xt = torch.from_numpy(X)
    with torch.no_grad():
        return np.concatenate([m(Xt[i:i + bs]).double().numpy() for i in range(0, len(X), bs)])


def checkpoint_readouts(d: Path, stem: str, val, sub) -> dict[str, float]:
    """Val BCE, its isotonic recalibration, and the fixed-weight training BCE and gap of one checkpoint."""
    from labmind.metrics import roc_auc

    screen = _screen_readout()
    (Xv, yv), (Xt, yt) = val, sub
    zv, zt = checkpoint_logits(d, stem, Xv), checkpoint_logits(d, stem, Xt)
    r = {"val_bce": screen.bce(yv, zv), "val_bce_isotonic": screen.isotonic_bce(yv, zv),
         "train_bce": screen.bce(yt, zt), "val_auc": roc_auc(yv, zv), "train_auc": roc_auc(yt, zt)}
    r["gap"] = r["val_bce"] - r["train_bce"]
    r["auc_gap"] = r["train_auc"] - r["val_auc"]
    return r


def checkpoint_passes(inp: dict[str, Any], threads: int = 3) -> dict[int, dict[str, dict]]:
    """checkpoints/last.pt (the final weights) and ema1_best.pt of each run, on the CPU with `threads` threads."""
    import torch
    from threadpoolctl import threadpool_limits

    screen = _screen_readout()
    before = torch.get_num_threads()
    torch.set_num_threads(threads)
    out: dict[int, dict[str, dict]] = {}
    try:
        with threadpool_limits(threads):
            val = screen.load_rows(screen.VAL_ROWS)
            sub = screen.load_rows(screen.training_subset_rows())
            for s in SEEDS:
                d = Path(inp["runs"][s]["dir"])
                out[s] = {FINAL: checkpoint_readouts(d, "last", val, sub), KEPT: checkpoint_readouts(d, KEPT, val, sub)}
    finally:
        torch.set_num_threads(before)
    return out


def test_command(chosen: str) -> str:
    return ("python -m higgs.evaluate " + " ".join(RUNS[s] for s in SEEDS)
            + f" --split test --checkpoint {chosen} --reason \"{REASONS[chosen]}\"")


def _f(x, spec: str = ".5f") -> str:
    return "-" if x is None else format(x, spec)


def _yes(b: bool) -> str:
    return "yes" if b else "no"


def _hours(values) -> str:
    v = [x for x in values if x is not None]
    return "n/a" if not v else f"{min(v):.2f}-{max(v):.2f}"


def report_validation(inp: dict[str, Any], res: dict[str, Any], passes: dict | None) -> str:
    runs, comp = inp["runs"], inp["comparators"]
    r1, r2, r3, live, r4 = res["rule1"], res["rule2"], res["rule3"], res["live_rule"], res["rule4"]
    L = ["E022 registered validation readout (I002 final model; rules 1-4 from validation files only; no test file "
         "is read)", f"runs: {inp['root']}/runs/{EXPERIMENT}/{HASH}-s4 to -s8", ""]
    if inp["flags"]:
        L += ["FLAGS (the rules below are unchanged by them):"] + [f"  - {x}" for x in inp["flags"]] + [""]
    L += ["1. Per seed: the final weights (eval/val.json, epoch 120) and the 1-epoch EMA kept at its best val AUC "
          "(eval/val@ema1_best.json)",
          "| seed | run | final val BCE | final val AUC | kept EMA epoch | kept EMA val AUC | kept EMA val BCE | kept - "
          "final val AUC | active hours |", "|---|---|---|---|---|---|---|---|---|"]
    for i, s in enumerate(SEEDS):
        x = runs[s]
        L.append(f"| {s} | {x['run_id']} | {x['final']['bce']:.5f} | {x['final']['auc']:.5f} | {x['kept']['epoch']} | "
                 f"{x['kept']['auc']:.5f} | {x['kept']['bce']:.5f} | {r4['gain'][i]:+.5f} | "
                 f"{_f(x['active_hours'], '.2f')} |")
    fb, fa = mean_sd([runs[s]["final"]["bce"] for s in SEEDS]), mean_sd([runs[s]["final"]["auc"] for s in SEEDS])
    ka, kb = mean_sd([runs[s]["kept"]["auc"] for s in SEEDS]), mean_sd([runs[s]["kept"]["bce"] for s in SEEDS])
    L += [f"| 5-seed mean ± SD | | {fb[0]:.5f} ± {fb[1]:.5f} | {fa[0]:.5f} ± {fa[1]:.5f} | | {ka[0]:.5f} ± {ka[1]:.5f} "
          f"| {kb[0]:.5f} ± {kb[1]:.5f} | {r4['mean_gain']:+.5f} | |", ""]
    c = r1["conditions"]
    L += ["2. Rule 1, the issue metric against the screen's control (E011, seeds 1-3, unpaired; final weights)",
          f"   five-seed mean final val BCE {r1['mean_bce']:.5f} (SD {r1['sd_bce']:.5f}) against E011's mean "
          f"{r1['e011_bce_mean']:.5f} (SD {r1['e011_bce_sd']:.5f}):",
          f"   below E011's mean - 2 SD ({r1['threshold']:.5f}): {_yes(c[next(iter(c))])}; every seed below E011's "
          f"lowest ({r1['e011_lowest']:.5f}): {_yes(c['every seed below E011' + chr(39) + 's lowest'])} ("
          + ", ".join(f"s{s} {b:.5f}" for s, b in zip(SEEDS, r1["seed_bce"])) + "); "
          f"mean final val AUC {r1['mean_auc']:.5f} no lower than E011's mean - SD ({r1['auc_floor']:.5f}): "
          f"{_yes(c['mean val AUC no lower than E011' + chr(39) + 's mean - SD'])}",
          f"   RULE 1 -> {r1['verdict'].upper()}" + {"refuted": " (the mean val BCE is not below E011's mean)",
                                                       "inconclusive": " (failed: " + ", ".join(
                                                           k for k, v in c.items() if not v) + ")"}.get(r1["verdict"], ""),
          "   (Rule 1 measures decay and training length together against a 40-epoch control.)", ""]
    w, wa = r2["bce"], r2["auc"]
    e014_hours = [r["active_hours"] for r in comp["E014"]]
    L += ["3. Rule 2, 120 epochs against 40 with fresh seeds: Welch's t, two-sided, of the five final val BCEs against "
          "E014's three (seeds 1-3)",
          f"   E022 {w['mean'][0]:.5f} ± {w['sd'][0]:.5f} (n 5) against E014 {w['mean'][1]:.5f} ± {w['sd'][1]:.5f} (n 3): "
          f"difference {w['diff']:+.5f}, 95% CI [{w['ci95'][0]:+.5f}, {w['ci95'][1]:+.5f}]; t = {w['t']:.2f}, df = "
          f"{w['df']:.2f}, two-sided p = {w['p']:.3g}",
          f"   RULE 2 -> \"{r2['verdict']}\"",
          f"   beside it, not decisive: the final val AUC, difference {wa['diff']:+.5f}, 95% CI [{wa['ci95'][0]:+.5f}, "
          f"{wa['ci95'][1]:+.5f}]; t = {wa['t']:.2f}, df = {wa['df']:.2f}, two-sided p = {wa['p']:.3g}",
          f"   E022 trains three times as long as E014: 120 against 40 epochs; active hours per seed "
          f"{_hours([runs[s]['active_hours'] for s in SEEDS])} against {_hours(e014_hours)}.", ""]
    L += ["4. Rule 3, removal or delay read on the 1-epoch EMA (auc_ema1, loss_ema1 of epochs 1-120 in metrics.jsonl; "
          "final: eval/val@ema1.json)",
          "| seed | peak EMA-1 val AUC (epoch) | final EMA-1 val AUC | peak - final | lowest EMA-1 val BCE (epoch) | "
          "final EMA-1 val BCE | final - lowest |", "|---|---|---|---|---|---|---|"]
    for i, s in enumerate(SEEDS):
        e = runs[s]["ema1"]
        L.append(f"| {s} | {e['peak_auc']:.5f} ({e['peak_epoch']}) | {e['final_auc']:.5f} | "
                 f"{r3['auc_peak_minus_final'][i]:+.5f} | {e['lowest_bce']:.5f} ({e['lowest_epoch']}) | "
                 f"{e['final_bce']:.5f} | {r3['bce_final_minus_lowest'][i]:+.5f} |")
    c = r3["conditions"]
    L += [f"   every seed within 0.002 (BCE): {_yes(c['every seed BCE within 0.002'])}, within 0.0005 (AUC): "
          f"{_yes(c['every seed AUC within 0.0005'])}; five-seed means: final - lowest BCE "
          f"{r3['mean_bce_final_minus_lowest']:+.5f} (> 0.005: {_yes(c['mean BCE difference > 0.005'])}), peak - final "
          f"AUC {r3['mean_auc_peak_minus_final']:+.5f} (> 0.001: {_yes(c['mean AUC difference > 0.001'])})",
          f"   RULE 3 -> {r3['verdict'].upper()}",
          "   secondary, not decisive: E019's rule on the live weights (each run's 'eval' records, epochs 1-120; final: "
          "eval/val.json)"]
    for i, s in enumerate(SEEDS):
        x = runs[s]["live"]
        L.append(f"   seed {s}: peak val AUC {x['peak_auc']:.5f} (epoch {x['peak_epoch']}), peak - final "
                 f"{live['auc_peak_minus_final'][i]:+.5f}; lowest val BCE {x['lowest_bce']:.5f} (epoch "
                 f"{x['lowest_epoch']}), final - lowest {live['bce_final_minus_lowest'][i]:+.5f}")
    L += [f"   five-seed means: final - lowest {live['mean_bce_final_minus_lowest']:+.5f}, peak - final "
          f"{live['mean_auc_peak_minus_final']:+.5f} -> live weights: {live['verdict']}", ""]
    c = r4["conditions"]
    L += ["5. Rule 4, the checkpoint kept (validation files only; candidates ema1_best and final)",
          "   kept EMA - final weights, val AUC per seed: "
          + ", ".join(f"s{s} {g:+.5f}" for s, g in zip(SEEDS, r4["gain"]))
          + f"; every seed >= 0.001: {_yes(c['every seed >= 0.001'])}; five-seed mean {r4['mean_gain']:+.5f} > 0.002: "
          f"{_yes(c['mean > 0.002'])}",
          "   RULE 4 -> " + ("the kept EMA (checkpoint ema1_best)" if r4["choice"] == KEPT else
                             "the final weights (checkpoint final)"),
          "   optimism of the kept EMA's val AUC (raw maximum over 120 readouts - maximum of the quartic fit to epochs "
          "61-120, 0.01-epoch grid): "
          + ", ".join(f"s{s} {o['optimism']:+.6f} (fit max {o['fit_max']:.5f} at epoch {o['fit_max_epoch']:.2f})"
                      for s, o in res["optimism"].items()), ""]
    L += [f"6. I002 -> {res['i002'].upper()} (rule 1 {r1['verdict']}, rule 3 {r3['verdict']})", ""]
    L += ["7. Reported beside the rules, not decisive",
          "   a. Per seed: EMA-1 and EMA-5 at epoch 120 (eval/val@ema1.json, val@ema5.json) and each EMA's best reading "
          "(summary.json ema.best)"]
    for s in SEEDS:
        x = runs[s]
        b1, b5 = x["ema1_best_summary"], x["ema5"]["best"] or {}
        L.append(f"   seed {s}: EMA-1 at 120 {x['ema1']['final_auc']:.5f} / {x['ema1']['final_bce']:.5f}, EMA-5 at 120 "
                 f"{x['ema5']['final_auc']:.5f} / {x['ema5']['final_bce']:.5f} (val AUC / BCE); best EMA-1 "
                 f"{b1['auc']:.5f} / {b1['loss']:.5f} at epoch {b1['epoch']}, best EMA-5 {_f(b5.get('auc'))} / "
                 f"{_f(b5.get('loss'))} at epoch {b5.get('epoch', '-')}")
    if passes:
        L += ["   b. Checkpoint passes on the CPU (checkpoints/last.pt and ema1_best.pt; 500,000 validation rows; 500,000 "
              "training rows from default_rng(20261213); eval mode)",
              "| seed | checkpoint | val BCE | val BCE recalibrated | train BCE | gap val - train | val AUC | train AUC | "
              "AUC gap train - val |", "|---|---|---|---|---|---|---|---|---|"]
        for s in SEEDS:
            for name in (FINAL, KEPT):
                p = passes[s][name]
                L.append(f"| {s} | {name} | {p['val_bce']:.5f} | {p['val_bce_isotonic']:.5f} | {p['train_bce']:.5f} | "
                         f"{p['gap']:+.5f} | {p['val_auc']:.5f} | {p['train_auc']:.5f} | {p['auc_gap']:+.5f} |")
        for name in (FINAL, KEPT):
            m = {k: float(np.mean([passes[s][name][k] for s in SEEDS])) for k in passes[SEEDS[0]][name]}
            L.append(f"| mean | {name} | {m['val_bce']:.5f} | {m['val_bce_isotonic']:.5f} | {m['train_bce']:.5f} | "
                     f"{m['gap']:+.5f} | {m['val_auc']:.5f} | {m['train_auc']:.5f} | {m['auc_gap']:+.5f} |")
    else:
        L.append("   b. Checkpoint passes: not run (selftest or tests: run files only)")
    L.append("   c. Five-seed means (fresh seeds 4-8) against E019's three (seeds 1-3, the selection seeds); fresh - "
             "selection estimates the winner's curse")
    for what, v in res["vs_e019"].items():
        L.append(f"   {what}: E022 {v['e022'][0]:.5f} ± {v['e022'][1]:.5f}, E019 {v['e019'][0]:.5f} ± "
                 f"{v['e019'][1]:.5f}, fresh - selection {v['fresh_minus_selection']:+.5f}")
    chosen = r4["choice"]
    L.append(f"   d. The rule-4 checkpoint ({chosen}) against E003's DN on validation (final weights at its 2014-rule "
             "stop, five seeds): Welch's t, two-sided")
    for what, w in (("val AUC", res["vs_e003"]["auc"]), ("val BCE", res["vs_e003"]["bce"])):
        L.append(f"   {what}: E022 {w['mean'][0]:.5f} ± {w['sd'][0]:.5f}, E003 {w['mean'][1]:.5f} ± {w['sd'][1]:.5f}; "
                 f"difference {w['diff']:+.5f}, 95% CI [{w['ci95'][0]:+.5f}, {w['ci95'][1]:+.5f}]; t = {w['t']:.2f}, "
                 f"df = {w['df']:.2f}, p = {w['p']:.3g}")
    L += ["", "8. Next (E022, Test part): copy this output into the record's Results and commit it, with the user's "
          "approval, before any test command; then the one registered test evaluation:", f"   {test_command(chosen)}",
          "", "Stated with every comparison against E003, Table 1 or Suppl. Table 3 (E022, Disclosed with the result, "
          "verbatim):", f"  - {DISCLOSE_CHECKPOINT[chosen]}"] + [f"  - {x}" for x in DISCLOSE_OTHER]
    L.append("  Measured beside them: active hours per seed "
             + ", ".join(f"s{s} {_f(runs[s]['active_hours'], '.2f')}" for s in SEEDS) + ".")
    return "\n".join(L)


# ---------------------------------------------------------------- the test readout
def _ledger(root: Path) -> tuple[list[tuple[int, dict]], bool]:
    p = root / "memory" / "experiments" / "test_ledger.jsonl"
    if not p.is_file():
        return [], False
    entries = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    return [(i, e) for i, e in enumerate(entries) if e.get("split") == "test"], True


def e004_evaluation(root: Path, tests: list[tuple[int, dict]]) -> dict[str, Any]:
    """E004's registered evaluation: five eval/test.json of the final weights and one ledger entry per run with
    E004's reason and checkpoint final, whose AUC equals the file."""
    files, entries, problems = {}, {}, []
    for s, rid in E004_RUNS.items():
        p = root / "runs" / rid / "eval" / "test.json"
        if p.is_file():
            t = _read_json(p)
            if (t.get("checkpoint"), t.get("split", "test")) == (FINAL, "test"):
                files[s] = t
            else:
                problems.append(f"{rid}: eval/test.json is checkpoint {t.get('checkpoint')!r}, not final")
        mine = [(i, e) for i, e in tests if e.get("run_id") == rid]
        ok = [(i, e) for i, e in mine if e.get("checkpoint") == FINAL and norm(e.get("reason")) == norm(E004_REASON)
              and s in files and abs(float((e.get("metrics") or {}).get("auc", math.nan)) - files[s]["auc"]) <= 1e-12]
        if len(mine) == 1 and len(ok) == 1:
            entries[s] = ok[0]
        elif mine:
            problems.append(f"{rid}: {len(mine)} test accesses in the ledger, not one registered access")
        elif s in files:
            problems.append(f"{rid}: eval/test.json without its ledger entry")
    complete = len(files) == len(entries) == len(E004_RUNS) and not problems
    absent = not files and not any(e.get("run_id") in E004_RUNS.values() for _, e in tests)
    return {"complete": complete, "absent": absent, "problems": problems,
            "aucs": [float(files[s]["auc"]) for s in E004_RUNS] if complete else None,
            "first_index": min(i for i, _ in entries.values()) if complete else None}


def _group(entries: list[dict]) -> str:
    """'run (checkpoints), ...' for ledger entries."""
    by_run: dict[str, list[str]] = {}
    for e in entries:
        by_run.setdefault(e.get("run_id"), []).append(str(e.get("checkpoint")))
    return ", ".join(f"{r} ({' and '.join(c)})" for r, c in by_run.items())


def load_test(root: Path) -> tuple[dict, dict, dict, dict]:
    """The validation inputs (rule 4 recomputed) and the chosen checkpoint's five test files, with the hygiene
    flags. ReadoutError before anything is computed if a test file is missing, of the other checkpoint, or wrong."""
    inp = load_validation(root, for_test=True)
    res = validation_rules(inp)
    chosen = res["rule4"]["choice"]
    other = FINAL if chosen == KEPT else KEPT
    stem = {FINAL: "test", KEPT: f"test@{KEPT}"}
    dirs = {s: Path(inp["runs"][s]["dir"]) for s in SEEDS}
    wrong = [f"{RUNS[s]}/eval/{stem[other]}.json" for s in SEEDS
             if (dirs[s] / "eval" / f"{stem[other]}.json").is_file()]
    if wrong:
        raise ReadoutError(f"test files of the checkpoint rule 4 did not choose ({other}; rule 4 chose {chosen}): "
                           + ", ".join(wrong) + "; nothing was computed")
    missing = [RUNS[s] for s in SEEDS if not (dirs[s] / "eval" / f"{stem[chosen]}.json").is_file()]
    if missing:
        raise ReadoutError(f"eval/{stem[chosen]}.json missing for " + ", ".join(missing) + ": the registered test "
                           f"evaluation of all five runs at checkpoint {chosen} must come first (E022, Test part); "
                           "nothing was computed")
    flags: list[str] = []
    test: dict[int, dict] = {}
    for s in SEEDS:
        t = _read_json(dirs[s] / "eval" / f"{stem[chosen]}.json")
        want_epoch = EPOCHS if chosen == FINAL else inp["runs"][s]["kept"]["epoch"]
        if (t.get("checkpoint"), t.get("epoch"), t.get("split", "test")) != (chosen, want_epoch, "test"):
            raise ReadoutError(f"{RUNS[s]}: eval/{stem[chosen]}.json is checkpoint {t.get('checkpoint')!r} at epoch "
                               f"{t.get('epoch')!r} (split {t.get('split')!r}), not {chosen} at epoch {want_epoch}")
        own = {f"{stem[chosen]}.json", f"{stem[chosen]}_scores.npz"}
        others = sorted(p.name for p in (dirs[s] / "eval").glob("test*") if p.name not in own)
        if others:
            flags.append(f"{RUNS[s]}: other test files ({', '.join(others)}); E022 registers none")
        sp = dirs[s] / "eval" / f"{stem[chosen]}_scores.npz"
        if sp.is_file():
            from labmind.stats import auc_ci

            with np.load(sp) as z:
                ci = auc_ci(z["y"], z["score"])
            gaps = (ci["auc"] - t["auc"], ci["ci_low"] - t["auc_ci_low"], ci["ci_high"] - t["auc_ci_high"])
            if max(abs(g) for g in gaps) > 1e-9:
                flags.append(f"{RUNS[s]}: the DeLong AUC and CI recomputed from {sp.name} ({ci['auc']:.6f} "
                             f"[{ci['ci_low']:.6f}, {ci['ci_high']:.6f}]) differ from {stem[chosen]}.json")
            t = {**t, "delong": ci}
        else:
            flags.append(f"{RUNS[s]}: no eval/{sp.name}: the DeLong CI is the test file's, not recomputed")
            t = {**t, "delong": {"auc": t["auc"], "se": t.get("auc_se"), "ci_low": t["auc_ci_low"],
                                 "ci_high": t["auc_ci_high"]}}
        test[s] = t
    rows = sorted({(test[s].get("n"), test[s].get("positive_fraction")) for s in SEEDS})
    if len(rows) != 1:
        flags.append(f"the five test files report different rows (n, positive fraction): {rows}")
    tests, found = _ledger(root)
    if not found:
        flags.append("no test ledger at memory/experiments/test_ledger.jsonl")
    for s in SEEDS:
        mine = [e for _, e in tests if e.get("run_id") == RUNS[s]]
        if len(mine) != 1:
            flags.append(f"{RUNS[s]}: {len(mine)} test accesses in the ledger (registered: exactly 1)")
        for e in mine:
            if e.get("checkpoint") != chosen:
                flags.append(f"{RUNS[s]}: ledger entry at {e.get('at')} has checkpoint {e.get('checkpoint')!r}, not "
                             f"{chosen}")
            if norm(e.get("reason")) != norm(REASONS[chosen]):
                flags.append(f"{RUNS[s]}: ledger reason differs from the registered one: {e.get('reason')!r}")
            led = (e.get("metrics") or {}).get("auc")
            if led is None or not abs(float(led) - test[s]["auc"]) <= 1e-12:
                flags.append(f"{RUNS[s]}: ledger AUC {led} != eval/{stem[chosen]}.json {test[s]['auc']} (entry at "
                             f"{e.get('at')})")
    e004 = e004_evaluation(root, tests)
    if not e004["complete"] and not e004["absent"]:
        flags.append("E004's registered evaluation is incomplete or inconsistent: " + "; ".join(e004["problems"]))
    expected = EXPECTED_ACCESSES[e004["complete"]]
    if len(tests) != expected:
        flags.append(f"the ledger holds {len(tests)} test accesses, not the {expected} expected (E001 4, E003 5, "
                     + ("E004 5, " if e004["complete"] else "") + "these 5)")
    allowed = {**{r: E001_REASON for r in E001_RUNS.values()}, **{r: E003_REASON for r in E003_RUNS.values()},
               **{r: E004_REASON for r in E004_RUNS.values()}}
    for _, e in tests:
        rid = e.get("run_id")
        if rid not in RUNS.values() and norm(e.get("reason")) != norm(allowed.get(rid, "")):
            flags.append(f"test access outside E001's 4, E003's 5, E004's 5 registered runs and these 5: {rid} at "
                         f"{e.get('at')} (checkpoint {e.get('checkpoint')}, reason {e.get('reason')!r})")
    folder = root / "runs" / EXPERIMENT
    for d in sorted(folder.glob("*")) if folder.is_dir() else []:
        if f"{EXPERIMENT}/{d.name}" in RUNS.values() or not d.is_dir():
            continue
        found_files = sorted(p.name for p in (d / "eval").glob("test*"))
        if found_files:
            flags.append(f"{EXPERIMENT}/{d.name}: test files exist ({', '.join(found_files)}); E022 registers no test "
                         "evaluation of it")
    # The test history: the accesses before this evaluation's first one, in the ledger's order, then what came after
    first = min((i for i, e in tests if e.get("run_id") in RUNS.values()), default=None)
    known = {r for runs in (E001_RUNS, E003_RUNS, E004_RUNS) for r in runs.values()}

    def describe(entries: list[dict]) -> str:
        groups = [(k, [e for e in entries if e.get("run_id") in runs.values()])
                  for k, runs in (("E001", E001_RUNS), ("E003", E003_RUNS), ("E004", E004_RUNS))]
        rest = [e for e in entries if e.get("run_id") not in known]
        return "; ".join([f"{k} {len(v)}: {_group(v)}" for k, v in groups if v]
                         + ([f"other {len(rest)} (flagged): {_group(rest)}"] if rest else []))

    before = [e for i, e in tests if first is None or i < first]
    registered = {i for i, e in tests if e.get("run_id") in RUNS.values() and e.get("checkpoint") == chosen
                  and norm(e.get("reason")) == norm(REASONS[chosen])}
    e004_after = e004["complete"] and first is not None and e004["first_index"] > first
    e004_idx = {i for i, e in tests if e.get("run_id") in E004_RUNS.values()} if e004_after else set()
    later = [e for i, e in tests if first is not None and i > first and i not in registered | e004_idx]
    history = (f"Test history, as the ledger records it: {len(before)} test accesses before this evaluation ("
               + describe(before) + f"); this evaluation adds {len(registered)} (checkpoint {chosen} of "
               f"{RUNS[SEEDS[0]]} to -s{SEEDS[-1]}, with the registered reason).")
    if e004_after:
        history += " E004's registered evaluation (5 accesses) came after this one."
    if later:
        history += f" Other accesses after this evaluation's first one (flagged): {len(later)}: {_group(later)}."
    info = {"flags": flags, "ledger_test_accesses": len(tests), "expected_accesses": expected, "rows": rows,
            "e004": e004, "history": history}
    return inp, res, test, info


def test_readout(inp: dict, res: dict, test: dict, info: dict) -> dict[str, Any]:
    chosen = res["rule4"]["choice"]
    per = []
    for s in SEEDS:
        t, v = test[s], inp["runs"][s]["kept" if chosen == KEPT else "final"]
        ci = t["delong"]
        per.append({"seed": s, "run": RUNS[s], "epoch": t["epoch"], "test_auc": float(t["auc"]),
                    "ci95": [float(ci["ci_low"]), float(ci["ci_high"])], "val_auc": v["auc"],
                    "test_minus_val": float(t["auc"]) - v["auc"], "active_hours": inp["runs"][s]["active_hours"]})
    aucs = [p["test_auc"] for p in per]
    e003 = [r["test_auc"] for r in inp["comparators"]["E003"]]
    w3 = welch(aucs, e003)
    rule = {1: "Above E003's DN on test", -1: "below", 0: "no difference detectable with five seeds"}[direction(w3)]
    m, sd = mean_sd(aucs)
    t1 = welch_from_stats(m, sd, len(aucs), *TABLE1)
    o = one_sample(aucs, SUPPL3)
    binding = {1: "above 0.893", -1: "below 0.893", 0: "not distinguishable from 0.893"}[direction(o)]
    e004 = info["e004"]
    w4 = welch(aucs, e004["aucs"]) if e004["complete"] else None
    if binding != "above 0.893":
        objective2 = "not claimed: the five-seed mean is not above 0.893 with p < 0.05"
    elif w4 is None:
        objective2 = ("the claim waits for E004's registered evaluation (our own five-seed measurement of the "
                      "\"DN 6 layers\"), which does not exist yet")
    elif direction(w4) != 1:
        objective2 = "not claimed: not above E004's five test AUCs with two-sided p < 0.05"
    else:
        objective2 = ("above 0.893 and above E004's test AUCs, both with p < 0.05: it may be claimed only if the "
                      "rigor review accepts it")
    tv = np.array([p["test_minus_val"] for p in per])
    return {"checkpoint": chosen, "per_seed": per, "mean": m, "sd": sd, "test_rule": rule, "vs_e003": w3,
            "table1": t1, "suppl3": o, "binding": binding, "vs_e004": w4, "objective2": objective2,
            "test_minus_val": {"mean": float(tv.mean()), "sd": float(tv.std(ddof=1))}}


def report_test(inp: dict, res: dict, r: dict, info: dict) -> str:
    chosen = r["checkpoint"]
    L = [f"E022 registered test readout (checkpoint {chosen}, by rule 4 recomputed from the validation files: kept "
         f"EMA - final val AUC per seed " + ", ".join(f"{g:+.5f}" for g in res["rule4"]["gain"])
         + f", mean {res['rule4']['mean_gain']:+.5f})", ""]
    if info["flags"]:
        L += ["FLAGS (hygiene; the readout below is unchanged by them):"] + [f"  - {x}" for x in info["flags"]] + [""]
    L += [f"test-set accesses in the ledger: {info['ledger_test_accesses']} (registered: 14, or 19 with E004's "
          f"registered evaluation; expected here {info['expected_accesses']}); test rows (n, positive fraction): "
          f"{info['rows']}", "",
          "| seed | run | checkpoint epoch | test AUC [95% DeLong CI] | val AUC (same checkpoint) | test - val | active "
          "hours |", "|---|---|---|---|---|---|---|"]
    for p in r["per_seed"]:
        L.append(f"| {p['seed']} | {p['run']} | {p['epoch']} | {p['test_auc']:.4f} [{p['ci95'][0]:.4f}, "
                 f"{p['ci95'][1]:.4f}] | {p['val_auc']:.4f} | {p['test_minus_val']:+.4f} | "
                 f"{_f(p['active_hours'], '.2f')} |")
    tv = r["test_minus_val"]
    L += [f"| 5-seed mean ± SD | | | {r['mean']:.4f} ± {r['sd']:.4f} | | {tv['mean']:+.4f} ± {tv['sd']:.4f} | |", ""]
    w = r["vs_e003"]
    L += ["Test rule: Welch's t, two-sided, of the five test AUCs against E003's DN (its five eval/test.json)",
          f"   E022 {w['mean'][0]:.5f} ± {w['sd'][0]:.5f} against E003 {w['mean'][1]:.5f} ± {w['sd'][1]:.5f}: difference "
          f"{w['diff']:+.5f}, 95% CI [{w['ci95'][0]:+.5f}, {w['ci95'][1]:+.5f}]; t = {w['t']:.2f}, df = {w['df']:.2f}, "
          f"two-sided p = {w['p']:.3g}",
          f"   TEST RULE -> \"{r['test_rule']}\"", ""]
    t1, o = r["table1"], r["suppl3"]
    L += [f"Table 1 DN/complete, 0.885 ± 0.002 over five initializations (descriptive, Welch's t as in E003): difference "
          f"{t1['diff']:+.5f}, 95% CI [{t1['ci95'][0]:+.5f}, {t1['ci95'][1]:+.5f}]; t = {t1['t']:.2f}, df = "
          f"{t1['df']:.2f}, two-sided p = {t1['p']:.3g}",
          f"Suppl. Table 3, \"DN 6 layers\" on complete features, 0.893 (one value, treated as exact): one-sample t = "
          f"{o['t']:.2f}, df = {o['df']}, two-sided p = {o['p']:.3g}; difference {o['diff']:+.5f}, 95% CI "
          f"[{o['ci95'][0]:+.5f}, {o['ci95'][1]:+.5f}]",
          f"   WORDING (binding) -> \"{r['binding']}\"", ""]
    e004 = info["e004"]
    if r["vs_e004"] is not None:
        w4 = r["vs_e004"]
        L.append(f"E004's registered evaluation (the \"DN 6 layers\" measured by us, five seeds): E022 - E004 "
                 f"{w4['diff']:+.5f}, 95% CI [{w4['ci95'][0]:+.5f}, {w4['ci95'][1]:+.5f}]; t = {w4['t']:.2f}, df = "
                 f"{w4['df']:.2f}, two-sided p = {w4['p']:.3g}")
    else:
        L.append("E004's registered evaluation does not exist yet" + (" (incomplete: flagged)" if not e004["absent"]
                                                                       else "") + ".")
    L += [f"OBJECTIVE 2 (TASK.md) -> {r['objective2']}."]
    if not r["objective2"].startswith("not claimed"):
        L.append("   The claim needs the rigor review.")
    L += ["", "Disclosed with the result (E022 record, verbatim):", f"  - {DISCLOSE_CHECKPOINT[chosen]}"]
    L += [f"  - {x}" for x in DISCLOSE_OTHER]
    L += ["  Measured beside them: active hours per seed "
          + ", ".join(f"s{p['seed']} {_f(p['active_hours'], '.2f')}" for p in r["per_seed"]) + ".",
          f"  {info['history']}"]
    return "\n".join(L)


# ---------------------------------------------------------------- the registration
def registered_text(root: Path = ROOT) -> dict[str, Any]:
    """What the E022 record registers: its disclosures, the two reasons (by checkpoint), the test command's run ids,
    and the whole text with whitespace collapsed."""
    text = (root / RECORD).read_text()
    block = text.split("- Disclosed with the result:\n", 1)[1]
    items: list[list[str]] = []
    for line in block.splitlines():
        if line.startswith("  - "):
            items.append([line[4:].strip()])
        elif line.startswith("    ") and line.strip() and items:
            items[-1].append(line.strip())
        else:
            break
    flat = norm(text)
    reasons = {m.group(1): norm(m.group(2)) for m in re.finditer(r'--checkpoint (\w+)\s+--reason "(.*?)"', text, re.S)}
    cmd = re.search(r"`python -m higgs\.evaluate ((?:[\w.-]+/[\w.-]+\s+)+)--split test", text)
    return {"disclose": [norm(" ".join(i)) for i in items], "reasons": reasons, "flat": flat,
            "command_runs": cmd.group(1).split() if cmd else None}


# ---------------------------------------------------------------- fake projects (selftest and tests; no result)
# The comparator runs' values, copied from their files (eval/val.json; E019's best 1-epoch EMA readout in
# metrics.jsonl; E003's eval/test.json), so that fake projects reproduce the values the record states.
FAKE_COMPARATORS = {  # (val BCE, val AUC, last epoch, active seconds)
    "E011": [(0.4586019609375, 0.8712891766216314, 40, 1392.1), (0.4546946640625, 0.8710468294276994, 40, 1482.8),
             (0.4671757265625, 0.871766287406977, 40, 1484.5)],
    "E014": [(0.42635091796875, 0.8836865316828946, 40, 1788.1), (0.42536723046875, 0.8841522816497496, 40, 1557.5),
             (0.42697865625, 0.883396149947865, 40, 1476.1)],
    "E019": [(0.424015609375, 0.8868126216450966, 120, 4474.1), (0.42066271875, 0.8889951796267807, 120, 4483.8),
             (0.4174831328125, 0.8904415337525096, 120, 4422.2)],
    "E003": [(0.429857484375, 0.880716901149639, 893, 49995.1), (0.42156458984375, 0.8857354961597633, 885, 49563.1),
             (0.4262863984375, 0.8828381596310002, 869, 49027.7), (0.4260960390625, 0.8829694429917571, 843, 47695.3),
             (0.42594488671875, 0.8830886692702394, 884, 35313.1)],
}
FAKE_E019_EMA1_BEST = [(88, 0.8912547297294183, 0.41237416796875), (86, 0.8944891356936572, 0.406779109375),
                       (85, 0.8947795715785221, 0.40606743359375)]
FAKE_E003_TEST = [0.8809903688040712, 0.8863682104548303, 0.8834508996074268, 0.8836566872576418,
                  0.8835892268456516]
_NPZ: dict[str, bytes] = {}
_CONFIG: dict[str, Any] = {}


def _npz_bytes(kind: str) -> bytes:
    """Compressed eval/*_scores.npz contents of 500,000 validation rows: two scores ('pair') or one ('constant')."""
    if kind not in _NPZ:
        y = np.repeat(np.array([0, 1], np.uint8), N_VAL // 2)
        s = (np.full(N_VAL, 0.5299241, np.float32) if kind == "constant"
             else np.repeat(np.array([0.25, 0.75], np.float32), N_VAL // 2))
        buf = io.BytesIO()
        np.savez_compressed(buf, y=y, score=s)
        _NPZ[kind] = buf.getvalue()
    return _NPZ[kind]


def exact_auc_scores(auc: float, n_pos: int = 2000, n_neg: int = 2000) -> tuple[np.ndarray, np.ndarray]:
    """Labels and scores whose AUC is round(auc * n_pos * n_neg) / (n_pos * n_neg), without ties."""
    pairs = int(round(auc * n_pos * n_neg))  # correctly ordered (positive, negative) pairs
    k, r = divmod(pairs, n_neg)
    above = np.full(n_neg, k)
    above[:r] += 1  # each negative lies below `above` positives
    pos = np.arange(n_pos, dtype=np.float64)
    neg = (n_pos - above) - 0.5
    y = np.concatenate([np.ones(n_pos), np.zeros(n_neg)]).astype(np.uint8)
    return y, np.concatenate([pos, neg]).astype(np.float32)


def _write(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj) if not isinstance(obj, bytes) else "")
    if isinstance(obj, bytes):
        path.write_bytes(obj)


def _config(seed: int, changes: dict | None = None) -> dict:
    from labmind.config import load_config

    if "cfg" not in _CONFIG:
        _CONFIG["cfg"] = load_config(ROOT / CONFIG)
    cfg = copy.deepcopy(_CONFIG["cfg"])
    cfg["seed"] = seed
    for dotted, value in (changes or {}).items():
        *path, last = dotted.split(".")
        cur = cfg
        for p in path:
            cur = cur.setdefault(p, {})
        cur[last] = value
    return cfg


def fake_run(runs_dir: Path, seed: int, bce: float, auc: float, gain: float, *, ema_peak: int = 86,
             ema_d_auc: float = 0.0050, ema_d_bce: float = 0.0120, live_d_auc: float = 0.0001,
             live_d_bce: float = 0.0004, state: str = "completed", constant: str | None = None,
             cfg: dict | None = None, kept: dict | None = None, best: dict | None = None,
             ema1_final: dict | None = None, skip: tuple = (), test: dict | None = None,
             run_hash: str = HASH) -> Path:
    """An E022 run directory with the files the readout reads. The final weights give (bce, auc) at epoch 120 after a
    live peak at epoch 110 (live_d_*); the 1-epoch EMA peaks at epoch ema_peak at auc + gain, its val BCE lowest
    there, and declines to epoch 120 by ema_d_auc and ema_d_bce. constant: 'final' or 'kept' gives that checkpoint
    one score for every row (val AUC 0.5). kept, best, ema1_final: changes to eval/val@ema1_best.json, summary.json's
    ema.best.ema1 and eval/val@ema1.json. test: {'checkpoint', 'auc'} writes that checkpoint's test file and scores."""
    from labmind.config import dump_yaml

    d = runs_dir / EXPERIMENT / f"{run_hash}-s{seed}"
    (d / "eval").mkdir(parents=True)
    (d / "status.json").write_text(json.dumps({"state": state}))
    if state != "completed":
        return d
    if constant == "final":
        auc = 0.5
    P, A, low = ema_peak, auc + gain, bce - 0.0100
    if constant == "kept":  # an EMA with one output for every row reads 0.5 at every epoch: kept at epoch 1
        P = 1

    def ema_auc(e: int) -> float:
        if constant == "kept":
            return 0.5
        return A - 0.03 * ((P - e) / (P - 1)) ** 2 if e <= P else A - ema_d_auc * ((e - P) / (EPOCHS - P)) ** 2

    def ema_bce(e: int) -> float:
        if constant == "kept":
            return 0.6913
        return low + 0.05 * ((P - e) / (P - 1)) ** 2 if e <= P else low + ema_d_bce * ((e - P) / (EPOCHS - P)) ** 2

    def live(e: int) -> tuple[float, float]:
        if e == EPOCHS:
            return bce, auc
        if e <= 110:
            return (bce - live_d_bce + 0.04 * ((110 - e) / 109) ** 2, auc + live_d_auc - 0.02 * ((110 - e) / 109) ** 2)
        t = (e - 110) / 10
        return bce - live_d_bce * (1 - t), auc + live_d_auc * (1 - t)

    lines = []
    for e in range(1, EPOCHS + 1):
        lb, la = live(e)
        lines.append(json.dumps({"kind": "train", "epoch": e - 1, "step": e * 9765 - 1765, "loss": 0.4}))
        lines.append(json.dumps({"kind": "eval", "split": "val", "epoch": e, "step": e * 9765, "loss": lb, "auc": la,
                                 "objective": lb, "auc_ema1": ema_auc(e), "loss_ema1": ema_bce(e),
                                 "auc_ema5": ema_auc(e) - 0.0003, "loss_ema5": ema_bce(e) + 0.0003}))
    (d / "metrics.jsonl").write_text("\n".join(lines) + "\n")
    dump_yaml(_config(seed, cfg), d / "config.yaml")
    rec = {"n": N_VAL, "positive_fraction": 0.5, "auc_se": 0.00046}
    files = {
        "eval/val.json": {**rec, "auc": auc, "loss": bce, "checkpoint": FINAL, "epoch": EPOCHS},
        "eval/val@ema1.json": {**rec, "auc": ema_auc(EPOCHS), "loss": ema_bce(EPOCHS), "checkpoint": "ema1",
                               "epoch": EPOCHS, **(ema1_final or {})},
        "eval/val@ema5.json": {**rec, "auc": ema_auc(EPOCHS) - 0.0003, "loss": ema_bce(EPOCHS) + 0.0003,
                               "checkpoint": "ema5", "epoch": EPOCHS},
        "eval/val@ema1_best.json": {**rec, "auc": ema_auc(P), "loss": ema_bce(P),
                                    "checkpoint": KEPT, "epoch": P, **(kept or {})},
        "summary.json": {"epochs_completed": EPOCHS, "state": "completed", "stop_reason": "early_stopping",
                         "active_seconds": 4500.0 + 10.0 * seed,
                         "ema": {"windows_epochs": [1.0, 5.0], "final": {},
                                 "best": {"ema1": {"epoch": P, "auc": ema_auc(P), "loss": ema_bce(P), **(best or {})},
                                          "ema5": {"epoch": P, "auc": ema_auc(P) - 0.0003,
                                                   "loss": ema_bce(P) + 0.0003}}}},
    }
    for rel, obj in files.items():
        if rel not in skip:
            _write(d / rel, obj)
    for rel, kind in (("eval/val_scores.npz", "constant" if constant == "final" else "pair"),
                      ("eval/val@ema1_best_scores.npz", "constant" if constant == "kept" else "pair")):
        if rel not in skip:
            (d / rel).write_bytes(_npz_bytes(kind))
    if test:
        write_test(d, test["checkpoint"], test["auc"], P)
    return d


def write_test(d: Path, checkpoint: str, auc: float, kept_epoch: int) -> float:
    """A test file and its scores as higgs.evaluate writes them (AUC and DeLong CI from labmind.stats.auc_ci)."""
    from labmind.stats import auc_ci

    y, s = exact_auc_scores(auc)
    ci = auc_ci(y, s)
    stem = "test" if checkpoint == FINAL else f"test@{checkpoint}"
    epoch = EPOCHS if checkpoint == FINAL else kept_epoch
    _write(d / "eval" / f"{stem}.json", {"auc": ci["auc"], "auc_se": ci["se"], "auc_ci_low": ci["ci_low"],
                                         "auc_ci_high": ci["ci_high"], "n": len(y),
                                         "positive_fraction": float(y.mean()), "checkpoint": checkpoint,
                                         "epoch": epoch, "split": "test"})
    buf = io.BytesIO()
    np.savez_compressed(buf, y=y, score=s)
    (d / "eval" / f"{stem}_scores.npz").write_bytes(buf.getvalue())
    return ci["auc"]


def fake_comparators(root: Path) -> None:
    for key, rows in FAKE_COMPARATORS.items():
        for (b, a, epoch, active), (s, rid) in zip(rows, COMPARATORS[key].items()):
            d = root / "runs" / rid
            _write(d / "summary.json", {"epochs_completed": epoch, "state": "completed", "active_seconds": active})
            _write(d / "eval" / "val.json", {"n": N_VAL, "auc": a, "loss": b, "checkpoint": FINAL, "epoch": epoch})
            if key == "E019":
                be, ba, bb = FAKE_E019_EMA1_BEST[s - 1]
                reads = sorted({*range(5, 121, 5), be})
                (d / "metrics.jsonl").write_text("".join(json.dumps(
                    {"kind": "eval", "split": "val", "epoch": e, "loss": b, "auc": a, "auc_ema1": ba if e == be else
                     ba - 0.002, "loss_ema1": bb if e == be else bb + 0.004}) + "\n" for e in reads))
            if key == "E003":
                _write(d / "eval" / "test.json", {"auc": FAKE_E003_TEST[s - 1], "checkpoint": FINAL, "epoch": epoch,
                                                  "split": "test", "n": 500000, "positive_fraction": 0.529014})


def ledger_entry(run_id: str, checkpoint: str, reason: str, auc: float, at: str = "fake") -> dict:
    return {"at": at, "run_id": run_id, "split": "test", "checkpoint": checkpoint, "reason": reason,
            "metrics": {"auc": auc}}


def fake_project(root: Path, runs: dict[int, dict], *, test: dict | None = None, e004: str | None = None,
                 extra_before: list[dict] | None = None, extra_ledger: list[dict] | None = None) -> Path:
    """A project with E022's five runs (fake_run's keyword arguments per seed), the comparator runs and a test ledger
    holding E001's 4 and E003's 5 accesses (made-up AUCs). test: {'checkpoint', 'aucs'} adds the five test files and
    their ledger entries with that branch's reason; e004: 'before' or 'after' adds E004's registered evaluation;
    extra_before and extra_ledger: more ledger entries before E004's and E022's, and at the end."""
    fake_comparators(root)
    aucs = {}
    for s in SEEDS:
        spec = dict(runs[s])
        d = fake_run(root / "runs", s, **spec)
        if test and spec.get("state", "completed") == "completed":
            aucs[s] = write_test(d, test["checkpoint"], test["aucs"][SEEDS.index(s)],
                                 spec.get("ema_peak", 86))
    entries = [ledger_entry(E001_RUNS[s], c, E001_REASON, 0.86) for s in (1, 2) for c in (FINAL, "es_trigger")]
    entries += [ledger_entry(r, FINAL, E003_REASON, a) for r, a in zip(E003_RUNS.values(), FAKE_E003_TEST)]
    entries += extra_before or []
    e004_entries = []
    if e004:
        for i, (s, rid) in enumerate(E004_RUNS.items()):
            a = 0.8880 + 0.0004 * i
            _write(root / "runs" / rid / "eval" / "test.json", {"auc": a, "checkpoint": FINAL, "split": "test",
                                                                "epoch": 900, "n": 500000})
            e004_entries.append(ledger_entry(rid, FINAL, E004_REASON, a))
    mine = ([ledger_entry(RUNS[s], test["checkpoint"], REASONS[test["checkpoint"]], aucs[s]) for s in aucs]
            if test else [])
    entries += (e004_entries + mine) if e004 == "before" else (mine + e004_entries)
    entries += extra_ledger or []
    led = root / "memory" / "experiments" / "test_ledger.jsonl"
    led.parent.mkdir(parents=True, exist_ok=True)
    led.write_text("".join(json.dumps(e) + "\n" for e in entries))
    return root


# The fake E022 runs of the selftest and the tests: made-up round numbers, not results.
#   KEEP: rule 1 supported, rule 3 delay, rule 4 keeps the EMA (gains 0.0040-0.0048)
#   KEEP_FINAL: as KEEP but gains of 0.0015 (every seed >= 0.001, mean not above 0.002): the final weights
KEEP = {s: {"bce": 0.4200 + 0.0010 * i, "auc": 0.8885 + 0.0004 * i, "gain": 0.0040 + 0.0002 * i,
            "ema_peak": 84 + i} for i, s in enumerate(SEEDS)}
KEEP_FINAL = {s: {**v, "gain": 0.0015} for s, v in KEEP.items()}


# ---------------------------------------------------------------- self-test (synthetic numbers only)
def selftest() -> int:
    from labmind.stats import student_t_sf, welch_test

    torch_before = "torch" in sys.modules
    ok = True

    def check(cond: bool, what: str) -> None:
        nonlocal ok
        ok &= bool(cond)
        print(f"  [{'ok' if cond else 'FAIL'}] {what}")

    def raises(fn, kind, needle: str, what: str) -> None:
        try:
            fn()
            check(False, f"{what}: nothing raised")
        except kind as e:
            check(needle in str(e), f"{what}: {e}")

    print("selftest: made-up numbers in temporary directories (the comparators at their recorded values); no run "
          "directory of the project is read")
    # 1. the statistics against scipy and labmind
    for a, b in (([0.4210, 0.4180, 0.4230, 0.4195, 0.4205], [0.42635, 0.42537, 0.42698]),
                 ([0.8950, 0.8940, 0.8961, 0.8932, 0.8955], list(FAKE_E003_TEST))):
        w = welch(a, b)
        sp = stats.ttest_ind(a, b, equal_var=False)
        ci = sp.confidence_interval(0.95)
        lm = welch_test(float(np.mean(b)), float(np.std(b, ddof=1)), len(b), float(np.mean(a)),
                        float(np.std(a, ddof=1)), len(a))
        check(abs(w["t"] - sp.statistic) < 1e-9 and abs(w["p"] - sp.pvalue) < 1e-9 and abs(w["df"] - sp.df) < 1e-9
              and abs(w["ci95"][0] - ci.low) < 1e-12 and abs(w["ci95"][1] - ci.high) < 1e-12
              and abs(w["diff"] - lm["diff"]) < 1e-12 and abs(w["p"] - lm["p"]) < 1e-6,
              f"Welch t/df/p/95% CI equal scipy and labmind ({len(a)} against {len(b)}): t {w['t']:.2f}, p {w['p']:.3g}")
    vals = [0.8950, 0.8940, 0.8961, 0.8932, 0.8955]
    t1, sp = welch_from_stats(float(np.mean(vals)), float(np.std(vals, ddof=1)), 5, *TABLE1), \
        stats.ttest_ind_from_stats(float(np.mean(vals)), float(np.std(vals, ddof=1)), 5, *TABLE1, equal_var=False)
    check(abs(t1["t"] - sp.statistic) < 1e-9 and abs(t1["p"] - sp.pvalue) < 1e-9,
          f"Table 1 Welch from the published 0.885 ± 0.002 (n 5) equals scipy: t {t1['t']:.2f}, p {t1['p']:.3g}")
    for v in (vals, [0.8920, 0.8935, 0.8941, 0.8928, 0.8925], [0.8880, 0.8890, 0.8901, 0.8885, 0.8879]):
        o, sp = one_sample(v, SUPPL3), stats.ttest_1samp(v, SUPPL3)
        ci = sp.confidence_interval(0.95)
        check(abs(o["t"] - sp.statistic) < 1e-9 and abs(o["p"] - sp.pvalue) < 1e-9
              and abs(o["p"] - 2 * student_t_sf(abs(o["t"]), 4)) < 1e-6
              and abs(o["ci95"][0] - (ci.low - SUPPL3)) < 1e-12 and abs(o["ci95"][1] - (ci.high - SUPPL3)) < 1e-12,
              f"one-sample t against 0.893 equals scipy (p also labmind): mean {o['mean']:.4f}, p {o['p']:.3g}, "
              f"wording '{ {1: 'above 0.893', -1: 'below 0.893', 0: 'not distinguishable from 0.893'}[direction(o)]}'")
    # 2. the rules on numbers
    e011_b, e011_a = [r[0] for r in FAKE_COMPARATORS["E011"]], [r[1] for r in FAKE_COMPARATORS["E011"]]
    for bce, auc, want in (([0.420, 0.421, 0.419, 0.422, 0.418], [0.888] * 5, "supported"),
                           ([0.440, 0.440, 0.440, 0.440, 0.4547], [0.888] * 5, "inconclusive"),  # one seed not below
                           ([0.440, 0.441, 0.442, 0.443, 0.444], [0.8705] * 5, "inconclusive"),  # AUC below 0.87100
                           ([0.4470, 0.4475, 0.4480, 0.4472, 0.4478], [0.888] * 5, "inconclusive"),  # above 0.44739
                           ([0.4602, 0.4601, 0.4603, 0.4600, 0.4604], [0.888] * 5, "refuted")):
        r = rule1(bce, auc, e011_b, e011_a)
        check(r["verdict"] == want, f"rule 1: mean val BCE {r['mean_bce']:.5f}, mean AUC {r['mean_auc']:.4f} -> "
                                    f"{r['verdict']} (threshold {r['threshold']:.5f}, lowest {r['e011_lowest']:.5f}, "
                                    f"floor {r['auc_floor']:.5f})")
    e014 = [r[0] for r in FAKE_COMPARATORS["E014"]]
    for bce, want in (([0.4210, 0.4180, 0.4230, 0.4195, 0.4205], "120 epochs confirmed"),
                      ([0.4300, 0.4310, 0.4295, 0.4305, 0.4302], "reversed"),
                      ([0.4240, 0.4290, 0.4215, 0.4280, 0.4250], "not detectable with these seeds")):
        r = rule2(bce, [0.888] * 4 + [0.889], e014, [r[1] for r in FAKE_COMPARATORS["E014"]])
        check(r["verdict"] == want, f"rule 2: difference {r['bce']['diff']:+.5f}, p {r['bce']['p']:.3g} -> "
                                    f"'{r['verdict']}'")
    z = [0.0] * 5
    check(decline_rule([0.002] * 5, z, z, [0.0005] * 5)["verdict"] == "removal"
          and decline_rule([0.0021] + [0.0] * 4, z, z, z)["verdict"] == "inconclusive"
          and decline_rule([0.005] * 5, z, z, z)["verdict"] == "inconclusive"
          and decline_rule([0.0051] * 5, z, z, z)["verdict"] == "delay"
          and decline_rule(z, z, z, [0.001] * 5)["verdict"] == "inconclusive"
          and decline_rule(z, z, z, [0.0011] * 5)["verdict"] == "delay",
          "rule 3: 'within' includes 0.002 and 0.0005; 'exceeds' excludes 0.005 and 0.001")
    check(rule4([0.001] * 5, z)["choice"] == FINAL and rule4([0.0021] * 5, z)["choice"] == KEPT
          and rule4([0.002] * 5, z)["choice"] == FINAL and rule4([0.0009] + [0.004] * 4, z)["choice"] == FINAL
          and rule4([0.001] + [0.003] * 4, z)["choice"] == KEPT,
          "rule 4: 'at least 0.001' in every seed includes 0.001; 'more than 0.002' on the mean excludes 0.002")
    check([i002_status(a, b) for a, b in (("supported", "removal"), ("supported", "delay"),
                                         ("supported", "inconclusive"), ("refuted", "removal"),
                                         ("inconclusive", "delay"))] ==
          ["resolved", "mitigated", "mitigated", "still investigating", "still investigating"],
          "I002: resolved, mitigated (delay or inconclusive), still investigating (rule 1 refuted or inconclusive)")
    ep = np.arange(1, EPOCHS + 1)
    quartic = 0.89 - 1e-9 * (ep - 90.0) ** 4 - 1e-6 * (ep - 90.0) ** 2
    o = optimism(ep, quartic)
    check(abs(o["optimism"]) < 1e-9 and abs(o["fit_max_epoch"] - 90.0) < 1e-9 and o["points"] == 60,
          f"optimism of an exactly quartic curve: {o['optimism']:+.1e} (fit max at epoch {o['fit_max_epoch']:.2f}, "
          f"{o['points']} points)")
    bumpy = quartic + np.where(ep == 90, 0.0005, 0.0)
    ob = optimism(ep, bumpy)
    check(0.0004 < ob["optimism"] < 0.0005, f"a one-epoch spike of +0.0005 is mostly optimism: {ob['optimism']:+.5f}")
    # 3. the validation readout on complete fake projects: both branches of rule 4
    printed = {}
    for name, runs, want in (("EMA kept", KEEP, KEPT), ("final kept", KEEP_FINAL, FINAL)):
        with tempfile.TemporaryDirectory() as td:
            root = fake_project(Path(td), runs)
            inp = load_validation(root)
            res = validation_rules(inp)
            check(res["rule4"]["choice"] == want and not inp["flags"] and res["rule1"]["verdict"] == "supported"
                  and res["rule3"]["verdict"] == "delay" and res["i002"] == "mitigated",
                  f"{name}: rule 4 keeps {res['rule4']['choice']} (gains "
                  + ", ".join(f"{g:+.4f}" for g in res["rule4"]["gain"]) + f"); rule 1 {res['rule1']['verdict']}, "
                  f"rule 2 '{res['rule2']['verdict']}', rule 3 {res['rule3']['verdict']}, I002 {res['i002']}")
            printed[want] = report_validation(inp, res, None)
            check(test_command(want) in printed[want] and DISCLOSE_CHECKPOINT[want] in printed[want]
                  and DISCLOSE_CHECKPOINT[FINAL if want == KEPT else KEPT] not in printed[want],
                  f"{name}: the report gives the registered command and only this branch's checkpoint sentence")
    # 4. no verdict, and the checks that stop the readout
    with tempfile.TemporaryDirectory() as td:
        runs = {**KEEP, 6: {**KEEP[6], "state": "diverged"}, 8: {**KEEP[8], "state": "running"}}
        root = fake_project(Path(td), runs)
        raises(lambda: load_validation(root), NoVerdict, "e436bf34ef-s6 diverged", "a diverged run: no verdict")
    for what, kind, needle in (("final", NoVerdict, "final weights give one score"),
                               ("kept", NoVerdict, "kept EMA gives one score")):
        with tempfile.TemporaryDirectory() as td:
            root = fake_project(Path(td), {**KEEP, 5: {**KEEP[5], "constant": what}})
            raises(lambda: load_validation(root), kind, needle, f"one score for every row from the {what} checkpoint: "
                                                                "no verdict")
    with tempfile.TemporaryDirectory() as td:
        root = fake_project(Path(td), {**KEEP, 6: {**KEEP[6], "auc": 0.50003, "gain": 0.0}})
        raises(lambda: load_validation(root), NoVerdict, "final weights' val AUC is 0.500030, 0.5000 at four decimals",
               "a final val AUC of 0.5000 at four decimals with more than one score: no verdict")
    with tempfile.TemporaryDirectory() as td:
        root = fake_project(Path(td), KEEP)
        (root / "runs" / RUNS[6] / "eval" / "val_scores.npz").write_bytes(_npz_bytes("constant"))
        raises(lambda: load_validation(root), ReadoutError, "one score for every validation row, but val AUC",
               "one score with a val AUC other than 0.5: inconsistent files stop the readout")
    damaged = {
        "running": ({"state": "running"}, ReadoutError, "not every run has completed"),
        "no kept file": ({"skip": ("eval/val@ema1_best.json",)}, ReadoutError, "--checkpoint ema1_best"),
        "kept epoch": ({"kept": {"epoch": 90}}, ReadoutError, "not ema1_best at epoch"),
        "kept AUC": ({"kept": {"auc": KEEP[7]["auc"] + KEEP[7]["gain"] + 2e-5}}, ReadoutError, "by more than 1e-05"),
        "summary best": ({"best": {"epoch": 60}}, ReadoutError, "is not the first epoch with the highest auc_ema1"),
        "EMA at 120": ({"ema1_final": {"auc": 0.8}}, ReadoutError, "differs from the epoch-120 readout"),
        "weight decay": ({"cfg": {"optim.weight_decay": 0.04}}, ReadoutError, "optim.weight_decay is 0.04"),
        "readouts every 5": ({"cfg": {"runtime.ema_eval_every_epochs": 5}}, ReadoutError,
                             "runtime.ema_eval_every_epochs is 5"),
        "wrong hash": ({"run_hash": "0123456789"}, ReadoutError, "is not the queued configuration"),
    }
    for what, (change, kind, needle) in damaged.items():
        with tempfile.TemporaryDirectory() as td:
            root = fake_project(Path(td), {**KEEP, 7: {**KEEP[7], **change}})
            raises(lambda: load_validation(root), kind, needle, f"{what} stops the readout")
    with tempfile.TemporaryDirectory() as td:
        root = fake_project(Path(td), KEEP)
        p = root / "runs" / E014_RUNS[2] / "eval" / "val.json"
        p.write_text(json.dumps({**_read_json(p), "loss": 0.4260}))
        raises(lambda: load_validation(root), ReadoutError, "E014 val BCE", "a comparator value the record does not "
                                                                            "state stops the readout")
    with tempfile.TemporaryDirectory() as td:  # --validation reads no test file
        root = fake_project(Path(td), KEEP)
        for s in SEEDS:
            (root / "runs" / RUNS[s] / "eval" / "test@ema1_best.json").write_text("not json: --validation must not read")
        inp = load_validation(root)
        check(len(inp["flags"]) == 5 and all("test files exist already" in f for f in inp["flags"]),
              "--validation flags test files that exist already, without reading them")
    # 5. the test readout: both branches, the three labels of each rule, the ledger at 14 and at 19, and the flags
    aucs = [0.8920, 0.8935, 0.8950, 0.8928, 0.8942]  # above E003's DN, not distinguishable from 0.893
    for runs, chosen in ((KEEP, KEPT), (KEEP_FINAL, FINAL)):
        with tempfile.TemporaryDirectory() as td:
            root = fake_project(Path(td), runs, test={"checkpoint": chosen, "aucs": aucs})
            inp, res, test, info = load_test(root)
            r = test_readout(inp, res, test, info)
            epochs = {p["epoch"] for p in r["per_seed"]}
            check(r["checkpoint"] == chosen and not info["flags"] and info["ledger_test_accesses"] == 14
                  and r["test_rule"] == "Above E003's DN on test" and r["binding"] == "not distinguishable from 0.893"
                  and r["objective2"].startswith("not claimed")
                  and epochs == ({EPOCHS} if chosen == FINAL else {runs[s]["ema_peak"] for s in SEEDS}),
                  f"test readout, {chosen}: no flags, 14 accesses, test epochs {sorted(epochs)}, '{r['test_rule']}', "
                  f"'{r['binding']}' (mean {r['mean']:.4f}), objective 2 {r['objective2'][:11]}")
            text = report_test(inp, res, r, info)
            check(DISCLOSE_CHECKPOINT[chosen] in text and all(x in text for x in DISCLOSE_OTHER)
                  and DISCLOSE_CHECKPOINT[FINAL if chosen == KEPT else KEPT] not in text
                  and "9 test accesses before this evaluation (E001 4: " in text and "; E003 5: " in text
                  and "s4 1.26" in text,
                  f"test readout, {chosen}: only this branch's checkpoint sentence, the other disclosures, the test "
                  "history and the active hours")
            printed[f"test {chosen}"] = text
            other = "test.json" if chosen == KEPT else "test@ema1_best.json"
            (root / "runs" / RUNS[6] / "eval" / other).write_text("{}")
            raises(lambda: load_test(root), ReadoutError, "did not choose", f"{chosen} chosen: a test file of the "
                                                                            "other checkpoint stops the readout")
    for values, rule, binding in (([0.8790, 0.8800, 0.8785, 0.8795, 0.8805], "below", "below 0.893"),
                                  ([0.8830, 0.8845, 0.8820, 0.8850, 0.8835], "no difference detectable with five seeds",
                                   "below 0.893")):
        with tempfile.TemporaryDirectory() as td:
            root = fake_project(Path(td), KEEP, test={"checkpoint": KEPT, "aucs": values})
            r = test_readout(*load_test(root))
            check(r["test_rule"] == rule and r["binding"] == binding and r["objective2"].startswith("not claimed"),
                  f"test AUC mean {r['mean']:.4f}: '{r['test_rule']}' (p {r['vs_e003']['p']:.3g}), '{r['binding']}'")
    with tempfile.TemporaryDirectory() as td:
        root = fake_project(Path(td), KEEP)
        raises(lambda: load_test(root), ReadoutError, "must come first", "the test readout refuses to run before the "
                                                                         "test evaluation")
    high = [0.8990, 0.8985, 0.9001, 0.8979, 0.8995]
    for where in ("before", "after"):
        with tempfile.TemporaryDirectory() as td:
            root = fake_project(Path(td), KEEP, test={"checkpoint": KEPT, "aucs": high}, e004=where)
            inp, res, test, info = load_test(root)
            r = test_readout(inp, res, test, info)
            text = report_test(inp, res, r, info)
            check(not info["flags"] and info["ledger_test_accesses"] == 19 and r["binding"] == "above 0.893"
                  and r["vs_e004"] is not None and "rigor review" in r["objective2"]
                  and "The claim needs the rigor review." in text
                  and (("came after this one" in info["history"]) == (where == "after"))
                  and (("; E004 5: " in info["history"]) == (where == "before"))
                  and f"{9 if where == 'after' else 14} test accesses before" in info["history"],
                  f"E004's registered evaluation {where} this one: 19 accesses expected, no flags; objective 2: "
                  f"{r['objective2']}")
    with tempfile.TemporaryDirectory() as td:
        root = fake_project(Path(td), KEEP, test={"checkpoint": KEPT, "aucs": high})
        inp, res, test, info = load_test(root)
        r = test_readout(inp, res, test, info)
        text = report_test(inp, res, r, info)
        check(r["binding"] == "above 0.893" and r["vs_e004"] is None and "waits for E004" in r["objective2"]
              and "The claim needs the rigor review." in text,
              f"above 0.893 before E004's evaluation exists: {r['objective2']}")
    with tempfile.TemporaryDirectory() as td:
        root = fake_project(Path(td), KEEP, test={"checkpoint": KEPT, "aucs": high}, e004="before")
        (root / "runs" / E004_RUNS[3] / "eval" / "test.json").unlink()
        inp, res, test, info = load_test(root)
        r = test_readout(inp, res, test, info)
        check(r["vs_e004"] is None and "waits for E004" in r["objective2"]
              and any("E004's registered evaluation is incomplete" in x for x in info["flags"])
              and any("19 test accesses, not the 14" in x for x in info["flags"]),
              "an incomplete E004 evaluation is flagged and the claim waits")
    with tempfile.TemporaryDirectory() as td:
        before = [ledger_entry(E019_RUNS[1], FINAL, "a look", 0.89)]
        after = [ledger_entry(RUNS[5], "ema5_best", "again", 0.8911)]
        root = fake_project(Path(td), KEEP, test={"checkpoint": KEPT, "aucs": aucs}, extra_before=before,
                            extra_ledger=after)
        (root / "runs" / RUNS[8] / "eval" / "test@ema5_best.json").write_text("{}")
        other = root / "runs" / EXPERIMENT / "0123456789-s1" / "eval"
        other.mkdir(parents=True)
        (other / "test.json").write_text("{}")
        p = root / "runs" / RUNS[4] / "eval" / "test@ema1_best.json"
        p.write_text(json.dumps({**_read_json(p), "n": 3999}))
        _, _, _, info = load_test(root)
        f, h = info["flags"], info["history"]
        want = {"an access outside the registered runs": "outside E001's 4, E003's 5, E004's 5 registered runs",
                "a second access of one run": "2 test accesses in the ledger",
                "its checkpoint": "checkpoint 'ema5_best', not ema1_best", "its reason": "ledger reason differs",
                "its AUC": "ledger AUC 0.8911 != eval/test@ema1_best.json",
                "the ledger total": "16 test accesses, not the 14",
                "another test file in a run": "other test files (test@ema5_best.json)",
                "differing rows": "the five test files report different rows"}
        missing = [k for k, v in want.items() if not any(v in x for x in f)]
        missing += [] if any(x.startswith(f"{EXPERIMENT}/0123456789-s1: test files exist") for x in f) else [
            "a test file of another run in the folder"]
        missing += [] if ("10 test accesses before" in h and "other 1 (flagged)" in h
                          and "Other accesses after this evaluation's first one (flagged): 1" in h) else ["the history"]
        check(not missing, f"hygiene flags ({len(f)}): an outside access, a second access with another checkpoint, "
                           "reason and AUC, the total, other test files in a run and in the folder, differing rows; "
                           "the history names the outside access before and the one after"
              + (f"; missing: {missing}" if missing else ""))
    with tempfile.TemporaryDirectory() as td:
        root = fake_project(Path(td), KEEP, test={"checkpoint": KEPT, "aucs": aucs})
        p = root / "runs" / RUNS[7] / "eval" / "test@ema1_best.json"
        p.write_text(json.dumps({**_read_json(p), "auc_ci_low": 0.5}))
        _, _, _, info = load_test(root)
        check(any("recomputed from test@ema1_best_scores.npz" in x for x in info["flags"]),
              "a stored DeLong CI that the scores do not reproduce (labmind.stats.auc_ci) is flagged")
    # 6. the registration: disclosures, reasons and wording are the record's; the run ids are the config's
    try:
        reg = registered_text()
        check(reg["disclose"] == [norm(x) for x in DISCLOSE],
              f"the {len(DISCLOSE)} disclosures equal the record's 'Disclosed with the result' (whitespace normalized; "
              f"{RECORD})")
        check(reg["reasons"] == {k: norm(v) for k, v in REASONS.items()},
              "the two test reasons (ema1_best, final) equal the record's commands")
        check(reg["command_runs"] == [RUNS[s] for s in SEEDS], "the record's test command names the five run ids")
        missing = [p for p in REGISTERED_PHRASES if norm(p) not in reg["flat"]]
        check(not missing, f"the record still words the {len(REGISTERED_PHRASES)} rules this code implements"
              + (f"; missing: {[m[:60] for m in missing]}" if missing else ""))
        stated = [v for v in STATED.values() for v in (v if isinstance(v, tuple) else (v,)) if isinstance(v, str)]
        absent = [v for v in stated if v not in reg["flat"]]
        check(not absent and "epochs 88, 86 and 85" in reg["flat"],
              f"the {len(stated)} comparator values in STATED appear in the record" + (f"; absent: {absent}" if absent
                                                                                       else ""))
    except Exception as e:  # noqa: BLE001 - the record missing or unreadable
        check(False, f"could not read the registered text from {RECORD}: {e}")
    try:
        spec = importlib.util.spec_from_file_location("e004_test_readout", ROOT / "analysis" / "e004_test_readout.py")
        e004 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(e004)
        check(e004.REASON == E004_REASON and e004.E001_REASON == E001_REASON and e004.E003_REASON == E003_REASON
              and list(e004.RUNS.values()) == list(E004_RUNS.values())
              and list(e004.E003_RUNS.values()) == list(E003_RUNS.values())
              and set(e004.PRIOR) == set(E001_RUNS.values()) | set(E003_RUNS.values()),
              "E001's, E003's and E004's runs and reasons equal analysis/e004_test_readout.py's")
    except Exception as e:  # noqa: BLE001
        check(False, f"could not compare with analysis/e004_test_readout.py: {e}")
    try:
        from labmind.config import config_hash, load_config

        h = config_hash(load_config(ROOT / CONFIG))
        check(h == HASH, f"run ids {EXPERIMENT}/{HASH}-s4..s8: the hash of {CONFIG} is {h}")
    except Exception as e:  # noqa: BLE001
        check(False, f"could not hash {CONFIG}: {e}")
    if torch_before:
        print("  [skip] torch was loaded before the selftest started: the import check needs a fresh process "
              "(python analysis/i002_final_readout.py --selftest)")
    else:
        check("torch" not in sys.modules and "higgs.evaluate" not in sys.modules,
              "neither torch nor higgs.evaluate loaded (the test mode and the run-file checks)")
    for key, title in ((KEPT, "--validation, rule 4 keeps the EMA"), (FINAL, "--validation, rule 4 keeps the final "
                                                                              "weights"),
                       (f"test {KEPT}", "the test readout, checkpoint ema1_best"),
                       (f"test {FINAL}", "the test readout, checkpoint final")):
        if key in printed:
            print(f"\n    SYNTHETIC NUMBERS (selftest), NOT A RESULT: {title}\n"
                  + "\n".join("    | " + x for x in printed[key].splitlines()))
    print(f"\nselftest {'PASSED' if ok else 'FAILED'}")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--validation", action="store_true",
                    help="rules 1-4 on validation files only, before any test look (reads no test file)")
    ap.add_argument("--selftest", action="store_true", help="synthetic runs only (reads no run directory)")
    ap.add_argument("--threads", type=int, default=3, help="CPU threads for the checkpoint passes (default 3)")
    ap.add_argument("--json", help="also write the readout to this file")
    ap.add_argument("--root", type=Path, default=ROOT,
                    help="project root (default: this project; the tests point it at fake projects)")
    ap.add_argument("--no-checkpoints", action="store_true",
                    help="--validation without the checkpoint passes (tests: no data, no torch)")
    args = ap.parse_args(argv)
    if args.selftest:
        return selftest()
    root = args.root.resolve()
    try:
        if args.validation:
            inp = load_validation(root)
            res = validation_rules(inp)
            passes = None if args.no_checkpoints else checkpoint_passes(inp, args.threads)
            text = report_validation(inp, res, passes)
            out = {"mode": "validation", "rules": res, "checkpoint_passes": passes, "flags": inp["flags"],
                   "runs": inp["runs"], "comparators": inp["comparators"]}
        else:
            inp, res, test, info = load_test(root)
            r = test_readout(inp, res, test, info)
            text = report_test(inp, res, r, info)
            out = {"mode": "test", "readout": r, "rules": res, "info": info, "reason": REASONS[r["checkpoint"]]}
    except NoVerdict as e:
        print("NO VERDICT (E022, No verdict): " + "; ".join(e.reasons) + ". The experiment has no verdict and no test "
              "evaluation; its evidence goes to I003 and the next step is decided anew.")
        if not args.validation:
            found = [f"{RUNS[s]}: {p.name}" for s in SEEDS for p in sorted(((root / "runs" / RUNS[s] / "eval")
                                                                            .glob("test*")))]
            if found:
                print("FLAG: test files exist although no test evaluation is registered for this outcome: "
                      + ", ".join(found))
        return 3
    except ReadoutError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    print(text)
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1, default=float) + "\n")
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

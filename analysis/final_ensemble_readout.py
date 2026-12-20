"""E045: the registered readout of the final model, chosen on validation and evaluated once on test.

Written on 2026-12-19 with E045's registration (memory/experiments/E045-final-ensemble-q018-s-transformer-seeds.md,
"Hypothesis and prediction" and "Setup"), while queue q018 trains the screens of E034 and E041 and before any of their
results was read; checked on fake runs, fake score files and fake data only (--selftest, which
tests/test_final_ensemble_readout.py runs).

    python analysis/final_ensemble_readout.py --selftest            # fake runs in a temporary folder; reads no run
    python analysis/final_ensemble_readout.py --validate            # after q018 and its CPU readouts: the selection
    python analysis/final_ensemble_readout.py --test --model <key>  # after the commit: the chosen model, once

--validate and --test run on the CPU only (torch threads --threads, default 3), from the project root:
    OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 nice -n 10 .venv.nosync/bin/python analysis/final_ensemble_readout.py --validate

THE RULE (E045, Setup, with the amendments of 2026-12-19 at the end of the Setup of E034 and E041; --selftest checks
that the records still contain the sentences of RULE_PHRASES)
  Members, each at its kept 1-epoch EMA (ema1_best); scores combine as the mean of probabilities. E031: E028's five
  networks, i003-final/1732524321-s4 to -s8. T: the q018 seeds of the variant V, e034-objformer/b3446b2f12-s1 to -s3
  (E034) or e041-objformer-pairs/da6f2828b5-s1 to -s3 (E041).
  V: a variant qualifies if its rule 1 holds against E035 (gain >= 0.0005 and more than twice the pooled seed SD; the
  gain is its mean kept EMA-1 val AUC minus E035's) and its three-seed mean kept EMA-1 val AUC is above the compute bar
  at its measured c (c = the mean training time per seed, summary.json session_seconds, over E028's 5,421 s; the bar is
  interpolated linearly through 0.89878, 0.90026, 0.90076, 0.90101 and 0.90116 at c = 1 to 5). If both qualify, V is
  E041 when its mean exceeds E034's by at least 0.0002 and the mean of the seed-paired differences exceeds twice its SE
  (SD over the square root of 3), otherwise E034. If one qualifies, V is that one; if a seed of V did not finish, T is
  formed from the seeds that did, provided at least two did. If neither qualifies, there is no T, and the candidates
  reduce to C2 and E031 over E033's eight copies (called C2x8 here).
  Candidates, by inference cost: C1 = T; C2 = E031; C3 = M = 1/2 T + 1/2 E031; C4 = M8 = M with every member's
  probability averaged over E033's eight symmetry copies of each event. No other weights, members or mixtures.
  Selection on all validation rows: B is the candidate with the highest val AUC; the chosen model is the cheapest
  candidate whose val AUC lies below B's by less than 0.0002, or by no more than twice the paired DeLong SE of their
  difference; B always qualifies.
  Uncertainty beside the chosen model's val AUC and its differences from E031 and from E028's mean network: the paired
  DeLong SE and a leave-one-seed-out jackknife within each architecture (the variance is the sum of the two parts).
  Cost: training in E028 runs (E031 five; T n x c; M both) and inference multiply-adds per event (1.61M per E034
  network, 1.68M per E041 network, 1.06M per MLP; with the eight copies, eight times as much).
  Test, once, the chosen model only: its transformer members scored by higgs.evaluate --split test --checkpoint
  ema1_best --device cpu --reason "..." (the ledger records each); E028's existing test@ema1_best scores read by this
  script only, which records the reads; before any test AUC: each member's checkpoint sha256 as at the selection, each
  member's test AUC equal to its ledger entries, the same test rows and labels in every file. Registered comparisons:
  paired DeLong against each of E028's five networks (mean and range of the differences, with the jackknife SE) and
  against 0.893, worded as better at higher compute, with the cost. No other mixture is read on test.

READINGS, where the words leave room (fixed here before any q018 result was read)
   1. The kept EMA-1 val AUC that rule 1, the bar and the E041-E034 comparison read is summary.json ema.best.ema1.auc,
      as the screens' rules read it (E034 and E041, Rule; q018). Every finished q018 seed (both variants) needs its CPU
      readout (eval/val@ema1_best.json, higgs.evaluate --device cpu), which must agree with it within 1e-5 (E033's
      precondition), or the readout stops. The candidates' AUCs come from the score files.
   2. A seed's training time is summary.json session_seconds. A resumed run (status.json resumes > 0) records only its
      last session there, so its summary.json active_seconds (labmind's active time over all sessions) is used instead,
      and the output says so. c is the mean over the finished seeds divided by 5,421 s, the registered number; the mean
      of E028's seeds 4, 5, 6 and 8 in their summary.json (5,421.35 s) must round to it, and a bar decision that would
      differ with the unrounded mean is reported.
   3. "Above the bar": mean > bar. No bar is registered outside c in [1, 5]: there the readout stops (no extrapolation)
      if rule 1 holds; if rule 1 fails, the variant does not qualify whatever its c.
   4. Finished: status.json state "completed". "failed" and "diverged": did not finish. "missing", "running",
      "interrupted" and any other state: pending, and the readout waits. A variant with fewer than two finished seeds is
      not formed and does not qualify. With a seed missing, the means read the finished seeds, the pooled SD their
      variance, and the E041-E034 paired differences the seeds finished in both (SE = SD / sqrt(n)); with fewer than two
      such seeds the paired clause fails and V is E034. T is the mean of its finished seeds, so with two seeds M gives
      each transformer 1/4 (1/2 T), not 1/6.
   5. B: the highest val AUC; an exact tie goes to the cheaper candidate. "Below B's by less than 0.0002":
      AUC(B) - AUC(X) < 0.0002; "by no more than twice the paired DeLong SE": AUC(B) - AUC(X) <= 2 x the SE of the
      paired difference (labmind.stats.delong_test, all validation rows). AUCs: labmind.metrics.roc_auc, as E031
      computed them.
   6. "Cheapest": the inference multiply-adds per event of the members a candidate holds (with two T seeds C1 holds two
      transformers).
   7. E028's networks are read from their existing eval/val@ema1_best and test@ema1_best score files (higgs.evaluate,
      2026-12-17; the files record no device; their val AUCs equal summary.json's training-time values to the last
      digit), as E031 read them and as the record prescribes for test. The eight copies of every member are scored on
      the CPU by this script, with E033's code, on the validation rows only; copy 0 must reproduce the stored scores
      (1e-4 in probability, 1e-5 in AUC).
   8. Jackknife: deleting a network deletes it everywhere in the statistic, from the chosen model and from the
      references (E031, E028's mean network). Per architecture, var = (n - 1) / n x sum (v_i - mean v)^2 over its
      delete-one values; the two parts are summed. A part the statistic does not depend on contributes 0.
   9. "E028's mean network": the mean of the five networks' AUCs (E031's "mean member"); the DeLong SE of the chosen
      model's difference from it is that of the linear combination AUC(chosen) - 1/5 sum_j AUC(E028_j).
  10. On test, "no other mixture is ever read": the AUC of E031 is not computed there (unless E031 is the chosen model),
      and of the jackknife's delete-one ensembles only the variances are kept, not their AUCs.
  11. "Against 0.893": the chosen model's test AUC minus 0.893 with its DeLong SE, worded "better than 0.893 at higher
      compute" with the cost when it is above, "not above 0.893" otherwise. "E028's 0.89905" (the hypothesis) is the
      mean of E028's five test AUCs (E028, Results); the readout prints the difference from 0.89905.
  12. The E031 comparison of the amendments (item 1) belongs to the screens' readout and is not computed here.
  13. The eight-copy scores of the validation rows are cached outside the run directories, in
      runs/_e045_sym8/<experiment>/<hash>-s<seed>/ (git-ignored; labmind skips directories whose names start with "_"),
      each with its checkpoint's sha256; --cache-dir moves the cache. --test reads the cache and never recomputes it.
  14. "Before any test AUC is printed": the checkpoints' sha256 are compared with the selection's before --test prints
      the higgs.evaluate command and again before it reads a test file; that command discards higgs.evaluate's printout
      (> /dev/null; it prints each member's test AUC, which the json files and the ledger keep), so the first test AUC
      printed is this script's, after all its checks. "The same 500,000 test rows with the same labels": every test
      file's n is the protocol's test count and its labels equal those of E028's files; y.npy's test rows are not read.
  15. Committed before the test look (CLAUDE.md; E045, Setup): the script, E045's record and the selection (git,
      read only); reports/*/data/ is git-ignored, so the selection is added with git add -f.
  16. Recorded numbers the real files must reproduce, or the readout stops (KNOWN_VAL, E033_MEAN8, KNOWN_TEST): E031
      0.901158 and E028's mean member 0.898784 (E031), E035's mean 0.89668 (E041), E033's eight-copy AUC of each E028
      seed and of the five seeds (E033's output, within 1e-6) and, on test, E028's mean test AUC 0.89905 (E028),
      checked before any AUC of the chosen model.

FILES
  --validate reads, for E028's five runs, E035's three and q018's six: config.yaml (hash, name and seed), meta.json,
  status.json and summary.json; for the members and q018's finished seeds also checkpoints/ema1_best.pt (epoch, val
  AUC, sha256) and eval/val@ema1_best.json and _scores.npz; data/processed/manifest.json, y.npy's validation rows, and
  X.npy's training rows (the ranges of the angle columns, as in training) and validation rows (scored). Every file it
  opens passes _guard, which refuses a name containing "test"; every data row passes _rows, which refuses a row at or
  after the end of the validation rows. It writes the eight-copy cache and the selection,
  reports/E045-final-ensemble-q018-s-transformer-seeds/data/e045_selection.json (--selection): every number of the
  rule, the variant, the candidates, the chosen model, its members and each member's checkpoint sha256. A selection
  with the same result is left as it is; one with another result is replaced only with --overwrite, never once the test
  readout exists.
  --test --model <key> refuses without the selection, for any key but the chosen one, and once its output exists;
  requires the script, the selection and E045's record to be committed; recomputes the selection from the validation
  files and the cache and requires it to equal the saved one; then opens only the chosen model's members' test files,
  E028's five test@ema1_best files and the test ledger, checks them, and writes
  reports/E045-final-ensemble-q018-s-transformer-seeds/data/e045_test_readout.json (--out) with every read recorded.
  If a check stops it after it opened a test file, it appends the files it opened (with their sha256) and the reason
  to e045_stopped_attempts.jsonl beside --out, and prints no AUC of the chosen model.
  If the transformer members' test files are missing, it prints the one higgs.evaluate command that writes them.

C4 (and C2x8) ON TEST: the file contract of the future higgs.evaluate option (E045: "an option of higgs.evaluate, added
and tested before the test look"; not added by this script). Python: evaluate_run(..., symmetry_copies=8); command line:
python -m higgs.evaluate <runs> --split test --checkpoint ema1_best --symmetry-copies 8 --device cpu --reason "...".
It scores E033's eight copies of every test row (the group of higgs.symmetry built from the protocol's training rows,
SymmetryGroup.from_data, as in training, E033 and this script) and writes into each run directory
eval/test@ema1_best_sym8.json and eval/test@ema1_best_sym8_scores.npz: y (uint8, n), copies (float32, (8, n),
element k of higgs.symmetry in row k, k = 0 the events as given) and score (float32: the float64 mean of the eight
copies, cast); the json carries split "test", checkpoint "ema1_best_sym8", epoch, n, auc (roc_auc of the float64
mean of the copies) and symmetry {copies: 8, half_periods: {column: value}}; the ledger entry's checkpoint is
"ema1_best_sym8". This script detects the option by a parameter "symmetry_copies" of higgs.evaluate.evaluate_run; until
it exists, --test refuses a chosen model with copies, before opening any test file. The validation cache has the same
layout (val@ema1_best_sym8).

Exit codes: 0 done (or --selftest passed), 1 --selftest failed, 2 a check failed or the request was refused,
3 waiting for inputs (the commands that produce them are printed).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "3")  # before numpy and torch: the GPU and other CPU jobs may be busy

import argparse  # noqa: E402
import contextlib  # noqa: E402
import hashlib  # noqa: E402
import inspect  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import statistics  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
import zlib  # noqa: E402
from dataclasses import dataclass, field  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Callable  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "analysis"))

from labmind.config import config_hash, load_config, load_yaml  # noqa: E402
from labmind.metrics import roc_auc  # noqa: E402
from labmind.project import Project, ProjectError, load_project  # noqa: E402
from labmind.stats import _fast_delong, auc_ci, delong_test  # noqa: E402
from labmind.tracking.ledger import ledger_path, read_ledger  # noqa: E402
from labmind.util import utcnow_iso  # noqa: E402

from higgs.data import FEATURE_NAMES, PAPER_RANGES  # noqa: E402
from higgs.symmetry import N_ELEMENTS, SymmetryGroup  # noqa: E402
from higgs.train import predict  # noqa: E402

import e033_symmetry_average as e033  # noqa: E402  (E033's transformations: load_network, LABELS, I002's half-periods)

# ---------------------------------------------------------------- the registration
EXPERIMENT = "E045-final-ensemble-q018-s-transformer-seeds"
SCRIPT_REL = "analysis/final_ensemble_readout.py"
RECORD_REL = f"memory/experiments/{EXPERIMENT}.md"
REPORT_DATA = f"reports/{EXPERIMENT}/data"
QUEUE = "queue/q018-objformer-screens.yaml"
RECORDS = {"E045": EXPERIMENT, "E034": "E034-transformer-over-the-six-objects-with-th",
           "E041": "E041-object-transformer-with-part-pair-featur"}
CHECKPOINT = "ema1_best"
SYM8 = f"{CHECKPOINT}_sym8"  # the eight-copy readout's name in files and in the ledger
SYM8_OPTION = "symmetry_copies"  # the parameter of higgs.evaluate.evaluate_run that a future option adds
assert e033.CHECKPOINT == CHECKPOINT and N_ELEMENTS == 8 == len(e033.LABELS)

DONE = "completed"
NOT_FINISHED = ("failed", "diverged")  # E045: the seed "does not finish"
E028_SECONDS = 5421.0  # E034/E041, amendment 2: "E028's 5,421 s (the mean of seeds 4, 5, 6 and 8 ...)"
E028_SECONDS_SEEDS = (4, 5, 6, 8)
COMPUTE_BAR = {1: 0.89878, 2: 0.90026, 3: 0.90076, 4: 0.90101, 5: 0.90116}  # decision log 2026-12-17 (amendment 2)
RULE1_GAIN, RULE1_SDS = 5e-4, 2.0  # rule 1: "Gain >= 0.0005 and more than twice the pooled seed standard deviation"
E041_MARGIN, E041_SES = 2e-4, 2.0  # E045: "by at least 0.0002" and "exceeds twice its standard error"
MIN_SEEDS = 2  # E045: "provided at least two did"
SELECT_MARGIN, SELECT_SES = 2e-4, 2.0  # E045: "by less than 0.0002, or by no more than twice the paired DeLong SE"
MACS = {"E034": 1_610_000, "E041": 1_680_000, "MLP": 1_060_000}  # multiply-adds per event (configs, E045's C1-C3)
REFERENCE = 0.893  # E045: "and against 0.893"
PREDICTION_VAL = 5e-4  # E045: "M at least +0.0005 above the better of T and E031 on validation"
PREDICTION_TEST = (0.89905, 0.003)  # E045: "test AUC more than 0.003 above E028's 0.89905"

CPU_TOL = 1e-5  # a CPU readout against summary.json's kept value (E033's CHECK_TOL)
FILE_TOL = 1e-9  # a score file's AUC against its json and its ledger entries
COPY0_TOL = 1e-4  # copy 0 against the stored scores, in probability (E033: 1.3e-5 for E028, MPS against CPU)
HALF_TOL = 5.01e-8  # the group's half-periods against I002's (E033)
# E033's output (reports/E033-eight-copy-symmetry-averaging-of-e028-at/data/e033_symmetry_average.json; CPU, torch
# 2.11.0, 3 threads, the code this script reuses): each seed's eight copies (seeds/<run>/mean8/auc; E033, Results:
# 0.89950, 0.89970, 0.89973, 0.89987, 0.89985) and the five seeds' (ensemble/five_seeds_eight_copies; Results: 0.901542)
E033_MEAN8 = {4: 0.8994951190835152, 5: 0.899700743126254, 6: 0.8997333782057708, 7: 0.8998662816133316,
              8: 0.899848647884908}
E033_TOL = 1e-6  # the same code and checkpoints on the CPU: only the order of floating-point sums may differ
KNOWN_VAL = {  # recorded numbers the real validation files must reproduce: (value, tolerance, where)
    "E031": (0.901158, 5.1e-7, "E031, Results: the five networks' mean probability"),
    "E028_mean_network": (0.898784, 5.1e-7, "E031, Results: the mean member"),
    "E035_mean": (0.89668, 5.1e-6, "E035 and E041: E035's kept EMA-1 val AUC, 0.89668 +- 0.00012"),
    "C2x8": (0.9015416929463301, E033_TOL, "E033's output: the five seeds' eight copies (Results: 0.901542)"),
}
KNOWN_TEST = {"E028_mean_test": (0.89905, 5.1e-6, "E028, Results: test AUC 0.89905 +- 0.00016 over the five seeds")}

PREFIX = "OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 nice -n 10 .venv.nosync/bin/python"


@dataclass(frozen=True)
class Group:
    key: str
    name: str  # experiment.name
    hash: str  # labmind.config.config_hash of the config (--selftest recomputes it)
    seeds: tuple[int, ...]
    arch: str  # the key of MACS
    config: str  # under configs/

    def run_id(self, seed: int) -> str:
        return f"{self.name}/{self.hash}-s{seed}"


E028 = Group("E028", "i003-final", "1732524321", (4, 5, 6, 7, 8), "MLP", "modern/i003_final.yaml")
E035 = Group("E035", "i006-control", "92e932d6a4", (1, 2, 3), "MLP", "modern/i006_control.yaml")
VARIANTS = {"E034": Group("E034", "e034-objformer", "b3446b2f12", (1, 2, 3), "E034", "modern/e034_objformer.yaml"),
            "E041": Group("E041", "e041-objformer-pairs", "da6f2828b5", (1, 2, 3), "E041",
                          "modern/e041_objformer_pairs.yaml")}
GROUPS = {g.key: g for g in (E028, E035, *VARIANTS.values())}


@dataclass(frozen=True)
class Part:
    weight: float
    group: str  # "T" (the transformer seeds of V) or "E" (E028's five networks)
    copies: bool  # each member's probability averaged over E033's eight copies


LABELS = {"C1": "T: the transformer seeds of V", "C2": "E031: E028's five networks",
          "C3": "M = 1/2 T + 1/2 E031", "C4": "M8: M with every member averaged over E033's eight copies",
          "C2x8": "E031 over E033's eight copies (no T)"}

# The records' sentences the rule above quotes (--selftest: each must be in its record, whitespace aside)
RULE_PHRASES = {
    "E045": [
        "a variant qualifies if its rule 1 holds against E035 and its three-seed mean kept EMA-1 val AUC is above the "
        "compute bar at its measured c;",
        "if both qualify, V is E041 when its three-seed mean exceeds E034's by at least 0.0002 and the mean of the "
        "three seed-paired differences exceeds twice its standard error (SD over the square root of 3); otherwise V is "
        "E034, the cheaper;",
        "if one qualifies, V is that one; if a seed of V does not finish, T is formed from the seeds that did, "
        "provided at least two did;",
        "if neither qualifies, there is no T, and the candidates reduce to C2 and E031 over E033's eight copies.",
        "C1 = T: three transformers, 4.83M multiply-adds per event for E034, 5.04M for E041;",
        "C2 = E031: five MLPs, 5.30M;",
        "C3 = M = ½T + ½E031: each transformer weighs 1/6 and each MLP 1/10, about 10.1M;",
        "C4 = M8: M with each member's probability averaged over E033's eight symmetry copies of every event",
        "eight times C3's cost.",
        "No other weights, members or mixtures are scored for this decision.",
        "Selection on validation (all 500,000 rows): let B be the candidate with the highest val AUC. The chosen model "
        "is the cheapest candidate whose val AUC lies below B's by less than 0.0002, or by no more than twice the "
        "paired DeLong SE of their difference on the validation rows; B itself always qualifies.",
        "the paired DeLong SE over the validation rows, and a leave-one-seed-out jackknife within each architecture "
        "(three delete-one ensembles for T, five for E031, the variance being the sum of the two)",
        "training in E028 runs (E031 five; T three times V's c, about 3.7 for E034; M about 8.7 for E034)",
        "E028's five networks' existing `test@ema1_best` scores (seen on 2026-12-17) are read only by the readout "
        "script, which records the reads in its output",
        "before any test AUC is printed: each member's checkpoint sha256 equals the one recorded at the validation "
        "selection, each member's test AUC equals its ledger entry, and every score file covers the same 500,000 test "
        "rows with the same labels;",
        "registered comparisons on test: the chosen model against each of E028's five networks by paired DeLong on the "
        "same events (mean and range of the differences, with the jackknife SE beside them), and against 0.893, worded "
        "as better at higher compute, with the cost;",
        "no other mixture is ever read on test.",
        "Prediction: M (Setup) at least +0.0005 above the better of T and E031 on validation, and the chosen model's "
        "test AUC more than 0.003 above E028's 0.89905.",
    ],
    "E034": [
        "1. Gain >= 0.0005 and more than twice the pooled seed standard deviation: the architecture helps",
        "2. The compute bar at the screen's cost: c is the mean training time per seed (summary.json "
        "`session_seconds`) over E028's 5,421 s (the mean of seeds 4, 5, 6 and 8; seed 7 wrote diagnostics), and the "
        "bar is interpolated linearly between the c-seed E028 ensembles of the decision log (0.89878 at c = 1; "
        "0.90026, 0.90076, 0.90101 and 0.90116 at c = 2-5).",
        "3. Adoption without the 120-epoch run: if rule 1 holds and the three-seed mean kept EMA-1 val AUC is above "
        "the bar at the measured c, the 40-epoch model may enter the final model as it is (E045, which also decides "
        "between E034 and E041)",
        "The screen reports the mean of seeds 2-3 beside the three-seed mean.",
    ],
    "E041": [
        "the measure is the kept 1-epoch EMA's val AUC, and gain = its mean minus E035's.",
        "1. Gain >= 0.0005 and more than twice the pooled seed standard deviation: supported.",
        "2. The compute bar at the screen's cost: c is the mean training time per seed (summary.json "
        "`session_seconds`) over E028's 5,421 s (the mean of seeds 4, 5, 6 and 8; seed 7 wrote diagnostics), and the "
        "bar is interpolated linearly between the c-seed E028 ensembles of the decision log (0.89878 at c = 1; "
        "0.90026, 0.90076, 0.90101 and 0.90116 at c = 2-5).",
        "3. Adoption without the 120-epoch run: if rule 1 holds and the three-seed mean kept EMA-1 val AUC is above "
        "the bar at the measured c, the 40-epoch model may enter the final model as it is (E045, which also decides "
        "between E034 and E041)",
    ],
}

T0 = time.time()


def _log(msg: str) -> None:
    print(f"[{time.time() - T0:6.0f} s] {msg}", file=sys.stderr, flush=True)


class ReadoutError(RuntimeError):
    """A check failed, or the request is refused (exit code 2)."""


class Waiting(RuntimeError):
    """Inputs are missing (exit code 3); ``commands`` produce them."""

    def __init__(self, message: str, commands: list[str] | tuple[str, ...] = ()):
        super().__init__(message)
        self.commands = list(commands)


@dataclass
class World:
    """Where the readout reads: the real project, or a fake one (--selftest)."""
    root: Path
    data: Path  # X.npy, y.npy, manifest.json
    train: tuple[int, int]
    val: tuple[int, int]
    test: tuple[int, int]
    cache: Path  # the eight-copy validation scores
    half_periods: dict[str, float]  # the azimuthal columns' half-periods the group must have
    e033: dict[int, float] = field(default_factory=dict)  # E028's eight-copy val AUC per seed (E033)
    known_val: dict = field(default_factory=dict)
    known_test: dict = field(default_factory=dict)
    require_commit: bool = True

    @property
    def n_val(self) -> int:
        return self.val[1] - self.val[0]

    @property
    def n_test(self) -> int:
        return self.test[1] - self.test[0]


def real_world(root: Path = ROOT, cache: Path | None = None) -> World:
    return World(root=root, data=root / "data" / "processed", train=tuple(PAPER_RANGES["train"]),
                 val=tuple(PAPER_RANGES["val"]), test=tuple(PAPER_RANGES["test"]),
                 cache=Path(cache) if cache else root / "runs" / "_e045_sym8",
                 half_periods=dict(e033.I002_HALF_PERIODS), e033=dict(E033_MEAN8), known_val=dict(KNOWN_VAL),
                 known_test=dict(KNOWN_TEST), require_commit=True)


def default_selection(root: Path) -> Path:
    return root / REPORT_DATA / "e045_selection.json"


def default_test_out(root: Path) -> Path:
    return root / REPORT_DATA / "e045_test_readout.json"


# ---------------------------------------------------------------- reading files: never a test file outside --test
_ALLOWED: set[str] = set()  # the real paths of the test files --test may open; empty at every other time
_TEST_OPENED: list[str] = []  # the test files _guard let through (real paths), for --test's record of its reads


def _guard(path: Path | str) -> Path:
    path = Path(path)
    if "test" in path.name:
        rp = os.path.realpath(path)
        if rp not in _ALLOWED:
            raise ReadoutError(f"refusing to open {path}: a test file outside the test readout of the chosen model")
        _TEST_OPENED.append(rp)
    return path


def read_json(path: Path) -> Any:
    return json.loads(_guard(path).read_text())


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(_guard(path)) as z:
        return {k: z[k] for k in z.files}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(_guard(path), "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_array(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def load_payload(path: Path) -> dict:
    return torch.load(_guard(path), map_location="cpu", weights_only=True)


def _rows(world: World, name: str, start: int, stop: int) -> np.ndarray:
    """Rows [start, stop) of data/processed/<name>.npy (memory-mapped); nothing at or after the validation rows' end."""
    if not 0 <= start <= stop <= world.val[1]:
        raise ReadoutError(f"refusing rows [{start:,}, {stop:,}) of {name}.npy: no row at or after {world.val[1]:,} "
                           "(the test rows) is read")
    return np.load(_guard(world.data / f"{name}.npy"), mmap_mode="r")[start:stop]


def _finite(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _rel(world: World, path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(world.root.resolve()))
    except ValueError:
        return str(path)


def _jsonable(x: Any) -> Any:
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (set, frozenset)):
        return sorted(x)
    if isinstance(x, Path):
        return str(x)
    raise TypeError(f"not JSON-serializable: {type(x)}")


def canonical(x: Any) -> Any:
    """``x`` as it reads back from JSON (string keys, lists, Python floats)."""
    return json.loads(json.dumps(x, default=_jsonable))


def differences(a: Any, b: Any, path: str = "", out: list[str] | None = None, limit: int = 12) -> list[str]:
    """Paths at which two JSON values differ (floats exactly; NaN equals NaN)."""
    out = [] if out is None else out
    if len(out) >= limit:
        return out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append(f"{path}/{k}: only in the {'saved' if k in a else 'recomputed'} selection")
            else:
                differences(a[k], b[k], f"{path}/{k}", out, limit)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path}: {len(a)} entries saved, {len(b)} recomputed")
        for i, (u, v) in enumerate(zip(a, b)):
            differences(u, v, f"{path}[{i}]", out, limit)
    elif not (a == b or (isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b))):
        out.append(f"{path}: saved {a!r}, recomputed {b!r}")
    return out


def _write_json(path: Path, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(doc, indent=1, default=_jsonable) + "\n")
    os.replace(tmp, path)


def _project(world: World) -> Project:
    try:
        return load_project(world.root)
    except ProjectError:
        return Project(root=world.root)


# ---------------------------------------------------------------- the rule, as pure functions
def pooled_sd(a: list[float], b: list[float]) -> float:
    """The pooled seed SD of two groups (q015_q016_rules.py's formula)."""
    na, nb = len(a), len(b)
    return math.sqrt(((na - 1) * statistics.variance(a) + (nb - 1) * statistics.variance(b)) / (na + nb - 2))


def rule1(kept: list[float], e035: list[float]) -> dict:
    """Rule 1 of E034 and E041 against E035: gain >= 0.0005 and gain > 2 x the pooled seed SD."""
    gain = statistics.mean(kept) - statistics.mean(e035)
    psd = pooled_sd(kept, e035)
    return {"gain": gain, "pooled_sd": psd, "gain_at_least_0.0005": gain >= RULE1_GAIN,
            "gain_above_2_pooled_sd": gain > RULE1_SDS * psd, "rule1": gain >= RULE1_GAIN and gain > RULE1_SDS * psd}


def bar_at(c: float) -> float:
    """The compute bar at c: linear between the c-seed E028 ensembles (decision log); none outside [1, 5]."""
    if not (isinstance(c, (int, float)) and math.isfinite(c) and 1.0 <= c <= 5.0):
        raise ReadoutError(f"c = {c!r} lies outside [1, 5], where no compute bar is registered (decision log "
                           "2026-12-17); the readout does not extrapolate")
    if c == int(c):
        return COMPUTE_BAR[int(c)]
    i = int(math.floor(c))
    return COMPUTE_BAR[i] + (c - i) * (COMPUTE_BAR[i + 1] - COMPUTE_BAR[i])


def variant_report(key: str, seeds: list[dict], e035: list[float], e028_seconds_files: float) -> dict:
    """One variant's qualification (E045, Setup) from its seeds: {seed, state, kept_auc, seconds} per seed."""
    fin = [x for x in seeds if x["state"] == DONE]
    rep: dict[str, Any] = {"key": key, "finished": [x["seed"] for x in fin],
                           "did_not_finish": [x["seed"] for x in seeds if x["state"] != DONE],
                           "formed": len(fin) >= MIN_SEEDS}
    if not rep["formed"]:
        rep.update(qualifies=False, why=f"{len(fin)} of {len(seeds)} seeds finished: no T (at least {MIN_SEEDS})")
        return rep
    kept = [float(x["kept_auc"]) for x in fin]
    mean = statistics.mean(kept)
    r1 = rule1(kept, e035)
    secs = statistics.mean([float(x["seconds"]) for x in fin])
    c = secs / E028_SECONDS
    in_range = 1.0 <= c <= 5.0
    if r1["rule1"] and not in_range:
        bar_at(c)  # raises: the bar would decide, and none is registered at this c
    bar = bar_at(c) if in_range else None  # rule 1 fails outside [1, 5]: the variant does not qualify whatever its c
    above = bar is not None and mean > bar
    c_files = secs / e028_seconds_files
    above_files = bar is not None and mean > bar_at(min(max(c_files, 1.0), 5.0))
    rep.update(kept_by_seed={f"s{x['seed']}": float(x["kept_auc"]) for x in fin}, mean=mean,
               sd=statistics.stdev(kept), e035_mean=statistics.mean(e035), **r1, mean_seconds=secs, c=c, bar=bar,
               above_bar=above, c_with_e028_unrounded=c_files, above_bar_with_e028_unrounded=above_files,
               qualifies=r1["rule1"] and above)
    if key == "E034":  # E034's amendment 4: the mean of seeds 2-3 beside the three-seed mean (reported only)
        s23 = [float(x["kept_auc"]) for x in fin if x["seed"] in (2, 3)]
        rep["mean_seeds_2_3"] = statistics.mean(s23) if len(s23) == 2 else None
    why = []
    if not r1["rule1"]:
        why.append(f"rule 1 fails (gain {r1['gain']:+.6f}, 2 x pooled SD {RULE1_SDS * r1['pooled_sd']:.6f})")
    if bar is None:
        why.append(f"c = {c:.4f} lies outside [1, 5], where no bar is registered")
    elif not above:
        why.append(f"the mean {mean:.6f} is not above the bar {bar:.6f} at c = {c:.4f}")
    rep["why"] = "; ".join(why) if why else "rule 1 holds and the mean is above the bar"
    return rep


def choose_variant(r34: dict, r41: dict) -> dict:
    """V from the two reports (E045, Setup)."""
    q34, q41 = bool(r34["qualifies"]), bool(r41["qualifies"])
    out: dict[str, Any] = {"E034_qualifies": q34, "E041_qualifies": q41}
    if q34 and q41:
        lead = r41["mean"] - r34["mean"]
        common = [s for s in r41["kept_by_seed"] if s in r34["kept_by_seed"]]
        diffs = [r41["kept_by_seed"][s] - r34["kept_by_seed"][s] for s in common]
        if len(diffs) >= 2:
            dmean = statistics.mean(diffs)
            se = statistics.stdev(diffs) / math.sqrt(len(diffs))
            paired = dmean > E041_SES * se
        else:  # no SE without two seeds that finished in both: the clause cannot hold
            dmean, se, paired = (statistics.mean(diffs) if diffs else None), None, False
        margin = lead >= E041_MARGIN
        out.update(case="both", lead=lead, margin_holds=margin, common_seeds=common, paired_diffs=diffs,
                   paired_mean=dmean, paired_se=se, paired_holds=paired, V="E041" if margin and paired else "E034")
    elif q34 or q41:
        out.update(case="one", V="E034" if q34 else "E041")
    else:
        out.update(case="neither", V=None)
    return out


def candidate_parts(V: str | None) -> dict[str, tuple[Part, ...]]:
    if V is None:
        return {"C2": (Part(1.0, "E", False),), "C2x8": (Part(1.0, "E", True),)}
    return {"C1": (Part(1.0, "T", False),), "C2": (Part(1.0, "E", False),),
            "C3": (Part(0.5, "T", False), Part(0.5, "E", False)), "C4": (Part(0.5, "T", True), Part(0.5, "E", True))}


def mixture(parts: tuple[Part, ...], t_ids: list[str], e_ids: list[str], given: dict[str, np.ndarray],
            mean8: dict[str, np.ndarray], drop: frozenset = frozenset()) -> np.ndarray:
    """The candidate's probability: sum over its parts of weight x the mean of its members' probabilities."""
    out = None
    for p in parts:
        ids = [r for r in (t_ids if p.group == "T" else e_ids) if r not in drop]
        src = mean8 if p.copies else given
        m = np.mean(np.stack([src[r] for r in ids]), axis=0)
        term = m if p.weight == 1.0 else p.weight * m
        out = term if out is None else out + term
    return out


def inference_macs(parts: tuple[Part, ...], n_t: int, n_e: int, V: str | None) -> int:
    return sum((n_t * MACS[V] if p.group == "T" else n_e * MACS["MLP"]) * (N_ELEMENTS if p.copies else 1)
               for p in parts)


def training_runs(parts: tuple[Part, ...], n_t: int, n_e: int, c_v: float | None) -> float:
    groups = {p.group for p in parts}
    return (n_t * c_v if "T" in groups else 0.0) + (float(n_e) if "E" in groups else 0.0)


def select(aucs: dict[str, float], macs: dict[str, int], paired_se: Callable[[str, str], float]) -> dict:
    """E045's selection: B, then the cheapest candidate within 0.0002 or 2 paired DeLong SE of B."""
    order = sorted(aucs, key=lambda k: (macs[k], k))
    top = max(aucs[k] for k in order)
    best = next(k for k in order if aucs[k] == top)  # an exact tie goes to the cheaper candidate
    rows = []
    for k in order:
        below = aucs[best] - aucs[k]
        se = 0.0 if k == best else float(paired_se(k, best))
        margin, within = below < SELECT_MARGIN, below <= SELECT_SES * se
        rows.append({"key": k, "auc": aucs[k], "inference_macs": macs[k], "below_best": below, "paired_se": se,
                     "within_0.0002": margin, "within_2_se": within, "qualifies": k == best or margin or within})
    return {"best": best, "rows": rows, "chosen": next(r["key"] for r in rows if r["qualifies"])}


def jackknife(stat: Callable[[frozenset], float], t_ids: list[str], e_ids: list[str]) -> dict:
    """Leave-one-seed-out within each architecture: var = sum over T and E of (n-1)/n sum (v_i - mean)^2."""
    parts, var = {}, 0.0
    for name, ids in (("T", t_ids), ("E", e_ids)):
        if not ids:
            continue
        vals = [float(stat(frozenset({r}))) for r in ids]
        n, m = len(vals), statistics.fmean(vals)
        v = (n - 1) / n * math.fsum((x - m) ** 2 for x in vals)
        parts[name] = {"n": n, "values": vals, "var": v, "se": math.sqrt(v)}
        var += v
    return {"parts": parts, "var": var, "se": math.sqrt(var)}


def delong_linear(y: np.ndarray, scores: list[np.ndarray], weights: list[float]) -> dict:
    """A linear combination of AUCs on the same events and its DeLong SE (labmind's covariance)."""
    preds = np.vstack([np.asarray(s, dtype=np.float64).ravel() for s in scores])
    aucs, cov = _fast_delong(preds, np.asarray(y, dtype=bool))
    w = np.asarray(weights, dtype=np.float64)
    return {"value": float(w @ aucs), "se": math.sqrt(max(float(w @ cov @ w), 0.0))}


# ---------------------------------------------------------------- run directories
def run_dir(world: World, g: Group, seed: int) -> Path:
    return world.root / "runs" / g.name / f"{g.hash}-s{seed}"


def run_state(world: World, g: Group, seed: int) -> dict:
    p = run_dir(world, g, seed) / "status.json"
    if not p.is_file():
        return {"state": "missing", "resumes": 0}
    st = read_json(p)
    return {"state": str(st.get("state") or "missing"), "resumes": int(st.get("resumes") or 0)}


def check_config(world: World, g: Group, seed: int) -> None:
    d = run_dir(world, g, seed)
    c = load_yaml(_guard(d / "config.yaml"))
    got = (config_hash(c), (c.get("experiment") or {}).get("name"), c.get("seed"))
    if got != (g.hash, g.name, seed):
        raise ReadoutError(f"{g.run_id(seed)}: config.yaml gives hash, name and seed {got}, not the run id's")
    meta = read_json(d / "meta.json")
    if meta.get("run_id") != g.run_id(seed):
        raise ReadoutError(f"{g.run_id(seed)}: meta.json names {meta.get('run_id')}")


def kept_of(world: World, g: Group, seed: int) -> dict:
    sm = read_json(run_dir(world, g, seed) / "summary.json")
    k = ((sm.get("ema") or {}).get("best") or {}).get("ema1") or {}
    if not _finite(k.get("auc")) or not isinstance(k.get("epoch"), int):
        raise ReadoutError(f"{g.run_id(seed)}: summary.json has no kept 1-epoch EMA (ema.best.ema1)")
    return {"auc": float(k["auc"]), "epoch": int(k["epoch"]), "summary": sm}


def val_files(world: World, g: Group, seed: int) -> tuple[Path, Path]:
    d = run_dir(world, g, seed) / "eval"
    return d / f"val@{CHECKPOINT}.json", d / f"val@{CHECKPOINT}_scores.npz"


def val_command(run_ids: list[str]) -> str:
    return f"{PREFIX} -m higgs.evaluate {' '.join(run_ids)} --split val --checkpoint {CHECKPOINT} --device cpu"


def test_command(run_ids: list[str], reason: str, sym8: bool = False) -> str:
    if any(ch in reason for ch in '"$`\\'):
        raise ValueError("the reason must not hold a double quote, $, ` or a backslash")
    opt = " --symmetry-copies 8" if sym8 else ""  # stdout discarded: it prints each member's test AUC (reading 14)
    return (f"{PREFIX} -m higgs.evaluate {' '.join(run_ids)} --split test --checkpoint {CHECKPOINT}{opt} --device cpu "
            f'--reason "{reason}" > /dev/null')


def member(world: World, g: Group, seed: int, kept: dict, y: np.ndarray) -> dict:
    """A member's checkpoint and CPU validation readout, checked; its scores under "scores" (float64)."""
    rid, d = g.run_id(seed), run_dir(world, g, seed)
    ck = d / "checkpoints" / f"{CHECKPOINT}.pt"
    if not ck.is_file():
        raise ReadoutError(f"{rid}: no checkpoints/{CHECKPOINT}.pt")
    payload = load_payload(ck)
    if payload.get("epoch") != kept["epoch"] or not _finite(payload.get("val_auc")) \
            or abs(float(payload["val_auc"]) - kept["auc"]) > 1e-12:
        raise ReadoutError(f"{rid}: checkpoints/{CHECKPOINT}.pt holds epoch {payload.get('epoch')} and val AUC "
                           f"{payload.get('val_auc')}; summary.json's kept EMA-1 is epoch {kept['epoch']}, "
                           f"{kept['auc']}")
    jp, npz = val_files(world, g, seed)
    js = read_json(jp)
    want = {"split": "val", "checkpoint": CHECKPOINT, "epoch": kept["epoch"], "n": world.n_val}
    got = {k: js.get(k) for k in want}
    if got != want:
        raise ReadoutError(f"{rid}: eval/{jp.name} has {got}, expected {want}")
    z = load_npz(npz)
    yy, sc = z.get("y"), z.get("score")
    if yy is None or sc is None or yy.shape != (world.n_val,) or sc.shape != (world.n_val,) or sc.dtype != np.float32:
        raise ReadoutError(f"{rid}: eval/{npz.name} does not hold y and float32 scores of the {world.n_val:,} "
                           "validation rows")
    if not np.array_equal(yy, y.astype(np.uint8)):
        raise ReadoutError(f"{rid}: the labels in eval/{npz.name} differ from data/processed/y.npy's validation rows")
    s64 = sc.astype(np.float64)
    if not np.isfinite(s64).all():
        raise ReadoutError(f"{rid}: eval/{npz.name} holds non-finite scores")
    auc = roc_auc(y, s64)
    if not abs(auc - float(js["auc"])) <= FILE_TOL:
        raise ReadoutError(f"{rid}: the AUC of eval/{npz.name}, {auc:.10f}, differs from its json's {js['auc']:.10f}")
    diff = float(js["auc"]) - kept["auc"]
    if not abs(diff) <= CPU_TOL:
        raise ReadoutError(f"{rid}: the readout in eval/{jp.name}, {js['auc']:.8f}, differs from summary.json's kept "
                           f"EMA-1 val AUC {kept['auc']:.8f} by {diff:+.2e}, more than {CPU_TOL:g}")
    return {"run_id": rid, "group": g.key, "seed": seed, "epoch": kept["epoch"], "kept_auc": kept["auc"],
            "val_auc": auc, "cpu_minus_kept": diff, "checkpoint_sha256": sha256_file(ck),
            "val_scores_sha256": sha256_array(sc), "scores": s64}


# ---------------------------------------------------------------- E033's eight copies of the validation rows
def compute_copies(d: Path, group: SymmetryGroup, XV: torch.Tensor, YV: torch.Tensor) -> np.ndarray:
    """One member's probabilities on E033's eight copies of the validation rows, on the CPU: (8, n) float32.
    E033's code: e033.load_network (config.yaml and checkpoints/ema1_best.pt, eval mode, stored statistics),
    higgs.train.predict at the config's eval_batch_size, group.apply(XV, k) for the elements k = 0..7."""
    model, _, cfg = e033.load_network(Path(d))
    bs = int((cfg.get("runtime") or {}).get("eval_batch_size") or 65536)
    out = []
    with torch.no_grad():
        for k in range(N_ELEMENTS):
            _, s = predict(model, group.apply(XV, k), YV, bs)
            out.append(s)
    return np.stack(out).astype(np.float32)  # predict's float64 holds float32 values: exact


_COPIES_FN: Callable[..., np.ndarray] = compute_copies  # --selftest replaces it for designed scores


def _half_periods(group: SymmetryGroup) -> dict[str, float]:
    return {FEATURE_NAMES[j]: float(group.half_period[j]) for j in group.azimuthal}


def _check_half_periods(world: World, hp: dict[str, float], where: str) -> None:
    bad = {n: hp.get(n) for n, v in world.half_periods.items() if hp.get(n) is None or abs(hp[n] - v) > HALF_TOL}
    if bad or set(hp) != set(world.half_periods):
        raise ReadoutError(f"{where}: the azimuthal half-periods {hp} differ from I002's {world.half_periods} "
                           f"(tolerance {HALF_TOL:g})")


def cache_paths(world: World, rid: str) -> tuple[Path, Path]:
    d = world.cache / rid
    return d / f"val@{SYM8}.json", d / f"val@{SYM8}_scores.npz"


def _cache_problem(world: World, m: dict) -> str | None:
    jp, npz = cache_paths(world, m["run_id"])
    if not (jp.is_file() and npz.is_file()):
        return "not computed yet"
    meta = read_json(jp)
    if meta.get("checkpoint_sha256") != m["checkpoint_sha256"]:
        return "stale: the checkpoint's sha256 changed"
    if meta.get("file_sha256") != sha256_file(npz):
        return "stale: the score file changed"
    return None


def eight_copies(world: World, ms: list[dict], y: np.ndarray, given: dict[str, np.ndarray], mode: str,
                 log: Callable[[str], None]) -> dict[str, dict]:
    """Each member's eight-copy scores of the validation rows from the cache (computed first in mode "compute")."""
    lazy: dict[str, Any] = {}

    def inputs() -> dict[str, Any]:
        if not lazy:
            log("the symmetry group: the angle columns' ranges on the training rows (as in training and E033)")
            group = SymmetryGroup.from_data(_rows(world, "X", *world.train), 0, len(FEATURE_NAMES))
            hp = _half_periods(group)
            _check_half_periods(world, hp, "the group of the training rows")
            centres = {FEATURE_NAMES[j]: float(group.centre[j]) for j in group.azimuthal + group.pseudorapidity}
            XV = torch.from_numpy(np.array(_rows(world, "X", *world.val), dtype=np.float32))
            lazy.update(group=group, XV=XV, YV=torch.from_numpy(y.astype(np.float32)),
                        symmetry={"copies": N_ELEMENTS, "half_periods": hp, "centres": centres})
        return lazy

    out: dict[str, dict] = {}
    for m in ms:
        rid = m["run_id"]
        jp, npz = cache_paths(world, rid)
        problem = _cache_problem(world, m)
        if problem:
            if mode == "require":
                raise ReadoutError(f"{rid}: the eight-copy validation scores of the selection are not available "
                                   f"({problem}; {_rel(world, npz)}); --test does not recompute them")
            inp = inputs()
            log(f"{rid}: scoring E033's eight copies of the {world.n_val:,} validation rows on the CPU ({problem})")
            t0 = time.time()
            copies = np.asarray(_COPIES_FN(world.root / "runs" / rid, inp["group"], inp["XV"], inp["YV"]))
            if copies.shape != (N_ELEMENTS, world.n_val) or copies.dtype != np.float32 or not np.isfinite(copies).all():
                raise ReadoutError(f"{rid}: the eight copies are not finite float32 scores of shape (8, {world.n_val})")
            mean64 = copies.astype(np.float64).mean(axis=0)
            npz.parent.mkdir(parents=True, exist_ok=True)
            tmp = npz.with_name("tmp_" + npz.name)
            np.savez_compressed(tmp, y=y.astype(np.uint8), copies=copies, score=mean64.astype(np.float32))
            os.replace(tmp, npz)
            _write_json(jp, {"run_id": rid, "checkpoint": CHECKPOINT, "checkpoint_sha256": m["checkpoint_sha256"],
                             "split": "val", "rows": list(world.val), "n": world.n_val,
                             "elements": list(e033.LABELS), "symmetry": inp["symmetry"],
                             "auc": roc_auc(y, mean64), "file_sha256": sha256_file(npz), "torch": torch.__version__,
                             "threads": torch.get_num_threads(), "seconds": round(time.time() - t0, 1),
                             "written_at": utcnow_iso(), "script": SCRIPT_REL})
        out[rid] = read_copies(world, m, y, given[rid])
    syms = {json.dumps(v["symmetry"], sort_keys=True) for v in out.values()}
    if len(syms) > 1:
        raise ReadoutError("the cached eight-copy scores were made with different groups")
    return out


def read_copies(world: World, m: dict, y: np.ndarray, stored: np.ndarray) -> dict:
    rid = m["run_id"]
    jp, npz = cache_paths(world, rid)
    meta, z = read_json(jp), load_npz(npz)
    yy, C, sc = z.get("y"), z.get("copies"), z.get("score")
    n = world.n_val
    if meta.get("rows") != list(world.val) or meta.get("n") != n or yy is None or C is None or sc is None \
            or C.shape != (N_ELEMENTS, n) or C.dtype != np.float32 or sc.shape != (n,):
        raise ReadoutError(f"{rid}: {_rel(world, npz)} does not hold the eight copies of the {n:,} validation rows")
    if not np.array_equal(yy, y.astype(np.uint8)):
        raise ReadoutError(f"{rid}: the labels in {_rel(world, npz)} differ from the validation rows'")
    if not np.isfinite(C).all():
        raise ReadoutError(f"{rid}: {_rel(world, npz)} holds non-finite scores")
    mean64 = C.astype(np.float64).mean(axis=0)
    if not np.array_equal(sc, mean64.astype(np.float32)):
        raise ReadoutError(f"{rid}: the score in {_rel(world, npz)} is not the mean of its copies")
    _check_half_periods(world, (meta.get("symmetry") or {}).get("half_periods") or {}, _rel(world, jp))
    d0 = float(np.max(np.abs(C[0].astype(np.float64) - stored)))
    a0 = roc_auc(y, C[0].astype(np.float64))
    if not d0 <= COPY0_TOL or not abs(a0 - m["val_auc"]) <= CPU_TOL:
        raise ReadoutError(f"{rid}: copy 0 (the events as given) differs from the stored validation scores by up to "
                           f"{d0:.2e} in probability and {a0 - m['val_auc']:+.2e} in AUC (tolerances {COPY0_TOL:g}, "
                           f"{CPU_TOL:g})")
    auc8 = roc_auc(y, mean64)
    if not abs(auc8 - float(meta.get("auc", math.nan))) <= FILE_TOL:
        raise ReadoutError(f"{rid}: the eight-copy AUC {auc8:.10f} differs from {_rel(world, jp)}'s {meta.get('auc')}")
    return {"mean8": mean64, "auc": auc8, "copy_aucs": [roc_auc(y, C[k].astype(np.float64)) for k in range(N_ELEMENTS)],
            "copy0_max_abs_diff": d0, "copy0_auc_minus_stored": a0 - m["val_auc"], "copies_sha256": sha256_array(C),
            "symmetry": meta["symmetry"]}


# ---------------------------------------------------------------- the selection on validation
def _known(world: World, table: dict, name: str, value: float, known: dict) -> None:
    if name not in table:
        return
    ref, tol, where = table[name]
    known[name] = {"value": value, "recorded": ref, "tolerance": tol, "where": where}
    if not abs(value - ref) <= tol:
        raise ReadoutError(f"{name}: {value:.7f} does not reproduce the recorded {ref} ({where}) within {tol:g}")


def chosen_uncertainty(y: np.ndarray, parts: tuple[Part, ...], t_ids: list[str], e_ids: list[str],
                       given: dict, mean8: dict, member_auc: dict[str, float]) -> dict:
    """The chosen model's val AUC and its differences from E031 and from E028's mean network, each with the paired
    DeLong SE and the jackknife SE (E045, Setup)."""
    e031 = (Part(1.0, "E", False),)
    memo: dict[tuple, float] = {}

    def auc_of(ps: tuple[Part, ...], d: frozenset = frozenset()) -> float:
        k = (ps, d)
        if k not in memo:
            memo[k] = roc_auc(y, mixture(ps, t_ids, e_ids, given, mean8, d))
        return memo[k]

    s = mixture(parts, t_ids, e_ids, given, mean8)
    e = mixture(e031, t_ids, e_ids, given, mean8)
    auc, auc_e031 = auc_of(parts), auc_of(e031)
    d31 = delong_test(y, e, s)
    mean_net = statistics.mean([member_auc[r] for r in e_ids])
    lin = delong_linear(y, [s] + [given[r] for r in e_ids], [1.0] + [-1.0 / len(e_ids)] * len(e_ids))
    return {
        "auc": auc, "delong_se": auc_ci(y, s)["se"], "jackknife": jackknife(lambda d: auc_of(parts, d), t_ids, e_ids),
        "minus_E031": {"E031": auc_e031, "diff": auc - auc_e031, "delong_se": d31["se"], "z": d31["z"], "p": d31["p"],
                       "jackknife": jackknife(lambda d: auc_of(parts, d) - auc_of(e031, d), t_ids, e_ids)},
        "minus_E028_mean_network": {
            "mean_network": mean_net, "diff": auc - mean_net, "delong_se": lin["se"],
            "jackknife": jackknife(lambda d: auc_of(parts, d) - statistics.mean(
                [member_auc[r] for r in e_ids if r not in d]), t_ids, e_ids)},
    }


def compute_result(world: World, sym8: str = "compute", log: Callable[[str], None] = _log) -> tuple[dict, dict]:
    """The selection from the validation files (and the eight-copy cache): a JSON-ready, deterministic result, and
    the arrays it was computed from. sym8: "compute" fills the cache where needed; "require" (--test) only reads it."""
    if sym8 not in ("compute", "require"):
        raise ValueError(sym8)
    notes: list[str] = []
    known: dict[str, dict] = {}
    # ---- the validation labels
    manifest = read_json(world.data / "manifest.json")
    if list(manifest.get("features") or []) != list(FEATURE_NAMES):
        raise ReadoutError("data/processed/manifest.json: the feature names differ from higgs.data.FEATURE_NAMES")
    yv = np.asarray(_rows(world, "y", *world.val))
    if yv.shape != (world.n_val,) or not np.isin(yv, (0, 1)).all():
        raise ReadoutError("data/processed/y.npy: the validation labels are not 0 and 1")
    y = yv.astype(np.uint8).astype(bool)
    # ---- E028 and E035: completed runs of the registered configs
    for g in (E028, E035):
        for s in g.seeds:
            st = run_state(world, g, s)
            if st["state"] != DONE:
                raise ReadoutError(f"{g.run_id(s)} is {st['state']}, not completed")
            check_config(world, g, s)
    e028_kept = {s: kept_of(world, E028, s) for s in E028.seeds}
    e035_kept = [kept_of(world, E035, s)["auc"] for s in E035.seeds]
    secs = [e028_kept[s]["summary"].get("session_seconds") for s in E028_SECONDS_SEEDS]
    if not all(_finite(x) for x in secs):
        raise ReadoutError("E028: summary.json session_seconds missing")
    e028_seconds = statistics.mean([float(x) for x in secs])
    if not abs(e028_seconds - E028_SECONDS) <= 0.5:
        raise ReadoutError(f"E028's mean session_seconds of seeds 4, 5, 6 and 8 is {e028_seconds:.2f} s, not the "
                           f"registered {E028_SECONDS:,.0f} s")
    # ---- q018: every run finished or did not finish; otherwise wait
    states = {(k, s): run_state(world, g, s) for k, g in VARIANTS.items() for s in g.seeds}
    pending = [f"{VARIANTS[k].run_id(s)} ({st['state']})" for (k, s), st in states.items()
               if st["state"] != DONE and st["state"] not in NOT_FINISHED]
    if pending:
        raise Waiting("q018 has not finished: " + ", ".join(pending) + ". Its queue resumes interrupted runs:",
                      [f".venv.nosync/bin/labmind queue run {QUEUE}"])
    q: dict[tuple[str, int], dict] = {}
    for (k, s), st in states.items():
        g = VARIANTS[k]
        x: dict[str, Any] = {"run_id": g.run_id(s), "seed": s, "state": st["state"], "resumes": st["resumes"]}
        if st["state"] == DONE:
            check_config(world, g, s)
            kp = kept_of(world, g, s)
            sm = kp["summary"]
            if st["resumes"] > 0:
                sec = sm.get("active_seconds")
                src = "summary.json active_seconds (resumed: session_seconds covers the last session only)"
                notes.append(f"{x['run_id']} was resumed {st['resumes']} time(s): its training time is summary.json "
                             f"active_seconds, {sec} s (session_seconds {sm.get('session_seconds')})")
            else:
                sec, src = sm.get("session_seconds"), "summary.json session_seconds"
            if not _finite(sec) or sec <= 0:
                raise ReadoutError(f"{x['run_id']}: no training time in summary.json ({src})")
            x.update(kept_auc=kp["auc"], epoch=kp["epoch"], seconds=float(sec), seconds_source=src,
                     session_seconds=sm.get("session_seconds"), active_seconds=sm.get("active_seconds"))
        q[(k, s)] = x
    # ---- the CPU readouts: E028's five and every finished q018 seed
    need = [E028.run_id(s) for s in E028.seeds if not all(p.is_file() for p in val_files(world, E028, s))]
    need += [x["run_id"] for (k, s), x in q.items()
             if x["state"] == DONE and not all(p.is_file() for p in val_files(world, VARIANTS[k], s))]
    if need:
        raise Waiting("the CPU validation readouts of the kept 1-epoch EMA are missing for " + ", ".join(need)
                      + ". Run once, from the project root (it writes eval/val@ema1_best.json and _scores.npz):",
                      [val_command(need)])
    members: dict[str, dict] = {}
    for s in E028.seeds:
        members[E028.run_id(s)] = member(world, E028, s, e028_kept[s], y)
    for (k, s), x in q.items():
        if x["state"] == DONE:
            m = member(world, VARIANTS[k], s, {"auc": x["kept_auc"], "epoch": x["epoch"]}, y)
            members[x["run_id"]] = m
            x.update(cpu_auc=m["val_auc"], cpu_minus_kept=m["cpu_minus_kept"])
    given = {r: m.pop("scores") for r, m in members.items()}
    member_auc = {r: m["val_auc"] for r, m in members.items()}
    e_ids = [E028.run_id(s) for s in E028.seeds]
    e031_auc = roc_auc(y, mixture((Part(1.0, "E", False),), [], e_ids, given, {}))
    mean_network = statistics.mean([member_auc[r] for r in e_ids])
    _known(world, world.known_val, "E031", e031_auc, known)
    _known(world, world.known_val, "E028_mean_network", mean_network, known)
    _known(world, world.known_val, "E035_mean", statistics.mean(e035_kept), known)
    # ---- the variant
    reports = {k: variant_report(k, [q[(k, s)] for s in VARIANTS[k].seeds], e035_kept, e028_seconds)
               for k in VARIANTS}
    for k, r in reports.items():
        if r.get("formed") and r["above_bar"] != r["above_bar_with_e028_unrounded"]:
            notes.append(f"{k}: with E028's unrounded {e028_seconds:.2f} s the bar decision would differ; the "
                         f"registered 5,421 s decides")
    choice = choose_variant(reports["E034"], reports["E041"])
    V = choice["V"]
    t_ids = [VARIANTS[V].run_id(s) for s in reports[V]["finished"]] if V else []
    # ---- E033's eight copies (C4, or C2x8 without T)
    sym = eight_copies(world, [members[r] for r in t_ids + e_ids], y, given, sym8, log)
    mean8 = {r: v.pop("mean8") for r, v in sym.items()}
    for s in E028.seeds:
        if s in world.e033:
            _known(world, {f"E033_s{s}": (world.e033[s], E033_TOL, "E033's output: the seed's eight copies")},
                   f"E033_s{s}", sym[E028.run_id(s)]["auc"], known)
    # ---- the candidates and the selection
    parts = candidate_parts(V)
    scores = {k: mixture(p, t_ids, e_ids, given, mean8) for k, p in parts.items()}
    aucs = {k: roc_auc(y, sc) for k, sc in scores.items()}
    if V is None:
        _known(world, world.known_val, "C2x8", aucs["C2x8"], known)
    c_v = reports[V]["c"] if V else None
    macs = {k: inference_macs(p, len(t_ids), len(e_ids), V) for k, p in parts.items()}
    paired: dict[str, dict] = {}

    def paired_se(a: str, b: str) -> float:
        d = delong_test(y, scores[a], scores[b])
        paired[a] = {"diff_vs_best": d["diff"], "se": d["se"], "z": d["z"], "p": d["p"]}
        return d["se"]

    sel = select(aucs, macs, paired_se)
    candidates = {}
    for k, p in parts.items():
        candidates[k] = {
            "label": LABELS[k], "parts": [{"weight": x.weight, "group": x.group, "copies": x.copies,
                                           "members": t_ids if x.group == "T" else e_ids} for x in p],
            "auc": aucs[k], "auc_se": auc_ci(y, scores[k])["se"], "inference_macs": macs[k],
            "training_e028_runs": training_runs(p, len(t_ids), len(e_ids), c_v), "paired_vs_best": paired.get(k)}
    ch = sel["chosen"]
    unc = chosen_uncertainty(y, parts[ch], t_ids, e_ids, given, mean8, member_auc)
    if candidates[ch]["training_e028_runs"] > 5.0:
        notes.append(f"{ch} costs {candidates[ch]['training_e028_runs']:.2f} E028 runs of training, beyond the "
                     "compute bar's range (c = 5): it is described as better at higher compute, with its cost")
    prediction = None
    if V is not None:
        better = "C1" if aucs["C1"] >= aucs["C2"] else "C2"
        d = delong_test(y, scores[better], scores["C3"])
        prediction = {"M_minus_better_of_T_and_E031": aucs["C3"] - aucs[better], "better": better,
                      "delong_se": d["se"], "at_least_0.0005": aucs["C3"] - aucs[better] >= PREDICTION_VAL}
    used = set(t_ids) | set(e_ids)
    result = {
        "rows": {"val": list(world.val), "n": world.n_val, "labels_sha256": sha256_array(y.astype(np.uint8))},
        "constants": {"E028_seconds": E028_SECONDS, "compute_bar": {str(k): v for k, v in COMPUTE_BAR.items()},
                      "rule1": [RULE1_GAIN, RULE1_SDS], "E041_over_E034": [E041_MARGIN, E041_SES],
                      "selection": [SELECT_MARGIN, SELECT_SES], "macs": MACS, "min_seeds": MIN_SEEDS},
        "E028": {"runs": [{k: members[E028.run_id(s)][k] for k in ("run_id", "epoch", "kept_auc", "val_auc")}
                          for s in E028.seeds], "mean_session_seconds_4_5_6_8": e028_seconds,
                 "E031": e031_auc, "mean_network": mean_network},
        "E035": {"runs": [E035.run_id(s) for s in E035.seeds], "kept_auc": e035_kept,
                 "mean": statistics.mean(e035_kept), "sd": statistics.stdev(e035_kept)},
        "q018": [q[(k, s)] for k in VARIANTS for s in VARIANTS[k].seeds],
        "variants": reports, "variant": choice, "members_T": t_ids, "members_E": e_ids,
        "members": {r: {k: v for k, v in members[r].items() if k != "group"} | {
            "eight_copies": {k: v for k, v in sym[r].items() if k != "symmetry"}} for r in members if r in used},
        "symmetry": next(iter(sym.values()))["symmetry"] if sym else None,
        "candidates": candidates, "selection": sel,
        "chosen": {"key": ch, "label": LABELS[ch], "members": sorted(
            {r for x in candidates[ch]["parts"] for r in x["members"]}),
                   "inference_macs": macs[ch], "training_e028_runs": candidates[ch]["training_e028_runs"], **unc},
        "prediction_val": prediction, "known": known, "notes": notes,
    }
    return canonical(result), {"y": y, "given": given, "mean8": mean8, "scores": scores}


def validate(world: World, path: Path, overwrite: bool = False, test_out: Path | None = None,
             log: Callable[[str], None] = _log) -> tuple[dict, str]:
    """--validate: the selection, written to ``path`` (or left as it is when its result is the same)."""
    result, _ = compute_result(world, "compute", log)
    doc = {"experiment": EXPERIMENT, "script": SCRIPT_REL,
           "meta": {"written_at": utcnow_iso(), "script_sha256": sha256_file(Path(__file__)), "argv": sys.argv[1:],
                    "torch": torch.__version__, "numpy": np.__version__, "threads": torch.get_num_threads(),
                    "cache": _rel(world, world.cache)},
           "result": result}
    status = "written"
    if path.exists():
        old = read_json(path)
        diffs = differences(old.get("result"), result)
        if not diffs:
            return old, "unchanged"
        if test_out is not None and test_out.exists():
            raise ReadoutError(f"{_rel(world, test_out)} exists: the selection is frozen after the test readout "
                               f"(the recomputation differs: {'; '.join(diffs[:3])})")
        if not overwrite:
            raise ReadoutError(f"{_rel(world, path)} holds another result ({'; '.join(diffs[:3])}); --overwrite "
                               "replaces it (only before the test readout)")
        status = "overwritten"
    _write_json(path, doc)
    return doc, status


# ---------------------------------------------------------------- the test readout of the chosen model
def _sym8_available() -> bool:
    from higgs import evaluate as hev
    return SYM8_OPTION in inspect.signature(hev.evaluate_run).parameters


_SYM8_AVAILABLE: Callable[[], bool] = _sym8_available


def _git_problems(root: Path, paths: list[Path]) -> list[str]:
    """Files that are not committed, or differ from the last commit (git, read only)."""
    out = []
    for p in paths:
        rel = os.path.relpath(p, root)
        r = subprocess.run(["git", "-C", str(root), "ls-files", "--error-unmatch", "--", rel], capture_output=True,
                           text=True)
        if r.returncode != 0:
            ignored = subprocess.run(["git", "-C", str(root), "check-ignore", "-q", "--", rel]).returncode == 0
            out.append(f"{rel} is not committed" + (" (git ignores it: git add -f adds it)" if ignored else ""))
            continue
        r = subprocess.run(["git", "--no-optional-locks", "-C", str(root), "status", "--porcelain", "--", rel],
                           capture_output=True, text=True)  # no index refresh: read only
        if r.returncode != 0 or r.stdout.strip():
            out.append(f"{rel} differs from the last commit")
    return out


_GIT_PROBLEMS: Callable[[Path, list[Path]], list[str]] = _git_problems


def test_files(world: World, rid: str, kind: str) -> tuple[Path, Path]:
    ck = CHECKPOINT if kind == "given" else SYM8
    d = world.root / "runs" / rid / "eval"
    return d / f"test@{ck}.json", d / f"test@{ck}_scores.npz"


def read_test_file(world: World, rid: str, kind: str, epoch: int, symmetry: dict | None, after: str | None,
                   ledger: list[dict]) -> dict:
    """One member's test scores, checked against its json and its ledger entries; ``after``: a new evaluation
    (json and every ledger entry at or after the selection)."""
    ck = CHECKPOINT if kind == "given" else SYM8
    jp, npz = test_files(world, rid, kind)
    js = read_json(jp)
    want = {"split": "test", "checkpoint": ck, "epoch": epoch}
    got = {k: js.get(k) for k in want}
    if got != want:
        raise ReadoutError(f"{rid}: eval/{jp.name} has {got}, expected {want}")
    if js.get("n") != world.n_test:
        raise ReadoutError(f"{rid}: eval/{jp.name} covers {js.get('n')} test rows, not {world.n_test:,}")
    z = load_npz(npz)
    yy, sc = z.get("y"), z.get("score")
    n = world.n_test
    if yy is None or sc is None or yy.shape != (n,) or sc.shape != (n,) or sc.dtype != np.float32 \
            or not np.isin(yy, (0, 1)).all():
        raise ReadoutError(f"{rid}: eval/{npz.name} does not hold the labels and float32 scores of {n:,} test rows")
    if kind == "given":
        s64 = sc.astype(np.float64)
    else:
        C = z.get("copies")
        if C is None or C.shape != (N_ELEMENTS, n) or C.dtype != np.float32:
            raise ReadoutError(f"{rid}: eval/{npz.name} does not hold the eight copies of {n:,} test rows")
        s64 = C.astype(np.float64).mean(axis=0)
        if not np.array_equal(sc, s64.astype(np.float32)):
            raise ReadoutError(f"{rid}: the score in eval/{npz.name} is not the mean of its copies")
        hp = ((js.get("symmetry") or {}).get("half_periods")) or {}
        ref = (symmetry or {}).get("half_periods") or {}
        if set(hp) != set(ref) or any(abs(float(hp[k]) - float(ref[k])) > 1e-12 for k in ref):
            raise ReadoutError(f"{rid}: eval/{jp.name} was made with another group than the selection's")
    if not np.isfinite(s64).all():
        raise ReadoutError(f"{rid}: eval/{npz.name} holds non-finite scores")
    y = yy.astype(bool)
    auc = roc_auc(y, s64)
    if not abs(auc - float(js.get("auc", math.nan))) <= FILE_TOL:
        raise ReadoutError(f"{rid}: the AUC of eval/{npz.name} differs from its json's")
    entries = [e for e in ledger if e.get("run_id") == rid and e.get("split") == "test" and e.get("checkpoint") == ck]
    if not entries:
        raise ReadoutError(f"{rid}: the test ledger has no entry for checkpoint {ck}")
    bad = [e.get("at") for e in entries
           if not abs(float((e.get("metrics") or {}).get("auc", math.nan)) - auc) <= FILE_TOL]
    if bad:
        raise ReadoutError(f"{rid}: the test AUC of eval/{npz.name} differs from its ledger entries of {bad}")
    if after is not None:
        early = [str(js.get("evaluated_at"))] if str(js.get("evaluated_at") or "") < after else []
        early += [str(e.get("at")) for e in entries if str(e.get("at") or "") < after]
        if early:
            raise ReadoutError(f"{rid}: a test evaluation of {ck} predates the selection ({after}): {early}")
    return {"y": yy.astype(np.uint8), "scores": s64, "auc": auc,
            "record": {"run_id": rid, "checkpoint": ck, "auc": auc, "evaluated_at": js.get("evaluated_at"),
                       "files": [{"path": _rel(world, p), "sha256": sha256_file(p)} for p in (jp, npz)],
                       "ledger_entries": [{"at": e.get("at"), "reason": e.get("reason")} for e in entries]}}


def _strip(jk: dict) -> dict:
    """A jackknife without its delete-one values (on test only the variances are kept)."""
    return {"parts": {k: {"n": v["n"], "var": v["var"], "se": v["se"]} for k, v in jk["parts"].items()},
            "var": jk["var"], "se": jk["se"]}


def test_readout(world: World, sel_path: Path, model: str, out_path: Path,
                 log: Callable[[str], None] = _log) -> dict:
    """--test: the chosen model on test, once (E045, Setup)."""
    if not sel_path.is_file():
        raise ReadoutError(f"no selection at {_rel(world, sel_path)}: run --validate first, then commit it")
    raw = _guard(sel_path).read_bytes()
    sel, sel_sha = json.loads(raw), hashlib.sha256(raw).hexdigest()
    saved = sel.get("result") or {}
    chosen = (saved.get("selection") or {}).get("chosen")
    if model != chosen:
        raise ReadoutError(f"--model {model}: the selection chose {chosen}; only the chosen model is read on test")
    if out_path.exists():
        raise ReadoutError(f"{_rel(world, out_path)} exists: E045's test evaluation is read once")
    if world.require_commit:
        problems = _GIT_PROBLEMS(world.root, [world.root / SCRIPT_REL, sel_path, world.root / RECORD_REL])
        if problems:
            raise ReadoutError("commit before the test look (E045, Setup; CLAUDE.md): " + "; ".join(problems))
    log("recomputing the selection from the validation files and the eight-copy cache")
    result, _ = compute_result(world, "require", log)
    old_sha = {r: (v or {}).get("checkpoint_sha256") for r, v in (saved.get("members") or {}).items()}
    new_sha = {r: v["checkpoint_sha256"] for r, v in result["members"].items()}
    changed = [r for r in sorted(set(old_sha) | set(new_sha)) if old_sha.get(r) != new_sha.get(r)]
    if changed:
        raise ReadoutError("checkpoint sha256 differs from the one recorded at the selection: " + ", ".join(changed))
    diffs = differences(saved, result)
    if diffs:
        raise ReadoutError("the validation files no longer reproduce the saved selection: " + "; ".join(diffs[:5]))
    V = result["variant"]["V"]
    parts = candidate_parts(V)[chosen]
    t_ids, e_ids = result["members_T"], result["members_E"]
    if any(p.copies for p in parts) and not _SYM8_AVAILABLE():
        raise ReadoutError(
            f"the chosen model {chosen} averages every member over E033's eight copies, whose test scores must come "
            f"from higgs.evaluate (E045, Setup: an option added and tested before the test look), and higgs.evaluate "
            f"has no such option yet (no parameter '{SYM8_OPTION}' of evaluate_run). Add it with the file contract in "
            f"this script's docstring (eval/test@{SYM8}.json and eval/test@{SYM8}_scores.npz in each member's run "
            f"directory, ledger checkpoint '{SYM8}'), then run --test again. No test file was opened.")
    written_at = str((sel.get("meta") or {}).get("written_at") or "")
    needed: list[tuple[str, str, bool]] = []  # (run id, kind, new evaluation)
    for p in parts:
        for r in (t_ids if p.group == "T" else e_ids):
            kind = "sym8" if p.copies else "given"
            needed.append((r, kind, p.group == "T" or p.copies))
    needed += [(r, "given", False) for r in e_ids if (r, "given", False) not in needed]  # the comparisons
    old_missing = [r for r, kind, new in needed if not new and not all(p.is_file() for p in test_files(world, r, kind))]
    if old_missing:
        raise ReadoutError("E028's existing test@ema1_best files are missing for " + ", ".join(old_missing))
    new_missing = [(r, kind) for r, kind, new in needed
                   if new and not all(p.is_file() for p in test_files(world, r, kind))]
    if new_missing:
        reason = (f"E045's registered test evaluation of the chosen final model {chosen} "
                  f"(analysis/final_ensemble_readout.py, selection sha256 {sel_sha[:12]})")
        cmds = []
        for kind in ("given", "sym8"):
            ids = [r for r, k in new_missing if k == kind]
            if ids:
                cmds.append(test_command(ids, reason, sym8=kind == "sym8"))
        raise Waiting(f"the test scores of the chosen model's members are missing ({len(new_missing)}). Run once, from "
                      "the project root (the test ledger records each; the command discards higgs.evaluate's printout, "
                      "which holds each member's test AUC, so that no test AUC is printed before this script's "
                      "checks), then --test again:", cmds)
    lp = ledger_path(_project(world))
    allowed = {os.path.realpath(p) for r, kind, _ in needed for p in test_files(world, r, kind)} | {
        os.path.realpath(lp)}
    member_keys = {(r, "sym8" if p.copies else "given") for p in parts for r in (t_ids if p.group == "T" else e_ids)}
    attempts = attempts_path(out_path)
    earlier = len(attempts.read_text().splitlines()) if attempts.is_file() else 0
    _TEST_OPENED.clear()
    _ALLOWED.update(allowed)
    try:
        ledger = read_ledger(_project(world)) if _guard(lp).is_file() else []
        reads, files, y_ref = [], {}, None
        epochs = {r: result["members"][r]["epoch"] for r in result["members"]}
        first = [x for x in needed if x[0] in e_ids and x[1] == "given"]  # E028's five: the labels' reference
        for r, kind, new in first + [x for x in needed if x not in first]:
            f = read_test_file(world, r, kind, epochs[r], result["symmetry"], written_at if new else None, ledger)
            if y_ref is None:
                y_ref = f["y"]
            elif not np.array_equal(f["y"], y_ref):
                raise ReadoutError(f"{r}: the labels of its test file ({kind}) differ from the other files'")
            files[(r, kind)] = f
            roles = (["member"] if (r, kind) in member_keys else []) + (
                ["E028 comparison"] if kind == "given" and r in e_ids else [])
            reads.append({**f["record"], "role": " and ".join(roles)})
        nets = {r: files[(r, "given")]["auc"] for r in e_ids}
        known: dict[str, dict] = {}  # E028's five test AUCs as recorded, before any AUC of the chosen model
        _known(world, world.known_test, "E028_mean_test", statistics.mean(nets.values()), known)
    except ReadoutError as e:  # stopped after opening test files: the reads are recorded all the same
        if _TEST_OPENED:
            _record_attempt(world, attempts, model, sel_sha, e)
            raise ReadoutError(f"{e} [the test files opened are recorded in {_rel(world, attempts)}]") from e
        raise
    finally:
        _ALLOWED.clear()
    y = y_ref.astype(bool)
    given = {r: f["scores"] for (r, kind), f in files.items() if kind == "given"}
    mean8 = {r: f["scores"] for (r, kind), f in files.items() if kind == "sym8"}
    memo: dict[frozenset, float] = {}

    def auc_of(d: frozenset = frozenset()) -> float:
        if d not in memo:
            memo[d] = roc_auc(y, mixture(parts, t_ids, e_ids, given, mean8, d))
        return memo[d]

    s = mixture(parts, t_ids, e_ids, given, mean8)
    auc, se = auc_of(), auc_ci(y, s)["se"]
    per = []
    for r in e_ids:
        d = delong_test(y, given[r], s)
        per.append({"run_id": r, "auc": nets[r], "diff": auc - nets[r], "delong_se": d["se"], "z": d["z"],
                    "p": d["p"]})
    diffs_ = [x["diff"] for x in per]
    lin = delong_linear(y, [s] + [given[r] for r in e_ids], [1.0] + [-1.0 / len(e_ids)] * len(e_ids))
    jk_mean = jackknife(lambda d: auc_of(d) - statistics.mean([nets[r] for r in e_ids if r not in d]), t_ids, e_ids)
    cand = result["candidates"][chosen]
    above = auc - REFERENCE
    z_ref = above / se if se > 0 else math.inf
    cost = (f"training {cand['training_e028_runs']:.2f} E028 runs, inference {cand['inference_macs'] / 1e6:.2f}M "
            "multiply-adds per event")
    test = {
        "chosen": chosen, "label": LABELS[chosen], "n": world.n_test, "labels_sha256": sha256_array(y_ref),
        "auc": auc, "delong_se": se, "jackknife": _strip(jackknife(auc_of, t_ids, e_ids)),
        "vs_E028_networks": per,
        "vs_E028_summary": {"mean_diff": statistics.mean(diffs_), "min_diff": min(diffs_), "max_diff": max(diffs_),
                            "delong_se_of_mean": lin["se"], "jackknife": _strip(jk_mean),
                            "E028_mean_test_auc": statistics.mean(nets.values())},
        "vs_0.893": {"diff": above, "delong_se": se, "z": z_ref, "wording": (
            f"better than 0.893 at higher compute ({cost})" if above > 0 else f"not above 0.893 ({cost})")},
        "cost": {"training_e028_runs": cand["training_e028_runs"], "inference_macs": cand["inference_macs"]},
        "prediction_test": {"minus_0.89905": auc - PREDICTION_TEST[0],
                            "more_than_0.003": auc - PREDICTION_TEST[0] > PREDICTION_TEST[1]},
        "known": known,
    }
    doc = {"experiment": EXPERIMENT, "script": SCRIPT_REL,
           "meta": {"written_at": utcnow_iso(), "script_sha256": sha256_file(Path(__file__)),
                    "selection": _rel(world, sel_path), "selection_sha256": sel_sha,
                    "selection_written_at": written_at, "selection_script_sha256": (sel.get("meta") or {}).get(
                        "script_sha256"), "argv": sys.argv[1:], "torch": torch.__version__,
                    "earlier_stopped_attempts": {"file": _rel(world, attempts), "count": earlier}},
           "reads_note": ("labmind writes no ledger entry for reads of existing test@ files (agenda, Open questions "
                          "6): every test file this readout opened is listed here with its sha256 and ledger entries"),
           "reads": reads + [{"path": _rel(world, lp), "role": "test ledger", "sha256": sha256_file_allowed(lp)}],
           "result": canonical(test)}
    _write_json(out_path, doc)
    return doc


def attempts_path(out_path: Path) -> Path:
    """Where --test records an attempt that stopped after opening test files (JSON lines, appended; beside --out)."""
    return out_path.with_name("e045_stopped_attempts.jsonl")


def _record_attempt(world: World, path: Path, model: str, sel_sha: str, error: Exception) -> None:
    files = []
    for rp in dict.fromkeys(list(_TEST_OPENED)):
        files.append({"path": _rel(world, Path(rp)), "sha256": sha256_file(Path(rp)) if Path(rp).is_file() else None})
    entry = {"at": utcnow_iso(), "script": SCRIPT_REL, "model": model, "selection_sha256": sel_sha,
             "stopped": str(error), "test_files_opened": files}
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as fh:
        fh.write(json.dumps(entry) + "\n")


def sha256_file_allowed(path: Path) -> str:
    """The ledger's sha256 (read once more, with the guard opened for it alone)."""
    rp = os.path.realpath(path)
    _ALLOWED.add(rp)
    try:
        return sha256_file(path) if Path(path).is_file() else ""
    finally:
        _ALLOWED.discard(rp)


# ---------------------------------------------------------------- printing
def _f(x: Any, nd: int = 6) -> str:
    return "-" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def _jk(j: dict) -> str:
    parts = ", ".join(f"{k} {v['se']:.6f}" for k, v in j["parts"].items())
    return f"jackknife SE {j['se']:.6f} ({parts})"


def render_selection(doc: dict) -> str:
    r = doc["result"]
    L = [f"E045 final-model selection on the validation rows {r['rows']['val']} ({r['rows']['n']:,} rows); members at "
         f"{CHECKPOINT}; written {doc['meta']['written_at']}"]
    L.append(f"E028: E031 {r['E028']['E031']:.6f}, mean network {r['E028']['mean_network']:.6f}; mean session_seconds "
             f"(seeds 4, 5, 6, 8) {r['E028']['mean_session_seconds_4_5_6_8']:.2f} s")
    L.append(f"E035 kept EMA-1: {', '.join(f'{x:.6f}' for x in r['E035']['kept_auc'])}; mean {r['E035']['mean']:.6f}, "
             f"SD {r['E035']['sd']:.6f}")
    for x in r["q018"]:
        if x["state"] == DONE:
            L.append(f"  {x['run_id']}: kept EMA-1 {x['kept_auc']:.6f} (epoch {x['epoch']}), CPU readout "
                     f"{x['cpu_auc']:.6f} ({x['cpu_minus_kept']:+.1e}); {x['seconds']:.1f} s ({x['seconds_source']})")
        else:
            L.append(f"  {x['run_id']}: {x['state']}")
    for k, v in r["variants"].items():
        if not v["formed"]:
            L.append(f"{k}: not formed ({v['why']})")
            continue
        extra = f"; seeds 2-3 {v['mean_seeds_2_3']:.6f}" if v.get("mean_seeds_2_3") is not None else ""
        L.append(f"{k}: seeds {v['finished']}, mean kept EMA-1 {v['mean']:.6f} (SD {v['sd']:.6f}{extra}); rule 1 "
                 f"against E035: gain {v['gain']:+.6f} (>= 0.0005: {v['gain_at_least_0.0005']}), 2 x pooled SD "
                 f"{2 * v['pooled_sd']:.6f} (gain above: {v['gain_above_2_pooled_sd']}) -> {v['rule1']}; c = "
                 f"{v['mean_seconds']:.1f} / 5,421 = {v['c']:.4f}, bar {_f(v['bar'])}, above: {v['above_bar']} -> "
                 f"qualifies: {v['qualifies']}")
    c = r["variant"]
    if c["case"] == "both":
        L.append(f"Both qualify: E041 - E034 = {c['lead']:+.6f} (>= 0.0002: {c['margin_holds']}); paired over "
                 f"{c['common_seeds']}: mean {_f(c['paired_mean'])}, SE {_f(c['paired_se'])} (> 2 SE: "
                 f"{c['paired_holds']}) -> V = {c['V']}")
    else:
        L.append(f"Variant: {c['case']} qualifies -> V = {c['V']}")
    L.append("Candidates, cheapest first (val AUC +- DeLong SE; below B; paired SE against B; qualifies):")
    for row in r["selection"]["rows"]:
        cd = r["candidates"][row["key"]]
        L.append(f"  {row['key']:5s} {cd['label']:58s} {cd['inference_macs'] / 1e6:6.2f}M MACs, training "
                 f"{cd['training_e028_runs']:5.2f} runs  {row['auc']:.6f} +- {cd['auc_se']:.6f}  "
                 f"{row['below_best']:+.6f}  {row['paired_se']:.6f}  {'yes' if row['qualifies'] else 'no'}")
    ch = r["chosen"]
    L.append(f"B = {r['selection']['best']}; chosen: {ch['key']} ({ch['label']}), members: {', '.join(ch['members'])}")
    L.append(f"Chosen on validation: AUC {ch['auc']:.6f} (DeLong SE {ch['delong_se']:.6f}, {_jk(ch['jackknife'])})")
    m = ch["minus_E031"]
    L.append(f"  minus E031 ({m['E031']:.6f}): {m['diff']:+.6f} (DeLong SE {m['delong_se']:.6f}, "
             f"{_jk(m['jackknife'])})")
    m = ch["minus_E028_mean_network"]
    L.append(f"  minus E028's mean network ({m['mean_network']:.6f}): {m['diff']:+.6f} (DeLong SE "
             f"{m['delong_se']:.6f}, {_jk(m['jackknife'])})")
    L.append(f"Cost: training {ch['training_e028_runs']:.2f} E028 runs, inference {ch['inference_macs'] / 1e6:.2f}M "
             "multiply-adds per event")
    p = r["prediction_val"]
    if p:
        L.append(f"Prediction (E045): M - {p['better']} = {p['M_minus_better_of_T_and_E031']:+.6f} (DeLong SE "
                 f"{p['delong_se']:.6f}); at least +0.0005: {p['at_least_0.0005']}")
    for n in r["notes"]:
        L.append(f"Note: {n}")
    return "\n".join(L)


def render_test(doc: dict) -> str:
    t = doc["result"]
    L = [f"E045 test readout of {t['chosen']} ({t['label']}) on {t['n']:,} test rows; selection "
         f"{doc['meta']['selection']} (sha256 {doc['meta']['selection_sha256'][:12]})",
         f"Test AUC {t['auc']:.6f} (DeLong SE {t['delong_se']:.6f}, {_jk(t['jackknife'])})"]
    for x in t["vs_E028_networks"]:
        L.append(f"  minus {x['run_id']} ({x['auc']:.6f}): {x['diff']:+.6f} (paired DeLong SE {x['delong_se']:.6f}, "
                 f"z {x['z']:.1f})")
    s = t["vs_E028_summary"]
    L.append(f"  mean difference {s['mean_diff']:+.6f} (range {s['min_diff']:+.6f} to {s['max_diff']:+.6f}; DeLong SE "
             f"{s['delong_se_of_mean']:.6f}, {_jk(s['jackknife'])})")
    v = t["vs_0.893"]
    L.append(f"  against 0.893: {v['diff']:+.6f} (DeLong SE {v['delong_se']:.6f}, z {v['z']:.1f}): {v['wording']}")
    p = t["prediction_test"]
    L.append(f"Prediction (E045): test AUC - 0.89905 = {p['minus_0.89905']:+.6f}; more than 0.003: "
             f"{p['more_than_0.003']}")
    L.append(f"Test files read ({len(doc['reads'])}, recorded in the output): "
             + ", ".join(f['path'] for x in doc["reads"] for f in x.get("files", [{"path": x.get("path")}])))
    return "\n".join(L)


# ---------------------------------------------------------------- self-test: fake runs, fake data
FAKE_SIZES = {"train": 1000, "val": 10000, "test": 10000}
B_ARCH, MU = 0.8, 1.25  # fake scores: logit = u + B_ARCH eta[arch] + sigma eps[member], u = MU (2y - 1) + N(0, 1)
E028_FAKE = (0.89856, 0.89882, 0.89889, 0.89880, 0.89886)  # like E028's kept EMA-1 (designed, not read)
E028_EPOCHS = (70, 70, 70, 75, 70)
E028_SECONDS_FAKE = (5497.0, 5433.0, 5397.4, 7125.1, 5358.0)  # like E028's session_seconds (mean of 4,5,6,8: 5421.35)
E035_FAKE = (0.89662, 0.89660, 0.89681)
E034_A, E041_A = (0.9020, 0.9022, 0.9021), (0.9025, 0.9026, 0.9024)
SECONDS_FAKE = {"E034": (6640.0, 6652.0, 6630.0), "E041": (8460.0, 8470.0, 8455.0)}
E028_TEST_AT = "2026-12-17T20:02:01Z"


class _Audit:
    """Records the files opened for reading under a root (sys.addaudithook, installed once by the self-test)."""
    on = False
    opened: list[tuple[str, Any, Any]] = []
    installed = False

    @classmethod
    def install(cls) -> None:
        if not cls.installed:
            def hook(event: str, args: tuple) -> None:
                if event == "open" and cls.on and args and isinstance(args[0], (str, bytes, os.PathLike)):
                    cls.opened.append((os.fsdecode(args[0]), args[1] if len(args) > 1 else None,
                                       args[2] if len(args) > 2 else 0))
            sys.addaudithook(hook)
            cls.installed = True

    def __init__(self, root: Path):
        self.root = os.path.realpath(root)

    def __enter__(self) -> "_Audit":
        _Audit.opened = []
        _Audit.on = True
        return self

    def __exit__(self, *exc: Any) -> None:
        _Audit.on = False
        self.records = list(_Audit.opened)

    def reads(self) -> list[str]:
        out = []
        for p, mode, flags in self.records:
            rp = os.path.realpath(p)
            if not rp.startswith(self.root + os.sep):
                continue
            if isinstance(mode, str):
                is_read = "r" in mode or "+" in mode
            else:
                fl = int(flags or 0)
                is_read = (fl & (os.O_WRONLY | os.O_RDWR)) == 0 or bool(fl & os.O_RDWR)
            if is_read:
                out.append(rp)
        return out

    def test_reads(self) -> set[str]:
        return {p for p in self.reads() if "test" in os.path.basename(p)}


class _Design:
    """Designed fake scores on the validation and test rows: member logit = u + B_ARCH eta[arch] + sigma eps[member],
    sigma set by bisection to give the designed val AUC; the members of one architecture share eta (correlated
    errors); rows 1-7 of eps are the 'noisy' copies' own draws."""

    def __init__(self, nv: int, ns: int, seed: int = 20261219):
        rng = np.random.default_rng(seed)
        n = nv + ns
        self.nv, self.ns = nv, ns
        self.y = (rng.random(n) < 0.53).astype(np.uint8)
        self.u = MU * (2.0 * self.y - 1.0) + rng.standard_normal(n)
        self.eta = {a: rng.standard_normal(n) for a in ("MLP", "E034", "E041")}
        self._eps: dict[str, np.ndarray] = {}
        self._sigma: dict[tuple, float] = {}

    def eps(self, key: str) -> np.ndarray:
        if key not in self._eps:
            rng = np.random.default_rng([20261219, zlib.crc32(key.encode())])
            self._eps[key] = rng.standard_normal((N_ELEMENTS, self.nv + self.ns))
        return self._eps[key]

    def sigma(self, key: str, arch: str, target: float) -> float:
        k = (key, arch, target)
        if k not in self._sigma:
            base = (self.u + B_ARCH * self.eta[arch])[: self.nv]
            e, yv = self.eps(key)[0, : self.nv], self.y[: self.nv]
            lo, hi = 0.0, 80.0
            for _ in range(34):
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if roc_auc(yv, base + mid * e) > target else (lo, mid)
            self._sigma[k] = 0.5 * (lo + hi)
        return self._sigma[k]

    def scores(self, key: str, arch: str, target: float, split: str, copy: int = 0) -> np.ndarray:
        sl = slice(0, self.nv) if split == "val" else slice(self.nv, self.nv + self.ns)
        logit = self.u[sl] + B_ARCH * self.eta[arch][sl] + self.sigma(key, arch, target) * self.eps(key)[copy, sl]
        return (1.0 / (1.0 + np.exp(-logit))).astype(np.float32)

    def copies(self, key: str, arch: str, target: float, split: str, mode: str) -> np.ndarray:
        first = self.scores(key, arch, target, split, 0)
        if mode == "invariant":
            return np.stack([first] * N_ELEMENTS)
        return np.stack([first] + [self.scores(key, arch, target, split, k) for k in range(1, N_ELEMENTS)])


@dataclass
class _Spec:
    e034: tuple = E034_A
    e041: tuple = E041_A
    e028: tuple = E028_FAKE
    seconds: dict = field(default_factory=lambda: dict(SECONDS_FAKE))
    states: dict = field(default_factory=dict)  # (variant, seed) -> state ("missing": no directory)
    resumed: dict = field(default_factory=dict)  # (variant, seed) -> (session_seconds, active_seconds)
    no_val: tuple = ()  # (variant, seed) without CPU readouts
    kept_offset: dict = field(default_factory=dict)  # (variant, seed) -> summary.json minus the CPU readout
    copies: str = "invariant"  # or "noisy"
    real_e028: bool = False  # E028 as real 5x512 networks (random weights) scored by the real code
    sizes: dict = field(default_factory=lambda: dict(FAKE_SIZES))


@dataclass
class _Fake:
    world: World
    spec: _Spec
    design: _Design
    registry: dict  # real path of a run directory -> its designed copies of the validation rows
    target: dict  # run id -> (design key, architecture, designed val AUC)
    calls: list = field(default_factory=list)  # the run directories whose copies were computed
    mock: Any = None  # stands in for compute_copies: the designed copies, or the real code for real networks

    def __post_init__(self) -> None:
        def mock(d: Path, group: SymmetryGroup, XV: torch.Tensor, YV: torch.Tensor) -> np.ndarray:
            self.calls.append(os.path.realpath(d))
            got = self.registry.get(os.path.realpath(d))
            return got if got is not None else compute_copies(d, group, XV, YV)
        self.mock = mock


def _fake_world(root: Path, sizes: dict) -> World:
    nt, nv, ns = sizes["train"], sizes["val"], sizes["test"]
    return World(root=root, data=root / "data" / "processed", train=(0, nt), val=(nt, nt + nv),
                 test=(nt + nv, nt + nv + ns), cache=root / "runs" / "_e045_sym8",
                 half_periods={n: float(np.float32(v)) for n, v in e033.I002_HALF_PERIODS.items()},
                 require_commit=False)


def _fake_data(world: World, design: _Design) -> None:
    nt, n = world.train[1], world.test[1]
    rng = np.random.default_rng(7)
    X = rng.lognormal(0.0, 0.5, (n, len(FEATURE_NAMES))).astype(np.float32)
    for j, name in enumerate(FEATURE_NAMES):
        if name.endswith("_phi"):  # the measured ranges of the real columns: the group's half-periods are I002's
            a = np.float32(e033.I002_HALF_PERIODS[name])
            X[:, j] = rng.uniform(-float(a), float(a), n).astype(np.float32)
            X[0, j], X[1, j] = -a, a
        elif name.endswith("_eta"):
            X[:, j] = rng.uniform(-2.4, 2.4, n).astype(np.float32)
    y = np.concatenate([rng.integers(0, 2, nt).astype(np.uint8), design.y])
    world.data.mkdir(parents=True, exist_ok=True)
    np.save(world.data / "X.npy", X)
    np.save(world.data / "y.npy", y)
    (world.data / "manifest.json").write_text(json.dumps({"features": list(FEATURE_NAMES), "rows": n, "fake": True}))


def _fake_eval(d: Path, split: str, ck: str, epoch: int, scores: np.ndarray, y: np.ndarray, at: str,
               symmetry: dict | None = None) -> float:
    """What higgs.evaluate writes (and, for ck ema1_best_sym8, the future option's contract)."""
    if scores.ndim == 2:
        s64 = scores.astype(np.float64).mean(axis=0)
        payload = {"y": y.astype(np.uint8), "copies": scores.astype(np.float32), "score": s64.astype(np.float32)}
    else:
        s64 = scores.astype(np.float64)
        payload = {"y": y.astype(np.uint8), "score": scores.astype(np.float32)}
    auc = roc_auc(y, s64)
    rec = {"auc": auc, "auc_se": auc_ci(y, s64)["se"], "n": int(y.size), "positive_fraction": float(y.mean()),
           "checkpoint": ck, "split": split, "epoch": epoch, "evaluated_at": at}
    if symmetry is not None:
        rec["symmetry"] = symmetry
    (d / "eval").mkdir(exist_ok=True)
    (d / "eval" / f"{split}@{ck}.json").write_text(json.dumps(rec))
    np.savez(d / "eval" / f"{split}@{ck}_scores.npz", **payload)  # uncompressed: np.load reads both
    return auc


def _fake_ledger(world: World, run_id: str, ck: str, auc: float, at: str, reason: str) -> None:
    p = world.root / "memory" / "experiments" / "test_ledger.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a") as fh:
        fh.write(json.dumps({"at": at, "run_id": run_id, "split": "test", "checkpoint": ck, "reason": reason,
                             "metrics": {"auc": auc, "discovery_z": 1.0}}) + "\n")


_CONFIGS: dict[str, dict] = {}  # the registered configs, read once by the self-test


def _fake_run(world: World, g: Group, seed: int, state: str, kept: float | None, epoch: int, seconds: float,
              resumed: tuple | None = None, model_state: dict | None = None) -> Path:
    d = run_dir(world, g, seed)
    d.mkdir(parents=True)
    if g.config not in _CONFIGS:
        _CONFIGS[g.config] = load_config(ROOT / "configs" / g.config, [])
    cfg = {**_CONFIGS[g.config], "seed": seed}
    (d / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    (d / "meta.json").write_text(json.dumps({"run_id": g.run_id(seed), "seed": seed}))
    session, active = (seconds, seconds + 2.5) if resumed is None else resumed
    (d / "status.json").write_text(json.dumps({"state": state, "resumes": 0 if resumed is None else 1,
                                               "active_seconds": active}))
    if state != DONE:
        return d
    (d / "summary.json").write_text(json.dumps({"session_seconds": session, "active_seconds": active, "ema": {
        "best": {"ema1": {"epoch": epoch, "auc": kept, "loss": 0.39}}}}))
    (d / "checkpoints").mkdir()
    torch.save({"model": model_state or {}, "epoch": epoch, "val_auc": kept, "window_epochs": 1},
               d / "checkpoints" / f"{CHECKPOINT}.pt")
    return d


_DESIGNS: dict[tuple, _Design] = {}


def _build(root: Path, spec: _Spec) -> _Fake:
    world = _fake_world(root, spec.sizes)
    key = (spec.sizes["val"], spec.sizes["test"])
    design = _DESIGNS.setdefault(key, _Design(*key))
    _fake_data(world, design)
    nv = spec.sizes["val"]
    yv, yt = design.y[:nv], design.y[nv:]
    fake = _Fake(world, spec, design, {}, {})
    X = np.load(world.data / "X.npy") if spec.real_e028 else None
    for i, s in enumerate(E028.seeds):
        rid, k = E028.run_id(s), f"E028-s{s}"
        net_state = None
        if spec.real_e028:  # a real 5x512 BatchNorm network with random weights, scored as higgs.evaluate would
            from higgs.model import build_model
            cfg = load_config(ROOT / "configs" / E028.config, [])
            torch.manual_seed(s)
            net = build_model(len(FEATURE_NAMES), cfg["model"])
            net.eval()
            bs = int(cfg["runtime"]["eval_batch_size"])
            with torch.no_grad():
                vs = predict(net, torch.from_numpy(X[slice(*world.val)]), torch.from_numpy(yv.astype(np.float32)),
                             bs)[1].astype(np.float32)
                ts = predict(net, torch.from_numpy(X[slice(*world.test)]), torch.from_numpy(yt.astype(np.float32)),
                             bs)[1].astype(np.float32)
            net_state = net.state_dict()
        else:
            vs, ts = design.scores(k, "MLP", spec.e028[i], "val"), design.scores(k, "MLP", spec.e028[i], "test")
        kept = roc_auc(yv, vs.astype(np.float64))
        d = _fake_run(world, E028, s, DONE, kept, E028_EPOCHS[i], E028_SECONDS_FAKE[i], model_state=net_state)
        _fake_eval(d, "val", CHECKPOINT, E028_EPOCHS[i], vs, yv, "2026-12-17T16:52:02Z")
        auc_t = _fake_eval(d, "test", CHECKPOINT, E028_EPOCHS[i], ts, yt, E028_TEST_AT)
        _fake_ledger(world, rid, CHECKPOINT, auc_t, E028_TEST_AT, "E028's registered test evaluation (fake)")
        if not spec.real_e028:
            fake.registry[os.path.realpath(d)] = design.copies(k, "MLP", spec.e028[i], "val", spec.copies)
            fake.target[rid] = (k, "MLP", spec.e028[i])
    for i, s in enumerate(E035.seeds):
        _fake_run(world, E035, s, DONE, E035_FAKE[i], 26, 1850.0)
    for v, g in VARIANTS.items():
        targets = spec.e034 if v == "E034" else spec.e041
        for i, s in enumerate(g.seeds):
            state = spec.states.get((v, s), DONE)
            if state == "missing":
                continue
            k, epoch = f"{v}-s{s}", 40 - i
            vs = design.scores(k, v, targets[i], "val")
            kept = roc_auc(yv, vs.astype(np.float64)) + spec.kept_offset.get((v, s), 0.0)
            d = _fake_run(world, g, s, state, kept, epoch, spec.seconds[v][i], spec.resumed.get((v, s)))
            if state == DONE and (v, s) not in spec.no_val:
                _fake_eval(d, "val", CHECKPOINT, epoch, vs, yv, "2026-12-20T09:00:00Z")
            fake.registry[os.path.realpath(d)] = design.copies(k, v, targets[i], "val", spec.copies)
            fake.target[g.run_id(s)] = (k, v, targets[i])
    return fake


def _fake_test_eval(fake: _Fake, run_ids: list[str], sym8: bool, at: str | None = None, flip_row: int | None = None,
                    short: bool = False) -> None:
    """The user's higgs.evaluate --split test run for these members (the option's contract for sym8). flip_row and
    short write a consistent file (json, scores and ledger agree) on other labels or one row fewer."""
    w, nv = fake.world, fake.spec.sizes["val"]
    sym = {"copies": N_ELEMENTS, "half_periods": dict(w.half_periods)}
    for rid in run_ids:
        k, arch, target = fake.target[rid]
        d = w.root / "runs" / rid
        epoch = torch.load(d / "checkpoints" / f"{CHECKPOINT}.pt", weights_only=True)["epoch"]
        when = at or utcnow_iso()
        yt = fake.design.y[nv:].copy()
        if flip_row is not None:
            yt[flip_row] = 1 - yt[flip_row]
        arr = (fake.design.copies(k, arch, target, "test", fake.spec.copies) if sym8
               else fake.design.scores(k, arch, target, "test"))
        if short:
            yt, arr = yt[:-1], arr[..., :-1]
        auc = _fake_eval(d, "test", SYM8 if sym8 else CHECKPOINT, epoch, arr, yt, when, sym if sym8 else None)
        _fake_ledger(w, rid, SYM8 if sym8 else CHECKPOINT, auc, when, "E045's registered test evaluation (fake)")


def _mw_auc(y: np.ndarray, s: np.ndarray) -> float:
    """The Mann-Whitney AUC with average ranks (scipy), independent of labmind's code."""
    from scipy.stats import rankdata
    y = np.asarray(y).astype(bool)
    n1 = int(y.sum())
    n0 = y.size - n1
    r = rankdata(np.asarray(s, dtype=np.float64))
    return float((r[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def selftest() -> int:  # noqa: C901 (one scenario after another)
    global _COPIES_FN, _SYM8_AVAILABLE, _GIT_PROBLEMS
    n_ok, n_fail = 0, 0

    def check(cond: Any, what: str) -> None:
        nonlocal n_ok, n_fail
        if cond:
            n_ok += 1
        else:
            n_fail += 1
        print(f"  [{'ok' if cond else 'FAIL'}] {what}", flush=True)

    def raises(exc: type, fn: Callable[[], Any], contains: str = "") -> str | None:
        try:
            fn()
        except exc as e:  # noqa: PERF203
            msg = str(e) + " " + " ".join(getattr(e, "commands", []))
            return msg if contains in msg else None
        except Exception as e:  # noqa: BLE001
            return None if not isinstance(e, exc) else str(e)
        return None

    quiet = lambda msg: None  # noqa: E731
    torch.set_num_threads(3)
    _Audit.install()
    print("SYNTHETIC NUMBERS (selftest), NOT A RESULT")
    print("The records word the rule as quoted; the configs hash to the run ids; q018 queues the six runs:")
    for k, rec in RECORDS.items():
        text = _norm((ROOT / "memory" / "experiments" / f"{rec}.md").read_text())
        missing = [p for p in RULE_PHRASES[k] if _norm(p) not in text]
        check(not missing, f"{rec}: the rule's {len(RULE_PHRASES[k])} sentences" + (f" (missing: {missing})"
                                                                                    if missing else ""))
    for g in GROUPS.values():
        c = load_config(ROOT / "configs" / g.config, [])
        check((config_hash(c), c["experiment"]["name"]) == (g.hash, g.name), f"configs/{g.config}: {g.run_id(1)[:-3]}")
    qd = load_yaml(ROOT / QUEUE)
    queued = sorted(f"{load_config(ROOT / e['config'], e.get('overrides') or [])['experiment']['name']}/"
                    f"{config_hash(load_config(ROOT / e['config'], e.get('overrides') or []))}-s{s}"
                    for e in qd["runs"] for s in e["seeds"])
    check(queued == sorted(g.run_id(s) for g in VARIANTS.values() for s in g.seeds), f"{QUEUE}: the six run ids")

    print("\nThe rule's pure parts at their bounds:")
    check(all(bar_at(float(c)) == v for c, v in COMPUTE_BAR.items()), "the bar at c = 1..5 is the decision log's")
    check(abs(bar_at(1.5) - (0.89878 + 0.90026) / 2) < 1e-15 and abs(bar_at(4.5) - 0.901085) < 1e-15,
          "the bar is linear between integers (c = 1.5, 4.5)")
    check(abs(bar_at(1.22) - 0.89911) < 5e-6 and abs(bar_at(1.56) - 0.89961) < 5e-6,
          "the bar at the records' estimates: c 1.22 -> about 0.89911 (E034), 1.56 -> about 0.89961 (E041)")
    check(all(raises(ReadoutError, lambda c=c: bar_at(c), "outside [1, 5]") for c in (0.999, 5.001, math.nan)),
          "no bar outside c in [1, 5]: the readout stops")
    zero = [0.0, 0.0, 0.0]
    check(rule1([5e-4] * 3, zero)["rule1"] and not rule1([np.nextafter(5e-4, 0.0)] * 3, zero)["rule1"],
          "rule 1: gain exactly 0.0005 holds, the next float below does not")
    s = 2.0 ** -11  # exact: pooled SD s, gain 2s
    check(not rule1([s, 2 * s, 3 * s], [-s, 0.0, s])["rule1"] and rule1([x + 2.0 ** -30 for x in (s, 2 * s, 3 * s)],
                                                                        [-s, 0.0, s])["rule1"],
          "rule 1: gain exactly twice the pooled SD fails ('more than'), a hair above holds")
    check(abs(pooled_sd([1.0, 2.0, 4.0], [0.0, 3.0]) - math.sqrt((2 * statistics.variance([1.0, 2.0, 4.0])
                                                                  + statistics.variance([0.0, 3.0])) / 3)) < 1e-15,
          "the pooled SD weights each group's variance by its degrees of freedom")

    def rep(by_seed: dict, mean: float | None = None, q: bool = True) -> dict:
        vals = list(by_seed.values())
        return {"qualifies": q, "kept_by_seed": by_seed, "mean": statistics.mean(vals) if mean is None else mean}

    z3 = {"s1": 0.0, "s2": 0.0, "s3": 0.0}
    check(choose_variant(rep(z3), rep({k: 2e-4 for k in z3}))["V"] == "E041"
          and choose_variant(rep(z3), rep({k: float(np.nextafter(2e-4, 0.0)) for k in z3}))["V"] == "E034",
          "E041 over E034: a lead of exactly 0.0002 (paired SE 0) gives E041, the next float below E034")
    c = choose_variant(rep(z3), rep({"s1": 8e-4, "s2": -3e-4, "s3": 9e-4}))
    check(c["V"] == "E034" and c["margin_holds"] and not c["paired_holds"],
          "E041 leads by more than 0.0002 but its paired mean is within 2 SE: E034")
    check(choose_variant(rep(z3), rep({k: 4e-4 for k in z3}, q=False))["V"] == "E034"
          and choose_variant(rep(z3, q=False), rep(z3))["V"] == "E041"
          and choose_variant(rep(z3, q=False), rep(z3, q=False))["V"] is None,
          "one qualifies: that one; neither: no V")
    c = choose_variant(rep(z3), rep({"s1": 4e-4, "s3": 4e-4}))
    check(c["V"] == "E041" and c["common_seeds"] == ["s1", "s3"], "a failed E041 seed: paired over the common seeds")
    c = choose_variant(rep({"s1": 0.0, "s2": 0.0}), rep({"s2": 9e-4, "s3": 9e-4}))
    check(c["V"] == "E034" and c["paired_se"] is None, "one common seed: no SE, the paired clause fails, E034")
    seeds = [{"seed": 1, "state": DONE, "kept_auc": 0.9, "seconds": 6000.0}, {"seed": 2, "state": "failed"},
             {"seed": 3, "state": "diverged"}]
    r = variant_report("E034", seeds, list(E035_FAKE), 5421.35)
    check(not r["formed"] and not r["qualifies"], "a variant with one finished seed is not formed")
    seeds = [{"seed": i, "state": DONE, "kept_auc": a, "seconds": 5421.0 * 1.25} for i, a in
             ((1, 0.9021), (2, 0.9023), (3, 0.9019))]
    r = variant_report("E034", seeds, list(E035_FAKE), 5421.35)
    check(r["c"] == 1.25 and r["bar"] == bar_at(1.25) and abs(r["mean_seeds_2_3"] - 0.9021) < 1e-15
          and r["qualifies"], "c = mean seconds / 5,421; E034's mean of seeds 2-3 beside the three-seed mean")
    slow = [dict(x, seconds=5421.0 * 6) for x in seeds]
    check(raises(ReadoutError, lambda: variant_report("E034", slow, list(E035_FAKE), 5421.35), "outside [1, 5]"),
          "c = 6 with rule 1 holding: no bar to decide, the readout stops")
    slow = [dict(x, seconds=5421.0 * 6, kept_auc=0.8968) for x in seeds]
    r = variant_report("E034", slow, list(E035_FAKE), 5421.35)
    check(not r["rule1"] and r["bar"] is None and not r["qualifies"] and "outside [1, 5]" in r["why"],
          "c = 6 with rule 1 failing: the variant does not qualify, and the readout goes on")

    macs = {"C1": 4_830_000, "C2": 5_300_000, "C3": 10_130_000, "C4": 81_040_000}
    se0 = lambda a, b: 0.0  # noqa: E731
    r = select({"C1": 0.0, "C2": 1e-4, "C3": 1.5e-4, "C4": 2e-4}, macs, se0)
    check(r["best"] == "C4" and r["chosen"] == "C2" and not r["rows"][0]["qualifies"],
          "selection: the cheapest within 0.0002 of B (C1 exactly 0.0002 below does not qualify)")
    r = select({"C1": 0.0, "C2": 0.0, "C3": 1e-3, "C4": 0.0}, macs, lambda a, b: 5e-4)
    r2 = select({"C1": 0.0, "C2": 0.0, "C3": 1e-3, "C4": 0.0}, macs, lambda a, b: float(np.nextafter(5e-4, 0.0)))
    check(r["chosen"] == "C1" and r2["chosen"] == "C3",
          "selection: exactly 2 paired SE below B qualifies; 2 x the next float below does not")
    r = select({"C1": 0.0, "C2": 0.0, "C3": 1e-3, "C4": 1e-3}, macs, se0)
    check(r["best"] == "C3" and r["chosen"] == "C3", "selection: an exact tie for B goes to the cheaper (C3, not C4)")
    r = select({"C1": 1e-3, "C2": 0.0, "C3": 5e-4, "C4": 0.0}, macs, lambda a, b: 1.0)
    check(r["best"] == "C1" and r["chosen"] == "C1", "selection: the best is the cheapest")
    r = select({"C2": 0.5, "C2x8": 0.5}, {"C2": 5_300_000, "C2x8": 42_400_000}, se0)
    check(r["best"] == "C2" and r["chosen"] == "C2", "selection without T: C2 against C2x8, a tie goes to C2")

    for V, n_t, want in (("E034", 3, (4_830_000, 5_300_000, 10_130_000, 81_040_000)),
                         ("E041", 3, (5_040_000, 5_300_000, 10_340_000, 82_720_000)),
                         ("E034", 2, (3_220_000, 5_300_000, 8_520_000, 68_160_000))):
        p = candidate_parts(V)
        check(tuple(inference_macs(p[k], n_t, 5, V) for k in ("C1", "C2", "C3", "C4")) == want,
              f"inference multiply-adds, {V} with {n_t} seeds: {[f'{x / 1e6:.2f}M' for x in want]}")
    p = candidate_parts(None)
    check(inference_macs(p["C2"], 0, 5, None) == 5_300_000 and inference_macs(p["C2x8"], 0, 5, None) == 42_400_000,
          "without T: C2 5.30M, C2x8 42.40M")
    c34 = 6640.0 / E028_SECONDS
    p = candidate_parts("E034")
    t = {k: training_runs(p[k], 3, 5, c34) for k in p}
    check(abs(t["C1"] - 3 * c34) < 1e-15 and t["C2"] == 5.0 and abs(t["C3"] - (3 * c34 + 5)) < 1e-15
          and t["C4"] == t["C3"] and round(t["C1"], 1) == 3.7 and round(t["C3"], 1) == 8.7,
          "training in E028 runs: T 3c (about 3.7 for E034), E031 5, M 3c + 5 (about 8.7), M8 as M")

    rng = np.random.default_rng(3)
    yy = rng.random(4000) < 0.5
    sc = {f"t{i}": rng.random(4000) for i in range(3)} | {f"e{i}": rng.random(4000) for i in range(5)}
    tids, eids = [f"t{i}" for i in range(3)], [f"e{i}" for i in range(5)]
    m3 = mixture(candidate_parts("E034")["C3"], tids, eids, sc, {})
    check(np.allclose(m3, sum(sc[r] / 6 for r in tids) + sum(sc[r] / 10 for r in eids), rtol=0, atol=1e-15),
          "M weighs each transformer 1/6 and each MLP 1/10")
    xs = {r: float(rng.normal()) for r in tids + eids}
    jk = jackknife(lambda d: 0.5 * statistics.mean([xs[r] for r in tids if r not in d])
                   + 0.5 * statistics.mean([xs[r] for r in eids if r not in d]), tids, eids)
    want = 0.25 * statistics.variance([xs[r] for r in tids]) / 3 + 0.25 * statistics.variance([xs[r] for r in eids]) / 5
    check(abs(jk["var"] - want) < 1e-14 and set(jk["parts"]) == {"T", "E"},
          "jackknife: for a weighted mean, the variance is a^2 s_T^2 / n_T + b^2 s_E^2 / n_E (the two parts summed)")
    jk = jackknife(lambda d: statistics.mean([xs[r] for r in eids if r not in d]), tids, eids)
    check(jk["parts"]["T"]["var"] == 0.0, "jackknife: a part the statistic does not depend on adds nothing")
    a, b = sc["t0"], sc["e0"]
    d, lin = delong_test(yy, a, b), delong_linear(yy, [a, b], [-1.0, 1.0])
    check(abs(lin["value"] - d["diff"]) < 1e-15 and abs(lin["se"] - d["se"]) < 1e-15,
          "DeLong of a linear combination: weights (-1, 1) give labmind's paired test")
    check(raises(ReadoutError, lambda: _guard(Path("x/eval/test@ema1_best.json")), "refusing")
          and raises(ReadoutError, lambda: _guard(Path("memory/experiments/test_ledger.jsonl")), "refusing")
          and _guard(Path("x/eval/val@ema1_best.json")).name == "val@ema1_best.json",
          "_guard: a file named *test* is refused outside the test readout")

    # ------------------------------------------------------------ scenarios on fake runs
    original = (_COPIES_FN, _SYM8_AVAILABLE, _GIT_PROBLEMS, globals()["_rows"], globals()["real_world"])
    _SYM8_AVAILABLE = lambda: False  # noqa: E731  (as registered: higgs.evaluate without --symmetry-copies)
    row_stops: list[tuple[int, int, int]] = []

    def spy(world: World, name: str, start: int, stop: int) -> np.ndarray:
        row_stops.append((start, stop, world.val[1]))
        return original[3](world, name, start, stop)

    globals()["_rows"] = spy
    validate_test_reads: list[str] = []
    tmp_root = Path(tempfile.mkdtemp(prefix="e045_selftest_"))
    counter = [0]

    def fresh(spec: _Spec) -> _Fake:
        counter[0] += 1
        return _build(tmp_root / f"w{counter[0]}", spec)

    def clone(fake: _Fake) -> _Fake:
        counter[0] += 1
        root = tmp_root / f"w{counter[0]}"
        old = os.path.realpath(fake.world.root)
        shutil.copytree(old, root, ignore=lambda d, names: ["data"] if os.path.realpath(d) == old else [])
        (root / "data").symlink_to(os.path.join(old, "data"), target_is_directory=True)  # the data are never altered
        registry = {os.path.realpath(root / os.path.relpath(k, old)): v for k, v in fake.registry.items()}
        return _Fake(_fake_world(root, fake.spec.sizes), fake.spec, fake.design, registry, fake.target)

    def sel_path(fake: _Fake) -> Path:
        return default_selection(fake.world.root)

    def out_path(fake: _Fake) -> Path:
        return default_test_out(fake.world.root)

    def attempt(fake: _Fake, fn: Callable[[], Any], exc: type | None = None, contains: str = "",
                validate_call: bool = True) -> tuple[Any, str | None, set[str]]:
        """fn() under the audit of opened files and with the copies' stand-in; (value, message, test files opened).
        With exc, the call must raise it with ``contains`` in its message (else the message is None)."""
        global _COPIES_FN
        au = _Audit(fake.world.root)
        value, msg = None, None
        _COPIES_FN = fake.mock
        try:
            with au:
                try:
                    value = fn()
                except (ReadoutError, Waiting) as e:
                    if exc is None:
                        raise
                    text = str(e) + " " + " ".join(getattr(e, "commands", []))
                    msg = text if isinstance(e, exc) and contains in text else None
                    if msg is None:
                        print(f"    (raised {type(e).__name__}: {text[:300]})")
        finally:
            _COPIES_FN = original[0]
            if validate_call:
                validate_test_reads.extend(sorted(au.test_reads()))
        if exc is not None and msg is None and value is not None:
            print("    (nothing was raised)")
        return value, msg, au.test_reads()

    def val_ok(fake: _Fake, **kw: Any) -> tuple[dict, str, set[str]]:
        (doc, status), _, reads = attempt(fake, lambda: validate(fake.world, sel_path(fake), test_out=out_path(fake),
                                                                 log=quiet, **kw))
        return doc, status, reads

    def val_fail(fake: _Fake, exc: type, contains: str, **kw: Any) -> str | None:
        return attempt(fake, lambda: validate(fake.world, sel_path(fake), test_out=out_path(fake), log=quiet, **kw),
                       exc, contains)[1]

    def test_ok(fake: _Fake, model: str) -> tuple[dict, set[str]]:
        doc, _, reads = attempt(fake, lambda: test_readout(fake.world, sel_path(fake), model, out_path(fake),
                                                           log=quiet), validate_call=False)
        return doc, reads

    def test_fail(fake: _Fake, model: str, exc: type, contains: str) -> tuple[str | None, set[str]]:
        _, msg, reads = attempt(fake, lambda: test_readout(fake.world, sel_path(fake), model, out_path(fake),
                                                           log=quiet), exc, contains, validate_call=False)
        return msg, reads

    def expected_reads(fake: _Fake, items: list[tuple[str, str]]) -> set[str]:
        out = {os.path.realpath(p) for r, kind in items for p in test_files(fake.world, r, kind)}
        return out | {os.path.realpath(fake.world.root / "memory" / "experiments" / "test_ledger.jsonl")}

    def designed(fake: _Fake, rid: str, split: str) -> np.ndarray:
        k, arch, target = fake.target[rid]
        return fake.design.scores(k, arch, target, split).astype(np.float64)

    def manual(fake: _Fake, doc: dict, key: str, split: str, drop: frozenset = frozenset()) -> np.ndarray:
        """A candidate's probability rebuilt here from the designed arrays (not from the readout's files)."""
        out: Any = 0.0
        for part in doc["result"]["candidates"][key]["parts"]:
            arrs = []
            for r in part["members"]:
                if r in drop:
                    continue
                k, arch, target = fake.target[r]
                arrs.append(fake.design.copies(k, arch, target, split, fake.spec.copies).astype(np.float64).mean(axis=0)
                            if part["copies"] else designed(fake, r, split))
            out = out + part["weight"] * np.mean(arrs, axis=0)
        return out

    def brute_jk(vt: list[float], ve: list[float]) -> float:
        parts = [(len(v) - 1) / len(v) * sum((x - statistics.fmean(v)) ** 2 for x in v) for v in (vt, ve) if v]
        return math.sqrt(sum(parts))

    def show(doc: dict) -> None:
        r = doc["result"]
        print(f"    V = {r['variant']['V']}; " + ", ".join(f"{k} {c['auc']:.5f}" for k, c in r["candidates"].items())
              + f"; B {r['selection']['best']}, chosen {r['chosen']['key']}")

    def indent(text: str) -> str:
        return "\n".join("    " + x for x in text.splitlines())

    E_IDS = [E028.run_id(s) for s in E028.seeds]
    T41 = [VARIANTS["E041"].run_id(s) for s in (1, 2, 3)]
    T34 = [VARIANTS["E034"].run_id(s) for s in (1, 2, 3)]
    try:
        # ---------------------------------------------------- A: both qualify, E041 leads by the margin; C3
        print("\n--- A: both variants qualify, E041 leads by the margin; copies invariant (C4 ties C3)")
        A = fresh(_Spec())
        row_stops.clear()
        doc, status, tr = val_ok(A)
        res = doc["result"]
        print(indent(render_selection(doc)))
        check(status == "written" and sel_path(A).is_file(), "the selection is written")
        check(not tr, "--validate opened no file named *test* (an audit hook records every open)")
        check(row_stops and max(x[1] for x in row_stops) == A.world.val[1] and min(x[0] for x in row_stops) == 0,
              "data rows read: the training rows (the group's ranges) and the validation rows, nothing beyond")
        yv = A.design.y[: A.spec.sizes["val"]]
        kept34 = [roc_auc(yv, designed(A, r, "val")) for r in T34]
        v34 = res["variants"]["E034"]
        check(abs(v34["mean"] - statistics.mean(kept34)) < 1e-15
              and v34["c"] == statistics.mean(SECONDS_FAKE["E034"]) / 5421.0 and v34["bar"] == bar_at(v34["c"]),
              f"E034: the mean of summary.json's kept values {v34['mean']:.6f}; c = mean session_seconds / 5,421 = "
              f"{v34['c']:.4f}; bar {v34['bar']:.6f}")
        check(v34["qualifies"] and res["variants"]["E041"]["qualifies"] and res["variant"]["V"] == "E041",
              "both qualify; E041 leads by >= 0.0002 and its paired mean exceeds 2 SE: V = E041")
        check(res["members_T"] == T41 and res["members_E"] == E_IDS, "T: E041's three seeds; E: E028's five")
        check(all(abs(res["candidates"][k]["auc"] - _mw_auc(yv, manual(A, doc, k, "val"))) < 1e-12
                  for k in ("C1", "C2", "C3", "C4")),
              "every candidate's val AUC equals a Mann-Whitney AUC (scipy) of the mixture rebuilt from the design")
        check(res["candidates"]["C4"]["auc"] == res["candidates"]["C3"]["auc"] and res["selection"]["best"] == "C3",
              "invariant copies: C4's AUC equals C3's exactly, and B is the cheaper, C3")
        check(res["chosen"]["key"] == "C3", f"chosen: {res['chosen']['key']} (C3 by design)")
        ch = res["chosen"]
        s_c3 = manual(A, doc, "C3", "val")
        vt = [_mw_auc(yv, manual(A, doc, "C3", "val", frozenset({r}))) for r in T41]
        ve = [_mw_auc(yv, manual(A, doc, "C3", "val", frozenset({r}))) for r in E_IDS]
        check(abs(ch["jackknife"]["se"] - brute_jk(vt, ve)) < 1e-12 and ch["jackknife"]["parts"]["T"]["n"] == 3
              and ch["jackknife"]["parts"]["E"]["n"] == 5,
              f"the chosen model's jackknife SE {ch['jackknife']['se']:.6f}: three plus five delete-one ensembles, "
              "equal to a brute-force recomputation")
        e031 = np.mean([designed(A, r, "val") for r in E_IDS], axis=0)
        check(abs(ch["minus_E031"]["delong_se"] - delong_test(yv.astype(bool), e031, s_c3)["se"]) < 1e-12
              and abs(ch["minus_E031"]["diff"] - (_mw_auc(yv, s_c3) - _mw_auc(yv, e031))) < 1e-12,
              "the chosen model minus E031: the difference and its paired DeLong SE")
        nets = [_mw_auc(yv, designed(A, r, "val")) for r in E_IDS]
        jm = brute_jk([_mw_auc(yv, manual(A, doc, "C3", "val", frozenset({r}))) - statistics.mean(nets) for r in T41],
                      [_mw_auc(yv, manual(A, doc, "C3", "val", frozenset({r}))) - statistics.mean(
                          [a for q, a in zip(E_IDS, nets) if q != r]) for r in E_IDS])
        m = ch["minus_E028_mean_network"]
        check(abs(m["diff"] - (_mw_auc(yv, s_c3) - statistics.mean(nets))) < 1e-12 and m["delong_se"] > 0
              and abs(m["jackknife"]["se"] - jm) < 1e-12,
              "the chosen model minus E028's mean network (the mean of the five AUCs), with both SEs")
        c41 = res["variants"]["E041"]["c"]
        check(ch["inference_macs"] == 3 * 1_680_000 + 5 * 1_060_000
              and abs(ch["training_e028_runs"] - (3 * c41 + 5)) < 1e-12,
              f"the chosen model's cost: {ch['inference_macs'] / 1e6:.2f}M multiply-adds per event, "
              f"{ch['training_e028_runs']:.2f} E028 runs of training")
        p = res["prediction_val"]
        check(p is not None and abs(p["M_minus_better_of_T_and_E031"] - (res["candidates"]["C3"]["auc"] - max(
            res["candidates"]["C1"]["auc"], res["candidates"]["C2"]["auc"]))) < 1e-15,
              "the prediction on validation: M minus the better of T and E031")
        shas = {r: hashlib.sha256((A.world.root / "runs" / r / "checkpoints" / "ema1_best.pt").read_bytes())
                .hexdigest() for r in T41 + E_IDS}
        check(set(res["members"]) == set(shas) and all(res["members"][r]["checkpoint_sha256"] == shas[r] for r in shas),
              "the selection records every member's checkpoint sha256 (and no other run as a member)")
        mtime, n_calls = sel_path(A).stat().st_mtime_ns, len(A.calls)
        _, status, _ = val_ok(A)
        check(status == "unchanged" and sel_path(A).stat().st_mtime_ns == mtime and len(A.calls) == n_calls,
              "a second --validate: the same result, the selection left as it is, the cache reused")
        msg, tr = test_fail(A, "C1", ReadoutError, "only the chosen model")
        check(msg and not tr, "--test --model C1 (not the chosen model): refused, no test file opened")
        msg, tr = test_fail(A, "C3", Waiting, "--split test --checkpoint ema1_best --device cpu --reason")
        check(msg and all(r in msg for r in T41) and not any(r in msg for r in E_IDS) and not tr
              and msg.rstrip().endswith('" > /dev/null') and "selection sha256" in msg,
              "--test before the transformers' test evaluation: waits with the one higgs.evaluate command for E041's "
              "three seeds (its printout of test AUCs discarded); no test file opened")
        Apre = clone(A)  # the state before the test evaluation, for the refusals below
        _fake_test_eval(A, T41, sym8=False)
        asked: list[list[str]] = []
        _GIT_PROBLEMS = lambda root, paths: asked.append([os.path.relpath(x, root) for x in paths]) or []  # noqa
        A.world.require_commit = True
        try:
            tdoc, tr = test_ok(A, "C3")
        finally:
            A.world.require_commit, _GIT_PROBLEMS = False, original[2]
        t = tdoc["result"]
        print(indent(render_test(tdoc)))
        check(asked == [[SCRIPT_REL, os.path.relpath(sel_path(A), A.world.root), RECORD_REL]],
              "--test asks git whether the script, the selection and E045's record are committed")
        want = expected_reads(A, [(r, "given") for r in E_IDS + T41])
        check(tr == want, f"--test opened exactly {len(want)} test files: the three members' and E028's five "
                          "test@ema1_best json and scores, and the ledger")
        yt = A.design.y[A.spec.sizes["val"]:]
        s_t = manual(A, doc, "C3", "test")
        check(abs(t["auc"] - _mw_auc(yt, s_t)) < 1e-12,
              f"test AUC {t['auc']:.6f}: equal to a Mann-Whitney AUC of the mixture rebuilt from the design")
        nets_t = {r: _mw_auc(yt, designed(A, r, "test")) for r in E_IDS}
        check(len(t["vs_E028_networks"]) == 5 and all(
            abs(x["diff"] - (t["auc"] - nets_t[x["run_id"]])) < 1e-12 and abs(x["delong_se"] - delong_test(
                yt.astype(bool), designed(A, x["run_id"], "test"), s_t)["se"]) < 1e-12 for x in t["vs_E028_networks"]),
              "paired DeLong against each of E028's five networks: differences and SEs")
        sm = t["vs_E028_summary"]
        dd = [t["auc"] - nets_t[r] for r in E_IDS]
        check(abs(sm["mean_diff"] - statistics.mean(dd)) < 1e-12 and abs(sm["min_diff"] - min(dd)) < 1e-12
              and abs(sm["max_diff"] - max(dd)) < 1e-12, "their mean and range")
        jm = brute_jk([_mw_auc(yt, manual(A, doc, "C3", "test", frozenset({r}))) - statistics.mean(nets_t.values())
                       for r in T41],
                      [_mw_auc(yt, manual(A, doc, "C3", "test", frozenset({r}))) - statistics.mean(
                          [nets_t[q] for q in E_IDS if q != r]) for r in E_IDS])
        check(abs(sm["jackknife"]["se"] - jm) < 1e-12
              and all("values" not in v for v in sm["jackknife"]["parts"].values())
              and all("values" not in v for v in t["jackknife"]["parts"].values()),
              "the jackknife SE of the mean difference (brute force); no delete-one AUC is kept on test")
        v = t["vs_0.893"]
        check(abs(v["diff"] - (t["auc"] - 0.893)) < 1e-15 and v["wording"].startswith(
            "better than 0.893 at higher compute" if t["auc"] > 0.893 else "not above 0.893") and "multiply-adds"
              in v["wording"], "against 0.893: the difference, worded by its sign, with the cost")
        check(abs(t["prediction_test"]["minus_0.89905"] - (t["auc"] - 0.89905)) < 1e-15, "the prediction on test")
        rd = [x for x in tdoc["reads"] if x.get("files")]
        check(len(rd) == 8 and all(f["sha256"] == hashlib.sha256((A.world.root / f["path"]).read_bytes()).hexdigest()
                                   for x in rd for f in x["files"])
              and sorted(x["run_id"] for x in rd if x["ledger_entries"][0]["at"] == E028_TEST_AT) == sorted(E_IDS)
              and all(x["role"] == "member and E028 comparison" for x in rd if x["run_id"] in E_IDS),
              "the output records every test file read, with its sha256 and ledger entries (E028's five included)")
        check(out_path(A).is_file() and json.loads(out_path(A).read_text())["result"]["auc"] == t["auc"],
              "the test readout is written")
        msg, tr = test_fail(A, "C3", ReadoutError, "read once")
        check(msg and not tr, "--test a second time: refused (its output exists), no test file opened")
        alt = json.loads(sel_path(A).read_text())
        alt["result"]["candidates"]["C1"]["auc"] += 1e-9
        sel_path(A).write_text(json.dumps(alt))
        check(val_fail(A, ReadoutError, "frozen", overwrite=True),
              "--validate --overwrite over another result after the test readout: refused (the selection is frozen)")

        print("\nRefusals and integrity checks of --test (each on a copy of A before its test evaluation):")

        def refusal(title: str, prepare: Callable[[_Fake], None], model: str, exc: type, contains: str,
                    none_opened: bool) -> None:
            R = clone(Apre)
            prepare(R)
            msg, tr = test_fail(R, model, exc, contains)
            log = attempts_path(out_path(R))
            if none_opened:
                ok, what = not tr and not log.exists(), "no test file opened"
            else:  # the stopped attempt records exactly the test files it opened (the audit's list)
                rows = [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []
                got = ({os.path.realpath(R.world.root / f["path"]) for f in rows[0]["test_files_opened"]}
                       if rows else None)
                ok = len(rows) == 1 and bool(tr) and got == tr and contains in rows[0]["stopped"] and all(
                    f["sha256"] for f in rows[0]["test_files_opened"])
                what = f"the {len(tr)} test files it opened recorded with their sha256"
            check(msg and ok, f"{title}: {(msg or 'not detected').strip()[:80]} ({what})")

        def alter(fn: Callable[[dict], None]) -> Callable[[_Fake], None]:
            def prepare(R: _Fake) -> None:
                d = json.loads(sel_path(R).read_text())
                fn(d)
                sel_path(R).write_text(json.dumps(d))
            return prepare

        def evaluated(then: Callable[[_Fake], None] | None = None, **kw: Any) -> Callable[[_Fake], None]:
            def prepare(R: _Fake) -> None:
                _fake_test_eval(R, T41, sym8=False, **kw)
                if then:
                    then(R)
            return prepare

        def ledger_edit(fn: Callable[[list[dict]], list[dict]]) -> Callable[[_Fake], None]:
            def then(R: _Fake) -> None:
                lp = R.world.root / "memory" / "experiments" / "test_ledger.jsonl"
                rows = fn([json.loads(x) for x in lp.read_text().splitlines()])
                lp.write_text("".join(json.dumps(e) + "\n" for e in rows))
            return then

        def new_checkpoint(R: _Fake) -> None:
            ck = R.world.root / "runs" / T41[1] / "checkpoints" / "ema1_best.pt"
            pl = torch.load(ck, weights_only=True)
            pl["note"] = "changed after the selection"
            torch.save(pl, ck)

        def bump(rows: list[dict]) -> list[dict]:
            for e in rows:
                if e["run_id"] == T41[0]:
                    e["metrics"]["auc"] += 1e-6
            return rows

        def flipped(R: _Fake) -> None:
            _fake_test_eval(R, T41[1:], sym8=False)
            _fake_test_eval(R, T41[:1], sym8=False, flip_row=0)

        def short(R: _Fake) -> None:
            _fake_test_eval(R, T41[:2], sym8=False)
            _fake_test_eval(R, T41[2:], sym8=False, short=True)

        refusal("no selection file", lambda R: sel_path(R).unlink(), "C3", ReadoutError, "no selection", True)
        refusal("one number of the selection altered (+1e-12)", alter(
            lambda d: d["result"]["candidates"]["C2"].update(auc=d["result"]["candidates"]["C2"]["auc"] + 1e-12)),
            "C3", ReadoutError, "no longer reproduce", True)
        refusal("the selection's chosen key changed to C1, read with --model C1", alter(
            lambda d: d["result"]["selection"].update(chosen="C1")), "C1", ReadoutError, "no longer reproduce", True)
        refusal("a member's checkpoint changed after the selection (its eight-copy cache now stale)",
                evaluated(new_checkpoint), "C3", ReadoutError, "stale: the checkpoint's sha256 changed", True)
        refusal("a member's checkpoint changed and its cache refreshed by --validate (which kept the selection)",
                evaluated(lambda R: (new_checkpoint(R), val_fail(R, ReadoutError, "--overwrite replaces it"))), "C3",
                ReadoutError, "differs from the one recorded at the selection", True)
        refusal("a member's test file on other labels (one row flipped)", flipped, "C3", ReadoutError, "labels",
                False)
        refusal("a member's test file one row short", short, "C3", ReadoutError, "test rows", False)
        refusal("a member's test AUC differs from its ledger entry", evaluated(ledger_edit(bump)), "C3",
                ReadoutError, "ledger entries", False)
        refusal("a member without a ledger entry", evaluated(ledger_edit(
            lambda rows: [e for e in rows if e["run_id"] != T41[1]])), "C3", ReadoutError, "no entry", False)
        refusal("a member's test evaluation dated before the selection", evaluated(at="2000-01-01T00:00:00Z"), "C3",
                ReadoutError, "predates the selection", False)
        refusal("E028's five test AUCs not those E028 recorded (a wrong record put in)", evaluated(
            lambda R: R.world.known_test.update(E028_mean_test=(0.5, 5.1e-6, "a wrong record"))), "C3", ReadoutError,
            "does not reproduce the recorded", False)
        refusal("one of E028's test files missing", evaluated(
            lambda R: (R.world.root / "runs" / E_IDS[2] / "eval" / "test@ema1_best.json").unlink()), "C3",
            ReadoutError, "existing test@ema1_best files are missing", True)
        refusal("the selection's eight-copy cache missing", evaluated(
            lambda R: shutil.rmtree(R.world.cache / T41[0])), "C3", ReadoutError, "does not recompute", True)
        R = clone(Apre)
        _fake_test_eval(R, T41, sym8=False)
        R.world.require_commit = True
        _GIT_PROBLEMS = lambda root, paths: [f"{SCRIPT_REL} is not committed"]  # noqa: E731
        try:
            msg, tr = test_fail(R, "C3", ReadoutError, "commit before the test look")
        finally:
            _GIT_PROBLEMS = original[2]
        check(msg and not tr, "the script not committed: refused (no test file opened)")
        R = clone(Apre)
        alter(lambda d: d["result"]["selection"].update(chosen="C1"))(R)
        check(val_fail(R, ReadoutError, "--overwrite replaces it"),
              "--validate over a selection with another result: refused without --overwrite")
        _, status, _ = val_ok(R, overwrite=True)
        check(status == "overwritten" and json.loads(sel_path(R).read_text())["result"]["selection"]["chosen"] == "C3",
              "--validate --overwrite before the test readout: the selection is replaced")
        R = clone(Apre)
        _, status, _ = val_ok(R, overwrite=True)
        check(status == "unchanged", "--validate --overwrite with the same result leaves the selection as it is")

        print("\nChecks that stop --validate (each must raise ReadoutError; copies of A without selection or cache):")

        def must_stop(title: str, tamper: Callable[[_Fake], None], contains: str) -> None:
            R = clone(Apre)
            sel_path(R).unlink()
            shutil.rmtree(R.world.cache)
            tamper(R)
            msg = val_fail(R, ReadoutError, contains)
            check(msg, f"{title}: {(msg or 'not detected').strip()[:100]}")

        def edit_json(rid: str, name: str, fn: Callable[[dict], None]) -> Callable[[_Fake], None]:
            def tamper(R: _Fake) -> None:
                p = R.world.root / "runs" / rid / name
                d = json.loads(p.read_text())
                fn(d)
                p.write_text(json.dumps(d))
            return tamper

        def offset_kept(rid: str, off: float) -> Callable[[_Fake], None]:
            def tamper(R: _Fake) -> None:  # summary.json and ema1_best.pt agree; the CPU readout does not
                p = R.world.root / "runs" / rid / "summary.json"
                d = json.loads(p.read_text())
                d["ema"]["best"]["ema1"]["auc"] += off
                p.write_text(json.dumps(d))
                ck = R.world.root / "runs" / rid / "checkpoints" / "ema1_best.pt"
                pl = torch.load(ck, weights_only=True)
                pl["val_auc"] = d["ema"]["best"]["ema1"]["auc"]
                torch.save(pl, ck)
            return tamper

        def flip_val_label(R: _Fake) -> None:
            p = R.world.root / "runs" / E_IDS[3] / "eval" / "val@ema1_best_scores.npz"
            z = dict(np.load(p))
            z["y"] = z["y"].copy()
            z["y"][5] = 1 - z["y"][5]
            np.savez_compressed(p, **z)

        def config_lr(R: _Fake) -> None:
            p = R.world.root / "runs" / T41[2] / "config.yaml"
            c = load_yaml(p)
            c["optim"]["lr"] = 4e-3
            p.write_text(yaml.safe_dump(c, sort_keys=False))

        def ckpt_epoch(R: _Fake) -> None:
            ck = R.world.root / "runs" / T34[0] / "checkpoints" / "ema1_best.pt"
            pl = torch.load(ck, weights_only=True)
            pl["epoch"] += 1
            torch.save(pl, ck)

        must_stop("summary.json's kept EMA-1 2e-5 from the CPU readout", offset_kept(T34[1], 2e-5), "more than 1e-05")
        R = clone(Apre)
        sel_path(R).unlink()
        offset_kept(T34[1], 0.9e-5)(R)
        x = val_ok(R)[0]["result"]["q018"][1]
        check(x["run_id"] == T34[1] and abs(x["cpu_minus_kept"] + 0.9e-5) < 1e-12,
              "0.9e-5 between summary.json and the CPU readout: within 1e-5, read")
        must_stop("a member's validation labels differ from the data's", flip_val_label, "labels")
        must_stop("a json's AUC differs from its score file's", edit_json(
            T41[0], "eval/val@ema1_best.json", lambda d: d.update(auc=d["auc"] + 1e-6)), "differs from its json")
        must_stop("a config.yaml that does not hash to its run id", config_lr, "config.yaml gives")
        must_stop("ema1_best.pt of another epoch than summary.json's", ckpt_epoch, "holds epoch")
        must_stop("E031 not reproducing its recorded val AUC (a wrong record put in)",
                  lambda R: R.world.known_val.update(E031=(0.5, 5.1e-7, "a wrong record")),
                  "does not reproduce the recorded")
        must_stop("an E028 seed's eight copies not reproducing E033's (a wrong record put in)",
                  lambda R: R.world.e033.update({4: 0.5}), "does not reproduce the recorded")
        must_stop("an E028 run not completed", edit_json(E_IDS[0], "status.json", lambda d: d.update(state="failed")),
                  "not completed")
        must_stop("E028's mean time not 5,421 s", edit_json(E_IDS[1], "summary.json",
                                                            lambda d: d.update(session_seconds=5440.0)), "registered")
        must_stop("c outside [1, 5] (one seed of 80,000 s)", edit_json(
            T34[0], "summary.json", lambda d: d.update(session_seconds=80000.0)), "outside [1, 5]")

        # ---------------------------------------------------- B: E041 leads, not by the margin; noisy copies; C4
        print("\n--- B: E041 leads by less than 0.0002 (V = E034); noisy copies (C4 the best)")
        B = fresh(_Spec(e041=(0.9021, 0.9023, 0.9022), copies="noisy"))
        doc, _, tr = val_ok(B)
        res = doc["result"]
        show(doc)
        v = res["variant"]
        check(v["case"] == "both" and not v["margin_holds"] and v["V"] == "E034" and res["members_T"] == T34,
              f"E041 leads by {v['lead']:+.6f}, less than 0.0002: V = E034")
        check(res["selection"]["best"] == "C4" and res["chosen"]["key"] == "C4",
              "noisy copies: C4 is B, and no cheaper candidate lies within 0.0002 or 2 SE of it: C4 chosen")
        yv = B.design.y[: B.spec.sizes["val"]]
        check(all(abs(res["candidates"][k]["auc"] - _mw_auc(yv, manual(B, doc, k, "val"))) < 1e-12 for k in
                  ("C3", "C4")), "C3 and C4 (each member's copies averaged first) equal independent recomputations")
        check(not tr, "--validate opened no file named *test*")
        msg, tr = test_fail(B, "C4", ReadoutError, "no such option yet")
        check(msg and not tr, "C4 on test without higgs.evaluate's eight-copy option: refused, no test file opened")
        _SYM8_AVAILABLE = lambda: True  # noqa: E731  (the future option, faked)
        try:
            msg, tr = test_fail(B, "C4", Waiting, "--symmetry-copies 8")
            check(msg and all(r in msg for r in T34 + E_IDS) and not tr,
                  "with the option: waits with its command for all eight members; no test file opened")
            _fake_test_eval(B, T34 + E_IDS, sym8=True)
            tdoc, tr = test_ok(B, "C4")
        finally:
            _SYM8_AVAILABLE = lambda: False  # noqa: E731  (the option absent again)
        yt = B.design.y[B.spec.sizes["val"]:]
        check(abs(tdoc["result"]["auc"] - _mw_auc(yt, manual(B, doc, "C4", "test"))) < 1e-12,
              "C4's test AUC from the eight-copy files equals an independent recomputation")
        check(tr == expected_reads(B, [(r, "sym8") for r in T34 + E_IDS] + [(r, "given") for r in E_IDS]),
              "--test opened exactly the eight members' eight-copy files, E028's five test@ema1_best files and the "
              "ledger")

        # ---------------------------------------------------- C: one variant qualifies
        print("\n--- C1: E041 fails rule 1 against E035; C2: E034 below its bar")
        doc = val_ok(fresh(_Spec(e041=(0.8969, 0.8970, 0.8968))))[0]
        show(doc)
        res = doc["result"]
        v41 = res["variants"]["E041"]
        check(not v41["rule1"] and v41["gain"] < 5e-4 and res["variant"]["case"] == "one"
              and res["variant"]["V"] == "E034", f"E041's gain {v41['gain']:+.6f} < 0.0005: only E034 qualifies")
        doc = val_ok(fresh(_Spec(e034=(0.8990, 0.8991, 0.8989))))[0]
        show(doc)
        v34 = doc["result"]["variants"]["E034"]
        check(v34["rule1"] and not v34["above_bar"] and doc["result"]["variant"]["V"] == "E041",
              f"E034's mean {v34['mean']:.6f} is not above its bar {v34['bar']:.6f} (rule 1 holds): V = E041")

        # ---------------------------------------------------- W: weak MLPs; C1, the cheapest, is the best
        print("\n--- W: weak MLPs (E028 about 0.665); T alone is the best")
        W = fresh(_Spec(e028=(0.664, 0.665, 0.666, 0.665, 0.664)))
        doc = val_ok(W)[0]
        show(doc)
        res = doc["result"]
        check(res["selection"]["best"] == "C1" and res["chosen"]["key"] == "C1",
              "B is C1, the cheapest: C1 chosen")
        _fake_test_eval(W, T41, sym8=False)
        tdoc, tr = test_ok(W, "C1")
        yt = W.design.y[W.spec.sizes["val"]:]
        check(abs(tdoc["result"]["auc"] - _mw_auc(yt, manual(W, doc, "C1", "test"))) < 1e-12
              and tr == expected_reads(W, [(r, "given") for r in T41 + E_IDS]),
              "C1 on test: its AUC; the files opened are its members', E028's five and the ledger")

        # ---------------------------------------------------- D: neither qualifies
        print("\n--- D1: neither qualifies, copies invariant (C2x8 ties C2); D3: noisy copies")
        D1 = fresh(_Spec(e034=(0.8990, 0.8991, 0.8989), e041=(0.8969, 0.8970, 0.8968)))
        doc = val_ok(D1)[0]
        show(doc)
        res = doc["result"]
        check(res["variant"]["V"] is None and set(res["candidates"]) == {"C2", "C2x8"} and not res["members_T"],
              "no T: the candidates are C2 and C2x8")
        check(res["candidates"]["C2x8"]["auc"] == res["candidates"]["C2"]["auc"] and res["chosen"]["key"] == "C2",
              "C2x8 ties C2 exactly: B and the chosen model are C2")
        tdoc, tr = test_ok(D1, "C2")
        yt = D1.design.y[D1.spec.sizes["val"]:]
        check(abs(tdoc["result"]["auc"] - _mw_auc(yt, manual(D1, doc, "C2", "test"))) < 1e-12
              and tr == expected_reads(D1, [(r, "given") for r in E_IDS]),
              "C2 on test needs no new evaluation: E028's five files and the ledger only")
        D3 = fresh(_Spec(e034=(0.8990, 0.8991, 0.8989), e041=(0.8969, 0.8970, 0.8968), copies="noisy"))
        doc = val_ok(D3)[0]
        show(doc)
        check(doc["result"]["chosen"]["key"] == "C2x8", "noisy copies: C2x8 chosen")
        msg, tr = test_fail(D3, "C2x8", ReadoutError, "no such option yet")
        check(msg and not tr, "C2x8 on test without the option: refused, no test file opened")

        # ---------------------------------------------------- D2: real networks through the real code path
        print("\n--- D2: E028 as real 5x512 BatchNorm networks (random weights); copies by E033's code on the CPU")
        D2 = fresh(_Spec(e034=(0.8990, 0.8991, 0.8989), e041=(0.8969, 0.8970, 0.8968), real_e028=True,
                         sizes={"train": 1000, "val": 3000, "test": 3000}))
        row_stops.clear()
        doc, _, tr = val_ok(D2)
        show(doc)
        res = doc["result"]
        rows = {x["key"]: x for x in res["selection"]["rows"]}
        check(res["selection"]["best"] == "C2x8" and res["chosen"]["key"] == "C2" and not rows["C2"]["within_0.0002"]
              and rows["C2"]["within_2_se"],
              f"C2 lies {rows['C2']['below_best']:.4f} below B (C2x8), more than 0.0002 but within 2 paired SE "
              f"({2 * rows['C2']['paired_se']:.4f}): C2 chosen")
        check(len(D2.calls) == 5 and not any(c in D2.registry for c in D2.calls) and not tr,
              "the five networks' copies computed by compute_copies (E033's load_network, group.apply, predict)")
        check(row_stops and max(x[1] for x in row_stops) == D2.world.val[1] and min(x[0] for x in row_stops) == 0,
              "the training rows (the group) and the validation rows read, nothing beyond")
        check(all(res["members"][r]["eight_copies"]["copy0_max_abs_diff"] == 0.0 for r in E_IDS),
              "copy 0 reproduces the stored validation scores exactly (same code, same threads)")
        Xf = np.load(D2.world.data / "X.npy")
        group = SymmetryGroup.from_data(Xf[slice(*D2.world.train)], 0, len(FEATURE_NAMES))
        check(_half_periods(group) == D2.world.half_periods == res["symmetry"]["half_periods"],
              "the group's half-periods are the designed ones (I002's, in float32), recorded in the selection")
        net, _, _ = e033.load_network(D2.world.root / "runs" / E_IDS[1])
        XV = torch.from_numpy(Xf[slice(*D2.world.val)].copy())
        yv2 = D2.design.y[: D2.spec.sizes["val"]]
        with torch.no_grad():
            ref = [predict(net, group.apply(XV, k), torch.from_numpy(yv2.astype(np.float32)), 65536)[1]
                   for k in range(N_ELEMENTS)]
        z = np.load(cache_paths(D2.world, E_IDS[1])[1])
        check(np.array_equal(z["copies"].astype(np.float64), np.stack(ref)) and not np.array_equal(ref[0], ref[1]),
              "the cached copies equal predict on group.apply(XV, k), k = 0..7 (and differ from one another)")
        mean8 = np.mean([np.load(cache_paths(D2.world, r)[1])["copies"].astype(np.float64).mean(axis=0)
                         for r in E_IDS], axis=0)
        check(abs(res["candidates"]["C2x8"]["auc"] - _mw_auc(yv2, mean8)) < 1e-12,
              "C2x8's AUC equals an independent recomputation from the cache")
        n_calls = len(D2.calls)
        val_ok(D2)
        check(len(D2.calls) == n_calls, "a second --validate reuses the cache (no network is run)")
        p = cache_paths(D2.world, E_IDS[0])[1]
        z = dict(np.load(p))
        z["copies"] = z["copies"].copy()
        z["copies"][3, 7] += 0.25
        np.savez_compressed(p, **z)
        msg, tr = test_fail(D2, res["chosen"]["key"], ReadoutError, "stale")
        check(msg and not tr, "--test with a changed cache file: refused (stale), no test file opened")
        _, status, _ = val_ok(D2)
        check(len(D2.calls) == n_calls + 1 and status == "unchanged",
              "--validate recomputes the changed cache entry, and the result is the same")

        print("\n--- OBJ: E034's and E041's networks (random weights) through compute_copies")
        w = _fake_world(tmp_root / "obj", {"train": 1000, "val": 512, "test": 8})
        _fake_data(w, _Design(512, 8))
        Xo = np.load(w.data / "X.npy")
        go = SymmetryGroup.from_data(Xo[slice(*w.train)], 0, len(FEATURE_NAMES))
        XVo, YVo = torch.from_numpy(Xo[slice(*w.val)].copy()), torch.zeros(512)
        from higgs.model import build_model
        for k, g in VARIANTS.items():
            cfg = load_config(ROOT / "configs" / g.config, [])
            torch.manual_seed(1)
            netv = build_model(len(FEATURE_NAMES), cfg["model"])
            d = _fake_run(w, g, 1, DONE, 0.5, 1, 100.0, model_state=netv.state_dict())
            got = compute_copies(d, go, XVo, YVo)
            with torch.no_grad():
                ref = np.stack([predict(netv, go.apply(XVo, e), YVo, 65536)[1] for e in range(N_ELEMENTS)])
                plain = predict(netv, XVo, YVo, 65536)[1]
            check(got.shape == (8, 512) and got.dtype == np.float32 and np.isfinite(got).all()
                  and np.array_equal(got.astype(np.float64), ref) and np.array_equal(got[0].astype(np.float64), plain),
                  f"{k}: an objformer checkpoint (config.yaml, ema1_best.pt) through compute_copies: predict on "
                  "group.apply(XV, k) for k = 0..7, copy 0 the rows as given")

        # ---------------------------------------------------- E: seeds that did not finish, waiting, a resume
        print("\n--- E: failed, interrupted and missing seeds; missing readouts; a resumed run")
        E1 = fresh(_Spec(states={("E041", 2): "failed"}))
        doc = val_ok(E1)[0]
        show(doc)
        res = doc["result"]
        T13 = [T41[0], T41[2]]
        check(res["variant"]["V"] == "E041" and res["members_T"] == T13 and res["variants"]["E041"]["finished"]
              == [1, 3] and res["variant"]["common_seeds"] == ["s1", "s3"],
              "E041's seed 2 failed: T is formed from seeds 1 and 3; the paired differences over the common seeds")
        ch = res["chosen"]
        check(res["candidates"]["C1"]["inference_macs"] == 2 * 1_680_000
              and abs(res["candidates"]["C1"]["training_e028_runs"] - 2 * res["variants"]["E041"]["c"]) < 1e-12
              and ch["jackknife"]["parts"]["T"]["n"] == 2,
              "two transformers: C1 costs 2 x 1.68M and 2c; the jackknife deletes one of two")
        msg, _ = test_fail(E1, ch["key"], Waiting, "--split test")
        check(ch["key"] in ("C1", "C3") and msg and T41[0] in msg and T41[2] in msg and T41[1] not in msg,
              f"chosen {ch['key']}: the test command names seeds 1 and 3, not the failed seed")
        E2 = fresh(_Spec(states={("E041", 1): "failed", ("E041", 3): "diverged"}))
        res = val_ok(E2)[0]["result"]
        check(not res["variants"]["E041"]["formed"] and res["variant"]["V"] == "E034",
              "two E041 seeds did not finish (failed, diverged): E041 is not formed, V = E034")
        E3 = fresh(_Spec(states={("E034", 3): "interrupted"}))
        msg = val_fail(E3, Waiting, "interrupted")
        check(msg and T34[2] in msg and "labmind queue run" in msg and not sel_path(E3).exists(),
              "an interrupted seed: the readout waits (q018's queue resumes it); no selection written")
        msg = val_fail(fresh(_Spec(states={("E041", 3): "missing"})), Waiting, "(missing)")
        check(msg and T41[2] in msg, "a seed not started: the readout waits")
        msg = val_fail(fresh(_Spec(no_val=(("E041", 2), ("E034", 1)))), Waiting,
                       "--split val --checkpoint ema1_best --device cpu")
        check(msg and T41[1] in msg and T34[0] in msg and T41[0] not in msg and E_IDS[0] not in msg,
              "missing CPU readouts: waits with the higgs.evaluate command for exactly those runs")
        res = val_ok(fresh(_Spec(resumed={("E034", 1): (1000.0, 6640.0)})))[0]["result"]
        x = res["q018"][0]
        check(x["seconds"] == 6640.0 and "active_seconds" in x["seconds_source"]
              and res["variants"]["E034"]["c"] == statistics.mean(SECONDS_FAKE["E034"]) / 5421.0
              and any("resumed" in n for n in res["notes"]),
              "a resumed run: its time is active_seconds (all sessions), and the output says so")

        print("\n--- CLI: main() on the fake worlds (real_world replaced): modes and exit codes")
        fakes = {os.path.realpath(f.world.root): f for f in (W, E3)}
        globals()["real_world"] = lambda root, cache=None: fakes[os.path.realpath(root)].world

        def cli(fake: _Fake, argv: list[str]) -> tuple[int, str]:
            global _COPIES_FN
            out = io.StringIO()
            _COPIES_FN = fake.mock
            try:
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                    code = main(argv + ["--root", str(fake.world.root)])
            finally:
                _COPIES_FN = original[0]
            return code, out.getvalue()

        code, text = cli(W, ["--validate"])
        check(code == 0 and "Selection unchanged" in text and "--test --model C1" in text,
              "--validate: exit 0, the selection printed (unchanged here) with the next command")
        code, text = cli(W, ["--test", "--model", "C1"])
        check(code == 2 and "read once" in text, "--test once more: exit 2, refused")
        code, text = cli(E3, ["--validate"])
        check(code == 3 and "waiting:" in text and "labmind queue run" in text,
              "--validate before q018 has finished: exit 3, with the command that finishes it")
        check(not validate_test_reads, "no --validate call of the self-test opened a file named *test*")
    finally:
        _COPIES_FN, _SYM8_AVAILABLE, _GIT_PROBLEMS = original[0], original[1], original[2]
        globals()["_rows"], globals()["real_world"] = original[3], original[4]
        shutil.rmtree(tmp_root, ignore_errors=True)
    total = n_ok + n_fail
    tail = "" if not n_fail else f", {n_fail} failed"
    print(f"\nselftest {'PASS' if not n_fail else 'FAILED'} ({total} checks{tail})")
    return 0 if not n_fail else 1


# ---------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--selftest", action="store_true", help="fake runs and data in a temporary folder")
    mode.add_argument("--validate", action="store_true", help="the selection on the validation rows")
    mode.add_argument("--test", action="store_true", help="the chosen model on test, once (needs --model)")
    ap.add_argument("--model", help="--test: the chosen candidate's key, as the selection names it")
    ap.add_argument("--selection", type=Path, help=f"default {REPORT_DATA}/e045_selection.json")
    ap.add_argument("--out", type=Path, help=f"--test: default {REPORT_DATA}/e045_test_readout.json")
    ap.add_argument("--cache-dir", type=Path, help="the eight-copy cache (default runs/_e045_sym8)")
    ap.add_argument("--overwrite", action="store_true", help="--validate: replace a selection with another result "
                                                             "(refused once the test readout exists)")
    ap.add_argument("--threads", type=int, default=3, help="torch CPU threads")
    ap.add_argument("--root", default=str(ROOT), help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.selftest:
        return selftest()
    torch.set_num_threads(args.threads)
    root = Path(args.root).resolve()
    world = real_world(root, args.cache_dir)
    sel = args.selection or default_selection(root)
    out = args.out or default_test_out(root)
    try:
        if args.validate:
            doc, status = validate(world, sel, args.overwrite, out)
            print(render_selection(doc))
            print(f"\nSelection {status}: {_rel(world, sel)} (sha256 {sha256_file(sel)[:12]}). Next: commit the "
                  f"selection with this script (the user's approval), then:\n  {PREFIX} {SCRIPT_REL} --test --model "
                  f"{doc['result']['chosen']['key']}")
        else:
            if not args.model:
                ap.error("--test needs --model <key>")
            doc = test_readout(world, sel, args.model, out)
            print(render_test(doc))
            print(f"\nWritten: {_rel(world, out)}")
    except Waiting as w:
        print(f"waiting: {w}")
        for c in w.commands:
            print(f"  {c}")
        return 3
    except ReadoutError as e:
        print(f"readout stopped: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

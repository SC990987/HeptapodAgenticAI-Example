"""E028, the final model of I003 (queue q013), and E029, BatchNorm at weight decay 4e-2 (the same queue): the
registered validation readout (E028's rules 1-3 and I003's status; E029's rules 1-2) and E028's test readout. Written
with the registrations on 2026-12-16, before any run of either configuration existed, and checked on fake run
directories (--selftest; tests/test_i003_final_readout.py).

    python analysis/i003_final_readout.py --validation [--threads 3] [--json OUT]  # the rules, before any test look
    python analysis/i003_final_readout.py [--json OUT]    # E028's test readout: only after the registered evaluation
    python analysis/i003_final_readout.py --selftest      # fake runs in a temporary directory; reads no run

It computes what the records register (memory/experiments/E028-final-model-of-i003-i002-s-final-configu.md, "Decision
rules" and "Test part"; memory/experiments/E029-batchnorm-at-weight-decay-4e-2-instead-o.md, "Decision rules");
--selftest checks that the records still word the rules as REGISTERED_PHRASES and REGISTERED_PHRASES_E029 quote them,
that E028's two test reasons and seven disclosures below are the record's, verbatim, that the two configs hash to the
run ids below, and that queue/q013-i003-final.yaml queues those run ids.

  --validation: per seed of E028 (runs/i003-final/1732524321-s4..s8), the final weights (eval/val.json, epoch 120) and
     the 1-epoch EMA kept at its best val AUC with its BatchNorm statistics re-estimated (eval/val@ema1_best.json,
     written after the queue by `python -m higgs.evaluate <the five runs> --split val --checkpoint ema1_best`). Rule 1,
     I003's issue metric per seed from the 120 per-epoch val evaluations and the running training BCE records of
     metrics.jsonl; rule 3, the checkpoint kept, with the optimism of the kept EMA's val AUC; rule 2, the five-seed mean
     val AUC of that checkpoint against E022's mean minus one seed SD, the paired difference by seed beside it; I003's
     status. Reported beside them: per seed the live weights' peak, final value and decline, the EMAs at epoch 120 and
     at their best; for checkpoints/last.pt and ema1_best.pt on the CPU, the fixed-weight training BCE and its gap,
     the isotonic-recalibrated val BCE, and per hidden layer the dead units and the units switched off by their
     BatchNorm gain, with E022's (and E029's) units; seed
     7's step-level record over steps 388,836-392,600 against E022's seed 7 (its replay with diagnostics, E023); the
     five-seed means against E025's bed D. Then E029 (runs/i003-final-wd4e-2/ece0601371-s4..s8) once its five runs have
     completed: its rule 1, E028's rule 3 on its own runs, its rule 2 (paired against E028) and its verdict; if E028
     has no verdict, a descriptive reading against E022. It reads no test file.
  default (test): E028's rule 3 recomputed from the same validation files; the chosen checkpoint's five test files
     (eval/test.json at epoch 120, or eval/test@ema1_best.json at the kept epoch); per seed the test AUC with its
     DeLong 95% CI (labmind.stats.auc_ci, recomputed from the stored scores), the val AUC of the same checkpoint, test
     - val, and DeLong's paired test against E022's test AUC on the same rows (labmind.stats.delong_test); the paired
     t-test by seed against E022's five test AUCs (the test rule); Table 1 as descriptive; the one-sample t against
     0.893 with the binding wording; objective 2; the hygiene flags; the disclosures, the test history as the ledger
     records it, and the active hours per seed. It imports neither torch nor higgs.evaluate.

Exit codes: 0 readout printed; 2 inputs missing or inconsistent, nothing computed (ReadoutError); 3 no verdict (a
failed or diverged run of E028): E028 has no verdict and no test evaluation (E028, "No verdict"), and --validation
reads E029 against E022, descriptively.

Where the words leave room, they are read as follows (decided with this script, before any run of either config):
  - "At least", "within", "at or above" and "or more" include their bound; "below", "exceeds", "more than", "higher"
    and "lower" exclude it. The rules use unrounded values; the numbers in parentheses in the records are those values
    rounded. The comparators are read from their runs, E022 (runs/i002-final/e436bf34ef-s4..s8: eval/val.json,
    eval/val@ema1_best.json, metrics.jsonl; in the test mode also eval/test@ema1_best.json and its scores) and E025's
    bed D (runs/i003-wd2e-2-bn/92e932d6a4-s1..s3: eval/val.json, metrics.jsonl), and the readout stops with an error
    unless they round to the values the E028 record states (STATED).
  - No verdict: a failed or diverged run of E028 (status.json) gives no verdict whatever the other runs; a run not
    completed (running, interrupted, or no run directory) stops the readout with an error. A collapsed run is one of
    rule 1's failures, not a no-verdict case: E028 registers none for it (unlike E022).
  - Rule 1 per seed, as analysis/i003_evidence.py's collapse() and the screen's rule 1 read it: the val evaluations of
    epochs 2-120 (1-based) below 0.6; the 'train' records of 0-based epoch 1 or later (the running training BCE after
    the first epoch) at or above 0.68; auc_fall_max the largest previous-minus-current val AUC over the 119 consecutive
    pairs of epochs 1-120, its epoch the later one of the first such pair. metrics.jsonl is read with labmind's resume
    rewinds. The logged auc_fall, auc_fall_max and auc_fall_max_epoch of every val record and summary.json's
    auc_fall_max and its epoch must equal the recomputation exactly, or the readout stops with an error.
  - Rule 2 reads "the checkpoint rule 3 keeps", so rule 3 is computed first: its five val AUCs (eval/val@ema1_best.json
    or eval/val.json) against E022's five eval/val@ema1_best.json. Beside it, "the interval lies above 0" means a lower
    bound above 0, "below" an upper bound below 0.
  - Rule 3 compares the AUC of eval/val@ema1_best.json with that of eval/val.json. Peaks are the first epoch with the
    highest val AUC. Optimism: numpy.polynomial.Polynomial.fit (least squares, degree 4) on auc_ema1 of epochs 61-120,
    its maximum on the grid 61.00, 61.01, ..., 120.00; the raw maximum is the highest auc_ema1 over epochs 1-120.
  - The BatchNorm statistics of the averaged weights (Readouts; Setup): summary.json's ema.bn_reestimate and
    eval/val@ema1_best.json's bn_reestimate must be BN_REESTIMATE and config.yaml's runtime.ema_bn_reestimate_rows
    262144, or the readout stops with an error; the dict missing from eval/val@ema1.json, eval/val@ema5.json or
    checkpoints/ema1_best.pt is flagged, and so is a val AUC recomputed on the CPU from ema1_best.pt (or last.pt) that
    differs from eval/val@ema1_best.json (or eval/val.json) by more than 1e-4.
  - "The kept checkpoint" of "Reported beside" is ema1_best whatever rule 3 chooses, for E028, E029 and E022 alike.
    Dead units: the network in eval mode, BatchNorm applied with its stored statistics, on validation rows
    [10,000,000, 10,020,000). Units switched off by their BatchNorm gain: |blocks.<i>.norm.weight| below 1e-3 in the
    checkpoint (E025's measure, analysis/i003_screen_diagnosis.py section 7); E022 has no BatchNorm, so only its dead
    shares. A missing checkpoint is flagged and its units are not available.
  - Step-level diagnostics are E028 seed 7's only (runtime.diagnostics true, windows of 25 steps, probes every 250):
    their absence there, or their presence in another run, is flagged. The record over steps 388,836-392,600 reads the
    per-step values of diagnostics.jsonl's windows inside that range (3,765 steps when complete), with the file's
    resume rewinds; E022's side is E023's replay of E022's seed 7 (runs/i003-replay-final/e436bf34ef-s7); an
    update-RMS spike is a weight matrix's update RMS of 2.3 or more at one step (E023's threshold). A missing file is
    reported as not available and flagged.
  - "The five-seed means against E025's bed D": the final val AUC and BCE, the live peak val AUC and its epoch, peak -
    final, and auc_fall_max, E028's five seeds (120 epochs) against bed D's three (40 epochs), descriptive.
  - E029 is read once its five runs have completed ("pending" otherwise, "absent" without any run directory); a failed
    or diverged run leaves it without a verdict. Its checks are E028's, with weight decay 4e-2 and no step-level
    diagnostics; inconsistent E029 files are reported and do not stop E028's readout. Its rule 2 and the paired tests
    beside it are E029 minus E028 by seed. If E028 has no verdict, E029's rule-3 checkpoint is compared, paired and
    descriptively, with the checkpoint E028's rule 3 picks among E022's runs.
  - Test mode: a test file of the checkpoint rule 3 did not choose stops the readout with an error; any other test file
    in the five runs, in another run of runs/i003-final/ or in any run of runs/i003-final-wd4e-2/ is flagged. The
    per-seed DeLong test against E022 needs both runs' stored test scores with identical labels; otherwise it is
    flagged and not computed. The ledger is expected to hold 19 test accesses, or 24 when E004's registered evaluation
    (one access per E004 run, checkpoint final, E004's reason) is in it; the test history names the accesses before
    E028's first one, in the ledger's order, and says so if E004's evaluation came after. Objective 2 compares with
    E004 only when E004's five eval/test.json and their five registered ledger entries exist.
  - Table 1: Welch's t from the published mean and SD, 0.885 +- 0.002 with n = 5, as analysis/e003_test_readout.py.

CPU only, with the thread count limited (--threads). Checkpoints are only read; it writes nothing into run directories.
--validation never reads a test file (it lists their names to flag them); the test mode reads only the five
registered test files and their scores, E022's eval/test@ema1_best.json and scores, E004's eval/test.json, and the
test ledger.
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
RECORD_ID = "E028-final-model-of-i003-i002-s-final-configu"
RECORD = f"memory/experiments/{RECORD_ID}.md"
RECORD_ID_E029 = "E029-batchnorm-at-weight-decay-4e-2-instead-o"
RECORD_E029 = f"memory/experiments/{RECORD_ID_E029}.md"
CONFIG = "configs/modern/i003_final.yaml"
CONFIG_E029 = "configs/modern/i003_final_wd4e-2.yaml"
QUEUE = "queue/q013-i003-final.yaml"
EXPERIMENT, HASH = "i003-final", "1732524321"  # labmind.config.config_hash of CONFIG (--selftest recomputes it)
EXPERIMENT_E029, HASH_E029 = "i003-final-wd4e-2", "ece0601371"  # of CONFIG_E029
SEEDS = (4, 5, 6, 7, 8)
RUNS = {s: f"{EXPERIMENT}/{HASH}-s{s}" for s in SEEDS}
RUNS_E029 = {s: f"{EXPERIMENT_E029}/{HASH_E029}-s{s}" for s in SEEDS}
EXPERIMENTS = {"E028": EXPERIMENT, "E029": EXPERIMENT_E029}
HASHES = {"E028": HASH, "E029": HASH_E029}
RUN_IDS = {"E028": RUNS, "E029": RUNS_E029}
CONFIGS = {"E028": CONFIG, "E029": CONFIG_E029}
RECORD_IDS = {"E028": RECORD_ID, "E029": RECORD_ID_E029}
WEIGHT_DECAY = {"E028": 2.0e-2, "E029": 4.0e-2}
DIAG_SEED = 7  # E028's seed 7 runs with E023's step-level diagnostics (runtime keys: not in the run id)
DIAG = {"runtime.diagnostics": True, "runtime.diag_window_steps": 25, "runtime.diag_probe_every_steps": 250}
DIAG_OVERRIDES = ["+runtime.diagnostics=true", "+runtime.diag_window_steps=25", "+runtime.diag_probe_every_steps=250"]
# The EMAs' BatchNorm statistics: re-estimated on 262,144 training rows (numpy default_rng(20261216)), 256 batches of
# 1,024; the training code writes this dict into summary.json (ema.bn_reestimate), the EMA checkpoints and EMA eval files
BN_REESTIMATE = {"rows": 262_144, "batch_size": 1024, "batches": 256, "seed": 20261216}
EPOCHS = 120
N_VAL = 500_000
FINAL, KEPT = "final", "ema1_best"
STOP_STATES = ("failed", "diverged")
KEPT_TOL = 1e-5  # eval/val@ema1_best.json against summary.json and that epoch's auc_ema1, loss_ema1 (Readouts)
EMA_FINAL_TOL = 1e-6  # eval/val@ema1.json against the epoch-120 readout
LOG_TOL = 1e-9  # eval/val.json against the epoch-120 'eval' record
SAME_TOL = 1e-12  # summary.json's ema.best.ema1 against metrics.jsonl: the same floats
CPU_AUC_TOL = 1e-4  # a checkpoint's val AUC recomputed on the CPU against its validation file (flag)
ALPHA = 0.05
LOW_AUC, HIGH_BCE, FAIL_FALL = 0.6, 0.68, 0.05  # rule 1: I003's issue metric (E024, Definitions; E028, Rule 1)
SEED_GAIN, MEAN_GAIN = 0.001, 0.002  # rule 3: kept EMA - final val AUC, at least in every seed, more than on the mean
FIT_EPOCHS, FIT_DEGREE = (61, 120), 4  # rule 3's optimism: quartic least squares on epochs 61-120, 0.01-epoch grid
TABLE1 = (0.885, 0.002, 5)  # Table 1 DN/complete: mean, SD over five initializations (card arxiv:1402.4735)
SUPPL3 = 0.893  # Suppl. Table 3, "DN 6 layers", complete: one value, no stated spread or run count
DEAD, PROBE_ROWS = -10.0, 20_000  # a dead unit: largest input to the SiLU below -10 on the first 20,000 val rows
GAIN_OFF = 1e-3  # a unit switched off by its BatchNorm gain: |gain| below 1e-3 (E025, Results)
STEP_RANGE = (388_836, 392_600)  # seed 7's step-level record (E028, Reported beside)
SPIKE_RMS = 2.3  # an update-RMS spike (E023, from arxiv:2304.13013)
Z975 = float(stats.norm.ppf(0.975))

E001_RUNS = {s: f"baldi2014-dn-all-200/e5ba492053-s{s}" for s in (1, 2)}
E003_RUNS = {s: f"baldi2014-dn-all-published/21642f2c1e-s{s}" for s in (1, 2, 3, 4, 5)}
E004_RUNS = {s: f"baldi2014-dn6-all-published/0e71ceec0f-s{s}" for s in (1, 2, 3, 4, 5)}
E022_RUNS = {s: f"i002-final/e436bf34ef-s{s}" for s in SEEDS}
E022_REPLAY_S7 = "i003-replay-final/e436bf34ef-s7"  # E023's replay of E022's seed 7 with step-level diagnostics
BED_D_RUNS = {s: f"i003-wd2e-2-bn/92e932d6a4-s{s}" for s in (1, 2, 3)}  # E025, bed D: BatchNorm at weight decay 2e-2
BED_D_EPOCHS = 40
# The registered reasons of the earlier test accesses (as analysis/e004_test_readout.py and
# analysis/i002_final_readout.py have them; --selftest compares)
E001_REASON = "E001: reproduction of Table 1 DN/complete"
E003_REASON = ("E003 (I001 final model): pre-registered 5-seed test evaluation of the paper-protocol DN trained to the "
               "published length against Table 1 DN/complete (0.885 +- 0.002)")
E004_REASON = ("E004: pre-registered 5-seed test evaluation of the 6-layer DN under the authors' 2014 stopping rule "
               "against Suppl. Table 3 DN 6 layers/complete (0.893)")
E022_REASON = ("E022 (I002 final model): pre-registered 5-seed test evaluation of the 1-epoch weight EMA at its best "
               "validation AUC (checkpoint ema1_best), weight decay 2e-2 at 120 epochs, against E003's DN")
EXPECTED_ACCESSES = {False: 19, True: 24}  # E001 4, E003 5, E022 5, these 5; and E004's 5 once in the ledger

# E028, Test part: the reason of each branch of rule 3, verbatim (--selftest compares them with the record)
REASONS = {
    KEPT: ("E028 (I003 final model): pre-registered 5-seed test evaluation of the 1-epoch weight EMA at its best "
           "validation AUC with BatchNorm statistics re-estimated (checkpoint ema1_best), I002's final configuration "
           "with BatchNorm, against E022"),
    FINAL: ("E028 (I003 final model): pre-registered 5-seed test evaluation of the final weights (epoch 120), I002's "
            "final configuration with BatchNorm, against E022"),
}
# E028, Test part, "Disclosed with the result, printed by the readout verbatim beside the measured values:", verbatim
# and in the record's order (--selftest compares them)
DISCLOSE_HEADER = "- Disclosed with the result, printed by the readout verbatim beside the measured values:\n"
DISCLOSE_CHECKPOINT = {
    KEPT: ("Checkpoint, if rule 3 keeps the EMA: the final model is the 1-epoch weight EMA kept at its best validation "
           "AUC, with BatchNorm statistics re-estimated on 262,144 training rows (checkpoint ema1_best), a weight "
           "average within one run selected on validation, not an ensemble; E003's DN and the paper's networks are "
           "evaluated at their final weights."),
    FINAL: ("Checkpoint, if rule 3 keeps the final weights: the final model is the final weights at epoch 120 "
            "(checkpoint final), as for E003's DN and the paper's networks."),
}
DISCLOSE_OTHER = [
    ("Compute: 1,071,105 parameters against 1,065,985 for E022, 279,901 for E003's DN and 370,201 for the \"DN 6 "
     "layers\" of Suppl. Table 3; 120 epochs at batch 1024; the active hours per seed as measured."),
    ("Selection: BatchNorm was chosen on seeds 1-3 at 40 epochs by the screen's rule, fixed before its runs, among three "
     "fixes (E024-E026); seeds 4-8 chose nothing but the checkpoint, by rule 3 on validation, before the test look."),
    ("Test history: E022's configuration, this experiment's baseline, was evaluated on test on 2026-12-15 (five ledger "
     "entries) before I003's screen was designed, so its test AUCs were known when the screen's rules were written; "
     "BatchNorm was chosen by a rule on validation fixed before the screen's runs."),
    ("Weight decay 2e-2 was tuned without normalization (I002) and kept to isolate BatchNorm; with BatchNorm at 40 "
     "epochs, 4e-2 gave a higher val AUC than 2e-2 on seeds 1-3 (+0.0050, paired p = 0.0009), an observation the "
     "screen did not register (E029)."),
    "Suppl. Table 3 gives no spread or run count for 0.893; it is treated as exact.",
]
DISCLOSE = [DISCLOSE_CHECKPOINT[KEPT], DISCLOSE_CHECKPOINT[FINAL], *DISCLOSE_OTHER]
# The E028 record's wording of what this code implements (Decision rules and Test part, fixed before any run; the
# Setup, which may still gain facts, is not quoted); --selftest checks that the record still says it
REGISTERED_PHRASES = [
    "The final weights are `eval/val.json` (epoch 120, `train.select: final`); never `labmind compare`'s best column "
    "or `summary.best` (I004).",
    "must match `summary.json` and that epoch's `auc_ema1` and `loss_ema1` to 1e-5; the readout stops with an error "
    "otherwise. The issue metric is read from the 120 live per-epoch validation evaluations and the 2,000-step running "
    "training BCE records of `metrics.jsonl`.",
    "No verdict: a run that fails or diverges (exit code 1 or 2) leaves the experiment without a verdict and without a "
    "test evaluation, and the next step is decided anew. A run interrupted and resumed from its checkpoint counts",
    "A seed fails if, after epoch 1, a validation evaluation gives val AUC below 0.6 or a running training BCE record "
    "is at or above 0.68, or if its auc_fall_max over the 120 epochs is 0.05 or more. Supported if none of the 5 seeds "
    "fails, refuted if 2 or more fail, inconclusive if 1 fails.",
    "E022's seeds 4-8 failed in 2 (seed 7 collapsed, auc_fall_max 0.2710; seed 8, 0.0760 at epoch 33)",
    "Passes if the five-seed mean val AUC of the checkpoint rule 3 keeps is at least E022's five-seed mean at its "
    "registered checkpoint (`ema1_best`: 0.89150, 0.89251, 0.89302, 0.88839, 0.89153; mean 0.89139, SD 0.00180) minus "
    "one E022 seed SD, 0.88959; fails otherwise. Beside it, not decisive: the paired difference by seed (this "
    "experiment minus E022, seeds 4-8) with its 95% t interval (df 4): \"higher than E022 on validation\" if the "
    "interval lies above 0, \"lower\" if below, \"no difference detectable with five seeds\" otherwise.",
    "The kept EMA (`ema1_best`) is the final model if its val AUC exceeds the final weights' by at least 0.001 in every "
    "seed and by more than 0.002 on the five-seed mean; otherwise the final weights are. Only `ema1_best` and `final` "
    "are candidates",
    "its optimism is reported per seed as in E022 (the raw maximum minus the maximum, on a 0.01-epoch grid over [61, "
    "120], of a least-squares quartic fit to the EMA-1 val AUC of epochs 61-120).",
    "I003 follows from the rules: resolved for its final configuration if rules 1 and 2 pass; mitigated if rule 1 is "
    "inconclusive and rule 2 passes; otherwise back to step 4 of the fix study, with LayerNorm (E024), which passed the "
    "same screen, as the next candidate.",
    "Reported beside the rules, not decisive: per seed, the live weights' peak val AUC and its epoch, the final val AUC "
    "and the decline between them; the EMA-1 and EMA-5 at epoch 120 and each EMA's best reading and epoch; the "
    "fixed-weight training BCE on 500,000 training rows drawn with numpy's default_rng(20261213), network in eval mode, "
    "and its gap to the val BCE, for the final weights and the kept checkpoint (as in E022); the share of dead units "
    "per hidden layer (largest input to the SiLU below −10 on the first 20,000 validation rows) and of units "
    "switched off by their BatchNorm gain (absolute value below 1e-3; E025, Results) at the final weights and the kept "
    "checkpoint, against E022's dead shares; for seed 7, the step-level record (Setup) over steps 388,836-392,600, "
    "where E022's seed 7 collapsed on the same batches; the five-seed means against E025's bed D at 40 epochs.",
    "(2) one evaluation of the five runs at the checkpoint rule 3 chose, whatever the validation outcome (except the "
    "no-verdict case), with explicit run ids, by the project's evaluation command; (3) the test readout "
    "(`analysis/i003_final_readout.py`, default mode), which recomputes rule 3 from the same validation files.",
    "Test rule, against E022 (the same seeds 4-8; test AUCs 0.89169, 0.89269, 0.89337, 0.88865, 0.89214, read from "
    "their `eval/test@ema1_best.json`): the paired t-test by seed, two-sided. \"Above E022 on test\" if the mean paired "
    "difference is positive with p < 0.05, \"below E022\" if negative with p < 0.05, \"no difference detectable with "
    "five seeds\" otherwise; the difference with its 95% CI either way. Per seed, descriptive: DeLong's test of the two "
    "models' AUCs on the same test rows.",
    "Table 1 DN/complete, 0.885 ± 0.002 over five initializations: Welch's t, descriptive.",
    "the one-sample t of the five test AUCs against 0.893 (df 4), its two-sided p and the 95% CI of the difference. "
    "Binding wording: \"above 0.893\" only if the five-seed mean exceeds 0.893 with p < 0.05; \"below 0.893\" if it "
    "is below with p < 0.05; otherwise \"not distinguishable from 0.893\".",
    "TASK.md objective 2 is claimed only if the five-seed mean is above 0.893 with p < 0.05, it is above our own "
    "five-seed measurement of that network (E004's test AUCs, Welch's t two-sided p < 0.05) once E004's registered "
    "evaluation exists (until then the claim waits), and the rigor review accepts it.",
    "Per seed, descriptive: the test AUC with its DeLong 95% CI, the val AUC of the same checkpoint, and test minus "
    "val.",
    "each run has exactly one test access in the ledger, with the checkpoint rule 3 chose and that branch's reason, "
    "whose AUC equals the test file (`eval/test.json` for `final`, `eval/test@ema1_best.json` for `ema1_best`); the "
    "readout stops with an error on a test file of the other checkpoint; no run holds any other test file; the five "
    "test files report the same rows; the ledger holds 19 test accesses (E001 4, E003 5, E022 5, these 5), or 24 once "
    "E004's registered evaluation is in it too, before or after this one, and none outside these; no other run in the "
    "experiment's folder, and none of E029's runs, holds a test file. The readout's test-history disclosure names the "
    "accesses before this one as it finds them in the ledger.",
]
# The E029 record's wording of what this code implements (Decision rules)
REGISTERED_PHRASES_E029 = [
    "Each experiment's checkpoint is chosen by E028's rule 3 applied to its own five runs.",
    "No verdict: a run that fails or diverges (exit code 1 or 2) leaves the experiment without a verdict.",
    "Rule 1, the issue metric: E028's rule 1 on these five runs (supported if none fails, refuted if 2 or more fail, "
    "inconclusive if 1 fails).",
    "Rule 2, against E028: the paired t-test by seed (this experiment minus E028, seeds 4-8) of the val AUC of each "
    "experiment's kept checkpoint, two-sided. \"4e-2 higher on validation\" if the mean difference is positive with "
    "p < 0.05, \"lower\" if negative with p < 0.05, \"no difference detectable with five seeds\" otherwise; the "
    "difference with its 95% CI either way. Beside it, not decisive: the same test on the final weights and on the "
    "kept EMAs whatever rule 3 chooses.",
    "Supported if rule 1 is supported and rule 2 finds 4e-2 higher; refuted if rule 1 is refuted or rule 2 finds it "
    "lower; inconclusive otherwise. If E028 has no verdict, this experiment is read against E022's five runs instead, "
    "descriptively.",
    "Test evaluation: none registered.",
    "none of its runs may hold a test file before that.",
    "Reported beside the rules, not decisive: per seed, the live weights' peak val AUC and epoch, the final val AUC and "
    "the decline between them; each EMA's best reading and epoch; the share of dead units per hidden layer at the final "
    "weights and the kept checkpoint.",
]
# The E028 record's numbers for the comparators, at the record's precision; the readout recomputes them from the runs
STATED: dict[str, Any] = {
    "E022 kept val AUC": ("0.89150", "0.89251", "0.89302", "0.88839", "0.89153"),  # Rule 2
    "E022 kept val AUC mean": "0.89139", "E022 kept val AUC SD": "0.00180", "E022 kept val AUC mean - SD": "0.88959",
    "E022 final val AUC mean": "0.88775", "E022 final val AUC SD": "0.00059",  # Hypothesis
    "E022 failing seeds": (7, 8), "E022 collapsed seeds": (7,),  # Rule 1
    "E022 s7 auc_fall_max": "0.2710", "E022 s8 auc_fall_max": "0.0760", "E022 s8 auc_fall_max epoch": (33,),
    "bed D peak epoch": (30, 30, 30), "bed D peak val AUC mean": "0.89128",  # Hypothesis
    "bed D decline range": ("0.0042", "0.0048"), "bed D final val AUC mean": "0.88671",
    "E022 test AUC": ("0.89169", "0.89269", "0.89337", "0.88865", "0.89214"),  # Test rule (test mode only)
}


class ReadoutError(RuntimeError):
    """Inputs missing or inconsistent: nothing is computed (exit code 2)."""


class NoVerdict(RuntimeError):
    """E028's no-verdict case (exit code 3): no verdict and no test evaluation."""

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


def paired(a, b) -> dict[str, Any]:
    """The paired t-test by seed of a - b (values ordered by seed): the one-sample t of the differences against 0
    (df n - 1), two-sided p, 95% t interval; 'diffs' are the per-seed differences."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape or len(a) < 2:
        raise ValueError("the paired test needs two equally long series of at least two values")
    d = a - b
    out = one_sample(d, 0.0)
    out["diffs"] = d.tolist()
    return out


def direction(test: dict) -> int:
    """+1 if the difference is positive with two-sided p < 0.05, -1 if negative with p < 0.05, else 0."""
    if test["p"] < ALPHA and test["diff"] != 0:
        return 1 if test["diff"] > 0 else -1
    return 0


# ---------------------------------------------------------------- the issue metric (pure functions)
FALL_KEYS = ("auc_fall", "auc_fall_max", "auc_fall_max_epoch")


def auc_fall_new() -> dict[str, Any]:
    return {"prev": None, "prev_epoch": None, "max": None, "max_epoch": None}


def auc_fall_update(st: dict[str, Any], epoch: int, auc: float) -> dict[str, Any]:
    """higgs.diagnostics.auc_fall_update without torch (tests/test_i003_final_readout.py compares the two): the fields
    of a val record, nothing at the first evaluation; ties keep the earlier epoch."""
    out: dict[str, Any] = {}
    auc = float(auc)
    if st["prev"] is not None:
        fall = float(st["prev"]) - auc
        if st["max"] is None or fall > st["max"]:
            st["max"], st["max_epoch"] = fall, int(epoch)
        out = {"auc_fall": fall, "auc_fall_max": st["max"], "auc_fall_max_epoch": st["max_epoch"]}
    st["prev"], st["prev_epoch"] = auc, int(epoch)
    return out


def issue_metric(val_epochs, val_auc, train_epochs, train_steps, train_loss) -> dict[str, Any]:
    """Rule 1 for one seed, I003's issue metric as analysis/i003_evidence.py's collapse() and the screen's rule 1 read
    it. val_epochs are the 1-based epochs of the 'eval' records, train_epochs the 0-based epochs of the 'train'
    records. Fails if a val AUC after epoch 1 is below 0.6, a training BCE record after epoch 1 is at or above 0.68, or
    auc_fall_max is 0.05 or more."""
    ep = np.asarray(val_epochs, dtype=np.int64)
    auc = np.asarray(val_auc, dtype=np.float64)
    if len(ep) < 2 or len(auc) != len(ep):
        raise ValueError("the issue metric needs one val AUC per evaluation, at least two")
    te = np.asarray(train_epochs, dtype=np.int64)
    ts = np.asarray(train_steps, dtype=np.int64)
    tl = np.asarray(train_loss, dtype=np.float64)
    low = [[int(e), float(a)] for e, a in zip(ep, auc) if e >= 2 and a < LOW_AUC]
    hi = (te >= 1) & (tl >= HIGH_BCE)
    high = [[int(e) + 1, int(s), float(x)] for e, s, x in zip(te[hi], ts[hi], tl[hi])]  # 1-based epoch, step, BCE
    falls = auc[:-1] - auc[1:]
    i = int(np.argmax(falls))  # the first pair with the largest fall
    fall, fall_epoch = float(falls[i]), int(ep[i + 1])
    after = ep >= 2
    j = int(np.argmin(np.where(after, auc, np.inf)))
    collapsed = bool(low) or bool(high)
    reasons = []
    if low:
        reasons.append("val AUC below 0.6 at epochs " + ", ".join(str(e) for e, _ in low[:8])
                       + (" ..." if len(low) > 8 else ""))
    if high:
        reasons.append(f"{len(high)} running training BCE record(s) at or above 0.68 after epoch 1 (first: epoch "
                       f"{high[0][0]}, step {high[0][1]:,}, {high[0][2]:.4f})")
    if fall >= FAIL_FALL:
        reasons.append(f"auc_fall_max {fall:.4f} at epoch {fall_epoch} (0.05 or more)")
    return {"fails": bool(collapsed or fall >= FAIL_FALL), "collapsed": collapsed, "auc_fall_max": fall,
            "auc_fall_max_epoch": fall_epoch, "low_auc_epochs": low, "train_records_ge_068": high,
            "auc_min_after_epoch_1": float(auc[j]), "auc_min_epoch": int(ep[j]), "reasons": reasons}


# ---------------------------------------------------------------- the rules (pure functions, values ordered by seed)
def _five(*arrays) -> list[np.ndarray]:
    out = [np.asarray(a, dtype=np.float64) for a in arrays]
    if any(len(a) != len(SEEDS) for a in out):
        raise ValueError("the rule needs one value per seed (five)")
    return out


def rule1(fails) -> dict[str, Any]:
    """Rule 1: supported if none of the five seeds fails, refuted if 2 or more fail, inconclusive if 1 fails."""
    f = [bool(x) for x in fails]
    if len(f) != len(SEEDS):
        raise ValueError("the rule needs one value per seed (five)")
    n = sum(f)
    verdict = "supported" if n == 0 else ("inconclusive" if n == 1 else "refuted")
    return {"verdict": verdict, "failed": n, "failed_seeds": [s for s, x in zip(SEEDS, f) if x]}


VAL_WORDS = {1: "higher than E022 on validation", -1: "lower", 0: "no difference detectable with five seeds"}


def rule2(sel_auc, e022_auc) -> dict[str, Any]:
    """Rule 2: passes if the five-seed mean val AUC of the checkpoint rule 3 keeps is at least E022's mean minus one
    E022 seed SD. Beside it: the paired difference by seed with its 95% t interval, worded by where the interval lies."""
    s, r = _five(sel_auc, e022_auc)
    rm, rs = mean_sd(r)
    threshold = rm - rs
    m, sd = mean_sd(s)
    passes = bool(m >= threshold)
    pt = paired(s, r)
    lo, hi = pt["ci95"]
    beside = VAL_WORDS[1] if lo > 0 else (VAL_WORDS[-1] if hi < 0 else VAL_WORDS[0])
    return {"verdict": "passes" if passes else "fails", "passes": passes, "mean": m, "sd": sd, "e022_mean": rm,
            "e022_sd": rs, "threshold": threshold, "paired": pt, "beside": beside}


def rule3(kept_auc, final_auc) -> dict[str, Any]:
    """Rule 3: the kept EMA if its val AUC exceeds the final weights' by at least 0.001 in every seed and by more than
    0.002 on the five-seed mean; otherwise the final weights."""
    k, f = _five(kept_auc, final_auc)
    gain = k - f
    every, mean = bool(np.all(gain >= SEED_GAIN)), float(gain.mean())
    choice = KEPT if every and mean > MEAN_GAIN else FINAL
    return {"choice": choice, "gain": gain.tolist(), "mean_gain": mean,
            "conditions": {"every seed >= 0.001": every, "mean > 0.002": mean > MEAN_GAIN}}


I003_NEXT = "back to step 4 of the fix study (next candidate: LayerNorm, E024)"


def i003_status(rule1_verdict: str, rule2_passes: bool) -> str:
    if rule2_passes and rule1_verdict == "supported":
        return "resolved for its final configuration"
    if rule2_passes and rule1_verdict == "inconclusive":
        return "mitigated"
    return I003_NEXT


E029_WORDS = {1: "4e-2 higher on validation", -1: "lower", 0: "no difference detectable with five seeds"}


def e029_verdict(rule1_verdict: str, rule2_wording: str) -> str:
    """E029: supported if rule 1 is supported and rule 2 finds 4e-2 higher; refuted if rule 1 is refuted or rule 2
    finds it lower; inconclusive otherwise."""
    if rule1_verdict == "supported" and rule2_wording == E029_WORDS[1]:
        return "supported"
    if rule1_verdict == "refuted" or rule2_wording == E029_WORDS[-1]:
        return "refuted"
    return "inconclusive"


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


def _metrics(d: Path) -> tuple[list[dict], list[dict]]:
    """The validation 'eval' records of metrics.jsonl, one per epoch in epoch order, and the 'train' records, with
    labmind's resume rewinds applied."""
    from labmind.tracking.runs import parse_metrics

    train, evals, _ = parse_metrics(d / "metrics.jsonl")
    by_epoch = {r["epoch"]: r for r in evals if r.get("split", "val") == "val"}
    return [by_epoch[e] for e in sorted(by_epoch)], train


def _span(epochs: list[int]) -> str:
    return "none" if not epochs else f"{len(epochs)} records, epochs {epochs[0]}-{epochs[-1]}"


def _finite(r: dict, key: str) -> bool:
    v = r.get(key)
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def expected_config(key: str = "E028") -> dict[str, Any]:
    """What each run's config.yaml must hold (dotted keys; None: absent): configs/modern/i003_final.yaml (E028) or
    i003_final_wd4e-2.yaml (E029). The step-level diagnostics keys are checked apart (flags)."""
    return {"experiment.name": EXPERIMENTS[key], "data.protocol": "paper", "data.features": "all",
            "data.train_limit": None, "data.val_limit": None, "model.widths": [512] * 5, "model.activation": "silu",
            "model.norm": "batch", "model.dropout": 0.0, "model.residual": False, "optim.name": "adamw",
            "optim.lr": 4.0e-3, "optim.weight_decay": WEIGHT_DECAY[key], "optim.betas": [0.9, 0.999],
            "train.batch_size": 1024, "train.max_epochs": EPOCHS, "train.early_stopping.min_epochs": EPOCHS,
            "train.select": "final", "train.final_test": False, "train.ema_windows_epochs": [1, 5],
            "train.augment.symmetry": None, "train.augment.cutout": None, "train.init_from": None,
            "runtime.ema_eval_every_epochs": 1, "runtime.ema_keep_best": True,
            "runtime.ema_bn_reestimate_rows": BN_REESTIMATE["rows"]}


def locate(runs_dir: Path, seed: int, key: str = "E028") -> Path | None:
    """runs/<experiment>/*-s<seed>: exactly one, the queued configuration; None if there is none yet."""
    exp, h = EXPERIMENTS[key], HASHES[key]
    found = sorted(p for p in (runs_dir / exp).glob(f"*-s{seed}") if p.is_dir())
    if len(found) > 1:
        raise ReadoutError(f"{key} seed {seed}: {len(found)} run directories, exactly one is required: "
                           + ", ".join(f"{exp}/{p.name}" for p in found))
    if not found:
        return None
    if found[0].name != f"{h}-s{seed}":
        raise ReadoutError(f"{key} seed {seed}: run {exp}/{found[0].name} is not the queued configuration "
                           f"({RUN_IDS[key][seed]}, {QUEUE})")
    return found[0]


def _state(d: Path | None) -> str:
    if d is None:
        return "pending (no run directory)"
    return (_read_json(d / "status.json") if (d / "status.json").is_file() else {}).get("state", "unknown")


def _scores_check(path: Path, auc: float, problems: list[str]) -> None:
    """The stored validation scores: one per validation row; one value for every row only with a val AUC of 0.5."""
    with np.load(path) as z:
        s = np.asarray(z["score"])
    if s.shape != (N_VAL,):
        problems.append(f"{path.name} holds {s.shape} scores, not ({N_VAL},)")
    elif s.min() == s.max() and auc != 0.5:
        problems.append(f"{path.name}: one score for every validation row, but val AUC {auc!r}")


def _first_extreme(epochs: list[int], values: np.ndarray, highest: bool) -> tuple[int, float]:
    i = int(values.argmax() if highest else values.argmin())  # the first epoch with the extreme value
    return epochs[i], float(values[i])


def _test_files(d: Path) -> list[str]:
    return sorted(p.name for p in (d / "eval").glob("test*"))


def read_run(d: Path, seed: int, key: str = "E028") -> dict[str, Any]:
    """A completed run's registered values, with every check of E028's Readouts (E029: the same); ReadoutError if one
    fails. Consistency checks that leave the rules unchanged go to 'flags'."""
    from labmind.config import config_hash, get_path, load_yaml

    run_id = RUN_IDS[key][seed]
    need = ["summary.json", "config.yaml", "metrics.jsonl", "eval/val.json", "eval/val_scores.npz",
            "eval/val@ema1.json", "eval/val@ema5.json", "eval/val@ema1_best.json", "eval/val@ema1_best_scores.npz"]
    missing = [rel for rel in need if not (d / rel).is_file()]
    if missing:
        hint = ""
        if any("ema1_best" in m for m in missing):
            hint = (" (write it first, on the training device: python -m higgs.evaluate "
                    + " ".join(RUN_IDS[key][s] for s in SEEDS) + f" --split val --checkpoint {KEPT})")
        raise ReadoutError(f"{run_id}: {', '.join(missing)} missing{hint}; nothing was computed")
    summ, val = _read_json(d / "summary.json"), _read_json(d / "eval" / "val.json")
    ema1, ema5 = _read_json(d / "eval" / "val@ema1.json"), _read_json(d / "eval" / "val@ema5.json")
    kept = _read_json(d / "eval" / "val@ema1_best.json")
    cfg = load_yaml(d / "config.yaml") or {}
    problems: list[str] = []
    flags: list[str] = []
    if summ.get("state", "completed") != "completed" or summ.get("epochs_completed") != EPOCHS:
        problems.append(f"summary.json: state {summ.get('state')!r}, epochs_completed {summ.get('epochs_completed')!r} "
                        f"(registered: completed at epoch {EPOCHS})")
    for k, want in expected_config(key).items():
        got = get_path(cfg, k)
        if got != want or type(got) is not type(want):
            problems.append(f"config.yaml {k} is {got!r}, not {want!r}")
    if cfg.get("seed") != seed:
        problems.append(f"config.yaml seed is {cfg.get('seed')!r}, not {seed}")
    if config_hash(cfg) != HASHES[key]:
        problems.append(f"config.yaml hashes to {config_hash(cfg)}, not {HASHES[key]}")
    want_diag = key == "E028" and seed == DIAG_SEED
    got_diag = {k: get_path(cfg, k) for k in DIAG}
    if want_diag and got_diag != DIAG:
        flags.append(f"{run_id}: config.yaml has the step-level diagnostics {got_diag}, not {DIAG} (the queue's seed-7 "
                     "entry; E028, Setup)")
    elif not want_diag and get_path(cfg, "runtime.diagnostics"):
        flags.append(f"{run_id}: step-level diagnostics on (runtime.diagnostics), registered for E028's seed 7 only")
    diag_file = d / "diagnostics.jsonl"
    if want_diag and not diag_file.is_file():
        flags.append(f"{run_id}: no diagnostics.jsonl: seed 7's step-level record is not available")
    if (val.get("checkpoint"), val.get("epoch"), val.get("n")) != (FINAL, EPOCHS, N_VAL):
        problems.append(f"eval/val.json is checkpoint {val.get('checkpoint')!r} at epoch {val.get('epoch')!r} on "
                        f"{val.get('n')!r} rows, not the final weights at epoch {EPOCHS} on {N_VAL:,}")
    evals, train = _metrics(d)
    epochs = [int(r["epoch"]) for r in evals]
    if epochs != list(range(1, EPOCHS + 1)):
        problems.append(f"metrics.jsonl has {_span(epochs)}, not one 'eval' record for each epoch 1-{EPOCHS}")
        raise ReadoutError(f"{run_id}: " + "; ".join(problems))
    unread = [rel for rel, r in (("eval/val.json", val), ("eval/val@ema1.json", ema1), ("eval/val@ema5.json", ema5),
                                 ("eval/val@ema1_best.json", kept)) if not (_finite(r, "auc") and _finite(r, "loss"))]
    if unread:
        problems.append(f"no finite val AUC and BCE in {', '.join(unread)}")
    for keys, hint in ((("auc", "loss"), ""), (("auc_ema1", "loss_ema1"),
                                                " (runtime.ema_eval_every_epochs 1 reads every epoch)")):
        lacking = [e for e, r in zip(epochs, evals) if not all(_finite(r, k) for k in keys)]
        if lacking:
            problems.append(f"metrics.jsonl has no finite {' and '.join(keys)} at epochs {lacking[:10]}"
                            + (" ..." if len(lacking) > 10 else "") + hint)
    tr_ok = [r for r in train if isinstance(r.get("epoch"), int) and isinstance(r.get("step"), int)
             and _finite(r, "loss")]
    if len(tr_ok) != len(train):
        problems.append(f"metrics.jsonl has {len(train) - len(tr_ok)} 'train' records without an epoch, a step and a "
                        "finite loss")
    unlogged = sorted(set(range(EPOCHS)) - {r["epoch"] for r in tr_ok})
    if unlogged:
        problems.append(f"metrics.jsonl has no running training BCE record in epochs {[e + 1 for e in unlogged][:10]}"
                        + (" ..." if len(unlogged) > 10 else "") + " (1-based; rule 1 reads them)")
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
    if not (isinstance(best, dict) and isinstance(best.get("epoch"), int) and _finite(best, "auc")
            and _finite(best, "loss")):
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
    # The EMAs' BatchNorm statistics, re-estimated for the averaged weights (E028, Readouts and Setup)
    bn_summary = (summ.get("ema") or {}).get("bn_reestimate")
    if bn_summary != BN_REESTIMATE:
        problems.append(f"summary.json ema.bn_reestimate is {bn_summary!r}, not {BN_REESTIMATE} (the EMAs' BatchNorm "
                        "statistics re-estimated on 262,144 training rows)")
    if kept.get("bn_reestimate") != BN_REESTIMATE:
        problems.append(f"eval/val@ema1_best.json bn_reestimate is {kept.get('bn_reestimate')!r}, not {BN_REESTIMATE}")
    for rel, r in (("eval/val@ema1.json", ema1), ("eval/val@ema5.json", ema5)):
        if r.get("bn_reestimate") != BN_REESTIMATE:
            flags.append(f"{run_id}: {rel} bn_reestimate is {r.get('bn_reestimate')!r}, not {BN_REESTIMATE}")
    # I003's issue metric as the training code logs it, against the recomputation that rule 1 reads
    st = auc_fall_new()
    first_bad = None
    for r in evals:
        want = auc_fall_update(st, r["epoch"], r["auc"])
        got = {k: r.get(k) for k in FALL_KEYS if k in r or k in want}
        if got != want and first_bad is None:
            first_bad = (f"metrics.jsonl: the logged issue metric at epoch {r['epoch']} ({got}) differs from the "
                         f"recomputation ({want})")
    if first_bad:
        problems.append(first_bad)
    if (summ.get("auc_fall_max"), summ.get("auc_fall_max_epoch")) != (st["max"], st["max_epoch"]):
        problems.append(f"auc_fall_max in summary.json ({summ.get('auc_fall_max')!r} at epoch "
                        f"{summ.get('auc_fall_max_epoch')!r}) differs from the recomputation ({st['max']!r} at epoch "
                        f"{st['max_epoch']!r})")
    _scores_check(d / "eval" / "val_scores.npz", val["auc"], problems)
    _scores_check(d / "eval" / "val@ema1_best_scores.npz", kept["auc"], problems)
    if problems:
        raise ReadoutError(f"{run_id}: " + "; ".join(problems))
    live_auc = np.array([r["auc"] for r in evals], dtype=np.float64)
    live_bce = np.array([r["loss"] for r in evals], dtype=np.float64)
    issue = issue_metric(epochs, live_auc, [r["epoch"] for r in tr_ok], [r["step"] for r in tr_ok],
                         [r["loss"] for r in tr_ok])
    lp_epoch, lp_auc = _first_extreme(epochs, live_auc, highest=True)
    ll_epoch, ll_bce = _first_extreme(epochs, live_bce, highest=False)
    best5 = ((summ.get("ema") or {}).get("best") or {}).get("ema5")
    active = summ.get("active_seconds")
    return {"seed": seed, "run_id": run_id, "dir": str(d), "state": "completed", "experiment": key,
            "final": {"bce": float(val["loss"]), "auc": float(val["auc"])},
            "kept": {"epoch": int(k_epoch), "bce": float(kept["loss"]), "auc": float(kept["auc"])},
            "live": {"peak_auc": lp_auc, "peak_epoch": lp_epoch, "lowest_bce": ll_bce, "lowest_epoch": ll_epoch,
                     "decline": lp_auc - float(val["auc"])},
            "ema1": {"peak_auc": peak_auc, "peak_epoch": peak_epoch, "final_auc": float(ema1["auc"]),
                     "final_bce": float(ema1["loss"]), "epochs": epochs, "auc": e_auc.tolist()},
            "ema5": {"final_auc": float(ema5["auc"]), "final_bce": float(ema5["loss"]), "best": best5},
            "ema1_best_summary": dict(best), "issue": issue,
            "active_hours": float(active) / 3600.0 if isinstance(active, (int, float)) else None,
            "test_files": _test_files(d), "flags": flags,
            "diagnostics": str(diag_file) if diag_file.is_file() else None}


def _stated_check(key: str, value: Any) -> str | None:
    want = STATED[key]
    if isinstance(want, tuple):
        if isinstance(want[0], int):
            got = tuple(int(v) for v in value)
            ok = got == want
        else:
            got = tuple(format(float(v), f".{len(w.split('.')[1])}f") for v, w in zip(value, want))
            ok = len(value) == len(want) and got == want
    else:
        got = format(float(value), f".{len(want.split('.')[1])}f")
        ok = got == want
    return None if ok else f"{key} {got} (record: {want})"


def _comparator_history(d: Path, rid: str, epochs: int) -> tuple[list[dict], dict[str, Any]]:
    """A comparator run's val records (epochs 1..epochs) and its issue metric."""
    if not (d / "metrics.jsonl").is_file():
        raise ReadoutError(f"comparator run {rid}: metrics.jsonl missing; nothing was computed")
    evals, train = _metrics(d)
    got = [int(r["epoch"]) for r in evals]
    if got != list(range(1, epochs + 1)) or not all(_finite(r, "auc") for r in evals):
        raise ReadoutError(f"comparator run {rid}: metrics.jsonl has {_span(got)}, not a finite val AUC for each epoch "
                           f"1-{epochs}; nothing was computed")
    tr = [r for r in train if isinstance(r.get("epoch"), int) and _finite(r, "loss")]
    issue = issue_metric(got, [r["auc"] for r in evals], [r["epoch"] for r in tr], [r.get("step", 0) for r in tr],
                         [r["loss"] for r in tr])
    return evals, issue


def read_comparators(root: Path, test: bool = False) -> dict[str, Any]:
    """E022's five runs (eval/val.json, eval/val@ema1_best.json, metrics.jsonl; in the test mode
    eval/test@ema1_best.json) and E025's bed D (eval/val.json, metrics.jsonl), checked against the values the E028
    record states."""
    runs_dir = root / "runs"
    comp: dict[str, list[dict]] = {"E022": [], "bed D": []}
    for s, rid in E022_RUNS.items():
        d = runs_dir / rid
        missing = [rel for rel in ("summary.json", "eval/val.json", "eval/val@ema1_best.json")
                   if not (d / rel).is_file()]
        if missing:
            raise ReadoutError(f"E022's run {rid}: {', '.join(missing)} missing; nothing was computed")
        summ, val = _read_json(d / "summary.json"), _read_json(d / "eval" / "val.json")
        kept = _read_json(d / "eval" / "val@ema1_best.json")
        if summ.get("state", "completed") != "completed" or (val.get("checkpoint"), val.get("epoch")) != (FINAL, EPOCHS):
            raise ReadoutError(f"E022's run {rid}: eval/val.json is not the final weights of a completed run at epoch "
                               f"{EPOCHS} (state {summ.get('state')!r}, checkpoint {val.get('checkpoint')!r}, epoch "
                               f"{val.get('epoch')!r})")
        if (kept.get("checkpoint"), kept.get("n")) != (KEPT, N_VAL) or not isinstance(kept.get("epoch"), int):
            raise ReadoutError(f"E022's run {rid}: eval/val@ema1_best.json is not its registered checkpoint {KEPT} on "
                               f"{N_VAL:,} rows")
        _, issue = _comparator_history(d, rid, EPOCHS)
        active = summ.get("active_seconds")
        row = {"seed": s, "run_id": rid, "dir": str(d),
               "final": {"auc": float(val["auc"]), "bce": float(val["loss"])},
               "kept": {"epoch": int(kept["epoch"]), "auc": float(kept["auc"]), "bce": float(kept["loss"])},
               "issue": issue, "active_hours": float(active) / 3600.0 if isinstance(active, (int, float)) else None}
        if test:
            p = d / "eval" / f"test@{KEPT}.json"
            if not p.is_file():
                raise ReadoutError(f"E022's run {rid}: eval/test@{KEPT}.json missing (the test rule's comparator)")
            t = _read_json(p)
            if (t.get("checkpoint"), t.get("epoch"), t.get("split", "test")) != (KEPT, row["kept"]["epoch"], "test"):
                raise ReadoutError(f"E022's run {rid}: eval/test@{KEPT}.json is not the registered test evaluation of "
                                   f"its kept EMA (checkpoint {t.get('checkpoint')!r}, epoch {t.get('epoch')!r})")
            row["test"] = {"auc": float(t["auc"]), "n": t.get("n"), "positive_fraction": t.get("positive_fraction"),
                           "epoch": t.get("epoch")}
        comp["E022"].append(row)
    for s, rid in BED_D_RUNS.items():
        d = runs_dir / rid
        if not ((d / "summary.json").is_file() and (d / "eval" / "val.json").is_file()):
            raise ReadoutError(f"bed D's run {rid}: summary.json or eval/val.json missing; nothing was computed")
        summ, val = _read_json(d / "summary.json"), _read_json(d / "eval" / "val.json")
        if summ.get("state", "completed") != "completed" or \
                (val.get("checkpoint"), val.get("epoch")) != (FINAL, BED_D_EPOCHS):
            raise ReadoutError(f"bed D's run {rid}: eval/val.json is not the final weights of a completed run at epoch "
                               f"{BED_D_EPOCHS}")
        evals, issue = _comparator_history(d, rid, BED_D_EPOCHS)
        ep = [int(r["epoch"]) for r in evals]
        pe, pa = _first_extreme(ep, np.array([r["auc"] for r in evals], dtype=np.float64), highest=True)
        active = summ.get("active_seconds")
        comp["bed D"].append({"seed": s, "run_id": rid, "final": {"auc": float(val["auc"]), "bce": float(val["loss"])},
                              "peak_auc": pa, "peak_epoch": pe, "decline": pa - float(val["auc"]), "issue": issue,
                              "active_hours": float(active) / 3600.0 if isinstance(active, (int, float)) else None})
    e022, bed = comp["E022"], comp["bed D"]
    km, ks = mean_sd([r["kept"]["auc"] for r in e022])
    fm, fs = mean_sd([r["final"]["auc"] for r in e022])
    got: dict[str, Any] = {
        "E022 kept val AUC": [r["kept"]["auc"] for r in e022], "E022 kept val AUC mean": km,
        "E022 kept val AUC SD": ks, "E022 kept val AUC mean - SD": km - ks, "E022 final val AUC mean": fm,
        "E022 final val AUC SD": fs, "E022 failing seeds": [r["seed"] for r in e022 if r["issue"]["fails"]],
        "E022 collapsed seeds": [r["seed"] for r in e022 if r["issue"]["collapsed"]],
        "E022 s7 auc_fall_max": e022[SEEDS.index(7)]["issue"]["auc_fall_max"],
        "E022 s8 auc_fall_max": e022[SEEDS.index(8)]["issue"]["auc_fall_max"],
        "E022 s8 auc_fall_max epoch": [e022[SEEDS.index(8)]["issue"]["auc_fall_max_epoch"]],
        "bed D peak epoch": [r["peak_epoch"] for r in bed],
        "bed D peak val AUC mean": float(np.mean([r["peak_auc"] for r in bed])),
        "bed D decline range": [min(r["decline"] for r in bed), max(r["decline"] for r in bed)],
        "bed D final val AUC mean": float(np.mean([r["final"]["auc"] for r in bed]))}
    if test:
        got["E022 test AUC"] = [r["test"]["auc"] for r in e022]
    differ = [m for k, v in got.items() if k in STATED and (m := _stated_check(k, v))]
    if differ:
        raise ReadoutError("the comparator runs differ from the values the E028 record states: " + "; ".join(differ)
                           + "; nothing was computed")
    return comp


def _folder_test_files(root: Path, experiment: str, skip: tuple = ()) -> list[str]:
    """'<experiment>/<run>: <test files>' for every run directory of runs/<experiment>/ holding a test file."""
    folder = root / "runs" / experiment
    out = []
    for d in sorted(folder.glob("*")) if folder.is_dir() else []:
        if d.is_dir() and f"{experiment}/{d.name}" not in skip:
            found = _test_files(d)
            if found:
                out.append(f"{experiment}/{d.name}: {', '.join(found)}")
    return out


def e029_test_flags(root: Path) -> list[str]:
    return [f"{x}: test files in an E029 run; E029 registers no test evaluation (they were not read)"
            for x in _folder_test_files(root, EXPERIMENT_E029)]


def load_validation(root: Path, for_test: bool = False) -> dict[str, Any]:
    """E028's five runs and the comparators, every check applied; NoVerdict or ReadoutError before anything is
    computed. Reads no test file of the five runs (for_test: E022's eval/test@ema1_best.json too)."""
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
    flags = [f for s in SEEDS for f in runs[s]["flags"]]
    if not for_test:
        for s in SEEDS:
            if runs[s]["test_files"]:
                flags.append(f"{RUNS[s]}: test files exist already ({', '.join(runs[s]['test_files'])}); E028 applies "
                             "rules 1-3 on validation before any test look (they were not read)")
    flags += e029_test_flags(root)
    return {"root": str(root), "runs": runs, "comparators": comp, "flags": flags}


def load_e029(root: Path) -> dict[str, Any]:
    """E029's five runs, if they have all completed: {'status': 'complete', 'runs': ...}; otherwise 'absent' (no run
    directory), 'pending', 'no verdict' (a failed or diverged run) or 'inconsistent' (its files fail E028's checks).
    Never raises: E029 does not stop E028's readout."""
    runs_dir = root / "runs"
    out: dict[str, Any] = {"status": None, "runs": None, "states": None, "message": None, "flags": []}
    try:
        located = {s: locate(runs_dir, s, "E029") for s in SEEDS}
    except ReadoutError as e:
        return {**out, "status": "inconsistent", "message": str(e)}
    states = {s: _state(d) for s, d in located.items()}
    out["states"] = {RUNS_E029[s]: st for s, st in states.items()}
    if all(d is None for d in located.values()):
        return {**out, "status": "absent", "message": "no run directory (left out of the queue, or not started)"}
    stopped = [f"run {RUNS_E029[s]} {st}" for s, st in states.items() if st in STOP_STATES]
    if stopped:
        return {**out, "status": "no verdict", "message": "; ".join(stopped)}
    waiting = [f"{RUNS_E029[s]} {st}" for s, st in states.items() if st != "completed"]
    if waiting:
        return {**out, "status": "pending", "message": "not every run has completed (" + ", ".join(waiting) + ")"}
    try:
        runs = {s: read_run(located[s], s, "E029") for s in SEEDS}
    except ReadoutError as e:
        return {**out, "status": "inconsistent", "message": str(e)}
    return {**out, "status": "complete", "runs": runs, "flags": [f for s in SEEDS for f in runs[s]["flags"]]}


# ---------------------------------------------------------------- the validation readout
def vs_bed_d(runs: dict, bed: list[dict]) -> dict[str, dict]:
    """The five-seed means against E025's bed D (three seeds, 40 epochs): descriptive."""
    rows = {}
    for what, mine, theirs in (
            ("final val AUC", [runs[s]["final"]["auc"] for s in SEEDS], [r["final"]["auc"] for r in bed]),
            ("final val BCE", [runs[s]["final"]["bce"] for s in SEEDS], [r["final"]["bce"] for r in bed]),
            ("live peak val AUC", [runs[s]["live"]["peak_auc"] for s in SEEDS], [r["peak_auc"] for r in bed]),
            ("live peak epoch", [runs[s]["live"]["peak_epoch"] for s in SEEDS], [r["peak_epoch"] for r in bed]),
            ("peak - final val AUC", [runs[s]["live"]["decline"] for s in SEEDS], [r["decline"] for r in bed]),
            ("auc_fall_max", [runs[s]["issue"]["auc_fall_max"] for s in SEEDS],
             [r["issue"]["auc_fall_max"] for r in bed])):
        m1, s1 = mean_sd(mine)
        m2, s2 = mean_sd(theirs)
        rows[what] = {"e028": [m1, s1], "bed_d": [m2, s2], "difference": m1 - m2}
    return rows


def validation_rules(inp: dict[str, Any]) -> dict[str, Any]:
    runs, comp = inp["runs"], inp["comparators"]
    r1 = rule1([runs[s]["issue"]["fails"] for s in SEEDS])
    r3 = rule3([runs[s]["kept"]["auc"] for s in SEEDS], [runs[s]["final"]["auc"] for s in SEEDS])
    chosen = r3["choice"]
    part = "kept" if chosen == KEPT else "final"
    r2 = rule2([runs[s][part]["auc"] for s in SEEDS], [r["kept"]["auc"] for r in comp["E022"]])
    opt = {s: optimism(runs[s]["ema1"]["epochs"], runs[s]["ema1"]["auc"]) for s in SEEDS}
    return {"rule1": r1, "rule2": r2, "rule3": r3, "optimism": opt, "checkpoint": chosen,
            "i003": i003_status(r1["verdict"], r2["passes"]), "vs_bed_d": vs_bed_d(runs, comp["bed D"])}


def _part(choice: str) -> str:
    return "kept" if choice == KEPT else "final"


def e029_rules(e29: dict[str, Any], runs28: dict, choice28: str) -> dict[str, Any]:
    """E029's rule 1, E028's rule 3 on its own runs, its rule 2 against E028 (paired by seed) and its verdict."""
    runs = e29["runs"]
    r1 = rule1([runs[s]["issue"]["fails"] for s in SEEDS])
    r3 = rule3([runs[s]["kept"]["auc"] for s in SEEDS], [runs[s]["final"]["auc"] for s in SEEDS])
    t = paired([runs[s][_part(r3["choice"])]["auc"] for s in SEEDS], [runs28[s][_part(choice28)]["auc"] for s in SEEDS])
    word = E029_WORDS[direction(t)]
    beside = {"final weights": paired([runs[s]["final"]["auc"] for s in SEEDS],
                                      [runs28[s]["final"]["auc"] for s in SEEDS]),
              "kept EMAs": paired([runs[s]["kept"]["auc"] for s in SEEDS], [runs28[s]["kept"]["auc"] for s in SEEDS])}
    return {"against": "E028", "rule1": r1, "rule3": r3, "rule2": {"wording": word, "test": t,
                                                                   "checkpoints": [r3["choice"], choice28]},
            "beside": beside, "verdict": e029_verdict(r1["verdict"], word)}


def e029_descriptive(e29: dict[str, Any], comp: dict[str, Any]) -> dict[str, Any]:
    """E028 without a verdict: E029 against E022's five runs, descriptively (no verdict)."""
    runs, e022 = e29["runs"], comp["E022"]
    r1 = rule1([runs[s]["issue"]["fails"] for s in SEEDS])
    r3 = rule3([runs[s]["kept"]["auc"] for s in SEEDS], [runs[s]["final"]["auc"] for s in SEEDS])
    r3_22 = rule3([r["kept"]["auc"] for r in e022], [r["final"]["auc"] for r in e022])
    t = paired([runs[s][_part(r3["choice"])]["auc"] for s in SEEDS], [r[_part(r3_22["choice"])]["auc"] for r in e022])
    beside = {"final weights": paired([runs[s]["final"]["auc"] for s in SEEDS], [r["final"]["auc"] for r in e022]),
              "kept EMAs": paired([runs[s]["kept"]["auc"] for s in SEEDS], [r["kept"]["auc"] for r in e022])}
    return {"against": "E022", "rule1": r1, "rule3": r3, "e022_rule3": r3_22, "test": t,
            "checkpoints": [r3["choice"], r3_22["choice"]], "beside": beside, "verdict": None}


# ---------------------------------------------------------------- seed 7's step-level record (diagnostics.jsonl)
_HEAD = re.compile(r'\{\s*"kind"\s*:\s*"(\w+)"')
_STEP = re.compile(r'"step"\s*:\s*(\d+)')


def _short(name: str) -> str:
    m = re.fullmatch(r"blocks\.(\d+)\.linear\.weight", name)
    return f"L{int(m.group(1)) + 1}" if m else ("out" if name == "out.weight" else name)


def step_record(path: Path, lo: int = STEP_RANGE[0], hi: int = STEP_RANGE[1]) -> dict[str, Any] | None:
    """The per-step batch BCE and weight-matrix update RMS of diagnostics.jsonl over steps lo..hi, with its probes in
    that range, the file's resume rewinds applied (only lines whose step can reach the range are parsed). None if the
    file does not exist."""
    if not path.is_file():
        return None
    start: dict[str, Any] = {}
    windows: list[dict] = []
    probes: list[dict] = []
    with open(path) as fh:
        for line in fh:
            m = _HEAD.match(line)
            if m is None:
                continue
            kind = m.group(1)
            if kind in ("window", "probe"):
                sm = _STEP.search(line, 0, 400)
                if sm is None:
                    continue
                step = int(sm.group(1))
                if kind == "window" and lo <= step <= hi + 1000:  # a window covers the steps up to its step
                    windows.append(json.loads(line))
                elif kind == "probe" and lo <= step <= hi:
                    probes.append(json.loads(line))
            elif kind == "resume":
                cut = int(json.loads(line)["from_step"])
                windows = [w for w in windows if w["step"] <= cut]
                probes = [p for p in probes if p["step"] <= cut]
            elif kind == "start":
                start = json.loads(line)
    matrices = list(start.get("weight_matrices") or [])
    per: dict[int, tuple[float, dict[str, float]]] = {}
    gmax = None
    for w in windows:
        end, n = int(w["step"]), int(w["n_steps"])
        first = end - n + 1
        if first > hi:
            continue
        rs = w.get("update_rms_steps") or {}
        names = matrices or sorted(rs)
        for i, st in enumerate(range(first, end + 1)):
            if lo <= st <= hi:
                per[st] = (float(w["loss_steps"][i]),
                           {k: float(rs[k][i]) for k in names if rs.get(k) is not None and rs[k][i] is not None})
        g = w.get("global_grad_norm_max")
        if isinstance(g, (int, float)):
            gmax = float(g) if gmax is None else max(gmax, float(g))
    steps = sorted(per)
    out: dict[str, Any] = {"file": str(path), "steps": len(steps), "expected": hi - lo + 1,
                           "first_step": steps[0] if steps else None, "last_step": steps[-1] if steps else None,
                           "global_grad_norm_max": gmax}
    if not steps:
        return {**out, "loss_mean": None, "loss_max": None, "loss_max_step": None, "loss_ge_068": 0,
                "first_loss_ge_068": None, "rms_max": {}, "spike_steps": 0, "first_spike": None, "probes": []}
    loss = np.array([per[s][0] for s in steps], dtype=np.float64)
    k = int(np.argmax(loss))
    ge = [s for s, x in zip(steps, loss) if x >= HIGH_BCE]
    rms_max: dict[str, list] = {}
    spikes = []
    for s in steps:
        r = per[s][1]
        if any(v >= SPIKE_RMS for v in r.values()):
            spikes.append(s)
        for name, v in r.items():
            if name not in rms_max or v > rms_max[name][0]:
                rms_max[name] = [v, s]
    return {**out, "loss_mean": float(loss.mean()), "loss_max": float(loss[k]), "loss_max_step": steps[k],
            "loss_ge_068": len(ge), "first_loss_ge_068": ge[0] if ge else None,
            "rms_max": {name: rms_max[name] for name in (matrices or sorted(rms_max)) if name in rms_max},
            "spike_steps": len(spikes), "first_spike": spikes[0] if spikes else None,
            "probes": [{"step": int(p["step"]), "dead": [float(x["dead"]) for x in p.get("layers") or []],
                        "logit_sd": p.get("logit_sd")} for p in sorted(probes, key=lambda p: p["step"])]}


def seed7_record(inp: dict[str, Any]) -> dict[str, Any]:
    """E028's seed 7 and E022's seed 7 (E023's replay) over STEP_RANGE; None for a side whose file is missing."""
    root = Path(inp["root"])
    mine = inp["runs"][DIAG_SEED]["diagnostics"]
    return {"E028": step_record(Path(mine)) if mine else None,
            "E022": step_record(root / "runs" / E022_REPLAY_S7 / "diagnostics.jsonl")}


# ---------------------------------------------------------------- checkpoint passes (torch, CPU)
def _net(d: Path, stem: str, n_in: int):
    """checkpoints/<stem>.pt in a fresh network, eval mode (dropout off, BatchNorm with its stored statistics)."""
    import torch

    from labmind.config import load_yaml
    from higgs.model import build_model

    saved = torch.load(d / "checkpoints" / f"{stem}.pt", map_location="cpu", weights_only=True)
    m = build_model(n_in, load_yaml(d / "config.yaml")["model"])
    m.load_state_dict(saved["model"])
    m.eval()
    return m, saved


def _logits(m, X: np.ndarray, bs: int = 65536) -> np.ndarray:
    import torch

    Xt = torch.from_numpy(X)
    with torch.no_grad():
        return np.concatenate([m(Xt[i:i + bs]).double().numpy() for i in range(0, len(X), bs)])


def _dead(m, X: np.ndarray) -> list[float]:
    """Share of units per hidden layer whose largest pre-activation (the SiLU's input, after BatchNorm) over the rows
    is below -10."""
    import torch

    from higgs.diagnostics import preactivations

    with torch.no_grad():
        _, pre = preactivations(m, torch.from_numpy(X), keep=True)
    return [float((z.amax(dim=0) < DEAD).double().mean()) for z in pre]


def _gain_off(m) -> list[float] | None:
    """Share of units per hidden layer switched off by their BatchNorm gain (|gain| < 1e-3, E025's measure, from
    the checkpoint's weights); None for a network without BatchNorm (E022)."""
    out = []
    for blk in m.blocks:
        w = getattr(blk.norm, "weight", None) if blk.norm is not None else None
        if w is None:
            return None
        out.append(float((w.detach().abs() < GAIN_OFF).double().mean()))
    return out


def checkpoint_passes(inp: dict[str, Any], e029: dict[str, Any] | None = None, threads: int = 3) -> dict[str, Any]:
    """E028: checkpoints/last.pt (the final weights) and ema1_best.pt of each run, val BCE (and recalibrated), the
    fixed-weight training BCE and gap, and the dead units per hidden layer; E029 and E022: the dead units of the same
    two checkpoints. On the CPU with `threads` threads."""
    import torch
    from threadpoolctl import threadpool_limits

    from labmind.metrics import roc_auc

    screen = _screen_readout()
    before = torch.get_num_threads()
    torch.set_num_threads(threads)
    out: dict[str, Any] = {"E028": {}, "E029": {}, "E022": {}, "flags": []}
    flags = out["flags"]
    try:
        with threadpool_limits(threads):
            Xv, yv = screen.load_rows(screen.VAL_ROWS)
            Xt, yt = screen.load_rows(screen.training_subset_rows())
            Xp = np.ascontiguousarray(Xv[:PROBE_ROWS])
            for s in SEEDS:
                run = inp["runs"][s]
                d = Path(run["dir"])
                out["E028"][s] = {}
                for name, stem in ((FINAL, "last"), (KEPT, KEPT)):
                    m, saved = _net(d, stem, Xv.shape[1])
                    zv, zt = _logits(m, Xv), _logits(m, Xt)
                    r = {"val_bce": screen.bce(yv, zv), "val_bce_isotonic": screen.isotonic_bce(yv, zv),
                         "train_bce": screen.bce(yt, zt), "val_auc": roc_auc(yv, zv), "train_auc": roc_auc(yt, zt)}
                    r["gap"] = r["val_bce"] - r["train_bce"]
                    r["auc_gap"] = r["train_auc"] - r["val_auc"]
                    r["dead"], r["gain_off"] = _dead(m, Xp), _gain_off(m)
                    want = run["final" if name == FINAL else "kept"]["auc"]
                    if abs(r["val_auc"] - want) > CPU_AUC_TOL:
                        flags.append(f"{RUNS[s]}: checkpoints/{stem}.pt gives val AUC {r['val_auc']:.6f} on the CPU, "
                                     f"eval/{'val' if name == FINAL else 'val@ema1_best'}.json {want:.6f} (more than "
                                     f"{CPU_AUC_TOL} apart: are the stored BatchNorm statistics the evaluated ones?)")
                    if name == KEPT and saved.get("bn_reestimate") != BN_REESTIMATE:
                        flags.append(f"{RUNS[s]}: checkpoints/{KEPT}.pt bn_reestimate is "
                                     f"{saved.get('bn_reestimate')!r}, not {BN_REESTIMATE}")
                    out["E028"][s][name] = r
            others = [("E022", {r["seed"]: (r["run_id"], Path(r["dir"])) for r in inp["comparators"]["E022"]})]
            if e029 and e029.get("status") == "complete":
                others.append(("E029", {s: (RUNS_E029[s], Path(e029["runs"][s]["dir"])) for s in SEEDS}))
            for key, dirs in others:
                for s, (rid, d) in dirs.items():
                    for name, stem in ((FINAL, "last"), (KEPT, KEPT)):
                        if not (d / "checkpoints" / f"{stem}.pt").is_file():
                            flags.append(f"{rid}: checkpoints/{stem}.pt missing: its dead units are not available")
                            continue
                        m, _ = _net(d, stem, Xv.shape[1])
                        out[key].setdefault(s, {})[name] = {"dead": _dead(m, Xp), "gain_off": _gain_off(m)}
    finally:
        torch.set_num_threads(before)
    return out


# ---------------------------------------------------------------- reports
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


def _df(x) -> str:
    return str(int(x)) if float(x).is_integer() else f"{x:.2f}"


def _t(w: dict, what: str = "difference") -> str:
    return (f"{what} {w['diff']:+.5f}, 95% CI [{w['ci95'][0]:+.5f}, {w['ci95'][1]:+.5f}]; t = {w['t']:.2f}, df = "
            f"{_df(w['df'])}, two-sided p = {w['p']:.3g}")


def _seeds_line(values, spec: str = "+.5f") -> str:
    return ", ".join(f"s{s} {format(v, spec)}" for s, v in zip(SEEDS, values))


def _issue_line(issue: dict) -> str:
    low = issue["low_auc_epochs"]
    high = issue["train_records_ge_068"]
    return (f"val AUC below 0.6 after epoch 1: "
            + ("none" if not low else ", ".join(f"epoch {e} ({a:.4f})" for e, a in low[:6])
               + (f" and {len(low) - 6} more" if len(low) > 6 else ""))
            + "; running training BCE records at or above 0.68 after epoch 1: "
            + ("none" if not high else f"{len(high)} (first: epoch {high[0][0]}, step {high[0][1]:,}, "
                                       f"{high[0][2]:.4f})")
            + f"; auc_fall_max {issue['auc_fall_max']:+.5f} at epoch {issue['auc_fall_max_epoch']}"
            + (" -> FAILS" if issue["fails"] else " -> passes"))


def _step_lines(rec: dict | None, label: str) -> list[str]:
    if rec is None:
        return [f"   {label}: not available (no diagnostics.jsonl)"]
    if not rec["steps"]:
        return [f"   {label}: no step of {STEP_RANGE[0]:,}-{STEP_RANGE[1]:,} in {rec['file']}"]
    rms = ", ".join(f"{_short(n)} {v:.3f} (step {s:,})" for n, (v, s) in rec["rms_max"].items())
    L = [f"   {label}: {rec['steps']:,} of the {rec['expected']:,} steps (steps {rec['first_step']:,}-"
         f"{rec['last_step']:,}); batch BCE mean {rec['loss_mean']:.4f}, highest {rec['loss_max']:.4f} at step "
         f"{rec['loss_max_step']:,}; steps with a batch BCE at or above 0.68: {rec['loss_ge_068']}"
         + (f" (first: step {rec['first_loss_ge_068']:,})" if rec["first_loss_ge_068"] else ""),
         f"      largest update RMS per weight matrix: {rms or 'none logged'}; steps with an update RMS of 2.3 or more "
         f"in a weight matrix: {rec['spike_steps']}" + (f" (first: step {rec['first_spike']:,})" if rec["first_spike"]
                                                         else "")
         + f"; largest global gradient norm of a 25-step window: {_f(rec['global_grad_norm_max'], '.3f')}"]
    pr = rec["probes"]
    if pr:
        n_layers = max(len(p["dead"]) for p in pr)
        top = [max((p["dead"][i] for p in pr if i < len(p["dead"])), default=0.0) for i in range(n_layers)]
        sds = [p["logit_sd"] for p in pr if isinstance(p["logit_sd"], (int, float))]
        L.append(f"      {len(pr)} probes (steps {pr[0]['step']:,}-{pr[-1]['step']:,}): dead share per hidden layer at "
                 f"step {pr[-1]['step']:,} " + "/".join(f"{x:.3f}" for x in pr[-1]["dead"]) + ", highest over the "
                 "probes " + "/".join(f"{x:.3f}" for x in top)
                 + (f"; logit SD {min(sds):.3f}-{max(sds):.3f}" if sds else ""))
    else:
        L.append("      no probe in the range")
    return L


def _shares(values: list[float] | None) -> str:
    return " | ".join(["-"] * 5) if values is None else " | ".join(f"{x:.4f}" for x in values)


def _dead_rows(passes: dict, key: str) -> list[str]:
    """Rows of the dead-unit table: per seed and checkpoint, the dead share and the BatchNorm-gain-off share per
    hidden layer; then the means over the seeds."""
    rows = []
    got = passes.get(key) or {}
    for s in SEEDS:
        for name in (FINAL, KEPT):
            r = got.get(s, {}).get(name)
            if r:
                rows.append(f"| {key} | {s} | {name} | {_shares(r['dead'])} | {_shares(r.get('gain_off'))} |")
    for name in (FINAL, KEPT):
        have = [got[s][name] for s in SEEDS if name in got.get(s, {})]
        if have:
            dead = np.mean(np.array([r["dead"] for r in have]), axis=0).tolist()
            offs = [r.get("gain_off") for r in have]
            off = None if any(o is None for o in offs) else np.mean(np.array(offs), axis=0).tolist()
            rows.append(f"| {key} | mean of {len(have)} | {name} | {_shares(dead)} | {_shares(off)} |")
    return rows


def report_e029(e29: dict[str, Any], r: dict[str, Any] | None, passes: dict | None = None) -> list[str]:
    """E029's section of the validation readout (E028 with a verdict: rules 1-2; without one: descriptive)."""
    L = [f"E029, BatchNorm at weight decay 4e-2 (runs/{EXPERIMENT_E029}/{HASH_E029}-s4 to -s8; no test evaluation "
         f"registered): {e29['status']}" + (f" ({e29['message']})" if e29.get("message") else "")]
    if r is None:
        return L
    runs = e29["runs"]
    L += ["| seed | run | final val AUC | kept EMA epoch | kept EMA val AUC | kept - final | live peak val AUC (epoch) "
          "| peak - final | auc_fall_max (epoch) | fails | active hours |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for i, s in enumerate(SEEDS):
        x = runs[s]
        L.append(f"| {s} | {x['run_id']} | {x['final']['auc']:.5f} | {x['kept']['epoch']} | {x['kept']['auc']:.5f} | "
                 f"{r['rule3']['gain'][i]:+.5f} | {x['live']['peak_auc']:.5f} ({x['live']['peak_epoch']}) | "
                 f"{x['live']['decline']:+.5f} | {x['issue']['auc_fall_max']:+.5f} ({x['issue']['auc_fall_max_epoch']})"
                 f" | {_yes(x['issue']['fails'])} | {_f(x['active_hours'], '.2f')} |")
    r1, r3 = r["rule1"], r["rule3"]
    L += [f"   rule 1 (E028's rule 1 on these five runs): {r1['failed']} of 5 failed"
          + (f" (seeds {', '.join(str(s) for s in r1['failed_seeds'])}: "
             + "; ".join(f"s{s} " + ", ".join(runs[s]['issue']['reasons']) for s in r1['failed_seeds']) + ")"
             if r1["failed"] else "") + f" -> {r1['verdict'].upper()}",
          f"   E028's rule 3 on E029's own runs: kept EMA - final val AUC {_seeds_line(r3['gain'])}; every seed >= "
          f"0.001: {_yes(r3['conditions']['every seed >= 0.001'])}; mean {r3['mean_gain']:+.5f} > 0.002: "
          f"{_yes(r3['conditions']['mean > 0.002'])} -> {r3['choice']}"]
    if r["against"] == "E028":
        t = r["rule2"]["test"]
        L += [f"   Rule 2, paired t by seed, E029 - E028, val AUC of each experiment's kept checkpoint (E029 "
              f"{r['rule2']['checkpoints'][0]}, E028 {r['rule2']['checkpoints'][1]}): {_seeds_line(t['diffs'])}; "
              + _t(t, "mean"),
              f"   RULE 2 -> \"{r['rule2']['wording']}\"",
              "   beside it, not decisive: final weights " + _t(r["beside"]["final weights"], "mean")
              + f" ({E029_WORDS[direction(r['beside']['final weights'])]}); kept EMAs "
              + _t(r["beside"]["kept EMAs"], "mean") + f" ({E029_WORDS[direction(r['beside']['kept EMAs'])]})",
              f"   E029 -> {r['verdict'].upper()} (rule 1 {r1['verdict']}, rule 2 \"{r['rule2']['wording']}\")"]
    else:
        L += [f"   E028 has no verdict: read against E022's five runs instead, descriptively (no verdict). E028's rule 3 "
              f"on E022's runs -> {r['e022_rule3']['choice']}",
              f"   paired t by seed, E029 - E022, at the kept checkpoints (E029 {r['checkpoints'][0]}, E022 "
              f"{r['checkpoints'][1]}): {_seeds_line(r['test']['diffs'])}; " + _t(r["test"], "mean"),
              "   final weights " + _t(r["beside"]["final weights"], "mean") + "; kept EMAs "
              + _t(r["beside"]["kept EMAs"], "mean")]
    L.append("   each EMA's best reading (summary.json ema.best, val AUC at epoch): "
             + "; ".join(f"s{s} EMA-1 {runs[s]['ema1_best_summary']['auc']:.5f} at {runs[s]['ema1_best_summary']['epoch']}"
                         + (f", EMA-5 {runs[s]['ema5']['best']['auc']:.5f} at {runs[s]['ema5']['best']['epoch']}"
                            if isinstance(runs[s]["ema5"]["best"], dict) and "auc" in runs[s]["ema5"]["best"] else "")
                         for s in SEEDS))
    if passes and passes.get("E029"):
        L.append("   dead units per hidden layer at the final weights and the kept checkpoint: item 6d (rows E029)")
    return L


def report_validation(inp: dict[str, Any], res: dict[str, Any], e29: dict[str, Any] | None = None,
                      e29_res: dict[str, Any] | None = None, passes: dict | None = None,
                      steps: dict | None = None) -> str:
    runs, comp = inp["runs"], inp["comparators"]
    r1, r2, r3 = res["rule1"], res["rule2"], res["rule3"]
    chosen = r3["choice"]
    flags = list(inp["flags"]) + list((passes or {}).get("flags") or []) + list((e29 or {}).get("flags") or [])
    if steps is not None:
        flags += [f"{lab}: seed 7's step-level record is not available (no diagnostics.jsonl)"
                  for lab, rec in (("E028 " + RUNS[DIAG_SEED], steps.get("E028")), ("E022 " + E022_REPLAY_S7,
                                                                                    steps.get("E022"))) if rec is None]
        flags += [f"{lab}: seed 7's step-level record covers {rec['steps']:,} of the {rec['expected']:,} steps"
                  for lab, rec in (("E028 " + RUNS[DIAG_SEED], steps.get("E028")), ("E022 " + E022_REPLAY_S7,
                                                                                    steps.get("E022")))
                  if rec is not None and rec["steps"] != rec["expected"]]
    L = ["E028 registered validation readout (I003 final model; rules 1-3 from validation files only; no test file "
         "is read)", f"runs: {inp['root']}/runs/{EXPERIMENT}/{HASH}-s4 to -s8", ""]
    if flags:
        L += ["FLAGS (the rules below are unchanged by them):"] + [f"  - {x}" for x in flags] + [""]
    L += ["1. Per seed: the final weights (eval/val.json, epoch 120) and the 1-epoch EMA kept at its best val AUC, "
          "BatchNorm statistics re-estimated (eval/val@ema1_best.json)",
          "| seed | run | final val BCE | final val AUC | kept EMA epoch | kept EMA val AUC | kept EMA val BCE | kept - "
          "final val AUC | auc_fall_max (epoch) | active hours |", "|---|---|---|---|---|---|---|---|---|---|"]
    for i, s in enumerate(SEEDS):
        x = runs[s]
        L.append(f"| {s} | {x['run_id']} | {x['final']['bce']:.5f} | {x['final']['auc']:.5f} | {x['kept']['epoch']} | "
                 f"{x['kept']['auc']:.5f} | {x['kept']['bce']:.5f} | {r3['gain'][i]:+.5f} | "
                 f"{x['issue']['auc_fall_max']:+.5f} ({x['issue']['auc_fall_max_epoch']}) | "
                 f"{_f(x['active_hours'], '.2f')} |")
    fb, fa = mean_sd([runs[s]["final"]["bce"] for s in SEEDS]), mean_sd([runs[s]["final"]["auc"] for s in SEEDS])
    ka, kb = mean_sd([runs[s]["kept"]["auc"] for s in SEEDS]), mean_sd([runs[s]["kept"]["bce"] for s in SEEDS])
    L += [f"| 5-seed mean ± SD | | {fb[0]:.5f} ± {fb[1]:.5f} | {fa[0]:.5f} ± {fa[1]:.5f} | | {ka[0]:.5f} ± {ka[1]:.5f} "
          f"| {kb[0]:.5f} ± {kb[1]:.5f} | {r3['mean_gain']:+.5f} | | |", ""]
    e022 = comp["E022"]
    e7, e8 = e022[SEEDS.index(7)]["issue"], e022[SEEDS.index(8)]["issue"]
    L += ["2. Rule 1, I003's issue metric per seed (the 120 per-epoch val evaluations and the 2,000-step running "
          "training BCE records of metrics.jsonl; a seed fails at a val AUC below 0.6 or a record at or above 0.68 "
          "after epoch 1, or at auc_fall_max 0.05 or more)"]
    L += [f"   seed {s}: " + _issue_line(runs[s]["issue"]) for s in SEEDS]
    L += [f"   failed: {r1['failed']} of 5" + (f" (seeds {', '.join(str(s) for s in r1['failed_seeds'])})"
                                                if r1["failed"] else ""),
          f"   RULE 1 -> {r1['verdict'].upper()}",
          f"   stated with it (E022's seeds 4-8, recomputed from their metrics.jsonl): failed in "
          f"{sum(r['issue']['fails'] for r in e022)} (seeds "
          + ", ".join(str(r["seed"]) for r in e022 if r["issue"]["fails"])
          + f"): seed 7 {'collapsed, ' if e7['collapsed'] else ''}auc_fall_max {e7['auc_fall_max']:.4f} at epoch "
          f"{e7['auc_fall_max_epoch']}; seed 8 {e8['auc_fall_max']:.4f} at epoch {e8['auc_fall_max_epoch']}. With 2 of "
          f"the configuration's 8 runs failing and 1 collapsing, five seeds without a failure occur with probability "
          f"{(6 / 8) ** 5:.2f} and without a collapse with {(7 / 8) ** 5:.2f} if BatchNorm did nothing.", ""]
    w = r2["paired"]
    L += [f"3. Rule 2, the primary metric against E022: the five-seed mean val AUC of the checkpoint rule 3 keeps (item "
          f"4: {chosen}, eval/{'val@ema1_best' if chosen == KEPT else 'val'}.json) against E022's at its registered "
          "checkpoint (ema1_best, seeds 4-8)",
          f"   E028 {r2['mean']:.5f} ± {r2['sd']:.5f} against E022's mean {r2['e022_mean']:.5f} minus one seed SD "
          f"{r2['e022_sd']:.5f}, {r2['threshold']:.5f}: at least that: {_yes(r2['passes'])}",
          f"   RULE 2 -> {r2['verdict'].upper()}",
          f"   beside it, not decisive: the paired difference by seed (E028 - E022): {_seeds_line(w['diffs'])}; "
          + _t(w, "mean") + f" -> \"{r2['beside']}\"", ""]
    c = r3["conditions"]
    L += ["4. Rule 3, the checkpoint kept (validation files only; candidates ema1_best and final)",
          f"   kept EMA - final weights, val AUC per seed: {_seeds_line(r3['gain'])}; every seed >= 0.001: "
          f"{_yes(c['every seed >= 0.001'])}; five-seed mean {r3['mean_gain']:+.5f} > 0.002: {_yes(c['mean > 0.002'])}",
          "   RULE 3 -> " + ("the kept EMA (checkpoint ema1_best)" if chosen == KEPT else
                             "the final weights (checkpoint final)"),
          "   optimism of the kept EMA's val AUC (raw maximum over 120 readouts - maximum of the quartic fit to epochs "
          "61-120, 0.01-epoch grid): "
          + ", ".join(f"s{s} {o['optimism']:+.6f} (fit max {o['fit_max']:.5f} at epoch {o['fit_max_epoch']:.2f})"
                      for s, o in res["optimism"].items()), ""]
    L += [f"5. I003 -> {res['i003'].upper()} (rule 1 {r1['verdict']}, rule 2 {r2['verdict']})", ""]
    L += ["6. Reported beside the rules, not decisive",
          "   a. Per seed, the live weights: peak val AUC (first epoch with the highest), final val AUC (epoch 120) and "
          "the decline between them"]
    for s in SEEDS:
        x = runs[s]["live"]
        L.append(f"   seed {s}: peak {x['peak_auc']:.5f} at epoch {x['peak_epoch']}, final {runs[s]['final']['auc']:.5f}, "
                 f"decline {x['decline']:+.5f}")
    L.append("   b. Per seed: EMA-1 and EMA-5 at epoch 120 (eval/val@ema1.json, val@ema5.json) and each EMA's best "
             "reading (summary.json ema.best)")
    for s in SEEDS:
        x = runs[s]
        b1, b5 = x["ema1_best_summary"], x["ema5"]["best"] or {}
        L.append(f"   seed {s}: EMA-1 at 120 {x['ema1']['final_auc']:.5f} / {x['ema1']['final_bce']:.5f}, EMA-5 at 120 "
                 f"{x['ema5']['final_auc']:.5f} / {x['ema5']['final_bce']:.5f} (val AUC / BCE); best EMA-1 "
                 f"{b1['auc']:.5f} / {b1['loss']:.5f} at epoch {b1['epoch']}, best EMA-5 {_f(b5.get('auc'))} / "
                 f"{_f(b5.get('loss'))} at epoch {b5.get('epoch', '-')}")
    if passes:
        L += ["   c. Checkpoint passes on the CPU (checkpoints/last.pt and ema1_best.pt; 500,000 validation rows; "
              "500,000 training rows from default_rng(20261213); eval mode, BatchNorm with its stored statistics)",
              "| seed | checkpoint | val BCE | val BCE recalibrated | train BCE | gap val - train | val AUC | train AUC | "
              "AUC gap train - val |", "|---|---|---|---|---|---|---|---|---|"]
        for s in SEEDS:
            for name in (FINAL, KEPT):
                p = passes["E028"][s][name]
                L.append(f"| {s} | {name} | {p['val_bce']:.5f} | {p['val_bce_isotonic']:.5f} | {p['train_bce']:.5f} | "
                         f"{p['gap']:+.5f} | {p['val_auc']:.5f} | {p['train_auc']:.5f} | {p['auc_gap']:+.5f} |")
        keys = ("val_bce", "val_bce_isotonic", "train_bce", "gap", "val_auc", "train_auc", "auc_gap")
        for name in (FINAL, KEPT):
            m = {k: float(np.mean([passes["E028"][s][name][k] for s in SEEDS])) for k in keys}
            L.append(f"| mean | {name} | {m['val_bce']:.5f} | {m['val_bce_isotonic']:.5f} | {m['train_bce']:.5f} | "
                     f"{m['gap']:+.5f} | {m['val_auc']:.5f} | {m['train_auc']:.5f} | {m['auc_gap']:+.5f} |")
        L += ["   d. Share of dead units per hidden layer (largest input to the SiLU below -10 on the first 20,000 "
              "validation rows; eval mode) and of units switched off by their BatchNorm gain (|gain| below 1e-3; E025, "
              "Results) at the final weights and the kept checkpoint (ema1_best), against E022's dead shares (E022 has "
              "no BatchNorm)",
              "| model | seed | checkpoint | dead L1 | dead L2 | dead L3 | dead L4 | dead L5 | gain off L1 | gain off L2 "
              "| gain off L3 | gain off L4 | gain off L5 |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        L += _dead_rows(passes, "E028") + _dead_rows(passes, "E022") + _dead_rows(passes, "E029")
    else:
        L.append("   c, d. Checkpoint passes (training BCE and gap, dead units, units off by their gain): not run "
                 "(--no-checkpoints, selftest or tests: run files only)")
    L.append(f"   e. Seed 7, the step-level record over steps {STEP_RANGE[0]:,}-{STEP_RANGE[1]:,} (diagnostics.jsonl, "
             "25-step windows read per step, probes every 250 steps), where E022's seed 7 collapsed on the same batches")
    if steps is None:
        L.append("      not read")
    else:
        L += _step_lines(steps.get("E028"), f"E028 seed 7 ({RUNS[DIAG_SEED]})")
        L += _step_lines(steps.get("E022"), f"E022 seed 7 (E023's replay, {E022_REPLAY_S7})")
    L.append("   f. Five-seed means (120 epochs) against E025's bed D (BatchNorm at weight decay 2e-2, seeds 1-3, 40 "
             "epochs; runs/i003-wd2e-2-bn/92e932d6a4-s1..s3), descriptive")
    for what, v in res["vs_bed_d"].items():
        spec = ".1f" if what == "live peak epoch" else ".5f"
        L.append(f"   {what}: E028 {v['e028'][0]:{spec}} ± {v['e028'][1]:{spec}}, bed D {v['bed_d'][0]:{spec}} ± "
                 f"{v['bed_d'][1]:{spec}}, difference {v['difference']:+{spec}}")
    L.append("")
    if e29 is not None:
        L += ["7. " + x if i == 0 else x for i, x in enumerate(report_e029(e29, e29_res, passes))] + [""]
    L += ["8. Next (E028, Test part): copy this output into the record's Results and commit it, with the user's "
          "approval, before any test command; then the one registered test evaluation:", f"   {test_command(chosen)}",
          "   E029 registers no test evaluation.",
          "", "Stated with every comparison against E022, E003, Table 1 or Suppl. Table 3 (E028, Disclosed with the "
          "result, verbatim):", f"  - {DISCLOSE_CHECKPOINT[chosen]}"] + [f"  - {x}" for x in DISCLOSE_OTHER]
    L.append("  Measured beside them: active hours per seed "
             + ", ".join(f"s{s} {_f(runs[s]['active_hours'], '.2f')}" for s in SEEDS) + ".")
    return "\n".join(L)


def no_verdict_report(root: Path, reasons: list[str], validation: bool) -> tuple[str, dict[str, Any]]:
    """E028 without a verdict: the reasons, test files that exist anyway (flagged), and in --validation E029 read
    against E022, descriptively."""
    L = ["NO VERDICT (E028, No verdict): " + "; ".join(reasons) + ". E028 has no verdict and no test evaluation; its "
         "evidence goes to I003 and the next step is decided anew."]
    found = [] if validation else [f"{RUNS[s]}: {p.name}" for s in SEEDS
                                   for p in sorted((root / "runs" / RUNS[s] / "eval").glob("test*"))]
    found += _folder_test_files(root, EXPERIMENT_E029)
    if found:
        L.append("FLAG: test files exist although no test evaluation is registered for this outcome: "
                 + ", ".join(found))
    out: dict[str, Any] = {"mode": "validation" if validation else "test", "no_verdict": reasons, "e029": None}
    if validation:
        e29 = load_e029(root)
        L.append("")
        if e29["status"] != "complete":
            L += report_e029(e29, None)
        else:
            try:
                comp = read_comparators(root)
            except ReadoutError as e:
                L += report_e029(e29, None) + [f"   E022's runs could not be read: {e}"]
            else:
                r = e029_descriptive(e29, comp)
                L += report_e029(e29, r)
                out["e029"] = {"status": e29["status"], "descriptive": r}
        if out["e029"] is None:
            out["e029"] = {"status": e29["status"], "message": e29.get("message")}
    return "\n".join(L), out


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


def _scores(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path) as z:
        return np.asarray(z["y"]), np.asarray(z["score"])


def load_test(root: Path) -> tuple[dict, dict, dict, dict]:
    """The validation inputs (rule 3 recomputed) and the chosen checkpoint's five test files, with the hygiene flags
    and the per-seed DeLong tests against E022. ReadoutError before anything is computed if a test file is missing,
    of the other checkpoint, or wrong."""
    from labmind.stats import auc_ci, delong_test

    inp = load_validation(root, for_test=True)
    res = validation_rules(inp)
    chosen = res["rule3"]["choice"]
    other = FINAL if chosen == KEPT else KEPT
    stem = {FINAL: "test", KEPT: f"test@{KEPT}"}
    dirs = {s: Path(inp["runs"][s]["dir"]) for s in SEEDS}
    wrong = [f"{RUNS[s]}/eval/{stem[other]}.json" for s in SEEDS
             if (dirs[s] / "eval" / f"{stem[other]}.json").is_file()]
    if wrong:
        raise ReadoutError(f"test files of the checkpoint rule 3 did not choose ({other}; rule 3 chose {chosen}): "
                           + ", ".join(wrong) + "; nothing was computed")
    missing = [RUNS[s] for s in SEEDS if not (dirs[s] / "eval" / f"{stem[chosen]}.json").is_file()]
    if missing:
        raise ReadoutError(f"eval/{stem[chosen]}.json missing for " + ", ".join(missing) + ": the registered test "
                           f"evaluation of all five runs at checkpoint {chosen} must come first (E028, Test part); "
                           "nothing was computed")
    flags: list[str] = list(inp["flags"])
    test: dict[int, dict] = {}
    scores: dict[int, tuple] = {}
    for s in SEEDS:
        t = _read_json(dirs[s] / "eval" / f"{stem[chosen]}.json")
        want_epoch = EPOCHS if chosen == FINAL else inp["runs"][s]["kept"]["epoch"]
        if (t.get("checkpoint"), t.get("epoch"), t.get("split", "test")) != (chosen, want_epoch, "test"):
            raise ReadoutError(f"{RUNS[s]}: eval/{stem[chosen]}.json is checkpoint {t.get('checkpoint')!r} at epoch "
                               f"{t.get('epoch')!r} (split {t.get('split')!r}), not {chosen} at epoch {want_epoch}")
        own = {f"{stem[chosen]}.json", f"{stem[chosen]}_scores.npz"}
        others = sorted(p.name for p in (dirs[s] / "eval").glob("test*") if p.name not in own)
        if others:
            flags.append(f"{RUNS[s]}: other test files ({', '.join(others)}); E028 registers none")
        if chosen == KEPT and t.get("bn_reestimate") != BN_REESTIMATE:
            flags.append(f"{RUNS[s]}: eval/{stem[chosen]}.json bn_reestimate is {t.get('bn_reestimate')!r}, not "
                         f"{BN_REESTIMATE}")
        sp = dirs[s] / "eval" / f"{stem[chosen]}_scores.npz"
        if sp.is_file():
            y, sc = _scores(sp)
            scores[s] = (y, sc)
            ci = auc_ci(y, sc)
            gaps = (ci["auc"] - t["auc"], ci["ci_low"] - t["auc_ci_low"], ci["ci_high"] - t["auc_ci_high"])
            if max(abs(g) for g in gaps) > 1e-9:
                flags.append(f"{RUNS[s]}: the DeLong AUC and CI recomputed from {sp.name} ({ci['auc']:.6f} "
                             f"[{ci['ci_low']:.6f}, {ci['ci_high']:.6f}]) differ from {stem[chosen]}.json")
            t = {**t, "delong": ci}
        else:
            flags.append(f"{RUNS[s]}: no eval/{sp.name}: the DeLong CI is the test file's, not recomputed, and the "
                         "paired DeLong test against E022 is not computed")
            t = {**t, "delong": {"auc": t["auc"], "se": t.get("auc_se"), "ci_low": t["auc_ci_low"],
                                 "ci_high": t["auc_ci_high"]}}
        test[s] = t
    rows = sorted({(test[s].get("n"), test[s].get("positive_fraction")) for s in SEEDS})
    if len(rows) != 1:
        flags.append(f"the five test files report different rows (n, positive fraction): {rows}")
    e022_rows = sorted({(r["test"]["n"], r["test"]["positive_fraction"]) for r in inp["comparators"]["E022"]})
    if rows != e022_rows:
        flags.append(f"E028's test rows (n, positive fraction) {rows} differ from E022's {e022_rows}")
    # Per seed, descriptive: DeLong's paired test of the two models' AUCs on the same test rows (E028 - E022)
    delong: dict[int, dict | None] = {}
    for r in inp["comparators"]["E022"]:
        s = r["seed"]
        p22 = Path(r["dir"]) / "eval" / f"test@{KEPT}_scores.npz"
        delong[s] = None
        if s not in scores:
            continue
        if not p22.is_file():
            flags.append(f"{r['run_id']}: no eval/{p22.name}: the paired DeLong test of seed {s} is not computed")
            continue
        y22, s22 = _scores(p22)
        y28, s28 = scores[s]
        if y22.shape != y28.shape or not np.array_equal(y22, y28):
            flags.append(f"seed {s}: the labels of E022's and E028's test scores differ (not the same test rows): the "
                         "paired DeLong test is not computed")
            continue
        dl = delong_test(y22, s22, s28)  # diff = AUC(E028) - AUC(E022)
        delong[s] = {**dl, "ci95": [dl["diff"] - Z975 * dl["se"], dl["diff"] + Z975 * dl["se"]]}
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
        flags.append(f"the ledger holds {len(tests)} test accesses, not the {expected} expected (E001 4, E003 5, E022 5, "
                     + ("E004 5, " if e004["complete"] else "") + "these 5)")
    allowed = {**{r: (E001_REASON, None) for r in E001_RUNS.values()},
               **{r: (E003_REASON, FINAL) for r in E003_RUNS.values()},
               **{r: (E004_REASON, FINAL) for r in E004_RUNS.values()},
               **{r: (E022_REASON, KEPT) for r in E022_RUNS.values()}}
    for _, e in tests:
        rid = e.get("run_id")
        if rid in RUNS.values():
            continue
        reason, ckpt = allowed.get(rid, ("", "-"))
        if norm(e.get("reason")) != norm(reason) or (ckpt is not None and e.get("checkpoint") != ckpt):
            flags.append(f"test access outside E001's 4, E003's 5, E022's 5, E004's 5 registered runs and these 5: {rid} "
                         f"at {e.get('at')} (checkpoint {e.get('checkpoint')}, reason {e.get('reason')!r})")
    for x in _folder_test_files(root, EXPERIMENT, skip=tuple(RUNS.values())):
        flags.append(f"{x}: test files in another run of the experiment's folder; E028 registers no test evaluation "
                     "of it")
    # The test history: the accesses before this evaluation's first one, in the ledger's order, then what came after
    first = min((i for i, e in tests if e.get("run_id") in RUNS.values()), default=None)
    groups_def = (("E001", E001_RUNS), ("E003", E003_RUNS), ("E004", E004_RUNS), ("E022", E022_RUNS))
    known = {r for _, runs in groups_def for r in runs.values()}

    def describe(entries: list[dict]) -> str:
        groups = [(k, [e for e in entries if e.get("run_id") in runs.values()]) for k, runs in groups_def]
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
            "e004": e004, "history": history, "delong": delong}
    return inp, res, test, info


def test_readout(inp: dict, res: dict, test: dict, info: dict) -> dict[str, Any]:
    chosen = res["rule3"]["choice"]
    e022 = {r["seed"]: r for r in inp["comparators"]["E022"]}
    per = []
    for s in SEEDS:
        t, v = test[s], inp["runs"][s][_part(chosen)]
        ci = t["delong"]
        dl = info["delong"].get(s)
        per.append({"seed": s, "run": RUNS[s], "epoch": t["epoch"], "test_auc": float(t["auc"]),
                    "ci95": [float(ci["ci_low"]), float(ci["ci_high"])], "val_auc": v["auc"],
                    "test_minus_val": float(t["auc"]) - v["auc"], "e022_test_auc": e022[s]["test"]["auc"],
                    "delong_vs_e022": None if dl is None else {k: dl[k] for k in ("diff", "se", "z", "p", "ci95")},
                    "active_hours": inp["runs"][s]["active_hours"]})
    aucs = [p["test_auc"] for p in per]
    pt = paired(aucs, [p["e022_test_auc"] for p in per])
    rule = {1: "Above E022 on test", -1: "below E022", 0: "no difference detectable with five seeds"}[direction(pt)]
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
    return {"checkpoint": chosen, "per_seed": per, "mean": m, "sd": sd, "test_rule": rule, "vs_e022": pt,
            "table1": t1, "suppl3": o, "binding": binding, "vs_e004": w4, "objective2": objective2,
            "test_minus_val": {"mean": float(tv.mean()), "sd": float(tv.std(ddof=1))}}


def report_test(inp: dict, res: dict, r: dict, info: dict) -> str:
    chosen = r["checkpoint"]
    L = [f"E028 registered test readout (checkpoint {chosen}, by rule 3 recomputed from the validation files: kept "
         f"EMA - final val AUC per seed " + ", ".join(f"{g:+.5f}" for g in res["rule3"]["gain"])
         + f", mean {res['rule3']['mean_gain']:+.5f})", ""]
    if info["flags"]:
        L += ["FLAGS (hygiene; the readout below is unchanged by them):"] + [f"  - {x}" for x in info["flags"]] + [""]
    L += [f"test-set accesses in the ledger: {info['ledger_test_accesses']} (registered: 19, or 24 with E004's "
          f"registered evaluation; expected here {info['expected_accesses']}); test rows (n, positive fraction): "
          f"{info['rows']}", "",
          "| seed | run | checkpoint epoch | test AUC [95% DeLong CI] | val AUC (same checkpoint) | test - val | E022 test "
          "AUC | E028 - E022, paired DeLong [95% CI], p | active hours |", "|---|---|---|---|---|---|---|---|---|"]
    for p in r["per_seed"]:
        dl = p["delong_vs_e022"]
        dls = "not computed" if dl is None else (f"{dl['diff']:+.4f} [{dl['ci95'][0]:+.4f}, {dl['ci95'][1]:+.4f}], "
                                                 f"p {dl['p']:.3g}")
        L.append(f"| {p['seed']} | {p['run']} | {p['epoch']} | {p['test_auc']:.4f} [{p['ci95'][0]:.4f}, "
                 f"{p['ci95'][1]:.4f}] | {p['val_auc']:.4f} | {p['test_minus_val']:+.4f} | {p['e022_test_auc']:.4f} | "
                 f"{dls} | {_f(p['active_hours'], '.2f')} |")
    tv = r["test_minus_val"]
    L += [f"| 5-seed mean ± SD | | | {r['mean']:.4f} ± {r['sd']:.4f} | | {tv['mean']:+.4f} ± {tv['sd']:.4f} | | | |", ""]
    w = r["vs_e022"]
    L += ["Test rule: the paired t-test by seed, two-sided, of the five test AUCs against E022's (seeds 4-8, their "
          "eval/test@ema1_best.json)",
          f"   per seed (E028 - E022): {_seeds_line(w['diffs'])}; " + _t(w, "mean paired difference"),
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
        L.append(f"E004's registered evaluation (the \"DN 6 layers\" measured by us, five seeds): E028 - E004 "
                 f"{w4['diff']:+.5f}, 95% CI [{w4['ci95'][0]:+.5f}, {w4['ci95'][1]:+.5f}]; t = {w4['t']:.2f}, df = "
                 f"{w4['df']:.2f}, two-sided p = {w4['p']:.3g}")
    else:
        L.append("E004's registered evaluation does not exist yet" + (" (incomplete: flagged)" if not e004["absent"]
                                                                       else "") + ".")
    L += [f"OBJECTIVE 2 (TASK.md) -> {r['objective2']}."]
    if not r["objective2"].startswith("not claimed"):
        L.append("   The claim needs the rigor review.")
    L += ["", "Disclosed with the result (E028 record, verbatim):", f"  - {DISCLOSE_CHECKPOINT[chosen]}"]
    L += [f"  - {x}" for x in DISCLOSE_OTHER]
    L += ["  Measured beside them: active hours per seed "
          + ", ".join(f"s{p['seed']} {_f(p['active_hours'], '.2f')}" for p in r["per_seed"]) + ".",
          f"  {info['history']}"]
    return "\n".join(L)


# ---------------------------------------------------------------- the registration
def registered_text(root: Path = ROOT) -> dict[str, Any]:
    """What the E028 record registers: its disclosures, the two reasons (by checkpoint), the test command's run ids,
    and the whole text with whitespace collapsed."""
    text = (root / RECORD).read_text()
    block = text.split(DISCLOSE_HEADER, 1)[1]
    items: list[list[str]] = []
    for line in block.splitlines():
        if line.startswith("  - "):
            items.append([line[4:].strip()])
        elif line.startswith("    ") and line.strip() and items:
            items[-1].append(line.strip())
        else:
            break
    reasons = {m.group(1): norm(m.group(2)) for m in re.finditer(r'--checkpoint (\w+)\s+--reason "(.*?)"', text, re.S)}
    cmd = re.search(r"`python -m higgs\.evaluate ((?:[\w.<>-]+/[\w.<>-]+\s+)+)--split test", text)
    return {"disclose": [norm(" ".join(i)) for i in items], "reasons": reasons, "flat": norm(text),
            "command_runs": cmd.group(1).split() if cmd else None}


def queue_check(root: Path = ROOT) -> list[str]:
    """queue/q013-i003-final.yaml against the run ids this script reads: E028's seeds 4-8 (seed 7 with the step-level
    diagnostics), then E029's seeds 4-8, one entry per run, each with its record and '(run id ...)' in its note, and
    the configuration hash of each entry's config and overrides. Returns the problems (none: [])."""
    from labmind.config import config_hash, load_config, load_yaml

    p = root / QUEUE
    if not p.is_file():
        return [f"{QUEUE} does not exist"]
    entries = (load_yaml(p) or {}).get("runs") or []
    want = [("E028", s) for s in SEEDS] + [("E029", s) for s in SEEDS]
    problems = [] if len(entries) == len(want) else [f"{len(entries)} entries, not {len(want)} (E028's seeds 4-8, then "
                                                     "E029's)"]
    for i, (e, (key, s)) in enumerate(zip(entries, want)):
        overrides = list(e.get("overrides") or [])
        want_over = DIAG_OVERRIDES if (key == "E028" and s == DIAG_SEED) else []
        got = (e.get("config"), e.get("seeds"), overrides, e.get("record"))
        if got != (CONFIGS[key], [s], want_over, RECORD_IDS[key]):
            problems.append(f"entry {i}: config, seeds, overrides, record {got}, not "
                            f"{(CONFIGS[key], [s], want_over, RECORD_IDS[key])}")
        if f"(run id {RUN_IDS[key][s]})" not in str(e.get("note", "")):
            problems.append(f"entry {i}: the note does not name the run id {RUN_IDS[key][s]}")
        try:
            h = config_hash(load_config(root / str(e.get("config")), overrides))
        except Exception as ex:  # noqa: BLE001 - a config that does not load
            problems.append(f"entry {i}: {e.get('config')} does not load: {ex}")
            continue
        if h != HASHES[key]:
            problems.append(f"entry {i}: the configuration hashes to {h}, not {HASHES[key]}")
    return problems


# ---------------------------------------------------------------- fake projects (selftest and tests; no result)
# E022's values, copied from its files (eval/val.json, eval/val@ema1_best.json, summary.json, eval/test@ema1_best.json)
# and its issue metric recomputed from its metrics.jsonl, so that fake projects reproduce the values the record states:
#   seed: (final val AUC, final val BCE, kept epoch, kept val AUC, kept val BCE, active seconds, test AUC,
#          (auc_fall_max, its epoch), collapsed)
FAKE_E022 = {
    4: (0.8876402841230361, 0.4217719375, 90, 0.8914969138234686, 0.41201728515625, 4744.0, 0.8916856763734788,
        (0.004714, 9), False),
    5: (0.8873940191997695, 0.42381672265625, 88, 0.8925105633046722, 0.41023352734375, 4574.5, 0.8926903071672977,
        (0.003996, 23), False),
    6: (0.8887801045669671, 0.42060837109375, 89, 0.8930155857606682, 0.40940258203125, 4641.7, 0.8933692126108268,
        (0.047563, 38), False),
    7: (0.8873335412288856, 0.41971978515625, 99, 0.8883896316791994, 0.4171946796875, 4716.9, 0.8886462215810249,
        (0.270957, 41), True),
    8: (0.8875847129751178, 0.42176730859375, 87, 0.8915335634821586, 0.4118685234375, 4706.4, 0.8921377238417667,
        (0.076021, 33), False),
}
# E025's bed D, from its files: seed: (live peak val AUC at epoch 30, final val AUC, final val BCE, active seconds)
FAKE_BED_D = {1: (0.8912443889496157, 0.8870677678960909, 0.42860407421875, 1756.2),
              2: (0.8911057470887469, 0.8863651821912824, 0.4316183515625, 1753.2),
              3: (0.8914879374605319, 0.8866920817593802, 0.43015841796875, 1741.8)}
FAKE_E003_TEST = [0.8809903688040712, 0.8863682104548303, 0.8834508996074268, 0.8836566872576418,
                  0.8835892268456516]
WEIGHT_MATRICES = [f"blocks.{i}.linear.weight" for i in range(5)] + ["out.weight"]
_NPZ: dict[str, bytes] = {}
_CONFIG: dict[str, Any] = {}
_ABSENT = object()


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
    if isinstance(obj, bytes):
        path.write_bytes(obj)
    else:
        path.write_text(json.dumps(obj))


def _jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def _set(cfg: dict, dotted: str, value: Any) -> None:
    *path, last = dotted.split(".")
    cur = cfg
    for p in path:
        cur = cur.setdefault(p, {})
    if value is _ABSENT:
        cur.pop(last, None)
    else:
        cur[last] = value


def _config(key: str, seed: int, changes: dict | None = None, diag: bool | None = None) -> dict:
    from labmind.config import load_config

    if key not in _CONFIG:
        _CONFIG[key] = load_config(ROOT / CONFIGS[key])
    cfg = copy.deepcopy(_CONFIG[key])
    cfg["seed"] = seed
    if (key == "E028" and seed == DIAG_SEED) if diag is None else diag:
        for dotted, value in DIAG.items():
            _set(cfg, dotted, value)
    for dotted, value in (changes or {}).items():
        _set(cfg, dotted, value)
    return cfg


def _train_records(epochs: int, high: dict[int, float] | None = None) -> list[dict]:
    """Four 'train' records per epoch (0-based), at global steps epoch * 9765 + 2000, 4000, 6000, 8000; BCE 0.40
    except high {step: BCE}."""
    out = []
    for e in range(epochs):
        for k in (2000, 4000, 6000, 8000):
            step = e * 9765 + k
            out.append({"kind": "train", "epoch": e, "step": step, "loss": (high or {}).get(step, 0.40),
                        "lr": 4e-3, "momentum": 0.9, "samples_per_s": 200000})
    return out


def fake_run(runs_dir: Path, seed: int, bce: float, auc: float, gain: float, *, key: str = "E028",
             ema_peak: int = 86, ema_d_auc: float = 0.0050, ema_d_bce: float = 0.0120, live_peak: int = 100,
             live_d_auc: float = 0.0040, live_d_bce: float = 0.0060, state: str = "completed", fail: str | None = None,
             cfg: dict | None = None, diag: bool | None = None, active: float | None = None,
             test: dict | None = None, run_hash: str | None = None) -> Path:
    """An E028 (or E029) run directory with the files the readout reads. The final weights give (bce, auc) at epoch
    120 after a live peak at epoch live_peak (live_d_*); the 1-epoch EMA peaks at epoch ema_peak at auc + gain and
    declines to epoch 120 by ema_d_auc and ema_d_bce. fail: 'fall' (the live val AUC falls by 0.06 at epoch 60 and
    recovers), 'collapse' (val AUC 0.52 at epochs 41-43, training BCE 0.6931 in epochs 41-43), 'train' (one training
    record of 0.68 in epoch 2, nothing else), or 'epoch1' (val AUC 0.55 at epoch 1 and a training record of 0.69 in
    epoch 1: neither counts). test: {'checkpoint', 'auc'} writes that checkpoint's test file and scores."""
    from labmind.config import dump_yaml

    d = runs_dir / EXPERIMENTS[key] / f"{run_hash or HASHES[key]}-s{seed}"
    (d / "eval").mkdir(parents=True)
    (d / "status.json").write_text(json.dumps({"state": state}))
    if state != "completed":
        return d
    P, A, low = ema_peak, auc + gain, bce - 0.0100

    def ema_auc(e: int) -> float:
        return A - 0.03 * ((P - e) / (P - 1)) ** 2 if e <= P else A - ema_d_auc * ((e - P) / (EPOCHS - P)) ** 2

    def ema_bce(e: int) -> float:
        return low + 0.05 * ((P - e) / (P - 1)) ** 2 if e <= P else low + ema_d_bce * ((e - P) / (EPOCHS - P)) ** 2

    def live(e: int) -> tuple[float, float]:
        if e == EPOCHS:
            return bce, auc
        Q = live_peak
        if e <= Q:
            return (bce - live_d_bce + 0.06 * ((Q - e) / (Q - 1)) ** 2,
                    auc + live_d_auc - 0.04 * ((Q - e) / (Q - 1)) ** 2)
        t = (e - Q) / (EPOCHS - Q)
        return bce - live_d_bce * (1 - t), auc + live_d_auc * (1 - t)

    curve = {e: live(e) for e in range(1, EPOCHS + 1)}
    high: dict[int, float] = {}
    if fail == "fall":
        curve[60] = (curve[60][0] + 0.02, curve[59][1] - 0.06)
    elif fail == "collapse":
        for e in (41, 42, 43):
            curve[e] = (0.6931, 0.52)
        high = {(e - 1) * 9765 + k: 0.6931 for e in (41, 42, 43) for k in (2000, 4000, 6000, 8000)}
    elif fail == "train":
        high = {1 * 9765 + 4000: 0.68}
    elif fail == "epoch1":
        curve[1] = (0.6930, 0.55)
        high = {0 * 9765 + 2000: 0.69}
    lines = []
    tr = _train_records(EPOCHS, high)
    st = auc_fall_new()
    for e in range(1, EPOCHS + 1):
        lb, la = curve[e]
        lines += tr[4 * (e - 1):4 * e]
        lines.append({"kind": "eval", "split": "val", "epoch": e, "step": e * 9765, "loss": lb, "auc": la,
                      "objective": lb, "lr": 4e-3, "momentum": 0.9, **auc_fall_update(st, e, la),
                      "auc_ema1": ema_auc(e), "loss_ema1": ema_bce(e), "auc_ema5": ema_auc(e) - 0.0003,
                      "loss_ema5": ema_bce(e) + 0.0003})
    _jsonl(d / "metrics.jsonl", lines)
    dump_yaml(_config(key, seed, cfg, diag), d / "config.yaml")
    rec = {"n": N_VAL, "positive_fraction": 0.5, "auc_se": 0.00046}
    bn = dict(BN_REESTIMATE)
    files = {
        "eval/val.json": {**rec, "auc": auc, "loss": bce, "checkpoint": FINAL, "epoch": EPOCHS},
        "eval/val@ema1.json": {**rec, "auc": ema_auc(EPOCHS), "loss": ema_bce(EPOCHS), "checkpoint": "ema1",
                               "epoch": EPOCHS, "bn_reestimate": bn},
        "eval/val@ema5.json": {**rec, "auc": ema_auc(EPOCHS) - 0.0003, "loss": ema_bce(EPOCHS) + 0.0003,
                               "checkpoint": "ema5", "epoch": EPOCHS, "bn_reestimate": bn},
        "eval/val@ema1_best.json": {**rec, "auc": ema_auc(P), "loss": ema_bce(P), "checkpoint": KEPT, "epoch": P,
                                    "bn_reestimate": bn},
        "summary.json": {"epochs_completed": EPOCHS, "state": "completed", "stop_reason": "early_stopping",
                         "active_seconds": active if active is not None else 5600.0 + 10.0 * seed,
                         "auc_fall_max": st["max"], "auc_fall_max_epoch": st["max_epoch"],
                         "ema": {"windows_epochs": [1.0, 5.0], "final": {}, "bn_reestimate": bn,
                                 "best": {"ema1": {"epoch": P, "auc": ema_auc(P), "loss": ema_bce(P)},
                                          "ema5": {"epoch": P, "auc": ema_auc(P) - 0.0003,
                                                   "loss": ema_bce(P) + 0.0003}}}},
    }
    for rel, obj in files.items():
        _write(d / rel, obj)
    for rel in ("eval/val_scores.npz", "eval/val@ema1_best_scores.npz"):
        (d / rel).write_bytes(_npz_bytes("pair"))
    if test:
        write_test(d, test["checkpoint"], test["auc"], P)
    return d


def write_test(d: Path, checkpoint: str, auc: float, kept_epoch: int, bn: bool = True) -> float:
    """A test file and its scores as higgs.evaluate writes them (AUC and DeLong CI from labmind.stats.auc_ci; the
    kept EMA's file carries bn_reestimate, copied from its checkpoint)."""
    from labmind.stats import auc_ci

    y, s = exact_auc_scores(auc)
    ci = auc_ci(y, s)
    stem = "test" if checkpoint == FINAL else f"test@{checkpoint}"
    epoch = EPOCHS if checkpoint == FINAL else kept_epoch
    rec = {"auc": ci["auc"], "auc_se": ci["se"], "auc_ci_low": ci["ci_low"], "auc_ci_high": ci["ci_high"],
           "n": len(y), "positive_fraction": float(y.mean()), "checkpoint": checkpoint, "epoch": epoch, "split": "test"}
    if checkpoint != FINAL and bn:
        rec["bn_reestimate"] = dict(BN_REESTIMATE)
    _write(d / "eval" / f"{stem}.json", rec)
    buf = io.BytesIO()
    np.savez_compressed(buf, y=y, score=s)
    (d / "eval" / f"{stem}_scores.npz").write_bytes(buf.getvalue())
    return ci["auc"]


def fake_comparators(root: Path) -> None:
    """E022's five runs (with their registered test files) and bed D's three, at their recorded values."""
    for s, (fa, fb, ke, ka, kb, active, ta, (fall, fall_epoch), collapsed) in FAKE_E022.items():
        d = root / "runs" / E022_RUNS[s]
        base = {e: fa - 0.03 * ((EPOCHS - e) / (EPOCHS - 1)) ** 2 for e in range(1, EPOCHS + 1)}
        base[fall_epoch] = base[fall_epoch - 1] - fall
        high = {40 * 9765 + 2000 + 2000 * k: 0.6931 for k in range(6)} if collapsed else {}
        tr = _train_records(EPOCHS)
        for r in tr:
            r["loss"] = high.get(r["step"], r["loss"])
        lines = []
        for e in range(1, EPOCHS + 1):
            lines += tr[4 * (e - 1):4 * e]
            lines.append({"kind": "eval", "split": "val", "epoch": e, "step": e * 9765, "loss": fb, "auc": base[e],
                          "lr": 4e-3, "auc_ema1": ka - 0.001, "loss_ema1": kb + 0.001})
        _jsonl(d / "metrics.jsonl", lines)
        _write(d / "summary.json", {"epochs_completed": EPOCHS, "state": "completed", "active_seconds": active})
        _write(d / "status.json", {"state": "completed", "epoch": EPOCHS})
        _write(d / "eval" / "val.json", {"n": N_VAL, "auc": fa, "loss": fb, "checkpoint": FINAL, "epoch": EPOCHS})
        _write(d / "eval" / "val@ema1_best.json", {"n": N_VAL, "auc": ka, "loss": kb, "checkpoint": KEPT,
                                                   "epoch": ke})
        write_test(d, KEPT, ta, ke, bn=False)
    for s, (pa, fa, fb, active) in FAKE_BED_D.items():
        d = root / "runs" / BED_D_RUNS[s]
        aucs = {e: pa - 0.02 * ((30 - e) / 29) ** 2 if e <= 30 else pa - (pa - fa) * (e - 30) / 10
                for e in range(1, BED_D_EPOCHS + 1)}
        aucs[BED_D_EPOCHS] = fa
        tr = _train_records(BED_D_EPOCHS)
        lines = []
        for e in range(1, BED_D_EPOCHS + 1):
            lines += tr[4 * (e - 1):4 * e]
            lines.append({"kind": "eval", "split": "val", "epoch": e, "step": e * 9765, "loss": fb, "auc": aucs[e],
                          "lr": 4e-3})
        _jsonl(d / "metrics.jsonl", lines)
        _write(d / "summary.json", {"epochs_completed": BED_D_EPOCHS, "state": "completed", "active_seconds": active})
        _write(d / "status.json", {"state": "completed", "epoch": BED_D_EPOCHS})
        _write(d / "eval" / "val.json", {"n": N_VAL, "auc": fa, "loss": fb, "checkpoint": FINAL,
                                         "epoch": BED_D_EPOCHS})


def fake_diagnostics(path: Path, *, first: int = 388_701, last: int = 392_700, loss: dict | None = None,
                     rms: dict | None = None, resume: tuple[int, int] | None = None) -> None:
    """A diagnostics.jsonl with 25-step windows ending at the multiples of 25 from first + 24 to last and probes every
    250 steps: batch BCE 0.40 and update RMS 0.5 at every step, except loss {step: BCE} and rms {step: (weight matrix,
    RMS)}. resume (from_step, upto): windows and probes from from_step + 1 to upto are first written with batch BCE
    0.95, RMS 9.0 and every unit dead, then a resume record at from_step, then the regular ones again (rewound)."""
    lines = [{"kind": "start", "t": 0.0, "step": first - 1, "window_steps": 25, "probe_every_steps": 250,
              "probe_rows": PROBE_ROWS, "optimizer": "adamw",
              "params": [p for n in WEIGHT_MATRICES for p in (n, n.replace("weight", "bias"))],
              "weight_matrices": WEIGHT_MATRICES}]

    def window(end: int, bad: bool) -> dict:
        steps = range(end - 24, end + 1)
        ls = [0.95 if bad else (loss or {}).get(s, 0.40) for s in steps]
        ur = {n: [9.0 if bad else ((rms or {})[s][1] if (rms or {}).get(s, ("",))[0] == n else 0.5) for s in steps]
              for n in WEIGHT_MATRICES}
        return {"kind": "window", "t": 0.0, "step": end, "epoch": (end - 1) // 9765, "n_steps": 25, "lr": 1e-3,
                "loss_mean": sum(ls) / 25, "loss_max": max(ls), "loss_steps": ls,
                "grad_norm_max": {n: 1.0 for n in WEIGHT_MATRICES}, "update_rms_max": {n: max(v) for n, v in ur.items()},
                "update_rms_steps": ur, "global_grad_norm_max": 50.0 if bad else 2.0}

    def probe(step: int, bad: bool) -> dict:
        return {"kind": "probe", "t": 0.0, "step": step, "rows": PROBE_ROWS,
                "layers": [{"layer": i, "dead": 1.0 if bad else 0.002 * i, "max_below_0": 0.0, "pre_median": 0.1,
                            "bias_median": 0.0, "bias_below_m10": 0.0} for i in range(1, 6)],
                "logit_sd": 0.0 if bad else 1.5, "sqrt_vhat_below_1e-8": {n: 0.0 for n in WEIGHT_MATRICES}}

    def emit(ends, bad: bool) -> None:
        for end in ends:
            lines.append(window(end, bad))
            if end % 250 == 0:
                lines.append(probe(end, bad))

    ends = list(range(-(-(first + 24) // 25) * 25, last + 1, 25))
    if resume:
        cut, upto = resume
        emit([e for e in ends if e <= cut], False)
        emit([e for e in ends if cut < e <= upto], True)
        lines.append({"kind": "resume", "t": 0.0, "from_step": cut})
        emit([e for e in ends if e > cut], False)
    else:
        emit(ends, False)
    _jsonl(path, lines)


def ledger_entry(run_id: str, checkpoint: str, reason: str, auc: float, at: str = "fake") -> dict:
    return {"at": at, "run_id": run_id, "split": "test", "checkpoint": checkpoint, "reason": reason,
            "metrics": {"auc": auc}}


def fake_project(root: Path, runs: dict[int, dict], *, e029: dict[int, dict] | None = None, test: dict | None = None,
                 e004: str | None = None, extra_before: list[dict] | None = None,
                 extra_ledger: list[dict] | None = None, diagnostics: bool = True) -> Path:
    """A project with E028's five runs (fake_run's keyword arguments per seed), E029's five if e029 is given, the
    comparator runs, seed 7's diagnostics and E022's replay of it (diagnostics), and a test ledger holding E001's 4,
    E003's 5 and E022's 5 accesses. test: {'checkpoint', 'aucs'} adds E028's five test files and their ledger entries
    with that branch's reason; e004: 'before' or 'after' adds E004's registered evaluation; extra_before and
    extra_ledger: more ledger entries before E004's and E028's, and at the end."""
    fake_comparators(root)
    aucs = {}
    for s in SEEDS:
        spec = dict(runs[s])
        d = fake_run(root / "runs", s, **spec)
        if test and spec.get("state", "completed") == "completed":
            aucs[s] = write_test(d, test["checkpoint"], test["aucs"][SEEDS.index(s)], spec.get("ema_peak", 86))
    for s, spec in (e029 or {}).items():
        fake_run(root / "runs", s, key="E029", **spec)
    if diagnostics:
        d7 = root / "runs" / RUNS[DIAG_SEED]
        if d7.is_dir() and runs[DIAG_SEED].get("state", "completed") == "completed":
            fake_diagnostics(d7 / "diagnostics.jsonl", resume=(390_000, 390_500))
        fake_diagnostics(root / "runs" / E022_REPLAY_S7 / "diagnostics.jsonl",
                         loss={s: 0.6931 for s in range(392_590, 392_601)},
                         rms={392_580: ("blocks.0.linear.weight", 3.0)})
    entries = [ledger_entry(E001_RUNS[s], c, E001_REASON, 0.86) for s in (1, 2) for c in (FINAL, "es_trigger")]
    entries += [ledger_entry(r, FINAL, E003_REASON, a) for r, a in zip(E003_RUNS.values(), FAKE_E003_TEST)]
    entries += [ledger_entry(E022_RUNS[s], KEPT, E022_REASON,
                             _read_json(root / "runs" / E022_RUNS[s] / "eval" / f"test@{KEPT}.json")["auc"])
                for s in SEEDS]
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
    _jsonl(root / "memory" / "experiments" / "test_ledger.jsonl", entries)
    return root


def edit_json(path: Path, **changes) -> None:
    """Changes to the top level of a JSON file (_ABSENT removes a key)."""
    obj = _read_json(path)
    for k, v in changes.items():
        if v is _ABSENT:
            obj.pop(k, None)
        else:
            obj[k] = v
    path.write_text(json.dumps(obj))


def edit_jsonl(path: Path, fn) -> None:
    """fn(record) -> record or None (drop it), for every record of a .jsonl file."""
    rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    path.write_text("".join(json.dumps(r) + "\n" for r in (fn(r) for r in rows) if r is not None))


def edit_config(path: Path, changes: dict) -> None:
    from labmind.config import dump_yaml, load_yaml

    cfg = load_yaml(path)
    for dotted, value in changes.items():
        _set(cfg, dotted, value)
    dump_yaml(cfg, path)


# The fake E028 and E029 runs of the selftest and the tests: made-up round numbers, not results.
#   KEEP: rule 1 supported, rule 3 keeps the EMA (gains 0.0045), rule 2 passes (kept mean 0.8943), beside it "higher"
#   KEEP_FINAL: as KEEP but gains of 0.0015 (every seed >= 0.001, mean not above 0.002): the final weights (mean 0.8898)
#   E029_HIGHER: E029 above KEEP by 0.0014-0.0016 at the kept EMA: "4e-2 higher on validation", supported
KEEP = {s: {"bce": 0.4200 + 0.0010 * i, "auc": 0.8890 + 0.0004 * i, "gain": 0.0045, "ema_peak": 84 + i}
        for i, s in enumerate(SEEDS)}
KEEP_FINAL = {s: {**v, "gain": 0.0015} for s, v in KEEP.items()}
E029_HIGHER = {s: {**v, "auc": v["auc"] + 0.0015 + 0.0001 * (i % 2 - 0.5)} for i, (s, v) in enumerate(KEEP.items())}


# ---------------------------------------------------------------- self-test (synthetic numbers only)
def selftest() -> int:
    from labmind.stats import student_t_sf, welch_test

    torch_before = "torch" in sys.modules
    ok = True
    n_checks = 0

    def check(cond: bool, what: str) -> None:
        nonlocal ok, n_checks
        ok &= bool(cond)
        n_checks += 1
        print(f"  [{'ok' if cond else 'FAIL'}] {what}")

    def raises(fn, kind, needle: str, what: str) -> None:
        try:
            fn()
            check(False, f"{what}: nothing raised")
        except kind as e:
            check(needle in str(e), f"{what}: {e}")

    print("selftest: made-up numbers in temporary directories (E022 and bed D at their recorded values); no run "
          "directory of the project is read")
    # 1. the statistics against scipy and labmind
    for a, b in (([0.8950, 0.8940, 0.8961, 0.8932, 0.8955], [0.8917, 0.8927, 0.8934, 0.8886, 0.8921]),
                 ([0.8890, 0.8901, 0.8885, 0.8899, 0.8893], [0.8917, 0.8927, 0.8934, 0.8886, 0.8921])):
        pt, sp = paired(a, b), stats.ttest_rel(a, b)
        ci = sp.confidence_interval(0.95)
        check(abs(pt["t"] - sp.statistic) < 1e-9 and abs(pt["p"] - sp.pvalue) < 1e-9 and pt["df"] == sp.df == 4
              and abs(pt["ci95"][0] - ci.low) < 1e-12 and abs(pt["ci95"][1] - ci.high) < 1e-12
              and abs(pt["p"] - 2 * student_t_sf(abs(pt["t"]), 4)) < 1e-6,
              f"paired t (df 4), p and 95% CI equal scipy's ttest_rel (p also labmind): t {pt['t']:.2f}, "
              f"p {pt['p']:.3g}")
    a, b = [0.8950, 0.8940, 0.8961, 0.8932, 0.8955], list(FAKE_E003_TEST)
    w, sp = welch(a, b), stats.ttest_ind(a, b, equal_var=False)
    ci = sp.confidence_interval(0.95)
    lm = welch_test(float(np.mean(b)), float(np.std(b, ddof=1)), len(b), float(np.mean(a)), float(np.std(a, ddof=1)),
                    len(a))
    check(abs(w["t"] - sp.statistic) < 1e-9 and abs(w["p"] - sp.pvalue) < 1e-9 and abs(w["df"] - sp.df) < 1e-9
          and abs(w["ci95"][0] - ci.low) < 1e-12 and abs(w["ci95"][1] - ci.high) < 1e-12
          and abs(w["diff"] - lm["diff"]) < 1e-12 and abs(w["p"] - lm["p"]) < 1e-6,
          f"Welch t/df/p/95% CI equal scipy and labmind: t {w['t']:.2f}, p {w['p']:.3g}")
    vals = [0.8950, 0.8940, 0.8961, 0.8932, 0.8955]
    t1 = welch_from_stats(float(np.mean(vals)), float(np.std(vals, ddof=1)), 5, *TABLE1)
    sp = stats.ttest_ind_from_stats(float(np.mean(vals)), float(np.std(vals, ddof=1)), 5, *TABLE1, equal_var=False)
    check(abs(t1["t"] - sp.statistic) < 1e-9 and abs(t1["p"] - sp.pvalue) < 1e-9,
          f"Table 1 Welch from the published 0.885 ± 0.002 (n 5) equals scipy: t {t1['t']:.2f}, p {t1['p']:.3g}")
    for v in (vals, [0.8920, 0.8935, 0.8941, 0.8928, 0.8925], [0.8880, 0.8890, 0.8901, 0.8885, 0.8879]):
        o, sp = one_sample(v, SUPPL3), stats.ttest_1samp(v, SUPPL3)
        ci = sp.confidence_interval(0.95)
        check(abs(o["t"] - sp.statistic) < 1e-9 and abs(o["p"] - sp.pvalue) < 1e-9
              and abs(o["ci95"][0] - (ci.low - SUPPL3)) < 1e-12 and abs(o["ci95"][1] - (ci.high - SUPPL3)) < 1e-12,
              f"one-sample t against 0.893 equals scipy: mean {o['mean']:.4f}, p {o['p']:.3g}, wording "
              f"'{ {1: 'above 0.893', -1: 'below 0.893', 0: 'not distinguishable from 0.893'}[direction(o)]}'")
    # 2. the rules on numbers
    ep = list(range(1, 11))
    flat = [0.88] * 10
    tr_e, tr_s, tr_l = list(range(10)), [e * 9765 + 2000 for e in range(10)], [0.40] * 10
    cases = [  # (val AUC, train BCE, fails, collapsed, what)
        (flat, tr_l, False, False, "flat"),
        ([0.88] * 4 + [0.5999] + [0.88] * 5, tr_l, True, True, "val AUC 0.5999 at epoch 5 (fall 0.28)"),
        ([0.75] + [0.70] + [0.70] * 8, tr_l, True, False, "a fall of 0.75 - 0.70 >= 0.05 (no AUC below 0.6)"),
        ([0.75] + [0.7001] + [0.7001] * 8, tr_l, False, False, "a fall of 0.0499"),
        ([0.55] + [0.88] * 9, tr_l, False, False, "val AUC 0.55 at epoch 1 (not after epoch 1)"),
        ([0.6] + [0.6] * 9, tr_l, False, False, "val AUC exactly 0.6 (not below)"),
        (flat, [0.69] + [0.40] * 9, False, False, "training BCE 0.69 in 0-based epoch 0 (the first epoch)"),
        (flat, [0.40, 0.68] + [0.40] * 8, True, True, "training BCE exactly 0.68 in 0-based epoch 1 (at or above)"),
        (flat, [0.40, 0.6799] + [0.40] * 8, False, False, "training BCE 0.6799 in 0-based epoch 1")]
    bad = []
    for auc, tl, fails, collapsed, what in cases:
        im = issue_metric(ep, auc, tr_e, tr_s, tl)
        if (im["fails"], im["collapsed"]) != (fails, collapsed):
            bad.append(f"{what}: fails {im['fails']}, collapsed {im['collapsed']}")
    im = issue_metric(ep, [0.80, 0.70, 0.80, 0.70, 0.80, 0.80, 0.80, 0.80, 0.80, 0.80], tr_e, tr_s, tr_l)
    if (im["auc_fall_max_epoch"], round(im["auc_fall_max"], 12)) != (2, 0.1):
        bad.append(f"tied falls: epoch {im['auc_fall_max_epoch']} (the first pair's later epoch, 2)")
    check(not bad, f"rule 1 per seed on {len(cases) + 1} cases: below 0.6 and after epoch 1 exclude their bounds, "
                   "'at or above 0.68' and '0.05 or more' include them, tied falls keep the first"
          + (f"; wrong: {bad}" if bad else ""))
    check([rule1(f)["verdict"] for f in ([False] * 5, [True] + [False] * 4, [True, True] + [False] * 3, [True] * 5)]
          == ["supported", "inconclusive", "refuted", "refuted"],
          "rule 1: none fails -> supported, 1 -> inconclusive, 2 or more -> refuted")
    e022_kept = [FAKE_E022[s][3] for s in SEEDS]
    thr = float(np.mean(e022_kept) - np.std(e022_kept, ddof=1))
    at = next((t for t in (thr, float(np.nextafter(thr, 0.0)), float(np.nextafter(thr, 1.0)))
               if mean_sd([t] * 5)[0] == thr), None)  # five AUCs whose mean is the threshold exactly
    r_at = rule2([at] * 5, e022_kept) if at is not None else {"passes": False}
    r_below = rule2([float(np.nextafter(at, 0.0)) if at is not None else thr] * 5, e022_kept)
    words = [rule2([x + d for x in e022_kept], e022_kept)["beside"]
             for d in (0.0, 0.002)] + [rule2([x - 0.002 + 0.0003 * (i % 2) for i, x in enumerate(e022_kept)],
                                             e022_kept)["beside"]]
    check(r_at["passes"] and not r_below["passes"] and f"{thr:.5f}" == "0.88959"
          and words[1] == VAL_WORDS[1] and words[2] == VAL_WORDS[-1],
          f"rule 2: the threshold {thr:.5f} is E022's mean minus one SD and 'at least' includes it; beside it "
          f"'{words[1]}' (interval above 0), '{words[2]}' (below 0)")
    one_up = rule2([x + (0.004 if i == 0 else -0.0005) for i, x in enumerate(e022_kept)], e022_kept)
    check(one_up["beside"] == VAL_WORDS[0] and one_up["paired"]["ci95"][0] < 0 < one_up["paired"]["ci95"][1],
          f"rule 2 beside it: an interval containing 0 -> '{one_up['beside']}'")
    z = [0.0] * 5
    check(rule3([0.001] * 5, z)["choice"] == FINAL and rule3([0.0021] * 5, z)["choice"] == KEPT
          and rule3([0.002] * 5, z)["choice"] == FINAL and rule3([0.0009] + [0.004] * 4, z)["choice"] == FINAL
          and rule3([0.001] + [0.003] * 4, z)["choice"] == KEPT,
          "rule 3: 'at least 0.001' in every seed includes 0.001; 'more than 0.002' on the mean excludes 0.002")
    check([i003_status(a, b) for a, b in (("supported", True), ("inconclusive", True), ("refuted", True),
                                         ("supported", False), ("inconclusive", False))] ==
          ["resolved for its final configuration", "mitigated", I003_NEXT, I003_NEXT, I003_NEXT],
          "I003: resolved (rules 1 and 2 pass), mitigated (rule 1 inconclusive, rule 2 passes), otherwise step 4")
    check([e029_verdict(a, E029_WORDS[b]) for a, b in (("supported", 1), ("supported", 0), ("inconclusive", 1),
                                                       ("refuted", 1), ("supported", -1), ("inconclusive", 0))] ==
          ["supported", "inconclusive", "inconclusive", "refuted", "refuted", "inconclusive"],
          "E029: supported (rule 1 supported, 4e-2 higher), refuted (rule 1 refuted or 4e-2 lower), else inconclusive")
    epa = np.arange(1, EPOCHS + 1)
    quartic = 0.89 - 1e-9 * (epa - 90.0) ** 4 - 1e-6 * (epa - 90.0) ** 2
    o = optimism(epa, quartic)
    ob = optimism(epa, quartic + np.where(epa == 90, 0.0005, 0.0))
    check(abs(o["optimism"]) < 1e-9 and abs(o["fit_max_epoch"] - 90.0) < 1e-9 and o["points"] == 60
          and 0.0004 < ob["optimism"] < 0.0005,
          f"optimism: an exactly quartic curve {o['optimism']:+.1e}; a one-epoch spike of +0.0005 {ob['optimism']:+.5f}")
    # 3. the validation readout on complete fake projects: both branches of rule 3, E029 beside E028
    printed: dict[str, str] = {}
    for name, runs, want, e29 in (("EMA kept", KEEP, KEPT, E029_HIGHER), ("final kept", KEEP_FINAL, FINAL, None)):
        with tempfile.TemporaryDirectory() as td:
            root = fake_project(Path(td), runs, e029=e29)
            inp = load_validation(root)
            res = validation_rules(inp)
            e = load_e029(root)
            er = e029_rules(e, inp["runs"], res["checkpoint"]) if e["status"] == "complete" else None
            steps = seed7_record(inp)
            check(res["rule3"]["choice"] == want and not inp["flags"] and res["rule1"]["verdict"] == "supported"
                  and res["rule2"]["passes"] and res["i003"] == "resolved for its final configuration"
                  and res["rule2"]["beside"] == (VAL_WORDS[1] if want == KEPT else VAL_WORDS[0]),
                  f"{name}: rule 3 keeps {res['rule3']['choice']}; rule 1 {res['rule1']['verdict']}, rule 2 "
                  f"{res['rule2']['verdict']} (mean {res['rule2']['mean']:.5f} >= {res['rule2']['threshold']:.5f}; "
                  f"'{res['rule2']['beside']}'), I003 {res['i003']}")
            if e29:
                check(er is not None and er["verdict"] == "supported" and er["rule2"]["wording"] == E029_WORDS[1]
                      and er["rule3"]["choice"] == KEPT,
                      f"{name}: E029 complete, rule 3 keeps {er and er['rule3']['choice']}, rule 2 "
                      f"'{er and er['rule2']['wording']}' -> {er and er['verdict']}")
            else:
                check(e["status"] == "absent", f"{name}: E029 without runs is '{e['status']}'")
            printed[want] = report_validation(inp, res, e, er, None, steps)
            check(test_command(want) in printed[want] and DISCLOSE_CHECKPOINT[want] in printed[want]
                  and DISCLOSE_CHECKPOINT[FINAL if want == KEPT else KEPT] not in printed[want]
                  and all(x in printed[want] for x in DISCLOSE_OTHER),
                  f"{name}: the report gives the registered command and only this branch's checkpoint sentence")
    # seed 7's step-level record: the range, the rewinds, E022's replay
    with tempfile.TemporaryDirectory() as td:
        root = fake_project(Path(td), KEEP)
        steps = seed7_record(load_validation(root))
        m, r = steps["E028"], steps["E022"]
        check(m["steps"] == r["steps"] == 3765 and (m["first_step"], m["last_step"]) == STEP_RANGE
              and m["loss_ge_068"] == 0 and m["spike_steps"] == 0 and abs(m["loss_max"] - 0.40) < 1e-12
              and m["global_grad_norm_max"] == 2.0 and len(m["probes"]) == 15
              and max(max(p["dead"]) for p in m["probes"]) < 0.5,
              f"seed 7's record: {m['steps']} steps {m['first_step']}-{m['last_step']}, {len(m['probes'])} probes; the "
              "windows and probes rewound by the resume record (batch BCE 0.95, RMS 9.0, dead 1.0) are dropped")
        check(r["loss_ge_068"] == 11 and r["first_loss_ge_068"] == 392_590 and r["spike_steps"] == 1
              and r["first_spike"] == 392_580 and r["rms_max"]["blocks.0.linear.weight"] == [3.0, 392_580],
              f"E022's replay: {r['loss_ge_068']} steps with a batch BCE >= 0.68 from step {r['first_loss_ge_068']}, "
              f"{r['spike_steps']} update-RMS spike at step {r['first_spike']}")
        (root / "runs" / RUNS[7] / "diagnostics.jsonl").unlink()
        inp = load_validation(root)
        text = report_validation(inp, validation_rules(inp), None, None, None, seed7_record(inp))
        check(any("no diagnostics.jsonl" in f for f in inp["flags"]) and "not available (no diagnostics.jsonl)" in text,
              "seed 7 without diagnostics.jsonl: flagged, reported as not available")
    # rule 1 through the readout: one failing seed, two
    for fails, want_r1, want_status in ((("fall",), "inconclusive", "mitigated"),
                                        (("collapse", "train"), "refuted", I003_NEXT),
                                        (("epoch1",), "supported", "resolved for its final configuration")):
        with tempfile.TemporaryDirectory() as td:
            runs = {**KEEP, **{s: {**KEEP[s], "fail": f} for s, f in zip((5, 8), fails)}}
            res = validation_rules(load_validation(fake_project(Path(td), runs)))
            check(res["rule1"]["verdict"] == want_r1 and res["i003"] == want_status,
                  f"rule 1 with seeds failing by {fails}: {res['rule1']['verdict']} (failed "
                  f"{res['rule1']['failed_seeds']}) -> I003 {res['i003']}")
    with tempfile.TemporaryDirectory() as td:
        low = {s: {**v, "auc": v["auc"] - 0.0060} for s, v in KEEP.items()}
        res = validation_rules(load_validation(fake_project(Path(td), low)))
        check(res["rule1"]["verdict"] == "supported" and not res["rule2"]["passes"] and res["i003"] == I003_NEXT,
              f"rule 2 fails (mean {res['rule2']['mean']:.5f} below {res['rule2']['threshold']:.5f}) -> I003 "
              f"{res['i003']}")
    # 4. no verdict, E029 against E022, and the checks that stop the readout
    with tempfile.TemporaryDirectory() as td:
        runs = {**KEEP, 6: {**KEEP[6], "state": "diverged"}, 8: {**KEEP[8], "state": "running"}}
        root = fake_project(Path(td), runs, e029=E029_HIGHER)
        raises(lambda: load_validation(root), NoVerdict, "1732524321-s6 diverged", "a diverged run: no verdict")
        try:
            load_validation(root)
            reasons = ["(none)"]
        except NoVerdict as e:
            reasons = e.reasons
        text, out = no_verdict_report(root, reasons, validation=True)
        r = (out["e029"] or {}).get("descriptive") or {}
        check(r.get("against") == "E022" and r.get("verdict") is None and r["e022_rule3"]["choice"] == KEPT
              and "read against E022's five runs instead, descriptively" in text and "E029 ->" not in text,
              "no verdict: E029 is read against E022, descriptively (E022's checkpoint by rule 3: "
              f"{r.get('e022_rule3', {}).get('choice')}; paired mean {r.get('test', {}).get('diff', math.nan):+.5f})")
        printed["no verdict"] = text
    with tempfile.TemporaryDirectory() as td:
        root = fake_project(Path(td), KEEP, e029={**E029_HIGHER, 6: {**E029_HIGHER[6], "state": "failed"}})
        check(load_e029(root)["status"] == "no verdict", "E029 with a failed run: no verdict for E029")
    with tempfile.TemporaryDirectory() as td:
        root = fake_project(Path(td), KEEP, e029={s: v for s, v in E029_HIGHER.items() if s != 8})
        e = load_e029(root)
        check(e["status"] == "pending" and "pending (no run directory)" in e["message"],
              f"E029 with four runs: {e['status']} ({e['message']})")

    def damage(fn):
        def apply(root: Path) -> None:
            fn(root, root / "runs" / RUNS[7])
        return apply

    damaged = {
        "running": (damage(lambda r, d: edit_json(d / "status.json", state="running")), "not every run has completed"),
        "no kept file": (damage(lambda r, d: (d / "eval" / "val@ema1_best.json").unlink()), "--checkpoint ema1_best"),
        "kept AUC": (damage(lambda r, d: edit_json(d / "eval" / "val@ema1_best.json",
                                                   auc=_read_json(d / "eval" / "val@ema1_best.json")["auc"] + 2e-5)),
                     "by more than 1e-05"),
        "summary best": (damage(lambda r, d: edit_json(d / "summary.json", ema={
            **_read_json(d / "summary.json")["ema"], "best": {"ema1": {"epoch": 60, "auc": 0.88, "loss": 0.42}}})),
            "is not the first epoch with the highest auc_ema1"),
        "EMA at 120": (damage(lambda r, d: edit_json(d / "eval" / "val@ema1.json", auc=0.8)),
                       "differs from the epoch-120 readout"),
        "weight decay": (damage(lambda r, d: edit_config(d / "config.yaml", {"optim.weight_decay": 0.04})),
                         "optim.weight_decay is 0.04"),
        "no BatchNorm": (damage(lambda r, d: edit_config(d / "config.yaml", {"model.norm": "none"})),
                         "model.norm is 'none'"),
        "re-estimation rows": (damage(lambda r, d: edit_config(d / "config.yaml",
                                                               {"runtime.ema_bn_reestimate_rows": 131072})),
                               "runtime.ema_bn_reestimate_rows is 131072"),
        "summary bn_reestimate": (damage(lambda r, d: edit_json(d / "summary.json", ema={
            k: v for k, v in _read_json(d / "summary.json")["ema"].items() if k != "bn_reestimate"})),
            "summary.json ema.bn_reestimate is None"),
        "kept bn_reestimate": (damage(lambda r, d: edit_json(d / "eval" / "val@ema1_best.json",
                                                             bn_reestimate={**BN_REESTIMATE, "rows": 1024})),
                               "eval/val@ema1_best.json bn_reestimate is"),
        "logged auc_fall": (damage(lambda r, d: edit_jsonl(d / "metrics.jsonl", lambda x: {
            **x, "auc_fall": x["auc_fall"] + 1e-9} if x.get("epoch") == 50 and x["kind"] == "eval" else x)),
            "the logged issue metric at epoch 50"),
        "summary auc_fall_max": (damage(lambda r, d: edit_json(d / "summary.json", auc_fall_max=0.001)),
                                 "auc_fall_max in summary.json"),
        "train records": (damage(lambda r, d: edit_jsonl(d / "metrics.jsonl", lambda x: None if (
            x["kind"] == "train" and x["epoch"] == 29) else x)), "no running training BCE record in epochs [30]"),
        "wrong hash": (damage(lambda r, d: d.rename(d.with_name("0123456789-s7"))), "is not the queued configuration"),
        "E022 kept": (lambda r: edit_json(r / "runs" / E022_RUNS[5] / "eval" / "val@ema1_best.json", auc=0.8924),
                      "E022 kept val AUC"),
        "bed D final": (lambda r: edit_json(r / "runs" / BED_D_RUNS[2] / "eval" / "val.json", auc=0.8870),
                        "bed D final val AUC mean"),
    }
    for what, (fn, needle) in damaged.items():
        with tempfile.TemporaryDirectory() as td:
            root = fake_project(Path(td), KEEP)
            fn(root)
            raises(lambda: load_validation(root), ReadoutError, needle, f"{what} stops the readout")
    with tempfile.TemporaryDirectory() as td:  # flags that leave the rules unchanged
        root = fake_project(Path(td), KEEP, e029=E029_HIGHER)
        edit_config(root / "runs" / RUNS[5] / "config.yaml", {"runtime.diagnostics": True})
        edit_config(root / "runs" / RUNS[7] / "config.yaml", {"runtime.diagnostics": _ABSENT})
        edit_json(root / "runs" / RUNS[4] / "eval" / "val@ema5.json", bn_reestimate=_ABSENT)
        for s in SEEDS:
            (root / "runs" / RUNS[s] / "eval" / "test@ema1_best.json").write_text("not json: --validation must not read")
        (root / "runs" / RUNS_E029[6] / "eval" / "test.json").write_text("not json")
        inp = load_validation(root)
        f = inp["flags"]
        want = {"diagnostics on another seed": "1732524321-s5: step-level diagnostics on",
                "diagnostics off on seed 7": "1732524321-s7: config.yaml has the step-level diagnostics",
                "bn_reestimate missing at EMA-5": "1732524321-s4: eval/val@ema5.json bn_reestimate is None",
                "test file in an E029 run": f"{RUNS_E029[6]}: test.json: test files in an E029 run"}
        missing = [k for k, v in want.items() if not any(v in x for x in f)]
        n_test = sum("test files exist already" in x for x in f)
        check(not missing and n_test == 5, f"--validation flags without stopping ({len(f)}): diagnostics on another "
                                           "seed and off on seed 7, bn_reestimate missing in val@ema5.json, test files "
                                           "of E028 (unread) and of an E029 run"
              + (f"; missing: {missing}" if missing else ""))
    # 5. the test readout: both branches, the rules' labels, the ledger at 19 and at 24, and the flags
    aucs = [0.8935, 0.8945, 0.8950, 0.8920, 0.8940]  # above E022 on test, not distinguishable from 0.893
    for runs, chosen in ((KEEP, KEPT), (KEEP_FINAL, FINAL)):
        with tempfile.TemporaryDirectory() as td:
            root = fake_project(Path(td), runs, test={"checkpoint": chosen, "aucs": aucs})
            inp, res, test, info = load_test(root)
            r = test_readout(inp, res, test, info)
            epochs = {p["epoch"] for p in r["per_seed"]}
            dl = [p["delong_vs_e022"] for p in r["per_seed"]]
            check(r["checkpoint"] == chosen and not info["flags"] and info["ledger_test_accesses"] == 19
                  and r["test_rule"] == "Above E022 on test" and r["binding"] == "not distinguishable from 0.893"
                  and r["objective2"].startswith("not claimed") and all(x is not None for x in dl)
                  and all(abs(x["diff"] - (p["test_auc"] - p["e022_test_auc"])) < 1e-12 for x, p in zip(dl, r["per_seed"]))
                  and epochs == ({EPOCHS} if chosen == FINAL else {runs[s]["ema_peak"] for s in SEEDS}),
                  f"test readout, {chosen}: no flags, 19 accesses, test epochs {sorted(epochs)}, '{r['test_rule']}' "
                  f"(p {r['vs_e022']['p']:.3g}), '{r['binding']}', paired DeLong per seed (E028 - E022), objective 2 "
                  f"{r['objective2'][:11]}")
            text = report_test(inp, res, r, info)
            check(DISCLOSE_CHECKPOINT[chosen] in text and all(x in text for x in DISCLOSE_OTHER)
                  and DISCLOSE_CHECKPOINT[FINAL if chosen == KEPT else KEPT] not in text
                  and "14 test accesses before this evaluation (E001 4: " in text and "; E022 5: " in text
                  and "s4 1.57" in text,
                  f"test readout, {chosen}: only this branch's checkpoint sentence, the other disclosures, the test "
                  "history (E001, E003, E022) and the active hours")
            printed[f"test {chosen}"] = text
            other = "test.json" if chosen == KEPT else "test@ema1_best.json"
            (root / "runs" / RUNS[6] / "eval" / other).write_text("{}")
            raises(lambda: load_test(root), ReadoutError, "did not choose", f"{chosen} chosen: a test file of the "
                                                                            "other checkpoint stops the readout")
    for values, rule, binding in (([0.8890, 0.8900, 0.8905, 0.8862, 0.8895], "below E022", "below 0.893"),
                                  ([0.8925, 0.8920, 0.8940, 0.8890, 0.8915], "no difference detectable with five seeds",
                                   "not distinguishable from 0.893")):
        with tempfile.TemporaryDirectory() as td:
            root = fake_project(Path(td), KEEP, test={"checkpoint": KEPT, "aucs": values})
            r = test_readout(*load_test(root))
            check(r["test_rule"] == rule and r["binding"] == binding and r["objective2"].startswith("not claimed"),
                  f"test AUC mean {r['mean']:.4f}: '{r['test_rule']}' (p {r['vs_e022']['p']:.3g}), '{r['binding']}'")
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
            check(not info["flags"] and info["ledger_test_accesses"] == 24 and r["binding"] == "above 0.893"
                  and r["vs_e004"] is not None and "rigor review" in r["objective2"]
                  and (("came after this one" in info["history"]) == (where == "after"))
                  and (("; E004 5: " in info["history"]) == (where == "before"))
                  and f"{14 if where == 'after' else 19} test accesses before" in info["history"],
                  f"E004's registered evaluation {where} this one: 24 accesses expected, no flags; objective 2: "
                  f"{r['objective2']}")
    with tempfile.TemporaryDirectory() as td:
        root = fake_project(Path(td), KEEP, test={"checkpoint": KEPT, "aucs": high})
        r = test_readout(*load_test(root))
        check(r["binding"] == "above 0.893" and r["vs_e004"] is None and "waits for E004" in r["objective2"],
              f"above 0.893 before E004's evaluation exists: {r['objective2']}")
    with tempfile.TemporaryDirectory() as td:
        before = [ledger_entry("i003-wd2e-2-bn/92e932d6a4-s1", FINAL, "a look", 0.89)]
        after = [ledger_entry(RUNS[5], "ema5_best", "again", 0.8911)]
        root = fake_project(Path(td), KEEP, test={"checkpoint": KEPT, "aucs": aucs}, extra_before=before,
                            extra_ledger=after)
        (root / "runs" / RUNS[8] / "eval" / "test@ema5_best.json").write_text("{}")
        other = root / "runs" / EXPERIMENT / "0123456789-s1" / "eval"
        other.mkdir(parents=True)
        (other / "test.json").write_text("{}")
        (root / "runs" / RUNS_E029[4] / "eval").mkdir(parents=True)
        (root / "runs" / RUNS_E029[4] / "eval" / "test@ema1_best.json").write_text("{}")
        p = root / "runs" / RUNS[4] / "eval" / "test@ema1_best.json"
        edit_json(p, n=3999, bn_reestimate=_ABSENT)
        y, s = exact_auc_scores(0.8920)
        buf = io.BytesIO()
        np.savez_compressed(buf, y=y[::-1].copy(), score=s)
        (root / "runs" / E022_RUNS[6] / "eval" / "test@ema1_best_scores.npz").write_bytes(buf.getvalue())
        _, _, _, info = load_test(root)
        f, h = info["flags"], info["history"]
        want = {"an access outside the registered runs": "outside E001's 4, E003's 5, E022's 5, E004's 5",
                "a second access of one run": "2 test accesses in the ledger",
                "its checkpoint": "checkpoint 'ema5_best', not ema1_best", "its reason": "ledger reason differs",
                "its AUC": "ledger AUC 0.8911 != eval/test@ema1_best.json",
                "the ledger total": "21 test accesses, not the 19",
                "another test file in a run": "other test files (test@ema5_best.json)",
                "differing rows": "the five test files report different rows",
                "bn_reestimate in the test file": "1732524321-s4: eval/test@ema1_best.json bn_reestimate is None",
                "a test file of an E029 run": f"{RUNS_E029[4]}: test@ema1_best.json: test files in an E029 run",
                "a test file of another run in the folder": f"{EXPERIMENT}/0123456789-s1: test.json: test files in "
                                                            "another run",
                "labels that differ from E022's": "seed 6: the labels of E022's and E028's test scores differ"}
        missing = [k for k, v in want.items() if not any(v in x for x in f)]
        missing += [] if info["delong"][6] is None and info["delong"][5] is not None else ["DeLong skipped for seed 6"]
        missing += [] if ("15 test accesses before" in h and "other 1 (flagged)" in h
                          and "Other accesses after this evaluation's first one (flagged): 1" in h) else ["the history"]
        check(not missing, f"hygiene flags ({len(f)}): an outside access, a second access with another checkpoint, "
                           "reason and AUC, the total, other test files in a run, in the folder and in an E029 run, "
                           "differing rows, bn_reestimate, labels that differ from E022's (DeLong not computed); the "
                           "history names the outside access before and the one after"
              + (f"; missing: {missing}" if missing else ""))
    with tempfile.TemporaryDirectory() as td:
        root = fake_project(Path(td), KEEP, test={"checkpoint": KEPT, "aucs": aucs})
        edit_json(root / "runs" / RUNS[7] / "eval" / "test@ema1_best.json", auc_ci_low=0.5)
        _, _, _, info = load_test(root)
        check(any("recomputed from test@ema1_best_scores.npz" in x for x in info["flags"]),
              "a stored DeLong CI that the scores do not reproduce (labmind.stats.auc_ci) is flagged")
    # 6. the registration: disclosures, reasons and wording are the records'; the run ids are the configs' and queue's
    try:
        reg = registered_text()
        check(reg["disclose"] == [norm(x) for x in DISCLOSE],
              f"the {len(DISCLOSE)} disclosures equal the record's 'Disclosed with the result' (whitespace normalized; "
              f"{RECORD})")
        check(reg["reasons"] == {k: norm(v) for k, v in REASONS.items()},
              "the two test reasons (ema1_best, final) equal the record's commands")
        check(reg["command_runs"] == [f"{EXPERIMENT}/<hash>-s{s}" for s in SEEDS],
              f"the record's test command names {EXPERIMENT}/<hash>-s4 to -s8 (<hash>: {HASH})")
        missing = [p for p in REGISTERED_PHRASES if norm(p) not in reg["flat"]]
        check(not missing, f"the E028 record still words the {len(REGISTERED_PHRASES)} rules this code implements"
              + (f"; missing: {[m[:60] for m in missing]}" if missing else ""))
        stated = [v for v in STATED.values() for v in (v if isinstance(v, tuple) else (v,)) if isinstance(v, str)]
        absent = [v for v in stated if v not in reg["flat"]]
        check(not absent and "peak at epoch 30" in reg["flat"] and "0.0760 at epoch 33" in reg["flat"]
              and "1,071,105 parameters" in reg["flat"],
              f"the {len(stated)} comparator values in STATED appear in the record" + (f"; absent: {absent}" if absent
                                                                                       else ""))
        flat29 = norm((ROOT / RECORD_E029).read_text())
        missing = [p for p in REGISTERED_PHRASES_E029 if norm(p) not in flat29]
        check(not missing, f"the E029 record still words the {len(REGISTERED_PHRASES_E029)} rules this code implements"
              + (f"; missing: {[m[:60] for m in missing]}" if missing else ""))
    except Exception as e:  # noqa: BLE001 - a record missing or unreadable
        check(False, f"could not read the registered text from {RECORD} and {RECORD_E029}: {e}")
    try:
        spec = importlib.util.spec_from_file_location("e004_test_readout", ROOT / "analysis" / "e004_test_readout.py")
        e004 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(e004)
        spec = importlib.util.spec_from_file_location("i002_final_readout", ROOT / "analysis" / "i002_final_readout.py")
        i002 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(i002)
        check(e004.REASON == E004_REASON and e004.E001_REASON == E001_REASON and e004.E003_REASON == E003_REASON
              and list(e004.RUNS.values()) == list(E004_RUNS.values())
              and list(e004.E003_RUNS.values()) == list(E003_RUNS.values())
              and i002.REASONS[KEPT] == E022_REASON and list(i002.RUNS.values()) == list(E022_RUNS.values())
              and i002.E001_RUNS == E001_RUNS and i002.SUPPL3 == SUPPL3 and i002.TABLE1 == TABLE1,
              "E001's, E003's, E004's and E022's runs and reasons equal analysis/e004_test_readout.py's and "
              "analysis/i002_final_readout.py's")
    except Exception as e:  # noqa: BLE001
        check(False, f"could not compare with analysis/e004_test_readout.py and i002_final_readout.py: {e}")
    try:
        from labmind.config import config_hash, load_config

        hashes = {key: config_hash(load_config(ROOT / CONFIGS[key])) for key in CONFIGS}
        check(hashes == HASHES, f"run ids {EXPERIMENT}/{HASH}-s4..s8 and {EXPERIMENT_E029}/{HASH_E029}-s4..s8: "
                                f"the configs hash to {hashes}")
    except Exception as e:  # noqa: BLE001
        check(False, f"could not hash {CONFIG} and {CONFIG_E029}: {e}")
    problems = queue_check()
    check(not problems, f"{QUEUE} queues E028's seeds 4-8 (seed 7 with the diagnostics) and E029's, with these run "
                        "ids" + (f"; problems: {problems}" if problems else ""))
    if torch_before:
        print("  [skip] torch was loaded before the selftest started: the import check needs a fresh process "
              "(python analysis/i003_final_readout.py --selftest)")
    else:
        check("torch" not in sys.modules and "higgs.evaluate" not in sys.modules,
              "neither torch nor higgs.evaluate loaded (the test mode and the run-file checks)")
    for key, title in ((KEPT, "--validation, rule 3 keeps the EMA (E029 complete)"),
                       (FINAL, "--validation, rule 3 keeps the final weights (no E029 runs)"),
                       ("no verdict", "--validation, E028 without a verdict: E029 against E022"),
                       (f"test {KEPT}", "the test readout, checkpoint ema1_best"),
                       (f"test {FINAL}", "the test readout, checkpoint final")):
        if key in printed:
            print(f"\n    SYNTHETIC NUMBERS (selftest), NOT A RESULT: {title}\n"
                  + "\n".join("    | " + x for x in printed[key].splitlines()))
    print(f"\nselftest {'PASSED' if ok else 'FAILED'} ({n_checks} checks)")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--validation", action="store_true",
                    help="rules 1-3 (and E029's) on validation files only, before any test look (reads no test file)")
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
            e29 = load_e029(root)
            e29_res = e029_rules(e29, inp["runs"], res["checkpoint"]) if e29["status"] == "complete" else None
            steps = seed7_record(inp)
            passes = None if args.no_checkpoints else checkpoint_passes(inp, e29, args.threads)
            text = report_validation(inp, res, e29, e29_res, passes, steps)
            out = {"mode": "validation", "rules": res, "checkpoint_passes": passes, "flags": inp["flags"],
                   "seed7_steps": steps, "runs": inp["runs"], "comparators": inp["comparators"],
                   "e029": {"status": e29["status"], "message": e29.get("message"), "flags": e29.get("flags"),
                            "rules": e29_res, "runs": e29.get("runs")}}
        else:
            inp, res, test, info = load_test(root)
            r = test_readout(inp, res, test, info)
            text = report_test(inp, res, r, info)
            out = {"mode": "test", "readout": r, "rules": res, "info": info, "reason": REASONS[r["checkpoint"]]}
    except NoVerdict as e:
        text, out = no_verdict_report(root, e.reasons, validation=args.validation)
        print(text)
        if args.json:
            Path(args.json).write_text(json.dumps(out, indent=1, default=float) + "\n")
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

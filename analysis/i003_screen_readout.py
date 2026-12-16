"""I003 screen (E023-E027, queue q012): the pre-registered readout. Written on 2026-12-15, before any run of the
screen existed, checked on fake run directories (--selftest, run by tests/test_i003_screen_readout.py) and on the
existing control runs (--controls).

    python analysis/i003_screen_readout.py [--json OUT]   # the screen, as far as its runs have completed
    python analysis/i003_screen_readout.py --controls     # the existing controls only: the numbers the records state
    python analysis/i003_screen_readout.py --selftest     # fake run directories in a temporary folder

It applies the decision rules of memory/experiments/E023-E027 as written there, from each run's whole history:
every 'train' and 'eval' record of metrics.jsonl (labmind's resume rewinds applied), eval/val.json, and the windows
and probes of diagnostics.jsonl (runtime.diagnostics, src/higgs/diagnostics.py). It does not use labmind's tables,
which read the epoch of the best val AUC (I004). It reads JSON files only (no checkpoint, no data, no test split) and
writes nothing into run directories.

E023 (the screen's controls and diagnostics):
  Rule 1. Each replay (E015 s2, E020 s3, E022 s7, rerun with diagnostics on) against its original: every training
    record (its loss) and every validation evaluation (val loss, val AUC, objective, and the EMA readouts where the
    original logged them) must be equal, exactly. If so for all three, the existing runs are the controls (E015 s1-3,
    E020 s1-3, E014 s1-3, E008 s1-2 with E023's seed 3); if any value differs, E024-E027 wait for controls rerun under
    the current code. The first difference is printed.
  Rule 2 (revised 2026-12-15, before any run), at the resolution of single steps, per replayed collapse. The first
    event is the earlier of the last step of the first training record after epoch 1 with a running BCE of at least
    0.68 and the last step of the first epoch after epoch 1 with a val AUC below 0.6. The onset group is the first run
    of 4 consecutive windows (100 steps), after epoch 1 and within the 20,000 steps that end at the first event, of
    which at least 2 have a mean batch loss more than 3.2 standard deviations above the mean of the 400 window means
    before them; the onset window is the group's first such window. The onset step is the first step, from the first
    step of the window before the onset window to the last step of the onset window, whose batch loss exceeds the
    mean of the 10,000 batch losses before it by more than 3.2 of their standard deviations and is followed by another
    such step within the next 9 steps; if none qualifies, the onset window's first step (said so). A precursor is a
    step 1-8 steps before the onset step at which some weight matrix's update RMS is at least 2.3. The chance rate p
    is the share of steps s, from the ninth step of epoch 2 to 1,000 steps before the onset step, with such an RMS
    spike at one of the steps s - 8 to s - 1; a collapse counts if it has an onset group and p is below 0.1. Update
    clipping, a larger epsilon and gradient-norm clipping go to a follow-up screen if at least 2 replayed collapses
    count and at least 2 of the counted ones show a precursor; otherwise they stay set aside, and with fewer than 2
    counted collapses the replays could not test the rule. E023's depth-8 seed 3 is reported the same way and does
    not count.
  Rule 3 (descriptive): per hidden layer the first probe at which its dead share reaches 50% and 99% and the order in
    which the layers die, against the onset step and the RMS spikes; which weight matrix spikes first, and the lead of
    the last RMS spike before the onset step; rule 2 recomputed with the first hidden layer's update RMS alone
    (blocks.0.linear.weight) and with every parameter tensor, biases included; and a slower precursor: per weight
    matrix, whether its largest update RMS in the 1,000 steps before the onset step is at least 2.3 and above each of
    its 1,000-step block maxima from the start of epoch 2 to the block before, with m/(n + 1) as the chance bound for
    m weight matrices and n blocks.
E024-E026 (the common rule, beds A, C, D; seeds 1-3): a seed fails if it collapses (after epoch 1, a val AUC below
  0.6 or a 2,000-step training BCE record at or above 0.68; collapse() of analysis/i003_evidence.py) or its
  auc_fall_max is 0.05 or more. Rule 1 per collapse bed (A, C): supported with no failing seed, refuted with 2 or 3,
  inconclusive with 1. Rule 2 (bed D): no failing seed and a 3-seed mean final-weights val AUC (eval/val.json, epoch
  40) of at least E014's mean minus one E014 seed SD (0.88336). An arm is supported if rule 1 is supported in both
  collapse beds and rule 2 passes; refuted if rule 1 is refuted in both or rule 2 fails; inconclusive otherwise.
  Choice: among supported arms the lowest mean auc_fall_max over the 6 collapse-bed seeds, differences below 0.005
  being ties broken by the higher bed-D mean val AUC; a supported normalization arm (E024, E025) with a supported
  E026 makes their combination the candidate; with no arm supported, I003 returns to its candidate list.
E027 (bed B, depth 8): rule 1 of the common rule on its 3 seeds, beside E008 s1-2 and E023's seed 3; its final val
  AUCs are reported against E006's (0.86403, 0.86494), descriptively.
E024-E027 are applied only after E023's rule 1 holds; before that their numbers are printed, marked as not applied.

Where the words leave room (readings fixed here, before the runs):
  1. auc_fall_max is collapse()'s: the largest fall between consecutive per-epoch val AUCs of metrics.jsonl over the
     whole run (the first epoch it is reached on ties). The runs of the screen also log it (auc_fall, auc_fall_max,
     auc_fall_max_epoch in every val record but the first, and in summary.json); the readout stops if the logged
     values differ from the recomputation. "After epoch 1" means val evaluations of epochs 2 onward and training
     records of the second epoch onward, as collapse() reads it.
  2. E023 rule 1 compares the fields the rule names, by exact equality: the loss of every training record, matched
     by its interval of steps, and the val loss, val AUC, objective and EMA readouts (auc_emaK, loss_emaK) of every
     epoch, the EMA keys being those the original's record carries. Other keys both records carry (lr, momentum,
     step, early-stopping counters) are compared too and differences listed, outside the verdict; timing keys are
     not compared. A replay that was resumed restarts its 2,000-step training intervals at the resume step, and its
     records of that epoch cover other steps than the original's: those records cannot be compared. A replay with
     such records and no difference elsewhere is reported "equal where comparable", and rule 1 is then "holds where
     comparable", which leaves E024-E027 unapplied until the analyst has read it (the rule asks for every record).
     A run resumed at the last step of an epoch logs the next step's learning rate in that epoch's val record (so
     since before I003); lr is outside the rule.
  3. E023 rule 2. Steps are counted from 1, as the 'step' of the records; epoch 2 starts at step spe + 1, with spe the
     steps per epoch (the step of the epoch-1 val record, 9,765 here). A window is a 'window' record of
     diagnostics.jsonl (resume rewinds applied); its steps are step - n_steps + 1 through step, and its batch losses
     and update RMS per step are its loss_steps and update_rms_steps (the readout stops if a window lacks them, or if
     its loss_max, loss_mean or update_rms_max are not those of its steps). The first event's training record is
     collapse()'s first_train_record_ge_068 (records of epoch 2 on, BCE >= 0.68), its val evaluation the first of
     collapse()'s low_auc_epochs (epochs 2 on, val AUC < 0.6); with neither the run does not collapse and does not
     count. All 4 windows of the onset group lie after epoch 1 (first step >= spe + 1) and within (E - 20,000, E], E
     the first event's step. Each window's bar is the mean and standard deviation (ddof 1) of the 400 window means
     immediately before it, and each step's bar those of the 10,000 batch losses immediately before it; a window or
     step with fewer predecessors cannot qualify; "more than" is strict. A window without a bar can still be one of
     the 4 windows of a group. The second deviation of the onset step is any step s + 1 to s + 9 above its own bar,
     also past the onset window. "Some weight matrix" is one of the 'weight_matrices' of the diagnostics 'start'
     record (the hidden layers' and the output layer's weights; biases do not count), and "at least 2.3" is >= 2.3 on
     the logged values. The chance rate p uses steps s from spe + 9 (the ninth step of epoch 2) through onset step -
     1,000; with no such step p is undefined and the collapse does not count. A precursor and p are computed whether
     or not the collapse counts. With replays pending, a verdict is given once every outcome of the pending replays
     leads to it. Every onset group found anywhere after epoch 1 is also listed, for context (overlapping groups
     merged), with the window means above their bars.
  4. E023 rule 3. A layer "dies" at the first probe with a dead share of at least 0.99 (the order of death); 0.5 is
     reported too, each against the onset step and the last weight-matrix RMS spike at or before that probe. "Which
     weight matrix spikes first": the weight matrices at the earliest RMS spike within the 1,000 steps before the
     onset step (onset - 1,000 to onset - 1), and, per weight matrix, its first spike from epoch 2 on and its last
     spike before the onset step. "The last RMS spike before the onset step" is the last step before it (from step 1)
     at which some weight matrix reaches 2.3; its lead is the onset step minus that step. Rule 2 is recomputed, onset
     unchanged, with blocks.0.linear.weight alone and with every parameter tensor of the 'start' record. The slower
     precursor uses 1,000-step blocks counted back from the onset step: the pre-onset block is [onset - 1,000, onset -
     1], then [onset - 2,000, onset - 1,001], and so on; a partial earliest block that starts before epoch 2 is
     dropped, n is the number of blocks kept before the pre-onset block, "above each" is strict, and with a pre-onset
     block that starts before epoch 2 the slower precursor is not assessed.
  5. Common rule: "refuted if rule 1 is refuted in both collapse beds or rule 2 fails" decides as soon as one of
     these is known, even while other runs are pending. A run that failed or diverged (no metrics to apply the rule
     to) gives its bed "no verdict"; the analyst decides. E014's mean and SD are recomputed from its runs and must
     round to the record's 0.88374, 0.00038 and 0.88336. Ties: arms whose mean auc_fall_max is less than 0.005 above
     the lowest are tied with it; among them the higher bed-D mean val AUC wins (on an exact tie the lower record
     number). With both E024 and E025 supported beside E026, the combination takes the normalization arm that the
     same choice prefers between the two.

Runs are located as runs/<experiment.name>/<hash>-s<seed>, the run ids of queue/q012-i003-screen.yaml; another run
directory of the same name and seed stops the readout. A missing or unfinished run is pending. Every completed run
is checked, and the readout stops (exit 2) if a check fails: config.yaml hashes to the run id's hash with the run's
seed and epochs; the val evaluations are epochs 1 to the last, one each; eval/val.json is the final checkpoint at the
last epoch and its loss and AUC equal the last val record's; logged issue-metric fields equal the recomputation; the
diagnostics windows are 25 steps each, back to back from step 25, each with the batch loss and every tensor's update
RMS of each of its steps.

Exit codes: 0 the readout (or a passing --selftest / --controls), 1 --selftest or --controls found a mismatch, 2 a
check failed.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "3")  # before numpy and torch: the GPU trains meanwhile

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402
from numpy.lib.stride_tricks import sliding_window_view  # noqa: E402
import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "src"))
import i002_confirm_diagnosis as cd  # noqa: E402  read(): the per-run history of the I002 and I003 scripts
import i003_evidence as evid  # noqa: E402  collapse(): I003's measures

from higgs.diagnostics import auc_fall_update, read_records  # noqa: E402
from labmind.config import config_hash, load_config, load_yaml  # noqa: E402
from labmind.tracking.runs import parse_metrics  # noqa: E402

SEEDS = (1, 2, 3)
FAIL_FALL = 0.05  # a seed fails at auc_fall_max >= 0.05 (E024, Definitions)
WINDOW_STEPS = 25
# E023 rule 2 (revised 2026-12-15)
EVENT_BCE, EVENT_AUC = evid.HIGH_BCE, evid.LOW_AUC  # the first event: a training record >= 0.68, a val AUC < 0.6
LOOKBACK_STEPS = 20_000  # the onset group lies within the 20,000 steps that end at the first event
GROUP_WINDOWS, GROUP_MIN = 4, 2  # 4 consecutive windows (100 steps), at least 2 above their bar
BAR_WINDOWS, BAR_STEPS, ONSET_SD = 400, 10_000, 3.2  # a window's bar: 400 window means; a step's: 10,000 losses
FOLLOW_STEPS = 9  # the onset step: a second step above its bar within the next 9 steps
LEAD_MIN, LEAD_MAX = 1, 8  # a precursor: an RMS spike 1-8 steps before the onset step
RMS_SPIKE = 2.3
CHANCE_FROM, CHANCE_TO_BEFORE = 9, 1_000  # p: steps s from the ninth of epoch 2 to 1,000 before the onset step
P_MAX = 0.1  # a collapse counts if p is below 0.1
BLOCK_STEPS = 1_000  # rule 3, the slower precursor: 1,000-step blocks counted back from the onset step
FOLLOW_UP, SET_ASIDE, UNTESTED = "follow-up screen", "set aside", "set aside: the replays could not test the rule"
FIRST_LAYER = "blocks.0.linear.weight"
DEAD_LEVELS = (0.5, 0.99)
TIE = 0.005
E014_STATED = (0.88374, 0.00038, 0.88336)  # mean, SD, mean - SD (E024, rule 2)
E006_STATED = {1: 0.86403, 2: 0.86494}  # E027, descriptive
TIMING = ("t", "samples_per_s")
QUEUE = "queue/q012-i003-screen.yaml"
RECORDS = {
    "E023": "E023-i003-screen-controls-three-collapses-rep",
    "E024": "E024-layernorm-before-the-activation-against",
    "E025": "E025-batchnorm-before-the-activation-against",
    "E026": "E026-adam-beta2-0-95-instead-of-0-999-against",
    "E027": "E027-layernorm-with-residual-connections-at-d",
}


@dataclass(frozen=True)
class Spec:
    label: str
    name: str  # experiment.name
    hash: str  # config hash
    seed: int
    epochs: int
    config: str  # under configs/

    @property
    def run_id(self) -> str:
        return f"{self.name}/{self.hash}-s{self.seed}"


def _specs(label: str, name: str, h: str, config: str, seeds=SEEDS, epochs: int = 40) -> list[Spec]:
    return [Spec(f"{label} s{s}", name, h, s, epochs, config) for s in seeds]


BEDS = {  # bed: (description, control record, control runs)
    "A": ("dropout 0.1, wd 1e-4", "E015",
          _specs("E015", "i002-dropout01", "8ee4930a6d", "modern/i002_dropout0.1.yaml")),
    "C": ("weight decay 4e-2", "E020", _specs("E020", "i002-wd4e-2", "c7116377e7", "modern/i002_wd4e-2.yaml")),
    "D": ("weight decay 2e-2", "E014", _specs("E014", "i002-wd2e-2", "87a97516e5", "modern/i002_wd2e-2.yaml")),
}
ARM_RUNS = {  # record: (label, {bed: (experiment.name, hash, config)})
    "E024": ("LayerNorm before each SiLU", {
        "A": ("i003-dropout01-ln", "e195d658fc", "modern/i003_dropout01_ln.yaml"),
        "C": ("i003-wd4e-2-ln", "e70557712c", "modern/i003_wd4e-2_ln.yaml"),
        "D": ("i003-wd2e-2-ln", "489c1e4dce", "modern/i003_wd2e-2_ln.yaml")}),
    "E025": ("BatchNorm before each SiLU", {
        "A": ("i003-dropout01-bn", "a19bd4bd39", "modern/i003_dropout01_bn.yaml"),
        "C": ("i003-wd4e-2-bn", "66abf80829", "modern/i003_wd4e-2_bn.yaml"),
        "D": ("i003-wd2e-2-bn", "92e932d6a4", "modern/i003_wd2e-2_bn.yaml")}),
    "E026": ("AdamW beta2 0.95", {
        "A": ("i003-dropout01-b2", "4bebfc40a5", "modern/i003_dropout01_b2.yaml"),
        "C": ("i003-wd4e-2-b2", "d496aa2a64", "modern/i003_wd4e-2_b2.yaml"),
        "D": ("i003-wd2e-2-b2", "5cbf7157a0", "modern/i003_wd2e-2_b2.yaml")}),
}
ARMS = {k: {bed: _specs(f"{k} {bed}", n, h, c) for bed, (n, h, c) in beds.items()}
        for k, (_, beds) in ARM_RUNS.items()}
NORM_ARMS = ("E024", "E025")
E027_RUNS = _specs("E027 B", "i003-8x512-ln-res", "a21b1de519", "modern/i003_8x512_ln_res.yaml")
DEPTH8 = Spec("E023 depth-8 s3", "i003-control-8x512", "313046bbf4", 3, 40, "modern/i003_control_8x512.yaml")
BED_B = _specs("E008", "modern-mlp-adamw-8x512", "313046bbf4", "modern/mlp_adamw_8x512.yaml", (1, 2)) + [DEPTH8]
E006_RUNS = _specs("E006", "modern-mlp-adamw", "2e42d05b76", "modern/mlp_adamw.yaml", (1, 2))
REPLAYS = {  # key: (label, original, replay)
    "E015 s2": ("dropout 0.1 (bed A's control)",
                Spec("E015 s2", "i002-dropout01", "8ee4930a6d", 2, 40, "modern/i002_dropout0.1.yaml"),
                Spec("E023 replay of E015 s2", "i003-replay-dropout01", "8ee4930a6d", 2, 40,
                     "modern/i003_replay_dropout01.yaml")),
    "E020 s3": ("weight decay 4e-2 (bed C's control)",
                Spec("E020 s3", "i002-wd4e-2", "c7116377e7", 3, 40, "modern/i002_wd4e-2.yaml"),
                Spec("E023 replay of E020 s3", "i003-replay-wd4e-2", "c7116377e7", 3, 40,
                     "modern/i003_replay_wd4e-2.yaml")),
    "E022 s7": ("weight decay 2e-2 over 120 epochs (I002's final configuration)",
                Spec("E022 s7", "i002-final", "e436bf34ef", 7, 120, "modern/i002_final.yaml"),
                Spec("E023 replay of E022 s7", "i003-replay-final", "e436bf34ef", 7, 120,
                     "modern/i003_replay_final.yaml")),
}
DONE, PENDING, NO_VERDICT = "completed", "pending", "no verdict"


class ReadoutError(RuntimeError):
    pass


# ---------------------------------------------------------------- run directories and histories
def run_path(root: Path, spec: Spec) -> Path:
    return root / "runs" / spec.name / f"{spec.hash}-s{spec.seed}"


def run_state(root: Path, spec: Spec) -> str:
    """'missing', or status.json's state ('completed', 'running', 'interrupted', 'failed', 'diverged')."""
    d = run_path(root, spec)
    group = root / "runs" / spec.name
    others = sorted(p.name for p in group.glob(f"*-s{spec.seed}") if p.is_dir() and p != d) if group.is_dir() else []
    if others:
        raise ReadoutError(f"{spec.label}: runs/{spec.name}/{', '.join(others)} beside the queued run {spec.run_id}; "
                           "exactly one run per seed is read")
    if not (d / "status.json").is_file():
        return "missing"
    return json.loads((d / "status.json").read_text()).get("state", "missing")


def seed_status(state: str) -> str:
    if state == DONE:
        return DONE
    return NO_VERDICT if state in ("failed", "diverged") else PENDING


def rows_of(d: Path) -> list[dict]:
    with open(d / "metrics.jsonl") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def resume_steps(rows: list[dict]) -> list[int]:
    return [int(r["from_step"]) for r in rows if r.get("kind") == "event" and r.get("event") == "resume"]


def _read_rewound(d: Path) -> dict:
    """cd.read(d) built from labmind's parse_metrics, which applies the resume rewinds."""
    train, evals, events = parse_metrics(d / "metrics.jsonl")
    by = {r["epoch"]: r for r in evals if r.get("split", "val") == "val"}
    ev = [by[e] for e in sorted(by)]
    n = len(ev)
    per_ep: dict[int, list[float]] = {}
    for r in train:
        per_ep.setdefault(r["epoch"] + 1, []).append(r["loss"])
    ema = {k: {r["epoch"]: r[k] for r in ev if k in r} for k in ("loss_ema1", "auc_ema1", "loss_ema5", "auc_ema5")}
    return {"epoch": np.array([r["epoch"] for r in ev]), "auc": np.array([r["auc"] for r in ev]),
            "loss": np.array([r["loss"] for r in ev]), "lr": np.array([r["lr"] for r in ev]),
            "train": np.array([np.mean(per_ep[e]) if e in per_ep else np.nan for e in range(1, n + 1)]),
            "tr_step": np.array([r["step"] for r in train]), "tr_loss": np.array([r["loss"] for r in train]),
            "tr_lr": np.array([r["lr"] for r in train]), "tr_epoch": np.array([r["epoch"] + 1 for r in train]),
            "tr_sps": np.array([r["samples_per_s"] for r in train]), "ema": ema, "events": events,
            "status": json.loads((d / "status.json").read_text()),
            "summary": json.loads((d / "summary.json").read_text()),
            "val": json.loads((d / "eval/val.json").read_text())}


def history(d: Path) -> dict:
    """analysis/i002_confirm_diagnosis.py's read(d); for a resumed run the same fields with labmind's resume rewinds
    applied (read() would keep the records a crash left beyond the checkpoint it resumed from)."""
    return _read_rewound(d) if resume_steps(rows_of(d)) else cd.read(d)


def val_records(d: Path) -> list[dict]:
    _, evals, _ = parse_metrics(d / "metrics.jsonl")
    by = {r["epoch"]: r for r in evals if r.get("split", "val") == "val"}
    return [by[e] for e in sorted(by)]


def check_run(d: Path, spec: Spec, R: dict) -> None:
    c = load_yaml(d / "config.yaml")
    if config_hash(c) != spec.hash:
        raise ReadoutError(f"{spec.label}: config.yaml hashes to {config_hash(c)}, not {spec.hash} ({spec.run_id})")
    if int(c.get("seed", -1)) != spec.seed or int(c["train"]["max_epochs"]) != spec.epochs:
        raise ReadoutError(f"{spec.label}: config.yaml has seed {c.get('seed')} and {c['train']['max_epochs']} epochs, "
                           f"not seed {spec.seed} and {spec.epochs}")
    if [int(e) for e in R["epoch"]] != list(range(1, spec.epochs + 1)):
        raise ReadoutError(f"{spec.label}: val evaluations of epochs {[int(e) for e in R['epoch']][:5]}..., not one "
                           f"per epoch 1-{spec.epochs}")
    val = R["val"]
    if val.get("checkpoint", "final") != "final" or int(val.get("epoch", -1)) != spec.epochs:
        raise ReadoutError(f"{spec.label}: eval/val.json is checkpoint {val.get('checkpoint')} at epoch "
                           f"{val.get('epoch')}, not the final weights at epoch {spec.epochs}")
    if val["auc"] != R["auc"][-1] or val["loss"] != R["loss"][-1]:
        raise ReadoutError(f"{spec.label}: eval/val.json (auc {val['auc']}, loss {val['loss']}) differs from the last "
                           f"val record (auc {R['auc'][-1]}, loss {R['loss'][-1]})")


def check_issue_metric(d: Path, spec: Spec, c: dict) -> bool:
    """The logged auc_fall fields (runs of the screen) against a recomputation; False if the run logs none."""
    recs = val_records(d)
    if not any("auc_fall_max" in r for r in recs):
        return False
    st = {"prev": None, "prev_epoch": None, "max": None, "max_epoch": None}
    keys = ("auc_fall", "auc_fall_max", "auc_fall_max_epoch")
    for r in recs:
        want = auc_fall_update(st, r["epoch"], r["auc"])
        if {k: r.get(k) for k in keys if k in r or k in want} != want:
            raise ReadoutError(f"{spec.label}: the logged issue metric at epoch {r['epoch']} "
                               f"({ {k: r.get(k) for k in keys} }) differs from the recomputation {want}")
    summ = json.loads((d / "summary.json").read_text())
    if (summ.get("auc_fall_max"), summ.get("auc_fall_max_epoch")) != (st["max"], st["max_epoch"]) or \
            (st["max"], st["max_epoch"]) != (c["auc_fall_max"], c["auc_fall_epoch"]):
        raise ReadoutError(f"{spec.label}: auc_fall_max {summ.get('auc_fall_max')} (epoch "
                           f"{summ.get('auc_fall_max_epoch')}) in summary.json, {st['max']} logged, "
                           f"{c['auc_fall_max']} (epoch {c['auc_fall_epoch']}) recomputed")
    return True


def measure(root: Path, spec: Spec) -> dict[str, Any]:
    """I003's measures of one run from its whole history; only the state if it has not completed."""
    state = run_state(root, spec)
    out: dict[str, Any] = {"label": spec.label, "run": spec.run_id, "state": state, "status": seed_status(state)}
    if state != DONE:
        return out
    d = run_path(root, spec)
    R = history(d)
    check_run(d, spec, R)
    c = evid.collapse(R)
    logged = check_issue_metric(d, spec, c)
    out.update(fails=bool(c["collapsed"] or c["auc_fall_max"] >= FAIL_FALL), collapsed=bool(c["collapsed"]),
               auc_fall_max=float(c["auc_fall_max"]), auc_fall_epoch=int(c["auc_fall_epoch"]),
               low_auc_epochs=c["low_auc_epochs"], first_train_record_ge_068=c["first_train_record_ge_068"],
               auc_min=float(c["auc_min"]), auc_min_epoch=int(c["auc_min_epoch"]),
               ends_collapsed=bool(c["ends_collapsed"]), best_auc=float(c["best_auc"]), best_epoch=int(c["best_epoch"]),
               final_auc=float(R["val"]["auc"]), final_loss=float(R["val"]["loss"]),
               resumes=len(resume_steps(rows_of(d))), issue_metric_logged=logged)
    return out


# ---------------------------------------------------------------- the common rule of E024-E026, and E027
def mean_sd(values) -> tuple[float, float]:
    v = np.asarray(values, dtype=np.float64)
    return float(v.mean()), (float(v.std(ddof=1)) if len(v) > 1 else float("nan"))


def bed_rule1(seeds: list[dict]) -> dict[str, Any]:
    """Rule 1 of the common rule on one bed's seeds: supported (0 fail), refuted (2-3), inconclusive (1)."""
    fails = sum(1 for m in seeds if m["status"] == DONE and m["fails"])
    if any(m["status"] == NO_VERDICT for m in seeds):
        verdict = NO_VERDICT
    elif any(m["status"] == PENDING for m in seeds):
        verdict = "refuted" if fails >= 2 else PENDING  # 2 failing seeds decide it whatever the third does
    else:
        verdict = "supported" if fails == 0 else ("refuted" if fails >= 2 else "inconclusive")
    return {"verdict": verdict, "fails": fails, "seeds": [m["label"] for m in seeds]}


def bed_rule2(seeds: list[dict], bar: float) -> dict[str, Any]:
    """Rule 2 on bed D: no failing seed and the 3-seed mean final val AUC at least ``bar``."""
    done = [m for m in seeds if m["status"] == DONE]
    fails = sum(1 for m in done if m["fails"])
    out: dict[str, Any] = {"fails": fails, "bar": bar, "mean_auc": None}
    if any(m["status"] == NO_VERDICT for m in seeds):
        out["verdict"] = NO_VERDICT
    elif fails:
        out["verdict"] = "fails"  # a failing seed decides it
    elif len(done) < len(seeds):
        out["verdict"] = PENDING
    else:
        out["mean_auc"] = mean_sd([m["final_auc"] for m in done])[0]
        out["verdict"] = "passes" if out["mean_auc"] >= bar else "fails"
    return out


def arm_verdict(r1a: str, r1c: str, r2: str) -> str:
    if (r1a == "refuted" and r1c == "refuted") or r2 == "fails":
        return "refuted"
    if NO_VERDICT in (r1a, r1c, r2):
        return NO_VERDICT
    if PENDING in (r1a, r1c, r2):
        return PENDING
    if r1a == r1c == "supported" and r2 == "passes":
        return "supported"
    return "inconclusive"


def choose(arms: dict[str, dict]) -> dict[str, Any]:
    """The choice among supported arms (I003 step 4)."""
    sup = [k for k in sorted(arms) if arms[k]["verdict"] == "supported"]

    def pick(keys: list[str]) -> tuple[str, list[str]]:
        lo = min(arms[k]["mean_fall_6"] for k in keys)
        tied = [k for k in keys if arms[k]["mean_fall_6"] - lo < TIE]
        return max(tied, key=lambda k: (arms[k]["d_mean_auc"], -int(k[1:]))), tied

    if not sup:
        return {"supported": [], "choice": None, "tied": [], "combination": None,
                "note": "no arm supported: I003 returns to its candidate list with E023's diagnostics"}
    choice, tied = pick(sup)
    norms = [k for k in sup if k in NORM_ARMS]
    combination = [pick(norms)[0], "E026"] if "E026" in sup and norms else None
    note = f"{choice} chosen" + (f" (tied within {TIE} with {', '.join(k for k in tied if k != choice)}; bed-D val AUC "
                                 "breaks the tie)" if len(tied) > 1 else "")
    if combination:
        note += f"; {combination[0]} and E026 both supported: their combination is the candidate for I003's final model"
    return {"supported": sup, "choice": choice, "tied": tied, "combination": combination, "note": note}


def e014_bar(root: Path) -> dict[str, Any]:
    ms = [measure(root, s) for s in BEDS["D"][2]]
    if any(m["status"] != DONE for m in ms):
        raise ReadoutError("E014's runs (bed D's control) are needed for rule 2's bar: "
                           + ", ".join(f"{m['run']} {m['state']}" for m in ms))
    mean, sd = mean_sd([m["final_auc"] for m in ms])
    bar = mean - sd
    got = (round(mean, 5), round(sd, 5), round(bar, 5))
    if got != E014_STATED:
        raise ReadoutError(f"E014's final val AUCs give mean {mean:.6f}, SD {sd:.6f}, bar {bar:.6f}; the record states "
                           f"{E014_STATED}")
    return {"mean": mean, "sd": sd, "bar": bar, "aucs": [m["final_auc"] for m in ms]}


def common_rule(root: Path, bar: float) -> dict[str, Any]:
    arms: dict[str, dict] = {}
    for k, beds in ARMS.items():
        seeds = {bed: [measure(root, s) for s in specs] for bed, specs in beds.items()}
        r1 = {bed: bed_rule1(seeds[bed]) for bed in ("A", "C")}
        r2 = bed_rule2(seeds["D"], bar)
        verdict = arm_verdict(r1["A"]["verdict"], r1["C"]["verdict"], r2["verdict"])
        coll = [m for bed in ("A", "C") for m in seeds[bed] if m["status"] == DONE]
        arms[k] = {"label": ARM_RUNS[k][0], "record": RECORDS[k], "seeds": seeds, "rule1": r1, "rule2": r2,
                   "verdict": verdict,
                   "mean_fall_6": (mean_sd([m["auc_fall_max"] for m in coll])[0] if len(coll) == 6 else None),
                   "d_mean_auc": r2["mean_auc"]}
    return {"arms": arms, "choice": choose(arms)}


def e027_rule(root: Path) -> dict[str, Any]:
    seeds = [measure(root, s) for s in E027_RUNS]
    controls = [measure(root, s) for s in BED_B]
    e006 = [measure(root, s) for s in E006_RUNS]
    return {"record": RECORDS["E027"], "seeds": seeds, "rule1": bed_rule1(seeds), "controls": controls,
            "e006": e006}


# ---------------------------------------------------------------- E023 rule 1: replays against their originals
def train_intervals(rows: list[dict], spe: int) -> list[tuple[int, int, dict]]:
    """Each 'train' record with the steps it averages, (start, end], after the resume rewinds. A record's interval
    starts at the previous record of the same session and epoch, at the epoch's start, or at the resume step."""
    out: list[tuple[int, int, dict]] = []
    last: int | None = None
    for r in rows:
        if r.get("kind") == "event" and r.get("event") == "resume":
            cut = int(r["from_step"])
            out = [x for x in out if x[1] <= cut]
            last = cut
        elif r.get("kind") == "train":
            end, ep_start = int(r["step"]), int(r["epoch"]) * spe
            start = ep_start if last is None or last < ep_start else last
            out.append((start, end, r))
            last = end
    return out


def compare_replay(orig: Path, rep: Path) -> dict[str, Any]:
    """E023 rule 1 on one replay: the fields the rule names, exactly; other shared keys listed outside the verdict."""
    o_rows, r_rows = rows_of(orig), rows_of(rep)
    o_res, r_res = resume_steps(o_rows), resume_steps(r_rows)
    o_ev, r_ev = val_records(orig), val_records(rep)
    spe = int(o_ev[0]["step"]) // int(o_ev[0]["epoch"])
    if int(r_ev[0]["step"]) != int(o_ev[0]["step"]):
        raise ReadoutError(f"{rep}: steps per epoch differ from the original's")
    o_tr = {(a, b): r for a, b, r in train_intervals(o_rows, spe)}
    r_tr = {(a, b): r for a, b, r in train_intervals(r_rows, spe)}
    diffs: list[dict] = []
    others: list[dict] = []
    not_comparable: list[dict] = []
    resumed = bool(o_res or r_res)
    for key in sorted(set(o_tr) | set(r_tr), key=lambda k: (k[1], k[0])):
        a, b = o_tr.get(key), r_tr.get(key)
        if a is None or b is None:
            item = {"kind": "train", "steps": list(key), "only_in": "original" if b is None else "replay"}
            (not_comparable if resumed else diffs).append(item)
            continue
        if a["loss"] != b["loss"]:
            diffs.append({"kind": "train", "steps": list(key), "epoch": a["epoch"], "key": "loss",
                          "original": a["loss"], "replay": b["loss"]})
        for k in sorted((set(a) & set(b)) - {"loss", "kind", *TIMING}):
            if a[k] != b[k]:
                others.append({"kind": "train", "steps": list(key), "key": k, "original": a[k], "replay": b[k]})
    o_by, r_by = {e["epoch"]: e for e in o_ev}, {e["epoch"]: e for e in r_ev}
    n_ema = 0
    for ep in sorted(set(o_by) | set(r_by)):
        a, b = o_by.get(ep), r_by.get(ep)
        if a is None or b is None:
            diffs.append({"kind": "val", "epoch": ep, "only_in": "original" if b is None else "replay"})
            continue
        ema_keys = sorted(k for k in a if k.startswith(("auc_ema", "loss_ema")))
        n_ema += len(ema_keys)
        for k in ("loss", "auc", "objective", *ema_keys):
            if a.get(k) != b.get(k):
                diffs.append({"kind": "val", "epoch": ep, "step": a.get("step"), "key": k, "original": a.get(k),
                              "replay": b.get(k)})
        for k in sorted((set(a) & set(b)) - {"loss", "auc", "objective", "kind", "split", *ema_keys, *TIMING}):
            if a[k] != b[k]:
                others.append({"kind": "val", "epoch": ep, "key": k, "original": a[k], "replay": b[k]})

    def at(x: dict) -> int:
        return x["steps"][1] if "steps" in x else int(x["epoch"]) * spe

    diffs.sort(key=at)
    status = "differs" if diffs else ("equal where comparable" if not_comparable else "equal")
    return {"status": status, "first_difference": diffs[0] if diffs else None, "differences": len(diffs),
            "train_compared": len(set(o_tr) & set(r_tr)), "val_compared": len(set(o_by) & set(r_by)),
            "ema_values_compared": n_ema, "not_comparable": not_comparable, "other_keys_differ": others[:20],
            "other_keys_differ_count": len(others), "original_resumes": o_res, "replay_resumes": r_res}


def rule1_e023(root: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, (label, orig, rep) in REPLAYS.items():
        so, sr = run_state(root, orig), run_state(root, rep)
        entry: dict[str, Any] = {"label": label, "original": orig.run_id, "replay": rep.run_id, "replay_state": sr}
        if so != DONE:
            raise ReadoutError(f"{orig.label}: the original run {orig.run_id} is {so}")
        if sr != DONE:
            entry["status"] = NO_VERDICT if seed_status(sr) == NO_VERDICT else PENDING
        else:
            for spec in (orig, rep):
                d = run_path(root, spec)
                check_run(d, spec, history(d))
            entry.update(compare_replay(run_path(root, orig), run_path(root, rep)))
        out[key] = entry
    st = [e["status"] for e in out.values()]
    if "differs" in st:
        verdict = "fails"
    elif NO_VERDICT in st:
        verdict = NO_VERDICT
    elif PENDING in st:
        verdict = PENDING
    elif all(s == "equal" for s in st):
        verdict = "holds"
    else:
        verdict = "holds where comparable"
    return {"replays": out, "verdict": verdict}


# ---------------------------------------------------------------- E023 rules 2 and 3: single steps
_DIAG_CACHE: dict[tuple, dict] = {}


def _window(r: dict, params: list[str] | None, label: str) -> dict[str, Any]:
    """One 'window' record as arrays, checked: one value per step for every parameter tensor, and its loss_max,
    loss_mean and update_rms_max are those of its steps."""
    step, k = int(r["step"]), int(r["n_steps"])
    if params is None:
        raise ReadoutError(f"{label}: a diagnostics window before any 'start' record")
    ls, us = r.get("loss_steps"), r.get("update_rms_steps")
    if ls is None or us is None:
        raise ReadoutError(f"{label}: the diagnostics window at step {step:,} has no per-step values (loss_steps, "
                           "update_rms_steps), which E023's rules 2 and 3 read")
    if len(ls) != k or list(us) != params or any(len(v) != k for v in us.values()):
        raise ReadoutError(f"{label}: the diagnostics window at step {step:,} does not hold one value per step for "
                           f"each of its {k} steps and every parameter tensor")
    loss = np.array([np.nan if v is None else v for v in ls], dtype=np.float64)
    rms = np.array([[np.nan if v is None else v for v in us[n]] for n in params], dtype=np.float64)
    bad = []
    if np.isfinite(loss).all():
        if r["loss_max"] != float(loss.max()):
            bad.append("loss_max")
        if not math.isclose(r["loss_mean"], float(loss.mean()), rel_tol=1e-5):
            bad.append("loss_mean")
    top = r.get("update_rms_max") or {}
    for j, n in enumerate(params):
        if top.get(n) is not None and np.isfinite(rms[j]).all() and top[n] != float(rms[j].max()):
            bad.append(f"update_rms_max of {n}")
    if bad:
        raise ReadoutError(f"{label}: the diagnostics window at step {step:,}: {', '.join(bad)} not that of its steps")
    return {"step": step, "first": step - k + 1, "n": k, "loss_mean": float(r["loss_mean"]), "loss": loss, "rms": rms}


def diagnostics_of(d: Path, label: str) -> dict[str, Any]:
    """diagnostics.jsonl of a completed run with the resume rewinds applied (as higgs.diagnostics.read_records), as
    arrays: per window its first and last step and mean batch loss; per step, from step 1, the batch loss ('loss') and
    every parameter tensor's update RMS ('rms', [tensor, step]); the probes. The windows must be back to back from step
    25 and hold every step's values."""
    path = d / "diagnostics.jsonl"
    key = (str(path), path.stat().st_mtime_ns, path.stat().st_size)
    if key in _DIAG_CACHE:
        return _DIAG_CACHE[key]
    starts: list[dict] = []
    W: list[dict] = []
    P: list[dict] = []
    params: list[str] | None = None
    with open(path) as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            kind = r.get("kind")
            if kind == "resume":  # a resumed session writes again what followed its checkpoint
                cut = int(r["from_step"])
                W = [w for w in W if w["step"] <= cut]
                P = [p for p in P if p["step"] <= cut]
            elif kind == "start":
                starts.append(r)
                params = params or list(r["params"])
            elif kind == "window":
                W.append(_window(r, params, label))
            elif kind == "probe":
                P.append(r)
    if not starts or not W:
        raise ReadoutError(f"{label}: diagnostics.jsonl has no 'start' or no 'window' record")
    weights = list(starts[0]["weight_matrices"])
    if any(list(s["weight_matrices"]) != weights or list(s["params"]) != params or s["window_steps"] != WINDOW_STEPS
           for s in starts):
        raise ReadoutError(f"{label}: diagnostics sessions differ in parameters or window length "
                           f"(the rule is written for {WINDOW_STEPS}-step windows)")
    if FIRST_LAYER not in weights:
        raise ReadoutError(f"{label}: no weight matrix {FIRST_LAYER} (rule 3's first hidden layer)")
    steps = [w["step"] for w in W]
    if steps != [WINDOW_STEPS * (i + 1) for i in range(len(W))] and not (
            steps[:-1] == [WINDOW_STEPS * (i + 1) for i in range(len(W) - 1)] and len(W) > 1 and steps[-1] > steps[-2]):
        raise ReadoutError(f"{label}: the diagnostics windows are not back to back from step {WINDOW_STEPS}")
    if any(w["n"] != WINDOW_STEPS for w in W[:-1]) or W[-1]["first"] != (steps[-2] + 1 if len(W) > 1 else 1):
        raise ReadoutError(f"{label}: the diagnostics windows do not cover every step once (a window other than the "
                           f"last with fewer than {WINDOW_STEPS} steps)")
    out = {"windows": {"first": np.array([w["first"] for w in W]), "last": np.array(steps),
                       "loss_mean": np.array([w["loss_mean"] for w in W], dtype=np.float64)},
           "loss": np.concatenate([w["loss"] for w in W]), "rms": np.concatenate([w["rms"] for w in W], axis=1),
           "params": params, "weights": weights, "probes": P}
    while len(_DIAG_CACHE) >= 8:  # the arrays of a 120-epoch 5x512 run take about 0.12 GB
        _DIAG_CACHE.pop(next(iter(_DIAG_CACHE)))
    _DIAG_CACHE[key] = out
    return out


def window_bars(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per window, the mean and standard deviation (ddof 1) of the 400 window means immediately before it; NaN for a
    window with fewer (its bar does not exist, so it is never above it)."""
    n = len(x)
    mean, sd = np.full(n, np.nan), np.full(n, np.nan)
    if n > BAR_WINDOWS:
        V = sliding_window_view(x, BAR_WINDOWS)[:n - BAR_WINDOWS]  # V[j]: the 400 windows before window j + 400
        for a in range(0, len(V), 4096):
            blk = V[a:a + 4096]
            mean[BAR_WINDOWS + a:BAR_WINDOWS + a + len(blk)] = blk.mean(axis=1)
            sd[BAR_WINDOWS + a:BAR_WINDOWS + a + len(blk)] = blk.std(axis=1, ddof=1)
    return mean, sd


class StepBars:
    """Whether a step's batch loss exceeds the mean of the 10,000 batch losses immediately before it by more than 3.2
    of their standard deviations (ddof 1). A step with fewer predecessors, or past the last step, does not."""

    def __init__(self, loss: np.ndarray):
        self.loss, self._above = loss, {}

    def bar(self, s: int) -> tuple[float, float] | None:
        if s - 1 < BAR_STEPS or s > len(self.loss):
            return None
        h = self.loss[s - 1 - BAR_STEPS:s - 1]
        return float(h.mean()), float(h.std(ddof=1))

    def above(self, s: int) -> bool:
        if s not in self._above:
            b = self.bar(s)
            self._above[s] = b is not None and bool(self.loss[s - 1] > b[0] + ONSET_SD * b[1])
        return self._above[s]

    def describe(self, s: int) -> dict[str, Any]:
        m, sd = self.bar(s)
        return {"step": s, "loss": float(self.loss[s - 1]), "bar_mean": m, "bar_sd": sd,
                "z": _z(float(self.loss[s - 1]), m, sd)}


def _z(x: float, m: float, sd: float) -> float:
    return (x - m) / sd if sd > 0 else (math.inf if x > m else 0.0)


def group_starts(above: np.ndarray, first: np.ndarray, last: np.ndarray, lo: int, hi: int) -> np.ndarray:
    """The first windows of the runs of 4 consecutive windows whose steps all lie in [lo, hi] and of which at least 2
    are above their bar, in order."""
    if len(above) < GROUP_WINDOWS:
        return np.array([], dtype=np.int64)
    k = np.ones(GROUP_WINDOWS, dtype=np.int64)
    inside = np.convolve(((first >= lo) & (last <= hi)).astype(np.int64), k, mode="valid") == GROUP_WINDOWS
    hits = np.convolve(above.astype(np.int64), k, mode="valid") >= GROUP_MIN
    return np.nonzero(inside & hits)[0]


def group_regions(starts: np.ndarray, above: np.ndarray, first: np.ndarray, last: np.ndarray) -> list[dict]:
    """Onset groups merged where they overlap, each by its windows above their bar (first, last, how many)."""
    spans: list[list[int]] = []
    for i in starts.tolist():
        if spans and i <= spans[-1][1] + GROUP_WINDOWS - 1:
            spans[-1][1] = i
        else:
            spans.append([i, i])
    out = []
    for a, b in spans:
        hit = a + np.nonzero(above[a:b + GROUP_WINDOWS])[0]
        out.append({"first_step": int(first[hit[0]]), "last_step": int(last[hit[-1]]), "windows_above": int(len(hit))})
    return out


def first_event(c: dict, vr: list[dict]) -> dict[str, Any] | None:
    """The earlier of the first training record after epoch 1 with a running BCE of at least 0.68 and the first val
    evaluation after epoch 1 below 0.6 (collapse()'s), by its last step; None if the run has neither."""
    cands = []
    t = c["first_train_record_ge_068"]
    if t:
        cands.append({"step": int(t["step"]), "by": "training record", "epoch": int(t["epoch"]),
                      "value": float(t["loss"])})
    if c["low_auc_epochs"]:
        e = c["low_auc_epochs"][0]
        r = next(r for r in vr if int(r["epoch"]) == e)
        cands.append({"step": int(r["step"]), "by": "val AUC", "epoch": int(e), "value": float(r["auc"])})
    return min(cands, key=lambda x: x["step"]) if cands else None


def find_onset(D: dict, spe: int, event: int | None) -> dict[str, Any]:
    """Rule 2's onset group, onset window and onset step for a collapse whose first event is at step ``event``, and
    every onset group of the run after epoch 1 (for context)."""
    win, loss = D["windows"], D["loss"]
    x, first, last = win["loss_mean"], win["first"], win["last"]
    mean, sd = window_bars(x)
    with np.errstate(invalid="ignore"):
        above = x > mean + ONSET_SD * sd  # False where the bar does not exist
    after1 = spe + 1  # the first step of epoch 2
    out: dict[str, Any] = {
        "groups_in_run": group_regions(group_starts(above, first, last, after1, len(loss)), above, first, last),
        "group": None, "onset_step": None, "onset_fallback": None}
    if event is None:
        out["why"] = "no first event: the run does not collapse"
        return out
    lo = max(after1, event - LOOKBACK_STEPS + 1)
    out["lookback"] = [lo, event]
    starts = group_starts(above, first, last, lo, event)
    if not len(starts):
        out["why"] = f"no onset group within steps {lo:,}-{event:,}"
        return out
    i = int(starts[0])
    j = i + int(np.argmax(above[i:i + GROUP_WINDOWS]))  # the onset window: the group's first window above its bar

    def window(k: int) -> dict[str, Any]:
        return {"steps": [int(first[k]), int(last[k])], "loss_mean": float(x[k]), "bar_mean": float(mean[k]),
                "bar_sd": float(sd[k]), "z": _z(float(x[k]), float(mean[k]), float(sd[k])), "above": bool(above[k])}

    out["group"] = {"windows": [window(k) for k in range(i, i + GROUP_WINDOWS)], "onset_window": window(j),
                    "above": int(above[i:i + GROUP_WINDOWS].sum())}
    bars = StepBars(loss)
    a, b = int(first[j - 1] if j > 0 else first[j]), int(last[j])
    out["search"], out["single_steps_above"] = [a, b], []
    for s in range(a, b + 1):
        if not bars.above(s):
            continue
        nxt = next((t for t in range(s + 1, s + FOLLOW_STEPS + 1) if bars.above(t)), None)
        if nxt is None:  # above its bar, but no second deviation within 9 steps: not an onset step
            out["single_steps_above"].append(s)
            continue
        out.update(onset_step=s, onset_fallback=False, onset_detail=bars.describe(s), second_step=nxt)
        break
    else:
        out.update(onset_step=int(first[j]), onset_fallback=True, onset_detail=None, second_step=None)
    out["why"] = "onset group and onset step" + (" (fallback: the onset window's first step)"
                                                 if out["onset_fallback"] else "")
    return out


def spike_steps(D: dict, names: list[str]) -> np.ndarray:
    """Per step (index step - 1): whether the update RMS of one of ``names`` is at least 2.3."""
    idx = [D["params"].index(n) for n in names]
    return (D["rms"][idx] >= RMS_SPIKE).any(axis=0)


def _spiking(D: dict, names: list[str], t: int) -> dict[str, float]:
    return {n: float(D["rms"][D["params"].index(n), t - 1]) for n in names
            if D["rms"][D["params"].index(n), t - 1] >= RMS_SPIKE}


def rule2_collapse(D: dict, names: list[str], on: dict, spe: int) -> dict[str, Any]:
    """Rule 2 on one collapse with RMS spikes counted in ``names``: the precursors, the chance rate p, and whether
    the collapse counts (an onset group and p below 0.1)."""
    out: dict[str, Any] = {"tensors": len(names), "counts": False, "precursor": False, "precursors": [], "p": None}
    o = on.get("onset_step")
    if o is None:
        out["why"] = on["why"]
        return out
    spk = spike_steps(D, names)
    S = len(spk)
    out["precursors"] = [{"step": t, "lead": o - t, "tensors": _spiking(D, names, t)}
                         for t in range(o - LEAD_MAX, o - LEAD_MIN + 1) if 1 <= t <= S and spk[t - 1]]
    out["precursor"] = bool(out["precursors"])
    out["at_onset"] = _spiking(D, names, o) if o <= S else {}  # lead 0: not a precursor
    lo, hi = spe + CHANCE_FROM, o - CHANCE_TO_BEFORE
    out["chance_steps"] = [lo, hi]
    if hi < lo:
        out["why"] = (f"p undefined: no step from the ninth of epoch 2 ({lo:,}) to 1,000 steps before the onset step "
                      f"({hi:,})")
        return out
    c = np.concatenate([[0], np.cumsum(spk, dtype=np.int64)])  # c[k]: spikes in steps 1..k
    s = np.arange(lo, hi + 1)
    hit = (c[s - 1] - c[s - 1 - LEAD_MAX]) > 0  # a spike at one of the steps s - 8 .. s - 1
    out.update(p=float(hit.mean()), p_hits=int(hit.sum()), p_steps=int(len(s)))
    out["counts"] = out["p"] < P_MAX
    out["why"] = "counts" if out["counts"] else f"p {out['p']:.4f} is not below {P_MAX}"
    return out


def spike_timeline(D: dict, names: list[str], o: int, spe: int) -> dict[str, Any]:
    """Rule 3: the weight matrices of the earliest RMS spike in the 1,000 steps before the onset step; per weight
    matrix its first spike from epoch 2 on and its last before the onset step; the last spike before the onset step
    and its lead."""
    per = {}
    for n in names:
        sp = np.nonzero(D["rms"][D["params"].index(n)] >= RMS_SPIKE)[0] + 1
        later, before = sp[sp >= spe + 1], sp[sp < o]
        per[n] = {"first_from_epoch2": int(later[0]) if len(later) else None,
                  "last_before_onset": int(before[-1]) if len(before) else None,
                  "lead_of_last": int(o - before[-1]) if len(before) else None,
                  "in_1000_before_onset": int(((sp >= o - BLOCK_STEPS) & (sp < o)).sum())}
    spk = spike_steps(D, names)
    near = np.nonzero(spk[max(0, o - 1 - BLOCK_STEPS):o - 1])[0] + max(1, o - BLOCK_STEPS)
    before = np.nonzero(spk[:o - 1])[0] + 1
    last = int(before[-1]) if len(before) else None
    return {"per_matrix": per,
            "earliest_in_1000_before_onset": ({"step": int(near[0]), "tensors": _spiking(D, names, int(near[0]))}
                                              if len(near) else None),
            "last_before_onset": ({"step": last, "lead": o - last, "tensors": _spiking(D, names, last)}
                                  if last else None)}


def _top(a: np.ndarray) -> float:
    return float(np.max(np.where(np.isnan(a), -np.inf, a))) if len(a) else -math.inf


def slower_precursor(D: dict, names: list[str], o: int, spe: int) -> dict[str, Any]:
    """Rule 3: per weight matrix, whether its largest update RMS in the 1,000 steps before the onset step is at least
    2.3 and above the maximum of each earlier 1,000-step block (blocks counted back from the onset step, from the
    start of epoch 2); the chance bound m/(n + 1)."""
    if o - BLOCK_STEPS < spe + 1:
        return {"assessed": False, "why": "the 1,000 steps before the onset step start before epoch 2"}
    n_blocks = (o - spe - 1) // BLOCK_STEPS - 1  # blocks k = 1..n before the pre-onset block, each from epoch 2 on
    per = {}
    for name in names:
        r = D["rms"][D["params"].index(name)]
        block = [_top(r[o - 1 - BLOCK_STEPS * (k + 1):o - 1 - BLOCK_STEPS * k]) for k in range(n_blocks + 1)]
        top0, earlier = block[0], block[1:]
        per[name] = {"pre_onset_max": top0, "earlier_max": max(earlier) if earlier else None,
                     "slower": bool(top0 >= RMS_SPIKE and all(top0 > e for e in earlier))}
    return {"assessed": True, "blocks_before": n_blocks, "chance_bound": len(names) / (n_blocks + 1),
            "matrices": per, "slower": [n for n in names if per[n]["slower"]]}


def deaths(P: list[dict], o: int | None, spk: np.ndarray) -> dict[str, Any]:
    """Rule 3: per hidden layer the first probe with a dead share of at least 50% and 99%, against the onset step and
    the last weight-matrix RMS spike at or before that probe; the order in which the layers die (99%)."""
    spikes = np.nonzero(spk)[0] + 1
    layers: dict[int, dict] = {}
    for p in P:
        for L in p["layers"]:
            e = layers.setdefault(int(L["layer"]), {str(v): None for v in DEAD_LEVELS})
            for v in DEAD_LEVELS:
                if e[str(v)] is None and L["dead"] is not None and L["dead"] >= v:
                    t = int(p["step"])
                    k = int(np.searchsorted(spikes, t, side="right"))
                    ls = int(spikes[k - 1]) if k else None
                    e[str(v)] = {"step": t, "epoch": int(p["epoch"]) + 1,
                                 "from_onset": (t - o) if o is not None else None,
                                 "last_spike": ls, "from_last_spike": (t - ls) if ls is not None else None}
    order = sorted((k for k in layers if layers[k]["0.99"]), key=lambda k: (layers[k]["0.99"]["step"], k))
    return {"layers": layers, "death_order": order}


VARIANTS = {"rule2": "weights", "rule2_first_layer": "first", "rule2_all_tensors": "params"}


def diagnostics_rules(root: Path, spec: Spec) -> dict[str, Any]:
    """Rules 2 and 3 on one replayed collapse (or the depth-8 seed)."""
    state = run_state(root, spec)
    if state != DONE:
        return {"label": spec.label, "run": spec.run_id, "state": state, "status": seed_status(state)}
    d = run_path(root, spec)
    m = measure(root, spec)  # the run's checks (config hash, evaluations, issue metric) and I003's measures
    vr = val_records(d)
    spe = int(vr[0]["step"]) // int(vr[0]["epoch"])
    event = first_event(m, vr)
    D = diagnostics_of(d, spec.label)
    on = find_onset(D, spe, event["step"] if event else None)
    sets = {"weights": D["weights"], "first": [FIRST_LAYER], "params": D["params"]}
    out: dict[str, Any] = {"label": spec.label, "run": spec.run_id, "state": state, "status": DONE,
                           "steps_per_epoch": spe, "first_event": event, "onset": on, "steps": int(len(D["loss"])),
                           "windows": int(len(D["windows"]["last"])), "probes": len(D["probes"]),
                           "low_auc_epochs": m["low_auc_epochs"], "collapsed": m["collapsed"]}
    for key, which in VARIANTS.items():
        out[key] = rule2_collapse(D, sets[which], on, spe)
    o = on["onset_step"]
    out["rule3"] = {"deaths": deaths(D["probes"], o, spike_steps(D, D["weights"])),
                    "spikes": spike_timeline(D, D["weights"], o, spe) if o is not None else None,
                    "slower_precursor": slower_precursor(D, D["weights"], o, spe) if o is not None else None}
    return out


def rule2_outcome(counted: int, with_precursor: int) -> str:
    if counted >= 2 and with_precursor >= 2:
        return FOLLOW_UP
    return SET_ASIDE if counted >= 2 else UNTESTED


def rule2_e023(per_run: dict[str, dict], key: str) -> dict[str, Any]:
    """Rule 2's verdict over the replayed collapses: decided once every outcome of the replays still open (each can
    count with a precursor, count without one, or not count) gives the same verdict."""
    done = [r for r in per_run.values() if r["status"] == DONE]
    n_open = len(per_run) - len(done)
    counted = sum(1 for r in done if r[key]["counts"])
    with_pre = sum(1 for r in done if r[key]["counts"] and r[key]["precursor"])
    possible = {rule2_outcome(counted + a + b, with_pre + b) for a in range(n_open + 1) for b in range(n_open + 1 - a)}
    return {"counted": counted, "with_precursor": with_pre, "of": len(per_run), "open": n_open,
            "verdict": possible.pop() if len(possible) == 1 else PENDING}


# ---------------------------------------------------------------- the readout
def readout(root: Path) -> dict[str, Any]:
    bar = e014_bar(root)
    r1 = rule1_e023(root)
    diag = {key: diagnostics_rules(root, rep) for key, (_, _, rep) in REPLAYS.items()}
    depth8 = diagnostics_rules(root, DEPTH8)
    applied = r1["verdict"] == "holds"
    return {"root": str(root), "e014": bar,
            "E023": {"record": RECORDS["E023"], "rule1": r1, "diagnostics": diag, "depth8": depth8,
                     **{key: rule2_e023(diag, key) for key in VARIANTS}},
            "applied": applied, "common": common_rule(root, bar["bar"]), "E027": e027_rule(root)}


def _f(x, nd=4) -> str:
    return "-" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def _seed_line(m: dict) -> str:
    if m["status"] != DONE:
        return f"{m['label']:<13} {m['run']:<32} {m['state']}"
    why = []
    if m["low_auc_epochs"]:
        why.append(f"val AUC < 0.6 at epochs {m['low_auc_epochs'][:6]}{'...' if len(m['low_auc_epochs']) > 6 else ''}")
    if m["first_train_record_ge_068"]:
        t = m["first_train_record_ge_068"]
        why.append(f"train BCE >= 0.68 at step {t['step']:,} (epoch {t['epoch']})")
    if m["auc_fall_max"] >= FAIL_FALL:
        why.append(f"auc_fall_max >= {FAIL_FALL}")
    return (f"{m['label']:<13} {m['run']:<32} {'FAIL' if m['fails'] else 'pass'}  auc_fall_max "
            f"{m['auc_fall_max']:.4f} (epoch {m['auc_fall_epoch']})  final val AUC {m['final_auc']:.5f}"
            + (f"  [{'; '.join(why)}]" if why else "") + (f"  resumed {m['resumes']}x" if m["resumes"] else ""))


def _steps(xs: list[int], k: int = 8) -> str:
    return ", ".join(f"{x:,}" for x in xs[:k]) + (f" ... ({len(xs)} in all)" if len(xs) > k else "")


def _n(x: int | None) -> str:
    return "-" if x is None else f"{x:,}"


def _tensors(t: dict[str, float]) -> str:
    return ", ".join(f"{n} {v:.2f}" for n, v in t.items()) or "none"


VARIANT_TITLES = {"rule2": "weight matrices", "rule2_first_layer": "first hidden layer",
                  "rule2_all_tensors": "every tensor"}


def render_e023_diagnostics(e: dict[str, Any]) -> list[str]:
    """E023's rules 2 and 3, per replayed collapse and for the depth-8 seed."""
    L: list[str] = []
    v = e["rule2"]
    opened = f"; {v['open']} pending" if v["open"] else ""
    L.append(f"E023 rule 2 (single steps; RMS spikes in any weight matrix): {v['counted']} of {v['of']} replayed "
             f"collapses count, {v['with_precursor']} of them with a precursor{opened} -> {v['verdict'].upper()}"
             + ("" if v["verdict"] == PENDING else " (update clipping, a larger epsilon and gradient-norm clipping)"))
    for key, title in (("rule2_first_layer", "the first hidden layer's RMS alone"),
                       ("rule2_all_tensors", "every parameter tensor, biases included")):
        v = e[key]
        L.append(f"E023 rule 3, rule 2 with {title} (descriptive): {v['counted']} count, {v['with_precursor']} with "
                 f"a precursor -> {v['verdict']}")
    for key, r in list(e["diagnostics"].items()) + [("depth-8 s3 (reported, not counted)", e["depth8"])]:
        if r["status"] != DONE:
            L.append(f"  {key}: {r['run']} {r['state']}")
            continue
        ev, on = r["first_event"], r["onset"]
        L.append(f"  {key}: {r['steps']:,} steps, {r['windows']:,} windows, {r['probes']} probes; "
                 + (f"first event at step {ev['step']:,} ({ev['by']} {ev['value']:.4f}, epoch {ev['epoch']}); "
                    f"look-back steps {on['lookback'][0]:,}-{on['lookback'][1]:,}" if ev else
                    "no first event (the run does not collapse)"))
        g = on["group"]
        if g is None:
            L.append(f"      no onset: {on['why']}; does not count")
        else:
            w = g["onset_window"]
            L.append(f"      onset group: windows {g['windows'][0]['steps'][0]:,}-{g['windows'][-1]['steps'][1]:,} "
                     f"({g['above']} of {GROUP_WINDOWS} above their bar); onset window {w['steps'][0]:,}-"
                     f"{w['steps'][1]:,}: mean batch loss {w['loss_mean']:.4f} against {w['bar_mean']:.4f} +- "
                     f"{w['bar_sd']:.4f} (z {w['z']:.1f})")
            if on["onset_fallback"]:
                L.append(f"      onset step {on['onset_step']:,}: FALLBACK to the onset window's first step (no step "
                         f"from {on['search'][0]:,} to {on['search'][1]:,} is above its bar with a second within "
                         f"{FOLLOW_STEPS} steps)")
            else:
                od = on["onset_detail"]
                L.append(f"      onset step {od['step']:,}: batch loss {od['loss']:.4f} against {od['bar_mean']:.4f} "
                         f"+- {od['bar_sd']:.4f} (z {od['z']:.1f}); second deviation at step {on['second_step']:,}")
            if on["single_steps_above"]:
                L.append(f"      above their bar but with no second within {FOLLOW_STEPS} steps (not onset steps): "
                         f"steps {_steps(on['single_steps_above'])}")
            for vk, title in VARIANT_TITLES.items():
                rr = r[vk]
                pre = "; ".join(f"step {p['step']:,} (lead {p['lead']}) {_tensors(p['tensors'])}"
                                for p in rr["precursors"]) or "none"
                p = (f"p {rr['p']:.4f} ({rr['p_hits']:,} of {rr['p_steps']:,} steps s = {rr['chance_steps'][0]:,}-"
                     f"{rr['chance_steps'][1]:,})" if rr["p"] is not None else "p undefined")
                L.append(f"      [{title}] precursors (1-{LEAD_MAX} steps before): {pre}; at the onset step "
                         f"(lead 0, not counted): {_tensors(rr['at_onset'])}; {p} -> "
                         + ("counts" + (", with a precursor" if rr["precursor"] else ", no precursor")
                            if rr["counts"] else f"does not count ({rr['why']})"))
        groups = on["groups_in_run"]
        L.append(f"      onset groups anywhere after epoch 1 (context): " + ("; ".join(
            f"steps {x['first_step']:,}-{x['last_step']:,} ({x['windows_above']} windows above)"
            for x in groups[:12]) + (f" ... ({len(groups)} in all)" if len(groups) > 12 else "") if groups else "none"))
        r3 = r["rule3"]
        sp = r3["spikes"]
        if sp is not None:
            first = sp["earliest_in_1000_before_onset"]
            last = sp["last_before_onset"]
            L.append("      rule 3: earliest RMS spike in the 1,000 steps before the onset step: "
                     + (f"step {first['step']:,} {_tensors(first['tensors'])}" if first else "none")
                     + "; last RMS spike before the onset step: "
                     + (f"step {last['step']:,} (lead {last['lead']:,}) {_tensors(last['tensors'])}" if last else "none"))
            L.append("      per weight matrix, first spike from epoch 2 / last before the onset step: " + "; ".join(
                f"{n} {_n(x['first_from_epoch2'])} / {_n(x['last_before_onset'])}" for n, x in sp["per_matrix"].items()))
        slow = r3["slower_precursor"]
        if slow is not None:
            if slow["assessed"]:
                L.append(f"      slower precursor ({slow['blocks_before']} earlier 1,000-step blocks; chance bound "
                         f"{len(slow['matrices'])}/{slow['blocks_before'] + 1} = {slow['chance_bound']:.3f}): "
                         + "; ".join(f"{n} {x['pre_onset_max']:.2f} against at most {_f(x['earlier_max'], 2)}"
                                     f"{' YES' if x['slower'] else ''}" for n, x in slow["matrices"].items()))
            else:
                L.append(f"      slower precursor not assessed: {slow['why']}")
        for layer, lv in sorted(r3["deaths"]["layers"].items()):
            parts = [f"dead >= {int(float(k) * 100)}% at step {x['step']:,} (epoch {x['epoch']}"
                     + (f", onset step {x['from_onset']:+,}" if x["from_onset"] is not None else "")
                     + (f", last RMS spike {x['from_last_spike']:,} steps before" if x["last_spike"] else "") + ")"
                     if x else f"dead >= {int(float(k) * 100)}% never" for k, x in lv.items()]
            L.append(f"      hidden layer {layer}: {'; '.join(parts)}")
        L.append(f"      order of death (dead >= 99%): {r3['deaths']['death_order'] or 'no layer dies'}; val AUC below "
                 f"0.6 at epochs {r['low_auc_epochs'][:8]}")
    return L


def render(res: dict[str, Any]) -> str:
    L: list[str] = []
    e = res["E023"]
    L.append("I003 screen readout (E023-E027), from each run's whole history")
    b = res["e014"]
    L.append(f"E014 (bed D's control): final val AUC {', '.join(f'{a:.5f}' for a in b['aucs'])}; mean {b['mean']:.5f}, "
             f"SD {b['sd']:.5f}, rule-2 bar {b['bar']:.5f}")
    L.append("")
    L.append(f"E023 rule 1 (replays equal their originals): {e['rule1']['verdict'].upper()}")
    for key, r in e["rule1"]["replays"].items():
        if r["status"] in (PENDING, NO_VERDICT):
            L.append(f"  {key} ({r['label']}): replay {r['replay']} {r['replay_state']}")
            continue
        L.append(f"  {key} ({r['label']}): {r['status']}; {r['train_compared']} training records, {r['val_compared']} "
                 f"val evaluations, {r['ema_values_compared']} EMA values compared")
        if r["first_difference"]:
            L.append(f"    first difference: {json.dumps(r['first_difference'])} ({r['differences']} in all)")
        if r["not_comparable"]:
            L.append(f"    {len(r['not_comparable'])} training records not comparable (resumed at steps "
                     f"{r['replay_resumes'] or r['original_resumes']}): {json.dumps(r['not_comparable'][:4])}")
        if r["other_keys_differ_count"]:
            L.append(f"    outside the rule, {r['other_keys_differ_count']} other values differ, first "
                     f"{json.dumps(r['other_keys_differ'][0])}")
    if e["rule1"]["verdict"] == "fails":
        L.append("  -> E024-E027 are compared with controls rerun under the current code, in a follow-up queue, "
                 "before any of their rules is applied")
    elif e["rule1"]["verdict"] == "holds":
        L.append("  -> the existing runs are the screen's controls: E015 s1-3 (A), E020 s1-3 (C), E014 s1-3 (D), "
                 "E008 s1-2 with E023's seed 3 (B)")
    L.append("")
    L.extend(render_e023_diagnostics(e))
    L.append("")
    c = res["common"]
    applied = res["applied"]
    L.append("E024-E026, the common rule" + ("" if applied else
                                              f" -- NOT APPLIED (E023 rule 1: {e['rule1']['verdict']}); numbers only"))
    for k, a in c["arms"].items():
        L.append(f"  {k} {a['label']}: {a['verdict'].upper()}  (rule 1: A {a['rule1']['A']['verdict']}, "
                 f"C {a['rule1']['C']['verdict']}; rule 2 (D): {a['rule2']['verdict']}, mean val AUC "
                 f"{_f(a['rule2']['mean_auc'], 5)} against {a['rule2']['bar']:.5f}); mean auc_fall_max over the 6 "
                 f"collapse-bed seeds {_f(a['mean_fall_6'])}")
        for bed in ("A", "C", "D"):
            for m in a["seeds"][bed]:
                L.append(f"      {_seed_line(m)}")
    ch = c["choice"]
    L.append(f"  choice: {ch['note']}" + ("" if applied else " (not applied)"))
    L.append("")
    t = res["E027"]
    L.append(f"E027 (bed B, depth 8): {t['rule1']['verdict'].upper()} ({t['rule1']['fails']} of 3 seeds fail)"
             + ("" if applied else f" -- NOT APPLIED (E023 rule 1: {e['rule1']['verdict']})"))
    for m in t["seeds"]:
        L.append(f"      {_seed_line(m)}")
    L.append("    bed B's controls:")
    for m in t["controls"]:
        L.append(f"      {_seed_line(m)}")
    L.append("    E006 (5x512, lr 2e-3), final val AUC: " + ", ".join(
        f"s{m['run'][-1]} {m['final_auc']:.5f}" if m["status"] == DONE else f"{m['run']} {m['state']}"
        for m in t["e006"]))
    return "\n".join(L)


# ---------------------------------------------------------------- --controls
def controls(root: Path) -> tuple[list[str], bool]:
    """The existing control runs against the numbers the records state (E024's test beds, E027, E023)."""
    lines, ok = [], True

    def check(label: str, got: str, want: str) -> None:
        nonlocal ok
        good = got == want
        ok &= good
        lines.append(f"[{'ok' if good else 'MISMATCH'}] {label}: {got}" + ("" if good else f" (stated {want})"))

    def ms(specs: list[Spec]) -> list[dict]:
        out = [measure(root, s) for s in specs]
        for m in out:
            if m["status"] != DONE:
                raise ReadoutError(f"{m['label']}: {m['run']} is {m['state']}")
            lines.append("     " + _seed_line(m))
        return out

    def rng(v: list[float]) -> str:
        return f"{min(v):.4f}-{max(v):.4f}"

    e015, e020, e014 = ms(BEDS["A"][2]), ms(BEDS["C"][2]), ms(BEDS["D"][2])
    e008 = ms(BED_B[:2])
    check("E015 s1-3 (bed A): failing seeds", f"{sum(m['fails'] for m in e015)} of 3", "3 of 3")
    check("E015 auc_fall_max", rng([m["auc_fall_max"] for m in e015]), "0.3121-0.3433")
    check("E020 s1-3 (bed C): failing seeds", f"{sum(m['fails'] for m in e020)} of 3", "3 of 3")
    check("E020 auc_fall_max by seed", ", ".join(f"{m['auc_fall_max']:.4f}" for m in e020), "0.0215, 0.3318, 0.3709")
    check("E008 s1-2 (bed B): failing seeds", f"{sum(m['fails'] for m in e008)} of 2", "2 of 2")
    check("E008 auc_fall_max", rng([m["auc_fall_max"] for m in e008]), "0.3109-0.3547")
    check("E014 s1-3 (bed D): failing seeds", f"{sum(m['fails'] for m in e014)} of 3", "0 of 3")
    check("E014 auc_fall_max", rng([m["auc_fall_max"] for m in e014]), "0.0013-0.0031")
    check("E014 final val AUC by seed", ", ".join(f"{m['final_auc']:.5f}" for m in e014), "0.88369, 0.88415, 0.88340")
    mean, sd = mean_sd([m["final_auc"] for m in e014])
    check("E014 mean, SD, bar", f"{mean:.5f}, {sd:.5f}, {mean - sd:.5f}", "0.88374, 0.00038, 0.88336")
    e006 = ms(E006_RUNS)
    check("E006 final val AUC (E027, descriptive)", ", ".join(f"{m['final_auc']:.5f}" for m in e006),
          "0.86403, 0.86494")
    for key, (label, orig, rep) in REPLAYS.items():
        (m,) = ms([orig])
        good = m["collapsed"] and not m["resumes"]
        lines.append(f"[{'ok' if good else 'MISMATCH'}] {key}, the original of a replay: "
                     f"{'collapses' if m['collapsed'] else 'does not collapse'}, resumed {m['resumes']} times")
        ok &= good
    return lines, ok


# ---------------------------------------------------------------- --selftest: fake run directories
FAKE_W = ["blocks.0.linear.weight", "blocks.1.linear.weight", "blocks.2.linear.weight", "out.weight"]
FAKE_B = ["blocks.0.linear.bias", "blocks.1.linear.bias", "blocks.2.linear.bias", "out.bias"]
FAKE_SPE, FAKE_LOG = 1_000, 250  # steps per epoch, training-log interval (fake runs)
# the real final val AUCs of E014 s1-3 and E006 s1-2 (eval/val.json), so that the fake comparators give the stated bar
E014_FINAL = (0.8836865316828946, 0.8841522816497496, 0.883396149947865)
E006_FINAL = (0.864029023594543, 0.8649389543336939)


FAKE_COLLAPSE_EPOCH = 35  # late enough for 400 windows of history and a 20,000-step look-back after epoch 1


def auc_series(epochs: int, kind: str, final: float = 0.884) -> list[float]:
    """Val AUC per epoch: 'ok' rises to ``final``; 'collapse' falls to 0.5 at epoch 35 and stays; 'recover' falls to
    0.47 at epochs 35-37 and recovers; 'dip' loses 0.06 at epoch 20 for one epoch (fails by auc_fall_max alone)."""
    a = [final - 0.03 * math.exp(-e / 4.0) for e in range(1, epochs + 1)]
    a[-1] = final
    c = FAKE_COLLAPSE_EPOCH - 1
    if kind == "collapse":
        a = a[:c] + [0.5] * (epochs - c)
    elif kind == "recover":
        a = a[:c] + [0.47, 0.48, 0.49] + a[c + 3:]
    elif kind == "dip":
        a[19] = a[18] - 0.06
    return a


def fake_run(root: Path, spec: Spec, kind: str = "ok", *, final: float = 0.884, diag: dict | None = None,
             cut: dict | None = None, loss_shift: dict | None = None, logged: bool = True) -> Path:
    """A completed fake run of ``spec`` with the real config (so that the hash checks pass). ``cut``: {"step": S,
    "crash": bool}: a resume at step S, graceful (a partial record at S) or after a crash (records past S that are
    then rewound); ``loss_shift``: {step: delta} added to the training records ending at those steps."""
    d = run_path(root, spec)
    (d / "eval").mkdir(parents=True)
    cfg = load_config(ROOT / "configs" / spec.config, [])
    cfg["seed"] = spec.seed
    (d / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    E = spec.epochs
    aucs = auc_series(E, kind, final)
    lines: list[dict] = []
    st = {"prev": None, "prev_epoch": None, "max": None, "max_epoch": None}

    def tr_loss(end: int) -> float:  # a deterministic training BCE per interval end
        e = (end - 1) // FAKE_SPE + 1
        base = 0.69 if (kind == "collapse" and e >= FAKE_COLLAPSE_EPOCH) else 0.50 - 0.001 * min(e, 30)
        return round(base + 0.0003 * math.sin(end / 97.0), 9) + (loss_shift or {}).get(end, 0.0)

    def train(start: int, end: int, ep0: int) -> dict:
        return {"kind": "train", "epoch": ep0, "step": end, "loss": tr_loss(end) + (end - start) * 1e-12,
                "lr": 4e-3, "momentum": 0.9, "samples_per_s": 250000, "t": 0.0}

    for e in range(1, E + 1):
        s0 = (e - 1) * FAKE_SPE
        ends = list(range(s0 + FAKE_LOG, s0 + FAKE_SPE + 1, FAKE_LOG))
        if cut and s0 < cut["step"] < s0 + FAKE_SPE:
            S = cut["step"]
            before = [x for x in ends if x <= S]
            for a, b in zip([s0] + before[:-1], before):
                lines.append(train(a, b, e - 1))
            last = before[-1] if before else s0
            if cut.get("crash"):  # records written after the checkpoint at S, then lost to the crash
                lines.append(train(last, last + FAKE_LOG, e - 1) | {"loss": 9.9})
            elif S != last:
                lines.append(train(last, S, e - 1))  # the partial record of a graceful stop
            lines.append({"kind": "event", "event": "resume", "from_step": S, "t": 0.0})
            for a in range(S, s0 + FAKE_SPE, FAKE_LOG):
                if a + FAKE_LOG <= s0 + FAKE_SPE:
                    lines.append(train(a, a + FAKE_LOG, e - 1))
        else:
            for a, b in zip([s0] + ends[:-1], ends):
                lines.append(train(a, b, e - 1))
        auc = aucs[e - 1]
        loss = round(0.7 - 0.25 * (auc - 0.5) / 0.4, 9)
        rec = {"kind": "eval", "split": "val", "epoch": e, "step": e * FAKE_SPE, "loss": loss, "auc": auc,
               "objective": loss, "lr": 4e-3, "momentum": 0.9, "t": 0.0}
        fall = auc_fall_update(st, e, auc)
        if logged:
            rec.update(fall)
        if e % 5 == 0 or e == E:
            rec.update(auc_ema1=auc - 0.001, loss_ema1=loss + 0.001)
        lines.append(rec)
    with open(d / "metrics.jsonl", "w") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in lines)
    (d / "status.json").write_text(json.dumps({"state": "completed", "resumes": 1 if cut else 0}))
    summ = {"stop_reason": "max_epochs", "steps": E * FAKE_SPE}
    if logged:
        summ.update(auc_fall_max=st["max"], auc_fall_max_epoch=st["max_epoch"])
    (d / "summary.json").write_text(json.dumps(summ))
    (d / "eval/val.json").write_text(json.dumps({"checkpoint": "final", "epoch": E, "auc": aucs[-1], "loss": loss,
                                                 "n": 500000}))
    if diag is not None:
        fake_diagnostics(d, E * FAKE_SPE, cut=cut, **diag)
    return d


def fake_losses(steps: int) -> np.ndarray:
    """Batch losses of steps 1..``steps``: 0.5 with bounded periodic noise that never crosses a 3.2-SD bar, at the
    level of windows (+-0.0002 from window to window, SD 0.00014) or of steps (+-0.003 more, SD 0.0021 in all, with 4
    periods in every window, so that window means do not see it)."""
    s = np.arange(1, steps + 1)
    return (0.5 + 0.0002 * np.sin(2 * np.pi * ((s - 1) // WINDOW_STEPS) / 13.7)
            + 0.003 * np.sin(2 * np.pi * (s - 1) / 6.25))


def fake_diagnostics(d: Path, steps: int, *, jump: int | None = None, shift: tuple[int, float] | None = None,
                     blips=(), bursts=(), spikes=(), background: int = 0, dead: dict | None = None,
                     cut: dict | None = None) -> None:
    """``steps`` steps of batch losses and update RMS in windows of 25 (40 per fake epoch of 1,000 steps). The batch
    losses are fake_losses' and, on top: ``jump``, the loss 0.19 higher from that step on (a collapse); ``shift``
    (step, delta), the loss delta higher from that step on (0.002: windows cross their bar, no single step does);
    ``blips``, single steps 0.05 higher; ``bursts`` (first step, steps), 0.01 higher. The update RMS is 1.0 +- 0.3,
    except ``spikes`` [(step, tensor, value)] and, with
    ``background`` B, 2.4 in blocks.1's weights every B steps from step 1,050 (p about 8/B), none from 1,100 steps
    before to 100 steps after the jump or shift. A probe every 250 steps, with the dead share of each hidden layer
    from ``dead`` {layer: (step of 60%, step of 100%)}. ``cut`` {"step": S, "crash": bool}: a resume at S; after a
    crash, 6 windows and a probe past S were written first (garbage, which the resume rewinds)."""
    loss = fake_losses(steps)
    if shift:
        loss[shift[0] - 1:] += shift[1]
    for b in blips:
        loss[b - 1] += 0.05
    for a, n in bursts:
        loss[a - 1:a - 1 + n] += 0.01
    if jump:
        loss[jump - 1:] += 0.19
    loss = np.round(loss, 7)
    names = FAKE_W + FAKE_B
    rms = np.round(1.0 + 0.3 * np.random.default_rng(7).uniform(-1, 1, (len(names), steps)), 4)
    quiet = jump or (shift[0] if shift else None)
    if background:
        for t in range(1_050, steps + 1, background):
            if quiet is None or not quiet - 1_100 <= t <= quiet + 100:
                rms[names.index(FAKE_W[1]), t - 1] = 2.4
    for t, name, v in spikes:
        rms[names.index(name), t - 1] = v

    def window(i: int, garbage: bool = False) -> dict:
        a, b = WINDOW_STEPS * i, WINDOW_STEPS * (i + 1)
        ls, R = (np.full(WINDOW_STEPS, 9.9) if garbage else loss[a:b]), rms[:, a:b]
        return {"kind": "window", "t": 0.0, "step": b, "epoch": (b - 1) // FAKE_SPE, "n_steps": WINDOW_STEPS,
                "lr": 4e-3, "loss_mean": float(ls.mean()), "loss_max": float(ls.max()), "loss_steps": ls.tolist(),
                "grad_norm_max": {k: 0.1 for k in names},
                "update_rms_max": {k: float(R[j].max()) for j, k in enumerate(names)},
                "update_rms_steps": {k: R[j].tolist() for j, k in enumerate(names)}, "global_grad_norm_max": 0.3}

    def probe(step: int, garbage: bool = False) -> dict:
        layers = []
        for L in (1, 2, 3):
            a, b = (dead or {}).get(L, (None, None))
            share = 1.0 if garbage or (b is not None and step >= b) else (0.6 if a is not None and step >= a else 0.0)
            layers.append({"layer": L, "dead": share, "max_below_0": share, "pre_median": -1.0, "bias_median": 0.0,
                           "bias_below_m10": 0.0})
        return {"kind": "probe", "t": 0.0, "step": step, "epoch": (step - 1) // FAKE_SPE, "rows": 20000,
                "layers": layers, "logit_sd": 0.5, "sqrt_vhat_below_1e-8": {k: 0.0 for k in FAKE_W}}

    def start(step: int) -> dict:
        return {"kind": "start", "t": 0.0, "step": step, "window_steps": WINDOW_STEPS, "probe_every_steps": 250,
                "probe_rows": 20000, "optimizer": "adamw", "params": names, "weight_matrices": FAKE_W,
                "partial_window_steps": step % WINDOW_STEPS}

    out, S = [start(0)], (cut or {}).get("step")
    for i in range(steps // WINDOW_STEPS):
        b = WINDOW_STEPS * (i + 1)
        if S is not None and b > S:
            if cut.get("crash"):  # written after the checkpoint at S, then lost
                out += [window(i + j, garbage=True) for j in range(6)] + [probe(WINDOW_STEPS * (i + 6), True)]
            out += [{"kind": "resume", "t": 0.0, "from_step": S}, start(S)]
            S = None
        out.append(window(i))
        if b % 250 == 0:
            out.append(probe(b))
    with open(d / "diagnostics.jsonl", "w") as fh:
        fh.writelines(json.dumps(r, separators=(",", ":")) + "\n" for r in out)


def fake_project(root: Path, scenario: int) -> None:
    """Scenario 1: everything supported where it can be; 2: refutations and a differing replay; 3: resumes, pending
    and diverged runs, no arm supported."""
    for specs, kind in ((BEDS["A"][2], "collapse"), (BEDS["C"][2], "recover"), (BED_B[:2], "collapse")):
        for s in specs:
            fake_run(root, s, kind, logged=False)
    for s, a in zip(BEDS["D"][2], E014_FINAL):
        fake_run(root, s, final=a, logged=False)
    for s, a in zip(E006_RUNS, E006_FINAL):
        fake_run(root, s, final=a, logged=False)
    for key, (_, orig, _) in REPLAYS.items():
        if run_state(root, orig) == "missing":
            fake_run(root, orig, "collapse", logged=False)
    W0, W1, W2, OUT = FAKE_W
    B1, B2 = FAKE_B[1], FAKE_B[2]
    reps = {k: v[2] for k, v in REPLAYS.items()}
    # First events: 'collapse' runs at step 34,250 (the first training record of epoch 35), 'recover' runs at step
    # 35,000 (the val AUC of epoch 35); the look-back is the 20,000 steps that end there.
    if scenario == 1:
        fake_run(root, reps["E015 s2"], "collapse", diag={  # a precursor at lead 1; a lone blip 12 steps before the jump
            "jump": 34_015, "blips": [34_003], "spikes": [(34_014, W0, 2.6), (34_013, B1, 3.0), (7_500, W1, 2.4)],
            "dead": {3: (34_250, 34_500), 2: (34_750, 35_000)}})
        fake_run(root, reps["E020 s3"], "recover", diag={  # a precursor at lead 8; a noise group before the look-back
            "jump": 34_510, "bursts": [(12_001, 75)], "spikes": [(34_502, W2, 2.5)]})
        fake_run(root, reps["E022 s7"], "collapse", diag={  # spikes at leads 0 and 9 only; a bias at lead 3
            "jump": 34_020, "spikes": [(34_020, W0, 2.7), (34_011, W1, 2.5), (34_017, B2, 2.8)]})
        fake_run(root, DEPTH8, "collapse", diag={"shift": (33_001, 0.002)})  # windows cross their bar, no step does
        verdicts = {"E024": ("ok", "ok", "ok"), "E025": ("collapse", "ok", "ok"), "E026": ("ok", "ok", "ok")}
        e027 = ("ok", "ok", "ok")
        d_final = {"E024": 0.8838, "E025": 0.8839, "E026": 0.8842}
        fall_bump = {"E026": 0.002}
    elif scenario == 2:
        fake_run(root, reps["E015 s2"], "collapse", diag={  # a precursor at lead 2, but p about 0.16
            "jump": 34_015, "spikes": [(34_013, W0, 2.6)], "background": 50})
        fake_run(root, reps["E020 s3"], "recover", loss_shift={5_250: 1e-9}, diag={  # the jump after the first event
            "jump": 36_010, "spikes": [(36_005, W0, 2.6)]})  # (and one training record differs)
        fake_run(root, reps["E022 s7"], "collapse", diag={"jump": 34_020, "spikes": [(34_017, W0, 2.6)]})
        fake_run(root, DEPTH8, "collapse", diag={"jump": 34_010, "spikes": [(34_006, OUT, 2.4)]})
        verdicts = {"E024": ("ok", "ok", "ok"), "E025": ("collapse", "recover", "ok"),
                    "E026": ("collapse", "ok", "ok")}
        e027 = ("collapse", "dip", "ok")
        d_final = {"E024": 0.8830, "E025": 0.8840, "E026": 0.8840}
        fall_bump = {}
    else:
        fake_run(root, reps["E015 s2"], "collapse", diag={"jump": 34_015, "spikes": [(34_006, W1, 2.5)]},
                 cut={"step": 12_600})  # a graceful stop; a spike at lead 9 only
        fake_run(root, reps["E020 s3"], "recover", diag={"jump": 34_510}, cut={"step": 20_600, "crash": True})
        verdicts = {"E024": ("ok", "ok", "missing"), "E025": ("ok", "diverged", "ok"),
                    "E026": ("collapse", "collapse", "missing")}
        e027 = ("ok", "ok", "missing")
        d_final = {"E024": 0.8840, "E025": 0.8840, "E026": 0.8840}
        fall_bump = {}
    for k, (a_kind, c_kind, d_kind) in verdicts.items():
        for bed, kind in (("A", a_kind), ("C", c_kind), ("D", d_kind)):
            for i, s in enumerate(ARMS[k][bed]):
                if kind == "missing" and i == 2:
                    continue
                if kind == "diverged" and i == 1:
                    d = fake_run(root, s)
                    (d / "status.json").write_text(json.dumps({"state": "diverged"}))
                    continue
                this = kind if (kind not in ("missing", "diverged") and (i < 2 or kind == "ok")) else "ok"
                if kind in ("collapse", "recover") and scenario == 1:
                    this = kind if i == 0 else "ok"  # scenario 1: one failing seed (inconclusive)
                if bed == "D":
                    fake_run(root, s, final=d_final[k] + 0.0001 * (i - 1))
                else:
                    fake_run(root, s, this, final=0.884 + fall_bump.get(k, 0.0) * (i == 0))
    for i, s in enumerate(E027_RUNS):
        kind = e027[i]
        if kind != "missing":
            fake_run(root, s, kind)


def selftest() -> int:
    ok = True

    def check(label: str, cond: bool) -> None:
        nonlocal ok
        ok &= bool(cond)
        print(f"[{'ok' if cond else 'FAIL'}] {label}", flush=True)

    with tempfile.TemporaryDirectory(prefix="i003-readout-") as tmp:
        roots = {}
        for sc in (1, 2, 3):
            roots[sc] = Path(tmp) / f"scenario{sc}"
            fake_project(roots[sc], sc)
        r = {sc: readout(root) for sc, root in roots.items()}
        print("SYNTHETIC NUMBERS (selftest), NOT A RESULT: scenario 1\n" + render(r[1]) + "\n", flush=True)
        print("SYNTHETIC NUMBERS (selftest), NOT A RESULT: scenario 3\n" + render(r[3]) + "\n", flush=True)

        d = run_path(roots[1], BEDS["A"][2][0])  # read() and the rewound reader agree on a run never resumed
        a, b = cd.read(d), _read_rewound(d)
        check("the rewound reader equals read() on a run never resumed",
              all(np.array_equal(a[k], b[k]) if isinstance(a[k], np.ndarray) else a[k] == b[k]
                  for k in a if k != "events"))
        e = r[1]["E023"]
        check("scenario 1: E023 rule 1 holds (three equal replays)", e["rule1"]["verdict"] == "holds" and all(
            x["status"] == "equal" and x["train_compared"] > 0 and x["ema_values_compared"] > 0
            for x in e["rule1"]["replays"].values()))
        d1 = e["diagnostics"]
        W0, W1, W2, OUT = FAKE_W
        a15, on = d1["E015 s2"], d1["E015 s2"]["onset"]
        check("scenario 1: E015 replay: first event at step 34,250 (its first training record at 0.69); look-back "
              "steps 14,251-34,250", (a15["first_event"]["step"], a15["first_event"]["by"]) == (34_250, "training record")
              and on["lookback"] == [14_251, 34_250])
        check("scenario 1: E015 replay: onset window 34,001-34,025; the onset step is the jump at 34,015 (second "
              "deviation 34,016), not the lone step at 34,003 with no second within 9 steps",
              on["group"]["onset_window"]["steps"] == [34_001, 34_025] and on["onset_step"] == 34_015
              and on["second_step"] == 34_016 and not on["onset_fallback"] and on["single_steps_above"] == [34_003])
        check("scenario 1: E015 replay: a precursor at lead 1 (blocks.0 at 2.6), p 8 of 32,007 steps: counts; the "
              "bias spike at lead 2 counts only with every tensor",
              [(x["lead"], x["tensors"]) for x in a15["rule2"]["precursors"]] == [(1, {W0: 2.6})]
              and a15["rule2"]["counts"] and (a15["rule2"]["p_hits"], a15["rule2"]["p_steps"]) == (8, 32_007)
              and [x["lead"] for x in a15["rule2_all_tensors"]["precursors"]] == [2, 1])
        a20 = d1["E020 s3"]
        check("scenario 1: E020 replay: first event the val AUC of epoch 35 (step 35,000); a precursor at lead 8 "
              "(blocks.2), none with the first layer alone",
              (a20["first_event"]["step"], a20["first_event"]["by"]) == (35_000, "val AUC")
              and [(x["lead"], x["tensors"]) for x in a20["rule2"]["precursors"]] == [(8, {W2: 2.5})]
              and a20["rule2"]["counts"] and not a20["rule2_first_layer"]["precursor"])
        check("scenario 1: E020 replay: the noise group at steps 12,001-12,075 lies before the look-back "
              "(15,001-35,000): listed for context, not the onset group",
              a20["onset"]["groups_in_run"][0] == {"first_step": 12_001, "last_step": 12_075, "windows_above": 3}
              and a20["onset"]["lookback"] == [15_001, 35_000] and a20["onset"]["onset_step"] == 34_510)
        a22 = d1["E022 s7"]
        check("scenario 1: E022 replay: RMS spikes at lead 0 and lead 9 are no precursors; it counts (p 0); the last "
              "spike before the onset step has lead 9; with every tensor the bias at lead 3 is a precursor",
              not a22["rule2"]["precursor"] and a22["rule2"]["counts"] and a22["rule2"]["p"] == 0.0
              and a22["rule2"]["at_onset"] == {W0: 2.7}
              and a22["rule3"]["spikes"]["last_before_onset"] == {"step": 34_011, "lead": 9, "tensors": {W1: 2.5}}
              and [x["lead"] for x in a22["rule2_all_tensors"]["precursors"]] == [3])
        check("scenario 1: rule 2 -> follow-up screen (3 count, 2 with a precursor); first layer alone 1 -> set "
              "aside; every tensor 3 -> follow-up screen",
              e["rule2"] == {"counted": 3, "with_precursor": 2, "of": 3, "open": 0, "verdict": FOLLOW_UP}
              and (e["rule2_first_layer"]["with_precursor"], e["rule2_first_layer"]["verdict"]) == (1, SET_ASIDE)
              and (e["rule2_all_tensors"]["with_precursor"], e["rule2_all_tensors"]["verdict"]) == (3, FOLLOW_UP))
        dp = e["depth8"]["onset"]
        check("scenario 1: depth-8 seed 3: windows above their bar, no single step: the onset step falls back to the "
              "onset window's first step (33,001); reported, not counted",
              dp["onset_fallback"] and dp["onset_step"] == 33_001 and dp["onset_detail"] is None
              and e["depth8"]["rule2"]["counts"] and e["rule2"]["of"] == 3)
        r3 = a15["rule3"]
        check("scenario 1: rule 3 on E015: layer 3 dies before layer 2, dead >= 50% 235 steps after the onset step; "
              "first spike from epoch 2: blocks.1 at 7,500; earliest spike in the 1,000 steps before the onset step: "
              "blocks.0 at 34,014", r3["deaths"]["death_order"] == [3, 2]
              and r3["deaths"]["layers"][3]["0.5"]["from_onset"] == 235
              and r3["spikes"]["per_matrix"][W1]["first_from_epoch2"] == 7_500
              and r3["spikes"]["earliest_in_1000_before_onset"] == {"step": 34_014, "tensors": {W0: 2.6}})
        sp = r3["slower_precursor"]
        check("scenario 1: slower precursor on E015: blocks.0 alone (2.6 against at most 1.3 in 32 earlier blocks); "
              "chance bound 4/33", sp["slower"] == [W0] and sp["blocks_before"] == 32
              and abs(sp["chance_bound"] - 4 / 33) < 1e-12 and sp["matrices"][W0]["earlier_max"] <= 1.3)
        arms = r[1]["common"]["arms"]
        check("scenario 1: E024 and E026 supported, E025 inconclusive (1 failing seed in bed A)",
              (arms["E024"]["verdict"], arms["E025"]["verdict"], arms["E026"]["verdict"])
              == ("supported", "inconclusive", "supported") and arms["E025"]["rule1"]["A"]["fails"] == 1)
        ch = r[1]["common"]["choice"]
        check("scenario 1: E024 and E026 tie on auc_fall_max (< 0.005 apart); E026's higher bed-D AUC wins; "
              "combination E024 + E026", ch["choice"] == "E026" and set(ch["tied"]) == {"E024", "E026"}
              and ch["combination"] == ["E024", "E026"])
        check("scenario 1: applied; E027 supported",
              r[1]["applied"] and r[1]["E027"]["rule1"]["verdict"] == "supported")

        e2 = r[2]["E023"]
        fd = e2["rule1"]["replays"]["E020 s3"]["first_difference"]
        check("scenario 2: E023 rule 1 fails at the training record of steps 5,000-5,250",
              e2["rule1"]["verdict"] == "fails" and fd["kind"] == "train" and fd["steps"] == [5000, 5250])
        check("scenario 2: E024-E027 not applied", not r[2]["applied"])
        d2 = e2["diagnostics"]
        check("scenario 2: E015 replay has a precursor (lead 2) but p about 0.16, not below 0.1: it does not count",
              d2["E015 s2"]["rule2"]["precursor"] and not d2["E015 s2"]["rule2"]["counts"]
              and 0.15 < d2["E015 s2"]["rule2"]["p"] < 0.17)
        check("scenario 2: E020 replay: its jump comes after the first event, so no onset group in the look-back (not "
              "counted); the later group is listed", d2["E020 s3"]["onset"]["group"] is None
              and not d2["E020 s3"]["rule2"]["counts"] and d2["E020 s3"]["onset"]["groups_in_run"][0]["first_step"]
              == 36_001)
        check("scenario 2: rule 2 -> set aside, the replays could not test it (1 collapse counts, E022's, with a "
              "precursor at lead 3)", e2["rule2"]["verdict"] == UNTESTED and e2["rule2"]["counted"] == 1
              and [x["lead"] for x in d2["E022 s7"]["rule2"]["precursors"]] == [3])
        arms2 = r[2]["common"]["arms"]
        check("scenario 2: E024 refuted by rule 2 (bed-D mean val AUC below the bar); E025 refuted in both collapse "
              "beds; E026 inconclusive (A refuted, C supported)",
              (arms2["E024"]["verdict"], arms2["E024"]["rule2"]["verdict"], arms2["E025"]["verdict"],
               arms2["E026"]["verdict"]) == ("refuted", "fails", "refuted", "inconclusive"))
        check("scenario 2: no arm supported -> back to the candidate list",
              r[2]["common"]["choice"]["choice"] is None and "candidate list" in r[2]["common"]["choice"]["note"])
        check("scenario 2: E027 refuted (a collapse and a one-epoch dip of 0.06)",
              r[2]["E027"]["rule1"] == {"verdict": "refuted", "fails": 2, "seeds": [s.label for s in E027_RUNS]})

        e3 = r[3]["E023"]["rule1"]
        g, c = e3["replays"]["E015 s2"], e3["replays"]["E020 s3"]
        check("scenario 3: a graceful resume and a crash resume are equal where comparable; the crashed records "
              "are rewound", g["status"] == c["status"] == "equal where comparable" and g["not_comparable"]
              and c["not_comparable"] and c["differences"] == 0)
        d3 = r[3]["E023"]["diagnostics"]
        check("scenario 3: E023 rule 1 pending (E022 replay missing); the resumed replays' diagnostics are read with "
              "their rewinds (onset steps 34,015 and 34,510), both count without a precursor (a spike at lead 9 only), "
              "so rule 2 is already set aside whatever E022 shows",
              e3["verdict"] == PENDING and d3["E015 s2"]["onset"]["onset_step"] == 34_015
              and d3["E020 s3"]["onset"]["onset_step"] == 34_510 and d3["E015 s2"]["rule2"]["counts"]
              and r[3]["E023"]["rule2"] == {"counted": 2, "with_precursor": 0, "of": 3, "open": 1,
                                            "verdict": SET_ASIDE})
        arms3 = r[3]["common"]["arms"]
        check("scenario 3: E024 pending (bed D seed 3 missing), E025 no verdict (diverged seed), E026 refuted in "
              "both collapse beds while bed D is pending",
              (arms3["E024"]["verdict"], arms3["E025"]["verdict"], arms3["E026"]["verdict"])
              == (PENDING, NO_VERDICT, "refuted"))
        check("scenario 3: E027 pending", r[3]["E027"]["rule1"]["verdict"] == PENDING)

        # checks that stop the readout
        bad = roots[1] / "runs" / ARMS["E024"]["A"][0].name / f"0000000000-s{ARMS['E024']['A'][0].seed}"
        bad.mkdir()
        try:
            readout(roots[1])
            check("a second run directory of a seed stops the readout", False)
        except ReadoutError as exc:
            check(f"a second run directory of a seed stops the readout ({str(exc)[:60]}...)", True)
        bad.rmdir()
        d = run_path(roots[1], ARMS["E024"]["C"][1])
        rows = rows_of(d)
        for x in rows:
            if x.get("kind") == "eval" and x["epoch"] == 7:
                x["auc_fall_max"] = 0.123
        (d / "metrics.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
        cd._READ.clear()
        try:
            readout(roots[1])
            check("a logged issue metric unlike the recomputation stops the readout", False)
        except ReadoutError as exc:
            check(f"a logged issue metric unlike the recomputation stops the readout ({str(exc)[:50]}...)", True)
        d = run_path(roots[2], REPLAYS["E022 s7"][2])
        lines = (d / "diagnostics.jsonl").read_text().splitlines()
        for edit, label in ((lambda w: w.pop("loss_steps"), "a window without its per-step values"),
                            (lambda w: w.update(loss_max=w["loss_max"] + 1e-6), "a window whose loss_max is not its "
                                                                                 "steps' maximum")):
            rec = [json.loads(x) for x in lines]
            edit(next(x for x in rec if x["kind"] == "window" and x["step"] == 30_000))
            (d / "diagnostics.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rec))
            try:
                diagnostics_rules(roots[2], REPLAYS["E022 s7"][2])
                check(f"{label} stops the readout", False)
            except ReadoutError as exc:
                check(f"{label} stops the readout ({str(exc)[:70]}...)", True)
    print("selftest PASSED" if ok else "selftest FAILED", flush=True)
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--selftest", action="store_true", help="fake run directories only (reads no real run)")
    ap.add_argument("--controls", action="store_true", help="the existing control runs against the stated numbers")
    ap.add_argument("--root", type=Path, default=ROOT, help="project root (default: this project)")
    ap.add_argument("--json", type=Path, help="also write the readout to this file")
    args = ap.parse_args(argv)
    try:
        if args.selftest:
            return selftest()
        if args.controls:
            lines, ok = controls(args.root)
            print("\n".join(lines))
            print("controls: all stated numbers reproduced" if ok else "controls: MISMATCH")
            return 0 if ok else 1
        res = readout(args.root)
        print(render(res))
        if args.json:
            args.json.write_text(json.dumps(res, indent=1, default=float))
        return 0
    except ReadoutError as exc:
        print(f"readout stopped: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

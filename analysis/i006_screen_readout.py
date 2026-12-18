"""I006 screen (E035-E039, queue q014): the registered readout. Written on 2026-12-17, before any run of the screen
existed, and checked on fake run directories (--selftest, run by tests/test_i006_screen_readout.py).

    python analysis/i006_screen_readout.py [--json OUT]   # the screen, as far as its runs have completed
    python analysis/i006_screen_readout.py --selftest     # fake run directories in a temporary folder; reads no run

It reads JSON and YAML files only (metrics.jsonl with labmind's resume rewinds, summary.json, status.json and
config.yaml of the 15 runs; no checkpoint, no data, no test split) and writes nothing into run directories.

The runs (queue/q014-i006-screen.yaml; runs/<experiment.name>/<hash>-s<seed>, seeds 1-3, 40 epochs each):
  E035 control: weight decay 2e-2 on all six weight matrices    i006-control/92e932d6a4        i006_control.yaml
  E036: 8e-2 on all six                                         i006-wd8e-2/4217e69737         i006_wd8e-2.yaml
  E037: 8e-2 on the five hidden matrices, 2e-2 on the output's  i006-wd8e-2-hidden/4423402d14  i006_wd8e-2_hidden.yaml
  E038: 2e-2 on the hidden matrices, 8e-2 on the output's       i006-wd8e-2-output/6e0fb7724f  i006_wd8e-2_output.yaml
  E039: AdamC on the hidden matrices (2e-2 x lr_t / 4e-3),      i006-adamc-hidden/f73812f3cc   i006_adamc_hidden.yaml
        2e-2 on the output's

Per arm and seed it prints the kept 1-epoch EMA's val AUC and its epoch (summary.json, ema.best.ema1), auc_ema1_drop
at epoch 40 and the epoch of the EMA-1 peak, the live analogue (the best live val AUC over epochs 1-40 minus the one
at epoch 40, and the epoch of that best), and the active hours; per arm the means and seed SDs, the rule's verdict,
the numbers the readings compare, and the mean weight norm of each linear layer at epochs 1, 10, 20, 30 and 40.

The rule, as the records word it (E035-E039, "Hypothesis and prediction", written 2026-12-17 before any code for the
screen; --selftest checks that the records still contain these sentences, RULE_PHRASES):

  [E035 only] Control rule: the screen is informative if the control's mean auc_ema1_drop exceeds four of its seed
  standard deviations and its EMA-1 peak comes at epoch 38 or earlier in every seed. Otherwise every arm is
  inconclusive at this fidelity, and the arms that matter go to 120 epochs.

  Metrics. Issue metric auc_ema1_drop at the last validation evaluation (epoch 40): the best 1-epoch-EMA val AUC over
  epochs 1-40 minus the 1-epoch-EMA val AUC at epoch 40, the EMA read with BatchNorm statistics re-estimated for its
  own weights (I005); mean over seeds 1-3. Primary metric: the kept 1-epoch EMA's val AUC (`summary.json`, ema.best for
  ema1), mean over seeds. Read as well, descriptively: the epoch of each seed's EMA-1 peak, the live analogue of the
  drop and its peak epoch, and the hidden and output layers' weight norms per epoch.

  Rule, written 2026-12-17 before any code for the screen; each arm against the control E035, same seeds:
  - supported: the mean auc_ema1_drop is lower than the control's by more than 2 x s, the mean kept-EMA val AUC is not
    lower than the control's by more than 1 x s', where s and s' are the larger of the two arms' seed standard
    deviations of each metric, and the EMA-1 peak comes at epoch 38 or earlier in every seed of the arm. A peak in the
    last two epochs censors the drop: the result is then "inconclusive (peak at the end)", since pushing the peak to
    the end of the schedule shrinks the drop without showing a cure (I002; I006, Symptom).
  - refuted: the mean auc_ema1_drop is not lower than the control's (difference >= 0), or the mean kept-EMA val AUC is
    lower by more than 1 x s'.
  - inconclusive: otherwise, and for every arm if the control is not informative (E035's rule).
  Readings, stated with the rule (report section 2): cause (the slow anneal of the hidden layers' angle causes the
  memorization): E039 supported, E036 and E037 with larger drops. Timing (the anneal only sets when it starts): E039
  peaks earlier with an equal or larger drop, E036 and E037 peak later with smaller drops. Output (decay restrains the
  function through the output layer): E038 and E036 have smaller drops, E037 and E039 change little.

Where the words leave room (readings fixed here, with the script, before any run of the screen):
  1. "Seed standard deviation" is the sample SD over the three seeds (n - 1, statistics.stdev). s and s' are the larger
     of the arm's and the control's SDs of auc_ema1_drop and of the kept-EMA val AUC.
  2. Strict and inclusive bounds: "exceeds four of its seed standard deviations" is mean > 4 SD; "lower than the
     control's by more than 2 x s" is control mean - arm mean > 2 s; "not lower than the control's by more than 1 x s'"
     is control mean - arm mean <= s'; "not lower than the control's (difference >= 0)" is arm mean - control mean >=
     0; "lower by more than 1 x s'" is control mean - arm mean > s'. Unrounded values throughout.
  3. A seed's EMA-1 peak is the first epoch with the highest auc_ema1 over epochs 1-40 ("at epoch 38 or earlier": <=
     38; "a peak in the last two epochs": 39 or 40).
  4. The order of the verdict: if the control is not informative, every arm is "inconclusive", whatever its numbers.
     Otherwise an arm is "refuted" if either refuted clause holds (a late peak does not exempt an arm whose drop is not
     lower, or whose kept EMA is lower by more than s'); else "inconclusive (peak at the end)" if any seed of the arm
     peaks at epoch 39 or 40; else "supported" if both supported clauses hold; else "inconclusive".
  5. The kept-EMA val AUC of a seed is summary.json's ema.best.ema1.auc; its auc_ema1_drop is the logged
     auc_ema1_drop of its epoch-40 val record. The readout stops unless the logged auc_ema1_drop, auc_ema1_peak and
     auc_ema1_peak_epoch of every val record equal a recomputation from the logged auc_ema1 values (the best so far,
     strictly higher replacing it, minus the current value), summary.json's ema.best.ema1 is the peak (epoch, AUC, and
     that epoch's loss_ema1), and summary.json's auc_ema1_drop, auc_ema1_drop_epoch, auc_ema1_peak and
     auc_ema1_peak_epoch are the epoch-40 values.
  6. A run without status.json, or not completed (running, interrupted), is pending; an arm with a pending run, or
     whose control has one, is "pending". A failed or diverged run gives its arm "no verdict" (every arm, if it is a
     control run): the analyst decides. Another run directory of the same experiment name and seed beside the queued
     one stops the readout.
  7. The readings are not decided here: the readout prints the numbers they compare (each arm's mean auc_ema1_drop
     and mean EMA-1 peak epoch, and their differences from the control's).
  8. The live analogue reads the val records' auc (live weights); the weight norms are the val records'
     weight_norm_h1-h5 and weight_norm_out (higgs.diagnostics), means over the seeds, descriptive.

Checks of every completed run (the readout stops with exit code 2 if one fails): config.yaml hashes to the run id's
hash and holds the run's experiment name and seed, 40 epochs, BatchNorm, weight EMAs of 1 and 5 epochs, the full
protocol data, the arm's optimizer keys (optim.weight_decay and, for E037-E039, optim.weight_decay_hidden,
weight_decay_output and weight_decay_schedule; absent elsewhere), runtime.ema_bn_reestimate_rows 262144,
ema_eval_every_epochs 1 and ema_keep_best true; the val records are epochs 1-40, one each, each with a finite auc_ema1;
summary.json's ema.bn_reestimate is BN_REESTIMATE; the issue-metric fields agree as in reading 5; the
weight_decay_groups event is present in E037-E039 with the arm's values (hidden blocks.0-4.linear.weight, output
out.weight) and absent from E035 and E036; every train and val record of E039 carries weight_decay_hidden = 2e-2 x
lr / 4e-3 (relative 1e-12) and no other arm's does.

Exit codes: 0 the readout (or a passing --selftest), 1 --selftest found a mismatch, 2 a check failed.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "3")  # q007 may be training meanwhile

import argparse  # noqa: E402
import copy  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import statistics  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
from dataclasses import dataclass, field  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from labmind.config import config_hash, get_path, load_config, load_yaml  # noqa: E402
from labmind.tracking.runs import parse_metrics  # noqa: E402

QUEUE = "queue/q014-i006-screen.yaml"
SEEDS = (1, 2, 3)
EPOCHS = 40
LATEST_PEAK = 38  # "the EMA-1 peak comes at epoch 38 or earlier"
CONTROL_SDS, DROP_SDS, AUC_SDS = 4.0, 2.0, 1.0  # the control rule's 4 SD; the rule's 2 x s and 1 x s'
LR_MAX, WD = 4.0e-3, 2.0e-2  # optim.lr (the schedule's peak) and the control's weight decay
WD_REL_TOL = 1e-12  # E039's logged weight_decay_hidden against 2e-2 x lr / 4e-3
BN_REESTIMATE = {"rows": 262_144, "batch_size": 1024, "batches": 256, "seed": 20261216}
HIDDEN = [f"blocks.{i}.linear.weight" for i in range(5)]
OUTPUT = ["out.weight"]
NORMS = tuple(f"weight_norm_h{i}" for i in range(1, 6)) + ("weight_norm_out",)
NORM_EPOCHS = (1, 10, 20, 30, 40)
DONE, PENDING, NO_VERDICT = "completed", "pending", "no verdict"
SUPPORTED, REFUTED, INCONCLUSIVE, LATE = "supported", "refuted", "inconclusive", "inconclusive (peak at the end)"
SPLIT_KEYS = ("weight_decay_hidden", "weight_decay_output", "weight_decay_schedule")

# The records' sentences the rule above quotes (--selftest: each must be in the records named, whitespace aside)
RULE_PHRASES = [
    "Rule, written 2026-12-17 before any code for the screen; each arm against the control E035, same seeds:",
    "- supported: the mean auc_ema1_drop is lower than the control's by more than 2 x s, the mean kept-EMA val AUC is "
    "not lower than the control's by more than 1 x s', where s and s' are the larger of the two arms' seed standard "
    "deviations of each metric, and the EMA-1 peak comes at epoch 38 or earlier in every seed of the arm. "
    "A peak in the last two epochs censors the drop: the result is then \"inconclusive (peak at the end)\", since "
    "pushing the peak to "
    "the end of the schedule shrinks the drop without showing a cure (I002; I006, Symptom).",
    "- refuted: the mean auc_ema1_drop is not lower than the control's (difference >= 0), or the mean kept-EMA val AUC "
    "is lower by more than 1 x s'.",
    "- inconclusive: otherwise, and for every arm if the control is not informative (E035's rule).",
    "Metrics. Issue metric auc_ema1_drop at the last validation evaluation (epoch 40): the best 1-epoch-EMA val AUC "
    "over epochs 1-40 minus the 1-epoch-EMA val AUC at epoch 40, the EMA read with BatchNorm statistics re-estimated "
    "for its own weights (I005); mean over seeds 1-3. Primary metric: the kept 1-epoch EMA's val AUC (`summary.json`, "
    "ema.best for ema1), mean over seeds.",
]
CONTROL_PHRASE = ("Control rule: the screen is informative if the control's mean auc_ema1_drop exceeds four of its "
                  "seed standard deviations and its EMA-1 peak comes at epoch 38 or earlier in every seed. Otherwise "
                  "every arm is inconclusive at this fidelity, and the arms that matter go to 120 epochs.")


@dataclass(frozen=True)
class Arm:
    key: str
    record: str
    label: str
    name: str  # experiment.name
    hash: str  # labmind.config.config_hash of the config (--selftest recomputes it)
    config: str  # under configs/
    optim: dict = field(default_factory=dict)  # optim keys config.yaml must hold (absent split keys: None)
    schedule: str | None = None  # the weight_decay_groups event's schedule (None: no event, one group)

    def run_id(self, seed: int) -> str:
        return f"{self.name}/{self.hash}-s{seed}"


ARMS = {
    "E035": Arm("E035", "E035-i006-screen-control-batchnorm-mlp-weight", "control: 2e-2 on all six weight matrices",
                "i006-control", "92e932d6a4", "modern/i006_control.yaml",
                {"weight_decay": 2.0e-2, "weight_decay_hidden": None, "weight_decay_output": None,
                 "weight_decay_schedule": None}),
    "E036": Arm("E036", "E036-i006-screen-weight-decay-8e-2-on-all-six", "8e-2 on all six",
                "i006-wd8e-2", "4217e69737", "modern/i006_wd8e-2.yaml",
                {"weight_decay": 8.0e-2, "weight_decay_hidden": None, "weight_decay_output": None,
                 "weight_decay_schedule": None}),
    "E037": Arm("E037", "E037-i006-screen-weight-decay-8e-2-on-the-hid", "8e-2 hidden, 2e-2 output",
                "i006-wd8e-2-hidden", "4423402d14", "modern/i006_wd8e-2_hidden.yaml",
                {"weight_decay": 2.0e-2, "weight_decay_hidden": 8.0e-2, "weight_decay_output": 2.0e-2,
                 "weight_decay_schedule": None}, "constant"),
    "E038": Arm("E038", "E038-i006-screen-weight-decay-8e-2-on-the-out", "2e-2 hidden, 8e-2 output",
                "i006-wd8e-2-output", "6e0fb7724f", "modern/i006_wd8e-2_output.yaml",
                {"weight_decay": 2.0e-2, "weight_decay_hidden": 2.0e-2, "weight_decay_output": 8.0e-2,
                 "weight_decay_schedule": None}, "constant"),
    "E039": Arm("E039", "E039-i006-screen-corrected-decay-adamc-on-the", "AdamC hidden (2e-2 x lr_t/4e-3), 2e-2 output",
                "i006-adamc-hidden", "f73812f3cc", "modern/i006_adamc_hidden.yaml",
                {"weight_decay": 2.0e-2, "weight_decay_hidden": 2.0e-2, "weight_decay_output": 2.0e-2,
                 "weight_decay_schedule": "corrected"}, "corrected"),
}
CONTROL = "E035"
ARM_KEYS = ("E036", "E037", "E038", "E039")
RUN_IDS = {k: {s: a.run_id(s) for s in SEEDS} for k, a in ARMS.items()}


class ReadoutError(RuntimeError):
    pass


# ---------------------------------------------------------------- run directories
def run_path(root: Path, arm: Arm, seed: int) -> Path:
    return root / "runs" / arm.name / f"{arm.hash}-s{seed}"


def run_state(root: Path, arm: Arm, seed: int) -> str:
    """'missing', or status.json's state ('completed', 'running', 'interrupted', 'failed', 'diverged')."""
    d = run_path(root, arm, seed)
    group = root / "runs" / arm.name
    others = sorted(p.name for p in group.glob(f"*-s{seed}") if p.is_dir() and p != d) if group.is_dir() else []
    if others:
        raise ReadoutError(f"{arm.key} s{seed}: runs/{arm.name}/{', '.join(others)} beside the queued run "
                           f"{arm.run_id(seed)}; exactly one run per seed is read")
    if not (d / "status.json").is_file():
        return "missing"
    return json.loads((d / "status.json").read_text()).get("state", "missing")


def seed_status(state: str) -> str:
    if state == DONE:
        return DONE
    return NO_VERDICT if state in ("failed", "diverged") else PENDING


def history(d: Path) -> dict[str, Any]:
    train, evals, events = parse_metrics(d / "metrics.jsonl")  # labmind's resume rewinds applied
    return {"train": train, "val": [e for e in evals if e.get("split", "val") == "val"], "events": events,
            "summary": json.loads((d / "summary.json").read_text()),
            "status": json.loads((d / "status.json").read_text()), "config": load_yaml(d / "config.yaml")}


# ---------------------------------------------------------------- checks and measures of one run
def drop_fields(aucs: list[float]) -> list[tuple[float, float, int]]:
    """(auc_ema1_drop, auc_ema1_peak, auc_ema1_peak_epoch) after each readout of epochs 1, 2, ...: the best so far (a
    strictly higher value replaces it, so ties keep the earlier epoch) minus the current value."""
    out, best, best_epoch = [], None, None
    for epoch, auc in enumerate(aucs, start=1):
        if best is None or auc > best:
            best, best_epoch = auc, epoch
        out.append((best - auc, best, best_epoch))
    return out


def first_peak(values: list[float]) -> tuple[float, int]:
    """The highest value and the first epoch (1-based) that reaches it."""
    best = max(values)
    return best, values.index(best) + 1


def _same_float(a: Any, b: float, rel: float) -> bool:
    return isinstance(a, (int, float)) and not isinstance(a, bool) and math.isfinite(a) and \
        abs(a - b) <= rel * max(abs(b), 1e-300)


def check_config(c: dict, arm: Arm, seed: int) -> None:
    where = f"{arm.key} s{seed}"
    if config_hash(c) != arm.hash:
        raise ReadoutError(f"{where}: config.yaml hashes to {config_hash(c)}, not {arm.hash} ({arm.run_id(seed)})")
    want = {"experiment.name": arm.name, "seed": seed, "train.max_epochs": EPOCHS, "model.norm": "batch",
            "model.widths": [512] * 5, "train.ema_windows_epochs": [1, 5], "data.protocol": "paper",
            "data.train_limit": None, "data.val_limit": None, "optim.name": "adamw", "optim.lr": LR_MAX,
            "runtime.ema_bn_reestimate_rows": BN_REESTIMATE["rows"], "runtime.ema_eval_every_epochs": 1,
            "runtime.ema_keep_best": True, **{f"optim.{k}": v for k, v in arm.optim.items()}}
    for key, value in want.items():
        got = get_path(c, key, None)
        if got != value or type(got) is not type(value):
            raise ReadoutError(f"{where}: config.yaml has {key} = {got!r}, not {value!r}")


def check_issue_metric(H: dict, where: str) -> list[tuple[float, float, int]]:
    val = H["val"]
    aucs = [r.get("auc_ema1") for r in val]
    if not all(isinstance(a, (int, float)) and math.isfinite(a) for a in aucs):
        raise ReadoutError(f"{where}: a val record without a finite auc_ema1 (EMA-1 readout at every epoch)")
    want = drop_fields([float(a) for a in aucs])
    for r, (drop, peak, peak_epoch) in zip(val, want):
        got = (r.get("auc_ema1_drop"), r.get("auc_ema1_peak"), r.get("auc_ema1_peak_epoch"))
        if got != (drop, peak, peak_epoch):
            raise ReadoutError(f"{where}: epoch {r['epoch']} logs (auc_ema1_drop, auc_ema1_peak, auc_ema1_peak_epoch) "
                               f"= {got}, recomputed {(drop, peak, peak_epoch)}")
    S = H["summary"]
    drop, peak, peak_epoch = want[-1]
    got = tuple(S.get(f"auc_ema1_{k}") for k in ("drop", "drop_epoch", "peak", "peak_epoch"))
    if got != (drop, EPOCHS, peak, peak_epoch):
        raise ReadoutError(f"{where}: summary.json's auc_ema1_drop, _drop_epoch, _peak, _peak_epoch are {got}, not the "
                           f"epoch-{EPOCHS} values {(drop, EPOCHS, peak, peak_epoch)}")
    kept = ((S.get("ema") or {}).get("best") or {}).get("ema1")
    loss = val[peak_epoch - 1].get("loss_ema1")
    if kept != {"epoch": peak_epoch, "auc": peak, "loss": loss}:
        raise ReadoutError(f"{where}: summary.json's ema.best.ema1 is {kept}, not the EMA-1 peak "
                           f"{ {'epoch': peak_epoch, 'auc': peak, 'loss': loss} }")
    if (S.get("ema") or {}).get("bn_reestimate") != BN_REESTIMATE:
        raise ReadoutError(f"{where}: summary.json's ema.bn_reestimate is {(S.get('ema') or {}).get('bn_reestimate')}, "
                           f"not {BN_REESTIMATE}")
    return want


def check_decay(H: dict, arm: Arm, where: str) -> None:
    groups = [e for e in H["events"] if e.get("event") == "weight_decay_groups"]
    if arm.schedule is None:
        if groups:
            raise ReadoutError(f"{where}: a weight_decay_groups event in a run with one group of weight matrices")
    else:
        want = {"hidden": HIDDEN, "output": OUTPUT, "weight_decay_hidden": arm.optim["weight_decay_hidden"],
                "weight_decay_output": arm.optim["weight_decay_output"], "schedule": arm.schedule, "lr_max": LR_MAX}
        if not groups:
            raise ReadoutError(f"{where}: no weight_decay_groups event")
        for e in groups:
            got = {k: e.get(k) for k in want}
            if got != want:
                raise ReadoutError(f"{where}: weight_decay_groups event {got}, not {want}")
    for r in H["train"] + H["val"]:
        wdh = r.get("weight_decay_hidden")
        if arm.schedule != "corrected":
            if wdh is not None:
                raise ReadoutError(f"{where}: the {r['kind']} record at step {r.get('step')} logs weight_decay_hidden")
        elif not _same_float(wdh, WD * r["lr"] / LR_MAX, WD_REL_TOL):
            raise ReadoutError(f"{where}: the {r['kind']} record at step {r.get('step')} logs weight_decay_hidden "
                               f"{wdh!r} at lr {r['lr']!r}, not 2e-2 x lr / 4e-3 = {WD * r['lr'] / LR_MAX!r}")


def measure(root: Path, arm: Arm, seed: int) -> dict[str, Any]:
    """One run's measures from its files; only its state if it has not completed."""
    state = run_state(root, arm, seed)
    out: dict[str, Any] = {"seed": seed, "run": arm.run_id(seed), "state": state, "status": seed_status(state)}
    if state != DONE:
        return out
    where = f"{arm.key} s{seed}"
    H = history(run_path(root, arm, seed))
    check_config(H["config"], arm, seed)
    epochs = [int(r["epoch"]) for r in H["val"]]
    if epochs != list(range(1, EPOCHS + 1)):
        more = "..." if len(epochs) > 6 else ""
        raise ReadoutError(f"{where}: val records of epochs {epochs[:6]}{more}, not one per "
                           f"epoch 1-{EPOCHS}")
    drops = check_issue_metric(H, where)
    check_decay(H, arm, where)
    drop, peak, peak_epoch = drops[-1]
    live = [float(r["auc"]) for r in H["val"]]
    live_best, live_epoch = first_peak(live)
    norms = {}
    for e in NORM_EPOCHS:
        rec = H["val"][e - 1]
        if not all(isinstance(rec.get(k), (int, float)) for k in NORMS):
            raise ReadoutError(f"{where}: the epoch-{e} val record lacks a weight norm ({', '.join(NORMS)})")
        norms[e] = {k: float(rec[k]) for k in NORMS}
    resumes = sum(1 for e in H["events"] if e.get("event") == "resume")
    out.update(kept=peak, kept_epoch=peak_epoch, drop=drop, peak_epoch=peak_epoch,
               ema1_final=float(H["val"][-1]["auc_ema1"]), live_best=live_best, live_epoch=live_epoch,
               live_final=live[-1], live_drop=live_best - live[-1], norms=norms, resumes=resumes,
               active_hours=float(H["status"].get("active_seconds") or H["summary"].get("active_seconds") or 0) / 3600)
    return out


# ---------------------------------------------------------------- the rule
def mean_sd(values: list[float]) -> tuple[float, float]:
    return statistics.mean(values), statistics.stdev(values)


def arm_stats(seeds: list[dict]) -> dict[str, Any]:
    """Means and sample SDs over the seeds of one arm (all completed)."""
    dm, ds = mean_sd([m["drop"] for m in seeds])
    km, ks = mean_sd([m["kept"] for m in seeds])
    lm, ls = mean_sd([m["live_drop"] for m in seeds])
    return {"drop_mean": dm, "drop_sd": ds, "kept_mean": km, "kept_sd": ks, "peaks": [m["peak_epoch"] for m in seeds],
            "peak_mean": statistics.mean([m["peak_epoch"] for m in seeds]), "live_drop_mean": lm, "live_drop_sd": ls,
            "live_epochs": [m["live_epoch"] for m in seeds]}


def control_rule(st: dict[str, Any]) -> dict[str, Any]:
    """E035: informative if the mean drop exceeds four of its seed SDs and every seed peaks at epoch 38 or earlier."""
    spread = st["drop_mean"] > CONTROL_SDS * st["drop_sd"]
    early = all(p <= LATEST_PEAK for p in st["peaks"])
    why = []
    if not spread:
        why.append(f"mean drop {st['drop_mean']:.5f} does not exceed 4 SD = {CONTROL_SDS * st['drop_sd']:.5f}")
    if not early:
        why.append(f"EMA-1 peaks at epochs {st['peaks']}: not all at 38 or earlier")
    return {"informative": spread and early, "why": why}


def arm_verdict(arm: dict[str, Any], ctl: dict[str, Any], informative: bool) -> dict[str, Any]:
    """The rule for one arm against the control (reading 4's order); ``arm`` and ``ctl`` as :func:`arm_stats`."""
    s = max(arm["drop_sd"], ctl["drop_sd"])
    s2 = max(arm["kept_sd"], ctl["kept_sd"])
    lower_drop = ctl["drop_mean"] - arm["drop_mean"]  # > 0: the arm's drop is lower
    lower_kept = ctl["kept_mean"] - arm["kept_mean"]  # > 0: the arm's kept EMA is lower
    late = [p for p in arm["peaks"] if p > LATEST_PEAK]
    out = {"s": s, "s_prime": s2, "drop_diff": -lower_drop, "kept_diff": -lower_kept, "late_peaks": late,
           "peak_diff": arm["peak_mean"] - ctl["peak_mean"], "why": []}
    if not informative:
        out.update(verdict=INCONCLUSIVE, why=["the control is not informative (E035's rule)"])
        return out
    refuted = []
    if arm["drop_mean"] - ctl["drop_mean"] >= 0:
        refuted.append("the mean auc_ema1_drop is not lower than the control's")
    if lower_kept > AUC_SDS * s2:
        refuted.append("the mean kept-EMA val AUC is lower than the control's by more than 1 x s'")
    if refuted:
        out.update(verdict=REFUTED, why=refuted)
    elif late:
        out.update(verdict=LATE, why=[f"EMA-1 peaks at epochs {arm['peaks']}: a peak in the last two epochs"])
    elif lower_drop > DROP_SDS * s and lower_kept <= AUC_SDS * s2:
        out.update(verdict=SUPPORTED, why=["drop lower by more than 2 x s, kept EMA not lower by more than 1 x s', "
                                           "every peak at epoch 38 or earlier"])
    else:
        out.update(verdict=INCONCLUSIVE,
                   why=[f"drop lower by {lower_drop:.5f}, not more than 2 x s = {DROP_SDS * s:.5f}"])
    return out


def group_status(seeds: list[dict]) -> str:
    statuses = {m["status"] for m in seeds}
    if NO_VERDICT in statuses:
        return NO_VERDICT
    return PENDING if PENDING in statuses else DONE


def readout(root: Path) -> dict[str, Any]:
    runs = {k: [measure(root, a, s) for s in SEEDS] for k, a in ARMS.items()}
    status = {k: group_status(v) for k, v in runs.items()}
    stats = {k: arm_stats(v) for k, v in runs.items() if status[k] == DONE}
    res: dict[str, Any] = {"runs": runs, "status": status, "stats": stats, "control": None, "verdicts": {}}
    if status[CONTROL] == DONE:
        res["control"] = control_rule(stats[CONTROL])
    for k in ARM_KEYS:
        if NO_VERDICT in (status[k], status[CONTROL]):
            res["verdicts"][k] = {"verdict": NO_VERDICT, "why": ["a failed or diverged run (status.json): the analyst "
                                                                 "decides"]}
        elif PENDING in (status[k], status[CONTROL]):
            res["verdicts"][k] = {"verdict": PENDING, "why": ["runs not completed yet"]}
        else:
            res["verdicts"][k] = arm_verdict(stats[k], stats[CONTROL], res["control"]["informative"])
    return res


# ---------------------------------------------------------------- report
def _f(x: float | None, nd: int = 5) -> str:
    return "-" if x is None else f"{x:.{nd}f}"


def render(res: dict[str, Any]) -> str:
    L = ["I006 screen (E035-E039, queue q014): 40 epochs, seeds 1-3; validation only", ""]
    L.append("arm   seed  kept EMA-1 val AUC (epoch)  auc_ema1_drop@40  EMA-1 peak  live: best (epoch) - final = drop"
             "      hours")
    for k, arm in ARMS.items():
        for m in res["runs"][k]:
            if m["status"] != DONE:
                L.append(f"{k}  s{m['seed']}   {m['state']}  ({m['run']})")
                continue
            L.append(f"{k}  s{m['seed']}   {_f(m['kept'])} ({m['kept_epoch']:>2})              {_f(m['drop'])}"
                     f"           {m['peak_epoch']:>2}          {_f(m['live_best'])} ({m['live_epoch']:>2}) - "
                     f"{_f(m['live_final'])} = {_f(m['live_drop'])}  {m['active_hours']:.2f}"
                     + (f"  resumed {m['resumes']}x" if m["resumes"] else ""))
    L += ["", "arm   mean ± SD: auc_ema1_drop       kept EMA-1 val AUC     live drop            EMA-1 peaks"]
    for k, arm in ARMS.items():
        st = res["stats"].get(k)
        if st is None:
            L.append(f"{k}  {res['status'][k]}")
            continue
        L.append(f"{k}  {_f(st['drop_mean'])} ± {_f(st['drop_sd'])}   {_f(st['kept_mean'])} ± {_f(st['kept_sd'])}   "
                 f"{_f(st['live_drop_mean'])} ± {_f(st['live_drop_sd'])}   {st['peaks']} (live {st['live_epochs']})  "
                 f"{arm.label}")
    L.append("")
    ctl = res["control"]
    if ctl is None:
        L.append(f"Control rule (E035): {res['status'][CONTROL]}")
    else:
        L.append("Control rule (E035): " + ("informative" if ctl["informative"] else
                                             "NOT informative: " + "; ".join(ctl["why"])))
    L.append("")
    L.append("Rule, each arm against the control E035 (s, s': the larger seed SD of auc_ema1_drop and of the kept-EMA "
             "val AUC):")
    for k in ARM_KEYS:
        v = res["verdicts"][k]
        if "s" not in v:
            L.append(f"  {k} {ARMS[k].label}: {v['verdict']} ({'; '.join(v['why'])})")
            continue
        L.append(f"  {k} {ARMS[k].label}: {v['verdict'].upper()}  ({'; '.join(v['why'])})")
        L.append(f"      drop {v['drop_diff']:+.5f} against the control (2 x s = {2 * v['s']:.5f}); kept EMA "
                 f"{v['kept_diff']:+.5f} (1 x s' = {v['s_prime']:.5f}); mean EMA-1 peak {v['peak_diff']:+.1f} epochs")
    L += ["", "Readings (not decided here; the records state them): mean auc_ema1_drop and mean EMA-1 peak epoch, and "
              "their differences from the control"]
    cst = res["stats"].get(CONTROL)
    for k in ("E036", "E037", "E038", "E039"):
        st = res["stats"].get(k)
        if st is None or cst is None:
            L.append(f"  {k}: pending")
            continue
        L.append(f"  {k}: drop {_f(st['drop_mean'])} ({st['drop_mean'] - cst['drop_mean']:+.5f}), peak epoch "
                 f"{st['peak_mean']:.1f} ({st['peak_mean'] - cst['peak_mean']:+.1f})  {ARMS[k].label}")
    L += ["", "Weight norms (live weights; mean over seeds) at epochs " + ", ".join(map(str, NORM_EPOCHS))]
    for k in ARMS:
        if k not in res["stats"]:
            continue
        seeds = res["runs"][k]
        L.append(f"  {k} {ARMS[k].label}")
        for name in NORMS:
            vals = [statistics.mean(m["norms"][e][name] for m in seeds) for e in NORM_EPOCHS]
            L.append(f"    {name.removeprefix('weight_norm_'):>4}: " + "  ".join(f"{v:9.3f}" for v in vals))
    return "\n".join(L)


# ---------------------------------------------------------------- selftest: fake run directories
SPE = 9765  # steps per epoch of the full protocol at batch 1024


def _lr(step: int) -> float:
    from higgs.schedules import lr_at
    return lr_at(step, step // SPE, LR_MAX, {"kind": "cosine", "warmup_epochs": 1, "min_lr": 1.0e-5}, SPE, EPOCHS)


def curve(peak_epoch: int, peak: float, drop: float, rise: float = 1e-4) -> list[float]:
    """A val AUC per epoch 1-40 that rises to ``peak`` at ``peak_epoch`` and falls by ``drop`` to epoch 40."""
    out = []
    for e in range(1, EPOCHS + 1):
        if e <= peak_epoch:
            out.append(peak - rise * (peak_epoch - e))
        else:
            out.append(peak - drop * (e - peak_epoch) / (EPOCHS - peak_epoch))
    return out


def make_run(root: Path, arm: Arm, seed: int, peak_epoch: int, peak: float, drop: float, state: str = DONE,
             resume_at: int | None = None) -> Path:
    """A fake completed run of ``arm`` with the files the readout reads; ``resume_at``: a resume after that epoch, with
    the records of the two epochs after it written twice (the first time with different values, which the rewind
    drops)."""
    d = run_path(root, arm, seed)
    d.mkdir(parents=True)
    c = load_config(ROOT / "configs" / arm.config, [])
    c["seed"] = seed
    (d / "config.yaml").write_text(yaml.safe_dump(c, sort_keys=False))
    ema1 = curve(peak_epoch, peak, drop)
    ema5 = [a - 0.0004 for a in curve(min(peak_epoch + 3, EPOCHS), peak + 0.0002, drop * 0.8)]
    live = curve(min(peak_epoch, 33), peak - 0.007, 0.004)
    drops = drop_fields(ema1)
    t = 1.8e9

    def val_record(e: int, bad: bool = False) -> dict[str, Any]:
        step = e * SPE
        lr = _lr(step - 1)
        r = {"kind": "eval", "t": t + e, "split": "val", "epoch": e, "step": step, "loss": 0.45 - live[e - 1] / 10,
             "auc": live[e - 1] - (0.01 if bad else 0.0), "objective": 0.45 - live[e - 1] / 10, "lr": lr,
             "momentum": 0.9}
        r.update({name: 30.0 + 0.1 * i - 0.2 * e for i, name in enumerate(NORMS)})
        if arm.schedule == "corrected":
            r["weight_decay_hidden"] = WD * lr / LR_MAX
        r.update(auc_ema1=ema1[e - 1] - (0.01 if bad else 0.0), loss_ema1=0.40 + (peak - ema1[e - 1]),
                 auc_ema1_drop=drops[e - 1][0], auc_ema1_peak=drops[e - 1][1], auc_ema1_peak_epoch=drops[e - 1][2],
                 auc_ema5=ema5[e - 1], loss_ema5=0.40 + (peak - ema5[e - 1]))
        return r

    def train_records(e: int) -> list[dict[str, Any]]:
        out = []
        for k in (2000, 4000, 6000, 8000, SPE):
            step = (e - 1) * SPE + k
            r = {"kind": "train", "t": t + e, "epoch": e - 1, "step": step, "loss": 0.46, "lr": _lr(step - 1),
                 "momentum": 0.9, "samples_per_s": 240000}
            if arm.schedule == "corrected":
                r["weight_decay_hidden"] = WD * r["lr"] / LR_MAX
            out.append(r)
        return out

    lines: list[dict[str, Any]] = []
    if arm.schedule is not None:
        lines.append({"kind": "event", "t": t, "event": "weight_decay_groups", "hidden": HIDDEN, "output": OUTPUT,
                      "weight_decay_hidden": arm.optim["weight_decay_hidden"],
                      "weight_decay_output": arm.optim["weight_decay_output"], "schedule": arm.schedule,
                      "lr_max": LR_MAX})
    for e in range(1, EPOCHS + 1):
        lines += train_records(e) + [val_record(e)]
        if resume_at is not None and e == resume_at + 2:
            # a crash after epoch resume_at + 2 that resumes from the checkpoint of epoch resume_at; the records of the
            # two epochs after it are rewritten (first with other values, which the rewind must drop)
            lines = lines[:-2 * 6] + [x for f in (resume_at + 1, resume_at + 2) for x in train_records(f)
                                      + [val_record(f, bad=True)]]
            lines.append({"kind": "event", "t": t + e, "event": "resume", "from_step": resume_at * SPE})
            if arm.schedule is not None:
                lines.append({**lines[0], "t": t + e})
            for f in (resume_at + 1, resume_at + 2):
                lines += train_records(f) + [val_record(f)]
    (d / "metrics.jsonl").write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in lines))
    kept = {"epoch": drops[-1][2], "auc": drops[-1][1], "loss": 0.40 + (peak - ema1[drops[-1][2] - 1])}
    best5 = drop_fields(ema5)[-1]
    summary = {"epochs_completed": EPOCHS, "state": state, "active_seconds": 1830.0,
               "ema": {"windows_epochs": [1.0, 5.0], "best": {"ema1": kept, "ema5": {
                   "epoch": best5[2], "auc": best5[1], "loss": 0.40 + (peak - ema5[best5[2] - 1])}},
                   "bn_reestimate": dict(BN_REESTIMATE)},
               "auc_ema1_drop": drops[-1][0], "auc_ema1_drop_epoch": EPOCHS, "auc_ema1_peak": drops[-1][1],
               "auc_ema1_peak_epoch": drops[-1][2]}
    (d / "summary.json").write_text(json.dumps(summary))
    (d / "status.json").write_text(json.dumps({"state": state, "active_seconds": 1830.0,
                                               "resumes": 0 if resume_at is None else 1}))
    return d


# (peak epochs, kept AUCs, drops) per arm and seed
MAIN = {
    "E035": ((30, 31, 29), (0.8913, 0.8915, 0.8914), (0.0040, 0.0045, 0.0050)),  # informative: mean 0.0045, SD 0.0005
    "E036": ((35, 36, 34), (0.8914, 0.8913, 0.8915), (0.0010, 0.0012, 0.0011)),  # supported
    "E037": ((28, 27, 29), (0.8912, 0.8913, 0.8914), (0.0050, 0.0055, 0.0060)),  # refuted: a larger drop
    "E038": ((31, 30, 32), (0.8914, 0.8913, 0.8915), (0.0040, 0.0042, 0.0044)),  # inconclusive: lower by < 2 x s
    "E039": ((39, 37, 40), (0.8914, 0.8915, 0.8913), (0.0002, 0.0003, 0.0)),  # inconclusive (peak at the end)
}


def build(root: Path, spec: dict[str, tuple], skip: tuple = (), failed: tuple = (), resume: tuple = ()) -> None:
    for k, (peaks, kepts, drops) in spec.items():
        for s, p, a, dr in zip(SEEDS, peaks, kepts, drops):
            if (k, s) in skip:
                continue
            make_run(root, ARMS[k], s, p, a, dr, state="failed" if (k, s) in failed else DONE,
                     resume_at=20 if (k, s) in resume else None)


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def selftest() -> int:
    ok = True

    def check(cond: bool, what: str) -> None:
        nonlocal ok
        ok &= bool(cond)
        print(f"  [{'ok' if cond else 'FAIL'}] {what}", flush=True)

    print("SYNTHETIC NUMBERS (selftest), NOT A RESULT")
    print("The records word the rule as quoted, the configs hash to the run ids, the queue queues them:")
    for k, arm in ARMS.items():
        text = _norm((ROOT / "memory" / "experiments" / f"{arm.record}.md").read_text())
        phrases = RULE_PHRASES + ([CONTROL_PHRASE] if k == CONTROL else [])
        check(all(_norm(p) in text for p in phrases), f"{arm.record}: the rule's sentences")
        c = load_config(ROOT / "configs" / arm.config, [])
        check((config_hash(c), c["experiment"]["name"]) == (arm.hash, arm.name), f"{arm.config}: {arm.run_id(1)}")
    q = load_yaml(ROOT / QUEUE) if (ROOT / QUEUE).is_file() else None
    if q is None:
        check(False, f"{QUEUE} exists")
    else:
        queued = sorted(f"{load_config(ROOT / e['config'], e.get('overrides') or [])['experiment']['name']}/"
                        f"{config_hash(load_config(ROOT / e['config'], e.get('overrides') or []))}-s{s}"
                        for e in q["runs"] for s in e["seeds"])
        check(queued == sorted(r for v in RUN_IDS.values() for r in v.values()), f"{QUEUE}: the 15 run ids")

    def scenario(title: str, spec: dict, want: dict[str, str], informative: bool | None, **kw) -> dict:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build(root, spec, **kw)
            res = readout(root)
            print(f"\n--- {title} (fake runs)\n" + "\n".join("    " + x for x in render(res).splitlines()[:30]))
        got = {k: res["verdicts"][k]["verdict"] for k in ARM_KEYS}
        check(got == want, f"{title}: verdicts {got}")
        check((res["control"] or {}).get("informative") == informative,
              f"{title}: control informative = {informative}")
        return res

    res = scenario("main", MAIN, {"E036": SUPPORTED, "E037": REFUTED, "E038": INCONCLUSIVE, "E039": LATE}, True,
                   resume=(("E035", 2), ("E039", 3)))
    m = res["runs"]["E035"][1]
    check(m["resumes"] == 1 and m["drop"] == drop_fields(curve(31, 0.8915, 0.0045))[-1][0],
          "a resumed run is read with labmind's rewinds (the dropped records differ)")
    st = res["stats"]["E035"]
    check(abs(st["drop_mean"] - 0.0045) < 1e-12 and abs(st["drop_sd"] - 0.0005) < 1e-9, "control: mean and sample SD")
    v = res["verdicts"]["E036"]
    check(abs(v["s"] - 0.0005) < 1e-9 and v["drop_diff"] < -2 * v["s"], "E036: s is the larger SD (the control's)")

    auc = copy.deepcopy(MAIN)
    auc["E038"] = ((31, 30, 32), (0.8900, 0.8901, 0.8899), (0.0010, 0.0011, 0.0012))  # kept EMA lower by > s'
    auc["E039"] = ((39, 39, 39), (0.8914, 0.8915, 0.8913), (0.0050, 0.0052, 0.0054))  # late peaks, larger drop
    res = scenario("kept EMA lower; late peaks with a larger drop", auc,
                   {"E036": SUPPORTED, "E037": REFUTED, "E038": REFUTED, "E039": REFUTED}, True)
    check(res["verdicts"]["E038"]["why"] == ["the mean kept-EMA val AUC is lower than the control's by more than 1 x "
                                             "s'"], "E038 refuted by the kept-EMA clause alone")

    late = copy.deepcopy(MAIN)
    late["E035"] = ((30, 39, 31), (0.8913, 0.8915, 0.8914), (0.0040, 0.0045, 0.0050))
    scenario("control peaks late in one seed", late, {k: INCONCLUSIVE for k in ARM_KEYS}, False)
    spread = copy.deepcopy(MAIN)
    spread["E035"] = ((30, 31, 29), (0.8913, 0.8915, 0.8914), (0.0010, 0.0045, 0.0080))
    scenario("control drop within 4 SD", spread, {k: INCONCLUSIVE for k in ARM_KEYS}, False)
    scenario("one arm run missing, one failed", MAIN,
             {"E036": SUPPORTED, "E037": NO_VERDICT, "E038": PENDING, "E039": LATE}, True,
             skip=(("E038", 3),), failed=(("E037", 2),))
    scenario("a control run missing", MAIN, {k: PENDING for k in ARM_KEYS}, None, skip=(("E035", 1),))

    print("\nChecks that stop the readout (each must raise ReadoutError):")

    def must_fail(title: str, tamper) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build(root, MAIN)
            tamper(root)
            try:
                readout(root)
            except ReadoutError as exc:
                check(True, f"{title}: {str(exc)[:110]}")
            else:
                check(False, f"{title}: not detected")

    def edit_metrics(arm: str, seed: int, fn) -> Any:
        def tamper(root: Path) -> None:
            p = run_path(root, ARMS[arm], seed) / "metrics.jsonl"
            rows = [json.loads(x) for x in p.read_text().splitlines()]
            rows = fn(rows)
            p.write_text("".join(json.dumps(r) + "\n" for r in rows))
        return tamper

    def edit_json(arm: str, seed: int, name: str, fn) -> Any:
        def tamper(root: Path) -> None:
            p = run_path(root, ARMS[arm], seed) / name
            p.write_text(json.dumps(fn(json.loads(p.read_text()))))
        return tamper

    def set_last_val(key: str, value: Any):
        def fn(rows):
            last = [r for r in rows if r.get("kind") == "eval"][-1]
            last[key] = value
            return rows
        return fn

    must_fail("a logged auc_ema1_drop differs from the recomputation",
              edit_metrics("E036", 1, set_last_val("auc_ema1_drop", 0.00001)))
    must_fail("a logged auc_ema1_peak_epoch differs", edit_metrics("E037", 2, set_last_val("auc_ema1_peak_epoch", 40)))
    must_fail("E039 logs a weight_decay_hidden off its lr",
              edit_metrics("E039", 1, set_last_val("weight_decay_hidden", 0.02)))
    must_fail("E038 logs weight_decay_hidden", edit_metrics("E038", 3, set_last_val("weight_decay_hidden", 0.02)))
    must_fail("a weight_decay_groups event in the control",
              edit_metrics("E035", 3, lambda rows: [{"kind": "event", "event": "weight_decay_groups"}] + rows))
    must_fail("E037's event names other decays", edit_metrics("E037", 1, lambda rows: [
        {**r, "weight_decay_hidden": 0.02} if r.get("event") == "weight_decay_groups" else r for r in rows]))
    must_fail("a val record twice without a resume", edit_metrics("E036", 2, lambda rows: rows + [
        [r for r in rows if r.get("kind") == "eval"][-1]]))
    must_fail("summary.json's ema.best.ema1 is not the EMA-1 peak", edit_json(
        "E036", 3, "summary.json", lambda s: {**s, "ema": {**s["ema"], "best": {
            **s["ema"]["best"], "ema1": {**s["ema"]["best"]["ema1"], "epoch": 12}}}}))
    must_fail("summary.json's auc_ema1_drop is not the epoch-40 value",
              edit_json("E035", 1, "summary.json", lambda s: {**s, "auc_ema1_drop": 0.0}))
    must_fail("no BatchNorm re-estimation in summary.json", edit_json(
        "E038", 1, "summary.json", lambda s: {**s, "ema": {k: v for k, v in s["ema"].items() if k != "bn_reestimate"}}))

    def wrong_config(root: Path) -> None:  # E039 without the corrected schedule: another hash
        p = run_path(root, ARMS["E039"], 2) / "config.yaml"
        c = load_yaml(p)
        c["optim"]["weight_decay_schedule"] = "constant"
        p.write_text(yaml.safe_dump(c, sort_keys=False))
    must_fail("config.yaml of another configuration", wrong_config)

    def other_dir(root: Path) -> None:
        (root / "runs" / ARMS["E036"].name / "0000000000-s1").mkdir()
    must_fail("another run directory of the same name and seed", other_dir)

    print("\nselftest " + ("PASSED" if ok else "FAILED"))
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--selftest", action="store_true", help="fake run directories in a temporary folder")
    ap.add_argument("--json", metavar="OUT", help="also write the readout as JSON")
    ap.add_argument("--root", default=str(ROOT), help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.selftest:
        return selftest()
    try:
        res = readout(Path(args.root))
    except ReadoutError as exc:
        print(f"readout stopped: {exc}", file=sys.stderr)
        return 2
    print(render(res))
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=1, default=str) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

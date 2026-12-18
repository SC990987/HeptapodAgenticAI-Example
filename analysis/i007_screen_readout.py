"""I007 screen (E042-E044, queue q017): the registered readout. Written on 2026-12-18, before any run of the screen
existed, and checked on fake run directories and fake data (--selftest, run by tests/test_i007_screen_readout.py).

    python analysis/i007_screen_readout.py [--json OUT]   # the screen, as far as its runs have completed
    python analysis/i007_screen_readout.py --selftest     # fake runs and data in a temporary folder; reads no run

It reads, for the six runs, metrics.jsonl (with labmind's resume rewinds), summary.json, status.json, config.yaml,
eval/val.json and checkpoints/ema1_best.pt, and E035's metrics.jsonl and status.json (runs/i006-control/92e932d6a4-s1
to -s3, for the reproduction report). For E042's rule it scores each run's ema1_best.pt on the CPU on the validation
rows of data/processed, with the twin mask of analysis/i007_duplicates.py (find_groups over the rows [0, 10.5M): the
training and validation rows; the slice stops at 10.5M, so no test row is read). It writes nothing into run
directories, and evaluates nothing on the test split.

The runs (queue/q017-i007-screen.yaml; runs/<experiment.name>/<hash>-s<seed>, seeds 1-3, 40 epochs each):
  E042 control: E035's recipe with I007's readouts      i007-control/92e932d6a4          i007_control.yaml
  E043 F3: without the 23,276 training rows that have   i007-drop-val-twins/e21f9a8fbb   i007_drop_val_twins.yaml
       a byte-identical validation row
  E044 F2 has no runs of its own: it reads E042's per-epoch readouts on the halves A and B.

It prints per run the kept 1-epoch EMA (summary.json ema.best.ema1: its epoch, its val AUC on all rows, auc_ema1_nodup
and the gap between them), the epoch and value of the best auc_ema1_nodup (ema.best_nodup.ema1), the CPU readout of
ema1_best.pt and its difference from the logged value, and the active hours; per arm the means and seed SDs (the same
for the 5-epoch EMA); E042's verdict and the reproduction of E035; E043's verdict with the numbers it compares; E044's
picks, held-out readings and verdict for the 1-epoch EMA, and the same reading for the 5-epoch EMA.

The rules, as the records word them (E042-E044, "Hypothesis and prediction", written 2026-12-18 before any code for
the screen; --selftest checks that the records still contain these sentences, RULE_PHRASES):

  [E042] Control rule, written 2026-12-18 before any code for the screen: the screen is informative if, on every
  seed, the logged `auc_ema1_nodup` of the kept 1-epoch EMA agrees within 1e-5 with an independent CPU readout of the
  same checkpoint (the twin mask of `analysis/i007_duplicates.py` and its own AUC code). Otherwise the logging is
  wrong, and no arm is read until it is fixed and the readouts are recomputed. Whether the runs reproduce E035's
  per-epoch val AUCs exactly is reported, not part of the rule; if they do not, E043 and E044 are read against this
  control's own numbers.

  [E043] Metrics. Issue metric `auc_ema1_nodup` at each seed's kept 1-epoch EMA (kept by val AUC on all rows, as in
  the control), and the gap `auc_ema1 - auc_ema1_nodup` there. Both arms are read on the same 477,163 rows: the twin
  mask is defined against all 10M training rows, before the drop. [...] Means over seeds 1-3.
  Rule, written 2026-12-18 before any code for the screen; against the control E042, same seeds:
  - supported: the mean gap is at most 0.0002, and the mean `auc_ema1_nodup` is no more than 0.0002 below the
    control's;
  - refuted: the mean gap is at least 0.0004 (most of the gap is not memorization of these copies), or the mean
    `auc_ema1_nodup` is more than 0.0003 below the control's (dropping the copies costs accuracy on unseen events);
  - inconclusive: otherwise, and if the control is not informative (E042's rule).

  [E044] For each run and EMA, each rule picks the epoch whose readout is highest on half A (rule "all": all rows of
  A; rule "nodup": the rows of A without a twin), both picks are read by `auc_nodup` on half B, and then A and B swap.
  [...] Metrics. Per seed, the held-out `auc_ema1_nodup` of rule nodup's pick minus rule all's, averaged over the two
  folds; the mean and SE of that difference over seeds 1-3; the number of seed-folds (of 6) in which the two rules
  pick the same epoch; the epochs picked.
  Rule, written 2026-12-18 before any code for the screen:
  - no effect: the two rules pick the same epoch in at least 5 of the 6 seed-folds;
  - otherwise, helps if the mean difference is positive and larger than twice its SE, hurts if it is negative and
    larger in size than twice its SE, and no effect if it is within twice its SE.
  The same reading for the 5-epoch EMA is reported, not decisive.

Where the words leave room (readings fixed here, with the script, before any run of the screen):
  1. A seed's kept 1-epoch EMA is summary.json's ema.best.ema1 (the first epoch with the highest auc_ema1, checked
     against the val records), its weights checkpoints/ema1_best.pt; its logged auc_ema1_nodup is the val record's of
     that epoch, which must equal ema.best.ema1.auc_nodup and ema1_best.pt's val_auc_nodup (checked).
  2. E042's CPU readout: ema1_best.pt loaded on the CPU into the config's network (higgs.model.build_model: the
     architecture only), in evaluation mode with the BatchNorm statistics stored in the checkpoint; the validation rows
     [10M, 10.5M) of data/processed scored in batches of 65,536 (sigmoid in float32, then float64). The rows without a
     twin: the validation rows in no group of analysis/i007_duplicates.find_groups (rows [0, 10.5M)) that has a
     training member; the readout stops unless they number 477,163 (22,837 with a twin, 23,276 training rows with a
     validation twin, no hash collision). The AUC: Mann-Whitney with average ranks (scipy.stats.rankdata), written here,
     not labmind's or higgs's. "Agrees within 1e-5": |logged - CPU| <= 1e-5, on each of seeds 1-3. The same readout of
     E043's runs is reported, not part of a rule.
  3. E043: a seed's gap is ema.best.ema1.auc - ema.best.ema1.auc_nodup; means are arithmetic over seeds 1-3,
     unrounded. "at most 0.0002": gap <= 0.0002; "no more than 0.0002 below the control's": control mean - arm mean <=
     0.0002; "at least 0.0004": gap >= 0.0004; "more than 0.0003 below": control mean - arm mean > 0.0003. The
     supported and refuted clauses cannot both hold; anything else is inconclusive, and so is every reading when E042's
     rule finds the control not informative.
  4. E044: "the epoch whose readout is highest" is the first of the 40 epochs with the highest value. Fold A->B: rule
     all picks on auc_ema1_half_a, rule nodup on auc_ema1_nodup_half_a, and both picks are read by
     auc_ema1_nodup_half_b; fold B->A: the picks on auc_ema1_half_b and auc_ema1_nodup_half_b, read by
     auc_ema1_nodup_half_a. A fold's difference is the held-out value at rule nodup's pick minus at rule all's (exactly 0
     when they pick the same epoch); a seed's is the mean of its two folds. SE: the sample SD over the three seeds (n -
     1) over sqrt(3). "at least 5 of the 6": >= 5, decided first; "larger than twice its SE": |mean| > 2 SE; "within
     twice its SE": |mean| <= 2 SE. The held-out val AUC on all rows of each pick (auc_ema1_half_b at fold A->B's picks,
     auc_ema1_half_a at B->A's) is reported, and the 5-epoch EMA's reading is computed the same way, not decisive.
  5. "No arm is read until it is fixed" (E042): with the control not informative, E043 is "inconclusive" (its own
     rule's word) and E044 "not read".
  6. A run without status.json, or not completed (running, interrupted), is pending; a failed or diverged run gives
     "no verdict" (the analyst decides). E043 needs E042's and E043's runs, E044 E042's only. Another run directory of
     the same experiment name and seed beside the queued one stops the readout.
  7. The reproduction of E035 (reported, not part of a rule): per seed, the control's val records against E035's
     (runs/i006-control/92e932d6a4-s<seed>): auc, loss, objective, auc_ema1, loss_ema1, auc_ema5 and loss_ema5 at each
     of the 40 epochs, "identical" or the largest difference of each and the first epoch and key that differ. The rules
     read E042's own numbers either way.

Checks of every completed run (the readout stops with exit code 2 if one fails): config.yaml hashes to the run id's
hash and holds the run's experiment name and seed, 40 epochs, the 5x512 BatchNorm network, weight EMAs of 1 and 5
epochs, the full protocol data, runtime.ema_bn_reestimate_rows 262144, ema_eval_every_epochs 1, ema_keep_best,
twin_readouts and ema_keep_best_nodup true, and data.drop_val_twins true in E043's runs and absent in E042's; the val
records are epochs 1-40, one each, each with finite auc, loss, auc_ema1, loss_ema1, auc_ema5, loss_ema5 and the 15
readouts (auc_nodup, auc_half_a, auc_half_b, auc_nodup_half_a, auc_nodup_half_b, and the same for ema1 and ema5); every
twin_index event records the protocol's rows, the counts above (val_twin_counts 22,373 and 464, hash_collisions,
label_mismatches and val_twins_positive 0), the halves' seed 20261218 and sizes (249,999 and 250,001; without twins
238,581 and 238,582), with one index key across the run's sessions, the six runs and summary.json's twins; E043's runs
have one drop_val_twins event per session (23,276 of 10,000,000 rows dropped, 9,976,724 kept, the run's index key) and
summary.json's drop_val_twins the same, E042's none; summary.json's ema.best.ema1 and ema5 are the first maxima of
auc_ema1 and auc_ema5 (epoch, auc, that epoch's loss and auc_<ema>_nodup), ema.best_nodup.ema1 and ema5 the first
maxima of auc_ema1_nodup and auc_ema5_nodup (epoch, auc_nodup, auc, loss), ema.bn_reestimate BN_REESTIMATE;
eval/val.json has n_nodup 477,163 and a finite auc_nodup; ema1_best.pt's epoch, val_auc and val_auc_nodup are
ema.best.ema1's.

Exit codes: 0 the readout (or a passing --selftest), 1 --selftest found a mismatch, 2 a check failed.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "3")  # before numpy and torch: q007 may be training meanwhile

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import statistics  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402
import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from labmind.config import config_hash, get_path, load_config, load_yaml  # noqa: E402
from labmind.tracking.runs import parse_metrics  # noqa: E402

QUEUE = "queue/q017-i007-screen.yaml"
SEEDS = (1, 2, 3)
EPOCHS = 40
TOL = 1e-5  # E042: "agrees within 1e-5"
SUPPORT_GAP, REFUTE_GAP = 2e-4, 4e-4  # E043: "the mean gap is at most 0.0002" / "at least 0.0004"
SUPPORT_NODUP, REFUTE_NODUP = 2e-4, 3e-4  # E043: "no more than 0.0002 below" / "more than 0.0003 below"
SAME_EPOCH_MIN, SE_MULT = 5, 2.0  # E044: "in at least 5 of the 6 seed-folds" / "twice its SE"
TRAIN_END, VISIBLE = 10_000_000, 10_500_000  # the paper protocol's training rows end, and its validation rows
SCORE_BATCH = 65_536
BN_REESTIMATE = {"rows": 262_144, "batch_size": 1024, "batches": 256, "seed": 20261216}
HALVES_SEED = 20261218
REAL_COUNTS = {"val": 500_000, "val_with_twin": 22_837, "val_twin_counts": {"1": 22_373, "2": 464},
               "val_without_twin": 477_163, "train": 10_000_000, "train_with_val_twin": 23_276, "hash_collisions": 0,
               "label_mismatches": 0, "val_twins_positive": 0}
REAL_HALVES = {"a": 249_999, "b": 250_001, "a_nodup": 238_581, "b_nodup": 238_582}
EMAS = ("ema1", "ema5")
READOUTS = ("nodup", "half_a", "half_b", "nodup_half_a", "nodup_half_b")  # higgs.twins.READOUTS
READOUT_KEYS = tuple(f"{p}_{r}" for p in ("auc", "auc_ema1", "auc_ema5") for r in READOUTS)
VAL_KEYS = ("auc", "loss", "auc_ema1", "loss_ema1", "auc_ema5", "loss_ema5") + READOUT_KEYS
E035 = ("i006-control", "92e932d6a4")  # E035's runs, which the control repeats (the same training hash)
REPRO_KEYS = ("auc", "loss", "objective", "auc_ema1", "loss_ema1", "auc_ema5", "loss_ema5")
DONE, PENDING, NO_VERDICT = "completed", "pending", "no verdict"
SUPPORTED, REFUTED, INCONCLUSIVE = "supported", "refuted", "inconclusive"
NO_EFFECT, HELPS, HURTS, NOT_READ = "no effect", "helps", "hurts", "not read"

# The records' sentences the rules above quote (--selftest: each must be in its record, whitespace aside)
RULE_PHRASES = {
    "E042": [
        "Control rule, written 2026-12-18 before any code for the screen: the screen is informative if, on every "
        "seed, the logged `auc_ema1_nodup` of the kept 1-epoch EMA agrees within 1e-5 with an independent CPU readout "
        "of the same checkpoint (the twin mask of `analysis/i007_duplicates.py` and its own AUC code). Otherwise the "
        "logging is wrong, and no arm is read until it is fixed and the readouts are recomputed. Whether the runs "
        "reproduce E035's per-epoch val AUCs exactly is reported, not part of the rule; if they do not, E043 and E044 "
        "are read against this control's own numbers.",
        "Metrics. Issue metric `auc_ema1_nodup` at each seed's kept 1-epoch EMA (ema1_best, kept by val AUC on all "
        "rows), and the gap `auc_ema1 - auc_ema1_nodup` there. Primary metric: the kept 1-epoch EMA's val AUC on all "
        "rows.",
    ],
    "E043": [
        "Rule, written 2026-12-18 before any code for the screen; against the control E042, same seeds:",
        "- supported: the mean gap is at most 0.0002, and the mean `auc_ema1_nodup` is no more than 0.0002 below the "
        "control's;",
        "- refuted: the mean gap is at least 0.0004 (most of the gap is not memorization of these copies), or the mean "
        "`auc_ema1_nodup` is more than 0.0003 below the control's (dropping the copies costs accuracy on unseen "
        "events);",
        "- inconclusive: otherwise, and if the control is not informative (E042's rule).",
        "Metrics. Issue metric `auc_ema1_nodup` at each seed's kept 1-epoch EMA (kept by val AUC on all rows, as in "
        "the control), and the gap `auc_ema1 - auc_ema1_nodup` there. Both arms are read on the same 477,163 rows: the "
        "twin mask is defined against all 10M training rows, before the drop.",
        "Means over seeds 1-3.",
    ],
    "E044": [
        "For each run and EMA, each rule picks the epoch whose readout is highest on half A (rule \"all\": all rows of "
        "A; rule \"nodup\": the rows of A without a twin), both picks are read by `auc_nodup` on half B, and then A "
        "and B swap.",
        "Metrics. Per seed, the held-out `auc_ema1_nodup` of rule nodup's pick minus rule all's, averaged over the two "
        "folds; the mean and SE of that difference over seeds 1-3; the number of seed-folds (of 6) in which the two "
        "rules pick the same epoch; the epochs picked.",
        "Rule, written 2026-12-18 before any code for the screen:",
        "- no effect: the two rules pick the same epoch in at least 5 of the 6 seed-folds;",
        "- otherwise, helps if the mean difference is positive and larger than twice its SE, hurts if it is negative "
        "and larger in size than twice its SE, and no effect if it is within twice its SE.",
        "The same reading for the 5-epoch EMA is reported, not decisive.",
    ],
}
RECORDS = {"E042": "E042-i007-screen-control-e035-s-recipe-with-t",
           "E043": "E043-i007-f3-train-without-the-23-276-trainin",
           "E044": "E044-i007-f2-select-each-ema-s-epoch-on-the-a"}


@dataclass(frozen=True)
class Arm:
    key: str
    record: str
    label: str
    name: str  # experiment.name
    hash: str  # labmind.config.config_hash of the config (--selftest recomputes it)
    config: str  # under configs/
    drop: bool  # data.drop_val_twins

    def run_id(self, seed: int) -> str:
        return f"{self.name}/{self.hash}-s{seed}"


ARMS = {
    "E042": Arm("E042", RECORDS["E042"], "control: E035's recipe with I007's readouts", "i007-control", "92e932d6a4",
                "modern/i007_control.yaml", False),
    "E043": Arm("E043", RECORDS["E043"], "F3: without the training copies of the validation twins",
                "i007-drop-val-twins", "e21f9a8fbb", "modern/i007_drop_val_twins.yaml", True),
}
CONTROL, F3 = "E042", "E043"
RUN_IDS = {k: {s: a.run_id(s) for s in SEEDS} for k, a in ARMS.items()}


@dataclass(frozen=True)
class Spec:
    """The rows the screen reads and the twin index its runs must record (--selftest: a small fake one)."""
    data: Path  # the prepared arrays (X.npy, y.npy)
    train_end: int  # training rows [0, train_end)
    visible: int  # validation rows [train_end, visible); nothing at or after it is read
    counts: dict
    halves: dict

    @property
    def rows(self) -> dict:
        return {"train_rows": [0, self.train_end], "val_rows": [self.train_end, self.visible]}


def real_spec(root: Path) -> Spec:
    return Spec(root / "data" / "processed", TRAIN_END, VISIBLE, REAL_COUNTS, REAL_HALVES)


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


def group_status(seeds: list[dict]) -> str:
    statuses = {m["status"] for m in seeds}
    if NO_VERDICT in statuses:
        return NO_VERDICT
    return PENDING if PENDING in statuses else DONE


def history(d: Path) -> dict[str, Any]:
    train, evals, events = parse_metrics(d / "metrics.jsonl")  # labmind's resume rewinds applied
    val_json = d / "eval" / "val.json"
    return {"train": train, "val": [e for e in evals if e.get("split", "val") == "val"], "events": events,
            "summary": json.loads((d / "summary.json").read_text()),
            "status": json.loads((d / "status.json").read_text()), "config": load_yaml(d / "config.yaml"),
            "val_json": json.loads(val_json.read_text()) if val_json.is_file() else {}}


# ---------------------------------------------------------------- checks and measures of one run
def _finite(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def first_max(values: list[float]) -> int:
    """The first epoch (1-based) with the highest value."""
    return values.index(max(values)) + 1


def check_config(c: dict, arm: Arm, seed: int) -> None:
    where = f"{arm.key} s{seed}"
    if config_hash(c) != arm.hash:
        raise ReadoutError(f"{where}: config.yaml hashes to {config_hash(c)}, not {arm.hash} ({arm.run_id(seed)})")
    want = {"experiment.name": arm.name, "seed": seed, "train.max_epochs": EPOCHS, "model.norm": "batch",
            "model.widths": [512] * 5, "train.ema_windows_epochs": [1, 5], "data.root": "data/processed",
            "data.protocol": "paper", "data.features": "all", "data.train_limit": None, "data.val_limit": None,
            "runtime.ema_bn_reestimate_rows": BN_REESTIMATE["rows"], "runtime.ema_eval_every_epochs": 1,
            "runtime.ema_keep_best": True, "runtime.twin_readouts": True, "runtime.ema_keep_best_nodup": True}
    for key, value in want.items():
        got = get_path(c, key, None)
        if got != value or type(got) is not type(value):
            raise ReadoutError(f"{where}: config.yaml has {key} = {got!r}, not {value!r}")
    data = c.get("data") or {}
    if arm.drop and data.get("drop_val_twins") is not True:
        raise ReadoutError(f"{where}: config.yaml has data.drop_val_twins = {data.get('drop_val_twins')!r}, not true")
    if not arm.drop and "drop_val_twins" in data:
        raise ReadoutError(f"{where}: config.yaml sets data.drop_val_twins")


def check_index(H: dict, arm: Arm, spec: Spec, where: str) -> str:
    """The twin index every session recorded (and, for F3, what it dropped); returns its key."""
    events = [e for e in H["events"] if e.get("event") == "twin_index"]
    if not events:
        raise ReadoutError(f"{where}: no twin_index event (runtime.twin_readouts)")
    keys = set()
    for e in events:
        got = {k: e.get(k) for k in spec.counts}
        if got != spec.counts:
            raise ReadoutError(f"{where}: a twin_index event counts {got}, not {spec.counts}")
        rows = {k: e.get(k) for k in spec.rows}
        if rows != spec.rows or e.get("protocol") != "paper":
            raise ReadoutError(f"{where}: a twin_index event of the rows {rows} ({e.get('protocol')}), not {spec.rows}")
        halves = {k: (e.get("halves") or {}).get(k) for k in spec.halves}
        if e.get("halves_seed") != HALVES_SEED or halves != spec.halves:
            raise ReadoutError(f"{where}: a twin_index event with halves {halves} of seed {e.get('halves_seed')}, not "
                               f"{spec.halves} of seed {HALVES_SEED}")
        keys.add(e.get("key"))
    if len(keys) != 1:
        raise ReadoutError(f"{where}: twin_index events of {len(keys)} different indexes ({sorted(map(str, keys))})")
    key = keys.pop()
    if (H["summary"].get("twins") or {}).get("key") != key:
        raise ReadoutError(f"{where}: summary.json's twins.key is {(H['summary'].get('twins') or {}).get('key')}, not "
                           f"the events' {key}")
    drops = [e for e in H["events"] if e.get("event") == "drop_val_twins"]
    if arm.drop:
        n, k = spec.counts["train"], spec.counts["train_with_val_twin"]
        want = {"dropped": k, "train_rows": n, "kept": n - k, "index": key}
        if len(drops) != len(events) or any({f: e.get(f) for f in want} != want for e in drops):
            raise ReadoutError(f"{where}: {len(drops)} drop_val_twins events for {len(events)} sessions, or not all "
                               f"{want}")
        if H["summary"].get("drop_val_twins") != want:
            raise ReadoutError(f"{where}: summary.json's drop_val_twins is {H['summary'].get('drop_val_twins')}, not "
                               f"{want}")
    elif drops or "drop_val_twins" in H["summary"]:
        raise ReadoutError(f"{where}: a drop_val_twins record in a run without data.drop_val_twins")
    return key


def check_kept(H: dict, where: str) -> dict[str, dict[str, Any]]:
    """Each EMA's kept readouts in summary.json, checked against the val records."""
    val, ema = H["val"], H["summary"].get("ema") or {}
    if ema.get("bn_reestimate") != BN_REESTIMATE:
        raise ReadoutError(f"{where}: summary.json's ema.bn_reestimate is {ema.get('bn_reestimate')}, not "
                           f"{BN_REESTIMATE}")
    out = {}
    for name in EMAS:
        k = first_max([float(r[f"auc_{name}"]) for r in val])
        r = val[k - 1]
        want = {"epoch": k, "auc": r[f"auc_{name}"], "loss": r[f"loss_{name}"], "auc_nodup": r[f"auc_{name}_nodup"]}
        got = (ema.get("best") or {}).get(name)
        if got != want:
            raise ReadoutError(f"{where}: summary.json's ema.best.{name} is {got}, not the first maximum of "
                               f"auc_{name} {want}")
        kn = first_max([float(r[f"auc_{name}_nodup"]) for r in val])
        rn = val[kn - 1]
        want_n = {"epoch": kn, "auc_nodup": rn[f"auc_{name}_nodup"], "auc": rn[f"auc_{name}"],
                  "loss": rn[f"loss_{name}"]}
        got = (ema.get("best_nodup") or {}).get(name)
        if got != want_n:
            raise ReadoutError(f"{where}: summary.json's ema.best_nodup.{name} is {got}, not the first maximum of "
                               f"auc_{name}_nodup {want_n}")
        out[name] = {"epoch": k, "auc": float(want["auc"]), "auc_nodup": float(want["auc_nodup"]),
                     "gap": float(want["auc"]) - float(want["auc_nodup"]), "best_nodup_epoch": kn,
                     "best_nodup": float(want_n["auc_nodup"])}
    return out


def reproduction(root: Path, val: list[dict], seed: int) -> dict[str, Any]:
    """The control's val records against E035's of the same seed (reported, not part of a rule)."""
    d = root / "runs" / E035[0] / f"{E035[1]}-s{seed}"
    if not (d / "status.json").is_file() or json.loads((d / "status.json").read_text()).get("state") != DONE:
        return {"run": f"{E035[0]}/{E035[1]}-s{seed}", "identical": None, "note": "E035's run not available"}
    _, evals, _ = parse_metrics(d / "metrics.jsonl")
    ref = {int(e["epoch"]): e for e in evals if e.get("split", "val") == "val"}
    largest = {k: 0.0 for k in REPRO_KEYS}
    first = None
    for r in val:
        q = ref.get(int(r["epoch"]), {})
        for k in REPRO_KEYS:
            a, b = r.get(k), q.get(k)
            if a == b:
                continue
            first = first or (int(r["epoch"]), k)
            largest[k] = max(largest[k], abs(a - b)) if _finite(a) and _finite(b) else math.inf
    identical = first is None and sorted(ref) == list(range(1, EPOCHS + 1))
    return {"run": f"{E035[0]}/{E035[1]}-s{seed}", "identical": identical, "first_difference": first,
            "largest": largest}


def measure(root: Path, arm: Arm, seed: int, spec: Spec) -> dict[str, Any]:
    """One run's measures from its files; only its state if it has not completed."""
    state = run_state(root, arm, seed)
    out: dict[str, Any] = {"seed": seed, "run": arm.run_id(seed), "state": state, "status": seed_status(state)}
    if state != DONE:
        return out
    where = f"{arm.key} s{seed}"
    H = history(run_path(root, arm, seed))
    check_config(H["config"], arm, seed)
    val = H["val"]
    epochs = [int(r["epoch"]) for r in val]
    if epochs != list(range(1, EPOCHS + 1)):
        more = "..." if len(epochs) > 6 else ""
        raise ReadoutError(f"{where}: val records of epochs {epochs[:6]}{more}, not one per epoch 1-{EPOCHS}")
    for r in val:
        bad = [k for k in VAL_KEYS if not _finite(r.get(k))]
        if bad:
            raise ReadoutError(f"{where}: the epoch-{r['epoch']} val record lacks a finite {', '.join(bad)}")
    key = check_index(H, arm, spec, where)
    kept = check_kept(H, where)
    vj = H["val_json"]
    if vj.get("n_nodup") != spec.counts["val_without_twin"] or not _finite(vj.get("auc_nodup")):
        raise ReadoutError(f"{where}: eval/val.json has n_nodup {vj.get('n_nodup')} and auc_nodup "
                           f"{vj.get('auc_nodup')}, not {spec.counts['val_without_twin']} rows and a finite AUC")
    out.update(key=key, kept=kept, resumes=sum(1 for e in H["events"] if e.get("event") == "resume"),
               active_hours=float(H["status"].get("active_seconds") or H["summary"].get("active_seconds") or 0) / 3600,
               halves={name: {k: [float(r[f"auc_{name}_{k}"]) for r in val]
                              for k in ("half_a", "half_b", "nodup_half_a", "nodup_half_b")} for name in EMAS})
    if arm.key == CONTROL:
        out["reproduction"] = reproduction(root, val, seed)
    return out


# ---------------------------------------------------------------- E042's CPU readout
def _load_rows(data: Path, stop: int) -> tuple[np.ndarray, np.ndarray]:
    """Rows [0, stop) of the prepared arrays, memory-mapped: the slice is all that is read."""
    X = np.load(data / "X.npy", mmap_mode="r")
    y = np.load(data / "y.npy", mmap_mode="r")
    if X.shape[0] < stop or y.shape[0] != X.shape[0]:
        raise ReadoutError(f"{data}: {X.shape[0]:,} rows, fewer than {stop:,}")
    return X[:stop], y[:stop]


def twin_mask(spec: Spec) -> dict[str, Any]:
    """The validation rows with a byte-identical training row, by analysis/i007_duplicates.find_groups over the
    training and validation rows; with the validation rows and labels."""
    if str(ROOT / "analysis") not in sys.path:
        sys.path.insert(0, str(ROOT / "analysis"))
    from i007_duplicates import find_groups

    X, y = _load_rows(spec.data, spec.visible)
    assert X.shape[0] == spec.visible  # nothing at or after the validation rows
    G = find_groups(X)
    m = G.members  # rows of [0, visible), -1 padding
    with_train = ((m >= 0) & (m < spec.train_end)).any(axis=1)
    with_val = (m >= spec.train_end).any(axis=1)
    both = m[with_train & with_val]
    has = np.zeros(spec.visible - spec.train_end, dtype=bool)
    has[both[both >= spec.train_end] - spec.train_end] = True
    n_train = int(((both >= 0) & (both < spec.train_end)).sum())
    want = (spec.counts["val_with_twin"], spec.counts["train_with_val_twin"], 0)
    if (int(has.sum()), n_train, G.collisions) != want:
        raise ReadoutError(f"the twin mask of find_groups: {int(has.sum()):,} validation rows with a training twin, "
                           f"{n_train:,} training rows with a validation twin, {G.collisions} hash collisions; the "
                           f"runs' index records {want}")
    return {"has_twin": has, "X": np.array(X[spec.train_end:], dtype=np.float32),  # a copy: writable, in memory
            "y": np.asarray(y[spec.train_end:]) > 0.5}


def mw_auc(y: np.ndarray, s: np.ndarray) -> float:
    """The AUC as the Mann-Whitney statistic with average ranks for ties (independent of labmind's and higgs's code)."""
    from scipy.stats import rankdata

    y = np.asarray(y, dtype=bool)
    n1 = int(y.sum())
    n0 = y.size - n1
    if n1 == 0 or n0 == 0:
        return math.nan
    r = rankdata(np.asarray(s, dtype=np.float64))
    return float((r[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def cpu_readout(d: Path, cfg: dict, kept: dict, mask: dict, where: str) -> dict[str, Any]:
    """ema1_best.pt scored on the CPU on the validation rows; its AUCs on all rows and without twins."""
    import torch

    from higgs.model import build_model

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "3")))
    saved = torch.load(d / "checkpoints" / "ema1_best.pt", map_location="cpu", weights_only=True)
    k = kept["ema1"]
    got = (saved.get("epoch"), saved.get("val_auc"), saved.get("val_auc_nodup"))
    if got != (k["epoch"], k["auc"], k["auc_nodup"]):
        raise ReadoutError(f"{where}: ema1_best.pt holds (epoch, val_auc, val_auc_nodup) {got}, not summary.json's "
                           f"ema.best.ema1 {(k['epoch'], k['auc'], k['auc_nodup'])}")
    X = mask["X"]
    model = build_model(X.shape[1], cfg["model"])
    model.load_state_dict(saved["model"])
    model.eval()
    if any(t.device.type != "cpu" for t in list(model.parameters()) + list(model.buffers())):
        raise ReadoutError(f"{where}: the network is not on the CPU")
    parts = []
    with torch.no_grad():
        for i in range(0, X.shape[0], SCORE_BATCH):
            parts.append(torch.sigmoid(model(torch.from_numpy(X[i:i + SCORE_BATCH]))).float().numpy())
    s = np.concatenate(parts).astype(np.float64)
    y, nod = mask["y"], ~mask["has_twin"]
    cpu, cpu_all = mw_auc(y[nod], s[nod]), mw_auc(y, s)
    return {"epoch": k["epoch"], "logged": k["auc_nodup"], "cpu": cpu, "diff": k["auc_nodup"] - cpu,
            "logged_auc": k["auc"], "cpu_auc": cpu_all, "diff_auc": k["auc"] - cpu_all, "n_nodup": int(nod.sum())}


# ---------------------------------------------------------------- the rules
def mean_sd(values: list[float]) -> tuple[float, float]:
    return statistics.mean(values), statistics.stdev(values)


def arm_stats(seeds: list[dict]) -> dict[str, Any]:
    """Means and sample SDs over the seeds of one arm (all completed), per EMA."""
    out = {}
    for name in EMAS:
        kept = [m["kept"][name] for m in seeds]
        am, asd = mean_sd([k["auc"] for k in kept])
        nm, nsd = mean_sd([k["auc_nodup"] for k in kept])
        gm, gsd = mean_sd([k["gap"] for k in kept])
        out[name] = {"auc_mean": am, "auc_sd": asd, "nodup_mean": nm, "nodup_sd": nsd, "gap_mean": gm, "gap_sd": gsd,
                     "epochs": [k["epoch"] for k in kept], "best_nodup_epochs": [k["best_nodup_epoch"] for k in kept]}
    return out


def control_rule(cpu: list[dict]) -> dict[str, Any]:
    """E042: informative if on every seed the logged auc_ema1_nodup agrees within 1e-5 with the CPU readout."""
    off = [(i + 1, c["diff"]) for i, c in enumerate(cpu) if not abs(c["diff"]) <= TOL]
    why = [f"seed {s}: logged minus CPU {d:+.2e}, beyond 1e-5" for s, d in off]
    return {"informative": not off, "why": why, "diffs": [c["diff"] for c in cpu]}


def e043_rule(ctl: dict[str, Any], arm: dict[str, Any], informative: bool) -> dict[str, Any]:
    """E043 against E042 (``ctl``, ``arm``: :func:`arm_stats`' ema1 entries)."""
    gap, below = arm["gap_mean"], ctl["nodup_mean"] - arm["nodup_mean"]  # below > 0: the arm's auc_ema1_nodup lower
    out = {"gap": gap, "control_gap": ctl["gap_mean"], "nodup_below": below,
           "auc_diff": arm["auc_mean"] - ctl["auc_mean"], "why": []}
    if not informative:
        out.update(verdict=INCONCLUSIVE, why=["the control is not informative (E042's rule)"])
        return out
    refuted = []
    if gap >= REFUTE_GAP:
        refuted.append(f"the mean gap {gap:.5f} is at least 0.0004")
    if below > REFUTE_NODUP:
        refuted.append(f"the mean auc_ema1_nodup is {below:.5f} below the control's, more than 0.0003")
    if refuted:
        out.update(verdict=REFUTED, why=refuted)
    elif gap <= SUPPORT_GAP and below <= SUPPORT_NODUP:
        out.update(verdict=SUPPORTED, why=[f"the mean gap {gap:.5f} is at most 0.0002 and the mean auc_ema1_nodup is "
                                           f"{below:+.5f} below the control's (at most 0.0002)"])
    else:
        out.update(verdict=INCONCLUSIVE, why=[f"the mean gap {gap:.5f} and auc_ema1_nodup {below:+.5f} below the "
                                              "control's meet neither clause"])
    return out


def e044_seed(halves: dict[str, list[float]]) -> dict[str, Any]:
    """One run's two folds for one EMA (``halves``: its per-epoch half_a, half_b, nodup_half_a, nodup_half_b)."""
    folds = []
    for fold, pick_all, pick_nodup, held_nodup, held_all in (
            ("A->B", "half_a", "nodup_half_a", "nodup_half_b", "half_b"),
            ("B->A", "half_b", "nodup_half_b", "nodup_half_a", "half_a")):
        ea, en = first_max(halves[pick_all]), first_max(halves[pick_nodup])
        hn, ha = halves[held_nodup], halves[held_all]
        folds.append({"fold": fold, "epoch_all": ea, "epoch_nodup": en, "same": ea == en,
                      "nodup_at_all": hn[ea - 1], "nodup_at_nodup": hn[en - 1], "diff": hn[en - 1] - hn[ea - 1],
                      "all_at_all": ha[ea - 1], "all_at_nodup": ha[en - 1], "diff_all": ha[en - 1] - ha[ea - 1]})
    return {"folds": folds, "diff": (folds[0]["diff"] + folds[1]["diff"]) / 2,
            "diff_all": (folds[0]["diff_all"] + folds[1]["diff_all"]) / 2, "same": sum(f["same"] for f in folds)}


def e044_rule(seeds: list[dict[str, Any]]) -> dict[str, Any]:
    """E044's rule over the seeds' :func:`e044_seed` results."""
    diffs = [s["diff"] for s in seeds]
    mean = statistics.mean(diffs)
    se = statistics.stdev(diffs) / math.sqrt(len(diffs))
    same = sum(s["same"] for s in seeds)
    folds = 2 * len(seeds)
    out = {"mean": mean, "se": se, "same": same, "folds": folds,
           "mean_all": statistics.mean([s["diff_all"] for s in seeds])}
    if same >= SAME_EPOCH_MIN:
        out.update(verdict=NO_EFFECT, why=f"the rules pick the same epoch in {same} of {folds} seed-folds")
    elif mean > 0 and mean > SE_MULT * se:
        out.update(verdict=HELPS, why=f"mean {mean:+.6f} positive, larger than 2 SE = {SE_MULT * se:.6f}")
    elif mean < 0 and -mean > SE_MULT * se:
        out.update(verdict=HURTS, why=f"mean {mean:+.6f} negative, larger in size than 2 SE = {SE_MULT * se:.6f}")
    else:
        out.update(verdict=NO_EFFECT, why=f"mean {mean:+.6f} within 2 SE = {SE_MULT * se:.6f} (same epoch in {same} "
                                          f"of {folds})")
    return out


def readout(root: Path, spec: Spec | None = None) -> dict[str, Any]:
    spec = spec or real_spec(root)
    runs = {k: [measure(root, a, s, spec) for s in SEEDS] for k, a in ARMS.items()}
    status = {k: group_status(v) for k, v in runs.items()}
    done = [(k, m) for k, v in runs.items() for m in v if m["status"] == DONE]
    keys = {m["key"] for _, m in done}
    if len(keys) > 1:
        raise ReadoutError(f"the runs record {len(keys)} different twin indexes ({sorted(keys)})")
    if done:
        mask = twin_mask(spec)
        for k, m in done:
            d = run_path(root, ARMS[k], m["seed"])
            m["cpu"] = cpu_readout(d, load_yaml(d / "config.yaml"), m["kept"], mask, f"{k} s{m['seed']}")
    stats = {k: arm_stats(v) for k, v in runs.items() if status[k] == DONE}
    res: dict[str, Any] = {"runs": runs, "status": status, "stats": stats, "control": None, "verdicts": {},
                           "e044": {}}
    if status[CONTROL] == DONE:
        res["control"] = control_rule([m["cpu"] for m in runs[CONTROL]])
    informative = bool(res["control"] and res["control"]["informative"])
    # E043: F3 against the control
    if NO_VERDICT in (status[F3], status[CONTROL]):
        res["verdicts"]["E043"] = {"verdict": NO_VERDICT, "why": ["a failed or diverged run (status.json): the analyst "
                                                                  "decides"]}
    elif PENDING in (status[F3], status[CONTROL]):
        res["verdicts"]["E043"] = {"verdict": PENDING, "why": ["runs not completed yet"]}
    else:
        res["verdicts"]["E043"] = e043_rule(stats[CONTROL]["ema1"], stats[F3]["ema1"], informative)
    # E044: the control's runs only
    if status[CONTROL] != DONE:
        res["verdicts"]["E044"] = {"verdict": status[CONTROL] if status[CONTROL] == NO_VERDICT else PENDING,
                                   "why": ["the control's runs are not all completed"]}
    else:
        for name in EMAS:
            seeds = [e044_seed(m["halves"][name]) for m in runs[CONTROL]]
            res["e044"][name] = {"seeds": seeds, **e044_rule(seeds)}
        if informative:
            res["verdicts"]["E044"] = {"verdict": res["e044"]["ema1"]["verdict"], "why": [res["e044"]["ema1"]["why"]]}
        else:
            res["verdicts"]["E044"] = {"verdict": NOT_READ, "why": ["the control is not informative (E042's rule: no "
                                                                    "arm is read until the logging is fixed)"]}
    return res


# ---------------------------------------------------------------- report
def _f(x: float | None, nd: int = 5) -> str:
    return "-" if x is None else f"{x:.{nd}f}"


def render(res: dict[str, Any]) -> str:
    L = ["I007 screen (E042-E044, queue q017): 40 epochs, seeds 1-3; validation only", ""]
    L.append("arm   seed  kept EMA-1: epoch  val AUC  auc_ema1_nodup  gap      best nodup (epoch)  CPU nodup (logged - "
             "CPU)  hours")
    for k in ARMS:
        for m in res["runs"][k]:
            if m["status"] != DONE:
                L.append(f"{k}  s{m['seed']}   {m['state']}  ({m['run']})")
                continue
            e, c = m["kept"]["ema1"], m["cpu"]
            L.append(f"{k}  s{m['seed']}               {e['epoch']:>2}  {_f(e['auc'])}  {_f(e['auc_nodup'])}         "
                     f"{_f(e['gap'])}  {_f(e['best_nodup'])} ({e['best_nodup_epoch']:>2})     {_f(c['cpu'])} "
                     f"({c['diff']:+.1e})      {m['active_hours']:.2f}"
                     + (f"  resumed {m['resumes']}x" if m["resumes"] else ""))
    L += ["", "arm   EMA   mean ± SD: kept val AUC    auc_<ema>_nodup      gap                  kept epochs  best "
              "nodup epochs"]
    for k, arm in ARMS.items():
        st = res["stats"].get(k)
        if st is None:
            L.append(f"{k}  {res['status'][k]}")
            continue
        for name in EMAS:
            s = st[name]
            L.append(f"{k}  {name}  {_f(s['auc_mean'])} ± {_f(s['auc_sd'])}   {_f(s['nodup_mean'])} ± "
                     f"{_f(s['nodup_sd'])}   {_f(s['gap_mean'])} ± {_f(s['gap_sd'])}   {s['epochs']}  "
                     f"{s['best_nodup_epochs']}" + (f"  {arm.label}" if name == "ema1" else ""))
    L.append("")
    ctl = res["control"]
    if ctl is None:
        L.append(f"E042 control rule: {res['status'][CONTROL]}")
    else:
        L.append("E042 control rule: " + ("informative" if ctl["informative"] else
                                           "NOT informative: " + "; ".join(ctl["why"]))
                 + f" (logged minus CPU per seed: {', '.join(f'{d:+.2e}' for d in ctl['diffs'])}; within 1e-5)")
        for m in res["runs"][CONTROL]:
            r = m["reproduction"]
            if r["identical"] is None:
                L.append(f"  E035 reproduction, seed {m['seed']}: {r['note']}")
            elif r["identical"]:
                L.append(f"  E035 reproduction, seed {m['seed']}: identical val records at epochs 1-{EPOCHS} "
                         f"({', '.join(REPRO_KEYS)})")
            else:
                big = ", ".join(f"{k} {v:.2e}" for k, v in r["largest"].items() if v)
                e, k = r["first_difference"] or (None, None)
                L.append(f"  E035 reproduction, seed {m['seed']}: differs, first at epoch {e} ({k}); largest "
                         f"|differences| {big}")
    for m in res["runs"][F3]:
        if m["status"] == DONE:
            L.append(f"  E043 seed {m['seed']} CPU readout (reported): logged minus CPU {m['cpu']['diff']:+.2e}")
    v = res["verdicts"]["E043"]
    L += ["", f"E043 (F3) against E042: {v['verdict'].upper()} ({'; '.join(v['why'])})"]
    if "gap" in v:
        L.append(f"    mean gap {v['gap']:.5f} (control {v['control_gap']:.5f}; supported <= 0.0002, refuted >= 0.0004);"
                 f" mean auc_ema1_nodup {v['nodup_below']:+.5f} below the control's (supported <= 0.0002, refuted > "
                 f"0.0003); kept EMA-1 val AUC on all rows {v['auc_diff']:+.5f} against the control")
    v = res["verdicts"]["E044"]
    L += ["", f"E044 (F2, the control's logs): {v['verdict'].upper()} ({'; '.join(v['why'])})"]
    for name in EMAS:
        r = res["e044"].get(name)
        if r is None:
            continue
        L.append(f"  {name}{' (decisive)' if name == 'ema1' else ' (reported, not decisive)'}: mean {r['mean']:+.6f} ± "
                 f"SE {r['se']:.6f}; same epoch in {r['same']} of {r['folds']} seed-folds; on all rows of the held-out "
                 f"half {r['mean_all']:+.6f}; reading: {r['verdict']}")
        for m, s in zip(res["runs"][CONTROL], r["seeds"]):
            parts = [f"{f['fold']} picks all {f['epoch_all']:>2}, nodup {f['epoch_nodup']:>2}: held-out nodup "
                     f"{_f(f['nodup_at_all'])} -> {_f(f['nodup_at_nodup'])} ({f['diff']:+.6f}), all rows "
                     f"{_f(f['all_at_all'])} -> {_f(f['all_at_nodup'])}" for f in s["folds"]]
            L.append(f"    s{m['seed']}: {' | '.join(parts)}; seed {s['diff']:+.6f}")
    return "\n".join(L)


# ---------------------------------------------------------------- selftest: fake runs and fake data
FAKE_TRAIN, FAKE_VAL, FAKE_TEST, N_POS, N_TWIN = 1_200, 2_000, 400, 1_000, 100
BOTTOM, TOP = 0.3, 0.95  # a fake network's input for backgrounds below and above every positive
COLUMNS = {(k, s): i for i, (k, s) in enumerate((k, s) for k in ARMS for s in SEEDS)}  # each run reads its column


def fake_spec(root: Path) -> Spec:
    counts = {"val": FAKE_VAL, "val_with_twin": N_TWIN, "val_twin_counts": {"1": N_TWIN - 1, "2": 1},
              "val_without_twin": FAKE_VAL - N_TWIN, "train": FAKE_TRAIN, "train_with_val_twin": N_TWIN + 1,
              "hash_collisions": 0, "label_mismatches": 0, "val_twins_positive": 0}
    halves = {"a": FAKE_VAL // 2, "b": FAKE_VAL // 2, "a_nodup": (FAKE_VAL - N_TWIN) // 2,
              "b_nodup": (FAKE_VAL - N_TWIN) // 2}
    return Spec(root / "data" / "processed", FAKE_TRAIN, FAKE_TRAIN + FAKE_VAL, counts, halves)


def _place(col: np.ndarray, negs: np.ndarray, k: int) -> None:
    """Backgrounds ``negs`` that rank above ``k`` positive-background pairs in all: some above every positive, one
    between the positives, the rest below every positive (positives at 0.5 + 0.4 i / N_POS)."""
    q, r = divmod(k, N_POS)
    if q + (r > 0) > negs.size:
        raise ValueError("too many inversions for the backgrounds")
    col[negs] = BOTTOM
    col[negs[:q]] = TOP
    if r:
        col[negs[q]] = 0.5 + 0.4 * (r - 1) / N_POS + 0.2 / N_POS


def make_data(root: Path, targets: dict[tuple[str, int], tuple[float, float]]) -> dict[tuple[str, int], tuple]:
    """A fake data/processed whose validation rows give each run's column (COLUMNS) the AUCs it is designed for:
    ``targets`` (auc_nodup, gap) -> the exact (auc_nodup, auc on all rows). 100 validation backgrounds have a training
    twin (one of them two), two validation backgrounds are copies of each other, two training rows too, and a test row
    copies a validation row (none of these is a twin)."""
    rng = np.random.default_rng(7)
    n = FAKE_TRAIN + FAKE_VAL + FAKE_TEST
    X = rng.uniform(-1.0, 1.0, size=(n, 28)).astype(np.float32)
    y = rng.integers(0, 2, size=n).astype(np.float32)
    roles = rng.permutation(FAKE_VAL)
    pos, neg0, twin = roles[:N_POS], roles[N_POS:FAKE_VAL - N_TWIN], roles[FAKE_VAL - N_TWIN:]
    vv = neg0[:2]
    V = FAKE_TRAIN
    y[V + pos], y[V + neg0], y[V + twin] = 1.0, 0.0, 0.0
    actual = {}
    for run, (t_nodup, gap) in targets.items():
        k0 = round((1.0 - t_nodup) * N_POS * neg0.size)
        k1 = round((1.0 - (t_nodup + gap)) * N_POS * (neg0.size + twin.size)) - k0
        if not 0 <= k1 <= N_POS * twin.size:
            raise ValueError(f"{run}: gap {gap} not reachable")
        col = np.empty(FAKE_VAL, dtype=np.float64)
        col[rng.permutation(pos)] = 0.5 + 0.4 * np.arange(N_POS) / N_POS
        _place(col, rng.permutation(neg0[2:]), k0)
        col[vv] = BOTTOM
        _place(col, rng.permutation(twin), k1)
        X[V:V + FAKE_VAL, COLUMNS[run]] = col
        actual[run] = (1.0 - k0 / (N_POS * neg0.size), 1.0 - (k0 + k1) / (N_POS * (neg0.size + twin.size)))
    X[V + vv[1]] = X[V + vv[0]]
    tr = rng.choice(FAKE_TRAIN, size=N_TWIN + 3, replace=False)
    for i, r in enumerate(twin):
        X[tr[i]], y[tr[i]] = X[V + r], 0.0
    X[tr[N_TWIN]], y[tr[N_TWIN]] = X[V + twin[0]], 0.0  # a second training twin
    X[tr[N_TWIN + 2]] = X[tr[N_TWIN + 1]]  # a pair within the training rows
    X[V + FAKE_VAL] = X[V + neg0[5]]  # a test row with a validation twin: never read
    d = root / "data" / "processed"
    d.mkdir(parents=True)
    np.save(d / "X.npy", X)
    np.save(d / "y.npy", y)
    return actual


_NETS: dict[int, dict] = {}


def fake_network(cfg_model: dict, column: int) -> dict:
    """The state dict of the config's network that maps a row to an increasing function of one column: unit 0 of each
    layer carries it (weights 1), every other weight and bias is 0, and BatchNorm is the identity (eval mode)."""
    if column not in _NETS:
        import torch

        from higgs.model import build_model

        model = build_model(28, cfg_model)
        with torch.no_grad():
            for mod in model.modules():
                if isinstance(mod, torch.nn.Linear):
                    mod.weight.zero_()
                    mod.bias.zero_()
                elif isinstance(mod, torch.nn.BatchNorm1d):
                    mod.running_mean.zero_()
                    mod.running_var.fill_(1.0)
                    mod.weight.fill_(1.0)
                    mod.bias.zero_()
            linears = [mod for mod in model.modules() if isinstance(mod, torch.nn.Linear)]
            linears[0].weight[0, column] = 1.0
            for mod in linears[1:]:
                mod.weight[0, 0] = 1.0
        _NETS[column] = {k: v.clone() for k, v in model.state_dict().items()}
    return _NETS[column]


def peaked(epoch: int, value: float, slope: float = 1e-4) -> list[float]:
    """A value per epoch 1-40 with its single maximum ``value`` at ``epoch``."""
    return [value - slope * abs(e - epoch) for e in range(1, EPOCHS + 1)]


@dataclass
class FakeRun:
    kept: int  # the kept 1-epoch EMA's epoch
    best_nodup: int  # the epoch of its best auc_ema1_nodup
    nodup: float  # designed auc_ema1_nodup at the kept epoch
    gap: float  # designed gap there
    picks: tuple = (27, 27, 26, 26)  # E044, ema1: the peaks of half_a, nodup_half_a, half_b, nodup_half_b
    picks5: tuple = (30, 30, 30, 30)  # the same for ema5
    logged_offset: float = 0.0  # added to the logged auc_ema1_nodup at the kept epoch (E042's tolerance)
    state: str = DONE
    resume_at: int | None = None


def make_run(root: Path, arm: Arm, seed: int, f: FakeRun, actual: tuple[float, float], spec: Spec) -> Path:
    """A fake completed run with the files the readout reads; ``actual``: (auc_nodup, auc) of its network's CPU readout.
    ``resume_at``: a resume after that epoch, with the records of the two epochs after it written twice (the first time
    with other values, which the rewind drops) and a second session's events."""
    import torch

    d = run_path(root, arm, seed)
    (d / "checkpoints").mkdir(parents=True)
    (d / "eval").mkdir()
    c = load_config(ROOT / "configs" / arm.config, [])
    c["seed"] = seed
    (d / "config.yaml").write_text(yaml.safe_dump(c, sort_keys=False))
    nodup_k, auc_k = actual[0] + f.logged_offset, actual[1]
    K, Kn = f.kept, f.best_nodup
    cur = {"auc_ema1": peaked(K, auc_k),
           "auc_ema1_nodup": [nodup_k + 1e-4 * (abs(K - Kn) - abs(e - Kn)) for e in range(1, EPOCHS + 1)],
           "auc_ema5": peaked(K + 2, auc_k + 2e-4), "auc_ema5_nodup": peaked(K + 1, nodup_k + 2e-4),
           "auc": peaked(min(K, 33), auc_k - 7e-3), "auc_nodup": peaked(min(K, 33), nodup_k - 7e-3)}
    for name, picks in (("ema1", f.picks), ("ema5", f.picks5)):
        for key, p, top in zip(("half_a", "nodup_half_a", "half_b", "nodup_half_b"), picks,
                               (0.8970, 0.8962, 0.8968, 0.8958)):
            cur[f"auc_{name}_{key}"] = peaked(p, top)
    for key, p, top in zip(("half_a", "nodup_half_a", "half_b", "nodup_half_b"), (30, 30, 31, 31),
                           (0.890, 0.889, 0.891, 0.888)):
        cur[f"auc_{key}"] = peaked(p, top)
    loss = {n: [0.4 + (max(cur[f"auc_{n}"]) - a) for a in cur[f"auc_{n}"]] for n in EMAS}
    t, spe = 1.8e9, 9765
    index = {"version": 1, "manifest_sha256": "0" * 64, "file_rows": FAKE_TRAIN + FAKE_VAL + FAKE_TEST,
             "protocol": "paper", **spec.rows, "test_rows": [spec.visible, spec.visible + FAKE_TEST],
             "halves_seed": HALVES_SEED, "key": "f" * 16, **spec.counts,
             "halves": {**spec.halves, "strata": {}}, "file": None, "built": True, "seconds": 0.1}
    n, k = spec.counts["train"], spec.counts["train_with_val_twin"]
    drop = {"dropped": k, "train_rows": n, "kept": n - k, "index": index["key"]}

    def session() -> list[dict]:
        ev = [{"kind": "event", "t": t, "event": "twin_index", **index}]
        if arm.drop:
            ev.append({"kind": "event", "t": t, "event": "drop_val_twins", **drop})
        return ev

    def val_record(e: int, bad: bool = False) -> dict[str, Any]:
        r = {"kind": "eval", "t": t + e, "split": "val", "epoch": e, "step": e * spe,
             "loss": 0.45 - cur["auc"][e - 1] / 10, "objective": 0.45 - cur["auc"][e - 1] / 10, "lr": 1e-3,
             "momentum": 0.9}
        r.update({key: v[e - 1] - (0.01 if bad else 0.0) for key, v in cur.items()})
        r.update({f"loss_{name}": loss[name][e - 1] for name in EMAS})
        return r

    def train_record(e: int) -> dict[str, Any]:
        return {"kind": "train", "t": t + e, "epoch": e - 1, "step": e * spe, "loss": 0.46, "lr": 1e-3,
                "momentum": 0.9, "samples_per_s": 240000}

    lines = session()
    for e in range(1, EPOCHS + 1):
        lines += [train_record(e), val_record(e)]
        if f.resume_at is not None and e == f.resume_at + 2:
            lines = lines[:-4] + [x for g in (f.resume_at + 1, f.resume_at + 2) for x in (train_record(g),
                                                                                        val_record(g, bad=True))]
            lines += session() + [{"kind": "event", "t": t + e, "event": "resume", "from_step": f.resume_at * spe}]
            for g in (f.resume_at + 1, f.resume_at + 2):
                lines += [train_record(g), val_record(g)]
    (d / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in lines))
    best = {}
    best_nodup = {}
    for name in EMAS:
        a, b = cur[f"auc_{name}"], cur[f"auc_{name}_nodup"]
        ka, kb = first_max(a), first_max(b)
        best[name] = {"epoch": ka, "auc": a[ka - 1], "loss": loss[name][ka - 1], "auc_nodup": b[ka - 1]}
        best_nodup[name] = {"epoch": kb, "auc_nodup": b[kb - 1], "auc": a[kb - 1], "loss": loss[name][kb - 1]}
    summary = {"epochs_completed": EPOCHS, "active_seconds": 1880.0, "twins": index,
               "ema": {"windows_epochs": [1.0, 5.0], "best": best, "best_nodup": best_nodup,
                       "bn_reestimate": dict(BN_REESTIMATE)}}
    if arm.drop:
        summary["drop_val_twins"] = drop
    (d / "summary.json").write_text(json.dumps(summary))
    (d / "status.json").write_text(json.dumps({"state": f.state, "active_seconds": 1880.0,
                                               "resumes": 0 if f.resume_at is None else 1}))
    (d / "eval" / "val.json").write_text(json.dumps({"auc": cur["auc"][-1], "auc_nodup": cur["auc_nodup"][-1],
                                                     "n_nodup": spec.counts["val_without_twin"]}))
    b = best["ema1"]
    torch.save({"model": fake_network(c["model"], COLUMNS[(arm.key, seed)]), "epoch": b["epoch"], "val_auc": b["auc"],
                "val_loss": b["loss"], "val_auc_nodup": b["auc_nodup"], "window_epochs": 1.0, "start_epoch": 0,
                "updates": 0, "bn_reestimate": dict(BN_REESTIMATE)}, d / "checkpoints" / "ema1_best.pt")
    return d


def make_e035(root: Path, control: Path, seed: int, change: bool) -> None:
    """E035's run of ``seed`` as the control's val records, one value changed at epoch 10 if ``change``."""
    d = root / "runs" / E035[0] / f"{E035[1]}-s{seed}"
    d.mkdir(parents=True)
    _, evals, _ = parse_metrics(control / "metrics.jsonl")
    keep = [{k: v for k, v in r.items() if k in ("kind", "t", "split", "epoch", "step", *REPRO_KEYS)} for r in evals]
    if change:
        keep[9]["auc_ema1"] += 1e-6
    (d / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in keep))
    (d / "status.json").write_text(json.dumps({"state": DONE}))


# designed runs: (kept epoch, best-nodup epoch, auc_ema1_nodup, gap) per arm and seed
MAIN = {
    "E042": [FakeRun(27, 27, 0.8960, 0.00068), FakeRun(26, 25, 0.8962, 0.00070, picks=(26, 26, 27, 27),
                                                      resume_at=20),
             FakeRun(28, 28, 0.8958, 0.00066, picks=(28, 27, 28, 28))],  # E044: same epoch in 5 of 6 folds
    "E043": [FakeRun(27, 27, 0.8961, 0.00010), FakeRun(27, 26, 0.8960, 0.00012),
             FakeRun(26, 26, 0.8959, 0.00008, resume_at=20)],  # supported: gap 0.0001, auc_ema1_nodup as the control's
}


def build(root: Path, spec_runs: dict[str, list[FakeRun]], skip: tuple = (), e035: bool = True) -> Spec:
    spec = fake_spec(root)
    targets = {(k, s): (f.nodup, f.gap) for k, fs in spec_runs.items() for s, f in zip(SEEDS, fs)}
    actual = make_data(root, targets)
    for k, fs in spec_runs.items():
        for s, f in zip(SEEDS, fs):
            if (k, s) not in skip:
                d = make_run(root, ARMS[k], s, f, actual[(k, s)], spec)
                if e035 and k == CONTROL and s in (1, 2):
                    make_e035(root, d, s, change=s == 2)
    return spec


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def with_runs(base: dict[str, list[FakeRun]], arm: str, **changes: list) -> dict[str, list[FakeRun]]:
    """``base`` with one arm's fields changed per seed (lists of three values)."""
    out = {k: list(v) for k, v in base.items()}
    for field_name, values in changes.items():
        out[arm] = [FakeRun(**{**f.__dict__, field_name: v}) for f, v in zip(out[arm], values)]
    return out


def selftest() -> int:
    ok = True

    def check(cond: bool, what: str) -> None:
        nonlocal ok
        ok &= bool(cond)
        print(f"  [{'ok' if cond else 'FAIL'}] {what}", flush=True)

    print("SYNTHETIC NUMBERS (selftest), NOT A RESULT")
    print("The records word the rules as quoted, the configs hash to the run ids, the queue queues them:")
    for k, record in RECORDS.items():
        text = _norm((ROOT / "memory" / "experiments" / f"{record}.md").read_text())
        check(all(_norm(p) in text for p in RULE_PHRASES[k]), f"{record}: the rule's sentences")
    for arm in ARMS.values():
        c = load_config(ROOT / "configs" / arm.config, [])
        check((config_hash(c), c["experiment"]["name"]) == (arm.hash, arm.name), f"{arm.config}: {arm.run_id(1)}")
    q = load_yaml(ROOT / QUEUE) if (ROOT / QUEUE).is_file() else None
    if q is None:
        check(False, f"{QUEUE} exists")
    else:
        queued = sorted(f"{load_config(ROOT / e['config'], e.get('overrides') or [])['experiment']['name']}/"
                        f"{config_hash(load_config(ROOT / e['config'], e.get('overrides') or []))}-s{s}"
                        for e in q["runs"] for s in e["seeds"])
        check(queued == sorted(r for v in RUN_IDS.values() for r in v.values()), f"{QUEUE}: the 6 run ids")

    loads: list[int] = []
    load_rows = globals()["_load_rows"]

    def spy(data: Path, stop: int):
        loads.append(stop)
        return load_rows(data, stop)

    globals()["_load_rows"] = spy

    def scenario(title: str, spec_runs: dict, want: dict[str, str], informative: bool | None, **kw) -> dict:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec = build(root, spec_runs, **kw)
            res = readout(root, spec)
            print(f"\n--- {title} (fake runs)\n" + "\n".join("    " + x for x in render(res).splitlines()))
        got = {k: res["verdicts"][k]["verdict"] for k in ("E043", "E044")}
        check(got == want, f"{title}: verdicts {got}")
        check((res["control"] or {}).get("informative") == informative,
              f"{title}: control informative = {informative}")
        return res

    try:
        res = scenario("main", MAIN, {"E043": SUPPORTED, "E044": NO_EFFECT}, True)
        check(bool(loads) and max(loads) == FAKE_TRAIN + FAKE_VAL, "the data are read up to the validation rows' end")
        cpu = [m["cpu"] for k in ARMS for m in res["runs"][k]]
        check(all(abs(c["diff"]) < 1e-12 and abs(c["diff_auc"]) < 1e-12 for c in cpu)
              and all(c["n_nodup"] == FAKE_VAL - N_TWIN for c in cpu),
              "the CPU readouts reproduce the designed AUCs on all rows and without twins (find_groups' mask)")
        m = res["runs"]["E042"][1]
        check(m["resumes"] == 1 and m["kept"]["ema1"]["epoch"] == 26 and m["kept"]["ema1"]["best_nodup_epoch"] == 25,
              "a resumed run is read with labmind's rewinds (the dropped records differ); best nodup epoch apart")
        v = res["verdicts"]["E043"]
        check(abs(v["gap"] - 0.0001) < 2e-6 and abs(v["control_gap"] - 0.00068) < 2e-6
              and abs(v["nodup_below"]) < 2e-6, "E043: the mean gaps and the auc_ema1_nodup difference")
        r = res["e044"]["ema1"]
        check(r["same"] == 5 and abs(r["mean"] - (-1e-4 / 2) / 3) < 1e-12
              and [[(f["epoch_all"], f["epoch_nodup"]) for f in s["folds"]] for s in r["seeds"]]
              == [[(27, 27), (26, 26)], [(26, 26), (27, 27)], [(28, 27), (28, 28)]],
              "E044: the picks, the same-epoch count and the mean difference")
        check(res["e044"]["ema5"]["same"] == 6 and res["e044"]["ema5"]["verdict"] == NO_EFFECT,
              "E044: the 5-epoch EMA's reading")
        rep = [m["reproduction"] for m in res["runs"]["E042"]]
        check(rep[0]["identical"] is True and rep[1]["identical"] is False and rep[1]["first_difference"] == (10,
              "auc_ema1") and abs(rep[1]["largest"]["auc_ema1"] - 1e-6) < 1e-12 and rep[2]["identical"] is None,
              "E035's reproduction: identical, differing at epoch 10, not available")

        helps = with_runs(MAIN, "E042", picks=[(24, 28, 24, 28), (25, 28, 25, 28), (23, 28, 23, 28)])
        helps = with_runs(helps, "E043", gap=[0.0005, 0.0004, 0.0006])
        res = scenario("E043 refuted by the gap; E044 helps", helps, {"E043": REFUTED, "E044": HELPS}, True)
        r = res["e044"]["ema1"]
        check(abs(r["mean"] - 4e-4) < 1e-12 and abs(r["se"] - 1e-4 / math.sqrt(3)) < 1e-12 and r["same"] == 0,
              "E044 helps: mean +0.0004, SE 0.0001 / sqrt(3), no fold with the same epoch")
        hurts = with_runs(MAIN, "E042", picks=[(28, 24, 24, 28), (28, 25, 25, 28), (28, 23, 23, 28)])
        hurts = with_runs(hurts, "E043", nodup=[0.8956, 0.8957, 0.8955])
        res = scenario("E043 refuted by auc_ema1_nodup; E044 hurts", hurts, {"E043": REFUTED, "E044": HURTS}, True)
        check(abs(res["e044"]["ema1"]["mean"] + 4e-4) < 1e-12 and res["verdicts"]["E043"]["why"][0].startswith(
            "the mean auc_ema1_nodup is 0.0004"), "E043 refuted by the auc_ema1_nodup clause alone; E044 mean -0.0004")
        within = with_runs(MAIN, "E042", picks=[(24, 28, 24, 28), (28, 25, 25, 28), (27, 28, 27, 28)])
        within = with_runs(within, "E043", gap=[0.0003, 0.00028, 0.00032])
        res = scenario("E043 between the clauses; E044 within 2 SE", within, {"E043": INCONCLUSIVE, "E044": NO_EFFECT},
                       True)
        r = res["e044"]["ema1"]
        check(r["same"] == 0 and abs(r["mean"] - 2e-4 / 3) < 1e-12 and abs(r["mean"]) <= 2 * r["se"],
              "E044 within 2 SE: mean +0.000067, no fold with the same epoch")
        off = with_runs(MAIN, "E042", logged_offset=[0.0, 2e-5, 0.0])
        res = scenario("control: logged auc_ema1_nodup 2e-5 off the CPU readout", off,
                       {"E043": INCONCLUSIVE, "E044": NOT_READ}, False)
        check(abs(res["control"]["diffs"][1] - 2e-5) < 1e-9, "the control rule reads the difference of seed 2")
        edge = with_runs(MAIN, "E042", logged_offset=[0.0, 0.9e-5, -0.9e-5])
        scenario("control: 0.9e-5 off, within the tolerance", edge, {"E043": SUPPORTED, "E044": NO_EFFECT}, True)
        scenario("one F3 run failed", with_runs(MAIN, "E043", state=[DONE, "failed", DONE]),
                 {"E043": NO_VERDICT, "E044": NO_EFFECT}, True)
        scenario("a control run missing", MAIN, {"E043": PENDING, "E044": PENDING}, None, skip=(("E042", 3),))
        scenario("a control run interrupted", with_runs(MAIN, "E042", state=[DONE, "interrupted", DONE]),
                 {"E043": PENDING, "E044": PENDING}, None)

        print("\nChecks that stop the readout (each must raise ReadoutError):")

        def must_fail(title: str, tamper) -> None:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                spec = build(root, MAIN, e035=False)
                tamper(root)
                try:
                    readout(root, spec)
                except ReadoutError as exc:
                    check(True, f"{title}: {str(exc)[:110]}")
                else:
                    check(False, f"{title}: not detected")

        def edit_metrics(arm: str, seed: int, fn):
            def tamper(root: Path) -> None:
                p = run_path(root, ARMS[arm], seed) / "metrics.jsonl"
                rows = fn([json.loads(x) for x in p.read_text().splitlines()])
                p.write_text("".join(json.dumps(r) + "\n" for r in rows))
            return tamper

        def edit_json(arm: str, seed: int, name: str, fn):
            def tamper(root: Path) -> None:
                p = run_path(root, ARMS[arm], seed) / name
                p.write_text(json.dumps(fn(json.loads(p.read_text()))))
            return tamper

        def edit_config(arm: str, seed: int, fn):
            def tamper(root: Path) -> None:
                p = run_path(root, ARMS[arm], seed) / "config.yaml"
                c = load_yaml(p)
                fn(c)
                p.write_text(yaml.safe_dump(c, sort_keys=False))
            return tamper

        def last_val(fn):
            def edit(rows):
                fn([r for r in rows if r.get("kind") == "eval"][-1])
                return rows
            return edit

        def events(name: str, fn):
            def edit(rows):
                return [fn(r) if r.get("event") == name else r for r in rows]
            return edit

        must_fail("the control's config without runtime.ema_keep_best_nodup",
                  edit_config("E042", 1, lambda c: c["runtime"].pop("ema_keep_best_nodup")))
        must_fail("F3's config without data.drop_val_twins (another hash)",
                  edit_config("E043", 2, lambda c: c["data"].pop("drop_val_twins")))
        must_fail("a val record without auc_ema5_nodup_half_b",
                  edit_metrics("E042", 2, last_val(lambda r: r.pop("auc_ema5_nodup_half_b"))))
        must_fail("a non-finite readout", edit_metrics("E043", 1, last_val(lambda r: r.update(auc_nodup=math.nan))))
        must_fail("a val record twice without a resume", edit_metrics("E042", 3, lambda rows: rows + [
            [r for r in rows if r.get("kind") == "eval"][-1]]))
        must_fail("a twin_index event with another count", edit_metrics("E042", 1, events(
            "twin_index", lambda r: {**r, "val_with_twin": r["val_with_twin"] + 1})))
        must_fail("a twin_index event with other halves", edit_metrics("E043", 3, events(
            "twin_index", lambda r: {**r, "halves_seed": 1})))
        must_fail("no twin_index event", edit_metrics("E042", 2, lambda rows: [r for r in rows if r.get("event")
                                                                               != "twin_index"]))
        must_fail("F3 without its drop_val_twins event", edit_metrics("E043", 1, lambda rows: [
            r for r in rows if r.get("event") != "drop_val_twins"]))
        must_fail("F3 dropping another count", edit_metrics("E043", 2, events(
            "drop_val_twins", lambda r: {**r, "dropped": r["dropped"] - 1, "kept": r["kept"] + 1})))
        must_fail("a drop_val_twins event in the control", edit_metrics("E042", 3, lambda rows: rows + [
            {"kind": "event", "event": "drop_val_twins"}]))
        must_fail("summary.json's ema.best.ema1 is not the first maximum", edit_json(
            "E042", 1, "summary.json", lambda s: {**s, "ema": {**s["ema"], "best": {
                **s["ema"]["best"], "ema1": {**s["ema"]["best"]["ema1"], "epoch": 12}}}}))
        must_fail("summary.json's ema.best.ema1.auc_nodup is not its epoch's", edit_json(
            "E043", 2, "summary.json", lambda s: {**s, "ema": {**s["ema"], "best": {
                **s["ema"]["best"], "ema1": {**s["ema"]["best"]["ema1"], "auc_nodup": 0.5}}}}))
        must_fail("summary.json without ema.best_nodup", edit_json(
            "E042", 2, "summary.json", lambda s: {**s, "ema": {k: v for k, v in s["ema"].items() if k != "best_nodup"}}))
        must_fail("summary.json's twins.key differs from the events'", edit_json(
            "E042", 3, "summary.json", lambda s: {**s, "twins": {**s["twins"], "key": "0" * 16}}))
        must_fail("eval/val.json with another n_nodup", edit_json(
            "E043", 3, "eval/val.json", lambda v: {**v, "n_nodup": v["n_nodup"] - 1}))

        def other_key(root: Path) -> None:  # one run's index differs from the others'
            edit_metrics("E043", 1, events("twin_index", lambda r: {**r, "key": "e" * 16}))(root)
            edit_json("E043", 1, "summary.json", lambda s: {**s, "twins": {**s["twins"], "key": "e" * 16}})(root)
            edit_metrics("E043", 1, events("drop_val_twins", lambda r: {**r, "index": "e" * 16}))(root)
            edit_json("E043", 1, "summary.json", lambda s: {**s, "drop_val_twins": {**s["drop_val_twins"],
                                                                                     "index": "e" * 16}})(root)
        must_fail("one run with another twin index", other_key)

        def ckpt_epoch(root: Path) -> None:
            import torch
            p = run_path(root, ARMS["E042"], 2) / "checkpoints" / "ema1_best.pt"
            saved = torch.load(p, weights_only=True)
            saved["epoch"] += 1
            torch.save(saved, p)
        must_fail("ema1_best.pt of another epoch", ckpt_epoch)

        def another_twin(root: Path) -> None:  # a training row that is no twin copies a positive validation row
            p = root / "data" / "processed" / "X.npy"
            X = np.load(p)
            yv = np.load(root / "data" / "processed" / "y.npy")
            val = {X[j].tobytes() for j in range(FAKE_TRAIN, FAKE_TRAIN + FAKE_VAL)}
            i = next(i for i in range(FAKE_TRAIN) if X[i].tobytes() not in val)
            X[i] = X[next(j for j in range(FAKE_TRAIN, FAKE_TRAIN + FAKE_VAL) if yv[j] == 1.0)]
            np.save(p, X)
        must_fail("the data have another twin than the runs' index records", another_twin)

        def other_dir(root: Path) -> None:
            (root / "runs" / ARMS["E043"].name / "0000000000-s1").mkdir()
        must_fail("another run directory of the same name and seed", other_dir)
    finally:
        globals()["_load_rows"] = load_rows

    print("\nselftest " + ("PASSED" if ok else "FAILED"))
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--selftest", action="store_true", help="fake run directories and data in a temporary folder")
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

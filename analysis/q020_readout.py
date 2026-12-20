"""q020: the registered readouts of E049's stage 1 (capacity of the object transformer: ParT's width or ParT's depth on
E041's recipe) and of E050 (two more E041 seeds for the transformer ensemble), from the files. Validation rows only.

    OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 nice -n 10 .venv.nosync/bin/python analysis/q020_readout.py [--skip-gap]
    .venv.nosync/bin/python analysis/q020_readout.py --selftest     # fake runs and data in a temporary folder only

Written 2026-12-20 with queue q020, before any q020 run existed, from the records' rules (memory/experiments/
E049-capacity-of-the-object-transformer-at-10.md and E050-two-more-e041-seeds-for-the-transformer.md, Rule, fixed
before any config, code or run of them); checked on fake runs, fake score files and fake data (--selftest, which
tests/test_q020_readout.py runs) and, for the numbers that already exist, on E041's seeds 1-3 (T 0.910938, E041's mean
kept EMA-1 0.908984, its mean session time 7,388.4 s; E041 and E045, Results).

THE RUNS (queue q020, one entry each): 0 e049-objformer-w128/4f3d0b421f-s1 (E049's width arm: model.width 128,
model.heads 8), 1 e049-objformer-d8/405d818676-s1 (E049's depth arm: model.depth 8), 2-3 e041-objformer-pairs/
da6f2828b5-s4 and -s5 (E050: E041's config unchanged). E041's seeds 1-3 (q018) are the comparators.

THE RULES, as written in the records ("Rule."; --selftest checks that the records still contain RULE_PHRASES)
  Pre-rule checks (E049; E050 applies them to its new runs): a CPU readout of checkpoints/ema1_best.pt (python -m
    higgs.evaluate <run> --split val --checkpoint ema1_best --device cpu, eval/val@ema1_best.json) agrees with
    summary.json ema.best.ema1.auc within 1e-6; the epoch stored in ema1_best.pt equals summary.json
    ema.best.ema1.epoch; the run's checkpoints/ folder holds no iCloud copy (a file named "<name> <n>.pt"; I009). A run
    that fails a check is resolved before its number is used: the rule stops for that run, with the reason.
  E049, stage 1 (seed 1 of each arm): Gain1 = the arm's kept 1-epoch EMA val AUC (summary.json ema.best.ema1.auc, MPS
    at training) minus E041's three-seed mean 0.908984. Gain1 >= +0.0006: lead (stage 2). Gain1 <= 0: refuted at
    lr 2e-3. Otherwise inconclusive (the arm stops). A run that diverges or fails, or whose kept EMA-1 reads below 0.9,
    counts as not supported at lr 2e-3, and the next step is a 10-epoch rate check at 1e-3, not stage 2. If both arms
    lead, both go to stage 2, the width first; the dimension that leads is the one to scale next; if both lead, the
    combined size (width 128 and 8 blocks) comes next.
  E049, rule 4 (reported, no decision): seconds per epoch, c, parameters, multiply-adds per event, CPU time to score the
    500,000 validation rows, the epoch of the kept EMA-1 and of the live val BCE minimum, the fixed-weight gap (val BCE
    minus training BCE on 500,000 training rows, evaluation mode, as analysis/q018_fit_gap.py) at the kept EMA-1 and at
    the final weights, against E041's 0.0093 and 0.0157.
  E049, rule 3 at stage 1 (information only; the rule itself is read after stage 2): c = the arm's session seconds over
    E041's mean (7,388.4 s over seeds 1-3; over seeds 1-5 once E050's exist); E041's ensemble of 3c seeds from the
    least-squares fit AUC(k) = A - B/k through E041's k-seed ensembles; the arm's single seed projected to a three-seed
    ensemble with E041's gain of three seeds over one (the registration's assumption); the 2026-12-17 form beside it
    (the arm's single network against E041's c-seed ensemble).
  E050: T5 = the mean probability of E041's seeds 1-5 at ema1_best, T that of seeds 1-3 (E045), on all 500,000
    validation rows. Gain = AUC(T5) - AUC(T), with the paired DeLong SE on the same rows. Gain > twice its SE:
    supported. Gain <= 0: refuted. Otherwise inconclusive. Reported: each seed's kept EMA-1 val AUC (E041's seed SD over
    five seeds); E041's k-seed ensembles for k = 1-5 (each the mean val AUC over all k-subsets) and the fit
    AUC(k) = A - B/k. If seeds 4 and 5 are not both available, the rule is not read; the readout says why and reports
    what it can.

READINGS, where the words leave room (fixed before any q020 run)
   1. Gain1 subtracts the registered 0.908984. The mean of E041's seeds 1-3 in their summary.json must round to it
      (within 5.1e-7), as must each seed's value (0.909184, 0.908943, 0.908825), T (0.910938) and E041's mean session
      time (7,388.4 s, within 0.051 s); otherwise the readout stops (exit 2).
   2. The pre-rule checks also require eval/val@ema1_best.json's split "val", checkpoint "ema1_best", n (500,000) and
      epoch (summary.json's kept epoch); and, for E041's seeds, whose scores enter T and T5, the score file's labels
      equal y.npy's validation rows, its float32 scores finite, and its AUC equal to its json's within 1e-9. The json
      records no device: the readout checks agreement, not that the readout ran on the CPU (the command it prints
      does). config.yaml must give the run id's hash, experiment.name and seed. The checks run on all five E041 seeds
      (the record names the new ones; seeds 1-3's files enter T and T5 as well): a failed check stops E050's rule.
   3. A run's state is status.json's: "completed" is read; "failed" or "diverged" is a run that did not finish (E049:
      not supported at lr 2e-3, rate check next; E050: T5 cannot be formed, the rule is not read, which the record does
      not cover: reported); "missing", "running", "interrupted" or any other state is pending (exit 3, with the command
      that produces it). A completed run without its CPU readout is pending, with the higgs.evaluate command.
   4. A run's training time is summary.json session_seconds; a resumed run (status.json resumes > 0) records only its
      last session there, so its summary.json active_seconds is used, and the output says so (E045's reading 2).
      E041's mean is over seeds 1-5 when both E050 seeds passed their checks, otherwise over seeds 1-3; the same seeds
      give the k-seed table that rule 3's information uses.
   5. Seconds per epoch: the median wall time between consecutive validation records of metrics.jsonl (training plus
      that epoch's readouts; analysis/q018_rules.py). The live val BCE minimum: the epoch of the smallest "loss" of the
      validation records (the live weights' val BCE), the first on ties.
   6. Fixed-weight gap: analysis/q018_fit_gap.py's computation (CPU, evaluation mode, batches of 16,384, BCE from
      float64 logits): the 500,000 training rows numpy default_rng(20261213) draws without replacement from [0, 10M),
      sorted, and all validation rows; at checkpoints/ema1_best.pt and at checkpoints/last.pt (the final weights).
      The epoch each stores is compared with summary.json (ema.best.ema1.epoch, epochs_completed): a mismatch (I009
      found a last.pt two epochs older than its run's end) is noted beside the gap, which carries no decision. The
      CPU time to score the 500,000 validation rows is that validation pass at ema1_best, timed, beside E041 seed 1's
      measured the same way in the same process.
   7. Multiply-adds per event: analysis/q018_rules.py's mac_count (every nn.Linear call by forward hooks, the attention
      products, E041's bias placement), on the network the run's config.yaml builds.
   8. T and T5: the float64 mean of the float32 probabilities in eval/val@ema1_best_scores.npz; AUCs by
      labmind.metrics.roc_auc; the SE by labmind.stats.delong_test(y, T, T5). "Gain > twice its SE" is strict.
   9. k-seed ensembles: for each k, the mean over all k-subsets of the seeds read of the subset's mean-probability AUC;
      the fit is ordinary least squares of AUC(k) on 1/k for k = 1..K (A the intercept, B minus the slope). With seeds
      1-3, the two-point values through k = 1 and 3 are printed beside it (the registration's A 0.911915, B 0.002931).
  10. Rule 3 at stage 1: E041 at 3c = A - B/(3c); the arm's projected three-seed ensemble = its kept EMA-1 plus
      G3 = AUC_3 - AUC_1 of E041's k-seed table; break-even Gain1 = A - B/(3c) - G3 - 0.908984; the 2026-12-17 form:
      the arm's kept EMA-1 against A - B/c.

FILES: reads, for the four q020 runs and E041's seeds 1-3, status.json, config.yaml, summary.json, metrics.jsonl,
checkpoints/ema1_best.pt (and, for the arms, checkpoints/last.pt), eval/val@ema1_best.json (and, for E041's seeds,
_scores.npz); data/processed X.npy (training and validation rows) and y.npy (validation and training rows). Every file
passes _guard, which refuses a name containing "test"; every data row passes _rows, which refuses a row at or after the
end of the validation rows. Nothing is written into a run directory. Output: reports/<record>/tables/q020_readout.txt
and .json for E049 and E050 (--out-dir moves them).

Exit codes: 0 every rule read; 1 --selftest failed; 2 a check failed or a recorded number was not reproduced (stopped);
3 waiting for runs or readouts (the commands that produce them are printed; what can be reported is reported).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "3")  # before numpy and torch: the GPU and other CPU jobs may be busy

import argparse  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import statistics  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from dataclasses import dataclass, field  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Callable  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from labmind.config import config_hash, load_yaml  # noqa: E402
from labmind.metrics import roc_auc  # noqa: E402
from labmind.stats import delong_test  # noqa: E402

from higgs.data import FEATURE_NAMES, PAPER_RANGES  # noqa: E402
from higgs.model import build_model, count_params  # noqa: E402

# ---------------------------------------------------------------- the registrations
RECORDS = {"E049": "E049-capacity-of-the-object-transformer-at-10",
           "E050": "E050-two-more-e041-seeds-for-the-transformer"}
QUEUE = "queue/q020-e049-capacity-e050-seeds.yaml"
SCRIPT_REL = "analysis/q020_readout.py"
CHECKPOINT = "ema1_best"
OUT_NAME = "q020_readout"


@dataclass(frozen=True)
class Spec:
    key: str
    name: str  # experiment.name
    hash: str  # labmind.config.config_hash of the config
    config: str  # under configs/
    label: str

    def run_id(self, seed: int) -> str:
        return f"{self.name}/{self.hash}-s{seed}"


ARMS = {"width": Spec("width", "e049-objformer-w128", "4f3d0b421f", "modern/e049_objformer_w128.yaml",
                      "width 128, 8 heads"),
        "depth": Spec("depth", "e049-objformer-d8", "405d818676", "modern/e049_objformer_d8.yaml", "8 blocks")}
E041 = Spec("E041", "e041-objformer-pairs", "da6f2828b5", "modern/e041_objformer_pairs.yaml", "E041")
ARM_SEED = 1
OLD_SEEDS, NEW_SEEDS = (1, 2, 3), (4, 5)
QUEUE_ORDER = (("width", ARM_SEED), ("depth", ARM_SEED), ("E041", 4), ("E041", 5))  # q020's entries 0-3

COMPARATOR = 0.908984  # E049: "Gain1 = the arm's kept EMA-1 val AUC minus 0.908984"
LEAD = 0.0006  # E049: "Gain1 >= +0.0006: lead"
FLOOR = 0.9  # E049: "whose kept EMA-1 reads below 0.9"
SES = 2.0  # E050: "Gain > twice its SE: supported"
CPU_TOL = 1e-6  # E049: "agrees with summary.json within 1e-6"
FILE_TOL = 1e-9  # a score file's AUC against its json
E041_GAP = {"ema1_best": 0.0093, "last": 0.0157}  # E049 rule 4: "against E041's 0.0093 and 0.0157"
REGISTERED_FIT = {"A": 0.911915, "B": 0.002931, "G3": 0.001954}  # E049 rule 1 and E050: from E041's 1- and 3-seed values
GAP_SEED, GAP_ROWS, GAP_BATCH = 20261213, 500_000, 16384  # analysis/q018_fit_gap.py
ICLOUD = re.compile(r"^.+ \d+\.pt$")  # I009: "a file named `<name> <n>.pt`"
DONE, NOT_FINISHED = "completed", ("failed", "diverged")
NEXT_SIZE = {("width",): "width 128 (ParT's width) is the dimension to scale next",
             ("depth",): "8 blocks (ParT's depth) is the dimension to scale next",
             ("width", "depth"): "the combined size (width 128 and 8 blocks, ParT's, about 4.3 times E041's step time) "
                                 "comes next"}
KNOWN = {  # recorded numbers E041's seeds 1-3 must reproduce: (value, tolerance, where)
    "E041 s1 kept EMA-1": (0.909184, 5.1e-7, "E041, Results"),
    "E041 s2 kept EMA-1": (0.908943, 5.1e-7, "E041, Results"),
    "E041 s3 kept EMA-1": (0.908825, 5.1e-7, "E041, Results"),
    "E041 mean kept EMA-1, seeds 1-3": (COMPARATOR, 5.1e-7, "E041, Results; E049's comparator"),
    "T, seeds 1-3": (0.910938, 5.1e-7, "E045, Results"),
    "E041 mean session seconds, seeds 1-3": (7388.4, 0.051, "E041, Results"),
    "A, two-point fit through k = 1 and 3": (REGISTERED_FIT["A"], 2.1e-6, "E049 rule 1, E050"),
    "B, two-point fit through k = 1 and 3": (REGISTERED_FIT["B"], 2.1e-6, "E049 rule 1, E050"),
}
PREFIX = "OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 nice -n 10 .venv.nosync/bin/python"
QUEUE_COMMAND = f".venv.nosync/bin/labmind queue run {QUEUE} --notify"

# The records' sentences the rules above implement (--selftest: each must be in its record, whitespace aside)
RULE_PHRASES = {
    "E049": [
        "Before the rule is read, each run passes three checks: a CPU readout of `checkpoints/ema1_best.pt` (`python -m "
        "higgs.evaluate <run> --split val --checkpoint ema1_best --device cpu`) agrees with summary.json within 1e-6; the "
        "epoch stored in `ema1_best.pt` equals summary.json `ema.best.ema1.epoch`; and the run's `checkpoints/` folder "
        "holds no iCloud copy (a file named `<name> <n>.pt`; I009). A run that fails a check is resolved before its "
        "number is used.",
        "Comparator: E041's seeds 1-3 at their kept EMA-1, 0.909184, 0.908943 and 0.908825 (mean 0.908984, SD "
        "0.000183; E041, Results).",
        "Gain1 = the arm's kept EMA-1 val AUC minus 0.908984.",
        "Gain1 >= +0.0006: lead, and the arm goes to stage 2.",
        "Gain1 <= 0: refuted for that arm, at lr 2e-3 as specified.",
        "Otherwise inconclusive, and the arm stops",
        "A run that diverges (exit code 2) or fails, or whose kept EMA-1 reads below 0.9, is reported and counts as not "
        "supported at lr 2e-3; the next step is then a 10-epoch rate check at 1e-3, not stage 2.",
        "If both arms lead, both go to stage 2, the width first. The dimension that leads is the one to scale next; if "
        "both lead, the combined size (width 128 and 8 blocks, ParT's, about 4.3 times E041's step time) comes next.",
        "c = the arm's mean session seconds per seed (summary.json) divided by E041's mean over its seeds (7,388.4 s "
        "over seeds 1-3; over seeds 1-5 once E050's exist).",
        "through the least-squares fit AUC(k) = A - B/k (the variance term of an average of k exchangeable members), "
        "evaluated at k = 3c.",
        "Reported beside it, information only: the 2026-12-17 form of the bar (the arm's mean single network against "
        "E041's c-seed ensemble)",
        "4. Reported, no decision attached: seconds per epoch, c, parameters, multiply-adds per event, CPU time to score "
        "the 500,000 validation rows; the epoch of the kept EMA-1 and of the live val BCE minimum; the fixed-weight gap "
        "(val BCE minus training BCE on 500,000 training rows in evaluation mode, as `analysis/q018_fit_gap.py` measures "
        "it) at the kept EMA-1 and at the final weights, against E041's 0.0093 and 0.0157.",
        "with the arm's ensemble assumed to gain as much over its members as E041's (+0.001954)",
        "No test evaluation in this record.",
    ],
    "E050": [
        "T5 = the mean probability of E041's seeds 1-5, each at `ema1_best`, on all 500,000 validation rows; T as in "
        "E045 (seeds 1-3). Gain = AUC(T5) - AUC(T), with the paired DeLong SE on the same rows.",
        "Before the rule is read, each new run passes the checks of E049's rule (CPU readout of `ema1_best.pt` within "
        "1e-6 of summary.json, its stored epoch equal to summary.json `ema.best.ema1.epoch`, no iCloud copy in "
        "`checkpoints/`; I009).",
        "1. Gain > twice its SE: supported. Gain <= 0: refuted. Otherwise inconclusive.",
        "2. Reported, no decision attached: each new seed's kept EMA-1 val AUC beside seeds 1-3 (E041's seed SD over "
        "five seeds); E041's k-seed ensembles for k = 1-5 (each the mean val AUC over all k-subsets of the five seeds) "
        "and the fit AUC(k) = A - B/k, which E049's rule 3 uses;",
        "No test evaluation in this record.",
    ],
}


class ReadoutError(RuntimeError):
    """A recorded number was not reproduced, or a file is refused (exit code 2)."""


@dataclass
class World:
    """Where the readout reads: the real project, or a fake one (--selftest)."""
    root: Path
    data: Path
    train: tuple[int, int]
    val: tuple[int, int]
    arms: dict[str, Spec]
    e041: Spec
    known: dict = field(default_factory=dict)
    gap_rows: int = GAP_ROWS
    gap_batch: int = GAP_BATCH
    synthetic: bool = False

    @property
    def n_val(self) -> int:
        return self.val[1] - self.val[0]


def real_world(root: Path = ROOT) -> World:
    return World(root=root, data=root / "data" / "processed", train=tuple(PAPER_RANGES["train"]),
                 val=tuple(PAPER_RANGES["val"]), arms=dict(ARMS), e041=E041, known=dict(KNOWN))


# ---------------------------------------------------------------- reading files: never a test file, no test row
def _guard(path: Path | str) -> Path:
    path = Path(path)
    if "test" in path.name:
        raise ReadoutError(f"refusing to open {path}: this readout reads no test file")
    return path


def read_json(path: Path) -> Any:
    return json.loads(_guard(path).read_text())


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(_guard(path)) as z:
        return {k: z[k] for k in z.files}


def load_payload(path: Path) -> dict:
    return torch.load(_guard(path), map_location="cpu", weights_only=True)


def _rows(world: World, name: str, rows: slice | np.ndarray) -> np.ndarray:
    """Rows of data/processed/<name>.npy (memory-mapped); none at or after the end of the validation rows."""
    stop = rows.stop if isinstance(rows, slice) else (int(np.max(rows)) + 1 if len(rows) else 0)
    start = rows.start if isinstance(rows, slice) else (int(np.min(rows)) if len(rows) else 0)
    if not 0 <= start <= stop <= world.val[1]:
        raise ReadoutError(f"refusing rows [{start:,}, {stop:,}) of {name}.npy: no row at or after {world.val[1]:,} "
                           "(the test rows) is read")
    return np.load(_guard(world.data / f"{name}.npy"), mmap_mode="r")[rows]


def _finite(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _jsonable(x: Any) -> Any:
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, Path):
        return str(x)
    raise TypeError(f"not JSON-serializable: {type(x)}")


def norm_text(text: str) -> str:
    return " ".join(text.split())


# ---------------------------------------------------------------- the rules, as pure functions
def stage1_outcome(gain: float) -> str:
    """E049 rule 1, stage 1: lead (gain >= 0.0006), refuted (gain <= 0), otherwise inconclusive."""
    if gain >= LEAD:
        return "lead"
    if gain <= 0.0:
        return "refuted"
    return "inconclusive"


def stage1_next(outcomes: dict[str, str]) -> dict:
    """E049 rule 1's consequences of both arms' outcomes ("lead", "refuted", "inconclusive", "not supported",
    "stopped", "pending")."""
    open_ = [k for k in ("width", "depth") if outcomes.get(k) in ("pending", "stopped")]
    leads = tuple(k for k in ("width", "depth") if outcomes.get(k) == "lead")
    rate = [k for k in ("width", "depth") if outcomes.get(k) == "not supported"]
    out: dict[str, Any] = {"complete": not open_, "open": open_, "stage2": list(leads), "rate_check_1e-3": rate}
    if open_:
        out["next"] = f"not decided: the {' and '.join(open_)} arm{'s' if len(open_) > 1 else ''} not read yet"
    elif leads:
        out["next"] = (f"stage 2 (seeds 2 and 3) for the {' then the '.join(leads)} arm"
                       f"{'s' if len(leads) > 1 else ''}; {NEXT_SIZE[leads]}")
    else:
        out["next"] = "no arm goes to stage 2"
    if rate:
        out["next"] += (f"; for the {' and '.join(rate)} arm: a 10-epoch rate check at 1e-3, not stage 2")
    return out


def e050_decision(gain: float, se: float) -> str:
    """E050 rule 1: supported (gain > 2 SE), refuted (gain <= 0), otherwise inconclusive."""
    if gain > SES * se:
        return "supported"
    if gain <= 0.0:
        return "refuted"
    return "inconclusive"


def fit_inverse_k(table: dict[int, float]) -> dict:
    """Ordinary least squares of AUC(k) on 1/k: AUC(k) = A - B/k."""
    ks = sorted(table)
    if len(ks) < 2:
        raise ValueError("the fit needs at least two values of k")
    x = np.array([1.0 / k for k in ks])
    v = np.array([table[k] for k in ks])
    slope, intercept = np.polyfit(x, v, 1)
    fitted = intercept + slope * x
    return {"A": float(intercept), "B": float(-slope), "ks": ks,
            "residuals": {k: float(r) for k, r in zip(ks, v - fitted)}}


def at_k(fit: dict, k: float) -> float:
    return fit["A"] - fit["B"] / k


def rule3_info(kept: float, c: float, fit: dict, g3: float) -> dict:
    """E049 rule 3 at stage 1 with one seed (information only, reading 10)."""
    e041_3c = at_k(fit, 3.0 * c)
    projected = kept + g3
    e041_c = at_k(fit, c)
    return {"c": c, "k_3c": 3.0 * c, "e041_at_3c": e041_3c, "projected_three_seed": projected,
            "projected_minus_e041_at_3c": projected - e041_3c, "break_even_gain1": e041_3c - g3 - COMPARATOR,
            "e041_at_c": e041_c, "single_minus_e041_at_c": kept - e041_c}


def ksubset_table(y: np.ndarray, scores: dict[int, np.ndarray], seeds: tuple[int, ...],
                  memo: dict | None = None) -> dict[int, dict]:
    """For k = 1..len(seeds): the mean over all k-subsets of the AUC of the subset's mean probability (``memo`` keeps
    each subset's AUC across calls)."""
    memo = {} if memo is None else memo
    out = {}
    for k in range(1, len(seeds) + 1):
        vals = {}
        for sub in itertools.combinations(seeds, k):
            name = "+".join(str(s) for s in sub)
            if name not in memo:
                memo[name] = roc_auc(y, np.mean(np.stack([scores[s] for s in sub]), axis=0))
            vals[name] = memo[name]
        out[k] = {"mean": statistics.fmean(vals.values()), "n": len(vals), "subsets": vals}
    return out


def macs_per_event(model_cfg: dict, X: np.ndarray) -> dict:
    """analysis/q018_rules.py's mac_count: every nn.Linear call (rows x in x out, forward hooks), the attention products
    q k^T and a v (heads x T x T x d_head each, per block) and E041's placement product (heads x 15 x 64)."""
    m = build_model(X.shape[1], model_cfg).eval()
    lin = {"n": 0}

    def hook(mod, inp, out):
        x = inp[0]
        lin["n"] += x.numel() // x.shape[-1] * mod.in_features * mod.out_features

    hs = [mm.register_forward_hook(hook) for mm in m.modules() if isinstance(mm, torch.nn.Linear)]
    with torch.no_grad():
        m(torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32)))
    for h in hs:
        h.remove()
    blocks, heads, width = len(m.blocks), m.blocks[0].heads, m.blocks[0].qkv.in_features
    tokens = 8
    attn = blocks * 2 * heads * tokens * tokens * (width // heads)
    place = 0 if m.pairs is None else heads * m.pairs.placement.shape[0] * m.pairs.placement.shape[1]
    pair_linear = 0 if m.pairs is None else sum(
        mm.in_features * mm.out_features for mm in m.pairs.net if isinstance(mm, torch.nn.Linear)) * len(
        m.pairs.placement)
    linear = lin["n"] / len(X)
    return {"linear": linear, "pair_linear": pair_linear, "attention": attn, "placement": place,
            "total": linear + attn + place, "params": count_params(m)}


def bce(y: np.ndarray, z: np.ndarray) -> float:
    return float(np.mean(np.logaddexp(0.0, z) - y * z))


# ---------------------------------------------------------------- run directories
def run_dir(world: World, spec: Spec, seed: int) -> Path:
    return world.root / "runs" / spec.name / f"{spec.hash}-s{seed}"


def run_state(world: World, spec: Spec, seed: int) -> dict:
    p = run_dir(world, spec, seed) / "status.json"
    if not p.is_file():
        return {"state": "missing", "resumes": 0}
    st = read_json(p)
    return {"state": str(st.get("state") or "missing"), "resumes": int(st.get("resumes") or 0)}


def eval_lines(world: World, spec: Spec, seed: int) -> list[dict]:
    lines = _guard(run_dir(world, spec, seed) / "metrics.jsonl").read_text().splitlines()
    return [r for r in (json.loads(x) for x in lines if '"kind":"eval"' in x.replace(" ", ""))
            if r.get("split", "val") == "val"]


def epoch_seconds(lines: list[dict]) -> list[float]:
    t = [float(r["t"]) for r in lines]
    return [b - a for a, b in zip(t, t[1:])]


def live_bce_minimum(lines: list[dict]) -> dict:
    best = min(lines, key=lambda r: (float(r["loss"]), int(r["epoch"])))
    return {"epoch": int(best["epoch"]), "loss": float(best["loss"]), "last_epoch": int(lines[-1]["epoch"])}


def check_run(world: World, spec: Spec, seed: int, y: np.ndarray | None = None) -> dict:
    """The pre-rule checks of E049's rule for one completed run (reading 2). status: ok, waiting (no CPU readout) or
    stopped (a check failed: problems). With y, the score file is checked and its scores returned (E041's seeds)."""
    rid, d = spec.run_id(seed), run_dir(world, spec, seed)
    out: dict[str, Any] = {"run_id": rid, "problems": [], "waiting": None}
    probs = out["problems"]
    cfg = load_yaml(_guard(d / "config.yaml")) or {}
    got = (config_hash(cfg), (cfg.get("experiment") or {}).get("name"), cfg.get("seed"))
    if got != (spec.hash, spec.name, seed):
        probs.append(f"config.yaml gives hash, name and seed {got}, not the run id's")
    sm = read_json(d / "summary.json")
    out["summary"] = sm
    k = ((sm.get("ema") or {}).get("best") or {}).get("ema1") or {}
    if not _finite(k.get("auc")) or not isinstance(k.get("epoch"), int):
        probs.append("summary.json has no kept 1-epoch EMA (ema.best.ema1)")
        out["status"] = "stopped"
        return out
    out.update(kept_auc=float(k["auc"]), kept_epoch=int(k["epoch"]))
    ck_dir = d / "checkpoints"
    copies = sorted(p.name for p in ck_dir.iterdir() if ICLOUD.match(p.name)) if ck_dir.is_dir() else []
    out["icloud_copies"] = copies
    if copies:
        probs.append(f"checkpoints/ holds iCloud copies {copies} (I009): resolve them before the number is used")
    ck = ck_dir / f"{CHECKPOINT}.pt"
    if not ck.is_file():
        probs.append(f"no checkpoints/{CHECKPOINT}.pt")
    else:
        stored = load_payload(ck).get("epoch")
        out["checkpoint_epoch"] = stored
        if stored != out["kept_epoch"]:
            probs.append(f"checkpoints/{CHECKPOINT}.pt stores epoch {stored}, summary.json ema.best.ema1.epoch is "
                         f"{out['kept_epoch']}")
    jp = d / "eval" / f"val@{CHECKPOINT}.json"
    if not jp.is_file():
        out["waiting"] = f"no CPU readout of {CHECKPOINT} (eval/{jp.name})"
    else:
        js = read_json(jp)
        want = {"split": "val", "checkpoint": CHECKPOINT, "epoch": out["kept_epoch"], "n": world.n_val}
        have = {key: js.get(key) for key in want}
        if have != want:
            probs.append(f"eval/{jp.name} has {have}, expected {want}")
        if not _finite(js.get("auc")):
            probs.append(f"eval/{jp.name} has no finite auc")
        else:
            out["cpu_auc"] = float(js["auc"])
            out["cpu_minus_kept"] = out["cpu_auc"] - out["kept_auc"]
            if not abs(out["cpu_minus_kept"]) <= CPU_TOL:
                probs.append(f"the CPU readout {out['cpu_auc']:.8f} differs from summary.json's kept EMA-1 "
                             f"{out['kept_auc']:.8f} by {out['cpu_minus_kept']:+.2e}, more than {CPU_TOL:g}")
            if y is not None:
                npz = d / "eval" / f"val@{CHECKPOINT}_scores.npz"
                if not npz.is_file():
                    probs.append(f"no eval/{npz.name}")
                else:
                    z = load_npz(npz)
                    yy, sc = z.get("y"), z.get("score")
                    if yy is None or sc is None or yy.shape != (world.n_val,) or sc.shape != (world.n_val,) \
                            or sc.dtype != np.float32:
                        probs.append(f"eval/{npz.name} does not hold y and float32 scores of the {world.n_val:,} "
                                     "validation rows")
                    elif not np.array_equal(yy, y.astype(np.uint8)):
                        probs.append(f"the labels in eval/{npz.name} differ from y.npy's validation rows")
                    elif not np.isfinite(sc).all():
                        probs.append(f"eval/{npz.name} holds non-finite scores")
                    else:
                        s64 = sc.astype(np.float64)
                        a = roc_auc(y, s64)
                        if not abs(a - out["cpu_auc"]) <= FILE_TOL:
                            probs.append(f"the AUC of eval/{npz.name}, {a:.10f}, differs from its json's "
                                         f"{out['cpu_auc']:.10f}")
                        else:
                            out["scores"] = s64
                            out["scores_auc"] = a
    out["status"] = "stopped" if probs else ("waiting" if out["waiting"] else "ok")
    return out


def run_seconds(sm: dict, state: dict) -> tuple[float, str]:
    """Reading 4: session_seconds, or active_seconds for a resumed run."""
    if state["resumes"] > 0:
        return float(sm["active_seconds"]), (f"active_seconds (resumed {state['resumes']} time(s): session_seconds "
                                             f"{sm.get('session_seconds')} holds the last session only)")
    return float(sm["session_seconds"]), "session_seconds"


def evaluate_command(run_ids: list[str]) -> str:
    return f"{PREFIX} -m higgs.evaluate {' '.join(run_ids)} --split val --checkpoint {CHECKPOINT} --device cpu"


# ---------------------------------------------------------------- the fixed-weight gap (reading 6)
def gap_rows(world: World) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    a, b = world.train
    idx = np.sort(np.random.default_rng(GAP_SEED).choice(np.arange(a, b), world.gap_rows, replace=False))
    Xt = np.array(_rows(world, "X", idx), dtype=np.float32)
    yt = np.asarray(_rows(world, "y", idx)).astype(np.float64)
    Xv = np.array(_rows(world, "X", slice(*world.val)), dtype=np.float32)
    yv = np.asarray(_rows(world, "y", slice(*world.val))).astype(np.float64)
    return (Xt, yt), (Xv, yv)


def load_network(world: World, spec: Spec, seed: int, ck: str) -> tuple[torch.nn.Module, Any]:
    d = run_dir(world, spec, seed)
    cfg = load_yaml(_guard(d / "config.yaml"))
    m = build_model(len(FEATURE_NAMES), cfg["model"])
    saved = load_payload(d / "checkpoints" / f"{ck}.pt")
    m.load_state_dict(saved["model"])
    ep = saved.get("epoch") if saved.get("epoch") is not None else (saved.get("state") or {}).get("epoch")
    return m.eval(), ep


@torch.no_grad()
def logits_of(m: torch.nn.Module, X: np.ndarray, bs: int) -> np.ndarray:
    Xt = torch.from_numpy(X)
    return np.concatenate([m(Xt[i:i + bs]).double().numpy().reshape(-1) for i in range(0, len(X), bs)])


def fit_gap(world: World, spec: Spec, seed: int, train_rows, val_rows, log: Callable[[str], None]) -> dict:
    (Xt, yt), (Xv, yv) = train_rows, val_rows
    out = {}
    for ck in (CHECKPOINT, "last"):
        m, ep = load_network(world, spec, seed, ck)
        t0 = time.perf_counter()
        zv = logits_of(m, Xv, world.gap_batch)
        t_val = time.perf_counter() - t0
        zt = logits_of(m, Xt, world.gap_batch)
        rec = {"epoch": ep, "train_bce": bce(yt, zt), "val_bce": bce(yv, zv), "train_auc": roc_auc(yt, zt),
               "val_auc": roc_auc(yv, zv), "val_seconds": t_val}
        rec["gap"] = rec["val_bce"] - rec["train_bce"]
        out[ck] = rec
        log(f"{spec.run_id(seed)} {ck}: gap {rec['gap']:+.5f} (val pass {t_val:.1f} s)")
    return out


def cpu_score_seconds(world: World, spec: Spec, seed: int, val_rows) -> float:
    m, _ = load_network(world, spec, seed, CHECKPOINT)
    t0 = time.perf_counter()
    logits_of(m, val_rows[0], world.gap_batch)
    return time.perf_counter() - t0


# ---------------------------------------------------------------- the readout
def known_check(world: World, name: str, value: float, known: dict) -> None:
    if name not in world.known:
        return
    ref, tol, where = world.known[name]
    known[name] = {"value": value, "recorded": ref, "tolerance": tol, "where": where}
    if not abs(value - ref) <= tol:
        raise ReadoutError(f"{name}: {value!r} does not reproduce the recorded {ref} ({where}) within {tol:g}")


def readout(world: World, *, skip_gap: bool = False, log: Callable[[str], None] = lambda m: None) -> dict:
    """Both records' rules from the files: {"E049": ..., "E050": ..., "exit": 0 | 2 | 3, "commands": [...]}."""
    a, b = world.val
    y = np.asarray(_rows(world, "y", slice(a, b))).astype(np.uint8)
    if y.shape != (world.n_val,):
        raise ReadoutError(f"y.npy holds {y.shape[0]:,} validation rows, not {world.n_val:,}")
    waiting_cmds: list[str] = []
    need_readout: list[str] = []
    stopped = False
    known: dict = {}

    # ---------------- E041: seeds 1-5 (E050's runs and E049's comparators)
    e041: dict[int, dict] = {}
    for s in OLD_SEEDS + NEW_SEEDS:
        st = run_state(world, world.e041, s)
        rec: dict[str, Any] = {"run_id": world.e041.run_id(s), "seed": s, **st}
        if st["state"] == DONE:
            chk = check_run(world, world.e041, s, y)
            rec.update({k: v for k, v in chk.items() if k not in ("summary",)})
            sec, how = run_seconds(chk["summary"], st)
            rec.update(seconds=sec, seconds_from=how)
            if chk["status"] == "waiting":
                need_readout.append(rec["run_id"])
        else:
            rec["status"] = "did not finish" if st["state"] in NOT_FINISHED else "pending"
        e041[s] = rec
    for s in OLD_SEEDS:  # E041's seeds 1-3 exist (q018): anything else stops the readout
        if e041[s]["status"] != "ok":
            raise ReadoutError(f"E041 seed {s} ({e041[s]['run_id']}): {e041[s]['status']}: "
                               f"{'; '.join(e041[s].get('problems') or []) or e041[s].get('waiting') or e041[s]['state']}")
        known_check(world, f"E041 s{s} kept EMA-1", e041[s]["kept_auc"], known)
    known_check(world, "E041 mean kept EMA-1, seeds 1-3", statistics.fmean(e041[s]["kept_auc"] for s in OLD_SEEDS),
                known)
    known_check(world, "E041 mean session seconds, seeds 1-3", statistics.fmean(e041[s]["seconds"] for s in OLD_SEEDS),
                known)
    S = {s: e041[s]["scores"] for s in e041 if "scores" in e041[s]}
    T = np.mean(np.stack([S[s] for s in OLD_SEEDS]), axis=0)
    auc_T = roc_auc(y, T)
    known_check(world, "T, seeds 1-3", auc_T, known)
    passed = tuple(s for s in OLD_SEEDS + NEW_SEEDS if e041[s]["status"] == "ok")
    five = all(e041[s]["status"] == "ok" for s in NEW_SEEDS)
    used = OLD_SEEDS + NEW_SEEDS if five else OLD_SEEDS  # reading 4: the seeds E049's rule 3 reads
    log(f"k-seed ensembles over E041 seeds {passed}")
    memo: dict[str, float] = {}
    table = ksubset_table(y, S, passed, memo)
    table_used = ksubset_table(y, S, used, memo)
    table13 = ksubset_table(y, S, OLD_SEEDS, memo)
    t1, t3 = table13[1]["mean"], table13[3]["mean"]
    B2 = (t3 - t1) / (1.0 - 1.0 / 3.0)
    two_point = {"A": t1 + B2, "B": B2, "G3": t3 - t1, "seeds": list(OLD_SEEDS)}
    known_check(world, "A, two-point fit through k = 1 and 3", two_point["A"], known)
    known_check(world, "B, two-point fit through k = 1 and 3", two_point["B"], known)
    fit = fit_inverse_k({k: v["mean"] for k, v in table.items()})
    fit_used = fit_inverse_k({k: v["mean"] for k, v in table_used.items()})
    g3_used = table_used[3]["mean"] - table_used[1]["mean"]
    e041_secs = statistics.fmean(e041[s]["seconds"] for s in used)

    # ---------------- E050
    e050: dict[str, Any] = {"seeds": {s: {k: v for k, v in e041[s].items() if k != "scores"} for s in e041},
                            "T": {"seeds": list(OLD_SEEDS), "auc": auc_T}, "k_seed_table": table,
                            "k_seed_seeds": list(passed), "fit": fit, "two_point": two_point}
    new_status = {s: e041[s]["status"] for s in NEW_SEEDS}
    if five:
        T5 = np.mean(np.stack([S[s] for s in OLD_SEEDS + NEW_SEEDS]), axis=0)
        d = delong_test(y, T, T5)
        e050["T5"] = {"seeds": list(OLD_SEEDS + NEW_SEEDS), "auc": d["auc_b"]}
        e050["rule"] = {"gain": d["diff"], "se": d["se"], "z": d["z"], "p": d["p"], "twice_se": SES * d["se"],
                        "decision": e050_decision(d["diff"], d["se"])}
        kept5 = [e041[s]["kept_auc"] for s in OLD_SEEDS + NEW_SEEDS]
        e050["kept_five"] = {"mean": statistics.fmean(kept5), "sd": statistics.stdev(kept5)}
    else:
        why = []
        for s, stt in new_status.items():
            if stt == "pending":
                why.append(f"seed {s} ({e041[s]['run_id']}) is {e041[s]['state']}")
            elif stt == "did not finish":
                why.append(f"seed {s} ({e041[s]['run_id']}) did not finish ({e041[s]['state']}): T5 cannot be formed "
                           "(the record does not cover a seed that does not finish)")
            elif stt == "waiting":
                why.append(f"seed {s} ({e041[s]['run_id']}) has no CPU readout yet")
            elif stt == "stopped":
                why.append(f"seed {s} ({e041[s]['run_id']}) failed a pre-rule check: {'; '.join(e041[s]['problems'])}")
                stopped = True
        e050["rule"] = {"decision": "not read", "why": why}
        if any(v == "pending" for v in new_status.values()):
            waiting_cmds.append(QUEUE_COMMAND)

    # ---------------- E049: stage 1
    val_rows_cache: dict[str, Any] = {}

    def rows_for_gap():
        if not val_rows_cache:
            log("the fixed-weight gap's rows: 500,000 training rows (default_rng(20261213)) and the validation rows")
            val_rows_cache["rows"] = gap_rows(world)
        return val_rows_cache["rows"]

    arms: dict[str, dict] = {}
    for key, spec in world.arms.items():
        st = run_state(world, spec, ARM_SEED)
        rec = {"run_id": spec.run_id(ARM_SEED), "label": spec.label, **st}
        arms[key] = rec
        if st["state"] in NOT_FINISHED:
            rec.update(outcome="not supported", why=f"the run {st['state']}: not supported at lr 2e-3; the next step "
                                                    "is a 10-epoch rate check at 1e-3, not stage 2")
            continue
        if st["state"] != DONE:
            rec.update(outcome="pending", why=f"the run is {st['state']}")
            waiting_cmds.append(QUEUE_COMMAND)
            continue
        chk = check_run(world, spec, ARM_SEED)
        sm = chk.pop("summary")
        rec.update(chk)
        if chk["status"] == "stopped":
            rec.update(outcome="stopped", why="a pre-rule check failed: " + "; ".join(chk["problems"]))
            stopped = True
            continue
        if chk["status"] == "waiting":
            rec.update(outcome="pending", why=chk["waiting"])
            need_readout.append(rec["run_id"])
            continue
        kept = chk["kept_auc"]
        gain = kept - COMPARATOR
        rec["gain1"] = gain
        if kept < FLOOR:
            rec.update(outcome="not supported", why=f"the kept EMA-1 reads {kept:.6f}, below 0.9: not supported at "
                                                    "lr 2e-3; the next step is a 10-epoch rate check at 1e-3, not "
                                                    "stage 2")
        else:
            rec.update(outcome=stage1_outcome(gain), why=f"Gain1 = {kept:.6f} - {COMPARATOR} = {gain:+.6f}")
        # rule 4, reported
        sec, how = run_seconds(sm, st)
        lines = eval_lines(world, spec, ARM_SEED)
        e041_lines = {s: eval_lines(world, world.e041, s) for s in used}
        e041_epoch = [x for s in used for x in epoch_seconds(e041_lines[s])]
        rep: dict[str, Any] = {
            "seconds": sec, "seconds_from": how, "c": sec / e041_secs, "e041_mean_seconds": e041_secs,
            "e041_seeds": list(used), "seconds_per_epoch": statistics.median(epoch_seconds(lines)),
            "e041_seconds_per_epoch": statistics.median(e041_epoch), "params_summary": sm.get("params"),
            "kept_epoch": chk["kept_epoch"], "live_val_bce_minimum": live_bce_minimum(lines),
            "epochs_completed": sm.get("epochs_completed"), "samples_per_second": sm.get("samples_per_second")}
        rep["epoch_ratio"] = rep["seconds_per_epoch"] / rep["e041_seconds_per_epoch"]
        cfg = load_yaml(_guard(run_dir(world, spec, ARM_SEED) / "config.yaml"))
        X64 = np.array(_rows(world, "X", slice(a, min(a + 64, b))), dtype=np.float32)
        rep["macs"] = macs_per_event(cfg["model"], X64)
        e041_cfg = load_yaml(_guard(run_dir(world, world.e041, OLD_SEEDS[0]) / "config.yaml"))
        rep["e041_macs"] = macs_per_event(e041_cfg["model"], X64)
        rep["macs_ratio"] = rep["macs"]["total"] / rep["e041_macs"]["total"]
        if rep["params_summary"] is not None and rep["params_summary"] != rep["macs"]["params"]:
            rep["params_note"] = (f"summary.json params {rep['params_summary']} differ from the network config.yaml "
                                  f"builds ({rep['macs']['params']})")
        if not skip_gap:
            tr, va = rows_for_gap()
            rep["gap"] = fit_gap(world, spec, ARM_SEED, tr, va, log)
            # I009: a checkpoint opened by name may hold an older state (last.pt in e047-curve-mlp/aed01378f1-s1); the
            # gap is information only, so a mismatch is reported beside it rather than stopping the rule
            stale = [f"checkpoints/{ck}.pt stores epoch {rep['gap'][ck]['epoch']}, summary.json {what} {want}"
                     for ck, what, want in ((CHECKPOINT, "ema.best.ema1.epoch", chk["kept_epoch"]),
                                            ("last", "epochs_completed", sm.get("epochs_completed")))
                     if rep["gap"][ck]["epoch"] != want]
            if stale:
                rep["gap_note"] = "; ".join(stale) + ": that gap is not of the weights its name says (I009)"
            rep["cpu_val_seconds"] = rep["gap"][CHECKPOINT]["val_seconds"]
            if "e041_cpu_val_seconds" not in val_rows_cache:
                val_rows_cache["e041_cpu_val_seconds"] = cpu_score_seconds(world, world.e041, OLD_SEEDS[0], va)
            rep["e041_cpu_val_seconds"] = val_rows_cache["e041_cpu_val_seconds"]
            rep["threads"] = torch.get_num_threads()
        rec["reported"] = rep
        rec["rule3_info"] = rule3_info(kept, rep["c"], fit_used, g3_used)
    outcomes = {k: v["outcome"] for k, v in arms.items()}
    e049 = {"arms": arms, "stage1": stage1_next(outcomes), "comparator": COMPARATOR,
            "e041_seeds_used": list(used), "e041_mean_seconds": e041_secs, "fit_used": fit_used, "g3_used": g3_used,
            "e041_gap_recorded": E041_GAP, "registered_fit": REGISTERED_FIT}
    if need_readout:
        waiting_cmds.insert(0, evaluate_command(need_readout))
    code = 2 if stopped else (3 if waiting_cmds else 0)
    return {"E049": e049, "E050": e050, "known": known, "exit": code, "commands": list(dict.fromkeys(waiting_cmds)),
            "synthetic": world.synthetic}


# ---------------------------------------------------------------- rendering
def _f(x: Any, fmt: str = ".6f") -> str:
    return format(x, fmt) if _finite(x) else str(x)


def render(doc: dict) -> dict[str, str]:
    head = ["SYNTHETIC NUMBERS (selftest), NOT A RESULT"] if doc["synthetic"] else []
    e49, e50 = doc["E049"], doc["E050"]
    L = head + [f"q020 readout ({SCRIPT_REL}): E049, stage 1. Validation rows only; no test file is read.", ""]
    L.append(f"Comparator (registered): E041's seeds 1-3 at their kept EMA-1, mean {COMPARATOR}. Lead at Gain1 >= "
             f"+{LEAD}, refuted at Gain1 <= 0, otherwise inconclusive; a failed or diverged run, or a kept EMA-1 below "
             f"{FLOOR}, is not supported at lr 2e-3.")
    for name, rec in doc["known"].items():
        L.append(f"  recorded number reproduced: {name} {_f(rec['value'], '.7f')} (recorded {rec['recorded']}, "
                 f"{rec['where']})")
    for key, r in e49["arms"].items():
        L += ["", f"== {key} arm ({r['label']}): {r['run_id']}, state {r['state']}"]
        if "kept_auc" in r:
            L.append(f"  pre-rule checks: CPU readout {_f(r.get('cpu_auc'), '.8f')} vs summary.json "
                     f"{_f(r['kept_auc'], '.8f')} (diff {_f(r.get('cpu_minus_kept'), '+.1e')}, tolerance {CPU_TOL:g}); "
                     f"ema1_best.pt epoch {r.get('checkpoint_epoch')} vs summary.json {r['kept_epoch']}; iCloud copies in "
                     f"checkpoints/: {r.get('icloud_copies') or 'none'}; status {r.get('status')}")
        L.append(f"  OUTCOME: {r['outcome'].upper()} ({r['why']})")
        rep = r.get("reported")
        if rep:
            mc, m41 = rep["macs"], rep["e041_macs"]
            L.append(f"  reported (rule 4): {rep['seconds_per_epoch']:.1f} s per epoch (E041 "
                     f"{rep['e041_seconds_per_epoch']:.1f} s, ratio {rep['epoch_ratio']:.2f}); {rep['seconds_from']} "
                     f"{rep['seconds']:.1f}, c = {rep['seconds']:.1f} / {rep['e041_mean_seconds']:.1f} (E041 seeds "
                     f"{', '.join(map(str, rep['e041_seeds']))}) = {rep['c']:.4f}")
            L.append(f"    parameters {mc['params']:,} (summary.json {rep['params_summary']}); multiply-adds per event "
                     f"{mc['total'] / 1e6:.4f}M (linear {mc['linear']:,.0f}, of which the pair network "
                     f"{mc['pair_linear']:,}; attention {mc['attention']:,}; placement {mc['placement']:,}), "
                     f"{rep['macs_ratio']:.3f} times E041's {m41['total'] / 1e6:.4f}M" + (
                         f"; NOTE {rep['params_note']}" if rep.get("params_note") else ""))
            lb = rep["live_val_bce_minimum"]
            L.append(f"    kept EMA-1 at epoch {rep['kept_epoch']}; live val BCE minimum {lb['loss']:.6f} at epoch "
                     f"{lb['epoch']} (of {lb['last_epoch']})")
            if "gap" in rep:
                g = rep["gap"]
                for ck, ref in (("ema1_best", E041_GAP["ema1_best"]), ("last", E041_GAP["last"])):
                    x = g[ck]
                    L.append(f"    fixed-weight gap at {ck} (epoch {x['epoch']}): val BCE {x['val_bce']:.5f} - train "
                             f"BCE {x['train_bce']:.5f} = {x['gap']:+.5f} (E041 {ref}); train AUC {x['train_auc']:.5f}, "
                             f"val AUC {x['val_auc']:.5f}")
                if rep.get("gap_note"):
                    L.append(f"    NOTE {rep['gap_note']}")
                L.append(f"    CPU time to score the {doc['n_val']:,} validation rows at ema1_best: "
                         f"{rep['cpu_val_seconds']:.1f} s (E041 seed 1 {rep['e041_cpu_val_seconds']:.1f} s; "
                         f"{rep['threads']} threads, batches of {GAP_BATCH:,}, other jobs may be running)")
            else:
                L.append("    fixed-weight gap and CPU scoring time: skipped (--skip-gap)")
            i = r["rule3_info"]
            L.append(f"  rule 3 at stage 1, INFORMATION ONLY (one seed): E041 at 3c = {i['k_3c']:.2f} seeds "
                     f"{i['e041_at_3c']:.6f} (fit A {e49['fit_used']['A']:.6f}, B {e49['fit_used']['B']:.6f}); this "
                     f"seed + E041's three-seed gain {e49['g3_used']:+.6f} = {i['projected_three_seed']:.6f} "
                     f"({i['projected_minus_e041_at_3c']:+.6f}); break-even Gain1 {i['break_even_gain1']:+.6f}; "
                     f"2026-12-17 form: this seed against E041 at c = {i['e041_at_c']:.6f}: "
                     f"{i['single_minus_e041_at_c']:+.6f}")
    s1 = e49["stage1"]
    L += ["", f"STAGE 1: {s1['next']}"]
    if doc["commands"]:
        L += ["", "waiting for:"] + [f"  {c}" for c in doc["commands"]]
    e049_text = "\n".join(L) + "\n"

    M = head + [f"q020 readout ({SCRIPT_REL}): E050. Validation rows only; no test file is read.", ""]
    M.append("E041's seeds (summary.json kept EMA-1, MPS at training; CPU readout beside):")
    for s, r in e50["seeds"].items():
        if "kept_auc" in r:
            M.append(f"  s{s} {r['run_id']}: {r['kept_auc']:.6f} (epoch {r['kept_epoch']}; CPU {_f(r.get('cpu_auc'))}, "
                     f"diff {_f(r.get('cpu_minus_kept'), '+.1e')}); {r.get('seconds_from')} {_f(r.get('seconds'), '.1f')};"
                     f" checks {r['status']}" + (f": {'; '.join(r['problems'])}" if r.get("problems") else ""))
        else:
            M.append(f"  s{s} {r['run_id']}: {r['state']} ({r['status']})")
    if "kept_five" in e50:
        M.append(f"  five seeds: mean {e50['kept_five']['mean']:.6f}, SD {e50['kept_five']['sd']:.6f}")
    M.append(f"T (seeds 1-3, mean probability at ema1_best): {e50['T']['auc']:.6f}")
    rule = e50["rule"]
    if "T5" in e50:
        M.append(f"T5 (seeds 1-5): {e50['T5']['auc']:.6f}")
        M.append(f"Gain = AUC(T5) - AUC(T) = {rule['gain']:+.6f}, paired DeLong SE {rule['se']:.6f} (twice "
                 f"{rule['twice_se']:.6f}; z {rule['z']:.2f})  ->  {rule['decision'].upper()}")
    else:
        M.append("RULE NOT READ: " + "; ".join(rule["why"]))
    M.append(f"k-seed ensembles over seeds {', '.join(map(str, e50['k_seed_seeds']))} (mean over all k-subsets):")
    for k, v in e50["k_seed_table"].items():
        M.append(f"  k={k}: {v['mean']:.6f} ({v['n']} subsets)")
    f = e50["fit"]
    M.append(f"least-squares fit AUC(k) = A - B/k over k = {f['ks'][0]}-{f['ks'][-1]}: A {f['A']:.6f}, B {f['B']:.6f};"
             f" residuals " + ", ".join(f"k={k} {v:+.1e}" for k, v in f["residuals"].items()))
    if e50.get("two_point"):
        tp = e50["two_point"]
        M.append(f"two-point values through k = 1 and 3 (seeds 1-3; the registration's A {REGISTERED_FIT['A']}, B "
                 f"{REGISTERED_FIT['B']}, G3 {REGISTERED_FIT['G3']}): A {tp['A']:.6f}, B {tp['B']:.6f}, G3 "
                 f"{tp['G3']:+.6f}")
    if doc["commands"]:
        M += ["", "waiting for:"] + [f"  {c}" for c in doc["commands"]]
    return {"E049": e049_text, "E050": "\n".join(M) + "\n"}


def write_outputs(doc: dict, texts: dict[str, str], out_root: Path) -> dict[str, Path]:
    paths = {}
    for key in ("E049", "E050"):
        d = out_root / RECORDS[key] / "tables"
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{OUT_NAME}.txt").write_text(texts[key])
        part = {"record": RECORDS[key], "script": SCRIPT_REL, "synthetic": doc["synthetic"], "exit": doc["exit"],
                "commands": doc["commands"], "known": doc["known"], key: doc[key]}
        (d / f"{OUT_NAME}.json").write_text(json.dumps(part, indent=1, default=_jsonable) + "\n")
        paths[key] = d
    return paths


def run_readout(world: World, out_root: Path, skip_gap: bool = False, quiet: bool = False) -> tuple[int, dict, dict]:
    log = (lambda m: None) if quiet else (lambda m: print(f"[q020] {m}", file=sys.stderr, flush=True))
    try:
        doc = readout(world, skip_gap=skip_gap, log=log)
    except ReadoutError as exc:
        if not quiet:
            print(f"STOPPED: {exc}", flush=True)
        return 2, {"error": str(exc)}, {}
    doc["n_val"] = world.n_val
    texts = render(doc)
    write_outputs(doc, texts, out_root)
    if not quiet:
        print(texts["E049"])
        print(texts["E050"])
    return doc["exit"], doc, texts


# ---------------------------------------------------------------- self-test: fake runs, fake data
FAKE = {"train": 1200, "val": 3000, "test": 400}
FAKE_MODEL = {"kind": "objformer", "width": 8, "depth": 1, "heads": 2, "ffn_mult": 2, "pair_bias": {"widths": [4]},
              "activation": "gelu", "norm": "layer", "dropout": 0.0, "init": "torch", "widths": None, "init_std": None,
              "dropout_top": None, "residual": None}
FAKE_ARM_MODELS = {"width": {"width": 16, "heads": 4}, "depth": {"depth": 2}}
FAKE_GAP_ROWS = 500


class _Audit:
    """The files opened under a root (sys.addaudithook, installed once)."""
    on = False
    opened: list[str] = []
    installed = False

    @classmethod
    def install(cls) -> None:
        if not cls.installed:
            def hook(event: str, args: tuple) -> None:
                if event == "open" and cls.on and args and isinstance(args[0], (str, bytes, os.PathLike)):
                    cls.opened.append(os.fsdecode(args[0]))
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
        self.files = sorted({os.path.realpath(p) for p in _Audit.opened
                             if os.path.realpath(p).startswith(self.root + os.sep)})


def _mw_auc(y: np.ndarray, s: np.ndarray) -> float:
    """Brute-force Mann-Whitney AUC (ties count half): an implementation independent of labmind's."""
    pos, neg = s[y == 1], s[y == 0]
    return float(((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum())
                 / (pos.size * neg.size))


def _naive_delong(y: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """AUC(b) - AUC(a) and its DeLong SE from the placement values, computed pairwise (independent of labmind's)."""
    comps = []
    for s in (a, b):
        pos, neg = s[y == 1], s[y == 0]
        psi = (pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :])
        comps.append((psi.mean(axis=1), psi.mean(axis=0), psi.mean()))
    v10 = np.vstack([c[0] for c in comps])
    v01 = np.vstack([c[1] for c in comps])
    S = np.cov(v10) / v10.shape[1] + np.cov(v01) / v01.shape[1]
    w = np.array([-1.0, 1.0])
    return float(comps[1][2] - comps[0][2]), math.sqrt(max(float(w @ S @ w), 0.0))


class _Design:
    """Fake validation scores: seed s's probability = sigmoid(u + 1.5 e_s), u = 1.2 (2y - 1) + N(0, 1) shared;
    E050's new seeds per case: "supported" (the same quality), "refuted" (no signal), "inconclusive" (signal q u with
    q found by a search so that 0 < gain <= 2 SE by the independent computation)."""

    def __init__(self, nv: int, seed: int = 20261220):
        rng = np.random.default_rng(seed)
        self.y = (rng.random(nv) < 0.53).astype(np.uint8)
        self.u = 1.2 * (2.0 * self.y - 1.0) + rng.standard_normal(nv)
        self.e = {s: rng.standard_normal(nv) for s in range(1, 6)}
        self._q: float | None = None

    @staticmethod
    def prob(z: np.ndarray) -> np.ndarray:
        return (1.0 / (1.0 + np.exp(-z))).astype(np.float32)

    def scores(self, seed: int, case: str = "supported") -> np.ndarray:
        if seed in OLD_SEEDS or case == "supported":
            return self.prob(self.u + 1.5 * self.e[seed])
        if case == "refuted":
            return self.prob(1.5 * self.e[seed])
        return self.prob(self.q() * self.u + 1.5 * self.e[seed])

    def T(self, case: str, seeds: tuple[int, ...]) -> np.ndarray:
        return np.mean(np.stack([self.scores(s, case).astype(np.float64) for s in seeds]), axis=0)

    def q(self) -> float:
        if self._q is None:
            best = None
            T = self.T("supported", OLD_SEEDS)
            for q in np.linspace(0.0, 1.0, 41):
                self._q = float(q)
                gain, se = _naive_delong(self.y, T, self.T("inconclusive", OLD_SEEDS + NEW_SEEDS))
                if 0.0 < gain <= 2.0 * se and (best is None or abs(gain / se - 1.0) < best[0]):
                    best = (abs(gain / se - 1.0), float(q))
            if best is None:
                raise RuntimeError("selftest design: no q gives 0 < gain <= 2 SE")
            self._q = best[1]
        return self._q


def _fake_world(root: Path) -> World:
    nt, nv = FAKE["train"], FAKE["val"]
    e041 = Spec("E041", E041.name, "", E041.config, E041.label)
    world = World(root=root, data=root / "data" / "processed", train=(0, nt), val=(nt, nt + nv),
                  arms={k: Spec(k, v.name, "", v.config, v.label) for k, v in ARMS.items()}, e041=e041, known={},
                  gap_rows=FAKE_GAP_ROWS, gap_batch=256, synthetic=True)
    return world


def _fake_cfg(world: World, name: str, seed: int, model: dict) -> dict:
    return {"experiment": {"name": name}, "seed": seed,
            "data": {"root": "data/processed", "protocol": "ranges", "features": "all",
                     "ranges": {"train": list(world.train), "val": list(world.val),
                                "test": [world.val[1], world.val[1] + FAKE["test"]]}},
            "model": model, "optim": {"name": "adamw", "lr": 2.0e-3}, "train": {"max_epochs": 40},
            "runtime": {"eval_batch_size": 512}}


def _fake_data(world: World, design: _Design) -> None:
    nt, nv, ns = FAKE["train"], FAKE["val"], FAKE["test"]
    n = nt + nv + ns
    rng = np.random.default_rng(7)
    X = rng.lognormal(0.0, 0.5, (n, len(FEATURE_NAMES))).astype(np.float32)
    for j, name in enumerate(FEATURE_NAMES):
        if name.endswith("_phi"):
            X[:, j] = rng.uniform(-1.74, 1.74, n).astype(np.float32)
        elif name.endswith("_eta"):
            X[:, j] = rng.uniform(-2.4, 2.4, n).astype(np.float32)
    y = np.concatenate([rng.integers(0, 2, nt).astype(np.uint8), design.y, rng.integers(0, 2, ns).astype(np.uint8)])
    world.data.mkdir(parents=True, exist_ok=True)
    np.save(world.data / "X.npy", X)
    np.save(world.data / "y.npy", y)


def _write_run(world: World, spec: Spec, seed: int, *, state: str = DONE, kept: float | None = None, epoch: int = 30,
               seconds: float = 7000.0, resumes: int = 0, cpu_offset: float = 2e-7, scores: np.ndarray | None = None,
               ckpt_epoch: int | None = None, icloud: bool = False, readout: bool = True, bce_min_epoch: int = 36,
               model_seed: int = 0, last_epoch: int = 40) -> Path:
    d = run_dir(world, spec, seed)
    d.mkdir(parents=True)
    model_cfg = yaml.safe_load(yaml.safe_dump(_FAKE_MODELS[spec.key]))
    (d / "config.yaml").write_text(yaml.safe_dump(_fake_cfg(world, spec.name, seed, model_cfg), sort_keys=False))
    (d / "status.json").write_text(json.dumps({"state": state, "resumes": resumes}))
    (d / "eval").mkdir()
    (d / "eval" / "test@ema1_best.json").write_text(json.dumps({"auc": 0.5}))  # never to be opened
    if state != DONE:
        return d
    torch.manual_seed(model_seed)
    m = build_model(len(FEATURE_NAMES), model_cfg)
    if scores is not None:
        cpu = roc_auc(world_y(world), scores.astype(np.float64))
        kept = cpu - cpu_offset
    assert kept is not None
    (d / "summary.json").write_text(json.dumps({
        "params": count_params(m), "session_seconds": seconds, "active_seconds": seconds * (1 + resumes) + 2.0,
        "epochs_completed": 40, "samples_per_second": 1e7 * 40 / seconds, "state": state,
        "ema": {"best": {"ema1": {"epoch": epoch, "auc": kept, "loss": 0.38}}}}))
    lines = []
    for e in range(1, 41):
        loss = 0.38 + 1e-4 * (e - bce_min_epoch) ** 2
        lines.append(json.dumps({"kind": "eval", "t": 1000.0 + e * seconds / 40 + (3.0 if e % 7 == 0 else 0.0),
                                 "split": "val", "epoch": e, "step": e * 100, "loss": loss, "auc": 0.9}))
        lines.append(json.dumps({"kind": "train", "t": 1000.0 + e * seconds / 40 - 1, "epoch": e - 1, "loss": 0.4}))
    (d / "metrics.jsonl").write_text("\n".join(lines) + "\n")
    ck = d / "checkpoints"
    ck.mkdir()
    torch.save({"model": m.state_dict(), "epoch": epoch if ckpt_epoch is None else ckpt_epoch, "val_auc": kept},
               ck / f"{CHECKPOINT}.pt")
    torch.manual_seed(model_seed + 1000)
    m2 = build_model(len(FEATURE_NAMES), model_cfg)
    torch.save({"model": m2.state_dict(), "state": {"epoch": last_epoch, "step": 100 * last_epoch}}, ck / "last.pt")
    if icloud:
        (ck / "last 2.pt").write_bytes((ck / "last.pt").read_bytes())
    if readout:
        sc = scores if scores is not None else _Design.prob(np.random.default_rng(seed).standard_normal(world.n_val))
        auc = roc_auc(world_y(world), sc.astype(np.float64))
        rec = {"split": "val", "checkpoint": CHECKPOINT, "epoch": epoch, "n": world.n_val,
               "auc": auc if scores is not None else kept + cpu_offset}
        (d / "eval" / f"val@{CHECKPOINT}.json").write_text(json.dumps(rec))
        np.savez(d / "eval" / f"val@{CHECKPOINT}_scores.npz", y=world_y(world), score=sc.astype(np.float32))
    return d


_FAKE_MODELS = {"E041": FAKE_MODEL, "width": {**FAKE_MODEL, **FAKE_ARM_MODELS["width"]},
                "depth": {**FAKE_MODEL, **FAKE_ARM_MODELS["depth"]}}


def world_y(world: World) -> np.ndarray:
    return np.asarray(np.load(world.data / "y.npy", mmap_mode="r")[world.val[0]:world.val[1]]).astype(np.uint8)


def _build(root: Path, design: _Design, *, e050: str | None = "supported", arms: dict | None = None,
           e041_overrides: dict | None = None) -> World:
    """A fake project: E041's seeds 1-3, E050's seeds per ``e050`` (None: not run), the arms per ``arms``
    ({key: kwargs of _write_run}; absent: not run)."""
    world = _fake_world(root)
    _fake_data(world, design)
    hashes = {k: config_hash(_fake_cfg(world, n, 1, _FAKE_MODELS[k]))
              for k, n in (("E041", E041.name), ("width", ARMS["width"].name), ("depth", ARMS["depth"].name))}
    world.e041 = Spec("E041", E041.name, hashes["E041"], E041.config, E041.label)
    world.arms = {k: Spec(k, ARMS[k].name, hashes[k], ARMS[k].config, ARMS[k].label) for k in ARMS}
    over = e041_overrides or {}
    secs = {1: 7183.7, 2: 7752.0, 3: 7229.4, 4: 7300.0, 5: 7250.0}
    for s in OLD_SEEDS:
        _write_run(world, world.e041, s, scores=design.scores(s), seconds=secs[s], epoch=29 + s, model_seed=s,
                   **over.get(s, {}))
    if e050 is not None:
        for s in NEW_SEEDS:
            _write_run(world, world.e041, s, scores=design.scores(s, e050), seconds=secs[s], epoch=30, model_seed=s,
                       **over.get(s, {}))
    for key, kw in (arms or {}).items():
        _write_run(world, world.arms[key], ARM_SEED, **{"seconds": 17000.0, "model_seed": 11, **kw})
    # the recorded numbers of this fake project, computed independently of the readout
    y = design.y
    kept = {s: _mw_auc(y, design.scores(s).astype(np.float64)) - 2e-7 for s in OLD_SEEDS}
    world.known = {f"E041 s{s} kept EMA-1": (kept[s], 1e-12, "the fake design") for s in OLD_SEEDS}
    world.known["E041 mean kept EMA-1, seeds 1-3"] = (statistics.fmean(kept.values()), 1e-12, "the fake design")
    world.known["T, seeds 1-3"] = (_mw_auc(y, design.T("supported", OLD_SEEDS)), 1e-12, "the fake design")
    world.known["E041 mean session seconds, seeds 1-3"] = (statistics.fmean(secs[s] for s in OLD_SEEDS), 1e-9,
                                                           "the fake design")
    return world


def selftest() -> int:  # noqa: C901 (one scenario after another)
    print("SYNTHETIC NUMBERS (selftest), NOT A RESULT", flush=True)
    n_ok, fails = 0, []

    def check(cond: Any, what: str) -> None:
        nonlocal n_ok
        if cond:
            n_ok += 1
            print(f"[ok] {what}", flush=True)
        else:
            fails.append(what)
            print(f"[FAIL] {what}", flush=True)

    # the records still say what this script implements
    for key, phrases in RULE_PHRASES.items():
        text = norm_text((ROOT / "memory" / "experiments" / f"{RECORDS[key]}.md").read_text())
        for p in phrases:
            check(norm_text(p) in text, f"{key}'s record contains: {p[:70]}...")

    # the pure rules at their bounds
    check(stage1_outcome(LEAD) == "lead" and stage1_outcome(float(np.nextafter(LEAD, 0.0))) == "inconclusive",
          "Gain1 = +0.0006 leads, just below is inconclusive")
    check(stage1_outcome(0.0) == "refuted" and stage1_outcome(float(np.nextafter(0.0, 1.0))) == "inconclusive"
          and stage1_outcome(-1e-3) == "refuted", "Gain1 <= 0 is refuted, just above 0 inconclusive")
    check(e050_decision(2e-4, 1e-4) == "inconclusive" and e050_decision(float(np.nextafter(2e-4, 1.0)), 1e-4)
          == "supported", "E050: a gain of exactly 2 SE is not supported (strictly more)")
    check(e050_decision(0.0, 0.0) == "refuted" and e050_decision(-1e-5, 1e-4) == "refuted"
          and e050_decision(1e-5, 1e-4) == "inconclusive", "E050: gain <= 0 refuted, otherwise inconclusive")
    nx = stage1_next({"width": "lead", "depth": "lead"})
    check(nx["stage2"] == ["width", "depth"] and "combined size" in nx["next"] and nx["complete"],
          "both lead: stage 2 for both, the width first; the combined size next")
    nx = stage1_next({"width": "inconclusive", "depth": "lead"})
    check(nx["stage2"] == ["depth"] and "8 blocks" in nx["next"], "only the depth leads: 8 blocks next")
    nx = stage1_next({"width": "not supported", "depth": "refuted"})
    check(nx["stage2"] == [] and nx["rate_check_1e-3"] == ["width"] and "rate check at 1e-3" in nx["next"],
          "a failed arm: a rate check at 1e-3, not stage 2")
    nx = stage1_next({"width": "lead", "depth": "pending"})
    check(not nx["complete"] and nx["open"] == ["depth"], "a pending arm leaves stage 1 undecided")
    f = fit_inverse_k({1: 0.908984, 3: 0.910938})
    check(abs(f["A"] - 0.911915) < 5e-7 and abs(f["B"] - 0.002931) < 5e-7,
          "the fit through E041's registered 1- and 3-seed values gives A 0.911915, B 0.002931")
    i = rule3_info(COMPARATOR + 0.000552, 2.3, {"A": 0.911915, "B": 0.002931}, 0.001954)
    check(abs(i["break_even_gain1"] - 0.000552) < 1e-6 and abs(i["projected_minus_e041_at_3c"]) < 1e-6,
          "rule 3's break-even at c 2.3 is the registration's +0.00055 (width)")
    i = rule3_info(COMPARATOR, 1.9, {"A": 0.911915, "B": 0.002931}, 0.001954)
    check(abs(i["break_even_gain1"] - 0.000463) < 1e-6, "and +0.00046 at c 1.9 (depth)")
    for name in ("test@ema1_best.json", "test@ema1_best_scores.npz", "test_ledger.jsonl"):
        try:
            _guard(Path("runs/x/eval") / name)
            check(False, f"the guard refuses {name}")
        except ReadoutError:
            check(True, f"the guard refuses {name}")

    _Audit.install()
    design = _Design(FAKE["val"])
    with tempfile.TemporaryDirectory(prefix="q020_selftest_") as tmp:
        base = Path(tmp)

        def scenario(name: str, **kw) -> tuple[World, int, dict, list[str]]:
            root = base / name
            world = _build(root, design, **kw)
            with _Audit(root) as audit:
                code, doc, texts = run_readout(world, root / "out", quiet=True)
            opened = audit.files
            bad = [p for p in opened if "test" in os.path.basename(p)]
            check(not bad, f"{name}: no test file opened ({len(opened)} files opened)")
            return world, code, doc, opened

        # 1. before q020: only E041's seeds 1-3
        world, code, doc, opened = scenario("pending", e050=None)
        check(code == 3 and doc["E049"]["arms"]["width"]["outcome"] == "pending"
              and doc["E049"]["arms"]["depth"]["outcome"] == "pending", "pending: both arms wait, exit 3")
        check(doc["E050"]["rule"]["decision"] == "not read" and "seed 4" in " ".join(doc["E050"]["rule"]["why"]),
              "pending: E050 says the rule is not read and why")
        check(QUEUE_COMMAND in doc["commands"], "pending: the queue command is printed")
        check(sorted(doc["E050"]["k_seed_table"]) == [1, 2, 3] and doc["E050"]["fit"]["ks"] == [1, 2, 3],
              "pending: k-seed ensembles and the fit over seeds 1-3")
        q020_dirs = [str(run_dir(world, world.arms[k], 1)) for k in ARMS] + [
            str(run_dir(world, world.e041, s)) for s in NEW_SEEDS]
        check(not [p for p in opened if any(p.startswith(os.path.realpath(q)) for q in q020_dirs)],
              "pending: no q020 run directory is opened")
        y = design.y
        T = design.T("supported", OLD_SEEDS)
        check(abs(doc["E050"]["T"]["auc"] - _mw_auc(y, T)) < 1e-12, "T equals the brute-force AUC of the mean")
        tab = doc["E050"]["k_seed_table"]
        want2 = statistics.fmean(_mw_auc(y, design.T("supported", sub)) for sub in itertools.combinations(OLD_SEEDS, 2))
        check(abs(tab[2]["mean"] - want2) < 1e-12 and tab[2]["n"] == 3, "the 2-seed mean over the three pairs")
        check(all((base / "pending" / "out" / RECORDS[k] / "tables" / f"{OUT_NAME}.{ext}").is_file()
                  for k in RECORDS for ext in ("txt", "json")), "outputs written for both records")

        # 2. both arms lead; E050 supported
        arms = {"width": {"kept": COMPARATOR + 0.0010}, "depth": {"kept": COMPARATOR + 0.0007, "epoch": 33}}
        world, code, doc, opened = scenario("lead", e050="supported", arms=arms)
        a49 = doc["E049"]["arms"]
        check(code == 0 and a49["width"]["outcome"] == "lead" and a49["depth"]["outcome"] == "lead",
              "both lead (exit 0)")
        check(doc["E049"]["stage1"]["stage2"] == ["width", "depth"] and "combined size" in doc["E049"]["stage1"]["next"],
              "both lead: stage 2 width first, the combined size next")
        T5 = design.T("supported", OLD_SEEDS + NEW_SEEDS)
        gain, se = _naive_delong(y, T, T5)
        r = doc["E050"]["rule"]
        check(abs(r["gain"] - gain) < 1e-12 and abs(r["se"] - se) < 1e-9 * max(se, 1e-12),
              f"E050's gain and SE equal the independent DeLong ({gain:+.6f} +- {se:.6f})")
        check(r["decision"] == "supported" and gain > 2 * se, "E050 supported")
        k5 = [doc["E050"]["seeds"][s]["kept_auc"] for s in OLD_SEEDS + NEW_SEEDS]
        check(abs(doc["E050"]["kept_five"]["sd"] - statistics.stdev(k5)) < 1e-15, "the seed SD over five seeds")
        check(doc["E049"]["e041_seeds_used"] == [1, 2, 3, 4, 5]
              and abs(doc["E049"]["e041_mean_seconds"] - statistics.fmean([7183.7, 7752.0, 7229.4, 7300.0, 7250.0]))
              < 1e-9, "E041's mean time over seeds 1-5 once E050's seeds passed")
        rep = a49["width"]["reported"]
        check(abs(rep["c"] - 17000.0 / doc["E049"]["e041_mean_seconds"]) < 1e-12, "c = the arm's seconds / E041's mean")
        w, dp = FAKE_ARM_MODELS["width"]["width"], FAKE_ARM_MODELS["depth"]["depth"]

        def analytic(width: int, depth: int, heads: int) -> int:
            ffn = FAKE_MODEL["ffn_mult"] * width
            dims = [4] + FAKE_MODEL["pair_bias"]["widths"] + [heads]
            return (28 * width + depth * 8 * (4 * width * width + 2 * width * ffn) + width
                    + 15 * sum(p * q for p, q in zip(dims, dims[1:])) + depth * 2 * 8 * 8 * width + heads * 15 * 64)

        check(rep["macs"]["total"] == analytic(w, 1, FAKE_ARM_MODELS["width"]["heads"])
              and a49["depth"]["reported"]["macs"]["total"] == analytic(8, dp, 2)
              and rep["e041_macs"]["total"] == analytic(8, 1, 2), "multiply-adds per event: the analytic counts")
        check(rep["params_summary"] == rep["macs"]["params"], "parameters: summary.json equals the built network")
        check(rep["live_val_bce_minimum"]["epoch"] == 36 and rep["kept_epoch"] == 30
              and a49["depth"]["reported"]["kept_epoch"] == 33, "the kept epoch and the live val BCE minimum")
        def diffs(sec: float) -> list[float]:  # _write_run's eval times: +3 s at every 7th epoch
            return [sec / 40 + (3.0 if e % 7 == 0 else 0.0) - (3.0 if (e - 1) % 7 == 0 else 0.0) for e in range(2, 41)]

        pooled = [x for sec in (7183.7, 7752.0, 7229.4, 7300.0, 7250.0) for x in diffs(sec)]
        check(abs(rep["seconds_per_epoch"] - statistics.median(diffs(17000.0))) < 1e-9
              and abs(rep["e041_seconds_per_epoch"] - statistics.median(pooled)) < 1e-9,
              "seconds per epoch: the median between validation records (E041's pooled over its seeds)")
        # the gap, recomputed here without the readout's functions
        idx = np.sort(np.random.default_rng(GAP_SEED).choice(np.arange(*world.train), FAKE_GAP_ROWS, replace=False))
        X = np.load(world.data / "X.npy")
        yy = np.load(world.data / "y.npy").astype(np.float64)
        ok = True
        for key in ("width", "depth"):
            for ck in (CHECKPOINT, "last"):
                d = run_dir(world, world.arms[key], 1)
                m = build_model(28, yaml.safe_load((d / "config.yaml").read_text())["model"])
                m.load_state_dict(torch.load(d / "checkpoints" / f"{ck}.pt", weights_only=True)["model"])
                with torch.no_grad():
                    zt = m.eval()(torch.from_numpy(X[idx])).double().numpy()
                    zv = m.eval()(torch.from_numpy(X[slice(*world.val)])).double().numpy()
                bt = np.mean(np.log1p(np.exp(-np.abs(zt))) + np.maximum(zt, 0) - yy[idx] * zt)
                bv = np.mean(np.log1p(np.exp(-np.abs(zv))) + np.maximum(zv, 0) - yy[slice(*world.val)] * zv)
                g = a49[key]["reported"]["gap"][ck]
                ok &= abs(g["gap"] - (bv - bt)) < 1e-6 and abs(g["train_bce"] - bt) < 1e-6
        check(ok, "the fixed-weight gap at ema1_best and last equals an independent computation")
        check(not any("gap_note" in a49[k]["reported"] for k in ARMS)
              and [a49[k]["reported"]["gap"]["last"]["epoch"] for k in ARMS] == [40, 40],
              "no note when ema1_best.pt and last.pt store the epochs summary.json records")
        check(rep["cpu_val_seconds"] > 0 and rep["e041_cpu_val_seconds"] > 0, "CPU scoring times measured")
        i = a49["width"]["rule3_info"]
        fit = doc["E049"]["fit_used"]
        tab = doc["E050"]["k_seed_table"]
        check(abs(i["e041_at_3c"] - (fit["A"] - fit["B"] / (3 * rep["c"]))) < 1e-15
              and abs(doc["E049"]["g3_used"] - (tab[3]["mean"] - tab[1]["mean"])) < 1e-15
              and abs(i["projected_three_seed"] - (a49["width"]["kept_auc"] + doc["E049"]["g3_used"])) < 1e-15,
              "rule 3 at stage 1 from the five-seed fit")
        want5 = {k: statistics.fmean(_mw_auc(y, design.T("supported", sub))
                                     for sub in itertools.combinations(OLD_SEEDS + NEW_SEEDS, k)) for k in (1, 4, 5)}
        check(all(abs(tab[k]["mean"] - want5[k]) < 1e-12 for k in want5) and [tab[k]["n"] for k in tab]
              == [5, 10, 10, 5, 1], "the k-seed table over five seeds")
        xs = np.array([1.0 / k for k in tab])
        vs = np.array([tab[k]["mean"] for k in tab])
        Bls = -float(((xs - xs.mean()) * (vs - vs.mean())).sum() / ((xs - xs.mean()) ** 2).sum())
        check(abs(doc["E050"]["fit"]["B"] - Bls) < 1e-12 and abs(doc["E050"]["fit"]["A"] - (vs.mean() + Bls * xs.mean()))
              < 1e-12, "the least-squares fit over k = 1-5")

        # 3. width leads, depth refuted; E050 refuted
        arms = {"width": {"kept": COMPARATOR + 0.0008}, "depth": {"kept": COMPARATOR - 0.0001}}
        _, code, doc, _ = scenario("refuted", e050="refuted", arms=arms)
        a49 = doc["E049"]["arms"]
        check(code == 0 and a49["width"]["outcome"] == "lead" and a49["depth"]["outcome"] == "refuted"
              and doc["E049"]["stage1"]["stage2"] == ["width"] and "width 128" in doc["E049"]["stage1"]["next"],
              "width leads, depth refuted: stage 2 for the width; width next")
        gain, se = _naive_delong(y, T, design.T("refuted", OLD_SEEDS + NEW_SEEDS))
        check(doc["E050"]["rule"]["decision"] == "refuted" and gain <= 0, f"E050 refuted (gain {gain:+.6f})")

        # 4. inconclusive width, diverged depth; E050 inconclusive
        arms = {"width": {"kept": COMPARATOR + 0.0003}, "depth": {"state": "diverged"}}
        _, code, doc, opened = scenario("inconclusive", e050="inconclusive", arms=arms)
        a49 = doc["E049"]["arms"]
        check(code == 0 and a49["width"]["outcome"] == "inconclusive" and a49["depth"]["outcome"] == "not supported"
              and "rate check at 1e-3" in a49["depth"]["why"], "width inconclusive; depth diverged: not supported")
        check(doc["E049"]["stage1"]["stage2"] == [] and doc["E049"]["stage1"]["rate_check_1e-3"] == ["depth"],
              "no stage 2; the depth arm goes to a rate check at 1e-3")
        gain, se = _naive_delong(y, T, design.T("inconclusive", OLD_SEEDS + NEW_SEEDS))
        check(doc["E050"]["rule"]["decision"] == "inconclusive" and 0 < gain <= 2 * se,
              f"E050 inconclusive (gain {gain:+.6f}, 2 SE {2 * se:.6f})")
        check([os.path.basename(p) for p in opened if f"{os.sep}e049-objformer-d8{os.sep}" in p] == ["status.json"],
              "of a diverged run only status.json is opened")

        # 5. below 0.9 and a gain of exactly 0; a resumed run
        arms = {"width": {"kept": 0.8995},
                "depth": {"kept": COMPARATOR, "resumes": 1, "seconds": 9000.0, "last_epoch": 38}}
        _, code, doc, _ = scenario("floor", e050="supported", arms=arms)
        a49 = doc["E049"]["arms"]
        check(a49["width"]["outcome"] == "not supported" and "below 0.9" in a49["width"]["why"],
              "a kept EMA-1 below 0.9: not supported, rate check next")
        check(a49["depth"]["outcome"] == "refuted" and a49["depth"]["gain1"] == 0.0, "Gain1 exactly 0: refuted")
        rep = a49["depth"]["reported"]
        check(rep["seconds"] == 9000.0 * 2 + 2.0 and rep["seconds_from"].startswith("active_seconds"),
              "a resumed run's time is its active_seconds, and the output says so")
        txt = (base / "floor" / "out" / RECORDS["E049"] / "tables" / f"{OUT_NAME}.txt").read_text()
        check("checkpoints/last.pt stores epoch 38, summary.json epochs_completed 40" in rep.get("gap_note", "")
              and "NOTE checkpoints/last.pt stores epoch 38" in txt and "gap_note" not in a49["width"]["reported"],
              "a last.pt older than the run's end (I009) is noted beside its gap; the outcome stands")

        # 6. checks that fail
        arms = {"width": {"kept": COMPARATOR + 0.0010, "cpu_offset": 2e-6},
                "depth": {"kept": COMPARATOR + 0.0010, "ckpt_epoch": 31}}
        _, code, doc, _ = scenario("checks", e050="supported", arms=arms, e041_overrides={4: {"icloud": True}})
        a49 = doc["E049"]["arms"]
        check(code == 2 and a49["width"]["outcome"] == "stopped" and "more than 1e-06" in a49["width"]["why"],
              "a CPU readout 2e-6 away stops the width arm's rule (exit 2)")
        check(a49["depth"]["outcome"] == "stopped" and "stores epoch 31" in a49["depth"]["why"],
              "an ema1_best.pt epoch that differs stops the depth arm's rule")
        check(doc["E050"]["rule"]["decision"] == "not read" and "last 2.pt" in " ".join(doc["E050"]["rule"]["why"]),
              "an iCloud copy in seed 4's checkpoints/ stops E050's rule")
        check(not doc["E049"]["stage1"]["complete"], "stage 1 is not decided while an arm is stopped")
        arms = {"width": {"kept": COMPARATOR + 0.0010, "cpu_offset": 1e-6 * 0.999}}
        _, code, doc, _ = scenario("tolerance", e050="supported", arms=arms)
        check(doc["E049"]["arms"]["width"]["outcome"] == "lead", "a CPU readout within 1e-6 passes")

        # 7. a missing CPU readout; a failed run; a seed that did not finish
        arms = {"width": {"kept": COMPARATOR + 0.0010, "readout": False}, "depth": {"state": "failed"}}
        _, code, doc, _ = scenario("readout", e050="supported", arms=arms, e041_overrides={5: {"state": "failed"}})
        a49 = doc["E049"]["arms"]
        check(code == 3 and a49["width"]["outcome"] == "pending" and doc["commands"]
              and doc["commands"][0] == evaluate_command([a49["width"]["run_id"]]),
              "a missing CPU readout waits for the higgs.evaluate command (exit 3)")
        check(a49["depth"]["outcome"] == "not supported", "a failed run: not supported")
        check(doc["E050"]["rule"]["decision"] == "not read" and "did not finish" in " ".join(doc["E050"]["rule"]["why"])
              and doc["E049"]["e041_seeds_used"] == [1, 2, 3] and sorted(doc["E050"]["k_seed_table"]) == [1, 2, 3, 4],
              "a seed that did not finish: no T5; the k-seed table over the seeds read; E049 uses seeds 1-3")

        # 8. a recorded number that is not reproduced stops the readout
        world = _build(base / "known", design, e050=None)
        world.known["T, seeds 1-3"] = (world.known["T, seeds 1-3"][0] + 1e-6, 5.1e-7, "a wrong record")
        code, doc, _ = run_readout(world, base / "known" / "out", quiet=True)
        check(code == 2 and "does not reproduce" in doc.get("error", ""), "a recorded number not reproduced: exit 2")
        world = _build(base / "known2", design, e050=None, e041_overrides={2: {"cpu_offset": 3e-6}})
        code, doc, _ = run_readout(world, base / "known2" / "out", quiet=True)
        check(code == 2 and "E041 seed 2" in doc.get("error", ""), "a failed check on seeds 1-3 stops the readout")

        # 9. the data rows stop at the validation rows
        world = _build(base / "rows", design, e050=None)
        try:
            _rows(world, "y", slice(world.val[0], world.val[1] + 1))
            check(False, "no row after the validation rows is read")
        except ReadoutError:
            check(True, "no row after the validation rows is read")
        # 10. the real run ids and the queue (configs, hashes): this script names the queued runs
        from labmind.config import load_config
        q = yaml.safe_load((ROOT / QUEUE).read_text()) if (ROOT / QUEUE).is_file() else {"runs": []}
        ids = []
        for e in q["runs"]:
            c = load_config(ROOT / e["config"], list(e.get("overrides") or []))
            ids += [f"{c['experiment']['name']}/{config_hash(c)}-s{s}" for s in e["seeds"]]
        want = [(ARMS[k] if k in ARMS else E041).run_id(s) for k, s in QUEUE_ORDER]
        check(ids == want, f"the queue runs {', '.join(want)} in this order")
        for key, spec in {**ARMS, "E041": E041}.items():
            c = load_config(ROOT / "configs" / spec.config, [])
            check((c["experiment"]["name"], config_hash(c)) == (spec.name, spec.hash), f"{spec.config}: {spec.run_id(1)}")

    print(f"selftest {'PASS' if not fails else 'FAIL'} ({n_ok} checks{', ' + str(len(fails)) + ' failed' if fails else ''})",
          flush=True)
    return 0 if not fails else 1


# ---------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--selftest", action="store_true", help="fake runs and data in a temporary folder; reads no run")
    ap.add_argument("--skip-gap", action="store_true", help="skip the fixed-weight gap and the CPU scoring time")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "reports",
                    help="where <record>/tables/q020_readout.txt and .json go (default: reports/)")
    ap.add_argument("--list-reads", action="store_true", help="print every project file the readout opened")
    ap.add_argument("--threads", type=int, default=3)
    args = ap.parse_args(argv)
    if args.selftest:
        return selftest()
    torch.set_num_threads(args.threads)
    if args.list_reads:
        _Audit.install()
        with _Audit(ROOT) as audit:
            code, _, _ = run_readout(real_world(), args.out_dir, skip_gap=args.skip_gap)
        print("files opened under the project root:")
        for p in audit.files:
            print(f"  {os.path.relpath(p, ROOT)}")
    else:
        code, _, _ = run_readout(real_world(), args.out_dir, skip_gap=args.skip_gap)
    return code


if __name__ == "__main__":
    raise SystemExit(main())

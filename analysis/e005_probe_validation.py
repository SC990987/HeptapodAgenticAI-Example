"""E005: the registered late-checkpoint weight-average probe on E004's five runs (6-layer DN, 2014 stopping rule).
Validation split only, on the CPU.

    python analysis/e005_probe_validation.py [--threads 3]                    # the registered readout (E004's runs)
    python analysis/e005_probe_validation.py --selftest                       # synthetic runs only; reads no run
    python analysis/e005_probe_validation.py --code-check-e003 [--threads 3]  # the same core on E003's runs

Implements memory/experiments/E005-validate-the-late-checkpoint-weight-aver.md (committed in 1a66618 on 2026-12-13 at
08:58 CST; E004's first run folder was created at 09:00 that day). Its rule, verbatim:

    Rule, fixed 2026-12-13 before any E004 run exists:
    - Snapshots: `checkpoints/epoch_XXXX.pt` of E004's five runs, kept every 10 epochs; no validation selection
      touches them.
    - Pairs per seed, 20 epochs apart: (i) the noisy pair, `epoch_0180.pt` and `epoch_0200.pt` (momentum ramping to
      0.99, learning rate far above its floor); (ii) the annealed pair, `epoch_{E-20}` and `epoch_E`, where E is the
      largest multiple of 10 not after the 2014-rule stop (E = 1000 if the cap stops the run).
    - Weight average: w = (wA + wB) / 2 over all parameters (the network has no normalization layers or buffers).
    - Statistic: G = AUC(w) - max(AUC(wA), AUC(wB)) on the full validation split, with the paired DeLong z of w against
      the better snapshot (the statistic of `analysis/consolidation_probe_posthoc.py`, section B).
    - Noise scale: s = the SD over E004's five seeds of the val AUC at the protocol checkpoint (E004, final weights).
    - Reading per pair: noisy if G >= 0.25 s and z > 3; converged if G < 0.05 s; inconclusive otherwise.
    - Prediction: pair (i) reads noisy in at least 4 of 5 seeds, pair (ii) reads converged in at least 4 of 5, and no
      seed reads pair (i) converged or pair (ii) noisy.
    - Outcome for the lesson: if the prediction holds, the lesson is validated with this rule as its How to apply
      (after the rigor review). If it fails, the lesson stays supported with the failure recorded; if pair (ii)
      reads noisy in 2 or more seeds, the probe mislabels annealed runs and its diagnostic use is deprecated.

How the code reads the text. Each choice was fixed on 2026-12-21, when this script was written and before any AUC of
an E004 snapshot was computed. Where the text leaves a choice, the code takes the most literal reading:
 1. Runs: runs/baldi2014-dn6-all-published/0e71ceec0f-s1..s5 (the run ids of analysis/e004_test_readout.py).
 2. The stop: summary.json epochs_completed, which must equal stopping.stop_epoch and the epoch of eval/val.json. The
    run must have been stopped by the 2014 rule (stopping.rule pylearn2_2014 with 200 stop signals, stop_reason
    early_stopping) or by the cap (stop_reason max_epochs at epoch 1000). E = 10 * floor(stop / 10), and 1000 if the cap
    stopped the run. Pair (ii) is epoch_{E-20} and epoch_E, 20 epochs apart as "Pairs per seed, 20 epochs apart" says.
    It is not E-10 and E, which the hypothesis's wording ("the last two snapshots before the 2014-rule stop") would
    give.
 3. A snapshot checkpoints/epoch_XXXX.pt must hold state.epoch XXXX at the end of an epoch (state.batch 0).
 4. Weight average: every entry of the two state dicts, (wA + wB) / 2 in float32. The entries must be exactly the
    network's parameters, with no buffer; otherwise the script refuses.
 5. AUC: labmind.metrics.roc_auc of the CPU scores of analysis/e001_val_slices.scores_from_state (the scorer used by
    consolidation_probe.py and consolidation_probe_posthoc.py) on the 500,000 validation rows [10.0M, 10.5M). The
    better snapshot is A, the earlier one, when AUC(wA) >= AUC(wB), as in those scripts. z is
    labmind.stats.delong_test(y, better, w)["z"], positive when w is better. DeLong's AUC difference must equal G
    to within 1e-9.
 6. s: the sample SD (n - 1) of the five eval/val.json "auc" values, unrounded. Each file must hold checkpoint final at
    the stop epoch, checked as analysis/e004_test_readout.py --validation checks it. The record's worked example uses
    n - 1 (E003's five values give 0.0018 with n - 1 and 0.0016 with n), and so does every seed SD in this project.
 7. Readings: noisy if G >= 0.25 s and z > 3; converged if G < 0.05 s; inconclusive otherwise. The comparisons are
    exact (float64, no tolerance). Since s > 0, a pair cannot be both. A negative G reads converged whatever its z,
    which is the literal reading; the report adds a note for such a pair.
 8. Prediction: holds if pair (i) reads noisy in at least 4 of the 5 seeds, pair (ii) reads converged in at least 4,
    no seed reads pair (i) converged and no seed reads pair (ii) noisy.
 9. Lesson outcome: "validated" (after the rigor review) if the prediction holds. Otherwise the lesson stays supported
    with the failure recorded; when pair (ii) reads noisy in 2 or more seeds, the report adds the record's sentence
    that the probe's diagnostic use is deprecated. The record does not say whether that also changes the lesson's
    status, so the script reports both sentences and decides nothing further.

The script refuses (exit 2) before it computes any AUC if:
 - a run is missing or unfinished (state in status.json or summary.json is not completed);
 - a run's stop is neither the 2014 rule's nor the cap's;
 - an eval/val.json is not the final weights at the stop epoch;
 - a config is not the paper protocol's full validation split with all features and a snapshot every 10 epochs;
 - a snapshot is missing or holds another epoch.
It also refuses, still before any AUC, if a network has buffers, if a snapshot's entries are not exactly the network's
parameters (names, shapes, dtypes), or if the validation labels differ from a run's eval/val_scores.npz. Hygiene flags
are reported and change nothing: iCloud conflict copies (files named `<stem> <n>.<ext>`) or evicted files in a run
folder, and a record whose rule text differs from the quote above.

Per run, the script reads status.json, summary.json, config.yaml, eval/val.json, the labels of eval/val_scores.npz
and the four snapshots. It never reads eval/test*.json, last.pt, best.pt, es_trigger.pt, post2015.pt or an EMA
checkpoint, and it reads no test row. It writes reports/E005-validate-the-late-checkpoint-weight-aver/tables/
e005_probe_validation.{txt,json}, and with --code-check-e003, e005_code_check_e003.{txt,json}. It writes nothing in
run directories.

--code-check-e003 runs the same core (`probe`) on E003's runs (runs/baldi2014-dn-all-published/21642f2c1e-s1..s5).
Those runs kept a snapshot every 25 epochs from epoch 200, so the rule's pairs do not exist there. The check reads the
pairs the earlier scripts read instead: epoch_0200 with epoch_0225 (consolidation_probe_posthoc.py, B), and the latest
snapshot with last.pt (consolidation_probe.py, B). It compares G and z with the values those scripts published and
applies the readings to the record's worked example. It is a code check, not evidence for the rule.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "3")  # before numpy and torch: the CPU is shared with other analyses

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import stat  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e004_test_readout import CAP, E003_RUNS, RUNS, SEEDS, ReadoutError, _final_at_stop  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RECORD = "memory/experiments/E005-validate-the-late-checkpoint-weight-aver.md"
OUT = ROOT / "reports" / "E005-validate-the-late-checkpoint-weight-aver" / "tables"
# E004's registered validation readout (analysis/e004_test_readout.py --validation --json): s is compared with its SD
E004_READOUT = "reports/E004-6-layer-dn-5-hidden-layers-of-300-under/tables/e004_validation_readout.json"
RULE = """Rule, fixed 2026-12-13 before any E004 run exists:
- Snapshots: `checkpoints/epoch_XXXX.pt` of E004's five runs, kept every 10 epochs; no validation selection
  touches them.
- Pairs per seed, 20 epochs apart: (i) the noisy pair, `epoch_0180.pt` and `epoch_0200.pt` (momentum ramping to
  0.99, learning rate far above its floor); (ii) the annealed pair, `epoch_{E-20}` and `epoch_E`, where E is the
  largest multiple of 10 not after the 2014-rule stop (E = 1000 if the cap stops the run).
- Weight average: w = (wA + wB) / 2 over all parameters (the network has no normalization layers or buffers).
- Statistic: G = AUC(w) - max(AUC(wA), AUC(wB)) on the full validation split, with the paired DeLong z of w against
  the better snapshot (the statistic of `analysis/consolidation_probe_posthoc.py`, section B).
- Noise scale: s = the SD over E004's five seeds of the val AUC at the protocol checkpoint (E004, final weights).
- Reading per pair: noisy if G >= 0.25 s and z > 3; converged if G < 0.05 s; inconclusive otherwise.
- Prediction: pair (i) reads noisy in at least 4 of 5 seeds, pair (ii) reads converged in at least 4 of 5, and no
  seed reads pair (i) converged or pair (ii) noisy.
- Outcome for the lesson: if the prediction holds, the lesson is validated with this rule as its How to apply
  (after the rigor review). If it fails, the lesson stays supported with the failure recorded; if pair (ii)
  reads noisy in 2 or more seeds, the probe mislabels annealed runs and its diagnostic use is deprecated."""
EVERY = 10  # snapshots every 10 epochs; E is a multiple of it
APART = 20  # both pairs are 20 epochs apart
NOISY_PAIR = (180, 200)
NOISY_G, CONVERGED_G, Z_MIN = 0.25, 0.05, 3.0  # noisy: G >= 0.25 s and z > 3; converged: G < 0.05 s
AT_LEAST = 4  # of the five seeds, per pair
DEPRECATE_AT = 2  # pair (ii) noisy in this many seeds or more: the probe's diagnostic use is deprecated
OUTCOME = {  # the record's sentences, as the report prints them
    "validated": "the lesson is validated with this rule as its How to apply (after the rigor review)",
    "supported": "the lesson stays supported with the failure recorded",
    "deprecated": "the probe mislabels annealed runs and its diagnostic use is deprecated",
}
VAL_ROWS = 500_000  # the paper protocol's validation split, rows [10.0M, 10.5M)
COPY = re.compile(r"^(?P<stem>.+) (?P<n>\d+)(?P<ext>\.[^.]+)?$")  # iCloud's conflict copies (I009)
SF_DATALESS = getattr(stat, "SF_DATALESS", 0x40000000)
# The code check on E003: values the earlier scripts published (strings as they printed them).
E003_PUBLISHED_A = {"s1": ("+0.00165", None), "s2": ("+0.00023", "1.9"), "s3": ("+0.00177", None),
                    "s4": ("+0.00258", None), "s5": ("+0.00060", None)}
# ^ analysis/consolidation_probe_posthoc.py, B: G from the E005 record; seed 2's z from the lesson's "When it applies"
E003_PUBLISHED_B = {"s1": ("+0.00002", "2.4"), "s2": ("+0.00001", "1.9"), "s3": ("+0.00002", "2.1"),
                    "s4": ("+0.00003", "3.4"), "s5": ("+0.00002", "2.1")}
# ^ analysis/consolidation_probe.py, B (latest snapshot and last.pt): the lesson's Evidence, "Consolidation probe"
E003_RECORD_SD = 0.0018  # "the DN's val SD (0.0018, E003)", the record's worked example
E003_RECORD_EXAMPLE = {"A": "noisy in 4 of 5 seeds (seed 2 inconclusive)", "B": "converged in 5 of 5"}
E003_FIVE = (0.880717, 0.885735, 0.882838, 0.882969, 0.883089)  # E003, Results (e004_test_readout.py's copy)


class ProbeError(ReadoutError):
    """The inputs are not what the rule reads; nothing is computed."""


def norm(text: str) -> str:
    return " ".join(text.split())


# ---------------------------------------------------------------- the rule (pure functions)
def annealed_end(stop_epoch: int, stopped_by: str) -> int:
    """E: the largest multiple of 10 not after the 2014-rule stop, or 1000 if the cap stopped the run."""
    if isinstance(stop_epoch, bool) or not isinstance(stop_epoch, int) or stop_epoch < 0:
        raise ProbeError(f"stop epoch {stop_epoch!r} is not a non-negative integer")
    if stopped_by == "max_epochs":
        if stop_epoch != CAP:
            raise ProbeError(f"stopped by max_epochs at epoch {stop_epoch}, not at the cap ({CAP}): neither the 2014 "
                             f"rule's stop nor the cap's")
        return CAP
    if stopped_by != "early_stopping":
        raise ProbeError(f"stopped by {stopped_by!r}: E is defined for the 2014 rule's stop (early_stopping) or the "
                         f"cap (max_epochs at {CAP})")
    if stop_epoch > CAP:
        raise ProbeError(f"stop epoch {stop_epoch} is after the cap ({CAP})")
    return stop_epoch // EVERY * EVERY


def pairs_for(stop_epoch: int, stopped_by: str) -> dict[str, tuple[int, int]]:
    """The two pairs of one seed: (i) epochs 180 and 200, (ii) E - 20 and E."""
    e = annealed_end(stop_epoch, stopped_by)
    return {"i": NOISY_PAIR, "ii": (e - APART, e)}


def noise_scale(values) -> float:
    """s: the SD (n - 1) over the five seeds of the val AUC at the protocol checkpoint."""
    v = np.asarray(list(values), dtype=np.float64)
    if v.shape != (len(SEEDS),) or not np.all(np.isfinite(v)):
        raise ProbeError(f"the noise scale needs five finite val AUCs, got {v.tolist()}")
    return float(v.std(ddof=1))


def reading(g: float, z: float, s: float) -> str:
    """The rule's reading of one pair: noisy if G >= 0.25 s and z > 3; converged if G < 0.05 s; else inconclusive."""
    if not (isinstance(s, (int, float)) and math.isfinite(s) and s > 0):
        raise ProbeError(f"noise scale s = {s!r}: the readings need a positive, finite SD")
    if not math.isfinite(g):
        raise ProbeError(f"G = {g!r} is not finite")
    if g >= NOISY_G * s and z > Z_MIN:
        return "noisy"
    if g < CONVERGED_G * s:
        return "converged"
    return "inconclusive"


def prediction(readings: dict[str, dict[str, str]]) -> dict:
    """The registered prediction from the readings of the five seeds ({seed: {"i": reading, "ii": reading}})."""
    if sorted(readings) != sorted(SEEDS):
        raise ProbeError(f"the prediction is read on seeds {list(SEEDS)}, got {sorted(readings)}")
    r_i = [readings[s]["i"] for s in SEEDS]
    r_ii = [readings[s]["ii"] for s in SEEDS]
    bad = [x for x in r_i + r_ii if x not in ("noisy", "converged", "inconclusive")]
    if bad:
        raise ProbeError(f"unknown readings {bad}")
    counts = {"i": {k: r_i.count(k) for k in ("noisy", "inconclusive", "converged")},
              "ii": {k: r_ii.count(k) for k in ("noisy", "inconclusive", "converged")}}
    inversions = ([f"{s}: pair (i) reads converged" for s in SEEDS if readings[s]["i"] == "converged"]
                  + [f"{s}: pair (ii) reads noisy" for s in SEEDS if readings[s]["ii"] == "noisy"])
    part_i = counts["i"]["noisy"] >= AT_LEAST
    part_ii = counts["ii"]["converged"] >= AT_LEAST
    holds = part_i and part_ii and not inversions
    reasons = []
    if not part_i:
        reasons.append(f"pair (i) reads noisy in {counts['i']['noisy']} of 5 seeds (registered: at least {AT_LEAST})")
    if not part_ii:
        reasons.append(f"pair (ii) reads converged in {counts['ii']['converged']} of 5 seeds (registered: at least "
                       f"{AT_LEAST})")
    if inversions:
        reasons.append("inversions: " + "; ".join(inversions))
    return {"holds": holds, "counts": counts, "pair_i_noisy_at_least_4": part_i,
            "pair_ii_converged_at_least_4": part_ii, "inversions": inversions, "reasons": reasons}


def lesson_outcome(pred: dict) -> dict:
    """The record's outcome for the lesson, by branch."""
    if pred["holds"]:
        return {"branch": "validated", "sentences": [OUTCOME["validated"]]}
    if pred["counts"]["ii"]["noisy"] >= DEPRECATE_AT:
        return {"branch": "deprecated", "sentences": [OUTCOME["supported"], OUTCOME["deprecated"]]}
    return {"branch": "supported", "sentences": [OUTCOME["supported"]]}


# ---------------------------------------------------------------- weights (torch, CPU)
def average_state(sa: dict, sb: dict) -> dict:
    """w = (wA + wB) / 2, entry by entry, over every entry of the two state dicts (checked: same keys, shapes and
    floating dtypes, on the CPU)."""
    import torch

    if set(sa) != set(sb):
        raise ProbeError(f"the two state dicts differ in their keys: {sorted(set(sa) ^ set(sb))}")
    for k in sa:
        a, b = sa[k], sb[k]
        if not (isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor)):
            raise ProbeError(f"{k}: not a tensor in both state dicts")
        if a.shape != b.shape or a.dtype != b.dtype or not a.dtype.is_floating_point:
            raise ProbeError(f"{k}: shapes {tuple(a.shape)} / {tuple(b.shape)}, dtypes {a.dtype} / {b.dtype}; the "
                             f"average needs floating tensors of one shape and dtype")
        if a.device.type != "cpu" or b.device.type != "cpu":
            raise ProbeError(f"{k}: not on the CPU")
    return {k: (sa[k] + sb[k]) / 2 for k in sa}


def parameters_only(run_dir: Path, state: dict, n_in: int) -> list[str]:
    """The network of the run's config has no buffer, and ``state`` holds exactly its parameters; their names."""
    from higgs.model import build_model
    from labmind.config import load_yaml

    model = build_model(n_in, load_yaml(run_dir / "config.yaml")["model"])
    buffers = [n for n, _ in model.named_buffers()]
    if buffers:
        raise ProbeError(f"{run_dir.name}: the network has buffers ({', '.join(buffers[:4])}); the rule averages the "
                         f"parameters of a network without normalization layers or buffers")
    params = dict(model.named_parameters())
    if set(state) != set(params):
        raise ProbeError(f"{run_dir.name}: the checkpoint's entries are not the network's parameters "
                         f"({sorted(set(state) ^ set(params))})")
    odd = [k for k, p in params.items() if tuple(state[k].shape) != tuple(p.shape) or state[k].dtype != p.dtype]
    if odd:
        raise ProbeError(f"{run_dir.name}: entries {odd} differ in shape or dtype from the network's parameters")
    return list(params)


def load_weights(path: Path, epoch: int, run: str) -> dict:
    """The model weights of a checkpoint, refused unless it holds the end of epoch ``epoch``."""
    import torch

    if not path.is_file():
        raise ProbeError(f"{run}: checkpoints/{path.name} missing")
    ck = torch.load(path, map_location="cpu", weights_only=True)
    st = ck.get("state") if isinstance(ck, dict) else None
    got = (st.get("epoch"), st.get("batch")) if isinstance(st, dict) else (None, None)
    if got != (epoch, 0):
        raise ProbeError(f"{run}: {path.name} holds epoch {got[0]} (batch {got[1]}), not the end of epoch {epoch}")
    if not isinstance(ck.get("model"), dict) or not ck["model"]:
        raise ProbeError(f"{run}: {path.name} holds no model weights")
    return ck["model"]


def probe(run_dir: Path, wa: dict, wb: dict, X: np.ndarray, y: np.ndarray) -> dict:
    """The rule's statistic for one pair: G = AUC(w) - max(AUC(wA), AUC(wB)) with w = (wA + wB) / 2, and the paired
    DeLong z of w against the better snapshot (analysis/consolidation_probe_posthoc.py, section B)."""
    from e001_val_slices import scores_from_state  # the scorer of consolidation_probe(_posthoc).py: CPU, float32
    from labmind.metrics import roc_auc
    from labmind.stats import delong_test

    parameters_only(run_dir, wa, X.shape[1])
    parameters_only(run_dir, wb, X.shape[1])
    w = average_state(wa, wb)
    pa, pb, pw = (scores_from_state(run_dir, sd, X) for sd in (wa, wb, w))
    aa, ab, aw = roc_auc(y, pa), roc_auc(y, pb), roc_auc(y, pw)
    a_better = aa >= ab
    t = delong_test(y, pa if a_better else pb, pw)
    g = aw - max(aa, ab)
    if not abs(t["diff"] - g) <= 1e-9:
        raise ProbeError(f"{run_dir.name}: DeLong's AUC difference {t['diff']!r} differs from G {g!r}")
    return {"auc_a": aa, "auc_b": ab, "auc_w": aw, "better": "A" if a_better else "B", "G": g,
            "delong_diff": t["diff"], "se": t["se"], "z": t["z"], "p": t["p"]}


# ---------------------------------------------------------------- inputs
def _read(path: Path) -> dict:
    return json.loads(path.read_text())


def run_record(run_dir: Path, run: str, snapshot_every: int | None = EVERY) -> dict:
    """A finished run's stop, E and val AUC at the protocol checkpoint, checked; ProbeError otherwise."""
    from labmind.config import load_yaml

    need = ("status.json", "summary.json", "config.yaml", "eval/val.json", "eval/val_scores.npz")
    missing = [n for n in need if not (run_dir / n).is_file()]
    if missing:
        raise ProbeError(f"{run}: {', '.join(missing)} missing; the rule is applied when all five runs have finished")
    for name in ("status.json", "summary.json"):
        state = _read(run_dir / name).get("state")
        if state != "completed":
            raise ProbeError(f"{run}: {name} has state {state!r}, not 'completed'; the rule is applied when all five "
                             f"runs have finished")
    summ = _read(run_dir / "summary.json")
    stopping = summ.get("stopping") or {}
    if (stopping.get("rule"), stopping.get("max_stop_signals")) != ("pylearn2_2014", 200):
        raise ProbeError(f"{run}: stopping rule {stopping.get('rule')!r} with {stopping.get('max_stop_signals')!r} "
                         f"stop signals, not pylearn2_2014 with 200")
    val = _read(run_dir / "eval/val.json")
    stop = _final_at_stop(run, val, summ, "eval/val.json")  # ReadoutError unless final weights at the stop epoch
    by = summ.get("stop_reason")
    if stopping.get("stopped_by") != by:
        raise ProbeError(f"{run}: summary.json stop_reason {by!r} but stopping.stopped_by "
                         f"{stopping.get('stopped_by')!r}")
    try:
        e = annealed_end(stop, by)
    except ProbeError as exc:
        raise ProbeError(f"{run}: {exc}") from None
    cfg = load_yaml(run_dir / "config.yaml")
    data = cfg.get("data") or {}
    if (data.get("protocol", "paper"), data.get("features", "all"), data.get("val_limit")) != ("paper", "all", None):
        raise ProbeError(f"{run}: data.protocol {data.get('protocol')!r}, data.features {data.get('features')!r}, "
                         f"data.val_limit {data.get('val_limit')!r}; the rule reads the paper protocol's full "
                         f"validation split with all 28 features")
    every = (cfg.get("runtime") or {}).get("snapshot_every_epochs")
    if snapshot_every is not None and every != snapshot_every:
        raise ProbeError(f"{run}: runtime.snapshot_every_epochs {every!r}, not {snapshot_every}")
    auc = val.get("auc")
    if isinstance(auc, bool) or not isinstance(auc, (int, float)) or not math.isfinite(auc):
        raise ProbeError(f"{run}: eval/val.json holds no finite auc")
    return {"run": run, "dir": run_dir, "stop": stop, "stopped_by": by, "E": e, "val_auc": float(auc),
            "val_checkpoint": val.get("checkpoint"), "val_epoch": val.get("epoch")}


def check_labels(rec: dict, y: np.ndarray) -> None:
    """The validation labels equal the ones the run's own final evaluation scored (eval/val_scores.npz, y only)."""
    with np.load(rec["dir"] / "eval" / "val_scores.npz") as z:
        yz = np.asarray(z["y"])
    if yz.shape != y.shape or not np.array_equal(yz.astype(np.uint8), np.asarray(y).astype(np.uint8)):
        raise ProbeError(f"{rec['run']}: the validation labels differ from eval/val_scores.npz ({yz.shape[0]} rows "
                         f"there, {y.shape[0]} here)")


def hygiene_flags(root: Path, recs: dict, read: dict[str, list[Path]]) -> list[str]:
    """Flags that change nothing: iCloud conflict copies and evicted files in the run folders, and the record's text."""
    flags = []
    for s, rec in recs.items():
        copies = sorted(p.relative_to(rec["dir"]).as_posix() for p in rec["dir"].rglob("*") if COPY.match(p.name))
        if copies:
            flags.append(f"{rec['run']}: iCloud conflict copies {', '.join(copies)} (I009); the files read are the "
                         f"canonical names, checked for their epochs")
        for p in read.get(s, []):
            try:
                if os.lstat(p).st_flags & SF_DATALESS:
                    flags.append(f"{rec['run']}: {p.name} was evicted by iCloud (dataless) before it was read")
            except (OSError, AttributeError):
                pass
    rec_path = root / RECORD
    if not rec_path.is_file():
        flags.append(f"{RECORD} not found: the rule quoted in this script could not be compared with the record")
    else:
        found = registered_rule(rec_path.read_text())
        if found is None or norm(found) != norm(RULE):
            flags.append(f"{RECORD}: the rule's text differs from the quote this script implements")
    return flags


def scale_flags(root: Path, vals: list[float], sd: float) -> list[str]:
    """s and the five values against E004's registered validation readout, if it exists (a flag, never a change)."""
    p = root / E004_READOUT
    if not p.is_file():
        return [f"{E004_READOUT} not found: s was not compared with E004's validation readout"]
    try:
        r = json.loads(p.read_text())["readout"]
        their_sd = float(r["rule"]["sd"][0])
        their = [float(x["val_auc"]) for x in r["per_seed"]]
    except (KeyError, IndexError, TypeError, ValueError) as e:
        return [f"{E004_READOUT}: unreadable ({e!r}); s was not compared with it"]
    flags = []
    if len(their) != len(vals) or any(abs(a - b) > 1e-12 for a, b in zip(their, vals)):
        flags.append(f"{E004_READOUT}: its five val AUCs differ from the eval/val.json values read here")
    if not abs(their_sd - sd) <= 1e-12:
        flags.append(f"{E004_READOUT}: its SD {their_sd!r} differs from s = {sd!r}")
    return flags


def registered_rule(text: str) -> str | None:
    """The record's block 'Rule, fixed 2026-12-13 before any E004 run exists:' up to the next blank line."""
    start = text.find("Rule, fixed 2026-12-13 before any E004 run exists:")
    if start < 0:
        return None
    end = text.find("\n\n", start)
    return text[start:] if end < 0 else text[start:end]


def load_e004(root: Path) -> tuple[dict, list[str]]:
    """E004's five runs checked, and their four snapshots loaded and checked, before anything is computed."""
    runs_dir = root / "runs"
    missing = [RUNS[s] for s in SEEDS if not (runs_dir / RUNS[s]).is_dir()]
    if missing:
        raise ProbeError("run folders missing: " + ", ".join(missing) + "; the rule is applied to E004's five runs")
    recs = {s: run_record(runs_dir / RUNS[s], RUNS[s]) for s in SEEDS}
    read: dict[str, list[Path]] = {}
    for s, rec in recs.items():
        rec["pairs"] = pairs_for(rec["stop"], rec["stopped_by"])
        epochs = sorted({*rec["pairs"]["i"], *rec["pairs"]["ii"]})
        paths = {e: rec["dir"] / "checkpoints" / f"epoch_{e:04d}.pt" for e in epochs}
        absent = [p.name for p in paths.values() if not p.is_file()]
        if absent:
            raise ProbeError(f"{rec['run']}: snapshot {', '.join(absent)} missing (stop {rec['stop']}, E {rec['E']})")
        read[s] = [rec["dir"] / n for n in ("status.json", "summary.json", "config.yaml", "eval/val.json",
                                             "eval/val_scores.npz")] + list(paths.values())
        rec["files"] = {e: str(p.relative_to(root)) for e, p in paths.items()}
    for s, rec in recs.items():  # every run's records passed: now the snapshots, still before any AUC
        rec["weights"] = {e: load_weights(root / f, e, rec["run"]) for e, f in rec["files"].items()}
    return recs, hygiene_flags(root, recs, read)


# ---------------------------------------------------------------- the readout
def readout(root: Path, X: np.ndarray, y: np.ndarray, loaded: tuple[dict, list[str]] | None = None) -> dict:
    """The registered readout on E004's five runs (or a synthetic project under ``root``)."""
    recs, flags = loaded if loaded is not None else load_e004(root)
    for s in SEEDS:  # still before any AUC: the labels, and every snapshot holds exactly the network's parameters
        check_labels(recs[s], y)
        for wt in recs[s]["weights"].values():
            parameters_only(recs[s]["dir"], wt, X.shape[1])
    vals = [recs[s]["val_auc"] for s in SEEDS]
    sd = noise_scale(vals)
    flags = list(flags) + scale_flags(root, vals, sd)
    per, notes = [], []
    for s in SEEDS:
        rec = recs[s]
        row = {"seed": s, "run": rec["run"], "stop": rec["stop"], "stopped_by": rec["stopped_by"], "E": rec["E"],
               "val_auc_final": rec["val_auc"]}
        for k in ("i", "ii"):
            ea, eb = rec["pairs"][k]
            r = probe(rec["dir"], rec["weights"][ea], rec["weights"][eb], X, y)
            r.update(epochs=[ea, eb], files=[rec["files"][ea], rec["files"][eb]], G_over_s=r["G"] / sd,
                     reading=reading(r["G"], r["z"], sd))
            row[k] = r
            if r["G"] < 0:
                notes.append(f"{s} pair ({k}): G {r['G']:+.6f} (z {r['z']:.1f}) is negative, so the average is below "
                             f"the better snapshot; the rule's text reads it converged (G < 0.05 s)")
        per.append(row)
    pred = prediction({p["seed"]: {k: p[k]["reading"] for k in ("i", "ii")} for p in per})
    return {"experiment": "E005-validate-the-late-checkpoint-weight-aver", "record": RECORD, "rule": RULE,
            "noise_scale": {"values": dict(zip(SEEDS, vals)), "epochs": {s: recs[s]["stop"] for s in SEEDS},
                            "s": sd, "ddof": 1, "noisy_at": NOISY_G * sd, "converged_below": CONVERGED_G * sd},
            "per_seed": per, "prediction": pred, "lesson_outcome": lesson_outcome(pred), "flags": flags,
            "notes": notes, "rows": int(len(y)), "positive_fraction": float(np.mean(y))}


def _row(seed: str, stop: str, e: str, k: str, r: dict) -> str:
    better = r["epochs"][0 if r["better"] == "A" else 1]
    return (f"| {seed} | {stop} | {e} | ({k}) | {r['epochs'][0]} / {r['epochs'][1]} | {r['auc_a']:.6f} | "
            f"{r['auc_b']:.6f} | {better} | {r['auc_w']:.6f} | {r['G']:+.6f} | {r['G_over_s']:+.3f} | "
            f"{r['se']:.6f} | {r['z']:.2f} | {r['reading']} |")


def report(r: dict) -> str:
    ns, pred, out = r["noise_scale"], r["prediction"], r["lesson_outcome"]
    L = ["E005 registered probe: two unselected snapshots 20 epochs apart, their weight average against the better of "
         "the two, on E004's five runs (validation split only, CPU)",
         f"Rule: {RECORD}, 'Rule, fixed 2026-12-13 before any E004 run exists'. Validation rows {r['rows']:,} "
         f"(positive fraction {r['positive_fraction']:.6f}).", ""]
    if r["flags"]:
        L += ["FLAGS (hygiene; the readings below are unchanged by them):"] + [f"  - {f}" for f in r["flags"]] + [""]
    L += ["Noise scale: s = the SD (n - 1) over the five seeds of the val AUC at the protocol checkpoint "
          "(eval/val.json, final weights at the stop):",
          "  " + "; ".join(f"{s} {v:.6f} (epoch {ns['epochs'][s]})" for s, v in ns["values"].items()),
          f"  s = {ns['s']:.6f}: noisy needs G >= 0.25 s = {ns['noisy_at']:.6f} and z > 3; converged needs "
          f"G < 0.05 s = {ns['converged_below']:.6f}.", "",
          "| seed | stop | E | pair | epochs A / B | AUC(wA) | AUC(wB) | better | AUC(w) | G | G / s | SE | z "
          "| reading |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for p in r["per_seed"]:
        by = "cap" if p["stopped_by"] == "max_epochs" else "2014 rule"
        L.append(_row(p["seed"][1:], f"{p['stop']} ({by})", str(p["E"]), "i", p["i"]))
        L.append(_row("", "", "", "ii", p["ii"]))
    c = pred["counts"]
    L += ["", "G = AUC(w) - max(AUC(wA), AUC(wB)), w = (wA + wB) / 2; better: the epoch of the better snapshot; z: "
          "paired DeLong of w against it (SE its standard error).",
          f"Pair (i), epochs 180 / 200: noisy in {c['i']['noisy']} of 5, inconclusive in {c['i']['inconclusive']}, "
          f"converged in {c['i']['converged']}.",
          f"Pair (ii), epochs E-20 / E: converged in {c['ii']['converged']} of 5, inconclusive in "
          f"{c['ii']['inconclusive']}, noisy in {c['ii']['noisy']}.", "",
          f"PREDICTION {'HOLDS' if pred['holds'] else 'FAILS'}: pair (i) noisy in at least 4 of 5 "
          f"({'yes' if pred['pair_i_noisy_at_least_4'] else 'no'}), pair (ii) converged in at least 4 of 5 "
          f"({'yes' if pred['pair_ii_converged_at_least_4'] else 'no'}), no inversion "
          f"({'yes' if not pred['inversions'] else 'no: ' + '; '.join(pred['inversions'])}).",
          f"LESSON OUTCOME ({out['branch']}): " + "; ".join(out["sentences"]) + "."]
    if r["notes"]:
        L += ["", "NOTES (not registered text; the readings above are the rule's):"] + [f"  - {n}" for n in r["notes"]]
    return "\n".join(L)


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items() if k not in ("weights", "dir")}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return obj


def write_outputs(result: dict, text: str, out_dir: Path, stem: str, meta: dict) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    txt, js = out_dir / f"{stem}.txt", out_dir / f"{stem}.json"
    txt.write_text(text + "\n")
    js.write_text(json.dumps(_jsonable({**result, "meta": meta}), indent=1) + "\n")
    return [txt, js]


# ---------------------------------------------------------------- the code check on E003 (not evidence)
def code_check_e003(root: Path, X: np.ndarray, y: np.ndarray) -> dict:
    """The core (load_weights, probe, reading) on E003's runs, for the pairs they kept, against published values."""
    runs_dir = root / "runs"
    recs = {s: run_record(runs_dir / E003_RUNS[s], E003_RUNS[s], snapshot_every=None) for s in SEEDS}
    for s in SEEDS:
        check_labels(recs[s], y)
    snaps = {}
    for s, rec in recs.items():
        snaps[s] = sorted(int(m.group(1)) for p in (rec["dir"] / "checkpoints").glob("epoch_*.pt")
                          if (m := re.fullmatch(r"epoch_(\d{4})\.pt", p.name)))
    rows = []
    for s, rec in recs.items():
        d, ck = rec["dir"], rec["dir"] / "checkpoints"
        last_snap = max(e for e in snaps[s] if e < rec["stop"])
        pa = probe(d, load_weights(ck / "epoch_0200.pt", 200, rec["run"]),
                   load_weights(ck / "epoch_0225.pt", 225, rec["run"]), X, y)
        pb = probe(d, load_weights(ck / f"epoch_{last_snap:04d}.pt", last_snap, rec["run"]),
                   load_weights(ck / "last.pt", rec["stop"], rec["run"]), X, y)
        pa["epochs"], pb["epochs"] = [200, 225], [last_snap, rec["stop"]]
        for p, pub in ((pa, E003_PUBLISHED_A[s]), (pb, E003_PUBLISHED_B[s])):
            p["published_G"], p["published_z"] = pub
            p["G_matches"] = f"{p['G']:+.5f}" == pub[0]
            p["z_matches"] = None if pub[1] is None else f"{p['z']:.1f}" == pub[1]
        rows.append({"seed": s, "run": rec["run"], "stop": rec["stop"], "val_auc_final": rec["val_auc"],
                     "snapshots": snaps[s], "A": pa, "B": pb})
    vals = [recs[s]["val_auc"] for s in SEEDS]
    s_exact = noise_scale(vals)
    example = {}
    for name, sd in (("record_0.0018", E003_RECORD_SD), ("exact", s_exact)):
        ra = {r["seed"]: reading(r["A"]["G"], r["A"]["z"], sd) for r in rows}
        rb = {r["seed"]: reading(r["B"]["G"], r["B"]["z"], sd) for r in rows}
        example[name] = {"s": sd, "A": ra, "B": rb,
                         "A_matches_record": [ra[s] for s in SEEDS] == ["noisy", "inconclusive", "noisy", "noisy",
                                                                        "noisy"],
                         "B_matches_record": all(v == "converged" for v in rb.values())}
    checks = {
        "A: G as published, 5 seeds": all(r["A"]["G_matches"] for r in rows),
        "A: seed 2's z as published": all(r["A"]["z_matches"] is not False for r in rows),
        "B: G as published, 5 seeds": all(r["B"]["G_matches"] for r in rows),
        "B: z as published, 5 seeds": all(r["B"]["z_matches"] for r in rows),
        "B: the latest snapshots are 9-19 epochs before the stop": all(
            9 <= r["B"]["epochs"][1] - r["B"]["epochs"][0] <= 19 for r in rows),
        "E003's five val AUCs are the recorded ones": all(abs(v - w) < 5e-7 for v, w in zip(vals, E003_FIVE)),
        "s = 0.0018 reproduces the record's worked example": example["record_0.0018"]["A_matches_record"]
        and example["record_0.0018"]["B_matches_record"],
    }
    return {"runs": [E003_RUNS[s] for s in SEEDS], "rows": rows, "noise_scale_exact": s_exact, "example": example,
            "checks": checks, "passed": all(checks.values()), "rows_val": int(len(y))}


def report_code_check(c: dict) -> str:
    L = ["E005 code check on E003's runs (runs/baldi2014-dn-all-published/21642f2c1e-s1..s5): the core of "
         "analysis/e005_probe_validation.py (load_weights, probe, reading) against the values the earlier scripts "
         "published. A check of the code, not evidence for the rule (E005: 'The thresholds were chosen with the DN's "
         "numbers in view, so those numbers are not evidence for the rule').",
         "E003's snapshots: " + "; ".join(f"{r['seed']} epochs {r['snapshots'][0]}-{r['snapshots'][-1]} every 25 "
                                          f"(stop {r['stop']})" for r in c["rows"]) + ". The rule's pairs (180/200, "
         "E-20/E with E a multiple of 10) do not exist there.", "",
         "A. epoch_0200 / epoch_0225, unselected (analysis/consolidation_probe_posthoc.py, B)",
         "| seed | AUC(wA) | AUC(wB) | AUC(w) | G | SE | z | published G | published z | match |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in c["rows"]:
        a = r["A"]
        ok = a["G_matches"] and a["z_matches"] is not False
        L.append(f"| {r['seed'][1:]} | {a['auc_a']:.6f} | {a['auc_b']:.6f} | {a['auc_w']:.6f} | {a['G']:+.6f} | "
                 f"{a['se']:.6f} | {a['z']:.2f} | {a['published_G']} | {a['published_z'] or 'n/a'} | "
                 f"{'yes' if ok else 'NO'} |")
    L += ["", "B. the latest snapshot and last.pt at the stop (analysis/consolidation_probe.py, B)",
          "| seed | epochs A / B | AUC(wA) | AUC(wB) | AUC(w) | G | SE | z | published G (z) | match |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in c["rows"]:
        b = r["B"]
        ok = b["G_matches"] and b["z_matches"]
        L.append(f"| {r['seed'][1:]} | {b['epochs'][0]} / {b['epochs'][1]} | {b['auc_a']:.6f} | {b['auc_b']:.6f} | "
                 f"{b['auc_w']:.6f} | {b['G']:+.6f} | {b['se']:.6f} | {b['z']:.2f} | {b['published_G']} "
                 f"({b['published_z']}) | {'yes' if ok else 'NO'} |")
    L += ["", "The record's worked example, read by `reading` (A: " + E003_RECORD_EXAMPLE["A"] + "; B: "
          + E003_RECORD_EXAMPLE["B"] + "):"]
    for name, ex in c["example"].items():
        how = "as the record rounds it" if name.startswith("record") else "E003 exact, n - 1"
        ra = ", ".join(f"{s} {v}" for s, v in ex["A"].items())
        rb = ", ".join(f"{s} {v}" for s, v in ex["B"].items())
        L.append(f"  s = {ex['s']:.6f} ({how}): A {ra}; B {rb}")
    L += [""] + [f"  [{'ok' if v else 'FAIL'}] {k}" for k, v in c["checks"].items()]
    L.append(f"CODE CHECK {'PASSED' if c['passed'] else 'FAILED'}")
    return "\n".join(L)


# ---------------------------------------------------------------- self-test (synthetic runs only)
def _tiny_cfg(norm_kind: str = "none") -> dict:
    return {"experiment": {"name": "baldi2014-dn6-all-published"}, "seed": 1,
            "data": {"root": "data/processed", "protocol": "paper", "features": "all", "train_limit": None,
                     "val_limit": None},
            "model": {"widths": [8, 8], "activation": "tanh", "init": "torch", "norm": norm_kind, "dropout": 0.0,
                      "dropout_top": 0.0, "residual": False},
            "runtime": {"device": "auto", "snapshot_every_epochs": EVERY, "keep_snapshots": 100}}


def _synthetic_val(n: int = 4000, d: int = 6, seed: int = 0):
    """Validation rows whose labels follow a known tanh network (the 'teacher'), and the teacher's weights."""
    import torch

    from higgs.model import build_model

    torch.manual_seed(seed)
    teacher = build_model(d, _tiny_cfg()["model"])
    with torch.no_grad():
        teacher.out.weight.mul_(6.0)
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d)).astype(np.float32)
    with torch.no_grad():
        logit = teacher(torch.from_numpy(X)).double().numpy()
    y = (rng.random(n) < 1.0 / (1.0 + np.exp(-logit))).astype(np.uint8)
    return X, y, {k: v.detach().clone() for k, v in teacher.state_dict().items()}


def _mirror(w0: dict, eps: float, seed: int) -> tuple[dict, dict]:
    """Two weight sets w0 + d and w0 - d (d ~ N(0, eps^2)): their average is w0, so G > 0 when eps is large."""
    import torch

    g = torch.Generator().manual_seed(seed)
    d = {k: torch.randn(v.shape, generator=g) * eps for k, v in w0.items()}
    return {k: w0[k] + d[k] for k in w0}, {k: w0[k] - d[k] for k in w0}


def _fake_project(root: Path, y: np.ndarray, w0: dict, stops: list[int], by: list[str], eps: dict,
                  vals=(0.80, 0.81, 0.82, 0.80, 0.81)) -> Path:
    """E004's five runs under ``root``: records, labels, the rule's snapshots (and epoch 190), and decoy files that
    the readout must never open (unparsable test files, last/best/EMA checkpoints)."""
    import torch
    import yaml

    for i, s in enumerate(SEEDS):
        d = root / "runs" / RUNS[s]
        (d / "checkpoints").mkdir(parents=True)
        (d / "eval").mkdir()
        stop = stops[i]
        (d / "config.yaml").write_text(yaml.safe_dump(_tiny_cfg(), sort_keys=False))
        (d / "status.json").write_text(json.dumps({"state": "completed", "epoch": stop}))
        (d / "summary.json").write_text(json.dumps({
            "state": "completed", "epochs_completed": stop, "steps": stop * 100, "stop_reason": by[i],
            "stopping": {"rule": "pylearn2_2014", "max_stop_signals": 200, "stop_signals": 200, "stop_epoch": stop,
                         "stopped_by": by[i]}}))
        (d / "eval/val.json").write_text(json.dumps({"auc": vals[i], "checkpoint": "final", "epoch": stop,
                                                     "split": "val", "n": int(len(y))}))
        np.savez_compressed(d / "eval/val_scores.npz", y=y.astype(np.uint8),
                            score=np.random.default_rng(i).random(len(y)).astype(np.float32))
        e = CAP if by[i] == "max_epochs" else stop // EVERY * EVERY
        states = {}
        for k, (ea, eb) in (("i", NOISY_PAIR), ("ii", (e - APART, e))):
            wa, wb = _mirror(w0, eps[(s, k)], seed=100 * i + (1 if k == "i" else 2))
            states[ea], states[eb] = wa, wb
        states[190] = _mirror(w0, 0.2, seed=999)[0]
        for ep, w in states.items():
            torch.save({"model": w, "optimizer": {"state": {}, "param_groups": []}, "rng": {},
                        "state": {"epoch": ep, "batch": 0, "step": ep * 100}}, d / "checkpoints" / f"epoch_{ep:04d}.pt")
        for name in ("last", "best", "es_trigger", "post2015", "ema1", "ema5", "ema20"):
            (d / "checkpoints" / f"{name}.pt").write_bytes(b"decoy: E005 never opens this file")
        (d / "eval/test.json").write_text("not json: E005 never opens a test file")
        (d / "eval/test_scores.npz").write_bytes(b"not an npz")
        (d / "eval/val@ema1.json").write_text("not json: E005 never opens an EMA readout")
    rec = root / RECORD
    rec.parent.mkdir(parents=True, exist_ok=True)
    rec.write_text("# E005\n\n" + RULE + "\n\nWhy the noise scale ...\n")
    ro = root / E004_READOUT  # E004's validation readout, as e004_test_readout.py --validation --json writes it
    ro.parent.mkdir(parents=True, exist_ok=True)
    ro.write_text(json.dumps({"readout": {"per_seed": [{"seed": s, "val_auc": v} for s, v in zip(SEEDS, vals)],
                                          "rule": {"sd": [float(np.std(vals, ddof=1)), 0.0018]}}}))
    return root


def _np_scores(state: dict, X: np.ndarray) -> np.ndarray:
    """An independent float64 forward pass of a tanh MLP state dict (blocks.<i>.linear, out)."""
    h = X.astype(np.float64)
    i = 0
    while f"blocks.{i}.linear.weight" in state:
        W = state[f"blocks.{i}.linear.weight"].double().numpy()
        h = np.tanh(h @ W.T + state[f"blocks.{i}.linear.bias"].double().numpy())
        i += 1
    z = h @ state["out.weight"].double().numpy().T + state["out.bias"].double().numpy()
    return 1.0 / (1.0 + np.exp(-z.ravel()))


def _slow_delong(y: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """AUC(b) - AUC(a) and its paired z from the full pairwise kernel (DeLong et al. 1988), O(n_pos * n_neg)."""
    pos, neg = y == 1, y == 0
    v10, v01, aucs = [], [], []
    for s in (a, b):
        k = (s[pos][:, None] > s[neg][None, :]) + 0.5 * (s[pos][:, None] == s[neg][None, :])
        v10.append(k.mean(axis=1))
        v01.append(k.mean(axis=0))
        aucs.append(k.mean())
    cov = np.cov(np.vstack(v10)) / pos.sum() + np.cov(np.vstack(v01)) / neg.sum()
    diff = aucs[1] - aucs[0]
    return float(diff), float(diff / math.sqrt(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]))


def _edit_json(path: Path, **changes) -> None:
    path.write_text(json.dumps({**json.loads(path.read_text()), **changes}))


def selftest() -> int:
    import shutil

    import torch
    import yaml
    from sklearn.metrics import roc_auc_score

    real = [ROOT / "runs", ROOT / "data"]
    real += [p.resolve() for p in real if p.exists()]
    opened: list[str] = []

    def audit(event, args):  # every file this process opens for reading from here on (torch.load, np.load,
        # read_text and load_yaml all go through open() with a string mode; writes, and the directory walks of
        # rmtree and TemporaryDirectory's cleanup, which use os.open relative to a directory fd, are not reads of files)
        if (event == "open" and len(args) >= 2 and isinstance(args[0], (str, bytes, os.PathLike))
                and isinstance(args[1], str) and not set(args[1]) & set("wax+")):
            opened.append(os.fsdecode(args[0]))

    sys.addaudithook(audit)
    ok, n = True, 0

    def check(cond, what: str) -> None:
        nonlocal ok, n
        ok &= bool(cond)
        n += 1
        print(f"  [{'ok' if cond else 'FAIL'}] {what}")

    def raises(fn, needle: str, what: str) -> None:
        try:
            fn()
            check(False, f"{what}: no error raised")
        except ReadoutError as e:
            check(needle in str(e), f"{what}: {e}")

    print("SYNTHETIC NUMBERS (selftest), NOT A RESULT: tiny tanh networks on made-up rows in a temporary folder; no "
          "run directory and no HIGGS row of the project is read")
    # 1. the registered text
    print("1. the registered text")
    text = (ROOT / RECORD).read_text()
    found = registered_rule(text)
    check(found is not None and norm(found) == norm(RULE), f"RULE is the record's block, verbatim ({RECORD})")
    check(norm(RULE) in norm(__doc__), "the docstring quotes the rule verbatim")
    check(all(norm(t) in norm(RULE) for t in OUTCOME.values()), "the outcome sentences are the record's words")
    check("noisy in 4 of 5 seeds (seed 2 inconclusive)" in norm(text) and "converged in 5 of 5" in norm(text),
          "the record's worked example says what E003_RECORD_EXAMPLE repeats")

    # 2. E and the pairs
    print("2. E: the largest multiple of 10 not after the 2014-rule stop, 1000 if the cap stopped the run")
    cases = [(903, "early_stopping", 900), (804, "early_stopping", 800), (783, "early_stopping", 780),
             (806, "early_stopping", 800), (849, "early_stopping", 840), (800, "early_stopping", 800),
             (809, "early_stopping", 800), (999, "early_stopping", 990), (1000, "early_stopping", 1000),
             (1000, "max_epochs", 1000), (200, "early_stopping", 200)]
    got = [annealed_end(st, b) for st, b, _ in cases]
    check(got == [e for _, _, e in cases], "E for " + ", ".join(f"{st} ({'cap' if b == 'max_epochs' else 'rule'}) "
                                                               f"-> {e}" for (st, b, _), e in zip(cases, got)))
    e004 = [pairs_for(st, "early_stopping")["ii"] for st in (903, 804, 783, 806, 849)]
    check(e004 == [(880, 900), (780, 800), (760, 780), (780, 800), (820, 840)]
          and pairs_for(903, "early_stopping")["i"] == (180, 200),
          f"E004's stops 903, 804, 783, 806, 849 give pair (ii) {e004}; pair (i) is 180 / 200")
    check(pairs_for(1000, "max_epochs")["ii"] == (980, 1000), "a run the cap stopped: pair (ii) 980 / 1000")
    raises(lambda: annealed_end(890, "max_epochs"), "not at the cap", "max_epochs before the cap is refused")
    raises(lambda: annealed_end(500, "time_budget"), "E is defined", "another stop reason is refused")
    raises(lambda: annealed_end(1010, "early_stopping"), "after the cap", "a stop after the cap is refused")

    # 3. readings at their bounds
    print("3. readings: noisy if G >= 0.25 s and z > 3; converged if G < 0.05 s; inconclusive otherwise")
    s = 0.002
    lo, hi = CONVERGED_G * s, NOISY_G * s
    table = [(hi, 3.0001, "noisy"), (hi, 3.0, "inconclusive"), (hi, float(np.nextafter(3.0, 4.0)), "noisy"),
             (float(np.nextafter(hi, 0.0)), 50.0, "inconclusive"), (0.01, math.inf, "noisy"),
             (0.01, 2.99, "inconclusive"), (0.01, -5.0, "inconclusive"), (0.01, math.nan, "inconclusive"),
             (lo, 50.0, "inconclusive"), (float(np.nextafter(lo, 0.0)), 50.0, "converged"), (0.0, 0.0, "converged"),
             (-0.01, -20.0, "converged"), (-0.01, 20.0, "converged"), (0.0003, 10.0, "inconclusive")]
    res = [reading(g, z, s) for g, z, _ in table]
    for (g, z, want), r in zip(table, res):
        check(r == want, f"s {s}: G {g:+.10g}, z {z}: {r} (expected {want})")
    raises(lambda: reading(0.001, 5.0, 0.0), "positive", "s = 0 is refused")
    raises(lambda: reading(math.nan, 5.0, s), "not finite", "a NaN G is refused")
    ex = [reading(0.00023, 1.9, 0.0018), reading(0.00001, 1.9, 0.0018), reading(0.00003, 3.4, 0.0018),
          reading(0.00060, 3.1, 0.0018), reading(0.00060, 3.0, 0.0018)]
    check(ex == ["inconclusive", "converged", "converged", "noisy", "inconclusive"],
          f"the record's example with s 0.0018: E003 seed 2's +0.00023 (z 1.9) {ex[0]}; stop pairs +0.00001 (z 1.9) "
          f"and +0.00003 (z 3.4) {ex[1]}, {ex[2]}; +0.00060 with z 3.1 {ex[3]}, with z 3.0 {ex[4]}")

    # 4. the noise scale
    print("4. the noise scale")
    s3 = noise_scale(E003_FIVE)
    check(round(s3, 4) == E003_RECORD_SD and round(float(np.std(E003_FIVE)), 4) == 0.0016,
          f"E003's five recorded val AUCs: SD (n - 1) {s3:.6f}, the record's 0.0018 (with n: "
          f"{np.std(E003_FIVE):.6f})")
    raises(lambda: noise_scale(E003_FIVE[:4]), "five finite", "four values are refused")

    # 5. prediction and lesson outcome
    print("5. the prediction (at least 4 of 5 each, no inversion) and the lesson's branches")
    N, I, C = "noisy", "inconclusive", "converged"

    def rd(i_list, ii_list):
        return {s_: {"i": a, "ii": b} for s_, a, b in zip(SEEDS, i_list, ii_list)}

    pcases = [
        ([N] * 5, [C] * 5, True, "validated"),
        ([N, N, N, N, I], [C, C, C, C, I], True, "validated"),
        ([I, N, N, N, N], [C, C, C, I, C], True, "validated"),
        ([N, N, N, I, I], [C] * 5, False, "supported"),
        ([N] * 5, [C, C, C, I, I], False, "supported"),
        ([N, N, N, N, C], [C] * 5, False, "supported"),
        ([N] * 5, [C, C, C, C, N], False, "supported"),
        ([N] * 5, [C, C, C, N, N], False, "deprecated"),
        ([N, N, I, I, I], [N, N, N, N, N], False, "deprecated"),
        ([C] * 5, [N] * 5, False, "deprecated"),
        ([I] * 5, [I] * 5, False, "supported"),
    ]
    for ri, rii, holds, branch in pcases:
        p = prediction(rd(ri, rii))
        o = lesson_outcome(p)
        check(p["holds"] == holds and o["branch"] == branch,
              f"(i) {''.join(x[0] for x in ri)} (ii) {''.join(x[0] for x in rii)}: prediction "
              f"{'holds' if p['holds'] else 'fails'}, outcome {o['branch']}"
              + (f" ({'; '.join(p['reasons'])})" if p["reasons"] else ""))
    o = lesson_outcome(prediction(rd([N] * 5, [C, C, C, N, N])))
    check(o["sentences"] == [OUTCOME["supported"], OUTCOME["deprecated"]],
          "pair (ii) noisy in 2 seeds: both sentences, supported with the failure recorded and deprecated")
    raises(lambda: prediction({k: v for k, v in rd([N] * 5, [C] * 5).items() if k != "s5"}), "seeds",
           "four seeds are refused")

    # 6. the weight average
    print("6. the weight average w = (wA + wB) / 2 over every parameter")
    from higgs.model import build_model

    X, y, w0 = _synthetic_val()
    wa, wb = _mirror(w0, 0.3, seed=7)
    w = average_state(wa, wb)
    model = build_model(X.shape[1], _tiny_cfg()["model"])
    names = [k for k, _ in model.named_parameters()]
    check(sorted(w) == sorted(names) and not list(model.named_buffers()),
          f"w has one entry per parameter of the network ({len(names)}: {', '.join(names)}), and it has no buffer")
    check(all(torch.equal(w[k], ((wa[k].double() + wb[k].double()) / 2).float()) for k in w),
          "every entry equals (wA + wB) / 2 exactly (float64 sum, halved, rounded to float32)")
    model.load_state_dict(w)
    check(all(torch.equal(p_, (wa[k] + wb[k]) / 2) for k, p_ in model.named_parameters()),
          "the network built from w carries (wA + wB) / 2 in every parameter")
    raises(lambda: average_state(wa, {k: v for k, v in wb.items() if k != "out.bias"}), "keys",
           "state dicts with different keys are refused")
    raises(lambda: average_state(wa, {**wb, "out.bias": torch.zeros(2)}), "shapes", "a shape mismatch is refused")
    raises(lambda: average_state({**wa, "n": torch.tensor([1])}, {**wb, "n": torch.tensor([3])}), "floating",
           "an integer entry is refused")

    # 7. end to end on synthetic projects
    print("7. end to end: synthetic E004 projects (pair (i) wide apart, pair (ii) close, seed 5 stopped by the cap)")
    stops, by = [903, 804, 783, 806, 1000], ["early_stopping"] * 4 + ["max_epochs"]
    eps_hold = {(s_, k): (0.3 if k == "i" else 1e-4) for s_ in SEEDS for k in ("i", "ii")}
    with tempfile.TemporaryDirectory() as td:
        root = _fake_project(Path(td), y, w0, stops, by, eps_hold)
        recs, flags = load_e004(root)
        check([recs[s_]["E"] for s_ in SEEDS] == [900, 800, 780, 800, 1000] and not flags,
              f"E from the files: {[recs[s_]['E'] for s_ in SEEDS]}; no flags {flags or ''}")
        r = readout(root, X, y, (recs, flags))
        rd_i = [p["i"]["reading"] for p in r["per_seed"]]
        rd_ii = [p["ii"]["reading"] for p in r["per_seed"]]
        check(rd_i == [N] * 5 and rd_ii == [C] * 5 and r["prediction"]["holds"]
              and r["lesson_outcome"]["branch"] == "validated",
              f"readings (i) {rd_i}, (ii) {rd_ii}: prediction holds, lesson validated")
        check(abs(r["noise_scale"]["s"] - float(np.std([0.80, 0.81, 0.82, 0.80, 0.81], ddof=1))) < 1e-15
              and not r["flags"],
              f"s from the five eval/val.json: {r['noise_scale']['s']:.6f}, as E004's validation readout gives it "
              f"(no flag {r['flags'] or ''})")
        from e001_val_slices import scores_from_state

        worst = 0.0
        zs = []
        for p in r["per_seed"]:
            for k in ("i", "ii"):
                q = p[k]
                ea, eb = q["epochs"]
                d_run = recs[p["seed"]]["dir"]
                sa, sb = recs[p["seed"]]["weights"][ea], recs[p["seed"]]["weights"][eb]
                na, nb = _np_scores(sa, X), _np_scores(sb, X)
                nw = _np_scores({kk: (sa[kk].double() + sb[kk].double()) / 2 for kk in sa}, X)
                aa, ab, aw = (roc_auc_score(y, v) for v in (na, nb, nw))
                worst = max(worst, abs(aa - q["auc_a"]), abs(ab - q["auc_b"]), abs(aw - q["auc_w"]),
                            abs((aw - max(aa, ab)) - q["G"]))
                # DeLong on the scores the script itself uses (float32 on the CPU): z of near-identical models is
                # sensitive to the last bits of the scores, so the full-kernel check reads the same inputs
                ta, tb, tw = (scores_from_state(d_run, sd, X) for sd in (sa, sb, average_state(sa, sb)))
                better = ta if q["better"] == "A" else tb
                diff, z = _slow_delong(y, better, tw)
                zs.append((p["seed"], k, q["z"], z, q["delong_diff"], diff))
        check(worst < 1e-5, f"AUC(wA), AUC(wB), AUC(w) and G equal an independent float64 forward pass of wA, wB "
                            f"and (wA + wB) / 2 scored by scikit-learn (largest difference {worst:.1e})")
        check(all(abs(a - b) <= 1e-9 * max(1.0, abs(b)) and abs(c_ - d_) < 1e-12 for _, _, a, b, c_, d_ in zs)
              and all(a > 3 for _, k, a, *_ in zs if k == "i"),
              "z and the AUC difference equal a full-kernel DeLong of w against the better snapshot (z > 0 when w is "
              "better): " + ", ".join(f"{s_} ({k}) {a:.3f} / {b:.3f}" for s_, k, a, b, *_ in zs))
        g0 = probe(recs["s1"]["dir"], recs["s1"]["weights"][180], recs["s1"]["weights"][180], X, y)
        check(g0["G"] == 0.0 and g0["z"] == 0.0 and reading(g0["G"], g0["z"], 0.008) == C,
              "a snapshot averaged with itself: G 0, z 0, converged")
        p1 = probe(recs["s1"]["dir"], recs["s1"]["weights"][200], recs["s1"]["weights"][180], X, y)
        q1 = r["per_seed"][0]["i"]
        check(p1["G"] == q1["G"] and p1["z"] == q1["z"], "the pair's order does not change G or z")
        text = report(r)
        print("\n    SYNTHETIC NUMBERS (selftest), NOT A RESULT\n" + "\n".join("    | " + x for x in text.splitlines())
              + "\n")
        files = write_outputs(r, text, Path(td) / "tables", "e005_probe_validation", {"mode": "selftest"})
        back = json.loads(files[1].read_text())
        check(back["prediction"]["holds"] and len(back["per_seed"]) == 5 and "weights" not in back["per_seed"][0]
              and back["per_seed"][4]["ii"]["epochs"] == [980, 1000],
              "the JSON next to the text holds the per-seed table (no weights), the verdict and the cap seed's pair")
    for label, eps_mod, want_branch, want in (
            ("pair (ii) of seeds 4-5 wide apart", {("s4", "ii"): 0.3, ("s5", "ii"): 0.3}, "deprecated",
             ([N] * 5, [C, C, C, N, N])),
            ("pair (i) of seed 3 a snapshot with itself", {("s3", "i"): 0.0}, "supported",
             ([N, N, C, N, N], [C] * 5))):
        with tempfile.TemporaryDirectory() as td:
            root = _fake_project(Path(td), y, w0, stops, by, {**eps_hold, **eps_mod})
            r = readout(root, X, y)
            got_r = ([p["i"]["reading"] for p in r["per_seed"]], [p["ii"]["reading"] for p in r["per_seed"]])
            check(got_r == want and not r["prediction"]["holds"] and r["lesson_outcome"]["branch"] == want_branch,
                  f"{label}: (i) {got_r[0]}, (ii) {got_r[1]}: prediction fails, outcome {want_branch}")

    # 8. what the readout refuses, before any AUC
    print("8. refusals")

    def fresh(td: str) -> Path:
        return _fake_project(Path(td), y, w0, stops, by, eps_hold)

    def refused(mutate, needle: str, what: str, call=None) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = fresh(td)
            mutate(root)
            raises(call(root) if call else (lambda: load_e004(root)), needle, what)

    run = lambda root, s_: root / "runs" / RUNS[s_]  # noqa: E731
    refused(lambda rt: _edit_json(run(rt, "s3") / "status.json", state="running"), "state 'running'",
            "an unfinished run (status.json running)")
    refused(lambda rt: _edit_json(run(rt, "s2") / "summary.json", state="failed"), "state 'failed'",
            "a failed run (summary.json)")
    refused(lambda rt: (run(rt, "s4") / "summary.json").unlink(), "summary.json", "a run without summary.json")
    refused(lambda rt: shutil.rmtree(run(rt, "s5")), "run folders missing", "a missing run folder")
    refused(lambda rt: (run(rt, "s1") / "checkpoints/epoch_0180.pt").unlink(), "epoch_0180.pt missing",
            "a missing snapshot of pair (i)")
    refused(lambda rt: (run(rt, "s2") / "checkpoints/epoch_0780.pt").unlink(), "epoch_0780.pt missing",
            "a missing snapshot of pair (ii)")
    refused(lambda rt: shutil.copy(run(rt, "s1") / "checkpoints/epoch_0190.pt",
                                   run(rt, "s1") / "checkpoints/epoch_0200.pt"),
            "holds epoch 190", "a snapshot named epoch_0200 that holds epoch 190 (a stale file)")

    def mid_epoch(rt: Path) -> None:
        p = run(rt, "s3") / "checkpoints/epoch_0780.pt"
        ck = torch.load(p, weights_only=True)
        ck["state"]["batch"] = 512
        torch.save(ck, p)

    refused(mid_epoch, "batch 512", "a snapshot saved mid-epoch")
    refused(lambda rt: _edit_json(run(rt, "s1") / "eval/val.json", checkpoint="best"), "checkpoint 'best'",
            "a val.json that is not the final checkpoint")
    refused(lambda rt: _edit_json(run(rt, "s4") / "eval/val.json", checkpoint="ema20"), "checkpoint 'ema20'",
            "a val.json of an EMA")
    refused(lambda rt: _edit_json(run(rt, "s5") / "eval/val.json", epoch=990), "epochs differ",
            "a val.json of another epoch")
    refused(lambda rt: _edit_json(run(rt, "s2") / "summary.json", stop_reason="max_epochs",
                                  stopping={"rule": "pylearn2_2014", "max_stop_signals": 200, "stop_epoch": 804,
                                            "stopped_by": "max_epochs"}),
            "not at the cap", "a max_epochs stop before the cap")
    refused(lambda rt: _edit_json(run(rt, "s2") / "summary.json",
                                  stopping={"rule": "monitor_based", "max_stop_signals": 1, "stop_epoch": 804,
                                            "stopped_by": "early_stopping"}),
            "not pylearn2_2014", "another stopping rule")

    def cfg_edit(rt: Path, s_: str, section: str, **kv) -> None:
        p = run(rt, s_) / "config.yaml"
        c = yaml.safe_load(p.read_text())
        c[section].update(kv)
        p.write_text(yaml.safe_dump(c, sort_keys=False))

    refused(lambda rt: cfg_edit(rt, "s1", "data", val_limit=1000), "full validation split",
            "a config with data.val_limit")
    refused(lambda rt: cfg_edit(rt, "s2", "runtime", snapshot_every_epochs=25), "snapshot_every_epochs 25",
            "a config with snapshots every 25 epochs")

    def labels(rt: Path) -> None:
        p = run(rt, "s3") / "eval/val_scores.npz"
        np.savez_compressed(p, y=1 - y, score=np.zeros(len(y), np.float32))

    refused(labels, "labels differ", "validation labels that differ from the run's val_scores.npz",
            call=lambda rt: (lambda: readout(rt, X, y)))
    refused(lambda rt: cfg_edit(rt, "s4", "model", norm="batch"), "buffers", "a network with buffers (BatchNorm)",
            call=lambda rt: (lambda: readout(rt, X, y)))

    def wide(rt: Path) -> None:
        p = run(rt, "s5") / "checkpoints/epoch_0980.pt"
        ck = torch.load(p, weights_only=True)
        ck["model"]["out.weight"] = torch.zeros(1, 9)
        torch.save(ck, p)

    refused(wide, "differ in shape", "a snapshot whose entry has another shape than the network's parameter",
            call=lambda rt: (lambda: readout(rt, X, y)))

    # 9. hygiene flags
    print("9. hygiene flags (reported, nothing else changes)")
    with tempfile.TemporaryDirectory() as td:
        root = fresh(td)
        shutil.copy(run(root, "s2") / "checkpoints/epoch_0200.pt", run(root, "s2") / "checkpoints/epoch_0200 2.pt")
        p = root / RECORD
        p.write_text(p.read_text().replace("z > 3", "z > 2"))
        _edit_json(root / E004_READOUT, readout={"per_seed": [{"val_auc": 0.8}] * 5, "rule": {"sd": [0.0021, 0.0018]}})
        r = readout(root, X, y)
        flags = r["flags"]
        check(any("epoch_0200 2.pt" in f for f in flags) and any("differs from the quote" in f for f in flags)
              and any("SD 0.0021 differs" in f for f in flags) and any("val AUCs differ" in f for f in flags)
              and len(flags) == 4 and r["prediction"]["holds"],
              f"a conflict copy, an edited rule and an E004 readout with other values are flagged ({len(flags)} "
              f"flags), and the readings stay the rule's")

    # 10. what was opened
    print("10. files this self-test opened for reading")
    bad = []
    for f in opened:
        pth = Path(f) if os.path.isabs(f) else Path.cwd() / f
        if any(pth == r_ or r_ in pth.parents for r_ in real):
            bad.append(f)
    snaps_read = sum(1 for f in opened if re.search(r"0e71ceec0f-s\d/checkpoints/epoch_\d{4}\.pt$", f))
    check(not bad and snaps_read > 0,
          f"no file under the project's runs/ or data/ was read ({len(opened)} reads, {snaps_read} of them synthetic "
          f"snapshots){': ' + str(bad[:3]) if bad else ''}")
    names_read = {Path(f).name for f in opened}
    decoys = {"test.json", "test_scores.npz", "last.pt", "best.pt", "es_trigger.pt", "post2015.pt", "ema1.pt",
              "ema5.pt", "ema20.pt", "val@ema1.json"}
    check(not (names_read & decoys), f"no test file, last/best/es_trigger/post2015 or EMA checkpoint was read "
                                     f"{sorted(names_read & decoys) or ''}")
    check(all(t.device.type == "cpu" for t in w.values()) and torch.get_num_threads() >= 1,
          f"tensors on the CPU; torch threads {torch.get_num_threads()}")
    print(f"selftest {'PASSED' if ok else 'FAILED'} ({n} checks)")
    return 0 if ok else 1


# ---------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--selftest", action="store_true", help="synthetic runs in a temporary folder; reads no run")
    mode.add_argument("--code-check-e003", action="store_true",
                      help="the same core on E003's runs against the published values (a code check, not evidence)")
    ap.add_argument("--threads", type=int, default=3, help="CPU threads for torch and BLAS (default 3)")
    ap.add_argument("--out-dir", type=Path, default=OUT, help=f"where the tables go (default {OUT.relative_to(ROOT)})")
    args = ap.parse_args(argv)
    if args.threads < 1:
        ap.error("--threads must be at least 1")
    import torch
    from threadpoolctl import threadpool_limits

    torch.set_num_threads(args.threads)
    with threadpool_limits(args.threads):
        if args.selftest:
            return selftest()
        t0 = time.time()
        meta = {"script": "analysis/e005_probe_validation.py", "torch": torch.__version__,
                "threads": torch.get_num_threads(), "device": "cpu",
                "computed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        try:
            if args.code_check_e003:
                from e001_val_slices import load_val

                X, y = load_val()
                X = np.require(X, dtype=np.float32, requirements=["C", "W"])  # a writable copy for torch.from_numpy
                c = code_check_e003(ROOT, X, y)
                text = report_code_check(c)
                stem, result = "e005_code_check_e003", c
            else:
                loaded = load_e004(ROOT)  # every refusal comes before the data are read or anything is computed
                from e001_val_slices import load_val

                X, y = load_val()
                X = np.require(X, dtype=np.float32, requirements=["C", "W"])  # a writable copy for torch.from_numpy
                if len(y) != VAL_ROWS:
                    raise ProbeError(f"the validation split has {len(y)} rows, not {VAL_ROWS}")
                result = readout(ROOT, X, y, loaded)
                text = report(result)
                stem = "e005_probe_validation"
        except ReadoutError as e:
            print(f"ERROR: {e}", file=sys.stderr)
            return 2
        meta["seconds"] = round(time.time() - t0, 1)
        text += (f"\n\n(CPU, {meta['threads']} threads, torch {meta['torch']}, {meta['seconds']} s, "
                 f"{meta['computed_at']})")
        print(text)
        for p in write_outputs(result, text, args.out_dir, stem, meta):
            print(f"wrote {p.relative_to(ROOT) if p.is_relative_to(ROOT) else p}")
    if args.code_check_e003:
        return 0 if result["passed"] else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

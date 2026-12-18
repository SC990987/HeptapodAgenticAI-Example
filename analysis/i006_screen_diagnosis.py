"""I006 screen (E035-E039, queue q014): diagnosis beside the registered readout. Validation and training rows only, on
the CPU (3 threads; another run trains on the GPU, which this script never touches).

    OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 nice -n 10 .venv.nosync/bin/python analysis/i006_screen_diagnosis.py \
        [--threads 3] [--only 0,1,2,3,4,5,6,7,8] [--readout-json PATH] [--json OUT] [--no-figures]

Written on 2026-12-18, after the 15 runs and after the registered readout (analysis/i006_screen_readout.py, written and
checked before the runs), which applies the records' rules. Nothing here changes a verdict: section 0 recomputes the
readout's numbers and rules with code of its own and stops (exit code 2) if they disagree; the other sections are
descriptive and post hoc.

Runs (runs/<experiment.name>/<hash>-s<seed>, seeds 1-3, 40 epochs, full protocol data; 5x512 SiLU MLP with BatchNorm
before each SiLU, AdamW lr 4e-3, batch 1024, cosine over 40 epochs with 1 warm-up epoch to 1e-5; 1- and 5-epoch weight
EMAs read at every epoch with BatchNorm statistics re-estimated on 262,144 training rows, kept at their best):
  E035 control: weight decay 2e-2 on all six weight matrices     i006-control/92e932d6a4
  E036: 8e-2 on all six                                          i006-wd8e-2/4217e69737
  E037: 8e-2 on the five hidden matrices, 2e-2 on the output     i006-wd8e-2-hidden/4423402d14
  E038: 2e-2 on the hidden matrices, 8e-2 on the output          i006-wd8e-2-output/6e0fb7724f
  E039: AdamC on the hidden matrices (2e-2 x lr_t / 4e-3),       i006-adamc-hidden/f73812f3cc
        2e-2 on the output
Context (read only): I003's 40-epoch beds D (runs/i003-wd2e-2-bn/92e932d6a4-s1..3, the control's training hash; its EMA
readouts used the live statistics, I005, so only its live readouts are used) and C (runs/i003-wd4e-2-bn/66abf80829-s1..3,
weight decay 4e-2, the same caveat); I003's final models E028 (runs/i003-final/1732524321-s4..8, 2e-2, 120 epochs) and
E029 (runs/i003-final-wd4e-2/ece0601371-s4..8, 4e-2), whose EMA readouts used re-estimated statistics; E028 seed 7's
step-level diagnostics.jsonl (the update RMS per step).

Sections
 0. Inputs and independent checks: run states and resumes; metrics.jsonl parsed with resume rewinds by this script's
    own reader (and compared with labmind's parse_metrics); the kept 1-epoch EMA, auc_ema1_drop at epoch 40, the
    peak epochs and the live analogue recomputed from the val records and compared with summary.json, with the logged
    auc_ema1_drop and with the registered readout's JSON (--readout-json); the rules of the records applied by code of
    this script (sample SDs) and compared with the readout's verdicts; their robustness to the SD convention and to
    reading s' as the control's SD; the decay each optimizer group applied at the last step (checkpoints/last.pt); the
    control's live curve against bed D's (same training hash and seeds); throughput.
 1. Curves by epoch (val records; the running training BCE is the mean of the epoch's four 2,000-step 'train' records,
    training mode, batch statistics): live, EMA-1 and EMA-5 val AUC and BCE, lr; per run the peaks (epoch, lr/peak,
    share of the schedule's lr integral left after them) and the declines; the running training BCE's fall per 5-epoch
    block.
 2. The EMA's lead over the live weights: kept EMA-1 and EMA-5 minus the best live val AUC per run, the lr at each
    peak; at the live peak epoch the EMA-1 minus live val AUC split into BatchNorm statistics (checkpoints/best.pt with
    its statistics re-estimated on the EMA readouts' own 262,144 rows, CPU) and weight averaging; the EMA-1 minus live
    val AUC at matched epochs.
 3. The effective angular step per update (post hoc; a proxy): eta = lr sqrt(D) rho / |W| (analysis/i003_final_
    diagnosis.py 4d: rho the update RMS, D the matrix size), here with the logged live norms |W| at each epoch's end and
    the lr of the epoch's last step, for three choices of rho: (i) rho = 1, the proxy lr sqrt(D) / |W|; (ii) the update
    RMS the norm recursion |W_t+1|^2 = (1 - lr_t wd_t)^2 |W_t|^2 + lr_t^2 D rho^2 needs to carry each logged norm to the
    next, solved per epoch from the exact per-step lr and decay ("implied rho"; ill-conditioned where the noise term is
    a small share of the norm, which is printed); (iii) E028 seed 7's measured rho (diagnostics.jsonl), whose drift over
    training bounds the error of a constant rho. Also the AdamW state at last.pt (RMS of m_hat / sqrt(v_hat), white
    noise 0.229 of rho), the eta at the EMA-1 and live peaks per arm, and the angle each matrix turns from the kept
    EMA-1 and from the live peak to the final weights (checkpoints).
 4. Checkpoints (CPU, eval mode, each checkpoint's stored BatchNorm statistics): ema1_best, ema5_best, best (live peak)
    and last (epoch 40): the CPU val AUC against the logged one; that ema1_best stores statistics re-estimated for its
    own weights (re-estimated again here on the same rows); val BCE, held-out isotonic and Platt recalibration (fitted
    on one half of the validation rows, applied to the other, both ways; the halves of i003_final_diagnosis.py), the
    Platt slope, the logit SD, the fixed-weight training BCE and AUC on the 500,000 training rows of the registered
    readouts (default_rng(20261213)) and the gaps; the val BCE rise from the kept EMA-1 (and from the live peak) to the
    final weights split into ranking (the rise of the held-out isotonic BCE) and calibration (the rest); per layer the
    weight norms, BatchNorm gains (mean |gain|, share below 1e-3) and the output scale |gain_5 x w_out|.
 5. Seed 1 of E036 and E037 (kept EMA-1 0.0011-0.0015 below seeds 2-3): per seed the early curves, the norms, the units
    switched off by a BatchNorm gain below 1e-3 and the dead units (largest SiLU input below -10 on the first 20,000
    validation rows) at the kept EMA-1, the kept EMA-1 re-read with statistics re-estimated on 262,144 fresh training
    rows (default_rng(20261221), outside the original rows), and the rules on seeds 2-3 alone (descriptive only).
 6. Fidelity: the slope of the EMA-1 and live val AUC before their peaks, per arm, beside I003's 40-epoch beds C and D
    (live only) and E028 / E029 at 120 epochs, and the differences of the peaks between stronger decay and 2e-2 at the
    two lengths.
 7. Figures in reports/I006-batchnorm-mlp-memorizes-late-in-the-cosi/figures/: screen-curves, screen-ema-lead,
    screen-step, screen-gap and screen-seeds (PNG and PDF; the generated screening-* files are not touched).
 8. Added after the rigor review of 2026-12-18: arm minus control with Welch's 95% intervals and two-sided p for the
    kept EMA-1, auc_ema1_drop at 40, the best and the final live val AUC, and the kept EMA-1 paired by seed; whether
    every seed of an arm lies below every control seed (exact Mann-Whitney p beside it); the hidden norms of layers 2-4
    as a ratio to the control's by epoch; the onset observation (the running training BCE at each run's EMA-1 peak
    against the lowest val BCE, for the 15 screen runs and for E022, E028 and E029 at 120 epochs: runs/i002-final/
    e436bf34ef-s4..8, i003-final/1732524321-s4..8, i003-final-wd4e-2/ece0601371-s4..8, val and train records only);
    how far one epoch moves the step proxy near the peaks.

Run directories are only read (never written); no test file is opened (every read in a run directory goes through
i003_final_diagnosis._guard) and no test row is read: only training rows [0, 10M) and validation rows [10M, 10.5M) of
data/processed (i003_final_diagnosis.val_data, train_subset and bn_rows).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "3")  # before numpy and torch: another run trains on the GPU

import argparse  # noqa: E402
import copy  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import statistics  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "analysis"))

import i003_final_diagnosis as d3  # noqa: E402  (its functions: data, logits, BCE, recalibration, re-estimation)
from labmind import plots  # noqa: E402
from labmind.config import load_yaml  # noqa: E402
from labmind.metrics import roc_auc  # noqa: E402
from labmind.tracking.runs import parse_metrics  # noqa: E402

from higgs.diagnostics import preactivations  # noqa: E402
from higgs.schedules import lr_at  # noqa: E402

SEEDS = (1, 2, 3)
EPOCHS, SPE, LR0 = 40, 9765, 4e-3
ARMS = {  # key: (run prefix, short label, hidden decay, output decay); "corrected": 2e-2 x lr_t / 4e-3
    "E035": ("runs/i006-control/92e932d6a4", "E035 control (2e-2 all)", 2e-2, 2e-2),
    "E036": ("runs/i006-wd8e-2/4217e69737", "E036 (8e-2 all)", 8e-2, 8e-2),
    "E037": ("runs/i006-wd8e-2-hidden/4423402d14", "E037 (8e-2 hidden)", 8e-2, 2e-2),
    "E038": ("runs/i006-wd8e-2-output/6e0fb7724f", "E038 (8e-2 output)", 2e-2, 8e-2),
    "E039": ("runs/i006-adamc-hidden/f73812f3cc", "E039 (AdamC hidden)", "corrected", 2e-2),
}
CONTROL, ARM_KEYS = "E035", ("E036", "E037", "E038", "E039")
COLOR = {"E035": plots.BASELINE_COLOR, "E036": plots.PALETTE[0], "E037": plots.PALETTE[1], "E038": plots.PALETTE[2],
         "E039": plots.PALETTE[3]}
CONTEXT = {  # read only, for sections 0 and 6
    "bed D": ("runs/i003-wd2e-2-bn/92e932d6a4", (1, 2, 3), 40, 2e-2),
    "bed C": ("runs/i003-wd4e-2-bn/66abf80829", (1, 2, 3), 40, 4e-2),
    "E028": ("runs/i003-final/1732524321", (4, 5, 6, 7, 8), 120, 2e-2),
    "E029": ("runs/i003-final-wd4e-2/ece0601371", (4, 5, 6, 7, 8), 120, 4e-2),
}
D_SIZE = np.array([512 * 28] + [512 * 512] * 4, dtype=np.float64)  # entries of the five hidden matrices
WEIGHTS = [f"blocks.{i}.linear.weight" for i in range(5)] + ["out.weight"]
STEMS = ("ema1_best", "ema5_best", "best", "last")
GAIN_OFF, DEAD, PROBE_ROWS = 1e-3, -10.0, 20_000
BETA1 = 0.9
NOISE_MIN = 0.2  # implied rho is printed in brackets where the noise term is below this share of |W|^2
FIG_DIR = ROOT / "reports/I006-batchnorm-mlp-memorizes-late-in-the-cosi/figures"

OUT: dict = {}
CACHE: dict = {}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


class CheckFailed(RuntimeError):
    pass


# ---------------------------------------------------------------- files (read only)
def run_dir(arm: str, s: int) -> Path:
    return ROOT / f"{ARMS[arm][0]}-s{s}"


def rid(arm: str, s: int) -> str:
    return f"{ARMS[arm][0].removeprefix('runs/')}-s{s}"


def read_json(path: Path) -> dict:
    return json.loads(d3._guard(path).read_text())


def own_metrics(d: Path) -> tuple[dict[int, dict], list[dict], list[dict]]:
    """(val records by epoch, train records, events) of metrics.jsonl, this script's own reader: at a 'resume' event
    with from_step S, the earlier 'train' and 'eval' records with step > S are dropped (labmind's rewind)."""
    recs: list[dict] = []
    for line in d3._guard(d / "metrics.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("kind") == "event" and r.get("event") == "resume":
            cut = int(r["from_step"])
            recs = [x for x in recs if x.get("kind") not in ("train", "eval") or int(x.get("step", 0)) <= cut]
        recs.append(r)
    val: dict[int, dict] = {}
    for r in recs:
        if r.get("kind") == "eval" and r.get("split", "val") == "val":
            e = int(r["epoch"])
            if e in val:
                raise CheckFailed(f"{d}: two val records of epoch {e} after the rewinds")
            val[e] = r
    return val, [r for r in recs if r.get("kind") == "train"], [r for r in recs if r.get("kind") == "event"]


def curves_of(d: Path) -> dict:
    """Per-epoch arrays of one run (own reader)."""
    key = ("curves", str(d))
    if key in CACHE:
        return CACHE[key]
    val, train, events = own_metrics(d)
    ep = np.array(sorted(val))
    out = {"epoch": ep, "val": val, "events": events}
    for k in ("auc", "loss", "auc_ema1", "loss_ema1", "auc_ema5", "loss_ema5", "lr", "auc_ema1_drop",
              "weight_norm_h1", "weight_norm_h2", "weight_norm_h3", "weight_norm_h4", "weight_norm_h5",
              "weight_norm_out"):
        out[k] = np.array([val[e].get(k, np.nan) if val[e].get(k) is not None else np.nan for e in ep],
                          dtype=np.float64)
    per: dict[int, list[float]] = {}
    for r in train:  # a 'train' record's 0-based epoch + 1 is the epoch being trained
        per.setdefault(int(r["epoch"]) + 1, []).append(float(r["loss"]))
    out["train"] = np.array([np.mean(per[e]) if e in per else np.nan for e in ep])
    out["train_n"] = np.array([len(per.get(e, [])) for e in ep])
    out["norms"] = np.stack([out[f"weight_norm_h{i}"] for i in range(1, 6)], axis=1) if "weight_norm_h1" in out else None
    CACHE[key] = out
    return out


def C(arm: str, s: int) -> dict:
    return curves_of(run_dir(arm, s))


def first_max(v: np.ndarray) -> int:
    """0-based index of the first epoch with the highest value."""
    return int(np.flatnonzero(v == np.max(v))[0])


def msd(v) -> tuple[float, float]:
    a = np.asarray(v, dtype=np.float64)
    return float(a.mean()), (float(a.std(ddof=1)) if a.size > 1 else 0.0)


def fm(v, spec: str = ".5f") -> str:
    m, s = msd(v)
    return f"{m:{spec}} ± {s:{spec}}"


# ---------------------------------------------------------------- schedules
def lr_steps(epochs: int = EPOCHS) -> np.ndarray:
    """lr of every optimizer step (0-based) of the 40-epoch (or 120-epoch) cosine of these configs."""
    key = ("lr", epochs)
    if key not in CACHE:
        sched = load_yaml(d3._guard(run_dir(CONTROL, 1) / "config.yaml"))["schedule"]["lr"]
        CACHE[key] = np.array([lr_at(t, t // SPE, LR0, sched, SPE, epochs) for t in range(SPE * epochs)])
    return CACHE[key]


def wd_steps(arm: str, which: str) -> np.ndarray:
    """Decoupled decay coefficient of every step for the hidden or the output matrices of an arm."""
    hid, out = ARMS[arm][2], ARMS[arm][3]
    v = hid if which == "hidden" else out
    lr = lr_steps()
    if v == "corrected":
        return 2e-2 * lr / LR0
    return np.full_like(lr, float(v))


def lr_left(e: int, epochs: int = EPOCHS) -> float:
    """Share of the schedule's lr integral after the evaluation of epoch e (steps of epochs e+1 .. end)."""
    lr = lr_steps(epochs)
    return float(lr[e * SPE:].sum() / lr.sum())


def lr_epoch_end(e: int) -> float:
    return float(lr_steps()[e * SPE - 1])


# ---------------------------------------------------------------- 0. inputs and independent checks
def run_measures(arm: str, s: int) -> dict:
    c = C(arm, s)
    sm = read_json(run_dir(arm, s) / "summary.json")
    e1 = c["auc_ema1"]
    i1 = first_max(e1)
    i5 = first_max(c["auc_ema5"])
    il = first_max(c["auc"])
    return {"kept": float(e1[i1]), "kept_epoch": i1 + 1, "drop": float(e1[i1] - e1[-1]), "peak_epoch": i1 + 1,
            "ema1_final": float(e1[-1]), "kept5": float(c["auc_ema5"][i5]), "kept5_epoch": i5 + 1,
            "drop5": float(c["auc_ema5"][i5] - c["auc_ema5"][-1]), "live_best": float(c["auc"][il]),
            "live_epoch": il + 1, "live_final": float(c["auc"][-1]), "live_drop": float(c["auc"][il] - c["auc"][-1]),
            "logged_drop40": float(c["auc_ema1_drop"][-1]), "summary": sm}


def stats_of(rows: list[dict], ddof: int = 1) -> dict:
    a = lambda k: np.array([r[k] for r in rows], dtype=np.float64)  # noqa: E731
    return {"drop_mean": a("drop").mean(), "drop_sd": a("drop").std(ddof=ddof), "kept_mean": a("kept").mean(),
            "kept_sd": a("kept").std(ddof=ddof), "peaks": [int(r["peak_epoch"]) for r in rows]}


def rule(arm_st: dict, ctl_st: dict, informative: bool, s_from: str = "larger") -> tuple[str, dict]:
    """The records' rule (E035-E039, 'Hypothesis and prediction'), written here without the readout's code."""
    if s_from == "larger":
        s, s2 = max(arm_st["drop_sd"], ctl_st["drop_sd"]), max(arm_st["kept_sd"], ctl_st["kept_sd"])
    else:  # the control's SDs only (a reading the wording does not take; robustness)
        s, s2 = ctl_st["drop_sd"], ctl_st["kept_sd"]
    d_drop = arm_st["drop_mean"] - ctl_st["drop_mean"]  # < 0: the arm's drop is lower
    d_kept = arm_st["kept_mean"] - ctl_st["kept_mean"]  # < 0: the arm's kept EMA is lower
    info = {"s": s, "s_prime": s2, "drop_diff": d_drop, "kept_diff": d_kept}
    if not informative:
        return "inconclusive", info
    if d_drop >= 0 or -d_kept > s2:
        return "refuted", info
    if any(p >= EPOCHS - 1 for p in arm_st["peaks"]):
        return "inconclusive (peak at the end)", info
    if -d_drop > 2 * s and -d_kept <= s2 and all(p <= 38 for p in arm_st["peaks"]):
        return "supported", info
    return "inconclusive", info


def control_informative(st: dict) -> bool:
    return st["drop_mean"] > 4 * st["drop_sd"] and all(p <= 38 for p in st["peaks"])


def section0(readout_json: str | None) -> None:
    print("\n0. Inputs and independent checks")
    print("| arm | seed | run | state | resumes | stop reason | val records | train records per epoch | active h | "
          "samples/s | device |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    M = {}
    for arm in ARMS:
        for s in SEEDS:
            d = run_dir(arm, s)
            st = read_json(d / "status.json")
            c = C(arm, s)
            if list(c["epoch"]) != list(range(1, EPOCHS + 1)):
                raise CheckFailed(f"{rid(arm, s)}: val epochs {list(c['epoch'])}")
            if st.get("state") != "completed":
                raise CheckFailed(f"{rid(arm, s)}: state {st.get('state')}")
            # labmind's parser gives the same val records
            _, evals, _ = parse_metrics(d3._guard(d / "metrics.jsonl"))
            lv = {int(e["epoch"]): e for e in evals if e.get("split", "val") == "val"}
            if lv != c["val"]:
                raise CheckFailed(f"{rid(arm, s)}: labmind's parse_metrics and this reader disagree")
            M[(arm, s)] = run_measures(arm, s)
            sm = M[(arm, s)]["summary"]
            print(f"| {arm} | {s} | {rid(arm, s)} | {st['state']} | {st.get('resumes')} | {st.get('reason')} | "
                  f"{len(c['epoch'])} | {sorted(set(c['train_n'].tolist()))} | {st['active_seconds'] / 3600:.2f} | "
                  f"{sm.get('samples_per_second', float('nan')):,.0f} | {sm.get('device')} |")
    CACHE["M"] = M

    print("\n0a. Recomputed from the val records (this reader) against summary.json and the logged auc_ema1_drop")
    worst = {"kept": 0.0, "drop_logged": 0.0, "drop_summary": 0.0, "kept5": 0.0}
    for (arm, s), m in M.items():
        sm = m["summary"]
        b1, b5 = sm["ema"]["best"]["ema1"], sm["ema"]["best"]["ema5"]
        if b1["epoch"] != m["kept_epoch"] or b5["epoch"] != m["kept5_epoch"]:
            raise CheckFailed(f"{rid(arm, s)}: summary.json kept epochs {b1['epoch']}, {b5['epoch']} against "
                              f"{m['kept_epoch']}, {m['kept5_epoch']}")
        worst["kept"] = max(worst["kept"], abs(b1["auc"] - m["kept"]))
        worst["kept5"] = max(worst["kept5"], abs(b5["auc"] - m["kept5"]))
        worst["drop_logged"] = max(worst["drop_logged"], abs(m["logged_drop40"] - m["drop"]))
        worst["drop_summary"] = max(worst["drop_summary"], abs(sm["auc_ema1_drop"] - m["drop"]))
        if sm["auc_ema1_peak_epoch"] != m["peak_epoch"]:
            raise CheckFailed(f"{rid(arm, s)}: summary.json auc_ema1_peak_epoch {sm['auc_ema1_peak_epoch']}")
    print("   largest |difference| over the 15 runs: kept EMA-1 val AUC against summary.json ema.best.ema1 "
          f"{worst['kept']:.1e}; kept EMA-5 against ema.best.ema5 {worst['kept5']:.1e}; auc_ema1_drop at epoch 40 "
          f"against the logged value {worst['drop_logged']:.1e} and against summary.json {worst['drop_summary']:.1e}; "
          "kept epochs and peak epochs equal")
    if max(worst.values()) > 1e-12:
        raise CheckFailed(f"recomputed values differ from the logged ones: {worst}")

    if readout_json:
        R = json.loads(Path(readout_json).read_text())
        wr = 0.0
        for (arm, s), m in M.items():
            rr = next(x for x in R["runs"][arm] if x["seed"] == s)
            for k in ("kept", "drop", "live_best", "live_final", "live_drop", "ema1_final"):
                wr = max(wr, abs(rr[k] - m[k]))
            for k in ("kept_epoch", "peak_epoch", "live_epoch"):
                if rr[k] != m[k]:
                    raise CheckFailed(f"{rid(arm, s)}: readout {k} {rr[k]} against {m[k]}")
        print(f"   against the registered readout's JSON ({readout_json}): largest |difference| of kept, drop, live "
              f"best, live final, live drop, EMA-1 final {wr:.1e}; epochs equal")
        if wr > 1e-12:
            raise CheckFailed(f"readout JSON differs by {wr}")
    else:
        R = None

    print("\n0b. The rule of the records, applied by this script (sample SDs over seeds 1-3)")
    ST = {arm: stats_of([M[(arm, s)] for s in SEEDS]) for arm in ARMS}
    ctl = ST[CONTROL]
    inf = control_informative(ctl)
    print(f"   control E035: mean auc_ema1_drop {ctl['drop_mean']:.5f} ± {ctl['drop_sd']:.5f} (4 SD = "
          f"{4 * ctl['drop_sd']:.5f}), EMA-1 peaks {ctl['peaks']} -> {'informative' if inf else 'NOT informative'}")
    print("| arm | mean drop ± SD | mean kept EMA-1 ± SD | peaks | drop - control (2 x s) | kept - control (1 x s') | "
          "verdict (this script) | readout's verdict |")
    print("|---|---|---|---|---|---|---|---|")
    verdicts = {}
    for arm in ARM_KEYS:
        v, info = rule(ST[arm], ctl, inf)
        verdicts[arm] = v
        rv = R["verdicts"][arm]["verdict"] if R else "-"
        print(f"| {arm} | {ST[arm]['drop_mean']:.5f} ± {ST[arm]['drop_sd']:.5f} | {ST[arm]['kept_mean']:.5f} ± "
              f"{ST[arm]['kept_sd']:.5f} | {ST[arm]['peaks']} | {info['drop_diff']:+.5f} ({2 * info['s']:.5f}) | "
              f"{info['kept_diff']:+.5f} ({info['s_prime']:.5f}) | {v} | {rv} |")
        if R and rv != v:
            raise CheckFailed(f"{arm}: this script's verdict {v} against the readout's {rv}")
    print("   Robustness (not the rule; the rule stands as written): with population SDs (ddof 0), and with s and s' "
          "read as the control's SDs only")
    for label, ddof, sfrom in (("population SDs", 0, "larger"), ("control's SDs", 1, "control")):
        STx = {arm: stats_of([M[(arm, s)] for s in SEEDS], ddof) for arm in ARMS}
        cells = []
        for arm in ARM_KEYS:
            v, info = rule(STx[arm], STx[CONTROL], control_informative(STx[CONTROL]), sfrom)
            cells.append(f"{arm} {v} (kept {info['kept_diff']:+.5f} against s' {info['s_prime']:.5f})")
        print(f"   {label}: " + "; ".join(cells))
    OUT["verdicts"] = verdicts
    OUT["stats"] = {arm: {k: (v if not isinstance(v, np.floating) else float(v)) for k, v in st.items()}
                    for arm, st in ST.items()}

    print("\n0c. The decay each optimizer group applied at the last step (checkpoints/last.pt; lr 1e-5 there)")
    for arm in ARMS:
        cells = []
        for s in SEEDS:
            sv = torch.load(d3._guard(run_dir(arm, s) / "checkpoints/last.pt"), map_location="cpu", weights_only=True)
            groups = [(g.get("decay_group", "-"), list(g["params"]), g["weight_decay"])
                      for g in sv["optimizer"]["param_groups"]]
            cells.append(groups)
            del sv
        same = all(c == cells[0] for c in cells)
        print(f"   {arm}: " + "; ".join(f"group {n} params {p[0]}-{p[-1]} weight_decay {w:.6g}" for n, p, w in cells[0])
              + ("" if same else "  (SEEDS DIFFER)"))

    print("\n0d. The control's live readouts against I003's bed D (the same training hash 92e932d6a4 and seeds; q012, "
          "before the decay groups, the weight-norm readings and the EMA re-estimation existed)")
    worst_auc, worst_loss, worst_tr = 0.0, 0.0, 0.0
    for s in SEEDS:
        a, b = C(CONTROL, s), curves_of(ROOT / f"{CONTEXT['bed D'][0]}-s{s}")
        worst_auc = max(worst_auc, float(np.max(np.abs(a["auc"] - b["auc"]))))
        worst_loss = max(worst_loss, float(np.max(np.abs(a["loss"] - b["loss"]))))
        worst_tr = max(worst_tr, float(np.nanmax(np.abs(a["train"] - b["train"]))))
    print(f"   largest |difference| over epochs 1-40 and seeds 1-3: live val AUC {worst_auc:.1e}, live val BCE "
          f"{worst_loss:.1e}, running training BCE {worst_tr:.1e}")
    OUT["control_vs_bedD"] = {"auc": worst_auc, "loss": worst_loss, "train": worst_tr}


# ---------------------------------------------------------------- 1. curves
SEL = (1, 2, 5, 10, 15, 20, 22, 25, 26, 27, 30, 33, 35, 36, 38, 40)


def section1() -> None:
    print("\n1. Curves by epoch (val records; running training BCE: mean of the epoch's four 2,000-step 'train' records)")
    print("\n1a. Means ± SD over seeds 1-3")
    print("| arm | epoch | lr/peak | running train BCE | live AUC | EMA-1 AUC | EMA-5 AUC | live BCE | EMA-1 BCE |")
    print("|---|---|---|---|---|---|---|---|---|")
    for arm in ARMS:
        Cs = [C(arm, s) for s in SEEDS]
        for e in SEL:
            i = e - 1
            g = lambda k: [c[k][i] for c in Cs]  # noqa: E731
            print(f"| {arm} | {e} | {Cs[0]['lr'][i] / LR0:.3f} | {fm(g('train'), '.4f')} | {fm(g('auc'))} | "
                  f"{fm(g('auc_ema1'))} | {fm(g('auc_ema5'))} | {fm(g('loss'))} | {fm(g('loss_ema1'))} |")
    print("\n1b. Per run: peaks (first epoch with the highest value; lr/peak at that epoch's last step; share of the "
          "schedule's lr integral after it) and the declines to epoch 40")
    print("| arm | seed | EMA-1 peak (epoch, lr/peak, lr left) | EMA-5 peak (epoch) | live peak (epoch, lr/peak) | "
          "EMA-1 decline | EMA-5 decline | live decline | running train BCE at EMA-1 peak / live peak / 40 |")
    print("|---|---|---|---|---|---|---|---|---|")
    rows = {}
    for arm in ARMS:
        rows[arm] = []
        for s in SEEDS:
            c, m = C(arm, s), CACHE["M"][(arm, s)]
            r = {"e1": m["kept_epoch"], "e5": m["kept5_epoch"], "el": m["live_epoch"],
                 "lr1": lr_epoch_end(m["kept_epoch"]) / LR0, "lrl": lr_epoch_end(m["live_epoch"]) / LR0,
                 "left1": lr_left(m["kept_epoch"]), "leftl": lr_left(m["live_epoch"]),
                 "tr1": c["train"][m["kept_epoch"] - 1], "trl": c["train"][m["live_epoch"] - 1], "tr40": c["train"][-1],
                 "drop": m["drop"], "drop5": m["drop5"], "live_drop": m["live_drop"]}
            rows[arm].append(r)
            print(f"| {arm} | {s} | {m['kept']:.5f} ({r['e1']}, {r['lr1']:.3f}, {r['left1']:.3f}) | {m['kept5']:.5f} "
                  f"({r['e5']}) | {m['live_best']:.5f} ({r['el']}, {r['lrl']:.3f}) | {m['drop']:.5f} | "
                  f"{m['drop5']:.5f} | {m['live_drop']:.5f} | {r['tr1']:.4f} / {r['trl']:.4f} / {r['tr40']:.4f} |")
    print("\n1c. Means ± SD")
    print("| arm | EMA-1 peak epoch | lr/peak | lr integral left | EMA-5 peak epoch | live peak epoch | lr/peak | "
          "EMA-1 decline | EMA-5 decline | live decline | running train BCE fall, EMA-1 peak to 40 | live AUC at epoch 10 |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for arm, rr in rows.items():
        g = lambda k: [r[k] for r in rr]  # noqa: E731
        print(f"| {arm} | {fm(g('e1'), '.1f')} | {fm(g('lr1'), '.3f')} | {fm(g('left1'), '.4f')} | "
              f"{fm(g('e5'), '.1f')} | {fm(g('el'), '.1f')} | {fm(g('lrl'), '.3f')} | {fm(g('drop'))} | "
              f"{fm(g('drop5'))} | {fm(g('live_drop'))} | {fm([r['tr1'] - r['tr40'] for r in rr], '.4f')} | "
              f"{fm([C(arm, s)['auc'][9] for s in SEEDS])} |")
    print("\n1d. Running training BCE: fall per 5-epoch block (mean over seeds; positive: falling)")
    blocks = [(a, a + 5) for a in range(5, 40, 5)]
    print("| arm | " + " | ".join(f"{a}-{b}" for a, b in blocks) + " | training BCE at 40 |")
    print("|---|" + "---|" * (len(blocks) + 1))
    for arm in ARMS:
        Cs = [C(arm, s) for s in SEEDS]
        print(f"| {arm} | " + " | ".join(f"{np.mean([c['train'][a - 1] - c['train'][b - 1] for c in Cs]):.4f}"
                                         for a, b in blocks) + f" | {fm([c['train'][-1] for c in Cs], '.4f')} |")
    CACHE["s1"] = rows
    OUT["section1"] = rows


# ---------------------------------------------------------------- 2. the EMA's lead
def live_reestimated(arm: str, s: int) -> dict:
    """checkpoints/best.pt (the live weights at their best val AUC) with BatchNorm statistics re-estimated on the EMA
    readouts' own rows (default_rng(20261216), 262,144 training rows, batches of 1,024), against its logged readout."""
    key = ("live_re", arm, s)
    if key not in CACHE:
        m, saved = d3.load_ckpt(run_dir(arm, s), "best")
        ep = d3.ckpt_epoch(saved)
        Xv, yv = d3.val_data()
        z0 = d3.logits(m, Xv)
        d3.reestimate(m, d3.bn_rows("orig"))
        z1 = d3.logits(m, Xv)
        CACHE[key] = {"epoch": ep, "cpu": roc_auc(yv, z0), "re": roc_auc(yv, z1)}
    return CACHE[key]


def section2() -> None:
    print("\n2. The EMA's lead over the live weights")
    print("\n2a. Per run: kept EMAs (summary.json ema.best) and the best live val AUC; lr/peak at each peak")
    print("| arm | seed | kept EMA-1 (epoch, lr/peak) | kept EMA-5 (epoch, lr/peak) | best live (epoch, lr/peak) | "
          "EMA-1 - live | EMA-5 - live | EMA-5 - EMA-1 |")
    print("|---|---|---|---|---|---|---|---|")
    lead = {}
    for arm in ARMS:
        lead[arm] = []
        for s in SEEDS:
            m = CACHE["M"][(arm, s)]
            r = (m["kept"] - m["live_best"], m["kept5"] - m["live_best"], m["kept5"] - m["kept"])
            lead[arm].append(r)
            print(f"| {arm} | {s} | {m['kept']:.5f} ({m['kept_epoch']}, {lr_epoch_end(m['kept_epoch']) / LR0:.3f}) | "
                  f"{m['kept5']:.5f} ({m['kept5_epoch']}, {lr_epoch_end(m['kept5_epoch']) / LR0:.3f}) | "
                  f"{m['live_best']:.5f} ({m['live_epoch']}, {lr_epoch_end(m['live_epoch']) / LR0:.3f}) | "
                  f"{r[0]:+.5f} | {r[1]:+.5f} | {r[2]:+.5f} |")
        a = np.array(lead[arm])
        print(f"| {arm} | mean ± SD | | | | {fm(a[:, 0], '+.5f')} | {fm(a[:, 1], '+.5f')} | {fm(a[:, 2], '+.5f')} |")
    print("\n2b. At the live peak epoch: EMA-1 minus live val AUC (both logged) = statistics (best.pt re-estimated on "
          "the EMA readouts' rows, CPU, minus its logged readout) + averaging (EMA-1 minus the re-estimated live "
          "weights); the kept EMA's lead over the live peak = that + the EMA-1's earlier peak (kept EMA-1 minus "
          "EMA-1 at the live peak epoch)")
    print("| arm | seed | live peak epoch (lr/peak) | CPU readout of best.pt - logged | EMA-1 - live (logged) | "
          "statistics | averaging | EMA-1's earlier peak | kept EMA-1 - live peak |")
    print("|---|---|---|---|---|---|---|---|---|")
    dec = {}
    for arm in ARMS:
        rows = []
        for s in SEEDS:
            m, c = CACHE["M"][(arm, s)], C(arm, s)
            lr_ = live_reestimated(arm, s)
            ep = lr_["epoch"]
            if ep != m["live_epoch"]:
                raise CheckFailed(f"{rid(arm, s)}: best.pt epoch {ep} against the live peak {m['live_epoch']}")
            live, e1 = c["auc"][ep - 1], c["auc_ema1"][ep - 1]
            r = (e1 - live, lr_["re"] - live, e1 - lr_["re"], m["kept"] - e1, m["kept"] - live, lr_["cpu"] - live)
            rows.append(r)
            print(f"| {arm} | {s} | {ep} ({lr_epoch_end(ep) / LR0:.3f}) | {r[5]:+.1e} | {r[0]:+.5f} | {r[1]:+.5f} | "
                  f"{r[2]:+.5f} | {r[3]:+.5f} | {r[4]:+.5f} |")
        a = np.array(rows)
        dec[arm] = a
        print(f"| {arm} | mean | | | {a[:, 0].mean():+.5f} | {a[:, 1].mean():+.5f} | {a[:, 2].mean():+.5f} | "
              f"{a[:, 3].mean():+.5f} | {a[:, 4].mean():+.5f} |")
    print("\n2c. EMA-1 minus live val AUC at matched epochs (val records; mean over seeds), and EMA-5 minus live")
    eps = (5, 10, 15, 20, 25, 27, 30, 33, 35, 36, 38, 40)
    print("| arm | measure | " + " | ".join(str(e) for e in eps) + " |")
    print("|---|---|" + "---|" * len(eps))
    for arm in ARMS:
        Cs = [C(arm, s) for s in SEEDS]
        for k, lab in (("auc_ema1", "EMA-1 - live"), ("auc_ema5", "EMA-5 - live")):
            print(f"| {arm} | {lab} | " + " | ".join(f"{np.mean([c[k][e - 1] - c['auc'][e - 1] for c in Cs]):+.4f}"
                                                    for e in eps) + " |")
    print("   lr/peak at those epochs: " + ", ".join(f"{e} {lr_epoch_end(e) / LR0:.3f}" for e in eps))
    print("\n2d. auc_ema1_drop at epoch 40 split exactly into the live weights' decline from the EMA-1 peak epoch to epoch "
          "40 and the averaging gain (EMA-1 minus live val AUC at the same epoch) that the EMA-1 has lost by epoch 40")
    print("| arm | seed | EMA-1 peak epoch | auc_ema1_drop | live decline from that epoch | lost averaging gain | gain at "
          "the EMA-1 peak -> at 40 | share of the drop from the lost gain |")
    print("|---|---|---|---|---|---|---|---|")
    split = {}
    for arm in ARMS:
        rows = []
        for s in SEEDS:
            c, m = C(arm, s), CACHE["M"][(arm, s)]
            i = m["kept_epoch"] - 1
            live_decl = c["auc"][i] - c["auc"][-1]
            g0, g1 = c["auc_ema1"][i] - c["auc"][i], c["auc_ema1"][-1] - c["auc"][-1]
            if abs(live_decl + (g0 - g1) - m["drop"]) > 1e-12:
                raise CheckFailed(f"{rid(arm, s)}: the split does not add up")
            rows.append((m["drop"], live_decl, g0 - g1, g0, g1))
            print(f"| {arm} | {s} | {m['kept_epoch']} | {m['drop']:.5f} | {live_decl:+.5f} | {g0 - g1:+.5f} | "
                  f"{g0:+.5f} -> {g1:+.5f} | {(g0 - g1) / m['drop']:.2f} |")
        a = np.array(rows)
        split[arm] = a
        print(f"| {arm} | mean | | {a[:, 0].mean():.5f} | {a[:, 1].mean():+.5f} | {a[:, 2].mean():+.5f} | "
              f"{a[:, 3].mean():+.5f} -> {a[:, 4].mean():+.5f} | {a[:, 2].sum() / a[:, 0].sum():.2f} |")
    CACHE["lead"], CACHE["dec"], CACHE["split2d"] = lead, dec, split
    OUT["section2"] = {"lead": {k: np.array(v).tolist() for k, v in lead.items()},
                       "decomposition": {k: v.tolist() for k, v in dec.items()},
                       "drop_split": {k: v.tolist() for k, v in split.items()}}


# ---------------------------------------------------------------- 3. the effective angular step
def implied_rho(arm: str, s: int) -> tuple[np.ndarray, np.ndarray]:
    """Per epoch e = 2..40 and hidden layer: the update RMS rho that carries the logged |W(e-1)| to |W(e)| under
    |W_t+1|^2 = (1 - lr_t wd_t)^2 |W_t|^2 + lr_t^2 D rho^2 with rho constant within the epoch, and the share of
    |W(e)|^2 the noise term makes (the conditioning). Index 0 (epoch 1) is NaN: the initial norm is not logged."""
    key = ("rho", arm, s)
    if key in CACHE:
        return CACHE[key]
    n = C(arm, s)["norms"]  # (40, 5), epoch ends
    lr, wd = lr_steps(), wd_steps(arm, "hidden")
    rho = np.full((EPOCHS, 5), np.nan)
    share = np.full((EPOCHS, 5), np.nan)
    for e in range(2, EPOCHS + 1):
        sl = slice((e - 1) * SPE, e * SPE)
        la = 2.0 * np.log1p(-lr[sl] * wd[sl])  # log a_t
        suffix = np.exp(np.cumsum(la[::-1])[::-1] - la)  # prod_{s > t} a_s
        P = math.exp(la.sum())
        S = (lr[sl] ** 2 * suffix).sum()  # times D below
        n0, n1 = n[e - 2] ** 2, n[e - 1] ** 2
        r2 = (n1 - P * n0) / (S * D_SIZE)
        rho[e - 1] = np.sqrt(np.clip(r2, 0.0, None))
        share[e - 1] = S * D_SIZE * np.clip(r2, 0.0, None) / n1
    CACHE[key] = (rho, share)
    return rho, share


def eta_proxy(arm: str, s: int, e: int, rho: np.ndarray | float = 1.0) -> np.ndarray:
    """lr sqrt(D) rho / |W| of the five hidden matrices at epoch e's end (logged live norm, lr of the last step)."""
    c = C(arm, s)
    return c["lr"][e - 1] * np.sqrt(D_SIZE) * rho / c["norms"][e - 1]


def adam_rms(d: Path) -> np.ndarray:
    """RMS of m_hat / (sqrt(v_hat) + eps) per weight matrix (WEIGHTS order) in the AdamW state of last.pt; the six
    weight matrices are the optimizer's parameters 0-5 in every arm (the split groups keep the parameter order)."""
    key = ("adam", str(d))
    if key not in CACHE:
        sv = torch.load(d3._guard(d / "checkpoints/last.pt"), map_location="cpu", weights_only=True)
        groups = sv["optimizer"]["param_groups"]
        weight_params = sorted(p for g in groups if g["weight_decay"] > 0 or g.get("decay_group") in ("hidden", "output")
                               for p in g["params"])
        if weight_params != list(range(6)):
            raise CheckFailed(f"{d}: decayed parameters {weight_params}, not 0-5")
        st, pg = sv["optimizer"]["state"], groups[0]
        b1, b2 = pg["betas"]
        row = []
        for i in range(6):
            t = float(st[i]["step"])
            mh = st[i]["exp_avg"].double() / (1 - b1 ** t)
            vh = st[i]["exp_avg_sq"].double() / (1 - b2 ** t)
            row.append(float((mh / (vh.sqrt() + pg["eps"])).pow(2).mean().sqrt()))
        CACHE[key] = np.array(row)
        del sv
    return CACHE[key]


def angle(a: torch.Tensor, b: torch.Tensor) -> float:
    return d3.angle(a, b)


def section3(diag: bool) -> None:
    print("\n3. The effective angular step per update (post hoc; a proxy from the logged live norms and the schedule)")
    print("\n3a. Hidden and output weight norms (live weights, epoch ends; mean over seeds)")
    eps = (1, 5, 10, 15, 20, 22, 25, 27, 30, 33, 35, 38, 40)
    print("| arm | layer | " + " | ".join(str(e) for e in eps) + " |")
    print("|---|---|" + "---|" * len(eps))
    for arm in ARMS:
        Cs = [C(arm, s) for s in SEEDS]
        for L in range(5):
            print(f"| {arm} | L{L + 1} | " + " | ".join(f"{np.mean([c['norms'][e - 1, L] for c in Cs]):.1f}"
                                                       for e in eps) + " |")
        print(f"| {arm} | out | " + " | ".join(f"{np.mean([c['weight_norm_out'][e - 1] for c in Cs]):.3f}"
                                              for e in eps) + " |")

    print(f"\n3b. Implied update RMS rho per epoch (the norm recursion solved between consecutive logged norms with the "
          f"exact per-step lr and decay; mean over seeds); in brackets where the noise term lr^2 D rho^2 summed over "
          f"the epoch is below {NOISE_MIN:.0%} of |W|^2 (ill-conditioned: a 1% error in the recursion moves rho^2 by "
          f"more than 5%)")
    eps_b = (2, 3, 5, 10, 15, 20, 22, 25, 27, 30, 33, 35, 38, 40)
    print("| arm | layer | " + " | ".join(str(e) for e in eps_b) + " |")
    print("|---|---|" + "---|" * len(eps_b))
    RHO = {}
    for arm in ARMS:
        rr = [implied_rho(arm, s) for s in SEEDS]
        rho = np.mean([r[0] for r in rr], axis=0)
        sh = np.mean([r[1] for r in rr], axis=0)
        RHO[arm] = (rho, sh)
        for L in range(5):
            cells = []
            for e in eps_b:
                v, w = rho[e - 1, L], sh[e - 1, L]
                cells.append(f"{v:.3f}" if w >= NOISE_MIN else f"[{v:.3f}]")
            print(f"| {arm} | L{L + 1} | " + " | ".join(cells) + " |")
    # a per-arm constant rho: mean over the well-conditioned epochs 5-20 (every arm's noise share is checked)
    rho_c = {}
    for arm in ARMS:
        rows = []
        for s in SEEDS:
            r, sh = implied_rho(arm, s)
            sel = slice(4, 20)
            if np.any(sh[sel, 1:4] < NOISE_MIN):
                log(f"{arm} s{s}: a noise share below {NOISE_MIN} in epochs 5-20")
            rows.append(np.nanmean(r[sel], axis=0))
        rho_c[arm] = np.mean(rows, axis=0)
    print("   Per-arm constant rho (mean of the implied rho over epochs 5-20 and seeds), L1-L5: " + "; ".join(
        f"{arm} " + " ".join(f"{v:.3f}" for v in rho_c[arm]) for arm in ARMS))
    print("   The same over the control's, L1-L5: " + "; ".join(
        f"{arm} " + " ".join(f"{v:.2f}" for v in rho_c[arm] / rho_c[CONTROL]) for arm in ARMS))
    for arm in ARMS:
        rho, sh = RHO[arm]
        ok = (sh[:, 1:4] >= NOISE_MIN).all(axis=1)
        last = 1
        while last < EPOCHS and ok[last]:  # epochs 2, 3, ... while all of L2-L4 are well-conditioned
            last += 1
        vals = rho[1:last, 1:4]
        later = rho[last:, 1:4]
        print(f"   {arm}: implied rho of L2-L4 over epochs 2-{last} (well-conditioned): {vals.min():.3f}-{vals.max():.3f}; "
              f"over epochs 10-{last}: {rho[9:last, 1:4].min():.3f}-{rho[9:last, 1:4].max():.3f}"
              + (f"; later epochs (ill-conditioned) {later.min():.3f}-{later.max():.3f}" if later.size else ""))
    CACHE["rho_c"] = rho_c

    print("\n3c. AdamW at the final step (checkpoints/last.pt): RMS of m_hat / (sqrt(v_hat) + eps) per weight matrix "
          "(L1-L5, out), mean over seeds, and its ratio to the control's (white-noise gradients give 0.229 rho); beside "
          "it the ratio of the constant implied rho (3b, epochs 5-20) to the control's, an estimate from other epochs "
          "and another quantity")
    ref = np.mean([adam_rms(run_dir(CONTROL, s)) for s in SEEDS], axis=0)
    adam = {}
    for arm in ARMS:
        a = np.mean([adam_rms(run_dir(arm, s)) for s in SEEDS], axis=0)
        adam[arm] = a
        print(f"   {arm}: " + " ".join(f"{v:.3f}" for v in a) + "; / control " + " ".join(f"{v:.2f}" for v in a / ref)
              + "; implied rho / control (L1-L5) " + " ".join(f"{v:.2f}" for v in rho_c[arm] / rho_c[CONTROL]))

    if diag:
        log("section 3d: reading E028 seed 7's diagnostics.jsonl")
        dg = d3.read_diagnostics()
        re_ = dg["rho_epoch"]  # (120, 6)
        lr120 = lr_steps(120)
        frac = np.array([lr120[e * SPE - 1] / LR0 for e in range(1, 121)])
        band = (frac >= 0.03) & (frac <= 0.50)
        print("\n3d. E028 seed 7 (120 epochs, wd 2e-2): measured update RMS rho = RMS(g / sqrt(v_hat)) per epoch "
              "(diagnostics.jsonl), L1-L5")
        for e in (2, 5, 10, 20, 30, 40, 60, 80, 90, 100, 110, 120):
            print(f"   epoch {e} (lr/peak {frac[e - 1]:.3f}): " + " ".join(f"{v:.3f}" for v in re_[e - 1][:5]))
        lo, hi = re_[9:, 1:4].min(0), re_[9:, 1:4].max(0)
        blo, bhi = re_[band][:, 1:4].min(0), re_[band][:, 1:4].max(0)
        print("   range over epochs 10-120, L2 L3 L4: " + " ".join(f"{a:.3f}-{b:.3f}" for a, b in zip(lo, hi))
              + f"; over the epochs with lr/peak 0.03-0.50 (where the screen's peaks lie; epochs "
              f"{np.flatnonzero(band)[0] + 1}-{np.flatnonzero(band)[-1] + 1}): "
              + " ".join(f"{a:.3f}-{b:.3f} ({(b - a) / ((a + b) / 2):.0%})" for a, b in zip(blo, bhi)))
        OUT["e028s7_rho_band"] = [blo.tolist(), bhi.tolist()]

    print("\n3e. The step at the peaks: eta L2-L4 (mean of the three layers; rad per update) at the EMA-1 peak, the "
          "EMA-5 peak and the live peak, (i) proxy rho = 1, (ii) with the arm's constant implied rho (3b); lr/peak "
          "there")
    print("| arm | seed | EMA-1 peak: epoch, lr/peak, eta (i), eta (ii) | EMA-5 peak: epoch, eta (i) | live peak: epoch, "
          "lr/peak, eta (i), eta (ii) |")
    print("|---|---|---|---|---|")
    PK = {}
    for arm in ARMS:
        rows = []
        for s in SEEDS:
            m = CACHE["M"][(arm, s)]
            e1, e5, el = m["kept_epoch"], m["kept5_epoch"], m["live_epoch"]
            r = {"e1": e1, "lr1": lr_epoch_end(e1) / LR0, "eta1": eta_proxy(arm, s, e1)[1:4].mean(),
                 "eta1c": eta_proxy(arm, s, e1, rho_c[arm])[1:4].mean(), "e5": e5,
                 "eta5": eta_proxy(arm, s, e5)[1:4].mean(), "el": el, "lrl": lr_epoch_end(el) / LR0,
                 "etal": eta_proxy(arm, s, el)[1:4].mean(), "etalc": eta_proxy(arm, s, el, rho_c[arm])[1:4].mean()}
            rows.append(r)
            print(f"| {arm} | {s} | {e1}, {r['lr1']:.3f}, {r['eta1']:.5f}, {r['eta1c']:.5f} | {e5}, {r['eta5']:.5f} | "
                  f"{el}, {r['lrl']:.3f}, {r['etal']:.5f}, {r['etalc']:.5f} |")
        PK[arm] = rows
    print("\n   Means ± SD and ratios to the control")
    print("| arm | EMA-1 peak lr/peak | eta (i) | eta (ii) | ratio to control: lr, eta (i), eta (ii) | live peak lr/peak "
          "| eta (i) | eta (ii) | ratio to control: lr, eta (i), eta (ii) |")
    print("|---|---|---|---|---|---|---|---|---|")
    g = lambda arm, k: [r[k] for r in PK[arm]]  # noqa: E731
    for arm in ARMS:
        rc = lambda k: np.mean(g(arm, k)) / np.mean(g(CONTROL, k))  # noqa: E731
        print(f"| {arm} | {fm(g(arm, 'lr1'), '.3f')} | {fm(g(arm, 'eta1'), '.5f')} | {fm(g(arm, 'eta1c'), '.5f')} | "
              f"{rc('lr1'):.2f}, {rc('eta1'):.2f}, {rc('eta1c'):.2f} | {fm(g(arm, 'lrl'), '.3f')} | "
              f"{fm(g(arm, 'etal'), '.5f')} | {fm(g(arm, 'etalc'), '.5f')} | {rc('lrl'):.2f}, {rc('etal'):.2f}, "
              f"{rc('etalc'):.2f} |")
    for k, lab in (("lr1", "lr at the EMA-1 peak"), ("eta1", "eta (i) at the EMA-1 peak"),
                   ("eta1c", "eta (ii) at the EMA-1 peak"), ("lrl", "lr at the live peak"),
                   ("etal", "eta (i) at the live peak"), ("etalc", "eta (ii) at the live peak")):
        means = np.array([np.mean(g(arm, k)) for arm in ARMS])
        print(f"   {lab}: across the five arms' means, max/min {means.max() / means.min():.2f}, coefficient of "
              f"variation {means.std(ddof=1) / means.mean():.2f}")
    CACHE["PK"] = PK

    print("\n3f. The angle (degrees) each weight matrix turns, from the kept EMA-1 (ema1_best) and from the live peak "
          "(best) to the final weights (last); mean over seeds; with the lr integral over the span")
    print("| arm | from (epoch) | L1 | L2 | L3 | L4 | L5 | out | lr integral |")
    print("|---|---|---|---|---|---|---|---|---|")
    ANG = {}
    for arm in ARMS:
        per = {"ema1_best": [], "best": []}
        ep = {"ema1_best": [], "best": []}
        for s in SEEDS:
            W = {k: torch.load(d3._guard(run_dir(arm, s) / "checkpoints" / f"{k}.pt"), map_location="cpu",
                               weights_only=True) for k in ("ema1_best", "best", "last")}
            for a in ("ema1_best", "best"):
                per[a].append([angle(W[a]["model"][w], W["last"]["model"][w]) for w in WEIGHTS])
                ep[a].append(d3.ckpt_epoch(W[a]))
            del W
        for a in ("ema1_best", "best"):
            ang = np.mean(per[a], axis=0)
            ANG[(arm, a)] = np.array(per[a])
            lri = np.mean([float(lr_steps()[e * SPE:].sum()) for e in ep[a]])
            print(f"| {arm} | {a} ({np.mean(ep[a]):.1f}) | " + " | ".join(f"{v:.2f}" for v in ang) + f" | {lri:.2f} |")
    CACHE["ANG"] = ANG

    print("\n3g. The decline against what follows the EMA-1 peak (per run): auc_ema1_drop at 40, the lr integral after "
          "the peak (share of the schedule's), the L2-L4 angle from the kept EMA-1 to the final weights (3f), and "
          "the drop per unit of each")
    print("| arm | seed | drop | lr integral left | L2-L4 angle (deg) | drop / lr left | drop / angle (per deg) |")
    print("|---|---|---|---|---|---|---|")
    for arm in ARMS:
        rows = []
        for i, s in enumerate(SEEDS):
            m = CACHE["M"][(arm, s)]
            left = lr_left(m["kept_epoch"])
            ang = ANG[(arm, "ema1_best")][i, 1:4].mean()
            rows.append((m["drop"], left, ang, m["drop"] / left, m["drop"] / ang))
            print(f"| {arm} | {s} | {m['drop']:.5f} | {left:.4f} | {ang:.2f} | {m['drop'] / left:.4f} | "
                  f"{m['drop'] / ang:.6f} |")
        a = np.array(rows)
        print(f"| {arm} | mean | {a[:, 0].mean():.5f} | {a[:, 1].mean():.4f} | {a[:, 2].mean():.2f} | "
              f"{a[:, 3].mean():.4f} | {a[:, 4].mean():.6f} |")
    OUT["section3"] = {"rho_const": {k: v.tolist() for k, v in rho_c.items()},
                       "adam_rms": {k: v.tolist() for k, v in adam.items()},
                       "peaks": {k: [{kk: float(vv) for kk, vv in r.items()} for r in v] for k, v in PK.items()},
                       "angles": {f"{k[0]}:{k[1]}": v.tolist() for k, v in ANG.items()}}


# ---------------------------------------------------------------- 4. checkpoints
def layer_stats(sd: dict) -> dict:
    g = [sd[f"blocks.{i}.norm.weight"].double() for i in range(5)]
    return {"norm": [float(sd[f"blocks.{i}.linear.weight"].double().norm()) for i in range(5)],
            "out": float(sd["out.weight"].double().norm()), "gain": [float(x.abs().mean()) for x in g],
            "off": [float((x.abs() < GAIN_OFF).double().mean()) for x in g],
            "outscale": float((g[4] * sd["out.weight"].double().reshape(-1)).norm())}


def dead_shares(m) -> list[float]:
    Xv, _ = d3.val_data()
    with torch.no_grad():
        _, pre = preactivations(m, torch.from_numpy(Xv[:PROBE_ROWS]), keep=True)
    return [float((z.amax(dim=0) < DEAD).double().mean()) for z in pre]


def checkpoint_measures(arm: str, s: int, stem: str) -> dict:
    key = ("cm", arm, s, stem)
    if key in CACHE:
        return CACHE[key]
    d = run_dir(arm, s)
    m, saved = d3.load_ckpt(d, stem)
    Xv, yv = d3.val_data()
    Xt, yt = d3.train_subset()
    zv, zt = d3.logits(m, Xv), d3.logits(m, Xt)
    rc = d3.recalibrated(yv, zv)
    r = {"epoch": d3.ckpt_epoch(saved), "val_auc": roc_auc(yv, zv), "val_bce": d3.bce(yv, zv), "iso": rc["iso"],
         "platt": rc["platt"], "slope": rc["slope"], "logit_sd": float(zv.std()), "train_bce": d3.bce(yt, zt),
         "train_auc": roc_auc(yt, zt), **layer_stats(saved["model"])}
    r["gap"] = r["val_bce"] - r["train_bce"]
    r["auc_gap"] = r["train_auc"] - r["val_auc"]
    c, sm = C(arm, s), CACHE["M"][(arm, s)]["summary"]
    if stem == "ema1_best":
        r["logged_auc"], r["logged_bce"] = sm["ema"]["best"]["ema1"]["auc"], sm["ema"]["best"]["ema1"]["loss"]
        r["nbt"] = sorted({int(saved["model"][f"blocks.{i}.norm.num_batches_tracked"]) for i in range(5)})
        r["dead"] = dead_shares(m)
    elif stem == "ema5_best":
        r["logged_auc"], r["logged_bce"] = sm["ema"]["best"]["ema5"]["auc"], sm["ema"]["best"]["ema5"]["loss"]
    elif stem == "best":
        r["logged_auc"], r["logged_bce"] = c["auc"][r["epoch"] - 1], c["loss"][r["epoch"] - 1]
    else:
        r["logged_auc"], r["logged_bce"] = read_json(d / "eval/val.json")["auc"], c["loss"][-1]
        if abs(r["logged_auc"] - c["auc"][-1]) > 1e-12:
            raise CheckFailed(f"{rid(arm, s)}: eval/val.json and the epoch-40 val record differ")
        r["dead"] = dead_shares(m)
    if stem in ("ema1_best", "last"):
        CACHE[("z", arm, s, stem)] = zv.astype(np.float32)
    CACHE[key] = r
    return r


def stored_stats_check(arm: str, s: int) -> dict:
    """ema1_best.pt's stored BatchNorm statistics against a re-estimation on the same rows (CPU), and on fresh rows."""
    key = ("bncheck", arm, s)
    if key in CACHE:
        return CACHE[key]
    m, _ = d3.load_ckpt(run_dir(arm, s), "ema1_best")
    stored = d3.bn_buffers(m)
    Xv, yv = d3.val_data()
    m2 = copy.deepcopy(m)
    d3.reestimate(m2, d3.bn_rows("orig"))
    again = d3.bn_buffers(m2)
    rel = max(float(((a - b).abs() / (b.abs() + 1e-6)).max()) for a, b in zip(again, stored))
    auc_orig = roc_auc(yv, d3.logits(m2, Xv))
    m3 = copy.deepcopy(m)
    d3.reestimate(m3, d3.bn_rows("A"))
    auc_a = roc_auc(yv, d3.logits(m3, Xv))
    CACHE[key] = {"rel": rel, "auc_orig": auc_orig, "auc_A": auc_a}
    return CACHE[key]


def section4() -> None:
    print("\n4. Checkpoints (CPU, eval mode, each checkpoint's stored BatchNorm statistics; validation 500,000 rows; "
          "training 500,000 rows of default_rng(20261213)); iso / Platt: val BCE after recalibration fitted on one half "
          "of the validation rows and applied to the other (two folds); slope: the Platt slope on all rows")
    worst = 0.0
    for arm in ARMS:
        print(f"\n4a. {ARMS[arm][1]}")
        print("| seed | checkpoint | epoch | val AUC | CPU - logged | val BCE | iso BCE | Platt BCE | Platt slope | "
              "logit SD | train BCE | train AUC | gap val - train BCE | gap train - val AUC |")
        print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for stem in STEMS:
            rows = []
            for s in SEEDS:
                log(f"section 4: {arm} s{s} {stem}")
                r = checkpoint_measures(arm, s, stem)
                worst = max(worst, abs(r["val_auc"] - r["logged_auc"]))
                rows.append(r)
                print(f"| {s} | {stem} | {r['epoch']} | {r['val_auc']:.5f} | {r['val_auc'] - r['logged_auc']:+.1e} | "
                      f"{r['val_bce']:.5f} | {r['iso']:.5f} | {r['platt']:.5f} | {r['slope']:.3f} | {r['logit_sd']:.3f} | "
                      f"{r['train_bce']:.5f} | {r['train_auc']:.5f} | {r['gap']:+.5f} | {r['auc_gap']:+.5f} |")
            g = lambda k: [r[k] for r in rows]  # noqa: E731
            print(f"| mean | {stem} | {np.mean(g('epoch')):.1f} | {np.mean(g('val_auc')):.5f} | | "
                  f"{np.mean(g('val_bce')):.5f} | {np.mean(g('iso')):.5f} | {np.mean(g('platt')):.5f} | "
                  f"{np.mean(g('slope')):.3f} | {np.mean(g('logit_sd')):.3f} | {np.mean(g('train_bce')):.5f} | "
                  f"{np.mean(g('train_auc')):.5f} | {np.mean(g('gap')):+.5f} | {np.mean(g('auc_gap')):+.5f} |")
    print(f"\n   Check: the CPU val AUC of every checkpoint against its logged value (summary.json ema.best for the EMAs, "
          f"the val record of its epoch for best, eval/val.json for last): largest |difference| {worst:.1e}")
    OUT["cpu_vs_logged"] = worst
    print("\n4b. ema1_best.pt's BatchNorm statistics: num_batches_tracked (256 = 262,144 rows / 1,024: re-estimated; a "
          "live network's is its step count), and the statistics re-estimated again on the CPU on the same rows "
          "(largest relative difference of running_mean and running_var) with the val AUC they give")
    rels, dauc = [], []
    for arm in ARMS:
        for s in SEEDS:
            r = checkpoint_measures(arm, s, "ema1_best")
            b = stored_stats_check(arm, s)
            rels.append(b["rel"])
            dauc.append(b["auc_orig"] - r["val_auc"])
            print(f"   {arm} s{s}: num_batches_tracked {r['nbt']}; re-estimated / stored: largest relative difference "
                  f"{b['rel']:.1e}, val AUC change {b['auc_orig'] - r['val_auc']:+.1e}")
    print(f"   all 15: largest relative difference {max(rels):.1e}; val AUC change {min(dauc):+.1e} to {max(dauc):+.1e}")

    print("\n4c. The val BCE rise to the final weights, split: ranking (rise of the held-out isotonic BCE) and "
          "calibration (the rest)")
    print("| arm | from | seed | val AUC change | val BCE rise | ranking part | calibration part | calibration share | "
          "Platt slope from -> to | logit SD from -> to | gap from -> to |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    dec = {}
    for arm in ARMS:
        for frm in ("ema1_best", "best"):
            rows = []
            for s in SEEDS:
                a, b = checkpoint_measures(arm, s, frm), checkpoint_measures(arm, s, "last")
                dv, di = b["val_bce"] - a["val_bce"], b["iso"] - a["iso"]
                rows.append((b["val_auc"] - a["val_auc"], dv, di, dv - di, a["slope"], b["slope"], a["logit_sd"],
                             b["logit_sd"], a["gap"], b["gap"]))
                print(f"| {arm} | {frm} | {s} | {rows[-1][0]:+.5f} | {dv:+.5f} | {di:+.5f} | {dv - di:+.5f} | "
                      f"{(dv - di) / dv:.2f} | {a['slope']:.3f} -> {b['slope']:.3f} | {a['logit_sd']:.3f} -> "
                      f"{b['logit_sd']:.3f} | {a['gap']:+.4f} -> {b['gap']:+.4f} |")
            A = np.array(rows)
            dec[(arm, frm)] = A
            print(f"| {arm} | {frm} | mean | {A[:, 0].mean():+.5f} | {A[:, 1].mean():+.5f} | {A[:, 2].mean():+.5f} | "
                  f"{A[:, 3].mean():+.5f} | {A[:, 3].sum() / A[:, 1].sum():.2f} | {A[:, 4].mean():.3f} -> "
                  f"{A[:, 5].mean():.3f} | {A[:, 6].mean():.3f} -> {A[:, 7].mean():.3f} | {A[:, 8].mean():+.4f} -> "
                  f"{A[:, 9].mean():+.4f} |")
    CACHE["dec4"] = dec

    print("\n4d. Per layer at the kept EMA-1 and the final weights (mean over seeds): |W| L1-L5, |w_out|, mean |gain| "
          "L1-L5, share of gains below 1e-3 L1-L5, output scale |gain_5 x w_out|")
    print("| arm | checkpoint | epoch | |W| L1-L5 | |w_out| | mean |gain| L1-L5 | gain-off share L1-L5 | output scale |")
    print("|---|---|---|---|---|---|---|---|")
    for arm in ARMS:
        for stem in ("ema1_best", "best", "last"):
            rows = [checkpoint_measures(arm, s, stem) for s in SEEDS]
            mn = lambda k: np.mean([r[k] for r in rows], axis=0)  # noqa: E731
            print(f"| {arm} | {stem} | {np.mean([r['epoch'] for r in rows]):.1f} | "
                  + " ".join(f"{v:.2f}" for v in mn("norm")) + f" | {mn('out'):.3f} | "
                  + " ".join(f"{v:.3f}" for v in mn("gain")) + " | " + " ".join(f"{v:.3f}" for v in mn("off"))
                  + f" | {mn('outscale'):.3f} |")
        ratio = [np.array(checkpoint_measures(arm, s, "last")["norm"]) / np.array(
            checkpoint_measures(arm, s, "ema1_best")["norm"]) for s in SEEDS]
        osr = [checkpoint_measures(arm, s, "last")["outscale"] / checkpoint_measures(arm, s, "ema1_best")["outscale"]
               for s in SEEDS]
        print(f"   {arm}: |W| last / kept EMA-1, L1-L5 " + " ".join(f"{v:.3f}" for v in np.mean(ratio, 0))
              + f"; output scale last / kept EMA-1 {fm(osr, '.3f')}")
    print("   The EMA's norm against the live norm logged at the same epoch (ema1_best |W| / weight_norm at its epoch), "
          "L1-L5, mean over seeds: " + "; ".join(
              f"{arm} " + " ".join(f"{v:.3f}" for v in np.mean([np.array(checkpoint_measures(arm, s, 'ema1_best')['norm'])
                                                                 / C(arm, s)['norms'][checkpoint_measures(arm, s, 'ema1_best')['epoch'] - 1]
                                                                 for s in SEEDS], 0)) for arm in ARMS))
    OUT["section4"] = {f"{a}:{s}:{k}": {kk: vv for kk, vv in CACHE[("cm", a, s, k)].items()}
                       for a in ARMS for s in SEEDS for k in STEMS if ("cm", a, s, k) in CACHE}
    OUT["section4_decomposition"] = {f"{a}:{f}": v.tolist() for (a, f), v in dec.items()}


# ---------------------------------------------------------------- 5. seed 1 of E036 and E037
def section5() -> None:
    print("\n5. Seed 1 of E036 and E037")
    M = CACHE["M"]
    print("\n5a. Per seed: kept EMA-1, best live, and the live val AUC by epoch; s1 - mean(s2, s3) in the last row "
          "of each arm")
    eps = (1, 2, 3, 5, 10, 15, 20, 25, 30, 35, 38, 40)
    print("| arm | seed | kept EMA-1 | best live | " + " | ".join(f"live {e}" for e in eps) + " |")
    print("|---|---|---|---|" + "---|" * len(eps))
    gaps = {}
    for arm in ARMS:
        vals = {}
        for s in SEEDS:
            c, m = C(arm, s), M[(arm, s)]
            vals[s] = [m["kept"], m["live_best"]] + [c["auc"][e - 1] for e in eps]
            print(f"| {arm} | {s} | " + " | ".join(f"{v:.5f}" for v in vals[s]) + " |")
        diff = np.array(vals[1]) - (np.array(vals[2]) + np.array(vals[3])) / 2
        gaps[arm] = diff
        print(f"| {arm} | s1 - (s2+s3)/2 | " + " | ".join(f"{v:+.5f}" for v in diff) + " |")
    print("\n5b. Per seed: running training BCE and EMA-1 val AUC by epoch")
    eps2 = (1, 5, 10, 20, 30, 35, 40)
    print("| arm | seed | " + " | ".join(f"train {e}" for e in eps2) + " | " + " | ".join(f"EMA-1 {e}" for e in eps2) + " |")
    print("|---|---|" + "---|" * (2 * len(eps2)))
    for arm in ARMS:
        for s in SEEDS:
            c = C(arm, s)
            print(f"| {arm} | {s} | " + " | ".join(f"{c['train'][e - 1]:.4f}" for e in eps2) + " | "
                  + " | ".join(f"{c['auc_ema1'][e - 1]:.5f}" for e in eps2) + " |")
    print("\n5c. Per seed at the kept EMA-1 (ema1_best): units switched off by a BatchNorm gain below 1e-3 and dead "
          "units (largest SiLU input below -10 on the first 20,000 validation rows), share per hidden layer L1-L5; the "
          "same at the final weights; the units left on (512 x (1 - gain-off share)) summed over the five layers")
    print("| arm | seed | gain-off L1-L5 (kept) | dead L1-L5 (kept) | gain-off L1-L5 (last) | dead L1-L5 (last) | "
          "units on, kept / last |")
    print("|---|---|---|---|---|---|---|")
    ON = {}
    for arm in ARMS:
        for s in SEEDS:
            k, l_ = checkpoint_measures(arm, s, "ema1_best"), checkpoint_measures(arm, s, "last")
            on_k = sum(512 * (1 - x) for x in k["off"])
            on_l = sum(512 * (1 - x) for x in l_["off"])
            ON[(arm, s)] = (on_k, on_l, k["off"], l_["off"])
            print(f"| {arm} | {s} | " + " ".join(f"{v:.3f}" for v in k["off"]) + " | "
                  + " ".join(f"{v:.3f}" for v in k["dead"]) + " | " + " ".join(f"{v:.3f}" for v in l_["off"]) + " | "
                  + " ".join(f"{v:.3f}" for v in l_["dead"]) + f" | {on_k:.0f} / {on_l:.0f} |")
    xs = [ON[(a, s)][0] for a in ARMS for s in SEEDS]
    ys = [M[(a, s)]["kept"] for a in ARMS for s in SEEDS]
    print("   Kept EMA-1 val AUC against the units left on at the kept EMA-1, within the 8e-2-hidden arms (E036, E037; "
          "6 runs): Pearson r = "
          f"{np.corrcoef([ON[(a, s)][0] for a in ('E036', 'E037') for s in SEEDS], [M[(a, s)]['kept'] for a in ('E036', 'E037') for s in SEEDS])[0, 1]:+.2f}"
          f"; over all 15 runs r = {np.corrcoef(xs, ys)[0, 1]:+.2f}")
    print("\n5d. Per seed: hidden norms (logged, L1-L5) at epochs 1, 5, 10, 20, 35, 40")
    for arm in ("E036", "E037", "E035", "E038"):
        for s in SEEDS:
            c = C(arm, s)
            print(f"   {arm} s{s}: " + "; ".join(f"{e}: " + " ".join(f"{v:.1f}" for v in c['norms'][e - 1])
                                               for e in (1, 5, 10, 20, 35, 40)))
    print("\n5e. The kept EMA-1 re-read with BatchNorm statistics re-estimated on 262,144 fresh training rows (draw A, "
          "default_rng(20261221), outside the original rows), against its logged readout")
    for arm in ARMS:
        cells = []
        for s in SEEDS:
            b, r = stored_stats_check(arm, s), checkpoint_measures(arm, s, "ema1_best")
            cells.append(f"s{s} {b['auc_A']:.5f} ({b['auc_A'] - r['logged_auc']:+.5f})")
        print(f"   {arm}: " + "; ".join(cells))
    print("\n5f. Descriptive only (the rule stands as written, on seeds 1-3): the rule's numbers on seeds 2-3 alone")
    ST2 = {arm: stats_of([M[(arm, s)] for s in (2, 3)]) for arm in ARMS}
    inf2 = control_informative(ST2[CONTROL])
    for arm in ARM_KEYS:
        v, info = rule(ST2[arm], ST2[CONTROL], inf2)
        print(f"   {arm}: drop {info['drop_diff']:+.5f} (2 x s {2 * info['s']:.5f}), kept EMA-1 "
              f"{info['kept_diff']:+.5f} (1 x s' {info['s_prime']:.5f}) -> would read {v}")
    for arm in ("E036", "E037"):
        v1 = rule(stats_of([M[(arm, s)] for s in SEEDS]), stats_of([M[(CONTROL, s)] for s in SEEDS]), True)[1]
        need = v1["kept_diff"]
        print(f"   {arm}: with seeds 1-3 the kept EMA-1 is {need:+.5f} against the control; with seed 1 replaced by the "
              f"mean of seeds 2-3 it would be "
              f"{np.mean([M[(arm, 2)]['kept'], M[(arm, 3)]['kept']]) - np.mean([M[(CONTROL, s)]['kept'] for s in SEEDS]):+.5f}")
    CACHE["ON"], CACHE["gaps5"] = ON, gaps
    OUT["section5"] = {"s1_minus_s23": {k: v.tolist() for k, v in gaps.items()},
                       "units_on": {f"{a}:{s}": [v[0], v[1]] for (a, s), v in ON.items()}}


# ---------------------------------------------------------------- 6. fidelity
def slope_before(v: np.ndarray, peak_idx: int, k: int) -> float:
    """Mean rise per epoch over the k epochs before the peak (NaN if the peak comes earlier than k + 1)."""
    if peak_idx - k < 0:
        return float("nan")
    return float((v[peak_idx] - v[peak_idx - k]) / k)


def section6() -> None:
    print("\n6. Fidelity: how the curves approach their peaks (val records)")
    print("   slope = mean rise per epoch over the k epochs before the peak; per 2.5% of the schedule = per epoch of a "
          "40-epoch run, per 3 epochs of a 120-epoch run")
    print("| set | runs | length | decay | EMA-1 peak (epoch) | EMA-1 slope k=3, k=5 (per 2.5%) | live peak (epoch) | "
          "live slope k=3, k=5 (per 2.5%) | live AUC 10% of the schedule before its peak |")
    print("|---|---|---|---|---|---|---|---|---|")
    sets = [(arm, [run_dir(arm, s) for s in SEEDS], EPOCHS, ARMS[arm][2], ARMS[arm][3], True) for arm in ARMS]
    for name, (pre, seeds, length, wd) in CONTEXT.items():
        sets.append((name, [ROOT / f"{pre}-s{s}" for s in seeds], length, wd, wd, name in ("E028", "E029")))
    res = {}
    for name, dirs, length, wdh, wdo, ema_ok in sets:
        per = []
        f = 3 if length == 120 else 1
        for d in dirs:
            c = curves_of(d)
            il = first_max(c["auc"])
            r = {"live": c["auc"][il], "el": il + 1, "l3": slope_before(c["auc"], il, 3 * f) * f,
                 "l5": slope_before(c["auc"], il, 5 * f) * f,
                 "l_before": c["auc"][il] - c["auc"][max(il - 4 * f, 0)]}
            if ema_ok:
                i1 = first_max(c["auc_ema1"])
                r.update({"ema": c["auc_ema1"][i1], "e1": i1 + 1, "s3": slope_before(c["auc_ema1"], i1, 3 * f) * f,
                          "s5": slope_before(c["auc_ema1"], i1, 5 * f) * f})
            per.append(r)
        res[name] = per
        g = lambda k: [r[k] for r in per]  # noqa: E731
        wd_lab = f"{wdh} / {wdo}" if wdh != wdo else f"{wdh}"
        ema_cell = (f"{fm(g('ema'))} ({fm(g('e1'), '.1f')}) | {np.mean(g('s3')):.5f}, {np.mean(g('s5')):.5f}"
                    if ema_ok else "- (I005: readouts with the live statistics) | -")
        print(f"| {name} | {len(dirs)} | {length} | {wd_lab} | {ema_cell} | {fm(g('live'))} ({fm(g('el'), '.1f')}) | "
              f"{np.mean(g('l3')):.5f}, {np.mean(g('l5')):.5f} | {np.mean(g('l_before')):+.5f} |")
    print("\n   Stronger decay minus 2e-2 at the same length (means over seeds; the 40-epoch beds C and D have no valid "
          "EMA readouts):")
    mean = lambda name, k: float(np.mean([r[k] for r in res[name]]))  # noqa: E731
    for a, b in (("E036", "E035"), ("E037", "E035"), ("bed C", "bed D"), ("E029", "E028")):
        cell = f"live peak {mean(a, 'live') - mean(b, 'live'):+.5f}"
        if "ema" in res[a][0] and "ema" in res[b][0]:
            cell += f", kept EMA-1 {mean(a, 'ema') - mean(b, 'ema'):+.5f}"
            cell += (f", kept EMA-1 minus live peak {mean(a, 'ema') - mean(a, 'live'):+.5f} against "
                     f"{mean(b, 'ema') - mean(b, 'live'):+.5f}")
        print(f"   {a} - {b}: {cell}")
    print("   The live curves of the 40-epoch arms over the last epochs (mean over seeds): " + "; ".join(
        f"{name} " + ", ".join(f"{e}: {np.mean([curves_of(d)['auc'][e - 1] for d in dirs]):.5f}" for e in (30, 33, 35, 36, 38, 40))
        for name, dirs, length, *_ in sets if length == 40))
    CACHE["s6"] = res
    OUT["section6"] = {k: v for k, v in res.items()}


# ---------------------------------------------------------------- 8. additions after the rigor review
CONTEXT120 = {  # read only, for section 8d (EMA readouts every epoch; E028 / E029 with re-estimated statistics)
    "E022": ("runs/i002-final/e436bf34ef", (4, 5, 6, 7, 8), "2e-2, no normalization"),
    "E028": (CONTEXT["E028"][0], CONTEXT["E028"][1], "2e-2, BatchNorm"),
    "E029": (CONTEXT["E029"][0], CONTEXT["E029"][1], "4e-2, BatchNorm"),
}


def welch(a, b) -> dict:
    """mean(a) - mean(b), Welch's 95% interval and two-sided p (sample variances, Welch-Satterthwaite df)."""
    from scipy import stats
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    va, vb = a.var(ddof=1) / a.size, b.var(ddof=1) / b.size
    se = math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (a.size - 1) + vb ** 2 / (b.size - 1))
    d = float(a.mean() - b.mean())
    q = float(stats.t.ppf(0.975, df))
    return {"diff": d, "lo": d - q * se, "hi": d + q * se, "p": float(2 * stats.t.sf(abs(d / se), df)), "df": df}


def paired(a, b) -> dict:
    """Paired by seed: mean of a_s - b_s, its 95% t interval and two-sided p (df = n - 1)."""
    from scipy import stats
    x = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    m, se = float(x.mean()), float(x.std(ddof=1) / math.sqrt(x.size))
    q = float(stats.t.ppf(0.975, x.size - 1))
    return {"diff": m, "lo": m - q * se, "hi": m + q * se, "p": float(2 * stats.t.sf(abs(m / se), x.size - 1)),
            "per_seed": x.tolist()}


def onset_row(d: Path) -> dict:
    """At the run's EMA-1 val AUC peak (first epoch with the highest value): the logged lr / peak lr, the running
    training BCE of that epoch (training mode, batch statistics, live weights), the lowest EMA-1 and live val BCE over
    the run, the first epoch whose running training BCE is at or below the lowest EMA-1 val BCE, and the share of the
    schedule's lr integral left after the peak (the run's lr schedule, lr and batch must be the control's)."""
    c = curves_of(d)
    e1 = c["auc_ema1"]
    if np.isnan(e1).any():
        raise CheckFailed(f"{d}: an epoch without an EMA-1 readout")
    cfg, ref = (load_yaml(d3._guard(p / "config.yaml")) for p in (d, run_dir(CONTROL, 1)))
    for keys in (("schedule", "lr"), ("optim", "lr"), ("train", "batch_size"), ("data", "protocol")):
        a, b = cfg, ref
        for k in keys:
            a, b = a[k], b[k]
        if a != b:
            raise CheckFailed(f"{d}: {'.'.join(keys)} differs from the control's ({a} against {b}); lr_left does not apply")
    n = int(len(c["epoch"]))
    if n != int(cfg["train"]["max_epochs"]):
        raise CheckFailed(f"{d}: {n} validation epochs against max_epochs {cfg['train']['max_epochs']}")
    i = first_max(e1)
    j1, jl = int(np.nanargmin(c["loss_ema1"])), int(np.nanargmin(c["loss"]))
    best_v = float(c["loss_ema1"][j1])
    below = np.flatnonzero(c["train"] <= best_v)
    return {"peak": i + 1, "lr": float(c["lr"][i] / LR0), "train": float(c["train"][i]),
            "best_ema1_bce": best_v, "best_ema1_bce_epoch": j1 + 1, "best_live_bce": float(c["loss"][jl]),
            "best_live_bce_epoch": jl + 1, "ema1_bce_at_peak": float(c["loss_ema1"][i]),
            "cross": int(below[0]) + 1 if below.size else None, "epochs": n, "lr_left": lr_left(i + 1, n)}


def section8() -> None:
    from scipy import stats
    print("\n8. Additions after the rigor review of 2026-12-18 (post hoc; validation and training records only)")
    M = CACHE["M"]
    v = lambda arm, k: [M[(arm, s)][k] for s in SEEDS]  # noqa: E731
    res: dict = {}

    print("\n8a. Arm minus control over seeds 1-3: Welch's 95% interval and two-sided p (sample SDs); for the kept "
          "EMA-1 also paired by seed (the arms of a seed share the initialization and the order of the training rows)")
    print("| arm | measure | arm - control | Welch 95% interval | p | df |")
    print("|---|---|---|---|---|---|")
    names = (("kept", "kept EMA-1 val AUC"), ("drop", "auc_ema1_drop at 40"), ("live_best", "best live val AUC"),
             ("live_final", "final-weights live val AUC"))
    for arm in ARM_KEYS:
        res[arm] = {}
        for k, lab in names:
            w = welch(v(arm, k), v(CONTROL, k))
            res[arm][k] = w
            print(f"| {arm} | {lab} | {w['diff']:+.5f} | [{w['lo']:+.5f}, {w['hi']:+.5f}] | {w['p']:.2g} | "
                  f"{w['df']:.1f} |")
    print("\n| arm | kept EMA-1, paired by seed: per-seed arm - control (s1, s2, s3) | mean | 95% interval (df 2) | p |")
    print("|---|---|---|---|---|")
    for arm in ARM_KEYS:
        pr = paired(v(arm, "kept"), v(CONTROL, "kept"))
        res[arm]["kept_paired"] = pr
        print(f"| {arm} | " + ", ".join(f"{x:+.5f}" for x in pr["per_seed"]) + f" | {pr['diff']:+.5f} | "
              f"[{pr['lo']:+.5f}, {pr['hi']:+.5f}] | {pr['p']:.2g} |")

    print("\n8b. Kept EMA-1 val AUC: does every seed of the arm lie below (or above) every control seed? Exact "
          "Mann-Whitney two-sided p beside it (3 against 3: 0.10 is the smallest possible)")
    ctl = v(CONTROL, "kept")
    for arm in ARM_KEYS:
        a = v(arm, "kept")
        below, above = max(a) < min(ctl), min(a) > max(ctl)
        mw = stats.mannwhitneyu(a, ctl, alternative="two-sided", method="exact")
        res[arm]["separation"] = {"all_below": below, "all_above": above, "mw_p": float(mw.pvalue)}
        print(f"   {arm}: seeds {', '.join(f'{x:.5f}' for x in a)} against control {', '.join(f'{x:.5f}' for x in ctl)}"
              f" -> every seed below every control seed: {'yes' if below else 'no'}; every seed above: "
              f"{'yes' if above else 'no'}; Mann-Whitney p {mw.pvalue:.2f}")

    print("\n8c. Hidden weight norms (live, logged at epoch ends; mean over seeds) as a ratio to the control's, layers "
          "L2, L3, L4, and the range over the three")
    eps = (5, 10, 20, 30, 35, 40)
    print("| arm | " + " | ".join(f"epoch {e}" for e in eps) + " |")
    print("|---|" + "---|" * len(eps))
    ratios = {}
    for arm in ARM_KEYS:
        cells = []
        for e in eps:
            r = (np.mean([C(arm, s)["norms"][e - 1, 1:4] for s in SEEDS], axis=0)
                 / np.mean([C(CONTROL, s)["norms"][e - 1, 1:4] for s in SEEDS], axis=0))
            ratios[(arm, e)] = r
            cells.append(f"{r[0]:.2f} {r[1]:.2f} {r[2]:.2f} ({r.min():.2f}-{r.max():.2f})")
        print(f"| {arm} | " + " | ".join(cells) + " |")
    res["norm_ratios"] = {f"{a}:{e}": r.tolist() for (a, e), r in ratios.items()}

    print("\n8d. Onset observation (post hoc; an observation, not a mechanism): at each run's EMA-1 peak, the lr, the "
          "running training BCE (training mode, batch statistics, the live weights of that epoch) and, over the run, "
          "the lowest EMA-1 and live val BCE; 'crosses' is the first epoch whose running training BCE is at or below "
          "the lowest EMA-1 val BCE; 'lr left' is the share of the schedule's lr integral after the peak")
    print("| set | seed | epochs | EMA-1 peak | lr/peak there | running train BCE there | lowest EMA-1 val BCE (epoch) | "
          "train - lowest EMA-1 val BCE | EMA-1 val BCE at the peak | lowest live val BCE (epoch) | crosses (epoch) | "
          "lr left |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    sets = [(arm, [(s, run_dir(arm, s)) for s in SEEDS]) for arm in ARMS]
    sets += [(name, [(s, ROOT / f"{pre}-s{s}") for s in seeds]) for name, (pre, seeds, _) in CONTEXT120.items()]
    onset = {}
    for name, runs in sets:
        rows = []
        for s, d in runs:
            r = onset_row(d)
            rows.append(r)
            print(f"| {name} | {s} | {r['epochs']} | {r['peak']} | {r['lr']:.3f} | {r['train']:.4f} | "
                  f"{r['best_ema1_bce']:.4f} ({r['best_ema1_bce_epoch']}) | {r['train'] - r['best_ema1_bce']:+.4f} | "
                  f"{r['ema1_bce_at_peak']:.4f} | {r['best_live_bce']:.4f} ({r['best_live_bce_epoch']}) | "
                  f"{r['cross']} | {r['lr_left']:.4f} |")
        onset[name] = rows
    allr = lambda names, k: [r[k] for n in names for r in onset[n]]  # noqa: E731
    for lab, group in (("the 15 screen runs", list(ARMS)), ("E028 and E029 (BatchNorm, 120 epochs)", ["E028", "E029"]),
                       ("E022 (no normalization, 120 epochs)", ["E022"])):
        tr, lr, gap = allr(group, "train"), allr(group, "lr"), [a - b for a, b in zip(allr(group, "train"),
                                                                                       allr(group, "best_ema1_bce"))]
        lag = [r["cross"] - r["peak"] for n in group for r in onset[n] if r["cross"] is not None]
        print(f"   {lab}: running training BCE at the EMA-1 peak {min(tr):.4f}-{max(tr):.4f}; lr/peak there "
              f"{min(lr):.3f}-{max(lr):.3f}; minus the lowest EMA-1 val BCE {min(gap):+.4f} to {max(gap):+.4f}; "
              f"crossing epoch minus peak epoch {min(lag):+d} to {max(lag):+d}")
    print("   share of the schedule's lr integral left after the EMA-1 peak, mean over seeds (range): " + "; ".join(
        f"{n} {np.mean(allr([n], 'lr_left')):.4f} ({min(allr([n], 'lr_left')):.4f}-{max(allr([n], 'lr_left')):.4f})"
        for n in onset))
    res["onset"] = onset

    print("\n8e. How far one epoch moves the step proxy near the peaks: eta (i) = lr sqrt(D) / |W| (rho = 1, layers 2-4, "
          "the logged norms) one epoch before and after the peak, relative to its value at the peak; mean over seeds of "
          "the larger of the two changes (and the range over seeds)")
    print("| arm | at the EMA-1 peak: before, after (mean) | larger change, range over seeds | at the live peak: before, "
          "after (mean) | larger change, range over seeds |")
    print("|---|---|---|---|---|")
    step = {}
    for arm in ARMS:
        cells = []
        for key in ("kept_epoch", "live_epoch"):
            ch = []
            for s in SEEDS:
                e = M[(arm, s)][key]
                at = eta_proxy(arm, s, e)[1:4].mean()
                before = eta_proxy(arm, s, e - 1)[1:4].mean() / at - 1 if e > 1 else float("nan")
                after = eta_proxy(arm, s, e + 1)[1:4].mean() / at - 1 if e < EPOCHS else float("nan")
                ch.append((before, after))
            ch = np.array(ch)
            larger = np.nanmax(np.abs(ch), axis=1)
            step[(arm, key)] = {"before": ch[:, 0].tolist(), "after": ch[:, 1].tolist(), "larger": larger.tolist()}
            cells.append(f"{np.nanmean(ch[:, 0]):+.1%}, {np.nanmean(ch[:, 1]):+.1%} | {larger.mean():.1%} "
                         f"({larger.min():.1%}-{larger.max():.1%})")
        print(f"| {arm} | " + " | ".join(cells) + " |")
    res["step_resolution"] = {f"{a}:{k}": val for (a, k), val in step.items()}
    OUT["section8"] = res


# ---------------------------------------------------------------- 7. figures
def _band(ax, x, V, color, label=None, lw=1.4):
    V = np.asarray(V, dtype=np.float64)
    mu, sd = V.mean(0), V.std(0, ddof=1)
    ax.fill_between(x, mu - sd, mu + sd, color=color, alpha=0.18, lw=0)
    ax.plot(x, mu, color=color, lw=lw, label=label)


def section7() -> None:
    print("\n7. Figures")
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    ep = np.arange(1, EPOCHS + 1)
    M = CACHE["M"]
    # 7a. curves
    with plots.style() as Figure:
        fig = Figure(figsize=(9.6, 6.6), layout="constrained")
        axs = fig.subplots(2, 2)
        panels = (("auc", "(a) live weights", "live_epoch", "best live"), ("auc_ema1", "(b) 1-epoch weight EMA",
                  "kept_epoch", "kept EMA-1"), ("auc_ema5", "(c) 5-epoch weight EMA", "kept5_epoch", "kept EMA-5"))
        for ax, (key, title, kk, _) in zip(axs.flat[:3], panels):
            for arm in ARMS:
                _band(ax, ep, [C(arm, s)[key] for s in SEEDS], COLOR[arm], ARMS[arm][1] if key == "auc" else None)
                ks = [M[(arm, s)][kk] for s in SEEDS]
                ax.plot(ks, [C(arm, s)[key][e - 1] for s, e in zip(SEEDS, ks)], "o", ms=3.5, color=COLOR[arm],
                        mfc="white" if key == "auc" else COLOR[arm], mec=COLOR[arm], mew=1.0)
            ax.set_title(title)
            ax.set_xlabel("epoch")
            ax.set_ylabel("validation AUC (higher is better)")
            ax.set_xlim(0, 41)
            ax.set_ylim(0.870, 0.8985)
        axs[0, 0].legend(loc="lower right", fontsize=7)
        ax = axs[1, 1]
        for arm in ARMS:
            _band(ax, ep, [C(arm, s)["train"] for s in SEEDS], COLOR[arm])
        ax.set_title("(d) running training BCE (training mode)")
        ax.set_xlabel("epoch")
        ax.set_ylabel("training BCE (lower: closer fit)")
        ax.set_xlim(0, 41)
        ax.set_ylim(0.385, 0.455)
        plots.save(fig, str(FIG_DIR / "screen-curves"))
    print(f"   wrote {FIG_DIR / 'screen-curves.png'} and .pdf")
    # 7b. EMA lead
    with plots.style() as Figure:
        fig = Figure(figsize=(9.6, 3.6), layout="constrained")
        ax1, ax2 = fig.subplots(1, 2)
        for arm in ARMS:
            _band(ax1, ep, [C(arm, s)["auc_ema1"] - C(arm, s)["auc"] for s in SEEDS], COLOR[arm], ARMS[arm][1])
        ax1.axhline(0.0, color=plots.BASELINE_COLOR, lw=0.8, ls=":")
        ax1.set_title("(a) 1-epoch EMA minus live weights, by epoch")
        ax1.set_xlabel("epoch")
        ax1.set_ylabel("EMA-1 - live val AUC")
        ax1.set_xlim(4, 41)
        ax1.set_ylim(bottom=-0.001)
        ax1.legend(fontsize=7, loc="upper right")
        for arm in ARMS:
            xs = [lr_epoch_end(M[(arm, s)]["live_epoch"]) / LR0 for s in SEEDS]
            ys = [M[(arm, s)]["kept"] - M[(arm, s)]["live_best"] for s in SEEDS]
            ax2.plot(xs, ys, "o", ms=4.5, color=COLOR[arm], label=ARMS[arm][1])
        ax2.set_xscale("log")
        ax2.set_title("(b) kept EMA-1 minus best live weights, per seed")
        ax2.set_xlabel("lr / peak lr at the live peak (log)")
        ax2.set_ylabel("kept EMA-1 - best live val AUC")
        plots.save(fig, str(FIG_DIR / "screen-ema-lead"))
    print(f"   wrote {FIG_DIR / 'screen-ema-lead.png'} and .pdf")
    # 7c. the step
    rho_c = CACHE["rho_c"]
    with plots.style() as Figure:
        fig = Figure(figsize=(9.6, 6.6), layout="constrained")
        (ax1, ax2), (ax3, ax4) = fig.subplots(2, 2)
        for arm in ARMS:
            _band(ax1, ep, [C(arm, s)["norms"][:, 2] for s in SEEDS], COLOR[arm], ARMS[arm][1])
        ax1.set_yscale("log")
        ax1.set_title("(a) layer 3: norm of the weights into BatchNorm")
        ax1.set_xlabel("epoch")
        ax1.set_ylabel("Frobenius norm |W3| (log)")
        ax1.set_xlim(0, 41)
        ax1.legend(fontsize=7, loc="lower left")
        for arm in ARMS:
            E = np.array([[eta_proxy(arm, s, e)[1:4].mean() for e in ep] for s in SEEDS])
            _band(ax2, ep, E, COLOR[arm])
            for s in SEEDS:
                m = M[(arm, s)]
                ax2.plot(m["kept_epoch"], E[s - 1, m["kept_epoch"] - 1], "o", ms=3.5, color=COLOR[arm])
                ax2.plot(m["live_epoch"], E[s - 1, m["live_epoch"] - 1], "o", ms=3.5, mfc="white", mec=COLOR[arm])
        ax2.set_yscale("log")
        ax2.set_title("(b) effective step proxy, layers 2-4")
        ax2.text(0.03, 0.04, "filled: EMA-1 peak; open: live peak", transform=ax2.transAxes, fontsize=7)
        ax2.set_xlabel("epoch")
        ax2.set_ylabel("lr sqrt(D) / |W| (rad per update, rho = 1)")
        ax2.set_xlim(0, 41)
        for arm in ARMS:
            for s in SEEDS:
                E = np.array([eta_proxy(arm, s, e)[1:4].mean() for e in ep])
                c = C(arm, s)
                sel = ep >= 10
                ax3.plot(E[sel], c["auc_ema1"][sel], color=COLOR[arm], lw=0.9, alpha=0.85)
                k = M[(arm, s)]["kept_epoch"] - 1
                ax3.plot(E[k], c["auc_ema1"][k], "o", ms=3.5, color=COLOR[arm])
        ax3.set_xscale("log")
        ax3.invert_xaxis()
        ax3.set_title("(c) EMA-1 val AUC against the step proxy")
        ax3.text(0.5, 0.04, "epochs 10-40; dots: EMA-1 peaks", transform=ax3.transAxes, fontsize=7, ha="center")
        ax3.set_xlabel("lr sqrt(D) / |W|, layers 2-4 (log, decreasing with training)")
        ax3.set_ylabel("EMA-1 validation AUC (higher is better)")
        ax3.set_ylim(0.880, 0.8985)
        for arm in ARMS:
            xs = [lr_left(M[(arm, s)]["kept_epoch"]) for s in SEEDS]
            ys = [M[(arm, s)]["drop"] for s in SEEDS]
            ax4.plot(xs, ys, "o", ms=4.5, color=COLOR[arm])
        ax4.set_title("(d) EMA-1 decline against the schedule left")
        ax4.set_xlabel("share of the schedule's lr integral after the EMA-1 peak")
        ax4.set_ylabel("auc_ema1_drop at epoch 40 (lower is better)")
        plots.save(fig, str(FIG_DIR / "screen-step"))
    print(f"   wrote {FIG_DIR / 'screen-step.png'} and .pdf")
    # 7d. gap and split
    with plots.style() as Figure:
        fig = Figure(figsize=(9.6, 3.6), layout="constrained")
        ax1, ax2 = fig.subplots(1, 2)
        names = list(ARMS)
        for j, arm in enumerate(names):
            for k, (stem, mk) in enumerate((("ema1_best", "o"), ("last", "D"))):
                ys = [checkpoint_measures(arm, s, stem)["gap"] for s in SEEDS]
                ax1.plot([j + (k - 0.5) * 0.3] * 3, ys, mk, ms=4.0, color=COLOR[arm],
                         mfc="white" if stem == "ema1_best" else COLOR[arm], mec=COLOR[arm])
        ax1.set_xticks(range(len(names)), [a for a in names])
        ax1.set_title("(a) fixed-weight gap, per seed")
        ax1.set_ylabel("val BCE - train BCE (lower is better)")
        ax1.plot([], [], "o", ms=4.0, mfc="white", mec=plots.BASELINE_COLOR, color=plots.BASELINE_COLOR,
                 label="kept EMA-1")
        ax1.plot([], [], "D", ms=4.0, color=plots.BASELINE_COLOR, label="final weights")
        ax1.legend(fontsize=7, loc="center")
        dec = CACHE["dec4"]
        rank = [dec[(arm, "ema1_best")][:, 2].mean() for arm in names]
        cal = [dec[(arm, "ema1_best")][:, 3].mean() for arm in names]
        ax2.bar(range(len(names)), rank, color=[COLOR[a] for a in names], label="ranking (held-out isotonic BCE)")
        ax2.bar(range(len(names)), cal, bottom=rank, color=[COLOR[a] for a in names], alpha=0.45,
                label="calibration (the rest)")
        ax2.set_xticks(range(len(names)), [a for a in names])
        ax2.set_title("(b) val BCE rise from kept EMA-1 to final")
        ax2.set_ylabel("val BCE rise, mean of 3 seeds (lower is better)")
        ax2.legend(fontsize=7, loc="upper left")
        plots.save(fig, str(FIG_DIR / "screen-gap"))
    print(f"   wrote {FIG_DIR / 'screen-gap.png'} and .pdf")
    # 7e. seeds
    ON, gaps = CACHE["ON"], CACHE["gaps5"]
    with plots.style() as Figure:
        fig = Figure(figsize=(9.6, 3.6), layout="constrained")
        ax1, ax2 = fig.subplots(1, 2)
        for arm in ARMS:
            d = np.array([C(arm, 1)["auc"][e - 1] - (C(arm, 2)["auc"][e - 1] + C(arm, 3)["auc"][e - 1]) / 2 for e in ep])
            ax1.plot(ep, d, color=COLOR[arm], lw=1.2, label=ARMS[arm][1])
        ax1.axhline(0.0, color=plots.BASELINE_COLOR, lw=0.8, ls=":")
        ax1.set_title("(a) live weights: seed 1 minus the mean of seeds 2-3")
        ax1.set_xlabel("epoch")
        ax1.set_ylabel("difference of live val AUC")
        ax1.set_xlim(0, 41)
        ax1.legend(fontsize=7, loc="lower right")
        for arm in ARMS:
            for s in SEEDS:
                ax2.plot(ON[(arm, s)][0], M[(arm, s)]["kept"], "o" if s > 1 else "s", ms=4.5, color=COLOR[arm],
                         mfc=COLOR[arm] if s > 1 else "white", mec=COLOR[arm])
        ax2.set_title("(b) kept EMA-1 against units left on")
        ax2.text(0.5, 0.04, "squares: seed 1; dots: seeds 2-3", transform=ax2.transAxes, fontsize=7, ha="center")
        ax2.set_xlabel("hidden units with |BatchNorm gain| >= 1e-3, of 2,560")
        ax2.set_ylabel("kept EMA-1 val AUC (higher is better)")
        plots.save(fig, str(FIG_DIR / "screen-seeds"))
    print(f"   wrote {FIG_DIR / 'screen-seeds.png'} and .pdf")


# ---------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--only", default="0,1,2,3,4,5,6,7,8")
    ap.add_argument("--readout-json", help="the registered readout's --json output, compared in section 0")
    ap.add_argument("--json")
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--no-diagnostics", action="store_true", help="skip E028 seed 7's diagnostics.jsonl (3d)")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    want = {int(x) for x in args.only.split(",") if x.strip()}
    if args.no_figures:
        want.discard(7)
    need = set(want)
    if 7 in need:
        need |= {1, 2, 3, 4, 5}
    if need & {2, 3, 4, 5, 6}:
        need.add(1)
    if 5 in need:
        need.add(4)
    t0 = time.time()
    print("I006 screen (E035-E039, q014): diagnosis beside the registered readout; validation and training rows only, "
          "CPU")
    try:
        with threadpool_limits(args.threads):
            section0(args.readout_json)
            for k, fn in ((1, section1), (2, section2), (3, lambda: section3(not args.no_diagnostics)), (4, section4),
                          (5, section5), (6, section6), (7, section7), (8, section8)):
                if k in need:
                    fn()
    except CheckFailed as exc:
        print(f"\nCHECK FAILED: {exc}")
        return 2
    print(f"\n(done in {time.time() - t0:.0f} s)")
    if args.json:
        Path(args.json).write_text(json.dumps(OUT, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist")
                                              else float(o)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

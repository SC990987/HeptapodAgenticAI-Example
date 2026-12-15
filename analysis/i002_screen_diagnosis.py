"""I002 screen (E011-E018), fix-workflow step 4: diagnosis of the 24 runs of q008 and q009 beyond the pre-registered
readout (analysis/i002_screen_readout.py, which decides the rules). Validation only, on the CPU.

    python analysis/i002_screen_diagnosis.py [--json OUT] [--threads 3] [--only 0,1,2,3,4,5]

Runs, seeds 1-3 of each (runs/<group>-s<seed>): E011 control i002-control/427d380b5e (lr 4e-3, wd 1e-4, weight EMAs of
1 and 5 epochs), E012-E014 weight decay 1e-3 / 1e-2 / 2e-2 (i002-wd1e-3/5684e72559, i002-wd1e-2/352ab05af7,
i002-wd2e-2/87a97516e5), E015-E016 dropout 0.1 / 0.2 (i002-dropout01/8ee4930a6d, i002-dropout02/ead20ff4ea), E017
random symmetry copies (i002-symmetry/94f061ec2c), E018 cut-out (i002-cutout/c388524511). For the collapse, I003's two
8x512 runs (modern-mlp-adamw-8x512/313046bbf4-s1, -s2, E008) and their 5x512 control (modern-mlp-adamw/2e42d05b76) go
through the same code. Reference for section 3: E003's DN, five seeds at the 2014-rule stop
(runs/baldi2014-dn-all-published/21642f2c1e-s1..s5, stored scores). The GPU checks in runs/i002-mps-check/ are not
part of the screen. Run directories are only read; nothing is written there; the test split is never read.

Sources: metrics.jsonl ('eval': val AUC and BCE after each epoch, with the lr of the epoch's last step; 'train': the
running training BCE of each 2000-step interval, in train mode, so with dropout on in E015-E016 and on augmented rows in
E017-E018), status.json, eval/val.json and val@ema<k>.json, eval/val_scores.npz (float32 probabilities), and the
checkpoints best.pt (the epoch with the highest val AUC), es_trigger.pt (the first early-stopping signal, deferred to
min_epochs 40 in this screen, so for the collapsed runs the epoch of the patience-10 signal), last.pt (final weights,
AdamW state).

  0. Run health: state, stop reason, resumes and events, active minutes, median samples/s of the 'train' records.
     The registered values per arm (eval/val.json) with the 3 paired differences against the control, their mean,
     SD and a paired t 95% interval (df 2): information for the records; the rules are the readout's.
  1. The dropout collapse (E015, E016) beside I003's 8x512 runs, by the same code: (a) timing: the val AUC peak, the
     first epoch with val AUC below 0.51, and in the 2000-step running training BCE (as analysis/q006_curves.py section
     3): the first record below 0.52 (learning), the first record above 0.60 after it (the jump), the minimum between,
     the rise from that minimum to the record before the jump, the largest rise between two consecutive records before
     the jump, the lr at the jump as a fraction of its peak, and as a noise reference the largest rise between
     consecutive records of the control of the same seed over the same records; (b) per hidden layer on the first
     20,000 validation rows, at best.pt, es_trigger.pt and last.pt: dead units (largest pre-activation below -10, as
     analysis/q006_checkpoints.py), units constant over the rows (output SD < 1e-6), the largest pre-activation, the
     median |pre-activation|; the control (best.pt and last.pt) as reference; (c) AdamW at last.pt: sqrt of the second
     moment (exp_avg_sq) per parameter tensor, median and maximum, against the control's; (d) the constant output: the
     distinct stored validation scores against the training base rate.
  2. Learning curves of the control and the arms that passed (E013, E014, E017, E018; E012 beside the decay arms):
     (a) per run: peak val AUC and epoch, val BCE minimum and epoch, final values, the onset of a decline (the first
     epoch after which the 3-epoch running mean of the val AUC stays more than 0.001 below its maximum, as
     q006_curves.py), the change over the last 5 and last 3 evaluations against the seed SD at epoch 40, and the gap
     val BCE - running training BCE at the peak and at epoch 40 (comparable for the control and the decay arms only);
     (b) the decay series: AdamW's averaging timescale tau = 1 / (lr x wd x 9,765 steps per epoch) at the peak lr and at
     the run's mean lr, and at the lr of epochs 30, 35 and 40; the whole-run shrink factor exp(-wd sum_t lr_t) from the
     schedule (higgs.schedules.lr_at); the 3-seed means of the final val BCE and AUC, the peak epochs; (c) at last.pt of
     every non-collapsed run: dead units per hidden layer (first 20,000 validation rows) and the Frobenius norm of
     every weight matrix. Also printed: the gap at epochs 10, 20, 30 and 40, and the change of the val BCE, the running
     training BCE and their gap over the anneal (epoch 30 to 40), per seed.
  3. Where the passing arms gain (final weights; E012 included for the decay series): logits recomputed from last.pt
     on the CPU in float64 (the stored float32 probabilities saturate, so the per-event BCE of the control from them
     is 0.004-0.017 below its registered val BCE), checked against the stored scores (AUC) and eval/val.json (BCE);
     AUC per slice from the stored scores, the registered metric. (a) val BCE and AUC within validation deciles of the 7
     high-level masses, lepton pT and the missing energy, and by b-tag multiplicity (jets with a non-zero b-tag value;
     only 0, 1 and 2 occur in validation, so 93 slices), control against each arm, paired by seed, with E003's DN AUC
     per slice as reference (its lead
     over the control, and the correlation over slices of each arm's gain with that lead); (b) where the BCE gain sits:
     the share of each arm's total BCE reduction (seed means) that comes from the 0.1%, 1% and 10% of events with the
     control's highest loss, and from events on which a control seed has |logit| > 16.12 (beyond the stored-score
     clip); (c) whether two arms gain on the same events: the correlation over events of the per-event loss changes
     arm minus control, each change against its own control seed and the two changes against different control seeds
     (s != s', so no shared control term), Pearson and Spearman, against the same correlation between two seeds of
     one arm (the reproducible part), and their ratio r_AB / sqrt(r_AA r_BB); on all events and on the bulk (events
     where no control seed has |logit| > 16.12); (d) mean-score ensembles on validation (as `labmind ensemble`):
     E014 with E017 (all 9 seed pairs) against pairs of E014 seeds and of E017 seeds, AUC and paired DeLong against
     the better member. Diagnostic only; nothing here selects a model.
  4. EMA readouts at the stop (eval/val@ema1.json, val@ema5.json) against the final weights, per arm and seed.
  5. Figures (labmind.plots style, PNG and PDF) in reports/I002-modern-mlp-peaks-early-then-memorizes/figures/:
     i002-screen-curves (val AUC and BCE per epoch, every arm, mean of 3 seeds with the seed range; full range and
     zoomed) and i002-screen-final-weights (val BCE and AUC of the final weights per arm, each seed a dot, the mean with
     the seed SD, the control's mean, the rule's BCE threshold and AUC floor).

Results (run 2026-12-14; validation only; CPU, 3 threads; sections 0-4 take 98 s):
  0. All 24 runs completed 40 epochs, no resume, one run at a time on the GPU. Active minutes per seed: control
     23.2-24.7, E012 23.6-29.8, E013 24.9-32.1, E014 24.6-29.8, E015 25.4-30.9, E016 25.7-31.3, E017 23.2-24.5, E018
     30.8-32.1. Cut-out costs about 30% in time (median 219-228k samples/s against 289-312k for the control); the
     seed-1 runs of E012-E016 ran at 220-239k. Paired differences arm - control, mean +- SD [paired t 95%]: val
     BCE E012 -0.01026 +- 0.00434 [-0.0211, +0.0005], E013 -0.02025 +- 0.00769 [-0.0394, -0.0011], E014 -0.03393 +-
     0.00562 [-0.0479, -0.0200], E017 -0.02227 +- 0.00730 [-0.0404, -0.0041], E018 -0.01968 +- 0.00674 [-0.0364,
     -0.0029]; val AUC E012 +0.00210 +- 0.00100 [-0.0004, +0.0046], E013 +0.00710 +- 0.00177 [+0.0027, +0.0115], E014
     +0.01238 +- 0.00074 [+0.0105, +0.0142], E017 +0.00564 +- 0.00077 [+0.0037, +0.0076], E018 +0.00284 +- 0.00017
     [+0.0024, +0.0033]; dropout arms +0.23116 and -0.37137.
  1. The dropout collapse has I003's signature. Val AUC peaks at epochs 2-3 (0.8341-0.8482) and is 0.5 from epochs
     7, 5, 7 (dropout 0.1) and 5, 5, 5 (dropout 0.2). The running training BCE rises from its minimum (epochs 3-4)
     before the jump by +0.0345 to +0.0833, with single rises of +0.0190 to +0.0673 between two records, against at
     most +0.0010 for the control of the same seed over the same records (E008: +0.0190 and +0.0380). The jump comes
     at lr 0.95-0.98 of the peak (E008 0.99, 0.89); dropout 0.2 jumps earlier than 0.1 in all 3 seed pairs. At the
     final weights one hidden layer is entirely dead, as in E008: layer 5 at dropout 0.1 (largest pre-activation
     -2.6e3, -1.0e3, -4.7e3), layer 4 at dropout 0.2 (-5.3e3, -8.2e3, -9.8e3; layer 5 then constant), already at the
     patience-10 signal (epochs 12-14). AdamW's sqrt(v) is at most 8.3e-12 in every hidden matrix of E015 and of
     E016 s2 (E008: 0); E016 s1 and s3 keep a trickle (W1 median 1.1e-8 and 6.4e-7) that changes no output. One
     stored score per run, 0.52981-0.53002, against the training base rate 0.529950.
  2. Curves. E014 peaks at epochs 38-39 and is flat at the stop: AUC e40 - e37 -0.00004 to +0.00005, BCE e40 - min
     +0.00032 to +0.00044 (seed SD at epoch 40: AUC 0.00038, BCE 0.00081). E017 is flat too (AUC e40 - e37 within
     0.00001, BCE e40 - min +0.00020 to +0.00096); E018 still rises slightly (AUC e40 - e37 +0.00006 to +0.00013;
     peaks at epoch 40). E013 declines from epochs 36-38 (AUC e40 - e35 -0.00105 to -0.00164, BCE e40 - min +0.0076 to
     +0.0101), the control from epochs 40 and 37 (seed 3: no onset by this definition; BCE e40 - min +0.0102 to
     +0.0231), E012 from 35-36. Over the anneal (epochs 30-40) E014's
     running training BCE falls by 0.021-0.022 and its val BCE by 0.003-0.005, so its gap grows by +0.017 to +0.019,
     as the control's (+0.013 to +0.028; training -0.009, val +0.004 to +0.019); E013's grows by +0.036 to +0.039. The
     lr is at most 6.8e-5 (1.7% of the peak) over epochs 38-40, so a flat curve at the stop does not show that the
     decline is gone: the 120-epoch rerun decides. AdamW's timescale 1/(lr wd 9,765) at the peak lr: 256, 25.6, 2.56
     and 1.28 epochs for wd 1e-4, 1e-3, 1e-2 and 2e-2 (at the run's mean lr 511, 51, 5.1, 2.6; at the lr of epoch
     30, 1,640, 164, 16.4 and 8.2). Final val BCE per decade of wd -0.0103 (1e-4 to 1e-3), -0.0100 (1e-3 to 1e-2),
     -0.0454 (1e-2 to 2e-2); val AUC +0.0021, +0.0050, +0.0175: the best decay is 2e-2 or above, the bracket is open.
     Peak epochs move later with the decay: 23-29, 26-28, 30-32, 38-39. Dead units at the final weights (hidden
     layers 1-5): control 0 / 8-14 / 30-37 / 80-83 / 96-97%, E012 0 / 1-3 / 25-34 / 73-79 / 94-96%, E013 0 / 0 / 0 /
     0 / 1-6%, E014 none, E017 0 / 21 / 32-39 / 79-81 / 97%, E018 0 / 20-25 / 41-46 / 90-92 / 98-99%; total weight
     norm 968-976, 695-704, 231-237, 172-175, 874-896, 848-856.
  3. Gains. Checkpoint logits reproduce the registered AUC (largest difference 4.6e-8) and BCE (2.1e-8). E014 is
     above the control in all 93 slices and in all 3 seed pairs of each (dAUC +0.0086 to +0.0191, median +0.0128);
     over slices its gain correlates +0.90 with E003's DN lead over the control (+0.0080 to +0.0196) and closes 0.74
     to 1.20 of it (median 1.08). E017: +0.0044 to +0.0102 (93/93; r +0.73; median share 0.49); E018: +0.0010 to
     +0.0129, largest in the events without a b-tagged jet (93/93; +0.71; 0.23); E013: +0.0028 to +0.0126 (92/93);
     E012: +0.0006 to +0.0049 (87/93). Share of the mean BCE gain from the 3,110 events (0.62%) on which a control
     seed's |logit| exceeds 16.12: E012 96%, E013 51%, E014 31%, E017 47%, E018 54%; gain on the other events E012
     0.0004, E013 0.0099, E014 0.0235, E017 0.0120, E018 0.0092. E014's largest |logit| is 29-88 (control 2,708-8,269).
     Per-event loss changes against independent control seeds (Spearman): two seeds of one arm E013 0.108, E014
     0.142, E017 0.019, E018 0.161; E013-E014 0.120 (0.97 of the reproducible part), E014-E018 0.009 (0.06),
     E014-E017 0.015. Over slices E014-E017 0.56 (0.84), E014-E018 0.34 (0.49). Mean-score ensembles: E014 + E017
     0.88510-0.88589 (+0.00142 to +0.00239 over the better member), below two E014 seeds (0.88750-0.88813).
  4. EMAs at the stop, ema5 - final val BCE: control -0.0122 to -0.0054 (AUC +0.0010; still 0.0001-0.0002 below the
     peak), E012 -0.0064 to -0.0051, E013 -0.0031 to -0.0018 (AUC +0.0040 to +0.0050, 0.0022-0.0025 above the peak),
     E014 -0.0009 to +0.0003, E017 -0.0014 to -0.0007, E018 -0.0001 to +0.0001; ema1 within 0.0015 in every run.
  5. Figures i002-screen-curves and i002-screen-final-weights (PNG and PDF).
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parent))
from q006_checkpoints import logits_of, model_from  # noqa: E402

from labmind import plots  # noqa: E402
from labmind.config import load_yaml  # noqa: E402
from labmind.metrics import roc_auc  # noqa: E402
from labmind.stats import delong_test  # noqa: E402

from higgs.data import FEATURE_NAMES, PAPER_RANGES, load_split  # noqa: E402
from higgs.schedules import lr_at  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports/I002-modern-mlp-peaks-early-then-memorizes/figures"
SEEDS = (1, 2, 3)
ARMS = {  # record: (label, run group)
    "E011": ("control, wd 1e-4", "i002-control/427d380b5e"),
    "E012": ("weight decay 1e-3", "i002-wd1e-3/5684e72559"),
    "E013": ("weight decay 1e-2", "i002-wd1e-2/352ab05af7"),
    "E014": ("weight decay 2e-2", "i002-wd2e-2/87a97516e5"),
    "E015": ("dropout 0.1", "i002-dropout01/8ee4930a6d"),
    "E016": ("dropout 0.2", "i002-dropout02/ead20ff4ea"),
    "E017": ("symmetry copies", "i002-symmetry/94f061ec2c"),
    "E018": ("cut-out", "i002-cutout/c388524511"),
}
VERDICT = {"E011": "inconclusive", "E012": "inconclusive", "E013": "supported", "E014": "supported",
           "E015": "refuted", "E016": "refuted", "E017": "supported", "E018": "supported"}  # the readout's
WD = {"E011": 1e-4, "E012": 1e-3, "E013": 1e-2, "E014": 2e-2}
PASSING = ("E013", "E014", "E017", "E018")
GAIN_ARMS = ("E012",) + PASSING  # section 3
CURVE_ARMS = ("E011", "E012", "E013", "E014", "E017", "E018")
DROPOUT = ("E015", "E016")
E008 = "modern-mlp-adamw-8x512/313046bbf4"  # I003, seeds 1-2
E006 = "modern-mlp-adamw/2e42d05b76"  # E008's 5x512 control (lr 2e-3)
DN = [ROOT / f"runs/baldi2014-dn-all-published/21642f2c1e-s{k}" for k in range(1, 6)]
STEPS_PER_EPOCH = 10_000_000 // 1024  # 9,765
CLIP = float(np.log((1 - 1e-7) / 1e-7))  # 16.118: the largest |logit| of a stored score clipped to [1e-7, 1 - 1e-7]
# figure colours: the hues `labmind writeup` gives these records (record order), control grey; line style as a
# second channel for the hue pairs that sit close (decay solid, dropout dotted, augmentation dashed)
COLOR = {"E011": plots.BASELINE_COLOR, "E012": plots.PALETTE[0], "E013": plots.PALETTE[1], "E014": plots.PALETTE[2],
         "E015": plots.PALETTE[3], "E016": plots.PALETTE[4], "E017": plots.PALETTE[5], "E018": plots.PALETTE[6]}
LS = {"E011": "-", "E012": "-", "E013": "-", "E014": "-", "E015": ":", "E016": ":", "E017": "--", "E018": "--"}


def run_dir(arm: str, s: int) -> Path:
    return ROOT / "runs" / f"{ARMS[arm][1]}-s{s}"


def read(d: Path) -> dict:
    """Validation 'eval' records (one per epoch), 2000-step 'train' records, events and status of a run."""
    rows = [json.loads(line) for line in open(d / "metrics.jsonl") if line.strip()]
    by = {r["epoch"]: r for r in rows if r.get("kind") == "eval" and r.get("split", "val") == "val"}
    ev = [by[e] for e in sorted(by)]
    tr = [r for r in rows if r.get("kind") == "train"]
    n = len(ev)
    per_ep: dict[int, list[float]] = {}
    for r in tr:  # 'train' epochs are 0-based, 'eval' epochs count completed epochs
        per_ep.setdefault(r["epoch"] + 1, []).append(r["loss"])
    return {"epoch": np.array([r["epoch"] for r in ev]), "auc": np.array([r["auc"] for r in ev]),
            "loss": np.array([r["loss"] for r in ev]), "lr": np.array([r["lr"] for r in ev]),
            "train": np.array([np.mean(per_ep[e]) if e in per_ep else np.nan for e in range(1, n + 1)]),
            "tr_step": np.array([r["step"] for r in tr]), "tr_loss": np.array([r["loss"] for r in tr]),
            "tr_lr": np.array([r["lr"] for r in tr]), "tr_epoch": np.array([r["epoch"] + 1 for r in tr]),
            "tr_sps": np.array([r["samples_per_s"] for r in tr]),
            "events": [r for r in rows if r.get("kind") == "event"],
            "status": json.loads((d / "status.json").read_text())}


def onset(auc: np.ndarray, drop: float = 0.001) -> int | None:
    """First epoch after which the 3-epoch running mean stays more than `drop` below its maximum (q006_curves.py)."""
    rm = np.convolve(auc, np.ones(3) / 3, mode="same")
    rm[0], rm[-1] = auc[:2].mean(), auc[-2:].mean()
    below = rm < rm.max() - drop
    for i in range(int(rm.argmax()), len(rm)):
        if below[i:].all():
            return i + 1
    return None


def msd(v) -> tuple[float, float]:
    v = np.asarray(v, dtype=np.float64)
    return float(v.mean()), float(v.std(ddof=1)) if v.size > 1 else float("nan")


# ---------------------------------------------------------------- 0. run health
def section0(out: dict) -> None:
    print("0. Run health (24 runs; one run at a time on the GPU)")
    print("| record | run | state | stop reason | resumes | events | epochs | active min | median samples/s |")
    print("|---|---|---|---|---|---|---|---|---|")
    out["health"] = {}
    for arm in ARMS:
        for s in SEEDS:
            d = run_dir(arm, s)
            R = read(d)
            st = R["status"]
            rec = {"state": st["state"], "reason": st.get("reason"), "resumes": st.get("resumes"),
                   "events": [e.get("event") for e in R["events"]], "epochs": int(R["epoch"][-1]),
                   "active_min": st["active_seconds"] / 60, "median_sps": float(np.median(R["tr_sps"]))}
            out["health"][f"{ARMS[arm][1]}-s{s}"] = rec
            print(f"| {arm} | `{ARMS[arm][1]}-s{s}` | {rec['state']} | {rec['reason']} | {rec['resumes']} | "
                  f"{', '.join(rec['events'])} | {rec['epochs']} | {rec['active_min']:.1f} | "
                  f"{rec['median_sps'] / 1e3:.0f}k |")
    for arm in ARMS:
        mins = [out["health"][f"{ARMS[arm][1]}-s{s}"]["active_min"] for s in SEEDS]
        sps = [out["health"][f"{ARMS[arm][1]}-s{s}"]["median_sps"] for s in SEEDS]
        print(f"   {arm} {ARMS[arm][0]}: {min(mins):.1f}-{max(mins):.1f} active min per seed, median samples/s "
              f"{min(sps) / 1e3:.0f}-{max(sps) / 1e3:.0f}k")
    # the effect with its uncertainty, for the records (information; the rules are the readout's): the 3 paired
    # differences arm - control of the registered values, their mean, SD and a paired t interval (df 2)
    from scipy import stats
    reg = {(arm, s): json.loads((run_dir(arm, s) / "eval/val.json").read_text()) for arm in ARMS for s in SEEDS}
    tq = float(stats.t.ppf(0.975, len(SEEDS) - 1))
    out["paired"] = {}
    print("   registered values (eval/val.json) per arm, 3-seed mean +- sample SD, and the 3 paired differences arm - "
          "control: mean +- SD, paired t 95% interval (df 2)")
    for arm in ARMS:
        rec = {}
        for key, lab in (("loss", "val BCE"), ("auc", "val AUC")):
            v = np.array([reg[(arm, s)][key] for s in SEEDS])
            d = v - np.array([reg[("E011", s)][key] for s in SEEDS])
            h = tq * d.std(ddof=1) / math.sqrt(len(d))
            rec[key] = {"values": v.tolist(), "mean": float(v.mean()), "sd": float(v.std(ddof=1)), "diffs": d.tolist(),
                        "diff_mean": float(d.mean()), "diff_sd": float(d.std(ddof=1)),
                        "ci95": [float(d.mean() - h), float(d.mean() + h)]}
        out["paired"][arm] = rec
        print(f"   {arm} {ARMS[arm][0]}: " + "; ".join(
            f"{lab} {rec[k]['mean']:.5f} +- {rec[k]['sd']:.5f}" + ("" if arm == "E011" else
            f", minus control {', '.join(f'{x:+.5f}' for x in rec[k]['diffs'])} (mean {rec[k]['diff_mean']:+.5f} +- "
            f"{rec[k]['diff_sd']:.5f}, 95% [{rec[k]['ci95'][0]:+.4f}, {rec[k]['ci95'][1]:+.4f}])")
            for k, lab in (("loss", "val BCE"), ("auc", "val AUC"))))


# ---------------------------------------------------------------- 1. the dropout collapse
def collapse_timing(d: Path, ctrl: Path) -> dict:
    R, C = read(d), read(ctrl)
    auc, loss, steps, lr = R["auc"], R["tr_loss"], R["tr_step"], R["tr_lr"]
    peak_lr = float(lr.max())
    pk = int(auc.argmax())
    first_dead = int(np.argmax(auc < 0.51)) + 1
    i0 = int(np.argmax(loss < 0.52))  # the network has learned
    k = i0 + int(np.argmax(loss[i0:] > 0.60))  # the jump: first record above 0.60 after that
    jmin = i0 + int(np.argmin(loss[i0:k]))
    rises = np.diff(loss[i0:k])  # between consecutive records, up to the record before the jump
    j = i0 + int(np.argmax(rises)) + 1
    assert np.array_equal(C["tr_step"][:k + 1], steps[:k + 1]), "control records at other steps"
    c_rises = np.diff(C["tr_loss"][i0:k + 1])
    return {"peak_epoch": pk + 1, "peak_auc": float(auc[pk]), "first_dead_epoch": first_dead,
            "auc_before": [float(a) for a in auc[:first_dead]],
            "ctrl_auc_before": [float(a) for a in C["auc"][:first_dead]],
            "learn_step": int(steps[i0]), "min_step": int(steps[jmin]), "min_epoch": int(R["tr_epoch"][jmin]),
            "min_loss": float(loss[jmin]), "pre_jump_loss": float(loss[k - 1]),
            "rise_from_min": float(loss[k - 1] - loss[jmin]), "records_min_to_jump": int(k - jmin),
            "largest_rise": float(rises.max()), "largest_rise_step": int(steps[j]),
            "largest_rise_epoch": int(R["tr_epoch"][j]), "jump_step": int(steps[k]), "jump_epoch": int(R["tr_epoch"][k]),
            "jump_loss": float(loss[k]), "jump_lr_frac": float(lr[k] / peak_lr),
            "min_lr_frac": float(lr[jmin] / peak_lr),
            "ctrl_largest_rise": float(c_rises.max()), "ctrl_loss_at_jump": float(C["tr_loss"][k]),
            "records": [(int(steps[i]), int(R["tr_epoch"][i]), float(loss[i])) for i in range(max(0, jmin - 2),
                                                                                                min(len(loss), k + 2))]}


@torch.no_grad()
def layer_stats(d: Path, ck: str, Xs: torch.Tensor) -> dict:
    saved = torch.load(d / "checkpoints" / f"{ck}.pt", map_location="cpu", weights_only=True)
    ep = saved.get("epoch") if ck != "last" else saved["state"]["epoch"]
    m = model_from(d, saved["model"], "cpu")  # eval mode: dropout off
    h, layers = Xs, []
    for blk in m.blocks:
        pre = blk.linear(h)
        h = blk.act(pre)
        dead = pre.max(dim=0).values < -10
        flat = h.std(dim=0) < 1e-6
        layers.append({"dead": dead.float().mean().item(), "flat": flat.float().mean().item(),
                       "silent": (dead | flat).float().mean().item(), "pre_max": pre.max().item(),
                       "med_abs_pre": pre.abs().median().item()})
    z = m.out(h).squeeze(-1)
    norms = {k: float(v.norm()) for k, v in saved["model"].items() if k.endswith("weight")}
    return {"epoch": ep, "layers": layers, "logit_mean": z.mean().item(), "logit_sd": z.std().item(),
            "weight_norms": norms, "weight_norm_total": math.sqrt(sum(v * v for v in norms.values()))}


def adam_v(d: Path) -> dict:
    """sqrt(exp_avg_sq) per parameter tensor of checkpoints/last.pt: median, maximum, share above 1e-8."""
    saved = torch.load(d / "checkpoints/last.pt", map_location="cpu", weights_only=True)
    opt = saved["optimizer"]
    names_w = [k for k in saved["model"] if k.endswith("weight")]
    names_b = [k for k in saved["model"] if k.endswith("bias")]
    order = opt["param_groups"][0]["params"] + opt["param_groups"][1]["params"]  # weight matrices, then biases
    names = dict(zip(order, names_w + names_b))
    res = {}
    for i, st in opt["state"].items():
        r = torch.sqrt(st["exp_avg_sq"].double())
        res[names[i]] = {"median": float(r.median()), "max": float(r.max()), "share_gt_1e-8": float((r > 1e-8).double().mean())}
    return res


def short(name: str) -> str:
    """blocks.3.linear.weight -> W4 (hidden layer 4); out.weight -> Wout; biases b4, bout."""
    kind = "W" if name.endswith("weight") else "b"
    return f"{kind}{int(name.split('.')[1]) + 1}" if name.startswith("blocks") else f"{kind}out"


def section1(out: dict, Xs: torch.Tensor) -> None:
    print("\n1. The dropout collapse (E015, E016) beside I003's 8x512 runs (E008), by the same code")
    runs = [(arm, s, run_dir(arm, s), run_dir("E011", s)) for arm in DROPOUT for s in SEEDS]
    runs += [("E008", s, ROOT / f"runs/{E008}-s{s}", ROOT / f"runs/{E006}-s{s}") for s in (1, 2)]
    out["collapse"] = {}
    print("   (a) timing (2000-step running training BCE, train mode; val after each epoch)")
    print("| run | val AUC peak (epoch) | first epoch val AUC < 0.51 | running-loss minimum (step, epoch; lr/peak) | rise "
          "from the minimum to the record before the jump (records) | largest rise between two records (step, epoch) | "
          "jump (step, epoch; loss; lr/peak) | control, same seed: largest rise over the same records |")
    print("|---|---|---|---|---|---|---|---|")
    for arm, s, d, ctrl in runs:
        t = collapse_timing(d, ctrl)
        out["collapse"][f"{arm} s{s}"] = {"run": str(d.relative_to(ROOT / "runs")), "timing": t}
        print(f"| {arm} s{s} | {t['peak_auc']:.4f} ({t['peak_epoch']}) | {t['first_dead_epoch']} | {t['min_loss']:.4f} "
              f"({t['min_step']}, e{t['min_epoch']}; {t['min_lr_frac']:.2f}) | {t['rise_from_min']:+.4f} "
              f"({t['records_min_to_jump']}) | {t['largest_rise']:+.4f} ({t['largest_rise_step']}, "
              f"e{t['largest_rise_epoch']}) | {t['jump_step']}, e{t['jump_epoch']}; {t['jump_loss']:.4f}; "
              f"{t['jump_lr_frac']:.2f} | {t['ctrl_largest_rise']:+.4f} |")
    for arm, s, d, ctrl in runs:
        t = out["collapse"][f"{arm} s{s}"]["timing"]
        print(f"   {arm} s{s}: val AUC by epoch " + ", ".join(f"e{e + 1} {a:.4f}" for e, a in enumerate(t["auc_before"]))
              + "; control " + ", ".join(f"{a:.4f}" for a in t["ctrl_auc_before"]))
        print("      records from the minimum to the jump (step, epoch, running BCE): "
              + "; ".join(f"{a} e{b} {c:.4f}" for a, b, c in t["records"]))

    print("\n   (b) hidden layers on the first 20,000 validation rows: dead % (largest pre-activation < -10) / constant % "
          "(output SD < 1e-6); largest pre-activation; median |pre-activation|")
    ref = [("E011", s, run_dir("E011", s)) for s in SEEDS]
    for arm, s, d, _ in runs + [(a, s, d, None) for a, s, d in ref]:
        cks = ("best", "es_trigger", "last") if arm != "E011" else ("best", "last")
        rec = out["collapse"].setdefault(f"{arm} s{s}", {"run": str(d.relative_to(ROOT / "runs"))})
        for ck in cks:
            L = layer_stats(d, ck, Xs)
            rec[ck] = L
            dead_layers = [i + 1 for i, x in enumerate(L["layers"]) if x["dead"] == 1.0]
            silent_layers = [i + 1 for i, x in enumerate(L["layers"]) if x["silent"] == 1.0]
            print(f"   {arm} s{s} {ck:10s} (epoch {L['epoch']:2d}): "
                  + " | ".join(f"L{i + 1} {100 * x['dead']:.0f}/{100 * x['flat']:.0f}% max {x['pre_max']:+.3g} "
                               f"med {x['med_abs_pre']:.3g}" for i, x in enumerate(L["layers"]))
                  + f" || all dead: {dead_layers or '-'}; all silent: {silent_layers or '-'}; logit mean "
                    f"{L['logit_mean']:+.4f}, SD {L['logit_sd']:.2e}")

    print("\n   (c) AdamW at last.pt: sqrt(exp_avg_sq) per tensor, median / max (share of elements > 1e-8)")
    for arm, s, d, _ in runs + [(a, s, d, None) for a, s, d in ref]:
        v = adam_v(d)
        out["collapse"][f"{arm} s{s}"]["adam_sqrt_v"] = v
        print(f"   {arm} s{s}: " + ", ".join(f"{short(k)} {x['median']:.1e}/{x['max']:.1e} ({x['share_gt_1e-8']:.0%})"
                                         for k, x in v.items()))

    print("\n   (d) the constant output")
    y_tr = np.load(ROOT / "data/processed/y.npy", mmap_mode="r")
    a, b = PAPER_RANGES["train"]
    base = float(np.asarray(y_tr[a:b]).mean())
    out["train_base_rate"] = base
    print(f"   training base rate {base:.6f} (logit {math.log(base / (1 - base)):+.5f})")
    for arm, s, d, _ in runs:
        z = np.load(d / "eval/val_scores.npz")["score"]
        u = np.unique(z)
        out["collapse"][f"{arm} s{s}"]["distinct_scores"] = int(u.size)
        out["collapse"][f"{arm} s{s}"]["score"] = float(u[0])
        val = json.loads((d / "eval/val.json").read_text())
        print(f"   {arm} s{s}: {u.size} distinct stored validation score(s), {float(u[0]):.7f}; val AUC {val['auc']:.5f}, "
              f"val BCE {val['loss']:.5f}")


# ---------------------------------------------------------------- 2. learning curves of the passing arms
def section2(out: dict, Xs: torch.Tensor) -> None:
    print("\n2. Learning curves (val after each epoch; running training BCE = mean of the epoch's 2000-step records)")
    out["curves"] = {}
    R = {(arm, s): read(run_dir(arm, s)) for arm in CURVE_ARMS for s in SEEDS}
    sd40 = {arm: msd([R[(arm, s)]["auc"][-1] for s in SEEDS])[1] for arm in CURVE_ARMS}
    sd40_b = {arm: msd([R[(arm, s)]["loss"][-1] for s in SEEDS])[1] for arm in CURVE_ARMS}
    print("| run | peak val AUC (epoch) | val BCE min (epoch) | onset of decline | AUC e40 - e35 / e40 - e37 | "
          "BCE e40 - e35 / e40 - e37 | BCE e40 - min | gap val - running train at peak / e40 |")
    print("|---|---|---|---|---|---|---|---|")
    for arm in CURVE_ARMS:
        for s in SEEDS:
            r = R[(arm, s)]
            auc, loss, tl = r["auc"], r["loss"], r["train"]
            pk, mn = int(auc.argmax()), int(loss.argmin())
            on = onset(auc)
            rec = {"peak_epoch": pk + 1, "peak_auc": float(auc[pk]), "min_bce_epoch": mn + 1, "min_bce": float(loss[mn]),
                   "final_auc": float(auc[-1]), "final_bce": float(loss[-1]), "onset": on,
                   "d_auc_5": float(auc[-1] - auc[-6]), "d_auc_3": float(auc[-1] - auc[-4]),
                   "d_bce_5": float(loss[-1] - loss[-6]), "d_bce_3": float(loss[-1] - loss[-4]),
                   "bce_final_minus_min": float(loss[-1] - loss[mn]),
                   "gap_peak": float(loss[pk] - tl[pk]), "gap_end": float(loss[-1] - tl[-1]),
                   "train_peak": float(tl[pk]), "train_end": float(tl[-1])}
            out["curves"][f"{arm} s{s}"] = rec
            gap = (f"{rec['gap_peak']:+.4f} / {rec['gap_end']:+.4f}" if arm in WD else "- (augmented training rows)")
            print(f"| {arm} s{s} | {rec['peak_auc']:.5f} ({rec['peak_epoch']}) | {rec['min_bce']:.5f} "
                  f"({rec['min_bce_epoch']}) | {on or '-'} | {rec['d_auc_5']:+.5f} / {rec['d_auc_3']:+.5f} | "
                  f"{rec['d_bce_5']:+.5f} / {rec['d_bce_3']:+.5f} | {rec['bce_final_minus_min']:+.5f} | {gap} |")
    lr = R[("E011", 1)]["lr"]
    print(f"   lr at the end of epochs 35 / 37 / 40: {lr[34]:.2e} / {lr[36]:.2e} / {lr[39]:.2e} (peak 4e-3)")
    print("   noise reference, seed SD (ddof 1) at epoch 40: " + "; ".join(
        f"{arm} AUC {sd40[arm]:.5f}, BCE {sd40_b[arm]:.5f}" for arm in CURVE_ARMS))
    out["curves"]["sd40"] = {"auc": sd40, "bce": sd40_b}
    print("   gap val BCE - running training BCE at epochs 10 / 20 / 30 / 40 (control and decay arms; seed range):")
    for arm in WD:
        g = np.array([[R[(arm, s)]["loss"][e - 1] - R[(arm, s)]["train"][e - 1] for e in (10, 20, 30, 40)] for s in SEEDS])
        out["curves"][f"{arm} gap_by_epoch"] = g.tolist()
        print(f"   {arm} {ARMS[arm][0]}: " + " / ".join(f"{g[:, i].min():+.4f} to {g[:, i].max():+.4f}" for i in range(4))
              + "; running training BCE at epoch 40 " + ", ".join(f"{R[(arm, s)]['train'][-1]:.4f}" for s in SEEDS))
    print("   over the anneal, epoch 30 to 40, per seed: change of the val BCE, of the running training BCE, and of their "
          "gap (control and decay arms)")
    for arm in WD:
        dv = [R[(arm, s)]["loss"][39] - R[(arm, s)]["loss"][29] for s in SEEDS]
        dt = [R[(arm, s)]["train"][39] - R[(arm, s)]["train"][29] for s in SEEDS]
        out["curves"][f"{arm} anneal_30_40"] = {"d_val_bce": dv, "d_train_bce": dt}
        print(f"   {arm} {ARMS[arm][0]}: val BCE " + ", ".join(f"{x:+.4f}" for x in dv) + "; running training BCE "
              + ", ".join(f"{x:+.4f}" for x in dt) + "; gap " + ", ".join(f"{a - b:+.4f}" for a, b in zip(dv, dt)))
    for arm in CURVE_ARMS:
        c = [out["curves"][f"{arm} s{s}"] for s in SEEDS]
        print(f"   {arm} {ARMS[arm][0]}: peaks at epochs {[x['peak_epoch'] for x in c]}, BCE minima at "
              f"{[x['min_bce_epoch'] for x in c]}; AUC e40 - e37 {', '.join(f'{x['d_auc_3']:+.5f}' for x in c)}, "
              f"e40 - e35 {', '.join(f'{x['d_auc_5']:+.5f}' for x in c)}; BCE e40 - min "
              f"{', '.join(f'{x['bce_final_minus_min']:+.5f}' for x in c)}")

    print("\n   (b) the decay series (lr 4e-3, cosine over 40 epochs with one warm-up epoch, min_lr 1e-5)")
    cfg = load_yaml(run_dir("E011", 1) / "config.yaml")
    base, sched = float(cfg["optim"]["lr"]), cfg["schedule"]["lr"]
    me = int(cfg["train"]["max_epochs"])
    steps = np.arange(STEPS_PER_EPOCH * me)
    lrs = np.array([lr_at(int(t), int(t // STEPS_PER_EPOCH), base, sched, STEPS_PER_EPOCH, me) for t in steps])
    sum_lr, mean_lr = float(lrs.sum()), float(lrs.mean())
    lr_end = {e: float(lrs[e * STEPS_PER_EPOCH - 1]) for e in (30, 35, 40)}
    out["decay"] = {"sum_lr": sum_lr, "mean_lr": mean_lr, "lr_end_of_epoch": lr_end, "arms": {}}
    print(f"   sum of lr over {len(lrs):,} steps {sum_lr:.1f}; mean lr {mean_lr:.3e} ({mean_lr / base:.3f} of the peak)")
    print("| record | wd | tau at peak lr (epochs) | tau at mean lr | tau at the lr of epochs 30 / 35 / 40 | whole-run shrink "
          "exp(-wd sum lr) | final val BCE | final val AUC | peak epochs |")
    print("|---|---|---|---|---|---|---|---|---|")
    for arm, wd in WD.items():
        tau = lambda lr_: 1.0 / (lr_ * wd * STEPS_PER_EPOCH)  # noqa: E731
        fb = msd([R[(arm, s)]["loss"][-1] for s in SEEDS])
        fa = msd([R[(arm, s)]["auc"][-1] for s in SEEDS])
        rec = {"wd": wd, "tau_peak": tau(base), "tau_mean": tau(mean_lr), "tau_end": {e: tau(v) for e, v in lr_end.items()},
               "shrink": math.exp(-wd * sum_lr), "final_bce": fb, "final_auc": fa,
               "peak_epochs": [out["curves"][f"{arm} s{s}"]["peak_epoch"] for s in SEEDS]}
        out["decay"]["arms"][arm] = rec
        print(f"| {arm} | {wd:g} | {rec['tau_peak']:.2f} | {rec['tau_mean']:.2f} | "
              + " / ".join(f"{rec['tau_end'][e]:.3g}" for e in (30, 35, 40))
              + f" | {rec['shrink']:.3g} | {fb[0]:.5f} +- {fb[1]:.5f} | {fa[0]:.5f} +- {fa[1]:.5f} | {rec['peak_epochs']} |")
    keys = list(WD)
    for a, b in zip(keys, keys[1:]):
        da = out["decay"]["arms"]
        dec = math.log10(WD[b] / WD[a])
        print(f"   {a} -> {b} ({dec:.2f} decades): val BCE {da[b]['final_bce'][0] - da[a]['final_bce'][0]:+.5f} "
              f"({(da[b]['final_bce'][0] - da[a]['final_bce'][0]) / dec:+.4f} per decade), val AUC "
              f"{da[b]['final_auc'][0] - da[a]['final_auc'][0]:+.5f} ({(da[b]['final_auc'][0] - da[a]['final_auc'][0]) / dec:+.4f}"
              f" per decade)")

    print("\n   (c) final weights (last.pt), first 20,000 validation rows: dead units per hidden layer (%) and weight "
          "norms (hidden layers 1-5, output)")
    out["final_layers"] = {}
    for arm in CURVE_ARMS:
        for s in SEEDS:
            L = layer_stats(run_dir(arm, s), "last", Xs)
            out["final_layers"][f"{arm} s{s}"] = L
            print(f"   {arm} s{s}: dead % " + " ".join(f"{100 * x['dead']:3.0f}" for x in L["layers"])
                  + " | median |pre-act| " + " ".join(f"{x['med_abs_pre']:.3g}" for x in L["layers"])
                  + " | norms " + " ".join(f"{v:.0f}" if v >= 10 else f"{v:.2f}" for v in L["weight_norms"].values())
                  + f" (all {L['weight_norm_total']:.0f})")
    for arm in CURVE_ARMS:
        Ls = [out["final_layers"][f"{arm} s{s}"] for s in SEEDS]
        dead = np.array([[x["dead"] for x in L["layers"]] for L in Ls])
        print(f"   {arm} {ARMS[arm][0]}: dead % per layer, seed range " + " / ".join(
            f"{100 * dead[:, i].min():.0f}-{100 * dead[:, i].max():.0f}" for i in range(dead.shape[1]))
              + f"; total weight norm {min(L['weight_norm_total'] for L in Ls):.0f}-{max(L['weight_norm_total'] for L in Ls):.0f}")


# ---------------------------------------------------------------- 3. where the passing arms gain
def bce_per_event(y: np.ndarray, z: np.ndarray) -> np.ndarray:
    return np.logaddexp(0.0, z) - y * z


def quantile_bins(x: np.ndarray, q: int = 10) -> np.ndarray:
    edges = np.quantile(x, np.linspace(0, 1, q + 1))
    return np.clip(np.searchsorted(edges, x, side="right") - 1, 0, q - 1)


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.corrcoef(a, b)[0, 1])


def section3(out: dict, threads: int) -> None:
    print("\n3. Where the passing arms gain (final weights; validation)")
    X, yf = load_split({"root": str(ROOT / "data/processed"), "protocol": "paper", "features": "all"}, "val")
    y = yf.astype(np.float64)
    arms = ("E011",) + GAIN_ARMS
    P: dict[tuple[str, int], np.ndarray] = {}  # stored scores
    Z: dict[tuple[str, int], np.ndarray] = {}  # checkpoint logits (float64)
    Lss: dict[tuple[str, int], np.ndarray] = {}  # per-event BCE from the logits
    checks = []
    for arm in arms:
        for s in SEEDS:
            d = run_dir(arm, s)
            sc = np.load(d / "eval/val_scores.npz")
            assert np.array_equal(sc["y"].astype(np.float64), y), f"{d}: labels differ"
            P[(arm, s)] = sc["score"].astype(np.float64)
            saved = torch.load(d / "checkpoints/last.pt", map_location="cpu", weights_only=True)
            Z[(arm, s)] = logits_of(model_from(d, saved["model"], "cpu"), X, "cpu")
            Lss[(arm, s)] = bce_per_event(y, Z[(arm, s)])
            val = json.loads((d / "eval/val.json").read_text())
            c = {"run": f"{ARMS[arm][1]}-s{s}", "auc_stored": roc_auc(y, P[(arm, s)]), "auc_val_json": val["auc"],
                 "auc_logits": roc_auc(y, Z[(arm, s)]), "bce_logits": float(Lss[(arm, s)].mean()), "bce_val_json": val["loss"],
                 "n_beyond_clip": int((np.abs(Z[(arm, s)]) > CLIP).sum()), "max_abs_logit": float(np.abs(Z[(arm, s)]).max())}
            assert abs(c["auc_stored"] - c["auc_val_json"]) < 1e-9, f"{c['run']}: stored scores != eval/val.json"
            assert abs(c["auc_logits"] - c["auc_stored"]) < 1e-4, f"{c['run']}: checkpoint does not reproduce the scores"
            assert abs(c["bce_logits"] - c["bce_val_json"]) < 1e-3, f"{c['run']}: checkpoint BCE != eval/val.json"
            checks.append(c)
    out["slices_checks"] = checks
    print(f"   checkpoint logits (CPU, float64) against the registered values, {len(checks)} runs: largest |AUC - stored| "
          f"{max(abs(c['auc_logits'] - c['auc_stored']) for c in checks):.1e}, largest |BCE - eval/val.json| "
          f"{max(abs(c['bce_logits'] - c['bce_val_json']) for c in checks):.1e}")
    for arm in arms:
        cs = [c for c in checks if c["run"].startswith(ARMS[arm][1])]
        print(f"   {arm}: events with |logit| > {CLIP:.2f} (beyond the stored-score clip) "
              + ", ".join(str(c["n_beyond_clip"]) for c in cs) + "; largest |logit| "
              + ", ".join(f"{c['max_abs_logit']:.0f}" for c in cs))
    P_dn = []
    for d in DN:
        sc = np.load(d / "eval/val_scores.npz")
        assert np.array_equal(sc["y"].astype(np.float64), y)
        P_dn.append(sc["score"].astype(np.float64))

    # (a) slices
    F = {n: i for i, n in enumerate(FEATURE_NAMES)}
    feats = ["m_jj", "m_jjj", "m_lv", "m_jlv", "m_bb", "m_wbb", "m_wwbb", "lepton_pt", "missing_energy_magnitude"]
    slices: dict[str, np.ndarray] = {f: quantile_bins(X[:, F[f]]) for f in feats}
    btag = [F[f"jet{j}_btag"] for j in range(1, 5)]
    slices["n_btag"] = np.minimum((X[:, btag] > 0).sum(axis=1), 3)
    # events on which any control seed has a logit beyond the stored-score clip: a few hundred per seed, with |logit| up
    # to thousands, so in a small slice one such error can dominate the slice's mean BCE
    beyond = np.any([np.abs(Z[("E011", s)]) > CLIP for s in SEEDS], axis=0)
    out["slices"] = {"n_beyond_clip_any_control_seed": int(beyond.sum())}
    rows = []
    for name, idx in slices.items():
        for b in np.unique(idx):
            m = idx == b
            mb = m & ~beyond
            r = {"slice": name, "bin": int(b), "n": int(m.sum()), "n_bulk": int(mb.sum()), "pos": float(y[m].mean())}
            if name != "n_btag":
                r["range"] = (float(X[m, F[name]].min()), float(X[m, F[name]].max()))
            cb = [float(Lss[("E011", s)][m].mean()) for s in SEEDS]
            cbb = [float(Lss[("E011", s)][mb].mean()) for s in SEEDS]
            ca = [roc_auc(y[m], P[("E011", s)][m]) for s in SEEDS]
            r["ctrl_bce_seeds"], r["ctrl_auc_seeds"] = cb, ca
            r["ctrl_bce"], r["ctrl_bce_bulk"], r["ctrl_auc"] = float(np.mean(cb)), float(np.mean(cbb)), float(np.mean(ca))
            r["ctrl_share_beyond"] = float(np.mean([Lss[("E011", s)][m & beyond].sum() / Lss[("E011", s)][m].sum()
                                                    for s in SEEDS]))
            r["dn_auc"] = float(np.mean([roc_auc(y[m], p[m]) for p in P_dn]))
            for arm in GAIN_ARMS:
                r[f"{arm}_dbce"] = [float(Lss[(arm, s)][m].mean()) - cb[i] for i, s in enumerate(SEEDS)]
                r[f"{arm}_dbce_bulk"] = [float(Lss[(arm, s)][mb].mean()) - cbb[i] for i, s in enumerate(SEEDS)]
                r[f"{arm}_auc_seeds"] = [roc_auc(y[m], P[(arm, s)][m]) for s in SEEDS]
                r[f"{arm}_dauc"] = [a_ - ca[i] for i, a_ in enumerate(r[f"{arm}_auc_seeds"])]
            rows.append(r)
    out["slices"]["rows"] = rows
    n_sl = len(rows)
    n_bt = sum(r["slice"] == "n_btag" for r in rows)

    def binlab(r: dict) -> str:
        return f"{r['bin'] + 1} ({r['range'][0]:.3g}-{r['range'][1]:.3g})" if "range" in r else f"{r['bin']}"

    print(f"\n   (a) {n_sl} slices: validation deciles of {len(feats)} features, and the number of b-tagged jets "
          f"({n_bt} values occur). val BCE (all events) and AUC: control (mean of 3 seeds), each arm minus the control "
          f"(mean of the 3 seed pairs), and E003's DN AUC minus the control's (DN: mean of 5 seeds)")
    hdr = " | ".join(f"dBCE {a}" for a in GAIN_ARMS) + " | " + " | ".join(f"dAUC {a}" for a in GAIN_ARMS)
    print(f"| slice | bin (range) | n | control BCE | {hdr} | control AUC | DN - control AUC |")
    print("|---|---|---|---|" + "---|" * (2 * len(GAIN_ARMS)) + "---|---|")
    for r in rows:
        print(f"| {r['slice']} | {binlab(r)} | {r['n']} | {r['ctrl_bce']:.4f} | "
              + " | ".join(f"{np.mean(r[f'{a}_dbce']):+.4f}" for a in GAIN_ARMS) + " | "
              + " | ".join(f"{np.mean(r[f'{a}_dauc']):+.4f}" for a in GAIN_ARMS)
              + f" | {r['ctrl_auc']:.4f} | {r['dn_auc'] - r['ctrl_auc']:+.4f} |")
    print(f"\n   val BCE per slice without the {int(beyond.sum())} events on which a control seed has |logit| > {CLIP:.2f} "
          f"(bulk): control BCE per seed (all events), the share of the control's slice BCE from those events, the "
          f"control's bulk BCE, and each arm minus the control on the bulk")
    print("| slice | bin | control BCE s1 / s2 / s3 (all) | share from beyond-clip events | control BCE (bulk) | "
          + " | ".join(f"dBCE bulk {a}" for a in GAIN_ARMS) + " |")
    print("|---|---|---|---|---|" + "---|" * len(GAIN_ARMS))
    for r in rows:
        print(f"| {r['slice']} | {binlab(r).split(' ')[0]} | " + " / ".join(f"{x:.4f}" for x in r["ctrl_bce_seeds"])
              + f" | {r['ctrl_share_beyond']:.0%} | {r['ctrl_bce_bulk']:.4f} | "
              + " | ".join(f"{np.mean(r[f'{a}_dbce_bulk']):+.4f}" for a in GAIN_ARMS) + " |")

    print(f"\n   summaries over the {n_sl} slices:")
    dn_lead = np.array([r["dn_auc"] - r["ctrl_auc"] for r in rows])
    out["slices"]["summary"] = {}

    def lab(i: int) -> str:
        r = rows[i]
        return f"{r['slice']} {r['bin'] + (1 if r['slice'] != 'n_btag' else 0)}"

    for arm in GAIN_ARMS:
        dauc = np.array([np.mean(r[f"{arm}_dauc"]) for r in rows])
        dbce = np.array([np.mean(r[f"{arm}_dbce"]) for r in rows])
        dbb = np.array([np.mean(r[f"{arm}_dbce_bulk"]) for r in rows])
        agree_auc = int(sum(all(x > 0 for x in r[f"{arm}_dauc"]) for r in rows))
        agree_bce = int(sum(all(x < 0 for x in r[f"{arm}_dbce"]) for r in rows))
        agree_bb = int(sum(all(x < 0 for x in r[f"{arm}_dbce_bulk"]) for r in rows))
        lo, hi = int(dauc.argmin()), int(dauc.argmax())
        overall_auc = np.mean([roc_auc(y, P[(arm, s)]) - roc_auc(y, P[("E011", s)]) for s in SEEDS])
        overall_bce = np.mean([Lss[(arm, s)].mean() - Lss[("E011", s)].mean() for s in SEEDS])
        overall_bulk = np.mean([Lss[(arm, s)][~beyond].mean() - Lss[("E011", s)][~beyond].mean() for s in SEEDS])
        rec = {"overall_dauc": float(overall_auc), "overall_dbce": float(overall_bce), "overall_dbce_bulk": float(overall_bulk),
               "dauc_min": float(dauc.min()), "dauc_median": float(np.median(dauc)), "dauc_max": float(dauc.max()),
               "dbce_min": float(dbce.min()), "dbce_median": float(np.median(dbce)), "dbce_max": float(dbce.max()),
               "dbce_bulk_min": float(dbb.min()), "dbce_bulk_median": float(np.median(dbb)), "dbce_bulk_max": float(dbb.max()),
               "slices_auc_up_all_seeds": agree_auc, "slices_bce_down_all_seeds": agree_bce,
               "slices_bulk_bce_down_all_seeds": agree_bb, "corr_with_dn_lead": pearson(dauc, dn_lead),
               "share_of_dn_lead_closed_median": float(np.median(dauc / dn_lead)),
               "share_of_dn_lead_closed_range": (float((dauc / dn_lead).min()), float((dauc / dn_lead).max()))}
        out["slices"]["summary"][arm] = rec
        print(f"   {arm} {ARMS[arm][0]}: overall dAUC {overall_auc:+.5f}, dBCE {overall_bce:+.5f} (bulk {overall_bulk:+.5f}); "
              f"per slice dAUC {dauc.min():+.4f} ({lab(lo)}) to {dauc.max():+.4f} ({lab(hi)}), median {np.median(dauc):+.4f}, "
              f"higher in all 3 seed pairs in {agree_auc}/{n_sl}; dBCE all events {dbce.min():+.4f} to {dbce.max():+.4f} "
              f"(median {np.median(dbce):+.4f}; lower in all 3 pairs in {agree_bce}/{n_sl}), bulk {dbb.min():+.4f} "
              f"({lab(int(dbb.argmin()))}) to {dbb.max():+.4f} ({lab(int(dbb.argmax()))}) (median {np.median(dbb):+.4f}; lower "
              f"in all 3 pairs in {agree_bb}/{n_sl}); correlation over slices of dAUC with the DN's lead "
              f"{rec['corr_with_dn_lead']:+.2f}; share of the DN's lead closed per slice {rec['share_of_dn_lead_closed_range'][0]:.2f}"
              f" to {rec['share_of_dn_lead_closed_range'][1]:.2f} (median {rec['share_of_dn_lead_closed_median']:.2f})")
    print(f"   the DN's lead over the control per slice: {dn_lead.min():+.4f} to {dn_lead.max():+.4f} (median "
          f"{np.median(dn_lead):+.4f})")
    # correlation over slices of the arms' AUC gains: (i) seed means against the same control (shares the control's
    # slice noise); (ii) each gain against its own control seed, the two gains against different control seeds (s != s'),
    # beside the same correlation between two seeds of one arm
    for a, b in itertools.combinations(PASSING, 2):
        da = np.array([np.mean(r[f"{a}_dauc"]) for r in rows])
        db = np.array([np.mean(r[f"{b}_dauc"]) for r in rows])
        out["slices"]["summary"][f"corr {a} {b}"] = pearson(da, db)

    def slice_corr(a: str, b: str) -> float:
        pairs = [(s, t) for s in SEEDS for t in SEEDS if s != t] if a != b else list(itertools.combinations(SEEDS, 2))
        return float(np.mean([pearson(np.array([r[f"{a}_dauc"][s - 1] for r in rows]),
                                      np.array([r[f"{b}_dauc"][t - 1] for r in rows])) for s, t in pairs]))

    SC = {(a, b): slice_corr(a, b) for a in PASSING for b in PASSING if PASSING.index(a) <= PASSING.index(b)}
    out["slices"]["summary"]["slice_corr_independent_seeds"] = {f"{a} {b}": v for (a, b), v in SC.items()}
    print(f"   correlation over the {n_sl} slices of the arms' dAUC (seed means, same control): " + ", ".join(
        f"{a}-{b} {out['slices']['summary'][f'corr {a} {b}']:+.2f}" for a, b in itertools.combinations(PASSING, 2)))
    print("   the same with independent control seeds (s != s'), and within an arm (two seeds), with the ratio r_AB / "
          "sqrt(r_AA r_BB): " + "; ".join(
              f"{a}-{b} {v:+.2f}" + ("" if a == b else f" (ratio {v / math.sqrt(SC[(a, a)] * SC[(b, b)]):.2f})")
              for (a, b), v in SC.items()))
    # tails against the middle, per continuous feature: deciles 1 and 10 against 2-9
    for arm in GAIN_ARMS:
        t, mid = [], []
        for r in rows:
            if r["slice"] == "n_btag":
                continue
            (t if r["bin"] in (0, 9) else mid).append(np.mean(r[f"{arm}_dauc"]))
        out["slices"]["summary"][arm]["dauc_tails_mean"] = float(np.mean(t))
        out["slices"]["summary"][arm]["dauc_middle_mean"] = float(np.mean(mid))
    print("   mean dAUC in the outer deciles (1 and 10) / the middle deciles (2-9) of the 9 features: " + ", ".join(
        f"{a} {out['slices']['summary'][a]['dauc_tails_mean']:+.4f} / {out['slices']['summary'][a]['dauc_middle_mean']:+.4f}"
        for a in GAIN_ARMS))

    # (b) concentration of the BCE gain
    print("\n   (b) where the BCE gain sits (seed means of the per-event BCE; events ranked by the control's)")
    Lc = np.mean([Lss[("E011", s)] for s in SEEDS], axis=0)
    beyond = np.any([np.abs(Z[("E011", s)]) > CLIP for s in SEEDS], axis=0)
    order = np.argsort(-Lc)
    out["concentration"] = {"n_beyond_clip_any_control_seed": int(beyond.sum())}
    print(f"   events on which a control seed has |logit| > {CLIP:.2f}: {beyond.sum()} ({beyond.mean():.2%})")
    for arm in GAIN_ARMS:
        La = np.mean([Lss[(arm, s)] for s in SEEDS], axis=0)
        g = Lc - La  # positive: the arm's loss is lower
        G = float(g.sum())
        rec = {"total_gain_per_event": G / len(g)}
        parts = []
        for q in (0.001, 0.01, 0.1):
            k = int(round(q * len(g)))
            rec[f"share_top_{q}"] = float(g[order[:k]].sum() / G)
            parts.append(f"top {q:.1%}: {rec[f'share_top_{q}']:.0%}")
        rec["share_beyond_clip"] = float(g[beyond].sum() / G)
        rec["bulk_gain_per_event"] = float(g[~beyond].mean())
        out["concentration"][arm] = rec
        print(f"   {arm} {ARMS[arm][0]}: mean BCE reduction {G / len(g):+.5f}; share from the control's highest-loss "
              f"events, {', '.join(parts)}; from events beyond the clip {rec['share_beyond_clip']:.0%}; mean reduction on "
              f"the other events {rec['bulk_gain_per_event']:+.5f}")

    # (c) do two arms gain on the same events?
    print("\n   (c) correlation over events of the loss changes (arm - its control seed); different control seeds for "
          "the two changes (s != s'); within an arm: two seeds against their own control seeds")
    D = {(arm, s): Lss[(arm, s)] - Lss[("E011", s)] for arm in PASSING for s in SEEDS}
    bulk = ~beyond
    Rk = {k: rankdata(v) for k, v in D.items()}
    Rkb = {k: rankdata(v[bulk]) for k, v in D.items()}

    def mean_corr(a: str, b: str, kind: str, sub: str) -> float:
        pairs = [(s, t) for s in SEEDS for t in SEEDS if s != t] if a != b else list(itertools.combinations(SEEDS, 2))
        vals = []
        for s, t in pairs:
            if kind == "pearson":
                u, v = (D[(a, s)], D[(b, t)]) if sub == "all" else (D[(a, s)][bulk], D[(b, t)][bulk])
            else:
                u, v = (Rk[(a, s)], Rk[(b, t)]) if sub == "all" else (Rkb[(a, s)], Rkb[(b, t)])
            vals.append(pearson(u, v))
        return float(np.mean(vals))

    out["event_corr"] = {}
    for sub in ("all", "bulk"):
        for kind in ("pearson", "spearman"):
            M = {(a, b): mean_corr(a, b, kind, sub) for a in PASSING for b in PASSING if PASSING.index(a) <= PASSING.index(b)}
            out["event_corr"][f"{kind} {sub}"] = {f"{a} {b}": v for (a, b), v in M.items()}

            def ratio(a: str, b: str) -> str:  # only where both arms' own changes reproduce across seeds
                ra, rb = M[(a, a)], M[(b, b)]
                return f" (ratio {M[(a, b)] / math.sqrt(ra * rb):.2f})" if min(ra, rb) > 0.02 else " (ratio -)"
            print(f"   {kind}, {sub} events" + (" (no control seed beyond the clip)" if sub == "bulk" else "") + ": "
                  + "; ".join(f"{a}-{b} {M[(a, b)]:+.3f}" + ("" if a == b else ratio(a, b)) for (a, b) in M))

    # (d) ensembles (diagnostic only)
    print("\n   (d) mean-score ensembles on validation (diagnostic; as `labmind ensemble`)")
    out["ensembles"] = {}

    def ens(members: list[tuple[str, int]]) -> dict:
        p = np.mean([P[m] for m in members], axis=0)
        aucs = [roc_auc(y, P[m]) for m in members]
        best = members[int(np.argmax(aucs))]
        dt = delong_test(y, P[best], p)
        return {"members": [f"{ARMS[a][1]}-s{s}" for a, s in members], "auc": roc_auc(y, p), "best_member_auc": max(aucs),
                "diff": dt.get("diff", roc_auc(y, p) - max(aucs)), "se": dt.get("se"), "z": dt.get("z")}

    groups = {"E014 + E017": [[("E014", s), ("E017", t)] for s in SEEDS for t in SEEDS],
              "E014 + E014": [[("E014", s), ("E014", t)] for s, t in itertools.combinations(SEEDS, 2)],
              "E017 + E017": [[("E017", s), ("E017", t)] for s, t in itertools.combinations(SEEDS, 2)],
              "E014 + E018": [[("E014", s), ("E018", t)] for s in SEEDS for t in SEEDS],
              "E018 + E018": [[("E018", s), ("E018", t)] for s, t in itertools.combinations(SEEDS, 2)]}
    for g, lst in groups.items():
        res = [ens(m) for m in lst]
        out["ensembles"][g] = res
        a = np.array([r["auc"] for r in res])
        dd = np.array([r["diff"] for r in res])
        print(f"   {g} ({len(res)} pairs): ensemble val AUC {a.min():.5f}-{a.max():.5f} (mean {a.mean():.5f}); against the "
              f"better member {dd.min():+.5f} to {dd.max():+.5f}")


# ---------------------------------------------------------------- 4. EMA readouts
def section4(out: dict) -> None:
    print("\n4. EMA readouts at the stop (eval/val@ema<k>.json) minus the final weights (eval/val.json)")
    out["ema"] = {}
    print("| record | seed | ema1 - final BCE / AUC | ema5 - final BCE / AUC | ema5 AUC - peak AUC |")
    print("|---|---|---|---|---|")
    for arm in ARMS:
        for s in SEEDS:
            d = run_dir(arm, s)
            f = json.loads((d / "eval/val.json").read_text())
            e = {k: json.loads((d / f"eval/val@{k}.json").read_text()) for k in ("ema1", "ema5")}
            pk = float(read(d)["auc"].max())
            rec = {k: {"dbce": e[k]["loss"] - f["loss"], "dauc": e[k]["auc"] - f["auc"]} for k in e}
            rec["ema5_minus_peak_auc"] = e["ema5"]["auc"] - pk
            out["ema"][f"{arm} s{s}"] = rec
            print(f"| {arm} | {s} | {rec['ema1']['dbce']:+.5f} / {rec['ema1']['dauc']:+.5f} | {rec['ema5']['dbce']:+.5f} / "
                  f"{rec['ema5']['dauc']:+.5f} | {rec['ema5_minus_peak_auc']:+.5f} |")
    for arm in ARMS:
        r = [out["ema"][f"{arm} s{s}"] for s in SEEDS]
        print(f"   {arm} {ARMS[arm][0]}: ema5 - final BCE {min(x['ema5']['dbce'] for x in r):+.5f} to "
              f"{max(x['ema5']['dbce'] for x in r):+.5f}, AUC {min(x['ema5']['dauc'] for x in r):+.5f} to "
              f"{max(x['ema5']['dauc'] for x in r):+.5f}; ema1 - final BCE {min(x['ema1']['dbce'] for x in r):+.5f} to "
              f"{max(x['ema1']['dbce'] for x in r):+.5f}")


# ---------------------------------------------------------------- 5. figures
def fig_curves(out_dir: Path) -> None:
    R = {(arm, s): read(run_dir(arm, s)) for arm in ARMS for s in SEEDS}
    with plots.style() as Figure:
        fig = Figure(figsize=(11.0, 7.6), layout="constrained")
        axes = fig.subplots(2, 2)
        spec = ((0, "auc", "validation AUC (higher is better)", (0.48, 0.90), None),
                (1, "loss", "validation BCE (lower is better)", (0.415, 0.705), None),
                (0, "auc", "validation AUC (higher is better)", (0.858, 0.8865), 10),
                (1, "loss", "validation BCE (lower is better)", (0.420, 0.470), 10))
        for i, (col, key, ylab, ylim, x0) in enumerate(spec):
            ax = axes[i // 2, col]
            for arm in ARMS:
                M = np.array([R[(arm, s)][key] for s in SEEDS])
                ep = R[(arm, 1)]["epoch"]
                lab = f"{ARMS[arm][0]} ({arm}, {VERDICT[arm]})"
                ax.fill_between(ep, M.min(0), M.max(0), color=COLOR[arm], alpha=0.14, lw=0, zorder=2)
                ax.plot(ep, M.mean(0), color=COLOR[arm], lw=1.5, ls=LS[arm], zorder=3 if arm != "E011" else 4,
                        label=lab if i == 0 else None)
            ax.set_ylim(*ylim)
            ax.set_xlim(x0 or 0.5, 40.5)
            ax.set_xlabel("epoch")
            ax.set_ylabel(ylab)
            ax.ticklabel_format(axis="y", useOffset=False)
        axes[0, 0].set_title("(a) validation AUC, every arm", loc="left", fontsize=10)
        axes[0, 1].set_title("(b) validation BCE, every arm", loc="left", fontsize=10)
        axes[1, 0].set_title("(c) validation AUC, epochs 10-40", loc="left", fontsize=10)
        axes[1, 1].set_title("(d) validation BCE, epochs 10-40", loc="left", fontsize=10)
        axes[0, 0].text(39.5, 0.515, "dropout 0.1 and 0.2: constant output (AUC 0.5) in every seed,\nfrom epochs 5-7 "
                        "(dropout 0.1) and epoch 5 (dropout 0.2)", fontsize=7.5, color=plots.INK_2, ha="right", va="bottom")
        axes[1, 0].text(39.5, 0.8585, "dropout arms off the axis (AUC 0.5)", fontsize=7.5, color=plots.INK_2, ha="right",
                        va="bottom")
        axes[1, 1].text(10.5, 0.4208, "dropout arms off the axis (BCE 0.6913)", fontsize=7.5, color=plots.INK_2,
                        ha="left", va="bottom")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncol=4, fontsize=7.8)
        print(plots.save(fig, out_dir / "i002-screen-curves"))


def fig_final(out_dir: Path) -> None:
    vals = {arm: {k: [json.loads((run_dir(arm, s) / "eval/val.json").read_text())[k] for s in SEEDS]
                  for k in ("loss", "auc")} for arm in ARMS}
    cb, sb = msd(vals["E011"]["loss"])
    ca, sa = msd(vals["E011"]["auc"])
    order = list(ARMS)
    ys = np.arange(len(order))[::-1].astype(float)
    with plots.style() as Figure:
        fig = Figure(figsize=(10.4, 4.6), layout="constrained")
        axes = fig.subplots(1, 2, sharey=True)
        panels = ((axes[0], "loss", "val BCE of the final weights (lower is better)", (0.418, 0.4705)),
                  (axes[1], "auc", "val AUC of the final weights (higher is better)", (0.8665, 0.8865)))
        for ax, key, xlab, xlim in panels:
            ax.grid(axis="y", visible=False)
            for arm, yv in zip(order, ys):
                v = np.array(vals[arm][key])
                color = plots.BASELINE_COLOR if arm == "E011" else plots.PALETTE[0]
                if not (xlim[0] < v.mean() < xlim[1]):  # the collapsed dropout arms: a marker at the edge, text in
                    # the part of the row that no reference line crosses
                    edge = xlim[1] - 0.0008 if key == "loss" else xlim[0] + 0.0003  # inside the spine
                    ax.plot([edge], [yv], marker=">" if key == "loss" else "<", color=color, ms=6, clip_on=False)
                    if key == "loss":
                        ax.text(xlim[0] + 0.0012, yv, f"constant output, {v.mean():.4f} (3 seeds) →", ha="left",
                                va="center", fontsize=7.5, color=plots.INK_2)
                    else:
                        ax.text(0.8752, yv, f"← constant output, {v.mean():.4f} (3 seeds)", ha="left", va="center",
                                fontsize=7.5, color=plots.INK_2)
                    continue
                jitter = np.linspace(-0.13, 0.13, v.size)
                ax.scatter(v, yv + jitter, s=14, color=color, alpha=0.55, lw=0, zorder=2)
                ax.errorbar(v.mean(), yv, xerr=v.std(ddof=1), fmt="o", color=color, ms=7, mec=plots.SURFACE, mew=1.5,
                            elinewidth=1.5, capsize=0, zorder=3)
            ref = cb if key == "loss" else ca
            ax.axvline(ref, color=plots.BASELINE_COLOR, lw=0.8, ls=(0, (3, 3)), zorder=1)
            thr = cb - 2 * sb if key == "loss" else ca - sa
            ax.axvline(thr, color=plots.INK, lw=1.0, ls="-.", zorder=1)
            ax.set_xlim(*xlim)
            ax.set_xlabel(xlab)
            ax.ticklabel_format(axis="x", useOffset=False)
            ax.set_ylim(-0.6, len(order) + 0.45)  # headroom above the control's row for the line labels
        top = len(order) + 0.38
        axes[0].text(cb - 2 * sb - 0.0004, top, f"rule threshold {cb - 2 * sb:.5f}\n(control mean - 2 seed SD)",
                     fontsize=7.2, color=plots.INK_2, ha="right", va="top")
        axes[0].text(cb + 0.0004, top, f"control mean\n{cb:.5f}", fontsize=7.2, color=plots.INK_2, ha="left", va="top")
        axes[1].text(ca - sa - 0.0002, top, f"rule floor {ca - sa:.5f}\n(control mean - 1 seed SD)",
                     fontsize=7.2, color=plots.INK_2, ha="right", va="top")
        axes[1].text(ca + 0.0002, top, f"control mean\n{ca:.5f}", fontsize=7.2, color=plots.INK_2, ha="left", va="top")
        axes[0].set_yticks(ys)
        axes[0].set_yticklabels([f"{ARMS[a][0]} ({a}): {VERDICT[a]}" for a in order])
        axes[0].tick_params(axis="y", length=0)
        axes[1].tick_params(axis="y", length=0)
        axes[0].set_title("(a) issue metric: val BCE", loc="left", fontsize=10)
        axes[1].set_title("(b) primary metric: val AUC", loc="left", fontsize=10)
        print(plots.save(fig, out_dir / "i002-screen-final-weights"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--json", help="write the numbers to this file")
    ap.add_argument("--threads", type=int, default=3, help="CPU threads (q007 keeps the GPU and a performance core)")
    ap.add_argument("--only", default="0,1,2,3,4,5", help="comma-separated sections to run")
    ap.add_argument("--figures-dir", default=str(FIG))
    args = ap.parse_args()
    only = {int(x) for x in args.only.split(",")}
    torch.set_num_threads(args.threads)
    from threadpoolctl import threadpool_limits

    out: dict = {}
    with threadpool_limits(args.threads):
        Xv = np.load(ROOT / "data/processed/X.npy", mmap_mode="r")
        a, _ = PAPER_RANGES["val"]
        Xs = torch.from_numpy(np.array(Xv[a:a + 20_000], dtype=np.float32))
        if 0 in only:
            section0(out)
        if 1 in only:
            section1(out, Xs)
        if 2 in only:
            section2(out, Xs)
        if 3 in only:
            section3(out, args.threads)
        if 4 in only:
            section4(out)
        if 5 in only:
            fig_curves(Path(args.figures_dir))
            fig_final(Path(args.figures_dir))
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

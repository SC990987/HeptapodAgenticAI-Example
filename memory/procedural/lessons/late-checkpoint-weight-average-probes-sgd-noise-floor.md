---
type: lesson
id: late-checkpoint-weight-average-probes-sgd-noise-floor
title: Average the weights of two late checkpoints to test whether a run is limited
  by SGD noise
kind: strategy
status: supported
scope: [higgs, tanh-mlp, sgd-momentum, baldi2014-schedule]
evidence: [E001-reproduce-table-1-dn-complete-under-both, 'run:baldi2014-dn-all-200/e5ba492053-s1',
  'run:baldi2014-dn-all-200/e5ba492053-s2', E002-train-the-paper-protocol-dn-to-the-publi,
  'run:baldi2014-dn-all-published/21642f2c1e-s1', 'run:baldi2014-dn-all-published/21642f2c1e-s2']
sources: ['arxiv:2310.07831']
created: '2026-12-10'
updated: '2026-12-11'
---

## Lesson
Before calling a plateaued SGD run converged, average the weights of two of its late checkpoints and score the
average on validation; it takes seconds and no training. If the average beats both checkpoints, the two
checkpoints lie in one basin and make partly different errors, which is consistent with iterate noise.
Supported by E002 (2026-12-11): the weight-average gap shrank as the effective step annealed, and annealing to
the lr floor gained 4-5 times what the probe showed at epoch 200. The probe detects the state; it does not size the gain.

## When it applies (and when it does not)
- Applies to checkpoints of one continuous run, a few epochs apart, late in training. They then lie in one
  basin: in E001 the weight average and the prediction average agreed to 5e-5 AUC.
- Does not apply across seeds or across restarts. Different seeds do not lie in one basin; average their
  predictions instead (`labmind ensemble`).
- If one of the checkpoints was selected on validation (`best`), the average carries part of that selection
  bias. Compare it with the selected endpoint or with the late-epoch mean, not with the non-selected endpoint,
  which the selection inflates. Better, average two non-selected snapshots (`runtime.keep_snapshots`).
- Other signs of the same state, seen in E001: a plateau while the effective step lr/(1−μ) stops falling;
  epoch-to-epoch val AUC noise on a fixed validation set; seeds whose mean predicted probability is offset from
  the base rate in opposite directions.
- Measured only on the HIGGS 4×300 tanh DN with SGD and momentum (2 seeds; E001, E002). There a +0.004 probe
  preceded a +0.018 anneal: do not read the probe as an estimate of what annealing will give.
- The gain from annealing depends on the problem (none on DLRM in arxiv:2310.07831, Table `tab:classical`); the
  probe says the run is noise-limited, not how much a schedule change will return.

## Evidence
- E001, `analysis/e001_val_slices.py`, validation only. Averaging the weights of the best and final
  checkpoints:
  - run:baldi2014-dn-all-200/e5ba492053-s1 (epochs 181 and 200): val AUC 0.8682, against 0.8662 (best) and
    0.8631 (final);
  - run:baldi2014-dn-all-200/e5ba492053-s2 (epochs 195 and 200): val AUC 0.8709, against 0.8685 (best) and
    0.8669 (final).
  - Gains: +0.0020 and +0.0025 over the val-selected best, +0.0036 and +0.0041 over the mean of epochs 181-200
    (0.8647 and 0.8668); +0.0051 and +0.0041 over final, a comparison inflated by the selection of `best`. The DeLong SE of a
    paired difference here is about 0.0002.
- At epoch 200 the effective step was 0.092, rising from its minimum of 0.071 at epoch 172.
- Val AUC moved with sd 0.0009 from epoch to epoch over epochs 181-200.
- The mean predicted probability was 0.518 (s1) and 0.549 (s2), against 0.530 observed.
- E002 (2026-12-11; run:baldi2014-dn-all-published/21642f2c1e-s1 and -s2, the same seeds continued from epoch
  200 under the authors' 2014 stopping rule to epochs 893 / 885; `analysis/e002_curves.py`,
  `analysis/e002_val_slices.py`, validation only):
  - Annealing the effective step from 0.092 to its 1e-4 floor raised val AUC from 0.8631 / 0.8669 to
    0.8807 / 0.8857: +0.0176 / +0.0189 (paired DeLong z 76 / 79), 4-5 times the probe's +0.0036 / +0.0041.
  - A 1-epoch weight EMA logged during training was +0.0062 / +0.0070 above the live weights at epochs 201-205
    (step 0.086), +0.0010 / +0.0012 at epochs 351-400 (step 0.003) and +0.00005 at the floor (log-log slope on
    the step 0.58 / 0.59 over epochs 201-450). Step and epoch move together over epochs 201-541 (the step falls
    by e^-0.02 per epoch), so the slope cannot separate them; the observation that discriminates is that the gap
    stays flat once the step stops falling at the floor.
  - At the stop the EMAs add only +0.000050 / +0.000043 (paired DeLong z 4.0 / 3.5): the probe reads "no
    noise" once the step has annealed.
  - The opposite calibration offsets vanished (mean predicted probability 0.5273 / 0.5259, ECE 0.0036 / 0.0048,
    against 0.0125 / 0.0186 at epoch 200), and the 2-seed ensemble's gain over the better seed fell from +0.0036
    to +0.0006: both are consistent with iterate noise, though any global improvement would also produce them.
  - E002's evidence is for the EMA variant. The two-checkpoint probe itself was not re-run at the stop
    (averaging `epoch_0875.pt` with `last.pt` would do it in seconds).

## How to apply
- Load two `checkpoints/*.pt` state dicts, average them key by key, and score the validation split. See
  `analysis/e001_val_slices.py`, section 4: it only reads checkpoints and writes nothing into run directories.
- Keep a few late snapshots (`runtime.keep_snapshots`) so that the probe does not depend on the val-selected
  `best`.
- During training, a weight EMA gives the same reading continuously (`train.ema_windows_epochs`, logged as
  `auc_ema<k>`): when EMA minus live falls to the paired DeLong SE (about 1e-5 to 2e-4 here), iterate noise no
  longer limits the run.

---
type: lesson
id: late-checkpoint-weight-average-probes-sgd-noise-floor
title: Average the weights of two late checkpoints to test whether a run is limited
  by SGD noise
kind: strategy
status: hypothesis
scope: [mlp, sgd-momentum, tabular]
evidence: [E001-reproduce-table-1-dn-complete-under-both, 'run:baldi2014-dn-all-200/e5ba492053-s1',
  'run:baldi2014-dn-all-200/e5ba492053-s2']
sources: []
created: '2026-12-10'
updated: '2026-12-10'
---

## Lesson
Before calling a plateaued SGD run converged, average the weights of two of its late checkpoints and score the
average on validation; it takes seconds and no training. If the average beats both checkpoints, the two
checkpoints lie in one basin and make partly different errors, which is consistent with iterate noise.
Hypothesis, untested until I001's run past epoch 200: the noise is set by the step size, and annealing the
effective step or averaging iterates gains at least that much.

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
- Measured only on the HIGGS 4×300 tanh DN with SGD and momentum (2 seeds). The size of the gain from full
  annealing is not yet measured (I001-dn-complete-below-table-1).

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

## How to apply
- Load two `checkpoints/*.pt` state dicts, average them key by key, and score the validation split. See
  `analysis/e001_val_slices.py`, section 4: it only reads checkpoints and writes nothing into run directories.
- Keep a few late snapshots (`runtime.keep_snapshots`) so that the probe does not depend on the val-selected
  `best`.

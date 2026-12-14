---
type: experiment
id: E014-weight-decay-2e-2-against-1e-4-for-the-l
title: Weight decay 2e-2 against 1e-4 for the lr 4e-3 modern MLP
status: queued
result: pending
hypothesis: Weight decay 2e-2 (an AdamW averaging timescale of 1.3 epochs instead
  of 256) lowers the final-weights val BCE of the lr 4e-3 modern MLP below E011's
  by more than twice E011's seed SD in the 3-seed mean and in all 3 seed pairs, without
  lowering the mean val AUC by more than one E011 seed SD
stage: screening
baseline: E011-i002-screen-control-the-lr-4e-3-modern-m
runs: []
queue: queue/q008-i002-screen.yaml
sources: ['arxiv:2405.13698', 'arxiv:1711.05101', 'arxiv:2407.04491', 'arxiv:2509.14786',
  I002-modern-mlp-peaks-early-then-memorizes]
tags: [modern, screening, I002, weight-decay]
date: '2026-12-14'
---

## Hypothesis and prediction
With PyTorch's AdamW the weights are an exponential moving average of recent updates, with timescale tau_epoch = 1 /
(lr x wd x steps per epoch) (arxiv:2405.13698, Eq. `eq:tauepoch`). At lr 4e-3 and 9,765 steps per epoch, the
control's wd 1e-4 gives 256 epochs, six times the 40-epoch run, so the weights keep the updates that fitted
individual rows (I002 Diagnosis). Weight decay 2e-2 gives 1.3 epochs, near the short end of the range the paper
observed to be optimal for multi-epoch training (between one epoch and the run length, l.984; wd 6.4e-4 to 2.6e-2
here) and at the upper end of the normalized rule of arxiv:1711.05101 (torch wd 0.01-0.02 here).

Prediction: the final-weights val BCE falls below E011's in every seed, and the fixed-weight gap shrinks. Stronger
decay also shrinks the logits of this unnormalized MLP, so part of a BCE gain may be calibration; the AUC condition
and the recalibrated BCE separate the two. Too strong a decay can underfit: the training BCE rises and the val AUC
falls, which the AUC condition catches.

Decision rule (the common rule of the I002 screen, E011): supported if the 3-seed mean val BCE of the final weights
is below E011's by more than twice E011's seed SD, lower than E011's in all 3 seed pairs, and the mean val AUC of
the final weights is no lower than E011's mean minus one E011 seed SD; refuted if the mean val BCE is not below
E011's; inconclusive otherwise. Among the decay arms that pass (E012-E014), the one with the largest BCE drop is the
decay candidate; it is rerun at 120 epochs before any final model, since high decay can move the overfitting point
later instead of removing it (arxiv:2509.14786, l.826).

Metric, fidelity and readout: as E011.

## Setup
- Config `configs/modern/i002_wd2e-2.yaml`: `i002_control.yaml` with `optim.weight_decay: 2.0e-2`, nothing else
  changed; seeds 1-3; queue `queue/q008-i002-screen.yaml`; about 19 min per seed alone.
- Queued 2026-12-14 in q008 (entries 3, 9, 15): runs `i002-wd2e-2/87a97516e5-s1`, `-s2`, `-s3`. CPU smoke check,
  2026-12-14 (5 epochs on the first 51,200 training and 20,000 validation rows, in a scratch project outside `runs/`):
  completed; AdamW's weight-matrix group carries weight_decay 2e-2 (biases 0). About 20 min per seed alone.

## Results

## Analysis

## Follow-ups

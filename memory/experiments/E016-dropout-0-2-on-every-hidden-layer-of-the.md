---
type: experiment
id: E016-dropout-0-2-on-every-hidden-layer-of-the
title: Dropout 0.2 on every hidden layer of the lr 4e-3 modern MLP
status: queued
result: pending
hypothesis: Dropout 0.2 on every hidden layer lowers the final-weights val BCE of
  the lr 4e-3 modern MLP below E011's by more than twice E011's seed SD in the 3-seed
  mean and in all 3 seed pairs, without lowering the mean val AUC by more than one
  E011 seed SD
stage: screening
baseline: E011-i002-screen-control-the-lr-4e-3-modern-m
runs: []
queue: queue/q008-i002-screen.yaml
sources: ['arxiv:1706.05394', 'arxiv:1710.09412', 'arxiv:2407.04491', I002-modern-mlp-peaks-early-then-memorizes]
tags: [modern, screening, I002, dropout]
date: '2026-12-14'
---

## Hypothesis and prediction
Dropout on every hidden layer (`model.dropout`, which also covers the top hidden layer while `model.dropout_top` is
0) removes a random subset of units at each step, so the network cannot rely on the exact path that fits one
training row. Of the regularizers compared in arxiv:1706.05394 it hindered memorization of noise most (l.575-576);
at p = 0.7 it cut the best / last test error of a PreAct ResNet-18 under 20% corrupted CIFAR-10 labels from 12.7 /
16.6 to 8.8 / 10.4, though mixup did better (arxiv:1710.09412, Table `table:corrupt`); removing it from RealMLP
raised the benchmark error by 0.8 [0.2, 1.3]% (arxiv:2407.04491). Against: on a 98K-row OpenML subset of UCI HIGGS
tuned dropout lowered balanced accuracy (66.87 against 67.75, one split; arxiv:2106.11189), and it did not stop
one-epoch overfitting on 10M click-through rows, a different mechanism (arxiv:2209.06053).

Prediction: the final-weights val BCE falls below E011's in every seed, and the fixed-weight gap, measured with
dropout off (eval mode), shrinks. At 0.2 the training fit slows more, so the AUC condition is the main risk.

Decision rule (the common rule of the I002 screen, E011): supported if the 3-seed mean val BCE of the final weights
is below E011's by more than twice E011's seed SD, lower than E011's in all 3 seed pairs, and the mean val AUC of
the final weights is no lower than E011's mean minus one E011 seed SD; refuted if the mean val BCE is not below
E011's; inconclusive otherwise.

Metric, fidelity and readout: as E011.

## Setup
- Config `configs/modern/i002_dropout0.2.yaml`: `i002_control.yaml` with `model.dropout: 0.2`, nothing else changed;
  seeds 1-3; queue `queue/q008-i002-screen.yaml`.
- Queued 2026-12-14 in q008 (entries 5, 11, 17): runs `i002-dropout02/ead20ff4ea-s1`, `-s2`, `-s3`. CPU smoke check,
  2026-12-14 (5 epochs on the first 51,200 training and 20,000 validation rows, in a scratch project outside `runs/`):
  completed; Dropout(0.2) after each of the 5 hidden layers; two forward passes differ in train mode and agree in eval
  mode, and the stored val BCE equals an eval-mode re-evaluation. About 25 min per seed alone, not 19: dropout's cost
  per step is unmeasured on MPS (+58% on the CPU), budgeted at +25% (20-31 min).

## Results

## Analysis

## Follow-ups

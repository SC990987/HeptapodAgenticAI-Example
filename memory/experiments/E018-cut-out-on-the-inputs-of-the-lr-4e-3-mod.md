---
type: experiment
id: E018-cut-out-on-the-inputs-of-the-lr-4e-3-mod
title: Cut-out on the inputs of the lr 4e-3 modern MLP
status: queued
result: pending
hypothesis: Cut-out (each training row, each epoch, with probability 0.5, has 6 of
  its 28 features chosen at random replaced by their training means) lowers the final-weights
  val BCE of the lr 4e-3 modern MLP below E011's by more than twice E011's seed SD
  in the 3-seed mean and in all 3 seed pairs, without lowering the mean val AUC by
  more than one E011 seed SD
stage: screening
baseline: E011-i002-screen-control-the-lr-4e-3-modern-m
runs: []
queue: queue/q009-i002-augment.yaml
sources: ['arxiv:2106.11189', I002-modern-mlp-peaks-early-then-memorizes]
tags: [modern, screening, I002, augmentation, cut-out]
date: '2026-12-14'
---

## Hypothesis and prediction
Cut-out for tabular data masks a random subset of the input features, labels unchanged (arxiv:2106.11189: "mask[s] a
subset of input features"), so a training row is not seen with the same values in every epoch. On a 98K-row OpenML
subset of UCI HIGGS, tuned cut-out reached 71.93 balanced accuracy against 67.75 for the plain network (one split,
no uncertainty given; `Tables/result_table.tex` l.27), one of the two largest single-regularizer gains there with
cut-mix (73.13). The paper does not state the mask value, and these inputs are not standardized (`higgs.data`: the
features are already scaled, so no normalization is applied), so masked features take their training means
(`data/processed/manifest.json`, `train_feature_stats`). Setting, fixed before the run and not tuned: each training
row, each epoch, with probability 0.5, has 6 of its 28 features, chosen uniformly without replacement, replaced by
their means.

Prediction: the final-weights val BCE falls below E011's in every seed and the fixed-weight gap shrinks. Risks:
masking a jet's transverse momentum but not its angles makes unphysical events (card arxiv:2106.11189, Ambiguities
3), and the subset result came from a tuned setting refit on about 78K rows, over a hundred times fewer than here.

Decision rule (the common rule of the I002 screen, E011): supported if the 3-seed mean val BCE of the final weights
is below E011's by more than twice E011's seed SD, lower than E011's in all 3 seed pairs, and the mean val AUC of
the final weights is no lower than E011's mean minus one E011 seed SD; refuted if the mean val BCE is not below
E011's; inconclusive otherwise.

Metric, fidelity and readout: as E011.

## Setup
- New code behind a switch that defaults to off, as E017 (a patch until the user approved the change to `src/` on
  2026-12-14). Config `configs/modern/i002_cutout.yaml`: `i002_control.yaml` with the switch on; seeds 1-3; queue
  `queue/q009-i002-augment.yaml`; about 28 min per seed alone (measured below).
- Committed 2026-12-14 with E017 (commit 6118f60): switch `train.augment.cutout: {prob: 0.5, features: 6}`, default
  off, means from `manifest.json` (`train_feature_stats`); implemented as written. Queue
  `queue/q009-i002-augment.yaml`: runs `i002-cutout/c388524511-s1`, `-s2`, `-s3`. E017's GPU check ran both switches
  together and passed. On the GPU, one epoch of 3M training rows at seed 2 ran at 242,224 samples/s with cut-out
  against 342,390 without, 1.1-1.2 ms more per batch of 1,024 rows: about 28 min per seed alone instead of 20.

## Results

## Analysis

## Follow-ups

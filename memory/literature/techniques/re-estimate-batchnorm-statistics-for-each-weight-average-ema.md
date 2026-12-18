---
type: technique
id: re-estimate-batchnorm-statistics-for-each-weight-average-ema
title: Re-estimate BatchNorm statistics for each weight average (EMA, SWA) before
  reading or saving it
tags: [batchnorm, ema, weight-averaging, evaluation, swa]
sources: ['arxiv:1803.05407', 'arxiv:2105.07576', 'arxiv:2411.18704', 'arxiv:2211.08403',
  'arxiv:2101.08482']
status: helps
evidence: [E030-i005-s-fix-checked-on-the-unexamined-ema, E028-final-model-of-i003-i002-s-final-configu,
  E029-batchnorm-at-weight-decay-4e-2-instead-o, E025-batchnorm-before-the-activation-against,
  I005-batchnorm-ema-readouts-use-live-statistics]
updated: '2026-12-17'
---

## What it is
A weight average of a BatchNorm network (an EMA of the weights, or SWA) computes other activations than the live
network, so the live network's running means and variances do not fit it. Before the average is read or saved, each
BatchNorm layer's statistics are reset and recomputed for the averaged weights from a pass over training rows. SWA does
it once after training ("one additional pass over the data", arxiv:1803.05407, Sec. SWA Algorithm); for an EMA read
during training it has to be repeated before every readout. The recomputed statistics are "computed entirely from a
fixed model state", with all samples equally weighted (arxiv:2105.07576, Sec. Towards Precise Population Statistics).

## Formulation
With the averaged weights loaded and only the BatchNorm layers in training mode (dropout and the rest in evaluation
mode), pass N training rows in batches of B and take the cumulative average of the batch means and of the unbiased
batch variances (PyTorch BatchNorm with `momentum=None`); arxiv:2105.07576 aggregates mu_pop = E[mu_B],
sigma_pop^2 = E[mu_B^2 + sigma_B^2] - E[mu_B]^2 and finds the variants "all work similarly well in practice" (Sec.
Aggregation of per-batch statistics). Cost: N/B forward batches per average and readout.

## Reported effects
- An EMA that keeps averaged statistics (EMAN) "can *diverge* when a very slow decay (*i.e.*, large α) is used", and
  recomputing its statistics once per epoch recovers "full performance"; "recomputing BN stats always improves
  generalization" (arxiv:2411.18704, Sec. Batch Norm Statistics and EMA decay, Fig. `fig:ema_bn_vs_not`).
- Precise statistics are stable with N = 10^3 to 10^4 images, and "a batch size B ≥ 10^2 appears sufficient in our
  experiments" (ResNet-50, ImageNet; arxiv:2105.07576, Table `tab:population-size`; paragraph Small batch causes
  accumulated errors, Table `tab:precisebn-batchsize`); running averages are "largely dominated by input features from
  the past, which are outdated as the model evolves" when the momentum is large (same paper, Sec. Inaccuracy of EMA;
  shown at momentum 0.9 for a ResNet-50 at total batch 8,192 with BatchNorm over 32 images per GPU, Fig.
  `fig:ema-scatter`), worst early in large-batch training (Sec. Towards Precise Population Statistics, paragraph
  Large-batch training suffers more from EMA).
- With BatchNorm after every convolutional layer, REPAIR applied only to the convolutional outputs "is mathematically
  equivalent to resetting the BatchNorm statistics of the network" (arxiv:2211.08403, Sec. ImageNet); full REPAIR
  takes the midpoint of two aligned 8x-wide BatchNorm ResNet-20s on CIFAR-10 from 32.3% to 94.4% (Sec. Normalization
  layer). Its variance argument, (0.5 + 0.5 corr) times an endpoint's variance at the midpoint, holds for first-layer
  units with endpoints of about equal spread and "cannot be rigorously extended to deeper layers" (Sec. Why does this
  phenomenon occur?).
- The alternative of averaging the statistics with the weights (EMAN, arxiv:2101.08482, Alg. `alg:eman`) is asserted,
  not measured, to match the averaged weights.

## Implementation notes
- This project: `runtime.ema_bn_reestimate_rows: 262144` (`src/higgs/ema.py` BatchNormStats; `configs/modern/
  i003_final.yaml`): 262,144 training rows fixed for every run (numpy default_rng(20261216)), batches of 1,024, only
  the BatchNorm layers in training mode, before every EMA readout and every saved EMA checkpoint (`ema<k>.pt`,
  `ema<k>_best.pt`, which record `bn_reestimate`). It works on a copy with rows and a generator of its own, so
  training is bit-identical with it on or off (tests/test_ema_bn.py). A runtime key: not part of the run id.
- Mandatory since 2026-12-17 (I005): `higgs.train` refuses a BatchNorm network with weight EMAs whose config leaves
  the key out, before opening a run directory; an explicit `null` reproduces the old readouts with the live statistics
  (queue q012's configs), with a warning. `higgs.evaluate` flags an EMA checkpoint without `bn_reestimate` (stderr
  warning, `bn_live_statistics: true` in the eval file).
- Cost on the M5: 240 re-estimations per 120-epoch run (two EMAs read at every epoch), 0.315-0.367 s each, 1.1-1.6% of
  the active training time (`analysis/i005_posthoc.py`).
- The rows must be a multiple of the batch size (262,144 is not a multiple of 100). With dropout, the statistics are
  computed with dropout off, as at evaluation; with augmentation, on clean rows.

## Our results
- E030 (supported, 2026-12-17): the 30 EMA checkpoints of q013's ten BatchNorm runs not yet read on independent rows
  (E028, E029; kept 5-epoch EMAs and end-of-run EMAs) read within 4.43e-05 val AUC of their readout with statistics
  re-estimated on two fresh draws of 262,144 rows; with the post hoc check of the kept 1-epoch EMAs, 40 checkpoints
  and five draws, largest 4.43e-05. The old code (live statistics copied) was off by 0.00095-0.21133 on the same
  end-of-run checkpoints, and by up to 0.21 at the stop of I003's screen (E025, bed C, 5-epoch EMA).
- Limits (rigor review, E030): measured at the kept epochs (70-95) and at epoch 120, weight decay 2e-2 and 4e-2, a
  5x512 SiLU MLP, batch 1,024; the kept epoch is fixed only up to near-ties, and choosing it on the same rows adds about
  1e-5 of optimism.

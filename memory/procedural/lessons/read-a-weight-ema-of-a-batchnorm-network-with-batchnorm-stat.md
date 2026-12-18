---
type: lesson
id: read-a-weight-ema-of-a-batchnorm-network-with-batchnorm-stat
title: Read a weight EMA of a BatchNorm network with BatchNorm statistics re-estimated
  for the averaged weights; the live network's running statistics make its readouts
  wrong by up to 0.21 val AUC
kind: troubleshooting
status: supported
scope: [higgs, tabular, mlp, batchnorm, weight-ema, adamw, batch-1024]
evidence: [E025-batchnorm-before-the-activation-against, E028-final-model-of-i003-i002-s-final-configu,
  E029-batchnorm-at-weight-decay-4e-2-instead-o, E030-i005-s-fix-checked-on-the-unexamined-ema,
  I005-batchnorm-ema-readouts-use-live-statistics, 'script:analysis/i005_evidence.py',
  'script:analysis/i005_readout_check.py', 'script:analysis/i005_posthoc.py']
sources: ['arxiv:1803.05407', 'arxiv:2411.18704', 'arxiv:2105.07576']
created: '2026-12-17'
updated: '2026-12-17'
---

## Lesson
Before reading or saving a weight EMA (or any weight average) of a network with BatchNorm, re-estimate every BatchNorm
layer's running mean and variance for the averaged weights on a fixed set of training rows. Copying the live network's
statistics into the average makes its val AUC wrong by up to 0.21, most for long windows and strong weight decay, and
the error picks the wrong checkpoint to keep.

## When it applies (and when it does not)
- Applies to any BatchNorm network read through averaged weights: weight EMAs read during training, kept-best EMA
  checkpoints, SWA after training. Not to LayerNorm or unnormalized networks, which keep no running statistics (E024's
  EMA readouts were sound).
- Measured on the 5x512 SiLU MLP with BatchNorm before each SiLU, AdamW at weight decay 2e-2 and 4e-2, batch 1,024, the
  10M HIGGS training rows, EMA windows of 1 and 5 epochs, re-estimation on 262,144 rows. Not measured: dropout (the fix
  computes the statistics with dropout off, a training-mode recomputation differs by up to 0.00017 in E025's bed A),
  augmentation, other batch sizes (the rows must be a multiple of the batch size), other windows, other architectures.
- The live weights of a BatchNorm network still read with running statistics, which lag fast-moving weights: in E025
  they read 0.00003-0.00038 below recomputed statistics, so a rule that compares an EMA with the live weights favors
  the EMA by that much.

## Evidence
- Fault (I005, E025; `analysis/i003_screen_diagnosis.py` section 4, `analysis/i005_evidence.py`): in I003's screen
  (40 epochs, seeds 1-3, nine BatchNorm runs) the logged 5-epoch EMA read 0.1955-0.3024 below the live weights at
  epochs 5-40 at weight decay 4e-2; at the stop it read 0.68858-0.70287 against 0.89630-0.89661 with recomputed
  statistics. LayerNorm runs read their 1-epoch EMA 0.0000-0.0165 above the live weights.
- Fix (E030, supported; `analysis/i005_readout_check.py`): on q013's ten BatchNorm runs (E028, E029), the 30 EMA
  checkpoints not covered by I005's post hoc check read within 4.43e-05 of their readouts with statistics re-estimated
  on two fresh draws (threshold 1e-4); all 40 EMA checkpoints, five draws: largest 4.43e-05. The old readout of the
  same end-of-run checkpoints was off by 0.00095-0.21133. Rigor review: accept with caveats (E030, Results).
- Sources: SWA recomputes the statistics after averaging (arxiv:1803.05407, Sec. SWA Algorithm); an EMA with averaged
  statistics diverges at long windows and recovers when they are recomputed (arxiv:2411.18704, Sec. Batch Norm
  Statistics and EMA decay); precise statistics were stable with 10^3-10^4 images, and batches of at
  least 10^2 images appeared sufficient (arxiv:2105.07576, Tables `tab:population-size`, `tab:precisebn-batchsize`).

## How to apply
- Set `runtime.ema_bn_reestimate_rows: 262144` in any config with `model.norm: batch` and `train.ema_windows_epochs`
  (as `configs/modern/i003_final.yaml` does); `higgs.train` refuses such a config without the key (since 2026-12-17).
  Use an explicit `null` only to reproduce queue q012's readouts. Check that the EMA checkpoints carry `bn_reestimate`;
  `higgs.evaluate` warns and writes `bn_live_statistics: true` for one that does not.
- To check a new setting, run `analysis/i005_readout_check.py`'s procedure on its saved EMA checkpoints: stored
  statistics against two independent draws; errors below 1e-4 val AUC are an order below one run's DeLong SE.
- Do not average the BatchNorm buffers with the weights instead (EMAN): no measurement supports it for readouts, and
  arxiv:2411.18704 finds it breaks long windows.

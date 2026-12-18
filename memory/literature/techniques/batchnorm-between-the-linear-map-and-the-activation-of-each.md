---
type: technique
id: batchnorm-between-the-linear-map-and-the-activation-of-each
title: BatchNorm between the linear map and the activation of each hidden layer of
  an MLP
tags: [normalization, batchnorm, mlp, adamw, training-instability, dead-units, weight-averaging]
sources: ['arxiv:1502.03167', 'arxiv:2106.11189', 'arxiv:1706.02515', 'arxiv:2612.17786',
  'arxiv:2402.18762', 'arxiv:1803.05407', 'arxiv:2411.18704']
status: helps
evidence: [E025-batchnorm-before-the-activation-against, E028-final-model-of-i003-i002-s-final-configu,
  E029-batchnorm-at-weight-decay-4e-2-instead-o, I003-deep-modern-mlp-collapses-to-constant]
updated: '2026-12-17'
---

## What it is
BatchNorm normalizes each unit's pre-activation over the mini-batch (subtract the batch mean, divide by the batch
standard deviation), then applies a learned gain and shift, immediately before the nonlinearity (arxiv:1502.03167,
l.450). At evaluation it uses running estimates of each unit's mean and variance, accumulated during training, so
the network's function at evaluation depends on buffers as well as weights. Each unit is re-centred, so a unit's
pre-activation cannot drift far below zero for every example at once while the running statistics follow it.

## Formulation
For unit j over a batch B: h_j = SiLU(g_j (z_j − μ_B,j) / sqrt(σ²_B,j + ε) + b_j) in training, with μ_B,j and σ²_B,j
replaced at evaluation by running averages updated at every training step with momentum 0.1 (PyTorch's defaults;
ε = 1e-5). In this project `model.norm: batch` puts `BatchNorm1d` between each hidden layer's linear map and its
activation (`src/higgs/model.py`, Block); the gains and shifts sit in AdamW's group without weight decay, and
validation runs in evaluation mode on the running statistics.

## Reported effects
| comparison | reported effect | setting | source |
|---|---|---|---|
| BN added to a 9x512 MLP | balanced accuracy 67.75 to 68.90 | 98K-row OpenML subset of UCI HIGGS, AdamW, one split | arxiv:2106.11189, `Tables/result_table.tex` l.27 |
| MLP with BN against plain ReLU MLP | accuracy 0.9262 against 0.9250 (LayerNorm 0.9313) | MiniBooNE, one split | arxiv:1706.02515, l.7636 |
| unnormalized ReLU network with MSRA initialization against BatchNorm | the unnormalized network ranked above (average rank differences −0.240 and +0.504) | 121 UCI data sets, accuracy | arxiv:1706.02515, `tab:uci` l.1039-1045, definitions l.940-941 |
| ResNet-20 with BN against without normalization | without: chance in 10 of 10 runs; with BN accuracy eroded from 0.78 to 0.75 without a fall | continual learning, SGD with momentum (l.438), step size 0.01 without and 0.03 with BN | arxiv:2612.17786, App. D, l.1013-1014, l.1040-1046 |
| mean subtraction of BN in an MLP | the MLP struggled without it in the random-label variant (l.1088); "most of the benefits of the mean subtraction from batch normalization seen here were replicated by input centering" (l.1090) | MLP learning rate 1e-5 (l.808) | arxiv:2402.18762 |
| EMA of the weights with BN statistics recomputed once, against EMAs without recomputation | test accuracy 82.73 ± 0.16 (decay 0.998, recomputed) against 81.88 ± 0.09 (per-run best decay 0.984-0.992, not recomputed); decay and recomputation differ together | WRN-28-10, CIFAR-100, 3 runs | arxiv:2411.18704, Table `tab:wrn_c100_fulltrain`, Sec. Experimental Setup |

## Implementation notes
- A weight average (EMA, SWA) needs the BN statistics re-estimated for the averaged weights: "If the DNN uses batch
  normalization, we run one additional pass over the data [...] to compute the running mean and standard deviation"
  (arxiv:1803.05407, Sec. SWA Algorithm); "model parameters tolerate larger averaging window sizes than BN
  statistics" (arxiv:2411.18704, Sec. Batch Norm Statistics and EMA decay).
- This project's EMA readout does this since queue q013 (`runtime.ema_bn_reestimate_rows: 262144`; technique
  re-estimate-batchnorm-statistics-for-each-weight-average-ema; checked by E030). Without it, `WeightEMA.copy_to(...,
  buffers_from=model)` (`src/higgs/ema.py` l.108-114 at f3c11d9) evaluated the averaged weights with the live model's
  running statistics (I005), so the EMA readouts and EMA checkpoints of q012's BatchNorm runs (E025) are wrong: read
  those runs on their live weights.
- Cost on this machine (MPS, 5x512, batch 1024): wall time per 40-epoch run +20-25% against an arm of the same code
  without it (1,742-1,823 s against 1,426-1,488 s; I003 rigor review of 2026-12-16); 5,120 more parameters
  (1,071,105 against 1,065,985).

## Our results
Setting of every result below: HIGGS, paper protocol (training rows [0, 10M), the 500k validation rows), 5x512 SiLU
MLP, AdamW lr 4e-3, batch 1024, cosine over 40 epochs, seeds 1-3, validation only, against the existing runs of the
same configuration without the norm (same seeds, initialization of the linear layers and order of the training
rows; valid by E023's rule 1). Numbers from `analysis/i003_screen_readout.py` (final weights, whole run history) and
the I003 rigor review of 2026-12-16. A seed fails if its val AUC falls below 0.6 after epoch 1, a 2,000-step running
training BCE reaches 0.68, or its `auc_fall_max` (the largest fall of the val AUC between two epochs) reaches 0.05.
- E025 (runs `i003-dropout01-bn/a19bd4bd39`, `i003-wd4e-2-bn/66abf80829`, `i003-wd2e-2-bn/92e932d6a4`, seeds 1-3).
  With dropout 0.1 and weight decay 1e-4: 0 of 3 seeds fail, auc_fall_max 0.00004, 0.00003, 0.00006, final val AUC
  0.88105, 0.88102, 0.88135, where all 3 control seeds (E015) collapsed to a constant output and never recovered
  (auc_fall_max 0.3121-0.3433). With weight decay 4e-2: 0 of 3 fail, auc_fall_max 0.00047, 0.00068, 0.00049, where
  all 3 control seeds (E020) collapsed and recovered (0.0215, 0.3318, 0.3709). In both settings the running training
  BCE after epoch 1 stayed at or below 0.4896 and the val AUC above 0.854. Pooled, 0 of 6 failures against 6 of 6:
  Fisher one-sided p = 0.0011. With weight decay 2e-2 (no collapse in the controls, E014): final val AUC 0.88707,
  0.88637, 0.88669 against 0.88369, 0.88415, 0.88340; paired by seed +0.0030, 95% CI +0.0013 to +0.0046 (paired t
  p = 0.016). Supported by its pre-registered rule, and chosen over LayerNorm (E024) by the rule's tie-break on this
  val AUC.
- A decline late in the anneal. At weight decay 2e-2 the val AUC peaks at epoch 30 (mean 0.89128) and falls by
  0.0042-0.0048 by epoch 40, while the val BCE rises; at the final weights the val BCE lies +0.0798 to +0.0857 above
  the training BCE measured in evaluation mode, against +0.0312 to +0.0332 at the epoch-30 weights and +0.0250 to
  +0.0269 for E014 (E025, Results). At 4e-2 it falls 0.0017-0.0019 from its best at epochs 35-36. Both are spread
  over epochs, so auc_fall_max does not register them; the +0.0030 at 40 epochs need not hold at 120.
- The EMA readouts with BN are wrong (Implementation notes): at the stop, the 5-epoch EMA reads val AUC 0.689-0.703
  at weight decay 4e-2 and 0.785-0.793 at 2e-2, and the 1-epoch EMA 0.00142-0.00176 and 0.00055-0.00067 below the
  live weights; at weight decay 1e-4 (dropout arm) they are unaffected (within 0.00001). Recomputed for the averaged
  weights (488 batches of 1,024 training rows, post hoc), the statistics give the 5-epoch EMA 0.89630-0.89661 at
  4e-2 and 0.89259-0.89306 at 2e-2, 0.0044-0.0061 above the final weights read the same way (E025, Results).
- Units switched off by the gain. No unit dies by I003's criterion (largest input to the SiLU below −10), but under
  weight decay many BN gains go to near 0 (absolute value below 1e-3): 57-58, 18-20, 11-13, 22-27 and 63-77% of
  hidden layers 1-5 at 4e-2, 47-49, 11-13, 8-10, 15-19 and 42-49% at 2e-2, and 14-27% of layer 5 only with dropout
  at 1e-4. In layers 1-4 these units sit with their shift at SiLU's minimum (−1.2785) and output a constant, which the
  next BN removes, so their weights get no gradient (AdamW's sqrt(v̂) below 1e-8 for as many W1 entries as layer 1
  has switched-off units). Whether this costs accuracy, or grows over 120 epochs, is not measured (E025, Analysis).
- Observation, not pre-registered: at weight decay 4e-2 the final weights gave val AUC 0.89197, 0.89163, 0.89144,
  the highest final-weights val AUC of any 40-epoch run of the modern recipe so far, +0.0050 above BN at 2e-2 on the
  same seeds (paired p = 0.0009). It is the best of the screen's 10 arm configurations, at a weight decay chosen to
  trigger collapses rather than tuned for BN; weight decay 2e-2 was tuned without normalization (I002).
- Status `helps` against the collapse to a constant output of I003, in these settings. That it works by keeping
  units from dying is consistent with I003's diagnosis but not measured: the arms ran without step-level
  diagnostics. Not tested at depth 8 without shortcuts, over 120 epochs, or on the collapse at weight decay 2e-2.
- At 120 epochs, I003's final model (E028, 2026-12-17; runs `i003-final/1732524321-s4` to `-s8`; registered readout
  `analysis/i003_final_readout.py`; rigor reviews of the validation and of the test claims, both accept with
  caveats). I002's final recipe (weight decay 2e-2, cosine
  over 120 epochs, the 1-epoch weight EMA kept at its best val AUC with BN statistics re-estimated for the averaged
  weights on 262,144 training rows) with BN before each SiLU: 0 of 5 seeds fail (auc_fall_max 0.00110-0.00185;
  E022 without BN failed in 2 of the same seeds); kept EMA val AUC 0.89878 ± 0.00013, +0.00740 over E022 paired by
  seed (95% CI +0.00519 to +0.00960); registered test AUC 0.89905 ± 0.00016, +0.00734 over E022's test AUCs at the
  checkpoints each keeps (95% CI +0.00508 to +0.00961, paired t p = 0.0008), above the 0.893 of Baldi et al.'s "DN 6
  layers" by +0.00605, with 0.893 treated as exact (it has no published spread), a network with 2.9 times its
  parameters in our count, and our own measurement of it (E004) still training. The cost:
  the final weights decline late in the anneal (live val AUC −0.0105 from epochs 80-87 to 120; 0.0067 below E022's
  final weights), so the EMA must be kept at its peak (issue I006); 1.49-1.53 active h per seed on the M5 GPU, 1.14-1.19
  times E022's (seeds 4, 5, 6, 8). At weight decay 4e-2 (E029): kept EMA +0.00020 over E028 (p = 0.013, a tie in practice), a decline
  halved (0.0047), more units switched off by their gain (layer 1 63-66%, layer 5 55-81% at the final weights).

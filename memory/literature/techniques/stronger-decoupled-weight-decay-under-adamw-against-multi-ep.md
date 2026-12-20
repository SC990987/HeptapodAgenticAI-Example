---
type: technique
id: stronger-decoupled-weight-decay-under-adamw-against-multi-ep
title: 'Stronger decoupled weight decay under AdamW against multi-epoch overfitting
  of an MLP: helps without normalization, mixed with BatchNorm'
tags: [weight-decay, adamw, regularization, overfitting, tabular, mlp]
sources: ['arxiv:2405.13698', 'arxiv:1711.05101', 'arxiv:2407.04491', 'arxiv:2509.14786',
  'arxiv:2106.11189', 'arxiv:2209.06053']
status: helps
evidence:
- E011-i002-screen-control-the-lr-4e-3-modern-m
- E012-weight-decay-1e-3-against-1e-4-for-the-l
- E013-weight-decay-1e-2-against-1e-4-for-the-l
- E014-weight-decay-2e-2-against-1e-4-for-the-l
- E019-weight-decay-2e-2-at-120-epochs-the-regi
- E020-weight-decay-4e-2-against-2e-2-for-the-l
- E022-final-model-of-i002-weight-decay-2e-2-at
- E035-i006-screen-control-batchnorm-mlp-weight
- E036-i006-screen-weight-decay-8e-2-on-all-six
- E037-i006-screen-weight-decay-8e-2-on-the-hid
- E028-final-model-of-i003-i002-s-final-configu
- E029-batchnorm-at-weight-decay-4e-2-instead-o
- E047-validation-auc-against-the-number-of-tra
updated: '2026-12-20'
---

## What it is
Raise the decoupled weight decay of AdamW so that the weights stop carrying updates from far back in training. In
PyTorch's AdamW each step shrinks a weight matrix by lr_t × wd before the Adam update; with a small wd and many steps
per epoch, the weights average the updates of hundreds of epochs, including those that fit single training rows. A
stronger decay shortens that window. Here: wd 1e-3, 1e-2 and 2e-2 against 1e-4 at a fixed learning rate.

## Formulation
- AdamW's weights as an EMA of recent updates, with timescale in epochs τ_epoch = 1/(lr × wd × N/B) (arxiv:2405.13698,
  Eq. `eq:tauepoch`, l.668); for multi-epoch training the optimum lies between one epoch and the run length (l.984).
- Normalized decay λ = λ_norm sqrt(b/(BT)), λ_norm 0.025-0.05 (arxiv:1711.05101, App. "Normalized Weight Decay", l.875,
  l.992); torch wd 0.01-0.02 at lr 4e-3 in this project (I002, Literature).
- Under a schedule lr_t the initial weights shrink by exp(−wd Σ_t lr_t) over the run (this project's reading,
  `analysis/q006_curves.py` section 4, not from a paper).

## Reported effects
| comparison | reported effect | setting | source |
|---|---|---|---|
| timescale of AdamW's decay | optimal between one epoch and the run length | multi-epoch training; ResNet-18, ViT, NanoGPT, all with normalization layers | arxiv:2405.13698, l.984; l.1475, l.1789-1808 |
| optimal decay against the default | over 30 times the default (l.408), larger for larger models (l.712); high decay lags early and wins late (l.714); it moves the overfitting point later and lower (l.826) | AdamW pre-training, models that overfit as epochs or parameters grow | arxiv:2509.14786 |
| RealMLP-TD defaults | per-step shrink lr × wd = 0.04 × 0.02 (l.999, l.1018); removing the decay +0.8 [−0.2, 1.8]% error, not significant (ablation table) | tabular benchmarks | arxiv:2407.04491 |
| tuned decay against none | 67.80 against 67.75 test balanced accuracy; one split, no uncertainty given | a 98K-row OpenML subset of UCI HIGGS, decay tuned in [1e-5, 0.1] | arxiv:2106.11189, `Tables/result_table.tex` l.27, `Tables/cocktail_search_space.tex` l.14-20 |
| decoupled decay against none | no improvement, and no relief of one-epoch overfitting (values in a figure only) | 10.07M click-through rows, batch 1024, Adam, BCE; its mechanism (sparse ID embeddings) is absent from HIGGS | arxiv:2209.06053, l.446, l.509, l.669 |

Where they disagree: the decay that helps in arxiv:2405.13698, arxiv:2509.14786 and RealMLP is far above PyTorch's
default, while the tuned search on the small HIGGS subset and the click-through study found no gain. The timescale
optimum was measured on networks with normalization layers.

## Implementation notes
- In this project `optim.weight_decay` applies to the weight matrices only; the biases have no decay (E014, Setup).
- Under a cosine schedule lr_t × wd falls with the lr, so the timescale grows in the anneal: at wd 2e-2 and lr 4e-3 it
  is 1.28 epochs at the peak lr, 8.2 at epoch 30, 30 at epoch 35 and 512 at epoch 40 of 40 (E014). The averaging is
  weakest where the fit changes last, so a flat validation curve at the end of a short schedule does not show that the
  overfitting is gone; confirm with a longer schedule (arxiv:2509.14786, l.826).
- In an MLP without normalization a stronger decay also shrinks the logits, so part of a BCE gain can be calibration:
  report the AUC and a recalibrated BCE alongside.
- Too strong a decay destabilizes an unnormalized MLP: at 4e-2 (a shrink to 0.21 per epoch at the peak lr) training
  collapsed to a constant output several times in epochs 5-18 before recovering (E020; I003).
- Read a decline on a weight EMA as well as on the live weights: in E019 the live weights kept improving as their
  iterate noise shrank with the lr, which offset most of the decline the 1-epoch EMA showed (rigor review, 2026-12-15).

## Our results
### Without normalization (I002; the setting of the status)
Setting of every result in this subsection: HIGGS, paper protocol (training rows [0, 10M), the 500k validation rows), a 5x512 SiLU
MLP without normalization, AdamW lr 4e-3, batch 1024, cosine over 40 epochs; validation only. Screen evidence: 3 seeds
per arm, 40 epochs, one control (E011: weight decay 1e-4; val BCE 0.46016 ± 0.00638, val AUC 0.87137 ± 0.00037). Effects
are arm minus control on the same seed, mean ± SD of the 3 pairs [paired t 95% interval, df 2]; rules and values from
`analysis/i002_screen_readout.py`, diagnosis from `analysis/i002_screen_diagnosis.py`.

- E012, wd 1e-3 (τ 25.6 epochs at the peak lr; runs `i002-wd1e-3/5684e72559-s1` to `-s3`): val BCE −0.01026 ± 0.00434
  [−0.0211, +0.0005], val AUC +0.00210 ± 0.00100 [−0.0004, +0.0046]; rule inconclusive (the mean drop missed twice
  the control's seed SD, 0.01277). 96% of the BCE gain came from the 0.62% of validation events with extreme control
  logits; the peak and the decline are the control's.
- E013, wd 1e-2 (τ 2.56; `i002-wd1e-2/352ab05af7`): val BCE −0.02025 ± 0.00769 [−0.0394, −0.0011], val AUC +0.00710 ±
  0.00177 [+0.0027, +0.0115]; supported. The training and validation BCE fall together (fixed-weight gap +0.05201
  against +0.05336); the decline is delayed (peaks at epochs 30-32, then −0.00105 to −0.00164 val AUC over the last 5
  epochs), not removed.
- E014, wd 2e-2 (τ 1.28; `i002-wd2e-2/87a97516e5`): val BCE −0.03393 ± 0.00562 [−0.0479, −0.0200], val AUC +0.01238
  ± 0.00074 [+0.0105, +0.0142]; supported, the screen's best arm (val BCE 0.42623 ± 0.00081, val AUC 0.88374 ±
  0.00038). Higher val AUC in all 93 validation slices; 61% of the BCE gain survives isotonic recalibration; the
  fixed-weight gap halves (+0.02576); flat at the stop, but its gap grows in the anneal as fast as the control's, so a
  removal of the decline is not shown. The registered 120-epoch rerun decides.
- Dose-response of the final weights per decade of wd: val BCE −0.0103, −0.0100, −0.0454 and val AUC +0.0021, +0.0050,
  +0.0175 from 1e-4 to 1e-3, 1e-3 to 1e-2 and 1e-2 to 2e-2. With E020 (4e-2, below) the optimum at lr 4e-3 and 40
  epochs lies between 1e-2 and 4e-2, near a one-epoch timescale at the peak lr.
- Dead units at the final weights, hidden layers 1-5: wd 1e-4 0 / 8-14 / 30-37 / 80-83 / 96-97%, 1e-3 0 / 1-3 / 25-34
  / 73-79 / 94-96%, 1e-2 0 / 0 / 0 / 0 / 1-6%, 2e-2 none; total weight norm 968-976, 695-704, 231-237, 172-175.
- E020, wd 4e-2 (τ 0.64; `i002-wd4e-2/c7116377e7`; against E014 on the same seeds, 2026-12-15,
  `analysis/i002_confirm_readout.py`): val BCE 0.44127 ± 0.00134, val AUC 0.87364 ± 0.00084; minus E014 +0.01504 ±
  0.00054 and −0.01010 ± 0.00046; refuted. Training collapsed to a constant output several times in epochs 5-18 and
  recovered (I003); underfit at the stop (fixed-weight gap +0.004, val BCE still falling).
- E019, wd 2e-2 over 120 epochs (`i002-wd2e-2-120ep/e436bf34ef`; cosine over 120 epochs; against E014 on the same
  seeds, 2026-12-15): val BCE 0.42072 ± 0.00327, val AUC 0.88875 ± 0.00183; minus E014 −0.00551 ± 0.00365 [−0.0146,
  +0.0036] and +0.00500 ± 0.00196 [+0.0001, +0.0099] (paired t p 0.12 and 0.048, descriptive after two rounds of
  selection on these seeds), at three times E014's training time. I002's registered final configuration. Its
  removal-or-delay rule was inconclusive; a post hoc EMA reading shows the decline sets in late in the anneal and is
  not removed: the 1-epoch EMA is best at epochs 85-88 (val AUC 0.89351 ± 0.00196) and falls by 0.0042-0.0054 by
  epoch 120, and the fixed-weight gap grows to +0.044 (E014 +0.026; `analysis/i002_confirm_diagnosis.py`).
- E022, wd 2e-2 over 120 epochs with five fresh seeds 4-8 (`i002-final/e436bf34ef`; I002's final model, 2026-12-15,
  registered readout `analysis/i002_final_readout.py`): final weights val BCE 0.42154 ± 0.00154 and val AUC 0.88775 ±
  0.00059, 0.0386 below the control in val BCE (rule 1 supported) and 0.00470 below E014 (95% CI 0.00266 to 0.00673,
  Welch p 0.0013; "120 epochs confirmed"). The decline remains, delayed: the 1-epoch EMA peaks at epochs 87-99 and
  loses 0.00352 val AUC by epoch 120. Kept at its best val AUC, the EMA reaches val AUC 0.89139 ± 0.00180 and, in the
  pre-registered test evaluation, test AUC 0.89171 ± 0.00182 (comparisons with E003's DN and the paper, with their
  disclosures, in E022's Analysis). One of the five seeds collapsed transiently (I003), and the seven 120-epoch runs that did not
  collapse end with 0-9% of hidden layer 4 and 12-35% of layer 5 dead, so the "none" above holds at 40 epochs only.

Status `helps` for this setting only. Against the literature: the best value lies at the upper end of the normalized
rule of arxiv:1711.05101 and at a timescale near one epoch at the peak lr, the short end of the range of
arxiv:2405.13698, on a network without the normalization layers that paper used.

### With BatchNorm before each activation (I006; another setting, not counted in the status)
Setting: as above but with BatchNorm before each SiLU (I003's configuration), so the decay on the five hidden matrices
sets their norm and with it the angle each update turns, not the function (I006, Diagnosis); validation only.
- 8e-2 against 2e-2 over 40 epochs (I006's screen, queue q014, seeds 1-3; E036 on all six matrices and E037 on the
  hidden five, both against E035; `analysis/i006_screen_readout.py`, `analysis/i006_screen_diagnosis.py`): the
  1-epoch EMA's late drop falls from 0.00932 ± 0.00045 to 0.00184 ± 0.00003 and 0.00177 ± 0.00014 (Welch p 0.001 and
  0.0005) and its peak moves from epochs 26-27 to 35-36, but the kept 1-epoch EMA is 0.00119 and 0.00101 lower (Welch p
  0.14 and 0.13, the 95% intervals include 0, every seed below every control seed), so both arms are refuted by their
  rule. The best live weights are +0.00210 and +0.00235 (p 0.058 and 0.017) and the final weights +0.00628 and +0.00655
  (p 0.003 and 0.0002). Learning is slower (live val AUC 0.8596 against 0.8767 at epoch 10), more units are switched off
  by a BatchNorm gain below 1e-3 (1,298-1,352 of 2,560 left on at the kept EMA-1, against 1,800-1,831), and the smaller
  drop is consistent with a delay of the decline; a cure is neither shown nor excluded at 40 epochs.
- 4e-2 against 2e-2 over 120 epochs (E029 against E028, seeds 4-8, queue q013): the 1-epoch EMA's drop 0.00994 ±
  0.00048 against 0.01728 ± 0.00055, its peak later (epoch 90.0 against 71.0 on average), the kept EMA-1 +0.00020 (95%
  CI +0.00007 to +0.00034) and the final weights +0.00751. Its I006 reading is post hoc: the issue was opened from
  these runs.
- Decay scaled with the rows against decay unscaled, on fewer rows (E047's secondary arm, 2026-12-20; the BatchNorm MLP
  of E035, validation rows without a training twin, kept EMA-1; one unscaled seed per size): on the first 312,500 to 5M
  training rows, decay 2e-2 x 10M/n (6.4e-1 down to 4e-2) read above the unscaled 2e-2 at every size, by +0.0018,
  +0.0009, +0.0029, +0.0056 and +0.0048 (the scaled points at 2.5M and 5M are means of two seeds; the seed SD at 5M is
  0.0023), and the unscaled runs kept earlier epochs (12-14 below 5M rows and 20 at 5M, against 23-26). Holding
  tau_epoch fixed as the rows shrink (arxiv:2405.13698, l.294) is better than leaving the decay unscaled for this recipe
  on fewer rows: one unscaled seed per size, the differences paired by seed 1 at 312,500 and 625,000 rows are within
  seed noise, and the sign is the same at all five sizes (sign test p 0.031). E047 does not compare 1/n with other
  scalings. At 10M rows the two arms are the same runs, and the 10M result above is unchanged.
With BatchNorm the result is mixed: stronger decay improves the final weights and shrinks the late decline by moving
its onset later, and does not raise the kept 1-epoch EMA (I006, closed as wontfix on 2026-12-18).

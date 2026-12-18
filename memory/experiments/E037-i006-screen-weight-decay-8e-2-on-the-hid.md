---
type: experiment
id: E037-i006-screen-weight-decay-8e-2-on-the-hid
title: 'I006 screen: weight decay 8e-2 on the hidden matrices only'
status: completed
result: refuted
hypothesis: 'Weight decay 8e-2 on the five hidden matrices, 2e-2 on the output matrix,
  lowers auc_ema1_drop and delays the 1-epoch EMA''s peak as 8e-2 on all matrices
  does (the timing reading: decay on the normalized layers sets when memorization
  starts)'
stage: screening
baseline: E035-i006-screen-control-batchnorm-mlp-weight
runs: [i006-wd8e-2-hidden/4423402d14-s1, i006-wd8e-2-hidden/4423402d14-s2, i006-wd8e-2-hidden/4423402d14-s3]
queue: queue/q014-i006-screen.yaml
sources: ['arxiv:1810.12281', 'arxiv:2305.17212', I006-batchnorm-mlp-memorizes-late-in-the-cosi]
tags: [I006, screening, weight-decay, hidden-layers]
date: '2026-12-17'
---

## Hypothesis and prediction
Written 2026-12-17, before any code for the screen. Separates the two places decay acts: on the five hidden
matrices, which BatchNorm makes scale-invariant, decay sets the angle per step but not the function; on the output
matrix it shrinks the logits. In VGG16 and ResNet32 on CIFAR-100, decay on the BatchNorm layers alone gave most of the
regularization and the decline between learning-rate drops, decay on the top layer alone neither (arxiv:1810.12281,
Fig. `fig:first-order-reg`, read from the curves).

Metrics. Issue metric auc_ema1_drop at the last validation evaluation (epoch 40): the best 1-epoch-EMA val AUC
over epochs 1-40 minus the 1-epoch-EMA val AUC at epoch 40, the EMA read with BatchNorm statistics re-estimated for its
own weights (I005); mean over seeds 1-3. Primary metric: the kept 1-epoch EMA's val AUC (`summary.json`, ema.best for
ema1), mean over seeds. Read as well, descriptively: the epoch of each seed's EMA-1 peak, the live analogue of the drop
and its peak epoch, and the hidden and output layers' weight norms per epoch.

Rule, written 2026-12-17 before any code for the screen; each arm against the control E035, same seeds:
- supported: the mean auc_ema1_drop is lower than the control's by more than 2 x s, the mean kept-EMA val AUC is not
  lower than the control's by more than 1 x s', where s and s' are the larger of the two arms' seed standard
  deviations of each metric, and the EMA-1 peak comes at epoch 38 or earlier in every seed of the arm. A peak in the
  last two epochs censors the drop: the result is then "inconclusive (peak at the end)", since pushing the peak to the
  end of the schedule shrinks the drop without showing a cure (I002; I006, Symptom).
- refuted: the mean auc_ema1_drop is not lower than the control's (difference >= 0), or the mean kept-EMA val AUC is
  lower by more than 1 x s'.
- inconclusive: otherwise, and for every arm if the control is not informative (E035's rule).
Readings, stated with the rule (report section 2): cause (the slow anneal of the hidden layers' angle causes the
memorization): E039 supported, E036 and E037 with larger drops. Timing (the anneal only sets when it starts): E039
peaks earlier with an equal or larger drop, E036 and E037 peak later with smaller drops. Output (decay restrains the
function through the output layer): E038 and E036 have smaller drops, E037 and E039 change little.

## Setup
Config `configs/modern/i006_wd8e-2_hidden.yaml`: `optim.weight_decay_hidden: 8e-2`, `optim.weight_decay_output: 2e-2`.
Fidelity: the full protocol data (training rows [0, 10M), the whole 500k validation split), 40 epochs, cosine
over 40 epochs with 1 warmup epoch (min_lr 1e-5), batch 1,024; 5x512 SiLU MLP with BatchNorm before each SiLU, AdamW lr
4e-3; weight EMAs of 1 and 5 epochs read on validation at every epoch with BatchNorm statistics re-estimated on 262,144
rows (`runtime.ema_bn_reestimate_rows`, I005) and kept at their best val AUC. Seeds 1-3. Base:
`configs/modern/i003_wd2e-2_bn.yaml` (bed D of I003's screen). Every arm has its own `experiment.name`: runtime keys
are not part of the run id, so without one the control would resume q012's finished bed D runs. Queue
`queue/q014-i006-screen.yaml` (15 runs, about 31 min each alone, about 7.7 h in all; beside q007 about 11.5 h with q007 slowed to about a third, so q007 is stopped while it runs); readout
`analysis/i006_screen_readout.py`, checked on fake numbers before the runs.

## Results
Queue q014, 2026-12-18 (E035, Results: dates, cost, the independent check). Registered reading
`analysis/i006_screen_readout.py`; the control is informative (E035).

| seed | run | kept EMA-1 val AUC (epoch) | auc_ema1_drop at 40 | live: best (epoch) - final = drop | hours |
|---|---|---|---|---|---|
| 1 | `i006-wd8e-2-hidden/4423402d14-s1` | 0.89486 (35) | 0.00162 | 0.89291 (38) - 0.89263 = 0.00028 | 0.52 |
| 2 | `i006-wd8e-2-hidden/4423402d14-s2` | 0.89598 (35) | 0.00190 | 0.89382 (38) - 0.89345 = 0.00037 | 0.51 |
| 3 | `i006-wd8e-2-hidden/4423402d14-s3` | 0.89616 (36) | 0.00180 | 0.89414 (38) - 0.89369 = 0.00045 | 0.50 |
| mean ± SD | | 0.89567 ± 0.00070 | 0.00177 ± 0.00014 | drop 0.00037 ± 0.00009 | |
| control E035 | | 0.89668 ± 0.00012 | 0.00932 ± 0.00045 | drop 0.00457 ± 0.00034 | |

Readout: "REFUTED (the mean kept-EMA val AUC is lower than the control's by more than 1 x s')": auc_ema1_drop
-0.00754 against the control (2 x s = 0.00090), kept EMA-1 -0.00101 (1 x s' = 0.00070, this arm's SD); mean EMA-1
peak +9.0 epochs, every peak at epoch 38 or earlier. The independent check of `analysis/i006_screen_diagnosis.py`
(section 0) reproduces every number and the verdict.

Significance (post hoc; `analysis/i006_screen_diagnosis.py` sections 8a-8b; arm minus control, Welch over seeds
1-3, 95% intervals, two-sided p): kept EMA-1 -0.00101 [-0.00270, +0.00068], p 0.13 (paired by seed: -0.00176,
-0.00062, -0.00065, p 0.11); auc_ema1_drop -0.00754 [-0.00855, -0.00653], p 0.0005; best live val AUC +0.00235
[+0.00091, +0.00378], p 0.017; final-weights live val AUC +0.00655 [+0.00542, +0.00768], p 0.0002. The arm is
refuted by the 1 x s' clause, but its kept-EMA shortfall is not significant: both intervals include 0. s' is this
arm's own SD (0.00070), inflated by seed 1, 0.00121 below the mean of seeds 2-3 (Analysis); the control's is
0.00012. Every seed lies below every control seed on the kept EMA-1 (0.89486-0.89616 against 0.89660-0.89681; exact
Mann-Whitney p 0.10, the smallest possible with three seeds against three).

`labmind compare i006-control i006-wd8e-2 i006-wd8e-2-hidden i006-wd8e-2-output i006-adamc-hidden --also
auc_ema1_drop` (this arm is C), not the registered metrics (I004): compare reads each run at its best live val-AUC
evaluation (epoch 38 in every seed here), so `best val_auc` is the best live weights and `val_auc_ema1_drop @sel` the
EMA-1 drop at that epoch, not the kept EMA-1 and not the drop at epoch 40 that the rule reads.

```
grp  config    experiment          n  states       best val_auc       val_auc_ema1_drop @sel  test  epochs  time/run  optim.weight_decay  optim.weight_decay_hidden  optim.weight_decay_output  optim.weight_decay_schedule
---  --------  ------------------  -  -----------  -----------------  ----------------------  ----  ------  --------  ------------------  -------------------------  -------------------------  ---------------------------
A    92e932d6  i006-control        3  completed:3  0.8913 ± 1.93e-04  6.67e-04 ± 9.72e-05     -     40      31m01s    0.02                None                       None                       None
B    4217e697  i006-wd8e-2         3  completed:3  0.8934 ± 9.62e-04  9.96e-04 ± 3.49e-04     -     40      30m36s    0.08                None                       None                       None
C    4423402d  i006-wd8e-2-hidden  3  completed:3  0.8936 ± 6.39e-04  7.76e-04 ± 6.63e-05     -     40      30m34s    0.02                0.08                       0.02                       None
D    6e0fb772  i006-wd8e-2-output  3  completed:3  0.8914 ± 3.14e-04  8.67e-04 ± 2.67e-04     -     40      30m46s    0.02                0.02                       0.08                       None
E    f73812f3  i006-adamc-hidden   3  completed:3  0.8903 ± 1.65e-04  7.26e-04 ± 2.72e-04     -     40      30m39s    0.02                0.02                       0.02                       corrected
B vs A: val_auc diff +0.00210 (Welch p=0.0584)
B vs A: val_auc_ema1_drop @sel diff +0.00033 (Welch p=0.24)
C vs A: val_auc diff +0.00235 (Welch p=0.0171)
C vs A: val_auc_ema1_drop @sel diff +0.00011 (Welch p=0.196)
D vs A: val_auc diff +0.00011 (Welch p=0.648)
D vs A: val_auc_ema1_drop @sel diff +0.00020 (Welch p=0.324)
E vs A: val_auc diff -0.00100 (Welch p=0.00264)
E vs A: val_auc_ema1_drop @sel diff +0.00006 (Welch p=0.753)
@sel: read at the evaluation where val_auc is best (the checkpoint selection keeps)
```

## Analysis
The rule's refuting clause on the kept EMA-1 is met (-0.00101 against 1 x s' = 0.00070). The other conditions of
support hold by wide margins (drop -0.00754 against 2 x s = 0.00090; peaks at 35, 35, 36), so the verdict rests on
the kept EMA-1 alone, on a shortfall that Welch's test does not separate from 0 (Results). The hypothesis holds for
what it predicted (a lower drop and a later peak, as E036); like E036's, its kept EMA-1 is lower than the control's.
Numbers below from `analysis/i006_screen_diagnosis.py` (sections 1-6 and 8); figures `screen-*` of the I006 report.

A limitation of the rule, as in E036 and recorded without changing the verdict (which rests on the kept EMA-1, not on
the drop): its guard against a censored drop, a peak in the last two epochs, did not catch these runs. Their EMA-1
peaks come with 0.34% of the schedule's lr integral left on average (0.22-0.40% per seed; section 3g), while the live
weights peak at epoch 38 and the EMA-5 at epoch 40 in every seed. A guard on the share of the lr integral left after
the peak would have caught it.

This arm reads as E036 (8e-2 on all six) on every measure: drop 0.00177 against 0.00184, EMA-1 peaks at the same
epochs, live peaks at 38, 38, 38 (E036 39, 38, 38) and live drop 0.00037 against 0.00039; layer-3 norm at epoch 40
16.6 against 16.8; update RMS of layers 2-4 at 0.72, 0.85 and 0.83 of the control's (norm recursion; AdamW state
0.69, 0.83, 0.82); fixed-weight gap +0.0173 at the kept EMA-1 and +0.0331 at the final weights (E036 +0.0176,
+0.0339); val BCE rise from the kept EMA-1 to the final weights 0.00579 (ranking 0.00449, calibration share 0.22).
With 2e-2 instead of 8e-2 on the output matrix, that matrix ends larger (|w_out| 1.522 against 1.084 at epoch 40)
and layer 5's BatchNorm gains smaller (mean |gain| 0.116 against 0.191), and the logits have the same spread (logit
SD 2.844 against 2.846 at epoch 40). The effect of 8e-2 in E036 therefore comes from the hidden matrices.

Mechanism, as in E036 (Analysis there): the norms of hidden layers 2-4 held at 0.36-0.42 of the control's at epoch 10
and 0.23-0.26 at epoch 40 (section 8c), 1,298-1,339 of 2,560 units left on at the kept EMA-1 (control 1,800-1,831),
slower learning (live val AUC 0.85769 at epoch 10 against 0.87674), the EMA-1 peak 9 epochs later at lr 0.038 of
peak, the EMA-5 peak at epoch 40 in every seed. The drop splits into the live weights' gain after the EMA-1 peak epoch
(-0.00112) and the EMA-1's lead lost by epoch 40 (0.00289, from +0.00353 to +0.00064; 163% of the drop): mechanically
the lead an EMA that peaks before the end of the anneal loses as the lr reaches zero, with the live weights still
gaining. The kept EMA-1 leads the best live weights by +0.00204 ± 0.00011 against the control's +0.00540 (at the live
peak +0.00127: statistics +0.00010, averaging +0.00117), while the best live weights read 0.89363 ± 0.00064 (+0.00235
over the control).

Delay or cure (post hoc), as in E036 (Analysis there): the small drop is consistent with a delay of the onset; a cure
is neither shown nor excluded at 40 epochs. The running training BCE falls fastest over epochs 35-40 (by 0.0205;
the control's over epochs 30-35, by 0.0220), the live peaks at epoch 38 and the EMA-5 peaks at epoch 40 are censored
by the end of the schedule, and the drop lies with the other arms' on one rising curve of the share of the lr
integral left after the EMA-1 peak (0.0034 here, drop 0.00177).

Fidelity (section 6; a description, not a prediction for 120 epochs): before the peak the EMA-1 still rises 0.00032
per 2.5% of the schedule over the last 3 epochs (0.00047 over 5; control 0.00011, 0.00018) and the live weights
gain 0.00336 over the last 10% of the schedule before their peak (control 0.00143); E036's Analysis sets this beside
I003's 4e-2 at 40 and 120 epochs. Whether the kept-EMA shortfall belongs to the 40-epoch fidelity is not shown.

Readings. Cause (E037 with a larger drop): contradicted. Timing (later peak, smaller drop): as predicted, but this
arm, like E036, adds little to the timing evidence, which rests mostly on E039: its drop is the EMA-1 lead lost as the
lr reaches zero (above). Output (E037 changes little): its predictions failed (E038 unchanged; this arm equals E036),
so 8e-2 acts through the hidden layers.

Anomaly: seed 1 reads 0.00121 below the mean of seeds 2-3 on the kept EMA-1 (best live -0.00107). Seed 1's
initialization and data order are shared by all five arms, and its kept EMA-1 is not low in the three without 8e-2 on
the hidden matrices, so this is the interaction of seed 1 with 8e-2 hidden decay seen in E036 (Analysis there), in
two near-identical arms. Its live weights trail at most epochs from 5 on (-0.00129 at 5, -0.00241 at 10, -0.00291 at
20, -0.00127 at 30, -0.00094 at 40) and its running training BCE is higher (0.3858 at epoch 40 against 0.3837 and
0.3837). Not the readout (fresh BatchNorm rows move the kept EMA-1 by 0.00001), not units switched off (1,301 left on
against 1,339 and 1,298), not dead units (at most 1.2% of layer 5, seeds 2-3 0.6%). Descriptive only (the rule stands
on seeds 1-3): on seeds 2-3 alone the kept EMA-1 is -0.00063 against the control with s' = 0.00015, so the arm would
still read refuted; with seed 1 replaced by the mean of seeds 2-3 the difference would be -0.00061.

## Follow-ups
- As E036: open questions whether the lower kept EMA-1 belongs to the 40-epoch schedule and whether the small drop is
  a delay of the onset or a cure; why seed 1 fits the training rows more slowly under 8e-2 hidden decay is unexplained.

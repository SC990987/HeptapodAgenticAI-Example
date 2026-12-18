---
type: experiment
id: E036-i006-screen-weight-decay-8e-2-on-all-six
title: 'I006 screen: weight decay 8e-2 on all six weight matrices'
status: completed
result: refuted
hypothesis: Weight decay 8e-2 on all six weight matrices lowers auc_ema1_drop below
  the control's and moves the 1-epoch EMA's peak later, continuing the trend from
  2e-2 to 4e-2 (live drop at 40 epochs 0.00457 ± 0.00034 to 0.00176 ± 0.00014; EMA-1
  drop at 120 epochs 0.01728 ± 0.00055 to 0.00994 ± 0.00048), without lowering the
  kept EMA's val AUC by more than one seed standard deviation
stage: screening
baseline: E035-i006-screen-control-batchnorm-mlp-weight
runs: [i006-wd8e-2/4217e69737-s1, i006-wd8e-2/4217e69737-s2, i006-wd8e-2/4217e69737-s3]
queue: queue/q014-i006-screen.yaml
sources: ['arxiv:2305.17212', I006-batchnorm-mlp-memorizes-late-in-the-cosi]
tags: [I006, screening, weight-decay]
date: '2026-12-17'
---

## Hypothesis and prediction
Written 2026-12-17, before any code for the screen. Under AdamW a BatchNorm layer's weights settle where decay
balances the update's growth, at an angle per step of about sqrt(2 lr wd (1 - beta1) / (1 + beta1)) (arxiv:2305.17212):
four times the decay doubles the angle. If a large angle late in the anneal drove the memorization, 8e-2 would make
it worse; this project's runs show the opposite trend from 2e-2 to 4e-2 (I006, Diagnosis), which this arm extends.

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
Config `configs/modern/i006_wd8e-2.yaml`: `optim.weight_decay: 8e-2` on all six weight matrices.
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
| 1 | `i006-wd8e-2/4217e69737-s1` | 0.89448 (35) | 0.00187 | 0.89227 (39) - 0.89191 = 0.00037 | 0.52 |
| 2 | `i006-wd8e-2/4217e69737-s2` | 0.89593 (35) | 0.00185 | 0.89383 (38) - 0.89350 = 0.00033 | 0.51 |
| 3 | `i006-wd8e-2/4217e69737-s3` | 0.89605 (36) | 0.00180 | 0.89403 (38) - 0.89355 = 0.00048 | 0.50 |
| mean ± SD | | 0.89548 ± 0.00088 | 0.00184 ± 0.00003 | drop 0.00039 ± 0.00008 | |
| control E035 | | 0.89668 ± 0.00012 | 0.00932 ± 0.00045 | drop 0.00457 ± 0.00034 | |

Readout: "REFUTED (the mean kept-EMA val AUC is lower than the control's by more than 1 x s')": auc_ema1_drop
-0.00747 against the control (2 x s = 0.00090), kept EMA-1 -0.00119 (1 x s' = 0.00088; s' is this arm's SD, the
control's is 0.00012); mean EMA-1 peak +9.0 epochs, every peak at epoch 38 or earlier. The independent check of
`analysis/i006_screen_diagnosis.py` (section 0) reproduces every number and the verdict.

Significance (post hoc; `analysis/i006_screen_diagnosis.py` sections 8a-8b; arm minus control, Welch over seeds
1-3, 95% intervals, two-sided p): kept EMA-1 -0.00119 [-0.00331, +0.00093], p 0.14 (paired by seed: -0.00214,
-0.00067, -0.00076, p 0.13); auc_ema1_drop -0.00747 [-0.00859, -0.00636], p 0.001; best live val AUC +0.00210
[-0.00017, +0.00437], p 0.058; final-weights live val AUC +0.00628 [+0.00424, +0.00831], p 0.003. The arm is
refuted by the 1 x s' clause, but its kept-EMA shortfall is not significant: both intervals include 0. s' is this
arm's own SD (0.00088), inflated by seed 1, 0.00151 below the mean of seeds 2-3 (Analysis); the control's is
0.00012. Every seed lies below every control seed on the kept EMA-1 (0.89448-0.89605 against 0.89660-0.89681; exact
Mann-Whitney p 0.10, the smallest possible with three seeds against three).

`labmind compare i006-control i006-wd8e-2 i006-wd8e-2-hidden i006-wd8e-2-output i006-adamc-hidden --also
auc_ema1_drop` (this arm is B), not the registered metrics (I004): compare reads each run at its best live val-AUC
evaluation (epochs 39, 38, 38 here), so `best val_auc` is the best live weights and `val_auc_ema1_drop @sel` the EMA-1
drop at that epoch, not the kept EMA-1 and not the drop at epoch 40 that the rule reads.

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
The rule's refuting clause on the kept EMA-1 is met (-0.00119 against 1 x s' = 0.00088). The other conditions of
support hold by wide margins (drop -0.00747 against 2 x s = 0.00090; peaks at 35, 35, 36, none in the last two
epochs), so the verdict rests on the kept EMA-1 alone, on a shortfall that Welch's test does not separate from 0
(Results). Of the hypothesis, the lower drop and the later peak hold, and the kept EMA-1 within one seed SD fails.
Numbers below from `analysis/i006_screen_diagnosis.py` (sections 1-6 and 8); figures `screen-*` of the I006 report.

A limitation of the rule, recorded without changing the verdict (which rests on the kept EMA-1, not on the drop): its
guard against a censored drop, a peak in the last two epochs, did not catch these runs. Their EMA-1 peaks come with
0.34% of the schedule's lr integral left on average (0.22-0.40% per seed; section 3g), while the live weights peak at
epochs 39, 38, 38 and the EMA-5 at epoch 40. A guard on the share of the lr integral left after the peak would have
caught it.

What 8e-2 did. It holds the norms of hidden layers 2-4 at 0.36-0.43 of the control's at epoch 10 and 0.23-0.27 at
epoch 40 (0.39-0.45 at epoch 5; section 8c; layer 3: 63.5 against 148.8 at epoch 10, 16.8 against 63.2 at 40), so at
matched epochs, where the lr is the same, the step proxy lr sqrt(D)/|W| is about 2-4 times the control's from epoch 5
on (the inverse of these ratios; figure `screen-step` (b)); the update RMS is lower, 0.72, 0.85 and 0.82 of the
control's in layers 2-4 by the norm recursion and by the AdamW state of `last.pt` alike. Learning is slower: live val
AUC 0.85964 at epoch 10 against 0.87674, and running training BCE 0.3841 at epoch 40 against 0.3568. More units are
switched off by a BatchNorm gain below 1e-3 (1,334-1,352 of 2,560 left on at the kept EMA-1, against 1,800-1,831).
The EMA-1 peaks 9 epochs later (lr 0.038 of its peak, 0.34% of the schedule's lr integral still to come), the live
weights at epochs 39, 38, 38, and the EMA-5 at epoch 40 in every seed.

What the drop is made of. From the EMA-1 peak epoch to epoch 40 the live weights still gain 0.00084, and the drop
(0.00184) is the EMA-1's lead over the live weights lost in the last 4-5 epochs (0.00268, from +0.00334 to +0.00066;
146% of the drop): mechanically the lead an EMA that peaks before the end of the anneal loses as the lr reaches zero,
with the live weights still gaining. With fixed weights in evaluation mode the gap between val BCE and the BCE of
500,000 training rows grows from +0.0176 at the kept EMA-1 to +0.0339 at the final weights (control +0.0216 to
+0.0829), and the val BCE rises by 0.00596 (ranking 0.00466, calibration share 0.22; output scale 1.23 times).

Delay or cure (post hoc). The small drop is consistent with a delay of the onset; a cure is neither shown nor
excluded at 40 epochs. In support of the delay: the five arms' mean drops lie on one rising curve of the share of the
lr integral left after the EMA-1 peak (0.0034 in E036 and E037, drops 0.00184 and 0.00177; 0.0665 in the control
and E038, 0.00932 and 0.00943; 0.1365 in E039, 0.01195; section 1c); the running training BCE of the 8e-2 arms
falls fastest over epochs 35-40 (by 0.0207 here, 0.0205 in E037), as the control's does over epochs 30-35 (0.0220;
section 1d); and their live peaks at epochs 38-39 and EMA-5 peaks at epoch 40 are censored by the end of the
schedule, so no decline after them can show.

Why the kept EMA-1 is lower while the live weights peak higher. The best live weights read 0.89338 ± 0.00096 against
0.89128 (+0.00210), but at its late peak the EMA-1 adds less: kept EMA-1 minus best live +0.00211 ± 0.00009 against
+0.00540 ± 0.00008. At the live peak the EMA-1's lead is +0.00111 (statistics +0.00009, averaging +0.00102) against
the control's +0.00473. At matched epochs the lead is larger than the control's (+0.0157 against +0.0095 at epoch 20,
+0.0089 against +0.0047 at 30) and equal at 40 (+0.0007), so the smaller lead goes with the peak's place late in the
anneal, where the weights move little within an epoch. The kept EMA-5 (epoch 40 in every seed) reads 0.00151 below
the kept EMA-1 (control 0.00031).

Fidelity (section 6; a description, not a prediction for 120 epochs). Before its peak the EMA-1 still rises 0.00032
per 2.5% of the schedule over the last 3 epochs (0.00047 over 5) against the control's 0.00011 (0.00018); the live
weights gain 0.00272 over the last 10% of the schedule before their peak (control 0.00143; I003's 40-epoch bed C at
4e-2, 0.00150; at 120 epochs E028 0.00144 and E029, 4e-2, 0.00380). In the one decay pair measured at both lengths,
4e-2 against 2e-2, the live peak gained about as much at 40 epochs (bed C minus bed D +0.00215) as at 120 (E029 minus
E028 +0.00166), and at 120 epochs the kept EMA-1 was not lower (+0.00020); bed C has no valid kept EMA-1 at 40 epochs
(I005). Whether this arm's kept-EMA shortfall belongs to the 40-epoch fidelity is not shown by these runs.

Readings. Cause (E036 with a larger drop): contradicted. Timing (later peak, smaller drop): as predicted, but this arm
adds little to the timing evidence, which rests mostly on E039: its drop is the EMA-1 lead lost as the lr reaches zero
(above), with the live weights still gaining after the EMA-1 peak. Output (smaller drop): as predicted for this arm,
but the reading's predictions failed elsewhere (E038 unchanged; E037 equals this arm), so 8e-2 acts through the
hidden layers.

Anomaly: seed 1. Its kept EMA-1 (0.89448) is 0.00151 below the mean of seeds 2-3 (best live -0.00166), and E037's
seed 1 is 0.00121 below. Seed 1's initialization and order of training rows are shared by all five arms, and in the
three arms without 8e-2 on the hidden matrices its kept EMA-1 is not low (E035 -0.00009, E038 +0.00032, E039 -0.00004
against the mean of seeds 2-3); the shortfall is therefore an interaction of seed 1 with 8e-2 hidden decay, seen in
two near-identical arms (seed 1's epoch-1 live val AUC 0.84000 here and 0.83989 in E037, against 0.84406-0.84422 in
the other three). Seed 1's live weights trail seeds 2-3 at most epochs from 10 on (-0.00106 at 10, -0.00127 at 20,
-0.00271 at 30, -0.00162 at 40) and its running training BCE is higher (0.3858 at epoch 40 against 0.3832 and
0.3835): it fits the training rows more slowly. Ruled out: the readout (its BatchNorm statistics re-estimated on
262,144 fresh training rows move the kept EMA-1 by at most 0.00001), dead units (at most 0.4% of a layer in any
seed), units switched off (1,334 left on against 1,352 and 1,337; within the 8e-2 arms the kept EMA-1 does not follow
the units left on, r = +0.16 over 6 runs), and the norms (at epoch 40 within 0.2 of seeds 2-3 in every layer). Under
2e-2 the same seed trails at epochs 5-10 too (-0.00169, -0.00183) and catches up by epoch 25. Descriptive only (the
rule stands on seeds 1-3): on seeds 2-3 alone the kept EMA-1 is -0.00072 against the control with s' = 0.00015, so the
arm would still read refuted; with seed 1 replaced by the mean of seeds 2-3 the difference would be -0.00069.

## Follow-ups
- Open question: whether 8e-2's lower kept EMA-1 belongs to the 40-epoch schedule (the runs reach their best only as
  the anneal ends); these runs cannot tell.
- Open question: whether the small drop is a delay of the onset or a cure; at 40 epochs it is consistent with a delay,
  and neither is shown (Analysis).
- Open question: why seed 1 fits the training rows more slowly under 8e-2 hidden decay (Analysis).

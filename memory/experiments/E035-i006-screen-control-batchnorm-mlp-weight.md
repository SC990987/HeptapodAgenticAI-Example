---
type: experiment
id: E035-i006-screen-control-batchnorm-mlp-weight
title: 'I006 screen control: BatchNorm MLP, weight decay 2e-2 on all weight matrices,
  40 epochs'
status: completed
result: supported
hypothesis: 'At 40 epochs on the full data the control shows the late memorization
  this screen measures: the 1-epoch EMA, read with re-estimated BatchNorm statistics,
  peaks at epoch 38 or earlier in every seed and loses more than four seed standard
  deviations of auc_ema1_drop by epoch 40 (predicted 0.002-0.005, the live weights
  having lost 0.00457 ± 0.00034 from an epoch-30 peak in I003''s screen)'
stage: screening
baseline: E028-final-model-of-i003-i002-s-final-configu
runs: [i006-control/92e932d6a4-s1, i006-control/92e932d6a4-s2, i006-control/92e932d6a4-s3]
queue: queue/q014-i006-screen.yaml
sources: [I006-batchnorm-mlp-memorizes-late-in-the-cosi, E028-final-model-of-i003-i002-s-final-configu]
tags: [I006, screening, control, batchnorm, weight-decay]
date: '2026-12-17'
---

## Hypothesis and prediction
Written 2026-12-17, before any code for the screen. The control is I003's final configuration (E028) at 40
epochs: weight decay 2e-2 on all six weight matrices. In I003's 40-epoch screen this configuration's live weights
peaked at epoch 30 and lost 0.00457 ± 0.00034 by epoch 40 (I006, Symptom); its EMA readouts there used the live
network's statistics (I005), so the EMA's drop at 40 epochs has not been measured.

Control rule: the screen is informative if the control's mean auc_ema1_drop exceeds four of its seed standard
deviations and its EMA-1 peak comes at epoch 38 or earlier in every seed. Otherwise every arm is inconclusive at this
fidelity, and the arms that matter go to 120 epochs.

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
Config `configs/modern/i006_control.yaml`: `optim.weight_decay: 2e-2` on all six weight matrices.
Fidelity: the full protocol data (training rows [0, 10M), the whole 500k validation split), 40 epochs, cosine
over 40 epochs with 1 warmup epoch (min_lr 1e-5), batch 1,024; 5x512 SiLU MLP with BatchNorm before each SiLU, AdamW lr
4e-3; weight EMAs of 1 and 5 epochs read on validation at every epoch with BatchNorm statistics re-estimated on 262,144
rows (`runtime.ema_bn_reestimate_rows`, I005) and kept at their best val AUC. Seeds 1-3. Base:
`configs/modern/i003_wd2e-2_bn.yaml` (bed D of I003's screen). Every arm has its own `experiment.name`: runtime keys
are not part of the run id, so without one the control would resume q012's finished bed D runs. Queue
`queue/q014-i006-screen.yaml` (15 runs, about 31 min each alone, about 7.7 h in all; beside q007 about 11.5 h with q007 slowed to about a third, so q007 is stopped while it runs); readout
`analysis/i006_screen_readout.py`, checked on fake numbers before the runs.

## Results
Queue q014 ran the 15 runs of E035-E039 one at a time on MPS between 2026-12-18 03:03 and 10:44 UTC (no resume; 30.2-31.6
min of active time each, 7.68 h in all; commit 5013dca, dirty only in `memory/experiments/runs.jsonl`). Registered
reading: `analysis/i006_screen_readout.py`, run on 2026-12-18 after the queue finished.

| seed | run | kept EMA-1 val AUC (epoch) | auc_ema1_drop at 40 | live: best (epoch) - final = drop | hours |
|---|---|---|---|---|---|
| 1 | `i006-control/92e932d6a4-s1` | 0.89662 (27) | 0.00881 | 0.89124 (30) - 0.88707 = 0.00418 | 0.53 |
| 2 | `i006-control/92e932d6a4-s2` | 0.89660 (26) | 0.00968 | 0.89111 (30) - 0.88637 = 0.00474 | 0.51 |
| 3 | `i006-control/92e932d6a4-s3` | 0.89681 (26) | 0.00946 | 0.89149 (30) - 0.88669 = 0.00480 | 0.51 |
| mean ± SD | | 0.89668 ± 0.00012 | 0.00932 ± 0.00045 | drop 0.00457 ± 0.00034 | |

Control rule: informative. The mean auc_ema1_drop, 0.00932, exceeds four seed SDs (0.00181), and the EMA-1 peaks come
at epochs 27, 26 and 26. The hypothesis holds on both counts, but its predicted size was too small: the drop is 1.9
times the upper bound of the predicted range (0.00932 against 0.005) and about twice what the live weights lose
(0.00457 ± 0.00034 from an epoch-30 peak in every seed).

The arms against this control (same readout; s, s' the larger of the two seed SDs of the drop and of the kept EMA-1):

| arm | mean auc_ema1_drop | minus control (2 x s) | mean kept EMA-1 | minus control (1 x s') | EMA-1 peaks | verdict |
|---|---|---|---|---|---|---|
| E036 8e-2 on all six | 0.00184 ± 0.00003 | -0.00747 (0.00090) | 0.89548 ± 0.00088 | -0.00119 (0.00088) | 35, 35, 36 | refuted |
| E037 8e-2 hidden | 0.00177 ± 0.00014 | -0.00754 (0.00090) | 0.89567 ± 0.00070 | -0.00101 (0.00070) | 35, 35, 36 | refuted |
| E038 8e-2 output | 0.00943 ± 0.00030 | +0.00012 (0.00090) | 0.89670 ± 0.00023 | +0.00002 (0.00023) | 27, 26, 26 | refuted |
| E039 AdamC hidden | 0.01195 ± 0.00063 | +0.00263 (0.00126) | 0.89554 ± 0.00012 | -0.00113 (0.00012) | 22, 22, 23 | refuted |

Significance beside the verdicts (post hoc; `analysis/i006_screen_diagnosis.py` sections 8a-8b; arm minus control,
Welch over seeds 1-3, 95% intervals, two-sided p). Kept EMA-1: E036 -0.00119 [-0.00331, +0.00093] p 0.14, paired by
seed p 0.13; E037 -0.00101 [-0.00270, +0.00068] p 0.13, paired p 0.11; E038 +0.00002 [-0.00044, +0.00049] p 0.89;
E039 -0.00113 [-0.00140, -0.00086] p 0.0003, paired p 0.013. auc_ema1_drop: E036 -0.00747 [-0.00859, -0.00636]
p 0.001; E037 -0.00754 [-0.00855, -0.00653] p 0.0005; E038 +0.00012 [-0.00080, +0.00104] p 0.73; E039 +0.00263
[+0.00134, +0.00393] p 0.006. On the kept EMA-1 every seed of E036, E037 and E039 lies below every control seed
(exact Mann-Whitney p 0.10, the smallest possible with three seeds against three). E036 and E037 are refuted by the
1 x s' clause although their kept-EMA shortfall is not significant (both intervals include 0): s' is their own SD,
inflated by seed 1 (E036, E037, Analysis). E038 is refuted by the sign of +0.00012 alone.

Independent check (`analysis/i006_screen_diagnosis.py` section 0, its own parser of `metrics.jsonl`, resume rewinds
included, and of `summary.json`): for all 15 runs the kept EMA-1 and EMA-5 val AUC and epochs, auc_ema1_drop at epoch
40, the EMA-1 peak epochs and the live best, final and drop equal the readout's (largest difference 0), and a separate
implementation of the rules gives the same five verdicts, also with population SDs or the control's SDs alone. The
optimizer state of `last.pt` confirms each arm's decay (E039's hidden group at 5e-05 for lr 1e-05, 2e-2 x lr/4e-3).
This control's training is that of I003's bed D (q012, same config hash): its live val AUC, live val BCE and running
training BCE are identical at every epoch of seeds 1-3, so the readout code added for I006 left training unchanged.
Read again on the CPU, the 60 checkpoints of the screen (`ema1_best`, `ema5_best`, `best`, `last`) reproduce their
logged val AUC within 1.2e-08; `ema1_best.pt` carries the re-estimated BatchNorm statistics (256 batches), and
re-estimating them on the CPU moves its val AUC by at most 6.1e-09.

`labmind compare i006-control i006-wd8e-2 i006-wd8e-2-hidden i006-wd8e-2-output i006-adamc-hidden --also
auc_ema1_drop`, not the registered metrics (I004): compare reads each run at its best live val-AUC evaluation, so
`best val_auc` is the best live weights and `val_auc_ema1_drop @sel` the EMA-1 drop at that epoch (30 for this
control, 38-39 for E036 and E037), not the kept EMA-1 and not the drop at epoch 40 that the rule reads.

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
The control shows the memorization the screen measures, so the screen is informative and each arm is read by its
rule. Numbers below are from `analysis/i006_screen_diagnosis.py` (validation and training rows only, CPU; its
section numbers in brackets); figures `screen-curves`, `screen-ema-lead`, `screen-step` and `screen-gap` of the I006
report.

Curves [1]. The EMA-1 peaks at epochs 27, 26, 26, where the lr is 0.276 ± 0.021 of its peak and 6.7% of the schedule's
lr integral is still to come; the live weights peak at epoch 30 (lr 0.156 of peak) and the EMA-5 at epochs 32, 31, 31
(it then loses 0.00351 ± 0.00024). The running training BCE falls fastest over epochs 30-35 (by 0.0220) and by
0.0492 ± 0.0026 from the EMA-1 peak to epoch 40 (0.3568 at 40). Stop reason `early_stopping`: the val loss had not
improved for 10 epochs at epoch 40, the first epoch the rule may act (min_epochs 40); every run trained 40 epochs.

What the drop is made of [2]. The drop at epoch 40 splits exactly into the live weights' decline from the EMA-1 peak
epoch to epoch 40, 0.00316, and the EMA-1's lead over the live weights that is gone by epoch 40, 0.00616 (from
+0.00681 at the EMA-1 peak to +0.00065 at 40; 0.66 of the drop, 0.61-0.70 per seed). The lead component is not by
itself evidence of memorization: any run whose EMA-1 peaks before the end of the anneal loses its lead as the lr
reaches zero. The lead shrinks with the step (EMA-1 minus live val AUC, seed means: +0.0102 at epoch 15, +0.0075 at
25, +0.0047 at 30, +0.0021 at 35, +0.0007 at 40). At the live peak (epoch 30) it is +0.00473: +0.00023 from the
BatchNorm statistics (the live checkpoint re-read with statistics re-estimated on the EMA readouts' rows) and +0.00450
from averaging; the EMA-1's earlier peak adds +0.00067, so the kept EMA-1 leads the best live weights by +0.00540 ±
0.00008. The kept EMA-5 reads 0.00031 below the kept EMA-1.

The memorization [4]. With fixed weights in evaluation mode, the gap between the val BCE and the BCE of 500,000 training
rows grows from +0.0216 at the kept EMA-1 to +0.0829 at the final weights; like for like on the live weights, from
+0.0321 at the live peak to +0.0829. The training rows' AUC reaches 0.92459 against 0.88671 on validation. From the
kept EMA-1 to the final weights the val BCE rises by 0.02750: 0.01838 in ranking (held-out isotonic BCE) and 0.00912 in
calibration (share 0.33; Platt slope 0.975 to 0.769, logit SD 2.688 to 3.254, output scale |gain_5 x w_out| 2.446 to
4.288, 1.75 times); from the live peak it rises by 0.01700, with a calibration share of 0.49. Over the same span hidden
layers 2-4 turn 27.1, 28.8 and 29.5 degrees while their norms fall to 0.67 of their value. No unit is dead; BatchNorm
gains below 1e-3 switch off 48, 12, 9, 17 and 59% of the units of layers 1-5 at the kept EMA-1.

Onset observation [8d] (post hoc; an observation, not a mechanism). In the screen the EMA-1 peaks about where the
running training BCE (training mode, batch statistics) reaches the run's lowest EMA-1 val BCE; at 120 epochs less
closely. In this control it lies 0.0019-0.0044 above that lowest val BCE at the EMA-1 peak (0.4046-0.4067 against
0.4024-0.4028) and crosses it at epoch 28, 1-2 epochs after the peak. Over the 15 screen runs the running training
BCE at the EMA-1 peak lies in 0.3994-0.4077 (-0.0043 to +0.0045 from the lowest EMA-1 val BCE, crossing it 0-2 epochs
after the peak); in E022, E028 and E029 at 120 epochs in 0.4017-0.4113 (E028 and E029 0.0033-0.0091 above, crossing
3-11 epochs after the peak; E022, without normalization, 0.0020-0.0059 below, crossing 1-7 epochs before it), while
the lr at these peaks ranges from 0.028 to 0.441 of its peak.

The step at the peaks [3, 8e; a post hoc proxy]. lr sqrt(D) rho / |W| of layers 2-4, from the live norms logged per
epoch, is 0.00652 ± 0.00026 rad per update at the EMA-1 peak with rho = 1 and 0.00592 with the update RMS the norm
recursion implies (rho 0.822, 0.974, 0.947 for layers 2-4, epochs 5-20); 0.00432 and 0.00393 at the live peak. One
epoch of peak resolution moves the proxy by 8.5-9.7% at the EMA-1 peak and 14.3% at the live peak. How good the proxy
is: the implied rho gives the same ratios between arms as the AdamW state of `last.pt` (E036 over this control,
layers 2-4: 0.72, 0.85, 0.82 from both), but it lies 10-30% above the update RMS measured at every step of E028's seed
7 under the same decay (0.633-0.637, 0.877-0.880 and 0.857-0.860 for layers 2-4 over lr/peak 0.03-0.50), and the
recursion is ill-conditioned here after epoch 29 (the update term below 20% of |W|^2). The proxy therefore compares
arms to a few percent; its absolute value is uncertain by up to about 30%.

Readings across the screen (stated with the rule; each arm's record has its own). Cause: contradicted (E039's drop is
larger, +0.00263; E036's and E037's smaller). Timing: as predicted for the three arms it names (E039 peaks 4 epochs
earlier with a larger drop; E036 and E037 peak 9 epochs later with smaller drops): the changes of decay move the
onset. E039 carries most of this evidence: the 8e-2 arms' drops are mechanically the EMA-1 lead lost as the lr reaches
zero (146% and 163% of their drops), with the live weights still gaining after the EMA-1 peak. Output: its
predictions failed (E038 unchanged; E037 equals E036), so 8e-2 acts through the hidden layers.

The onset step (post hoc; [3e, 8e]). At the EMA-1 peak the step proxy (rho = 1) differs across the five arms by a
factor of at most 1.45 (coefficient of variation 0.18) while the lr differs by 11.4 (0.81); at the live peak 4.4
against 40.8. E039 reaches its EMA-1 peak at 0.91 times this control's step and its live peak at 0.95 times, with an
lr there 1.55 and 1.92 times the control's: within about one epoch of peak resolution (one epoch moves the proxy by
9.3-10.1% at E039's EMA-1 peak). E038 agrees as well (0.00649 and 0.00408), but by construction: its hidden decay is
the control's and its hidden norms lie within 1% of the control's, so the agreement rests on this control and E039.
E036 and E037 peak at 0.69-0.70 times the control's step (EMA-1) and 0.23-0.28 times (live), within the schedule's
last five epochs, where one epoch moves the proxy by 31.5-42.1%: these runs do not establish one onset step.

No anomaly: the seeds' kept EMA-1 lie within 0.00021; seed 1's live weights trail seeds 2-3 at epochs 5-10 (-0.00169,
-0.00183) and catch up by epoch 25 (-0.00002).

## Follow-ups
- Open question: whether auc_ema1_drop measures the memorization the issue names when most of it is EMA lead lost at
  the end of the anneal (here 0.00616 of 0.00932); the live decline from the EMA-1 peak epoch (0.00316) isolates the
  live weights' part.
- Open question: whether the onset observation (the EMA-1 peaking where the running training BCE reaches the lowest
  val BCE) holds beyond these 30 runs.

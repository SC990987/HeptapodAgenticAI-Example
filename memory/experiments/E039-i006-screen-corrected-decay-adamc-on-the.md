---
type: experiment
id: E039-i006-screen-corrected-decay-adamc-on-the
title: 'I006 screen: corrected decay (AdamC) on the hidden matrices'
status: completed
result: refuted
hypothesis: 'AdamC on the five hidden matrices (their decay scaled by lr_t / lr_max,
  so their equilibrium angle anneals with the learning rate) lowers auc_ema1_drop
  below the control''s if the slow anneal of the angle causes the memorization; expected
  from the dose-response instead: an earlier peak and an equal or larger drop (the
  timing reading)'
stage: screening
baseline: E035-i006-screen-control-batchnorm-mlp-weight
runs: [i006-adamc-hidden/f73812f3cc-s1, i006-adamc-hidden/f73812f3cc-s2, i006-adamc-hidden/f73812f3cc-s3]
queue: queue/q014-i006-screen.yaml
sources: ['arxiv:2506.02285', 'arxiv:2305.17212', I006-batchnorm-mlp-memorizes-late-in-the-cosi]
tags: [I006, screening, adamc, weight-decay]
date: '2026-12-17'
---

## Hypothesis and prediction
Written 2026-12-17, before any code for the screen. AdamC scales the decay of normalized layers by the current
learning rate over its peak (arxiv:2506.02285, Alg. `alg:corrected`), so that their angle per step falls with the
learning rate rather than with its square root (arxiv:2305.17212). It is the fix the literature points to if the slow
anneal of the angle causes the memorization; the dose-response of I006's Diagnosis makes that reading less likely,
hence the expected outcome stated in the hypothesis.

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
Config `configs/modern/i006_adamc_hidden.yaml`: `optim.weight_decay_hidden: 2e-2` with `optim.weight_decay_schedule: corrected` (AdamW weight_decay of the hidden group set to 2e-2 x lr_t / lr_max at every step, lr_max = 4e-3), `optim.weight_decay_output: 2e-2` constant.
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
| 1 | `i006-adamc-hidden/f73812f3cc-s1` | 0.89552 (22) | 0.01132 | 0.89035 (26) - 0.88368 = 0.00668 | 0.52 |
| 2 | `i006-adamc-hidden/f73812f3cc-s2` | 0.89567 (22) | 0.01258 | 0.89039 (26) - 0.88280 = 0.00759 | 0.51 |
| 3 | `i006-adamc-hidden/f73812f3cc-s3` | 0.89544 (23) | 0.01194 | 0.89009 (25) - 0.88303 = 0.00706 | 0.51 |
| mean ± SD | | 0.89554 ± 0.00012 | 0.01195 ± 0.00063 | drop 0.00711 ± 0.00046 | |
| control E035 | | 0.89668 ± 0.00012 | 0.00932 ± 0.00045 | drop 0.00457 ± 0.00034 | |

Readout: "REFUTED (the mean auc_ema1_drop is not lower than the control's; the mean kept-EMA val AUC is lower than the
control's by more than 1 x s')": auc_ema1_drop +0.00263 against the control (2 x s = 0.00126), kept EMA-1 -0.00113
(1 x s' = 0.00012); mean EMA-1 peak -4.0 epochs. The optimizer state of `last.pt` shows the hidden group's decay at
5e-05 for lr 1e-05 (2e-2 x lr/4e-3) and the output group's at 2e-2. The independent check of
`analysis/i006_screen_diagnosis.py` (section 0) reproduces every number and the verdict.

Significance (post hoc; `analysis/i006_screen_diagnosis.py` sections 8a-8b; arm minus control, Welch over seeds
1-3, 95% intervals, two-sided p): kept EMA-1 -0.00113 [-0.00140, -0.00086], p 0.0003 (paired by seed: -0.00110,
-0.00092, -0.00137, p 0.013); auc_ema1_drop +0.00263 [+0.00134, +0.00393], p 0.006; best live val AUC -0.00100
[-0.00141, -0.00059], p 0.003; final-weights live val AUC -0.00354 [-0.00448, -0.00259], p 0.0006. Every seed lies
below every control seed on the kept EMA-1 (exact Mann-Whitney p 0.10, the smallest possible with three seeds
against three). Both refuting clauses hold with intervals that exclude 0.

`labmind compare i006-control i006-wd8e-2 i006-wd8e-2-hidden i006-wd8e-2-output i006-adamc-hidden --also
auc_ema1_drop` (this arm is E), not the registered metrics (I004): compare reads each run at its best live val-AUC
evaluation (epochs 26, 26, 25 here), so `best val_auc` is the best live weights and `val_auc_ema1_drop @sel` the EMA-1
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
Both refuting clauses of the rule are met: the mean auc_ema1_drop is 0.00263 above the control's, and the kept EMA-1
is 0.00113 below it against 1 x s' = 0.00012 (every seed below every control seed: 0.89544-0.89567 against
0.89660-0.89681). This is the outcome the hypothesis expected from the dose-response, and the timing reading's
prediction for this arm (an earlier peak with an equal or larger drop); the cause reading predicted a lower drop and
is contradicted. Of the screen's arms this one carries most of the timing evidence: corrected decay moves the onset
earlier, while the 8e-2 arms' smaller drops are EMA lead lost at the end of the anneal (146-163% of their drops, the
live weights still gaining; E035, Analysis). Numbers below from `analysis/i006_screen_diagnosis.py` (sections 1-4 and
8); figures `screen-*` of the I006 report.

What corrected decay did. The hidden decay falls with the lr, so the hidden norms stay where the first epochs put
them (layer 3: 158.6 at epoch 10, 162.5 at 40; control 148.8 and 63.2) and the step proxy lr sqrt(D)/|W| falls with
the lr alone, faster than the control's (figure `screen-step` (b)); the update RMS equals the control's (layers 2-4:
1.01 times by the norm recursion, 1.02-1.04 by the AdamW state). The live weights are ahead of the control's between
epochs 15 and 25 (epoch 20: 0.88793 against 0.88578) and the running training BCE falls faster (by 0.0123 against
0.0083 over epochs 15-20; 0.3527 at epoch 40 against 0.3568). The EMA-1 tracks the control's to epoch 20 (0.89516
against 0.89529) and peaks 4 epochs earlier (22, 22, 23; lr 0.428 of its peak against 0.276) and lower; the live
weights peak at epochs 26, 26, 25 and the EMA-5 at 28.

The larger decline. The drop splits into the live weights' decline from the EMA-1 peak epoch to epoch 40, 0.00610
(control 0.00316), and the EMA-1's lead lost by epoch 40, 0.00585 (control 0.00616): the extra decline is the live
weights'. With fixed weights in evaluation mode the gap between val BCE and the BCE of 500,000 training rows grows
from +0.0224 at the kept EMA-1 to +0.0972 at the final weights, the largest of the screen (control +0.0216, +0.0829),
and the training rows' AUC reaches 0.92647 against 0.88317 on validation. The val BCE rises by 0.03560 (ranking
0.02255, calibration share 0.37; Platt slope 0.971 to 0.734; logit SD 2.686 to 3.378; output scale 2.474 to 4.895,
1.98 times). From the kept EMA-1 to the final weights layers 2-4 turn 30.2, 30.8 and 31.3 degrees (control 27.1,
28.8, 29.5) at a constant norm (last over kept 1.04-1.05; control 0.67), over twice the control's lr integral (sum of
the per-step lr 106.9 against 52.1).

The step at the peaks (sections 3e and 8e; a post hoc proxy). With an lr 1.55 times the control's at the EMA-1 peak
and 1.92 times at the live peak, the step proxy there is 0.91 and 0.95 times the control's (rho = 1: 0.00590 against
0.00652, 0.00410 against 0.00432; with the implied rho 0.92 and 0.96 times): within about one epoch of peak
resolution, since one epoch moves the proxy by 9.3-10.1% at this arm's EMA-1 peak (8.5-9.7% at the control's). Post
hoc, then: making the angle anneal with the lr moved the onset earlier in the schedule, to about the step at which
the control's begins. The 8e-2 arms are a counterexample to a single onset step: their EMA-1 peaks come at 0.69-0.70
times the control's step, though within the schedule's last five epochs, where one epoch moves the proxy by
31.5-42.1% (E035, Analysis). Also post hoc (E035, onset observation): the running training BCE falls fastest over
epochs 25-30 here (by 0.0190) against 30-35 in the control, and reaches the run's lowest EMA-1 val BCE at epoch 23 in
every seed, 0-1 epochs after the EMA-1 peak (control: epoch 28).

No anomaly: the seeds' kept EMA-1 lie within 0.00023; the CPU readouts of all four checkpoints of each seed
reproduce the logged val AUC; the hidden group's decay in `last.pt` is 5e-05 at lr 1e-05 (2e-2 x lr/4e-3).

## Follow-ups
- Open question: whether the onset comes at one value of the hidden layers' angular step per update; this arm and the
  control agree within about one epoch of peak resolution, the 8e-2 arms do not (E035, Analysis).

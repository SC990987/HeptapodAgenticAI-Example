---
type: experiment
id: E035-i006-screen-control-batchnorm-mlp-weight
title: 'I006 screen control: BatchNorm MLP, weight decay 2e-2 on all weight matrices,
  40 epochs'
status: queued
result: pending
hypothesis: 'At 40 epochs on the full data the control shows the late memorization
  this screen measures: the 1-epoch EMA, read with re-estimated BatchNorm statistics,
  peaks at epoch 38 or earlier in every seed and loses more than four seed standard
  deviations of auc_ema1_drop by epoch 40 (predicted 0.002-0.005, the live weights
  having lost 0.00457 ± 0.00034 from an epoch-30 peak in I003''s screen)'
stage: screening
baseline: E028-final-model-of-i003-i002-s-final-configu
runs: []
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
<!-- Paste `labmind compare` output: effect size with uncertainty, cost. -->

## Analysis
<!-- Why it worked or failed; anomalies; whether the decision rule was met. -->

## Follow-ups

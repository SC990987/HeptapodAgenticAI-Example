---
type: experiment
id: E038-i006-screen-weight-decay-8e-2-on-the-out
title: 'I006 screen: weight decay 8e-2 on the output matrix only'
status: completed
result: refuted
hypothesis: 'Weight decay 8e-2 on the output matrix, 2e-2 on the five hidden matrices,
  lowers auc_ema1_drop below the control''s (the output reading: decay restrains the
  function only through the one layer BatchNorm does not follow)'
stage: screening
baseline: E035-i006-screen-control-batchnorm-mlp-weight
runs: [i006-wd8e-2-output/6e0fb7724f-s1, i006-wd8e-2-output/6e0fb7724f-s2, i006-wd8e-2-output/6e0fb7724f-s3]
queue: queue/q014-i006-screen.yaml
sources: ['arxiv:1810.12281', I006-batchnorm-mlp-memorizes-late-in-the-cosi]
tags: [I006, screening, weight-decay, output-layer]
date: '2026-12-17'
---

## Hypothesis and prediction
Written 2026-12-17, before any code for the screen. The complement of E037: if decay restrains memorization
through the one layer whose scale BatchNorm does not undo, raising it there alone should reproduce E036's effect.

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
Config `configs/modern/i006_wd8e-2_output.yaml`: `optim.weight_decay_hidden: 2e-2`, `optim.weight_decay_output: 8e-2`.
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
| 1 | `i006-wd8e-2-output/6e0fb7724f-s1` | 0.89691 (27) | 0.00911 | 0.89154 (31) - 0.88709 = 0.00445 | 0.52 |
| 2 | `i006-wd8e-2-output/6e0fb7724f-s2` | 0.89646 (26) | 0.00969 | 0.89102 (30) - 0.88628 = 0.00475 | 0.51 |
| 3 | `i006-wd8e-2-output/6e0fb7724f-s3` | 0.89672 (26) | 0.00950 | 0.89159 (30) - 0.88660 = 0.00499 | 0.50 |
| mean ± SD | | 0.89670 ± 0.00023 | 0.00943 ± 0.00030 | drop 0.00473 ± 0.00027 | |
| control E035 | | 0.89668 ± 0.00012 | 0.00932 ± 0.00045 | drop 0.00457 ± 0.00034 | |

Readout: "REFUTED (the mean auc_ema1_drop is not lower than the control's)": auc_ema1_drop +0.00012 against the
control (2 x s = 0.00090), kept EMA-1 +0.00002 (1 x s' = 0.00023); mean EMA-1 peak +0.0 epochs. The independent check
of `analysis/i006_screen_diagnosis.py` (section 0) reproduces every number and the verdict.

Significance (post hoc; `analysis/i006_screen_diagnosis.py` sections 8a-8b; arm minus control, Welch over seeds 1-3,
95% intervals, two-sided p): kept EMA-1 +0.00002 [-0.00044, +0.00049], p 0.89 (paired by seed: +0.00029, -0.00013,
-0.00009, p 0.88); auc_ema1_drop +0.00012 [-0.00080, +0.00104], p 0.73; best live val AUC +0.00011 [-0.00054,
+0.00075], p 0.65; final-weights live val AUC -0.00005 [-0.00093, +0.00082], p 0.88. The seeds interleave with the
control's (exact Mann-Whitney p 1.00). No detectable change: the verdict rests on the sign of the drop's difference
alone, and -0.00012 instead of +0.00012 would have read inconclusive.

`labmind compare i006-control i006-wd8e-2 i006-wd8e-2-hidden i006-wd8e-2-output i006-adamc-hidden --also
auc_ema1_drop` (this arm is D), not the registered metrics (I004): compare reads each run at its best live val-AUC
evaluation (epochs 31, 30, 30 here), so `best val_auc` is the best live weights and `val_auc_ema1_drop @sel` the EMA-1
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
No detectable change. The rule's refuting clause is met by the sign of the drop's difference alone (+0.00012,
interval -0.00080 to +0.00104; -0.00012 would have read inconclusive; Results), and no other measure moves
(`analysis/i006_screen_diagnosis.py`, sections 1-4 and 8; figures `screen-*` of the I006 report). The EMA-1 peaks at
the control's epochs (27, 26, 26), the live weights peak at 31, 30, 30 and lose 0.00473 ± 0.00027, and the hidden
layers behave as the control's: the norms of layers 2-4 lie within 1% of the control's at every epoch read (section
8c; layer 3: 63.7 at epoch 40, control 63.2), and from the kept EMA-1 to the last weights layers 2-4 turn 27.2, 29.1
and 29.6 degrees (control 27.1, 28.8, 29.5). With fixed weights in evaluation mode the gap (val BCE minus the BCE of
500,000 training rows) is +0.0217 at the kept EMA-1 and +0.0836 at the final weights (control +0.0216, +0.0829); the
val BCE rises by 0.02781 from the kept EMA-1 to the final weights, 0.01842 of it in ranking (held-out isotonic BCE)
and a calibration share of 0.34 (control 0.02750, 0.01838, 0.33).

Why: the decay shrinks the output matrix (|w_out| 1.041 against 1.495 at the kept EMA-1, 1.524 against 2.236 at epoch
40), but layer 5's BatchNorm gains, which carry no decay in this code, grow to make up for it (mean |gain| 0.280
against 0.201 at the kept EMA-1, 0.321 against 0.221 at epoch 40). Gain and output weight multiply, so the logits
keep the control's spread (logit SD 2.693 at the kept EMA-1 and 3.271 at epoch 40, control 2.688 and 3.254) and the
output scale |gain_5 x w_out| grows by the same factor (1.895 to 3.465, 1.83 times; control 2.446 to 4.288, 1.75
times). Here the output matrix's decay did not restrain the logit scale, because layer 5's undecayed BatchNorm gains
offset it; whether restraining the logit scale would reduce the memorization is therefore untested.

Readings. Output: its predictions failed (this arm unchanged; E037 equals E036), so 8e-2 acts through the hidden
layers. The cause and timing readings predicted nothing for this arm. Its agreement with the control on the step at
the peaks (E035, Analysis) holds by construction: the same hidden decay and hidden norms within 1%. No anomaly: the
three seeds' kept EMA-1 lie within 0.00045, and the CPU readouts of all four checkpoints of each seed reproduce the
logged val AUC.

## Follow-ups
- Open question: whether restraining the logit scale (the output matrix and layer 5's BatchNorm gains together) would
  reduce the memorization; this arm did not test it, since the gains offset the output decay.

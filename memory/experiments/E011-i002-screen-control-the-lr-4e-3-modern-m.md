---
type: experiment
id: E011-i002-screen-control-the-lr-4e-3-modern-m
title: 'I002 screen control: the lr 4e-3 modern MLP with weight-EMA readouts'
status: completed
result: inconclusive
hypothesis: Rerun with weight-EMA readouts of 1 and 5 epochs, E007's lr 4e-3 arm reproduces
  its final-weights val AUC within 0.001 and its val BCE within 0.005 on seeds 1-2,
  and its EMAs at the stop stay within 0.003 val BCE of the live final weights in
  all 3 seeds
stage: screening
baseline: E007-learning-rate-1e-3-and-4e-3-against-2e-3
runs: [i002-control/427d380b5e-s1, i002-control/427d380b5e-s2, i002-control/427d380b5e-s3]
queue: queue/q008-i002-screen.yaml
sources: [I002-modern-mlp-peaks-early-then-memorizes]
tags: [modern, screening, I002, control]
date: '2026-12-14'
---

## Hypothesis and prediction
The I002 screen (E011-E018) compares one arm per candidate fix with this control: E007's lr 4e-3 arm
(`configs/modern/mlp_adamw_lr4e-3.yaml`: 5x512 SiLU, AdamW lr 4e-3, weight decay 1e-4, batch 1024, cosine over 40
epochs) with two weight EMAs, of 1 and 5 epochs (`train.ema_windows_epochs: [1, 5]`). The EMAs only read the
weights; they are evaluated on validation every 5 epochs, at each new best and at the stop. E007 ran seeds 1-2; the
screen needs a third seed and the same code path in every arm, so the control is rerun.

Prediction: on seeds 1 and 2 the final-weights val AUC is within 0.001 of E007's (0.87129, 0.87105) and the val BCE
within 0.005 of E007's (0.4586, 0.4547), since the readout leaves training unchanged up to MPS nondeterminism. The
EMAs at the stop give most of their weight to the last one or five epochs, all after the val AUC peaked (epochs
11-29 in q006), so their val BCE stays within 0.003 of the live final weights' in all 3 seeds: an average along this
trajectory lags the decline but does not undo it (I002, Candidate fixes 5).

Decision rule: supported if both reproduction conditions hold on seeds 1-2 and the EMA condition holds on all 3
seeds; refuted if a reproduction condition fails, which would mean that the readout changed training (the fix arms
are compared with this rerun in any case, and the difference from E007 is recorded); inconclusive otherwise.
Whatever the outcome, this rerun's 3 seeds are the comparator of every fix arm.

Metric and fidelity, common to the I002 screen (E011-E018), fixed 2026-12-14 before any of its runs. Issue metric:
the val BCE of the final weights (`loss` in `eval/val.json`), minimized; primary metric: the val AUC of the same
weights. Both are read by `analysis/i002_screen_readout.py`, written and checked on fake numbers before the runs.
Seeds 1-3 in every arm, paired by seed with this control; the control's seed SD (sample SD over its 3 seeds) sets
the thresholds of every fix arm's rule.

Common rule for a fix arm: supported if its 3-seed mean val BCE is below this control's by more than twice the
control's seed SD, its val BCE is lower than the control's in all 3 seed pairs, and its mean val AUC is no lower
than the control's mean minus one control seed SD; refuted if its mean val BCE is not below the control's;
inconclusive otherwise. Reported alongside, not decisive (I002 Symptom, the conditions of the rigor review of
2026-12-14): the val BCE after isotonic recalibration, the fixed-weight gap (val BCE minus the BCE of the final
weights on the 500k training rows drawn with seed 20261213, network in eval mode), the peak val AUC and its epoch,
the change from the peak to the final weights, and the EMA readouts. A BCE gain that disappears after recalibration
is reported as calibration, not as a fix. Up to seven fix arms share this control, so a pass is a candidate: the
best one is rerun at 120 epochs, to tell a removal of the decline from a delay (I002 Symptom), and any claim rests
on the final model's own seeds.

Full protocol data (train rows [0, 10M), the full 500k validation split), 40 epochs, no test evaluation.

## Setup
- Config `configs/modern/i002_control.yaml`: `mlp_adamw_lr4e-3.yaml` with `train.ema_windows_epochs: [1, 5]`,
  nothing else changed; seeds 1-3; queue `queue/q008-i002-screen.yaml`.
- About 19 min per seed alone (E007), plus the EMA evaluations.
- Queued 2026-12-14 in q008 (entries 0, 6, 12): runs `i002-control/427d380b5e-s1`, `-s2`, `-s3`. Against
  `mlp_adamw_lr4e-3.yaml` only `train.ema_windows_epochs` enters the run id; the EMAs use train.py's defaults (an
  update every 16 steps; a validation readout every 5 epochs, at each new best and at the stop). CPU smoke check,
  2026-12-14 (5 epochs on the first 51,200 training and 20,000 validation rows, in a scratch project outside `runs/`):
  completed; 15 EMA updates over 250 steps; `eval/val@ema1.json`, `val@ema5.json` and `checkpoints/ema1.pt`, `ema5.pt`
  written, and `python -m higgs.evaluate <run> --split val --checkpoint ema1 --device cpu` reproduces them; `last.pt`
  holds the EMA state (25.6 MB, 29 ms to save). About 20 min per seed alone: 0.32 h (E006, E007) plus about 1 min of
  EMA readouts (25-40 per run, two EMAs each, up to 0.76 s per EMA).

## Results
Analyzed 2026-12-14 (validation only; no test evaluation exists for these runs). Registered values and rule outcomes
come from `analysis/i002_screen_readout.py`, written and checked on fake numbers before the first run (commit ade3ab6;
`tests/test_i002_readout.py`); the diagnosis beyond the rules from `analysis/i002_screen_diagnosis.py` (sections 0-5,
results in its header); figures `reports/I002-modern-mlp-peaks-early-then-memorizes/figures/i002-screen-curves.png`
(val BCE and AUC per epoch, every arm, seed mean and range) and `i002-screen-final-weights.png` (final weights per arm,
with the rule's threshold and floor). All 24 runs of the screen completed 40 epochs with no resume, one run at a time on
the GPU (diagnosis, section 0); the stop reason "early_stopping" of some runs is the patience signal deferred to
min_epochs 40. All 24 ran from commit ade3ab6; the 23 marked "dirty" in `meta.json` had only
`memory/experiments/runs.jsonl` (the run registry) modified.

| seed | run | val BCE | val AUC | E007, same seed: val BCE / AUC | ema1 − final val BCE | ema5 − final val BCE / AUC | peak val AUC (epoch) | active min |
|---|---|---|---|---|---|---|---|---|
| 1 | `i002-control/427d380b5e-s1` | 0.45860 | 0.87129 | 0.45860 / 0.87129 | −0.00062 | −0.00798 / +0.00098 | 0.87237 (29) | 23.2 |
| 2 | `i002-control/427d380b5e-s2` | 0.45469 | 0.87105 | 0.45469 / 0.87105 | −0.00008 | −0.00544 / +0.00100 | 0.87228 (23) | 24.7 |
| 3 | `i002-control/427d380b5e-s3` | 0.46718 | 0.87177 | - | −0.00140 | −0.01220 / +0.00101 | 0.87294 (27) | 24.7 |

3-seed mean ± sample SD of the final weights: val BCE 0.46016 ± 0.00638, val AUC 0.87137 ± 0.00037. They set the fix
arms' conditions: a mean val BCE drop of more than 0.01277 (a mean below 0.44739) and a mean val AUC of at least
0.87100.

**Rule: inconclusive.** The reproduction conditions hold: on seeds 1 and 2 the final-weights val AUC and val BCE equal
E007's in every digit `eval/val.json` stores (seed 1: 0.8712891766 and 0.4586019609; seed 2: 0.8710468294 and
0.4546946641), so the EMA readout left training unchanged. The EMA condition fails in all 3 seeds: the 1-epoch EMA
stays within 0.003 val BCE of the final weights (−0.00140 to −0.00008), the 5-epoch EMA does not (−0.00798, −0.00544,
−0.01220). With reproduction met and the EMA condition failed, the rule's outcome is inconclusive. As registered, the 3
seeds are the comparator of every fix arm whatever this outcome.

Reported alongside (readout, section 4): isotonic-recalibrated val BCE 0.44552, 0.44589, 0.44484 (mean 0.44542); BCE of
the final weights on the fixed 500k training rows (eval mode) 0.40651, 0.40704, 0.40683, a fixed-weight gap of
+0.05209, +0.04765, +0.06035 (mean +0.05336); training minus validation AUC +0.02292, +0.02281, +0.02221. From the AUC
peak to the final weights the val AUC falls by 0.00109, 0.00124, 0.00117 and the val BCE rises by 0.01167, 0.00932,
0.02129.

Curves and final weights (diagnosis, sections 2-3): val BCE minima 0.44491, 0.44446, 0.44405 at epochs 23, 24, 26; the
final weights end 0.01370, 0.01023, 0.02313 above them. The AUC decline sets in at epochs 40 and 37 (seed 3: no onset
by q006's definition). From epoch 30 to 40 the val BCE rises by 0.0113, 0.0042, 0.0189 while the running training BCE
falls by 0.0086-0.0088; the gap val − running training BCE is +0.0019 to +0.0030 at epoch 10, +0.0123 to +0.0137 at
20, +0.0322 to +0.0347 at 30 and +0.0477 to +0.0603 at 40. At the final weights 0 / 8-14 / 30-37 / 80-83 / 96-97% of
the units of hidden layers 1-5 are dead on the first 20,000 validation rows (largest pre-activation below −10); total
weight norm 968-976; 1,191, 831 and 1,533 validation events have |logit| above 16.12 (the clip of the stored scores),
up to 2,708, 3,983 and 8,269.

`labmind compare i002-control i002-wd1e-3 i002-wd1e-2 i002-wd2e-2 i002-dropout01 i002-dropout02 i002-symmetry
i002-cutout --baseline i002-control --also loss` (columns states, test and epochs trimmed). Its "best val_auc" and
"val_loss @sel" are read at each run's best-val-AUC evaluation, not at the final weights the rules use (issue I004):
the control appears at 0.8725 instead of 0.87137, and the dropout arms at their epoch-2-3 peaks instead of 0.5.

```
grp  config    experiment      n  best val_auc       val_loss @sel      time/run  model.dropout  optim.weight_decay  train.augment.symmetry  train.augment.cutout.prob  train.augment.cutout.features
A    427d380b  i002-control    3  0.8725 ± 3.56e-04  0.4461 ± 7.97e-04  24m13s    0              0.0001              None                    None                       None
B    5684e725  i002-wd1e-3     3  0.8752 ± 6.86e-04  0.4408 ± 8.81e-04  25m51s    0              0.001               None                    None                       None
C    352ab05a  i002-wd1e-2     3  0.8807 ± 0.0013    0.4308 ± 0.0020    27m43s    0              0.01                None                    None                       None
D    87a97516  i002-wd2e-2     3  0.8838 ± 3.94e-04  0.4259 ± 8.01e-04  26m47s    0              0.02                None                    None                       None
E    8ee4930a  i002-dropout01  3  0.8460 ± 0.0022    0.4837 ± 0.0020    27m28s    0.1            0.0001              None                    None                       None
F    ead20ff4  i002-dropout02  3  0.8361 ± 0.0030    0.4970 ± 0.0042    27m40s    0.2            0.0001              None                    None                       None
G    94f061ec  i002-symmetry   3  0.8770 ± 6.74e-04  0.4379 ± 0.0013    23m51s    0              0.0001              True                    None                       None
H    c3885245  i002-cutout     3  0.8742 ± 1.99e-04  0.4405 ± 3.58e-04  31m26s    0              0.0001              None                    0.5                        6
B vs A: val_auc diff +0.00269 (Welch p=0.00913)
B vs A: val_loss @sel diff -0.00527 (Welch p=0.0016)
C vs A: val_auc diff +0.00813 (Welch p=0.00601)
C vs A: val_loss @sel diff -0.01527 (Welch p=0.0021)
D vs A: val_auc diff +0.01131 (Welch p=3.57e-06)
D vs A: val_loss @sel diff -0.02016 (Welch p=6.52e-06)
E vs A: val_auc diff -0.02656 (Welch p=0.00178)
E vs A: val_loss @sel diff +0.03767 (Welch p=0.000204)
F vs A: val_auc diff -0.03648 (Welch p=0.00204)
F vs A: val_loss @sel diff +0.05095 (Welch p=0.00167)
G vs A: val_auc diff +0.00449 (Welch p=0.0019)
G vs A: val_loss @sel diff -0.00821 (Welch p=0.00155)
H vs A: val_auc diff +0.00168 (Welch p=0.00486)
H vs A: val_loss @sel diff -0.00559 (Welch p=0.00222)
@sel: read at the evaluation where val_auc is best (the checkpoint selection keeps)
```

## Analysis
The control reproduces I002's symptom on the screen's code path: E007's two seeds exactly, and a third seed that ends
the farthest above its val BCE minimum (+0.0231). Its seed SD in val BCE (0.00638) is 17 times its seed SD in val AUC
(0.00037), so the common rule's BCE threshold (a drop of 0.01277) is wide next to the arms' own spreads (0.00036 to
0.00329), while its AUC floor (0.87100) lies 0.00037 below the control's mean, less than the DeLong standard error of
one run (0.00049 for seed 1, `eval/val.json`). No verdict depended on the floor: every arm that did not collapse has a
mean val AUC of 0.87347 or more.

The failed EMA prediction is informative. At the stop the 5-epoch weight average recovers 57-68% of the val BCE rise
from the AUC peak to the final weights (−0.00798 of +0.01167, −0.00544 of +0.00932, −0.01220 of +0.02129) and 81-90%
of the AUC drop, though its AUC stays 0.00011-0.00024 below the peak in every seed (diagnosis, section 4). I002's
Candidate fix 5 expected an average along this trajectory to lag the decline without undoing it; over the last 5
epochs, at an lr below 1.7e-4, it undoes most of the BCE part. Whether the average returns to the peak's predictions or
mainly tempers the extreme logits that dominate the final val BCE is not separated here. The EMA's gain shrinks where an
arm's own decline shrinks (ema5 − final val BCE: E012 −0.0064 to −0.0051, E013 −0.0031 to −0.0018, E014 −0.0009 to
+0.0003, E017 −0.0014 to −0.0007, E018 −0.0001 to +0.0001), so weight averaging and the fixes overlap; E013 is the
exception in AUC (E013, Analysis).

What this record supports is the comparator: every fix arm is compared with these 3 seeds, paired by seed. With one
control, 40 epochs and 3 seeds, an arm that passes is a candidate, not a claim (Hypothesis and prediction).

## Follow-ups
- The candidate (E014) is rerun at 120 epochs, as registered, to tell a removal of the decline from a delay. A decline
  within E014's own 120-epoch curve needs no control; a gain at 120 epochs needs a 120-epoch control, which does not
  exist at lr 4e-3 (E009 ran the lr 2e-3 recipe for 120 epochs).

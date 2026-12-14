---
type: experiment
id: E011-i002-screen-control-the-lr-4e-3-modern-m
title: 'I002 screen control: the lr 4e-3 modern MLP with weight-EMA readouts'
status: queued
result: pending
hypothesis: Rerun with weight-EMA readouts of 1 and 5 epochs, E007's lr 4e-3 arm reproduces
  its final-weights val AUC within 0.001 and its val BCE within 0.005 on seeds 1-2,
  and its EMAs at the stop stay within 0.003 val BCE of the live final weights in
  all 3 seeds
stage: screening
baseline: E007-learning-rate-1e-3-and-4e-3-against-2e-3
runs: []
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

## Analysis

## Follow-ups

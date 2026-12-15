---
type: experiment
id: E015-dropout-0-1-on-every-hidden-layer-of-the
title: Dropout 0.1 on every hidden layer of the lr 4e-3 modern MLP
status: completed
result: refuted
hypothesis: Dropout 0.1 on every hidden layer lowers the final-weights val BCE of
  the lr 4e-3 modern MLP below E011's by more than twice E011's seed SD in the 3-seed
  mean and in all 3 seed pairs, without lowering the mean val AUC by more than one
  E011 seed SD
stage: screening
baseline: E011-i002-screen-control-the-lr-4e-3-modern-m
runs: [i002-dropout01/8ee4930a6d-s1, i002-dropout01/8ee4930a6d-s2, i002-dropout01/8ee4930a6d-s3]
queue: queue/q008-i002-screen.yaml
sources: ['arxiv:1706.05394', 'arxiv:1710.09412', 'arxiv:2407.04491', I002-modern-mlp-peaks-early-then-memorizes]
tags: [modern, screening, I002, dropout]
date: '2026-12-14'
---

## Hypothesis and prediction
Dropout on every hidden layer (`model.dropout`, which also covers the top hidden layer while `model.dropout_top` is
0) removes a random subset of units at each step, so the network cannot rely on the exact path that fits one
training row. Of the regularizers compared in arxiv:1706.05394 it hindered memorization of noise most (l.575-576);
at p = 0.7 it cut the best / last test error of a PreAct ResNet-18 under 20% corrupted CIFAR-10 labels from 12.7 /
16.6 to 8.8 / 10.4, though mixup did better (arxiv:1710.09412, Table `table:corrupt`); removing it from RealMLP
raised the benchmark error by 0.8 [0.2, 1.3]% (arxiv:2407.04491). Against: on a 98K-row OpenML subset of UCI HIGGS
tuned dropout lowered balanced accuracy (66.87 against 67.75, one split; arxiv:2106.11189), and it did not stop
one-epoch overfitting on 10M click-through rows, a different mechanism (arxiv:2209.06053).

Prediction: the final-weights val BCE falls below E011's in every seed, and the fixed-weight gap, measured with
dropout off (eval mode), shrinks.

Decision rule (the common rule of the I002 screen, E011): supported if the 3-seed mean val BCE of the final weights
is below E011's by more than twice E011's seed SD, lower than E011's in all 3 seed pairs, and the mean val AUC of
the final weights is no lower than E011's mean minus one E011 seed SD; refuted if the mean val BCE is not below
E011's; inconclusive otherwise.

Metric, fidelity and readout: as E011.

## Setup
- Config `configs/modern/i002_dropout0.1.yaml`: `i002_control.yaml` with `model.dropout: 0.1`, nothing else changed;
  seeds 1-3; queue `queue/q008-i002-screen.yaml`.
- Queued 2026-12-14 in q008 (entries 4, 10, 16): runs `i002-dropout01/8ee4930a6d-s1`, `-s2`, `-s3`. CPU smoke check,
  2026-12-14 (5 epochs on the first 51,200 training and 20,000 validation rows, in a scratch project outside `runs/`):
  completed; Dropout(0.1) after each of the 5 hidden layers; two forward passes differ in train mode and agree in eval
  mode, and the stored val BCE equals an eval-mode re-evaluation. About 25 min per seed alone, not 19: dropout's cost
  per step is unmeasured on MPS (+58% on the CPU), budgeted at +25% (20-31 min).

## Results
Analyzed 2026-12-14 (validation only). Scripts, figures, run health and the full compare table: E011, Results; paired
differences as in E012, Results. The jump is the first 2000-step record of the running training BCE above 0.60 after
it fell below 0.52 (diagnosis, section 1a).

| seed | run | val BCE | − control | val AUC | − control | peak val AUC (epoch) | val AUC 0.5 from epoch | jump: step (epoch); lr / peak | active min |
|---|---|---|---|---|---|---|---|---|---|
| 1 | `i002-dropout01/8ee4930a6d-s1` | 0.69132 | +0.23272 | 0.50000 | −0.37129 | 0.84824 (3) | 7 | 62,590 (7); 0.95 | 30.9 |
| 2 | `i002-dropout01/8ee4930a6d-s2` | 0.69132 | +0.23662 | 0.50000 | −0.37105 | 0.84389 (2) | 5 | 47,060 (5); 0.98 | 26.1 |
| 3 | `i002-dropout01/8ee4930a6d-s3` | 0.69132 | +0.22414 | 0.50000 | −0.37177 | 0.84581 (3) | 7 | 56,825 (6); 0.96 | 25.4 |

3-seed means: val BCE 0.69132, val AUC 0.50000, identical in every seed. Paired differences: val BCE +0.23116 ± 0.00638,
val AUC −0.37137 ± 0.00037.

**Rule: refuted.** The mean val BCE (0.69132) is not below the control's (0.46016). The runs completed (state
completed, exit code 0, 40 epochs), so the rule applies as written; but what it refutes is a training run that
collapsed to a constant output, not the effect on the decline that dropout was meant to test (Analysis).

Reported alongside (readout): recalibrated val BCE 0.69132; training BCE at fixed weights 0.69131, a gap of +0.00001;
both EMAs equal to the final weights.

`labmind compare`, the rows of this arm (read at each run's best-val-AUC evaluation, here the epoch-2-3 peaks before the
collapse; issue I004):

```
grp  config    experiment      n  best val_auc       val_loss @sel      time/run  model.dropout
A    427d380b  i002-control    3  0.8725 ± 3.56e-04  0.4461 ± 7.97e-04  24m13s    0
E    8ee4930a  i002-dropout01  3  0.8460 ± 0.0022    0.4837 ± 0.0020    27m28s    0.1
E vs A: val_auc diff -0.02656 (Welch p=0.00178)
E vs A: val_loss @sel diff +0.03767 (Welch p=0.000204)
@sel: read at the evaluation where val_auc is best (the checkpoint selection keeps)
```

## Analysis
The collapse (diagnosis, section 1, which puts I003's 8x512 runs through the same code). The val AUC peaks at epochs
2-3, already below the control's at the same epoch (seed 1, epoch 3: 0.8482 against 0.8536), and is 0.5 from epochs 7,
5, 7. The 2000-step running training BCE (train mode, dropout on) reaches its minimum (0.4950-0.4967) in epochs 3-4,
then rises by +0.0833, +0.0824, +0.0345 over 8-13 records before the jump, with single rises of up to +0.0673,
+0.0348, +0.0511 between two records; over the same records the control of the same seed never rises by more than
+0.0010 between two records. At the final weights hidden layer 5 is entirely dead in every seed (largest pre-activation
on the first 20,000 validation rows −2,600, −1,020, −4,690) and layer 4 is 99-100% dead; so already at the patience-10
signal (epochs 12-14). The square root of AdamW's second moment is at most 8.3e-12 in every hidden weight matrix
(exactly 0 in seeds 2 and 3): no gradient reaches them. Each run outputs one score (0.5299241, 0.5299157, 0.5299635), against the training base rate 0.529950. At the
peak (epochs 2-3) hidden layers 4 and 5 already carry 43-91% and 3-91% dead units.

This is I003's signature (E008, 8x512 at lr 2e-3): an abrupt jump to a constant output at near-peak lr after a rise of
the training loss, an entire hidden layer dead, zero second moments, the output bias at the base rate. Dropout is a
second trigger, at depth 5 and lr 4e-3: no run of the control (same lr, no dropout) loses a whole layer. The evidence is
added to I003; no new issue.

What it means for the fix: dropout's effect on I002's decline is not measured. A test needs a recipe that does not
collapse, for example with the decay of E014, which leaves no dead unit at the same lr, or with normalization layers
(I002 Candidate fix 6, I003).

## Follow-ups
- Dropout can be screened again once a recipe that avoids the dead layer exists (I003); until then it stays untested as
  a fix for I002.

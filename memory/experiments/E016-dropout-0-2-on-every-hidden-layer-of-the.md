---
type: experiment
id: E016-dropout-0-2-on-every-hidden-layer-of-the
title: Dropout 0.2 on every hidden layer of the lr 4e-3 modern MLP
status: completed
result: refuted
hypothesis: Dropout 0.2 on every hidden layer lowers the final-weights val BCE of
  the lr 4e-3 modern MLP below E011's by more than twice E011's seed SD in the 3-seed
  mean and in all 3 seed pairs, without lowering the mean val AUC by more than one
  E011 seed SD
stage: screening
baseline: E011-i002-screen-control-the-lr-4e-3-modern-m
runs: [i002-dropout02/ead20ff4ea-s1, i002-dropout02/ead20ff4ea-s2, i002-dropout02/ead20ff4ea-s3]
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
dropout off (eval mode), shrinks. At 0.2 the training fit slows more, so the AUC condition is the main risk.

Decision rule (the common rule of the I002 screen, E011): supported if the 3-seed mean val BCE of the final weights
is below E011's by more than twice E011's seed SD, lower than E011's in all 3 seed pairs, and the mean val AUC of
the final weights is no lower than E011's mean minus one E011 seed SD; refuted if the mean val BCE is not below
E011's; inconclusive otherwise.

Metric, fidelity and readout: as E011.

## Setup
- Config `configs/modern/i002_dropout0.2.yaml`: `i002_control.yaml` with `model.dropout: 0.2`, nothing else changed;
  seeds 1-3; queue `queue/q008-i002-screen.yaml`.
- Queued 2026-12-14 in q008 (entries 5, 11, 17): runs `i002-dropout02/ead20ff4ea-s1`, `-s2`, `-s3`. CPU smoke check,
  2026-12-14 (5 epochs on the first 51,200 training and 20,000 validation rows, in a scratch project outside `runs/`):
  completed; Dropout(0.2) after each of the 5 hidden layers; two forward passes differ in train mode and agree in eval
  mode, and the stored val BCE equals an eval-mode re-evaluation. About 25 min per seed alone, not 19: dropout's cost
  per step is unmeasured on MPS (+58% on the CPU), budgeted at +25% (20-31 min).

## Results
Analyzed 2026-12-14 (validation only). Scripts, figures, run health and the full compare table: E011, Results; paired
differences as in E012, Results; the jump as in E015, Results.

| seed | run | val BCE | − control | val AUC | − control | peak val AUC (epoch) | val AUC 0.5 from epoch | jump: step (epoch); lr / peak | active min |
|---|---|---|---|---|---|---|---|---|---|
| 1 | `i002-dropout02/ead20ff4ea-s1` | 0.69132 | +0.23272 | 0.50000 | −0.37129 | 0.83413 (2) | 5 | 45,060 (5); 0.98 | 31.3 |
| 2 | `i002-dropout02/ead20ff4ea-s2` | 0.69132 | +0.23663 | 0.50000 | −0.37105 | 0.83449 (2) | 5 | 41,060 (5); 0.98 | 25.9 |
| 3 | `i002-dropout02/ead20ff4ea-s3` | 0.69132 | +0.22414 | 0.50000 | −0.37177 | 0.83955 (2) | 5 | 45,060 (5); 0.98 | 25.7 |

3-seed means: val BCE 0.69132, val AUC 0.50000, identical in every seed. Paired differences: val BCE +0.23116 ± 0.00638,
val AUC −0.37137 ± 0.00037.

**Rule: refuted.** The mean val BCE (0.69132) is not below the control's (0.46016). As in E015 the runs completed, so the
rule applies as written, and what it refutes is a collapsed run, not dropout's effect on the decline.

Reported alongside (readout): recalibrated val BCE 0.69132; gap +0.00001; both EMAs equal to the final weights.

`labmind compare`, the rows of this arm (read at the epoch-2 peaks; issue I004):

```
grp  config    experiment      n  best val_auc       val_loss @sel      time/run  model.dropout
A    427d380b  i002-control    3  0.8725 ± 3.56e-04  0.4461 ± 7.97e-04  24m13s    0
F    ead20ff4  i002-dropout02  3  0.8361 ± 0.0030    0.4970 ± 0.0042    27m40s    0.2
F vs A: val_auc diff -0.03648 (Welch p=0.00204)
F vs A: val_loss @sel diff +0.05095 (Welch p=0.00167)
@sel: read at the evaluation where val_auc is best (the checkpoint selection keeps)
```

## Analysis
Same collapse as E015, earlier (diagnosis, section 1). The val AUC peaks at epoch 2 (0.83413-0.83955, against the
control's 0.8472-0.8481 at epoch 2) and is 0.5 from epoch 5 in every seed. The running training BCE reaches its minimum
(0.5143-0.5156) in epoch 3 at the peak lr, then rises by +0.0447, +0.0393, +0.0751 over 7-10 records, with single rises
of up to +0.0386, +0.0190, +0.0278; the jump comes at steps 45,060, 41,060 and 45,060, earlier than at dropout 0.1 in all
3 seed pairs (62,590, 47,060, 56,825). At the final weights hidden layer 4 is entirely dead (largest pre-activation
−5,340, −8,170, −9,800), so layer 5 is constant (every unit's output SD below 1e-6; 42-47% of its units dead by the
pre-activation criterion); so already at the patience-10 signal (epoch 12). AdamW's sqrt(v) is at most 3.1e-14 for every
hidden matrix in seed 2; seeds 1 and 3 keep a trickle (W1 median 1.1e-8 and 6.4e-7; W2-W5 median 0, a few elements up to
7.3e-2) that changes no output, presumably through rare training rows on which dropout's masks reach a live unit. One
score per run: 0.5299076, 0.5298115, 0.5300249.

I003's signature again, with a dose-response: the larger dropout collapses earlier, and at the shallower layer (4
instead of 5). Evidence added to I003; no new issue. As in E015, dropout's effect on I002's decline is not measured.

## Follow-ups
- As E015.

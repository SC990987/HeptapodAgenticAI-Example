---
type: experiment
id: E027-layernorm-with-residual-connections-at-d
title: LayerNorm with residual connections at depth 8 against the collapse to a constant
  output
status: completed
result: supported
hypothesis: 'At depth 8 (8x512, lr 2e-3, weight decay 1e-4; bed B), LayerNorm before
  each SiLU with identity shortcuts around hidden layers 2-8 (model.norm: layer, model.residual:
  true) prevents the collapse: none of 3 seeds collapses or loses 0.05 val AUC between
  two epochs, where E008''s 2 seeds both collapsed'
stage: screening
baseline: E023-i003-screen-controls-three-collapses-rep
runs: [i003-8x512-ln-res/a21b1de519-s1, i003-8x512-ln-res/a21b1de519-s2, i003-8x512-ln-res/a21b1de519-s3]
queue: queue/q012-i003-screen.yaml
sources: ['arxiv:1603.05027', 'arxiv:2612.17786', 'arxiv:2407.04491', 'arxiv:2106.11959',
  'arxiv:1607.06450', I003-deep-modern-mlp-collapses-to-constant]
tags: [modern, screening, I003, normalization, residual, depth]
date: '2026-12-15'
---

## Hypothesis and prediction
Rank 3 of I003's candidate fixes, for depth 8 only. With `model.residual: true` each hidden block whose input and
output widths agree (blocks 2-8, 512 to 512; block 1 maps 28 inputs to 512 and has no shortcut) returns its input plus
its branch, Linear, LayerNorm, SiLU (`src/higgs/model.py`, Block). A dead branch then adds about zero and the layers
above still see the layers below, and gradients reach them through the identity path (arxiv:1603.05027, l.105-115):
the shortcut lets the layers above read around a dead layer rather than preventing it. Evidence: in arxiv:2612.17786,
under SGD with momentum (l.438), the inner layer of a batch-normalized ResNet-20 went silent (50-64 of 64 channels)
while the channels the head reads kept working through the shortcut, and accuracy eroded from 0.78 to 0.75 with no
fall by task 2,000: "a dead hidden layer does not end plasticity when the head can read around it" (App. D,
l.1036-1042); the same ResNet without normalization fell to chance in 10 of 10 runs (l.1044-1046), at step size 0.01
against 0.03 with batch norm (l.1013-1014). On a 500K-row HIGGS subset a tuned ResNet with batch norm reached 0.244
classification error against 0.252 for a tuned MLP (arxiv:2407.04491, l.2910; mean over 10 splits ± an approximate 95%
CI, l.2882); deeper tabular ResNets were easier to train than MLPs (arxiv:2106.11959, l.1798). LayerNorm rather than BatchNorm in the branch for the reasons of E024 (arxiv:1607.06450).

Prediction: no seed collapses and auc_fall_max stays below 0.05 in every seed, where E008's seeds 1-2 collapsed at
epochs 4 and 10 (auc_fall_max 0.3547 and 0.3109).

Decision rule, fixed before the runs: rule 1 of the I003 screen (E024) on bed B, against E008 s1-2 and E023's seed 3:
supported if none of the 3 seeds fails, refuted if 2 or 3 fail, inconclusive if 1 fails. No rule on val AUC: depth
does not enter I003's final model (I002's 5x512 configuration), and the depth question returns after I003 (agenda,
Next up). Reported descriptively: the final-weights val AUC against the 5x512 network at the same learning rate, E006
(0.86403 and 0.86494). LayerNorm without the shortcut is not run at depth 8, so a support cannot separate the two;
E024 measures LayerNorm alone at depth 5.

## Setup
- Configuration `configs/modern/i003_8x512_ln_res.yaml`. It extends E008's `mlp_adamw_8x512.yaml` and sets only
  `experiment.name`, `model.norm: layer` and `model.residual: true` (`tests/test_configs.py`). Runs
  `i003-8x512-ln-res/a21b1de519-s1` to `-s3`: seeds 1-3, 40 epochs, full protocol data, without the step-level
  diagnostics. On the built model every block is Linear, LayerNorm, SiLU, and the shortcut wraps blocks 2-8 only
  (block 1 maps 28 inputs to 512). The norms' gain and shift sit in AdamW's group without weight decay.
- Controls: E008 s1-2 (existing runs) and E023's seed 3 (`i003-control-8x512/313046bbf4-s3`, queue entry 30), if
  E023's rule 1 holds. E006 s1-2 for the descriptive val AUC (0.86403, 0.86494, reproduced by the readout).
- Queue `queue/q012-i003-screen.yaml`: entries 31-33, about 41 min per run alone on the GPU. That is E008's
  configuration at about 208k samples/s (0.55 h) plus 25% budgeted for the norm, which is not measured on the GPU. On
  the CPU (3 threads) an 8x512 step took 1.15 times as long with LayerNorm and shortcuts.
- Smoke run (CPU, scratch project; 256,000 training and 20,000 validation rows, 2 epochs): val AUC 0.73485, then
  0.76743; the issue metric logged.
- Readout: `analysis/i003_screen_readout.py` applies rule 1 on bed B and lists E008 s1-2, E023's seed 3 and E006
  beside it, once E023's rule 1 holds.

## Results
Queue q012 ran the three runs between 2026-12-15 20:03 and 2026-12-16 15:52 CST (MPS, each alone on the GPU, no
resume). E023's rule 1 holds, so the controls are E008 s1-2 and E023's seed 3. Registered reading:
`analysis/i003_screen_readout.py`, each run's whole history and final weights; the numbers were recomputed by
independent code (`analysis/i003_screen_diagnosis.py` sections 0 and 6) with the same results.

| seed | run | collapse | auc_fall_max (epoch) | fails | final val AUC | peak val AUC (epoch) | control: auc_fall_max (epoch), final, peak (epoch) |
|---|---|---|---|---|---|---|---|
| 1 | `i003-8x512-ln-res/a21b1de519-s1` | no | 0.00124 (25) | no | 0.86228 | 0.87537 (14) | E008 s1: 0.35474 (4), 0.50000, 0.85474 (3) |
| 2 | `i003-8x512-ln-res/a21b1de519-s2` | no | 0.00139 (20) | no | 0.86104 | 0.87365 (13) | E008 s2: 0.31090 (10), 0.50000, 0.86210 (6) |
| 3 | `i003-8x512-ln-res/a21b1de519-s3` | no | 0.00151 (18) | no | 0.86243 | 0.87649 (15) | E023 s3: 0.36019 (5), 0.50000, 0.86019 (4) |

Rule 1 on bed B: supported, 0 of 3 seeds fail, against 3 of 3 control seeds (Fisher exact, one-sided p 0.05).
Reported beside it, not part of the rule: the final val AUC, 0.86192 ± 0.00076, against the 5x512 network at the same
learning rate, E006, 0.86403 and 0.86494 (mean 0.86448, −0.00256); E006's live val AUC peaked at epochs 16 and 17
(0.87051, 0.87169) and fell by 0.00648 and 0.00675 to epoch 40, E027's by 0.01309, 0.01261 and 0.01406 from epochs
14, 13 and 15.

`labmind compare --also auc_fall_max`, read at each run's best-val-AUC evaluation (issue I004), not the registered
reading; the control rows are peaks before the collapses, and E027's are the epoch-13-15 peaks before its decline:

```
grp  config    experiment                    n  states       best val_auc     val_auc_fall_max @sel  test  epochs  time/run  model.norm  model.residual
A    313046bb  i003-control-8x512,modern-ml  3  completed:3  0.8590 ± 0.0038  -0.0042                -     40      50m46s    none        False
B    a21b1de5  i003-8x512-ln-res             3  completed:3  0.8752 ± 0.0014  3.06e-04 ± 2.83e-04    -     40      55m22s    layer       True
B vs A: val_auc diff +0.01616 (Welch p=0.0104)
B vs A: val_auc_fall_max @sel diff +0.00454 (single seed: no test)
@sel: read at the evaluation where val_auc is best (the checkpoint selection keeps)
```

Hidden units at the final weights (sections 2 and 7; first 20,000 validation rows): no dead unit in any of the 8
hidden layers (largest pre-activation after the LayerNorm below −10), against E008's and E023's seed 3, whose layers
6-8 were 99-100% dead (except layer 8 of E008 s2); at most 1% of any layer's units have a LayerNorm gain below 1e-3.

Cost on the GPU (`summary.json`, active time): 53.9-58.2 min per run against 46.3 and 47.5 min for E008 s1-2 (1.18
times their mean) and the 41 min budgeted; throughput 118-127k samples/s against 144-147k.

## Analysis
Rule 1 is supported: no seed of the depth-8 network with LayerNorm and shortcuts collapsed, where all three control
seeds did. LayerNorm and the shortcuts change together, so the result cannot be given to either; E024 tests
LayerNorm alone at depth 5. "Supported" means no collapse, not a usable depth-8 model: the final val AUC (0.86104-0.86243)
lies below both E006 seeds (0.86403, 0.86494), and the live val AUC declines from its peak at epochs 13-15 by
0.0126-0.0141, about twice E006's decline after epochs 16-17. Depth does not enter I003's final model (I002's 5x512
configuration).

Limits. Three seeds; 40 epochs; one learning rate (2e-3) and weight decay 1e-4; validation only.

## Follow-ups
- The depth question returns after I003 (agenda, Next up): a depth-8 network would need its own schedule or
  regularization to keep its epoch-13-15 level, or a weight-EMA readout, which with LayerNorm needs no recomputed
  statistics.

---
type: experiment
id: E027-layernorm-with-residual-connections-at-d
title: LayerNorm with residual connections at depth 8 against the collapse to a constant
  output
status: queued
result: pending
hypothesis: 'At depth 8 (8x512, lr 2e-3, weight decay 1e-4; bed B), LayerNorm before
  each SiLU with identity shortcuts around hidden layers 2-8 (model.norm: layer, model.residual:
  true) prevents the collapse: none of 3 seeds collapses or loses 0.05 val AUC between
  two epochs, where E008''s 2 seeds both collapsed'
stage: screening
baseline: E023-i003-screen-controls-three-collapses-rep
runs: []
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
<!-- Paste `labmind compare` output: effect size with uncertainty, cost. -->

## Analysis
<!-- Why it worked or failed; anomalies; whether the decision rule was met. -->

## Follow-ups

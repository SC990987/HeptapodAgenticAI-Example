---
type: experiment
id: E025-batchnorm-before-the-activation-against
title: BatchNorm before the activation against the collapse to a constant output
status: queued
result: pending
hypothesis: 'BatchNorm between each hidden layer''s linear map and its SiLU (model.norm:
  batch) prevents the collapse: none of 3 seeds collapses or loses 0.05 val AUC between
  two epochs with dropout 0.1 (bed A; control E015, 3 of 3 collapsed) or with weight
  decay 4e-2 (bed C; control E020, 3 of 3), and at weight decay 2e-2 over 40 epochs
  (bed D) none fails and the mean final-weights val AUC is no lower than E014''s mean
  minus one E014 seed SD (0.88336)'
stage: screening
baseline: E023-i003-screen-controls-three-collapses-rep
runs: []
queue: queue/q012-i003-screen.yaml
sources: ['arxiv:1502.03167', 'arxiv:2106.11189', 'arxiv:2402.18762', 'arxiv:2612.17786',
  I003-deep-modern-mlp-collapses-to-constant]
tags: [modern, screening, I003, normalization, batchnorm]
date: '2026-12-15'
---

## Hypothesis and prediction
Rank 1 of I003's candidate fixes, with LayerNorm (E024). BatchNorm normalizes each unit's pre-activation over the
mini-batch, then applies a learned gain and shift, immediately before the nonlinearity (arxiv:1502.03167, l.450); at
inference, population statistics replace the batch statistics (l.377-443). A unit cannot then sit below zero for the
whole batch unless its learned gain and shift put it there, so it acts on single units as well as on whole layers,
where LayerNorm (E024) only centres the layer. Evidence: alone, batch norm raised the balanced accuracy of a 9x512
AdamW network on a 98K-row OpenML subset of HIGGS from 67.75 to 68.90 (arxiv:2106.11189, `Tables/result_table.tex`
l.27; one split); "the MLP struggles in the absence of mean subtraction from batch normalization" (arxiv:2402.18762,
l.1088; the random-label variant of its continual benchmark, the MLP at learning rate 1e-5, l.808, 400 times below
our 4e-3), though "most of the benefits of the mean subtraction from batch normalization seen here were replicated by
input centering" (l.1090); our inputs are not centred (17 of 28 features have training means 0.960-1.051,
`analysis/i003_evidence.py` section 0b) but feed hidden layer 1, where no unit has died in any run. In
arxiv:2612.17786, under SGD with momentum (l.438), a ResNet-20 without normalization fell to chance in 10 of 10 runs at
step size 0.01, while with batch normalization, at step size 0.03, its accuracy eroded from 0.78 to 0.75 with no fall
by task 2,000 (App. D, l.1013-1014, l.1040-1046). Against: over 121 UCI data sets the BatchNorm network ranked last of
the normalized and unnormalized ReLU networks (average rank difference +0.504, against −0.240 without normalization;
arxiv:1706.02515, `tab:uci` l.1039-1045; accuracy). Caveats, our reasoning: with dropout after the activation (bed A) the next layer's statistics differ
between training (dropout on) and evaluation (off), so the running statistics may not match the evaluated network; and
the weight EMAs of this arm are evaluated with the live model's running statistics (`src/higgs/ema.py`), so its EMA
readouts are descriptive only, which counts against BatchNorm for I002's EMA readout if it passes.

Prediction: as E024.

Test beds, decision rule, choice among arms and readout: the common rule of the I003 screen (E024), on beds A, C
and D.

## Setup
- Configurations. Each extends its bed's configuration and sets only `experiment.name` and `model.norm: batch`
  (`tests/test_configs.py`): bed A `configs/modern/i003_dropout01_bn.yaml` (runs `i003-dropout01-bn/a19bd4bd39-s1`
  to `-s3`), bed C `i003_wd4e-2_bn.yaml` (`i003-wd4e-2-bn/66abf80829`), bed D `i003_wd2e-2_bn.yaml`
  (`i003-wd2e-2-bn/92e932d6a4`). Seeds 1-3, 40 epochs, full protocol data, without the step-level diagnostics.
  `BatchNorm1d` sits between each linear map and its SiLU (forward hooks on the built models), with torch's defaults
  (momentum 0.1, eps 1e-5). Its gain and shift sit in AdamW's group without weight decay. Validation uses the running
  statistics (evaluation mode).
- Controls: the existing runs E015 s1-3 (A), E020 s1-3 (C) and E014 s1-3 (D), if E023's rule 1 holds.
- Queue `queue/q012-i003-screen.yaml`: entries 3, 6, 9 (bed C), 12, 15, 18 (bed D), 22, 25, 28 (bed A). About 31,
  33 and 34 min per run alone on the GPU: the bed control's mean active time plus 25% budgeted for the norm, which is
  not measured on the GPU. On the CPU (3 threads) a 5x512 step took 1.22 times as long with BatchNorm.
- Smoke runs (CPU, scratch project; 256,000 training and 20,000 validation rows, 2 epochs): bed C val AUC 0.75428,
  then 0.80037; bed A (dropout 0.1) 0.74974, then 0.79352; the issue metric logged.
- Readout: the common rule (E024, Setup).

## Results
<!-- Paste `labmind compare` output: effect size with uncertainty, cost. -->

## Analysis
<!-- Why it worked or failed; anomalies; whether the decision rule was met. -->

## Follow-ups

---
type: experiment
id: E024-layernorm-before-the-activation-against
title: LayerNorm before the activation against the collapse to a constant output
status: queued
result: pending
hypothesis: 'LayerNorm between each hidden layer''s linear map and its SiLU (model.norm:
  layer) prevents the collapse: none of 3 seeds collapses or loses 0.05 val AUC between
  two epochs with dropout 0.1 (bed A; control E015, 3 of 3 collapsed) or with weight
  decay 4e-2 (bed C; control E020, 3 of 3), and at weight decay 2e-2 over 40 epochs
  (bed D) none fails and the mean final-weights val AUC is no lower than E014''s mean
  minus one E014 seed SD (0.88336)'
stage: screening
baseline: E023-i003-screen-controls-three-collapses-rep
runs: []
queue: queue/q012-i003-screen.yaml
sources: ['arxiv:1607.06450', 'arxiv:2402.18762', 'arxiv:1706.02515', 'arxiv:2306.13812',
  I003-deep-modern-mlp-collapses-to-constant]
tags: [modern, screening, I003, normalization, layernorm]
date: '2026-12-15'
---

## Hypothesis and prediction
Rank 1 of I003's candidate fixes (I003 report, section 2). The code's Block already puts the norm between the linear
map and the activation (`src/higgs/model.py`), where arxiv:1607.06450 (l.167) and arxiv:1502.03167 (l.450) place it.
LayerNorm subtracts each example's mean over a layer's units and divides by their standard deviation, then applies a
learned gain and shift (initialized at 1 and 0). A layer's pre-activations therefore cannot all move below zero
together, which is how one hidden layer became wholly dead in each of the 8 runs that never recovered (I003,
Diagnosis), and LayerNorm is unchanged when all of a layer's incoming weights shift together (arxiv:1607.06450,
l.273). It computes the same function in training and evaluation, so it suits the weight EMA that I002 chose as its
readout. Evidence: layer normalization with weight decay was "highly effective" against plasticity loss
(arxiv:2402.18762, l.750; Adam, continual benchmarks, figures); on MiniBooNE an MLP with LayerNorm reached 0.9313
accuracy against 0.9250 without (arxiv:1706.02515, l.7636; one split). Against: over 121 UCI data sets the
unnormalized ReLU network with MSRA initialization ranked above the LayerNorm network (average rank differences
−0.240 and −0.198; arxiv:1706.02515, `tab:uci` l.1039-1045; accuracy), so a fix may cost accuracy (rule 2); dead units
still accumulated under online normalization in continual MNIST (arxiv:2306.13812, l.581, l.635); and LayerNorm
centres a layer, not each unit, so single units can still die. Our own reasoning, untested here: with a norm after it, a layer's function hardly changes
as decoupled decay shrinks its weights, so the effective step size grows as they shrink, which could destabilize the
arm at weight decay 4e-2 (bed C).

Prediction: no seed collapses in beds A and C, auc_fall_max stays below 0.05 in every seed, and at weight decay 2e-2
(bed D) the final val AUC is within one E014 seed SD of E014's mean or above it.

Test beds (each arm changes only its fix's keys; 40 epochs, seeds 1-3; the controls are existing runs, valid if E023's
rule 1 holds):
- A: dropout 0.1 on every hidden layer, 5x512 SiLU, AdamW lr 4e-3, weight decay 1e-4 (`i002_dropout0.1.yaml`);
  control E015: 3 of 3 collapsed and never recovered, auc_fall_max 0.3121-0.3433.
- C: weight decay 4e-2, otherwise as A without dropout (`i002_wd4e-2.yaml`); control E020: 3 of 3 collapsed, all
  recovered, auc_fall_max 0.0215 (seed 1, which collapsed between evaluations), 0.3318 and 0.3709.
- D: weight decay 2e-2 (`i002_wd2e-2.yaml`, I002's final configuration at 40 instead of 120 epochs); control E014: no
  collapse, auc_fall_max 0.0013-0.0031, final-weights val AUC 0.88369, 0.88415, 0.88340 (0.88374 ± 0.00038).
- B (E027 only): 8x512, lr 2e-3, weight decay 1e-4 (`mlp_adamw_8x512.yaml`); control E008 s1-2, both collapsed
  (auc_fall_max 0.3109-0.3547), and E023's seed 3.
(Numbers: `analysis/i003_evidence.py`; E014, Results.)

Decision rule, common to E024-E026 (E027 applies rule 1 alone, on bed B), fixed before the runs:
- Definitions (I003, Symptom). A seed collapses if, after epoch 1, a validation evaluation gives val AUC below 0.6 or
  a 2,000-step running training BCE record is at or above 0.68. auc_fall_max is the largest fall of the live val AUC
  between two consecutive per-epoch evaluations over all 40 epochs. A seed fails if it collapses or its auc_fall_max
  is 0.05 or more: the 11 collapses seen at validation fell by 0.2268-0.3709, the 36 runs without a collapse by at
  most 0.0085, apart from one-epoch dips of 0.0128-0.0760 in four runs.
- Rule 1, in each collapse bed the arm runs in (A and C): supported if none of the 3 seeds fails, refuted if 2 or 3
  fail, inconclusive if 1 fails.
- Rule 2, bed D: passes if none of the 3 seeds fails and the 3-seed mean val AUC of the final weights
  (`eval/val.json`, epoch 40) is at least E014's mean minus one E014 seed SD, 0.88374 − 0.00038 = 0.88336.
- The arm is supported if rule 1 is supported in both collapse beds and rule 2 passes; refuted if rule 1 is refuted
  in both collapse beds or rule 2 fails; inconclusive otherwise.
- Choice (I003 step 4): among supported arms, the lowest mean auc_fall_max over the 6 collapse-bed seeds; differences
  below 0.005 are ties, broken by the higher bed-D mean val AUC. If a normalization arm (E024 or E025) and E026 are
  both supported, their combination is the candidate for I003's final model (fixes of different mechanisms). If no
  arm is supported, I003 returns to its candidate list with E023's diagnostics.

Readout: each run's whole history (`metrics.jsonl`, `eval/val.json`) by `analysis/i003_screen_readout.py`, not
labmind's tables, which read the epoch of the best val AUC (I004), before every collapse that ends a run. Applied only
after E023's rule 1.

## Setup
- Configurations. Each extends its bed's configuration and sets only `experiment.name` and `model.norm: layer`
  (`tests/test_configs.py`): bed A `configs/modern/i003_dropout01_ln.yaml` (runs `i003-dropout01-ln/e195d658fc-s1`
  to `-s3`), bed C `i003_wd4e-2_ln.yaml` (`i003-wd4e-2-ln/e70557712c`), bed D `i003_wd2e-2_ln.yaml`
  (`i003-wd2e-2-ln/489c1e4dce`). Seeds 1-3, 40 epochs, full protocol data, without the step-level diagnostics. In
  every block the LayerNorm sits between the linear map and the SiLU (forward hooks on the built models). Its gain and
  shift sit in AdamW's group without weight decay, with the biases (`make_optimizer`).
- Controls: the existing runs E015 s1-3 (A), E020 s1-3 (C) and E014 s1-3 (D), if E023's rule 1 holds.
- Queue `queue/q012-i003-screen.yaml`: entries 2, 5, 8 (bed C), 11, 14, 17 (bed D), 21, 24, 27 (bed A). About 31,
  33 and 34 min per run alone on the GPU: the mean active time of the bed's control (E020 24.8, E014 26.8, E015 27.5
  min) plus 25% budgeted for the norm, which is not measured on the GPU. On the CPU (3 threads) a 5x512 step took
  1.18 times as long with LayerNorm.
- Smoke runs (CPU, scratch project; 256,000 training and 20,000 validation rows, 2 epochs): bed C val AUC 0.73828,
  then 0.77342; bed D 0.73832, then 0.77333; the issue metric logged.
- Readout: `analysis/i003_screen_readout.py` (E023, Setup) applies the common rule and the choice among arms from
  each run's `metrics.jsonl` and `eval/val.json`, once E023's rule 1 holds. It recomputes E014's mean, SD and bar from
  E014's runs (0.88374, 0.00038, 0.88336).

## Results
<!-- Paste `labmind compare` output: effect size with uncertainty, cost. -->

## Analysis
<!-- Why it worked or failed; anomalies; whether the decision rule was met. -->

## Follow-ups

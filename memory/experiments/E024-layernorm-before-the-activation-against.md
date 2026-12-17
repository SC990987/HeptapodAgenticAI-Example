---
type: experiment
id: E024-layernorm-before-the-activation-against
title: LayerNorm before the activation against the collapse to a constant output
status: completed
result: supported
hypothesis: 'LayerNorm between each hidden layer''s linear map and its SiLU (model.norm:
  layer) prevents the collapse: none of 3 seeds collapses or loses 0.05 val AUC between
  two epochs with dropout 0.1 (bed A; control E015, 3 of 3 collapsed) or with weight
  decay 4e-2 (bed C; control E020, 3 of 3), and at weight decay 2e-2 over 40 epochs
  (bed D) none fails and the mean final-weights val AUC is no lower than E014''s mean
  minus one E014 seed SD (0.88336)'
stage: screening
baseline: E023-i003-screen-controls-three-collapses-rep
runs: [i003-dropout01-ln/e195d658fc-s1, i003-dropout01-ln/e195d658fc-s2, i003-dropout01-ln/e195d658fc-s3, i003-wd4e-2-ln/e70557712c-s1, i003-wd4e-2-ln/e70557712c-s2, i003-wd4e-2-ln/e70557712c-s3, i003-wd2e-2-ln/489c1e4dce-s1, i003-wd2e-2-ln/489c1e4dce-s2, i003-wd2e-2-ln/489c1e4dce-s3]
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
Queue q012 ran the nine runs between 2026-12-15 20:03 and 2026-12-16 15:52 CST (MPS, each alone on the GPU, no
resume). E023's rule 1 holds, so the controls are E015 s1-3 (A), E020 s1-3 (C) and E014 s1-3 (D). Registered reading:
`analysis/i003_screen_readout.py`, each run's whole history and final weights; the deciding numbers were recomputed by
independent code (`analysis/i003_screen_diagnosis.py` section 0) with the same results.

| bed | seed | run | collapse | auc_fall_max (epoch) | fails | final val AUC | control: final val AUC, auc_fall_max |
|---|---|---|---|---|---|---|---|
| A | 1 | `i003-dropout01-ln/e195d658fc-s1` | no | 0.00017 (18) | no | 0.87888 | E015 0.50000, 0.32913 |
| A | 2 | `i003-dropout01-ln/e195d658fc-s2` | no | 0.00002 (39) | no | 0.87822 | E015 0.50000, 0.34329 |
| A | 3 | `i003-dropout01-ln/e195d658fc-s3` | no | 0.00015 (12) | no | 0.87946 | E015 0.50000, 0.31209 |
| C | 1 | `i003-wd4e-2-ln/e70557712c-s1` | no | 0.00443 (20) | no | 0.88387 | E020 0.87354, 0.02148 |
| C | 2 | `i003-wd4e-2-ln/e70557712c-s2` | no | 0.00121 (7) | no | 0.88129 | E020 0.87453, 0.33184 |
| C | 3 | `i003-wd4e-2-ln/e70557712c-s3` | no | 0.00567 (14) | no | 0.87969 | E020 0.87286, 0.37091 |
| D | 1 | `i003-wd2e-2-ln/489c1e4dce-s1` | no | 0.00378 (20) | no | 0.88460 | E014 0.88369, 0.00284 |
| D | 2 | `i003-wd2e-2-ln/489c1e4dce-s2` | no | 0.00251 (7) | no | 0.88433 | E014 0.88415, 0.00309 |
| D | 3 | `i003-wd2e-2-ln/489c1e4dce-s3` | no | 0.00350 (8) | no | 0.88362 | E014 0.88340, 0.00126 |

Rule 1: bed A supported (0 of 3 seeds fail), bed C supported (0 of 3). Rule 2 (bed D): passes, no seed fails and the
mean final val AUC is 0.88418 ± 0.00051 against the bar 0.88336 (+0.00082). Verdict: supported. Mean auc_fall_max
over the 6 collapse-bed seeds: 0.00194. Choice: E024 and E025 are tied (0.00194 against 0.00029, a difference below
0.005), and the bed-D mean breaks the tie for E025 (0.88671 against 0.88418).

Pooled over beds A and C, 0 of 6 LayerNorm seeds fail against 6 of 6 control seeds (Fisher exact, one-sided p
0.0011; per bed 0 of 3 against 3 of 3, p 0.05). Final weights paired by seed with the control (each seed's arms
share the initialization of the linear layers and the order of the training rows): bed C +0.01033, +0.00676,
+0.00683, mean +0.00797 (95% CI +0.00290 to +0.01305, paired t p 0.021; the control's seeds 2 and 3 collapsed and
recovered); bed D +0.00091, +0.00018, +0.00022, mean +0.00044 (95% CI −0.00059 to +0.00146, p 0.21). Bed A's
controls end at 0.50000.

`labmind compare --also auc_fall_max`, read at each run's best-val-AUC evaluation (issue I004), not the registered
reading; bed A's control row is its epoch-2-3 peak before the collapse:

```
grp  config    experiment         n  states       best val_auc       val_auc_fall_max @sel  test  epochs  time/run  model.norm
A    8ee4930a  i002-dropout01     3  completed:3  0.8460 ± 0.0022    -                      -     40      27m28s    none
B    e195d658  i003-dropout01-ln  3  completed:3  0.8789 ± 6.18e-04  1.12e-04 ± 8.97e-05    -     40      36m37s    layer
B vs A: val_auc diff +0.03288 (Welch p=0.000704)

A    c7116377  i002-wd4e-2     3  completed:3  0.8736 ± 8.38e-04  -                      -     40      24m45s    none
B    e7055771  i003-wd4e-2-ln  3  completed:3  0.8816 ± 0.0021    0.0038 ± 0.0023        -     40      31m30s    layer
B vs A: val_auc diff +0.00797 (Welch p=0.0131)

A    87a97516  i002-wd2e-2     3  completed:3  0.8838 ± 3.94e-04  -                      -     40      26m47s    none
B    489c1e4d  i003-wd2e-2-ln  3  completed:3  0.8842 ± 5.15e-04  0.0033 ± 6.67e-04      -     40      30m33s    layer
B vs A: val_auc diff +0.00035 (Welch p=0.407)
@sel: read at the evaluation where val_auc is best (the checkpoint selection keeps)
```

Fixed weights in evaluation mode (`analysis/i003_screen_diagnosis.py` section 3; val BCE on the 500,000 validation
rows, training BCE on the 500,000-row training subset of `analysis/q006_checkpoints.py`): val BCE minus training BCE
at the final weights +0.0111, +0.0118, +0.0119 in bed A; +0.0097, +0.0097, +0.0094 in bed C (E020 +0.0038, +0.0044,
+0.0036); +0.0144, +0.0140, +0.0142 in bed D (E014 +0.0255, +0.0250, +0.0269), where the training BCE is 0.4093-0.4113
against E014's 0.4001-0.4009 and the val BCE 0.4237-0.4255 against 0.4254-0.4270.

Hidden units (sections 2 and 7; first 20,000 validation rows, evaluation mode). No unit is dead (largest
pre-activation, after the LayerNorm, below −10) in any layer of any seed, at the final weights or at the best epoch;
E015's final weights have 79-82% of layer 3, 99-100% of layer 4 and 100% of layer 5 dead. Units can instead be
switched off by their LayerNorm gain: the share with a gain below 1e-3 in absolute value, per layer 1-5, is 0, 0, 0,
1, 17-26% in bed A; 28-45, 15-16, 8-12, 6, 77-84% in bed C; 20-27, 10-17, 6-9, 3-5, 71-84% in bed D. Their shifts sit
near 0 (median within 0.011 of 0 in every layer of beds C and D), so their SiLU outputs are near 0 whatever the
input, and the output-layer weights of 98-100% of the switched-off units of layer 5 have a norm below 1e-3.

EMA readouts (section 4; logged at every fifth epoch, at new bests and at the stop; LayerNorm keeps no running
statistics, so the readouts are valid): the 1-epoch EMA minus the live val AUC, seed means, is +0.0021 (A), +0.0150
(C) and +0.0129 (D) at epoch 20 and +0.0000, +0.0002, +0.0001 at the stop; the 5-epoch EMA at the stop −0.0001,
−0.0007, +0.0002. The controls without a collapse behave alike (E014: +0.0108 at epoch 20, +0.0002 at the stop).

Cost on the GPU (`summary.json`, active time): 33.5-42.4 min per run in bed A (E015 25.4-30.9), 30.8-32.6 in bed C
(E020 24.6-24.9) and 30.3-30.8 in bed D (E014 24.6-29.8): mean active time 1.33, 1.27 and 1.14 times the control's
(the budget was 1.25); throughput 175-232k samples/s against the controls' 223-288k.

## Analysis
Rule 1 is supported in both collapse beds and rule 2 passes, so E024 is supported; the choice among the supported
arms is E025 (E025, Results). "Supported" means no collapse and no fall of 0.05 in 6 collapse-bed seeds whose
controls all failed. At bed D, which measures what the fix costs and not what it prevents, there is no detectable
change: the mean passes the bar by 0.00082, and the paired difference with E014 is +0.00044 (95% CI −0.00059 to
+0.00146).

The largest one-epoch falls of the LayerNorm runs (0.00121-0.00567 in bed C, 0.00251-0.00378 in bed D, at epochs
7-20) are of the size of E014's (0.00126-0.00309), well under the bound, and larger than those of the BatchNorm arm at
the same beds (0.00047-0.00106).

What LayerNorm changes inside the network (sections 2, 3, 7; descriptive). The controls died layer by layer from the
top (I003, Diagnosis); the LayerNorm networks have no dead unit by the same criterion. Under weight decay a large
share of their units instead lose their gain, most of all in layer 5 (71-84% at beds C and D), whose output weights
are also below 1e-3 (which came first is not known). Whether the narrower effective network costs accuracy is not
measured; the final val AUCs at beds C and D are above the controls' in every seed pair. The train-val gap at the final
weights is smaller than E014's at bed D (+0.0142 against +0.0258), from a higher training BCE.

Hypothesis, not tested here: per-example centring of each layer keeps a layer's pre-activations from moving below
zero together, which is how one layer became wholly dead in the 8 control runs that never recovered (I003,
Diagnosis); the runs carried no step-level diagnostics, so whether high-loss batches still occur, and what they do,
is not known.

Limits. Three seeds per bed, 40 epochs, depth 5; bed D at 40 epochs, not I002's 120; validation only. The beds are
configurations chosen because they collapse.

## Follow-ups
- E025 is the choice; E028 (I003's final model) uses BatchNorm. LayerNorm is the alternative if BatchNorm's readout
  or its late decline (E025, Analysis) cannot be handled, and it needs no change to the EMA readout.
- Open: whether the units switched off by their gain (up to 84% of layer 5 at weight decay 2e-2 and 4e-2) cost
  accuracy, and whether their share grows over 120 epochs.

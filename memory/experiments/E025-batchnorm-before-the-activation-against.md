---
type: experiment
id: E025-batchnorm-before-the-activation-against
title: BatchNorm before the activation against the collapse to a constant output
status: completed
result: supported
hypothesis: 'BatchNorm between each hidden layer''s linear map and its SiLU (model.norm:
  batch) prevents the collapse: none of 3 seeds collapses or loses 0.05 val AUC between
  two epochs with dropout 0.1 (bed A; control E015, 3 of 3 collapsed) or with weight
  decay 4e-2 (bed C; control E020, 3 of 3), and at weight decay 2e-2 over 40 epochs
  (bed D) none fails and the mean final-weights val AUC is no lower than E014''s mean
  minus one E014 seed SD (0.88336)'
stage: screening
baseline: E023-i003-screen-controls-three-collapses-rep
runs: [i003-dropout01-bn/a19bd4bd39-s1, i003-dropout01-bn/a19bd4bd39-s2, i003-dropout01-bn/a19bd4bd39-s3, i003-wd4e-2-bn/66abf80829-s1, i003-wd4e-2-bn/66abf80829-s2, i003-wd4e-2-bn/66abf80829-s3, i003-wd2e-2-bn/92e932d6a4-s1, i003-wd2e-2-bn/92e932d6a4-s2, i003-wd2e-2-bn/92e932d6a4-s3]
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
Queue q012 ran the nine runs between 2026-12-15 20:03 and 2026-12-16 15:52 CST (MPS, each alone on the GPU, no
resume). E023's rule 1 holds, so the controls are E015 s1-3 (A), E020 s1-3 (C) and E014 s1-3 (D). Registered reading:
`analysis/i003_screen_readout.py`, each run's whole history and final weights; the deciding numbers were recomputed by
independent code (`analysis/i003_screen_diagnosis.py` section 0) with the same results.

| bed | seed | run | collapse | auc_fall_max (epoch) | fails | final val AUC | control: final val AUC, auc_fall_max |
|---|---|---|---|---|---|---|---|
| A | 1 | `i003-dropout01-bn/a19bd4bd39-s1` | no | 0.00004 (29) | no | 0.88105 | E015 0.50000, 0.32913 |
| A | 2 | `i003-dropout01-bn/a19bd4bd39-s2` | no | 0.00003 (30) | no | 0.88102 | E015 0.50000, 0.34329 |
| A | 3 | `i003-dropout01-bn/a19bd4bd39-s3` | no | 0.00006 (40) | no | 0.88135 | E015 0.50000, 0.31209 |
| C | 1 | `i003-wd4e-2-bn/66abf80829-s1` | no | 0.00047 (38) | no | 0.89197 | E020 0.87354, 0.02148 |
| C | 2 | `i003-wd4e-2-bn/66abf80829-s2` | no | 0.00068 (37) | no | 0.89163 | E020 0.87453, 0.33184 |
| C | 3 | `i003-wd4e-2-bn/66abf80829-s3` | no | 0.00049 (40) | no | 0.89144 | E020 0.87286, 0.37091 |
| D | 1 | `i003-wd2e-2-bn/92e932d6a4-s1` | no | 0.00076 (36) | no | 0.88707 | E014 0.88369, 0.00284 |
| D | 2 | `i003-wd2e-2-bn/92e932d6a4-s2` | no | 0.00106 (37) | no | 0.88637 | E014 0.88415, 0.00309 |
| D | 3 | `i003-wd2e-2-bn/92e932d6a4-s3` | no | 0.00101 (36) | no | 0.88669 | E014 0.88340, 0.00126 |

Rule 1: bed A supported (0 of 3 seeds fail), bed C supported (0 of 3). Rule 2 (bed D): passes, no seed fails and the
mean final val AUC is 0.88671 ± 0.00035 against the bar 0.88336 (+0.00334). Verdict: supported. Mean auc_fall_max
over the 6 collapse-bed seeds: 0.00029, the lowest of the three arms. Choice: E025, tied with E024 (0.00029 against
0.00194, a difference below 0.005) and ahead on the bed-D mean (0.88671 against 0.88418).

Pooled over beds A and C, 0 of 6 BatchNorm seeds fail against 6 of 6 control seeds (Fisher exact, one-sided p
0.0011; per bed 0 of 3 against 3 of 3, p 0.05). Final weights paired by seed (the arms of a seed share the
initialization of the linear layers and the order of the training rows), against the control: bed D +0.00338,
+0.00221, +0.00330, mean +0.00296 (95% CI +0.00135 to +0.00458, paired t p 0.016); bed C +0.01843, +0.01710,
+0.01858, mean +0.01804 (95% CI +0.01601 to +0.02006, p 0.0007; the control's seeds 2 and 3 collapsed and
recovered). Against LayerNorm (E024): bed A +0.00228 (95% CI +0.00114 to +0.00343, p 0.013), bed C +0.01006 (+0.00550
to +0.01463, p 0.011), bed D +0.00253 (+0.00123 to +0.00383, p 0.014).

`labmind compare` is not pasted for this arm: it reads each run at its best val-AUC evaluation (I004), which for the
BatchNorm runs is epoch 30 at bed D and epochs 35-36 at bed C, before a late decline, and that reading is not used
for this record (rigor review, 2026-12-16). The registered reading is the table above.

Validation curves (`metrics.jsonl`; figure `i003-screen-curves` of the I003 report). At bed D the live val AUC of all
three seeds peaks at epoch 30 (mean 0.89128) and falls by 0.00417, 0.00474 and 0.00480 to epoch 40; at bed C it peaks
at epochs 35, 36 and 35 and falls by 0.00166, 0.00170 and 0.00191; at bed A it rises to epochs 38-40. Neither decline
shows in auc_fall_max, a one-epoch measure (largest one-epoch fall 0.00106).

Fixed weights in evaluation mode (`analysis/i003_screen_diagnosis.py` section 3; val BCE on the 500,000 validation
rows, training BCE on the 500,000-row training subset of `analysis/q006_checkpoints.py`), val BCE minus training BCE:

| bed | BatchNorm, final weights | BatchNorm, weights of the peak epoch | LayerNorm (E024), final | control, final |
|---|---|---|---|---|
| A | +0.0192, +0.0194, +0.0188 | +0.0192, +0.0191, +0.0186 (epochs 40, 38, 39) | +0.0111 to +0.0119 | E015 collapsed, +0.0000 |
| C | +0.0558, +0.0582, +0.0573 | +0.0356, +0.0425, +0.0370 (epochs 35, 36, 35) | +0.0094 to +0.0097 | E020 +0.0036 to +0.0044 |
| D | +0.0798, +0.0857, +0.0831 | +0.0312, +0.0332, +0.0320 (epoch 30) | +0.0140 to +0.0144 | E014 +0.0250 to +0.0269 |

At bed D the val BCE rises from 0.4131, 0.4136, 0.4127 at the epoch-30 weights to 0.4286, 0.4316, 0.4302 at the final
weights while the training BCE falls to 0.3459-0.3488 (E014 0.4001-0.4009).

Hidden units (sections 2 and 7; first 20,000 validation rows, evaluation mode). No unit is dead (largest
pre-activation, after the BatchNorm, below −10) in any layer of any seed, at the final weights or at the peak epoch.
Under weight decay many units are instead switched off by their BatchNorm gain (absolute value below 1e-3); the share
per layer 1-5 is 57-58, 18-20, 11-13, 22-27, 63-77% at bed C, 47-49, 11-13, 8-10, 15-19, 42-49% at bed D, and 0, 0,
0, 0, 14-27% at bed A. In layers 1-4, 99-100% of these units have their shift within 0.01 of SiLU's minimum (−1.2785,
where its derivative is zero): they output the constant SiLU(−1.2785) = −0.2785, and since the next BatchNorm removes
the batch mean of its input, a constant input gives its outgoing weights no gradient either. The optimizer state shows
it: the share of W1 entries with sqrt(v̂) < 1e-8 (57, 56, 57% at bed C; 49, 46, 48% at bed D) is within one point
of the share of switched-off layer-1 units, and W2's (65% for bed C seed 1) is close to the share of entries with a
switched-off row or column, 1 − (1 − 0.19)(1 − 0.58) = 0.66. In layer 5 the switched-off units have their shift at
0, and the output weights of 93-98% of them are below 1e-3.

EMA readouts (section 4). The logged readouts evaluate the EMA weights with the live model's running statistics
(`src/higgs/ema.py`, `copy_to(..., buffers_from=model)`), statistics of other weights. 1-epoch EMA minus live val AUC,
seed means at epochs 5, 10, ..., 40: bed C −0.0635, −0.0708, −0.0978, −0.1603, −0.1128, −0.1077, −0.0501, −0.0016;
bed D −0.0390, −0.0183, −0.0151, −0.0189, −0.0279, −0.0299, −0.0137, −0.0006; bed A −0.0568, −0.0095, −0.0017, then
within 0.0003. The 5-epoch EMA reads −0.0982 to −0.3024 below the live weights at beds C and D throughout. In the
LayerNorm arm and the controls the 1-epoch EMA reads above the live weights mid-run (E024, Results). At the stop,
`checkpoints/ema1.pt` and `ema5.pt` (which carry the live buffers) reproduce the logged readouts on the CPU; re-read
after recomputing every BatchNorm layer's statistics for the weights being read (488 batches of 1,024 training-subset
rows in training mode, cumulative averages; post hoc, validation only):

| bed | seed | final weights: logged, recomputed | 1-epoch EMA: logged, recomputed | 5-epoch EMA: logged, recomputed |
|---|---|---|---|---|
| C | 1 | 0.89197, 0.89220 | 0.89055, 0.89267 | 0.70287, 0.89661 |
| C | 2 | 0.89163, 0.89173 | 0.88987, 0.89224 | 0.68858, 0.89652 |
| C | 3 | 0.89144, 0.89169 | 0.88987, 0.89218 | 0.69705, 0.89630 |
| D | 1 | 0.88707, 0.88745 | 0.88640, 0.88781 | 0.78739, 0.89306 |
| D | 2 | 0.88637, 0.88650 | 0.88572, 0.88692 | 0.79280, 0.89259 |
| D | 3 | 0.88669, 0.88696 | 0.88614, 0.88735 | 0.78536, 0.89294 |
| A | 1 | 0.88105, 0.88108 | 0.88105, 0.88108 | 0.88097, 0.88107 |
| A | 2 | 0.88102, 0.88110 | 0.88101, 0.88110 | 0.88089, 0.88108 |
| A | 3 | 0.88135, 0.88146 | 0.88134, 0.88145 | 0.88121, 0.88144 |

At bed A, recomputing with dropout off instead raised each readout by a further 0.00007-0.00017.

Cost on the GPU (`summary.json`, active time): 32.4-43.5 min per run in bed A, 29.7-30.4 in bed C and 29.0-29.3 in
bed D, mean 1.33, 1.21 and 1.09 times the control's (the budget was 1.25); throughput 173-242k samples/s against the
controls' 223-288k.

## Analysis
Rule 1 is supported in both collapse beds and rule 2 passes, so E025 is supported, and it is the screen's choice by
the tie-break on the bed-D mean. Scope: depth 5, 40 epochs, three seeds per bed, validation only. Bed D measures what
the fix costs, not what it prevents; there BatchNorm's final weights are above E014's in each seed (paired +0.00296,
95% CI +0.00135 to +0.00458). Nothing here bears on 120 epochs, I002's training length, where E022 s7 collapsed at
epoch 40-41.

The late decline. At bed D the BatchNorm runs peak at epoch 30 and lose 0.0042-0.0048 by epoch 40, with the val BCE
rising and the train-val gap at the final weights 3.1-3.4 times E014's (+0.0798 to +0.0857 against +0.0250 to
+0.0269); at bed C they lose 0.0017-0.0019 after epochs 35-36. This is the late memorization of lesson
`modern-adamw-mlp-on-full-higgs-memorizes-late-in-the-cosine`, earlier and larger than in the unnormalized network
at the same decay (E014: best epochs 38-39, final weights within 0.00011 of them), and auc_fall_max registers neither
decline. The LayerNorm arm shows no decline at these beds (best epochs 38-40).

The BatchNorm EMA readouts are wrong as logged, and the error is in the statistics, not in the averaged weights: with
statistics recomputed for the EMA weights, the 5-epoch EMA reads 0.89630-0.89661 at bed C instead of 0.68858-0.70287,
and the 1-epoch EMA 0.89218-0.89267 instead of 0.88987-0.89055. At bed A the logged and recomputed stop readouts
agree within 0.00023. For step 5 this decides how a BatchNorm model is read: any EMA readout needs BatchNorm statistics
recomputed for the EMA weights at each readout, as E028 plans; the live weights read 0.00003-0.00038 lower with their
own running statistics than with recomputed ones. The recomputed EMA readouts above are post hoc, chosen after the
mismatch was seen, and are descriptive; at beds C and D the 5-epoch EMA reading 0.0044-0.0061 above the recomputed
final weights fits the lesson
`read-annealed-adamw-decline-on-a-weight-ema` but was not registered.

The bed-C final val AUCs (0.89197, 0.89163, 0.89144) are an observation, not a registered result: validation only,
three seeds, the highest of the screen's 10 arm-bed configurations, at a weight decay (4e-2) chosen because it
collapses the unnormalized network. They are not compared with E022's test AUC.

What BatchNorm does to the units (descriptive; the arms carried no step-level diagnostics, so the mechanism by which
it prevents the collapse is not shown). No unit dies by I003's criterion, but under weight decay up to 58% of layer 1
and 77% of layer 5 are switched off by a gain near 0. In layers 1-4 these units sit with gain 0 and their shift at
SiLU's minimum, where SiLU's derivative is zero, and their incoming and outgoing weights receive gradients below 1e-8;
by the first-order gradients alone, gain and shift would stay there too. Whether such units come back, whether the
narrower effective network costs accuracy, and whether the share grows over 120 epochs, is not measured. With dropout
(bed A) only layer 5 loses units (14-27%), and the train-evaluation mismatch of the statistics that the record
anticipated is small (recomputing them with dropout off changes the val AUC by +0.00007 to +0.00017).

Limits. Three seeds per bed; 40 epochs; depth 5; validation only; the recomputed readouts and the unit counts are
post hoc.

## Follow-ups
- E028 (I003's final model, planned): BatchNorm in I002's final configuration over 120 epochs. What to watch: the late
  decline (here from epoch 30 of 40), the EMA readout, which must use BatchNorm statistics recomputed for the EMA
  weights (the logged readouts with live buffers are wrong, by up to 0.30), and the share of units switched off by
  their gain.
- `src/higgs/ema.py` evaluates a BatchNorm EMA with the live model's buffers; until a readout recomputes the
  statistics, no BatchNorm EMA readout of the training log is usable.
- Literature, not yet searched: whether BatchNorm with an adaptive optimizer and weight decay is known to switch units
  off through their gain ("batch normalization adaptive optimizer weight decay inactive channels", "implicit
  filter-level sparsity", "scale-invariant weights weight decay effective learning rate").

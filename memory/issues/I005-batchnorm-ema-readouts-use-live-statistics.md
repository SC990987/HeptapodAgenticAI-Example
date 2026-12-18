---
type: issue
id: I005-batchnorm-ema-readouts-use-live-statistics
title: Weight-EMA readouts of BatchNorm networks use the live network's running statistics,
  so the logged EMA val AUCs and the kept EMA checkpoints are wrong
status: resolved
severity: medium
phase: done
metric: null
evidence: [E025-batchnorm-before-the-activation-against, 'script:analysis/i003_screen_diagnosis.py',
  'script:analysis/i005_evidence.py']
sources: ['arxiv:1803.05407', 'arxiv:2411.18704', 'arxiv:2105.07576', 'arxiv:2101.08482',
  'arxiv:2211.08403']
experiments: [E030-i005-s-fix-checked-on-the-unexamined-ema, E028-final-model-of-i003-i002-s-final-configu]
tags: [ema, batchnorm, evaluation, code]
created: '2026-12-16'
updated: '2026-12-17'
metric_mode: null
---

## Symptom
In I003's screen (q012, E025: BatchNorm before each SiLU, 40 epochs, seeds 1-3 in each of three beds), the weight-EMA
readouts logged at every evaluation are not readouts of the EMA weights. Logged EMA val AUC minus the live weights'
val AUC at the same evaluation, mean over three seeds (`analysis/i003_screen_diagnosis.py`, section 4):
- weight decay 4e-2 (bed C): the 1-epoch EMA reads 0.0016-0.1603 below the live weights at epochs 5, 10, ..., 40,
  the 5-epoch EMA 0.1955-0.3024 below;
- weight decay 2e-2 (bed D): 0.0006-0.0390 and 0.0982-0.2135 below;
- dropout 0.1 at weight decay 1e-4 (bed A): 0.0568 and 0.2399 below at epoch 5, within 0.0001 by epoch 40.
In the LayerNorm arms (E024), which keep no running statistics, the 1-epoch EMA reads at or above the live weights at
every one of these epochs (+0.0000 to +0.0165).

At the stop, the same checkpoints re-read with each BatchNorm layer's statistics recomputed for the weights being
read (post hoc; the first 499,712 rows of the training subset in 488 batches of 1,024, training mode, cumulative
averages; val AUC on the 500,000 validation rows; same script and section):

| Bed | Checkpoint | As logged (3 seeds) | Recomputed |
| :-- | :-- | :-- | :-- |
| C, weight decay 4e-2 | 5-epoch EMA | 0.68858-0.70287 | 0.89630-0.89661 |
| C | 1-epoch EMA | 0.88987-0.89055 | 0.89218-0.89267 |
| C | final weights | 0.89144-0.89197 | 0.89169-0.89220 |
| D, weight decay 2e-2 | 5-epoch EMA | 0.78536-0.79280 | 0.89259-0.89306 |
| D | 1-epoch EMA | 0.88572-0.88640 | 0.88692-0.88781 |
| D | final weights | 0.88637-0.88707 | 0.88650-0.88745 |
| A, dropout 0.1 | all three | 0.88089-0.88135 | 0.00003-0.00023 higher (per-seed maxima 0.00010-0.00023) |

Bed A's row corrected on 2026-12-17 (it read "0.00019-0.00023 higher at most"; per-seed values in the screen
diagnosis output, rigor review of I005's fix). Seen in all 9 BatchNorm runs; the error grows with the EMA's window and with the weight decay. No registered result is
affected: E025's verdicts read the final weights, and no run before q012 used BatchNorm. Any BatchNorm run with
`runtime.ema_keep_best` would keep the wrong EMA at the wrong epoch, and I003's final model E028 chooses its checkpoint
from these readouts (E028, rule 3).

Post hoc check of the fix (2026-12-17; q013's runs of E028 and E029, seeds 4-8 each, which re-estimate each EMA's
BatchNorm statistics before every readout and every saved EMA checkpoint on 262,144 training rows from numpy
default_rng(20261216), batches of 1,024, cumulative averages; `analysis/i003_final_diagnosis.py` section 5;
validation only). Each kept checkpoint (`checkpoints/ema1_best.pt`) was re-read on the CPU with its stored statistics,
with statistics re-estimated on the original rows, and with statistics re-estimated on rows the run never used for
them: draws A and B of 262,144 rows (default_rng(20261221), (20261222)) and draw C of 2,097,152 rows
(default_rng(20261223)), all from the 9,737,856 training rows outside the original ones (`BatchNormStats.reestimate`).
The stored statistics and their re-estimation on the original rows reproduce all ten logged readouts to six decimals.
On the fresh rows the val AUC moves by −0.000013 to +0.000002 (A), −0.000010 to +0.000001 (B) and −0.000002 to
+0.000004 (C), the val BCE by +0.000009 to +0.000040, +0.000001 to +0.000014 and −0.000006 to +0.000009; five-seed
means E028 0.89878, 0.89878, 0.89879 (logged 0.89878), E029 0.89898, 0.89899, 0.89899 (logged 0.89899). The readouts of the kept checkpoints, and E028's registered number,
do not depend on the rows drawn; whether other rows would have kept another epoch cannot be tested (no checkpoint
holds the intermediate epochs), and 3 to 9 other epochs per run lie within twice E030's largest error of the kept
1-epoch EMA's readout (`analysis/i005_posthoc.py`, section 3). The old code's readout can be rebuilt only at
epoch 120, where both the EMAs and the live network are saved: against the re-estimated readouts it would have read
E028's 1-epoch EMA 0.00095-0.00151 and its 5-epoch EMA 0.01993-0.02438 too low, E029's 0.00227-0.00551 and
0.06897-0.21132 too low (seed 5's 5-epoch EMA 0.67952 instead of 0.89084). At the kept epochs (E028 70-75, E029 88-93)
it cannot be rebuilt: no checkpoint holds the live statistics of those epochs.

Measure of the fault, `ema_readout_error` (lower is better), defined 2026-12-17 and used by E030's rule: for an EMA readout or a saved EMA checkpoint, the absolute
difference between the val AUC the code records for it (the logged readout, or the checkpoint read with its stored
statistics) and the val AUC of the same EMA weights with their BatchNorm statistics re-estimated on 262,144 training rows
the run never used for them (batches of 1,024, cumulative averages, 500,000 validation rows). Values: before the fix, at
the stop of I003's screen, up to 0.21 (bed C, 5-epoch EMA, table above; that table recomputed on the first 499,712 rows
of the training subset); with the fix, the kept 1-epoch EMAs of q013's ten runs at most 0.000013 (draws A and B of the
post hoc check). The training code does not log it: it needs a second, independent re-estimation at every readout, and
the logged readouts are what it checks; the check scripts compute it from the saved checkpoints. It is therefore not the record's `metric` field
(set at step 1 and cleared after step 3): labmind reads that field as a metric logged at every evaluation. Figure
`reports/I005-batchnorm-ema-readouts-use-live-statistics/figures/i005-ema-readout-gap` (`analysis/i005_evidence.py`,
from the logged readouts only; it reproduces the means above) shows the logged gap by epoch for E025 and E024.

## Diagnosis
`WeightEMA.copy_to(ema_model, i, buffers_from=model)` (`src/higgs/ema.py`, l.108-114 at commit f3c11d9) loads EMA i's
parameters into the evaluation copy and then copies every buffer from the live model, the BatchNorm running means and
variances included. `evaluate_emas` (`src/higgs/train.py`, l.207-216), `keep_ema_bests` (l.218-236) and the
end-of-run EMA saves (l.588) call it that way, so the logged EMA readouts, the kept `ema<k>_best.pt` and the saved
`ema<k>.pt` normalize the EMA weights with statistics of the live weights. The EMA weights differ most from the live
ones when the live weights move fast and the window is long, where the logged error is largest (bed C, 5-epoch
window). Recomputing the statistics for the EMA weights removes the error at the stop (table), so the EMA weights
themselves are sound; with LayerNorm the readouts behave as in unnormalized networks (E024). Found during I003's
step-4 analysis (2026-12-16).

## Literature
Weight averaging of networks with batch normalization recomputes the statistics for the averaged weights:
stochastic weight averaging runs "one additional pass over the data [...] to compute the running mean and standard
deviation" (card arxiv:1803.05407, Sec. SWA Algorithm). Card arxiv:2411.18704 reports an EMA of WRN-28-10 on
CIFAR-100 at 81.88 ± 0.09 without the recomputation and 82.73 ± 0.16 with it (Table `tab:wrn_c100_fulltrain`; the
EMA decay changes between the two, so the recomputation's own effect is not isolated). Both cards were made for
I001 and I003; no new search was run.

Phrasings for the search (2026-12-17, step 2): batch normalization statistics of weight-averaged networks (stochastic
weight averaging, an EMA of the weights, Polyak averaging, model soups); recalibration or re-estimation of BatchNorm
population statistics after the weights change, the term used for quantized and pruned networks; precise population
statistics against running averages of batch statistics; EMA teacher networks with BatchNorm (mean teacher,
self-distillation), which average weights and must handle the buffers; normalizers without running statistics.
Setting: tabular 5x512 SiLU MLP with BatchNorm before each SiLU, AdamW, batch 1,024, 10M training rows, EMAs over 1
and 5 epochs read every 5 epochs and kept at their best val AUC.

Search of 2026-12-17 (literature-scout; queries logged in memory/literature/queries.jsonl: precise against
running-average population statistics, weight averaging with batch normalization, EMA and mean-teacher BatchNorm
statistics, re-estimation after quantization and pruning, interpolation of BatchNorm networks, forward citations of
arxiv:1803.05407 and arxiv:2105.07576). New cards, all verified: arxiv:2105.07576 (precise population statistics:
"computed entirely from a fixed model state"; stable with N = 10^3 to 10^4 images, and "a batch size B ≥ 10^2 appears
sufficient in our experiments"; Sec. Towards Precise Population Statistics, Tables `tab:population-size` and
`tab:precisebn-batchsize`), arxiv:2101.08482 (EMAN: an EMA of the
BatchNorm statistics alongside the weights, for EMA teachers; Alg. `alg:eman`, Table `tab:ablation`) and
arxiv:2211.08403 (REPAIR: averaging two networks' weights shrinks a first-layer unit's variance, an argument that
"cannot be rigorously extended to deeper layers"; with BatchNorm after every convolutional layer, REPAIR applied only
to the convolutional outputs equals a statistics reset; Sec. Why does this phenomenon occur?, Sec. ImageNet, Sec.
Normalization layer). The card
arxiv:2411.18704 gained its finding that an EMA with averaged statistics diverges at long windows and recovers when its
statistics are recomputed (Sec. Batch Norm Statistics and EMA decay, l.950-953). Found, not carded: papers on
recalibration after quantization or pruning (the same operation as candidate 1, which arxiv:2105.07576 summarizes in
Sec. Other advantages), Momentum^2 Teacher, two 2026 audits of BatchNorm in unlearning evaluations.

## Candidate fixes
Ranked at step 2 (2026-12-17), with the report's section 2:
1. Re-estimate each EMA's BatchNorm statistics for its own weights before every readout and every saved EMA
   checkpoint, on a fixed subset of training rows with a generator of its own (training stays bit-identical). SWA does
   it once after training (arxiv:1803.05407, Sec. SWA Algorithm); precise statistics are "computed entirely from a fixed
   model state" with all samples equally weighted (arxiv:2105.07576, Sec. Towards Precise Population Statistics);
   recomputation recovers an EMA that averaged statistics break and "always improves generalization"
   (arxiv:2411.18704, Sec. Batch Norm Statistics and EMA decay); with BatchNorm after every convolutional layer, REPAIR
   applied only to the convolutional outputs "is mathematically equivalent to resetting the BatchNorm statistics of
   the network" (arxiv:2211.08403, Sec. ImageNet). Cost: one
   forward pass over 262,144 rows per EMA and readout. Tested: in the code since q013; E030 supported (largest
   `ema_readout_error` 4.43e-05 on 30 checkpoints, threshold 1e-4).
2. An EMA of the BatchNorm buffers alongside the weights (EMAN, arxiv:2101.08482, Alg. `alg:eman`; proposed for EMA
   teachers, which otherwise use standard BatchNorm, Sec. EMA-Teacher Framework; +3.3 to +10.3 points over standard
   BatchNorm in the teacher at 10% labels, Table `tab:ablation`): nearly free, but its
   "no mismatch" is asserted, not measured against recomputation; arxiv:2411.18704 keeps such averaged statistics and
   finds the EMA diverges at long windows until they are recomputed, and at the midpoint of two networks a first-layer unit's
   preactivation variance is (0.5 + 0.5 corr) times an endpoint's when their spreads are about equal (arxiv:2211.08403,
   Sec. Why does this phenomenon occur?; not rigorously extended to deeper layers there), which averaged statistics
   would overstate (our reading, not the paper's). Our windows are 9,765 and 48,825 steps at 9,765 steps per epoch. Set aside.
3. Read EMAs only in networks without running statistics (LayerNorm): uncorrected LayerNorm midpoints keep most of
   their accuracy where BatchNorm midpoints do not (90.3% against 32.3%, arxiv:2211.08403, Sec. Normalization layer),
   as E024's readouts did. Set aside: I003 chose BatchNorm on its own evidence (E025 against E024).
4. Batch statistics at evaluation (BatchNorm in training mode): each output then depends on the other rows of its
   batch (arxiv:2101.08482, Sec. Batch Normalization), and arxiv:2105.07576 finds it helps for small
   normalization batches and in R-CNN heads, while with larger normalization batches population statistics give the
   lower validation error (Sec. Use Mini-batch in Inference, Fig. `fig:nbs`). Set aside.

## Resolution
Resolved, 2026-12-17, by candidate 1 under E030's rule (rigor review 2026-12-17: accept with caveats). The fix,
`runtime.ema_bn_reestimate_rows: 262144`, re-estimates each EMA's BatchNorm statistics for its own weights before every
EMA readout and every saved EMA checkpoint (`src/higgs/ema.py`, BatchNormStats; training bit-identical with it on or
off, tests/test_ema_bn.py). It has been in the code since queue q013, and since 2026-12-17 it is the only silent path:
`higgs.train` refuses a BatchNorm network with weight EMAs whose config leaves the key out, before opening a run
directory (an explicit null reproduces the old readouts with a warning; the three q012 configs carry it, so their run
ids are unchanged), and `higgs.evaluate` flags an EMA checkpoint without `bn_reestimate` with a warning and
`bn_live_statistics: true` in its eval file (509 tests pass on the CPU).

Effect: with the fix, the 30 EMA checkpoints of q013's ten BatchNorm runs not covered by I003's post hoc check read
within 4.43e-05 val AUC of their logged readouts on two independent draws of 262,144 training rows (E030, threshold
1e-4; median 1.53e-05); with that check, all 40 EMA checkpoints and five draws, largest 4.43e-05, 0.10 of one run's
DeLong standard error of val AUC (0.000424-0.000425). Without it, the same end-of-run checkpoints read 0.00095-0.21133
off (E030's control), and E025's 5-epoch EMAs at weight decay 4e-2 read 0.68858-0.70287 against 0.89630-0.89661.
Caveats (E030, Results): measured at the kept epochs (70-95) and epoch 120, weight decay 2e-2 and 4e-2, the 5x512 SiLU
MLP at batch 1,024 with windows of 1 and 5 epochs; not with dropout, augmentation, other batch sizes (the rows must
be a multiple of the batch) or other windows. The kept epoch is fixed only up to near-ties (3-9 other epochs per run
within twice the largest error), and keeping the best of 120 readouts on one set of rows adds about 1e-5 of optimism
(`analysis/i005_posthoc.py`). The live weights still read with running statistics, 0.00003-0.00038 below recomputed
ones in E025 (agenda, Open questions 7).

Final model: I003's final model E028, whose runs carry the fix (`runs/i003-final/1732524321-s4` to `-s8`, checkpoint
`ema1_best.pt`; registered test AUC 0.89905 ± 0.00016, a043d9e). No new run and no new test access. Memory: technique
re-estimate-batchnorm-statistics-for-each-weight-average-ema (helps), lesson
read-a-weight-ema-of-a-batchnorm-network-with-batchnorm-stat; report `reports/I005-batchnorm-ema-readouts-use-live-statistics/`.

---
type: issue
id: I005-batchnorm-ema-readouts-use-live-statistics
title: Weight-EMA readouts of BatchNorm networks use the live network's running statistics,
  so the logged EMA val AUCs and the kept EMA checkpoints are wrong
status: open
severity: medium
phase: evidence
metric: null
evidence: [E025-batchnorm-before-the-activation-against, 'script:analysis/i003_screen_diagnosis.py']
sources: []
experiments: []
tags: [ema, batchnorm, evaluation, code]
created: '2026-12-16'
updated: '2026-12-16'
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
| A, dropout 0.1 | all three | 0.88089-0.88135 | 0.00019-0.00023 higher at most |

Seen in all 9 BatchNorm runs; the error grows with the EMA's window and with the weight decay. No registered result is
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
means E028 0.89878, 0.89878, 0.89879 (logged 0.89878), E029 0.89898, 0.89899, 0.89899 (logged 0.89899). E028's rule-3
choice and its registered number do not depend on the rows drawn. The old code's readout can be rebuilt only at
epoch 120, where both the EMAs and the live network are saved: against the re-estimated readouts it would have read
E028's 1-epoch EMA 0.00095-0.00151 and its 5-epoch EMA 0.01993-0.02438 too low, E029's 0.00227-0.00551 and
0.06897-0.21132 too low (seed 5's 5-epoch EMA 0.67952 instead of 0.89084). At the kept epochs (E028 70-75, E029 88-93)
it cannot be rebuilt: no checkpoint holds the live statistics of those epochs.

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

## Candidate fixes
1. Re-estimate the BatchNorm statistics for each EMA's weights before every EMA readout and before every saved EMA
   checkpoint, on a fixed subset of training rows with a generator of its own, so that training itself stays
   bit-identical (arxiv:1803.05407, arxiv:2411.18704). Cost: one forward pass over the subset per EMA and readout.
   Being implemented for E028 (262,144 rows in batches of 1,024; E028, Setup).
2. Keep an EMA of the running statistics alongside the weights: cheaper, but an average of past weights' statistics
   is not the statistics of the averaged weights. Set aside (reasoning, no source).
3. Read EMAs only in networks without running statistics (LayerNorm). Set aside: I003 chose BatchNorm.

## Resolution
Open. Candidate 1 is part of the code of I003's final model E028 (queue q013, being prepared). I003's study comes
first, since I005's fix is part of its final model; I005's study (a post hoc re-estimation of E028's kept EMA
checkpoints on independent training rows, compared with the logged readouts) follows and closes with I003's step 6.

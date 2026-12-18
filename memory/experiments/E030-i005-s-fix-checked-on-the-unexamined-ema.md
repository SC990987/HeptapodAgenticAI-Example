---
type: experiment
id: E030-i005-s-fix-checked-on-the-unexamined-ema
title: 'I005''s fix checked on the unexamined EMA checkpoints: stored BatchNorm statistics
  against re-estimation on independent training rows'
status: completed
result: supported
hypothesis: 'With I005''s fix (runtime.ema_bn_reestimate_rows: 262144) every saved
  EMA checkpoint of a BatchNorm network reads the val AUC of the averaged weights
  with their own statistics: for the 30 checkpoints of q013 not yet read on independent
  rows (ema5_best, ema1 and ema5 of E028 and E029, seeds 4-8) the val AUC with the
  stored statistics differs from the val AUC with statistics re-estimated on 262,144
  independent training rows by less than 1e-4 (predicted below 2e-5, as for the kept
  1-epoch EMAs), while the old code''s readout at epoch 120 is off by more than 1e-3
  for every 5-epoch EMA'
stage: confirmation
baseline: null
runs: [i003-final/1732524321-s4, i003-final/1732524321-s5, i003-final/1732524321-s6,
  i003-final/1732524321-s7, i003-final/1732524321-s8, i003-final-wd4e-2/ece0601371-s4,
  i003-final-wd4e-2/ece0601371-s5, i003-final-wd4e-2/ece0601371-s6, i003-final-wd4e-2/ece0601371-s7,
  i003-final-wd4e-2/ece0601371-s8]
queue: null
sources: ['arxiv:1803.05407', 'arxiv:2411.18704', I005-batchnorm-ema-readouts-use-live-statistics,
  E028-final-model-of-i003-i002-s-final-configu, E029-batchnorm-at-weight-decay-4e-2-instead-o]
tags: [I005, batchnorm, ema, evaluation, post-hoc-check]
date: '2026-12-17'
---

## Hypothesis and prediction
Written 2026-12-17, before any of the 30 checkpoints below was read on rows other than the original ones. I005's fix
(`runtime.ema_bn_reestimate_rows: 262144`, `src/higgs/ema.py` BatchNormStats) re-estimates each EMA's BatchNorm
statistics on 262,144 fixed training rows (numpy default_rng(20261216)) before every readout and every saved EMA
checkpoint. Its post hoc check (I005, Symptom; `analysis/i003_final_diagnosis.py` section 5) covered only the kept
1-epoch EMAs (`ema1_best.pt`) of q013's ten runs: on three independent draws their val AUC moved by at most 0.000013.
Not yet read on independent rows: the kept 5-epoch EMAs (`ema5_best.pt`, the window whose readout the old code got
most wrong) and the end-of-run EMAs (`ema1.pt`, `ema5.pt`, saved by a separate code path, `train.py` l.588 at
f3c11d9). Prediction: each of these 30 checkpoints reads, with its stored statistics, within 2e-5 val AUC of its
readout with statistics re-estimated on independent rows, and the old code's readout at epoch 120 (the EMA weights
with the live network's running statistics) is off by more than 1e-3 for every 5-epoch EMA (I005, Symptom: 0.01993 to
0.21132 against the original rows).

Decision rule (issue metric `ema_readout_error`, I005):
- Precondition: each checkpoint read on the CPU with its stored statistics reproduces its logged readout within 1e-5
  val AUC (`summary.json` `ema.best.ema5` for `ema5_best`; `eval/val@ema1.json`, `eval/val@ema5.json` for the
  end-of-run EMAs). If any does not, the check stops and E030 is inconclusive: the stored statistics would not be the
  ones the readouts used.
- Supported if, over the 30 checkpoints and two independent draws (60 values), the largest `ema_readout_error`, |val
  AUC with the stored statistics minus val AUC with statistics re-estimated on the draw|, is below 1e-4. Refuted if
  any value is 1e-4 or more.
- Why 1e-4: it is a quarter of one run's DeLong standard error of AUC on 500,000 rows (0.00042 for E028 on the test
  rows; the script prints the value on the validation rows) and below the seed SD of E028's kept-EMA val AUC
  (0.00013), so a readout error below it cannot change a comparison the project makes.
- Primary metric: the fix must leave training unchanged; that is established outside this check
  (`tests/test_ema_bn.py::test_training_is_bit_identical_with_the_switch` on the CPU, and the MPS check of 2026-12-16
  before q013), so the live weights' val AUC is unaffected by construction.
- Control, reported beside the rule and not part of it: the old code's readout, reconstructible at epoch 120 only
  (`ema1.pt`, `ema5.pt` with `last.pt`'s running statistics), against the mean of the two draws.

## Setup
No training: a CPU readout of saved checkpoints, `analysis/i005_readout_check.py` (written with this record, before
its run; `--self-test` checks the decision logic on made-up numbers). Runs: q013's BatchNorm runs,
`runs/i003-final/1732524321-s4` to `-s8` (E028, weight decay 2e-2) and `runs/i003-final-wd4e-2/ece0601371-s4` to
`-s8` (E029, weight decay 4e-2). Checkpoints: `ema5_best.pt`, `ema1.pt`, `ema5.pt` of each run (30); `last.pt` for
the control. Draws: D (numpy default_rng(20261224)) and E (default_rng(20261225)), 262,144 rows each from the
9,737,856 training rows outside the original re-estimation rows, read in the order drawn, batches of 1,024,
cumulative averages with only the BatchNorm layers in training mode (BatchNormStats.reestimate). Val AUC and BCE on
the 500,000 validation rows in evaluation mode. No test file is opened and no test row is read. Cost: about 15 s of
CPU (3 threads) per checkpoint, under 10 minutes in all.

## Results
Run 2026-12-17, 17:36-17:41 CST, after this record's rule was written (`analysis/i005_readout_check.py --threads 3`,
CPU; 286 s). Decision: supported.
- Precondition: the 30 checkpoints read on the CPU with their stored statistics reproduce their logged readouts within
  1.15e-08 val AUC (limit 1e-5).
- `ema_readout_error` with the fix, 60 values (30 checkpoints x draws D and E): largest 4.43e-05, median 1.53e-05,
  threshold 1e-4. By checkpoint: `ema5_best` at most 2.16e-05, `ema1` 4.43e-05, `ema5` 3.80e-05. Val BCE, |stored
  minus draw|: at most 1.55e-04 (reported, not part of the rule).
- Prediction against outcome: the prediction of errors below 2e-5 holds for the kept 5-epoch EMAs (at most 2.16e-05,
  as for the kept 1-epoch EMAs of I005's post hoc check) and fails for the end-of-run EMAs at epoch 120 (up to 4.43e-05);
  the rule's threshold holds for all 60 values with a factor of 2.3 to spare.
- Control (old code: the end-of-run EMAs with `last.pt`'s running statistics, against the mean of draws D and E):
  E028 `ema1` 0.00095-0.00153, `ema5` 0.01992-0.02440; E029 `ema1` 0.00228-0.00552, `ema5` 0.06899-0.21133 (seed 5's
  5-epoch EMA reads 0.67952 against 0.89085). Every 5-epoch EMA is off by more than 1e-3, as the prediction stated; their size against the original rows was
  known before E030 (I005, Symptom), so this part confirms nothing new.
- Scale: one run's DeLong standard error of val AUC (E028's kept 1-epoch EMAs, seeds 4-8) is 0.000424-0.000425, so the
  threshold is 0.24 of it and the largest error with the fix 0.10 of it.

| exp | seed | checkpoint | epoch | logged AUC | stored: AUC / BCE | stored - logged AUC | draw D: AUC / BCE | draw E: AUC / BCE | ema_readout_error D, E |
|---|---|---|---|---|---|---|---|---|---|
| E028 | 4 | ema5_best | 75 | 0.898888 | 0.898888 / 0.398641 | -1.6e-09 | 0.898875 / 0.398673 | 0.898879 / 0.398676 | 1.3e-05, 8.4e-06 |
| E028 | 4 | ema1 | 120 | 0.881344 | 0.881344 / 0.451636 | -1.7e-09 | 0.881359 / 0.451596 | 0.881309 / 0.451778 | 1.5e-05, 3.5e-05 |
| E028 | 4 | ema5 | 120 | 0.883345 | 0.883345 / 0.445221 | -2.2e-09 | 0.883358 / 0.445197 | 0.883317 / 0.445360 | 1.2e-05, 2.8e-05 |
| E028 | 5 | ema5_best | 74 | 0.899143 | 0.899143 / 0.398214 | -1.5e-09 | 0.899132 / 0.398241 | 0.899140 / 0.398232 | 1.1e-05, 2.9e-06 |
| E028 | 5 | ema1 | 120 | 0.880651 | 0.880651 / 0.454041 | -1.2e-08 | 0.880667 / 0.453911 | 0.880634 / 0.454156 | 1.6e-05, 1.7e-05 |
| E028 | 5 | ema5 | 120 | 0.882745 | 0.882745 / 0.447311 | -6.4e-09 | 0.882758 / 0.447200 | 0.882728 / 0.447430 | 1.3e-05, 1.7e-05 |
| E028 | 6 | ema5_best | 77 | 0.899243 | 0.899243 / 0.398030 | +3.9e-10 | 0.899235 / 0.398062 | 0.899238 / 0.398062 | 8.3e-06, 5.9e-06 |
| E028 | 6 | ema1 | 120 | 0.882087 | 0.882087 / 0.448638 | -5.1e-09 | 0.882107 / 0.448621 | 0.882075 / 0.448698 | 2.1e-05, 1.2e-05 |
| E028 | 6 | ema5 | 120 | 0.884057 | 0.884057 / 0.442492 | -6.3e-10 | 0.884081 / 0.442468 | 0.884053 / 0.442540 | 2.4e-05, 3.5e-06 |
| E028 | 7 | ema5_best | 76 | 0.899094 | 0.899094 / 0.398239 | -1.4e-09 | 0.899072 / 0.398284 | 0.899083 / 0.398278 | 2.2e-05, 1.1e-05 |
| E028 | 7 | ema1 | 120 | 0.881950 | 0.881950 / 0.448877 | -3.9e-09 | 0.881971 / 0.448896 | 0.881970 / 0.448904 | 2.1e-05, 2.0e-05 |
| E028 | 7 | ema5 | 120 | 0.883922 | 0.883922 / 0.442791 | -1.9e-09 | 0.883937 / 0.442814 | 0.883940 / 0.442827 | 1.6e-05, 1.8e-05 |
| E028 | 8 | ema5_best | 77 | 0.899187 | 0.899187 / 0.398153 | -3.3e-09 | 0.899182 / 0.398172 | 0.899186 / 0.398173 | 5.5e-06, 7.2e-07 |
| E028 | 8 | ema1 | 120 | 0.881499 | 0.881499 / 0.450672 | +5.0e-09 | 0.881536 / 0.450712 | 0.881510 / 0.450798 | 3.7e-05, 1.1e-05 |
| E028 | 8 | ema5 | 120 | 0.883499 | 0.883499 / 0.444378 | -1.7e-09 | 0.883532 / 0.444413 | 0.883512 / 0.444486 | 3.4e-05, 1.4e-05 |
| E029 | 4 | ema5_best | 94 | 0.899190 | 0.899190 / 0.398118 | +2.7e-09 | 0.899189 / 0.398134 | 0.899182 / 0.398146 | 1.3e-06, 7.7e-06 |
| E029 | 4 | ema1 | 120 | 0.888719 | 0.888719 / 0.425595 | -1.0e-08 | 0.888764 / 0.425542 | 0.888706 / 0.425706 | 4.4e-05, 1.3e-05 |
| E029 | 4 | ema5 | 120 | 0.891121 | 0.891121 / 0.419613 | -7.8e-10 | 0.891159 / 0.419593 | 0.891114 / 0.419708 | 3.8e-05, 6.3e-06 |
| E029 | 5 | ema5_best | 93 | 0.899228 | 0.899228 / 0.398032 | +4.2e-10 | 0.899218 / 0.398056 | 0.899217 / 0.398057 | 9.4e-06, 1.0e-05 |
| E029 | 5 | ema1 | 120 | 0.888383 | 0.888383 / 0.426707 | -1.1e-08 | 0.888419 / 0.426670 | 0.888362 / 0.426783 | 3.7e-05, 2.1e-05 |
| E029 | 5 | ema5 | 120 | 0.890837 | 0.890837 / 0.420640 | +1.1e-09 | 0.890869 / 0.420602 | 0.890825 / 0.420684 | 3.1e-05, 1.2e-05 |
| E029 | 6 | ema5_best | 95 | 0.899365 | 0.899365 / 0.397874 | -7.3e-10 | 0.899356 / 0.397902 | 0.899361 / 0.397895 | 9.4e-06, 4.0e-06 |
| E029 | 6 | ema1 | 120 | 0.889425 | 0.889425 / 0.423715 | +7.7e-10 | 0.889443 / 0.423799 | 0.889396 / 0.423870 | 1.8e-05, 2.9e-05 |
| E029 | 6 | ema5 | 120 | 0.891745 | 0.891745 / 0.418122 | -3.4e-09 | 0.891761 / 0.418206 | 0.891725 / 0.418249 | 1.6e-05, 2.1e-05 |
| E029 | 7 | ema5_best | 95 | 0.899348 | 0.899348 / 0.397875 | +2.9e-09 | 0.899339 / 0.397902 | 0.899340 / 0.397901 | 9.3e-06, 7.6e-06 |
| E029 | 7 | ema1 | 120 | 0.889673 | 0.889673 / 0.423371 | -1.9e-09 | 0.889688 / 0.423392 | 0.889653 / 0.423448 | 1.5e-05, 1.9e-05 |
| E029 | 7 | ema5 | 120 | 0.891978 | 0.891978 / 0.417704 | +2.0e-09 | 0.891988 / 0.417732 | 0.891961 / 0.417767 | 1.1e-05, 1.7e-05 |
| E029 | 8 | ema5_best | 94 | 0.899175 | 0.899175 / 0.398127 | -1.2e-09 | 0.899159 / 0.398162 | 0.899159 / 0.398171 | 1.6e-05, 1.6e-05 |
| E029 | 8 | ema1 | 120 | 0.889068 | 0.889068 / 0.424322 | -4.4e-09 | 0.889060 / 0.424317 | 0.889030 / 0.424472 | 7.7e-06, 3.8e-05 |
| E029 | 8 | ema5 | 120 | 0.891328 | 0.891328 / 0.418801 | -1.9e-09 | 0.891319 / 0.418809 | 0.891296 / 0.418939 | 9.3e-06, 3.2e-05 |

## Analysis
The rule is met: every checkpoint the fixed code saved reads, with its stored statistics, the val AUC of its averaged
weights with statistics re-estimated on rows it never used, to within 4.43e-05, and the readouts it logged are exactly
those of the stored statistics (1.15e-08). With I005's post hoc check of the kept 1-epoch EMAs, all four EMA checkpoints
of all ten BatchNorm runs of q013 are now covered: 40 checkpoints, five independent draws in all (A, B, C there; D, E
here), largest error 4.43e-05. On the same end-of-run checkpoints the old code's errors are 0.00095 to 0.21133. The
end-of-run EMAs move about twice as much as the kept ones (median error 1.77e-05 over their 40 values against 8.90e-06
over the 20 `ema5_best` values; `ema1` 1.96e-05, `ema5` 1.62e-05): at epoch 120 the networks have memorized (issue
I006), and a plausible reading, not tested here, is that their sharper outputs move more with small changes of the
statistics. A sampling error
of this size cannot change a comparison the project makes: E028's seed SD of kept-EMA val AUC is 0.00013 and one
run's DeLong SE 0.00042. The re-estimation on 262,144 rows therefore suffices for these networks; nothing here tests
other architectures, other batch sizes or networks whose activations have heavier tails.

Rigor review (2026-12-17, after the run): ACCEPT WITH CAVEATS. Checked: the hypothesis and setup sections are
byte-identical to the copy labmind's index took at 17:34:46 (status planned), before the script existed (created
17:35:56, never modified) and before the run (17:36:06-17:40:53); the rule applied as written; `tests/test_ema_bn.py`
17 passed; every run re-estimated 240 times (2 EMAs x 120 readouts) with no resume. Required, and done in I005's
records and report: (1) `resolved` needs the fix to be the only silent path (it was opt-in; I005, Resolution);
(2) every readout goes through the re-estimation, but the error was measured only at the kept epochs (70-95) and at
epoch 120, at weight decays 2e-2 and 4e-2; (3) the live weights still read with running statistics, 0.00003-0.00038
below recomputed ones in E025's runs, so EMA-against-live rules (E028's rule 3) carry that bias in the EMA's favour;
(4) scope: tested on the 5x512 SiLU MLP with BatchNorm before each SiLU, no dropout, no augmentation, AdamW at weight
decay 2e-2 and 4e-2, batch 1,024, 10M training rows, EMA windows of 1 and 5 epochs; untested with dropout (the fix's
statistics, dropout off, differ from a training-mode recomputation by up to 0.00017 in E025's bed A: seed 3's
5-epoch EMA 0.88144 against 0.88161), augmentation, batch 100 (262,144 is not a multiple of 100) and other windows.
The rule's justification quoted the test rows' DeLong SE; on the validation rows it is 0.000424-0.000425 (Results).

Post hoc readings (`analysis/i005_posthoc.py`, descriptive):
- Closest comparison: E028 against E029 kept 1-epoch EMAs, +0.00020 with Welch SE 6.74e-05; the threshold 1e-4 is
  1.48 of it and the largest error 0.66 of it. That no comparison changes follows from the measured errors (five-seed
  means move by at most 1e-5, I005 Symptom), not from the threshold.
- The kept epoch is fixed only up to near-ties: the best logged 1-epoch EMA readout leads the runner-up by 6.6e-07 to
  2.6e-05 (5-epoch: 2.3e-06 to 1.4e-05), and 3-9 (5-epoch: 4-11) other epochs per run lie within 8.86e-05, twice the
  largest error, of the best.
- Selection optimism: all 20 fresh-draw readouts of the kept 5-epoch EMAs lie below the stored ones (mean -9.0e-06),
  and 20 of 30 for the kept 1-epoch EMAs (mean -2.0e-06, section 5's draws), against 9 of 20 for each end-of-run EMA
  (means +3.2e-06, +4.1e-06): choosing the best of many readouts on the same rows adds about 1e-5.
- A draw's error is shared across runs: at epoch 120 draw D reads above the stored readout in 9 of 10 runs and draw E
  in 2 of 10, for both EMAs.
- Cost of the fix: 240 re-estimations per run, 75.5-88.1 s (0.315-0.367 s each), 1.10-1.60% of the active training
  time.

## Follow-ups

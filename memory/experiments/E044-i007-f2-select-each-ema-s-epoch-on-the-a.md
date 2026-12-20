---
type: experiment
id: E044-i007-f2-select-each-ema-s-epoch-on-the-a
title: 'I007 F2: select each EMA''s epoch on the AUC without twins'
status: abandoned
result: pending
hypothesis: Within a run the twins' bonus grows with training, so selecting the 1-epoch
  EMA's epoch on all rows picks the same epoch as selecting on the AUC without twins
  or a later one, and a later pick costs auc_nodup on held-out rows; the effect is
  expected to be below 0.00005
stage: screening
baseline: E042-i007-screen-control-e035-s-recipe-with-t
runs: []
queue: queue/q017-i007-screen.yaml
sources: ['arxiv:2107.06499', 'arxiv:2202.06539', I007-uci-higgs-repeats-background-events-acro]
tags: [I007, screening, duplicates, model-selection]
date: '2026-12-18'
---

## Hypothesis and prediction
Written 2026-12-18, before any code for the screen. The gap between the val AUC on all rows and `auc_nodup` grows as
the network memorizes: for E028 it is 0.00067 at the kept 1-epoch EMA (epochs 70-75) and 0.00297 at the final weights
(epoch 120), about 0.00005 per epoch on average (report section 1). Selection on all rows therefore rewards later
epochs a little more than selection on `auc_nodup` does, and F2 selects on `auc_nodup` instead. It is measured on the
control's logs (E042, seeds 1-3), with no runs of its own. The validation rows are split once into halves A and B,
stratified by label and twin status with a fixed seed. For each run and EMA, each rule picks the epoch whose readout is
highest on half A (rule "all": all rows of A; rule "nodup": the rows of A without a twin), both picks are read by
`auc_nodup` on half B, and then A and B swap. Reading the picks on the other half keeps the rows that select apart from
the rows that judge. Expected: the rule on all rows picks the same epoch or a later one, and the difference in
held-out `auc_nodup` is below 0.00005.

Metrics. Per seed, the held-out `auc_ema1_nodup` of rule nodup's pick minus rule all's, averaged over the two folds;
the mean and SE of that difference over seeds 1-3; the number of seed-folds (of 6) in which the two rules pick the same
epoch; the epochs picked.

Rule, written 2026-12-18 before any code for the screen:
- no effect: the two rules pick the same epoch in at least 5 of the 6 seed-folds;
- otherwise, helps if the mean difference is positive and larger than twice its SE, hurts if it is negative and
  larger in size than twice its SE, and no effect if it is within twice its SE.
The same reading for the 5-epoch EMA is reported, not decisive. Primary metric: not applicable to a selection rule;
the held-out val AUC on all rows of each pick is reported. Whatever the result, comparisons between models read both
slices (F1, adopted), and E043 against E042 measures the bias of selection on all rows between configurations.

## Setup
No runs of its own: E042's per-epoch readouts on the halves (`analysis/i007_screen_readout.py`). The halves come from
the twin index (`src/higgs/twins.py`), stratified by label and twin status with a fixed seed, and are saved with it.

Implemented 2026-12-18 (ml-engineer). Halves seed 20261218 (`higgs.twins.HALVES_SEED`); on the current data half A has
249,999 rows (238,581 without a twin) and half B 250,001 (238,582), each label-by-twin stratum split in two to within
one row. The runs log `auc_half_a`, `auc_half_b`, `auc_nodup_half_a`, `auc_nodup_half_b` and the same for `ema1` and
`ema5` at every epoch; `analysis/i007_screen_readout.py` applies the rule to them.

## Results Abandoned on 2026-12-19, unanalyzed: the user dropped I007 to focus on raising the val AUC. The runs of
q017 (`i007-control/92e932d6a4-s1` to `-s3`, `i007-drop-val-twins/e21f9a8fbb-s1` to `-s3`) completed on 2026-12-19; no
readout was run and no rule applied.

## Analysis
Not analyzed (Results).

## Follow-ups

---
type: experiment
id: E043-i007-f3-train-without-the-23-276-trainin
title: 'I007 F3: train without the 23,276 training rows that have a validation twin'
status: abandoned
result: pending
hypothesis: 'If memorization of the twins'' training copies makes the whole gap between
  the val AUC on all rows and auc_nodup, training without those copies closes it:
  at the kept 1-epoch EMA the gap falls from the control''s (about 0.00068) to at
  most 0.0002, while auc_ema1_nodup stays within 0.0002 of the control''s'
stage: screening
baseline: E042-i007-screen-control-e035-s-recipe-with-t
runs: []
queue: queue/q017-i007-screen.yaml
sources: ['arxiv:1812.06469', I007-uci-higgs-repeats-background-events-acro]
tags: [I007, screening, duplicates, data]
date: '2026-12-18'
---

## Hypothesis and prediction
Written 2026-12-18, before any code for the screen. I007's diagnosis attributes 0.00058 of E028's gap of 0.00067
between the val AUC on all rows and `auc_nodup` to memorization, measured on ordinary training rows seen once per
epoch, and leaves 0.00009 unattributed: a remainder at equal exposure (SE 0.0010 in the excess) and the 464 validation
rows with two training twins (report section 1). F3 (`data.drop_val_twins: true`) removes the training copies of the
validation twins, the 23,276 training rows with a byte-identical validation row (0.23% of the training rows), so the
twins become unseen events. If memorization is the whole effect, the gap at the kept 1-epoch EMA falls to about
0.0001 (its evaluation SE is about 0.0001 and is set by which rows are duplicated, so more seeds would not shrink it),
and `auc_ema1_nodup` does not move beyond seed noise (E035's seed SD 0.00013). On all rows the control then leads F3 by
about 0.0006, a lead that `auc_nodup` does not show: the size of the bias when two configurations that differ in their
exposure to the twins are compared on all rows. F3 is a diagnostic arm, not a candidate for the final model: it
changes the paper's training rows, and the training copies of the test twins stay in training.

Metrics. Issue metric `auc_ema1_nodup` at each seed's kept 1-epoch EMA (kept by val AUC on all rows, as in the
control), and the gap `auc_ema1 - auc_ema1_nodup` there. Both arms are read on the same 477,163 rows: the twin mask is
defined against all 10M training rows, before the drop. Primary metric: the kept 1-epoch EMA's val AUC on all rows,
expected to fall by the control's gap minus F3's; it is reported, and the rule reads accuracy on unseen events through
`auc_ema1_nodup`, because the control's AUC on all rows carries the twins' bonus. Means over seeds 1-3.

Rule, written 2026-12-18 before any code for the screen; against the control E042, same seeds:
- supported: the mean gap is at most 0.0002, and the mean `auc_ema1_nodup` is no more than 0.0002 below the
  control's;
- refuted: the mean gap is at least 0.0004 (most of the gap is not memorization of these copies), or the mean
  `auc_ema1_nodup` is more than 0.0003 below the control's (dropping the copies costs accuracy on unseen events);
- inconclusive: otherwise, and if the control is not informative (E042's rule).

## Setup
Config `configs/modern/i007_drop_val_twins.yaml`: the control (`configs/modern/i007_control.yaml`) with
`experiment.name: i007-drop-val-twins` and `data.drop_val_twins: true` (a data key, so a new training hash). Training
rows: [0, 10M) without the 23,276 rows that have a byte-identical validation row; the BatchNorm re-estimation rows are
drawn from the kept rows. Everything else as E042. Seeds 1-3. Queue `queue/q017-i007-screen.yaml`; readout
`analysis/i007_screen_readout.py`. No test evaluation.

Implemented 2026-12-18 (ml-engineer). Run ids `i007-drop-val-twins/e21f9a8fbb-s1` to `-s3`. The drop removes the
training rows the twin index marks (expected 23,276 of 10,000,000; 9,976,724 kept, 9,742 steps an epoch instead of
9,765) before the data order and every row draw; the `drop_val_twins` event and `summary.json` `drop_val_twins` record
the count and the index key. The readouts use the same index, defined against all 10M training rows before the drop. In
the CPU tests a run with the drop trains bit-identically to the same config without the key on a data file without those
rows; the MPS check repeats that comparison.

## Results Abandoned on 2026-12-19, unanalyzed: the user dropped I007 to focus on raising the val AUC. The runs of
q017 (`i007-control/92e932d6a4-s1` to `-s3`, `i007-drop-val-twins/e21f9a8fbb-s1` to `-s3`) completed on 2026-12-19; no
readout was run and no rule applied.

## Analysis
Not analyzed (Results).

## Follow-ups

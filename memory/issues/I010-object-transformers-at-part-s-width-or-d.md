---
type: issue
id: I010-object-transformers-at-part-s-width-or-d
title: 'Object transformers at ParT''s width or depth overfit from epochs 25-28 of
  E041''s 40-epoch recipe: the 1-epoch EMA loses 0.010 and 0.005 val AUC by epoch
  40'
status: open
severity: medium
phase: evidence
metric: auc_ema1_drop
evidence: [E049-capacity-of-the-object-transformer-at-10, E041-object-transformer-with-part-pair-featur,
  'script:analysis/q020_diagnosis.py']
sources: []
experiments: []
tags: [transformer, overfitting, capacity, lr-schedule, weight-ema]
created: '2026-12-21'
updated: '2026-12-21'
metric_mode: min
---

## Symptom
Found 2026-12-21 in the analysis of q020 (E049, stage 1; one seed per arm; validation only). E041's object transformer
(width 64, 4 blocks, 4 heads, ParT pair biases; 206,597 parameters) trained by E041's recipe (AdamW, 40-epoch cosine,
batch 1024, no dropout; E041, Setup) at ParT's width (128 with 8 heads, 801,929 parameters; run
`e049-objformer-w128/4f3d0b421f-s1`) and at ParT's depth (8 blocks, 406,533; `e049-objformer-d8/405d818676-s1`)
reaches its best validation AUC early in the anneal and then overfits (`analysis/q020_diagnosis.py`, section 1;
output `reports/E049-capacity-of-the-object-transformer-at-10/tables/q020_diagnosis.txt`):
- Metric `auc_ema1_drop` (minimize): the 1-epoch weight EMA's best val AUC minus its val AUC at the last readout
  (`src/higgs/diagnostics.py`; `summary.json`), as in I006. Width 0.009883, depth 0.005316 at epoch 40 (best at
  epochs 24 and 27); E041's five seeds 0.00102 ± 0.00007 (best at epochs 30-31). The 5-epoch EMA drops 0.004247 and
  0.001734.
- Live val BCE: minimum at epoch 25 (width, 0.38262) and 28 (depth, 0.38115), then up by 0.02260 and 0.00894 at
  epoch 40; E041's minimum is at epoch 36 in all five seeds, up by 0.00044 ± 0.00022.
- Fit: over epochs 30-40 the running training BCE falls by 0.0297 and 0.0202 (E041: 0.0109-0.0114) while the live val
  BCE rises by 0.0219 and 0.0077 (E041: falls by 0.0011-0.0027). The running gap (live val BCE minus running
  training BCE) is +0.0100 and +0.0102 at the kept epoch and +0.0751 and +0.0436 at epoch 40 (E041: +0.0070 ± 0.0008
  and +0.0156 to +0.0166).
- The final live weights read 0.0103 and 0.0056 below the kept EMA-1 (E041: 0.0011).
One seed per arm; E049's stage 2 (seeds 2 and 3 of each arm, same configs) shows whether it repeats.

## Diagnosis
- Not a readout problem: the kept EMA-1 values were read again on the CPU from the `ema1_best` checkpoints by the
  registered q020 readout, and the rigor review of 2026-12-21 accepted its checks (E049, Results and Analysis 10).
  The stop label `early_stopping` is cosmetic: both runs trained 40 epochs (min_epochs = max_epochs = 40).
- The kept EMA-1, which E049's rule 1 reads, is taken before the decline, so the decline costs nothing at the
  selected checkpoint. Whether the overfitting limits the AUC that a larger transformer can reach is not known: a
  recipe that delays it might raise the kept EMA-1, or only move the peak. In the BatchNorm MLP (I006) every
  weight-decay change moved the onset without raising the kept EMA-1 (E035-E039; wontfix).
- Candidate causes, not yet told apart: capacity against 10M rows at E041's regularization (weight decay only, no
  dropout); E041's learning rate, chosen for the small network, being too high for the larger ones (they reach a
  given training BCE 3-7 epochs earlier; E049, Analysis 2); the 40-epoch schedule being too long for them.
- Related: I002 (modern MLPs peak early, then memorize; mitigated by weight decay 2e-2) and I006.

## Literature
Not searched yet (fix workflow not started; see Resolution).

## Candidate fixes
From E049's Follow-ups, before any literature search: a schedule matched to the larger size (fewer epochs), more
weight decay, and the rate for the larger size (a 10-epoch check at 1e-3).

## Resolution
Open (2026-12-21). Its fix study waits for the user's decision (the user stops side studies that do not limit the
AUC; whether this one does is the open question above) and for E049's stage 2, which shows whether the overfitting
repeats over seeds.

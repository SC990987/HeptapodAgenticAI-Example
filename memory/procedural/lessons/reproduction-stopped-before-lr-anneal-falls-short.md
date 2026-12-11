---
type: lesson
id: reproduction-stopped-before-lr-anneal-falls-short
title: 'A reproduction that stops before its learning-rate schedule anneals falls
  short: train to the published length under the stopping semantics of the code''s
  own library version'
kind: troubleshooting
status: supported
scope: [higgs, tanh-mlp, sgd-momentum, baldi2014-schedule, reproduction]
evidence: [E001-reproduce-table-1-dn-complete-under-both, E002-train-the-paper-protocol-dn-to-the-publi,
  'run:baldi2014-dn-all-200/e5ba492053-s1', 'run:baldi2014-dn-all-200/e5ba492053-s2',
  'run:baldi2014-dn-all-published/21642f2c1e-s1', 'run:baldi2014-dn-all-published/21642f2c1e-s2']
sources: ['arxiv:1402.4735']
created: '2026-12-11'
updated: '2026-12-11'
---

## Lesson
When a reproduction falls short, check where the learning-rate schedule stands at the stopping epoch: if the
effective step lr/(1−μ) is still far above its final value, the run stopped before the anneal, and the gap can be
mostly training length. Establish the published length from the stopping criterion as the library version of the
publication date executes it, and from the authors' own notes, not from the criterion's name or the current
library.

## When it applies (and when it does not)
- Symptom pattern (E001): the score plateaus or creeps up slowly, epoch-to-epoch validation noise is large, a
  two-checkpoint weight average beats both checkpoints, and seeds' calibration offsets point in opposite
  directions; train and validation loss stay close (no overfitting). Together these say "still noisy", not
  "converged".
- Measured only on the HIGGS 4×300 tanh DN with SGD, momentum 0.99 and a per-step exponential lr decay (Baldi et
  al. 2014 protocol), 2 seeds, on validation; the final model's test evaluation is pending (I001).
- The size of the gain depends on the problem (the technique note `annealing-or-iterate-averaging-for-a-noisy-final-sgd-iterate`
  lists a case with none); the probe and the step reading say that a run is noise-limited, not how much training
  longer returns. Here noise-only extrapolations (+0.004 to +0.010) were 2-5 times below the observed gain.
- Composite stopping criteria are the trap: pylearn2's `Or(MonitorBased(N=10), EpochCounter(200))` reads as "at
  most 200 epochs", but `Or` is a lazy `any()` and the 2013-2014 `EpochCounter` counted its own calls, so the
  script stopped on the 200th MonitorBased stop signal (about 890 epochs here); from April 2015 on it behaves
  differently again (card `arxiv:1402.4735`, Ambiguities 2).

## Evidence
- E001 (run:baldi2014-dn-all-200/e5ba492053-s1, -s2): stopped at epoch 200 with the effective step at 0.092
  (the schedule reaches the 1e-6 lr floor near epoch 541); test AUC 0.8654 ± 0.0029 against the published
  0.885 ± 0.002 (I001).
- E002 (run:baldi2014-dn-all-published/21642f2c1e-s1, -s2): the same seeds continued under the 2014 semantics
  stopped at epochs 893 / 885 and reached val AUC 0.8807 / 0.8857 (mean 0.8832 ± 0.0035), paired gains +0.0176 /
  +0.0189 over epoch 200 (DeLong z 76 / 79). Half the gain came by epochs 270 / 265 and 99% by about epoch 550,
  when the lr reached its floor (rigor review 2026-12-11: accept with caveats; validation only, 2 seeds).
- The authors' README (l.10, card Ambiguities 2) states that the deep networks trained for about 1000 epochs
  because of a pylearn2 termination bug.

## How to apply
- Compute lr/(1−μ) per epoch from the schedule (`src/higgs/schedules.py`) and mark the stopping epoch; a stop
  well before the step's floor is the first thing to rule out.
- Read the stopping criterion in the library source of the publication date (here pylearn2 commits of 2013-2014,
  stored under `literature_src/higgs-susy/_pylearn2/`), replay it on a logged validation curve
  (`src/higgs/stopping.py`, `replay()`), and implement it as a named rule (`train.early_stopping.rule:
  pylearn2_2014`).
- To test length without retraining, continue the short run from its last checkpoint into a new run directory
  (`train.init_from`), with weight EMAs logged to read the iterate noise as the step falls.

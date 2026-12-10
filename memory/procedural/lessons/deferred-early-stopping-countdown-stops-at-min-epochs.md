---
type: lesson
id: deferred-early-stopping-countdown-stops-at-min-epochs
title: An early-stopping countdown that runs during min_epochs stops at min_epochs,
  not after it
kind: pitfall
status: supported
scope: [early-stopping, training-loop]
evidence: [E001-reproduce-table-1-dn-complete-under-both, 'run:baldi2014-dn-all-200/e5ba492053-s1',
  'run:baldi2014-dn-all-200/e5ba492053-s2']
sources: ['arxiv:1402.4735']
created: '2026-12-10'
updated: '2026-12-10'
---

## Lesson
Suppose the early-stopping countdown keeps counting during a `min_epochs` period and stopping is only deferred
until `min_epochs`. Then training ends exactly at `min_epochs` whenever no new best fell in the last `patience`
epochs before it. To implement a rule of the form "train at least N epochs, then stop on a plateau" (Baldi et
al.: after momentum saturates, 200-1000 epochs), start or reset the countdown at epoch N.

## When it applies (and when it does not)
- Applies to any schedule where the validation curve is flat or noisy just before `min_epochs`. In the Baldi et
  al. schedule the effective step rises over epochs 172-200 by design, as momentum ramps to 0.99; the flat
  validation curve before epoch 200 was observed in 2 seeds.
- `min_epochs` here means `train.early_stopping.min_epochs`, as in `configs/base.yaml` (200) and every
  `configs/baldi2014/*` config that keeps it.
- Under the paper text read literally (countdown from the start), stopping at epoch 200 is the correct outcome.
  A deferred countdown is the right model of a rule that really counts from the start and merely cannot act
  before N. That is one reading of the paper text. The text's "200-1000 epochs" suggests its runs went past 200,
  which the other reading allows.

## Evidence
- E001: in run:baldi2014-dn-all-200/e5ba492053-s1 and -s2 the countdown on the val objective stood at −9 and −20
  at epoch 200; the last new best came at epochs 181 and 170. Both runs ended with `stop_reason:
  early_stopping` at exactly epoch 200.
- So `configs/baldi2014/dn_all.yaml` (`max_epochs` 1000, `min_epochs` 200) would also have stopped at epoch 200
  with these seeds. The existing config cannot test training past 200 epochs.
- Code: `src/higgs/train.py:257-279`. The countdown is decremented from epoch 1; at line 276 it stops once
  `countdown <= 0 and done >= min_epochs`.
- Paper text, per card `arxiv:1402.4735` (Training protocol table, "stopping"): after momentum saturates, stop
  when the validation error has not decreased by a factor 1e-5 over 10 epochs; 200-1000 epochs.

## How to apply
- For "at least N epochs, then plateau": reset only the countdown at epoch N and keep the all-time best (the
  paper's "minimum error ... had not decreased"), so that the earliest stop is at N + patience. Resetting
  `es.best` as well is a different rule: improvement is then measured only against epochs from N on. Record which reading a config uses in its comment.
- Scope (2026-12-10): a reset at N implements the paper text's reading only. The published Baldi et al. length
  came from the 2013-2014 pylearn2 rule, which stops on the 200th MonitorBased stop signal (card
  `arxiv:1402.4735`, Ambiguities 2; about 1000 epochs per the authors' README); a reset at epoch 200 stops at
  epoch 210 at the earliest. To reproduce the published training length, implement that rule instead
  (I001-dn-complete-below-table-1).
- Before queueing a long run, replay the stopping rule on an earlier run's logged curve
  (`analysis/e001_curves.py`). It shows where the run will stop.

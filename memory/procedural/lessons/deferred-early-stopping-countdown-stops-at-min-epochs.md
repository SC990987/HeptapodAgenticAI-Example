---
type: lesson
id: deferred-early-stopping-countdown-stops-at-min-epochs
title: An early-stopping countdown that runs during min_epochs stops at min_epochs,
  not after it
kind: pitfall
status: supported
scope: [early-stopping, training-loop]
evidence: [E001-reproduce-table-1-dn-complete-under-both, 'run:baldi2014-dn-all-200/e5ba492053-s1',
  'run:baldi2014-dn-all-200/e5ba492053-s2', E002-train-the-paper-protocol-dn-to-the-publi,
  'run:baldi2014-dn-all-published/21642f2c1e-s1', 'run:baldi2014-dn-all-published/21642f2c1e-s2']
sources: ['arxiv:1402.4735']
created: '2026-12-10'
updated: '2026-12-11'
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
- Code: `src/higgs/train.py:257-279` before commit 74ec760; since that commit the countdown is
  `stopping.monitor_update` (`src/higgs/stopping.py:42`) and the stop test is `src/higgs/train.py:352`. The
  countdown is decremented from epoch 1, and rule `monitor_based` stops once `countdown <= 0 and done >=
  min_epochs`.
- E002 (2026-12-11), run:baldi2014-dn-all-published/21642f2c1e-s1 and -s2: the same seeds under the 2014 rule
  (rule `pylearn2_2014`: stop signals counted from epoch 1 across countdown resets, stop on the 200th) trained to
  epochs 893 / 885 and reached val AUC 0.8807 / 0.8857, against 0.8631 / 0.8669 at the deferred stop at epoch
  200. The rule replayed on the joined val objective (E001 epochs 1-200, E002 201-stop) gives exactly the logged
  stops (`analysis/e002_curves.py`).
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
  (`analysis/e001_curves.py`, or `higgs.stopping.replay`). It shows where the run will stop if the stop falls
  within the logged epochs; beyond them it gives only a lower bound. E001's 200 epochs bounded the 2014 rule's
  stop at no earlier than epochs 370 / 358; the runs stopped at 893 / 885 (E002), because the signal rate
  changes once the lr reaches its floor. Budget a queue for the cap (here 1000 epochs) unless the replay covers
  the stop.

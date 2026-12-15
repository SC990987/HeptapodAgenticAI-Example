---
type: lesson
id: deferred-early-stopping-countdown-stops-at-min-epochs
title: An early-stopping countdown that keeps running during min_epochs stops exactly
  at min_epochs whenever its patience ran out before it
kind: pitfall
status: validated
scope: [early-stopping, training-loop]
evidence:
- E001-reproduce-table-1-dn-complete-under-both
- run:baldi2014-dn-all-200/e5ba492053-s1
- run:baldi2014-dn-all-200/e5ba492053-s2
- E002-train-the-paper-protocol-dn-to-the-publi
- run:baldi2014-dn-all-published/21642f2c1e-s1
- run:baldi2014-dn-all-published/21642f2c1e-s2
- E003-final-model-paper-protocol-dn-trained-to
- run:baldi2014-dn-all-200/e5ba492053-s3
- run:baldi2014-dn-all-200/e5ba492053-s4
- run:baldi2014-dn-all-200/e5ba492053-s5
- test:tests/test_train_evaluate.py::test_early_stopping_follows_pylearn2_monitor_rule
- run:i002-wd2e-2-120ep/e436bf34ef-s1
- run:i002-wd2e-2-120ep/e436bf34ef-s2
- run:i002-wd2e-2-120ep/e436bf34ef-s3
sources: ['arxiv:1402.4735']
created: '2026-12-10'
updated: '2026-12-15'
---

## Lesson
Suppose an early-stopping countdown keeps counting during a `min_epochs` period and stopping is only deferred until
`min_epochs`. Then training ends exactly at `min_epochs` whenever no new best fell in the last `patience` epochs
before it. To implement a rule of the form "train at least N epochs, then stop on a plateau", start or reset the
countdown at epoch N. In the origin project this happened in 5 of 5 seeds: with `min_epochs` 200 and a cap of 1000
epochs, every run would have stopped at exactly epoch 200.

## When it applies (and when it does not)
- Mechanism (general, by code logic): any training loop whose patience counter runs from epoch 1 while
  `min_epochs` only blocks the stop. It stops at exactly N if and only if no new best, by the rule's threshold,
  fell in the last `patience` epochs before N. Whether epoch N itself counts varies between implementations.
- Frequency, measured in one setting only (the origin project): 5 of 5 seeds. HIGGS, the Baldi et al. 4×300 tanh
  DN, SGD with momentum ramped from 0.9 to 0.99 over epochs 1-200, which raises the effective step lr/(1−μ) over
  epochs 172-200; N = 200, patience 10, relative threshold 1e-5. Expect it when the epoch-to-epoch noise near N is
  large compared with the trend over `patience` epochs; expect it rarely when the curve is still falling steadily
  at N.
- It is not a bug when the intended rule is "count from epoch 1, never stop before N": a deferred countdown
  implements exactly that rule.
- Frameworks differ in whether their counter runs during a minimum-epoch period. Read the implementation before
  relying on either behaviour; no framework's source was checked for this lesson.
- The fix recommended below (reset the countdown at N, keep the all-time best) was never implemented or tested in
  the origin project.
- Seen again under AdamW (E019, 2026-12-15; `min_epochs` = `max_epochs` = 120, patience 10 on the validation
  objective): the countdown ran out at epochs 106, 106 and 103, so all three runs stopped at epoch 120 with
  `stop_reason: early_stopping`. With the minimum equal to the cap this is the intended rule; only the label
  surprises. In E020 (`min_epochs` = `max_epochs` = 40) the countdown ran out at epochs 14-15, later new bests
  reset it, and the runs stopped with `max_epochs`.

## Evidence
- Unit test `tests/test_train_evaluate.py::test_early_stopping_follows_pylearn2_monitor_rule` (learning rate 0, so
  the monitored value never improves after epoch 1; patience 2): without a minimum the run stops at epoch 3; with
  `min_epochs` 5 it stops at exactly epoch 5 and records the first trigger at epoch 3.
- Five seeds of the origin project (`analysis/consolidation_checks.py`, section 1, 2026-12-12; seeds 1-2 first
  seen in E001). Replaying the rule on the logged val objective of run:baldi2014-dn-all-200/e5ba492053-s1 to -s5
  gives a countdown of −9, −20, −6, −12 and −26 at epoch 200. The last new bests came at epochs 181, 170, 184, 178
  and 164, 16-36 epochs before N. All five runs ended with `stop_reason: early_stopping` at exactly epoch 200,
  which in this code requires a countdown ≤ 0.
- So `configs/baldi2014/dn_all.yaml` (`max_epochs` 1000, `min_epochs` 200) would also have stopped at epoch 200 in
  all five seeds: `dn_all_200.yaml` differs from it only in `max_epochs` and the run name, and the learning-rate
  schedule reads `max_epochs` only for the cosine kind (`src/higgs/schedules.py`).
- E002 (2026-12-11), run:baldi2014-dn-all-published/21642f2c1e-s1 and -s2: the same seeds under the 2014 rule
  (rule `pylearn2_2014`: stop signals counted from epoch 1 across countdown resets, stop on the 200th) trained to
  epochs 893 / 885 and reached val AUC 0.8807 / 0.8857, against 0.8631 / 0.8669 at the deferred stop at epoch
  200. The rule replayed on the joined val objective (E001 epochs 1-200, E002 201-stop) gives exactly the logged
  stops (`analysis/e002_curves.py`).

## How to apply
- For "at least N epochs, then plateau": reset only the countdown at epoch N and keep the all-time best, so that
  the earliest stop is at N + patience. Resetting the best as well is a different rule: improvement is then
  measured only against epochs from N on. Record which reading a config uses in its comment.
- Before queueing a long run, replay the stopping rule on an earlier run's logged validation curve. It shows where
  the run will stop if the stop falls within the logged epochs; beyond them it gives only a lower bound, so budget
  the queue for the cap unless the replay covers the stop.

Details of the origin project (HIGGS, the Baldi et al. 2014 reproduction; I001-dn-complete-below-table-1):
- `min_epochs` is `train.early_stopping.min_epochs`, as in `configs/base.yaml` (200) and every
  `configs/baldi2014/*` config that keeps it. The countdown is `stopping.monitor_update` (`src/higgs/stopping.py`;
  `src/higgs/train.py:257-279` before commit 74ec760) and the stop test is `src/higgs/train.py:352`: rule
  `monitor_based` stops once `countdown <= 0 and done >= min_epochs`. Replays: `higgs.stopping.replay`,
  `analysis/e001_curves.py`.
- The paper text (card `arxiv:1402.4735`, Training protocol table, "stopping"): after momentum saturates, stop
  when the validation error has not decreased by a factor 1e-5 over 10 epochs; 200-1000 epochs. Read literally
  (countdown from the start), stopping at epoch 200 is the correct outcome; the text's "200-1000 epochs" suggests
  runs that went past 200, which the reset reading allows.
- A reset at N implements only the paper text's reading. The published Baldi et al. length came from the
  2013-2014 pylearn2 rule, which stops on the 200th MonitorBased stop signal (card `arxiv:1402.4735`,
  Ambiguities 2; about 1000 epochs per the authors' README); a reset at epoch 200 stops at epoch 210 at the
  earliest. To reproduce the published training length, implement that rule instead.
- E001's 200 epochs bounded the 2014 rule's stop at no earlier than epochs 370 / 358; the runs stopped at 893 /
  885 (E002), because the signal rate changes once the lr reaches its floor.

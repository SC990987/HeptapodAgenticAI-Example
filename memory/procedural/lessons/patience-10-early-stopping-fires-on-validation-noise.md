---
type: lesson
id: patience-10-early-stopping-fires-on-validation-noise
title: Patience-10, 1e-5 early stopping first signals stop on validation noise, 0.009
  AUC below the epoch-200 model (Baldi et al. DN)
kind: pitfall
status: supported
scope: [higgs, baldi2014-schedule, sgd-momentum, batch-100, early-stopping]
evidence: [E001-reproduce-table-1-dn-complete-under-both, 'run:baldi2014-dn-all-200/e5ba492053-s1',
  'run:baldi2014-dn-all-200/e5ba492053-s2']
sources: ['arxiv:1402.4735']
created: '2026-12-10'
updated: '2026-12-10'
---

## Lesson
Under the Baldi et al. schedule (SGD with momentum at batch 100), pylearn2's `MonitorBased(prop_decrease=1e-5,
N=10)` criterion first signals stop while the model is still improving. The trigger is epoch-to-epoch noise in the
validation loss, not the L2 term in `valid_objective`. Do not use a 1e-5 relative threshold with patience 10 to
decide when such a run has converged.

## When it applies (and when it does not)
- Expected to apply to SGD runs with a large effective step lr/(1−μ) (here 0.49 falling to 0.07), where the val
  loss moves by more than 1e-5 relative between epochs while still trending down. Measured only for the Baldi
  schedule at batch 100 on HIGGS: in E001 val AUC rose about +0.0013 per 10
  epochs over epochs 51-100.
- A 500k-row validation set does not remove this noise. The noise comes from the moving weights, not from
  sampling the validation set.
- Measured on HIGGS with the 4×300 tanh DN only. A rule with smoothing, longer patience or a minimum epoch count
  is untested here.
- The authors' released script does not stop at the first trigger (corrected 2026-12-10). With the pylearn2 of
  2013-2014 it stops on the 200th epoch with a stop signal, and the authors' README says the published deep
  networks trained for about 1000 epochs (card `arxiv:1402.4735`, Ambiguities 2). Stopping at the first
  trigger reproduces no published training. Record where it fires (`summary.es_trigger`) rather than trusting
  it as convergence.

## Evidence
- E001 (q003), run:baldi2014-dn-all-200/e5ba492053-s1 and -s2: the criterion first signalled stop on the val
  objective at epochs 67 and 92. Replayed on the val loss alone, it does so at epochs 53 and 92, the same or
  earlier.
- The L2 term (val objective minus val loss) rose only during the first 16-22 epochs, from 0.015-0.016 to
  0.020-0.021, then settled at 0.017-0.018 and ended at 0.0178 and 0.0190. It was falling in the ten epochs before each
  trigger (0.01808 → 0.01769 for s1, 0.01876 → 0.01846 for s2), so it delayed the triggers rather than causing
  them (`analysis/e001_curves.py`).
- The first-trigger models are worse than the 200-epoch models of the same runs by 0.0087 and 0.0095 val AUC (paired
  DeLong z 35 and 38) and by 0.0085 and 0.0097 test AUC (pre-registered evaluations, E001).
- This corrects the earlier expectation, in the agenda and paper card `arxiv:1402.4735` (Ambiguities 2), that
  the growing L2 term would stop the rule.

## How to apply
- Replay a stopping rule offline on the logged val curve (`analysis/e001_curves.py`, `replay_es`) before
  adopting it. Compare the epoch where it fires with the curve's trend over the preceding 50 epochs.
- In this project, `train.early_stopping.min_epochs` defers the rule and keeps the weights where it would have
  fired (`checkpoints/es_trigger.pt`, `src/higgs/train.py:268-275`). One run then measures what the rule costs.

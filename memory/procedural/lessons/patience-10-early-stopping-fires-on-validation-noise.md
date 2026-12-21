---
type: lesson
id: patience-10-early-stopping-fires-on-validation-noise
title: Patience-10, 1e-5 early stopping first signals stop on validation noise, 0.009-0.012
  val AUC below the epoch-200 model (Baldi et al. DN, five seeds)
kind: pitfall
status: validated
scope: [higgs, baldi2014-schedule, sgd-momentum, batch-100, early-stopping]
evidence:
- E001-reproduce-table-1-dn-complete-under-both
- run:baldi2014-dn-all-200/e5ba492053-s1
- run:baldi2014-dn-all-200/e5ba492053-s2
- E002-train-the-paper-protocol-dn-to-the-publi
- run:baldi2014-dn-all-published/21642f2c1e-s1
- run:baldi2014-dn-all-published/21642f2c1e-s2
- E003-final-model-paper-protocol-dn-trained-to
- run:baldi2014-dn-all-200/e5ba492053-s3
- run:baldi2014-dn-all-published/21642f2c1e-s3
- run:baldi2014-dn-all-200/e5ba492053-s4
- run:baldi2014-dn-all-published/21642f2c1e-s4
- run:baldi2014-dn-all-200/e5ba492053-s5
- run:baldi2014-dn-all-published/21642f2c1e-s5
- E019-weight-decay-2e-2-at-120-epochs-the-regi
- E022-final-model-of-i002-weight-decay-2e-2-at
- E004-6-layer-dn-5-hidden-layers-of-300-under
- run:baldi2014-dn6-all-published/0e71ceec0f-s1
- run:baldi2014-dn6-all-published/0e71ceec0f-s2
- run:baldi2014-dn6-all-published/0e71ceec0f-s3
- run:baldi2014-dn6-all-published/0e71ceec0f-s4
- run:baldi2014-dn6-all-published/0e71ceec0f-s5
sources: ['arxiv:1402.4735']
created: '2026-12-10'
updated: '2026-12-21'
---

## Lesson
Under the Baldi et al. schedule (SGD with momentum at batch 100), pylearn2's `MonitorBased(prop_decrease=1e-5,
N=10)` criterion first signals stop while the model is still improving. The trigger is epoch-to-epoch noise in the
validation loss, not the L2 term in `valid_objective`. In five seeds it first fired at epochs 62-92, with val AUC
0.009-0.012 below the same run at epoch 200 (mean 0.010). Do not use a 1e-5 relative threshold with patience 10 to
decide when such a run has converged.

## When it applies (and when it does not)
- Measured in one setting: the Baldi schedule at batch 100 on HIGGS (4×300 tanh DN). In all five seeds the first
  trigger came at epochs 62-92, during the momentum ramp and the per-step lr decay, while val AUC was rising
  +0.0014 to +0.0027 per 10 epochs. Its behaviour under other schedules or batch sizes is untested.
- Hypothesis, untested outside that setting: it applies to SGD runs with a large effective step lr/(1−μ) (here
  0.49 falling to 0.07), where the val loss moves by more than 1e-5 relative between epochs while still trending
  down.
- A 500k-row validation set does not remove this noise. The noise comes from the moving weights, not from
  sampling the validation set.
- It also applies at the end of an annealed schedule. At the lr floor (effective step 1e-4) the val objective
  still scatters 14-21 times more from epoch to epoch than the 1e-5 relative threshold, so the criterion keeps
  signalling stop on noise while the model barely changes (E002, E003; five seeds).
- Measured on HIGGS with the 4×300 tanh DN only. A rule with smoothing, longer patience or a minimum epoch count
  is untested here.
- The authors' released script does not stop at the first trigger (corrected 2026-12-10). With the pylearn2 of
  2013-2014 it stops on the 200th epoch with a stop signal, and the authors' README says the published deep
  networks trained for about 1000 epochs (card `arxiv:1402.4735`, Ambiguities 2). Stopping at the first
  trigger reproduces no published training. Record where it fires (`summary.es_trigger`) rather than trusting
  it as convergence.
- Outside this setting, one observation (E019, 2026-12-15: AdamW, 5x512 SiLU, weight decay 2e-2, 120-epoch cosine):
  the first signal came exactly 10 epochs after the live minimum of val BCE (epochs 106, 106, 103 against 96, 96,
  93) and there marked a real decline rather than noise: the 1-epoch weight EMA had peaked at epochs 85-88, and
  the mean val BCE of epochs 116-120 ended 0.0017-0.0045 above its lowest 5-epoch mean
  (`analysis/i002_confirm_diagnosis.py`, section 2). At weight decay 4e-2 (E020) it fired at epochs 14-15, during
  the training collapses of I003. Neither run bears on the Baldi setting of this lesson.

- Scope note (2026-12-15, E022; AdamW with a cosine anneal over 120 epochs, `min_epochs: 120`, patience 10 on the val
  BCE): the first stop signal came exactly 10 epochs after the run's lowest live val BCE in 4 of 5 seeds (epochs
  109, 105, 112 and 107 against minima at 99, 95, 102 and 97), at the start of the late decline rather than on noise.
  In seed 7 it came at epoch 49, on a transient collapse (I003), 66 epochs before that seed's lowest val BCE.

- Scope note (2026-12-21, E004; the 6-layer DN, 5×300 tanh, under the same schedule and rule; validation, five
  seeds; not part of this lesson's validation): the first trigger came at epochs 88 / 64 / 86 / 98 / 44, with val AUC
  0.0062-0.0184 below the same run at epoch 200 (mean 0.0111). At the lr floor the val objective scattered with a
  residual SD of 8.2e-5 to 9.0e-5, 19-21 times the new-best threshold of 4.3e-6 (`analysis/e004_curves.py`, sections
  2-3). The same pattern holds one hidden layer deeper.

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
- Five seeds (`analysis/consolidation_checks.py`, sections 1, 2 and 5; 2026-12-12; seeds 3-5 ran after this
  lesson was written, so they replicate it out of sample):
  - First triggers at epochs 67 / 92 / 83 / 62 / 65 (seeds 1-5). Replayed on the val loss alone, the rule fires at
    the same epochs for seeds 2-5 and earlier for seed 1 (epoch 53).
  - The L2 term fell over the 10 epochs before every trigger (seeds 3-5: 0.01826 → 0.01807, 0.01895 → 0.01855,
    0.01828 → 0.01786; seeds 1-2 above), so it did not cause any of them.
  - Val AUC rose +0.0014 to +0.0027 per 10 epochs over the 50 epochs before the trigger and stood +0.0053 to
    +0.0102 higher 50 epochs after it.
  - Logged val AUC at epoch 200 minus at the first trigger: +0.0087, +0.0095, +0.0096, +0.0121 and +0.0107 (mean
    +0.0101). Test differences exist for seeds 1-2 only (E001, above).
- E002 (q004), run:baldi2014-dn-all-published/21642f2c1e-s1 and -s2, the same seeds trained on under the 2014 rule
  to epochs 893 / 885 (`analysis/e002_curves.py`, `analysis/e002_val_slices.py`):
  - The first-trigger models are 0.0263 / 0.0283 val AUC below the models at the 2014-rule stop (paired DeLong
    +0.02631 ± 0.00028 and +0.02834 ± 0.00029, z 95 and 99).
  - While the step annealed (epochs 201-541) the val objective set a new best every 4-4.5 epochs and the
    criterion gave only 22 / 29 signals. At the floor (epochs 542 to the stop) the objective drifted down by
    1.3e-5 / 1.4e-5 per 10 epochs with a residual sd of 6.2e-5 / 6.7e-5, against a threshold of 4.4e-6: new bests
    came only from noise dips (25 / 31), and 148 / 129 signals accrued (0.42 / 0.38 per epoch) while val AUC rose
    by +0.0002.
  - So the 2014 rule's stop epoch (893 / 885) is set by noise at the floor: the models had 99% of their gain by
    epochs 547 / 558. The rule reproduces the published training length; it does not detect convergence.
- E003 (q005), seeds 3-5 trained the same way (run:baldi2014-dn-all-200/e5ba492053-s3..s5, then
  run:baldi2014-dn-all-published/21642f2c1e-s3..s5; `analysis/e003_curves.py`, sections 1, 2 and 5):
  - First triggers at epochs 83 / 62 / 65 (seeds 1-2: 67 / 92), so 62-92 over five seeds. The logged val AUC there
    is 0.0249 / 0.0304 / 0.0290 below the same runs at the 2014-rule stop (`summary.es_trigger` against
    `eval/val.json`).
  - During the anneal (epochs 201-541) the criterion gave 26 / 16 / 30 signals; at the floor it signalled on
    0.44 / 0.51 / 0.39 of epochs, and the stop came at epochs 869 / 843 / 884. Seed 4 needed the most signals at
    the floor (154) but signalled most often, so it stopped first: the stop epoch is set by the noise rate.
  - The models had 99% of their gain by epochs 548 / 580 / 537, and val AUC changed by +0.00014 / +0.00019 /
    +0.00017 from the floor (epoch 541) to the stop.

## How to apply
- Replay a stopping rule offline on the logged val curve (`analysis/e001_curves.py`, `replay_es`) before
  adopting it. Compare the epoch where it fires with the curve's trend over the preceding 50 epochs.
- In this project, `train.early_stopping.min_epochs` defers the rule and keeps the weights where it would have
  fired (`checkpoints/es_trigger.pt`, `src/higgs/train.py:268-275` before commit 74ec760). One run then measures
  what the rule costs. Rule `pylearn2_2014` keeps the same `es_trigger.pt` and the post-April-2015 stop
  (`checkpoints/post2015.pt`).
- To judge convergence under a decaying schedule, read the effective step and the EMA-minus-live gap
  (`auc_ema<k>`), not the stop signals.

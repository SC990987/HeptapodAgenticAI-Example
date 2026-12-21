---
type: lesson
id: reproduction-stopped-before-lr-anneal-falls-short
title: 'Baldi et al. DN on HIGGS: stopping before the learning-rate anneal costs about
  0.018 AUC; training to the published length under pylearn2''s 2014 stopping semantics
  reproduces Table 1''s DN/complete within the pre-registered ±0.004'
kind: troubleshooting
status: validated
scope: [higgs, baldi2014-dn-4x300-tanh, sgd-momentum-0.99, per-step-exp-lr-decay,
  batch-100, pylearn2-2014-stopping]
evidence:
- E001-reproduce-table-1-dn-complete-under-both
- E002-train-the-paper-protocol-dn-to-the-publi
- run:baldi2014-dn-all-200/e5ba492053-s1
- run:baldi2014-dn-all-200/e5ba492053-s2
- run:baldi2014-dn-all-published/21642f2c1e-s1
- run:baldi2014-dn-all-published/21642f2c1e-s2
- E003-final-model-paper-protocol-dn-trained-to
- run:baldi2014-dn-all-200/e5ba492053-s3
- run:baldi2014-dn-all-200/e5ba492053-s4
- run:baldi2014-dn-all-200/e5ba492053-s5
- run:baldi2014-dn-all-published/21642f2c1e-s3
- run:baldi2014-dn-all-published/21642f2c1e-s4
- run:baldi2014-dn-all-published/21642f2c1e-s5
- E004-6-layer-dn-5-hidden-layers-of-300-under
- run:baldi2014-dn6-all-published/0e71ceec0f-s1
- run:baldi2014-dn6-all-published/0e71ceec0f-s2
- run:baldi2014-dn6-all-published/0e71ceec0f-s3
- run:baldi2014-dn6-all-published/0e71ceec0f-s4
- run:baldi2014-dn6-all-published/0e71ceec0f-s5
sources: ['arxiv:1402.4735']
created: '2026-12-11'
updated: '2026-12-21'
---

## Lesson
In the Baldi et al. (2014) protocol on HIGGS (4×300 tanh DN, SGD with momentum rising to 0.99, per-step
exponential lr decay, batch 100), stopping at epoch 200 leaves the effective step lr/(1−μ) at 0.092, far above its
1e-4 floor (reached near epoch 541), and costs about 0.018 AUC. Training to the published length under the
stopping semantics of the pylearn2 of 2014 (stop on the 200th MonitorBased stop signal: epochs 843-893 here)
reproduces Table 1's DN/complete within the pre-registered tolerance: five-seed test AUC 0.8836 ± 0.0019 against
0.885 ± 0.002 (E003). Establish a published training length from the stopping criterion as the library version of
the publication date executes it, and from the authors' own notes, not from the criterion's name or the current
library.

The diagnostic advice below (read the effective step at the stopping epoch; the probes that say a run is
noise-limited) generalizes this case and is untested outside this setting.

## When it applies (and when it does not)
- Symptom pattern (E001): the score plateaus or creeps up slowly, epoch-to-epoch validation noise is large, a
  two-checkpoint weight average beats the better checkpoint by a large margin (+0.0009 to +0.0025 val AUC at epoch
  200 over five seeds, against at most +0.00003 once annealed: beating both checkpoints alone does not separate the
  states; lesson `late-checkpoint-weight-average-probes-sgd-noise-floor`), and seeds' calibration offsets point in
  opposite directions; train and validation loss stay close (no overfitting). Together these say "still noisy",
  not "converged".
- Validated in this setting only (rigor review 2026-12-12): the HIGGS 4×300 tanh DN with SGD, momentum 0.99 and a
  per-step exponential lr decay at batch 100 (Baldi et al. 2014 protocol). Three confirmations, all from this one
  setting: seeds 1-2 on validation (E002), seeds 3-5 on validation, run after the decision that started E003, and
  E003's pre-registered five-seed test evaluation. Not promoted to global memory.
- The same rule on the 6-layer DN (5×300; E004, 2026-12-21; validation only, five seeds, not one of the confirmations
  above): stops at epochs 783-903, all after the lr floor at epoch 541. Val AUC rose +0.0181 ± 0.0015 from each run's
  epoch 200 to its stop (the 4×300 DN: +0.0177 ± 0.0014, E003). 99% of that came by epochs 492-541, and +0.00003 to
  +0.00015 from the floor to the stop. The epoch-200 shortfall is the same size at this depth.
- What this design does not separate: the lr decays with every step, so the longer run also brings the step to
  its floor; the step's fall and the extra epochs are confounded. A cooldown probe (a fast decay of the step from
  epoch 200) would separate them. Part of the epoch-200 shortfall was iterate noise (a 1-epoch weight EMA recovered
  35-47% of the eventual gain at epochs 201-205); the rest needed the step itself to fall.
- The size of the gain depends on the problem (the technique note `annealing-or-iterate-averaging-for-a-noisy-final-sgd-iterate`
  lists a case with none); the probe and the step reading say that a run is noise-limited, not how much training
  longer returns. Here noise-only extrapolations (+0.004 to +0.010) were 2-5 times below the observed gain.
- Not for a run that overfits (E009, 2026-12-13; validation, 2 seeds): a 5x512 SiLU MLP with AdamW at batch 1024
  and a cosine schedule, which anneals by construction, peaked at epochs 16-18 whether the schedule ran 40 or 120
  epochs, and 120 epochs lowered its final val AUC by 0.0177, because it memorizes the training rows (BCE of the
  final weights on 500k training rows 0.09-0.26 below validation, against 0.005 for this DN; E006,
  `analysis/q006_checkpoints.py`). The symptom pattern above includes train and validation loss staying close:
  check it before training longer.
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
- E003 (I001 final model; run:baldi2014-dn-all-200/e5ba492053-s3..s5 for epochs 1-200, then
  run:baldi2014-dn-all-published/21642f2c1e-s3..s5; seeds 1-2 from E002): five seeds stopped by the 2014 rule at
  epochs 843-893. Validation: 0.8831 ± 0.0018 at the stop, a paired gain of +0.0177 ± 0.0014 over each seed's own
  epoch-200 weights (paired t 27.7, df 4, p = 1.0e-5; every seed +0.0153 to +0.0189; seeds 3-5 alone +0.0173 ±
  0.0018). Test, pre-registered (2026-12-12, one evaluation of the five final checkpoints): 0.8836 ± 0.0019, 0.0014
  below 0.885 ± 0.002, consistent with it (Welch t −1.12, df 7.98, p = 0.29; 95% CI [−0.0042, +0.0015]) and
  equivalent within ±0.004 (90% CI [−0.00369, +0.00091]; a margin of 0.0003, which a published SD of 0.0025 or a
  selection bias of 0.0003 would remove). On test, seeds 1-2 went from 0.8634 / 0.8675 at epoch 200 (E001) to
  0.8810 / 0.8864 at the stop (descriptive, two seeds). Rigor review 2026-12-12: accept with caveats (E003,
  Analysis).
- The authors' README (l.10, card Ambiguities 2) states that the deep networks trained for about 1000 epochs
  because of a pylearn2 termination bug.
- E004 (validation part, 2026-12-21; run:baldi2014-dn6-all-published/0e71ceec0f-s1 to -s5; `analysis/e004_curves.py`,
  sections 1-3): the 6-layer DN under the same rule stopped at epochs 903 / 804 / 783 / 806 / 849. The rule replayed
  on each logged val objective gives the logged stop. Val AUC at the stop was 0.8893 ± 0.0013, against 0.8712 ± 0.0011
  at each run's own epoch 200 (live weights). Seeds 2-4 stopped before any 4×300 seed. At the floor they needed 134,
  137 and 160 more signals and signalled on 51%, 57% and 60% of the floor epochs; the 4×300 DN needed 129-154 and
  signalled on 38-51%.

## How to apply
- Compute lr/(1−μ) per epoch from the schedule (`src/higgs/schedules.py`) and mark the stopping epoch; a stop
  well before the step's floor is the first thing to rule out.
- Read the stopping criterion in the library source of the publication date (here pylearn2 commits of 2013-2014,
  stored under `literature_src/higgs-susy/_pylearn2/`), replay it on a logged validation curve
  (`src/higgs/stopping.py`, `replay()`), and implement it as a named rule (`train.early_stopping.rule:
  pylearn2_2014`).
- To test length without retraining, continue the short run from its last checkpoint into a new run directory
  (`train.init_from`), with weight EMAs logged to read the iterate noise as the step falls.
- Budget the published length before planning: here 843-893 epochs, 12.6-17.9 h per seed at batch 100 on the M5
  (epochs 1-200 in 2.8-4.25 h, the continuation in 9.8-13.6 h; the longer figures with two seeds in parallel),
  against 2.8 h for 200 epochs. For later work that keeps this schedule but is not a reproduction, 99% of the gain
  came by epochs 537-580. The 6-layer DN (5×300) stops at epochs 783-903, 14.2-14.3 h per seed alone, with 99% of its
  gain by epochs 492-541 (E004).

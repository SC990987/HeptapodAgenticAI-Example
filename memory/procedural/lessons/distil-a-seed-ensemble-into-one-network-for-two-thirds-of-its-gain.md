---
type: lesson
id: distil-a-seed-ensemble-into-one-network-for-two-thirds-of-its-gain
title: Distilling a seed ensemble of the BatchNorm MLP into one network keeps about
  two thirds of its val AUC gain at one network's inference cost, and the soft targets
  remove the late memorization
kind: strategy
status: supported
scope: [higgs, mlp, batchnorm, distillation, ensemble, weight-ema]
evidence: [E032-distil-e028-s-five-seed-ensemble-into-on, E031-five-seed-validation-ensemble-of-e028-a,
  E028-final-model-of-i003-i002-s-final-configu, 'script:analysis/q015_q016_rules.py',
  'script:analysis/e032_fit_gap.py', 'script:analysis/q015_q016_slices.py']
sources: ['arxiv:2006.14284']
created: '2026-12-19'
updated: '2026-12-19'
---

## Lesson
To get most of a seed ensemble's val AUC at one network's inference cost, train one network of the same recipe on the
ensemble's mean probability for each training row instead of the 0/1 label: on HIGGS it kept 64% of a five-seed
ensemble's gain. Do not train more seeds of the student to recover the rest: the students are near copies of one
function. The soft targets also remove the late-anneal memorization of the BatchNorm MLP, so the student's kept EMA is
at the end of the schedule.

## When it applies (and when it does not)
- Observed once (E032, three student seeds): teachers E028's five 5x512 BatchNorm SiLU MLPs at their kept 1-epoch EMA,
  targets their mean probability on the 10M training rows, student the teachers' recipe (AdamW lr 4e-3, decay 2e-2,
  batch 1024, cosine over 120 epochs), binary cross-entropy against the soft targets.
- Not tested: a student larger than one teacher, longer schedules, teachers of other architectures (E034's
  transformer), a mix of soft targets and labels, other data.
- It buys inference cost, not training cost: with the teachers' training counted, the student costs about six
  teachers' training and reads below the five-teacher ensemble. Use it when one network must be deployed or when the
  ensemble is the teacher anyway.

## Evidence
- E032 (rule written before the runs; supported, rule 1): kept 1-epoch EMA val AUC 0.900304 ± 0.000027 (n = 3) against
  E028's 0.898784 ± 0.000133 (n = 5), +0.001524 (pooled seed SD 0.000109); 0.000856 below E031's five-seed ensemble
  (0.90116), 0.640 of its gain (per student 0.628-0.651); paired DeLong per student against each E028 seed +0.00138 to
  +0.00177 (SE 0.00008). Training 1.04 times an E028 seed per student (`analysis/q015_q016_rules.py`).
- Uniform share: 0.49-0.76 of E031's gain (median 0.64) in each of 104 validation slices of more than 40,000 rows
  (b-tag counts, mass, jet-pT and lepton-pT deciles; `analysis/q015_q016_slices.py`).
- No memorization within the schedule (`analysis/e032_fit_gap.py`): EMA-1 peaks at epochs 119-120, final live weights
  0.90022-0.90027 against E028's 0.88108 ± 0.00054; fixed-weight gap (validation BCE minus training-row BCE, 0/1
  labels) +0.0103 at both the kept EMA and the final weights against E028's +0.0209 and +0.1267. The students sit
  about as close to the teachers on training rows as on validation rows (KL 0.00118 and 0.00135 nats): the shortfall
  is approximation error, not fit to the targets.
- Students are copies: rank correlation between two students 0.9988 (E028 seeds 0.986); three students averaged read
  0.90048, +0.00015 over the best student (exploratory).
- Consistent with arxiv:2006.14284 (paper card; `tab:selavgs`): plain distillation of an ensemble teacher raised mean
  accuracy over its binary tabular datasets from 82.85 to 83.89 against 84.40 for the teacher, about two thirds of
  the teacher's gain.

## How to apply
- Config key `train.distill` (`src/higgs/distill.py`; example `configs/modern/e032_distill.yaml`): `teachers` (run
  ids), `checkpoint: ema1_best`, `targets` (a cached `.npy` of the mean probability over the training rows, computed
  once under a lock by the first seed). Validation and test rows never pass through the teachers.
- Keep the EMA readouts on (`runtime.ema_keep_best: true` with BatchNorm statistics re-estimated); read the student at
  `ema1_best` like its teachers. The logged training loss has the targets' entropy as its floor (0.398 nats here) and
  is not comparable with a label-trained run's.

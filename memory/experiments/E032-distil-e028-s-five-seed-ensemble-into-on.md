---
type: experiment
id: E032-distil-e028-s-five-seed-ensemble-into-on
title: Distil E028's five-seed ensemble into one 5x512 network
status: planned
result: pending
hypothesis: One 5x512 network trained with E028's recipe on the mean training-row
  probability of E028's five seeds as its target reaches a val AUC at ema1_best at
  least 0.0005 above E028's 0.89878 ± 0.00013 at one network's inference cost; predicted
  +0.0008 to +0.0016, a third to two thirds of the five-seed ensemble's +0.00237 (E031)
stage: screening
baseline: E028-final-model-of-i003-i002-s-final-configu
runs: []
queue: null
sources: ['arxiv:2006.14284', 'arxiv:2509.14786', E031-five-seed-validation-ensemble-of-e028-a,
  E028-final-model-of-i003-i002-s-final-configu]
tags: [distillation, ensemble, transfer-hypothesis, research-2026-12-17]
date: '2026-12-17'
---

## Hypothesis and prediction
Written 2026-12-17, after E031 and before any distilled network exists.

E031 found that the mean score of E028's five seeds reads 0.90116 val AUC (DeLong SE 0.00042) against 0.89878 (seed SD
0.00013) for one seed, at five times the training and inference cost. Distillation trains one network to reproduce an ensemble's predictions. On
tabular data, plain distillation of an ensemble teacher raised the mean accuracy over the binary datasets of
arxiv:2006.14284 from 82.85 to 83.89, against 84.40 for the teacher (`tab:selavgs`), about two thirds of the teacher's
gain; in language-model pre-training a distilled model kept 83% of the ensemble's gain (arxiv:2509.14786, l.541). If
the seeds' disagreement is noise around a common function, a student trained on their mean probability sees less of it
and should land between one seed and the ensemble. The teachers' scores on the rows they were trained on are more
confident than on held-out rows (E028's networks memorize late in the schedule, issue I006), so the student may keep
less of the gain than on held-out data; the predicted range allows for that.

Rule. Three student seeds, each read at its kept 1-epoch EMA (ema1_best) like E028; gain = mean student val AUC minus
E028's 0.89878.
1. Gain >= 0.0005 and more than twice the pooled seed standard deviation of the students and E028's seeds: supported.
   The student becomes the candidate for the next final model (its own record and registered test evaluation), and
   TabM is planned only against the student at equal compute.
2. Gain < 0.0002: refuted. The ensemble stays the only route to E031's gain, and TabM is the next ensemble-type method.
3. Otherwise inconclusive.
Recorded as well: the students' val AUC against the five-seed ensemble's 0.90116 and the share of its gain they keep.

## Setup
Plan, before any code. Teachers: E028's five ema1_best checkpoints (BatchNorm statistics re-estimated, I005); their
mean probability on each of the 10M training rows is computed once, by five forward passes as a queue entry, and saved
beside the data. Validation and test rows are never passed to the teachers. Post hoc in E031, ensembles of the epoch-120
checkpoints read 0.90007-0.90054 on validation, nearly as high; the teachers stay at ema1_best, fitted less closely to
their training rows than at epoch 120. Student: `configs/modern/i003_final.yaml`
with binary cross-entropy against the teachers' mean probability instead of the 0/1 label (a new config key, off by
default), 120 epochs, seeds 1-3 (E028 used 4-8). Cost: about 4.5 h of training (E028 took 5,358-7,125 s per seed,
`summary.json`) plus the teacher pass. Code: about 50 lines with tests, by the ml-engineer.

## Results
<!-- Paste `labmind compare` output: effect size with uncertainty, cost. -->

## Analysis
<!-- Why it worked or failed; anomalies; whether the decision rule was met. -->

## Follow-ups

---
type: experiment
id: E032-distil-e028-s-five-seed-ensemble-into-on
title: Distil E028's five-seed ensemble into one 5x512 network
status: completed
result: supported
hypothesis: One 5x512 network trained with E028's recipe on the mean training-row
  probability of E028's five seeds as its target reaches a val AUC at ema1_best at
  least 0.0005 above E028's 0.89878 ± 0.00013 at one network's inference cost; predicted
  +0.0008 to +0.0016, a third to two thirds of the five-seed ensemble's +0.00237 (E031)
stage: screening
baseline: E028-final-model-of-i003-i002-s-final-configu
runs: [e032-distill/00eeef66c9-s1, e032-distill/00eeef66c9-s2, e032-distill/00eeef66c9-s3]
queue: queue/q015-e032-distill.yaml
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

Implementation (2026-12-18, before any run; by the ml-engineer). `src/higgs/distill.py` and the config key
`train.distill` (off by default; existing configs train bit-identically, checked on the CPU against the previous
code), config `configs/modern/e032_distill.yaml` (hash 00eeef66c9, run ids e032-distill/00eeef66c9-s1 to -s3), tests
`tests/test_distill.py`, queue `queue/q015-e032-distill.yaml` (about 4.6 h alone on the GPU). Seed 1 computes the
targets when their file is missing (`data/processed/distill/e028_ema1_best_mean.npy`, with a manifest of the teachers'
checkpoint hashes), under a lock; seeds 2 and 3 read it. The logged training loss is the cross-entropy against the
targets, whose floor is their entropy (0.398 nats on the first 262,144 training rows), so it is not comparable with
E028's. On those rows the teachers read 0.9092-0.9113 AUC against 0.8986-0.8989 on validation: the targets carry the
teachers' fit to their own training rows (issue I006). Reported as well, outside the rule (added 2026-12-18, before
any result, after issue I007 was opened): the val AUC on the 477,163 validation rows without a byte-identical training
row (`auc_nodup`), beside the val AUC on all rows, for the students and for E028's members.

## Results
Analyzed 2026-12-19. Queue q015 ran on MPS from 2026-12-18 20:44 to 2026-12-19 01:27 UTC (14:44-19:27 CST), the three
students one at a time, no resume, commit 3f3e5ff (dirty only in `memory/experiments/runs.jsonl`). Seed 1 computed the
targets first (81.8 s; sha256 de9d0457..., recorded in each run's summary.json `distill`); over the 10M training rows
the teachers' mean probability reads AUC 0.91264 (mean of the five teachers' own AUCs 0.91034) and entropy 0.398 nats.
Readout: the kept 1-epoch EMA, summary.json `ema.best.ema1` (MPS, at training) and the CPU readout of each `ema1_best`
checkpoint (`python -m higgs.evaluate <runs> --split val --checkpoint ema1_best --device cpu`, 2026-12-19), which
agree within 1.0e-9. Rule applied by `analysis/q015_q016_rules.py`.

| seed | run | kept EMA-1 val AUC (epoch) | final weights, epoch 120 | active s |
|---|---|---|---|---|
| 1 | `e032-distill/00eeef66c9-s1` | 0.900307 (119) | 0.90022 | 5,767 (with the 81.8 s teacher pass) |
| 2 | `e032-distill/00eeef66c9-s2` | 0.900329 (120) | 0.90027 | 5,612 |
| 3 | `e032-distill/00eeef66c9-s3` | 0.900274 (120) | 0.90023 | 5,585 |

Rule (fixed 2026-12-17): mean 0.900304 ± 0.000027 (SD, n = 3) against E028's 0.898784 ± 0.000133 (n = 5, the CPU files
of `i003-final/1732524321-s4` to `-s8`): gain **+0.001524**; pooled seed SD 0.000109, twice that 0.000219. Gain >=
0.0005 and > 2 x pooled SD: **rule 1, supported** (Welch t 24.7, df 4.5, p 5e-6; rigor review). The prediction
(+0.0008 to +0.0016) holds, near its top.
- Against E031's five-seed ensemble (0.90116): -0.000856 (students -0.000853, -0.000831, -0.000886); share of E031's
  gain kept **0.640** (0.642, 0.651, 0.628).
- Paired DeLong on the validation rows (`analysis/q015_q016_slices.py`, section 0; no seed variance in these tests):
  each student minus each E028 seed +0.00138 to +0.00177 (SE 0.00008, z 16.7-21.3); each student minus E031's mean
  -0.00083 to -0.00088 (SE 0.00004, z -20.2 to -21.5).
- Cost: training 5,585-5,767 s per student against 5,358-5,497 s for E028's seeds (seed 7, 7,125 s, wrote E023's
  diagnostics), about 1.04 times one E028 seed, 229,811-231,991 samples/s; inference one 5x512 network (1.06M
  multiply-adds per event, E031 five times that). At c = 1.04 the student clears the one-network bar by +0.00152 and
  is level with a two-seed E028 ensemble: each student minus each of the ten two-seed ensembles reads -0.00010 to
  +0.00019 (paired DeLong SE 0.00006; rigor review). Counted with its five teachers, the training is about 6 E028
  seeds, and at that cost the five-seed ensemble itself reads 0.00086 higher: the student's gain is in inference cost,
  not training cost.
- `auc_nodup` (Setup) is not reported: I007 was closed as wontfix on 2026-12-19 and its readouts were dropped
  (agenda, Decision log).

`labmind compare e032-distill i003-final` reads the live weights at their best epoch (I004), not the kept EMA-1 the rule
reads; E028's live best (0.8916) lies far below its kept EMA-1 because its live weights decline late (I006):

```
grp  config    experiment    n  states       best val_auc       test  epochs  time/run
A    00eeef66  e032-distill  3  completed:3  0.9003 ± 1.06e-05  -     120     1h34m
B    17325243  i003-final    5  completed:5  0.8916 ± 2.46e-04  -     120     1h36m
B vs A: val_auc diff -0.00868 (Welch p=1.43e-07)
```

Rigor review (2026-12-19): accept with caveats. Validation only, no test evaluation; three student seeds against
E028's five (Welch t 24.7, df 4.5, p 5e-6; paired DeLong per student and network z 16.7-21.3, without seed variance).
The targets come from E028's five networks at checkpoints chosen on these validation rows; no validation or test row
reached a teacher. A student trains in about 1.04 E028 runs, about 6 with its teachers, and at that cost the
five-network ensemble reads 0.00086 higher: the gain is in inference cost, one network at 1.06M multiply-adds per
event against 5.3M. It is level with a two-seed E028 ensemble and keeps about two thirds of E031's gain (0.63-0.65 by
student). It is the candidate under rule 1, not the highest val AUC; a test evaluation of it, or of any model
distilled from E028's networks, discloses that those networks' test AUCs were seen on 2026-12-17.

## Analysis
Scripts (CPU, three threads, validation rows and training rows [0, 500k) only): `analysis/e032_fit_gap.py`,
`analysis/q015_q016_slices.py`, `analysis/q015_q016_phi_permutation.py`.

1. No late decline. With the teachers' probabilities as targets, E028's recipe does not memorize within 120 epochs:
   the EMA-1 peaks at epochs 119-120 (drop 1.4e-06, 0 and 0), the live weights are best at epochs 115-120 and end at
   0.90022-0.90027, and the largest fall between two epochs is 0.00064-0.00072 (epochs 19-56). E028 on hard labels
   peaks at epochs 70-75 and its final weights end at 0.88108 ± 0.00054 (I006). The fixed-weight gap (validation BCE
   minus the BCE of training rows [0, 500k) against the 0/1 labels, evaluation mode): students +0.01025 ± 0.00006 at
   ema1_best and +0.01026 ± 0.00010 at the final weights, against E028's +0.02088 ± 0.00157 and +0.12673 ± 0.00434;
   training-minus-validation AUC +0.0056 against +0.0112 and +0.0532. The teachers' mean probability has a gap of
   +0.02033 (training rows 0.91230, validation 0.90116): the students did not take over their teachers' fit to the
   training rows.
2. How close the students come to their teachers: mean Bernoulli KL(teacher || student) 0.00118 nats on the training
   rows and 0.00135 on validation (teacher there: E031's mean), mean |logit difference| 0.117 and 0.122; an E028 seed
   at its kept EMA sits at 0.0043-0.0050 (validation) from the same ensemble of which it is a member. The student
   reproduces the ensemble about as well on rows it never saw as on its training rows, so the 0.00086 it leaves to
   E031 is approximation error of one 5x512 network, not overfitting to the targets.
3. The students are near copies of one function: rank correlation of two students' scores 0.9988, of a student and
   E031's mean 0.9982, against 0.986 between two E028 seeds. Averaging the three students reads 0.90048, +0.00015 over
   the best student (paired DeLong z 7.6) and 0.00068 below E031 (z -18.9), at three students' training: seeds of the
   student are no route to more AUC (exploratory, validation only).
4. Where the gain is: the students keep a similar share of E031's gain in every region (median 0.64, range 0.49-0.76
   over the 104 slices with more than 40,000 rows; b-tag counts, deciles of the seven masses, of jet 1's pT, of the
   jets' summed pT and of the lepton's pT). Like E031's, their gain over E028 is largest in the hardest events: no
   b-tagged jet +0.00343 (E031 +0.00529; 4,652 rows), the lowest m_bb decile +0.00264 (E031 +0.00397), the lowest
   decile of the jets' summed pT +0.00257 (+0.00355), and smallest among events with two b-tags (+0.00131 against
   +0.00216). Signal efficiency at background efficiency 0.001, 0.01, 0.1, 0.3 and 0.5, student s2 minus E028 s6 (the
   median seed): +0.0036, +0.0046, +0.0036, +0.0028, +0.0008 (E031: +0.0035, +0.0079, +0.0066, +0.0033, +0.0014). Brier
   0.12756 and BCE 0.39595 (E028 s6 0.12851 and 0.39858; E031 0.12701 and 0.39442).
5. Calibration: ECE 0.0026-0.0028 over 20 equal-count bins, logistic slope on the logit 1.016 (E031 1.020, E028's seeds
   0.977-0.987): the students inherit the averaged ensemble's slight underconfidence; no correction is needed for AUC.
6. The students rely less on the azimuthal angles than E028's networks: permuting the six angle columns across rows
   costs them 0.0915-0.0920 val AUC against 0.1030-0.1065 for E028's seeds (one permutation; issue I008 defines the
   readout). Not followed further.

Consequences under rule 1 (as written): the student becomes the candidate for the next final model (its own record
and registered test evaluation), and TabM was to be planned only against the student at equal compute; TabM has since
been refuted on its own rule (E040). For the user's priority of 2026-12-19 (the highest val AUC) the student is not the
best model on validation: E031's ensemble reads 0.00086 higher and E034's 10-epoch transformer check 0.00225 higher
(one seed, E034 Results, stage 1). The final-model choice therefore waits for E034's 40-epoch screen (agenda, Next up).

## Follow-ups
- Final model: chosen on validation after E034's screen, among E028, E031's ensemble, the student, the transformer and
  cross-architecture ensembles, then one registered test evaluation (agenda, Next up).
- A stronger teacher: the student kept 64% of a five-MLP ensemble's gain at one MLP's inference cost. Mixing the
  transformer checks with E031's mean read up to 0.90488 on validation (exploratory, E034 Analysis); distilling such a
  teacher into one network is a candidate once E034's screen is in.
- Not worth running: more student seeds (item 3).

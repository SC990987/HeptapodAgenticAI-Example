---
type: experiment
id: E006-modern-mlp-baseline-5x512-silu-adamw-cos
title: 'Modern MLP baseline: 5x512 SiLU, AdamW, cosine schedule, batch 1024, 40 epochs'
status: completed
result: refuted
hypothesis: A 5x512 SiLU MLP trained with AdamW (lr 2e-3, weight decay 1e-4), batch
  1024 and a cosine schedule over 40 epochs reaches the validation AUC of the 4-layer
  DN under the 2014 rule (E003, 0.8831 +- 0.0018) in about 20 minutes per seed instead
  of about 12.6 hours
stage: screening
baseline: E003-final-model-paper-protocol-dn-trained-to
runs: [modern-mlp-adamw/2e42d05b76-s1, modern-mlp-adamw/2e42d05b76-s2]
queue: queue/q006-modern-screen.yaml
sources: ['arxiv:1711.05101', batch-100-sgd-is-overhead-bound-on-apple-m5]
tags: [modern, screening, objective-2]
date: '2026-12-13'
---

## Hypothesis and prediction
The paper's DN needs about 12.6 h per seed to anneal under the 2014 rule (E003), because batch-100 SGD is
overhead-bound on this machine (lesson `batch-100-sgd-is-overhead-bound-on-apple-m5`) and its learning rate decays
per step over about 540 epochs. A modern recipe anneals by construction within its budget: AdamW with decoupled
weight decay (card `arxiv:1711.05101`), batch 1024 and a cosine schedule to 1e-5 over 40 epochs, on a wider SiLU
network (5x512, 1,065,985 parameters; `configs/modern/mlp_adamw.yaml`). It is the control of E007-E009.

Prediction: the 2-seed mean val AUC reaches the 4-layer DN under the 2014 rule (E003: 0.8831 ± 0.0018).

Decision rule: "matches the DN on validation" if the 2-seed mean val AUC is at least 0.8813 (E003's mean minus its
seed SD); "below the DN" otherwise. Report the active hours per seed beside E003's.

Metric and fidelity, common to the modern screen (E006-E010), fixed 2026-12-13 before any of its runs: the val AUC
of the final weights at the end of the cosine schedule (`train.select: final`, no selection over epochs), on the
full protocol data (train rows [0, 10M), the full 500k validation split), seeds 1 and 2 in every arm (the task's
minimum for a comparison). Screening: no test evaluation, and no claim against the paper from it; a winner is
confirmed with more seeds first. Why full data and not the 2.6M-row screen: at batch 1024 a 40-epoch run of 5x512
costs about 20 minutes (synthetic timing, 2026-12-13), and the 2.6M-row screen of `configs/screen/` keeps the
paper's slow schedule, which at 200 epochs ranks models before their learning rate has annealed (lesson
`reproduction-stopped-before-lr-anneal-falls-short`).

## Setup
- Config `configs/modern/mlp_adamw.yaml` (5x512 SiLU, torch init, AdamW lr 2e-3, betas 0.9/0.999, weight decay 1e-4
  on weight matrices only, cosine with 1 warm-up epoch to 1e-5, batch 1024, 40 epochs, no early stop), seeds 1-2,
  queue `queue/q006-modern-screen.yaml`.
- Runs `modern-mlp-adamw/2e42d05b76-s1`, `-s2`. One full-data epoch took 28.6 s with validation (run
  `calibrate/1a609792d6-s1`; 359k samples/s in training): about 19 min per seed.
- Reading the results: the registered metric is `eval/val.json` / `summary.final_val_auc` (the final weights),
  not `labmind compare`'s "best" column. A `stop_reason` of "early_stopping" at the last epoch is not an early
  stop: MonitorBased is deferred to `min_epochs`, which equals `max_epochs` here (lesson
  `deferred-early-stopping-countdown-stops-at-min-epochs`).

## Results
Analyzed 2026-12-13 (validation only; no test file exists for any q006 run, and none was read).

Runs (q006, 2026-12-13 09:00:30 to 19:51:55 CST, beside q007 in a second terminal throughout):
run:modern-mlp-adamw/2e42d05b76-s1 and -s2 for this record; the screen's other ten runs are in E007-E010. Commits
1a66618 (this record's runs and E007's lr 1e-3 seed 1) and c6e9b70 (the rest); `src/` and `configs/` are identical
in the two commits, and the only uncommitted files were memory files (`code.diff`, `meta.json`). All twelve runs
completed their `max_epochs` (the `stop_reason` "early_stopping" at the last epoch is the deferred MonitorBased
signal, not an early stop), with 0 resumes, one launch per `stdout.log`, no warning, error or traceback line, and no
non-finite loss or AUC.

Registered metric, the final weights (`eval/val.json`; `analysis/q006_rules.py`, which checks that each file is the
final checkpoint at `max_epochs` and that its AUC equals the AUC recomputed from `eval/val_scores.npz` and the last
logged evaluation). The peak column is the epoch with the highest val AUC, chosen on validation: information only.

| arm | record | run | final val AUC [DeLong 95% CI] | final val BCE | peak val AUC (epoch) | active h |
|---|---|---|---|---|---|---|
| control 5x512, lr 2e-3 | E006 | `modern-mlp-adamw/2e42d05b76-s1` | 0.86403 [0.8630, 0.8650] | 0.47264 | 0.87051 (16) | 0.44 |
| control 5x512, lr 2e-3 | E006 | `modern-mlp-adamw/2e42d05b76-s2` | 0.86494 [0.8640, 0.8659] | 0.47126 | 0.87169 (17) | 0.46 |
| lr 1e-3 | E007 | `modern-mlp-adamw-lr1e-3/f036f28c2c-s1` | 0.85966 [0.8586, 0.8607] | 0.50508 | 0.87231 (16) | 0.48 |
| lr 1e-3 | E007 | `modern-mlp-adamw-lr1e-3/f036f28c2c-s2` | 0.85912 [0.8581, 0.8601] | 0.50666 | 0.87134 (19) | 0.48 |
| lr 4e-3 | E007 | `modern-mlp-adamw-lr4e-3/b3b31322e2-s1` | 0.87129 [0.8703, 0.8722] | 0.45860 | 0.87237 (29) | 0.46 |
| lr 4e-3 | E007 | `modern-mlp-adamw-lr4e-3/b3b31322e2-s2` | 0.87105 [0.8701, 0.8720] | 0.45469 | 0.87228 (23) | 0.46 |
| 8x512 | E008 | `modern-mlp-adamw-8x512/313046bbf4-s1` | 0.50000 | 0.69132 | 0.85474 (3) | 0.77 |
| 8x512 | E008 | `modern-mlp-adamw-8x512/313046bbf4-s2` | 0.50000 | 0.69132 | 0.86210 (6) | 0.79 |
| 120 epochs | E009 | `modern-mlp-adamw-120ep/6f10c8bd25-s1` | 0.84723 [0.8462, 0.8483] | 0.57768 | 0.87056 (16) | 1.46 |
| 120 epochs | E009 | `modern-mlp-adamw-120ep/6f10c8bd25-s2` | 0.84634 [0.8453, 0.8474] | 0.59172 | 0.87155 (18) | 1.51 |
| 5x1024, lr 1e-3 | E010 | `modern-mlp-adamw-5x1024-lr1e-3/da618b206c-s1` | 0.84039 [0.8393, 0.8415] | 0.69370 | 0.87110 (11) | 1.78 |
| 5x1024, lr 1e-3 | E010 | `modern-mlp-adamw-5x1024-lr1e-3/da618b206c-s2` | 0.84109 [0.8400, 0.8422] | 0.67681 | 0.87076 (13) | 1.76 |

2-seed means of the final weights: control 0.86448 ± 0.00064; lr 1e-3 0.85939 ± 0.00038; lr 4e-3 0.87117 ± 0.00017;
8x512 0.50000 ± 0 (constant output, E008); 120 epochs 0.84679 ± 0.00063; 5x1024 0.84074 ± 0.00050.

**Rule (E006): below the DN.** The 2-seed mean val AUC of the final weights, 0.86448, is under the threshold 0.88129
(E003's five-seed mean 0.88307 minus its seed SD 0.00178). Effect against E003: −0.01859 (Welch t −20.3, df 4.9,
p 6.1e-6, 95% CI [−0.0210, −0.0162]). Even the in-training peaks (0.87051 / 0.87169, information only) are 0.0114
to 0.0126 below E003's mean. Cost: 0.44 / 0.46 active hours per seed beside q007 (40.1-41.4 s per epoch at 69-71% of
the solo 28.6 s calibration, so about 0.32 h alone), against E003's 12.59-17.87 h per seed (12.59 h for seed 5,
which ran alone).

Compute (`analysis/q006_curves.py`, section 6, added 2026-12-14; training FLOPs estimated as 6 × parameters ×
training samples, evaluation passes excluded): the control trains 1,065,985 parameters on 4.0e8 samples (40 epochs of
the 10M training rows), about 2.56e15 FLOPs; E003's DN trains 279,901 parameters for 843-893 epochs, 1.42e16 to
1.50e16 FLOPs per seed, 5.5-5.9 times more (mean 5.7). The 5x1024 arm (E010) used 0.68-0.72 and the 120-epoch arm
(E009) 0.51-0.54 of a DN seed's FLOPs, and both ended below the control, let alone the DN. Wall clock: about
0.31-0.32 h per control seed alone (an estimate: its active hours beside q007 times its throughput there as a share
of the solo calibration's), 1/39 to 1/40 of E003 seed 5's 12.59 h.

`labmind compare baldi2014-dn-all-published modern-mlp-adamw --baseline baldi2014-dn-all-published --also loss`
(differing keys trimmed). Its "best val_auc" column is each run's in-training peak, selected on validation, which
this record's registration excludes; for the DN it equals the final weights. Its "time/run" counts the DN's
continuation only (epochs 201 to the stop); with epochs 1-200, E003's seeds took 12.59-17.87 active hours:

```
grp  config    experiment                  n  best val_auc       val_loss @sel      test             epochs   time/run
A    21642f2c  baldi2014-dn-all-published  5  0.8831 ± 0.0018    0.4259 ± 0.0029    0.8836 ± 0.0019  843-893  12h51m
B    2e42d05b  modern-mlp-adamw            2  0.8711 ± 8.38e-04  0.4469 ± 9.63e-04  -                40       27m08s
B vs A: val_auc diff -0.01200 (Welch p=0.000167)
B vs A: val_loss @sel diff +0.02104 (Welch p=3.12e-05)
```

The same holds for the table and comparison figure that `labmind writeup` generates in
`reports/E006-modern-mlp-baseline-5x512-silu-adamw-cos/` (`tables/screening.*`, `figures/screening-comparison.*`):
their val_auc for E006 (0.8711 ± 0.0008) is the peak, not the registered 0.8645.

Diagnosis of the screen (all arms; scripts `analysis/q006_curves.py`, `analysis/q006_checkpoints.py`,
`analysis/q006_val_slices.py`, `analysis/q006_figures.py`; figures in
`reports/E006-modern-mlp-baseline-5x512-silu-adamw-cos/figures/`: `q006-val-auc-vs-active-hours`, `q006-overfitting`,
`q006-collapse-and-dead-units`, PNG and PDF). Provenance of the peak-weight scores: `eval/val@best.json` and
`eval/val@best_scores.npz` in the ten non-collapsed q006 runs (the 8x512 runs have none) were added after the runs,
on 2026-12-13 between 23:20:56 and 23:21:21 CST (the last run had ended at 19:51:55 CST), by `python -m
higgs.evaluate --split val --checkpoint best`: validation only. Logit statistics (sections 3-4 of
`q006_val_slices.py`) come from the checkpoints since 2026-12-14; the stored float32 scores clip at |logit| 16.12.

- Curves (`q006_curves.py`, section 1; val after each epoch, running train BCE = mean of each epoch's 2000-step
  records). Every non-collapsed run peaks early and then declines to its last epoch; the val BCE reaches its
  minimum within 0-6 epochs of the AUC peak (epochs 10-24) and rises after it:

  | run | peak val AUC (epoch; lr / peak lr) | min val BCE (epoch) | decline onset (lr / peak lr) | peak - final | running train BCE at peak / end |
  |---|---|---|---|---|---|
  | control s1 / s2 | 0.87051 (16; 0.68) / 0.87169 (17; 0.64) | 0.4467 (17) / 0.4451 (19) | 24 (0.36) / 24 (0.36) | 0.0065 / 0.0068 | 0.4291 / 0.3832; 0.4252 / 0.3817 |
  | lr 1e-3 s1 / s2 | 0.87231 (16; 0.68) / 0.87134 (19; 0.56) | 0.4439 (12) / 0.4463 (13) | 20 (0.52) / 20 (0.52) | 0.0127 / 0.0122 | 0.4190 / 0.3563; 0.4105 / 0.3573 |
  | lr 4e-3 s1 / s2 | 0.87237 (29; 0.19) / 0.87228 (23; 0.40) | 0.4449 (23) / 0.4445 (24) | 40 / 37 | 0.0011 / 0.0012 | 0.4167 / 0.4064; 0.4276 / 0.4070 |
  | 120 epochs s1 / s2 | 0.87056 (16; 0.96) / 0.87155 (18; 0.95) | 0.4476 (15) / 0.4450 (18) | 30 (0.86) / 27 (0.89) | 0.0233 / 0.0252 | 0.4329 / 0.3365; 0.4295 / 0.3355 |
  | 5x1024 s1 / s2 | 0.87110 (11; 0.85) / 0.87076 (13; 0.79) | 0.4457 (10) / 0.4464 (10) | 15 (0.72) / 15 (0.72) | 0.0307 / 0.0297 | 0.4269 / 0.2842; 0.4187 / 0.2848 |

  Onset: the first epoch after which the 3-epoch running mean of the val AUC stays more than 0.001 below its
  maximum. The 120-epoch arm peaks at the same epochs as the 40-epoch control (16-18) and starts to decline at
  epochs 27-30 with the learning rate still at 0.86-0.89 of its peak: the decline follows the number of passes over
  the data, not the anneal. Peak minus final on the same rows (paired DeLong, `q006_val_slices.py`, section 1):
  control +0.00648 ± 0.00022 / +0.00675 ± 0.00022, lr 1e-3 +0.01266 ± 0.00026 / +0.01222 ± 0.00023, lr 4e-3
  +0.00109 ± 0.00009 / +0.00124 ± 0.00014, 120 epochs +0.02334 ± 0.00036 / +0.02521 ± 0.00036, 5x1024
  +0.03072 ± 0.00038 / +0.02966 ± 0.00036.
- Overfitting at fixed weights (`q006_checkpoints.py`, sections 1 and 6; BCE and AUC of `best.pt` and `last.pt`
  on 500,000 training rows drawn once from [0, 10M) with seed 20261213, against the 500k validation rows). The
  fixed-weight training BCE at the end equals the logged running training BCE (control s1: 0.3830 against 0.3832),
  so logging and evaluation agree. Validation minus training BCE (and training minus validation AUC):

  | weights | control s1 / s2 | lr 1e-3 | lr 4e-3 | 120 epochs | 5x1024 |
  |---|---|---|---|---|---|
  | peak | +0.0237 / +0.0260 (AUC +0.015) | +0.0333 / +0.0437 | +0.0332 / +0.0221 | +0.0206 / +0.0209 | +0.0259 / +0.0390 |
  | final | +0.0896 / +0.0900 (AUC +0.043) | +0.1494 / +0.1495 (AUC +0.060) | +0.0521 / +0.0477 (AUC +0.023) | +0.2406 / +0.2562 (AUC +0.082 / +0.084) | +0.4106 / +0.3936 (AUC +0.110) |

  E003's DN at its stop, same training subset: +0.0045 / +0.0063 / +0.0045 / +0.0050 / +0.0048 (AUC +0.003 to
  +0.004), with training BCE 0.415-0.425, about the modern runs' training BCE at their peaks (0.404-0.427), where
  their validation BCE is 0.445-0.448 against the DN's 0.422-0.430. The modern networks generalize worse than the
  DN already at their peaks (gaps 0.021-0.044 against the DN's 0.0045-0.0063) and then memorize: final
  training-subset AUC 0.894-0.951 against validation 0.840-0.871. Neither the subset nor a difference between the
  splits explains the gap (the rigor review's checks, `analysis/q006_review_gap.py` and
  `analysis/q006_review_shift.py`): the control's final weights (seed 1) give training BCE 0.3823 / 0.3845 / 0.3843
  on 200k random / first / last training rows against 0.4723 on the first 200k validation rows (DN seed 5: 0.4206 /
  0.4221 / 0.4228 against 0.4268), and a gradient-boosted classifier cannot tell 500k training rows from the 500k
  validation rows (held-out AUC 0.5005, standard error 0.0008 under no difference, with or without the label as a
  feature; largest difference of a feature mean 0.005 training SDs).
- Overconfidence (`q006_checkpoints.py`, section 2; `q006_val_slices.py`, section 3; `analysis/q006_review_recalib.py`
  and `analysis/q006_review_recalib_iso.py`; every logit statistic from the checkpoints, 2026-12-14). The val BCE
  rises far more than the AUC falls. The logit SD on validation grows from 2.30-3.18 at the peaks to 3.71-16.08 at
  the final weights, but a few extreme logits drive it: the largest |logit| reaches 296-5,217 at the final weights
  (29-908 at the peaks; the DN's 13.5-14.4), while the robust spread (IQR / 1.349) grows from 2.03-2.36 at the peaks
  to 2.35-2.39 (lr 4e-3), 2.63-2.64 (control), 2.86-2.89 (lr 1e-3), 3.18 (120 epochs) and 3.91-3.95 (5x1024) at the
  final weights (DN 2.22-2.32). The share of |logit| > 5 grows from 0.04-0.07 to 0.07-0.27, the mean BCE of
  misclassified events from 1.27-1.38 to 1.41-2.54. Calibration slope (logistic fit of the label on the logit; 1 is
  calibrated): DN 0.981-0.988 (ECE 0.0025-0.0048); modern peaks 0.867-1.004 (ECE 0.008-0.020); modern finals 0.816 /
  0.838 (lr 4e-3), 0.724 / 0.732 (control), 0.603 / 0.602 (lr 1e-3), 0.480 / 0.464 (120 epochs), 0.333 / 0.347
  (5x1024). The first version of this record gave 0.84 / 0.85, 0.73 / 0.73, 0.61 / 0.61, 0.50 / 0.49 and 0.35 /
  0.36 for the finals, from the logits of the float32 stored scores, which clip at ±16.12 (0.17-3.15% of the
  validation rows lie beyond the clip at the final weights). How much of the peak-to-final BCE rise is
  miscalibration (recalibrated in-sample on validation, so an upper bound on what recalibration removes): for seed 1
  of each arm the best monotone (isotonic) recalibration removes 55-80% of the rise and a linear rescaling a + b z
  23-72% (control 50%, lr 1e-3 53%, lr 4e-3 23%, 120 epochs 57%, 5x1024 72%); for seed 2, 52-79% and 25-71%. What
  survives isotonic recalibration (seed 1: control +0.0114, lr 1e-3 +0.0222, lr 4e-3 +0.0024, 120 epochs +0.0384,
  5x1024 +0.0489) is lost ranking, in line with the AUC decline. The 5x1024 runs end with val BCE 0.694 and 0.677,
  about that of a constant prediction at the training base rate (0.6913).
- Weights and units (`q006_checkpoints.py`, sections 3 and 4). torch's default init gives a 512x512 weight matrix a
  Frobenius norm of about 13.1 (sqrt(512/3)); at the final weights the hidden matrices of the control reach 68-397
  (root sum of squares over all matrices 636-644; 549-555 at the peak), those of the 120-epoch run up to 726. The
  decoupled weight decay (1e-4) cannot hold them: its cumulative shrink over the run, exp(−wd Σ lr_t), is 0.962 for
  the control (`q006_curves.py`, section 4). The activations grow through depth (median |pre-activation| per hidden
  layer, control s1 final: 0.7, 14, 109, 573, 951) and most units of the last hidden layer are dead (largest
  pre-activation over the first 20,000 validation rows below −10, so output and gradient vanish): 94-97% at the final
  weights of the control, lr 4e-3, 120-epoch and 5x1024 runs (96-100% at their peaks), 58-60% at lr 1e-3 (65-68% at
  its peaks). The dead shares do not grow from peak to final weights, so the late decline is not caused by units dying
  late. In the 8x512 runs the cascade reaches 100% of a layer and the output becomes constant (E008).
- Where the models fail against the DN (`q006_val_slices.py`, section 2; the DN as the mean of E003's five seeds,
  the best modern arm, lr 4e-3, as the mean of its two). The DN leads in every decile of all 13 continuous inputs,
  by +0.0079 to +0.0187 val AUC at the modern final weights (median +0.0120; +0.0068 to +0.0177 at the peaks), and
  for 0, 1 and 2 jets with a nonzero b-tag (+0.0178 / +0.0157 / +0.0112; 4,652 / 96,197 / 399,151 events, none
  has more). The lead is largest in the mass tails
  (m_jj decile 10 +0.0187, m_jjj decile 10 +0.0183, m_wbb decile 1 +0.0181, m_bb deciles 10 and 1 +0.0178 and
  +0.0177) and smallest mid-range (m_jj decile 4 +0.0079, m_wwbb decile 4 +0.0087); it grows where the DN's own bin
  AUC is low (rank correlation −0.48). The late decline is also spread over every region (control: +0.0041 to
  +0.0124 within deciles, median +0.0065; 120 epochs: +0.0153 to +0.0377), with a somewhat larger BCE rise in the
  8.1% of events with an input above its 99th percentile (control +0.038 per event against +0.023 elsewhere;
  120 epochs +0.165 against +0.118) but no larger AUC loss there.
- Error overlap and ensembles (`q006_val_slices.py`, section 4; `labmind ensemble ... --split val`, exploratory, not
  a decision). lr 4e-3 against the DN seed whose val AUC equals the five-seed mean (s5): rank (Spearman) correlation
  of the logits 0.938 / 0.937 (DN pairs 0.970-0.978; the two lr 4e-3 seeds 0.933). The Pearson correlation of the
  unclipped logits, 0.30 / 0.27 (DN pairs 0.972-0.979; the two lr 4e-3 seeds 0.33), follows a few logits in the
  thousands and does not measure agreement; the 0.914 / 0.918 and 0.898 first reported here came from the stored
  scores' logits, clipped at ±16.12. Error rates 0.214 against 0.203, both wrong on 0.156-0.157;
  the DN is right on 26.6-26.9% of the modern errors, the modern network on 22.4-22.8% of the DN's. Score averages:
  lr 4e-3 s1 + DN s5 0.88328, DN s5 + 0.00020 ± 0.00012 (p 0.12); lr 4e-3 s1 + s2 + DN s5 0.88358, + 0.00049 ±
  0.00014; a second DN seed adds more (DN s4 + s5 0.88526, + 0.00217 ± 0.00008). The two lr 4e-3 seeds together give
  0.87765, + 0.00636 ± 0.00013 over the better one (peak weights 0.87761): large disagreement between the seeds'
  predictions (their AUCs differ by only 0.0002), still 0.0054 below the DN's mean.
- Compute against AUC (`q006_curves.py`, section 6; figure `q006-val-auc-vs-active-hours`; active hours as run,
  q006 beside q007 and E003's seeds 1-4 in parallel pairs): the 5x512 arms reach their peaks (0.87051-0.87237) after
  0.16-0.34 active hours, the 5x1024 arm after 0.50-0.58 h, and lose AUC after; the DN first reaches 0.87051 after
  3.06-5.32 h (epochs 217-251) and 0.87237 after 3.29-5.61 h (epochs 229-272), and ends at 0.88072-0.88574 after
  12.59-17.87 h. q007's 6-layer DN (E004) seed 1, still running, had val AUC 0.87059 at epoch 196 when q006 ended
  and 0.88834 at epoch 415 (2026-12-14 05:43 UTC; highest so far 0.88869 at epoch 414): validation only,
  information; E004's rule decides.

## Analysis
The rule's outcome is "below the DN": the modern recipe as configured does not reach the 4-layer DN on validation,
at the final weights or at its peak. Its speed is real (peaks after 0.16-0.58 active hours; the DN needs 3.1-5.6 h
to reach the same AUC and 12.6-17.9 h to its stop), but the networks stop generalizing early: the validation BCE
turns up after epochs 10-24 while the training BCE keeps falling, and the final weights of every arm except lr 4e-3
and the collapsed 8x512 lose 0.006-0.031 val AUC from their peaks.

How far the comparison reaches. It is not symmetric: the DN's checkpoint comes from a stopping rule driven by
validation (the 2014 rule counts stop signals on the validation objective), while the modern final weights involve no
selection. That bias favours the DN only slightly (E003: test 0.8836 against validation 0.8831), and the conclusion is
robust to it: even the control's peaks, selected on validation, are 0.0114-0.0126 below the DN. The reference is the
DN with 4 hidden layers (paper 0.885; card `arxiv:1402.4735`, Table 1), not the paper's best network (0.893 with 5
hidden layers, Suppl. Table 3), which is the conservative choice for a "below" claim. In compute, this recipe, at
about 1/6 of the DN's training FLOPs and 1/40 of its wall clock, ends 0.0186 below on validation (2 against 5 seeds);
spending more of the DN's budget on width or epochs (E009, E010: 0.51-0.72 of its FLOPs) lowered it further.
Optimizer, batch size, width, activation, initialization, L2 and epochs all differ at once, so the result says nothing
about tuned or regularized modern MLPs.

The diagnosis rules out the cheap explanations. The data loader, splits and evaluation are the ones that
reproduced Table 1 (E003); the twelve runs are healthy (no resumes, no non-finite values); the fixed-weight
training BCE reproduces the logged one and is the same on random, first and last training rows; a classifier cannot
tell training rows from validation rows; the DN measured the same way has a gap of 0.005. What is left is
memorization by over-parameterized, unregularized networks: 1.07-4.23M parameters, no dropout, a weight decay whose
whole-run effect is a 2-11% shrink, and hidden weight matrices that end at 5-30 times their initial norm in the
control (up to 56 times after 120 epochs). Longer training and
more width memorize more (E009, E010); a larger learning rate memorizes less within 40 epochs (E007, which cannot tell
less from later). Overconfidence is a large part of the BCE rise, not all of it: recalibrated in-sample on validation,
a monotone map removes 55-80% of the peak-to-final rise and a linear rescaling of the logit 23-72% (seed 1 of each
arm; 52-79% and 25-71% for seed 2); the rest, +0.0024 (lr 4e-3) to +0.0489 (5x1024) after isotonic recalibration
(seed 1), is lost ranking, as the AUC decline shows.

Anomalies: (1) the 8x512 runs collapsed to a constant output (E008); (2) dead units fill the last hidden layer of
every 5-layer arm (94-97% at the final weights; 58-60% for 5x512 at lr 1e-3), a sign of unnormalized activation
growth under AdamW whose effect on the peak AUC is untested; (3) the two seeds of an arm agree less than two DN
seeds (rank correlation of their logits 0.78-0.93 at the final weights and 0.938-0.945 at the peaks, against
0.970-0.978 for the ten DN pairs; `q006_val_slices.py`, section 4), so seed ensembles gain much more here (+0.0064
for lr 4e-3) than for the DN (+0.0006 to +0.0022).

Not tested by this screen: a stronger regularizer (weight decay, dropout), normalization, smaller batches, early
stopping. Every number above is validation; no claim against the paper follows from it.

## Follow-ups
- Recommended issue (for the lead): the late-training degradation, i.e. memorization of the training rows by the
  modern MLPs, with the val BCE of the final weights (`loss`, min) as its metric; the evidence is in this record.
  A second, narrower issue or lesson: dead units and the 8x512 collapse (E008).
- The next modern batch starts from lr 4e-3 (E007) and tests regularization and normalization against it, decided
  on the final weights and on the issue metric.

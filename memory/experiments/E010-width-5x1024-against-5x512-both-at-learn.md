---
type: experiment
id: E010-width-5x1024-against-5x512-both-at-learn
title: 'Width: 5x1024 against 5x512, both at learning rate 1e-3 (modern MLP, 40 epochs)'
status: completed
result: refuted
hypothesis: Doubling the width of the modern MLP at 5 hidden layers (512 to 1024,
  learning rate 1e-3 in both) raises the 2-seed mean val AUC by more than 0.002
stage: screening
baseline: E007-learning-rate-1e-3-and-4e-3-against-2e-3
runs: [modern-mlp-adamw-5x1024-lr1e-3/da618b206c-s1, modern-mlp-adamw-5x1024-lr1e-3/da618b206c-s2]
queue: queue/q006-modern-screen.yaml
sources: ['arxiv:1402.4735']
tags: [modern, screening, width]
date: '2026-12-13'
---

## Hypothesis and prediction
The paper found that width did little for a shallow network (card `arxiv:1402.4735`, Claims); for a deep network
under modern training the effect is unknown. Wider networks often train best at a lower learning rate, so this arm
runs at 1e-3 and is compared with E007's 1e-3 arm, which differs from it only in width.

Prediction: 5x1024 beats 5x512 at the same learning rate by more than 0.002.

Decision rule: supported if the 2-seed mean val AUC exceeds that of E007's 1e-3 arm by more than 0.002 and both
seeds exceed both of that arm's; refuted if the mean gain is below 0.0005; inconclusive otherwise. Report the cost
(4,229,121 parameters, about 3.6 times E006's time per epoch in the synthetic timing).

Metric and fidelity, common to the modern screen (E006-E010), fixed 2026-12-13 before any of its runs: the val AUC
of the final weights at the end of the cosine schedule (`train.select: final`, no selection over epochs), on the
full protocol data (train rows [0, 10M), the full 500k validation split), seeds 1 and 2 in every arm (the task's
minimum for a comparison). Screening: no test evaluation, and no claim against the paper from it; a winner is
confirmed with more seeds first. Why full data and not the 2.6M-row screen: at batch 1024 a 40-epoch run of 5x512
costs about 20 minutes (synthetic timing, 2026-12-13), and the 2.6M-row screen of `configs/screen/` keeps the
paper's slow schedule, which at 200 epochs ranks models before their learning rate has annealed (lesson
`reproduction-stopped-before-lr-anneal-falls-short`).

## Setup
- Config `configs/modern/mlp_adamw_5x1024_lr1e-3.yaml`: E007's 1e-3 arm with `model.widths` of five 1024s, nothing
  else changed; seeds 1-2, queue `queue/q006-modern-screen.yaml`.
- Runs `modern-mlp-adamw-5x1024-lr1e-3/da618b206c-s1`, `-s2`. One full-data epoch took 109.5 s with validation
  (run `calibrate/fd66f6dfbd-s1`), 3.83 times E006's (the synthetic timing gave 3.6): about 73 min per seed.
  Reading: as E006, Setup.

## Results
Analyzed 2026-12-13 (validation only; no test file exists for these runs). Run health and provenance: E006, Results.
Registered metric, the final weights (`eval/val.json`; `analysis/q006_rules.py`); the peak is chosen on validation,
information only.

| width (lr 1e-3) | run | final val AUC [DeLong 95% CI] | final val BCE | peak val AUC (epoch) | active h |
|---|---|---|---|---|---|
| 5x512 (E007) | `modern-mlp-adamw-lr1e-3/f036f28c2c-s1` | 0.85966 [0.8586, 0.8607] | 0.50508 | 0.87231 (16) | 0.48 |
| 5x512 (E007) | `modern-mlp-adamw-lr1e-3/f036f28c2c-s2` | 0.85912 [0.8581, 0.8601] | 0.50666 | 0.87134 (19) | 0.48 |
| 5x1024 | `modern-mlp-adamw-5x1024-lr1e-3/da618b206c-s1` | 0.84039 [0.8393, 0.8415] | 0.69370 | 0.87110 (11) | 1.78 |
| 5x1024 | `modern-mlp-adamw-5x1024-lr1e-3/da618b206c-s2` | 0.84109 [0.8400, 0.8422] | 0.67681 | 0.87076 (13) | 1.76 |

**Rule: refuted.** Mean gain −0.01865 against E007's 1e-3 arm (0.84074 ± 0.00050 against 0.85939 ± 0.00038; Welch
t −42.0, df 1.9, p 0.00085, 95% CI [−0.0207, −0.0166]; paired DeLong −0.01927 ± 0.00045 for seed 1 and −0.01803 ±
0.00044 for seed 2), below 0.0005. Cost: 1.78 / 1.76 active hours per seed beside q007 (160.0 / 157.9 s per epoch),
3.7 times the 5x512 arm's 0.48 h (42.8 / 42.6 s per epoch; `analysis/q006_curves.py`, section 5); 4,229,121
parameters against 1,065,985.

`labmind compare modern-mlp-adamw-lr1e-3 modern-mlp-adamw-5x1024-lr1e-3 --baseline modern-mlp-adamw-lr1e-3 --also
loss` (its "best val_auc" is the in-training peak, selected on validation; not the registered metric):

```
grp  config    experiment                    n  best val_auc       val_loss @sel    time/run
A    f036f28c  modern-mlp-adamw-lr1e-3       2  0.8718 ± 6.89e-04  0.4462 ± 0.0013  28m39s
B    da618b20  modern-mlp-adamw-5x1024-lr1e  2  0.8709 ± 2.45e-04  0.4474 ± 0.0013  1h46m
B vs A: val_auc diff -0.00090 (Welch p=0.294)
B vs A: val_loss @sel diff +0.00123 (Welch p=0.453)
```

What the width changed (scripts and figures as in E006, Results):
- An earlier, slightly lower peak: epochs 11 / 13 (lr 0.85 / 0.79 of peak) against 16 / 19, with the val BCE minimum
  at epoch 10 in both runs (0.4457 / 0.4464); the decline starts at epoch 15 (lr 0.72 of peak) against 20, and is the
  fastest of the screen: −0.79e-3 / −0.43e-3 val AUC per epoch over epochs 11-20 and −1.58e-3 / −1.55e-3 over 21-30
  (`q006_curves.py`, sections 1-2). Peak minus final on the same rows: +0.03072 ± 0.00038 / +0.02966 ± 0.00036
  (`q006_val_slices.py`, section 1).
- The strongest memorization of the screen: at the final weights the BCE on the fixed 500k training subset is
  0.2831 / 0.2832 against 0.6937 / 0.6768 on validation (gap 0.4106 / 0.3936); training AUC 0.9505 / 0.9506 against
  0.8404 / 0.8411 (`q006_checkpoints.py`, section 1). The final validation BCE is about that of a constant prediction
  at the base rate (0.6913), with the AUC still at 0.84: the ranking survives, the probabilities do not (calibration
  slope from the checkpoint logits 0.333 / 0.347, first reported as 0.35 / 0.36 from logits clipped at ±16.12; ECE
  0.098 / 0.098; share of |logit| > 5 0.274 / 0.264; `q006_val_slices.py`, section 3, `q006_checkpoints.py`,
  section 2). The logits spread in the bulk as well as in the tail: robust spread (IQR / 1.349) 2.15 / 2.29 at the
  peaks and 3.95 / 3.91 at the final weights, the largest of the screen; largest |logit| 54 / 48 at the peaks and
  1,821 / 5,217 at the final weights (`q006_checkpoints.py`, section 2). Most of the val BCE rise from peak to final
  weights (+0.2472 / +0.2284) is miscalibration, not all: recalibrated in-sample on validation (an upper bound), the
  best monotone map removes 80% / 79% of it and a linear a + b z 72% / 71%; the +0.0489 / +0.0471 that survives
  isotonic recalibration is lost ranking (`analysis/q006_review_recalib_iso.py`, `analysis/q006_review_recalib.py`,
  seeds 1 / 2).
- More dead units than the 5x512 at the same learning rate: 0 / 0 / 4-5 / 20-21 / 94% per hidden layer at the final
  weights, against 0 / 0 / 0 / 0 / 58-60% (`q006_checkpoints.py`, section 4).
- Everywhere in the input space: +0.0170 to +0.0423 peak-to-final within the deciles of the 13 continuous inputs
  (median +0.0307); the 8.1% of events with an input above its 99th percentile lose +0.0247 against +0.0309 elsewhere
  (`q006_val_slices.py`, section 2). Its final scores agree least with the DN of any arm: rank (Spearman)
  correlation of the logits with DN seed 5 0.838 / 0.840, against 0.862-0.938 for the other arms' final weights and
  0.936-0.946 for every arm's peak (`q006_val_slices.py`, section 4, logits recomputed from the checkpoints on
  2026-12-14). The Pearson correlation of the unclipped logits (0.53 / 0.37 for this arm) follows a few extreme logits
  and does not measure agreement; the 0.794 first reported here came from logits clipped at ±16.12.

## Analysis
The rule's outcome is "refuted": doubling the width at learning rate 1e-3 lowered the final val AUC by 0.0186 and did
not raise the peak (−0.0009, Welch p 0.29, information only). With no regularization the extra capacity goes into
memorizing the training rows, which the data support: at the final weights the training AUC is 0.9505 / 0.9506
against 0.8404 / 0.8411 on validation (`q006_checkpoints.py`, section 1). The wider network reaches its best
validation AUC earlier, then fits the training subset to a BCE of 0.283 while its validation BCE climbs to that of a
constant.

The comparison has a lean. Its baseline, 5x512 at 1e-3, is the learning rate of E007's bracket that overfits most
(it loses 0.0122-0.0127 val AUC from peak to final weights, against 0.0011-0.0012 at 4e-3), which magnifies a width
penalty that works through overfitting; width at 2e-3 or 4e-3, or with a regularizer, is untested. The paper's finding that width did little for
shallow networks (card `arxiv:1402.4735`) is not tested by this arm either. What this screen shows is no sign that
capacity limits the modern network (two seeds at one learning rate: an absence of evidence, not evidence of absence).
It costs 3.7 times the time per epoch.

## Follow-ups
- Width is worth retesting only with a regularizer that holds the generalization gap down (E006, Follow-ups).

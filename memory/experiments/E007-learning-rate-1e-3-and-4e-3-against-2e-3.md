---
type: experiment
id: E007-learning-rate-1e-3-and-4e-3-against-2e-3
title: Learning rate 1e-3 and 4e-3 against 2e-3 for the modern MLP (5x512, 40 epochs)
status: completed
result: refuted
hypothesis: 'The modern MLP''s learning rate 2e-3 lies within a factor of 2 of the
  best: neither 1e-3 nor 4e-3 beats it by more than 0.001 in 2-seed mean val AUC with
  both seeds above both of E006''s'
stage: screening
baseline: E006-modern-mlp-baseline-5x512-silu-adamw-cos
runs: [modern-mlp-adamw-lr1e-3/f036f28c2c-s1, modern-mlp-adamw-lr1e-3/f036f28c2c-s2,
  modern-mlp-adamw-lr4e-3/b3b31322e2-s1, modern-mlp-adamw-lr4e-3/b3b31322e2-s2]
queue: queue/q006-modern-screen.yaml
sources: ['arxiv:1711.05101']
tags: [modern, screening, learning-rate]
date: '2026-12-13'
---

## Hypothesis and prediction
E006's learning rate (2e-3) was set by hand, not tuned. Every other arm of the screen uses it (E008, E009) or the
1e-3 arm (E010), so a bracket by a factor of 2 on each side tells whether they run near the optimum.

Prediction: neither 1e-3 nor 4e-3 beats 2e-3.

Decision rule: an arm beats 2e-3 if its 2-seed mean val AUC exceeds E006's by more than 0.001 and both its seeds
exceed both of E006's. Supported if neither arm beats 2e-3; refuted if one does. Whatever the outcome, the learning
rate with the highest 2-seed mean is carried into the next batch.

Metric and fidelity, common to the modern screen (E006-E010), fixed 2026-12-13 before any of its runs: the val AUC
of the final weights at the end of the cosine schedule (`train.select: final`, no selection over epochs), on the
full protocol data (train rows [0, 10M), the full 500k validation split), seeds 1 and 2 in every arm (the task's
minimum for a comparison). Screening: no test evaluation, and no claim against the paper from it; a winner is
confirmed with more seeds first. Why full data and not the 2.6M-row screen: at batch 1024 a 40-epoch run of 5x512
costs about 20 minutes (synthetic timing, 2026-12-13), and the 2.6M-row screen of `configs/screen/` keeps the
paper's slow schedule, which at 200 epochs ranks models before their learning rate has annealed (lesson
`reproduction-stopped-before-lr-anneal-falls-short`).

## Setup
- Configs `configs/modern/mlp_adamw_lr1e-3.yaml` and `configs/modern/mlp_adamw_lr4e-3.yaml`: E006 with `optim.lr`
  1e-3 and 4e-3, nothing else changed; seeds 1-2 each, queue `queue/q006-modern-screen.yaml`.
- Runs `modern-mlp-adamw-lr1e-3/f036f28c2c-s1`, `-s2` and `modern-mlp-adamw-lr4e-3/b3b31322e2-s1`, `-s2`; about
  19 min per seed, as E006. Reading: as E006, Setup.

## Results
Analyzed 2026-12-13 (validation only; no test file exists for these runs). Run health, provenance and the shared
diagnosis of the screen: E006, Results. Registered metric, the final weights (`eval/val.json`;
`analysis/q006_rules.py`); the peak is chosen on validation, information only.

| lr | run | final val AUC [DeLong 95% CI] | final val BCE | peak val AUC (epoch) | active h |
|---|---|---|---|---|---|
| 2e-3 (E006) | `modern-mlp-adamw/2e42d05b76-s1` | 0.86403 [0.8630, 0.8650] | 0.47264 | 0.87051 (16) | 0.44 |
| 2e-3 (E006) | `modern-mlp-adamw/2e42d05b76-s2` | 0.86494 [0.8640, 0.8659] | 0.47126 | 0.87169 (17) | 0.46 |
| 1e-3 | `modern-mlp-adamw-lr1e-3/f036f28c2c-s1` | 0.85966 [0.8586, 0.8607] | 0.50508 | 0.87231 (16) | 0.48 |
| 1e-3 | `modern-mlp-adamw-lr1e-3/f036f28c2c-s2` | 0.85912 [0.8581, 0.8601] | 0.50666 | 0.87134 (19) | 0.48 |
| 4e-3 | `modern-mlp-adamw-lr4e-3/b3b31322e2-s1` | 0.87129 [0.8703, 0.8722] | 0.45860 | 0.87237 (29) | 0.46 |
| 4e-3 | `modern-mlp-adamw-lr4e-3/b3b31322e2-s2` | 0.87105 [0.8701, 0.8720] | 0.45469 | 0.87228 (23) | 0.46 |

2-seed means of the final weights: 2e-3 0.86448 ± 0.00064, 1e-3 0.85939 ± 0.00038, 4e-3 0.87117 ± 0.00017.

**Rule: refuted.** The 4e-3 arm beats 2e-3: its mean exceeds E006's by +0.00668 (Welch t 14.2, df 1.1, p 0.032, 95%
CI [+0.0022, +0.0112]; paired DeLong on the same validation rows +0.00726 ± 0.00031 for seed 1 and +0.00611 ± 0.00030
for seed 2), more than 0.001, and both its seeds (0.87129, 0.87105) exceed both of E006's (0.86403, 0.86494). The
1e-3 arm does not: −0.00509 (Welch t −9.6, df 1.6, p 0.020, 95% CI [−0.0080, −0.0022]; paired −0.00437 ± 0.00036 and
−0.00582 ± 0.00036). Carried into the next batch, as registered: lr 4e-3, the highest 2-seed mean. Cost: unchanged
by the lr (0.46-0.48 active hours per seed beside q007; 40.9-42.8 s per epoch, `analysis/q006_curves.py`, section 5).

`labmind compare modern-mlp-adamw modern-mlp-adamw-lr1e-3 modern-mlp-adamw-lr4e-3 --baseline modern-mlp-adamw
--also loss` (differing keys trimmed). Its "best val_auc" is each run's in-training peak, selected on validation, not
the registered metric: on the peaks the three learning rates do not differ.

```
grp  config    experiment               n  best val_auc       val_loss @sel      time/run  optim.lr
A    2e42d05b  modern-mlp-adamw         2  0.8711 ± 8.38e-04  0.4469 ± 9.63e-04  27m08s    0.002
B    f036f28c  modern-mlp-adamw-lr1e-3  2  0.8718 ± 6.89e-04  0.4462 ± 0.0013    28m39s    0.001
C    b3b31322  modern-mlp-adamw-lr4e-3  2  0.8723 ± 6.41e-05  0.4462 ± 0.0011    27m40s    0.004
B vs A: val_auc diff +0.00073 (Welch p=0.445)
B vs A: val_loss @sel diff -0.00074 (Welch p=0.598)
C vs A: val_auc diff +0.00123 (Welch p=0.284)
C vs A: val_loss @sel diff -0.00079 (Welch p=0.528)
```

What differs between the learning rates (scripts and figures as in E006, Results):
- The late decline, not the peak. Peak minus final on the same rows (paired DeLong, `q006_val_slices.py`):
  1e-3 +0.01266 ± 0.00026 / +0.01222 ± 0.00023, 2e-3 +0.00648 ± 0.00022 / +0.00675 ± 0.00022, 4e-3 +0.00109 ±
  0.00009 / +0.00124 ± 0.00014. The 4e-3 runs peak later (epochs 29 and 23, against 16-19) and stay flat to the end:
  over the last quarter of the schedule (mean lr 0.05 of peak) the val AUC changes by −0.08e-3 and −0.11e-3 per epoch,
  against −0.24e-3 / −0.28e-3 at 2e-3 and −0.45e-3 / −0.46e-3 at 1e-3 (`q006_curves.py`, section 2).
- Memorization runs in the reverse order of the lr. At the final weights, BCE on the fixed 500k training subset is
  0.3557 / 0.3572 (1e-3), 0.3830 / 0.3813 (2e-3) and 0.4065 / 0.4070 (4e-3); the validation-minus-training gap
  0.1494 / 0.1495, 0.0896 / 0.0900 and 0.0521 / 0.0477 (`q006_checkpoints.py`, section 1). Calibration slopes of
  the final weights, from the checkpoint logits, 0.603 / 0.602, 0.724 / 0.732 and 0.816 / 0.838 (`q006_val_slices.py`,
  section 3; the 0.61 / 0.61, 0.73 / 0.73 and 0.84 / 0.85 first reported here came from the stored scores' logits,
  clipped at ±16.12). Robust spread of the validation logits (IQR / 1.349) from peak to final weights 2.30 / 2.29 to
  2.89 / 2.86, 2.17 / 2.29 to 2.64 / 2.63, and 2.36 / 2.25 to 2.39 / 2.35: at 4e-3 the bulk of the logits barely
  spreads, while a few reach |logit| 2,708 / 3,983 (`q006_checkpoints.py`, section 2). Of the peak-to-final val BCE
  rise (+0.0598 / +0.0595, +0.0250 / +0.0250 and +0.0117 / +0.0093), in-sample isotonic recalibration on validation
  (an upper bound) removes 63% / 64%, 55% / 52% and 80% / 72%; the rest, +0.0222 / +0.0213, +0.0114 / +0.0121 and
  +0.0024 / +0.0027, is lost ranking (`analysis/q006_review_recalib_iso.py`, seeds 1 / 2).
- Weight decay does not explain the order. torch's AdamW decays each weight matrix by lr_t × wd per step, so with wd
  fixed at 1e-4 the larger lr also decays more, but only slightly: the whole-run shrink factor exp(−wd Σ lr_t) is
  0.980, 0.962 and 0.925 (`q006_curves.py`, section 4), and the 4e-3 weights end the largest (root sum of squares
  973 / 976, against 636-644 at 2e-3 and 331 / 332 at 1e-3; `q006_checkpoints.py`, section 3).
- More dead units at the larger lr (`q006_checkpoints.py`, section 4; final weights, hidden layers 1-5):
  4e-3 0 / 8-14 / 30-37 / 80-83 / 96%, 2e-3 0 / 0 / 6-9 / 21-26 / 94-96%, 1e-3 0 / 0 / 0 / 0 / 58-60%; median
  |pre-activation| in hidden layer 4 2,030-2,360, 525-573 and 36-38.

## Analysis
The rule's outcome is "refuted": at the final weights 2e-3 is not the best of the bracket, since 4e-3 beats it by the
registered margin, and 4e-3 is carried forward. Rates above 4e-3 are untested.

How much two seeds carry. The Welch test has 1.1 degrees of freedom, so its p = 0.032 is fragile, and the 4e-3 arm's
2-seed SD (0.00017) is smaller than the DeLong standard error of the difference between its own two seeds on the same
rows (−0.00024 ± 0.00026; `q006_rules.py`): its seed variance is effectively not estimated. The decision rests
instead on all four pairings of a 4e-3 seed with a 2e-3 seed (+0.00611 to +0.00726, z ≥ 20, paired DeLong;
`q006_rules.py`) and on an effect about 10 times the observed seed SDs (+0.00668 against 0.00064 at 2e-3 and 0.00017
at 4e-3): enough to choose the arm the next screening batch starts from, not a claim about learning rates.

What the ranking measures. It reflects the loss after the peak, not what the networks reach: the three learning
rates peak within 0.002 of each other (peak means 0.87110, 0.87183, 0.87233; Welch p 0.28-0.45 in the compare
table), and their val BCE minima are 0.4439-0.4467 for all three rates. The 4e-3 runs peak at epochs 23-29 and start
to decline at epochs 37-40 (`q006_curves.py`, section 1), so "overfits less" may be "overfits later within a
40-epoch schedule"; a longer schedule at 4e-3 is untested. The loss after the peak tracks memorization: the larger
the learning rate, the higher the final training BCE and the smaller the generalization gap. The mechanism is open,
and these runs cannot separate the candidates: the implicit regularization of larger steps (noisier updates that
cannot settle into fitting individual rows) fits, and so does a lower effective capacity, since at 4e-3 30-83% of the
units in hidden layers 3-4 are dead (6-26% at 2e-3), which may explain part of it. Explicit weight decay is too weak
at this setting to be the cause.

The ranking is therefore a ranking of late overfitting under this unregularized recipe. The bracket is open above
4e-3, and the learning rate should be re-bracketed once a regularizer is chosen (E006, Follow-ups), since the best
rate may move once the overfitting is controlled; the dead-unit growth (and the 8x512 collapse of E008 at 2e-3) argue
for normalization before a larger step.

## Follow-ups
- The next modern batch runs at lr 4e-3 (this rule) and tests regularization against it (E006, Follow-ups).
- Re-bracket the learning rate (4e-3 against 8e-3) only after a regularizer or normalization is chosen.

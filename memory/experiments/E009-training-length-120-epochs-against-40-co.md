---
type: experiment
id: E009-training-length-120-epochs-against-40-co
title: 'Training length: 120 epochs against 40, cosine over the whole budget (modern
  MLP 5x512, lr 2e-3)'
status: completed
result: refuted
hypothesis: '40 epochs under-trains the modern MLP: a cosine schedule over 120 epochs
  raises the 2-seed mean val AUC by more than 0.002'
stage: screening
baseline: E006-modern-mlp-baseline-5x512-silu-adamw-cos
runs: [modern-mlp-adamw-120ep/6f10c8bd25-s1, modern-mlp-adamw-120ep/6f10c8bd25-s2]
queue: queue/q006-modern-screen.yaml
sources: [reproduction-stopped-before-lr-anneal-falls-short]
tags: [modern, screening, training-length]
date: '2026-12-13'
---

## Hypothesis and prediction
The DN gained +0.0177 val AUC from training on to its annealed state (E003), so length matters for this data under
SGD (lesson `reproduction-stopped-before-lr-anneal-falls-short`). E006 sees each training row 40 times; the DN
under the 2014 rule saw each 843-893 times. With the cosine schedule stretched over 120 epochs, the run still
anneals at its end, so the comparison isolates the budget.

Prediction: 120 epochs beat 40 by more than 0.002.

Decision rule: supported if the 2-seed mean val AUC exceeds E006's by more than 0.002 and both seeds exceed both of
E006's; refuted if the mean gain is below 0.0005; inconclusive otherwise. Report the cost (3 times E006's).

Metric and fidelity, common to the modern screen (E006-E010), fixed 2026-12-13 before any of its runs: the val AUC
of the final weights at the end of the cosine schedule (`train.select: final`, no selection over epochs), on the
full protocol data (train rows [0, 10M), the full 500k validation split), seeds 1 and 2 in every arm (the task's
minimum for a comparison). Screening: no test evaluation, and no claim against the paper from it; a winner is
confirmed with more seeds first. Why full data and not the 2.6M-row screen: at batch 1024 a 40-epoch run of 5x512
costs about 20 minutes (synthetic timing, 2026-12-13), and the 2.6M-row screen of `configs/screen/` keeps the
paper's slow schedule, which at 200 epochs ranks models before their learning rate has annealed (lesson
`reproduction-stopped-before-lr-anneal-falls-short`).

## Setup
- Config `configs/modern/mlp_adamw_120ep.yaml`: E006 with `train.max_epochs` 120 and the cosine schedule over all
  120 epochs (1 warm-up epoch, as in E006), no early stop; seeds 1-2, queue `queue/q006-modern-screen.yaml`.
- Runs `modern-mlp-adamw-120ep/6f10c8bd25-s1`, `-s2`; about 57 min per seed (3.0 times E006). At the end of
  epoch 40 the learning rate is still 0.76 times its peak (`tests/test_configs.py`). Reading: as E006, Setup.

## Results
Analyzed 2026-12-13 (validation only; no test file exists for these runs). Run health and provenance: E006, Results.
Registered metric, the final weights (`eval/val.json`; `analysis/q006_rules.py`); the peak is chosen on validation,
information only.

| length | run | final val AUC [DeLong 95% CI] | final val BCE | peak val AUC (epoch) | active h |
|---|---|---|---|---|---|
| 40 epochs (E006) | `modern-mlp-adamw/2e42d05b76-s1` | 0.86403 [0.8630, 0.8650] | 0.47264 | 0.87051 (16) | 0.44 |
| 40 epochs (E006) | `modern-mlp-adamw/2e42d05b76-s2` | 0.86494 [0.8640, 0.8659] | 0.47126 | 0.87169 (17) | 0.46 |
| 120 epochs | `modern-mlp-adamw-120ep/6f10c8bd25-s1` | 0.84723 [0.8462, 0.8483] | 0.57768 | 0.87056 (16) | 1.46 |
| 120 epochs | `modern-mlp-adamw-120ep/6f10c8bd25-s2` | 0.84634 [0.8453, 0.8474] | 0.59172 | 0.87155 (18) | 1.51 |

**Rule: refuted.** Mean gain −0.01770 against E006 (0.84679 ± 0.00063 against 0.86448 ± 0.00064; Welch t −27.9,
df 2.0, p 0.0013, 95% CI [−0.0204, −0.0150]; paired DeLong −0.01680 ± 0.00040 for seed 1 and −0.01860 ± 0.00041 for
seed 2), below 0.0005. Cost: 1.46 / 1.51 active hours per seed beside q007 (42.7 / 45.0 s per epoch), 3.3 times
E006's 0.44 / 0.46 h (`analysis/q006_curves.py`, section 5).

`labmind compare modern-mlp-adamw modern-mlp-adamw-120ep --baseline modern-mlp-adamw --also loss` (its "best
val_auc" is the in-training peak, selected on validation; not the registered metric):

```
grp  config    experiment              n  best val_auc       val_loss @sel      epochs  time/run
A    2e42d05b  modern-mlp-adamw        2  0.8711 ± 8.38e-04  0.4469 ± 9.63e-04  40      27m08s
B    6f10c8bd  modern-mlp-adamw-120ep  2  0.8711 ± 7.00e-04  0.4463 ± 0.0018    120     1h29m
B vs A: val_auc diff -0.00004 (Welch p=0.965)
B vs A: val_loss @sel diff -0.00062 (Welch p=0.722)
```

What the longer schedule changed (scripts and figures as in E006, Results):
- Not the peak. The 120-epoch runs peak at epochs 16 and 18 with the learning rate still 0.96 / 0.95 of its peak
  (13-15% of the schedule), at the same epochs and values as the 40-epoch control (epochs 16 / 17, lr 0.68 / 0.64 of
  peak): 0.87056 / 0.87155 against 0.87051 / 0.87169 (`q006_curves.py`, section 1).
- The decline starts at epochs 30 / 27 with the learning rate at 0.86 / 0.89 of its peak and continues through the
  schedule: −0.25e-3 / −0.28e-3 val AUC per epoch over epochs 31-60 (mean lr 0.69 of peak), −0.32e-3 / −0.34e-3 over
  61-90 (0.32), −0.14e-3 / −0.14e-3 over 91-120 (0.05) (`q006_curves.py`, section 2). Peak minus final on the same
  rows: +0.02334 ± 0.00036 / +0.02521 ± 0.00036 (`q006_val_slices.py`, section 1).
- Memorization: at the final weights the BCE on the fixed 500k training subset is 0.3371 / 0.3355 against 0.5777 /
  0.5917 on validation (gap 0.2406 / 0.2562, against 0.0206 / 0.0209 at the peaks); training AUC 0.9291 / 0.9298
  against 0.8472 / 0.8463 (`q006_checkpoints.py`, section 1).
- The weights keep growing despite the most decay of any arm (whole-run shrink factor 0.889,
  `q006_curves.py`, section 4): root sum of squares 601 to 1,192 and 632 to 1,159 from peak to final weights; the
  fourth weight matrix of seed 1 from 340 to 726 (`q006_checkpoints.py`, section 3).
- Overconfidence: logit SD 16.08 / 10.95 at the final weights (2.48 / 2.30 at the peaks), driven by a few extreme
  logits: the largest |logit| is 4,434 / 1,871 (35 / 34 at the peaks) and the 99.9th percentile of |logit| 164 / 105,
  while the robust spread (IQR / 1.349) grows from 2.25 / 2.03 to 3.18 / 3.18 (`q006_checkpoints.py`, section 2).
  Calibration slope from the checkpoint logits 0.480 / 0.464 (first reported as 0.50 / 0.49, from logits clipped at
  ±16.12), ECE 0.073 / 0.074 (`q006_val_slices.py`, section 3). Recalibrated in-sample on validation (an upper
  bound), the best monotone map removes 70% / 72% of the peak-to-final val BCE rise (+0.1301 / +0.1467) and a linear
  a + b z 57% / 57%; the +0.0384 / +0.0412 that survives isotonic recalibration is lost ranking
  (`analysis/q006_review_recalib_iso.py`, `analysis/q006_review_recalib.py`, seeds 1 / 2).
- Everywhere in the input space: the peak-to-final loss is +0.0153 to +0.0377 within the deciles of the 13 continuous
  inputs (median +0.0241); the 8.1% of events with an input above its 99th percentile lose +0.0222 against +0.0246
  elsewhere, with a larger BCE rise per event (+0.165 against +0.118) (`q006_val_slices.py`, section 2).

## Analysis
The rule's outcome is "refuted", and the conclusion is narrow: under this unregularized recipe, stretching the cosine
schedule from 40 to 120 epochs ended 0.0177 lower at the final weights, and the peak did not change (2-seed means
0.87106 against 0.87110, information only), so 40 epochs does not under-train this network. Length and schedule
shape change together by design (the 120-epoch schedule anneals three times more slowly), so the arm cannot say
whether the extra passes or the slower anneal cost the AUC; that the decline starts at epochs 27-30 with the learning
rate still at 0.86-0.89 of its peak shows only that the decline does not need the anneal. That the longer run loses
because it memorizes is supported: at its final weights the fixed-weight gap (val BCE minus BCE on the training
subset) is 0.24-0.26, and the training AUC 0.929-0.930 against 0.846-0.847 on validation.

The premise came from the SGD DN, which gained +0.0177 by training on to its annealed state (E003) because it was
noise-limited and did not overfit (its fixed-weight training-validation BCE gap is 0.005, E006). The modern network
is not noise-limited here: it reaches its best validation AUC after 16-18 passes whatever the schedule's length, then
memorizes. The paper's network needed length; this recipe needs regularization or an earlier stop before its length
can be judged.

This also bears on the idea on card `arxiv:1811.03600` that a batch-1024 recipe trailing the paper's network loses
through its epoch budget: at this regularization, more epochs do not help.

## Follow-ups
- Lesson `reproduction-stopped-before-lr-anneal-falls-short`: a boundary bullet (training longer helps a
  noise-limited run, not one that overfits; check the train-validation gap first).
- Training length is worth retesting only with a regularizer that holds the gap down.

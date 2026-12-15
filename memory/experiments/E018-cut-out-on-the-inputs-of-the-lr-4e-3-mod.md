---
type: experiment
id: E018-cut-out-on-the-inputs-of-the-lr-4e-3-mod
title: Cut-out on the inputs of the lr 4e-3 modern MLP
status: completed
result: supported
hypothesis: Cut-out (each training row, each epoch, with probability 0.5, has 6 of
  its 28 features chosen at random replaced by their training means) lowers the final-weights
  val BCE of the lr 4e-3 modern MLP below E011's by more than twice E011's seed SD
  in the 3-seed mean and in all 3 seed pairs, without lowering the mean val AUC by
  more than one E011 seed SD
stage: screening
baseline: E011-i002-screen-control-the-lr-4e-3-modern-m
runs: [i002-cutout/c388524511-s1, i002-cutout/c388524511-s2, i002-cutout/c388524511-s3]
queue: queue/q009-i002-augment.yaml
sources: ['arxiv:2106.11189', I002-modern-mlp-peaks-early-then-memorizes]
tags: [modern, screening, I002, augmentation, cut-out]
date: '2026-12-14'
---

## Hypothesis and prediction
Cut-out for tabular data masks a random subset of the input features, labels unchanged (arxiv:2106.11189: "mask[s] a
subset of input features"), so a training row is not seen with the same values in every epoch. On a 98K-row OpenML
subset of UCI HIGGS, tuned cut-out reached 71.93 balanced accuracy against 67.75 for the plain network (one split,
no uncertainty given; `Tables/result_table.tex` l.27), one of the two largest single-regularizer gains there with
cut-mix (73.13). The paper does not state the mask value, and these inputs are not standardized (`higgs.data`: the
features are already scaled, so no normalization is applied), so masked features take their training means
(`data/processed/manifest.json`, `train_feature_stats`). Setting, fixed before the run and not tuned: each training
row, each epoch, with probability 0.5, has 6 of its 28 features, chosen uniformly without replacement, replaced by
their means.

Prediction: the final-weights val BCE falls below E011's in every seed and the fixed-weight gap shrinks. Risks:
masking a jet's transverse momentum but not its angles makes unphysical events (card arxiv:2106.11189, Ambiguities
3), and the subset result came from a tuned setting refit on about 78K rows, over a hundred times fewer than here.

Decision rule (the common rule of the I002 screen, E011): supported if the 3-seed mean val BCE of the final weights
is below E011's by more than twice E011's seed SD, lower than E011's in all 3 seed pairs, and the mean val AUC of
the final weights is no lower than E011's mean minus one E011 seed SD; refuted if the mean val BCE is not below
E011's; inconclusive otherwise.

Metric, fidelity and readout: as E011.

## Setup
- New code behind a switch that defaults to off, as E017 (a patch until the user approved the change to `src/` on
  2026-12-14). Config `configs/modern/i002_cutout.yaml`: `i002_control.yaml` with the switch on; seeds 1-3; queue
  `queue/q009-i002-augment.yaml`; about 28 min per seed alone (measured below).
- Committed 2026-12-14 with E017 (commit 6118f60): switch `train.augment.cutout: {prob: 0.5, features: 6}`, default
  off, means from `manifest.json` (`train_feature_stats`); implemented as written. Queue
  `queue/q009-i002-augment.yaml`: runs `i002-cutout/c388524511-s1`, `-s2`, `-s3`. E017's GPU check ran both switches
  together and passed. On the GPU, one epoch of 3M training rows at seed 2 ran at 242,224 samples/s with cut-out
  against 342,390 without, 1.1-1.2 ms more per batch of 1,024 rows: about 28 min per seed alone instead of 20.

## Results
Analyzed 2026-12-14 (validation only). Scripts, figures, run health and the full compare table: E011, Results; paired
differences and intervals as in E012, Results; the fixed-weight gap uses unmasked training rows, as in E017.

| seed | run | val BCE | − control | val AUC | − control | recalibrated val BCE | fixed-weight gap | peak val AUC (epoch) | active min |
|---|---|---|---|---|---|---|---|---|---|
| 1 | `i002-cutout/c388524511-s1` | 0.44062 | −0.01799 | 0.87416 | +0.00287 | 0.44003 | +0.01171 | 0.87416 (40) | 32.1 |
| 2 | `i002-cutout/c388524511-s2` | 0.44074 | −0.01396 | 0.87404 | +0.00300 | 0.44024 | +0.01190 | 0.87404 (40) | 30.8 |
| 3 | `i002-cutout/c388524511-s3` | 0.44006 | −0.02711 | 0.87443 | +0.00267 | 0.43959 | +0.01152 | 0.87443 (40) | 31.4 |

3-seed means ± sample SD: val BCE 0.44047 ± 0.00036, val AUC 0.87421 ± 0.00020. Paired differences [paired t 95%]: val
BCE −0.01968 ± 0.00674 [−0.0364, −0.0029], val AUC +0.00284 ± 0.00017 [+0.0024, +0.0033].

**Rule: supported.** The mean val BCE drop, +0.01968, is more than 0.01277; the val BCE is lower in all 3 seed pairs
(−0.01799, −0.01396, −0.02711); the mean val AUC, 0.87421, is above the floor 0.87100.

Reported alongside (readout): recalibrated val BCE minus the control's −0.00546 (per seed −0.00548, −0.00566, −0.00525),
28% of the raw gain; fixed-weight gap +0.01171, the smallest of the screen, with a training BCE of 0.42854-0.42890
(control 0.40651-0.40704); training minus validation AUC +0.00705 (control +0.02265); the peak is the final epoch in
every seed; both EMAs within 0.0001 val BCE of the final weights. Cost: 30.8-32.1 active minutes per seed against
23.2-24.7 for the control (219-228k samples/s against 289-312k), about 30% more.

`labmind compare`, the rows of this arm (read at each run's best-val-AUC evaluation; issue I004):

```
grp  config    experiment      n  best val_auc       val_loss @sel      time/run  train.augment.cutout.prob  train.augment.cutout.features
A    427d380b  i002-control    3  0.8725 ± 3.56e-04  0.4461 ± 7.97e-04  24m13s    None                       None
H    c3885245  i002-cutout     3  0.8742 ± 1.99e-04  0.4405 ± 3.58e-04  31m26s    0.5                        6
H vs A: val_auc diff +0.00168 (Welch p=0.00486)
H vs A: val_loss @sel diff -0.00559 (Welch p=0.00222)
@sel: read at the evaluation where val_auc is best (the checkpoint selection keeps)
```

## Analysis
Most of the BCE gain is calibration. After isotonic recalibration 28% of it remains (−0.00546). The rule reports a gain
as calibration only if it disappears, so the readout counts this one as surviving, but the ranking gain is small:
+0.00284 val AUC, about 8 control seed SDs, and very regular (+0.00267 to +0.00300 per seed pair). Cut-out fits the
training rows least (training BCE 0.4285-0.4289 against 0.4065-0.4070) and keeps the logits small: 35-66 events beyond
|logit| 16.12, largest 82-189 (control 831-1,533 events, up to 2,708-8,269). Of the mean BCE gain, 54% comes from the
3,110 events beyond the clip and 88% from the control's 1% highest-loss events (diagnosis, section 3b).

Where (section 3a): higher val AUC in all 93 slices and all 3 seed pairs, but by +0.0010 to +0.0129 only (median
+0.0029), and mostly where few jets are b-tagged: +0.0129 in the 4,652 events without a b-tagged jet, +0.0062 with one,
+0.0021 with two (80% of the events). In the slice without a b-tagged jet the control's val BCE (0.9633; one seed at
1.81) is dominated by extreme logits, and on its bulk events cut-out lowers the val BCE by 0.0284. Its per-event loss
changes are the most reproducible of the screen (Spearman 0.161 between two seeds) and unrelated to the decay arms'
(with E014 0.009, 0.06 of the reproducible part; with E013 −0.003): cut-out improves other events. Over slices the
overlap with E014 is 0.34 (0.49 of the reproducible part). A mean-score ensemble of an E014 and an E018 seed reaches
0.88447-0.88510, +0.00084 to +0.00124 over the E014 member, less than a second E014 seed (+0.00377 to +0.00397);
diagnostic only.

Curves (section 2): still rising at the stop (val AUC e40 − e37 +0.00006 to +0.00013; peak at epoch 40, val BCE minimum
at epochs 38-40), so the arm may be short of its own optimum rather than past it. Dead units exceed the control's in
hidden layers 2-5 (20-25 / 41-46 / 90-92 / 98-99%).

## Follow-ups
- None pressing: E014's AUC gain is 4.4 times this arm's, at no extra cost (cut-out costs 30% more time).

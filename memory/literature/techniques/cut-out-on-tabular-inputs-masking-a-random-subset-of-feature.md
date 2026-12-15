---
type: technique
id: cut-out-on-tabular-inputs-masking-a-random-subset-of-feature
title: 'Cut-out on tabular inputs: masking a random subset of features with their
  training means'
tags: [data-augmentation, cutout, tabular, regularization, calibration]
sources: ['arxiv:2106.11189']
status: helps
evidence: [E018-cut-out-on-the-inputs-of-the-lr-4e-3-mod, E011-i002-screen-control-the-lr-4e-3-modern-m]
updated: '2026-12-14'
---

## What it is
Cut-out for tabular data masks a random subset of the input features, labels unchanged (arxiv:2106.11189: "mask[s] a
subset of input features"), so a training row is not seen with the same values in every epoch.

## Formulation
- Here: each training row, each epoch, with probability 0.5, has 6 of its 28 features, chosen uniformly without
  replacement, replaced by their training means (`train.augment.cutout: {prob: 0.5, features: 6}`; E018). The paper
  does not state the mask value (E018, Hypothesis); the setting was fixed before the run, not tuned.

## Reported effects
| comparison | reported effect | setting | source |
|---|---|---|---|
| tuned cut-out against the plain network | 71.93 against 67.75 test balanced accuracy (cut-mix 73.13), the largest single-regularizer gains there; one split, no uncertainty given | a 98K-row OpenML subset of UCI HIGGS; 59K training rows in the search, about 78K in the refit | arxiv:2106.11189, `Tables/result_table.tex` l.27, `Text/4_experiments.tex` l.14, l.24 |

## Implementation notes
- Masking a jet's transverse momentum but not its angles makes unphysical events (card arxiv:2106.11189, Ambiguities
  3).
- Cost here: about 30% more training time (219-228k samples/s against 289-312k on the GPU).
- Report a recalibrated BCE with it: here most of the BCE gain was calibration.

## Our results
Setting of every result below: HIGGS, paper protocol (training rows [0, 10M), the 500k validation rows), a 5x512 SiLU
MLP without normalization, AdamW lr 4e-3, batch 1024, cosine over 40 epochs; validation only. Screen evidence: 3 seeds
per arm, 40 epochs, one control (E011: weight decay 1e-4; val BCE 0.46016 ± 0.00638, val AUC 0.87137 ± 0.00037). Effects
are arm minus control on the same seed, mean ± SD of the 3 pairs [paired t 95% interval, df 2]; rules and values from
`analysis/i002_screen_readout.py`, diagnosis from `analysis/i002_screen_diagnosis.py`.

- E018 (runs `i002-cutout/c388524511-s1` to `-s3`): val BCE −0.01968 ± 0.00674 [−0.0364, −0.0029], val AUC +0.00284 ±
  0.00017 [+0.0024, +0.0033]; supported by the rule (val BCE 0.44047 ± 0.00036, val AUC 0.87421 ± 0.00020).
- Mostly calibration: 28% of the BCE gain survives isotonic recalibration. The logits stay small (largest |logit|
  82-189 against 2,708-8,269 for the control), the training BCE at fixed weights is the highest of the arms that
  trained (0.4285-0.4289), and the fixed-weight gap the smallest (+0.01171).
- Higher val AUC in all 93 validation slices, mostly where few jets are b-tagged (+0.0129 without a b-tagged jet,
  +0.0021 with two). Its per-event loss changes are unrelated to weight decay's (Spearman with E014 0.009), but an
  ensemble with an E014 seed gains less than a second E014 seed.
- Still rising at the stop (peak at epoch 40 in every seed).

Status `helps` by the screen's rule, with a small ranking gain (+0.0028 val AUC, about a quarter of weight decay 2e-2's) at
30% more cost; untuned.

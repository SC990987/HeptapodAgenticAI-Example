---
type: paper
id: arxiv:2612.00810
title: 'Prior Shift in Disguise: Rethinking the Evaluation of Data Augmentation for
  Rare-Attack Network Intrusion Detection'
authors: [Huiheng Li, Zikang Liu]
year: 2026
venue: null
doi: null
url: https://arxiv.org/abs/2612.00810v1
code: null
datasets: [CSE-CIC-IDS2018, NF-UNSW-NB15-v3, CIC-IDS2017, Westermo]
tags: [tabular, duplicates, train-test-overlap, leakage, deduplication, oversampling,
  prior-shift, evaluation]
relevance: medium
status: read
ingested: '2026-12-18'
version: v1
categories: [cs.CR, cs.LG, cs.NI]
source_sha256: c25866034c2c3ef42a5e1e131c68a1806dd46e7f0df93cdf06fdb4da50cdd78d
bibtex_source: arxiv
---

## TL;DR

> Abstract (verbatim): Rare attack classes such as web injections, backdoors and worms are the hardest for flow-based network intrusion detectors and have the fewest labelled flows, which has made synthetic training data, most recently from large language models (LLMs), a popular remedy. We show that much of its reported benefit can be produced by the evaluation itself. On CSE-CIC-IDS2018, NF-UNSW-NB15-v3 and CIC-IDS2017, 13-44% of test flows are copies of training flows unless duplicates are removed, results vary 3 to 13 times more across train/test splits than across training seeds, and on one dataset the entire gain of oversampling is reproduced by shifting the decision threshold of an unaugmented detector. We therefore evaluate augmentation under a protocol with de-duplication, repeated splits, reweighting baselines and a threshold-only baseline, covering 13 rare classes, four tree-ensemble detectors and sources from SMOTE and generic tabular generators to fine-tuned LLMs from two model families. The fine-tuned LLMs generate flows that a classifier can barely distinguish from real ones, yet no generator is consistently better than class weighting or random oversampling; augmentation does not improve PR-AUC and increases benign false positives. A controlled experiment shows that the gains come from a shift of the decision boundary whose benefit depends on the attack prior of the test data. Detection is limited by class overlap, which persists with the full flow features and on an industrial network, and richer features help more than any augmentation. We derive an evaluation checklist for researchers and a decision procedure for operators.

Summary: three tabular intrusion-detection benchmarks hold exact copies of training rows in their test sets (13-44%
of test flows). The authors deduplicate on the features plus label before splitting, remove vectors with conflicting
labels, and evaluate tree ensembles under repeated splits; they also show that reweighting and random oversampling
(duplicating training rows of one class) mainly move the decision threshold, not the ranking. For I007 it is the
tabular example of exact cross-split copies and the evidence that duplicated training rows act as a prior shift.

## Claims

- **Exact copies across the split** (Sec. Duplicates and conflicting labels change what is being measured, l.431-465;
  Table `tab:dup`): "Without de-duplication, 34\%, 44\% and 13\% of all test flows on CSE-CIC-IDS2018, NF-UNSW-NB15-v3
  and CIC-IDS2017 have an exact copy, with the same label, in the training set. Part of every reported score is
  therefore a lookup". *Shown*.
- **Not a uniform inflation here** (same section): "The net effect on rare-class macro-F1 is therefore not a uniform
  inflation [...] because trivially easy copies and unresolvable conflicts pull in opposite directions. What changes
  consistently is the object being measured". *Shown* (Table `tab:dup`).
- **Duplicating training rows moves the boundary, not the ranking** (Sec. Gains move the decision boundary, not the
  ranking, l.636-649): changes in rare-class PR-AUC from class weighting and random oversampling are "small (at most
  0.05 in absolute value), of both signs, and unrelated to the changes in F1" (Spearman -0.04 over 24 combinations);
  "Reweighting therefore acts like a partial prior shift"; boosted detectors are the exception (PR-AUC +0.02 to +0.04
  with XGBoost). *Shown* (Fig. `fig:threshold`).
- **Checklist** (Sec. An evaluation checklist, l.723-754, Table `tab:checklist`, items 1-2): "De-duplicate on the
  detector's features and remove vectors with conflicting labels before splitting; report per-class counts before and
  after." and "Split with zero exact train/test overlap [...]. Copies across the split reward memorisation by detectors
  and generators alike." *Recommendation*.

## Methods and algorithms

Cleaning (Sec. Datasets and cleaning, l.281-340): "We then remove exact duplicates on the seven raw flow features plus
the label, and finally remove every feature vector that occurs with more than one label"; then a stratified 70/30
split with per-class caps (at most 20,000 flows per attack class and 60,000 benign per side); "Because duplicates are
removed before splitting, no flow occurs in both sets; we verified that the train/test intersection on the full feature
vector is empty for every split." The duplicate study compares three builds (no de-duplication, de-duplication only,
de-duplication plus removal of conflicting vectors) on five stratified splits.

## Mathematical formulations

Threshold-only baseline: rescale the rare-class probabilities by $(T/n_c)^{\alpha}$ with $\alpha$ chosen on
out-of-fold training predictions (Fig. `fig:threshold` caption).

## Architecture

Tree ensembles: LightGBM, XGBoost, random forests (a default 100-tree RF in the duplicate study; Sec. Duplicates).

## Training protocol and hyperparameters

- Duplicate study (stated, l.431-465): LightGBM with the shared settings of Sec. Detectors and a default RF (100
  trees), five stratified splits generated for this comparison only; mean ± SD across splits.
- Main study (stated, l.281-340): five repeated splits per dataset (seed 2026 + r), per-class training and test sizes
  kept; detector hyperparameters in the appendix (not read).

## Published results

Table `tab:dup` (l.431-465), leaked share of test flows without de-duplication (all / rare classes) and rare-class
macro-F1 for no de-duplication / de-duplication only / protocol, mean ± SD over 5 splits:
- CSE-CIC-IDS2018: 34.2% / 99.5%; LightGBM 0.744 ± 0.022 / 0.663 ± 0.054 / 0.831 ± 0.024; RF 0.716 ± 0.032 /
  0.636 ± 0.054 / 0.856 ± 0.047.
- NF-UNSW-NB15-v3: 43.5% / 14.3%; LightGBM 0.446 ± 0.014 / 0.439 ± 0.021 / 0.450 ± 0.022; RF 0.452 ± 0.014 /
  0.442 ± 0.013 / 0.469 ± 0.021.
- CIC-IDS2017: 13.1% / 4.4%; LightGBM 0.518 ± 0.047 / 0.581 ± 0.072 / 0.608 ± 0.023; RF 0.573 ± 0.035 / 0.610 ±
  0.051 / 0.622 ± 0.031.
Table `tab:data` (cleaning): CSE-CIC-IDS2018 3,476,837 raw flows, 2,189,483 distinct after de-duplication, 40,276
conflicting rows removed. Not HIGGS; nothing added to `benchmarks/`.

## Ambiguities and reproduction notes

1. The duplicates here come from flow exporters emitting identical records, are concentrated in some classes and
   come with conflicting labels; HIGGS's twins are a random 10% of the backgrounds with matching labels (issue I007,
   sections a and b), so its inflation is one-directional and the class composition barely moves.
2. De-duplicating before splitting re-draws the split; the HIGGS comparison with the paper needs the fixed split, so the
   evaluation-side removal (cards arxiv:1812.06469, arxiv:2304.04653) is the variant that applies.
3. The prior-shift result is for tree ensembles and F1 against PR-AUC; for a neural network trained by cross-entropy,
   up-weighting a random subset of one class shifts the optimal logit by a constant, which a ranking metric ignores.

## Ideas to test

- **I007 (2026-12-18).** Supports two points: copies across the split must be removed from the evaluation (item 2 of
  the checklist), and the within-training repeats of HIGGS's backgrounds (random duplication of 5.1% of the distinct
  backgrounds, I007 section e) should behave like a small prior shift, leaving AUC nearly unchanged. No experiment
  beyond those in the technique note `deduplicate-or-down-weight-repeated-training-rows`.

## Citation

```bibtex
@article{Li2026Prior,
  title = {Prior Shift in Disguise: Rethinking the Evaluation of Data Augmentation for Rare-Attack Network Intrusion Detection},
  author = {Huiheng Li and Zikang Liu},
  year = {2026},
  eprint = {2612.00810},
  archivePrefix = {arXiv},
  primaryClass = {cs.CR}
}
```

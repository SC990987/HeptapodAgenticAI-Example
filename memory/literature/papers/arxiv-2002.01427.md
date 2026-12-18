---
type: paper
id: arxiv:2002.01427
title: On the impact of selected modern deep-learning techniques to the performance
  and celerity of classification models in an experimental high-energy physics use
  case
authors: [Giles Chatham Strong]
year: 2020
venue: Mach. Learn. Sci. Tech. 1, 045006 (2020)
doi: 10.1088/2632-2153/ab983a
url: https://arxiv.org/abs/2002.01427v4
code: null
datasets: [HiggsML (ATLAS Kaggle 2014)]
tags: [hep, data-augmentation, physics-symmetry, ensembles]
relevance: medium
status: read
ingested: '2026-12-13'
version: v4
categories: [physics.data-an, cs.LG, hep-ex, stat.ML]
source_sha256: 3916eff389c1b275a3330b201cca62622045bb73bcaddc4b459daf42b7c602b7
bibtex_source: inspire
---

## TL;DR

> Abstract (verbatim): Beginning from a basic neural-network architecture, we test the potential benefits offered by a range of advanced techniques for machine learning, in particular deep learning, in the context of a typical classification problem encountered in the domain of high-energy physics, using a well-studied dataset: the 2014 Higgs ML Kaggle dataset. The advantages are evaluated in terms of both performance metrics and the time required to train and apply the resulting models. Techniques examined include domain-specific data-augmentation, learning rate and momentum scheduling, (advanced) ensembling in both model-space and weight-space, and alternative architectures and connection methods. Following the investigation, we arrive at a model which achieves equal performance to the winning solution of the original Kaggle challenge, whilst being significantly quicker to train and apply, and being suitable for use with both GPU and CPU hardware setups. These reductions in timing and hardware requirements potentially allow the use of more powerful algorithms in HEP analyses, where models must be retrained frequently, sometimes at short notice, by small groups of researchers with limited hardware resources. Additionally, a new wrapper library for PyTorch called LUMIN is presented, which incorporates all of the techniques studied.

Summary: a systematic study of modern deep-learning techniques on the ATLAS HiggsML (Kaggle 2014, H -> tau tau)
challenge data: 250,000 training and 550,000 test events, AMS metric, six repeated trainings. Exploiting the
collider symmetries (random flips in y and z and rotations in phi during training, plus averaging over 8 transformed
copies at inference) gives the largest single improvement over the baseline (+7.98% mean private AMS), slightly more
than ensembling (+7.58%); a 1cycle lr/momentum schedule adds +4.00%. Not HIGGS (UCI) and not AUC, so nothing is
comparable with 0.893; this is the only HEP evidence found for symmetry augmentation on a tabular event classifier.

## Claims

- **Class-preserving symmetries** (Sec. "Overview of data symmetries", source l.536): "the class is invariant to flips
  in the transverse or longitudinal planes, and to rotations in the azimuthal angle". Caveat (same line): "it is
  important to reconsider the set of class-preserving transformations if intending to use the following techniques to
  analyse data for a different experimental configuration, such as: colliding beams of different particles, using a
  fixed-target experiment, or an asymmetrical detector."
- **Augmentation beats fixing** (Sec. "Comparison", l.568): "Data augmentation produces more favourable scores, but at
  the expense of a large increase in inference time." (tab:data_symmetry, l.567-582).
- **Largest individual gain** (Sec. "Individual benefits", tab:add_test, l.985-995): data augmentation +7.98 +- 0.05%
  in mean private AMS over a baseline ReLU model, more than ensembling (+7.58 +- 0.05%).
- **Where the improvement comes from** (Conclusion, l.1005): "most of the improvement beyond ensembling (which the
  winning solutions already used) is coming from domain-specific data augmentation (applied during training and
  testing), this is particularly interesting as it implies that the models are able to make good use of the low-level
  information in the data and learn their own high-level representations of it."
- **1cycle** (Sec. "Super-convergence", l.728): "although 1cycle provides the same level of MAPA performance as SWA,
  it is able to reach this level of performance in half the time."
- **Overall** (Conclusion, l.1003): the solutions "were unable to consistently improve on the performance of the
  winning solutions" but "were able to reproduce their performance in a significantly shorter time period using less
  computational resources."

## Methods and algorithms

- Data fixing (l.560): rotate each event so the light lepton is at phi = 0 and eta >= 0, then reflect so the tau has
  positive phi; equivalent to computing delta-phi relative to the lepton.
- Data augmentation (l.563-565): "event flips in the $y$ and $z$ planes and rotations in the transverse plane";
  train-time: "a random set of augmentations before each data point is used"; inference-time: "the mean prediction
  for each data point over a set of eight transformations: each possible combination of flips in $y$ and $z$ for two
  different $\phi$ orientations (original $\phi$ and $\phi+\pi$)."
- Inputs are converted from (pT, eta, phi) to Cartesian momenta because "NN-based models perform better when vectors
  are mapped into a Cartesian coordinate system" (l.258); the augmentation acts on these vectors.
- 1cycle (l.715-728): lr from 1e-4 up to 1e-2 then towards zero, beta1 0.95 -> 0.85 -> 0.95, half-cosine segments,
  45 + 90 folds.

## Mathematical formulations

Event-weighted loss (l.268): L = (1/N) sum_n w_n * eps(y_n, yhat_n), with class weights normalized to equal sums.

## Architecture

Baseline: four fully connected layers of 100 neurons, ReLU, He-normal init, sigmoid output; Adam (beta1 0.9, beta2
0.999), constant lr 2e-3, minibatch 256 (Sec. "Baseline model", l.449-451). Later solutions add Swish, entity
embeddings, ensembling, dense connections.

## Training protocol and hyperparameters

| Item | Value | Status |
|---|---|---|
| Data | HiggsML challenge subset: 250,000 training, 550,000 test events (l.256) | stated |
| Validation | 80:20 random stratified train/validation split, different seed per repeat (l.262) | stated |
| Repeats | "averaged over six repeated trainings, each of which uses a unique train/validation splitting" (l.288) | stated |
| Metric | AMS at an optimized cut: MMVA, MVAC, MAPA (validation and public test), private AMS at the end (l.289-293) | stated |
| Features | 31 after processing, standardized (l.264) | stated |

## Published results

- tab:data_symmetry (l.567-582), six repeats, mean +- uncertainty: Fixing MMVA 3.90 +- 0.04, MVAC 3.83 +- 0.05,
  MAPA 3.76 +- 0.01; Augmentation MMVA 3.96 +- 0.04, MVAC 3.89 +- 0.05, MAPA 3.79 +- 0.01; augmentation's fractional
  time increase over fixing (the column 'Fractional time-increase', ratio minus one: Sec. Solution timing, l.899)
  1.11 +- 0.05 in training and 13 +- 5 in inference, about 2.1 and 14 times as long (corrected 2026-12-18; this card
  first read them as ratios).
- tab:add_test (l.985-995), mean improvement in private AMS over the baseline ReLU model, each method added alone:
  augmentation 7.98 +- 0.05%; ensembling 7.58 +- 0.05%; 1cycle 4.00 +- 0.03%; Swish 2.22 +- 0.03%; embedding
  1.63 +- 0.03%; dense connections 1.25 +- 0.03%.

Not comparable with 0.893: different dataset (ATLAS HiggsML, H -> tau tau), 180K training events per
network, AMS metric.
No benchmarks file written.

## Ambiguities and reproduction notes

1. The augmentation gain is measured on networks fit to 180K events each: nine of the ten folds of the 200K-event
   training split (80% of 250K; Sec. Data and processing, l.264, and Sec. Baseline model, paragraph Single model,
   l.455; corrected 2026-12-18 from 200K). Augmentation acts partly as extra data;
   at 10M training rows its value should be smaller, unless the network still has to learn the invariance from data.
2. The study augments Cartesian momenta. On UCI HIGGS the 28 features are (pT, eta, phi) per object plus missing
   energy, b-tags and seven reconstructed masses. The same group acts on them: a common phi rotation shifts every
   phi column by the same angle (mod 2 pi), a y flip negates every phi, a z flip negates every eta, and pT, masses
   and b-tags are invariant. In this project's processed data the phi columns are standardized uniform angles (range
   about +-1.74 after scaling) and the eta columns are symmetric about 0 (`data/processed/manifest.json`,
   train_feature_stats), so the transforms are cheap to apply. This mapping is the card author's reading, not a claim
   of the paper.
3. The validity of the symmetries for UCI HIGGS depends on the simulation (a symmetric detector, pp collisions); the
   paper's caveat (l.536) applies. Whether the augmentation counts as a "hand-engineered feature" under the project's
   TASK rule is a scope question for the user: it adds no input features but encodes physics knowledge.

## Ideas to test

- **Train-time symmetry augmentation on UCI HIGGS** (random common phi rotation, random phi sign flip, random eta
  sign flip, applied per row per epoch; 28 features kept): expected gain uncertain at 10M rows; the only measured
  effect is +7.98% AMS with 180K training events per network (tab:add_test). Cost: negligible per-step compute (column arithmetic on the
  batch), a few lines in the data loader. Transfer risk: moderate to high (scale, different channel and metric).
- **Inference-time averaging over the 8-element group** (phi, phi + pi) x (y flip) x (z flip), or more phi angles:
  costs 8 forward passes at evaluation only. Works with any trained model, including the existing E003 checkpoints,
  so it is the cheapest first test (validation only).
- **Data fixing** (rotate and reflect so the lepton has phi = 0 and eta >= 0, then reflect so the tau has positive phi) is the alternative that removes the symmetry instead of
  teaching it; it slightly trails augmentation here (MAPA 3.76 vs 3.79) and changes the input definition, so it is
  closer to feature engineering.
- **I002: train-time symmetry copies as a fix for memorization (2026-12-14).** The first idea above, read as an I002
  fix: each epoch the network sees a randomly rotated and reflected copy of every training event, so it cannot fit
  the absolute angles of a given row; theory for why this reduces variance without bias under exact invariance:
  card arxiv:1907.10905 (Theorem `thm:rademacher_bound_under_exact_inv`). Limits: only 11 of the 28 columns move (6
  azimuthal angles, 5 pseudorapidities by sign); pT, b-tags, missing-energy magnitude and the 7 masses are invariant,
  so memorization through those columns remains (card arxiv:1907.10905, Ambiguities 2). Evidence is +7.98 +- 0.05%
  private AMS (tab:add_test) from 250,000 challenge training events split 80:20 into training and validation, each
  network fit on nine of the ten training folds (180K rows; l.256, l.262, l.264, l.455), not AUC and not 10M rows. Order: the invariance check on existing
  checkpoints first (agenda 2b, minutes), then one augmentation arm on the 5x512 lr-4e-3 recipe (about 30 lines of
  data-path code, 0.3 h per seed). Test-time averaging over the 8 copies is a separate, post-hoc readout and does not
  count as an I002 fix on its own.
- **Our results (I002 screen, 2026-12-14):** random symmetry copies in training only, with no averaging at inference,
  pass at 40 epochs on the full data (E017: val BCE 0.43789 ± 0.00158 against the control's 0.46016 ± 0.00638, val
  AUC +0.0056 per seed on average). Averaging the 8 copies at inference raised the val AUC of E007's networks by
  0.0056 (validation only; E017, Setup). E021 tests the copies on top of weight decay 2e-2.

## Citation

```bibtex
@article{Strong:2020mge,
    author = "Strong, Giles Chatham",
    title = "{On the impact of selected modern deep-learning techniques to the performance and celerity of classification models in an experimental high-energy physics use case}",
    eprint = "2002.01427",
    archivePrefix = "arXiv",
    primaryClass = "physics.data-an",
    doi = "10.1088/2632-2153/ab983a",
    journal = "Mach. Learn. Sci. Tech.",
    volume = "1",
    pages = "045006",
    year = "2020"
}
```

---
type: paper
id: arxiv:2006.14284
title: Fast, Accurate, and Simple Models for Tabular Data via Augmented Distillation
authors: [Rasool Fakoor, Jonas Mueller, Nick Erickson, Pratik Chaudhari, Alexander
    J. Smola]
year: 2020
venue: NeurIPS 2020
doi: null
url: https://arxiv.org/abs/2006.14284v1
code: null
datasets: ['30 OpenML/UCI datasets incl. higgs (OpenML 98K), miniboone, covertype']
tags: [tabular, distillation, ensembles, automl, data-augmentation, higgs-small-subset]
relevance: medium
status: read
ingested: '2026-12-17'
version: v1
categories: [cs.LG, stat.ML]
source_sha256: d65a696f7887e83726afd5bd0a879ef91710f4fe28f27f63fe29c34223559100
bibtex_source: manual
---

## TL;DR

> Abstract (verbatim): Automated machine learning (AutoML) can produce complex model ensembles by stacking, bagging, and boosting many individual models like trees, deep networks, and nearest neighbor estimators. While highly accurate, the resulting predictors are large, slow, and opaque as compared to their constituents. To improve the deployment of AutoML on tabular data, we propose FAST-DAD to distill arbitrarily complex ensemble predictors into individual models like boosted trees, random forests, and deep networks. At the heart of our approach is a data augmentation strategy based on Gibbs sampling from a self-attention pseudolikelihood estimator. Across 30 datasets spanning regression and binary/multiclass classification tasks, FAST-DAD distillation produces significantly better individual models than one obtains through standard training on the original data. Our individual distilled models are over 10x faster and more accurate than ensemble predictors produced by AutoML tools like H2O/AutoSklearn.

Summary: FAST-DAD distills an AutoGluon stack ensemble (often over 100 models, up to 4 h of fitting) into one
NN, CatBoost, LightGBM or random-forest student, training the student on the teacher's predictions for the real
rows plus Gibbs-sampled synthetic rows. Across 12 binary OpenML datasets the selected student's mean test
accuracy rises from 82.85% (standard training) to 83.89% with plain knowledge distillation and 84.21% with
FAST-DAD, against 84.40% for the teacher (`tab:selavgs`, l.847-855). On the 98K Higgs subset the student
reaches the teacher (73.89% vs 73.83%, l.1142). Datasets are at most 581K rows; one run per dataset.

## Claims

- Gains need a better teacher: "\cref{tab:selaccs} shows the only datasets where Gibbs augmentation fails to
  produce better models than the BASE training strategy are those where the teacher ensemble fails to
  outperform the best individual BASE model (so  little can be gained from distillation period)." (Sec.
  "Performance of Distilled Models", l.873)
- "KNOW helps in classification but not regression" (l.876)
- "Overparameterized deep networks tend to benefit from distillation more than the tree models in our
  experiments" (l.876)

## Methods and algorithms

- Teacher: AutoGluon with `auto_stack`, fitted for up to 4 hours per dataset (l.697).
- Students: models of type NN, CatBoost, LightGBM and random forest; the "Selected" model is the best on
  validation among the four (l.700).
- Strategies: BASE (original data), KNOW (knowledge distillation with softened targets, l.1066), MUNGE, HUNGE,
  GAN (CTGAN) and GIB-k (k rounds of Gibbs sampling from a self-attention pseudolikelihood model, then teacher
  labels on the synthetic rows).

## Architecture

The augmentation model is a self-attention pseudolikelihood estimator (`tab:hp`: 4 layers, 8 heads, hidden
size 32 or 128). Student architectures are AutoGluon defaults (not read).

## Training protocol and hyperparameters

- Data (stated, l.694): provided test sets; training data split 90/10 into training and validation folds.
- Metric (stated, l.694): test accuracy for classification, R² × 100 for regression.
- Runs: one per dataset (inferred: no seeds or error bars are given in `tab:selaccs`).

## Published results

- Binary classification, mean over 12 datasets, Selected model, test accuracy % (`tab:selavgs`, l.847-855):
  BASE 82.85; KNOW 83.89; GIB-1 84.21; TEACHER 84.40.
  *Selected* is "the best individual model on the validation data (among all 4 types)" (Experiments, l.701): an NN,
  CatBoost, LightGBM or random-forest student. KNOW is distillation on the original training rows, without
  augmentation (l.765). The teacher is the AutoGluon `auto_stack` ensemble, which "often contain[s] over 100
  individual models" (l.698).
- Per dataset (`tab:selaccs`, l.1115-1150), BASE / KNOW / GIB-1 / TEACHER:
  - higgs (OpenML, 98,050 rows, 28 columns; a HIGGS subset): 72.14 / 73.14 / 73.89 / 73.83 (l.1142)
  - miniboone (130,064 rows, 50 columns): 94.50 / 94.71 / 94.86 / 94.88 (l.1138)
  - covertype (581,012 rows, 54 columns; multiclass): 95.90 / 96.99 / 96.19 / 97.66 (l.1148)
- Dataset sizes from `tab:datasets` (l.1015); the 12 binary datasets have 690 to 130,064 rows (miniboone, the largest).

## Ambiguities and reproduction notes

1. No seeds or uncertainties; per-dataset differences of a few tenths of a percent are within plausible run
   noise.
2. The Selected student can be a tree model, so the averages are not MLP-only results.
3. The higgs rows are the 98K OpenML subset with accuracy, not comparable with full-data AUC; they are a
   HIGGS result and are reported apart.

## Ideas to test

1. Distil a seed ensemble of our MLP into one MLP (plain KNOW: train on the ensemble's soft targets): the
   evidence is that a student keeps much of an ensemble's gain when the ensemble beats its members. For HIGGS
   the teacher would be the E028 seeds' average. Expected gain: at most the ensemble's gain over one seed.
   Cost: one more training run per student (about E028's cost) plus one pass of the teacher over the 10M
   training rows; about 50 lines of code. The Gibbs sampler is not needed with 10M real rows.

## Citation

```bibtex
@inproceedings{Fakoor2020FastAA,
  title = {Fast, Accurate, and Simple Models for Tabular Data via Augmented Distillation},
  author = {Rasool Fakoor and Jonas Mueller and Nick Erickson and Pratik Chaudhari and Alexander J. Smola},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  volume = {33},
  year = {2020},
  eprint = {2006.14284},
  archivePrefix = {arXiv}
}
```

Entry written by hand on 2026-12-19 (reference check of E032's report): Semantic Scholar returns an @Article with the venue only in booktitle, which BibTeX ignores, and an abbreviated author name. Authors and title from the arXiv record; venue NeurIPS 2020 from the card's front matter, which Semantic Scholar's venue field agrees with (Neural Information Processing Systems); the volume, 33, is that of the NeurIPS 2020 proceedings, as the reference-checker gave the entry.

---
type: paper
id: arxiv:2207.03208
title: Revisiting Pretraining Objectives for Tabular Deep Learning
authors: [Ivan Rubachev, Artem Alekberov, Yury Gorishniy, Artem Babenko]
year: 2022
venue: null
doi: null
url: https://arxiv.org/abs/2207.03208v2
code: null
datasets: ['GE, CH, CA, HO, AD, OT, HI (Higgs Small 98K), FB, WE (Weather subset),
    CO (Covertype), MI (MSLR-WEB10K)']
tags: [tabular, pretraining, self-supervised, augmentation, feature-resampling, higgs-small-subset]
relevance: low
status: read
ingested: '2026-12-17'
version: v2
categories: [cs.LG]
source_sha256: a2b8a44c9a0c21d16944a7afc778c8197a240dc5ed458c817eee6a19fdd7219f
bibtex_source: s2
---

## TL;DR

> Abstract (verbatim): Recent deep learning models for tabular data currently compete with the traditional ML models based on decision trees (GBDT). Unlike GBDT, deep models can additionally benefit from pretraining, which is a workhorse of DL for vision and NLP. For tabular problems, several pretraining methods were proposed, but it is not entirely clear if pretraining provides consistent noticeable improvements and what method should be used, since the methods are often not compared to each other or comparison is limited to the simplest MLP architectures. In this work, we aim to identify the best practices to pretrain tabular DL models that can be universally applied to different datasets and architectures. Among our findings, we show that using the object target labels during the pretraining stage is beneficial for the downstream performance and advocate several target-aware pretraining objectives. Overall, our experiments demonstrate that properly performed pretraining significantly increases the performance of tabular DL models, which often leads to their superiority over GBDTs.

Summary: On eleven datasets (6K-723K training rows), pretraining on the target dataset itself (feature
resampling as corruption; reconstruction, mask prediction, or a supervised loss on corrupted inputs) and then
finetuning on clean data improves tuned MLPs, most of all with target-aware objectives. The largest gains are
on Higgs Small (98K rows of HIGGS: ROC AUC 0.801 to 0.819 for a single MLP, `tab:target_mlp_variations`,
l.286, l.294); on the three largest datasets (Weather subset 297K, Covertype 372K, MSLR 723K) the changes are
small. Pretraining costs 100K extra iterations. For HIGGS at 10M rows, the Higgs Small gain should not be
extrapolated: the effect on the largest datasets here is near zero.

## Claims

- "\textbf{The main takeaway:} simple pretraining strategies based on self-prediction lead to significant
  improvements in the downstream accuracy compared to the tuned supervised baselines learned from scratch
  across different tabular DL models and datasets." (Sec. "Comparing pretraining objectives", l.236)
- With numerical embeddings the gain is smaller: "However, the improvement is typically less noticeable
  compared to the vanilla MLPs." (l.232)
- Against GBDT: "In particular, MLP coupled with target aware pretraining starts to outperform GBDT on 4
  datasets (GE, CA, OT, HI). Combined with numerical feature embeddings, pretraining improves MLP performance
  further, making it superior to GBDT on the majority of the datasets, with two exceptions in WE and MI."
  (Sec. "Comparison to GBDT", l.531)
- Clean finetuning is needed: "Across all datasets for both methods finetuning on uncorrupted data with the
  supervised loss proves to be essential for the best performance." (l.603)
- No external data: "Pretraining is always performed directly on the target dataset and does not exploit
  additional data." (l.216)

## Methods and algorithms

- Corruption (stated, l.216): "We use random feature resampling as a proven simple baseline for input
  corruption in tabular data"; corruption probability tuned in {0, Uniform[0.2, 0.8]} (l.758).
- Objectives: contrastive (InfoNCE, SCARF-style), reconstruction of x from x̂, mask prediction (l.225-226);
  target-aware: "sup" (supervised loss on corrupted inputs), "rec + sup", "mask + sup", and "mask + target" /
  "rec + target" with corruption sampled from the feature distribution of the other class (l.451-460).
- Two stages: pretrain (at most 100K iterations, early stopping every 10K), then finetune the whole model on
  clean data with the supervised loss (l.216-217).

## Architecture

MLP as in Gorishniy et al. 2021 (dropout, weight decay), MLP-PLR and MLP-T-LR (numerical embeddings), with
separate pretraining and task heads on a shared backbone (l.185, l.214).

## Training protocol and hyperparameters

- Data (stated, `tab:dataset_info`, l.190-209): e.g. HI Higgs Small 62,751 / 15,688 / 19,610 rows, 28
  features, batch 512 (l.202); WE 296,554 train (l.204); CO 371,847 train, 54 features (l.205); MI
  (MSLR-WEB10K fold 1) 723,412 train, 136 features, batch 1024 (l.206).
- Metrics (stated, l.212): ROC AUC for binary classification, accuracy for multiclass, RMSE for regression.
- Preprocessing (stated, l.212): quantile transform.
- Tuning (stated, l.219): Optuna on the validation split, per method and dataset.
- Seeds (stated, l.221): 15 seeds of the tuned configuration; ensembles = three disjoint groups of five.
- Learning rate and weight decay shared between stages (stated, l.217).
- Hardware (stated, `tab:pretraining_time` caption, l.611-633): one A100.

## Published results

Single models, test metric, mean over 15 seeds, MLP backbone (`tab:target_mlp_variations`, l.282-300;
`tab:compare_objectives`, l.240-267):

| Objective | HI (AUC ↑, Higgs Small) | WE (RMSE ↓, 297K) | CO (acc ↑, 372K) | MI (RMSE ↓, 723K) |
|---|---|---|---|---|
| no pretraining (l.286) | 0.801 | 1.909 | 0.963 | 0.749 |
| sup (l.292) | 0.814 | 1.883 | 0.968 | 0.748 |
| mask + target (l.294) | 0.819 | 1.876 | 0.965 | 0.748 |
| rec + sup (l.300) | 0.815 | 1.862 | 0.967 | 0.747 |

MLP-PLR (l.305-319): no pretraining HI 0.809, CO 0.969, MI 0.746; mask + target HI 0.821, CO 0.969, MI 0.749;
rec + sup HI 0.807, CO 0.971, MI 0.745.

Ensembles of five (`tab:the_comparison`, l.490-528): HI: CatBoost 0.807, XGBoost 0.805, MLP 0.805, MLP
mask + target 0.828, MLP-P-LR 0.814, MLP-P-LR mask + target 0.828; CO: XGBoost 0.969, MLP 0.968, MLP rec + sup
0.973; MI: CatBoost 0.741, XGBoost 0.742, MLP 0.747, MLP rec + sup 0.745.

Finetuning matters (`tab:finetune_important`, l.585-600): MLP "sup" HI 0.814 with finetuning vs 0.808
without; CO 0.968 vs 0.958.

Cost (`tab:pretraining_time`, l.611-633, seconds per model on an A100): HI no pretraining 29 s, rec + sup
with 100K iterations 526 s; CO 352 s vs 649 s; MI 211 s vs 472 s.

## Ambiguities and reproduction notes

1. HI is the 98K OpenML subset of HIGGS with its own split; its AUCs (0.80-0.83) are not comparable with
   full-data HIGGS (our 0.899 on 10M rows). These are HIGGS results and are reported apart from the others.
2. No dataset here has more than 723K training rows; the gains on the three largest are within a few
   thousandths, so the effect at 10M rows is unknown.
3. Statistical significance is by Tukey HSD over seeds (caption, l.240-267); standard deviations were not read.

## Ideas to test

1. Pretraining on HIGGS itself (low priority): the gain is largest on the 63K-row Higgs Small and near zero on
   the 372K-723K-row datasets. With 10M labelled rows the MLP is already in the large-data regime; the
   expected gain is small. Cost: 100K pretraining iterations is about 10 of our epochs at batch 1024, plus the
   usual finetuning, and about 100 lines of code (corruption, second head, two-stage training).
2. "sup" (supervised loss on feature-resampled inputs, then clean finetuning) is an augmentation, not
   pretraining. Feature resampling breaks the event's physics (a jet's pT from another event), unlike the
   symmetry augmentation already tested in E017/E021.

## Citation

```bibtex
@Article{Rubachev2022RevisitingPO,
 author = {Ivan Rubachev and Artem Alekberov and Yu. V. Gorishniy and A. Babenko},
 booktitle = {arXiv.org},
 journal = {ArXiv},
 title = {Revisiting Pretraining Objectives for Tabular Deep Learning},
 volume = {abs/2207.03208},
 year = {2022}
}
```

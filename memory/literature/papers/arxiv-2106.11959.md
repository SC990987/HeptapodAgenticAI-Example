---
type: paper
id: arxiv:2106.11959
title: Revisiting Deep Learning Models for Tabular Data
authors: [Yury Gorishniy, Ivan Rubachev, Valentin Khrulkov, Artem Babenko]
year: 2021
venue: NeurIPS 2021
doi: null
url: https://arxiv.org/abs/2106.11959v5
code: null
datasets: ['Higgs Small (OpenML, 98K)']
tags: [tabular, resnet, transformer, ensembles, subset-only]
relevance: medium
status: read
ingested: '2026-12-13'
version: v5
categories: [cs.LG]
source_sha256: eebd40f5d9101237b6af85a216bdf70c5a0877592eaa20b2bb1b8a3b68aee8b9
---

## TL;DR

> Abstract (verbatim): The existing literature on deep learning for tabular data proposes a wide range of novel architectures and reports competitive results on various datasets. However, the proposed models are usually not properly compared to each other and existing works often use different benchmarks and experiment protocols. As a result, it is unclear for both researchers and practitioners what models perform best. Additionally, the field still lacks effective baselines, that is, the easy-to-use models that provide competitive performance across different problems. In this work, we perform an overview of the main families of DL architectures for tabular data and raise the bar of baselines in tabular DL by identifying two simple and powerful deep architectures. The first one is a ResNet-like architecture which turns out to be a strong baseline that is often missing in prior works. The second model is our simple adaptation of the Transformer architecture for tabular data, which outperforms other solutions on most tasks. Both models are compared to many existing architectures on a diverse set of tasks under the same training and tuning protocols. We also compare the best DL models with Gradient Boosted Decision Trees and conclude that there is still no universally superior solution.

Summary: a controlled benchmark of deep tabular models on eleven datasets with one fixed split each, Optuna tuning
on validation and 15 seeds per tuned configuration. A simple residual MLP (ResNet) is a strong baseline and a
transformer over per-feature embeddings (FT-Transformer) is best on most datasets. Higgs here is the 98K-row
OpenML "Higgs Small" subset scored by accuracy, so no number is comparable with the 0.893 AUC; the paper is evidence
for the ResNet block design and for the size of architecture gains on a small HIGGS subset.

## Claims

- **ResNet is a strong baseline** (Sec. "Comparing DL models", source l.389-390): "ResNet turns out to be an effective
  baseline that none of the competitors can consistently outperform." and "FT-Transformer performs best on most tasks
  and becomes a new powerful solution for the field." Evidence: Table tab:neural-networks (l.356-381), 15 seeds.
- **Tuning matters** (l.391): "Tuning makes simple models such as MLP and ResNet competitive, so we recommend tuning
  baselines when possible."
- **ResNet design** (Supp. "ResNet", l.1798): "We found the ones with ``clear main path'' (i.e. with all
  normalizations (except the last one) placed only in residual branches ...) to perform better. As expected, it is
  also easier for them to train deeper configurations." Also (l.1800): in tuned configurations "the inner dropout
  rate (not the last one) of one block was usually set to higher values compared to the outer dropout rate. Moreover,
  the latter one was set to zero in many cases."
- **Ensembles favour DL** (Sec. "Comparing DL models and GBDT", l.430): GBDT is compared through ensembles "since GBDT
  is essentially an ensembling technique and we expect that deep architectures will benefit more from ensembling".
- **No universal winner** (l.477): "there is still no universal solution among DL models and GBDT"; the benchmark
  is "slightly biased towards ``DL-friendly'' problems" (l.472).

## Methods and algorithms

- MLP (eq. mlp, l.184-191): MLPBlock(x) = Dropout(ReLU(Linear(x))), stacked, then Linear.
- ResNet (eq. resnet, l.201-209): ResNet(x) = Prediction(ResNetBlock(...ResNetBlock(Linear(x)))), with
  ResNetBlock(x) = x + Dropout(Linear(Dropout(ReLU(Linear(BatchNorm(x)))))) and
  Prediction(x) = Linear(ReLU(BatchNorm(x))). The inner Linear widens by a tuned "hidden factor" (1 to 4,
  tab:S-resnet-space, l.1818).
- FT-Transformer (Sec. l.214-266): each feature (numerical included) becomes a d-dimensional token through a
  per-feature linear map plus bias; a [CLS] token and a stack of Transformer layers follow. Attention is quadratic in
  the number of features (l.261); with 28 features this is cheap in sequence length but every row carries 28 tokens.
- Ensembles: the 15 seeds are split into 3 disjoint groups of 5 and predictions are averaged within each group
  (l.337).

## Mathematical formulations

ResNetBlock(x) = x + Dropout(Linear(Dropout(ReLU(Linear(BatchNorm(x)))))) (eq. resnet, l.207).

## Architecture

Tuning space for Higgs Small (group A, tab:S-resnet-space l.1806-1826; tab:S-mlp-space l.1840-1860): ResNet layers
UniformInt[1, 8], layer size UniformInt[64, 512], hidden factor Uniform[1, 4], hidden dropout Uniform[0, 0.5],
residual dropout {0, Uniform[0, 0.5]}, lr LogUniform[1e-5, 1e-2], weight decay {0, LogUniform[1e-6, 1e-3]}; MLP layers
UniformInt[1, 8], size UniformInt[1, 512], dropout {0, Uniform[0, 0.5]}, same lr and weight decay ranges. 100 Optuna
iterations each. Tuned values for HI are not given in the text read (they are in the released code).

## Training protocol and hyperparameters

| Item | Value | Status |
|---|---|---|
| Higgs data | OpenML "Higgs Small", 98,050 rows, 28 numerical features (tab:datasets l.306-307); a subset of the HIGGS data: "Higgs (HI, simulated physical particles, \citet{higgs}; we use the version with 98K samples available at the OpenML repository" (Datasets, l.291-315) | stated |
| Split | one fixed split: 62,752 train / 15,688 validation / 19,610 test (tab:S-datasets l.1501) | stated |
| Metric | accuracy (tab:datasets) | stated |
| Data-set sizes | 20,640 to 1,200,192 objects; the largest are Covertype 581,012, Yahoo 709,877 and Microsoft 1,200,192 (tab:datasets l.306) | stated |
| Preprocessing | quantile transformation (scikit-learn) for all deep models (l.321) | stated |
| Optimizer | AdamW (Adam for TabNet, GrowNet) (l.339) | stated |
| LR schedule | "We do not apply learning rate schedules." (l.339) | stated |
| Batch size | 512 for HI (tab:S-datasets l.1501); 1024 for the >300k-row datasets | stated |
| Stopping | patience 16: stop after 17 consecutive epochs without validation improvement (l.339) | stated |
| Tuning | Optuna TPE, 100 iterations, selection on validation (l.327-332) | stated |
| Seeds | 15 per tuned configuration, test metric reported (l.335) | stated |
| Weight decay exclusions | none on tokenizer, biases, normalization layers (FT-T; l.1788) | stated |

## Published results

Higgs Small (HI), test accuracy, mean over 15 seeds (+- std from supplementary tab:S-single-models l.1532-1559);
ensembles are the mean of three 5-model ensembles (tab:node l.411-419; tab:nn-gbdt l.439-456; std from l.1574-1593):

| Model | Single (15 seeds) | Ensemble of 5 |
|---|---|---|
| MLP | 0.723 +- 1.8e-3 | 0.725 +- 3.1e-4 |
| ResNet | 0.727 +- 1.7e-3 | 0.731 +- 8.5e-4 |
| FT-Transformer | 0.729 +- 1.5e-3 | 0.731 +- 7.7e-4 |
| NODE | 0.726 +- 1.3e-3 | 0.727 +- 9.1e-4 |
| TabNet | 0.719 +- 1.7e-3 | 0.727 +- 1.3e-3 |
| XGBoost (tuned) | 0.727 +- 1.0e-3 | 0.728 +- 5.3e-4 |
| CatBoost (tuned) | 0.725 +- 1.5e-3 | 0.729 +- 1.6e-3 |

Largest binary dataset, Epsilon (320k train, 2000 features; l.1503): MLP 0.8977, ResNet 0.8969, FT-T 0.8982 single
(tab:neural-networks l.371-379). Training time on HI, mean of 15 runs: ResNet 91 s, FT-T 257 s, overhead 2.8x
(tab:S-training-times l.1612-1615).

Not comparable with 0.893: 98K-row subset, accuracy rather than AUC, different split. No benchmarks file written.

## Ambiguities and reproduction notes

1. Tuned hyperparameters per dataset (depth, width, dropout, lr) are in the released code, not in the paper text read
   here; the card records the search spaces only.
2. The differences on HI between the top models (0.723 to 0.729) are 2 to 4 seed standard deviations of a single
   model; with 15 seeds they are resolved, but they are measured on 62,752 training rows, where regularization
   matters far more than at 10M rows.
3. "No learning rate schedules" plus early stopping is a different regime from this project's long annealed SGD runs
   (lesson `reproduction-stopped-before-lr-anneal-falls-short`); a ResNet gain under constant lr need not survive an
   annealed baseline.

## Ideas to test

- **Pre-norm residual MLP** (eq. resnet): BatchNorm (or LayerNorm) inside the residual branch, a clear identity path,
  hidden factor around 2, inner dropout only. Effect on Higgs Small: +0.004 accuracy single model over MLP
  (0.727 vs 0.723) and +0.006 in ensembles (0.731 vs 0.725). The project code already supports residual blocks of
  equal width with normalization, so it is a config change. Transfer risk: the gain is on a 98K-row subset with
  accuracy; at 10M rows the project's SGD DN is not overfitting (E003, E006; card `arxiv:1410.3469` reports the
  same for 40M tau-tau rows), so the residual path's value is optimization of deeper nets rather than regularization.
- **Five-seed prediction averaging**: +0.002 (MLP) to +0.004 (ResNet) accuracy on HI from averaging 5 seeds
  (tab:node vs tab:neural-networks). The project already trains 5 seeds per configuration, so the ensemble is free to
  evaluate on validation.
- **FT-Transformer**: +0.002 over ResNet single on HI at 2.8x training time; needs new code and per-feature tokens
  (28 tokens per row), expensive at 10M rows on MPS. Low priority.
- **Update 2026-12-13 (E006-E010)**: the transfer-risk note above holds for the paper's SGD DN, not for the modern
  recipe: AdamW MLPs at batch 1024 overfit at 10M rows (E006), and a plain 8x512 SiLU network collapsed to a constant
  output through a dead layer (E008; lesson `deep-unnormalized-silu-mlp-dies-under-adamw`). Both reasons for the
  pre-norm residual block with dropout now apply: a trainable deeper network and regularization. The paper's
  patience-16 early stopping (l.339) is the other half of its recipe; q006 read the final weights.

## Citation

```bibtex
@inproceedings{Gorishniy2021Revisiting,
  title = {Revisiting Deep Learning Models for Tabular Data},
  author = {Yury Gorishniy and Ivan Rubachev and Valentin Khrulkov and Artem Babenko},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  volume = {34},
  year = {2021},
  eprint = {2106.11959},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG}
}
```

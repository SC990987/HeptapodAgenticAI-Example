---
type: paper
id: arxiv:1809.04559
title: Benchmarking and Optimization of Gradient Boosting Decision Tree Algorithms
authors: [Andreea Anghel, Nikolaos Papandreou, Thomas Parnell, Alessandro De Palma,
  Haralampos Pozidis]
year: 2018
venue: Workshop on Systems for ML and Open Source Software at NeurIPS 2018 (arXiv
  comment)
doi: null
url: https://arxiv.org/abs/1809.04559v3
code: null
datasets: [HIGGS (UCI)]
tags: [gbdt, higgs, full-data-auc]
relevance: low
status: read
ingested: '2026-12-13'
version: v3
categories: [cs.LG, stat.ML]
source_sha256: 29c23f099b18e91b3a34e10dd33ea136aae8f5a9d73970e33b612050c67574bc
---

## TL;DR

> Abstract (verbatim): Gradient boosting decision trees (GBDTs) have seen widespread adoption in academia, industry and competitive data science due to their state-of-the-art performance in many machine learning tasks. One relative downside to these models is the large number of hyper-parameters that they expose to the end-user. To maximize the predictive power of GBDT models, one must either manually tune the hyper-parameters, or utilize automated techniques such as those based on Bayesian optimization. Both of these approaches are time-consuming since they involve repeatably training the model for different sets of hyper-parameters. A number of software GBDT packages have started to offer GPU acceleration which can help to alleviate this problem. In this paper, we consider three such packages: XGBoost, LightGBM and Catboost. Firstly, we evaluate the performance of the GPU acceleration provided by these packages using large-scale datasets with varying shapes, sparsities and learning tasks. Then, we compare the packages in the context of hyper-parameter optimization, both in terms of how quickly each package converges to a good validation score, and in terms of generalization performance.

A GPU benchmark of XGBoost, LightGBM and CatBoost with Bayesian hyperparameter optimization. On HIGGS (training
rows 10.5M with 25 % held out for validation, test = the remaining 500k rows) the tuned models reach test AUC 0.8573
(LightGBM), 0.8498 (CatBoost) and 0.8353 (XGBoost). It is the strongest tuned gradient-boosting AUC on full HIGGS
found in this search, about 0.03 below the 4-layer DN of arXiv:1402.4735 and 0.036 below 0.893: trees are a weak
reference on this dataset, not a competitor.

## Claims
- **Tuned GBDT test AUC on HIGGS.** Table `tbl:best-hpo` (Sec. GPU vs. CPU Performance and Hyper-Parameter
  Optimization Results, source.tex l.455-470): Higgs test / validation AUC: baseline (class-frequency classifier)
  0.4996 / 0.5005; XGBoost 0.8353 / 0.8512; LightGBM 0.8573 / 0.8577; CatBoost 0.8498 / 0.8496. *Shown*, one value
  per package (best of three HPO runs, see protocol).
- **LightGBM finds the best HIGGS configuration but slowly.** "while slower, LightGBM eventually finds a configuration
  that leads to a noticeably better validation score. Furthermore, this configuration generalizes and provides the
  best score on the test set." (same section, l.402-405).

## Methods and algorithms
Bayesian hyperparameter optimization (Sec. Bayesian Optimization) of the three GBDT packages on GPUs; three HPO runs
of 150 iterations per algorithm and dataset (Sec. GPU vs. CPU Performance and Hyper-Parameter Optimization Results, l.395-396).

## Mathematical formulations
Not needed for this project.

## Architecture
Gradient-boosted decision trees; HPO ranges (Table `tbl:par_range`, l.313-335): iterations (trees) [16, 1000],
depth [2, 14] (LightGBM leaves = 2^depth), regularizer, learning rate [0.01, 1], feature fraction, boosting type
(LightGBM gbdt or goss).

## Training protocol and hyperparameters
| item | value | status |
|---|---|---|
| data | Higgs: 10,500,000 train, 500,000 "validation" rows, 28 features (Table `tbl:dataset_characteristics`, l.287-288) | stated |
| split for the AUC numbers | "Regarding the generalization performance ..., we employed the validation set as test set, and instead used a 25% split of the training set as validation set." (Sec. Experimental Setup, l.274) | stated; so about 7.9M training rows and 2.6M validation rows, tuned on validation, tested on the last 500k rows (inferred from the sizes; these coincide with the test rows of arXiv:1402.4735) |
| HPO | Bayesian optimization; "We plot three HPO runs per algorithm and dataset, each run with 150 iterations. In Table ... we report the best validation score attained using HPO, as well as the score on the unseen test data for the resulting hyper-parameter configuration." (l.395-396) | stated; whether the reported row is the best of the three runs is inferred from "best validation score" |
| trees | at most 1000 iterations in the HPO range (Table `tbl:par_range`) | stated |
| metric | AUC-ROC for Higgs (l.299) | stated |
| runs | three HPO runs; one test number per package, no spread | stated |

## Published results
Higgs test AUC (validation AUC): LightGBM 0.8573 (0.8577); CatBoost 0.8498 (0.8496); XGBoost 0.8353 (0.8512);
frequency baseline 0.4996 (0.5005) (Table `tbl:best-hpo`, l.455-470). Not added to `benchmarks/`: trees trained on
about 7.9M rows, a different training set from the paper's.

## Ambiguities and reproduction notes
1. Whether the 25 % validation split is random or the last rows of the training part is not stated.
2. The XGBoost validation-test gap (0.8512 vs 0.8353) is larger than for the other packages; the paper does not
   explain it.
3. The tree count is capped at 1000 by the HPO range, so larger ensembles might score higher; unknown by how much.

## Ideas to test
None for the neural networks. It fixes the tree reference on full HIGGS at about 0.857 (tuned LightGBM), consistent
with the 0.859 of XGBoost in arXiv:2110.01889 on its cross-validation protocol: boosted trees are not the model to
beat here.

## Citation

```bibtex
@article{Anghel2018Benchmarking,
  title = {Benchmarking and Optimization of Gradient Boosting Decision Tree Algorithms},
  author = {Andreea Anghel and Nikolaos Papandreou and Thomas Parnell and Alessandro De Palma and Haralampos Pozidis},
  year = {2018},
  eprint = {1809.04559},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG}
}
```

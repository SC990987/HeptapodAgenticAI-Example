---
type: paper
id: arxiv:2307.00286
title: 'CMA-ES for Post Hoc Ensembling in AutoML: A Great Success and Salvageable
  Failure'
authors: [Lennart Purucker, Joeran Beel]
year: 2023
venue: AutoML Conf 2023
doi: null
url: https://arxiv.org/abs/2307.00286v1
code: null
datasets: [AutoML Benchmark, 71 classification datasets incl. Higgs (OpenML task 360114,
  1M rows)]
tags: [automl, ensemble-selection, post-hoc-ensembling, overfitting, roc-auc, stacking,
  higgs-subset]
relevance: medium
status: read
ingested: '2026-12-19'
version: v1
categories: [cs.LG, cs.NE]
source_sha256: 1869363a5210dc84e7f7e9ef01527b023d035f2c284458db64cfbfdc95bfba62
bibtex_source: s2
---

## TL;DR


> Abstract (verbatim): Many state-of-the-art automated machine learning (AutoML) systems use greedy ensemble selection (GES) by Caruana et al. (2004) to ensemble models found during model selection post hoc. Thereby, boosting predictive performance and likely following Auto-Sklearn 1's insight that alternatives, like stacking or gradient-free numerical optimization, overfit. Overfitting in Auto-Sklearn 1 is much more likely than in other AutoML systems because it uses only low-quality validation data for post hoc ensembling. Therefore, we were motivated to analyze whether Auto-Sklearn 1's insight holds true for systems with higher-quality validation data. Consequently, we compared the performance of covariance matrix adaptation evolution strategy (CMA-ES), state-of-the-art gradient-free numerical optimization, to GES on the 71 classification datasets from the AutoML benchmark for AutoGluon. We found that Auto-Sklearn's insight depends on the chosen metric. For the metric ROC AUC, CMA-ES overfits drastically and is outperformed by GES -- statistically significantly for multi-class classification. For the metric balanced accuracy, CMA-ES does not overfit and outperforms GES significantly. Motivated by the successful application of CMA-ES for balanced accuracy, we explored methods to stop CMA-ES from overfitting for ROC AUC. We propose a method to normalize the weights produced by CMA-ES, inspired by GES, that avoids overfitting for CMA-ES and makes CMA-ES perform better than or similar to GES for ROC AUC.

Summary: on AutoGluon's base models for 71 AutoML-Benchmark datasets (10 folds each), weights fitted freely on the
validation predictions by CMA-ES rank first on validation and lose on test for ROC AUC (binary: mean rank 1.02 on
validation, 1.83 on test), while Caruana's greedy ensemble selection (GES), whose weights are non-negative, sum to one
and are multiples of 1/N, holds up. Constraining CMA-ES's weights the same way removes its over-fitting. On the 1M-row
OpenML Higgs task (3 base models), test AUC is 0.8244 for the single best model and 0.8243-0.8256 for the post hoc
ensembles. For HIGGS: optimizing ensemble weights for AUC on the selection rows over-fits even with tens of thousands of
rows; non-negative weights summing to one, few of them, or a rule fixed in advance (E045's half and half) are the safe
choices.

## Claims
- **Free weights over-fit for ROC AUC** (Abstract): "For the metric ROC AUC, CMA-ES overfits drastically and is
  outperformed by GES -- statistically significantly for multi-class classification." (Sec. Results: CMA-ES vs. GES,
  l.210-216): "GES overtakes CMA-ES when switching from validation to test data for ROC AUC. Notably, CMA-ES has a mean
  rank of almost $1$ for validation data in 3 out of 4 cases." *Shown* (Table `table/rank_change`, Fig.
  `fig/cd_plot`).
- **Not for balanced accuracy** (Abstract): "For the metric balanced accuracy, CMA-ES does not overfit and outperforms
  GES significantly." *Shown*. The authors read this as metric-dependent optimization landscapes (Sec. No Free Lunch,
  l.588).
- **GES's implicit constraints are what protect it** (Sec. Motivation, l.321-325): "Since all solutions produced by GES
  are pseudo-discrete and (likely) sparse, and since GES does not seem to overfit, we hypothesized that both properties
  might help to avoid overfitting. ... They constrain the weight vector to be sparse, sum to $1$, and contain only values
  such that $0 \leq w_i \leq 1$." Normalizing CMA-ES's weights this way before aggregation fixed it (Sec. Overall
  Predictive Performance, l.556-558): "For ROC AUC, we see that GES and CMA-ES-ExplicitGES outperform all other methods
  and differ only by a small non-significant margin." *Shown*.
- **Post hoc ensembling can still hurt on single datasets** (l.552): "post hoc ensembling can overfit and become worse
  for specific datasets". *Shown* (Fig. `fig/ni_plot`).

## Methods and algorithms
GES with replacement: repeatedly add the base model that most improves the validation loss of the arithmetic mean
ensemble; weights W = count/N (Eq. `eq/ges_w`, l.282-286), 50 iterations. CMA-ES over a real weight vector with the
same evaluation budget (m x 50 loss evaluations); softmax after aggregation for AUC; variants normalizing before
aggregation (Secs. Normalization Methods). Stacking and the single best model as further baselines.

## Mathematical formulations
W^{pDisc} = [countIn(p_i, E) / N | p_i in P] (Eq. `eq/ges_w`).

## Architecture
Base models are AutoGluon's (between 2 and 24 per dataset; 3 for Higgs, Table `tabel/data_overview`, l.843).

## Training protocol and hyperparameters
- AutoGluon run 4 h on 8 cores, 32-128 GB, per fold of the 71 AMLB classification datasets; ensembles fitted on the
  validation predictions of each fold and scored on validation and test; scores averaged over 10 folds (Sec.
  Experiments: CMA-ES vs. GES, l.183-188). *Stated*.
- Statistics: Friedman test with Nemenyi post hoc test at alpha 0.05 (l.193). *Stated*.
- Size of the validation predictions per fold: *unknown* from the sections read (AutoGluon's internal holdout or
  out-of-fold predictions).

## Published results
- Mean rank, CMA-ES against GES and SingleBest (Table `table/rank_change`, l.247-258), validation -> test: ROC AUC binary
  1.02 -> 1.83; ROC AUC multi-class 1.42 -> 2.12; balanced accuracy binary 1.00 -> 1.12; multi-class 1.03 -> 1.25.
- With GES-style normalization (Table `table/rank_change_2`, l.578-590): ROC AUC binary 1.63 -> 1.70.
- Higgs (OpenML task 360114: 1,000,000 rows, 29 columns; Table `tabel/data_overview`, l.843), test ROC AUC mean (±
  std over 10 folds) (Table `tabo/3`, l.1200): CMA-ES 0.8256 (± 0.0008); CMA-ES-ExplicitGES 0.8244 (± 0.0008); GES 0.8243
  (± 0.0008); SingleBest 0.8244 (± 0.0008); Stacking 0.8254 (± 0.0008). Balanced accuracy (Table `tabo/1`, l.1105): 0.7407
  to 0.7417.
Not full HIGGS and not this project's split; nothing added to `benchmarks/`.

## Ambiguities and reproduction notes
1. The OpenML Higgs task has 1M rows and 29 columns (28 features plus the target, inferred); AutoGluon fitted only 3
   base models there, so its ensembles have little to combine. The 0.825 level is a 1M-row, 4-hour AutoML result.
2. On Higgs the free CMA-ES weights did not over-fit (0.8256, best), unlike the benchmark-wide pattern: with 1M rows the
   validation predictions are large. The over-fitting result is an average over mostly small datasets.
3. Caruana et al. (2004), the GES paper, has no arXiv record and is not carded; its procedure is taken from this card's
   description (Sec. Preliminaries, l.270-286).

## Ideas to test
- **E045's ensemble weights.** Keep the registered fixed weights (half per architecture). If weights are ever fitted
  on validation, restrict them to non-negative values that sum to one on a coarse grid (GES-like, a few members), fit
  them on half of the validation rows and report the other half, since on most datasets free AUC-optimized weights
  ranked first on validation and lost on test (Table `table/rank_change`). Cost: minutes, no training.

## Citation

```bibtex
@InProceedings{Purucker2023CMAESFP,
 author = {Lennart Purucker and Joeran Beel},
 booktitle = {AutoML},
 pages = {1/1-23},
 title = {CMA-ES for Post Hoc Ensembling in AutoML: A Great Success and Salvageable Failure},
 year = {2023}
}
```

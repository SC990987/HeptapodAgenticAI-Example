---
type: paper
id: arxiv:2106.03253
title: 'Tabular Data: Deep Learning is Not All You Need'
authors: [Ravid Shwartz-Ziv, Amitai Armon]
year: 2021
venue: Information Fusion 81
doi: null
url: https://arxiv.org/abs/2106.03253v2
code: null
datasets: [11 tabular datasets incl. Kaggle Higgs Boson (ATLAS, 30 features, 800k),
  Covertype, Epsilon, YearPrediction]
tags: [tabular, gbdt, ensembles, xgboost, deep-learning, heterogeneous-ensemble]
relevance: medium
status: read
ingested: '2026-12-19'
version: v2
categories: [cs.LG]
source_sha256: d40ed57933a1d414efdbc5f2532d2c423428b595967ddafe626570665ced5c57
bibtex_source: s2
---

## TL;DR


> Abstract (verbatim): A key element in solving real-life data science problems is selecting the types of models to use. Tree ensemble models (such as XGBoost) are usually recommended for classification and regression problems with tabular data. However, several deep learning models for tabular data have recently been proposed, claiming to outperform XGBoost for some use cases. This paper explores whether these deep models should be a recommended option for tabular data by rigorously comparing the new deep models to XGBoost on various datasets. In addition to systematically comparing their performance, we consider the tuning and computation they require. Our study shows that XGBoost outperforms these deep models across the datasets, including the datasets used in the papers that proposed the deep models. We also demonstrate that XGBoost requires much less tuning. On the positive side, we show that an ensemble of deep models and XGBoost performs better on these datasets than XGBoost alone.

Summary: across 11 datasets, tuned XGBoost beat TabNet, NODE, DNF-Net and a 1D-CNN on datasets outside each model's own
paper, and an ensemble of the deep models with XGBoost (equal or validation-loss weights) was best overall (2.32%
average relative excess loss against 3.4% for XGBoost). The members were of comparable strength and of different
families. On the Kaggle Higgs Boson set (an ATLAS H -> tau tau dataset, not UCI HIGGS) the mixed ensemble was worse
than TabNet alone (cross-entropy 22.34 ± 0.81 against 21.14 ± 0.20). For HIGGS: evidence that mixing families helps
when each family is competitive; it says nothing for a member 0.04 AUC below the others.

## Claims
- **The mixed ensemble wins on average** (Sec. Do the deep models generalize well to other datasets?, l.262): "The
  ensemble of deep models and XGBoost outperformed the other models in most cases. For 7 of the 11 datasets, the
  ensemble of deep models or XGBoost was significantly better than the single deep models." (l.265): "The ensemble of
  all models was the best model with $2.32\%$ average relative increase ... XGBoost was the second best with $3.4\%$".
  *Shown* (Tables `table:results`, `table:compare`).
- **Both families are needed** (Sec. Do we need both XGBoost and deep networks?, l.388-390): "the ensemble of classical
  models performed much worse than the ensemble of deep networks and XGBoost. Additionally, the table shows that the
  ensemble of deep models alone (without XGBoost) did not provide good results." *Shown*, p < 0.005.
- **Weighting by validation loss and three members suffice** (Sec. Subset of models, l.400): "The best selection
  approach was averaging the predictions based on the models' validation loss. Only three models were needed to achieve
  almost optimal performance this way." *Shown* for one dataset (Shrutime, Fig. `fig:subset`).

## Methods and algorithms
Ensembles: uniform mixture (Eq. `eq:simple_method`) or validation-loss-weighted average (Eq. `eq:weighted_method`) of
TabNet, NODE, DNF-Net, 1D-CNN and XGBoost; "Simple Ensemble" = XGBoost + SVM + CatBoost (l.388).

## Mathematical formulations
p(y|x) = sum_k l_k^val p_k(y|x) (Eq. `eq:weighted_method`); the text calls l_k^val "the validation loss for the k-th
model" and says weights are "the normalized validation loss" (l.175), which as written would up-weight worse models
(Ambiguity 2).

## Architecture
The published architectures of each model, hyper-parameters from HyperOpt (1,000 steps per dataset, l.233).

## Training protocol and hyperparameters
- Splits as in each dataset's original paper; for random splits three repetitions, otherwise four seeds on one split
  (Sec. Implementation Details, l.236). *Stated*.
- Metric: cross-entropy for binary classification (l.238), test set, mean ± standard error. *Stated*.
- Deep models: Adam without schedules, batch size tuned, early stopping after 100 epochs without validation
  improvement (l.246-247). *Stated*.

## Published results
Table `table:results` (l.276-330), cross-entropy x 100 for Higgs (lower is better), mean ± SE: XGBoost 21.62 ± 0.33;
NODE 21.19 ± 0.69; DNF-Net 23.68 ± 0.83; TabNet 21.14 ± 0.20; 1D-CNN 22.33 ± 0.73; Simple Ensemble 22.46 ± 0.38; Deep
Ensemble w/o XGBoost 22.41 ± 0.54; Deep Ensemble w XGBoost 22.34 ± 0.81. (Scale inferred from the other binary columns;
the table caption does not state the units.)
Average relative excess over the best model per dataset (l.265): full ensemble 2.32%, XGBoost 3.4%, 1D-CNN 7.5%, TabNet
10.5%, DNF-Net 11.8%, NODE 14.2%.
Not UCI HIGGS: nothing added to `benchmarks/`.

## Ambiguities and reproduction notes
1. The "Higgs Boson" set is Kaggle's (30 features, 800k rows, Table `table:datastes`), i.e. the ATLAS HiggsML data, but
   the table names TabNet's paper as its source, which used UCI HIGGS (card arxiv:1908.07442). Either way it is not this
   project's data split.
2. Eq. `eq:weighted_method` weights each model by its validation loss; read literally that favours worse models. The
   intended normalization (inverse loss) is not specified.
3. Metric is log-loss, not AUC; ensembles' gains in log-loss include calibration effects that AUC ignores.

## Ideas to test
- **A GBDT member in the HIGGS ensemble: low prior.** The evidence for mixing families comes from members of comparable
  strength. On HIGGS the best GBDT reads about 0.857 AUC (card arxiv:1809.04559) against 0.899 for one MLP, and on the
  Kaggle Higgs column here the mixed ensemble lost to its best member. A screen costs a LightGBM fit on 10M rows (CPU,
  roughly an hour, not measured here) plus minutes on stored validation scores; decide with a weight fitted on one half
  of the validation rows and scored on the other.

## Citation

```bibtex
@Article{Shwartz-Ziv2021TabularDD,
 author = {Ravid Shwartz-Ziv and Amitai Armon},
 booktitle = {Information Fusion},
 journal = {Inf. Fusion},
 pages = {84-90},
 title = {Tabular Data: Deep Learning is Not All You Need},
 volume = {81},
 year = {2021}
}
```

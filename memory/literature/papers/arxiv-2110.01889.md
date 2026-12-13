---
type: paper
id: arxiv:2110.01889
title: 'Deep Neural Networks and Tabular Data: A Survey'
authors: [Vadim Borisov, Tobias Leemann, Kathrin Seßler, Johannes Haug, Martin Pawelczyk,
  Gjergji Kasneci]
year: 2021
venue: null
doi: 10.1109/TNNLS.2022.3229161
url: https://arxiv.org/abs/2110.01889v3
code: null
datasets: [HIGGS (UCI)]
tags: [tabular, survey, benchmark, higgs, context]
relevance: low
status: read
ingested: '2026-12-10'
version: v3
categories: [cs.LG]
source_sha256: a3e3bacf6f90124f64fdddbebe4582e9160fe7c04fcda9b369be3ea7ec0254d6
---

## TL;DR

> Abstract (verbatim): Heterogeneous tabular data are the most commonly used form of data and are essential for numerous critical and computationally demanding applications. On homogeneous data sets, deep neural networks have repeatedly shown excellent performance and have therefore been widely adopted. However, their adaptation to tabular data for inference or data generation tasks remains challenging. To facilitate further progress in the field, this work provides an overview of state-of-the-art deep learning methods for tabular data. We categorize these methods into three groups: data transformations, specialized architectures, and regularization models. For each of these groups, our work offers a comprehensive overview of the main approaches. Moreover, we discuss deep learning approaches for generating tabular data, and we also provide an overview over strategies for explaining deep models on tabular data. Thus, our first contribution is to address the main research streams and existing methodologies in the mentioned areas, while highlighting relevant challenges and open research questions. Our second contribution is to provide an empirical comparison of traditional machine learning methods with eleven deep learning approaches across five popular real-world tabular data sets of different sizes and with different learning objectives. Our results, which we have made publicly available as competitive benchmarks, indicate that algorithms based on gradient-boosted tree ensembles still mostly outperform deep learning models on supervised learning tasks, suggesting that the research progress on competitive deep learning models for tabular data is stagnating. To the best of our knowledge, this is the first in-depth overview of deep learning approaches for tabular data; as such, this work can serve as a valuable starting point to guide researchers and practitioners interested in deep learning with tabular data.

A survey with an open benchmark. On HIGGS (all 11M rows, stratified 5-fold cross-validation, 100 Optuna trials per
model) a tuned MLP reaches AUC 85.6 (%) and SAINT 88.3, against 85.9 for XGBoost. For I001: an independent,
hyperparameter-tuned MLP on (nearly) full HIGGS falls about 0.03 short of the 0.885 of Baldi et al., on a different
protocol whose MLP architecture and training length are not given in the text.

Note on locations: `labmind lit sections` indexed the IEEE template file of this source, so locations below are
line numbers in `literature_src/2110.01889v3/source/content.tex` and `source/experiment_results/results5.tex`.

## Claims
- **Only on HIGGS does a deep model beat the tree ensembles.** "For all but the very large HIGGS data set, the best
  scores are still obtained by boosted decision tree ensembles. [...] For the large-scale HIGGS, SAINT outperforms
  the classical machine learning approaches." (Sec. Open Performance Benchmark on Tabular Data, Results; content.tex
  l.1232). *Shown* in Table `tab:experiment_result`.
- **The plain MLP is below the boosted trees on HIGGS.** Table `tab:experiment_result` (rows in results5.tex): MLP
  Acc 77.1 ± 0.0, AUC 85.6 ± 0.0 (l.21); XGBoost 77.6 / 85.9 (l.11); CatBoost 77.5 / 85.8 (l.15); LightGBM
  77.1 / 85.5 (l.13); SAINT 79.8 / 88.3 (l.43). *Shown*.

## Methods and algorithms
Benchmark of classical models and eleven deep tabular models on five datasets with a shared tuning and
cross-validation protocol.

## Mathematical formulations
None needed for I001.

## Architecture
The MLP's depth, width and activation are not given in the text (code released by the authors, not read).

## Training protocol and hyperparameters
| item | value | status |
|---|---|---|
| data | HIGGS, "In total, HIGGS includes eleven million rows" (content.tex l.1121); the 21st variable binarized into a 3-group categorical (same line); 27 numerical + 1 categorical (Table `tab:tabular_datasets`) | stated |
| split | "(stratified) 5-fold cross-validation. We use the same fold splitting strategy for every data set." (caption of `tab:experiment_result`, content.tex l.1215) | stated; so about 8.8M training rows per fold, not the 10M/0.5M/0.5M split of Baldi et al. (inferred) |
| tuning | "we use the Optuna library with 100 iterations for each model to tune hyperparameters. Each hyperparameter configuration was cross-validated with five folds." (content.tex l.1219) | stated |
| preprocessing | "zero-mean, unit-variance normalization to the numerical features and an ordinal encoding to the categorical ones" (content.tex l.1222) | stated |
| optimizer, epochs, stopping, batch | not given in the text | unknown |
| runs | mean and standard deviation over the five folds (caption, l.1215) | stated |

## Published results
Table `tab:experiment_result` (content.tex l.1188-1217; rows in results5.tex), HIGGS, 5-fold CV mean ± sd, in %:
MLP 77.1 ± 0.0 accuracy, 85.6 ± 0.0 AUC; SAINT 79.8 ± 0.0 / 88.3 ± 0.0; XGBoost 77.6 ± 0.0 / 85.9 ± 0.0; CatBoost
77.5 ± 0.0 / 85.8 ± 0.0; LightGBM 77.1 ± 0.0 / 85.5 ± 0.0; TabNet 76.5 ± 1.3 / 84.9 ± 1.4; NODE 76.9 ± 0.1 /
85.4 ± 0.1. Not added to `benchmarks/higgs_baldi2014.yaml`: cross-validation folds, not the Table 1 split.

## Ambiguities and reproduction notes
- The MLP's architecture, optimizer, schedule and number of epochs are not in the text. A LaTeX comment in the source
  (content.tex l.809, not part of the published text) reads "20 Epochs, 10 percent as test data, 90 for training";
  whether it applies to the final benchmark is unknown.
- HIGGS has one feature recoded as categorical for this benchmark, so the inputs differ slightly from the 28 raw
  features used by Baldi et al.

## Ideas to test
None directly. It is a second independent data point that a tuned modern MLP on HIGGS lands near 0.856, far below
0.885, without isolating why; the published DN trained about 1000 epochs (card arxiv:1402.4735, Ambiguities 2).

## Citation

```bibtex
@article{Borisov2021Deep,
  title = {Deep Neural Networks and Tabular Data: A Survey},
  author = {Vadim Borisov and Tobias Leemann and Kathrin Seßler and Johannes Haug and Martin Pawelczyk and Gjergji Kasneci},
  year = {2021},
  eprint = {2110.01889},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG},
  doi = {10.1109/TNNLS.2022.3229161},
  journal = {IEEE Transactions on Neural Networks and Learning Systems},
  volume = {35},
  pages = {7499--7519}
}
```

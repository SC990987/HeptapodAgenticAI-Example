---
type: paper
id: arxiv:2003.06505
title: 'AutoGluon-Tabular: Robust and Accurate AutoML for Structured Data'
authors: [Nick Erickson, Jonas Mueller, Alexander Shirkov, Hang Zhang, Pedro Larroy,
  Mu Li, Alexander Smola]
year: 2020
venue: null
doi: null
url: https://arxiv.org/abs/2003.06505v1
code: null
datasets: [OpenML AutoML Benchmark (39 datasets incl. higgs 98K subset), 11 Kaggle competitions]
tags: [automl, stacking, bagging, ensemble-selection, tabular, kaggle, higgs-small-subset]
relevance: medium
status: read
ingested: '2026-12-19'
version: v1
categories: [stat.ML, cs.LG]
source_sha256: 16b8da17142d4f1213681601f1c6dd1ffe3afdaf13436e95bf15b0418fe30d5f
---

## TL;DR


> Abstract (verbatim): We introduce AutoGluon-Tabular, an open-source AutoML framework that requires only a single line of Python to train highly accurate machine learning models on an unprocessed tabular dataset such as a CSV file. Unlike existing AutoML frameworks that primarily focus on model/hyperparameter selection, AutoGluon-Tabular succeeds by ensembling multiple models and stacking them in multiple layers. Experiments reveal that our multi-layer combination of many models offers better use of allocated training time than seeking out the best. A second contribution is an extensive evaluation of public and commercial AutoML platforms including TPOT, H2O, AutoWEKA, auto-sklearn, AutoGluon, and Google AutoML Tables. Tests on a suite of 50 classification and regression tasks from Kaggle and the OpenML AutoML Benchmark reveal that AutoGluon is faster, more robust, and much more accurate. We find that AutoGluon often even outperforms the best-in-hindsight combination of all of its competitors. In two popular Kaggle competitions, AutoGluon beat 99% of the participating data scientists after merely 4h of training on the raw data.

Summary: AutoGluon-Tabular wins AutoML comparisons by multi-layer stacking (stackers reuse all base model types and see
the original features too), n-repeated k-fold bagging (stackers train only on out-of-fold predictions) and Caruana's
greedy ensemble selection as the last layer. Removing repetition, multi-layer stacking, bagging and the network one at a
time worsened the average rescaled loss from 0.166 to 0.220, 0.524, 0.720 and 0.817 (Table `tab:ablation_4h_mini`). On
the 98K-row OpenML higgs subset its test 1 - AUC is 0.182 (1 h) and 0.180 (4 h), mean over 10 splits. For HIGGS: the
stacking machinery exists to squeeze held-out predictions out of small data; with 10M training rows and a separate
500k validation split, the transferable part is a stacker or weight fit on out-of-fold predictions, never on the rows
used to score it.

## Claims
- **Stackers see the original features** (Sec. Multi-Layer Stack Ensembling, l.520): "our stacker models take as input
  not only the predictions of the models at the previous layer, but also the original data features themselves".
  *Stated* design.
- **Ensemble selection as the output layer, for robustness** (same section, l.523-526): "Our final stacking layer
  applies ensemble selection~\cite{caruana2004ensemble} to aggregate the stacker models' predictions in a weighted
  manner ... ensemble selection has been advocated for combining base models due to its resilience against
  over-fitting". *Stated*.
- **Stackers must train on out-of-fold predictions** (Sec. Repeated k-fold Bagging, l.563): "it is critical that
  higher-layer models are only trained upon lower-layer OOF predictions. Training upon in-sample lower-layer predictions
  could amplify over-fitting and introduce covariate shift at test-time." *Stated*.
- **OOF over-fitting through early stopping** (same section, l.567): "The training process of certain models can be
  influenced by OOF data through factors such as the early stopping criterion, which can lead to minor over-fitting in
  OOF predictions. However, a stacker model trained on over-fit lower layer predictions may over-fit more
  aggressively". Repeated bagging is the remedy, "particularly effective for smaller datasets" (l.573). *Stated*.
- **Every component helps** (Sec. Ablation Studies, l.965): "overall predictive performance dropped each time we
  removed the next feature in this list." *Shown* (Table `tab:ablation_4h_mini`, AutoML Benchmark, 4 h).

## Methods and algorithms
Base models (LightGBM, CatBoost, random forests, extra trees, k-NN, a tabular network) -> k-fold bagged, repeated n
times -> stacker layer(s) of the same model types on [features, OOF predictions] -> ensemble selection (greedy forward
selection with replacement, Caruana et al. 2004) as the final weighting.

## Mathematical formulations
None beyond the procedure.

## Architecture
The tabular network: per-feature embeddings for categoricals, MLP with skip connections (Sec. Neural Network); not read
in detail.

## Training protocol and hyperparameters
- AutoML Benchmark: 39 OpenML datasets, 10 train/test splits each, 1 h or 4 h per run; loss 1 - AUC for binary and
  log-loss for multi-class tasks (Sec. Setup, l.840-846). *Stated*.
- Kaggle benchmark: 11 competitions, predictions submitted to Kaggle, scored by leaderboard percentile (l.849-852).
  *Stated*.
- Defaults only, no per-dataset tuning (l.853-856). *Stated*.

## Published results
- Ablation, AutoML Benchmark 4 h (Table `tab:ablation_4h_mini`, l.985-1000), average rank / average rescaled loss:
  AutoGluon 1.93 / 0.166; NoRepeat 2.12 / 0.220; NoMultiStack 2.85 / 0.524; NoBag 3.91 / 0.720; NoNetwork 4.19 / 0.817.
- OpenML higgs (98,050 rows, 28 features; a HIGGS subset), test 1 - AUC, mean over 10 splits: 1 h (Table
  `tab:rawlossopenml1h`, l.1627) Auto-WEKA 0.355, auto-sklearn 0.189, TPOT 0.196, H2O 0.183, GCP-Tables 0.179,
  AutoGluon 0.182; 4 h (Table `tab:rawlossopenml4h`, l.1687) 0.212, 0.185, 0.195, failed, 0.177, 0.180. So the best AutoML
  stack reads about AUC 0.82 on this subset.
- higgs is among the larger datasets on which H2O hit a "cryptic error" (Sec. H2O AutoML Failures, l.1830).
Not full HIGGS; nothing added to `benchmarks/`.

## Ambiguities and reproduction notes
1. The higgs numbers are 98K-row OpenML splits, not the full 11M rows; with 10M training rows the variance reduction
   that bagging and stacking buy is much smaller (each base model already sees 100 times more data).
2. Ensemble selection's resilience to over-fitting is asserted with a citation (l.526), not shown in this paper; card
   arxiv:2307.00286 tests it against alternatives.

## Ideas to test
- **Stacking on HIGGS (a learned combiner over network scores): small expected gain, must be cross-fitted.** The only
  held-out rows here are the 500k validation rows. A combiner (weights, or a small logistic or tree stacker on the
  member logits plus the 28 features) would have to be fitted on one half of the validation rows and scored on the
  other half, swapping halves, with the final weights fitted on all of it and then frozen before the test look.
  Expected gain over fixed equal weights: below 0.0005 for two to six well-calibrated members (unknown; no HIGGS
  evidence). Cost: minutes on stored validation scores.

## Citation

```bibtex
@article{Erickson2020Autogluontabular,
  title = {AutoGluon-Tabular: Robust and Accurate AutoML for Structured Data},
  author = {Nick Erickson and Jonas Mueller and Alexander Shirkov and Hang Zhang and Pedro Larroy and Mu Li and Alexander Smola},
  year = {2020},
  eprint = {2003.06505},
  archivePrefix = {arXiv},
  primaryClass = {stat.ML}
}
```

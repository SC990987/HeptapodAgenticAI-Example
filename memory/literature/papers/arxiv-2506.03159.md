---
type: paper
id: arxiv:2506.03159
title: Bayes Error Rate Estimation in Difficult Situations
authors: [Lesley Wheat, Martin v. Mohrenschildt, Saeid Habibi]
year: 2025
venue: null
doi: null
url: https://arxiv.org/abs/2506.03159v3
code: null
datasets: [synthetic Monte Carlo scenarios (Gaussian; Gaussian mixture; hypersphere mixtures)]
tags: [bayes-error, knn, sample-complexity, ceiling]
relevance: medium
status: read
ingested: '2026-12-19'
version: v3
categories: [cs.LG, stat.ME, stat.ML]
source_sha256: 981d90f7bc2da4c9fbc27ca78728ddc26453175be6a38e8ef5c202f194f2f74b
---

## TL;DR


> Abstract (verbatim): The Bayes Error Rate (BER) is the fundamental limit on the achievable generalizable classification accuracy of any machine learning model due to inherent uncertainty within the data. BER estimators offer insight into the difficulty of any classification problem and set expectations for optimal classification performance. In order to be useful, the estimators must also be accurate with a limited number of samples on multivariate problems with unknown class distributions. To determine which estimators meet the minimum requirements for "usefulness", an in-depth examination of their accuracy is conducted using Monte Carlo simulations with synthetic data in order to obtain their confidence bounds for binary classification. To examine the usability of the estimators for real-world applications, new non-linear multi-modal test scenarios are introduced. In each scenario, 2500 Monte Carlo simulations per scenario are run over a wide range of BER values. In a comparison of k-Nearest Neighbor (kNN), Generalized Henze-Penrose (GHP) divergence and Kernel Density Estimation (KDE) techniques, results show that kNN is overwhelmingly the more accurate non-parametric estimator. In order to reach the target of an under 5% range for the 95% confidence bounds, the minimum number of required samples per class is 1000. As more features are added, more samples are needed, so that 2500 samples per class are required at only 4 features. Other estimators do become more accurate than kNN as more features are added, but continuously fail to meet the target range.

Summary: Monte Carlo study (2,500 simulations per scenario) of Bayes-error estimators for binary problems with known
answers. kNN is the most accurate non-parametric estimator, but reaching a 95% confidence range under 5% needs at
least 1,000 samples per class, and 2,500 per class at only 4 features; the sample-size guidance stops at 4 features.
Nothing here certifies a Bayes-error estimate at HIGGS's 28 features.

## Claims
- **kNN best** (Abstract, l.218): "results show that kNN is overwhelmingly the more accurate non-parametric estimator."
  *Shown* on the synthetic scenarios.
- **Sample sizes** (Abstract, l.220): "In order to reach the target of an under 5\% range for the 95\% confidence
  bounds, the minimum number of required samples per class is 1000. As more features are added, more samples are
  needed, so that 2500 samples per class are required at only 4 features." Summary list (l.2503-2505): 2 features 1000,
  3 features 2000, 4 features 2500 samples per class. *Shown*.
- **Estimates can undercut the Bayes error** (Summary, l.2515): "An estimator or classifier can report results lower
  than the BER on a dataset". *Shown*.
- **Same-distribution assumption** (Sec. Usability, l.2431): "all of these estimators do require that all of the data
  follows the same probability distribution." *Stated*.

## Methods and algorithms
kNN, Generalized Henze-Penrose (GHP), Gaussian KDE, CLAKDE and others (Sec. Estimators, l.1038-1626); 2,500 Monte
Carlo runs per scenario (Abstract).

## Mathematical formulations
Not copied.

## Architecture
Not applicable.

## Training protocol and hyperparameters
kNN with odd k from 1 to 199 (Table `table:estParam`). *Stated*.

## Published results
Sample-size guidance above; no real-data or HIGGS result.

## Ambiguities and reproduction notes
1. The largest feature count in the sample-size guidance is 4 (l.2505); the behaviour at 28 features is not reported in
   the sections read.
2. The paper advises reducing the data to its simplest form first (l.2517); a Bayes error of a reduced feature set is
   at least the Bayes error of the full set (inferred), so it cannot certify a ceiling for the full features.

## Ideas to test
- **None.** HIGGS has 5M+ rows per class, but at 28 features the paper gives no evidence that any estimator reaches a
  useful confidence range.

## Citation

```bibtex
@article{Wheat2025Bayes,
  title = {Bayes Error Rate Estimation in Difficult Situations},
  author = {Lesley Wheat and Martin v. Mohrenschildt and Saeid Habibi},
  year = {2025},
  eprint = {2506.03159},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG}
}
```

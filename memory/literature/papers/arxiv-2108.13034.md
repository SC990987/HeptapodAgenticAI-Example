---
type: paper
id: arxiv:2108.13034
title: Evaluating Bayes Error Estimators on Real-World Datasets with FeeBee
authors: [Cedric Renggli, Luka Rimanic, Nora Hollenstein, Ce Zhang]
year: 2021
venue: NeurIPS 2021 Datasets and Benchmarks
doi: null
url: https://arxiv.org/abs/2108.13034v2
code: null
datasets: [MNIST, CIFAR10, CIFAR100, IMDB, SST2, YELP]
tags: [bayes-error, estimator-evaluation, knn, ceiling]
relevance: medium
status: read
ingested: '2026-12-19'
version: v2
categories: [cs.LG]
source_sha256: b9edfdb4477f210d2fc8d2226f06bbd5eda714b8225349629408c12ade45c0f5
bibtex_source: s2
---

## TL;DR


> Abstract (verbatim): The Bayes error rate (BER) is a fundamental concept in machine learning that quantifies the best possible accuracy any classifier can achieve on a fixed probability distribution. Despite years of research on building estimators of lower and upper bounds for the BER, these were usually compared only on synthetic datasets with known probability distributions, leaving two key questions unanswered: (1) How well do they perform on real-world datasets?, and (2) How practical are they? Answering these is not trivial. Apart from the obvious challenge of an unknown BER for real-world datasets, there are two main aspects any BER estimator needs to overcome in order to be applicable in real-world settings: (1) the computational and sample complexity, and (2) the sensitivity and selection of hyper-parameters. In this work, we propose FeeBee, the first principled framework for analyzing and comparing BER estimators on any modern real-world dataset with unknown probability distribution. We achieve this by injecting a controlled amount of label noise and performing multiple evaluations on a series of different noise levels, supported by a theoretical result which allows drawing conclusions about the evolution of the BER. By implementing and analyzing 7 multi-class BER estimators on 6 commonly used datasets of the computer vision and NLP domains, FeeBee allows a thorough study of these estimators, clearly identifying strengths and weaknesses of each, whilst being easily deployable on any future BER estimator.

Summary: FeeBee evaluates Bayes-error estimators on real data by injecting controlled label noise and checking bounds over a
series of noise levels, using a known SOTA error as reference. Over seven estimators on six vision and NLP datasets
(mostly on pretrained embeddings), GHP and 1NN give the best lower bounds and no estimator wins on both bounds. kNN
bounds hold only asymptotically, and the framework needs a SOTA close to the Bayes error, which HIGGS does not have.

## Claims
- **Framework** (Abstract): "We achieve this by injecting a controlled amount of label noise and performing multiple
  evaluations on a series of different noise levels". *Shown*.
- **Needs a strong SOTA** (Sec. Evaluation Framework, Limitations, l.356): "The main limitation we see in \sysname is
  the need of having a relatively strong SOTA value." *Stated*.
- **Best estimators** (Conclusion, l.623): "GHP and 1NN are consistently outperforming the other lower bound estimators
  whilst enabling easy hyper-parameter selection on a single point estimate. We also observe that currently there does
  not exist an estimator that is able to simultaneously outperform other estimators on both lower and upper bound."
  *Shown* (Table `tbl:el_eu`, l.478).
- **kNN bounds are asymptotic** (Sec. BER estimators, l.441): "One major caveat of bounding the BER by any kNN accuracy
  method lies in the fact that the bounds hold only in the asymptotic regime." kNN-Extrapolate "requires the number of
  samples to be exponential in the input dimension" (same line). *Stated*.

## Methods and algorithms
Estimators: DE-kNN, KDE, GHP (Henze-Penrose divergence via minimum spanning tree), 1NN-kNN, 1NN, kNN, kNN-LOO,
kNN-Extrapolate (Sec. BER estimators, l.407-456). Feature transformations (pretrained embeddings) are part of the
evaluation (Appendix Feature Transformations).

## Mathematical formulations
Cover-Hart 1NN lower bound, Eq. `eqnMainEstimator` (l.442-446): $\hat R = R_{n,1}/(1+\sqrt{1-\frac{C R_{n,1}}{C-1}})$
with $R_{n,k}$ the kNN validation error; for $C=2$, $k>2$: $R_{n,k}/(1+\sqrt{1/k})$ (Eq. `eqnMainEstimatorKLarger1`).

## Architecture
Not applicable.

## Training protocol and hyperparameters
Hyperparameters per estimator in Table `tbl:hyper_parameters` (k in [1,10] or [2,100]; cosine or L2). *Stated*.

## Published results
Table `tbl:el_eu` (l.478) gives area scores $L_D(m)$ and $U_D(m)$ (lower is better), e.g. CIFAR10 kNN 0.03 (lower) and
0.15 (upper). These are areas, not Bayes errors. No tabular or HIGGS data.

## Ambiguities and reproduction notes
1. All bounds are on the 0-1 error; none bounds AUC.
2. On HIGGS (inferred): a kNN lower bound depends on the kNN error in whatever embedding is used; raw-feature kNN is far
   from network performance on the sister SUSY data (card `arxiv:1909.01464`, Table `real`), so the bound would be
   loose; in a learned embedding the bound inherits that network's limits.

## Ideas to test
- **Low priority:** a 1NN or kNN lower bound on HIGGS's error rate in the MLP's penultimate embedding (CPU, offline).
  It bounds the error rate from below, says nothing direct about AUC, and holds only asymptotically.

## Citation

```bibtex
@InProceedings{Renggli2021EvaluatingBE,
 author = {Cedric Renggli and Luka Rimanic and Nora Hollenstein and Ce Zhang},
 booktitle = {NeurIPS Datasets and Benchmarks},
 title = {Evaluating Bayes Error Estimators on Real-World Datasets with FeeBee},
 year = {2021}
}
```

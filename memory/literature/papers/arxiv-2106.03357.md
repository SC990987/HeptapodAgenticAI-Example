---
type: paper
id: arxiv:2106.03357
title: Evaluating State-of-the-Art Classification Models Against Bayes Optimality
authors: [Ryan Theisen, Huan Wang, Lav R. Varshney, Caiming Xiong, Richard Socher]
year: 2021
venue: NeurIPS 2021
doi: null
url: https://arxiv.org/abs/2106.03357v1
code: null
datasets: [MNIST and Fashion-MNIST (flow-generated synthetic versions)]
tags: [bayes-error, normalizing-flows, ceiling, dataset-hardness]
relevance: medium
status: read
ingested: '2026-12-19'
version: v1
categories: [stat.ML, cs.LG]
source_sha256: 07264010031a00de49a4246b61df2e1ec7cbfea04be9e2fd7f103aec8748e527
bibtex_source: s2
---

## TL;DR


> Abstract (verbatim): Evaluating the inherent difficulty of a given data-driven classification problem is important for establishing absolute benchmarks and evaluating progress in the field. To this end, a natural quantity to consider is the \emph{Bayes error}, which measures the optimal classification error theoretically achievable for a given data distribution. While generally an intractable quantity, we show that we can compute the exact Bayes error of generative models learned using normalizing flows. Our technique relies on a fundamental result, which states that the Bayes error is invariant under invertible transformation. Therefore, we can compute the exact Bayes error of the learned flow models by computing it for Gaussian base distributions, which can be done efficiently using Holmes-Diaconis-Ross integration. Moreover, we show that by varying the temperature of the learned flow models, we can generate synthetic datasets that closely resemble standard benchmark datasets, but with almost any desired Bayes error. We use our approach to conduct a thorough investigation of state-of-the-art classification models, and find that in some -- but not all -- cases, these models are capable of obtaining accuracy very near optimal. Finally, we use our method to evaluate the intrinsic "hardness" of standard benchmark datasets, and classes within those datasets.

Summary: Class-conditional normalizing flows give an approximate data distribution whose Bayes error can be computed
exactly, because the Bayes error is invariant under invertible maps and the flows' Gaussian base distributions admit
exact integration. Varying the temperature produces synthetic datasets of chosen difficulty; trained SOTA models come
close to the exact optimum on easy versions and fall short on harder ones. For HIGGS this gives the Bayes error of a
fitted proxy, not of HIGGS; the authors state there is no obvious way to tell how close the two are.

## Claims
- **Invariance** (Sec. Invariance of the Bayes Error, Proposition, l.272): "we can prove the Bayes error is invariant
  under invertible transformation." *Shown* (proof).
- **What is computed** (Introduction, l.166): "we propose to compute the \emph{exact Bayes error of an approximate
  distribution}." *Stated*.
- **SOTA against exact optimum** (Sec. Evaluating SOTA models against generated datasets, l.448): "Wide-ResNet and
  ConvNet are able to achieve close-to-optimal performance when the dataset is relatively easy, e.g., $\tau<1$ for
  MNIST and $\tau < 0.5$ for Fashion-MNIST. The gap becomes more significant when the dataset is harder". *Shown* in
  Fig. `fig:wrn-synthetic-data` (figure only; no numbers copied).
- **Main limitation** (Sec. Limitations, l.589): "a major limitation of our approach is that there isn't an immediately
  obvious way to assess how well the Bayes error of the approximate distribution $\Er_\Bay(\hat{p})$ estimates the true
  Bayes error $\Er_\Bay(p)$." *Stated*.
- **Scope** (Introduction, l.176): "The focus of this work is about the latter: the hardness caused by $p$" (not the
  hardness caused by a finite sample). *Stated*.

## Methods and algorithms
Class-conditional Glow flows with Gaussian base distributions $q_j(z)=\mathcal{N}(z;\mu_j,\Sigma)$; Bayes error of the
Gaussians by Holmes-Diaconis-Ross integration (Introduction, l.168); temperature of the base distribution varies the
Bayes error (Sec. Varying the Bayes error using temperature).

## Mathematical formulations
Bayes error invariant under invertible $T$: $\mathcal{E}_{Bayes}(p)=\mathcal{E}_{Bayes}(q)$ for $Z=T(X)$ (Proposition,
l.271-280).

## Architecture
Glow flows; not read in detail.

## Training protocol and hyperparameters
- Synthetic datasets of 60,000 training and 10,000 test samples (caption of Fig. `fig:wrn-synthetic-data`, l.441).
  *Stated*.
- Classifiers: Wide-ResNet-28-10 (Fashion-MNIST) and a ConvNet (MNIST) (same caption). *Stated*.

## Published results
Figures only in the sections read (`fig:wrn-synthetic-data`, `fig:fmnist-archs`); no numbers copied. No tabular or
HIGGS data.

## Ambiguities and reproduction notes
1. The quantity is the 0-1 Bayes error. The best AUC of the proxy is the AUC of its own likelihood ratio, which the
   sections read do not compute (inferred: it can be sampled from the flows).
2. The proxy's Bayes error inherits every misfit of the flow (Limitations, l.589).

## Ideas to test
- **HIGGS flow proxy (informational, not a ceiling).** Fit class-conditional flows to the 28 features, sample a
  synthetic HIGGS with a known optimum, and train the project's recipe on 10M synthetic rows: the gap between the
  recipe and the proxy's exact optimum measures how far this model family and data size fall short on a HIGGS-like
  distribution. Separately, the flows' likelihood ratio is itself a classifier on real HIGGS; its real validation AUC
  is an achievable number, not a bound. Cost: new code and flow training on 10M x 28; not a priority.

## Citation

```bibtex
@InProceedings{Theisen2021EvaluatingSC,
 author = {Ryan Theisen and Huan Wang and Lav R. Varshney and Caiming Xiong and Richard Socher},
 booktitle = {Neural Information Processing Systems},
 pages = {9367-9377},
 title = {Evaluating State-of-the-Art Classification Models Against Bayes Optimality},
 year = {2021}
}
```

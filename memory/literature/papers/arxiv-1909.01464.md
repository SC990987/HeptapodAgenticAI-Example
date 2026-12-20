---
type: paper
id: arxiv:1909.01464
title: Rates of Convergence for Large-scale Nearest Neighbor Classification
authors: [Xingye Qiao, Jiexin Duan, Guang Cheng]
year: 2019
venue: NeurIPS 2019
doi: null
url: https://arxiv.org/abs/1909.01464v2
code: null
datasets: [HTRU2, Gisette, Musk1, Musk2, Occupancy, Credit, SUSY (5M rows)]
tags: [knn, large-scale, divide-and-conquer, susy]
relevance: medium
status: read
ingested: '2026-12-19'
version: v2
categories: [stat.ML, cs.LG, math.ST]
source_sha256: 37776815e724c96257ace6cbd9205c6ff0cdf9d0c009d54904c306de6ca1c86d
bibtex_source: s2
---

## TL;DR


> Abstract (verbatim): Nearest neighbor is a popular class of classification methods with many desirable properties. For a large data set which cannot be loaded into the memory of a single machine due to computation, communication, privacy, or ownership limitations, we consider the divide and conquer scheme: the entire data set is divided into small subsamples, on which nearest neighbor predictions are made, and then a final decision is reached by aggregating the predictions on subsamples by majority voting. We name this method the big Nearest Neighbor (bigNN) classifier, and provide its rates of convergence under minimal assumptions, in terms of both the excess risk and the classification instability, which are proven to be the same rates as the oracle nearest neighbor classifier and cannot be improved. To significantly reduce the prediction time that is required for achieving the optimal rate, we also consider the pre-training acceleration technique applied to the bigNN method, with proven convergence rate. We find that in the distributed setting, the optimal choice of the neighbor $k$ should scale with both the total sample size and the number of partitions, and there is a theoretical upper limit for the latter. Numerical studies have verified the theoretical findings.

Summary: Divide-and-conquer nearest neighbours (bigNN): kNN on subsamples with majority voting keeps the oracle kNN's
convergence rate. On SUSY (5M rows, 18 features; Baldi et al.'s sister dataset to HIGGS) raw-feature kNN has test error
21.04% and OWNN 20.78% (Table `real`). No HIGGS result. It shows how far plain kNN on raw physics features sits, which
bears on kNN-based Bayes-error bounds.

## Claims
- **Rates** (Abstract): bigNN rates "are proven to be the same rates as the oracle nearest neighbor classifier and
  cannot be improved." *Shown* (theorems).
- **SUSY** (Table `real`, l.382-406): size 5000K, dim 18; risk (test error, %) bigNN 19.3103 / 21.6149 / 22.3197 at
  $\gamma$ = 0.1 / 0.2 / 0.3, oracle kNN 21.0381, oracle OWNN 20.7752. *Shown*.

## Methods and algorithms
Split the data into $s$ subsamples, run kNN with $k$ = oracle $k$ / $s$ on each, majority vote (Sec. Real data
examples, l.376).

## Mathematical formulations
Not copied.

## Architecture
Not applicable.

## Training protocol and hyperparameters
"The test sample sizes are set as $\min(1000,\mbox{total sample size}/5)$" (l.376); kNN and OWNN tuned by
cross-validation; averages "over 500 replications" (l.376). *Stated*.

## Published results
Table `real` as above. SUSY is not this project's task; nothing added to `benchmarks/`.

## Ambiguities and reproduction notes
1. With 1,000 test rows per replication, single-replication errors are noisy; the table reports averages.
2. bigNN beating oracle kNN on SUSY at $\gamma$ = 0.1 is not explained in the sections read.

## Ideas to test
- **None directly.** It argues against using raw-feature kNN error as the basis of a Bayes-error bound on HIGGS.

## Citation

```bibtex
@InProceedings{Qiao2019RatesOC,
 author = {Xingye Qiao and Jiexin Duan and Guang Cheng},
 booktitle = {Neural Information Processing Systems},
 title = {Rates of Convergence for Large-scale Nearest Neighbor Classification},
 year = {2019}
}
```

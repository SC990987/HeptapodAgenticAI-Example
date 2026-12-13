---
type: paper
id: arxiv:2006.10350
title: 'Kernel methods through the roof: handling billions of points efficiently'
authors: [Giacomo Meanti, Luigi Carratino, Lorenzo Rosasco, Alessandro Rudi]
year: 2020
venue: NeurIPS 2020 (arXiv comment)
doi: null
url: https://arxiv.org/abs/2006.10350v2
code: null
datasets: [HIGGS (UCI)]
tags: [kernel-methods, higgs, full-data-auc]
relevance: low
status: read
ingested: '2026-12-13'
version: v2
categories: [cs.LG, stat.ML]
source_sha256: d301b00d5b492782bfda9d17e5bf103272ba525340eccef7e04b2c8a71727175
---

## TL;DR

> Abstract (verbatim): Kernel methods provide an elegant and principled approach to nonparametric learning, but so far could hardly be used in large scale problems, since naïve implementations scale poorly with data size. Recent advances have shown the benefits of a number of algorithmic ideas, for example combining optimization, numerical linear algebra and random projections. Here, we push these efforts further to develop and test a solver that takes full advantage of GPU hardware. Towards this end, we designed a preconditioned gradient solver for kernel methods exploiting both GPU acceleration and parallelization with multiple GPUs, implementing out-of-core variants of common linear algebra operations to guarantee optimal hardware utilization. Further, we optimize the numerical precision of different operations and maximize efficiency of matrix-vector multiplications. As a result we can experimentally show dramatic speedups on datasets with billions of points, while still guaranteeing state of the art performance. Additionally, we make our software available as an easy to use library.

A GPU, out-of-core implementation of Falkon (Nystrom kernel ridge regression with a preconditioned conjugate
gradient solver) and a logistic-loss variant. On the full HIGGS data (11M rows, 28 features, random 80/20
train/test splits, 5 runs) it reports 1 - AUC = 0.1804 +- 0.0003 (AUC 0.820) for Falkon and 0.1787 +- 0.0002 (AUC
0.821) for logistic Falkon, against 0.1884 for GPflow and 0.1997 for GPyTorch. For this project it places tuned
large-scale kernel methods about 0.06 AUC below the 4-layer DN of arXiv:1402.4735: context, not a route to 0.893.

## Claims
- **Kernel methods reach AUC about 0.82 on full HIGGS.** Table `tbl:results1` (Sec. Large-scale experiments,
  source.tex l.760-800), HIGGS, 1 - AUC: Falkon 0.1804 +- 0.0003 in 443 +- 2 s; LogFalkon 0.1787 +- 0.0002 in
  2267 +- 5 s; GPyTorch 0.1997 +- 0.0004 in 2451 s; GPflow 0.1884 +- 0.0003 in 1174 +- 2 s; EigenPro "FAIL".
  *Shown*.
- **Runs and splits.** "Each experiment was run 5 times, varying the random train/test data split and the inducing
  points." (Sec. Large-scale experiments, l.745). "HIGGS has dimensions n = 1.1 x 10^7, d = 28 and a binary target.
  It was preprocessed to 0 mean and unit variance. Results are reported on a 80-20 split with 1 minus the AUC
  metric in Table 1 and with the binary classification error in Table 2." (App. Additional information on the
  datasets, l.956).
- **Classification error.** Table `tbl:results2` (App. Performance comparisons in a literature review, l.1104-1110):
  Falkon 25.78 +- 0.03 % against liquidSVM 32.87 %.
- **Precision matters slightly.** "Compared with the original Falkon library we report slightly higher error on
  HIGGS; this is attributable to the use of low-precision floating point numbers." (l.750).

## Methods and algorithms
Nystrom-approximated kernel ridge regression with m inducing points, solved by preconditioned conjugate gradient
on GPUs; LogFalkon replaces the squared loss with the logistic loss through a sequence of Newton steps (App.
Logistic Falkon Algorithm, not read).

## Mathematical formulations
Not needed for this project.

## Architecture
Gaussian kernel; HIGGS: m = 1.2e5 inducing points, sigma = 3.8, lambda = 3e-8, 10 epochs (Falkon); m = 1e5,
sigma = 5, lambda = 1e-9, 9 Newton steps (LogFalkon) (Table `tbl:hparams`, l.1007-1017).

## Training protocol and hyperparameters
| item | value | status |
|---|---|---|
| data | HIGGS, n = 1.1e7, d = 28 (App. datasets, l.956) | stated; Table `tbl:hparams` prints n as 11e7 (l.1002), a typo |
| split | random 80/20 train/test, re-drawn in each of 5 runs (l.745, l.956) | stated; about 8.8M training rows (inferred), not the 10M/0.5M/0.5M split of arXiv:1402.4735 |
| preprocessing | zero mean, unit variance (l.956) | stated |
| tuning | "We tuned the kernel length-scale, number of inducing points and regularization amount ... coarse to fine" (App. experimental settings, l.988) | stated; which data the tuning used is not given (unknown) |
| hardware | 2 Xeon 4116 CPUs, 2 Titan Xp GPUs, 256 GB RAM (l.743) | stated |
| runs | 5 (mean +- std) | stated |

## Published results
HIGGS (Table `tbl:results1`, l.760-800), test 1 - AUC, mean +- std over 5 random 80/20 splits: Falkon 0.1804 +-
0.0003; LogFalkon 0.1787 +- 0.0002; GPflow 0.1884 +- 0.0003; GPyTorch 0.1997 +- 0.0004. In AUC: 0.8196, 0.8213,
0.8116, 0.8003. Classification error, Falkon 25.78 +- 0.03 % (Table `tbl:results2`). Not added to `benchmarks/`:
random 80/20 splits, not the paper's split.

## Ambiguities and reproduction notes
1. Table `tbl:hparams` gives HIGGS n = 11e7 while the dataset appendix gives 1.1 x 10^7; the latter matches the UCI
   file (11M rows).
2. App. Relative impact of performance optimizations says "the HIGGS dataset has only 9 features" (l.887),
   contradicting d = 28 (l.956); 9 is the TAXI dimension in Table `tbl:hparams`. Not resolved; it does not affect
   the AUC numbers.
3. Whether hyperparameters were tuned on a validation split carved from the training part is not stated.

## Ideas to test
None. Large-scale kernel methods land near AUC 0.82 on full HIGGS, far below the DN; they are not candidates for
objective 2.

## Citation

```bibtex
@article{Meanti2020Kernel,
  title = {Kernel methods through the roof: handling billions of points efficiently},
  author = {Giacomo Meanti and Luigi Carratino and Lorenzo Rosasco and Alessandro Rudi},
  year = {2020},
  eprint = {2006.10350},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG}
}
```

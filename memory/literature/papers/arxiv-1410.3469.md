---
type: paper
id: arxiv:1410.3469
title: Enhanced Higgs to $τ^+τ^-$ Searches with Deep Learning
authors: [Pierre Baldi, Peter Sadowski, Daniel Whiteson]
year: 2014
venue: Phys. Rev. Lett. 114, 111801 (2015)
doi: 10.1103/PhysRevLett.114.111801
url: https://arxiv.org/abs/1410.3469v1
code: null
datasets: [H to tau tau (Baldi et al. 2014)]
tags: [hep, mlp, same-authors, context]
relevance: low
status: read
ingested: '2026-12-10'
version: v1
categories: [hep-ph, cs.LG, hep-ex]
source_sha256: 92278522c2864fa9e19c4f0f6607ba63bb9535656023539c951946ce9faadddb
---

## TL;DR

> Abstract (verbatim): The Higgs boson is thought to provide the interaction that imparts mass to the fundamental fermions, but while measurements at the Large Hadron Collider (LHC) are consistent with this hypothesis, current analysis techniques lack the statistical power to cross the traditional 5$σ$ significance barrier without more data. \emph{Deep learning} techniques have the potential to increase the statistical power of this analysis by \emph{automatically} learning complex, high-level data representations. In this work, deep neural networks are used to detect the decay of the Higgs to a pair of tau leptons. A Bayesian optimization algorithm is used to tune the network architecture and training algorithm hyperparameters, resulting in a deep network of eight non-linear processing layers that improves upon the performance of shallow classifiers even without the use of features specifically engineered by physicists for this application. The improvement in discovery significance is equivalent to an increase in the accumulated dataset of 25\%.

Same authors, same framework (Pylearn2/Theano, SGD with batch 100, a linear momentum ramp and per-update
learning-rate decay) on a different dataset: 80M simulated H→τ+τ− events. Checked for I001 because it is the
authors' next paper with this training recipe; it does not use the UCI HIGGS data and does not state a stopping
rule or training length.

## Claims
- **Recipe.** "Network parameters were trained using stochastic gradient descent with mini-batches of 100 examples.
  A momentum term increased linearly from an initial value to some final value over a specified number of epochs."
  (Methods). *Stated*; the same family as arXiv:1402.4735.
- **Large data makes optimization, not overfitting, the bottleneck.** "Our training data set is large, so the
  primary challenge is learning rather than avoiding overfitting." (Methods). Dropout and Gaussian activation noise
  "did not improve performance" (Methods). *Stated* for this dataset; consistent with I001's train ≈ val loss.
- **Ensembling five networks adds 0.001 AUC.** DNN 0.802 (s.d. 0.0001), DNN ensemble 0.803 (Results; Table
  `tab:auc`). *Shown*.

## Methods and algorithms
Deep ReLU networks with a logistic output and cross-entropy, hyperparameters chosen by Spearmint Bayesian
optimization over depth, width, learning-rate decay factor, initial and final momentum, and epochs to momentum
saturation (Methods).

## Mathematical formulations
None needed for I001.

## Architecture
Best network: "eight layers, with 274 hidden units in each of the seven hidden layers" (Methods).

## Training protocol and hyperparameters
| item | value | status |
|---|---|---|
| data | 80M H→τ+τ− events; tuning on 40M training and 10M held-out examples; test AUC on 10 million points (Results; Table `tab:auc` caption) | stated |
| optimizer | SGD, batch 100, initial lr 0.01, lr decay ×1/1.00000051371 per update, momentum 0 → 0.996 by epoch 13 (Methods) | stated |
| init | N(0, 0.1) first layer, N(0, 0.001) last, 1/√fan-in otherwise (Methods) | stated |
| tuning objective | "The test cross-entropy error was used as the objective function for the Bayesian optimization." (Methods) | stated |
| stopping rule, epochs | not given | unknown |
| runs | five, with random train/test splits and initializations (Results) | stated |

## Published results
Table `tab:auc` (Results), test AUC, mean (s.d.) over 5 runs, complete features: NN 0.797 (0.0004), NN ensemble
0.798, DNN 0.802 (0.0001), DNN ensemble 0.803. Different dataset from I001; not comparable with Table 1 of
arXiv:1402.4735.

## Ambiguities and reproduction notes
- No stopping rule or training length, so this paper cannot settle how long the authors' networks trained.
- Hyperparameters were tuned on the test cross-entropy (Methods), so its test numbers are optimistic.

## Ideas to test
None for I001 beyond context: same authors, same recipe, and their statement that with this much data the problem
is optimization rather than overfitting.

Contrast, 2026-12-13: the statement holds for the project's SGD DNs (E003; BCE of the final weights on 500k training
rows 0.0045-0.0063 below validation, E006) but not for AdamW MLPs of 1.1-4.2M parameters at batch 1024, which
memorize the 10M training rows within 40 epochs (gap 0.048-0.41, E006). The paper's statement concerns its own 40M
training rows of H→τ+τ− events (Training protocol table, data row); that SGD DNs do not overfit 10M HIGGS rows is the project's
measurement (E003, E006), not this paper's, and it holds for that recipe only. (Corrected 2026-12-14: four cards had
cited this card for "not overfitting at 10M rows".)
- **I002 (2026-12-14):** the negative result for dropout and Gaussian activation noise (Claims) came from SGD networks
  that were not overfitting ("the primary challenge is learning rather than avoiding overfitting", Methods). It does
  not predict their effect on the AdamW recipe of q006, which does overfit at 10M rows (I002). It does say that the
  regularizers should be judged at the recipe's own optimum: a regularizer that helps the modern MLP need not help the
  DN.

## Citation

```bibtex
@article{Baldi2014Enhanced,
  title = {Enhanced Higgs Boson to $\tau^+\tau^-$ Search with Deep Learning},
  author = {Pierre Baldi and Peter Sadowski and Daniel Whiteson},
  journal = {Phys. Rev. Lett.},
  volume = {114},
  number = {11},
  pages = {111801},
  year = {2015},
  doi = {10.1103/PhysRevLett.114.111801},
  eprint = {1410.3469},
  archivePrefix = {arXiv},
  primaryClass = {hep-ph}
}
```

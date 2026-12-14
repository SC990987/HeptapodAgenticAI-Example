---
type: paper
id: arxiv:1705.08292
title: The Marginal Value of Adaptive Gradient Methods in Machine Learning
authors: [Ashia C. Wilson, Rebecca Roelofs, Mitchell Stern, Nathan Srebro, Benjamin
    Recht]
year: 2017
venue: NIPS 2017
doi: null
url: https://arxiv.org/abs/1705.08292v2
code: null
datasets: [CIFAR-10, War and Peace, Penn Treebank]
tags: [adam, sgd, adaptive-optimizers, generalization]
relevance: medium
status: read
ingested: '2026-12-14'
version: v2
categories: [stat.ML, cs.LG]
source_sha256: 0029b733a466f87e8cd1593eb02f629c6cdf968bc6181d7299077748f2ff4de9
bibtex_source: s2
---

## TL;DR

> Abstract (verbatim): Adaptive optimization methods, which perform local optimization with a metric constructed from the history of iterates, are becoming increasingly popular for training deep neural networks. Examples include AdaGrad, RMSProp, and Adam. We show that for simple overparameterized problems, adaptive methods often find drastically different solutions than gradient descent (GD) or stochastic gradient descent (SGD). We construct an illustrative binary classification problem where the data is linearly separable, GD and SGD achieve zero test error, and AdaGrad, Adam, and RMSProp attain test errors arbitrarily close to half. We additionally study the empirical generalization capability of adaptive methods on several state-of-the-art deep learning models. We observe that the solutions found by adaptive methods generalize worse (often significantly worse) than SGD, even when these solutions have better training performance. These results suggest that practitioners should reconsider the use of adaptive methods to train neural networks.

Summary: on image classification, character-level language modelling and parsing, networks trained with AdaGrad,
RMSProp or Adam generalized worse than the same networks trained with SGD or heavy-ball momentum, even at equal or
lower training loss; Adam often reached its best development score early and kept improving on the training set
afterwards. It predates decoupled weight decay (AdamW), which its authors' successors credit with closing much of the
gap (card arxiv:1711.05101, l.84). Relevant to I002's candidate cause 3 (optimizer); no tabular data.

## Claims
- **Adaptive methods generalize worse** (Sec. "Deep Learning Experiments", l.264): "(\emph{i}) Adaptive methods find
  solutions that generalize worse than those found by non-adaptive methods. (\emph{ii}) Even when the adaptive methods
  achieve the \emph{same training loss or lower} than non-adaptive methods, the development or test performance is
  worse. (\emph{iii}) Adaptive methods often display faster initial progress on the training set, but their
  performance quickly plateaus on the development set." *Shown* on four tasks, 5 runs each.
- **CIFAR-10 numbers** (Sec. "Convolutional Neural Network", l.316): "The best overall test error found by a
  non-adaptive algorithm, SGD, was $7.65\pm0.14\%$, whereas the best adaptive method, RMSProp, achieved a test error
  of $9.60\pm0.19\%$." *Shown*.
- **Adam peaks early on the development set and keeps fitting the training set** (Sec. "Discriminative Model.",
  l.342): "Adam achieved its best development F1 of 91.11 quite early, after just 6 epochs, whereas SGD took 18
  epochs to reach this value and didn't reach its best F1 of 91.24 until epoch 31. On the other hand, Adam continued
  to improve on the training set well after its best development performance was obtained, while the peaks for SGD
  were more closely aligned." *Shown* (one task).
- **Tuning matters for Adam too** (l.264): "(\emph{iv}) Though conventional wisdom suggests that Adam does not require
  tuning, we find that tuning the initial learning rate and decay scheme for Adam yields significant improvements over
  its default settings in all cases." *Shown*.
- **Constructed example** (Abstract): on a linearly separable problem "GD and SGD achieve zero test error, and
  AdaGrad, Adam, and RMSProp attain test errors arbitrarily close to half." *Proved* for that construction.

## Methods and algorithms
Same architectures trained with SGD, heavy ball (HB), AdaGrad, RMSProp and Adam; step size tuned on a logarithmic grid
of five values, extended when the best was at an edge; decay either on development stalls (dev-decay) or every k
epochs (fixed-decay) (Sec. "Hyperparameter Tuning", l.284-292).

## Mathematical formulations
Generic update with preconditioner H_k and momentum (Table `table:update`); the adaptive methods set G_k from squared
gradients (AdaGrad sum, RMSProp/Adam EMA with beta2).

## Architecture
C1: VGG+BN+Dropout on CIFAR-10 (cifar.torch); L1: 2-layer LSTM (torch-rnn) on War and Peace; L2: 2-layer LSTM +
feed-forward span parser (DyNet) on Penn Treebank; L3: 3-layer LSTM generative parser (TensorFlow) (Table
`tab:model-summaries`).

## Training protocol and hyperparameters
- Runs: "We conduct each experiment 5 times from randomly initialized starting points" (l.262). *Stated*.
- Selection: best peak development performance at the end of a fixed epoch budget; for CIFAR-10, which has no
  development set, the lowest training loss (l.262). *Stated*.
- Budgets: 200 epochs for War and Peace (Sec. "Character-Level Language Modeling"); 50 epochs for the discriminative
  parser and 100 for the generative parser (Sec. "Constituency Parsing"). *Stated*. CIFAR-10 budget: *inferred* from
  the figures to be about 250 epochs (not read as a number).
- Weight decay: no decoupled weight decay (the paper predates AdamW); the regularization settings of each repository
  were kept (*inferred* from "minimal changes to the architectures", Sec. "Deep Learning Experiments").
- Batch sizes: those of the code repositories (*unknown* from the text read).

## Published results
Not tabular, not HIGGS; nothing comparable with this project's metrics, nothing added to `benchmarks/`.
- CIFAR-10 test error: SGD 7.65 +- 0.14%, best adaptive (RMSProp) 9.60 +- 0.19% (5 runs, l.316).
- War and Peace: SGD lowest test loss 1.212 +- 0.001 (l.330).
- Discriminative parsing development F1: Adam best 91.11 at epoch 6; SGD best 91.24 at epoch 31 (l.342).

## Ambiguities and reproduction notes
1. Adam here is coupled-L2 Adam, not AdamW. The AdamW paper reports that decoupling "substantially improves Adam's
   generalization performance, allowing it to compete with SGD with momentum on image classification datasets"
   (card arxiv:1711.05101, source l.84). How much of the gap reported here survives with AdamW and a properly sized
   decay is open; for I002 the decay arms (cards arxiv:2405.13698, arxiv:2509.14786) come first for that reason.
2. CIFAR-10 settings were chosen on training loss, not on held-out data (l.262).

## Ideas to test
- **I002: SGD with momentum at batch 1024 (2026-12-14).** Candidate cause 3 of I002 (AdamW at batch 1024 lacks the
  implicit regularization of the DN's SGD) is confounded with width, activation, batch and decay. One arm isolates
  the optimizer: the 5x512 SiLU network, batch 1024, cosine schedule, 40 epochs, with `optim.name: sgd`, momentum 0.9,
  a short lr grid (the paper's lesson: tune the step size and keep the best inside the grid, l.284-292), and the
  weight decay of the best AdamW arm translated into SGD's coupled form. Config only; 0.3 h per seed per lr value.
  Expected: if SGD's final-weights val BCE gap shrinks toward the DN's while AdamW's does not, the optimizer is part
  of the cause; the parsing result (Adam peaks at epoch 6 and keeps fitting the training set) is the I002
  pattern (l.342). Lower priority than the decay arms, because the gap this paper measured predates decoupled decay
  (Ambiguities 1).
- **I003:** SGD has no second-moment state, so the "AdamW second moments zero" failure cannot occur, but a dead layer
  stays dead under any optimizer; the normalization and residual fixes remain I003's candidates.

## Citation

```bibtex
@inproceedings{Wilson2017TheMV,
  title = {The Marginal Value of Adaptive Gradient Methods in Machine Learning},
  author = {Ashia C. Wilson and Rebecca Roelofs and Mitchell Stern and Nathan Srebro and Benjamin Recht},
  booktitle = {Advances in Neural Information Processing Systems (NIPS)},
  volume = {30},
  year = {2017},
  eprint = {1705.08292},
  archivePrefix = {arXiv}
}
```

---
type: paper
id: arxiv:2007.00151
title: Early-Learning Regularization Prevents Memorization of Noisy Labels
authors: [Sheng Liu, Jonathan Niles-Weed, Narges Razavian, Carlos Fernandez-Granda]
year: 2020
venue: NeurIPS 2020
doi: null
url: https://arxiv.org/abs/2007.00151v2
code: https://github.com/shengliu66/ELR
datasets: [CIFAR-10, CIFAR-100, Clothing1M, WebVision]
tags: [noisy-labels, memorization, early-learning, regularization]
relevance: low
status: read
ingested: '2026-12-14'
version: v2
categories: [cs.LG, cs.CV, stat.ML]
source_sha256: 2ff932860c9f0eee19d2dcfb08ad2c4834dd299a53278e6ae9df54cca9489883
bibtex_source: s2
---

## TL;DR

> Abstract (verbatim): We propose a novel framework to perform classification via deep learning in the presence of noisy annotations. When trained on noisy labels, deep neural networks have been observed to first fit the training data with clean labels during an "early learning" phase, before eventually memorizing the examples with false labels. We prove that early learning and memorization are fundamental phenomena in high-dimensional classification tasks, even in simple linear models, and give a theoretical explanation in this setting. Motivated by these findings, we develop a new technique for noisy classification tasks, which exploits the progress of the early learning phase. In contrast with existing approaches, which use the model output during early learning to detect the examples with clean labels, and either ignore or attempt to correct the false labels, we take a different route and instead capitalize on early learning via regularization. There are two key elements to our approach. First, we leverage semi-supervised learning techniques to produce target probabilities based on the model outputs. Second, we design a regularization term that steers the model towards these targets, implicitly preventing memorization of the false labels. The resulting framework is shown to provide robustness to noisy annotations on several standard benchmarks and real-world datasets, where it achieves results comparable to the state of the art.

Summary: under label noise, networks first fit the correctly labelled examples ("early learning") and later memorize
the wrong labels; ELR adds a term that pulls each prediction toward a running average of the model's own past
predictions, which keeps the gradient on clean examples and cancels it on mislabelled ones. Large gains on CIFAR with
synthetic flips (e.g. 40% symmetric noise on CIFAR-10: 89.15 against 81.88 for cross-entropy). For I002 its key
assumption fails: it needs a true class that dominates the early predictions, while HIGGS has fractional P(y|x)
everywhere (Ambiguities 1).

## Claims
- **Early learning, then memorization** (Abstract): "deep neural networks have been observed to first fit the
  training data with clean labels during an ``early learning'' phase, before eventually memorizing the examples with
  false labels. We prove that early learning and memorization are fundamental phenomena in high-dimensional
  classification tasks, even in simple linear models". *Proved* for a linear model (Appendix "Theoretical analysis of
  early learning and memorization in a linear model"); *shown* empirically for deep networks.
- **The assumption ELR relies on** (Sec. "Early-learning regularization", l.348): "Due to the early-learning
  phenomenon, we assume that at the beginning of the optimization process the targets do not overfit the noisy
  labels." and (l.385) "If $c^{\ast}$ is the true class, then the $c^{\ast}$th entry of $\vq^{[i]}$ tends to be
  dominant during early-learning." *Stated assumption*.
- **Results** (Table `tab:results_loss_correction_methods`, l.409-444): ELR beats cross-entropy and other loss
  corrections at every noise level on CIFAR-10 and CIFAR-100, "computed over five noise realizations" (caption). *Shown*.
- **Cost** (Appendix "Training Time Analysis", Table `tab:training_time`): 1.1 h for ELR against 2.3 h for ELR+ and
  5.4 h for DivideMix on CIFAR-10 with 40% symmetric noise. *Shown*.

## Methods and algorithms
Loss = cross-entropy + (lambda/n) sum_i log(1 - <p_i, q_i>), with q_i a temporal ensemble (running average with
momentum beta) of the model's own outputs for example i (Sec. "Target estimation", l.391-449). ELR+ adds a weight
average of the model for the targets, two networks and mixup.

## Mathematical formulations
- Eq. `eq:ELR` (l.350): L_ELR = L_CE + (lambda/n) sum_i log(1 - <p^[i], q^[i]>).
- Eq. `eq:moving_average` (Sec. "Target estimation"): q^[i](k) = beta q^[i](k-1) + (1 - beta) p^[i](k).
- Lemma `lemma:ELR_gradient` (Sec. "Early-learning regularization"): the gradient adds lambda g^[i] to (p^[i] -
  y^[i]), with g pointing toward the dominant entry of the target.

## Architecture
ResNet-34 on CIFAR-10/100 for ELR; PreActResNet-18, ResNet-50 and InceptionResNetV2 for ELR+ (Appendix "Training
Procedure", Table `tab:ELR_plus_hyperparameters`).

## Training protocol and hyperparameters
- CIFAR-10/100 (ELR): SGD momentum 0.9, weight decay 0.001, batch 128, 120 (CIFAR-10) or 150 (CIFAR-100) epochs, lr
  0.02 divided by 100 at epochs 40 and 80 (CIFAR-10) (Appendix "Training Procedure", l.1333-1347). *Stated*.
- Hyperparameters chosen on a validation set: beta in {0.5, 0.7, 0.9, 0.99}, lambda in {1, 3, 5, 7, 10}; selected
  beta 0.7, lambda 3 for symmetric noise on CIFAR-10 (Appendix "Hyperparameters selection", l.1347-1376). *Stated*.
- Noise: synthetic symmetric (uniform flips) and asymmetric (class-dependent flips) label noise; five noise
  realizations (Table caption). *Stated*.

## Published results
Test accuracy on clean test sets, mean +- std over five noise realizations (Table
`tab:results_loss_correction_methods`). CIFAR-10, symmetric noise 20/40/60/80%: cross-entropy 86.98 +- 0.12 / 81.88 +-
0.29 / 74.14 +- 0.56 / 53.82 +- 1.04; ELR 91.16 +- 0.08 / 89.15 +- 0.17 / 86.12 +- 0.49 / 73.86 +- 0.61. CIFAR-100,
same levels: cross-entropy 58.72 +- 0.26 / 48.20 +- 0.65 / 37.41 +- 0.94 / 18.10 +- 0.82; ELR 74.21 +- 0.22 / 68.28 +-
0.31 / 59.28 +- 0.67 / 29.78 +- 0.56. Not tabular, not HIGGS; nothing added to `benchmarks/`.

## Ambiguities and reproduction notes
1. **The noise model does not match HIGGS.** ELR assumes every example has a true class c* that the early model
   predicts (l.385), with some labels flipped away from it. HIGGS labels are not flipped: each event's label is its
   true generator class, and the uncertainty is the overlap of the classes, P(y = 1 | x) strictly between 0 and 1.
   For two classes the ELR term log(1 - <p, q>) is minimized by pushing p toward 1 where q > 0.5 and toward 0 where
   q < 0.5 (since <p, q> = p q + (1 - p)(1 - q) is linear in p with slope 2q - 1), i.e. toward confident predictions
   wherever the early targets lean one way. On overlapping classes that is overconfidence, which raises the BCE that
   I002 measures. This is an inference from Eq. `eq:ELR`, not tested in the paper.
2. ELR keeps a target per training example: 10M floats for HIGGS (40 MB), cheap; the cost is not the obstacle.

## Ideas to test
- **I002: not recommended (2026-12-14).** The early-learning picture matches I002's shape (val AUC peaks at epochs
  11-29, training AUC keeps rising), but ELR's remedy assumes a clean label behind the noise (Ambiguities 1). With
  overlapping classes it would push predictions toward 0 or 1 and raise val BCE. The variance-reducing fixes that do
  not assume clean labels (weight decay, dropout, symmetry augmentation, weight averaging) rank above it. If tried
  at all, a soft-target variant (cross-entropy toward a mix of the label and the model's running prediction) is the
  version consistent with fractional P(y|x), and the paper reports that a KL-to-targets variant overfits the targets
  (Appendix "Regularization Based on Kullback-Leibler Divergence").
- **I003:** no bearing.

## Citation

```bibtex
@inproceedings{Liu2020EarlyLearningRP,
  title = {Early-Learning Regularization Prevents Memorization of Noisy Labels},
  author = {Sheng Liu and Jonathan Niles-Weed and Narges Razavian and Carlos Fernandez-Granda},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  volume = {33},
  year = {2020},
  eprint = {2007.00151},
  archivePrefix = {arXiv}
}
```

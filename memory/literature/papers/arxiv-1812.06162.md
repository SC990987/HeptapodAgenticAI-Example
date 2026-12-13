---
type: paper
id: arxiv:1812.06162
title: An Empirical Model of Large-Batch Training
authors: [Sam McCandlish, Jared Kaplan, Dario Amodei, OpenAI Dota Team]
year: 2018
venue: null
doi: null
url: https://arxiv.org/abs/1812.06162v1
code: null
datasets: []
tags: [batch-size, gradient-noise-scale, optimization]
relevance: medium
status: read
ingested: '2026-12-13'
version: v1
categories: [cs.LG, stat.ML]
source_sha256: 047af8b292770dc575d52ee028270015935b2aa069bf113f01ca49ad04db2216
---

## TL;DR

> Abstract (verbatim): In an increasing number of domains it has been demonstrated that deep learning models can be trained using relatively large batch sizes without sacrificing data efficiency. However the limits of this massive data parallelism seem to differ from domain to domain, ranging from batches of tens of thousands in ImageNet to batches of millions in RL agents that play the game Dota 2. To our knowledge there is limited conceptual understanding of why these limits to batch size differ or how we might choose the correct batch size in a new domain. In this paper, we demonstrate that a simple and easy-to-measure statistic called the gradient noise scale predicts the largest useful batch size across many domains and applications, including a number of supervised learning datasets (MNIST, SVHN, CIFAR-10, ImageNet, Billion Word), reinforcement learning domains (Atari and Dota), and even generative model training (autoencoders on SVHN). We find that the noise scale increases as the loss decreases over a training run and depends on the model size primarily through improved model performance. Our empirically-motivated theory also describes the tradeoff between compute-efficiency and time-efficiency, and provides a rough model of the benefits of adaptive batch-size training.

Summary: defines the gradient noise scale (the batch size at which gradient noise and signal are comparable) and
shows across image, generative and RL tasks that it predicts the critical batch size, beyond which larger batches
stop reducing the number of optimizer steps. It gives a cheap unbiased estimator from gradient norms at two batch
sizes. No tabular or physics task. For this project it frames whether batch 1024 (modern recipe) or batch 100
(paper protocol) wastes data or steps, and why late training tolerates larger batches.

## Claims

- **Tradeoff law** (Sec. "Predictions for Data/Time Efficiency Tradeoffs", eq. tradeoff-eqn, source l.203):
  S/S_min - 1 = (E/E_min - 1)^{-1}; B_crit = E_min / S_min, and "Our model predicts $\mathcal{B}_{{\rm crit}} \approx
  \mathcal{B}_{{\rm noise}}$" (l.209). At B = B_crit, training takes "twice as many passes through the training data
  as an optimally data-efficient (small-batch) run would take, and twice as many optimization steps as an optimally
  time-efficient (large-batch) run" (l.211).
- **Noise scale grows during training** (Sec. "Expected Patterns in the Noise Scale", l.234): "Since $|G|$ decreases
  as we approach the minimum of a smooth loss, we would expect $\mathcal{B}$ to increase during neural network
  training." Measured (App. "Dynamically Varying the Batch Size", l.644): noise scales and B_crit "all increase by at
  least an order of magnitude during training".
- **Weak model-size dependence** (l.235): "The number of model parameters in the neural network cancels in the noise
  scale, so we do not expect $\mathcal{B}$ to exhibit a strong dependence on model size (at fixed loss)."
- **Too small an lr inflates the measurement** (l.236): "The noise scale will be artificially inflated if the learning
  rate is too small".
- **Adam case** (Sec. "Supervised Learning", l.294): for SVHN with Adam, "$\CB_{\rm simple}$ provides a very accurate
  prediction for $\CB_{\rm crit}$."
- **Dynamic batch size gains are modest** (l.644): "the predicted gains are relatively modest unless the
  $\CB_{crit}$ changes greatly during training, although preliminary empirical tests suggest the benefits may be
  larger than predicted."
- **Generalization caveat** (Sec. "Assumptions and Caveats", l.223): the analysis "says nothing about
  generalization"; it cites Shallue et al. (card `arxiv:1811.03600`) as finding "no evidence of a generalization gap
  when hyperparameters are properly tuned."

## Methods and algorithms

- Optimal step and loss improvement with batch B (eq. batch-equation, l.160): Delta L_opt(B) = Delta L_max /
  (1 + B_noise / B).
- Noise scales (eq. noise-scale l.164; eq. SimplestNoiseScale l.187): B_noise = tr(H Sigma) / (G^T H G);
  B_simple = tr(Sigma) / |G|^2.
- Estimator with no overhead (App. "Unbiased Estimate of the Simple Noise Scale", eq. easy-noise-measurement,
  l.419-422): from squared gradient norms at B_small and B_big,
  |G|^2 ~ (B_big |G_Bbig|^2 - B_small |G_Bsmall|^2) / (B_big - B_small) and
  tr(Sigma) ~ (|G_Bsmall|^2 - |G_Bbig|^2) / (1/B_small - 1/B_big); keep separate exponential moving averages of both
  and take their ratio (l.430). Measure on "a run with a well-tuned learning rate" (l.432).
- Optimal dynamic batch size (eq. best-variable-batch-size, l.663): B(s) = sqrt(r B(s)), i.e. batch proportional to
  the square root of the noise scale.
- Temperature (App. "Temperature and the Noise Scale", l.583-589): the noise scale depends on lr and batch roughly
  through T = epsilon / epsilon_max(B), approximately epsilon / B for SGD at small batch.

## Mathematical formulations

B_simple = tr(Sigma) / |G|^2 (eq. SimplestNoiseScale, l.187); (S/S_min - 1)(E/E_min - 1) = 1 (eq. tradeoff-eqn,
l.203).

## Architecture

Not applicable (tasks: CNNs on MNIST/SVHN, ResNet-32 on CIFAR-10, ResNet-50 on ImageNet, generative and RL models;
Sec. Results l.290-335).

## Training protocol and hyperparameters

| Item | Value | Status |
|---|---|---|
| Noise-scale measurement | single run per task with a well-optimized lr; EMAs of the two estimators (l.430-432) | stated |
| B_crit measurement | systematic batch-size searches and Pareto fronts (App. l.434-459) | stated |
| Tabular / HIGGS-like task | none | stated (by absence) |

## Published results

ImageNet (ResNet-50, momentum, lr decayed three times): "the noise scale varies from 2,000 to 100,000 in the main
phase of training" (l.297). No number transfers to HIGGS: the noise scale is task-dependent ("more complex image
datasets have larger noise scales in a way that is not directly determined by dataset size", l.300).

## Ambiguities and reproduction notes

1. The theory is about optimizing the training loss; for a 10M-row dataset that is far from overfitting this is the
   relevant quantity, but AUC on held-out data is the target.
2. The noise scale must be measured on the project's own model at a well-tuned lr; nothing in the paper gives a value
   for tabular data.

## Ideas to test

- **Measure B_simple during a project run** (cheap, logging-only change): log |g|^2 for the full batch and for a
  sub-batch (e.g. 128 of 1024 rows) each step, keep EMAs, and report tr(Sigma)/|G|^2 over training. If B_simple
  early in training is well below 1024, a smaller batch early and 1024 late would reach the same loss with fewer
  samples; if it is well above 1024, larger batches would cut steps. On this compute-bound M5 (batch 1024 is already
  compute-bound from width 512, project lesson) a larger batch saves little wall-clock, so the practical use is to
  decide whether batch 1024 wastes samples compared with the paper's batch 100.
- The predicted growth of the noise scale late in training matches the project's finding that annealing the
  effective temperature (lr decay) late in training adds +0.0177 validation AUC (lesson
  `reproduction-stopped-before-lr-anneal-falls-short`): decaying lr and increasing batch both lower the temperature
  (l.583-589).

## Citation

```bibtex
@article{McCandlish2018An,
  title = {An Empirical Model of Large-Batch Training},
  author = {Sam McCandlish and Jared Kaplan and Dario Amodei and OpenAI Dota Team},
  year = {2018},
  eprint = {1812.06162},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG}
}
```

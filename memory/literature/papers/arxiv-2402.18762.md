---
type: paper
id: arxiv:2402.18762
title: Disentangling the Causes of Plasticity Loss in Neural Networks
authors: [Clare Lyle, Zeyu Zheng, Khimya Khetarpal, Hado van Hasselt, Razvan Pascanu,
  James Martens, Will Dabney]
year: 2024
venue: CoLLAs 2024 (PMLR 274)
doi: null
url: https://arxiv.org/abs/2402.18762v1
code: null
datasets: [CIFAR-10, MNIST, CIFAR-100 (non-stationary variants), Arcade Learning Environment,
  DeepMind Control, iWildCam]
tags: [loss-of-plasticity, dead-units, layer-norm, batch-norm, weight-decay, adam,
  preactivation-shift, not-tabular]
relevance: high
status: read
ingested: '2026-12-15'
version: v1
categories: [cs.LG]
source_sha256: ffc94c7970f5be1930da3a4f485ef8895876980ca64e00aae23d1bc36da2f30a
bibtex_source: manual
---

## TL;DR


> Abstract (verbatim): Underpinning the past decades of work on the design, initialization, and optimization of neural networks is a seemingly innocuous assumption: that the network is trained on a \textit{stationary} data distribution. In settings where this assumption is violated, e.g.\ deep reinforcement learning, learning algorithms become unstable and brittle with respect to hyperparameters and even random seeds. One factor driving this instability is the loss of plasticity, meaning that updating the network's predictions in response to new information becomes more difficult as training progresses. While many recent works provide analyses and partial solutions to this phenomenon, a fundamental question remains unanswered: to what extent do known mechanisms of plasticity loss overlap, and how can mitigation strategies be combined to best maintain the trainability of a network? This paper addresses these questions, showing that loss of plasticity can be decomposed into multiple independent mechanisms and that, while intervening on any single mechanism is insufficient to avoid the loss of plasticity in all cases, intervening on multiple mechanisms in conjunction results in highly robust learning algorithms. We show that a combination of layer normalization and weight decay is highly effective at maintaining plasticity in a variety of synthetic nonstationary learning tasks, and further demonstrate its effectiveness on naturally arising nonstationarities, including reinforcement learning in the Arcade Learning Environment.

Summary: read "Mechanisms of plasticity loss" (l.653-695), "Addressing individual mechanisms" (l.723-748),
"Evaluation" (l.748-777), the conclusions, the architecture and supervised-setup appendices (l.797-810), "Death of a
ReLU neuron" (l.993-1013) and "Normalization method ablations" (l.1079-1094). After a sudden change of the objective,
gradients push a unit's pre-activations down for all inputs at once, and with Adam's out-of-date second moments the
steps are large, so units die within a handful of steps; resetting Adam's state halves the dead units in their
example. Normalizing pre-activations before the nonlinearity (layer or batch norm) plus L2 is the most effective
combination across their non-stationary benchmarks. For I003 this is the closest published description of our
mechanism (a rise in loss, then a burst of unit death under Adam), from continual learning rather than one stationary
task.

## Claims

- **How units die under Adam** (App. "Death of a ReLU neuron", l.995): "because updates immediately after a task change
  can be extremely large due to out-of-date second-order estimates in adaptive optimizers such as Adam, this bias will
  have the effect of potentially killing off many units." The four steps (l.1006-1009): after a task change "the
  network aims to increase the predictive entropy of its outputs"; it "tends to decrease the norm of the incoming
  features"; such gradients reduce "the pre-activation value for most inputs"; and "If the optimizer state is not
  reset, then outdated second-order estimates cause large update steps. Large update steps in a direction which push
  down pre-activations quickly results in unit death, with all pre-activations becoming negative within a handful of
  steps." (One-hidden-layer MLP on random MNIST labels.)
- **Resetting Adam halves the dead units in that example** (caption of Fig. `fig:unit-death-norm`, l.1001): "Bottom:
  resets the adam optimizer before continuing training on the second set of random labels. Note the smaller
  right-hand-side y-axis scale in the bottom figure, corresponding to half the number of dead units." Figure only.
- **Large steps push all pre-activations one way** (Sec. "Mechanisms", l.678): "initially the updates on the incoming
  weights to the first layer tend to either increase or decrease the preactivation values for \textit{all training
  inputs to the unit}. ... Coupled with large gradient magnitudes, and hence large step sizes immediately after a task
  switch, this results in a high rate of units entering the linearized regime, either saturated or unsaturated."
- **Non-saturating activations do not fix the shift** (l.672): "One simple solution to dead units is to use a
  non-saturating activation function, such as Leaky ReLU. However, changes to the mean or variance (across the training
  set) of the preactivation for a unit can still lead to pathologies." And (l.728): it "does not resolve the underlying
  problem of preactivation distribution shift."
- **Normalizing pre-activations helps; resets help less** (l.729): "normalizing the preactivations has beneficial
  effects on both plasticity in later task changes and on convergence rates in each task. In contrast, methods which
  reset dead or colinear features are more robust to plasticity loss than standard training approaches, but sometimes
  slow down convergence on single tasks and are unable to resolve signal propagation issues in larger networks".
- **Norms do not cost expressivity** (l.725): "normalizing features along either the layer or batch dimension does not
  adversely affect network expressivity or learning speed".
- **Layer norm plus L2** (Sec. "Evaluation", l.750): "the combination of weight decay and layer normalization was
  highly effective at mitigating plasticity loss ... layer normalization benefits the preactivation distribution, while
  weight decay avoids catastrophic growth of the weight norm." Cost (Conclusions, l.778): L2 avoids extreme weight norms
  "at the expense of convergence speed".
- **MLPs need mean subtraction** (App. "Normalization method ablations", l.1088): "the ResNet is not able to train in
  the absence of the feature norm constraint from layer normalization while the MLP struggles in the absence of mean
  subtraction from batch normalization." Qualified at l.1090: "most of the benefits of the mean subtraction from batch
  normalization seen here were replicated by input centering." The ablation uses the random-label variant (l.1088),
  and the MLP trained at learning rate 1e-5 (l.808).

## Methods and algorithms

Layer normalization applied to the pre-activations, "before each nonlinearity" (l.753), combined with an L2 penalty
(1e-5 in the main evaluation, l.753). Ablations combine batch-dimension mean subtraction with layer-dimension variance
scaling (Fig. `fig:norm-ablations`, l.1079-1094). Interventions also compared: ReDo resets, feature-norm penalties,
per-layer weight-norm constraints, gradient-norm penalty, InFeR, Shampoo (l.725-735).

## Mathematical formulations

None needed beyond standard layer and batch normalization applied to pre-activations.

## Architecture

MLP of width 512 and depth 4 by default; a CNN (four conv layers, 32 channels, two dense layers of 256); ResNet-18
(l.799). Layer norm before batch norm when both are used (l.801).

## Training protocol and hyperparameters

| Item | Value | Status |
|---|---|---|
| Continual supervised tasks | CIFAR-10 (also MNIST, CIFAR-100) with input and label transformations re-drawn every 75,000 Adam steps, typically 20 tasks (l.805-808) | stated |
| Learning rate | 1e-5 for the MLP and ResNet, 1e-4 for the CNN (l.808) | stated |
| Main evaluation | layer norm before each nonlinearity, L2 1e-5, 1.5M steps (20 tasks) (l.753) | stated |
| Adam betas and eps | not stated in the text read | unknown |
| Seeds | 5 seeds for iWildCam (l.771); not stated for the synthetic tasks in the text read | stated / unknown |

## Published results

Results are in figures (Fig. `fig:intervention-sweep`, `fig:method-synthetic`, `fig:natural-nonstats`,
`fig:unit-death-norm`, `fig:norm-ablations`); the text gives qualitative comparisons and the "half the number of dead
units" reading of the Adam reset (l.1001). No tabular data, no AUC. Not on this project's task; no benchmarks file.

## Ambiguities and reproduction notes

1. The trigger in the paper is a task change (new labels or inputs). In I003 there is no task change; a rise of the
   training loss precedes each collapse. The paper's step 1 ("the network aims to increase the predictive entropy of
   its outputs") matches what a collapse to the base rate looks like, but that our spikes start the same cascade is my
   inference, not shown.
2. The learning rates (1e-5 to 1e-4) are 20-400 times below I003's 2e-3 to 4e-3, and the Adam betas are not given in
   the text read.
3. The demonstration of unit death and of the Adam reset is a one-hidden-layer ReLU MLP; I003's units are SiLU, whose
   flat negative region gives a vanishing but non-zero gradient.

## Ideas to test

- **Layer norm (or batch norm) before the activation** (config only: `model.norm: layer` or `batch`; the project's
  block applies it after the linear layer and before the activation, as in the paper). Expected effect on I003: a unit's
  pre-activations stay centred, so one large step cannot push all of a layer's pre-activations into SiLU's flat region;
  the paper's MLP ablation favours mean subtraction across the batch (l.1088). Cost: one normalization per layer;
  BatchNorm adds running statistics at evaluation (see the residual-MLP technique note on EMA weights).
- **Keep decay with the norm** (config only, `optim.weight_decay` 1e-2 to 2e-2 already used): the paper's combination.
- **Reset Adam's moments of re-initialized units** if a reset method is tried (card arxiv:2306.13812).
- Result in this project (I003, E024 and E025, 2026-12-16): both norms before the activation prevented the collapse (6 of 6 seeds each, with dropout at decay 1e-4 and at decay 4e-2). Under decay 2e-2 and 4e-2 many units were switched off by a norm gain near 0 instead of dying (E025, Results).

## Citation

```bibtex
@inproceedings{Lyle2024DisentanglingTC,
  title = {Disentangling the Causes of Plasticity Loss in Neural Networks},
  author = {Clare Lyle and Zeyu Zheng and Khimya Khetarpal and Hado van Hasselt and Razvan Pascanu and James Martens and Will Dabney},
  booktitle = {Conference on Lifelong Learning Agents (CoLLAs)},
  series = {Proceedings of Machine Learning Research},
  volume = {274},
  pages = {750--783},
  year = {2024},
  eprint = {2402.18762},
  archivePrefix = {arXiv}
}
```

Entry written by hand on 2026-12-17 (reference check of I003's report): Semantic Scholar returns an @Article with the venue only in booktitle, which BibTeX ignores. Authors and title from the arXiv record; venue from the PMLR page proceedings.mlr.press/v274/lyle25a.html (PMLR 274:750-783, CoLLAs 2024, held 29 July to 1 August 2024; found by web search on 2026-12-17; the volume was published on 2025-02-17 and PMLR cites it with year 2025, while the entry gives the conference year) and Semantic Scholar (booktitle CoLLAs, 2024); the arXiv record has no comment or journal reference.

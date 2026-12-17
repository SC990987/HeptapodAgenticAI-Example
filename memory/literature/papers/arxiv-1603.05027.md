---
type: paper
id: arxiv:1603.05027
title: Identity Mappings in Deep Residual Networks
authors: [Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun]
year: 2016
venue: ECCV 2016 (arXiv comment)
doi: null
url: https://arxiv.org/abs/1603.05027v3
code: null
datasets: [CIFAR-10, CIFAR-100, ImageNet]
tags: [residual, identity-mapping, pre-activation, signal-propagation, depth, not-tabular]
relevance: medium
status: read
ingested: '2026-12-15'
version: v3
categories: [cs.CV, cs.LG]
source_sha256: c1a745bb63ecd661cd1d905cd522dc323ebddb0f1b3987d59d3928a2a137b5fb
bibtex_source: manual
---

## TL;DR


> Abstract (verbatim): Deep residual networks have emerged as a family of extremely deep architectures showing compelling accuracy and nice convergence behaviors. In this paper, we analyze the propagation formulations behind the residual building blocks, which suggest that the forward and backward signals can be directly propagated from one block to any other block, when using identity mappings as the skip connections and after-addition activation. A series of ablation experiments support the importance of these identity mappings. This motivates us to propose a new residual unit, which makes training easier and improves generalization. We report improved results using a 1001-layer ResNet on CIFAR-10 (4.62% error) and CIFAR-100, and a 200-layer ResNet on ImageNet. Code is available at: https://github.com/KaimingHe/resnet-1k-layers

Summary: read "Analysis of Deep Residual Networks" and its discussion (l.89-127), the pre-activation analysis
(l.345-357), Table `tab:preact` (l.315-330) and the implementation appendix (l.465-485). With identity skips and
nothing after the addition, x_L = x_l + sum of residual functions, so the forward signal and the gradient reach every
earlier unit through the identity term. Moving BN and ReLU into the branch (full pre-activation) eases optimization of
very deep ResNets (1001 layers: 4.92% against 7.61% CIFAR-10 error). For I003 this is the reason a residual path makes
a dead layer harmless: a branch whose units output about 0 adds nothing instead of cutting the network.

## Claims

- **Additive propagation** (Sec. "Analysis", l.99-108): with identity h and f, "x_L = x_l + sum_{i=l}^{L-1}
  F(x_i, W_i)" (Eq. `eq:additive`), and the gradient (Eq. `eq:grad`) "can be decomposed into two additive terms: a term
  ... that propagates information directly without concerning any weight layers, and another term ... that propagates
  through the weight layers."
- **No vanishing through a residual unit** (l.115): "it is unlikely for the gradient ... to be canceled out for a
  mini-batch ... This implies that the gradient of a layer does not vanish even when the weights are arbitrarily small."
- **Both identities matter** (Discussions, l.119-121): "the signal can be directly propagated from any unit to another,
  both forward and backward. The foundation of Eqn.(\ref{eq:additive}) is two identity mappings: (i) the identity skip
  connection $h(\ve{x}_{l}) = \ve{x}_{l}$, and (ii) the condition that $f$ is an identity mapping."
- **Pre-activation eases optimization of very deep networks** (Sec. "Analysis", l.347-349): "the optimization is
  further eased (comparing with the baseline ResNet) because $f$ is an identity mapping"; with f = ReLU, "the signal is
  impacted if it is negative, and when there are many Residual Units, this effect becomes prominent". At 164 layers the
  effect of f = ReLU "is not severe" (l.351).
- **Normalized inputs to every weight layer** (l.353): "in our pre-activation version, the inputs to all weight layers
  have been normalized."

## Methods and algorithms

Full pre-activation residual unit: x_{l+1} = x_l + F(x_l), with F = BN, ReLU, weight, BN, ReLU, weight (Fig.
`fig:activations`(e)); nothing after the addition.

## Mathematical formulations

x_L = x_l + sum_{i=l}^{L-1} F(x_i, W_i) (Eq. `eq:additive`, l.105); dE/dx_l = dE/dx_L (1 + d/dx_l sum F) (Eq. `eq:grad`,
l.112).

## Architecture

ResNet-110, -164 and -1001 on CIFAR; ResNet-152 and -200 on ImageNet (Tables `tab:preact` and the ImageNet table).

## Training protocol and hyperparameters

| Item | Value | Status |
|---|---|---|
| CIFAR | translation and flip augmentation; lr 0.1, divided by 10 at 32k and 48k iterations; warm-up at 0.01 for ResNet-110/1001 (l.467) | stated |
| Batch | 128 on CIFAR (64 for the dagger result) (l.368) | stated |
| ImageNet | lr 0.1, divided by 10 at 30 and 60 epochs, batch 256 (l.469) | stated |
| Optimizer | SGD with momentum, as in the original ResNet paper (l.467) | stated |
| Runs | CIFAR: median of 5 runs (l.198) | stated |

## Published results

Table `tab:preact` (l.315-330), test error (%), median of 5 runs, baseline unit / pre-activation unit: CIFAR-10
ResNet-110 (1-layer skip) 9.90 / 8.91; ResNet-110 6.61 / 6.37; ResNet-164 5.93 / 5.46; ResNet-1001 7.61 / 4.92 (mean
4.89 +- 0.14 in the comparison table); CIFAR-100 ResNet-164 25.16 / 24.33; ResNet-1001 27.82 / 22.71. Not on this
project's task; no benchmarks file.

## Ambiguities and reproduction notes

1. Convolutional ResNets with BN under SGD; the gains are largest at 1001 layers and small at 110-164. I003's networks
   have 5-8 hidden layers, where the identity path's optimization benefit is expected to be smaller (an inference from
   l.351).
2. The project's `model.residual: true` (`Block` in `src/higgs/model.py`) is x + Dropout(Act(Norm(Linear(x)))) for
   equal widths: an identity skip with nothing after the addition (as condition (ii) asks), one linear layer per
   branch, and normalization after the linear layer. The first layer (28 to 512) has no skip, and the output layer
   reads the residual stream directly.

## Ideas to test

- **`model.residual: true`** (config only) with `model.norm: layer` or `batch` inside the branch: a branch whose units
  die adds about 0 to the stream, so the network keeps the representation of the layers below and the gradient keeps a
  path to them. It does not stop units from dying; it limits what a dead layer costs. Cost: an addition per layer.
  Tabular evidence for residual MLPs is in cards arxiv:2106.11959 and arxiv:2407.04491.
- Result in this project (I003, E027, 2026-12-16), with `model.norm: layer` at depth 8: 0 of 3 seeds collapsed where 3 of 3 controls did; final val AUC 0.86104-0.86243, below the 5-layer network at the same learning rate. LayerNorm and the shortcuts changed together.

## Citation

```bibtex
@inproceedings{He2016IdentityMI,
  title = {Identity Mappings in Deep Residual Networks},
  author = {Kaiming He and Xiangyu Zhang and Shaoqing Ren and Jian Sun},
  booktitle = {European Conference on Computer Vision (ECCV)},
  year = {2016},
  eprint = {1603.05027},
  archivePrefix = {arXiv}
}
```

Entry written by hand on 2026-12-17 (reference check of I003's report): Semantic Scholar returns an @Article with the venue only in booktitle, which BibTeX ignores. Authors and title from the arXiv record; venue from the arXiv comment "ECCV 2016 camera-ready"; Semantic Scholar agrees (European Conference on Computer Vision, 2016).

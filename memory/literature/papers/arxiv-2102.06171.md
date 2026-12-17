---
type: paper
id: arxiv:2102.06171
title: High-Performance Large-Scale Image Recognition Without Normalization
authors: [Andrew Brock, Soham De, Samuel L. Smith, Karen Simonyan]
year: 2021
venue: ICML 2021 (Semantic Scholar)
doi: null
url: https://arxiv.org/abs/2102.06171v1
code: null
datasets: [ImageNet]
tags: [gradient-clipping, adaptive-gradient-clipping, normalizer-free, sgd, not-tabular]
relevance: medium
status: read
ingested: '2026-12-15'
version: v1
categories: [cs.CV, cs.LG, stat.ML]
source_sha256: 5302f49c9a4cc1295e4283e30b83615ef9d37192f1d2a938ddf23bf585f34ba6
bibtex_source: manual
---

## TL;DR


> Abstract (verbatim): Batch normalization is a key component of most image classification models, but it has many undesirable properties stemming from its dependence on the batch size and interactions between examples. Although recent work has succeeded in training deep ResNets without normalization layers, these models do not match the test accuracies of the best batch-normalized networks, and are often unstable for large learning rates or strong data augmentations. In this work, we develop an adaptive gradient clipping technique which overcomes these instabilities, and design a significantly improved class of Normalizer-Free ResNets. Our smaller models match the test accuracy of an EfficientNet-B7 on ImageNet while being up to 8.7x faster to train, and our largest models attain a new state-of-the-art top-1 accuracy of 86.5%. In addition, Normalizer-Free models attain significantly better performance than their batch-normalized counterparts when finetuning on ImageNet after large-scale pre-training on a dataset of 300 million labeled images, with our best models obtaining an accuracy of 89.2%. Our code is available at https://github.com/deepmind/ deepmind-research/tree/master/nfnets

Summary: read "Adaptive Gradient Clipping for Efficient Large-Batch Training" (l.264-318), its ablations (l.318-343)
and the appendix on AGC (l.791-806). Global gradient-norm clipping let normalizer-free ResNets train at larger batches
but needed a finely tuned threshold; adaptive gradient clipping (AGC) clips each unit's gradient row when its norm
exceeds lambda times the norm of that unit's weights. With SGD and Nesterov momentum on ImageNet, AGC lets
unnormalized ResNets train stably up to batch 4096. For I003 it is a per-unit bound on the step relative to the
unit's weights, but it acts on the gradient, which AdamW then rescales, and it was shown with SGD only.

## Claims

- **Global clipping needs fine tuning** (Sec. "Adaptive Gradient Clipping", l.282): "training stability was extremely
  sensitive to the choice of the clipping threshold, requiring fine-grained tuning when varying the model depth, the
  batch size, or the learning rate."
- **Unit-wise ratios** (l.288): "we clip gradients based on the \textit{unit-wise ratios} of gradient norms to parameter
  norms, which we found to  perform better empirically than taking layer-wise norm ratios."
- **Threshold and batch size** (l.297): "Note that the optimal clipping parameter $\lambda$ may depend on the choice of
  optimizer, learning rate and batch size. Empirically, we find $\lambda$ should be smaller for larger batches."
- **Small benefit at small batch** (Sec. "Ablations", l.325): "As anticipated, the benefits of using AGC are smaller
  when the batch size is small."
- **Do not clip the output layer** (l.330): "it is always better to not clip the final linear layer."

## Methods and algorithms

AGC (l.290-297): for unit i (row i) of layer l, if ||G_i|| / max(||W_i||, eps) > lambda, rescale G_i to lambda
max(||W_i||, eps) G_i / ||G_i||; eps = 1e-3; applied to every layer except the final linear layer (l.330).

## Mathematical formulations

G_i -> lambda (||W_i||*_F / ||G_i||_F) G_i if ||G_i||_F / ||W_i||*_F > lambda, with ||W_i||*_F = max(||W_i||_F, eps)
(Sec. "Adaptive Gradient Clipping", equation after l.288).

## Architecture

Pre-activation NF-ResNet-50 and NF-ResNet-200 (ablations), NFNet-F0 to F6; convolutional, no normalization layers.

## Training protocol and hyperparameters

| Item | Value | Status |
|---|---|---|
| Ablations | ImageNet, SGD with Nesterov momentum, 90 epochs, batch 256 to 4096, base lr 0.1 per 256 scaled linearly (l.322) | stated |
| lambda grid | 0.01, 0.02, 0.04, 0.08, 0.16; 0.01 at batch 4096 (l.322, l.802) | stated |
| Runs | 5 independent runs per point, mean of the best 4 (App., l.800) | stated |
| Optimizer used with AGC | SGD with Nesterov momentum; no Adam experiment in the text read | stated |

## Published results

The AGC ablations are in figures (Fig. `fig:agc_batchsize_ablations`, `fig:agc_ablations_clipping_ResNet200`); the
text reports their direction only (l.324-327). Not on this project's task; no benchmarks file.

## Ambiguities and reproduction notes

1. "Mean of the best 4 of 5 runs" (l.800) drops the worst run, "robust to outliers and failed training runs"; failed
   runs are exactly the event I003 counts, so these figures understate how often unclipped or weakly clipped runs fail.
2. Under AdamW the step is m / (sqrt(v) + eps); clipping the gradient lowers the step only when v still reflects past
   gradients. For a parameter whose v has decayed to about 0 (I003's dead units), the first steps after its gradient
   returns are about (1 - beta1)/sqrt(1 - beta2) times the lr per element whatever the gradient's size (my arithmetic;
   card arxiv:1804.04235, l.301, makes the general point that gradient clipping does not bound an adaptive method's
   update).

## Ideas to test

- **AGC on the hidden layers** (needs code: a per-row clip of each hidden weight gradient before `opt.step()`; no
  clipping of the output layer). Cheap in compute. Under AdamW its effect on I003's mechanism is uncertain (Ambiguity
  2); rank below update clipping, which bounds the step itself.

## Citation

```bibtex
@inproceedings{Brock2021HighPerformanceLI,
  title = {High-Performance Large-Scale Image Recognition Without Normalization},
  author = {Andrew Brock and Soham De and Samuel L. Smith and Karen Simonyan},
  booktitle = {International Conference on Machine Learning (ICML)},
  series = {Proceedings of Machine Learning Research},
  volume = {139},
  pages = {1059--1071},
  year = {2021},
  eprint = {2102.06171},
  archivePrefix = {arXiv}
}
```

Entry written by hand on 2026-12-17 (reference check of I003's report): Semantic Scholar returns an @Article with the venue only in booktitle, which BibTeX ignores. Authors and title from the arXiv record; venue from Semantic Scholar (International Conference on Machine Learning, 2021); volume and pages from the PMLR page proceedings.mlr.press/v139/brock21a.html (PMLR 139:1059-1071), which names the first author Andy Brock; the arXiv record has no comment or journal reference.

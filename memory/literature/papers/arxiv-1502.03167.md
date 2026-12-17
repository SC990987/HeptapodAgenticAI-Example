---
type: paper
id: arxiv:1502.03167
title: 'Batch Normalization: Accelerating Deep Network Training by Reducing Internal
  Covariate Shift'
authors: [Sergey Ioffe, Christian Szegedy]
year: 2015
venue: ICML 2015 (Semantic Scholar)
doi: null
url: https://arxiv.org/abs/1502.03167v3
code: null
datasets: [ImageNet (LSVRC2012), MNIST]
tags: [batch-norm, normalization, saturation, learning-rate, dropout, not-tabular]
relevance: high
status: read
ingested: '2026-12-15'
version: v3
categories: [cs.LG]
source_sha256: 85cef6b37735cb1e60654d3090149c6253fb6d4fe9598c3166e0797001007249
bibtex_source: manual
---

## TL;DR


> Abstract (verbatim): Training Deep Neural Networks is complicated by the fact that the distribution of each layer's inputs changes during training, as the parameters of the previous layers change. This slows down the training by requiring lower learning rates and careful parameter initialization, and makes it notoriously hard to train models with saturating nonlinearities. We refer to this phenomenon as internal covariate shift, and address the problem by normalizing layer inputs. Our method draws its strength from making normalization a part of the model architecture and performing the normalization for each training mini-batch. Batch Normalization allows us to use much higher learning rates and be less careful about initialization. It also acts as a regularizer, in some cases eliminating the need for Dropout. Applied to a state-of-the-art image classification model, Batch Normalization achieves the same accuracy with 14 times fewer training steps, and beats the original model by a significant margin. Using an ensemble of batch-normalized networks, we improve upon the best published result on ImageNet classification: reaching 4.9% top-5 validation error (and 4.8% test error), exceeding the accuracy of human raters.

Summary: read the introduction (l.92-194), the placement of the transform (l.443-474), "Batch Normalization enables
higher learning rates" (l.474-502), "regularizes the model" (l.502-514), "Accelerating BN Networks" (l.599-617) and the
single-network results (l.617-646, Fig. `fig-stats`). BN normalizes each unit's pre-activation W u + b over the
mini-batch, immediately before the nonlinearity, then applies a learned scale and shift. The authors motivate it by
units being driven into a nonlinearity's saturated regime as the parameters below change, and report that it allows
a 30 times higher learning rate on Inception and makes Dropout removable. For I003 it is the primary source for "keep
pre-activations centred so the optimizer cannot push units into the flat region"; the evidence is ImageNet CNNs with
SGD-type training, not tabular MLPs under AdamW.

## Claims

- **Saturation by drifting pre-activations** (Introduction, l.156-169): "changes to those parameters during training
  will likely move many dimensions of $\vx$ into the saturated regime of the nonlinearity and slow down the
  convergence. This effect is amplified as the network depth increases. ... If, however, we could ensure that the
  distribution of nonlinearity inputs remains more stable as the network trains, then the optimizer would be less
  likely to get stuck in the saturated regime, and the training would accelerate."
- **Higher learning rates, no saturation** (Sec. "enables higher learning rates", l.477): "By normalizing activations
  throughout the network, it prevents small changes to the parameters from amplifying into larger and suboptimal
  changes in activations in gradients; for instance, it prevents the training from getting stuck in the saturated
  regimes of nonlinearities."
- **Scale invariance** (l.479-481): "with Batch Normalization, backpropagation through a layer is unaffected by the
  scale of its parameters"; BN(Wu) = BN((aW)u), and "larger weights lead to {\em smaller} gradients, and Batch
  Normalization will stabilize the parameter growth."
- **Placement before the nonlinearity** (l.450): "We add the BN transform immediately before the nonlinearity, by
  normalizing $\vx=W\vu+\vb$." The bias b becomes redundant (l.456-457): "the bias $\vb$ can be ignored since its
  effect will be canceled by the subsequent mean subtraction (the role of the bias is subsumed by $\beta$".
- **Dropout can be removed or reduced** (l.508-510): "Whereas Dropout \cite{dropout} is typically used to reduce
  overfitting, in a batch-normalized network we found that it can be either removed  or reduced in strength." and
  (l.605) "Removing Dropout from Modified BN-Inception speeds up training, without increasing overfitting."
- **A learning rate that blew up without BN** (l.626): BN-x5 used "The initial learning rate was increased by a factor
  of 5, to 0.0075. The same learning rate increase with original Inception caused the model parameters to reach
  machine infinity."

## Methods and algorithms

Per unit, over the mini-batch: x_hat = (x - mu_B) / sqrt(sigma_B^2 + eps), y = gamma x_hat + beta (Algorithm
`alg-bn`); at inference, population statistics replace the batch statistics (Sec. "Training and Inference", l.377-443).
Changes that accompanied BN in "Accelerating BN Networks" (l.601-612): higher learning rate, no Dropout, L2 reduced 5
times, faster learning-rate decay, no local response normalization, among others.

## Mathematical formulations

BN(x) = gamma (x - mu_B) / sqrt(sigma_B^2 + eps) + beta, applied to x = W u + b before g (l.450-458).

## Architecture

Inception (ImageNet) and its BN variants; a 3x100 sigmoid MLP on MNIST for the activation-distribution study (l.520-525).

## Training protocol and hyperparameters

| Item | Value | Status |
|---|---|---|
| ImageNet | LSVRC2012 training data, validation accuracy, single crop (l.619) | stated |
| Inception lr | 0.0015; BN-x5 0.0075; BN-x30 0.045 (l.622-628) | stated |
| MNIST study | 3 hidden layers of 100 sigmoid units, 50,000 steps, batch 60 (l.520-525) | stated |
| Optimizer | SGD with momentum for Inception (not in the text read here) | unknown |
| Seeds | single runs | inferred (from Fig. `fig-stats`) |

## Published results

Fig. `fig-stats` (l.579-591), ImageNet single-crop validation, steps to reach Inception's 72.2% and maximum accuracy:
Inception 31.0M steps, 72.2%; BN-Baseline 13.3M, 72.7%; BN-x5 2.1M, 73.0%; BN-x30 2.7M, 74.8%; BN-x5-Sigmoid did not
reach 72.2%, max 69.8% (the original Inception with sigmoid "remained at the  accuracy equivalent to chance", l.631).
Single runs. Not on this project's task; no benchmarks file.

## Ambiguities and reproduction notes

1. The saturation argument is made for sigmoid units and demonstrated on ImageNet CNNs; the project's units are SiLU
   in a plain MLP trained with AdamW at batch 1024.
2. BN changes evaluation (population statistics) and interacts with weight EMAs (technique
   `residual-mlp-with-normalization-on-higgs-like-tabular-data`, Implementation notes); with dropout before the next
   BN layer, train and eval statistics differ. Not studied in the paper.
3. The evidence for "higher learning rates" mixes BN with several other changes (l.601-612), so the effect of BN alone
   at the higher rate is not isolated.

## Ideas to test

- **`model.norm: batch`** (config only; the project's `Block` applies it after the linear layer and before the
  activation, as in l.450). Per-unit centring over the batch directly prevents the I003 state "a unit's pre-activation
  below -10 for every row", unless the learned shift beta and scale gamma move there. The paper's own reading suggests
  dropout can then be dropped. Cost: small; BatchNorm1d at batch 1024 on MPS to be timed.
- Result in this project (I003, E025, 2026-12-16): `model.norm: batch` prevented the collapse in 6 of 6 seeds and raised the final-weights val AUC at weight decay 2e-2 by +0.00296 (95% CI +0.00135 to +0.00458); chosen for I003's final model (E028). Under weight decay many units ended with a gain near 0 and the shift at SiLU's minimum, and the project's EMA readouts need the statistics re-estimated for the averaged weights. Technique note `batchnorm-between-the-linear-map-and-the-activation-of-each`.
- Result at 120 epochs (I003's final model E028, 2026-12-17): BatchNorm before each SiLU in I002's final recipe gave 0 of 5 failures (E022 without it: 2 of 5) and a kept 1-epoch EMA at test AUC 0.89905 ± 0.00016, +0.00734 over E022 (paired, at the checkpoints each keeps); but under decoupled weight decay the scale-invariant hidden weights shrink and the network memorizes late in the anneal (live val AUC -0.0105 by epoch 120), followed as I006. The scale invariance of l.479-481 is the starting point of I006's diagnosis.

## Citation

```bibtex
@inproceedings{Ioffe2015BatchNA,
  title = {Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift},
  author = {Sergey Ioffe and Christian Szegedy},
  booktitle = {International Conference on Machine Learning (ICML)},
  series = {Proceedings of Machine Learning Research},
  volume = {37},
  pages = {448--456},
  year = {2015},
  eprint = {1502.03167},
  archivePrefix = {arXiv}
}
```

Entry written by hand on 2026-12-17 (reference check of I003's report): Semantic Scholar returns an @Article with the venue only in booktitle, which BibTeX ignores. Authors and title from the arXiv record; venue and pages from Semantic Scholar (International Conference on Machine Learning, 2015, pages 448-456), confirmed with the volume on the PMLR page proceedings.mlr.press/v37/ioffe15.html (PMLR 37:448-456); the arXiv record has no comment or journal reference.

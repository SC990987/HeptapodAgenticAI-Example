---
type: paper
id: arxiv:1910.07467
title: Root Mean Square Layer Normalization
authors: [Biao Zhang, Rico Sennrich]
year: 2019
venue: NeurIPS 2019 (arXiv comment)
doi: null
url: https://arxiv.org/abs/1910.07467v1
code: null
datasets: [WMT translation, CNN/Daily Mail, MS COCO retrieval, CIFAR-10]
tags: [rmsnorm, layer-norm, normalization, re-centering, not-tabular]
relevance: low
status: read
ingested: '2026-12-15'
version: v1
categories: [cs.LG, cs.CL, stat.ML]
source_sha256: c61d33a48a5d4637962c133569d1853786458699c9bf2edeb4d1eb2bdda86cc8
bibtex_source: manual
---

## TL;DR


> Abstract (verbatim): Layer normalization (LayerNorm) has been successfully applied to various deep neural networks to help stabilize training and boost model convergence because of its capability in handling re-centering and re-scaling of both inputs and weight matrix. However, the computational overhead introduced by LayerNorm makes these improvements expensive and significantly slows the underlying network, e.g. RNN in particular. In this paper, we hypothesize that re-centering invariance in LayerNorm is dispensable and propose root mean square layer normalization, or RMSNorm. RMSNorm regularizes the summed inputs to a neuron in one layer according to root mean square (RMS), giving the model re-scaling invariance property and implicit learning rate adaptation ability. RMSNorm is computationally simpler and thus more efficient than LayerNorm. We also present partial RMSNorm, or pRMSNorm where the RMS is estimated from p% of the summed inputs without breaking the above properties. Extensive experiments on several tasks using diverse network architectures show that RMSNorm achieves comparable performance against LayerNorm but reduces the running time by 7%~64% on different models. Source code is available at https://github.com/bzhangGo/rmsnorm.

Summary: read "Background" and "RMSNorm" (l.112-166) with the invariance table (`tb_invariance`) and the CIFAR-10
results (l.497-503, Table `tb_cifar`). RMSNorm divides a layer's summed inputs by their root mean square and applies a
gain, dropping LayerNorm's mean subtraction; the authors hypothesize that re-scaling, not re-centring, is what makes
LayerNorm work, and report similar quality at lower cost on translation and other tasks. For I003 it is the evidence
that RMSNorm does not re-centre pre-activations, the property our diagnosis asks for; card arxiv:2402.18762 found that
an MLP struggles without mean subtraction.

## Claims

- **The hypothesis** (Sec. "RMSNorm", l.133): "we hypothesize that the re-scaling invariance is the reason for success of
  LayerNorm, rather than re-centering invariance."
- **No re-centring** (l.141): "RMSNorm simplifies LayerNorm by totally removing the mean statistic ... at the cost of
  sacrificing the invariance that mean normalization affords. When the mean of summed inputs is zero, RMSNorm is exactly
  equal to LayerNorm. Although RMSNorm does not re-center the summed inputs as in LayerNorm, we demonstrate through
  experiments that this property is not fundamental to the success of LayerNorm".
- **Invariances** (Table `tb_invariance`): LayerNorm is invariant to weight-matrix re-centring, RMSNorm is not; neither
  is invariant to dataset re-centring, which only BatchNorm has.

## Methods and algorithms

a_bar_i = a_i / RMS(a) g_i with RMS(a) = sqrt((1/n) sum_i a_i^2) (Eq. `eq_rmsnorm`, l.136-139); pRMSNorm estimates the
RMS from the first p% of the units.

## Mathematical formulations

LayerNorm: mu = (1/n) sum a_i, sigma = sqrt((1/n) sum (a_i - mu)^2) (Eq. `eq_mu_sigma`, l.125-127); RMSNorm as above.

## Architecture

RNNSearch and Transformer (translation), attentive reader, order-embedding retrieval, ConvPool-CNN-C (CIFAR-10); no MLP
on tabular data.

## Training protocol and hyperparameters

| Item | Value | Status |
|---|---|---|
| CIFAR-10 | modified ConvPool-CNN-C, protocol of Salimans and Kingma (weight normalization), details in the appendix (l.499) | stated |
| Seeds | one run per model in `tb_cifar`; times given as mean +- SD | inferred (from Table `tb_cifar`) |

## Published results

Table `tb_cifar` (l.476-491), ConvPool-CNN-C on CIFAR-10, test error / time per epoch: Baseline 8.96% / 21 s;
BatchNorm 8.25% / 38 s; WeightNorm 8.28% / 23 s; LayerNorm 10.49% / 39 s; RMSNorm 8.83% / 31 s; pRMSNorm 10.37% / 30 s.
Not on this project's task; no benchmarks file.

## Ambiguities and reproduction notes

1. RMSNorm fixes the root mean square of a row's normalized pre-activations at 1 before the gain, so with unit gains
   at most 1% of a row's units can lie below -10; but it does not re-centre, so a layer whose pre-activations are all
   negative stays all negative, near -1 on average, and with a gain only (no shift) it cannot add a positive offset (my
   reading of Eq. `eq_rmsnorm`). It would stop a whole layer from reaching I003's dead state (below -10) but not from
   sitting in SiLU's negative region, where outputs and gradients are small; LayerNorm and BatchNorm re-centre.
2. The quality comparisons are on translation and vision tasks; the cost saving (about 20% against LayerNorm on
   CIFAR-10) matters little for a 5x512 MLP.

## Ideas to test

- None for I003 beyond noting that RMSNorm is the weaker choice for this failure; the project's `model.norm` offers
  `layer` and `batch`, which both re-centre.

## Citation

```bibtex
@inproceedings{Zhang2019RootMS,
  title = {Root Mean Square Layer Normalization},
  author = {Biao Zhang and Rico Sennrich},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  volume = {32},
  year = {2019},
  eprint = {1910.07467},
  archivePrefix = {arXiv}
}
```

Entry written by hand on 2026-12-17 (reference check of I003's report): Semantic Scholar returns an @Article with the venue only in booktitle, which BibTeX ignores. Authors and title from the arXiv record; venue from the arXiv comment "NeurIPS 2019"; volume 32 from the NeurIPS proceedings' own BibTeX, which gives no pages, so Semantic Scholar's pages 12360-12371 are left out.

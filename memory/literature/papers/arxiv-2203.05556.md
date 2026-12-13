---
type: paper
id: arxiv:2203.05556
title: On Embeddings for Numerical Features in Tabular Deep Learning
authors: [Yury Gorishniy, Ivan Rubachev, Artem Babenko]
year: 2022
venue: NeurIPS 2022 (arXiv comment)
doi: null
url: https://arxiv.org/abs/2203.05556v4
code: null
datasets: ['Higgs Small (OpenML, 98K)']
tags: [tabular, numerical-embeddings, subset-only]
relevance: medium
status: read
ingested: '2026-12-13'
version: v4
categories: [cs.LG]
source_sha256: 2fc7ca90d4a85e1a3de037281ea7c8694868d7931ac3d00ae4053fc0b664940f
---

## TL;DR

> Abstract (verbatim): Recently, Transformer-like deep architectures have shown strong performance on tabular data problems. Unlike traditional models, e.g., MLP, these architectures map scalar values of numerical features to high-dimensional embeddings before mixing them in the main backbone. In this work, we argue that embeddings for numerical features are an underexplored degree of freedom in tabular DL, which allows constructing more powerful DL models and competing with GBDT on some traditionally GBDT-friendly benchmarks. We start by describing two conceptually different approaches to building embedding modules: the first one is based on a piecewise linear encoding of scalar values, and the second one utilizes periodic activations. Then, we empirically demonstrate that these two approaches can lead to significant performance boosts compared to the embeddings based on conventional blocks such as linear layers and ReLU activations. Importantly, we also show that embedding numerical features is beneficial for many backbones, not only for Transformers. Specifically, after proper embeddings, simple MLP-like models can perform on par with the attention-based architectures. Overall, we highlight embeddings for numerical features as an important design aspect with good potential for further improvements in tabular DL.

Summary: embeds each numerical feature separately before the backbone, either with piecewise linear encoding over
quantile or tree bins (PLE) or with trainable periodic features (Periodic: sin/cos of 2*pi*c*x, then Linear and ReLU,
"PLR"), and shows consistent gains for MLP, ResNet and Transformer backbones on eleven datasets with the Gorishniy
et al. protocol (15 seeds, AdamW, no lr schedule). On the 98K-row OpenML Higgs Small subset (accuracy) MLP-PLR
gains +0.008 single and +0.007 ensembled over the MLP, but adds nothing to a ResNet. Not comparable with the 0.893 AUC.

## Claims

- **Embeddings help most backbones** (Sec. "Comparing DL models and GBDT", takeaways, source l.542-546): "For most
  datasets, embeddings for numerical features can provide noticeable improvements for three different backbones."
  and "after the MLP-like architectures are coupled with embeddings for numerical features, they perform on par with
  the Transformer-based models."
- **PLR is best on average; sigma matters** (l.544): "The \texttt{PLR} module provides the best average performance.
  Empirically, we observe $\sigma$ (see \autoref{eq:periodic}) to be an important hyperparameter that should be
  tuned."
- **LR is the consistent cheap option** (l.543): "The simplest \texttt{LR} embedding is a good baseline solution:
  although the performance gains are not dramatic, its main advantage is consistency".
- **Benchmark bias** (Sec. "Datasets", l.299): "our benchmark is biased towards GBDT-friendly problems".
- **PLE is robust to preprocessing** (tab:A_preprocessing caption, l.626): "Solutions using \PLE\ are significantly
  less sensitive to data preprocessing" (on HI the plain MLP drops to 0.707 without preprocessing, l.633).

## Methods and algorithms

- Framework (Sec. "General framework", l.155-162): z_i = f_i(x_i) in R^{d_i}, one embedding function per numerical
  feature, never shared across features; for MLPs the embeddings are concatenated into one flat vector.
- PLE (eq. piecewise-linear-encoding, l.186-196): split each feature range into T bins; encoding e_t is 0 below the
  bin, 1 above it, and linear inside it. Bins from quantiles (Q) or from a target-aware decision tree (T).
- Periodic (eq. periodic, l.257-262): concat[sin(v), cos(v)], v = [2 pi c_1 x, ..., 2 pi c_k x], c_i trainable,
  initialized from N(0, sigma). "PLR" = ReLU(Linear(Periodic(x))). Naming: "Backbone-Embedding" (Sec. "Model names",
  l.317-361); "Transformer-L" is FT-Transformer.

## Mathematical formulations

- Periodic(x) = concat[sin(v), cos(v)], v = [2 pi c_1 x, ..., 2 pi c_k x], c_i ~ N(0, sigma) at init (eq. periodic,
  l.258).

## Architecture

Backbones (MLP, ResNet, Transformer) are taken from Gorishniy et al. 2021 (card `arxiv:2106.11959`; l.960). MLP
tuning space here (tab:A-mlp-space, l.1050-1063): layers UniformInt[1, 16], layer size UniformInt[1, 1024], dropout
{0, Uniform[0, 0.5]}, lr LogUniform[5e-5, 0.005], weight decay {0, LogUniform[1e-6, 1e-3]}, 100 iterations. Embedding
spaces (l.1123-1129): linear output dimension UniformInt[1, 128]; Periodic k UniformInt[1, 128]; PLE quantiles
UniformInt[2, 256]. Parameter counts on HI (tab:model-sizes, l.581-585): tuned MLP 25.8K parameters; tuned MLP-PLR
110.57 times that.

## Training protocol and hyperparameters

| Item | Value | Status |
|---|---|---|
| Higgs data | OpenML Higgs Small: 62,751 train / 15,688 val / 19,610 test, 28 numerical features (l.836, l.853) | stated |
| Metric | accuracy; majority class 52% (tab:datasets l.286-293) | stated |
| Preprocessing | quantile transformation for all datasets except Otto (l.946-947) | stated |
| Optimizer | AdamW (l.962) | stated |
| LR schedule | "We do not apply learning rate schedules." (l.963) | stated |
| Batch size | 512 for HI (l.836) | stated |
| Stopping | patience 16 on validation (l.965) | stated |
| Tuning | Optuna TPE, 100 iterations, validation selection (l.951-953) | stated |
| Seeds | 15 per tuned config; ensembles = 3 disjoint groups of 5 (l.955-957) | stated |
| sigma search range | not given in the text read | unknown |

## Published results

Higgs Small (HI), test accuracy, mean +- std over 15 seeds (single, "Extended results for single models",
l.1143-1186) and over 3 ensembles of 5 (l.1194-1237):

| Model | Single | Ensemble |
|---|---|---|
| MLP | 0.720 +- 2.3e-3 (l.1153) | 0.727 +- 1.7e-3 (l.1204) |
| MLP-LR | 0.726 +- 1.9e-3 (l.1155) | 0.731 +- 1.1e-3 (l.1206) |
| MLP-PL | 0.727 +- 1.7e-3 (l.1164) | 0.730 +- 3.5e-4 (l.1215) |
| MLP-PLR | 0.728 +- 1.6e-3 (l.1165) | 0.734 +- 3.5e-4 (l.1216) |
| ResNet | 0.729 +- 2.1e-3 (l.1170) | 0.734 +- 1.1e-3 (l.1221) |
| ResNet-PLR | 0.728 +- 1.8e-3 (l.1178) | 0.734 +- 6.3e-4 (l.1229) |
| Transformer-L (FT-T) | 0.725 +- 3.2e-3 (l.1180) | 0.727 +- 1.1e-3 (l.1231) |
| Transformer-PLR | 0.730 +- 1.9e-3 (l.1186) | 0.734 +- 2.1e-4 (l.1237) |
| XGBoost | 0.724 +- 1.0e-3 (l.1151) | 0.726 +- 8.1e-4 (l.1202) |
| CatBoost | 0.726 +- 1.0e-3 (l.1150) | 0.727 +- 3.6e-4 (l.1201) |

Larger datasets, single-model means (tab:simple-embeddings l.379-381, tab:periodic l.458-464): Covertype (581k rows,
accuracy) MLP 0.964, MLP-LR 0.963, MLP-PLR 0.970; Microsoft (1.2M rows, RMSE, lower is better) MLP 0.747, MLP-LR
0.746, MLP-PLR 0.746.

Not comparable with 0.893: 98K-row subset, accuracy, different split. No benchmarks file written.

## Ambiguities and reproduction notes

1. On HI the gain from embeddings depends on the backbone: MLP 0.720 to MLP-PLR 0.728, but ResNet 0.729 vs
   ResNet-PLR 0.728 single and 0.734 for both as ensembles. A ResNet already captures what PLR adds here.
2. The single-model ResNet on HI is 0.729 in this paper (l.1170) and 0.727 in Gorishniy et al. 2021 (card
   `arxiv:2106.11959`); same split and protocol family, different tuning runs.
3. Effects at scale are mixed: large on Covertype (581k), none on Microsoft (1.2M, regression). No result here is
   on a dataset of 10M rows.
4. The sigma range is not in the text read; sigma is called important (l.263, l.544), so a transfer needs a sigma
   sweep on validation.

## Ideas to test

- **MLP-PLR or MLP-LR on the project's 28 features**: expected gain at 10M rows is unknown; on Higgs Small +0.008
  (PLR) and +0.006 (LR) accuracy single for an MLP, zero for a ResNet. Needs new code (a per-feature embedding
  module before the first layer; the first layer's input grows from 28 to 28 x d). Cost: the first layer becomes
  28*d x width instead of 28 x width; with d around 16-64 and width 512 this adds roughly 0.2-0.9M parameters,
  comparable to one or two 512x512 layers, so per-epoch cost rises by tens of percent on a compute-bound device.
  Transfer risk: moderate to high. The HIGGS features are already smooth physics quantities plus seven high-level
  masses; the clearest wins in the paper are on GBDT-friendly data with irregular feature-target relations.
- Test only after a residual baseline: on HI the ResNet absorbs the PLR gain.

## Citation

```bibtex
@article{Gorishniy2022On,
  title = {On Embeddings for Numerical Features in Tabular Deep Learning},
  author = {Yury Gorishniy and Ivan Rubachev and Artem Babenko},
  year = {2022},
  eprint = {2203.05556},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG}
}
```

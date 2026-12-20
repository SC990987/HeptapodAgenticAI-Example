---
type: paper
id: arxiv:2106.10270
title: How to train your ViT? Data, Augmentation, and Regularization in Vision Transformers
authors: [Andreas Steiner, Alexander Kolesnikov, Xiaohua Zhai, Ross Wightman, Jakob
    Uszkoreit, Lucas Beyer]
year: 2021
venue: Transactions on Machine Learning Research (05/2022)
doi: null
url: https://arxiv.org/abs/2106.10270v2
code: null
datasets: [ImageNet-1k, ImageNet-21k]
tags: [vision-transformer, regularization, data-augmentation, dataset-size, stochastic-depth,
  research-2026-12-19]
relevance: medium
status: read
ingested: '2026-12-19'
version: v2
categories: [cs.CV, cs.AI, cs.LG]
source_sha256: a1f18f53ab939cd4cc1f6424a0a3d605d2626fb2a31b022554744b6528466edd
---

## TL;DR

> Abstract (verbatim): Vision Transformers (ViT) have been shown to attain highly competitive performance for a wide range of vision applications, such as image classification, object detection and semantic image segmentation. In comparison to convolutional neural networks, the Vision Transformer's weaker inductive bias is generally found to cause an increased reliance on model regularization or data augmentation ("AugReg" for short) when training on smaller training datasets. We conduct a systematic empirical study in order to better understand the interplay between the amount of training data, AugReg, model size and compute budget. As one result of this study we find that the combination of increased compute and AugReg can yield models with the same performance as models trained on an order of magnitude more training data: we train ViT models of various sizes on the public ImageNet-21k dataset which either match or outperform their counterparts trained on the larger, but not publicly available JFT-300M dataset.

A sweep of 28 augmentation and regularization settings (dropout plus stochastic depth on or off, seven
RandAugment/mixup strengths, two weight decays) across ViT sizes, on ImageNet-1k (1.3M images) and ImageNet-21k
(14M). On 1.3M images any augmentation or regularization helped; on the 10x larger set at fixed compute (30 epochs)
"any kind of AugReg \emph{hurts} performance for all but the largest models", and dropout with stochastic depth
"almost always hurts" there. For HIGGS: E034 has 0.2M parameters on 10M rows, the regime where these regularizers hurt;
they become candidates only if the 40-epoch screen shows a growing fit gap. Read 2026-12-19: Abstract, Secs. Datasets,
Regularization and data augmentations, Pre-training, Scaling datasets with AugReg and compute, Prefer augmentation to
regularization, Summary of recommendations, App. The benefit and harm of regularization.

## Claims
- **AugReg is worth about 10x data on a mid-sized set.** "by judicious use of image augmentations and model
  regularization, one can (pre-)train a model to similar accuracy as by increasing the dataset size by about an order
  of magnitude" (Sec. Scaling datasets with AugReg and compute, l.367-377). *Shown* (Fig. `fig:tenx`).
- **At 10x the data and fixed compute, AugReg hurts small models.** "when using the 10x larger ImageNet-21k dataset and
  keeping compute fixed, \ie running for 30 epochs, any kind of AugReg \emph{hurts} performance for all but the
  largest models. It is only when also increasing the computation budget to 300 epochs that AugReg helps more models,
  although even then, it continues hurting the smaller ones." (Sec. Prefer augmentation to regularization,
  l.439-455). *Shown* (Fig. `fig:heatmap`).
- **Regularization helps less often than augmentation.** "there are significantly more cases where adding
  augmentation helps, than where adding regularization helps [...] when using ImageNet-21k, regularization almost
  always hurts" (same section); "model regularization mainly helps larger models, and only when trained for long"
  (App. The benefit and harm of regularization, l.731-747). *Shown* (Fig. `fig:heatmap_reg`).
- **No simple rule.** "there are no simple rules which AugReg settings to select [...] one needs to be careful not to
  apply AugReg to a model that is too small, or when pre-training for too short" (Summary of recommendations,
  l.555-575). *Stated*.

## Methods and algorithms
Sweep (Sec. Regularization and data augmentations, l.295-323): regularization off, or dropout 0.1 with stochastic depth
(linearly increasing, maximum 0.1); augmentation (RandAugment layers l, magnitude m; mixup alpha) none (0, 0, 0),
light1 (2, 0, 0), light2 (2, 10, 0.2), medium1 (2, 15, 0.2), medium2 (2, 15, 0.5), strong1 (2, 20, 0.5), strong2 (2,
20, 0.8); weight decay 0.1 or 0.03 (decoupled, multiplied by the lr, peak 1e-3): 28 configurations per model and
dataset.

## Mathematical formulations
None needed here.

## Architecture
ViT models of several sizes and patch sizes (Table `tbl:models`, not read in detail).

## Training protocol and hyperparameters
| item | value | status |
|---|---|---|
| data | ImageNet-1k (1.3M images; 1% held out as minival for selection) and ImageNet-21k (about 14M) (Sec. Datasets and metrics) | stated |
| optimizer | Adam, beta1 0.9, beta2 0.999, batch 4096, cosine with 10k linear warm-up steps, gradient clipping at global norm 1 (Sec. Pre-training) | stated |
| length | 300 epochs on ImageNet-1k; 30 and 300 epochs on ImageNet-21k | stated |
| weight decay | 0.1 or 0.03, multiplied by the lr | stated |
| seeds | not stated in the sections read | unknown |

## Published results
Results are heat maps of upstream validation accuracy per model and setting (Figs. `fig:heatmap`, `fig:heatmap_reg`),
not tabulated in the sections read; no number is copied here. Not this project's task; no benchmarks file.

## Ambiguities and reproduction notes
1. "Small" and "large" models are ViTs of millions of parameters on images; the boundary where regularization stops
   helping is set by parameters, data and epochs together, and is not given as a rule. For HIGGS the direction
   transfers (0.2M parameters, 10M rows: regularization should not be needed), not a threshold.
2. HIGGS evidence agrees in part: weight decay 2e-2 helped the 5x512 MLP strongly (E014, I002), dropout did not
   (agenda), and the MLPs memorized in long schedules (I002, I006). The transformer's fit gap at epoch 10 was +0.0039
   BCE between live validation and running training loss (E034 Results, check 5).

## Ideas to test
- **No regularization arm for E034 now.** Add stochastic depth or dropout only if q018's 40-epoch curves show the
  fixed-weight fit gap growing late in the schedule, as the MLP's did (I002, I006); then the comparison is a two-arm
  screen against E034 at its 40-epoch recipe, three seeds, about 5.6 h per arm.

## Citation

```bibtex
@article{Steiner2021How,
  title = {How to train your ViT? Data, Augmentation, and Regularization in Vision Transformers},
  author = {Andreas Steiner and Alexander Kolesnikov and Xiaohua Zhai and Ross Wightman and Jakob Uszkoreit and Lucas Beyer},
  year = {2021},
  eprint = {2106.10270},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV},
  journal = {Transactions on Machine Learning Research (05/2022)}
}
```

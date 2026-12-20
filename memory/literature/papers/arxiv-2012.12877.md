---
type: paper
id: arxiv:2012.12877
title: Training data-efficient image transformers & distillation through attention
authors: [Hugo Touvron, Matthieu Cord, Matthijs Douze, Francisco Massa, Alexandre
    Sablayrolles, Hervé Jégou]
year: 2020
venue: ICML 2021
doi: null
url: https://arxiv.org/abs/2012.12877v2
code: null
datasets: [ImageNet-1k]
tags: [vision-transformer, distillation, distillation-token, training-recipe, regularization,
  research-2026-12-19]
relevance: high
status: read
ingested: '2026-12-19'
version: v2
categories: [cs.CV]
source_sha256: 30deb6c8b8e62b4963f3812eb4401b09b232f1ba6b700b15ef0334fd16ad6eee
bibtex_source: s2
---

## TL;DR

> Abstract (verbatim): Recently, neural networks purely based on attention were shown to address image understanding tasks such as image classification. However, these visual transformers are pre-trained with hundreds of millions of images using an expensive infrastructure, thereby limiting their adoption. In this work, we produce a competitive convolution-free transformer by training on Imagenet only. We train them on a single computer in less than 3 days. Our reference vision transformer (86M parameters) achieves top-1 accuracy of 83.1% (single-crop evaluation) on ImageNet with no external data. More importantly, we introduce a teacher-student strategy specific to transformers. It relies on a distillation token ensuring that the student learns from the teacher through attention. We show the interest of this token-based distillation, especially when using a convnet as a teacher. This leads us to report results competitive with convnets for both Imagenet (where we obtain up to 85.2% accuracy) and when transferring to other tasks. We share our code and models.

DeiT: vision transformers trained on ImageNet-1k only (1.28M images), by a heavy augmentation and regularization recipe
and a distillation token, a second token trained on the teacher's decision. A convnet teacher gave better transformer
students than a transformer teacher, students exceeded their convnet teachers (RegNetY-4GF at 80.0% taught DeiT-B to
82.7%), and hard-label distillation beat soft distillation, which gave nothing at DeiT-B. For HIGGS: (1) a teacher of
another architecture can lift a transformer student above both, which bears on distilling E031's MLPs (or the
MLP-plus-transformer mixture) into E034's transformer; (2) the regularizers that DeiT needs at 86M parameters on 1.28M
images are not evidence for a 0.2M-parameter network on 10M rows. Read 2026-12-19: Abstract, Secs. Distillation
through attention (soft, hard, distillation token, joint classifiers), Convnet teachers, Comparison of distillation
methods, Agreement with the teacher, Number of epochs, Training details and ablation; Tables `tab:teacher`,
`tab:distillation`, `tab:agreement`, `tab:ablation`, `tab:comp_hyperparameters`.

## Claims
- **A convnet teacher beats a transformer teacher.** "We have observed that using a convnet teacher gives better
  performance than using a transformer"; "probably due to the inductive bias inherited by the transformers through
  distillation" (Sec. Convnets teachers, l.357-390). Table `tab:teacher` (student DeiT-B, 224 px): teacher DeiT-B
  81.8 gives 81.9; RegNetY-4GF 80.0 gives 82.7; RegNetY-8GF 81.7 gives 82.7; RegNetY-16GF 82.9 gives 83.1. *Shown*;
  single runs (no spread in the table).
- **The student exceeds a weaker teacher of another architecture.** Same table: RegNetY-4GF (80.0) to 82.7, above
  both the teacher and DeiT-B without distillation (81.8, Table `tab:distillation`). *Shown*.
- **Hard beats soft distillation for these transformers.** "hard distillation reaches 83.0\% at resolution
  224$\times$224, compared to the soft distillation accuracy of 81.8\%" (Sec. Comparison of distillation methods,
  l.390-403); soft distillation equals no distillation at DeiT-B (81.8 both; Table `tab:distillation`). *Shown*. The
  soft setting used tau 3.0 and lambda 0.1 ("typical values", Sec. Initialization and hyper-parameters), so the soft
  arm put 10% weight on the teacher.
- **A separate distillation token helps.** Class + distillation heads 83.4 against hard distillation with the class
  token only 83.0 (DeiT-B 224; Table `tab:distillation`); two plain class tokens "converge towards the same vector
  (cos=0.999)" and bring nothing (Sec. Distillation token, l.288-303). *Shown*.
- **Distilled students keep improving with epochs.** "while for the latter the performance saturates with longer
  schedules, our distilled network clearly benefits from a longer training time" (Sec. Number of epochs, l.443-480;
  Fig. `fig:distillation_epochs`). *Shown*.
- **The recipe's regularizers were necessary at this data size.** Without stochastic depth the model "did not train
  well" (3.4%*), without repeated augmentation 76.5 against 81.8; dropout lowered it to 81.3; EMA +0.1 (81.9) (Table
  `tab:ablation`). *Shown* at fixed, possibly suboptimal hyperparameters (caption).

## Methods and algorithms
Soft distillation: $(1-\lambda)\mathcal{L}_{CE}(\psi(Z_s), y) + \lambda\tau^2\mathrm{KL}(\psi(Z_s/\tau),
\psi(Z_t/\tau))$. Hard-label distillation: $\frac12\mathcal{L}_{CE}(\psi(Z_s), y) + \frac12\mathcal{L}_{CE}(\psi(Z_s),
y_t)$ with $y_t = \mathrm{argmax}_c Z_t(c)$ on the augmented image. Distillation token: an extra learned token whose
output head is trained on the distillation term while the class token's head is trained on the label; at test time
the two heads' softmax outputs are added (late fusion) (Sec. Distillation through attention, l.238-310).

## Mathematical formulations
- Eq. soft: $\mathcal{L}_\mathrm{global} = (1-\lambda) \mathcal{L}_\mathrm{CE}(\psi(Z_\mathrm{s}),y) + \lambda \tau^2
  \mathrm{KL}(\psi(Z_\mathrm{s}/\tau),\psi(Z_\mathrm{t}/\tau))$.
- Eq. hard: $\mathcal{L}_\mathrm{global}^\mathrm{hardDistill} = \frac12\mathcal{L}_\mathrm{CE}(\psi(Z_s),y) +
  \frac12\mathcal{L}_\mathrm{CE}(\psi(Z_s),y_\mathrm{t})$.

## Architecture
ViT without convolutions: DeiT-Ti, -S, -B (B: 86M parameters), class token, patch tokens, plus the distillation token
for the distilled variants (Secs. Vision transformer overview, Transformer models).

## Training protocol and hyperparameters
| item | value | status |
|---|---|---|
| data | ImageNet-1k only | stated |
| optimizer | AdamW, lr 5e-4 x batch/512, weight decay 0.05, batch 1024, cosine, 5 warm-up epochs, 300 epochs (Table `tab:comp_hyperparameters`) | stated |
| regularization | label smoothing 0.1, stochastic depth 0.1, repeated augmentation, RandAugment 9/0.5, mixup 0.8, cutmix 1.0, random erasing 0.25, no dropout (same table) | stated |
| initialization | truncated normal (Sec. Initialization and hyper-parameters) | stated |
| distillation | teacher RegNetY-16GF (84M parameters, 82.9%) trained on the same data and augmentation; soft tau 3.0, lambda 0.1 (Secs. Convnets teachers; Initialization) | stated |
| seeds | ± 0.2 and ± 0.1 on the default row of Table `tab:ablation`; run count not stated in the sections read | unknown |

## Published results
ImageNet top-1 (Table `tab:distillation`, 224 px, Ti / S / B): no distillation 72.2 / 79.8 / 81.8; soft distillation
72.2 / 79.8 / 81.8; hard distillation 74.3 / 80.9 / 83.0; distilled class head 73.9 / 80.9 / 83.0; distillation head
74.6 / 81.1 / 83.1; class + distillation 74.5 / 81.2 / 83.4. Teachers (Table `tab:teacher`) as in Claims. Not this
project's task; no benchmarks file.

## Ambiguities and reproduction notes
1. Hard labels discard the teacher's confidence. With ten classes and more, under augmentation that changes the
   image, the teacher's argmax carries information the true label does not (the paper's reading); for a binary,
   AUC-scored task, a hard teacher label is a weaker ranking signal than the teacher's probability. The soft-against-
   hard result is therefore not transferable to HIGGS as it stands, and the soft arm here was weighted 0.1.
2. Most comparisons are single runs; differences of 0.1-0.4 points are within the ± 0.2 of the default row.
3. The convnet-teacher advantage is attributed to inductive bias "probably"; the agreement table supports that the
   distilled student moves towards the teacher (disagreement 0.102 with the convnet against 0.133 for DeiT-B trained
   alone, Table `tab:agreement`), not that bias is the cause.

## Ideas to test
- **MLP-ensemble teacher for the transformer, with a distillation token.** Train E034's transformer with a second
  output token whose head fits the soft targets of a teacher of another architecture (E031's five E028 networks, or
  the E045 mixture), the class token's head the labels, and average the two heads at evaluation. DeiT's evidence that
  a different-architecture teacher lifts a transformer student above itself and its teacher (82.7 against 81.8 and
  80.0) is the reason to try it; E032 found that a soft-target MLP student kept 64% of E031's gain. Cost: about 40
  lines (an extra token, a second head, the target cache of `higgs.distill`), E034's time per epoch plus the teacher
  targets (cached once). Expected: unknown; the student would have to beat E034 alone by more than the seed spread.
- **Not from this paper:** DeiT's regularizers (stochastic depth, repeated augmentation, mixup) were needed for 86M
  parameters on 1.28M images; E034 has 0.2M parameters on 10M rows and showed no fit gap at epoch 10 (E034 Results,
  check 5).

## Citation

```bibtex
@Article{Touvron2020TrainingDI,
 author = {Hugo Touvron and M. Cord and M. Douze and Francisco Massa and Alexandre Sablayrolles and H. Jégou},
 booktitle = {International Conference on Machine Learning},
 journal = {ArXiv},
 title = {Training data-efficient image transformers \& distillation through attention},
 volume = {abs/2012.12877},
 year = {2020}
}
```

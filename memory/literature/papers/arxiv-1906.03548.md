---
type: paper
id: arxiv:1906.03548
title: Four Things Everyone Should Know to Improve Batch Normalization
authors: [Cecilia Summers, Michael J. Dinneen]
year: 2020
venue: ICLR 2020
doi: null
url: https://arxiv.org/abs/1906.03548v2
code: null
datasets: [CIFAR-100, SVHN, Caltech-256, Oxford Flowers-102, CUB-2011, ImageNet]
tags: [batchnorm, weight-decay, batchnorm-gain, regularization, ghost-batchnorm]
relevance: medium
status: read
ingested: '2026-12-17'
version: v2
categories: [cs.LG, cs.CV, stat.ML]
source_sha256: 533830da3c04dd970f814cb09b06374c362e62cfb65e5d08926496196d5f5e2d
---

## TL;DR

> Abstract (verbatim): A key component of most neural network architectures is the use of normalization layers, such as Batch Normalization. Despite its common use and large utility in optimizing deep architectures, it has been challenging both to generically improve upon Batch Normalization and to understand the circumstances that lend themselves to other enhancements. In this paper, we identify four improvements to the generic form of Batch Normalization and the circumstances under which they work, yielding performance gains across all batch sizes while requiring no additional computation during training. These contributions include proposing a method for reasoning about the current example in inference normalization statistics, fixing a training vs. inference discrepancy; recognizing and validating the powerful regularization effect of Ghost Batch Normalization for small and medium batch sizes; examining the effect of weight decay regularization on the scaling and shifting parameters gamma and beta; and identifying a new normalization algorithm for very small batch sizes by combining the strengths of Batch and Group Normalization. We validate our results empirically on six datasets: CIFAR-100, SVHN, Caltech-256, Oxford Flowers-102, CUB-2011, and ImageNet.

Summary (read for I006: only Sec. "Batch Normalization and Weight Decay" and the experimental details): weight decay
on BatchNorm's gain and shift regularizes only through paths to the output that pass through no further
normalization layer; it gave +0.3% on CIFAR-100 (ResNet-18, 10 runs), +0.91% on Caltech-256 with ResNet-50, -0.13%
with Inception-v3 (no residual paths) and no change on SVHN. For I006's plain MLP (no residual paths) this predicts
that decay on the gains acts mainly through the last BatchNorm layer, i.e. on the output scale, not on the hidden
layers' function (Ideas to test).

## Claims
- **Where decay on gamma and beta can act** (Sec. "Batch Normalization and Weight Decay", l.760): "weight decay on
  $\gamma$ and $\beta$ can have a regularization effect so long as there is a path in the network between the layer in
  question and the ultimate output of the network, as if such paths do not pass through another normalization layer,
  then the weight decay is never ``undone'' by normalization." *Stated* (an argument); supported by the architecture
  contrast below.
- **CIFAR-100** (l.763): "We evaluated the effects of weight decay on $\gamma$ and $\beta$ on CIFAR-100 across 10 runs,
  where we found that incorporating it improved accuracy by a small but significant $0.3\%$ ($P = 0.002$).
  Interestingly, even though $\gamma$ has a multiplicative effect, we did not find it mattered whether $\gamma$ was
  regularized to $0$ or $1$ ($P = 0.46$)". *Shown* (validation split, l.799).
- **Architecture decides the sign** (l.765): "for Inception-v3, incorporating weight decay on $\gamma$ and $\beta$
  actually \emph{hurt} performance by $0.13\%$ (mean across 3 trials), while it improved performance for the ResNet-50
  network by $0.91\%$". *Shown* (Caltech-256).
- **No effect when not overfitting** (l.767): "On SVHN, where the baseline ResNet-18 already had a performance of
  $98.79\%$, we found a similar pattern as with Ghost Batch Normalization --- introducing this regularization produced
  no change." *Shown*.
- **Summary** (l.770): "Regularization in the form of weight decay on the normalization parameters $\gamma$ and
  $\beta$ can be applied to any normalization layer, but is only effective in architectures with particular
  connectivity properties like ResNets and in tasks for which models are already overfitting." *Stated*.
- **Decay on the weights before BatchNorm acts through the effective lr** (l.755): "weight decay actually has a subtle
  effect on the effective learning rate of networks trained with Batch Normalization --- without weight decay, the
  weights in a batch-normalized network grow to have large magnitudes, which has an inverse effect on the effective
  learning rate". *Stated*, citing others.

## Methods and algorithms
Ablation of weight decay on BatchNorm's gamma and beta (on or off; gamma decayed toward 0 or toward 1) with all other
hyperparameters fixed; ResNet-18 on CIFAR-100 and SVHN, ResNet-50 and Inception-v3 on Caltech-256.

## Mathematical formulations
None needed for I006: weight decay scales parameters by 1 - delta after each update (l.753).

## Architecture
ResNet-18 "with 64, 128, 256, and 512 filters across blocks" for CIFAR-100 and SVHN; Inception-v3 and ResNet-50 for
Caltech-256 (Sec. "Experimental Details", l.804-805). ReLU convolutional networks; no MLP, no tabular data.

## Training protocol and hyperparameters
- Splits: "All results in Sec.~\ref{sec:methods} were performed on the validation datasets" (l.799); CIFAR-100: 40,000
  training and 10,000 validation images from the training set (l.800). *Stated*.
- Runs: 10 (CIFAR-100), 3 (Caltech-256, Inception-v3) (l.763, l.765). *Stated*.
- Optimizer, learning rate, schedule, epochs and the decay value: not stated in the sections read. *Unknown*.
- Stopping rule: *unknown*.

## Published results
Validation accuracy differences only (no absolute accuracies for the ablation): CIFAR-100 ResNet-18 +0.3% (10 runs,
P = 0.002; gamma toward 0 vs 1, P = 0.46); Caltech-256 Inception-v3 -0.13% (3 trials), ResNet-50 +0.91%; SVHN ResNet-18
no change from 98.79% (Sec. "Batch Normalization and Weight Decay", l.763-767). Not on this project's task; nothing
added to `benchmarks/`.

## Ambiguities and reproduction notes
1. The decay value and optimizer are not given, so the size of the effect cannot be transferred; only its sign
   pattern by architecture can.
2. The "undone by normalization" argument assumes the scale of a BatchNorm layer's output is removed by the next
   normalization. That holds exactly for a positively homogeneous activation such as ReLU up to the shift; with SiLU
   (I006) gamma also changes where on the nonlinearity a unit operates, so decay on the inner gains is not fully
   undone. This is an inference about I006's network, not a statement of the paper.
3. Whether gamma and beta were decayed with the same coefficient as the weights is not stated.

## Ideas to test
- **I006, decay on the BatchNorm gains and shifts (2026-12-17).** In E028's MLP (Linear -> BatchNorm -> SiLU, five
  blocks, no shortcuts) only the last BatchNorm layer has a path to the output that passes through no further
  normalization (l.760); the paper's Inception-v3 case is the analogue and lost 0.13%. Expected: decay on gains 1-4
  acts at most on the shape of the SiLU inputs; decay on gain_5 and shift_5 bounds the output scale |gain_5 x w_out|
  that grew 2.22 times in E028, the calibration part of the val BCE rise. It does not change the effective angular
  step of the hidden matrices, so it does not test the issue's main mechanism; it tests the output-scale channel and
  the "lost function penalty" channel. Risk from this project: under weight decay 71-84% of the layer-5 LayerNorm
  gains went to near 0 (card arxiv:1607.06450, Ideas to test, I003 result), so watch the share of gains near zero.
  Arms: decay on all BatchNorm gains and shifts at 2e-2; decay on gain_5 and shift_5 only. New key (illustrative):
  `optim.weight_decay_norm: {layers: all|last, value: 2.0e-2}`; code: a third parameter group in `make_optimizer`.
  Cost: none per step.
- **I006 outcome (2026-12-18).** Set aside, not tested: it was to follow only if the output-matrix arm helped, and that
  arm (E038) showed no detectable change; it acts on the logit scale, which I006's AUC-based metric does not register.
  E038 did show that, without decay on gain_5, the gains take back the scale an output decay removes (mean |gain_5|
  0.321 against 0.221 at epoch 40). I006 was closed as wontfix.

## Citation

```bibtex
@inproceedings{Summers2019Four,
  title = {Four Things Everyone Should Know to Improve Batch Normalization},
  author = {Cecilia Summers and Michael J. Dinneen},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year = {2020},
  eprint = {1906.03548},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG}
}
```

Card year set from 2019 (arXiv) to 2020 on 2026-12-17 to match the venue (ICLR 2020) and the BibTeX entry; the key keeps the year labmind assigned.

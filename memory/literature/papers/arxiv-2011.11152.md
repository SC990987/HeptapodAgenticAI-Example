---
type: paper
id: arxiv:2011.11152
title: 'On the Overlooked Pitfalls of Weight Decay and How to Mitigate Them: A Gradient-Norm
  Perspective'
authors: [Zeke Xie, Zhiqiang Xu, Jingzhao Zhang, Issei Sato, Masashi Sugiyama]
year: 2020
venue: NeurIPS 2023 (arXiv comment)
doi: null
url: https://arxiv.org/abs/2011.11152v6
code: null
datasets: [CIFAR-10, CIFAR-100, ImageNet, Penn TreeBank]
tags: [weight-decay, adam, adamw, weight-decay-schedule, adams]
relevance: low
status: read
ingested: '2026-12-17'
version: v6
categories: [cs.LG, cs.AI]
source_sha256: 6196a4deb205c2bd350b0687806d31131fc8d69ed826b52e99c067ed62d16926
---

## TL;DR

> Abstract (verbatim): Weight decay is a simple yet powerful regularization technique that has been very widely used in training of deep neural networks (DNNs). While weight decay has attracted much attention, previous studies fail to discover some overlooked pitfalls on large gradient norms resulted by weight decay. In this paper, we discover that, weight decay can unfortunately lead to large gradient norms at the final phase (or the terminated solution) of training, which often indicates bad convergence and poor generalization. To mitigate the gradient-norm-centered pitfalls, we present the first practical scheduler for weight decay, called the Scheduled Weight Decay (SWD) method that can dynamically adjust the weight decay strength according to the gradient norm and significantly penalize large gradient norms during training. Our experiments also support that SWD indeed mitigates large gradient norms and often significantly outperforms the conventional constant weight decay strategy for Adaptive Moment Estimation (Adam).

**Source mismatch (read first).** The arXiv record of v6 (title and abstract above, comment "NeurIPS 2023") does not
match the LaTeX in the v6 e-print: its single file `AdamSNeurIPS.tex` is titled "Understanding and Scheduling Weight
Decay" (l.76), calls the method "Stable Weight Decay", and contains no gradient-norm analysis (no occurrence of
"gradient norm" in its text). The claims below are only those of the e-print text; the abstract's gradient-norm
claims ("large gradient norms at the final phase [...] poor generalization") were not found in the source and must not
be cited from this card.

Summary (e-print text): AdamS scales Adam's decoupled decay by 1/mean(v_t)^p (p = 0.5): per step theta <- (1 - eta
lambda / mean(v_t)^0.5) theta - eta m_t / sqrt(v_t). On CIFAR (step schedule, 3 runs) AdamS had lower test error
than AdamW in every model of Table `table:cifar`; on ImageNet the gain "becomes marginal". For I006 it is a weaker
relative of the schedule-coupled decay of card arxiv:2506.02285: for a BatchNorm layer the gradient grows as the norm
shrinks, so AdamS's decay weakens late in training (Ideas to test).

## Claims
- **Decoupled decay in Adam has moving minima** (Sec. "Stable Weight Decay", l.366): "\textbf{Decoupled weight decay is
  unstable weight decay in adaptive gradient methods.}"; the stationary point of AdamW's regularized loss depends on
  v_t (Eq. `eq:dwdbias`), and "There is no guarantee that $v_{t}$ will be constant for $t$." *Derived* (momentum
  ignored).
- **The scheduler** (l.426-432, Eq. `eq:adams`): theta_t = (1 - eta vbar_t^{-p} lambda) theta_{t-1} - eta v_t^{-1/2}
  dL/dtheta, with "$\bar{v}_{t}$ is the mean of all elements of the vector $v_{t}$"; "We recommend $p=0.5$ as the
  default value in AdamS"; "Decoupled Weight Decay [...] is a special case of Stable Weight Decay with $p=0$."
  *Stated*.
- **Image classification** (Sec. "Empirical Analysis of Stable Weight Decay", l.471): "In our experiments, AdamS always
  leads to lower test errors." and "on ImageNet, the improvement of AdamS over AdamW becomes marginal." *Shown*
  (Table `table:cifar`; Fig. `fig:imagenet`).
- **Limitation** (l.477): "for LSTM on Penn TreeBank, $L_{2}$ regularization yields better test results than both
  Decoupled Weight Decay and SWD." *Shown*.

## Methods and algorithms
Algorithm `algo:AdamS`: Adam moments as usual; the decay term is eta lambda theta / mean(v_hat_t)^p, applied per
parameter tensor (mean over all elements of v_hat, inferred from "mean of all elements of the vector").

## Mathematical formulations
- Eq. `eq:adams` (l.427): theta_t = (1 - eta vbar_t^{-p} lambda) theta_{t-1} - eta v_t^{-1/2} grad L.
- Eq. `eq:dwdbias`: theta_hat* - theta* = - lambda v_t^{1/2} (H + lambda v_t^{1/2})^{-1} theta* for AdamW.

## Architecture
ResNet18/34/50, VGG16, DenseNet121, GoogLeNet (CIFAR, ImageNet), LSTM (Penn TreeBank) (l.444). No MLP, no tabular data.

## Training protocol and hyperparameters
- CIFAR (Appx. "Image Classification on CIFAR-10 and CIFAR-100", l.583-591): Adam-family lr 1e-3, batch 128, lr
  divided by 10 at epochs {80, 160} (CIFAR-10) and {100, 150} (CIFAR-100); L2 and SWD strength 5e-4, AdamW's decoupled
  decay 0.5 ("we choose $\lambda_{W} = \frac{\lambda_{L_{2}}}{\eta}$"); three repeats. *Stated*. Total epochs:
  *unknown* (the drop epochs suggest about 200; l.599 gives drops at 0.4E and 0.8E for the large-batch runs).
- Reported metric: "the optimal test errors computed over three runs" (Table `table:cifar` caption, l.151), i.e. the
  best test error over training: selection on the test set. *Stated*.

## Published results
Table `table:cifar` (test error %, mean with std over 3 runs, best over training): CIFAR-10 ResNet18 AdamS 4.91 (0.04),
AdamW 5.08 (0.07), Adam 6.96 (0.02), SGD 5.01 (0.03); VGG16 AdamS 6.09 (0.11), AdamW 6.59 (0.13); CIFAR-100 ResNet34
AdamS 21.76 (0.42), AdamW 22.99 (0.40), SGD 21.52 (0.37); DenseNet121 AdamS 20.52 (0.26), AdamW 21.55 (0.14);
GoogLeNet AdamS 21.05 (0.18), AdamW 21.29 (0.17). ImageNet ResNet50 (Fig. `fig:imagenet` caption, l.467): lowest
top-1 test errors AdamS 24.19%, AdamW 24.29%, Adam 30.07%. Not on this project's task; nothing added to `benchmarks/`.

## Ambiguities and reproduction notes
1. Source and record disagree (see the note under the abstract). Unresolved; only the e-print text is used here.
2. "Optimal test errors" are minima over training on the test set (l.151), so the comparison favours methods with
   noisier curves less than a fixed-epoch readout would; no validation split is described for CIFAR.
3. Decay values are not comparable across methods: AdamW's 0.5 against 5e-4 for SWD, matched by "similar convergence
   speed" (l.585), not by a tuned optimum for each.

## Ideas to test
- **I006, low priority (2026-12-17).** AdamS on E028 would divide the hidden matrices' decay by the RMS of their
  gradients. For a scale-invariant matrix the gradient scales as 1/|W| (card arxiv:2305.17212, Eq. `eq:grad_inv`), so
  the decay weakens as the norm shrinks; with the issue's norm recursion this gives an equilibrium norm proportional
  to lr^(1/3) and an angular step proportional to lr^(2/3) (derivation here, not in the paper), between AdamW's
  lr^(1/2) and the lr^1 of schedule-coupled decay (arxiv:2506.02285) or fixed norms (arxiv:2102.03497). It also
  rescales the decay of the output layer by its gradient size. Rank it below those two: same direction, weaker, and
  with a decay value that must be re-tuned (Ambiguities 3).

## Citation

```bibtex
@article{Xie2020On,
  title = {On the Overlooked Pitfalls of Weight Decay and How to Mitigate Them: A Gradient-Norm Perspective},
  author = {Zeke Xie and Zhiqiang Xu and Jingzhao Zhang and Issei Sato and Masashi Sugiyama},
  year = {2020},
  eprint = {2011.11152},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG}
}
```

---
type: paper
id: arxiv:1810.12281
title: Three Mechanisms of Weight Decay Regularization
authors: [Guodong Zhang, Chaoqi Wang, Bowen Xu, Roger Grosse]
year: 2019
venue: ICLR 2019
doi: null
url: https://arxiv.org/abs/1810.12281v1
code: null
datasets: [MNIST, CIFAR-10, CIFAR-100]
tags: [weight-decay, batchnorm, effective-learning-rate, adam, k-fac, output-layer]
relevance: high
status: read
ingested: '2026-12-17'
version: v1
categories: [cs.LG, stat.ML]
source_sha256: c53661376b0ce383797023daf26dd2914c202e4dfba2f86554e254b372974001
---

## TL;DR

> Abstract (verbatim): Weight decay is one of the standard tricks in the neural network toolbox, but the reasons for its regularization effect are poorly understood, and recent results have cast doubt on the traditional interpretation in terms of $L_2$ regularization. Literal weight decay has been shown to outperform $L_2$ regularization for optimizers for which they differ. We empirically investigate weight decay for three optimization algorithms (SGD, Adam, and K-FAC) and a variety of network architectures. We identify three distinct mechanisms by which weight decay exerts a regularization effect, depending on the particular optimization algorithm and architecture: (1) increasing the effective learning rate, (2) approximately regularizing the input-output Jacobian norm, and (3) reducing the effective damping coefficient for second-order optimization. Our results provide insight into how to improve the regularization of neural networks.

Summary (read for I006: Sec. "Mechanism I: Higher Effective Learning Rate", Table `tab:classification`, Appx.
"Experiments Details"): in BatchNorm networks trained with SGD or Adam, weight decay's benefit comes from the effective
learning rate of the normalized layers: decay applied to the top (unnormalized) layer alone did not appear to matter,
and rescaling the weights of a network without decay to the norms of a decayed one closed almost the whole gap. For
I006 this says that the hidden layers' effective step, not the output layer's decay, is where weight decay acts in a
BatchNorm network, and it is the precedent for prescribing norms (hence effective steps) directly.

## Claims
- **No function penalty in BatchNorm layers** (Sec. "Mechanism I", l.824-828): "for a network with Batch
  Normalization (BN), an $L_2$ penalty does not meaningfully constrain the reprsentation, because the network's
  predictions are invariant to rescaling of the weights and biases. [...] Hence, in principle, adding weight decay to
  layers with BN should have no effect on the optimal solution." *Stated* (the BN layer is placed before the
  activation, as in I006).
- **Effective lr** (l.857-858, Eq. `eq:sgd-bn`, l.854): "the effective learning rate is approximately proportional to
  $\lr/\|\params_l\|_2^2$. Which means that by decreasing the scale of the weights, weight decay regularization
  increases the effective learning rate." *Derived* for SGD.
- **Top-layer decay does not matter** (l.872): "In all cases, we observe that whether weight decay was applied to the
  top (fully connected) layer did not appear to matter; whether it was applied to the reamining (convolution) layers
  explained most of the generalization effect." *Shown* (Fig. `fig:first-order-reg`, SGD and Adam, CIFAR-100; caption, l.837:
  "Most of the generalization effect of weight decay is due to applying it to layers with BN.").
- **Norm matching reproduces decay** (l.874): rescaling the weights of a network without decay after each epoch to the
  norms of the decayed network "eliminates almost the entire generalization gap; it is fully closed by also adding
  weight decay to the top layer ({\color{cyan} wd-fc+wn-conv}). Hence, we conclude that for BN networks trained with
  SGD or Adam, weight decay achieves its regularization effect primarily through the effective learning rate."
  *Shown* (Fig. `fig:norm-correction`, ResNet32 CIFAR-100); the figure shows SGD (the text extends it to Adam).
- **Adam behaves alike** (l.830): "For simplicity, this section focuses on SGD, but we've observed similar behavior
  when Adam is used as the optimizer." *Stated*; Fig. `fig:first-order-reg` includes Adam.
- **Decay beats L2 where they differ** (Introduction, l.658): "we found that weight decay consistently outperformed
  $L_2$ regularization in cases where they differ." *Shown* in Table `tab:classification`.

## Methods and algorithms
Ablations of where weight decay is applied (none, conv layers, top layer, all); norm transfer: a network without
decay whose layers are rescaled every epoch to the norms of a decayed network ("wn-conv"); comparison of SGD, Adam and
K-FAC with and without decay.

## Mathematical formulations
- BN invariance (l.826): BN(x; alpha theta_l) = BN(x; theta_l) for alpha > 0.
- Eq. `eq:sgd-bn` (l.854): direction update with step lr ||theta_l||^-2 (I - theta_hat theta_hat^T) grad + O(lr^2).

## Architecture
VGG16 and ResNet32 widened 4 times (CIFAR), fully connected networks (MNIST) (Appx. "Experiments Details",
l.1025-1027). BatchNorm before the activation (l.824). No tabular data.

## Training protocol and hyperparameters
- Batch 128 by default; SGD and Adam for 200 epochs with the lr divided by 10 every 60 epochs (80 for batch 2K)
  (l.1032). *Stated*.
- Hyperparameters (lr and decay) by grid search on "held-out 5k validation set", then "we retrain the model with both
  training data and validation data" (l.1036-1037). *Stated*.
- Adam's decay: the paper's weight decay for preconditioned optimizers (Adam, K-FAC), Eq. `eq:ng-wd` (Sec. "The
  Effectiveness of Weight Decay", l.789-791): θ ← (1 − ηβ)θ − ηC⁻¹∇L (β, the paper's decay rate per step, l.780, is λ in this project's notation), the decay multiplied by the lr and not
  preconditioned, set against L2, Eq. `eq:ng-l2` (l.784-786). *Stated* as the definition; that its Adam runs use it
  is *Inferred* from the paper's terms, which keep weight decay and L2 apart (l.652, l.658, l.796-809, Fig.
  `fig:first-order-reg` caption l.837).
- Seeds and the reported checkpoint (final or best): *unknown* for Table `tab:classification`.

## Published results
Table `tab:classification` (test accuracy, %, without / with weight decay; B = BatchNorm, D = augmentation): CIFAR-10
VGG16 B+D: SGD 91.71 / 93.39, Adam 92.89 / 93.62; ResNet32 B+D: SGD 92.95 / 95.14, Adam 93.63 / 94.66; CIFAR-100 VGG16
B+D: SGD 68.42 / 73.31, Adam 69.88 / 74.22; ResNet32 B+D: SGD 73.61 / 77.73, Adam 73.60 / 77.40. No uncertainties,
number of runs not given. Not on this project's task; nothing added to `benchmarks/`.

Read from the curves (2026-12-17, I006 reference check; the text does not discuss it), Fig. `fig:first-order-reg`,
CIFAR-100, Adam column, whose decay is the decoupled form Eq. `eq:ng-wd` (l.791), step schedule (lr / 10 every 60
epochs, l.1032): with decay on the convolutional (BatchNorm) layers, test accuracy falls between the drops at epochs
60 and 120 and recovers at 120; with decay on the top layer alone or without decay it stays flat. Means over epochs
61-70 / 105-118 / 125-140: VGG16 wd-all 0.728 / 0.714 / 0.734, wd-conv 0.718 / 0.709 / 0.729, wd-fc 0.704 / 0.706 /
0.711, baseline 0.691 / 0.693 / 0.696; ResNet32 wd-all 0.761 / 0.746 / 0.770, wd-conv 0.756 / 0.745 / 0.765, wd-fc
0.736 / 0.735 / 0.738, baseline 0.729 / 0.729 / 0.732. Fig. `fig:norm-correction` (ResNet32, CIFAR-100, SGD (inferred from l.830; the caption names
no optimizer), single curves) shows the same decline without any decay once the hidden norms follow the decayed network's: wn-conv 0.749 /
0.692 / 0.764, wd-all 0.761 / 0.715 / 0.773, wd-fc+wn-conv 0.756 / 0.725 / 0.769; the baseline stays near 0.74.

## Ambiguities and reproduction notes
1. The "top layer does not matter" result is read from curves (Fig. `fig:first-order-reg`), for 10- and 100-class
   softmax classifiers with a step schedule; it concerns accuracy, not calibration or log loss.
2. The norm-transfer experiment is shown for SGD; Adam is covered only by the sentence at l.830.
3. Under a step schedule the effective lr "remains more or less constant in each stage" with decay (l.860); the
   paper does not study a cosine or the end of a schedule.

## Ideas to test
- **I006, output layer (2026-12-17).** For accuracy-type metrics this paper found decay on the unnormalized top layer
  "did not appear to matter" (l.872), with a small further gain when added on top of norm matching (l.874). I006's
  output layer is the only unnormalized matrix; its growing scale (|gain_5 x w_out| 2.22 times) is the calibration
  part of the BCE rise (39%), while `auc_ema1_drop` is a ranking metric. Prior from this paper: a larger decay on the
  output layer alone is unlikely to remove the AUC drop; test it as a cheap arm (`optim.weight_decay_out`, new key)
  only to separate the output-scale channel, judged on the AUC drop and on val BCE after recalibration.
- **I006, norm prescription works (precedent).** Setting each normalized layer's norm by hand reproduced the effect of
  decay (l.874). Prescribing the hidden norms (fixed, or following a chosen path) is therefore a legitimate way to set
  the effective-step schedule, as in cards arxiv:2102.03497 (weight rescaling) and arxiv:2305.17212 (rotational
  variants).
- **I006 outcome (2026-12-18).** The output-layer arm ran as E038 (8e-2 on the output matrix, 2e-2 on the hidden ones,
  40 epochs, seeds 1-3): no detectable change in `auc_ema1_drop` (+0.00012) or in the kept EMA-1 (+0.00002), in line
  with the prior from this paper; layer 5's BatchNorm gains, which carry no decay, grew and offset it (logit standard
  deviation 3.271 against 3.254). Technique note `stronger-weight-decay-on-the-output-matrix-of-a-batchnorm-mlp`
  (no-effect). The norm-prescription idea was not tested; I006 was closed as wontfix.

## Citation

```bibtex
@inproceedings{Zhang2018Three,
  title = {Three Mechanisms of Weight Decay Regularization},
  author = {Guodong Zhang and Chaoqi Wang and Bowen Xu and Roger Grosse},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year = {2019},
  eprint = {1810.12281},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG}
}
```

Card year set from 2018 (arXiv) to 2019 on 2026-12-17 to match the venue (ICLR 2019) and the BibTeX entry; the key keeps the year labmind assigned.

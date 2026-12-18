---
type: paper
id: arxiv:2211.08403
title: 'REPAIR: REnormalizing Permuted Activations for Interpolation Repair'
authors: [Keller Jordan, Hanie Sedghi, Olga Saukh, Rahim Entezari, Behnam Neyshabur]
year: 2023
venue: ICLR 2023
doi: null
url: https://arxiv.org/abs/2211.08403v3
code: null
datasets: [MNIST, CIFAR-10, ImageNet]
tags: [weight-averaging, batchnorm, layernorm, interpolation, variance-collapse]
relevance: medium
status: read
ingested: '2026-12-17'
version: v3
categories: [cs.LG, cs.AI, cs.CV, stat.ML]
source_sha256: fdb59a1c3aedc65bfba319c74748619fa55a963ac346c9219493365b701c89da
bibtex_source: manual
---

## TL;DR

> Abstract (verbatim): In this paper we look into the conjecture of Entezari et al. (2021) which states that if the permutation invariance of neural networks is taken into account, then there is likely no loss barrier to the linear interpolation between SGD solutions. First, we observe that neuron alignment methods alone are insufficient to establish low-barrier linear connectivity between SGD solutions due to a phenomenon we call variance collapse: interpolated deep networks suffer a collapse in the variance of their activations, causing poor performance. Next, we propose REPAIR (REnormalizing Permuted Activations for Interpolation Repair) which mitigates variance collapse by rescaling the preactivations of such interpolated networks. We explore the interaction between our method and the choice of normalization layer, network width, and depth, and demonstrate that using REPAIR on top of neuron alignment methods leads to 60%-100% relative barrier reduction across a wide variety of architecture families and tasks. In particular, we report a 74% barrier reduction for ResNet50 on ImageNet and 90% barrier reduction for ResNet18 on CIFAR10.

When the weights of two aligned networks are averaged, the variance of each hidden unit shrinks below the average of
the endpoints' variances, and the shrinkage compounds with depth ("variance collapse"). REPAIR restores each unit's
mean and standard deviation with an affine correction estimated on about 5,000 training examples. For networks with
BatchNorm after every convolution, REPAIR applied only to the convolutional outputs equals resetting the BatchNorm
statistics; full REPAIR, which also corrects residual-block outputs, does more (ResNet50 midpoint 53.2% to 56.5%, Sec.
ImageNet). Without it, BatchNorm midpoints collapse, while LayerNorm midpoints barely suffer. For I005 it measures how
far an averaged network's unit statistics depart from those of the networks averaged (variance collapse); that
statistics averaged along with the weights (candidate 2) therefore misstate the averaged network's own statistics is
I005's reading, which REPAIR does not test. It also gives the BatchNorm/LayerNorm contrast that I005 saw (E024 against
E025). Read for I005 (2026-12-17): Secs. Preliminaries (interpolation), Variance collapse in interpolated networks,
the correction (both variants), Normalization layer, ImageNet, App. Further discussion of related work, Training
hyperparameters, PyTorch wrapper pseudocode.

## Claims
- **Variance collapse.** "hidden units undergo a \emph{variance collapse}. That is, the variance of their activations
  progressively decays as we move deeper into the network"; for VGG on CIFAR-10 and ResNet50 on ImageNet "variance by
  the final layers decays by more than 10$\times$" (Sec. Identifying the problem: Variance Collapse, source.tex
  l.720-725; Fig. `fig:layerwise`). *Shown*. The measure is the ratio of a layer's summed unit variances in the
  interpolated network to the mean of the endpoints'.
- **Mechanism.** For a first-layer unit, $X_\alpha = (1-\alpha)X_1 + \alpha X_2$, and at the midpoint with equal
  standard deviations $\Var(X_\alpha) = (0.5 + 0.5\cdot\mathrm{corr}(X_1, X_2))\cdot\Var(X_1)$: "With our typical
  value of $\mathrm{corr}(X_1, X_2) \approx 0.4$ for aligned networks, this yields $\Var(X_\alpha) =
  0.7\cdot\Var(X_1)$: a 30\% reduction compared to the endpoint networks." and "intuitively we expect this decay to
  compound with depth" (Sec. Why does this phenomenon occur?, l.725-738). *Derived* for the first layer, *argued*
  beyond it. The mean of a first-layer unit is the interpolation of the endpoints' means: "Condition
  (\ref{eq:statprop}) will already be satisfied for this unit by virtue of the equation $X_\alpha = (1 - \alpha)
  \cdot X_1 + \alpha \cdot X_2$" (Sec. Closed-form approximate variant, l.762-778).
- **Sample count.** "we pass a set of training data through the network ($\sim$5,000 examples suffices) so that the
  running mean and variance parameters of our added BatchNorm layers will be accurately estimated" (Sec.
  Forward-pass exact variant, l.778-789; again in App. PyTorch wrapper module pseudocode). *Stated*.
- **For BatchNorm networks the correction is a statistics reset.** "for architectures which contain BatchNorm after
  every convolutional layer, applying \name only to convolutional layer outputs is mathematically equivalent to
  resetting the BatchNorm statistics of the network. Performing such a reset on averaged networks goes back to
  \citep{izmailov2018averaging}" (Sec. ImageNet, l.831-848). *Stated*.
- **BatchNorm against LayerNorm without correction.** "the midpoint between our pair of $8\times$-width
  LayerNorm-ResNet20s attains 90.3\% test-set accuracy, which is boosted to 93.2\% by an application of \name. In
  contrast, for the same width using BatchNorm, the interpolated network obtains only 32.3\% accuracy, which is
  boosted to 94.4\% by \name." The authors' explanation: "LayerNorm can partially mitigate variance collapse because
  it applies test-time normalization [...] In contrast, BatchNorm is functionally just an affine layer during
  test-time, so that variance reductions do compound." LayerNorm's price: "LayerNorm-based ResNet20s achieve 92.4\%
  CIFAR-10 test set accuracy, vs. 93.6\% for the BatchNorm baseline." (Sec. Normalization layer, l.822-831).
  *Shown*; the explanation is offered as "One possible explanation".
- **Other measured repairs.** ResNet18 on CIFAR-10: "Before the correction, networks near the midpoint have a reduced
  accuracy of 66.0\% on the CIFAR-10 test set, while the endpoints accuracy is 95.5\%", and "the midpoint performing
  at 94.1\%" after it (Sec. Forward-pass exact variant). ImageNet: "Without \name, the interpolated midpoints between
  each aligned pair of networks perform at below 1\% accuracy [...] After \name, the midpoint ResNet18 improves to
  41.1\%, ResNet50 to 56.5\%, and double-width ResNet50 to 64.2\%." (Sec. ImageNet). *Shown*.

## Methods and algorithms
REPAIR (exact variant): measure each selected channel's mean and standard deviation in both endpoint networks on
training data. Wrap the same channel in the interpolated network with a BatchNorm layer in training mode whose
affine weight and bias are set to the interpolated standard deviation and mean. Pass about 5,000 training examples
to estimate its running statistics, then switch it to evaluation mode, optionally fusing it into the preceding layer
(Sec. Forward-pass exact variant; App. PyTorch wrapper module pseudocode). The closed-form variant rescales by
$\beta$ computed from the endpoints' variances and covariance, exact only for the first layer (Sec. Closed-form
approximate variant).

## Mathematical formulations
- Interpolation: $\theta_\alpha = (1 - \alpha)\,\theta_1 + \alpha\,\theta_2$ (Sec. Linear interpolation of neural
  networks, l.661-675).
- Targets (Eqs. `eq:statprop`, `eq:statprop2`): $\E[X_\alpha] = (1 - \alpha)\E[X_1] + \alpha\E[X_2]$,
  $\mathrm{std}(X_\alpha) = (1 - \alpha)\mathrm{std}(X_1) + \alpha\,\mathrm{std}(X_2)$.
- $\Var(X_\alpha) = (1-\alpha)^2\Var(X_1) + \alpha^2\Var(X_2) + 2\alpha(1-\alpha)\Cov(X_1, X_2)$ (Eq.
  `eq:firstvarform`).

## Architecture
MLPs (2-50 hidden layers; 10-layer MLPs of width 32-2048), VGG-11 to VGG-19, ResNet20 with BatchNorm, LayerNorm or
Fixup at width multipliers 1-16, ResNet18, ResNet50 and a 2x-wide ResNet50 (Secs. Experimental results, Network
width and depth; figure captions).

## Training protocol and hyperparameters
| item | value | status |
|---|---|---|
| optimizer | SGD with momentum 0.9 (App. Training hyperparameters) | stated |
| MLP | batch 2000, 100 epochs, linear lr 0.2, weight decay 0 (Table `train_params`) | stated |
| VGG | batch 500, 100 epochs, cosine lr 0.08, weight decay 5e-4 | stated |
| ResNet20 | batch 500, 200 epochs, cosine lr 0.4, weight decay 1e-4 | stated |
| ResNet50/ImageNet | batch 512, 300 epochs, linear lr 0.5, weight decay 1e-4 | stated |
| statistics pass | about 5,000 training examples (Sec. Forward-pass exact variant) | stated |
| BatchNorm buffers of the uncorrected interpolated networks | not stated | unknown; see Ambiguities |
| endpoint pairs per result | not stated | unknown |

## Published results
CIFAR-10 test accuracy of the midpoint of two aligned 8x-wide ResNet20s (Sec. Normalization layer): BatchNorm 32.3%
before, 94.4% after REPAIR; LayerNorm 90.3% before, 93.2% after. Endpoint accuracies: LayerNorm 92.4%, BatchNorm
93.6%. Fig. `fig:normlayer` caption (right panel): BatchNorm midpoint 34.7% and LayerNorm 88.4% before, both 92.0%
after. ResNet18 on CIFAR-10: midpoint 66.0% before, 94.1% after; endpoints 95.5% (Sec. Forward-pass exact variant).
ImageNet midpoints: below 1% before; after, ResNet18 41.1%, ResNet50 56.5%, 2x ResNet50 64.2% (Sec. ImageNet). No
uncertainties or run counts given. Not on this project's task: no benchmarks file.

## Ambiguities and reproduction notes
- The text does not say how the BatchNorm running statistics of the uncorrected interpolated networks were set. The
  correction on convolution outputs "is mathematically equivalent to resetting the BatchNorm statistics", so the
  uncorrected baseline did not reset them. That it interpolated them along with the weights (I005's candidate 2) is
  inferred from the interpolation of whole networks, not stated.
- Two numbers for the BatchNorm midpoint without correction: 32.3% (8x width, text) and 34.7% (Fig. `fig:normlayer`,
  right; width not given in the caption). Read as different widths; unresolved.
- The endpoints are independently trained networks aligned by permutation, with unit correlations near 0.4. Inside
  one training trajectory over an EMA window, the correlation is closer to 1, so the variance loss at a layer is
  smaller. By the paper's formula it grows as the weights move further within the window (reasoning, not measured
  in the paper). In I005 the error grew with the EMA window and with weight decay.

## Ideas to test
- **Why candidate 2 fails for I005 (diagnostic, minutes on CPU, saved checkpoints only).** For E028 and E029 at epoch
  120, where both the EMAs and the live network are saved, compute each BatchNorm layer's summed pre-normalization
  variance under the EMA weights. Compare it with the same quantity under the live weights and with the live
  network's stored running variance. This is a partial version of the paper's ratio: only the window's last live
  state is saved, not the states it averages. Expected under the paper's mechanism: below 1, furthest from 1 for
  the 5-epoch EMA at weight decay 4e-2 (E029). Such a result would show on this task that averaged or live
  statistics overstate the averaged weights' variance.
- **LayerNorm as the alternative that needs no recalibration** (I005 candidate 3). The paper's contrast matches
  E024, whose LayerNorm EMA readouts read correctly. I003 chose BatchNorm, so no experiment is proposed.

## Citation

```bibtex
@inproceedings{Jordan2022REPAIRRP,
  title = {{REPAIR}: {RE}normalizing Permuted Activations for Interpolation Repair},
  author = {Keller Jordan and Hanie Sedghi and Olga Saukh and Rahim Entezari and Behnam Neyshabur},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year = {2023},
  eprint = {2211.08403},
  archivePrefix = {arXiv}
}
```

Entry written by hand on 2026-12-17 (step 2 of I005's study): Semantic Scholar returns an @Article with journal "ArXiv", the arXiv year 2022 and abbreviated author names. Authors and title from the arXiv record; venue and year from the ICLR 2023 poster page (iclr.cc/virtual/2023/poster/10833) and the conference listing "The Eleventh International Conference on Learning Representations, ICLR 2023, Kigali, Rwanda, May 1-5, 2023" (researchr.org/publication/JordanSSEN23). The key keeps the year labmind assigned; the card's year was set to 2023 on 2026-12-17 to match the venue and the entry.

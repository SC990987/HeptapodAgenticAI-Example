---
type: paper
id: arxiv:1711.00489
title: Don't Decay the Learning Rate, Increase the Batch Size
authors: [Samuel L. Smith, Pieter-Jan Kindermans, Chris Ying, Quoc V. Le]
year: 2017
venue: null
doi: null
url: https://arxiv.org/abs/1711.00489v2
code: null
datasets: []
tags: [sgd-noise, noise-scale, momentum, batch-size, learning-rate-schedule]
relevance: high
status: read
ingested: '2026-12-10'
version: v2
categories: [cs.LG, cs.CV, cs.DC, stat.ML]
source_sha256: 8050c9e8fa2d96484afa5458dd33c538de13d17783c6a5eba8fc93e8cec63ff8
---

## TL;DR

> Abstract (verbatim): It is common practice to decay the learning rate. Here we show one can usually obtain the same learning curve on both training and test sets by instead increasing the batch size during training. This procedure is successful for stochastic gradient descent (SGD), SGD with momentum, Nesterov momentum, and Adam. It reaches equivalent test accuracies after the same number of training epochs, but with fewer parameter updates, leading to greater parallelism and shorter training times. We can further reduce the number of parameter updates by increasing the learning rate $ε$ and scaling the batch size $B \propto ε$. Finally, one can increase the momentum coefficient $m$ and scale $B \propto 1/(1-m)$, although this tends to slightly reduce the test accuracy. Crucially, our techniques allow us to repurpose existing training schedules for large batch training with no hyper-parameter tuning. We train ResNet-50 on ImageNet to $76.1\%$ validation accuracy in under 30 minutes.

The SGD noise scale with momentum is $g = \frac{\epsilon}{1-m}(\frac{N}{B} - 1) \approx \frac{\epsilon N}{B(1-m)}$, and
lowering it by growing the batch gives the same training and test curves as decaying the learning rate. For I001
this is the formal version of the diagnosis: at batch 100 the quantity that has to fall is lr/(1−μ), which the
paper's schedule raises from 0.071 to 0.092 over epochs 172-200 and only lowers after epoch 200.

## Claims
- **Noise scale with momentum.** "the noise scale, $g = \frac{\epsilon}{1-m}(\frac{N}{B} - 1) \approx \frac{\epsilon N}{B(1-m)}$
  [...] Intuitively, $\epsilon_{eff} = \epsilon/(1-m)$ is the effective learning rate." (Sec. The effective learning
  rate and the accumulation variable, Eq. `eqn:noise_scale`; attributed to Smith & Le). *Derived* in the cited work.
- **It is the noise scale, not the learning rate, that must decay.** "If the learning rate itself must decay during
  training, then these schedules should show different learning curves [...] Meanwhile if it is the noise scale which
  should decay, all three schedules should be indistinguishable. [...] These results suggest that it is the noise
  scale which is relevant, not the learning rate." (Sec. Simulated annealing in a wide ResNet). *Shown* on CIFAR-10
  for SGD with momentum 0.9, Nesterov, vanilla SGD and Adam (Figs. 2-4).
- **Annealing view.** "Once we have located a promising region of parameter space, we reduce the noise to fine-tune
  the parameters." (Sec. Simulated annealing and the generalization gap). *Interpretation*.
- **Raising momentum is not free.** "increasing the momentum coefficient while scaling $B\propto1/(1-m)$ slightly
  reduces the test accuracy"; the accumulation needs "a timescale of approximately $B/(N(1-m))$ training epochs" and
  "cannot adapt to changes in the loss landscape" once that is several epochs long, "particularly problematic at
  points where the noise scale decays" (Sec. The effective learning rate and the accumulation variable). *Shown /
  argued*. At I001's settings (B = 100, N = 10M, m = 0.99) the timescale is 0.001 epochs, i.e. 100 updates, so this
  caveat does not bite.

## Methods and algorithms
Replace learning-rate decay steps by batch-size increases of the same factor (and optionally raise $\epsilon$ with
$B \propto \epsilon$) so that the noise scale follows the original schedule with fewer updates (Sec. Experiments).

## Mathematical formulations
$g = \frac{\epsilon}{1-m}(\frac{N}{B}-1)$; momentum as $\Delta A = -(1-m)A + d\hat C/d\omega$, $\Delta\omega = -A\epsilon$ (Sec. The
effective learning rate and the accumulation variable).

## Architecture
16-4 wide ResNet on CIFAR-10 with ghost batch norm (ghost batch 128); Inception-ResNet-V2 and ResNet-50 on ImageNet
(Sec. Experiments).

## Training protocol and hyperparameters
| item | value | status |
|---|---|---|
| CIFAR-10 schedules | "Decaying learning rate" (factor 5 at steps), "Hybrid", "Increasing batch size" (factor 5 at the same steps) (Sec. Simulated annealing in a wide ResNet, Fig. 1) | stated |
| optimizers | SGD with momentum 0.9, Nesterov 0.9, vanilla SGD, Adam (TensorFlow defaults) (same section) | stated |
| normalization | ghost batch norm, ghost batch size 128, so "the mean gradient is independent of batch size" (same section) | stated |

## Published results
Curves (Figs. 2-4) show the three schedules overlapping on CIFAR-10; ResNet-50 on ImageNet reaches 76.1% "in under 30
minutes" (Abstract). Not on this project's task.

## Ambiguities and reproduction notes
- The equivalence is shown for step schedules on image classification with batch norm; it is a statement about which
  quantity governs the final noise, not about how much a tanh MLP on HIGGS gains from lowering it.
- With batch-size changes, the per-epoch number of updates changes, which also changes the per-step learning-rate
  decay of the Baldi et al. schedule (an effect I001 already notes for the 2.6M-row screening protocol).

## Ideas to test
- **Track the noise scale, not the learning rate (I001).** Log $\epsilon/(1-\mu)$ per epoch (already done in
  I001's Figure 1b) and compare continuation arms at matched noise scale.
- **Cheaper annealing by batch growth.** After epoch 200, raising the batch from 100 to 500-1000 lowers the noise
  scale 5-10x at a fixed lr/(1−μ); batch 1024 runs about 6x faster per sample on the M5 (project notes in CLAUDE.md;
  lesson `batch-100-sgd-is-overhead-bound-on-apple-m5`).
  This could reach the annealed regime in hours instead of the 11 h of an 800-epoch continuation, but departs from
  the published protocol; it tests the mechanism, not the reproduction.

## Citation

```bibtex
@article{Smith2017Dont,
  title = {Don't Decay the Learning Rate, Increase the Batch Size},
  author = {Samuel L. Smith and Pieter-Jan Kindermans and Chris Ying and Quoc V. Le},
  year = {2017},
  eprint = {1711.00489},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG}
}
```

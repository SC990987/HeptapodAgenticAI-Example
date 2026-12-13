---
type: paper
id: arxiv:2411.18704
title: 'Exponential Moving Average of Weights in Deep Learning: Dynamics and Benefits'
authors: [Daniel Morales-Brotons, Thijs Vogels, Hadrien Hendrikx]
year: 2024
venue: Transactions on Machine Learning Research 2024
doi: null
url: https://arxiv.org/abs/2411.18704v1
code: null
datasets: []
tags: [weight-averaging, ema, optimization, sgd-noise]
relevance: high
status: read
ingested: '2026-12-10'
version: v1
categories: [cs.LG]
source_sha256: 7010217982c6d511c7e052b68f6da53cd54d6a36449efc8a73d21c72bed09a32
---

## TL;DR

> Abstract (verbatim): Weight averaging of Stochastic Gradient Descent (SGD) iterates is a popular method for training deep learning models. While it is often used as part of complex training pipelines to improve generalization or serve as a `teacher' model, weight averaging lacks proper evaluation on its own. In this work, we present a systematic study of the Exponential Moving Average (EMA) of weights. We first explore the training dynamics of EMA, give guidelines for hyperparameter tuning, and highlight its good early performance, partly explaining its success as a teacher. We also observe that EMA requires less learning rate decay compared to SGD since averaging naturally reduces noise, introducing a form of implicit regularization. Through extensive experiments, we show that EMA solutions differ from last-iterate solutions. EMA models not only generalize better but also exhibit improved i) robustness to noisy labels, ii) prediction consistency, iii) calibration and iv) transfer learning. Therefore, we suggest that an EMA of weights is a simple yet effective plug-in to improve the performance of deep learning models.

Systematic study of an exponential moving average (EMA) of momentum-SGD weights kept outside the training loop.
The EMA beats the last iterate at every point of training on CIFAR and Tiny-ImageNet (+0.4 to +1.9 points of
accuracy at the best epoch, similar to SWA), and it reaches good solutions without decaying the learning rate to
nearly zero. For I001 it is the online, nearly free version of averaging: it can run alongside any continuation of
the paper's schedule and be read at every validation pass.

## Claims
- **Definition.** "$\xema_0 = \xx_0$, and $\xema_{t+1} = \alpha \, \xema_t + (1-\alpha) \,\xx_{t+1}$" over the SGD
  trajectory, studied "outside of the training loop, such that they have no effect on the underlying SGD trajectory"
  (Introduction, source.tex l.807-811). *Definition*.
- **Averaging replaces the last phase of decay.** "While last-iterate SGD requires decaying the learning rate to nearly
  0 for convergence, averaging reduces noise and yields good solutions under reasonably high learning rates"
  (Introduction, l.817); "Averaging during training is an alternative way of to reduce noise in SGD iterates and reach
  a good solution without too much learning rate decay." (Sec. Implicit Regularization with SGD Noise and Learning
  Rate Schedule). *Shown* on image benchmarks.
- **The last phase of SGD is "mostly wasteful".** "In our experiments with cosine annealing, early stopping for EMA was
  always at <3/4 of the epochs budget [...] This suggests that the last phase of SGD training is mostly wasteful, as
  the iterates are already around a good solution that cannot be accessed (without averaging) because of stochastic
  noise." (same section). *Shown* for their budgets; the interpretation is the authors'.
- **EMA beats the baseline; SWA is similar.** "EMA performs consistently better than the baseline. We also perform and
  report SWA experiments, which bring a generalization improvement approximately similar to EMA, with no weight
  averaging method performing clearly better." (Sec. Results, Generalization; Table `tab:generalization_results`).
  *Shown*.
- **Cost.** "The overhead of using an EMA of weights outside of the training loop is generally very low, as it only
  requires keeping a running average of parameters"; updating every T = 16 steps showed "no difference to T=1"
  (Sec. Training with EMA). *Stated*.
- **Batch norm limits the window; models without BN avoid it.** "model parameters tolerate larger averaging window
  sizes than BN statistics"; "Models that do not use BN (e.g., VGG-16, Transformer models) naturally avoid this
  problem." (Sec. Batch Norm Statistics and EMA decay). Our tanh MLP has no BN.

## Methods and algorithms
Keep several EMAs with different decays $\alpha$ (5 in the experiments, $\alpha \in [0.9, 0.9999]$ typical), train with
cosine-annealed momentum SGD, and select the EMA and the early-stopping epoch on validation data (Sec. Training with
EMA; Sec. Batch Norm Statistics and EMA decay).

## Mathematical formulations
$\xema_{t+1} = \alpha \, \xema_t + (1-\alpha)\,\xx_{t+1}$ (Introduction, l.809); an averaging window of roughly
$1/(1-\alpha)$ updates (standard reading of an EMA; not stated in the text read). Sampled every T steps, the decay
must be raised to the power T to keep the same window: "to keep the same effective decay rate, the decay of the EMA
sequence has to be updated as $\alpha' = \alpha^T$" (App. Detailed experimental setup; Table `tab:ema_decay`: 0.998
at T = 16 is 0.999875 at T = 1; also Sec. Experimental Setup).

## Architecture
ResNet-18, VGG-16, WRN-28-10 on CIFAR-10/100 and Tiny-ImageNet (Sec. Experimental Setup).

## Training protocol and hyperparameters
| item | value | status |
|---|---|---|
| baseline | momentum SGD with cosine annealing; EMA early-stopped on validation (best accuracy or lowest loss) (Sec. Training with EMA; Sec. Results) | stated |
| EMA update period | every T = 16 steps (Sec. Training with EMA) | stated |
| EMA decays | five decays kept at once; $\alpha$ = 0.998 dominated in Fig. `fig:ema_example1` (Sec. Implicit Regularization) | stated |
| BN statistics | moving average of the student's BN statistics; recomputed once for Table `tab:generalization_results` (caption) | stated |
| runs | "All results are the mean of 3 runs" (Fig. `fig:test` caption) | stated for that figure |

## Published results
Table `tab:generalization_results` (test accuracy %, mean ± sd): CIFAR-100 ResNet-18 baseline 77.63 ± 0.14, EMA
(acc.) 78.55 ± 0.28, SWA 78.69 ± 0.25; VGG-16 72.82 ± 0.17, 73.64 ± 0.13, SWA 73.28 ± 0.19; WRN-28-10 81.07 ± 0.12,
82.72 ± 0.16, SWA 82.71 ± 0.19; CIFAR-10 ResNet-18 95.25 ± 0.11, 95.62 ± 0.11, SWA 95.75 ± 0.13; Tiny-ImageNet
ResNet-18 66.03 ± 0.26, 67.97 ± 0.14, SWA 68.11 ± 0.2. Not on this project's task.
- In that table "EMA models' BN statistics are recomputed once" (caption), and the baseline is the final iterate of
  the cosine schedule. It "is the subsequent training with 100% of data" (App. `app:extended_results`, l.1373). WRN-28-10 on CIFAR-100, full training set (Table `tab:wrn_c100_fulltrain`): SGD 81.07 ± 0.12
  at epochs [200, 200, 200]; EMA (acc.) at epochs [126, 131, 123], 81.88 ± 0.09 without BN recomputation (EMA decays
  [0.984, 0.992, 0.992]) and 82.73 ± 0.16 with it (decay 0.998: "we report the EMA with the largest decay (α = 0.998)
  and recompute BN stats once after training", Sec. Experimental Setup). The budget is 200 epochs for CIFAR-10/100
  (Table `tab:hp_config`, App. `app:setup`). The early-stopping epoch is tuned on a random 80/20 split of the
  training set, then the model is retrained on all of it (Sec. Experimental Setup). The ± in the appendix tables is
  "the mean and standard deviation of the results over 3 independent runs" (App., before Table `tab:rn18_c100_val`).

## Ambiguities and reproduction notes
- Evidence is image classification with convolutional networks and cosine schedules; the gain on a tanh MLP at
  10M tabular rows is unknown. The EMA is early-stopped on validation, which selects on the validation set.
- The best EMA appears while the learning rate is still "reasonably high" (Fig. `fig:ema_example1`), so the
  combination of averaging and the step size matters; with the paper's schedule the step keeps shrinking past
  epoch 200.

## Ideas to test
- **EMA alongside the continuation run (I001).** Keep 3-5 EMAs (e.g. windows of 1, 5 and 20 epochs: $\alpha = 1 - 1/(k
  \cdot 10^5)$ per step for k epochs of 100,000 updates; sampled every T steps, use $\alpha^T$, as `src/higgs/ema.py`
  does) while continuing the paper's schedule past epoch 200; evaluate the
  EMAs on validation every epoch. Cost: negligible compute, one extra copy of 279,901 parameters per EMA. It shows
  at every epoch how much of the remaining gap is iterate noise, and it is a candidate final model if it beats the
  annealed iterate. Result, E002 (2026-12-11, validation, 2 seeds): the 1-epoch EMA was +0.0062 / +0.0070 above
  the live weights at epochs 201-205 and +0.00005 at the lr floor; at the 2014-rule stop the 1-, 5- and 20-epoch
  EMAs add +0.00004-0.00005 over the annealed iterate, so they are not a candidate final model.

## Citation

```bibtex
@article{MoralesBrotons2024Exponential,
  title = {Exponential Moving Average of Weights in Deep Learning: Dynamics and Benefits},
  author = {Daniel Morales-Brotons and Thijs Vogels and Hadrien Hendrikx},
  year = {2024},
  eprint = {2411.18704},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG},
  journal = {Transactions on Machine Learning Research}
}
```

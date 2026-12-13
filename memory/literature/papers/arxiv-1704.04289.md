---
type: paper
id: arxiv:1704.04289
title: Stochastic Gradient Descent as Approximate Bayesian Inference
authors: [Stephan Mandt, Matthew D. Hoffman, David M. Blei]
year: 2017
venue: Journal of Machine Learning Research 18 (2017) 1-35
doi: null
url: https://arxiv.org/abs/1704.04289v2
code: null
datasets: []
tags: [sgd-noise, stationary-distribution, iterate-averaging, momentum, theory]
relevance: medium
status: read
ingested: '2026-12-10'
version: v2
categories: [stat.ML, cs.LG]
source_sha256: c7c3c66baf0f860365e2568fb3c5d3d81c1736f16821b98c5cf369f01271d5f6
---

## TL;DR

> Abstract (verbatim): Stochastic Gradient Descent with a constant learning rate (constant SGD) simulates a Markov chain with a stationary distribution. With this perspective, we derive several new results. (1) We show that constant SGD can be used as an approximate Bayesian posterior inference algorithm. Specifically, we show how to adjust the tuning parameters of constant SGD to best match the stationary distribution to a posterior, minimizing the Kullback-Leibler divergence between these two distributions. (2) We demonstrate that constant SGD gives rise to a new variational EM algorithm that optimizes hyperparameters in complex probabilistic models. (3) We also propose SGD with momentum for sampling and show how to adjust the damping coefficient accordingly. (4) We analyze MCMC algorithms. For Langevin Dynamics and Stochastic Gradient Fisher Scoring, we quantify the approximation errors due to finite learning rates. Finally (5), we use the stochastic process perspective to give a short proof of why Polyak averaging is optimal. Based on this idea, we propose a scalable approximate MCMC algorithm, the Averaged Stochastic Gradient Sampler.

Constant-step SGD near a local optimum behaves like an Ornstein-Uhlenbeck process whose stationary covariance is
proportional to the learning rate over the batch size; with momentum (damping $\mu$, i.e. $1 - m$) the factor is
$\epsilon/(\mu S)$. Iterate averaging then estimates the optimum from that stationary cloud. For I001 this is the
model behind "iterate noise": at a fixed effective step the final iterate is one draw from a cloud whose width
scales with lr/((1−momentum)·batch), and either annealing the step or averaging the iterates shrinks it.

## Claims
- **Stationary covariance.** "$\Sigma A + A \Sigma = \frac{\epsilon}{S}BB^\top$ [...] the resulting covariance $\Sigma$ is
  proportional to the learning rate $\epsilon$ and inversely proportional to the magnitude of $A$ and minibatch size
  $S$. This characterizes the stationary distribution of running SGD with a constant step size." (Sec. SGD as an
  Ornstein-Uhlenbeck Process, Eq. `eq:stationaryvariance`). *Derived* under Assumptions 1-4.
- **Momentum.** With updates $v(t+1) = (1-\mu)v(t) - \epsilon\hat g_S$, the covariance satisfies "$\Sigma A + A \Sigma =
  \frac{\epsilon}{\mu S} BB^\top$ [...] only the combination $\frac{\epsilon}{\mu S}$ affects the KL divergence to the
  posterior" (Sec. Stochastic Gradient with Momentum). Here $\mu$ is the damping, so $1-\mu$ is the usual momentum
  coefficient and $\epsilon/\mu$ the effective learning rate. *Derived*.
- **Assumptions.** Gaussian gradient noise, constant noise covariance near the optimum, small discretization error,
  and a locally quadratic loss (Assumptions 1-4); "This is the regime where our assumptions should be approximately
  valid", the final phase where "constant SGD begins to sample from its stationary distribution" (Sec. SGD as an
  Ornstein-Uhlenbeck Process, Discussion of Assumptions 1-4). *Stated*.
- **Iterate averaging polishes constant SGD.** "Before we begin iterate averaging, we assume that we have run ordinary
  constant SGD for long enough that it has reached its stationary distribution [...] we use iterate averaging to
  polish the results obtained by SGD", with $\hat\mu_{t+1} = \frac{t}{t+1}\hat\mu_t + \frac{1}{t+1}\theta_{t+1}$ (Sec.
  Iterate Averaging for Optimization). *Derived*; the section restates Polyak & Juditsky's optimality result.

## Methods and algorithms
Continuous-time (Ornstein-Uhlenbeck) approximation of constant-rate SGD, used to tune SGD hyperparameters as
approximate posterior inference, and to analyze SGD with momentum, SGLD, Fisher scoring and iterate averaging.

## Mathematical formulations
OU process $d\theta = -\epsilon A\theta\,dt + \frac{\epsilon}{\sqrt S}B\,dW$ (Eq. `eq:OU-process`); stationary covariance
Eq. `eq:stationaryvariance`; momentum version with $\epsilon/(\mu S)$ (Sec. Stochastic Gradient with Momentum).

## Architecture
Linear and logistic regression and small models in the experiments (Sec. Experiments, not read in detail).

## Training protocol and hyperparameters
| item | value | status |
|---|---|---|
| regime | constant learning rate after the iterates reach a quasi-stationary distribution near a local optimum (Assumptions 1-4) | stated |
| averaging | uniform running average of iterates after stationarity (Sec. Iterate Averaging for Optimization) | stated |
| experiments | not read | unknown here |

## Published results
Theory plus experiments confirming the predicted covariance (Sec. Confirming the Stationary Distribution's
Covariance, not read). No numbers relevant to HIGGS; nothing to add to benchmarks.

## Ambiguities and reproduction notes
- The assumptions (locally quadratic loss, constant noise covariance, constant learning rate) hold at best
  approximately for a 280k-parameter tanh MLP whose learning rate keeps decaying per step; the scaling with
  $\epsilon/(\mu S)$ is the transferable part, not the constants.
- Notation: this paper's $\mu$ is the damping $1-m$, not the momentum coefficient used in the Baldi et al. card
  and in I001.

## Ideas to test
- Same tests as cards arxiv:1711.00489 (noise scale) and arxiv:1803.05407 (averaging). The model predicts that
  the epoch-to-epoch scatter of val AUC and the gain from averaging both shrink in proportion to lr/(1−μ) as the
  schedule anneals past epoch 200; logging per-epoch val AUC and an EMA in the continuation run tests this.

## Citation

```bibtex
@article{Mandt2017Stochastic,
  title = {Stochastic Gradient Descent as Approximate Bayesian Inference},
  author = {Stephan Mandt and Matthew D. Hoffman and David M. Blei},
  year = {2017},
  eprint = {1704.04289},
  archivePrefix = {arXiv},
  primaryClass = {stat.ML},
  journal = {Journal of Machine Learning Research},
  volume = {18},
  number = {134},
  pages = {1--35}
}
```

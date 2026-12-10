---
type: paper
id: arxiv:1610.03774
title: 'Parallelizing Stochastic Gradient Descent for Least Squares Regression: mini-batching,
  averaging, and model misspecification'
authors: [Prateek Jain, Sham M. Kakade, Rahul Kidambi, Praneeth Netrapalli, Aaron
    Sidford]
year: 2016
venue: null
doi: null
url: https://arxiv.org/abs/1610.03774v4
code: null
datasets: []
tags: [iterate-averaging, tail-averaging, sgd-theory, sgd-noise]
relevance: medium
status: read
ingested: '2026-12-10'
version: v4
categories: [stat.ML, cs.DS, cs.LG]
source_sha256: 5e84ca9f0eeb6d99939eb039e539e7b4040a4dfdc11207c8d46e7a758cb6d7c3
---

## TL;DR

> Abstract (verbatim): This work characterizes the benefits of averaging schemes widely used in conjunction with stochastic gradient descent (SGD). In particular, this work provides a sharp analysis of: (1) mini-batching, a method of averaging many samples of a stochastic gradient to both reduce the variance of the stochastic gradient estimate and for parallelizing SGD and (2) tail-averaging, a method involving averaging the final few iterates of SGD to decrease the variance in SGD's final iterate. This work presents non-asymptotic excess risk bounds for these schemes for the stochastic approximation problem of least squares regression. Furthermore, this work establishes a precise problem-dependent extent to which mini-batch SGD yields provable near-linear parallelization speedups over SGD with batch size one. This allows for understanding learning rate versus batch size tradeoffs for the final iterate of an SGD method. These results are then utilized in providing a highly parallelizable SGD method that obtains the minimax risk with nearly the same number of serial updates as batch gradient descent, improving significantly over existing SGD methods. A non-asymptotic analysis of communication efficient parallelization schemes such as model-averaging/parameter mixing methods is then provided. Finally, this work sheds light on some fundamental differences in SGD's behavior when dealing with agnostic noise in the (non-realizable) least squares regression problem. In particular, the work shows that the stepsizes that ensure minimax risk for the agnostic case must be a function of the noise properties. This paper builds on the operator view of analyzing SGD methods, introduced by Defossez and Bach (2015), followed by developing a novel analysis in bounding these operators to characterize the excess risk. These techniques are of broader interest in analyzing computational aspects of stochastic approximation.

Theory for streaming least-squares regression with constant-step mini-batch SGD: the final iterate forgets the
start quickly but keeps a variance floor, while tail averaging (averaging the last iterates) keeps the fast bias
decay and reaches near-minimax variance. For I001 it is the clean statement of the mechanism behind averaging late
iterates at a large fixed step, proved only for a convex quadratic problem.

## Claims
- **Final iterate vs tail average.** "While the final iterate of SGD decays the bias at a geometric rate but does not
  obtain minimax rates on the variance, the averaged iterate decays the bias at a sublinear rate while achieving
  minimax rates on the variance. This work rigorously shows that tail-averaging obtains the best of both worlds:
  decaying the bias at a geometric rate and obtaining near-minimax rates (up to constants) on the variance." (Sec.
  This Paper's Contributions). *Proved* for least squares.
- **Large constant steps.** The results "are obtained by providing a tight finite-sample analysis of the effects of
  mini-batching and tail-averaging with large constant learning rate schemes" (same section). *Proved*.
- **Tail averaging defined.** "Tail-averaging (or suffix averaging) refers to returning the average of the final few
  iterates of a stochastic gradient method as a means to improve its variance properties", $\bar w =
  \frac{1}{n-s}\sum_{t=s+1}^n w_t$ with $s = cn$, $c < 1$ (Sec. Stochastic Gradient Descent: Mini-Batching and
  Iterate Averaging). *Definition*.
- **Scope.** "While this paper's results focus on strongly convex streaming least square regression, we believe that
  our techniques and results extend more broadly." (Sec. This Paper's Contributions). *Stated limitation*.

## Methods and algorithms
Mini-batch SGD with a constant step size and tail averaging; bias-variance decomposition of the excess risk via an
operator view of averaged SGD (Sec. Proof Outline; Appendix).

## Mathematical formulations
$w_t = w_{t-1} - \gamma \cdot \frac{1}{b}\sum_{i=1}^b \widehat{\nabla L_{t,i}}(w_{t-1})$, constant $\gamma > 0$; tail average
$\bar w = \frac{1}{n-s}\sum_{t=s+1}^n w_t$ (Sec. Stochastic Gradient Descent: Mini-Batching and Iterate Averaging).

## Architecture
Linear model (least-squares regression); no network.

## Training protocol and hyperparameters
| item | value | status |
|---|---|---|
| problem | streaming least-squares regression, strongly convex, possibly mis-specified (Sec. Problem Setup) | stated |
| step size | constant, up to a problem-dependent maximum that grows with batch size (Sec. Effects of Learning Rate, Batch Size) | stated |
| averaging window | last $n - s$ iterates, $s = cn$ (Sec. Iterate Averaging) | stated |
| experiments | simulations only (Sec. Experimental Simulations, not read) | stated (section title) |

## Published results
Theorems and simulations on synthetic least squares; no deep-learning numbers. Nothing to add to benchmarks.

## Ambiguities and reproduction notes
- Proved for a convex quadratic loss and plain SGD; momentum, a decaying learning rate and the non-convex loss of a
  tanh MLP are outside the theory. It supports the direction of the effect (averaging removes the variance floor of
  the final iterate), not its size on HIGGS.

## Ideas to test
- Tail-average the iterates of the last part of a run (e.g. the last 20-50% of epochs at the current schedule)
  instead of reporting the final iterate; the window choice $s = cn$ is the knob. Same implementation as SWA
  (card arxiv:1803.05407).

## Citation

```bibtex
@article{Jain2016Parallelizing,
  title = {Parallelizing Stochastic Gradient Descent for Least Squares Regression: mini-batching, averaging, and model misspecification},
  author = {Prateek Jain and Sham M. Kakade and Rahul Kidambi and Praneeth Netrapalli and Aaron Sidford},
  year = {2016},
  eprint = {1610.03774},
  archivePrefix = {arXiv},
  primaryClass = {stat.ML}
}
```

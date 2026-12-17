---
type: paper
id: arxiv:2609.18314
title: 'Beyond Quadratic Loss: The Stability Phase Diagram of Adam'
authors: [Gaoxiang Tang, Huanran Chen, Ziming Liu]
year: 2026
venue: null
doi: null
url: https://arxiv.org/abs/2609.18314v2
code: null
datasets: [CIFAR-10 (200-image subsets), modular arithmetic, Tiny Shakespeare, binarized
    MNIST]
tags: [adam, loss-spikes, beta1, beta2, phase-diagram, full-batch, not-tabular]
relevance: medium
status: read
ingested: '2026-12-15'
version: v2
categories: [cs.LG, math.OC, stat.ML]
source_sha256: 25aa4248fc1b31176fc93239a2a00394304916848e56d8bafd3a1dfb38aef393
bibtex_source: manual
---

## TL;DR


> Abstract (verbatim): Loss spikes are recurrent instabilities in neural-network training and can arise from multiple mechanisms. For Adam in particular, macroscopic loss spikes have been linked to optimizer dynamics, yet how its two momentum timescales govern them remains unclear. We investigate this dependence by mapping training dynamics across the $(β_1,β_2)$ plane. Across a range of model--task settings, an approximately linear boundary, $1-β_2=C(1-β_1)$, separates spiky from non-spiky dynamics, whereas a one-dimensional quadratic loss produces approximately cubic slope. A one-dimensional superquadratic loss $L(x)\propto|x|^n$ recovers the near-linear scaling and links the boundary coefficient to the effective loss exponent $n$. We further show that confident cross-entropy losses develop a core--wall landscape comprising a narrow quadratic core followed by a steep wall, which produces effective superquadratic behavior at the scale of an optimizer update. Together, these results connect Adam loss spikes to both the mismatch between momentum timescales and finite-scale superquadratic loss geometry beyond the Hessian.

Summary: read Sec. "Stability Phase Boundaries Across Six Models" (l.619-634), the toy-model section (l.634-705), the
conclusion (l.815-826), Table `tab:wall-exponents` and the CIFAR-10 MLP setup (l.1162-1174). In AdamW on small data
(four models full-batch, l.1157, l.1169, l.1181, l.1193; the two modular-arithmetic transformers at batch 512 on 1,378
and 1,404 training examples, l.1131, l.1133, l.1143, l.1145), macroscopic loss spikes occur when 1 - beta2 <= C_L
(1 - beta1), with C_L about 3.5-3.7 in six models,
one of them a 5x512 ReLU MLP without normalization. By that boundary our beta1 0.9 / beta2 0.999 is deep in the spiky
region, and lowering beta2 alone to 0.95 or 0.99 does not leave it; raising beta1 toward or above beta2 does. The
setting (full batch, 200 training images) is far from mini-batch training on 10M rows.

## Claims

- **A near-linear boundary in six models** (Sec. 3, l.632): "All six phase diagrams approach the linear scaling
  \(\gamma\propto\delta\), with fitted exponents \(p=0.92,0.84,0.75,0.95,1.05,0.95\) for (a--f), respectively. The
  region above the boundary, where \((1-\beta_2)/(1-\beta_1)\) is larger, generally contains no detected macroscopic
  spikes." Here delta = 1 - beta1 and gamma = 1 - beta2.
- **The spiky wedge** (Sec. 4, l.666-668): "a wedge-shaped spiky region between two lines of approximately unit log--log
  slope, C_L(1-\beta_1)\geq1-\beta_2\geq C_R(1-\beta_1)"; and (l.670) "The boundaries observed in the six
  neural-network phase diagrams correspond to the left boundary \(C_L\)."
- **Self-decay of v in quiet intervals** (Sec. 4, l.672): "During a quiet interval, \((1-\beta_2)g_{t+1}^2\ll\beta_2v_t\)
  makes self-decay dominate the second moment, giving \(v_t\propto\beta_2^t\)" (the same decoupling as card
  arxiv:2506.04805).
- **Only the betas vary, one seed** (Sec. 3, l.621): "Within each setting, only \(\beta_1\) and \(\beta_2\) vary,
  while the architecture, data, random seed, and other optimizer hyperparameters remain fixed."

## Methods and algorithms

Grid over delta in [1e-3, 0.2] and gamma in [5e-4, 0.3], log-spaced; a run is spiky if a macroscopic oscillation
period is detected from low-frequency spectral peaks (App. "Period-detection algorithm"); the boundary per gamma is
fitted as log gamma = log C + p log delta (l.630-632). C_L is also estimated from a measured loss exponent n_wall
through C_L = 12(n-2)/(3n-4) (caption of `fig:six-boundaries`).

## Mathematical formulations

Adam is locally unstable if (1 - beta1)/(1 + beta1) lambda_max(D_t H_t) > 2/eta, with D_t = diag[(sqrt(v_hat_t) +
eps)^-1] (Lemma `lem:adam-local-stability`, l.636-642); spiky wedge C_L (1 - beta1) >= 1 - beta2 >= C_R (1 - beta1) (l.668).

## Architecture

Six settings (App. "Experimental setup for the six models"); the relevant one (l.1165): "five hidden linear layers of
width 512, with a ReLU after each hidden layer, followed by a linear 512-to-10 classifier. The model has 2,629,130
trainable parameters and does not use dropout or normalization layers."

## Training protocol and hyperparameters

| Item | Value (CIFAR-10 MLP) | Status |
|---|---|---|
| Data | 200 training and 200 test images from CIFAR-10, seed 42, no augmentation or normalization (l.1167) | stated |
| Optimizer | full-batch AdamW, lr 1e-3, weight decay 0.5, eps 1e-8, cross-entropy (l.1169) | stated |
| Length | 4,000 updates per run, extended to at most 16,000 when unresolved (l.1171) | stated |
| Seeds | one fixed seed per setting (l.621) | stated |
| Schedule | not stated for this model (the Transformer settings state no scheduler) | unknown |

## Published results

Table `tab:wall-exponents` (l.797-812): effective wall exponent n_wall and estimated left-boundary coefficient C_L:
modular division 10.90 / 3.72; modular addition 10.58 / 3.71; Tiny Shakespeare 9.41 / 3.67; CIFAR-10 MLP 10.48 / 3.71;
CIFAR-10 CNN 6.52 / 3.49; MNIST autoencoder 10.22 / 3.70. Fitted boundary exponents p = 0.92, 0.84, 0.75, 0.95, 1.05,
0.95 in the same order (l.632). One seed per grid point; no uncertainty. Not on this project's task; no benchmarks
file.

## Ambiguities and reproduction notes

1. Full-batch training on 200 examples: there is no mini-batch gradient noise, which in our runs keeps g^2 from being
   negligible against v for live parameters. Whether the boundary holds for mini-batch AdamW at batch 1024 is not
   tested; the paper's spikes are periodic macroscopic oscillations, not single collapses.
2. Taken at face value, C_L = 3.71 puts beta1 0.9 with any beta2 above 0.63 in the spiky region, so the boundary does
   not say that beta2 0.95 or 0.99 is enough at beta1 0.9 (my arithmetic from l.632 and Table `tab:wall-exponents`).
3. "Spiky" here means a detected oscillation period, not a failed run; effects on held-out accuracy are not reported.

## Ideas to test

- **Lower beta2 with raised beta1** (config only, `optim.betas`): the boundary favours a larger (1 - beta2)/(1 -
  beta1), e.g. beta1 0.95-0.99 with beta2 0.95-0.99; low priority for I003 because of Ambiguity 1, and it changes the
  effective momentum of every run. A cheap screening arm only if the beta2-only arm (cards arxiv:2506.04805,
  arxiv:2304.13013) leaves spikes.

## Citation

```bibtex
@Article{Tang2026BeyondQL,
 author = {Gaoxiang Tang and Huanran Chen and Ziming Liu},
 booktitle = {arXiv.org},
 journal = {ArXiv},
 title = {Beyond Quadratic Loss: The Stability Phase Diagram of Adam},
 volume = {abs/2609.18314},
 year = {2026}
}
```

Author names corrected by hand on 2026-12-17 (reference check of I003's report) to the arXiv record's; the rest of the entry is Semantic Scholar's.

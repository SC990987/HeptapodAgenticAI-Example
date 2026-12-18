---
type: paper
id: arxiv:2609.09116
title: When Does Scale-Invariant Optimization Become Unstable? An Exact Schedule Law
  with Weight Decay
authors: [Hasan Amin, Wei-Kai Chang, Rajiv Khanna]
year: 2026
venue: null
doi: null
url: https://arxiv.org/abs/2609.09116v1
code: https://github.com/shasanamin/normalized-optimization-dynamics
datasets: [MNIST, CIFAR-10, WikiText, OpenWebText]
tags: [scale-invariance, weight-decay, lr-schedule, effective-learning-rate, adamw, batchnorm, theory]
relevance: medium
status: read
ingested: '2026-12-17'
version: v1
categories: [cs.LG]
source_sha256: 01006dc2d27409343415a30134dc768b3d06502febe1028524d7d5a7b7b445d7
---

## TL;DR

> Abstract (verbatim): Normalization renders large parts of neural networks effectively scale invariant, inducing a hidden feedback loop in which learning-rate schedules and weight decay interact through the parameter norm to control the effective step taken by the optimizer. We show that this interaction is governed by an exact discrete-time law: a single scalar quantity captures all schedule and decay forcing, while norm growth induces an opposing geometric self-quenching effect. This yields a sharp boundary that cleanly separates contraction- and expansion-dominated effective learning rate regimes. To understand the underlying mechanism, we provide exact analysis of a fully solved normalized regression model where the dynamics reduce to two dimensions and show that the balance point is intrinsically unstable, implying that constant learning rate with weight decay cannot stably maintain an interior equilibrium and instead produces recurrent behavior driven by discrete-time Jacobian structure. We further extend this perspective across optimizers through unified homogeneous-optimizer framework that reveals a structural dichotomy in self-quenching strength, providing a first-principles explanation for why adaptive methods exhibit systematically weaker stabilization under normalization. Across dynamical systems and neural networks (MLP, CNN, GPT2 / MNIST, CIFAR, wikiText, OpenWebText), the predicted law holds with high precision and enables direct control of training via the identified scalar, with performance peaking sharply at the predicted boundary. Together, these results isolate a single governing quantity for scale-invariant optimization, providing a precise and actionable lens on training dynamics, optimizer behavior, and schedule design in modern deep learning. Code is available in https://github.com/shasanamin/normalized-optimization-dynamics.

Summary (read for I006: Sec. "Deterministic exact schedule law", Sec. "Adam: exact closure", Secs. "Neural
validation" and "Target-B_t intervention", Appx. "Interpretation for cosine", "Limitations", MLP setup): for a
scale-invariant block the effective step obeys an exact per-step identity in which all schedule and decay effects sit
in one factor (B_t for SGD; B~_t = (eta_{t+1}/eta_t)/a_{t+1} with a = 1 - eta lambda for AdamW-style decay). B > 1
pushes the effective step up, held back only by "self-quenching"; B < 1 contracts it. A cosine "sweeps B_t smoothly
across the boundary". The neural evidence is small (a 120-step BatchNorm MLP on MNIST, a 10,000-step ConvNet on
CIFAR-10) and the performance claim is for SGD. For I006 the factor B~_t is a one-number diagnostic of when each
candidate decay rule starts to contract the hidden layers' effective step (Ideas to test).

## Claims
- **Exact law** (Theorem `thm:sgd_summary`, l.152-184; Eqs. `eq:Bt-def` l.168, `eq:phi-recur` l.175): for SGD with
  decay a_t = 1 - eta_t lambda_t on a scale-invariant block, with Phi_t = eta_t/(a_t r_t^2), "B_t :=
  \frac{\eta_{t+1}}{\eta_t\,a_t\,a_{t+1}}" and "\Ph_{t+1} = \frac{B_t\,\Ph_t}{1 + \Ph_t^2\|\gbar_t\|^2}"; "If $B_t \le
  1$, then $\Ph_{t+1} \le \Ph_t$ unconditionally." *Proved* (algebraic identity; "no approximations", l.2009).
- **Schedules as paths of B** (l.199): "Constant learning rate with weight decay yields $B_t > 1$ and sustained
  expansion pressure; step decay produces transient contraction shocks; and cosine decay sweeps $B_t$ smoothly across
  the boundary." *Stated*.
- **AdamW form** (Theorem `thm:adam_exact`, Eq. `eq:adam_psi`, l.536): with Psi_t = eta_t/(a_t r_t), Psi_{t+1} =
  (eta_{t+1}/eta_t)/a_{t+1} x Psi_t / ||u_t - Psi_t pbar_t|| at eps = 0. The update is "external multiplicative
  shrinkage $a_tw_t$, which is the AdamW-style decoupled form" (l.2016). *Proved* for exact scale invariance.
- **Adaptive methods are more expansion-prone** (Remark, l.541-542): "the denominator exponent is $1$ rather than $2$,
  so norm growth suppresses the effective stepsize only linearly. Second, preconditioning generically induces a
  nonzero radial component [...] Together, these effects explain the systematically stronger expansion tendency of
  adaptive methods under normalization." *Derived*.
- **Neural validation** (Sec. "Neural validation", l.573): "Across architectures and schedules, the expansion fraction
  tracks $B_t$ closely." *Shown* (Fig. `fig:neural-transitions`; BatchNorm MLP on MNIST, BatchNorm ConvNet on
  CIFAR-10).
- **B as a control variable** (Sec. "Target-B_t intervention", l.608-611): schedules synthesized to hold B_t = B
  (Eq. `eq:target-b-recursion`); "Performance is maximized at $B=1$, and degrades rapidly under small perturbations."
  Caption of Fig. `fig:target-b` (l.616): "A $\pm2\%$ perturbation leads to a $>20$ point drop". *Shown* for CIFAR-10
  (SGD, eta_0 = 0.5, l.1757).
- **Cosine end phase** (Appx. "Interpretation for cosine and late-stage noise", l.1706): "Annealing the forcing toward
  zero lowers this noise-supported effective-step scale". *Derived*.
- **Scope** (Sec. "Limitations", l.2013-2016): "The work is \textbf{block-conditional}: it is exact when $L(\alpha
  w,\xi)=L(w,\xi)$ for every $\alpha>0$"; for Adam "the simple SGD $B=1$ boundary does not transfer verbatim."

## Methods and algorithms
Polar decomposition w = r u of a scale-invariant block; exact recurrences for the effective step under SGD, SGDM and
Adam (homogeneity degree nu); a solved normalized linear-regression model; schedule synthesis holding B_t constant.

## Mathematical formulations
- Eq. `eq:Bt-def` (l.168): B_t = (eta_{t+1}/eta_t) / ((1 - eta_t lambda_t)(1 - eta_{t+1} lambda_{t+1})).
- Eq. `eq:adam_psi` (l.536): Psi_{t+1} = B~_t^{(0)} Psi_t / ||u_t - Psi_t pbar_t||, B~_t^{(0)} = (eta_{t+1}/eta_t)/a_{t+1}.
- Eq. `eq:target-b-recursion` (l.608): eta_{t+1} = B eta_t (1 - lambda eta_t) / (1 + lambda B eta_t (1 - lambda eta_t)).

## Architecture
MNIST: Linear(784->128) -> BN -> Softplus -> Linear(128->10) (l.1753). CIFAR-10: Conv-BN-ReLU-Pool x 3 (32, 64, 128
channels), global pooling, linear classifier (l.1755). GPT2 runs are "architecture/modality stress tests" (l.2014).

## Training protocol and hyperparameters
- MNIST BN MLP: 120 steps, batch 128, lambda 0.05 (l.1753); CIFAR-10 ConvNet: 10,000 steps, lambda 0.05 (l.1755);
  target-B runs: eta_0 = 0.5; Adam betas (0.9, 0.999) with eps sweeps (l.1757). *Stated*.
- Seeds: the target-B figure is "multiseed" (file name) but the number of seeds is not stated in the sections read.
  *Unknown*. Splits and the accuracy readout (final or best): *unknown*.

## Published results
Figures only in the sections read (Figs. `fig:schedule-control`, `fig:neural-transitions`, `fig:target-b`); no
accuracy numbers in the text besides the caption's ">20 point drop" for a ±2% change of B. Not on this project's
task; nothing added to `benchmarks/`.

## Ambiguities and reproduction notes
1. The neural experiments are very short (120 and 10,000 steps) and mostly SGD; the performance claim of the target-B
   experiment cannot be transferred to a 1.17M-step AdamW run. The identity itself is exact for any length.
2. For Adam the paper states that the SGD boundary B = 1 "does not transfer verbatim" (l.2016), because of eps and the
   radial component of the preconditioned update.
3. The paper treats instability and expansion, not overfitting; it does not measure train/test gaps.

## Ideas to test
- **I006, B~ as a diagnostic of each candidate rule (2026-12-17; arithmetic in the scratchpad, not from the paper).**
  With E028's schedule (lr 4e-3, 1-epoch warmup, cosine to 1e-5, 9,766 steps per epoch), B~_t = (eta_{t+1}/eta_t) /
  (1 - eta_{t+1} lambda_{t+1}) is above 1 (decay outpacing the anneal: expansion pressure on the hidden layers'
  effective step) until epoch 95.9 at wd 2e-2 (E028) and 101.1 at 4e-2 (E029); with schedule-coupled decay (card
  arxiv:2506.02285) until epoch 81.1. In 40-epoch runs: 28.5, 30.9 and 23.9. With fixed norms (card arxiv:2102.03497)
  a = 1 and B~ = eta_{t+1}/eta_t < 1 through the whole anneal. E028's EMA-1 peak (epoch 70) and live peak (about 84)
  lie inside the expansion-pressure phase. Caution: E029 has the longer expansion phase and the smaller drop (0.00994
  against 0.01728), so the length of that phase alone does not order the observed drops.

## Citation

```bibtex
@article{Amin2026When,
  title = {When Does Scale-Invariant Optimization Become Unstable? An Exact Schedule Law with Weight Decay},
  author = {Hasan Amin and Wei-Kai Chang and Rajiv Khanna},
  year = {2026},
  eprint = {2609.09116},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG}
}
```

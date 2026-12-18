---
type: paper
id: arxiv:2506.02285
title: Why Gradients Rapidly Increase Near the End of Training
authors: [Aaron Defazio]
year: 2025
venue: null
doi: null
url: https://arxiv.org/abs/2506.02285v2
code: null
datasets: [ImageNet (ILSVRC 2012), FineWeb-Edu]
tags: [weight-decay, adamw, normalization, lr-schedule, gradient-norm, scale-invariance, adamc]
relevance: high
status: read
ingested: '2026-12-17'
version: v2
categories: [cs.LG, cs.AI]
source_sha256: fa402f4f2f1fd25ba24c6c240a3238547a8d77c4f8266414af8d87181014eb81
---

## TL;DR

> Abstract (verbatim): During long-duration Large Language Model (LLM) training runs the gradient norm increases rapidly near the end of training. In this short note, we show that this increase is due to an unintended interaction between weight decay, normalization layers, and the learning rate schedule. We propose a simple correction that fixes this behavior while also resulting in lower loss values throughout training.

Summary: for a layer followed by BatchNorm or LayerNorm, weight decay holds the gradient-to-weight norm ratio at
sqrt(2 lambda / gamma_t), so a decaying schedule raises it near the end ("tail blow-up"). The correction (AdamC/SGDC)
scales the decay of normalized layers only by gamma_t / gamma_max, which fixes the steady state at sqrt(2 lambda /
gamma_max) for the whole run; in practice the weight norms of those layers stay roughly constant. Shown on a 120M LLM
(lower training loss) and ResNet-50 ImageNet (the end-of-training rise is removed). Generalization under overfitting
is not studied: the note avoids problems that "suffer from significant overfitting" (l.376). For I006 it is the
cheapest fix that makes the effective step of the BatchNorm layers anneal with the lr (Ideas to test).

## Claims
- **Mechanism** (Introduction, l.83): "this behavior is due to an interaction between weight decay and learning-rate
  schedules that occurs only for weight layers that are affected by normalization layers such as LayerNorm
  \citep{ba2016layer} or BatchNorm \citep{ioffe2015batch}." *Derived* (Sec. "The Induced Weight Dynamics of
  Normalized Layers") and *shown* in figures.
- **Norm recursion for a normalized layer** (Eq. `eq:basic-update`, l.134): ||x_{t+1}||^2 = (1 - lambda gamma)^2
  ||x_t||^2 + gamma^2 ||g_t||^2, using "\emph{Their gradients are orthogonal to their weights}" (same section).
  Steady state, dropping the second-order term (l.146): ||g_t|| / ||x_t|| = sqrt(2 lambda / gamma). *Derived*; the
  steady state "relies on the assumption of an existence of a steady-state in what is a potentially noisy and
  non-stationary dynamical system. Nevertheless, our experiments indicate that it is highly predictive" (same section).
- **AdamW version** (Sec. "Weight Decay with AdamW", l.212-245): the same steady state holds in Adam's preconditioned
  norms, ||g_t||_{A^-1} / ||x_t||_A = sqrt(2 lambda / gamma), assuming "no momentum is used" (l.216) and "$A_{t}
  \approx A_{t+1}$ at the steady state" (l.237). *Derived* under these approximations.
- **With a schedule the target moves** (Sec. "Interaction with schedules and momentum", Eq. `eq:steady-state`, l.173):
  ||g_t|| / ||x_t|| = sqrt(2 lambda / gamma_t); three stages, the last being "\item[Tail blow-up] Near the end, both
  the steady-state prediction and the actual ratios increase rapidly" (l.179), because "the slowing of the
  optimization process by the decreasing learning rate [...] slows the speed at which the ratios can chase the
  steady-state" (l.181). *Shown* (Fig. `fig:ratios-with-schedule`, ResNet-50 ImageNet, SGD momentum 0.9, lr 0.1, wd
  1e-4, 100 epochs, cosine).
- **Uncoupled decay does not fix it** (Sec. "Correcting Weight Decay", l.354): "The use of uncoupled weight decay [...]
  is not sufficient to fix tail blow-up behavior above"; its steady state sqrt(2 lambda_t)/gamma_t still depends on
  the lr. *Derived*.
- **The correction** (same section, l.366-372): "\hat{\lambda}_t=\lambda\frac{\gamma_t}{\gamma_{\text{max}}}", giving
  the steady state sqrt(2 lambda / gamma_max); "We call this version of SGD and Adam, with the correction only applied
  to the normalized layers, SGDC and AdamC respectively." In Algorithm `alg:corrected` the normalized layers get decay
  (gamma_t^2 / gamma_max) lambda x per step and the others gamma_t lambda x.
- **LLM result** (Sec. "Experimental Validation", l.390-392): every linear layer treated as normalized, "excluding the
  output layer of the network"; "The AdamC correction results in a significant change to the shape of the loss curve,
  resulting in notably lower loss values. The correction largely removes the increase in the gradient norm during the
  second half of training. The effect of the correction on the weight norms is particularly clear; AdamW results in
  rapidly decreasing weight norm whereas AdamC is far more stable." *Shown* in Fig. `fig:llm` (no numbers in the
  text; one run implied).
- **ImageNet result** (same section, l.404): ResNet-50, SGD with momentum, cosine, "the mean of five seeds"; "When
  applying SGDC, the rapid increase at the end of training is eliminated, but the slow increase over time remains."
  *Shown* in Fig. `fig:imagenet` (test accuracy curves; no accuracy number in the text).
- **Scope** (l.376): "Many of the test problems used in the optimization literature for evaluating new optimization
  methods do not exhibit this phenomenon at the end of training, either because they lack normalized layers, have too
  short training durations, or suffer from significant overfitting." *Stated*.

## Methods and algorithms
Steady-state analysis of the norm recursion for layers followed by normalization (after van Laarhoven 2017, not carded
here); Algorithm `alg:corrected` (AdamC): standard Adam moments; normalized layers decay by (gamma_t^2/gamma_max)
lambda, other layers by gamma_t lambda.

## Mathematical formulations
- Eq. `eq:basic-update` (l.134): ||x_{t+1}||^2 = (1 - lambda gamma)^2 ||x_t||^2 + gamma^2 ||g_t||^2.
- Eq. `eq:steady-state` (l.173): ||g_t||/||x_t|| = sqrt(2 lambda / gamma_t).
- Correction (l.366): lambda_hat_t = lambda gamma_t / gamma_max; steady state sqrt(2 lambda / gamma_max).

## Architecture
ResNet-50 (BatchNorm) on ImageNet; a 120M-parameter Llama-3-style transformer (pre-norm; "no longer corresponds to the
direct linear-followed-by-norm structure that our theory covers", l.390). No MLP, no tabular data.

## Training protocol and hyperparameters
- LLM: 200B tokens of FineWeb-Edu, cosine schedule, batch 256k tokens, weight decay 0.05, lr swept on a power-of-two
  grid 0.001-0.02 for each optimizer (l.388-390). *Stated*. Seeds: not stated (inferred one run per lr).
- ImageNet: ResNet-50, SGD with momentum, cosine, batch 256, lr swept 0.01-1.0 and weight decay 5e-5 to 1e-2 on
  power-of-two grids, mean of five seeds (l.404). *Stated*. Epochs: 100 in Fig. `fig:ratios-with-schedule` (caption);
  for Fig. `fig:imagenet` *inferred* the same.
- Splits and stopping: ImageNet test accuracy curves over training; final weights (inferred: no early stopping named).

## Published results
No tables and no numbers in the text: losses, accuracies, gradient and weight norms are shown in Figs. `fig:llm` and
`fig:imagenet` only. Not on this project's task; nothing added to `benchmarks/`.

## Ambiguities and reproduction notes
1. The AdamW derivation assumes no momentum and a slowly varying second moment (l.216, l.237); with beta1 = 0.9 the
   equilibrium angle carries an extra factor sqrt((1-beta1)/(1+beta1)) (card arxiv:2305.17212, Table
   `tab:equilibrium_summary`), which changes constants, not the 1/sqrt(gamma_t) dependence.
2. How large the improvement is cannot be read from the text; the abstract says "lower loss values throughout
   training" (training loss of the LLM). Whether AdamC changes test accuracy on ImageNet is shown only in a figure.
3. Which layers count as normalized is a choice: in the LLM all linear layers but the output layer (l.390). In I006's
   MLP every hidden Linear is followed by BatchNorm (normalized), the output layer is not.
4. Nothing in the note bears on overfitting: it excludes problems that overfit (l.376), and Related Work says earlier
   work on weight decay "focuses on problems where overfitting is a major concern" (l.113). Whether the correction
   reduces memorization is therefore untested.

## Ideas to test
- **I006, AdamC on the hidden matrices (2026-12-17).** E028's hidden matrices 1-5 are each followed by BatchNorm
  (normalized); the output matrix is not. Change: per step, the decay of the hidden matrices becomes
  wd x lr_t / lr_peak (so the per-step shrink factor is 1 - lr_t^2 wd / lr_peak), the output matrix keeps wd x lr_t
  as now; nothing else changes. By the norm recursion of the issue (the same as Eq. `eq:basic-update`), the hidden
  norms then stay near the equilibrium of the peak lr instead of falling to 0.40-0.45 of their value, and the angular
  step anneals in proportion to the lr instead of its square root. In a constant-update-RMS simulation of E028's
  recursion (scratch arithmetic, not from the paper) the step at epoch 90 falls to 0.18 of its epoch-30 value (as
  the lr) instead of 0.38, and it falls to the value E028's recursion has at E028's EMA-1 peak (epochs 70-75) by
  epochs 54-58. In a 40-epoch run of the same recursion (same scratch arithmetic) the step at epoch 30 is 0.342
  of its epoch-10 value at wd 2e-2 and 0.183 with AdamC, a manipulation check for a 40-epoch screen.
  Prediction that separates cause from timing: if the slow anneal causes the memorization,
  `auc_ema1_drop` falls well below E028's 0.01728 with the kept EMA's val AUC held at 0.8988; if the onset is only
  set by the size of the step, the EMA-1 peak moves earlier (toward epochs 54-58) and the drop stays, or grows, since the run then spends
  more epochs below that step size (inference, not from the paper). New key (illustrative): `optim.weight_decay_schedule: {hidden: lr_ratio}`;
  code: set the hidden group's `weight_decay` to wd x lr_t / lr_peak at each step in `train.py`. Cost: none per step.
- Caveat for the comparison with E022: in the unnormalized network the decay shrinks the function; AdamC removes
  most of the late decay of the hidden matrices but keeps the network scale-invariant there, so it tests the
  effective-step channel alone.
- **I006 outcome (2026-12-18).** Tested as E039 (I006's screen, q014, 40 epochs, seeds 1-3, decay 2e-2 not retuned):
  the timing outcome above. The hidden norms stayed flat (layer 3: 158.6 at epoch 10, 162.5 at epoch 40), the EMA-1
  peaked four epochs earlier (epochs 22-23 against 26-27) and lost 0.01195 ± 0.00063 against the control's 0.00932 ±
  0.00045, and the kept EMA-1 read 0.00113 lower; refuted on both clauses of its rule. Technique note
  `corrected-weight-decay-adamc-on-the-hidden-matrices-of-a-bat` (hurts). I006 was closed as wontfix.

## Citation

```bibtex
@article{Defazio2025Why,
  title = {Why Gradients Rapidly Increase Near the End of Training},
  author = {Aaron Defazio},
  journal = {ArXiv},
  volume = {abs/2506.02285},
  year = {2025},
  eprint = {2506.02285},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG}
}
```

Journal and volume added by hand on 2026-12-17 (I006, step 2): an @article without a journal makes BibTeX warn. They follow Semantic Scholar's entry for the arXiv record (journal "ArXiv"); no published venue was found.

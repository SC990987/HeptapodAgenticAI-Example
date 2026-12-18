---
type: paper
id: arxiv:2305.17212
title: 'Rotational Equilibrium: How Weight Decay Balances Learning Across Neural Networks'
authors: [Atli Kosson, Bettina Messmer, Martin Jaggi]
year: 2024
venue: ICML 2024
doi: null
url: https://arxiv.org/abs/2305.17212v4
code: null
datasets: [CIFAR-10, CIFAR-100, ImageNet-1k, IWSLT2014 de-en, Wikitext, OpenWebText]
tags: [weight-decay, adamw, scale-invariance, effective-learning-rate, angular-update, batchnorm, lr-schedule]
relevance: high
status: read
ingested: '2026-12-17'
version: v4
categories: [cs.LG]
source_sha256: d4b55711718d34c0b0d4c0282f76f8e7e73ef144f423f6b22607e960e50464b5
---

## TL;DR

> Abstract (verbatim): This study investigates how weight decay affects the update behavior of individual neurons in deep neural networks through a combination of applied analysis and experimentation. Weight decay can cause the expected magnitude and angular updates of a neuron's weight vector to converge to a steady state we call rotational equilibrium. These states can be highly homogeneous, effectively balancing the average rotation -- a proxy for the effective learning rate -- across different layers and neurons. Our work analyzes these dynamics across optimizers like Adam, Lion, and SGD with momentum, offering a new simple perspective on training that elucidates the efficacy of widely used but poorly understood methods in deep learning. We demonstrate how balanced rotation plays a key role in the effectiveness of normalization like Weight Standardization, as well as that of AdamW over Adam with L2-regularization. Finally, we show that explicitly controlling the rotation provides the benefits of weight decay while substantially reducing the need for learning rate warmup.

Summary: for a scale-invariant weight vector trained with torch-style AdamW, the norm converges to
sqrt(eta C / (2 lambda)) and the angle turned per step to sqrt(2 eta lambda (1 - beta1)/(1 + beta1)) (Table
`tab:equilibrium_summary`). The angular step is the "effective" learning rate of such weights; weight decay turns the
specified schedule eta(t) into an induced schedule eta_r(t) that follows sqrt(eta) in equilibrium and lags it late in a
cosine. This is the law behind I006's measured anneal of the effective step. The paper's rotational wrapper (RV) keeps
each neuron's weight norm fixed and rotates it by a prescribed angle per step; with the equilibrium angle it matched
AdamW's test performance without weight decay (Table `tab:constraining_smd`), and the angle can be set to another
schedule (l.1908; a cos^2 angle schedule was used once, l.2171).

## Claims
- **AdamW equilibrium** (Sec. "AdamW Equilibrium", Eq. `eq:adamw_equilibrium_norm`, l.919-922; Table
  `tab:equilibrium_summary`, l.828-849): equilibrium norm "\sqrt{\frac{\eta C}{2\lambda - \eta\lambda^2}} \approx
  \sqrt{\frac{\eta C}{2\lambda}}" and expected rotation "\sqrt{2 \eta \lambda \frac{1-\beta_1}{1 + \beta_1}}" for a
  scale-invariant vector of dimension C. *Derived* for a random walk (gradient orthogonal to and independent of the
  weights, constant per-coordinate variance; l.900-903), "only an approximation of how the real system converges to
  equilibrium over time, but still informative" (l.916).
- **Convergence to equilibrium** (Eq. `eq:adamw_norm_convergence`, l.912-913): E[omega_i^2] = E[omega_0^2] a^i +
  eta^2 C/(2 eta lambda - eta^2 lambda^2) (1 - a^i), a = 1 - 2 eta lambda + eta^2 lambda^2. *Derived*: the norm relaxes
  at rate about 2 eta lambda per step.
- **The equilibrium holds in real networks** (Sec. "Measuring & Constraining the Update Dynamics", l.1057-1058): "For
  scale-invariant layers, the average rotation converges to the predicted equilibrium rotation $\widehat{\eta_r}$ over
  time as anticipated." *Shown* (Fig. `fig:measurements_rn50_gpt2ws`: ResNet-50 ImageNet with SGDM, weight-standardized
  GPT2-124M with AdamW, constant lr).
- **Weight decay induces its own effective schedule** (Sec. "Transient Effects & The Interaction of eta and lambda",
  l.1105): "The initial $\eta_r$ also only depends on $\eta$, but $\lambda$ modulates it over time creating an induced
  ``effective'' learning rate schedule $\eta_r(t)$ that can deviate from the specified learning rate schedule
  $\eta(t)$." *Stated*.
- **Late in a cosine the weights leave equilibrium** (same section, l.1142-1144): with "a cosine decay learning rate
  schedule and a five epoch warmup", "Towards the later stages of training the weights fall back out of equilibrium as
  the weights can not decay fast enough to keep up with the shifting equilibrium norm (which decreases with the
  learning rate schedule)." Norm above equilibrium means rotation slower than equilibrium (l.1148-1149: "Weight norms
  below the equilibrium magnitude result in rotation that is faster than in equilibrium, and vice versa."). *Shown*
  (Fig. `fig:lr-wd-trade-off` M/R, ResNet-20 CIFAR-10).
- **The rotation, not the decay, carries the benefit** (l.1086): "This suggests that controlling the average angular
  update size is sufficient to obtain the benefits of weight decay." *Shown* by Table `tab:constraining_smd` (RV-AdamW
  without weight decay matches AdamW in most rows); *suggested* as a general statement.
- **RVs: fixed norm, prescribed rotation, schedule acts directly** (Sec. "Rotational Variants of Optimizers (RVs)",
  l.995 and l.1001): "We keep the weight magnitude constant and optionally introduce a learnable gain to compensate";
  "The RVs are always in equilibrium so there is no transient-phase. This means that the specified learning rate
  schedule directly controls $\eta_r$ unlike in standard optimizers." The angle may be chosen freely (Appx.
  "Rotational Optimizer Wrapper", l.1908): "In cases where the true value is unknown or undesirable, we can also
  specify some different value of our choice."
- **Square-root versus proportional schedules** (Appx. "Relative Optimization", l.1317-1319): "One notable difference
  is the square root dependency on the relative updates in equilibrium, while LARS and LAMB are directly proportional.
  This means that any learning rate schedule for these optimizers is more similar to applying a squared version of this
  schedule to standard optimizers in equilibrium or the RVs. This does not fully eliminate the differences however,
  because changing the schedule also affects gains and biases where the update magnitude is directly proportional to
  the learning rate". *Stated* (an argument, no experiment).
- **End-of-training differences can be reproduced by scheduling** (l.1152): "The RVs eliminate these transient phases
  causing differences at both the start and end of training which can be significant, but could be replicated by
  scheduling $\eta$ or $\lambda$ appropriately if desired." *Stated*; not tested.
- **No weight decay = exponentially decaying rotation** (l.1072): "for scale-invariant weights, disabling weight decay
  is similar to multiplying the learning rate schedule for $\eta_r$ with an exponentially decaying function." *Stated*,
  illustrated in Fig. `appx:fig:adamw_vs_adam_dynamics`.
- **Scale-sensitive weights** (Sec. "Rotational Dynamics of Scale-Sensitive Parameters", l.951): "a radial gradient
  component acts like an additional weight decay $\lambda_u = -\E[\vu_\parallel]/(\eta \|\vomega\|)$ giving a new
  ``effective'' weight decay of $\lambda_e=\lambda + \lambda_u$". *Derived for SGDM* (Appx. "Rotational Dynamics of
  Scale-Sensitive Parameters"). The final FC layer of ResNet-50 has "a radial gradient component that decreases the
  effective weight decay, slowing the rotation" (Fig. `fig:measurements_rn50_gpt2ws` caption).
- **BatchNorm makes each unit scale-invariant on its own** (Appx. "Rotational Optimizer Wrapper", l.1934): "Layer
  Normalization typically makes an entire weight matrix scale-invariant whereas Batch Normalization makes individual
  filters (i.e.,\ rows or columns) independent."
- **Two step sizes** (l.1135): "Weight decay can therefore be seen as a scaling factor for the effective (equilibrium)
  update size of the weights ($\eta_r$) relative to other parameters such as biases ($\eta_g$)." *Shown* for constant
  eta x lambda sweeps (Fig. `fig:lr-wd-trade-off` L, ResNet-20 CIFAR-10).

## Methods and algorithms
Random-walk analysis of the norm and angular update of a neuron's weight vector under SGDM, AdamW, Adam+L2 and Lion;
measurements of norms and angles in real networks; Algorithm `alg:rotational_wrapper` (l.959-989): for each neuronal
weight vector p in Omega, take the inner optimizer's update without its lr, remove its components along p and along
the all-ones vector, track its mean square nu_p with decay beta (default 0.9, l.1948), step p by eta_r_hat x n_p x
Delta/sqrt(nu_p/(1-beta^t)), then renormalize p to its initial norm n_p; other parameters get the standard update.

## Mathematical formulations
- Torch-style AdamW (Eq. `eq:adamw_update`, l.889): p_t = p_{t-1} - eta (m_t/(sqrt(v_t)+eps) + lambda p_{t-1}).
- Equilibrium (Table `tab:equilibrium_summary`): AdamW RMS update eta sqrt(C (1-beta1)/(1+beta1)); rotation
  sqrt(2 eta lambda (1-beta1)/(1+beta1)); norm sqrt(eta C/(2 lambda)).
- Relaxation (Eq. `eq:adamw_norm_convergence`): a = 1 - 2 eta lambda + eta^2 lambda^2 per step.
- Scale invariance (Eq. `eq:grad_inv`, l.750): ||grad_omega L|| proportional to ||omega||^-1.

## Architecture
ResNet-20/18/50 (BatchNorm), DeiT-tiny, Transformer-S, GPT2-124M (with and without weight standardization)
(Table `appx:tab:constraining_smd`). No MLP on tabular data.

## Training protocol and hyperparameters
- Table `tab:constraining_smd` runs: hyperparameters per row in Table `appx:tab:constraining_smd` (l.2190-2232).
  CIFAR-10 ResNet-20 AdamW: lr 5e-2 (batch 128) or 1.6e-1 (batch 2048), wd 1e-2 (few-shot 8e-2 at batch 2048),
  cosine to 1e-6, 5 warmup epochs, 200 epochs, float32. *Stated*.
- DeiT-tiny ImageNet AdamW: lr 5e-4, wd 5e-2 (few-shot 2e-1), cosine, 5 warmup epochs, 300 epochs, strong
  augmentation and label smoothing 0.1 (l.2169). For the few-shot RV "we implemented a $\cos^2$ schedule for the
  RV few-shot training" because "the baseline training exhibited a smaller rotation towards the end" (l.2171). *Stated*.
- Seeds: "mean$\pm$std over three seeds" (Table `tab:constraining_smd` caption, l.1027); ImageNet DeiT entries have no
  std (inferred: one run). Splits: test set (caption); the Adam vs AdamW sweep used "a 90/10 train/val split from the
  original train set" (l.2250). *Stated*.
- Stopping rule: fixed epoch or iteration budgets, final weights (inferred from the table: no early stopping named).

## Published results
Table `tab:constraining_smd` (test, mean ± std over 3 seeds; ImageNet single run): CIFAR-10 ResNet-20 batch 128 top-1
AdamW 92.2±0.2, lambda=0 91.1±0.3, RV-AdamW zero-shot 92.4±0.3; batch 2048: 91.5±0.3, 90.4±0.3, 91.4±0.3, few-shot
92.2±0.3; ImageNet DeiT-tiny 72.1, 69.3, 71.3, few-shot (cos^2 angle schedule, wd 2e-1) 72.5; IWSLT2014 BLEU
34.6±0.1, 34.6±0.1, 20.0±0.1, few-shot 34.7±0.1; Wikitext GPT2 perplexity 19.6±0.1, unstable, 19.0±0.2; OpenWebText
loss 3.18±0.02, 3.21±0.01, 3.18±0.01. Appx. "Adam vs AdamW" (l.2253-2255): ResNet-18 CIFAR-10 test 94.08±0.16
(Adam+L2) against 94.74±0.14 (AdamW), 5 seeds. Not on this project's task; nothing added to `benchmarks/`.

## Ambiguities and reproduction notes
1. Whether the RV's prescribed angle eta_r_hat is computed from the scheduled eta(t) is not written as a formula.
   Resolved from l.1001 ("the specified learning rate schedule directly controls $\eta_r$") and l.1318 (proportional
   optimizers equal "a squared version of this schedule" applied to "the RVs"): the default angle follows
   sqrt(eta(t)), the same law as AdamW in equilibrium. A default RV therefore removes the late lag out of equilibrium
   but keeps the square-root anneal; to make the angle anneal like eta(t), the angle schedule must be set explicitly
   (l.1908), as the authors did with cos^2 for DeiT (l.2171).
2. The equilibrium is derived for a random walk with constant per-coordinate update variance; real updates of a
   network that fits its data are not a random walk. I006's diagnosis reproduces the hidden norms with the same
   recursion within constant factors 1.04-1.25, so the approximation holds for E028 to that accuracy.
3. Batch sizes and the fraction of the run spent out of equilibrium differ from I006: at E028's lr 4e-3, wd 2e-2 and
   9,766 steps per epoch, 2 eta lambda = 1.6e-4 per step, a relaxation time of about 0.64 epochs at the peak lr
   (arithmetic from Eq. `eq:adamw_norm_convergence`, not a number from the paper).
4. Generalization is measured as final test performance only; the paper reports no peak-then-decline curves, so it
   does not say whether the square-root anneal causes late memorization.

## Ideas to test
- **I006, the angle as the controlled variable (2026-12-17).** E028's hidden layers 1-5 are each followed by
  BatchNorm, so each row of their weight matrices is scale-invariant (l.1934). The measured anneal (layer 3 at 0.38 of
  its epoch-30 step at epoch 90, 0.22 at epoch 100) is this paper's equilibrium law sqrt(2 eta(t) lambda) with the
  late lag of l.1144: a recursion with constant update RMS gives 0.378 and 0.22 at those epochs (scratch arithmetic).
  Fix candidates from this paper: (a) RV-AdamW on the hidden rows with the angle scheduled proportional to the cosine
  (eta_r(t) = eta_r_hat(peak) x eta(t)/eta_peak), norm fixed per row, no decay on them; the output layer, gains and
  biases unchanged; (b) the same with the default sqrt(eta(t)) angle, an ablation that keeps the anneal but removes
  the late lag; (c) a squared lr schedule (l.1318), which changes the output layer, gains and biases too (l.1319).
  New code and keys (illustrative names): `optim.rotational: {params: hidden, angle_schedule: lr|sqrt_lr, beta:
  0.9}`. Cost: two scalars per row, one projection per step.
- **Output layer:** scale-sensitive, with a radial gradient component acting as negative extra decay when the logit
  scale grows (l.951); it is the part of the network where decay still shrinks the function.
- **I006 outcome (2026-12-18).** Not tested; I006 was closed as wontfix. The screen bears on (a) and (b): AdamC, which
  like (a) makes the hidden angle anneal with the lr, brought the onset of the decline earlier (E039), and stronger
  hidden decay, which enlarges the equilibrium angle as (b) would late in the schedule, moved it later at a kept-EMA
  cost that was not significant (E036, E037).

## Citation

```bibtex
@inproceedings{Kosson2023Rotational,
  title = {Rotational Equilibrium: How Weight Decay Balances Learning Across Neural Networks},
  author = {Atli Kosson and Bettina Messmer and Martin Jaggi},
  booktitle = {International Conference on Machine Learning (ICML)},
  series = {Proceedings of Machine Learning Research},
  volume = {235},
  pages = {25333--25369},
  year = {2024},
  eprint = {2305.17212},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG}
}
```

Card year set from 2023 (arXiv) to 2024 on 2026-12-17 to match the venue (ICML 2024) and the BibTeX entry; the key keeps the year labmind assigned.

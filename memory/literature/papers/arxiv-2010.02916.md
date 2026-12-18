---
type: paper
id: arxiv:2010.02916
title: 'Reconciling Modern Deep Learning with Traditional Optimization Analyses: The
  Intrinsic Learning Rate'
authors: [Zhiyuan Li, Kaifeng Lyu, Sanjeev Arora]
year: 2020
venue: NeurIPS 2020
doi: null
url: https://arxiv.org/abs/2010.02916v1
code: null
datasets: [CIFAR-10]
tags: [batchnorm, weight-decay, intrinsic-learning-rate, effective-learning-rate, equilibrium, lr-schedule, adamw]
relevance: high
status: read
ingested: '2026-12-17'
version: v1
categories: [cs.LG]
source_sha256: ab3a3915de5251c7b414ceff0db052c539524a2552cc6bc94fc8611cfbe7c408
---

## TL;DR

> Abstract (verbatim): Recent works (e.g., (Li and Arora, 2020)) suggest that the use of popular normalization schemes (including Batch Normalization) in today's deep learning can move it far from a traditional optimization viewpoint, e.g., use of exponentially increasing learning rates. The current paper highlights other ways in which behavior of normalized nets departs from traditional viewpoints, and then initiates a formal framework for studying their mathematics via suitable adaptation of the conventional framework namely, modeling SGD-induced training trajectory via a suitable stochastic differential equation (SDE) with a noise term that captures gradient noise. This yields: (a) A new ' intrinsic learning rate' parameter that is the product of the normal learning rate and weight decay factor. Analysis of the SDE shows how the effective speed of learning varies and equilibrates over time under the control of intrinsic LR. (b) A challenge -- via theory and experiments -- to popular belief that good generalization requires large learning rates at the start of training. (c) New experiments, backed by mathematical intuition, suggesting the number of steps to equilibrium (in function space) scales as the inverse of the intrinsic learning rate, as opposed to the exponential time convergence bound implied by SDE analysis. We name it the Fast Equilibrium Conjecture and suggest it holds the key to why Batch Normalization is effective.

Summary (read for I006: Secs. "Apparent Incompatibility", "A conjecture about mixing time in function space",
"What happens in real life training", "Reaching Equilibrium only takes O(1/lambda eta) steps", Appx. "Adam"): for a
scale-invariant network trained with weight decay, the intrinsic lr lambda_e = eta x lambda sets an equilibrium in
function space reached in O(1/lambda_e) steps; train/test errors then stop depending on the history. After the final
lr drop of a step schedule the best accuracy comes early, while the effective lr is still small, and declines as the
effective lr returns to its stationary value ("larger noise and worse performance"); the authors' best accuracies came
from removing weight decay together with the final lr drop. For I006 this is the published account of a
peak-then-decline after an lr decrease in BatchNorm networks, and it fixes the equilibration time that a 40-epoch
screen must exceed.

## Claims
- **Intrinsic lr** (Abstract): "A new ' intrinsic learning rate' parameter that is the product of the normal learning
  rate and weight decay factor." *Defined*; for AdamW (Loshchilov's parameterization, decay eta_t lambda theta) the
  Appx. "Adam" theorem (l.1292): "multiplying the initial weight $\vW_0$ and the learning rate $\alpha$ by the same
  constant $C$ would not change the trajectory of AdamW (\Cref{alg:adam}) in function space", for "fixed
  scale-invariant losses", constant schedule and eps = 0. *Proved*.
- **Function-space equilibrium after the norm converges** (Sec. "A conjecture about mixing time in function space",
  l.907): "we observed that test/train errors converge in expectation soon after the norm $\norm{\vW_t}$ converges in
  expectation, which only takes $O(1/\lambda_e)$ time by our theoretical analysis." Conjecture `conj:weaker` (l.915):
  "modern neural nets converge to the equilibrium distribution in $O(1/\lambda_e)$ time". *Conjectured*, with
  experimental support (Sec. "Experimental Evidence of Theory"; Fig. `fig:7decay`).
- **Decline after an lr drop** (Sec. "What happens in real life training", l.930): after a drop by 10 "the instant
  effect is to reduce effective LR by a factor of $10$, but it gradually equilibriates to the value
  $\lambda_e^{-1/2}$, which is only reduced by a factor of $\sqrt{10}$. Hence there is a slow rise in error after every
  drop". *Interpretation* of observations cited from earlier work.
- **Peak right after the final drop, then worse** (l.932): "It is customary do early stopping, that finish very soon
  after the final LR decay, when accuracy is best. [...] In the first stage, the effective LR is very small, so the
  dynamics is closer to the classical gradient flow approximation, which can settle into a local basin. In the second
  stage, the effective LR increases to the stationary value and brings larger noise and worse performance. [...] the
  phenomenon is more significant for the final LR decay because the convergence time $O(1/\lambda_e)$ is much longer."
  *Interpretation* (no dedicated experiment in the section).
- **Two-phase paradigm** (l.967-970): "\textbf{SDE Phase.} Reach the equilibrium of (momentum) SGD with $\lambda_e$
  (as fast as possible)." "\textbf{Gradient Flow Phase.} Decay the learning rate by a large constant, e.g., 10, and set
  $\lambda_e=0$. Train until loss is zero." "for good generalization, what we need is only \emph{reaching the
  equilibrium of small (intrinsic) LR and then decay LR and stop quickly}." *Proposed*, supported by Fig.
  `fig:small_lr_sota` (CIFAR-10).
- **Weight decay off at the end gave the best accuracy** (Fig. `fig:7decay` caption, l.1042): "The best test
  accuracies for both are achieved by removing WD and dividing LR by 10 at epoch 8000." *Shown* (PreResNet32, SGD
  without momentum, CIFAR-10).
- **Instability with decay near zero loss** (Sec. "Apparent Incompatibility", l.803): "In any significant period with
  low loss (i.e., almost full accuracy), gradient is small but WD continues to reduce the norm, and resulting
  non-smoothness leads to large increase in loss." *Shown* for full-batch GD on 1,000 CIFAR-10 images (Fig.
  `fig:chaotic`).

## Methods and algorithms
SDE model of SGD with weight decay on scale-invariant losses; experiments with PreResNet32 and VGG16 on CIFAR-10 using
long step-decay schedules in which lr and weight decay are changed separately, measuring norms, "effective LR"
(gamma_t^-1/2) and train/test accuracy.

## Mathematical formulations
- Eq. `eq:SDE_wd`: dW_t = -eta(t)(grad L(W_t) dt + Sigma^{1/2} dB_t) - lambda_e(t) W_t dt.
- Equilibrium effective lr proportional to lambda_e^{1/2} (l.930: the effective lr after a drop by 10 returns to a
  value "only reduced by a factor of $\sqrt{10}$").

## Architecture
PreResNet32 and VGG16 with BatchNorm on CIFAR-10 (figure captions). No MLP, no tabular data.

## Training protocol and hyperparameters
- Fig. `fig:7decay` (l.1042): PreResNet32, SGD without momentum, initial lr 3.2, wd 5e-4, lr or wd halved at epochs
  200, 400, 600, 800, 1200, 2000, 4000; final step at epoch 8000. *Stated*.
- Fig. `fig:small_lr_sota`: momentum 0.9, initial lr 0.1, wd 5e-4, various schedules over thousands of epochs (caption).
  *Stated*.
- Seeds: not stated in the sections read (*unknown*); test accuracy curves on the CIFAR-10 test set; no validation
  split named (*unknown*).

## Published results
Curves only (Figs. `fig:7decay`, `fig:small_lr_sota`, `fig:chaotic`); no tables of accuracies were read. Not on this
project's task; nothing added to `benchmarks/`.

## Ambiguities and reproduction notes
1. The theory is for SGD; for AdamW only the scale equivalence (Appx. "Adam" theorem) is proved, and its AdamW applies
   the decay as eta_t lambda theta, not lr x wd x theta as torch does. With torch's AdamW the intrinsic lr is lr x wd
   (cards arxiv:2405.13698 Eq. `eq:adamw`, arxiv:2305.17212 Table `tab:equilibrium_summary`).
2. The peak-then-decline account (l.932) predicts the decline from rising noise: in its words the second stage "brings
   larger noise", and l.930 describes a rise in training loss after drops. I006's decline has the opposite training
   signature: the running training BCE falls faster during it and the train/val gap grows (issue Symptom). So I006 is
   not this paper's noise rebound; it shares the norm dynamics but shows fitting, not noise. Inference from the
   issue's data, not a statement of the paper.
3. The two-phase paradigm trains "until loss is zero" without decay, which presumes that fitting the training set does
   not hurt (CIFAR-10). On HIGGS, with label noise, a phase without decay at small lr is where memorization would be
   expected; the paradigm does not transfer as written.

## Ideas to test
- **I006, screen design (2026-12-17).** The equilibration time is O(1/lambda_e) steps; for E028, 1/(lr x wd) = 12,500
  steps = 1.28 epochs at the peak lr (9,766 steps per epoch), the same timescale as card arxiv:2405.13698's tau. Both a
  40-epoch and a 120-epoch cosine are in equilibrium for most of the schedule and leave it only near the end, where
  lr x wd becomes small (card arxiv:2305.17212, l.1144). A 40-epoch screen therefore reproduces the mechanism, with a
  shorter out-of-equilibrium tail and fewer passes over the data, so smaller drops (E025 bed D: live falls
  0.0042-0.0048 against E028's 0.0105).
- **I006, decay off for the last phase** (as in Fig. `fig:7decay`'s best run): decay of the hidden matrices set to 0
  from a fixed epoch before the EMA-1 peak; with no decay the hidden norms stop shrinking and the angular step anneals
  like the lr. Unlike CIFAR-10, HIGGS has label noise, so the arm must be judged by `auc_ema1_drop` and the kept EMA's
  val AUC together (Ambiguities 3).
- **I006 outcome (2026-12-18).** Decay off for the last phase was not tested: it is a cruder form of AdamC, which brought
  the onset earlier in E039. I006 was closed as wontfix.

## Citation

```bibtex
@inproceedings{Li2020Reconciling,
  title = {Reconciling Modern Deep Learning with Traditional Optimization Analyses: The Intrinsic Learning Rate},
  author = {Zhiyuan Li and Kaifeng Lyu and Sanjeev Arora},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year = {2020},
  eprint = {2010.02916},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG}
}
```

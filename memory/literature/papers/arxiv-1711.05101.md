---
type: paper
id: arxiv:1711.05101
title: Decoupled Weight Decay Regularization
authors: [Ilya Loshchilov, Frank Hutter]
year: 2017
venue: ICLR 2019
doi: null
url: https://arxiv.org/abs/1711.05101v3
code: null
datasets: []
tags: [weight-decay, l2-regularization, sgd, adamw]
relevance: low
status: read
ingested: '2026-12-10'
version: v3
categories: [cs.LG, cs.NE, math.OC]
source_sha256: ad3fbfe8ef34576cb1d2acd30ac34f7f8f18c29031ce6ad2abffe7aa1f1a5879
---

## TL;DR

> Abstract (verbatim): L$_2$ regularization and weight decay regularization are equivalent for standard stochastic gradient descent (when rescaled by the learning rate), but as we demonstrate this is \emph{not} the case for adaptive gradient algorithms, such as Adam. While common implementations of these algorithms employ L$_2$ regularization (often calling it "weight decay" in what may be misleading due to the inequivalence we expose), we propose a simple modification to recover the original formulation of weight decay regularization by \emph{decoupling} the weight decay from the optimization steps taken w.r.t. the loss function. We provide empirical evidence that our proposed modification (i) decouples the optimal choice of weight decay factor from the setting of the learning rate for both standard SGD and Adam and (ii) substantially improves Adam's generalization performance, allowing it to compete with SGD with momentum on image classification datasets (on which it was previously typically outperformed by the latter). Our proposed decoupled weight decay has already been adopted by many researchers, and the community has implemented it in TensorFlow and PyTorch; the complete source code for our experiments is available at https://github.com/loshchil/AdamW-and-SGDW

AdamW/SGDW: decouple weight decay from the gradient step. For plain SGD, L2 regularization and weight decay are the
same up to a rescaling of the coefficient by the learning rate; for Adam they differ. For I001 (cause 2) the
relevant point is narrow: Baldi et al.'s pylearn2 code and our implementation both use coupled L2 (the penalty's
gradient enters the momentum buffer and is scaled by the decaying learning rate), so the L2 convention matches and
the decoupled variant would be a change of protocol, not a fix.

## Claims
- **Equivalence for SGD.** "Proposition (Weight decay = L2 reg for standard SGD): Standard SGD with base learning rate
  $\alpha$ executes the same steps on batch loss functions $f_t(\theta)$ with weight decay $\lambda$ [...] as it executes
  without weight decay on $f_t^{reg}(\theta) = f_t(\theta) + \frac{\lambda'}{2}\|\theta\|_2^2$, with $\lambda' =
  \frac{\lambda}{\alpha}$." (Sec. Decoupling the Weight Decay from the Gradient-based Update). *Proved* (Appendix).
- **The coupling with the learning rate.** "in order for the equivalence to hold, the L2 regularizer $\lambda'$ has to
  be set to $\frac{\lambda}{\alpha}$, i.e., if there is an overall best weight decay value $\lambda$, the best value of
  $\lambda'$ is tightly coupled with the learning rate $\alpha$." (same section). *Stated*.
- **SGD with momentum.** Algorithm `algo_sgd` contrasts "SGD with L2 regularization" ($g_t \leftarrow \nabla f_t +
  \lambda\theta_{t-1}$, then $m_t \leftarrow \beta_1 m_{t-1} + \eta_t\alpha g_t$) with SGDW ($\theta_t \leftarrow \theta_{t-1} -
  m_t - \eta_t\lambda\theta_{t-1}$) (same section). *Definition*.
- **Empirical effect is mainly on tuning.** For SGD, decoupling "renders the two hyperparameters more separable"
  (Sec. Decoupling the Weight Decay and Initial Learning Rate Parameters; Fig. `fig2_hyp100epochs`); "decoupled
  weight decay outperforms L2 regularization for all learning rate schedules" is shown for Adam (Sec. Evaluating
  Decoupled Weight Decay With Different Learning Rate Schedules). *Shown* on CIFAR-10 with a 26 2x64d ResNet.
- **AdamW's decay uses the schedule multiplier, not the lr** (Algorithm 2, l.301): "\bm{\theta}_t \leftarrow
  \bm{\theta}_{t-1} - \eta_t \left( \alpha \hat{\vc{m}}_t / (\sqrt{\hat{\vc{v}}_t} + \epsilon) + \lambda
  \bm{\theta}_{t-1} \right)", eta_t being the schedule multiplier (l.300). The per-step decay is eta_t lambda; torch's
  AdamW decays lr_t x wd, so torch wd = lambda / alpha. *Definition*.
- **Normalized weight decay** (Appendix "Normalized Weight Decay", l.870-883): "we replace the hyperparameter \lambda by
  a new (more robust) normalized weight decay hyperparameter \lambda_{norm}, and use this to set \lambda as \lambda =
  \lambda_{norm} \sqrt{ \frac{b}{B T} }, where b is the batch size, B is the total number of training points and T is
  the total number of epochs." Optimal values (l.992): "The optimal normalized weight decay values were also very
  similar (e.g., \lambda_{norm} = 0.025 and \lambda_{norm} = 0.05) across SGDW and AdamW." *Shown* on CIFAR-10 and
  ImageNet32x32 with a 26 2x64d ResNet (SuppFigure `sfig_2`).
- **Decoupling closes Adam's gap to SGD** (Abstract, l.84): the modification "substantially improves Adam's
  generalization performance, allowing it to compete with SGD with momentum on image classification datasets (on
  which it was previously typically outperformed by the latter)." *Shown* on image classification.

## Methods and algorithms
SGDW and AdamW (Algorithms `algo_sgd`, `algo_adam`), with a schedule multiplier $\eta_t$ applied to both the step and
the decay.

## Mathematical formulations
Weight decay $\theta_{t+1} = (1-\lambda)\theta_t - \alpha\nabla f_t(\theta_t)$ (Eq. `eq:wdecay`); equivalence
$\lambda' = \lambda/\alpha$ (Proposition, same section).

## Architecture
"a 26 2x64d ResNet [...] and a 26 2x96d ResNet with 11.6M and 25.6M parameters" (Sec. Experimental Validation,
source.tex l.472); other datasets in the paper not read.

## Training protocol and hyperparameters
| item | value | status |
|---|---|---|
| CIFAR-10 runs | 2x64d ResNet, 100 epochs, grid over initial learning rate and decay factor, fixed / step-drop / cosine schedules (Sec. Evaluating Decoupled Weight Decay With Different Learning Rate Schedules) | stated |
| comparison | SGD vs SGDW, Adam vs AdamW (Sec. Decoupling the Weight Decay and Initial Learning Rate Parameters) | stated |

## Published results
Hyperparameter heat maps of test error (Figs. `fig:adam_with_without_cosine_stepdrop`, `fig2_hyp100epochs`); no
tabular or HIGGS numbers. Nothing to add to benchmarks.

## Ambiguities and reproduction notes
- Relation to I001's L2 term: pylearn2's cost is mean BCE + 1e-5·ΣW² (card arxiv:1402.4735, Training protocol table,
  "weight decay", from the pylearn2 source), i.e. $\lambda'/2 = 10^{-5}$, gradient $2\cdot10^{-5}W$ added before
  momentum: this paper's "SGD with L2 regularization". Our `weight_decay = 2e-5` in torch SGD is the same update.
  Under the per-step lr decay, the effective per-step shrinkage $\alpha_t\lambda'$ falls with the learning rate in both
  implementations alike.

## Ideas to test
- None as a fix for I001: the convention already matches the published code. If the L2 arms (5e-6 and 0) are run,
  they test the coefficient's effect, not a convention mismatch.
- **Modern screen (E006-E010, 2026-12-13)**: torch's AdamW multiplies `weight_decay` by the learning rate (a decay
  of lr_t x wd per step), unlike the card's Eq. `eq:wdecay`, where lambda is applied with the schedule multiplier
  only. At wd 1e-4 and lr 1e-3 to 4e-3 a weight shrinks by only 2-11% over a whole run (exp(-wd sum lr_t),
  `analysis/q006_curves.py`, section 4), while hidden weight matrices end at up to 56 times their initial norm and the
  networks overfit (E006). A weight decay 10-100 times larger is the first regularizer to test at lr 4e-3.
- **I002: size of the decay from the normalized rule (2026-12-14).** With b = 1024, B = 10,000,000 and T = 40,
  sqrt(b/(BT)) = 1.6e-3, so lambda_norm = 0.025-0.05 (l.992) gives lambda = 4e-5 to 8e-5 per step at schedule
  multiplier 1 (l.875, l.301); in torch's convention at lr 4e-3 that is wd = lambda / lr = 0.01-0.02, 100-200 times
  the q006 value of 1e-4 (at lr 2e-3: 0.02-0.04). This sharpens the idea above ("10-100 times larger") toward its upper
  end and agrees with the timescale range of card arxiv:2405.13698 (wd 6.4e-4 to 2.6e-2 at lr 4e-3). The rule was fitted
  on ResNets with batch normalization over 1-2 orders of magnitude in epochs (l.988-992); a plain MLP at 10M rows is
  outside that range, so the arms bracket it: wd 1e-3 and 1e-2 at lr 4e-3. The rule also says the decay should fall as
  sqrt(1/T) with training length (l.985): a 120-epoch arm needs about 0.58 times the 40-epoch decay, not the same value.
- **Our results (I002 screen, 2026-12-14):** torch weight decay 1e-2 and 2e-2, the normalized rule's 0.01-0.02, pass
  the screen at 40 epochs (E013, E014); 1e-3 is inconclusive (E012). E019 keeps 2e-2 at 120 epochs as registered,
  about 1.7 times the value the sqrt(1/T) rule gives there (1.15e-2).

## Citation

```bibtex
@inproceedings{Loshchilov2017Decoupled,
  title = {Decoupled Weight Decay Regularization},
  author = {Ilya Loshchilov and Frank Hutter},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year = {2019},
  eprint = {1711.05101},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG},
  url = {https://openreview.net/forum?id=Bkg6RiCqY7}
}
```

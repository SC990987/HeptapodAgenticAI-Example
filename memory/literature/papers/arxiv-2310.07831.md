---
type: paper
id: arxiv:2310.07831
title: Optimal Linear Decay Learning Rate Schedules and Further Refinements
authors: [Aaron Defazio, Ashok Cutkosky, Harsh Mehta, Konstantin Mishchenko]
year: 2023
venue: null
doi: null
url: https://arxiv.org/abs/2310.07831v2
code: null
datasets: []
tags: [learning-rate-schedule, linear-decay, annealing, last-iterate, training-budget]
relevance: medium
status: read
ingested: '2026-12-10'
version: v2
categories: [cs.LG, cs.AI, stat.ML]
source_sha256: 3c6243a72b1188bb795d73d0688d4371c727d6a1e711667fcb606390b4823c69
---

## TL;DR

> Abstract (verbatim): Learning rate schedules used in practice bear little resemblance to those recommended by theory. We close much of this theory/practice gap, and as a consequence are able to derive new problem-adaptive learning rate schedules. Our main technical contribution is a refined analysis of learning rate schedules for a wide class of optimization algorithms (including SGD). When considering only worst-case analysis, our theory predicts that the optimal choice is the linear decay schedule where the step-size is set proportional to 1 - t/T, where t is the current iteration and T is the total number of steps. To go beyond this worst-case analysis, we use the observed gradient norms to derive schedules refined for any particular task. These refined schedules exhibit learning rate warm-up and rapid learning rate annealing near the end of training. Ours is the first systematic approach to automatically yield both of these properties. We perform the most comprehensive evaluation of learning rate schedules to date, evaluating across 10 diverse deep learning problems, a series of LLMs, and a suite of logistic regression problems. We validate that overall, the linear-decay schedule outperforms all commonly used default schedules including cosine annealing. Our adaptive schedule refinement method gives further improvements.

For the last iterate of SGD on convex problems, the worst-case optimal schedule decays the step linearly to zero
at the final step T (Corollary `cor:sgd`). In a benchmark of 10 deep-learning problems, warm-up followed by linear
decay matched or beat cosine and step-wise schedules on every problem except ViT. A constant ("Flat") schedule was
much worse on the image-classification, detection and language problems, not significantly different on MRI (9.00
± .04 vs 8.88 ± .02, both bold in Table `tab:classical`) and tied on DLRM. For I001 the paper supports the mechanism: an
un-annealed last iterate is far from the best model. It also gives an alternative when the budget is fixed: decay
the step to zero at whatever end of training is chosen.

## Claims
- **Linear decay is worst-case optimal for the last iterate (convex).** Corollary `cor:sgd`: "Set
  $x_{t+1} = x_t - \frac{D}{G\sqrt{T}}\left(1-\frac{t}{T}\right) g_t$, then: $\mathbb{E}[f(x_T) - f_*]\le \frac{DG}{\sqrt{T}}$"
  (Sec. Main Analytical Result, source.tex l.711-719). "Our approach is the first last iterate analysis to give
  \emph{exactly} optimal convergence rates for SGD, establishing the linear decay schedule as strongly backed by
  theory" (Sec. Contributions, l.681-689). *Shown* (proof), convex problems only.
- **The last iterate is what practice uses.** "Most theory analyzes the average iterate ... However, in practice the
  last iterate $x_T$ is used. Analysis of the last iterate is the key to producing practical schedules."
  (Sec. Introduction, l.638-681). *Stated*.
- **Linear decay is the best non-adaptive schedule in practice.** "we show that warm-up followed by linear decay is
  the best overall non-adaptive schedule, outperforming cosine decay" (Sec. Contributions); "the Linear schedule
  matches or outperforms the Cosine schedule on all problems except ViT" (Sec. Large-scale schedule benchmark,
  l.906; Tables `tab:classical`, `tab:modern`). *Shown* on the 10 problems.
- **Classical schedules underperform.** "The modern schedules consistently outperform the classical schedules, often
  by large margins" (l.906). For the $1/t$ and $1/\sqrt{t}$ families on CIFAR-10: "Even with 60 hyper-parameter
  combinations tried for each family, neither are able to match the performance of the linear-decay schedule"
  (Sec. Deep Learning experiments, l.796; Fig. `fig:cifar10_inv_schedules`, l.756). *Shown*.
- **The theory does not extend to non-convex problems.** "Although our theoretical analysis assumes that the
  underlying optimization problems are convex, as we have demonstrated, our method appears to work well for
  non-convex deep learning problems in practice. A similar theoretical analysis in the non-convex setting can not be
  done as last iterate rates are provably impossible in that setting" (Sec. Discussion, l.914-925). *Stated*.
- **Polynomial-decay exponent.** "$p<1$ should be used when the gradient norm is decreasing over time, $p>1$ when
  the gradient norm is increasing, and $p=1$ when the gradient sequence is flat" (Sec. Discussion, l.923; Eq.
  `eq:polysched`). *Stated* from the refined schedules of Fig. `fig:example-schedules`.
- **Short training.** "the cosine schedule begins to under-perform the linear decay schedule and the refined
  schedules when training for less than 30 epochs" (Sec. Cosine schedule ablations, l.907-911; Table
  `tab:cifar-short`). *Shown* on CIFAR-10.

## Methods and algorithms
- Linear decay to zero at the planned final step T, with a fixed warm-up for every non-adaptive schedule:
  "All non-adaptive schedules included a fixed learning-rate warmup, with length following standard practices for
  the problem" (Sec. Experiments, l.781).
- Refinement (Algorithm `alg:refinement`, l.674): smooth the gradient-norm sequence of a previous run, set
  $w_t = \hat{G}_t^{-2}$ and $\eta_t = w_t \sum_{p=t+1}^{T} w_p$, then normalize. It needs a previous run of the
  same length, and it "produced degenerate schedules that fail on the CIFAR problems" (l.906; Sec. Limitations).

## Mathematical formulations
- Eq. `eq:lindec` (l.719): $\eta_{t}=\frac{D}{G\sqrt{T}}\left(1-\frac{t}{T}\right)$.
- Theorem `thm:additive` (Sec. Main Analytical Result, l.700; macros `\w` = $w$, `\cmp` = $x_{*}$, `\E` = $\mathbb{E}$, l.539-594): for
  $x_{t+1} = x_t + \frac{w_{t+1:T}}{w_{1:T}} \Delta_t$,
  $\mathbb{E}[f(x_T)-f_*]\le \mathbb{E}\left[\sum_{t=1}^T\frac{1}{w_{1:T}} \langle w_t \cdot g_t, z_t - x_{*}\rangle \right]$.
- Eq. `eq:polysched` (l.920): $\eta_{t} \propto \left(1-\frac{t}{T}\right)^p$.

## Architecture
The benchmark covers Wide ResNet 16-8 (CIFAR-10), DenseNet (CIFAR-100), ResNet-50 (ImageNet), an LSTM (IWSLT14), a
162M GPT, RoBERTa, ViT, DLRM (Criteo), a stacked U-Net (fastMRI) and Faster-RCNN (Sec. Large-scale schedule
benchmark). None of them is a plain tanh MLP.

## Training protocol and hyperparameters
| item | value | status |
|---|---|---|
| learning-rate tuning | "we first performed a sweep of learning rates on a grid [$10^i$, $2\times 10^i$, $5\times 10^i$] for varying $i$, separately for each schedule. We then ran multiple seeds using the best learning-rate from the grid search" (Sec. Experiments, l.781) | stated |
| statistics | "Mean and standard error of the mean was tabulated for each schedule"; bold is the best "up to a statistical significance level of 0.05 using a paired two-sample t-test" (l.781) | stated |
| step-wise baseline | "divides by 10 at 30-60-90 percent completion" (l.781) | stated |
| optimizers | "Our experiments on CIFAR-10, CIFAR-100, ImageNet and RCNN use SGD, and the remaining problems use Adam. We used decoupled weight decay with Adam" (Appendix, Experimental Setup, l.1583) | stated |
| CIFAR-10 | Wide ResNet 16-8, 300 epochs, batch 128, 10 seeds, decay 0.0001, momentum 0.9 (Appendix CIFAR-10, l.1627-1663) | stated |
| DLRM | 300 000 iterations, batch 128, embedding dimension 16, 5 seeds, decay 0.0, $\beta_1, \beta_2$ = 0.9, 0.999 (Appendix DLRM, l.1902-1931) | stated |
| seeds elsewhere | 10 for CIFAR-100 (l.1686) and IWSLT14 (l.1757); 5 for ImageNet (l.1716), RoBERTa (l.1802), GPT (l.1849), ViT (l.1894) and MRI (l.1958); none found for RCNN | stated |

## Published results
Mean ± standard error of the mean, lower is better, seeds as in the protocol table.

| problem | Flat | Linear | Stepwise | Cosine | location |
|---|---|---|---|---|---|
| CIFAR-10 test error % | 8.04 ± .13 | 4.35 ± .05 | 4.53 ± .03 | 4.27 ± .04 | Tables `tab:classical`, `tab:modern` (l.827-871) |
| CIFAR-100 test error % | 30.43 ± .20 | 22.11 ± .08 | 22.78 ± .10 | 22.59 ± .09 | same |
| ImageNet test error % | 33.00 ± .14 | 23.11 ± .07 | 23.51 ± .07 | 23.10 ± .06 | same |
| DLRM (Criteo) | 20.95 ± .006 | 20.94 ± .006 | 20.95 ± .008 | 20.94 ± .005 | same |
| MRI 100·(1−SSIM) | 9.00 ± .04 | 8.88 ± .02 | 8.97 ± .02 | 8.90 ± .03 | same |

CIFAR-10 training-time ablation, test error % (Table `tab:cifar-short`, l.887): cosine 35.80 ± 0.27 / 15.07 ± 0.11 /
6.08 ± 0.03 and linear decay 33.84 ± 0.17 / 14.36 ± 0.07 / 6.12 ± 0.08 at 1 / 5 / 30 epochs.

Nothing on HIGGS; nothing to add to benchmarks.

## Ambiguities and reproduction notes
- "Flat" is not defined next to Table `tab:classical`. It is read as the constant schedule (inferred from the
  Introduction, which lists $1/\sqrt{t}$, $1/t$ and "constant schedules $\eta_t=\eta$" as the three classical choices
  and points to Section `sec:experiments`). Every non-adaptive schedule had a warm-up (l.781).
- DLRM: the problem list says "Test Accuracy is reported", but the table captions say "lower = better" and the
  values are about 21. The metric direction is unclear; in either reading Flat and Linear tie on DLRM.
- Each schedule had its own tuned learning rate, so the Flat-versus-Linear gaps compare tuned schedules. In a
  reproduction the schedule is fixed by the paper being reproduced.
- Transfer to HIGGS: DLRM is the closest problem to a tabular MLP here, and it is also the problem on which
  annealing made no difference. DLRM used Adam, not SGD with momentum. So the vision results support annealing in
  general but do not predict the size of the gain for a tanh MLP on 10M rows.

## Ideas to test
- **Mechanism support for I001.** Our protocol stops at epoch 200, while the effective step is still 0.092 (I001,
  Diagnosis). The paper's theory and its Flat-versus-Linear results say that the last iterate of an un-annealed run
  is not the best model. The published runs, which trained about 1000 epochs (1402.4735 card, Ambiguities 2), had
  annealed to the 1e-6 learning-rate floor. Result, E002 (2026-12-11, validation, 2 seeds): annealing through the
  protocol's own schedule raised val AUC by +0.0176 / +0.0189 over the epoch-200 iterate; HIGGS is not a DLRM-like
  null case.
- **Budgeted alternative to the 1000-epoch run.** If the published length is too costly, the schedule this theory
  recommends for a fixed horizon is a decay to zero at the chosen end. From the epoch-200 state, decay the
  learning rate linearly to zero over K epochs; at 50 s per epoch, K = 50 costs 0.7 h per seed. This is the same
  probe as the cooldown on the 2405.18392 card. It departs from the published schedule, so it diagnoses the cause
  but is not a reproduction. Still untested after E002; it is the arm that would separate the step's fall from the
  extra epochs (I001 rigor review, 2026-12-11).
- **Expect a problem-dependent gain.** DLRM shows no gain from annealing (Table `tab:classical`), so a null result
  on HIGGS would not contradict this paper.

## Citation

```bibtex
@article{Defazio2023Optimal,
  title = {Optimal Linear Decay Learning Rate Schedules and Further Refinements},
  author = {Aaron Defazio and Ashok Cutkosky and Harsh Mehta and Konstantin Mishchenko},
  year = {2023},
  eprint = {2310.07831},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG}
}
```

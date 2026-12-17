---
type: paper
id: arxiv:1804.04235
title: 'Adafactor: Adaptive Learning Rates with Sublinear Memory Cost'
authors: [Noam Shazeer, Mitchell Stern]
year: 2018
venue: ICML 2018 (Semantic Scholar)
doi: null
url: https://arxiv.org/abs/1804.04235v1
code: null
datasets: [WMT 2014 English-German]
tags: [adam, update-clipping, beta2, warm-up, training-instability, not-tabular]
relevance: high
status: read
ingested: '2026-12-15'
version: v1
categories: [cs.LG, cs.AI, stat.ML]
source_sha256: 216bcc3193c90a4b7b8d5f618fa794661e9d3827a0326a2d9fbf6be5be8c8f3f
bibtex_source: manual
---

## TL;DR


> Abstract (verbatim): In several recently proposed stochastic optimization methods (e.g. RMSProp, Adam, Adadelta), parameter updates are scaled by the inverse square roots of exponential moving averages of squared past gradients. Maintaining these per-parameter second-moment estimators requires memory equal to the number of parameters. For the case of neural network weight matrices, we propose maintaining only the per-row and per-column sums of these moving averages, and estimating the per-parameter second moments based on these sums. We demonstrate empirically that this method produces similar results to the baseline. Secondly, we show that adaptive methods can produce larger-than-desired updates when the decay rate of the second moment accumulator is too slow. We propose update clipping and a gradually increasing decay rate scheme as remedies. Combining these methods and dropping momentum, we achieve comparable results to the published Adam regime in training the Transformer model on the WMT 2014 English-German machine translation task, while using very little auxiliary storage in the optimizer. Finally, we propose scaling the parameter updates based on the scale of the parameters themselves.

Summary: Section 5 ("A Problem with Adam: Out-of-Date Second Moment Estimator", source l.238-291) and Section 6
("Update Clipping", l.291-318) were read, with the setup and results (l.540-562, Table `tab:results`). With slow
second-moment decay (beta2 0.999) and no warm-up, a Transformer trained without momentum diverges (BLEU 0.1 against
25.6 with warm-up); the per-matrix RMS of g^2/v fluctuates far from 1, i.e. updates larger than intended. Capping the
update of each weight matrix by its RMS (update clipping, d = 1) restores training without warm-up (21.5), d = 2 does
not (0.2). For I003 this is the primary source of update clipping and of the out-of-date estimator argument; its
instability is at the start of training without warm-up and mostly without momentum, unlike ours.

## Claims

- **Slow decay is unstable without warm-up, fast decay converges badly** (Sec. 5, l.241): "slow decay (high
  $\beta_2$) causes training instability when we turn off the step size warmup"; Table `tab:slowfast` (excerpt of
  rows A and G): beta2 0.999 gives BLEU 25.6 with warm-up and 0.1 without; beta2 0.9 gives 18.4 and 15.6.
- **Mechanism, stated as a hypothesis** (l.243): "A slow decay rate means that our second-moment estimator is based on
  gradients farther in the past.  If the model is evolving rapidly, this could cause the estimates to have high error,
  leading to smaller-than-desired or (worse) larger-than-desired updates." The authors call the support partial
  (l.275): it "supports our hypothesis that the large updates are the cause of the instability, but does not prove
  it."
- **Gradient clipping does not bound Adam's step** (Sec. 6.1, l.301): "While gradient clipping is also applied to
  adaptive methods in practice, the norm of the update direction may still exceed the user-imposed threshold due to
  the presence of additional per-parameter scaling factors.  In update clipping, we cap the norm of the actual update
  rather than just the gradient."
- **Update clipping with d = 1 cures the instability, d = 2 does not** (Sec. 6.2, l.304): "For the experiment without
  learning rate warmup, update clipping with $d=1$ significantly ameliorated the instability problem -- see Table
  \ref{tab:results} (A) vs.\ (H).  With $d=2$, the instability was not improved.  Update clipping did not
  significantly affect the experiments with warmup (with no instability problems)."
- **Several remedies work** (Sec. "Results", l.556): "Without warmup, the baseline (A) becomes unstable.  The
  instability is relieved by any of momentum (B), fast decay (G), variable decay (K), and gradient clipping (H)."
  (Row H is update clipping; Ambiguity 1.)

## Methods and algorithms

- RMS(U_t) per weight matrix or vector X: the root mean square over x in X of g_xt / sqrt(v_hat_xt) (Sec. 5,
  equation after l.243); close to 1 when the second-moment estimate tracks g^2.
- Update clipping (Sec. 6, l.293-298): U_hat_t = U_t / max(1, RMS(U_t)/d); the step is alpha_t U_hat_t.
- Increasing decay schedule (Sec. 7): beta2_hat_t = 1 - t^(-c), with c <= 1 required for the estimator to forget
  (l.385-392); rows K-N of Table `tab:results`.

## Mathematical formulations

RMS(U_t) = sqrt(Mean_{x in X}(g_xt^2 / v_hat_xt)) (Sec. 5); U_hat_t = U_t / max(1, RMS(U_t)/d) (Sec. 6,
`eq:clip`).

## Architecture

Transformer for machine translation (Tensor2Tensor version of Vaswani et al.), not an MLP (l.543).

## Training protocol and hyperparameters

| Item | Value | Status |
|---|---|---|
| Task | WMT 2014 English-to-German; BLEU on newstest2013, beam 4, length penalty 0.6 (l.543, l.552) | stated |
| Length and batch | 100,000 steps; about 4,096 input and 4,096 target tokens per batch (l.545) | stated |
| Step size with warm-up | alpha_t = 0.1 min(1e-6 t, 1/sqrt(t)) (l.547) | stated |
| Without warm-up | alpha_t = 0.1 min(1e-2, 1/sqrt(t)) (l.547) | stated |
| Momentum | beta1 = 0 in most rows; 0.9 in rows B and P (Table `tab:results`) | stated |
| Results reported | one BLEU per cell, no uncertainty (Table `tab:results`, l.392-433) | stated |
| Runs per cell | not given (l.393, l.540-556) | unknown |

## Published results

Table `tab:results` (l.394-433), BLEU on newstest2013, with warm-up / without warm-up; one BLEU per setting (the
paper does not say how many runs each cell is):

| Row | Setting | With warm-up | No warm-up |
|---|---|---|---|
| A | beta1 0, beta2 0.999 | 25.6 | 0.1 |
| B | beta1 0.9, beta2 0.999 | 25.4 | 23.1 |
| C | factored second moment, beta1 0, beta2 0.999 (l.408) | 25.4 | 0.2 |
| F | beta1 0, beta2 0.99 | 25.0 | 0.4 |
| G | beta1 0, beta2 0.9 | 18.4 | 15.6 |
| H | beta1 0, beta2 0.999, update clipping d = 1 | 25.4 | 21.5 |
| I | beta1 0, beta2 0.999, update clipping d = 2 | 25.7 | 0.2 |
| J | factored second moment, beta1 0, beta2 0.999, update clipping d = 1 (l.417) | 25.6 | 22.4 |
| K | beta1 0, beta2_t = 1 - t^-0.5 | 25.6 | 21.1 |
| N | beta1 0, beta2_t = 1 - t^-0.8, d = 1 | 25.9 | 22.4 |

Not on this project's task; no benchmarks file.

## Ambiguities and reproduction notes

1. The results paragraph (l.556) credits row H to "gradient clipping", while Sec. 6.2 (l.304) and the table header
   say row H is update clipping with d = 1. Resolved: row H is update clipping; the paper reports no gradient-clipping
   row.
2. Sec. 6.2 says update clipping was added to "the previously described fast-decay experiments" (l.304), but rows H
   and I use beta2 = 0.999, slow decay. Resolved by the table: slow decay.
3. The instability studied here is at the start of training without warm-up, and mostly with beta1 = 0; momentum
   alone (row B) restores 23.1 BLEU. I003's runs use beta1 = 0.9 and a one-epoch warm-up, and collapse at epochs
   4-41 near the peak lr. The mechanism (an out-of-date v) can arise at any time, but these numbers do not show that
   update clipping helps late in training; card arxiv:2304.13013 reports spikes despite a 5k-iteration warm-up.
4. One BLEU per cell; the paper does not say how many runs each is, and gives no uncertainty. A BLEU of 0.1-0.5 marks a failed run, so the stable/unstable split is not noise, but
   differences of a few tenths between stable rows are not resolved.

## Ideas to test

- **Update clipping with d = 1 on every weight matrix** (I003 family 2): divide a tensor's Adam step by max(1,
  RMS(U_t)). Needs code: our AdamW is torch.optim.AdamW (`make_optimizer`, `src/higgs/train.py`), so RMS must be
  computed from the optimizer state per tensor before the step (or a small custom AdamW). Compute cost: one elementwise
  pass per step. d = 2 did not stabilize here (row I), so d = 1 is the value with evidence.
- **Diagnostic first**: log RMS(U_t) per weight matrix in a replay of a collapsing run; values far above 1 just before
  the spike would support the mechanism for I003, values near 1 would argue against this family.

## Citation

```bibtex
@inproceedings{Shazeer2018AdafactorAL,
  title = {Adafactor: Adaptive Learning Rates with Sublinear Memory Cost},
  author = {Noam Shazeer and Mitchell Stern},
  booktitle = {International Conference on Machine Learning (ICML)},
  series = {Proceedings of Machine Learning Research},
  volume = {80},
  pages = {4596--4604},
  year = {2018},
  eprint = {1804.04235},
  archivePrefix = {arXiv}
}
```

Entry written by hand on 2026-12-17 (reference check of I003's report): Semantic Scholar returns an @Article with the venue only in booktitle, which BibTeX ignores. Authors and title from the arXiv record; venue from Semantic Scholar (International Conference on Machine Learning, 2018); volume and pages from the PMLR page proceedings.mlr.press/v80/shazeer18a.html (PMLR 80:4596-4604), where Semantic Scholar gives 4603-4611 (corrected after the second reference check); the arXiv record has no comment or journal reference.

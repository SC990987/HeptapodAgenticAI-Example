---
type: paper
id: arxiv:2506.04805
title: Adaptive Preconditioners Trigger Loss Spikes in Adam
authors: [Zhiwei Bai, Zhangchen Zhou, Jiajie Zhao, Xiaolong Li, Zhiyu Li, Feiyu Xiong,
  Hongkang Yang, Yaoyu Zhang, Zhi-Qin John Xu]
year: 2025
venue: ICML 2026 (arXiv comment)
doi: null
url: https://arxiv.org/abs/2506.04805v2
code: null
datasets: [synthetic function approximation, synthetic sequence tasks, SlimPajama]
tags: [adam, loss-spikes, beta2, epsilon, second-moment, training-instability, not-tabular]
relevance: high
status: read
ingested: '2026-12-15'
version: v2
categories: [cs.LG]
source_sha256: 6528adf9af41788e9b962a9c9fb27f3cf014370771504d7124af3e503687a352
bibtex_source: manual
---

## TL;DR


> Abstract (verbatim): Loss spikes commonly emerge during neural network training with the Adam optimizer across diverse architectures and scales, yet their underlying mechanism remains elusive. While previous explanations attribute these phenomena to sharper loss landscapes at lower loss, we show that landscape geometry alone is insufficient to explain the phenomenon. In this work, we pinpoint the root cause in the internal dynamics of Adam's second moment estimator. We identify a critical ``decoupling'' mechanism where the adaptive preconditioner $v_t$ fails to track the instantaneous squared gradients $g_t^2$, causing the adaptive mechanism to effectively fail. This decoupling allows the preconditioner to decay autonomously despite rising gradients, which pushes the maximum eigenvalue of the preconditioned Hessian beyond the stability threshold $2/η$ for sustained periods, manifesting as dramatic loss spikes. Through a quadratic approximation analysis, we theoretically and experimentally characterize five distinct stages of spike evolution and propose a predictor for anticipating spikes based on gradient-directional curvature. We empirically find that the proposed loss spike mechanism, although derived from simplified models, generalizes well to practical scenarios ranging from small neural networks to large-scale Transformers.

Summary: read Sec. "Decoupling of Preconditioner and Gradient Precipitates Loss Spikes" (l.450-478), "FNN for Function
Approximation" (l.666-718), "Transformer Models for Language Tasks" (l.718-773), the conclusion and limitations, and
the setups (l.2350-2405). When Adam's updates are small, v_t stops tracking g_t^2 and decays by beta2 per step; the
preconditioned curvature then rises past 2/lr and the loss spikes until the gradient grows enough to lift v_t. Lower
beta2 keeps v_t coupled and turns spikes into small oscillations; raising eps at spike onset removed a spike in a
two-layer network. For I003 it is a mechanism for the spike itself, with beta2 and eps as config-only remedies; the
evidence is from figures on small synthetic tasks and language models, without tabular data or AUC.

## Claims

- **Decoupling drives spikes** (Sec. "Decoupling ...", l.457): "Despite rising gradients, $v_t$ continues to decay
  autonomously, dominated by its history term: $v_t \approx \beta_2 v_{t-1}$." Shown on a 1D quadratic with beta1 0.9,
  beta2 0.99 (Fig. `fig:1d-quadratic-diff-beta2`).
- **v_t can decay toward zero, so beta1 cannot control it** (Remark, l.465): "as $v_t$ can decay toward zero, the
  preconditioned curvature can grow unbounded and eventually dominate. Therefore, controlling spikes critically depends
  on regulating the behavior of $v_t$, rather than $\beta_1$. We empirically observe that $v_t-g_t^2$ decoupling is
  exacerbated by larger $\beta_2$".
- **Why it decouples** (Remark, l.469): "The decoupling of $v_t$ from $g_t^2$ is a direct consequence of small
  parameter updates."
- **Raising eps at the onset removes a spike** (Sec. "FNN for Function Approximation", l.694): "To suppress the spike,
  a straightforward method involves increasing $\varepsilon$ in Eq.~\eqref{eq:Adam-rule}. As demonstrated in
  Fig.~\ref{fig:two-layer-NN}(f), increasing $\varepsilon$ to $0.1$ at spike onset effectively eliminates the
  instability." One two-layer network, full batch (setup l.2356-2359).
- **Lower beta2 is the remedy** (Conclusion, l.773): "Our theory suggests a simple remedy---reducing $\beta_2$---which
  we experimentally validate." For the 187M-parameter LLaMA-style model (l.751 onward): "reducing $\beta_2$
  consistently decreases spike frequency during training"; beta2 0.999, 0.9 and 0.85 were run with gradient clipping
  at 1.0 (Table `tab:hyperparameters`, l.2372-2393).
- **Small gradients precede spikes** (caption of Fig. `fig:LLM-spike`, l.741): "Sudden small gradients are often
  observed before spikes."
- **Not every spike is harmful** (App. "The Pros and Cons of Loss Spikes", l.1899-1927): neutral, benign, malignant and
  catastrophic spikes, the last with "Both training and test losses are low before the spike but neither recovers
  afterward, signifying a complete breakdown of the optimization process."
- **Limits** (l.775): "Our rigorous theoretical analysis is established for the 1D quadratic case, and the transfer to
  high-dimensional non-convex settings rests on empirical validation rather than formal proof."

## Methods and algorithms

Diagnostic quantities: the maximum eigenvalue of the preconditioned Hessian H_hat_t = 1/(1 - beta1^t) (1 - beta1)/(1 +
beta1) diag(1/(sqrt(v_hat_t) + eps)) H_t (l.401) against the threshold 2/lr, and a gradient-directional eigenvalue
lambda_grad that predicts the onset (Sec. "Precise Loss Spike Prediction", l.478-522). No new optimizer; the remedies
discussed are beta2 and eps.

## Mathematical formulations

theta_{t+1} = theta_t - eta m_hat_t / (sqrt(v_hat_t) + eps), PyTorch default eps 1e-8 (Eq. `eq:Adam-rule`, l.227-231);
v_t = beta2 v_{t-1} + (1 - beta2) g_t^2, which degenerates to v_t ~ beta2 v_{t-1} when the current gradient term is
negligible (l.469).

## Architecture

Two-layer fully connected network of width 1000 (l.2356-2359); CNN, ViT and ResNet on CIFAR-10 (App.); an 8-layer
Transformer of about 10M parameters (l.745-750); a 187M-parameter LLaMA-structured Transformer of 16 layers
(Table `tab:hyperparameters`). No deep plain MLP and no tabular data.

## Training protocol and hyperparameters

| Item | Value | Status |
|---|---|---|
| Two-layer FNN | 50-dimensional quadratic target, n = 200 Gaussian inputs, noise SD 0.1, width 1000, N(0, 1/m) init, full-batch Adam, lr 0.02, beta1 0.9, beta2 0.999 (l.2356-2359) | stated |
| beta2 sweep | same task, lr 0.002, beta1 0, several beta2 (l.2400-2405) | stated |
| 187M LM | SlimPajama, 100B tokens, batch 512, 10% warm-up + cosine, beta1 0.9, beta2 0.999 / 0.9 / 0.85, eps 1e-8, gradient clipping 1.0 (l.751, Table `tab:hyperparameters`) | stated |
| Seeds | not stated; figures show single trajectories | inferred (from figures) |

## Published results

Results are in figures; the text gives event timings rather than effect sizes: in the two-layer FNN the
preconditioned maximum eigenvalue passes 2/lr at epoch 179 and the spike starts at epoch 184, when lambda_grad passes
2/lr; the loss recovers from epoch 206 (l.688-690); the 8-layer Transformer shows seven spikes, each preceded by a
decay of v_t at rate 0.999003 (l.745). No numbers on held-out metrics for the beta2 or eps remedies. Not on this
project's task; no benchmarks file.

## Ambiguities and reproduction notes

1. The eps remedy (0.1, applied at the spike's onset) is shown on one full-batch two-layer network only; whether a
   fixed larger eps from the start helps, and what it costs, is not reported.
2. The spikes studied arise when gradients become small as the loss falls. In I003 the second moment of a dead
   unit's weights decays to 0 because the unit receives no gradient; that is the extreme of the same decoupling, but
   the paper does not study dead units, and whether our spikes start in such parameters is not measured.
3. The 187M model spiked at beta2 0.999 despite gradient clipping at 1.0 (Table `tab:hyperparameters`), which bears
   on `train.grad_clip` as a remedy: global norm clipping did not prevent these spikes.

## Ideas to test

- **beta2 0.99 or 0.95** (config only, `optim.betas`): the paper's remedy; expected to make our spikes rarer. Cost: none
  in compute. Risk: slower or worse convergence at very low beta2 (card arxiv:1804.04235, row G; card
  arxiv:2304.13013, l.617).
- **Larger eps** (config only, `optim.eps`, e.g. 1e-6 to 1e-4): bounds the step of parameters whose sqrt(v) has
  decayed below eps, which covers the dead units of I003 (sqrt(v) at most 8.3e-12 in the dropout runs). The size that
  helps without slowing training is not given by the paper; an inference to test, not a reported result.
- Result in this project (I003, 2026-12-16): beta2 0.95 inconclusive (E026; see card arxiv:2407.04491). Larger eps set aside with update clipping by E023's rule 2: no update spike 1-8 steps before any of three replayed collapses.

## Citation

```bibtex
@inproceedings{Bai2025AdaptivePT,
  title = {Adaptive Preconditioners Trigger Loss Spikes in Adam},
  author = {Zhiwei Bai and Zhangchen Zhou and Jiajie Zhao and Xiaolong Li and Zhiyu Li and Feiyu Xiong and Hongkang Yang and Yaoyu Zhang and Zhi-Qin John Xu},
  booktitle = {International Conference on Machine Learning (ICML)},
  year = {2026},
  eprint = {2506.04805},
  archivePrefix = {arXiv}
}
```

Entry written by hand on 2026-12-17 (reference check of I003's report): Semantic Scholar returns an @Article whose booktitle and journal both name arXiv. Authors and title from the arXiv record; venue from the arXiv comment of v2, "Accepted to ICML 2026"; Semantic Scholar lists the paper as arXiv only.

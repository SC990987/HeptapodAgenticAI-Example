---
type: paper
id: arxiv:2405.18392
title: Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations
authors: [Alexander Hägele, Elie Bakouch, Atli Kosson, Loubna Ben Allal, Leandro Von
    Werra, Martin Jaggi]
year: 2024
venue: null
doi: null
url: https://arxiv.org/abs/2405.18392v3
code: null
datasets: []
tags: [learning-rate-schedule, cooldown, training-budget, swa]
relevance: high
status: read
ingested: '2026-12-10'
version: v3
categories: [cs.LG]
source_sha256: 661f3aeaef2c32a0b891eb0958696809186c2f09fc0f4425ea42aa8090befea0
---

## TL;DR

> Abstract (verbatim): Scale has become a main ingredient in obtaining strong machine learning models. As a result, understanding a model's scaling properties is key to effectively designing both the right training setup as well as future generations of architectures. In this work, we argue that scale and training research has been needlessly complex due to reliance on the cosine schedule, which prevents training across different lengths for the same model size. We investigate the training behavior of a direct alternative -- constant learning rate and cooldowns -- and find that it scales predictably and reliably similar to cosine. Additionally, we show that stochastic weight averaging yields improved performance along the training trajectory, without additional training costs, across different scales. Importantly, with these findings we demonstrate that scaling experiments can be performed with significantly reduced compute and GPU hours by utilizing fewer but reusable training runs. Our code is available at \url{https://github.com/epfml/schedules-and-scaling/}.

For LLM pre-training, a constant learning rate followed by a short cooldown to zero matches a tuned cosine
schedule, the cooldown's benefit plateaus at about 20% of the steps, and SWA on a constant learning rate recovers
part, not all, of the cooldown's gain. For I001, the card's reading, a hypothesis outside LLM pre-training (see
Ambiguities): it ranks the two fixes for an un-annealed run, annealing the step (the paper's schedule continued
past epoch 200) first and averaging as a cheaper, partial substitute. In image classification and LSTM language
modelling averaging matched or beat annealing (technique `annealing-or-iterate-averaging-for-a-noisy-final-sgd-iterate`).

## Claims
- **Constant + cooldown matches cosine.** Replacing the cosine decay with "a constant LR and a cooldown for 20% of
  steps linearly going to zero", "we observe an almost perfect match between the performance of the best cosine and
  cooldown schedule even for different training durations" (Sec. A Different Route, Experimental Comparison).
  *Shown* for 124M-210M models (and 1B/8B in Sec. Scaling Up, not read).
- **Cooldown length.** "the benefits of extended cooldown periods plateau at around 20%"; "using only 5% decay with
  the (1-sqrt) cooldown can nearly match the performance of the cosine schedule on a 20B token run" (Sec.
  Experimental Comparison, "How long do you need to cooldown?"; Fig. `fig:cooldown_length`). *Shown*.
- **SWA is a partial substitute for the cooldown.** "we find a significant performance boost for SWA on top of a
  constant LR. Yet, it does not reach the loss values of explicit cooldowns." Takeaway: "While it does not match the
  cooldown, it reduces the gap without the need for a separate decay phase." (Sec. Do We Even Need to Cooldown?,
  Stochastic Weight Averaging). *Shown* on the 210M model.
- **EMA was worse than windowed SWA here.** "We also experimented with an exponential moving average (EMA), which
  performed worse than SWA, and therefore we do not report EMA." (same section). *Stated*, no numbers.
- **Window.** SWA "splits the training in fixed windows and averages within a window", h = 500 steps; "windows below or
  at 2500 steps (256M tokens) are optimal" (same section). *Stated*.

## Methods and algorithms
Warmup, constant learning rate, then a cooldown $f(n, N, N_{\text{decay}})$ to zero (Eq. `eq:wsd`); the (1-sqrt)
cooldown $f = 1-\sqrt{(n-(N-N_{\text{decay}}))/N_{\text{decay}}}$ (Eq. `eq:sqrt`); windowed SWA checkpoints (Sec.
Stochastic Weight Averaging).

## Mathematical formulations
Eq. `eq:wsd` and Eq. `eq:sqrt` as above (Sec. A Different Route; Sec. Experimental Comparison).

## Architecture
Decoder-only transformers, 33M to 8B parameters (Sec. Experimental Comparison; Appendix). Not comparable with a
tanh MLP.

## Training protocol and hyperparameters
| item | value | status |
|---|---|---|
| data | SlimPajama (and OpenWebText2 in the appendix) | stated |
| optimizer | "we use the AdamW optimizer with weight decay" (Sec. Background, Experimental setup); $(\beta_1, \beta_2) = (0.9, 0.95)$, decoupled weight decay 0.1, gradient clipping 1.0, batch 200 sequences of 512 tokens (Appendix, Overview) | stated |
| cooldown | 20% of steps, linear or (1-sqrt) to zero (Sec. Experimental Comparison) | stated |
| SWA | window h = 500 steps, window averages saved as checkpoints (Sec. Stochastic Weight Averaging) | stated |

## Published results
Comparisons are reported as validation-loss and perplexity curves (Figs. `fig:val_curve_lr`, `fig:cooldown_length`,
`fig:SWA`); no numbers on a task related to HIGGS. Nothing to add to benchmarks.

## Ambiguities and reproduction notes
- LLM pre-training is single-epoch and optimizer-noise-limited much like HIGGS at 10M rows (train ≈ val loss in
  I001), but the optimizer, architecture and scale differ; only the ordering "cooldown > SWA on a constant LR >
  constant LR alone" transfers as a hypothesis.

## Ideas to test
- **Continue to the annealed regime (I001's first test).** The paper's own schedule past epoch 200 is a cooldown:
  the effective step falls from 0.092 at epoch 200 to 0.034 at 250, 0.012 at 300 and 0.0017 at 400 (I001,
  Diagnosis). This paper suggests the decay phase, not averaging alone, gives the full gain. Result, E002
  (2026-12-11, validation, 2 seeds): +0.0176 / +0.0189 val AUC from the anneal, against +0.0062 / +0.0070 from a
  1-epoch weight EMA at the start of it.
- **Explicit short cooldown as a cheaper probe.** From the epoch-200 state, decay the learning rate linearly to
  (near) zero over 20-50 epochs at μ = 0.99 (0.3-0.7 h per seed at 50 s per epoch). If val AUC rises toward 0.881 (the I001 target, issue front matter),
  annealing explains most of the gap at a fraction of the 1000-epoch cost. This departs from the published schedule,
  so it diagnoses the cause but is not a reproduction. Still untested after E002 (not needed for the reproduction);
  it would separate the step's fall from the extra epochs (I001 rigor review, 2026-12-11).

## Citation

```bibtex
@article{Hgele2024Scaling,
  title = {Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations},
  author = {Alexander Hägele and Elie Bakouch and Atli Kosson and Loubna Ben Allal and Leandro Von Werra and Martin Jaggi},
  year = {2024},
  eprint = {2405.18392},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG}
}
```

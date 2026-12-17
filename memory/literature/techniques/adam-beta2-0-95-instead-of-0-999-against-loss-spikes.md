---
type: technique
id: adam-beta2-0-95-instead-of-0-999-against-loss-spikes
title: Adam beta2 0.95 instead of 0.999 against loss spikes
tags: [adam, adamw, beta2, optimizer, training-instability, loss-spikes]
sources: ['arxiv:2304.13013', 'arxiv:2506.04805', 'arxiv:2407.04491', 'arxiv:1804.04235',
  'arxiv:2609.18314']
status: testing
evidence: [E026-adam-beta2-0-95-instead-of-0-999-against, I003-deep-modern-mlp-collapses-to-constant]
updated: '2026-12-16'
---

## What it is
Adam divides each weight's step by the square root of v, a moving average of its squared gradients with a memory of
about 1 / (1 − β2) steps: 1,000 at 0.999, 20 at 0.95 (our arithmetic). When a weight's gradient grows after a quiet
period, a long memory leaves v small and the step large ("stuck-in-the-past" updates, arxiv:2304.13013, l.673-680;
arxiv:2506.04805, l.457-469). A lower β2 lets v follow the gradient within a few dozen steps.

## Formulation
v_t = β2 v_{t−1} + (1 − β2) g_t², with the bias correction v̂_t = v_t / (1 − β2^t), and the step −lr m̂_t / (sqrt(v̂_t) + ε).
In this project `optim.betas: [0.9, 0.95]` sets it for both of AdamW's parameter groups; ε stays 1e-8.

## Reported effects
| comparison | reported effect | setting | source |
|---|---|---|---|
| lower β2 against loss spikes | spikes "can be avoided by reducing the β2" | CLIP training, figures | arxiv:2304.13013, l.616 |
| lower β2 | fewer loss spikes | 187M language model | arxiv:2506.04805, l.751-773 |
| β2 0.999 instead of RealMLP's 0.95 | shifted geometric mean of meta-train classification error +2.0% relative, approximate 95% CI 1.6-2.4%, learning rate re-tuned per ablation | tabular benchmarks | arxiv:2407.04491, l.811-812, l.1131, caption l.1117 |
| β2 0.99 against 0.999, without warm-up and with β1 = 0 | 0.4 against 0.1 BLEU, both unstable; β1 0.9 alone gave 23.1 | translation, one BLEU per setting | arxiv:1804.04235, `tab:results` rows A, B, F |
| where spikes occur | the spiking phase lies where 1 − β2 ≤ C_L(1 − β1), C_L 3.49-3.72; periodic spikes at β1 0.9, β2 0.95 in all six panels | six small models, four trained full-batch | arxiv:2609.18314, l.632, l.666-668, `tab:wall-exponents` l.797-812, Fig. `fig:six-boundaries` l.626 |

## Implementation notes
- Config only; no measurable cost (wall time per 40-epoch run 1,426-1,488 s, the same code path as the control).
- Whether a stale v causes a given spike is not measured by these runs: they ran without step-level diagnostics.

## Our results
Setting: HIGGS, paper protocol (training rows [0, 10M), the 500k validation rows), 5x512 SiLU MLP, AdamW lr 4e-3,
batch 1024, cosine over 40 epochs, seeds 1-3, validation only, against the existing runs of the same configuration
with β2 0.999 (same seeds, initialization and order of the training rows; valid by E023's rule 1). Numbers from
`analysis/i003_screen_readout.py` and the I003 rigor review of 2026-12-16; failure as defined in I003 (val AUC below
0.6 after epoch 1, a running training BCE of 0.68 or more, or an `auc_fall_max` of 0.05 or more).
- E026 (runs `i003-dropout01-b2/4bebfc40a5`, `i003-wd4e-2-b2/d496aa2a64`, `i003-wd2e-2-b2/5cbf7157a0`, seeds 1-3).
  With dropout 0.1 and weight decay 1e-4: 3 of 3 seeds collapse to a constant output (final val AUC 0.50000,
  auc_fall_max 0.3027, 0.2646, 0.2547), earlier than the control seed in all three pairs: val AUC below 0.6 from epoch
  4 against epochs 7, 5 and 7 (E015), the first running training BCE at or above 0.68 at steps 33,295, 35,295 and
  33,295 against 62,590, 47,060 and 62,590. With weight decay 4e-2: 0 of 3 fail (auc_fall_max 0.0046, 0.0035, 0.0030;
  final val AUC 0.88013, 0.87846, 0.88161), where all 3 control seeds (E020) collapsed; Fisher one-sided p = 0.05.
  With weight decay 2e-2: final val AUC 0.88148, 0.88406, 0.88466 against E014's 0.88369, 0.88415, 0.88340; paired
  −0.0003, 95% CI −0.0047 to +0.0040, which says nothing about cost.
- The pre-registered verdict is inconclusive: refuted with dropout, supported with weight decay 4e-2. It is not a
  partial fix of I003. That the two triggers act through different mechanisms is a hypothesis these runs raise and
  do not test.
- Status `testing`: the evidence does not settle whether it helps; no follow-up is queued.

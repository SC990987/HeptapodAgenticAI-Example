---
type: experiment
id: E026-adam-beta2-0-95-instead-of-0-999-against
title: Adam beta2 0.95 instead of 0.999 against the collapse to a constant output
status: queued
result: pending
hypothesis: 'AdamW with beta2 0.95 instead of 0.999 (optim.betas: [0.9, 0.95]) prevents
  the collapse: none of 3 seeds collapses or loses 0.05 val AUC between two epochs
  with dropout 0.1 (bed A; control E015, 3 of 3 collapsed) or with weight decay 4e-2
  (bed C; control E020, 3 of 3), and at weight decay 2e-2 over 40 epochs (bed D) none
  fails and the mean final-weights val AUC is no lower than E014''s mean minus one
  E014 seed SD (0.88336)'
stage: screening
baseline: E023-i003-screen-controls-three-collapses-rep
runs: []
queue: queue/q012-i003-screen.yaml
sources: ['arxiv:2304.13013', 'arxiv:2506.04805', 'arxiv:2407.04491', 'arxiv:2609.18314',
  'arxiv:1804.04235', I003-deep-modern-mlp-collapses-to-constant]
tags: [modern, screening, I003, adam, beta2]
date: '2026-12-15'
---

## Hypothesis and prediction
Rank 2 of I003's candidate fixes. AdamW divides each weight's step by the square root of v, a moving average of its
squared gradients with a memory of about 1 / (1 − β2) steps: 1,000 at 0.999, 20 at 0.95. When a weight's gradient
has been small for a while, v decays and the step it takes when the gradient returns "can be catastrophically big"
(arxiv:2304.13013, l.673-676; arxiv:2506.04805, l.457 and l.465 on v decaying toward zero). A unit pushed into SiLU's
flat region and back is such a weight. Evidence: loss spikes "can be avoided by reducing the β2" (arxiv:2304.13013,
l.615-617; CLIP models, figures); reducing β2 "consistently decreases spike frequency" in a 187M-parameter language
model (arxiv:2506.04805, l.751 onward); RealMLP uses 0.95, and reverting to 0.999 raises the shifted geometric mean of
its meta-train classification error by 2.0% relative, approximate 95% CI 1.6-2.4%, with the learning rate re-tuned
per ablation (arxiv:2407.04491, l.811-812, the ablation table l.1131 and its caption l.1117). Against: in the
translation runs of arxiv:1804.04235 without warm-up, with β1 = 0 and an unfactored second moment, β2 0.99 stayed
unstable (BLEU 0.4 against 25.0 with warm-up; `tab:results` row F), while β1 0.9 alone, at β2 0.999, gave 23.1 (row B);
our runs warm up for one epoch and use β1 0.9. In six small models, four of them trained full-batch (arxiv:2609.18314,
l.1157-1193; the two modular-arithmetic models at batch 512, l.1133, l.1145), the spiking phase lies where 1 − β2 ≤
C_L(1 − β1), with C_L 3.49-3.72 estimated from the walls' exponents (l.632, l.666-668, `tab:wall-exponents`
l.797-812), and periodic spikes were detected at β1 0.9 with β2 0.95 in all six (Fig. `fig:six-boundaries`, l.626,
read from the figure; one seed per point).
Whether our collapses start from a lagging v is what E023's replays measure; a failure of this arm while E023 finds
RMS spikes before the collapses would point to the phase-diagram reading.

Prediction: as E024.

Test beds, decision rule, choice among arms and readout: the common rule of the I003 screen (E024), on beds A, C
and D. Only `optim.betas` changes, from [0.9, 0.999] to [0.9, 0.95].

## Setup
- Configurations. Each extends its bed's configuration and sets only `experiment.name` and `optim.betas: [0.9, 0.95]`
  (`tests/test_configs.py`): bed A `configs/modern/i003_dropout01_b2.yaml` (runs `i003-dropout01-b2/4bebfc40a5-s1`
  to `-s3`), bed C `i003_wd4e-2_b2.yaml` (`i003-wd4e-2-b2/d496aa2a64`), bed D `i003_wd2e-2_b2.yaml`
  (`i003-wd2e-2-b2/5cbf7157a0`). Seeds 1-3, 40 epochs, full protocol data, without the step-level diagnostics. Both of
  AdamW's parameter groups get betas (0.9, 0.95) (checked on the built optimizers); ε stays 1e-8.
- Controls: the existing runs E015 s1-3 (A), E020 s1-3 (C) and E014 s1-3 (D), if E023's rule 1 holds.
- Queue `queue/q012-i003-screen.yaml`: entries 4, 7, 10 (bed C), 13, 16, 19 (bed D), 23, 26, 29 (bed A). About 25,
  27 and 27.5 min per run alone on the GPU, the bed control's mean active time; β2 adds no work (a 5x512 step on the
  CPU: 1.00 times as long).
- Smoke run (CPU, scratch project; 256,000 training and 20,000 validation rows, 2 epochs): bed C val AUC 0.71970,
  then 0.76031; the issue metric logged.
- Readout: the common rule (E024, Setup).

## Results
<!-- Paste `labmind compare` output: effect size with uncertainty, cost. -->

## Analysis
<!-- Why it worked or failed; anomalies; whether the decision rule was met. -->

## Follow-ups

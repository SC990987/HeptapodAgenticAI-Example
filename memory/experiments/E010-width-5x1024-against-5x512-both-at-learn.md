---
type: experiment
id: E010-width-5x1024-against-5x512-both-at-learn
title: 'Width: 5x1024 against 5x512, both at learning rate 1e-3 (modern MLP, 40 epochs)'
status: queued
result: pending
hypothesis: Doubling the width of the modern MLP at 5 hidden layers (512 to 1024,
  learning rate 1e-3 in both) raises the 2-seed mean val AUC by more than 0.002
stage: screening
baseline: E007-learning-rate-1e-3-and-4e-3-against-2e-3
runs: []
queue: queue/q006-modern-screen.yaml
sources: ['arxiv:1402.4735']
tags: [modern, screening, width]
date: '2026-12-13'
---

## Hypothesis and prediction
The paper found that width did little for a shallow network (card `arxiv:1402.4735`, Claims); for a deep network
under modern training the effect is unknown. Wider networks often train best at a lower learning rate, so this arm
runs at 1e-3 and is compared with E007's 1e-3 arm, which differs from it only in width.

Prediction: 5x1024 beats 5x512 at the same learning rate by more than 0.002.

Decision rule: supported if the 2-seed mean val AUC exceeds that of E007's 1e-3 arm by more than 0.002 and both
seeds exceed both of that arm's; refuted if the mean gain is below 0.0005; inconclusive otherwise. Report the cost
(4,229,121 parameters, about 3.6 times E006's time per epoch in the synthetic timing).

Metric and fidelity, common to the modern screen (E006-E010), fixed 2026-12-13 before any of its runs: the val AUC
of the final weights at the end of the cosine schedule (`train.select: final`, no selection over epochs), on the
full protocol data (train rows [0, 10M), the full 500k validation split), seeds 1 and 2 in every arm (the task's
minimum for a comparison). Screening: no test evaluation, and no claim against the paper from it; a winner is
confirmed with more seeds first. Why full data and not the 2.6M-row screen: at batch 1024 a 40-epoch run of 5x512
costs about 20 minutes (synthetic timing, 2026-12-13), and the 2.6M-row screen of `configs/screen/` keeps the
paper's slow schedule, which at 200 epochs ranks models before their learning rate has annealed (lesson
`reproduction-stopped-before-lr-anneal-falls-short`).

## Setup
- Config `configs/modern/mlp_adamw_5x1024_lr1e-3.yaml`: E007's 1e-3 arm with `model.widths` of five 1024s, nothing
  else changed; seeds 1-2, queue `queue/q006-modern-screen.yaml`.
- Runs `modern-mlp-adamw-5x1024-lr1e-3/da618b206c-s1`, `-s2`. One full-data epoch took 109.5 s with validation
  (run `calibrate/fd66f6dfbd-s1`), 3.83 times E006's (the synthetic timing gave 3.6): about 73 min per seed.
  Reading: as E006, Setup.

## Results
<!-- Paste `labmind compare` output: effect size with uncertainty, cost. -->

## Analysis
<!-- Why it worked or failed; anomalies; whether the decision rule was met. -->

## Follow-ups

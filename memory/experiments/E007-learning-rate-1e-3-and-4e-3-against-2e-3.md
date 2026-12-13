---
type: experiment
id: E007-learning-rate-1e-3-and-4e-3-against-2e-3
title: Learning rate 1e-3 and 4e-3 against 2e-3 for the modern MLP (5x512, 40 epochs)
status: queued
result: pending
hypothesis: 'The modern MLP''s learning rate 2e-3 lies within a factor of 2 of the
  best: neither 1e-3 nor 4e-3 beats it by more than 0.001 in 2-seed mean val AUC with
  both seeds above both of E006''s'
stage: screening
baseline: E006-modern-mlp-baseline-5x512-silu-adamw-cos
runs: []
queue: queue/q006-modern-screen.yaml
sources: ['arxiv:1711.05101']
tags: [modern, screening, learning-rate]
date: '2026-12-13'
---

## Hypothesis and prediction
E006's learning rate (2e-3) was set by hand, not tuned. Every other arm of the screen uses it (E008, E009) or the
1e-3 arm (E010), so a bracket by a factor of 2 on each side tells whether they run near the optimum.

Prediction: neither 1e-3 nor 4e-3 beats 2e-3.

Decision rule: an arm beats 2e-3 if its 2-seed mean val AUC exceeds E006's by more than 0.001 and both its seeds
exceed both of E006's. Supported if neither arm beats 2e-3; refuted if one does. Whatever the outcome, the learning
rate with the highest 2-seed mean is carried into the next batch.

Metric and fidelity, common to the modern screen (E006-E010), fixed 2026-12-13 before any of its runs: the val AUC
of the final weights at the end of the cosine schedule (`train.select: final`, no selection over epochs), on the
full protocol data (train rows [0, 10M), the full 500k validation split), seeds 1 and 2 in every arm (the task's
minimum for a comparison). Screening: no test evaluation, and no claim against the paper from it; a winner is
confirmed with more seeds first. Why full data and not the 2.6M-row screen: at batch 1024 a 40-epoch run of 5x512
costs about 20 minutes (synthetic timing, 2026-12-13), and the 2.6M-row screen of `configs/screen/` keeps the
paper's slow schedule, which at 200 epochs ranks models before their learning rate has annealed (lesson
`reproduction-stopped-before-lr-anneal-falls-short`).

## Setup
- Configs `configs/modern/mlp_adamw_lr1e-3.yaml` and `configs/modern/mlp_adamw_lr4e-3.yaml`: E006 with `optim.lr`
  1e-3 and 4e-3, nothing else changed; seeds 1-2 each, queue `queue/q006-modern-screen.yaml`.
- Runs `modern-mlp-adamw-lr1e-3/f036f28c2c-s1`, `-s2` and `modern-mlp-adamw-lr4e-3/b3b31322e2-s1`, `-s2`; about
  19 min per seed, as E006. Reading: as E006, Setup.

## Results
<!-- Paste `labmind compare` output: effect size with uncertainty, cost. -->

## Analysis
<!-- Why it worked or failed; anomalies; whether the decision rule was met. -->

## Follow-ups

---
type: experiment
id: E009-training-length-120-epochs-against-40-co
title: 'Training length: 120 epochs against 40, cosine over the whole budget (modern
  MLP 5x512, lr 2e-3)'
status: queued
result: pending
hypothesis: '40 epochs under-trains the modern MLP: a cosine schedule over 120 epochs
  raises the 2-seed mean val AUC by more than 0.002'
stage: screening
baseline: E006-modern-mlp-baseline-5x512-silu-adamw-cos
runs: []
queue: queue/q006-modern-screen.yaml
sources: [reproduction-stopped-before-lr-anneal-falls-short]
tags: [modern, screening, training-length]
date: '2026-12-13'
---

## Hypothesis and prediction
The DN gained +0.0177 val AUC from training on to its annealed state (E003), so length matters for this data under
SGD (lesson `reproduction-stopped-before-lr-anneal-falls-short`). E006 sees each training row 40 times; the DN
under the 2014 rule saw each 843-893 times. With the cosine schedule stretched over 120 epochs, the run still
anneals at its end, so the comparison isolates the budget.

Prediction: 120 epochs beat 40 by more than 0.002.

Decision rule: supported if the 2-seed mean val AUC exceeds E006's by more than 0.002 and both seeds exceed both of
E006's; refuted if the mean gain is below 0.0005; inconclusive otherwise. Report the cost (3 times E006's).

Metric and fidelity, common to the modern screen (E006-E010), fixed 2026-12-13 before any of its runs: the val AUC
of the final weights at the end of the cosine schedule (`train.select: final`, no selection over epochs), on the
full protocol data (train rows [0, 10M), the full 500k validation split), seeds 1 and 2 in every arm (the task's
minimum for a comparison). Screening: no test evaluation, and no claim against the paper from it; a winner is
confirmed with more seeds first. Why full data and not the 2.6M-row screen: at batch 1024 a 40-epoch run of 5x512
costs about 20 minutes (synthetic timing, 2026-12-13), and the 2.6M-row screen of `configs/screen/` keeps the
paper's slow schedule, which at 200 epochs ranks models before their learning rate has annealed (lesson
`reproduction-stopped-before-lr-anneal-falls-short`).

## Setup
- Config `configs/modern/mlp_adamw_120ep.yaml`: E006 with `train.max_epochs` 120 and the cosine schedule over all
  120 epochs (1 warm-up epoch, as in E006), no early stop; seeds 1-2, queue `queue/q006-modern-screen.yaml`.
- Runs `modern-mlp-adamw-120ep/6f10c8bd25-s1`, `-s2`; about 57 min per seed (3.0 times E006). At the end of
  epoch 40 the learning rate is still 0.76 times its peak (`tests/test_configs.py`). Reading: as E006, Setup.

## Results
<!-- Paste `labmind compare` output: effect size with uncertainty, cost. -->

## Analysis
<!-- Why it worked or failed; anomalies; whether the decision rule was met. -->

## Follow-ups

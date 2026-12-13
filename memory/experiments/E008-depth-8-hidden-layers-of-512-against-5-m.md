---
type: experiment
id: E008-depth-8-hidden-layers-of-512-against-5-m
title: 'Depth: 8 hidden layers of 512 against 5 (modern MLP, lr 2e-3, 40 epochs)'
status: queued
result: pending
hypothesis: Going from 5 to 8 hidden layers of 512 raises the 2-seed mean val AUC
  of the modern MLP by more than 0.002
stage: screening
baseline: E006-modern-mlp-baseline-5x512-silu-adamw-cos
runs: []
queue: queue/q006-modern-screen.yaml
sources: ['arxiv:1402.4735']
tags: [modern, screening, depth]
date: '2026-12-13'
---

## Hypothesis and prediction
In the paper, depth mattered more than width: shallow networks stayed near 0.841 from 1,000 to 10,000 hidden
units, while DNs of 3, 4, 5 and 6 layers (2 to 5 hidden layers of 300) gave 0.850, 0.872, 0.885 and 0.893
(Suppl. Table 3; card
`arxiv:1402.4735`, Claims and Published results). This arm asks whether depth still pays under modern training.

Prediction: 8 hidden layers of 512 beat 5 by more than 0.002.

Decision rule: supported if the 2-seed mean val AUC exceeds E006's by more than 0.002 and both seeds exceed both of
E006's; refuted if the mean gain is below 0.0005; inconclusive otherwise. Report the cost beside the gain (8x512 has
1,853,953 parameters, about 1.7 times E006's time per epoch in the synthetic timing).

Metric and fidelity, common to the modern screen (E006-E010), fixed 2026-12-13 before any of its runs: the val AUC
of the final weights at the end of the cosine schedule (`train.select: final`, no selection over epochs), on the
full protocol data (train rows [0, 10M), the full 500k validation split), seeds 1 and 2 in every arm (the task's
minimum for a comparison). Screening: no test evaluation, and no claim against the paper from it; a winner is
confirmed with more seeds first. Why full data and not the 2.6M-row screen: at batch 1024 a 40-epoch run of 5x512
costs about 20 minutes (synthetic timing, 2026-12-13), and the 2.6M-row screen of `configs/screen/` keeps the
paper's slow schedule, which at 200 epochs ranks models before their learning rate has annealed (lesson
`reproduction-stopped-before-lr-anneal-falls-short`).

## Setup
- Config `configs/modern/mlp_adamw_8x512.yaml`: E006 with `model.widths` of eight 512s, nothing else changed (no
  residual connections or normalization); seeds 1-2, queue `queue/q006-modern-screen.yaml`.
- Runs `modern-mlp-adamw-8x512/313046bbf4-s1`, `-s2`. One full-data epoch took 49.7 s with validation (run
  `calibrate/a3afab5705-s1`), 1.74 times E006's: about 33 min per seed. Reading: as E006, Setup.

## Results
<!-- Paste `labmind compare` output: effect size with uncertainty, cost. -->

## Analysis
<!-- Why it worked or failed; anomalies; whether the decision rule was met. -->

## Follow-ups

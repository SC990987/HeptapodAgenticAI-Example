---
type: experiment
id: E006-modern-mlp-baseline-5x512-silu-adamw-cos
title: 'Modern MLP baseline: 5x512 SiLU, AdamW, cosine schedule, batch 1024, 40 epochs'
status: queued
result: pending
hypothesis: A 5x512 SiLU MLP trained with AdamW (lr 2e-3, weight decay 1e-4), batch
  1024 and a cosine schedule over 40 epochs reaches the validation AUC of the 4-layer
  DN under the 2014 rule (E003, 0.8831 +- 0.0018) in about 20 minutes per seed instead
  of about 12.6 hours
stage: screening
baseline: E003-final-model-paper-protocol-dn-trained-to
runs: []
queue: queue/q006-modern-screen.yaml
sources: ['arxiv:1711.05101', batch-100-sgd-is-overhead-bound-on-apple-m5]
tags: [modern, screening, objective-2]
date: '2026-12-13'
---

## Hypothesis and prediction
The paper's DN needs about 12.6 h per seed to anneal under the 2014 rule (E003), because batch-100 SGD is
overhead-bound on this machine (lesson `batch-100-sgd-is-overhead-bound-on-apple-m5`) and its learning rate decays
per step over about 540 epochs. A modern recipe anneals by construction within its budget: AdamW with decoupled
weight decay (card `arxiv:1711.05101`), batch 1024 and a cosine schedule to 1e-5 over 40 epochs, on a wider SiLU
network (5x512, 1,065,985 parameters; `configs/modern/mlp_adamw.yaml`). It is the control of E007-E009.

Prediction: the 2-seed mean val AUC reaches the 4-layer DN under the 2014 rule (E003: 0.8831 ± 0.0018).

Decision rule: "matches the DN on validation" if the 2-seed mean val AUC is at least 0.8813 (E003's mean minus its
seed SD); "below the DN" otherwise. Report the active hours per seed beside E003's.

Metric and fidelity, common to the modern screen (E006-E010), fixed 2026-12-13 before any of its runs: the val AUC
of the final weights at the end of the cosine schedule (`train.select: final`, no selection over epochs), on the
full protocol data (train rows [0, 10M), the full 500k validation split), seeds 1 and 2 in every arm (the task's
minimum for a comparison). Screening: no test evaluation, and no claim against the paper from it; a winner is
confirmed with more seeds first. Why full data and not the 2.6M-row screen: at batch 1024 a 40-epoch run of 5x512
costs about 20 minutes (synthetic timing, 2026-12-13), and the 2.6M-row screen of `configs/screen/` keeps the
paper's slow schedule, which at 200 epochs ranks models before their learning rate has annealed (lesson
`reproduction-stopped-before-lr-anneal-falls-short`).

## Setup
- Config `configs/modern/mlp_adamw.yaml` (5x512 SiLU, torch init, AdamW lr 2e-3, betas 0.9/0.999, weight decay 1e-4
  on weight matrices only, cosine with 1 warm-up epoch to 1e-5, batch 1024, 40 epochs, no early stop), seeds 1-2,
  queue `queue/q006-modern-screen.yaml`.
- Runs `modern-mlp-adamw/2e42d05b76-s1`, `-s2`. One full-data epoch took 28.6 s with validation (run
  `calibrate/1a609792d6-s1`; 359k samples/s in training): about 19 min per seed.
- Reading the results: the registered metric is `eval/val.json` / `summary.final_val_auc` (the final weights),
  not `labmind compare`'s "best" column. A `stop_reason` of "early_stopping" at the last epoch is not an early
  stop: MonitorBased is deferred to `min_epochs`, which equals `max_epochs` here (lesson
  `deferred-early-stopping-countdown-stops-at-min-epochs`).

## Results
<!-- Paste `labmind compare` output: effect size with uncertainty, cost. -->

## Analysis
<!-- Why it worked or failed; anomalies; whether the decision rule was met. -->

## Follow-ups

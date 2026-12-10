---
type: experiment
id: E001-reproduce-table-1-dn-complete-under-both
title: Reproduce Table 1 DN complete under both stopping rules
status: queued
result: pending
hypothesis: Our paper-protocol implementation reproduces Table 1 DN/complete (test
  AUC 0.885 +- 0.002) under at least one of the two stopping rules
baseline: null
runs: []
queue: queue/q003-reproduce-dn-all.yaml
sources: []
tags: [reproduction, baldi2014, stopping-rule]
date: '2026-12-09'
---

## Hypothesis and prediction
Our implementation of the paper protocol (`configs/base.yaml`; protocol table in paper card `arxiv:1402.4735`)
reproduces Table 1, DN with complete features: test AUC 0.885 ± 0.002 (benchmark `higgs_baldi2014:dn_all`),
under at least one of the two stopping rules found in the paper's sources.

Prediction: the 200-epoch model reaches val AUC of about 0.88-0.89. The released script's rule may trigger long
before epoch 200, because `valid_objective` includes the growing L2 term (run:calibrate/3ec2472cc5-s1: the
objective rose at epoch 3 while the validation loss still fell).

Which checkpoint stands for which rule:
- released script, `Or(MonitorBased(N=10), EpochCounter(200))`: `es_trigger` if it triggered before epoch 200,
  otherwise `final`;
- 200 epochs (the paper text's minimum): `final`.

Decision rule, fixed 2026-12-09 before any result:
- **Reproduced:** the 2-seed mean test AUC is within 0.004 of 0.885 (twice the published std) for at least one
  rule. That rule becomes the protocol for every paper-protocol config (dn6_all next).
- **Below** (< 0.881) under both rules: check, in order, the stopping rule, the L2 convention, the momentum form
  and the initialization before testing any new idea.
- **Above** (> 0.889): look for split or protocol mismatches before believing it.

## Setup
- Queue `queue/q003-reproduce-dn-all.yaml`: `configs/baldi2014/dn_all_200.yaml` (4×300 tanh, paper
  initialization, SGD with batch 100, lr 0.05 · 1.0000002^-step, momentum 0.9 → 0.99 over 200 epochs, L2 1e-5;
  exactly 200 epochs, with the released rule's stop recorded with its weights), seeds 1 and 2.
- Full fidelity: train rows [0, 10M), validation [10M, 10.5M). Baseline: the published value (no internal one
  yet).
- Compute: 2 × 2.8 h on the M5 (50 s per epoch, measured in run:calibrate/3ec2472cc5-s1).
- Test evaluation, once per checkpoint, after both seeds finish:
  `python -m higgs.evaluate baldi2014-dn-all-200 --split test --reason "E001: reproduction of Table 1 DN/complete"`,
  plus `--checkpoint es_trigger` for runs that have one.

## Results
Pending (q003 not run yet).

## Analysis

## Follow-ups

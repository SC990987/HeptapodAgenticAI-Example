---
type: agenda
id: agenda
title: higgs agenda
updated: '2026-12-09'
---

## Objective
1. Reproduce Baldi, Sadowski & Whiteson (2014), Table 1, DN with complete features: test AUC 0.885 ± 0.002
   (benchmark `higgs_baldi2014:dn_all`; paper card `arxiv:1402.4735`).
2. Then beat their best network, the 6-layer DN at 0.893 (Suppl. Table 3, `higgs_baldi2014:dn6_all`), with
   selection on validation only and pre-registered test evaluations.

## Current best
None yet: only infrastructure runs.
- run:smoke/6a019940f9-s1: pipeline check (50k rows, 2 epochs), val AUC 0.668.
- run:calibrate/3ec2472cc5-s1: paper protocol for 3 of 200 epochs, val AUC 0.8247 → 0.8357 → 0.8367 at
  201k samples/s (50 s per epoch). Not a candidate.

## In flight
- Experiment `E001-reproduce-table-1-dn-complete-under-both`, `queue/q003-reproduce-dn-all.yaml` (the human
  runs it; ~5.6 h): `configs/baldi2014/dn_all_200.yaml`, seeds 1 and 2, exactly 200 epochs each.
  - Look at: final val AUC per seed; `summary.es_trigger` (epoch and val AUC where the released script's
    early stopping would have stopped); `summary.stop_reason` (`max_epochs` means the objective was still
    improving at 200, so the paper-text rule would have continued); the val-objective curve against the
    val-loss curve (is the L2 term what stops it?).
  - Then, pre-registered: one test evaluation of each seed's final checkpoint, plus `es_trigger` where it
    exists (`python -m higgs.evaluate <run> --split test --reason "q003: reproduction of Table 1 DN/complete"`).
  - Decision rule, written before results: **reproduced** if the 2-seed mean test AUC is within 0.004 of 0.885
    (twice the published spread) for at least one stopping rule; that rule becomes the protocol for every
    paper-protocol config. **Below** (< 0.881) under both rules: check, in order, the stopping rule, the L2
    convention, the momentum form and the initialization before any new idea. **Above** (> 0.889): check for
    split or protocol mismatches before believing it.

## Next up
1. Screening baseline `configs/screen/dn_all.yaml` (first 2.6M rows, ≤ 200 epochs at ~13 s, ≤ 45 min): the
   reference every screened idea is ranked against. Can run alongside the analysis of q003.
2. Modern recipe `configs/modern/mlp_adamw.yaml` (5×512 SiLU, AdamW, cosine, batch 1024, 40 epochs).
   Hypothesis: modern optimization matches the paper's DN at a fraction of the cost. Cost unmeasured at this
   width (batch 1024 runs ~6x faster per sample than batch 100 for 4×300); calibrate with 1 epoch first.
3. `configs/baldi2014/dn6_all.yaml` (5 hidden layers, Suppl. Table 3: 0.893), using the stopping rule that q003
   validates: the number to beat, on our own hardware and seeds.
4. Screening sweeps: dropout (the released code has dropout variants), width (300 → 512, 1024), depth (4 → 6,
   8), normalization and residual connections, learning-rate schedule and batch size with retuned learning
   rate.
5. Ensembles of seeds and architectures (`labmind ensemble` on stored validation scores): cheap once several
   runs exist.
6. Literature: papers citing 1402.4735 that report HIGGS (UCI) results above 0.893 and the techniques behind
   them (`labmind lit citations 1402.4735 --query "HIGGS AUC"`), each read into a paper card before it shapes
   an experiment.

## Open questions
1. **Stopping rule.** Released script: ≤ 200 epochs with `MonitorBased(valid_objective, prop_decrease=1e-5,
   N=10)` from the start. Paper text: ≥ 200 epochs ("200-1000"). `valid_objective` includes the L2 term, which
   grows: in the calibration run the objective rose at epoch 3 while the validation loss still fell. q003
   answers both rules.
2. **Discovery significance.** Ours (Asimov Z, 5% relative background uncertainty, ≥ 100 simulated background
   events) gives 4.86σ at val AUC 0.837, more than the paper's 3.7σ at 0.816 (NN) and close to its 5.0σ at
   0.885 (DN). Simple variants fit neither point. Do not compare σ values until the paper's definition is
   reconstructed (note in `benchmarks/higgs_baldi2014_significance.yaml`).
3. **Suppl. Table 3** (6-layer DN 0.893 etc.) gives no spread or run count: single run, mean or best of 5?
   Treat 0.893 as a point target; a claim to beat it needs a margin larger than our seed-to-seed spread.
4. Which 2.6M / 100k rows the authors tuned on (we use the first 2.6M training rows and the full validation
   split).

## Decision log
- 2026-12-09: Splits follow the UCI convention and the authors' code: train [0, 10M), val [10M, 10.5M), test
  [10.5M, 11M). The course notebook's split is available (`data.protocol: hackathon`) but not comparable.
- 2026-12-09: Model selection on validation only; test evaluations only through `python -m higgs.evaluate
  --reason`, recorded in the test ledger.
- 2026-12-09: Calibrated the paper protocol on this M5 (run:calibrate/3ec2472cc5-s1): 201k samples/s, 50 s per
  10M-row epoch, 2.8 h per 200-epoch seed. Full-protocol runs go to the human's queue.
- 2026-12-09: q003 uses `dn_all_200.yaml` (exactly 200 epochs, released-rule stop recorded with its weights)
  instead of `dn_all_released.yaml`, because the L2 term in the monitored objective may stop the released rule
  early and waste the night; one run answers both stopping rules.
- 2026-12-09: Screening protocol = first 2.6M training rows + full 500k validation split (`configs/screen/`):
  ranks ideas cheaply; winners are confirmed on the full protocol.
- 2026-12-09: Discovery significance stays a secondary metric, not compared with the paper, until its
  definition is reconstructed.

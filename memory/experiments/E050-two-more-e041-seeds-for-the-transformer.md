---
type: experiment
id: E050-two-more-e041-seeds-for-the-transformer
title: Two more E041 seeds for the transformer ensemble
status: queued
result: pending
hypothesis: 'Averaging five E041 seeds instead of three raises the transformer ensemble''s
  val AUC: the mean probability of E041''s seeds 1-5 at their kept 1-epoch EMA (T5)
  exceeds T, the mean of seeds 1-3 (0.910938), by more than twice the paired DeLong
  SE; predicted +0.0002 to +0.0005'
stage: screening
baseline: E045-final-ensemble-q018-s-transformer-seeds
runs: []
queue: queue/q020-e049-capacity-e050-seeds.yaml
sources: [E045-final-ensemble-q018-s-transformer-seeds, E041-object-transformer-with-part-pair-featur,
  E031-five-seed-validation-ensemble-of-e028-a]
tags: [ensemble, seeds, objformer, final-model, objective-3]
date: '2026-12-20'
---

## Hypothesis and prediction
Written 2026-12-20 between about 07:53 and 08:00 CST (file times), before any run of this record, while q007's seed 5
trained. The times first written here (08:40-09:30) ran ahead of the clock and were corrected at 08:43, before any
commit.

E045's final model T averages E041's three seeds and reads 0.910938 on validation, +0.001954 over its mean member
(E045, Results; lesson `on-higgs-a-small-transformer-over-the-six-reconstructed-obje`). E028's five MLP seeds gained
+0.0015, +0.0020 and +0.0022 over the mean member with 2, 3 and 4 seeds and +0.00237 with five (E031). Under the fit
AUC(k) = A - B/k through E041's one- and three-seed values (A 0.911915, B 0.002931), five seeds would read about 0.91133,
+0.0004 over T; the two new seeds' own levels (E041's seed SD 0.000183) move that by about 0.0001.

Prediction: T5 - T between +0.0002 and +0.0005.

Rule. T5 = the mean probability of E041's seeds 1-5, each at `ema1_best`, on all 500,000 validation rows; T as in E045
(seeds 1-3). Gain = AUC(T5) - AUC(T), with the paired DeLong SE on the same rows. Before the rule is read, each new run
passes the checks of E049's rule (CPU readout of `ema1_best.pt` within 1e-6 of summary.json, its stored epoch equal to
summary.json `ema.best.ema1.epoch`, no iCloud copy in `checkpoints/`; I009).
1. Gain > twice its SE: supported. Gain <= 0: refuted. Otherwise inconclusive.
2. Reported, no decision attached: each new seed's kept EMA-1 val AUC beside seeds 1-3 (E041's seed SD over five seeds);
   E041's k-seed ensembles for k = 1-5 (each the mean val AUC over all k-subsets of the five seeds) and the fit AUC(k) =
   A - B/k, which E049's rule 3 uses; T5 over E033's eight copies is not computed here.
3. T5 does not become a final model through this record. The next final model's registration lists its candidates (T,
   T over the eight copies, T5, T5 over the eight copies, and any E049 arm adopted under its rule 3) and is written
   before any of their validation values beyond this record's is read; one registered test evaluation of the chosen
   model follows.

No test evaluation in this record.

Amendment, 2026-12-20 08:43 CST, before any run: if seed 4 or 5 fails a check, diverges or does not finish, E050 is
not read (the readout reports why), the k-seed table uses the seeds that passed, and E049 uses seeds 1-3.

## Setup
- Config `configs/modern/e041_objformer_pairs.yaml` [da6f2828b5], unchanged: seeds 4 and 5 (run ids
  `e041-objformer-pairs/da6f2828b5-s4` and `-s5`), 40 epochs, as seeds 1-3 in q018.
- Code: seeds 1-3 ran from commit 3f3e5ff (runs.jsonl). Since then `src/` changed only in `higgs/evaluate.py`
  (`evaluate_run` and the command line, for `--symmetry-copies`, 2a024f0); training imports from it only
  `_EMA_CHECKPOINT` and `checkpoint_file` (through `higgs.distill`) and calls `evaluate_run` only under
  `train.final_test`, which E041 does not set (`src/higgs/train.py`, l.1142-1145). Seeds 4 and 5 therefore train
  under seeds 1-3's code path; each run's git commit and `code.diff` record it.
- Cost: E041's 7,184-7,752 s per seed, about 4.0-4.3 h for both, alone on the GPU.
- Queue q020, entries 2 and 3, after E049's two arms. Readout: `analysis/q020_readout.py`, written and checked on fake
  numbers before any q020 run.

## Results
<!-- Paste `labmind compare` output: effect size with uncertainty, cost. -->

## Analysis
<!-- Why it worked or failed; anomalies; whether the decision rule was met. -->

## Follow-ups

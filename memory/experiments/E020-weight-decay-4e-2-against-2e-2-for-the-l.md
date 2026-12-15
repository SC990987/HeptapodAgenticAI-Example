---
type: experiment
id: E020-weight-decay-4e-2-against-2e-2-for-the-l
title: Weight decay 4e-2 against 2e-2 for the lr 4e-3 modern MLP at 40 epochs
status: queued
result: pending
hypothesis: Weight decay 4e-2 (an AdamW timescale of 0.64 epochs at the peak lr) lowers
  the final-weights val BCE of the lr 4e-3 modern MLP below E014's by more than twice
  E014's seed SD in the 3-seed mean and in all 3 seed pairs, without lowering the
  mean val AUC by more than one E014 seed SD
stage: confirmation
baseline: E014-weight-decay-2e-2-against-1e-4-for-the-l
runs: []
queue: queue/q010-i002-confirm.yaml
sources: ['arxiv:2405.13698', I002-modern-mlp-peaks-early-then-memorizes]
tags: [modern, confirmation, I002, weight-decay]
date: '2026-12-14'
---

## Hypothesis and prediction
The screen's decay series did not bracket the optimum. For weight decay 1e-4, 1e-3, 1e-2 and 2e-2 the final-weights
val BCE was 0.46016, 0.44990, 0.43990 and 0.42623 and the val AUC 0.87137, 0.87347, 0.87847 and 0.88374 (I002 screen
readout, 2026-12-14). Weight decay 4e-2 halves the AdamW timescale tau_epoch = 1/(lr x wd x 9,765 steps) to 0.64
epochs at the peak lr (1.28 at the mean lr of the cosine schedule), below the one-epoch end of the range
arxiv:2405.13698 observed to be optimal for multi-epoch training (card, l.984).

Prediction: no further gain (refuted or inconclusive), which places the optimum between 1e-2 and 4e-2; a pass leaves
the bracket open.

Decision rule: the screen's common rule (E011) with E014 as the comparator, on the same seeds. E014's values come from
its `eval/val.json` (I002 screen readout of 2026-12-14): val BCE 0.42623 ± 0.00081, val AUC 0.88374 ± 0.00038
(sample SD, ddof 1). Supported if the 3-seed mean final-weights val BCE is below E014's by more than twice E014's val
BCE seed SD (below 0.42461), lower than E014's in all 3 seed pairs, and the mean val AUC is no lower than E014's mean
minus one E014 val AUC seed SD (0.88336); refuted if the mean val BCE is not below E014's; inconclusive otherwise. A
run whose final weights give one score for every validation row (val AUC 0.5000) gives its arm no verdict. Choice of
the final configuration: as E019.

Metric, fidelity and readout: as E011 (final weights after 40 epochs, full protocol data, seeds 1-3 paired with
E014's). No test evaluation.

## Setup
- Config `configs/modern/i002_wd4e-2.yaml`: `i002_control.yaml` with `optim.weight_decay: 4.0e-2`, nothing else
  changed (as `i002_wd2e-2.yaml`); seeds 1-3; queue `queue/q010-i002-confirm.yaml`. About 25-30 min per seed alone
  (E014's runs).
- Queued 2026-12-14 in q010 (entries 0, 3, 6, first at each seed): runs `i002-wd4e-2/c7116377e7-s1`, `-s2`, `-s3`,
  about 27 min each alone (25-30). Against `i002_control.yaml`, and against E014's `i002_wd2e-2.yaml`, only
  `experiment.name` and `optim.weight_decay` differ (`tests/test_configs.py`). Readout: as E019
  (`analysis/i002_confirm_readout.py`).
- CPU smoke check, 2026-12-14 (5 epochs on the first 51,200 training and 20,000 validation rows, 3 threads, in a
  scratch project outside `runs/`): completed; AdamW's weight-matrix group (the 6 weight matrices) carries
  weight_decay 4e-2, the biases 0. About 93,000 samples/s on the CPU, peak memory footprint 0.46 GB.

## Results
<!-- Paste `labmind compare` output: effect size with uncertainty, cost. -->

## Analysis
<!-- Why it worked or failed; anomalies; whether the decision rule was met. -->

## Follow-ups

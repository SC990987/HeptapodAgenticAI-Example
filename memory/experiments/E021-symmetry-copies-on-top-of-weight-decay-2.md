---
type: experiment
id: E021-symmetry-copies-on-top-of-weight-decay-2
title: Symmetry copies on top of weight decay 2e-2 for the lr 4e-3 modern MLP at 40
  epochs
status: queued
result: pending
hypothesis: Training on random symmetry copies together with weight decay 2e-2 lowers
  the final-weights val BCE of the lr 4e-3 modern MLP below E014's (decay 2e-2 alone)
  by more than twice E014's seed SD in the 3-seed mean and in all 3 seed pairs, without
  lowering the mean val AUC by more than one E014 seed SD
stage: confirmation
baseline: E014-weight-decay-2e-2-against-1e-4-for-the-l
runs: []
queue: queue/q010-i002-confirm.yaml
sources: ['arxiv:2002.01427', 'arxiv:1907.10905', I002-modern-mlp-peaks-early-then-memorizes]
tags: [modern, confirmation, I002, weight-decay, augmentation, symmetry]
date: '2026-12-14'
---

## Hypothesis and prediction
Weight decay 2e-2 (E014) and symmetry copies (E017) both pass the screen and act on different things. E014 acts on
the weights: its fixed-weight training BCE is 0.400 against the control's 0.407, while its gap halves (0.026 against
0.053). E017 acts on the data: trained on one of the 8 symmetry copies of each event per epoch, it fits the training
rows less (training BCE 0.417) and has a gap of 0.021 (I002 screen readout). If the two effects add, the
combination's final-weights val BCE falls below E014's. Against it: a score ensemble of an E014 network with an E017
network gains less over E014 alone than an ensemble of two E014 seeds (val AUC 0.88510-0.88589 against
0.88750-0.88813, `analysis/i002_screen_diagnosis.py`), so the two arms' predictions are no more complementary than
two seeds'. That bears on their predictions, not on training with both.

Prediction: a gain smaller than either fix's own gain in the screen.

Decision rule: as E020, with E014 as the comparator on the same seeds. Choice of the final configuration: as E019.

Metric, fidelity and readout: as E011 (final weights after 40 epochs, full protocol data, seeds 1-3 paired with
E014's). No test evaluation.

## Setup
- Config `configs/modern/i002_wd2e-2_symmetry.yaml`: `i002_wd2e-2.yaml` (E014) with `train.augment.symmetry: true`
  (E017's switch), nothing else changed; seeds 1-3; queue `queue/q010-i002-confirm.yaml`.
- E014's runs are the comparator: same seeds and fidelity, and the same code path (training with the augmentation off
  is unchanged since commit 6118f60, under which E014 ran). Symmetry copies cost no measurable time on the GPU (q009
  check), so about 25-30 min per seed alone.
- Queued 2026-12-14 in q010 (entries 1, 4, 7, second at each seed): runs `i002-wd2e-2-symmetry/5d777b19e9-s1`,
  `-s2`, `-s3`, about 27 min each alone (25-30). Against `i002_wd2e-2.yaml` only `experiment.name` and
  `train.augment.symmetry` differ, and against E017's `i002_symmetry.yaml` only `experiment.name` and
  `optim.weight_decay` (`tests/test_configs.py`). Readout: as E019 (`analysis/i002_confirm_readout.py`).
- CPU smoke check, 2026-12-14 (5 epochs on the first 51,200 training and 20,000 validation rows, 3 threads, in a
  scratch project outside `runs/`): completed; the run printed `[higgs] train.augment: symmetry copies (8 elements;
  azimuthal half-periods 1.7413455-1.7435225)` and logged its `augment` event, and AdamW's weight-matrix group carries
  weight_decay 2e-2, the biases 0. About 89,000 samples/s on the CPU, peak memory footprint 0.46 GB.

## Results
<!-- Paste `labmind compare` output: effect size with uncertainty, cost. -->

## Analysis
<!-- Why it worked or failed; anomalies; whether the decision rule was met. -->

## Follow-ups

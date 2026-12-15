---
type: experiment
id: E019-weight-decay-2e-2-at-120-epochs-the-regi
title: 'Weight decay 2e-2 at 120 epochs: the registered rerun of the I002 decay candidate'
status: queued
result: pending
hypothesis: 'If weight decay 2e-2 removes the memorization of the lr 4e-3 modern MLP
  instead of delaying it, a 120-epoch cosine run of E014''s configuration shows no
  post-peak decline at its final weights: in every seed the final-weights val BCE
  is within 0.002 of the run''s lowest val BCE and the val AUC within 0.0005 of its
  peak'
stage: confirmation
baseline: E014-weight-decay-2e-2-against-1e-4-for-the-l
runs: []
queue: queue/q010-i002-confirm.yaml
sources: ['arxiv:2509.14786', 'arxiv:2405.13698', I002-modern-mlp-peaks-early-then-memorizes]
tags: [modern, confirmation, I002, weight-decay, training-length]
date: '2026-12-14'
---

## Hypothesis and prediction
E014 (weight decay 2e-2, 40 epochs) passed the I002 screen's rule with the largest gain: final-weights val BCE
0.42623 ± 0.00081 against the control's 0.46016 ± 0.00638, val AUC 0.88374 ± 0.00038 against 0.87137 ± 0.00037
(I002 screen readout, 2026-12-14). Within its 40 epochs it shows no decline (peak at epochs 38-39, within 0.0001 AUC
of its final weights), but over epochs 30-40 its training BCE fell by 0.021-0.022 while its val BCE fell by
0.003-0.005, so its train-val gap grew by 0.017-0.019, as fast as the control's (`analysis/i002_screen_diagnosis.py`),
and after epoch 35 the learning rate is at most 4% of its peak, too small for a decline to show. Stronger decay can
move the overfitting point later instead of removing it (arxiv:2509.14786, l.826); E011 and E014 registered this
rerun before any final model. Over 120 epochs the cosine schedule stays above half its peak learning rate for the
first 60. E009, the lr 2e-3 control with weight decay 1e-4 at 120 epochs, lost 0.0233 and 0.0252 val AUC from its
peak by its final weights (I002, Symptom).

Prediction: none firm. E014's growing gap predicts that the decline returns (refuted); its timescale of 1.3 epochs,
which keeps the weights close to an average of recent updates, predicts that it does not (supported). Under the
normalized rule of arxiv:1711.05101 (l.985) the decay would fall as sqrt(1/T), to about 1.15e-2 at 120 epochs; E019
keeps 2e-2 as registered, a relatively stronger decay than E014's, so a decline that returns despite it is the
stronger evidence for delay.

Decision rule (removal or delay), read from each run's per-epoch 'eval' records in `metrics.jsonl` (epochs 1-120)
and its final weights (`eval/val.json`, epoch 120), the peak being the first epoch with the highest val AUC, as in
the screen readout:
- supported (removal) if in all 3 seeds the final-weights val BCE is within 0.002 of the run's lowest per-epoch val
  BCE and the final-weights val AUC within 0.0005 of the run's peak val AUC;
- refuted (delay) if the 3-seed mean of the final-weights val BCE minus the run's lowest val BCE exceeds 0.005, or
  the 3-seed mean of the peak val AUC minus the final-weights val AUC exceeds 0.001;
- inconclusive otherwise.
A run whose final weights give one score for every validation row (val AUC 0.5000) gives its arm no verdict (rigor
review of the screen, 2026-12-14). The bounds are about five times E014's own residuals at 40 epochs (0.00032-0.00044
in BCE, 0.00008-0.00010 in AUC) and below the control's decline at lr 4e-3 (0.009-0.021 in BCE, 0.0011-0.0012 in AUC).

Choice of the final configuration (I002 step 5), common to E019, E020 and E021 and fixed before their runs: among
E014, E019, E020 and E021, leaving out arms with no verdict, the arm with the lowest 3-seed mean final-weights val BCE
whose mean val AUC is no lower than E014's mean minus one E014 val AUC seed SD (0.88336). An arm within twice E014's
val BCE seed SD (0.00162) of the lowest is tied with it, and a tie goes to the cheaper arm (40 epochs before 120,
one switch before two); a tie between E014 and E020, which cost the same, goes to E014, the comparator. The final
model trains that configuration with fresh seeds.

Reported alongside, not decisive: the per-epoch curves, the fixed-weight gap of the final weights (500k training rows
drawn with seed 20261213, eval mode), the isotonic-recalibrated val BCE and the EMA readouts at the stop, as in the
screen. No test evaluation.

## Setup
- Config `configs/modern/i002_wd2e-2_120ep.yaml`: `i002_wd2e-2.yaml` (E014) with `train.max_epochs: 120` and
  `train.early_stopping.min_epochs: 120` (as E009's `mlp_adamw_120ep.yaml`: the cosine schedule spans
  `train.max_epochs`, one warm-up epoch, then down to 1e-5 at the end of epoch 120), nothing else changed; seeds 1-3;
  queue `queue/q010-i002-confirm.yaml`.
- Full protocol data (train rows [0, 10M), the full 500k validation split).
- Cost: E014's runs took 24.6-29.8 min for 40 epochs (`labmind runs`), so about 1.2-1.5 h per seed alone.
- Queued 2026-12-14 in q010 (entries 2, 5, 8, each after E020 and E021 at its seed): runs
  `i002-wd2e-2-120ep/e436bf34ef-s1`, `-s2`, `-s3`, about 80 min each alone (74-89: three times E014's 40-epoch
  times); 6.7 h for the queue (6.2-7.5). Against `i002_wd2e-2.yaml` only `experiment.name`, `train.max_epochs` and
  `train.early_stopping.min_epochs` differ (`tests/test_configs.py`).
- Readout `analysis/i002_confirm_readout.py`, written before any run of q010 and checked on fake run directories
  (`tests/test_i002_confirm_readout.py`): this rule, E020's and E021's, the "no verdict" case, the choice of the final
  configuration with its tie rule, and the items reported alongside; CPU only, 3 threads, no test split. Run on the
  real runs with `--json-only` on 2026-12-14, it reads E014's values as the records state them (0.42623 ± 0.00081,
  0.88374 ± 0.00038; threshold 0.42461, floor 0.88336, tie band 0.00162) and finds E014's runs peaking at epochs 39,
  38, 38, as in E014's record.
- CPU smoke check, 2026-12-14 (first 51,200 training and 20,000 validation rows, 3 threads, in a scratch project
  outside `runs/`; stopped by `runtime.max_hours` after 8 epochs, exit code 3, resumable): the learning rate logged at
  the end of epochs 1-8 equals the cosine over 120 epochs exactly (0.0039662 at epoch 8, against 0.0036929 for a
  40-epoch cosine). On the full data the schedule gives 0.00303 (76% of the peak) at the end of epoch 40, stays above
  half the peak through epoch 60 and reaches 1e-5 at the end of epoch 120 (`higgs.schedules.lr_at`); with
  `min_epochs` = `max_epochs` = 120 nothing stops the run before epoch 120. On the CPU: about 89,000 samples/s,
  peak memory footprint 0.46 GB, `last.pt` (with the EMA state) 25.6 MB, saved in 11-13 ms.

## Results
<!-- Paste `labmind compare` output: effect size with uncertainty, cost. -->

## Analysis
<!-- Why it worked or failed; anomalies; whether the decision rule was met. -->

## Follow-ups

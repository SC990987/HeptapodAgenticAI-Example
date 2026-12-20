---
type: experiment
id: E042-i007-screen-control-e035-s-recipe-with-t
title: 'I007 screen control: E035''s recipe with the AUC without twins logged at every
  readout'
status: abandoned
result: pending
hypothesis: 'Logging the AUC without twins changes nothing in training: the control
  reruns E035, and its logged auc_ema1_nodup at each seed''s kept 1-epoch EMA equals
  an independent CPU readout of the same checkpoint within 1e-5 (expected about 0.89600,
  with a gap to the AUC on all rows of about 0.00068, as E035)'
stage: screening
baseline: E035-i006-screen-control-batchnorm-mlp-weight
runs: []
queue: queue/q017-i007-screen.yaml
sources: [I007-uci-higgs-repeats-background-events-acro, E035-i006-screen-control-batchnorm-mlp-weight]
tags: [I007, screening, control, duplicates]
date: '2026-12-18'
---

## Hypothesis and prediction
Written 2026-12-18, before any code for the screen. The control is the I006 screen's control (E035: I003's final
configuration at 40 epochs, weight decay 2e-2 on all six weight matrices, 1- and 5-epoch weight EMAs read on
validation at every epoch with BatchNorm statistics re-estimated on 262,144 training rows and kept at their best val
AUC) with I007's readouts added. At every validation evaluation, for the live weights and each EMA, the runs log the
AUC on the 477,163 validation rows without a byte-identical training row (`auc_nodup`, `auc_ema1_nodup`,
`auc_ema5_nodup`) and the AUCs on two fixed halves of the validation rows, on all rows and without twins (for E044).
Only runtime keys change, so the training hash stays E035's (92e932d6a4), and the runs are expected to reproduce
E035's per-epoch val AUCs exactly: the project's MPS checks found training bit-identical with runtime switches on
and off within one session (tests/test_ema_keep_best_mps.py, tests/test_weight_decay_groups_mps.py), not yet across
days and code versions, which this control will show. Expected at the
kept 1-epoch EMA, from E035's runs read on the CPU (I007, report section 1): val AUC 0.89668 ± 0.00012, without twins
0.89600 ± 0.00013, gap 0.00068 ± 0.00003.

Metrics. Issue metric `auc_ema1_nodup` at each seed's kept 1-epoch EMA (ema1_best, kept by val AUC on all rows), and
the gap `auc_ema1 - auc_ema1_nodup` there. Primary metric: the kept 1-epoch EMA's val AUC on all rows.

Control rule, written 2026-12-18 before any code for the screen: the screen is informative if, on every seed, the
logged `auc_ema1_nodup` of the kept 1-epoch EMA agrees within 1e-5 with an independent CPU readout of the same
checkpoint (the twin mask of `analysis/i007_duplicates.py` and its own AUC code). Otherwise the logging is wrong, and
no arm is read until it is fixed and the readouts are recomputed. Whether the runs reproduce E035's per-epoch val AUCs
exactly is reported, not part of the rule; if they do not, E043 and E044 are read against this control's own numbers.

## Setup
Config `configs/modern/i007_control.yaml`: `configs/modern/i006_control.yaml` with `experiment.name: i007-control`
and I007's readout keys (runtime keys, not part of the run id). Fidelity: the full protocol data (training rows
[0, 10M), the whole 500k validation split), 40 epochs, cosine over 40 epochs with 1 warm-up epoch (min_lr 1e-5), batch
1,024; 5x512 SiLU MLP with BatchNorm before each SiLU, AdamW lr 4e-3, weight decay 2e-2 on all six weight matrices;
weight EMAs of 1 and 5 epochs. Seeds 1-3. Queue `queue/q017-i007-screen.yaml` with E043 (6 runs, about 31 min each
alone, about 3.1 h); readout `analysis/i007_screen_readout.py`, checked on fake run directories before the runs. No
test evaluation.

Implemented 2026-12-18 (ml-engineer). Run ids `i007-control/92e932d6a4-s1` to `-s3`. The readouts are runtime keys
(`runtime.twin_readouts`, `runtime.ema_keep_best_nodup`), so the training hash is E035's: `labmind compare 92e932d6a4`
pools these runs with every run of that hash (now `i003-wd2e-2-bn` and `i006-control`), and the comparison selects them
by experiment name (`labmind compare i007-control i007-drop-val-twins --also auc_nodup --also auc_ema1_nodup`). Twin
index (`src/higgs/twins.py`, key e71f87dd402a6a7e on the current `data/processed`): 22,837 validation rows with a
training twin (22,373 with one, 464 with two), 477,163 without, 23,276 training rows with a validation twin, no hash
collision; built from the training and validation rows only in 5-7 s on the CPU, and cached in `data/processed/twins/`
by the first run. The readouts cost 0.45 s an epoch on the real validation rows (15 AUCs on the CPU, from the scores the
evaluation already has). CPU smoke runs (300k training rows, 2 epochs, outside `runs/`) wrote every readout,
`ema<k>_best_nodup.pt`, `summary.json` `ema.best_nodup` and `twins`, and `auc_nodup` in `eval/val.json`. The CPU tests
find training bit-identical with the readouts on and off, and `tests/test_i007_readouts_mps.py` checks it on MPS before
the queue.

## Results Abandoned on 2026-12-19, unanalyzed: the user dropped I007 to focus on raising the val AUC. The runs of
q017 (`i007-control/92e932d6a4-s1` to `-s3`, `i007-drop-val-twins/e21f9a8fbb-s1` to `-s3`) completed on 2026-12-19; no
readout was run and no rule applied.

## Analysis
Not analyzed (Results).

## Follow-ups

---
type: experiment
id: E002-train-the-paper-protocol-dn-to-the-publi
title: Train the paper-protocol DN to the published length (authors' 2014 stopping
  rule)
status: queued
result: pending
hypothesis: Continuing each E001 run from epoch 200 under the authors' 2013-2014 pylearn2
  stopping rule (stop on the 200th MonitorBased stop signal on valid_objective, cap
  1000 epochs) raises the 2-seed mean val AUC at the stopping checkpoint to at least
  0.881
stage: screening
baseline: E001-reproduce-table-1-dn-complete-under-both
runs: []
queue: queue/q004-i001-published-length.yaml
sources: ['arxiv:1402.4735', 'arxiv:2310.07831', I001-dn-complete-below-table-1]
tags: [reproduction, baldi2014, stopping-rule, training-length, I001]
date: '2026-12-10'
---

## Hypothesis and prediction
I001's leading candidate is training length. The authors' README states that the published deep networks trained
for about 1000 epochs (card `arxiv:1402.4735`, Ambiguities 2). Their released script's
`Or(MonitorBased(valid_objective, 1e-5, N=10), EpochCounter(200))` under the 2013-2014 pylearn2 stops on the 200th
epoch with a MonitorBased stop signal. E001 stopped at epoch 200, before the schedule anneals: the effective step
lr/(1-mu) is 0.092 there and falls to 0.034 at epoch 250, 0.012 at 300 and 0.0017 at 400, with the lr reaching
its 1e-6 floor near epoch 541. The models were still noisy at epoch 200 (I001, Diagnosis). Annealing a constant
step helps on many problems but not all (arxiv:2310.07831, Table `tab:classical`: none on DLRM).

Prediction: val AUC rises as the step anneals and reaches a two-seed mean of at least 0.881 at the 2014-rule stop.
How much it rises is not known from E001; extrapolations of the noise term alone gave 0.004-0.010 and do not bound
the gain.

Decision rule, fixed 2026-12-10 before any run. Issue metric = primary metric = val AUC (`auc`) at the protocol
checkpoint, the weights at the 2014-rule stop (or at epoch 1000 if the cap comes first). Control: the same seeds'
epoch-200 checkpoints from E001 (val 0.8631 and 0.8669, mean 0.8650 ± 0.0027).
- **Reproduced on validation:** two-seed mean >= 0.881. Go to the final model (I001 step 5: at least 3 seeds and
  a pre-registered test evaluation whose mean must lie within 0.004 of 0.885).
- **Partial:** mean gain over the control > 0.0054 (two seed SDs of E001's final val AUC) but mean < 0.881.
  Training length explains part of the gap; next, the cooldown probe and the remaining candidates (I001).
- **No effect:** mean gain <= 0.0054. Training length does not explain the gap; record it in I001's Diagnosis and
  return to the remaining candidates.
- Secondary readouts, pre-registered, no decision attached: val AUC at the lr floor (about epoch 541), at the
  epoch where the post-April-2015 pylearn2 rule would stop (first stop signal at least 200 epochs after the first
  trigger: no earlier than 267 and 292), and at epoch 1000 if reached; val AUC of weight EMAs with windows of 1, 5
  and 20 epochs (arxiv:2411.18704, arxiv:1803.05407; a diagnostic of iterate noise, not the reproduction); train
  loss against val loss over the long run.
- No test evaluation in this experiment. Model selection on validation only.

## Setup
- Arm: each E001 run continued from its epoch-200 `checkpoints/last.pt` (model, optimizer with momentum buffers,
  RNG, step 20,000,000, epoch 200, MonitorBased state best and countdown -9 / -20, and 30 / 42 stop signals
  reconstructed from the logged val objective) into a new run directory. Same config as E001 otherwise: 4x300
  tanh, paper init, SGD batch 100, lr 0.05 * 1.0000002^-step with floor 1e-6, momentum 0.99, L2 1e-5 (coupled),
  monitored channel `valid_objective`, full fidelity (train [0, 10M), val [10M, 10.5M)). Seeds 1 and 2; the data
  order of each epoch depends only on seed and epoch, so the continuation sees what an uninterrupted run would.
- Control: E001's runs at epoch 200 (no new runs).
- Implementation (2026-12-10): `configs/baldi2014/dn_all_published.yaml` (rule `pylearn2_2014`,
  `max_stop_signals` 200, cap 1000 epochs, EMAs of 1, 5 and 20 epochs, a snapshot every 25 epochs), with
  `train.init_from=runs/baldi2014-dn-all-200/e5ba492053-s{seed}` set by queue `queue/q004-i001-published-length.yaml`.
  Run ids: `baldi2014-dn-all-published/21642f2c1e-s1` and `-s2`, one config hash for both seeds. Code:
  `src/higgs/continuation.py`, `stopping.py` and `ema.py`. Before training, each run checks config compatibility
  and records the sha256 of the source's `last.pt`. It replays the logged val objective (30 and 42 stop signals,
  countdown −9 and −20, first trigger at epochs 67 and 92, equal to the checkpointed state) and checks that the
  restored weights reproduce E001's epoch-200 val AUC (0.863112 and 0.866883, identical on MPS in a read-only
  check). The protocol checkpoint is the final weights at the stop (`eval/val.json`, `summary.final_val_auc`).
  The secondary readouts are logged per epoch (val AUC, `es_countdown`, `es_signals`) and in `summary.stopping`
  (`first_trigger_epoch`, `post2015_stop_epoch`, `post2015`, with weights in `checkpoints/post2015.pt`). EMA
  readouts are `auc_ema<k>`/`loss_ema<k>` every 5 epochs, at this run's new bests and at the stop, plus
  `eval/val@ema<k>.json`, `checkpoints/ema<k>.pt`.
- Compute: 158-800 more epochs per seed at about 50.5 s each (E001: 49.6 s per epoch; the EMA updates cost
  0.3-1.5% in a step benchmark, the EMA evaluations about 0.75 s every 5 epochs). That is 2.2-11.2 h per seed and
  4.6-22.5 h for both seeds one after the other. Two concurrent MPS processes measured 186.5k samples/s each
  (373k in aggregate, against 201.7k alone, over 41 s): run in parallel, both seeds take at most about 12 h.
  Disk: about 230 MB per seed (33 snapshots of 6.7 MB).

## Results

## Analysis

## Follow-ups

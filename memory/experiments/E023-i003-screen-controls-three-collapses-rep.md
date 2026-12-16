---
type: experiment
id: E023-i003-screen-controls-three-collapses-rep
title: 'I003 screen controls: three collapses replayed with step-level diagnostics,
  and a third depth-8 seed'
status: queued
result: pending
hypothesis: 'Training is deterministic on this machine: replays of three collapses
  (E015 s2, E020 s3, E022 s7) under the current code, with step-level diagnostics
  on, reproduce every training record and validation evaluation of the original runs,
  so the existing runs serve as the controls of the I003 screen; the step-level logs
  show whether a spike of AdamW''s per-tensor update RMS precedes each collapse, which
  decides whether update clipping, Adam''s epsilon and gradient clipping (I003 ranks
  4-6) are screened next'
stage: screening
baseline: null
runs: []
queue: queue/q012-i003-screen.yaml
sources: ['arxiv:2304.13013', I003-deep-modern-mlp-collapses-to-constant]
tags: [modern, screening, I003, determinism, diagnostics]
date: '2026-12-15'
---

## Hypothesis and prediction
I003's screen (E023-E027, fix study step 3) compares each fix with the existing runs of the configuration it
changes, without rerunning them. On this machine a configuration and a seed give the same training run bit for bit:
E011 s1-2 repeat E007's lr-4e-3 runs in all 160 training records and 40 validation evaluations (I003, Symptom). The
arms of one seed also share the initialization of the linear layers (`torch.manual_seed(seed)` before the model is
built, `src/higgs/train.py` l.248; LayerNorm and BatchNorm start at gain 1 and shift 0 and draw no random numbers)
and the order of the training rows (a permutation per epoch seeded with seed × 1,000,003 + epoch, l.370). The
training code has changed since the controls ran: cut-out and symmetry copies behind `train.augment` (6118f60, off
by default) and the EMA kept at its best readout behind `runtime.ema_keep_best` (ded6c91); the screen adds the
issue metric to every validation record and step-level diagnostics behind a runtime switch.

This record holds the checks of the controls and the screen's diagnostic runs, all with step-level diagnostics on
(`runtime.diagnostics`, excluded from the run id) and a new `experiment.name`, so each run gets its own folder with
the training hash of the run it repeats:
- three replays of collapses: E015 s2 (dropout 0.1; val AUC 0.5 from epoch 5, never recovered, auc_fall_max 0.3433;
  bed A's control), E020 s3 (weight decay 4e-2; val AUC below 0.6 at epochs 5-9 and 12, lowest 0.47009, recovered to
  0.87286 with no dead unit at the end; auc_fall_max 0.3709; bed C's control) and E022 s7 (I002's final
  configuration, weight decay 2e-2 over 120 epochs; val AUC 0.7756 after epoch 40 and 0.5046 after epoch 41, a rise
  of +0.2319 in the running training BCE within the 1,765 steps that end epoch 40, which the 2,000-step log does not
  cover);
- a third seed of E008's configuration (8x512, lr 2e-3, weight decay 1e-4; E008 ran seeds 1-2, both collapsed), the
  third control seed of bed B.

The diagnostics, every 25 steps (one window): the mean and the largest batch loss of the window, for every
parameter tensor the largest gradient norm and the largest update RMS of the window, and, for each step of the
window in order, the batch loss and every parameter tensor's update RMS, where the update RMS of a
tensor is sqrt(mean(g² / max(v̂, ε²))) over its entries, g the step's gradient and v̂ AdamW's bias-corrected second
moment after the step (StableAdamW's measure with its division guard, arxiv:2304.13013, Algorithm `alg:adamw`
l.658 and App. "Implementation considerations" l.1202-1204). Every 250 steps, on the first 20,000 validation rows
in evaluation mode: per hidden layer the share of dead units (largest pre-activation below −10, as in I003), the
share of units whose largest pre-activation is below 0, the median pre-activation and the median bias with the share
of biases below −10; per weight matrix the share of entries with sqrt(v̂) below 1e-8; and the standard deviation of
the output logit (0 for a constant output).

Prediction: each replay reproduces its original's training records and validation evaluations exactly. In
arxiv:2304.13013, 28 of 30 loss spikes followed a spike of the patch-embedding layer's update RMS
(`visual.conv1.weight`, l.693) by 1-8 iterations (l.707), with an RMS spike defined as RMS ≥ 2.3 (l.1160), and "the
same predictive relationship does not exist for the RMS in other transformer layers" (l.708). Whether anything like
it holds here, and in which layer, is open (I003, Candidate fixes, ranks 4-6). Rule 2 counts a spike in any weight
matrix, because per-tensor update clipping would act on whichever tensor spikes; rule 3 reports the first hidden layer,
the input layer as the patch embedding is in a vision transformer, on its own.

Decision rules, fixed before the runs (rule 2 and rule 3 revised on 2026-12-15, before any run; the revision
note follows the rules):
1. Controls. If every training record (loss) and every validation evaluation (val loss, val AUC, objective, and the
   EMA readouts where the original logged them) of each of the three replays equals its original's exactly, the
   existing runs are the screen's controls: E015 s1-3 (bed A), E020 s1-3 (bed C), E014 s1-3 (bed D), and E008 s1-2
   with this record's seed 3 (bed B). If any value differs, E024-E027 are compared with controls rerun under the
   current code, in a follow-up queue, before any of their rules is applied.
2. Ranks 4-6 of I003, read at the resolution of single steps. In each replayed collapse:
   - The first event is the earlier of two steps: the last step of the first training record after epoch 1 whose
     running BCE is at least 0.68, and the last step of the first epoch after epoch 1 whose val AUC is below 0.6.
   - The onset group is the first run of 4 consecutive windows (100 steps), after epoch 1 and within the 20,000 steps
     that end at the first event, of which at least 2 have a mean batch loss more than 3.2 standard deviations above
     the mean of the 400 window means (10,000 steps) before them. The onset window is the first such window of the
     group. A collapse without an onset group does not count.
   - The onset step is the first step, from the first step of the window before the onset window to the last step
     of the onset window, whose batch loss exceeds the mean of the 10,000 batch losses before it by more than 3.2 of
     their standard deviations and is followed by at least one more such step within the next 9 steps. If no step
     qualifies, the onset step is the onset window's first step, and the record says so.
   - A precursor is a step 1 to 8 steps before the onset step at which some weight matrix's update RMS is at least
     2.3. The update of a step changes the loss from the next step on, so an RMS spike at the onset step itself or
     later does not count: it can be a consequence of the loss rise.
   - The chance rate p of a collapse is the share of steps s, from the ninth step of epoch 2 to 1,000 steps before
     the onset step, for which some weight matrix's update RMS reaches 2.3 at one of the steps s − 8 to s − 1. A
     collapse counts if p is below 0.1.

   Update clipping, a larger ε and gradient-norm clipping go to a follow-up screen if at least 2 replayed collapses
   count and at least 2 of the counted collapses show a precursor. Otherwise they stay set aside; if fewer than 2
   collapses count, the record says that the replays could not test the rule. If the update RMS bore no relation to
   the onset, the rule would be met by chance with probability at most 0.028 (3p²(1 − p) + p³ at p = 0.1 with three
   counted collapses; 0.01 with two). The thresholds 2.3 and 3.2, the requirement of "multiple deviations in an
   interval of 10" (read here as a second deviation within the 9 steps after the first) and the lead of 1-8 steps are
   those of arxiv:2304.13013 (l.1160-1163, l.707). The paper applies 3.2 to each step's loss, as the onset step does;
   the onset group applies it to 25-step means. The paper also merges RMS spikes within 10 iterations and dates each
   from its first step (l.1162), whereas a precursor here is any step at 2.3 or more among the 8 before the onset,
   which is looser; the chance rate p uses the same definition, so the bound on chance holds for it. The 10,000-step
   running window, the 100-step group, the 20,000-step look-back and the bound 0.1 on p are ours. The depth-8 seed 3,
   if it collapses, is reported the same way but does not count toward this rule.
3. Descriptive, no decision: per hidden layer, the first probe at which the dead share reaches 50% and 99%, and the
   order in which the layers die, against the onset step and the RMS spikes; which weight matrix spikes first, and
   the lead of the last RMS spike before the onset step; rule 2 recomputed with the first hidden layer's RMS alone,
   and with every parameter tensor, biases included; and a slower precursor: for each weight matrix, whether its
   largest update RMS in the 1,000 steps before the onset step is at least 2.3 and above each of its 1,000-step block
   maxima from the start of epoch 2 to the block before, with m/(n + 1) as the chance bound for m weight matrices and
   n blocks.

Revision of rules 2 and 3 (2026-12-15, before any run). The first version of rule 2 took as the onset the first
single window after epoch 1 whose mean batch loss crossed the 3.2-SD bar, counted an RMS spike in any of the 40
windows before it, and required the run's windows with an RMS spike from epoch 2 on to number fewer than 0.2 per
1,000 steps. The ML engineer's checks showed that this could not work. In a 6,000-step CPU smoke run, some weight
matrix reached 2.3 in 3, 1, 1 and 1 windows per 1,000 steps late in training (Setup), so the chance condition would
fail whatever preceded a collapse. A normal window mean crosses a 3.2-SD bar with probability 0.00069, about 11 times
in the 15,600 windows of a 40-epoch run, so the first crossing can precede the collapse by epochs. A 25-step window
can also neither place an RMS spike 1-8 steps before the loss rises nor separate a precursor from the rise of the
update RMS that a jump in the loss itself causes in the same window. The windows therefore now also record each
step's batch loss and update RMS, the onset is tied to the collapse, and the chance rate is that of the 8-step lead.

## Setup
- Configurations. Each extends the configuration whose runs it repeats and sets only `experiment.name` and three
  runtime keys (`diagnostics: true`, `diag_window_steps: 25`, `diag_probe_every_steps: 250`), none of which enters the
  config hash, so each run keeps its original's training hash in its own folder (`tests/test_configs.py`):
  `configs/modern/i003_replay_dropout01.yaml` (E015's `i002_dropout0.1.yaml`; run `i003-replay-dropout01/8ee4930a6d-s2`),
  `i003_replay_wd4e-2.yaml` (E020's `i002_wd4e-2.yaml`; `i003-replay-wd4e-2/c7116377e7-s3`), `i003_replay_final.yaml`
  (E022's `i002_final.yaml`, with its EMA readout at every epoch and the kept EMA bests; `i003-replay-final/e436bf34ef-s7`)
  and `i003_control_8x512.yaml` (E008's `mlp_adamw_8x512.yaml`; `i003-control-8x512/313046bbf4-s3`). Full protocol
  data; the seed of the run repeated, seed 3 for depth 8.
- Queue `queue/q012-i003-screen.yaml`, entries 1 (E020 s3 replay), 20 (E015 s2 replay), 30 (depth-8 seed 3) and 34
  (E022 s7 replay): about 31, 34, 43 and 98 min alone on the GPU, the originals' active time plus 25% for the
  diagnostics (30% at depth 8), not measured on the GPU. The whole queue: 34 runs, about 19.3 h (17-22 h).
- Code (uncommitted at registration; `src/higgs/train.py`, new `src/higgs/diagnostics.py`). The issue metric is always
  on: every val record but the first carries `auc_fall` (the previous evaluation's val AUC minus this one),
  `auc_fall_max` and `auc_fall_max_epoch` (the running maximum and its epoch, the first on ties), and `summary.json`
  carries `auc_fall_max` and its epoch; the bookkeeping is in the checkpointed state, continues over a continuation's
  source chain, and is rebuilt from the logged val records for a checkpoint written before it. The diagnostics are
  behind `runtime.diagnostics` (default off) and write `diagnostics.jsonl`: the windows and probes of the Hypothesis
  (update RMS from `p.grad` after `optimizer.step()`, which AdamW leaves unchanged, and v̂ = `exp_avg_sq` / (1 − β2^t);
  dead share, share with largest pre-activation below 0, median pre-activation after the norm, median bias and share
  below −10; share with sqrt(v̂) < 1e-8; output logit SD). Each window also holds every step's batch loss and every
  tensor's update RMS (`loss_steps`, `update_rms_steps`), whose largest values are its `loss_max` and
  `update_rms_max`. The window maxima and one buffer with a row per step stay on the device and are read together once
  per window, so no step adds a synchronization; the partial window, its rows included, is checkpointed, so a resumed
  run writes the same records.
- Checks on the CPU: `tests/test_diagnostics.py` (33 tests). Diagnostics on and off give bit-identical checkpoints,
  generator states, EMAs, metrics and eval files for AdamW with dropout and kept EMAs, BatchNorm with dropout,
  LayerNorm with shortcuts, and q007's SGD path with the pylearn2_2014 rule. Update RMS and gradient norms equal a
  direct float64 computation, the window maxima and each step's values, also where the ε floor binds and with two ε;
  in every window `loss_max` and `update_rms_max` are the largest of its steps' values and `loss_mean` is their mean.
  A run resumed at three points (two inside a window, one at the end of an epoch) writes the same diagnostics records
  as one that ran through. The probe draws no random numbers, changes no buffer and restores the mode. The issue
  metric equals a recomputation in every val record and survives resumes (mid-epoch, after an evaluation, before one),
  continuations and old checkpoints. Each of 14 bugs injected one at a time was caught, and each of 7 more in the
  per-step values (where a row is written, its columns, where it is read, its checkpoint, its restore, its scaling,
  the losses). With the switch off, the training code gives the same checkpoints, metrics and eval files as commit
  3da9ff7 on q007's SGD path and on an AdamW path, also for runs interrupted under the old code and resumed under the
  new one (checked again with the per-step values), so q007's remaining seeds are unaffected. On MPS:
  `tests/test_diagnostics_mps.py`, run in the queue command right before q012 (three short MPS runs with dropout 0.1
  and kept EMAs, diagnostics off, off and on, must be bit-identical, generator states included, and every window must
  hold a finite, positive batch loss and update RMS per step and tensor whose largest are the window's; q012 does not
  start otherwise). Its comparison runs on the CPU in every suite run, with a seed-5 control that must differ, and
  caught both probe bugs injected into it.
- Smoke runs (CPU, 3 threads, scratch project; 256,000 training and 20,000 validation rows, 2 epochs), repeated with
  the per-step values for all four configurations. With the diagnostics on and off the val AUCs were identical
  (E020's configuration 0.72793 and 0.76020; depth 8 0.70619 and 0.75154). 20 windows and 2 probes per 500 steps,
  every value finite, every update RMS positive, each window's maxima those of its steps, `auc_fall` from epoch 2 on
  and in `summary.json`. In a 6,000-step smoke run (1,024,000 rows, 6 epochs, lr 4e-3 under a 6-epoch cosine; its
  window records under the per-step code equal those of the earlier code in every field both have), the largest
  weight-matrix update RMS per window had a median of 2.79 over steps 1-1,000 and 1.32-1.56 later. Windows in which
  some weight matrix reached 2.3: 34 of 40 in steps 1-1,000, 10 in steps 1,001-2,000, then 3, 1, 1 and 1 per 1,000
  steps; with the first hidden layer alone 10, 1, then none. Steps at which some weight matrix reached 2.3: 121, 24,
  3, 1, 1 and 1 per 1,000 steps; with the first hidden layer alone 51, 1, then none. Rule 2's chance rate over steps
  1,009-5,000 (epoch 2 starts at step 1,001 in this run), as if the onset step were 6,000: p = 0.044 (176 of 3,992
  steps), 0.002 with the first hidden layer alone. Diagnostics cost on the CPU, in two benchmarks and two pairs of
  smoke runs with them on and off: +22-29% per step at 5x512 (0.60-0.66 ms per step for the accumulation, 0.41-0.47
  ms per window for the read and the line, 0.19 ms before the per-step values, 408-418 ms per probe) and +18-23% at
  8x512. `diagnostics.jsonl` holds 5.1 kB per window and 0.9 kB per probe at 5x512 (7.5 and 1.3 kB at 8x512): about
  81 MB for each 40-epoch replay, 244 MB for E022's 120 epochs and 119 MB for the depth-8 run, 0.53 GB in all. A
  `last.pt` of 25.6 MB took about 30 ms to write; the partial window adds at most 24 rows (1.2 kB at 5x512).
- Readout: `analysis/i003_screen_readout.py`, written before any run and revised with rules 2 and 3, states its
  readings of the rules ("Where the words leave room"). Among them: rule 1 compares the named fields of training
  records matched by their step interval, so a replay resumed mid-epoch is "equal where comparable", which the analyst
  reads before E024-E027 are applied. Rules 2 and 3 count steps from 1; a window's steps are step − n_steps + 1 to
  step, and epoch 2 starts at the step after the epoch-1 val record's. The first event's training record is the first
  from epoch 2 on with a running BCE of at least 0.68, and its val evaluation the first from epoch 2 on with a val AUC
  below 0.6 (both as `collapse()` of `analysis/i003_evidence.py` reads them). All 4 windows of an onset group lie after
  epoch 1 and within (E − 20,000, E], E the first event's step. Each window's bar uses the 400 windows before it and
  each step's bar the 10,000 steps before it (standard deviations with n − 1; "more than" is strict); a window or step
  with fewer predecessors cannot cross its bar, and the second deviation may lie past the onset window. p uses steps s
  from the ninth step of epoch 2 through 1,000 steps before the onset step; with no such step it is undefined and the
  collapse does not count. The slower precursor uses 1,000-step blocks counted back from the onset step o
  ([o − 1,000, o − 1], then [o − 2,000, o − 1,001], and so on), dropping a partial earliest block that starts before
  epoch 2. Every onset group anywhere in the run after epoch 1 is listed for context. With replays pending, a verdict
  is given once every outcome of the pending replays leads to it. Checked by `--selftest` (three fake scenarios, 31
  checks: replays equal, differing and resumed; precursors at leads 1 and 8, none at leads 0 and 9; a single step
  above its bar with no second within 9 steps; a noise group before the look-back range; the fallback when no step
  qualifies; p ≥ 0.1, so the collapse is not counted; fewer than 2 counted collapses, so the replays could not test
  the rule; 2 of 3 counted collapses with a precursor, so the rule is met; the first-layer and all-tensor
  recomputations; a window without per-step values, or with a maximum other than its steps', stops the readout),
  `tests/test_i003_screen_readout.py` (45 tests) and 17 bugs injected one at a time, each caught by the tests. On a
  synthetic `diagnostics.jsonl` of E022's size (241 MB), rules 2 and 3 took 2.7 s and 0.78 GB of memory on the CPU.
  On the existing runs, `--controls` reproduced every control number stated in E024 and found the three originals
  collapsed and never resumed.

## Results
<!-- Paste `labmind compare` output: effect size with uncertainty, cost. -->

## Analysis
<!-- Why it worked or failed; anomalies; whether the decision rule was met. -->

## Follow-ups

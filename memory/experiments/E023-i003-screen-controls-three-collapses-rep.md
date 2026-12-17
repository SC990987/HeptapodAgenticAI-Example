---
type: experiment
id: E023-i003-screen-controls-three-collapses-rep
title: 'I003 screen controls: three collapses replayed with step-level diagnostics,
  and a third depth-8 seed'
status: completed
result: supported
hypothesis: 'Training is deterministic on this machine: replays of three collapses
  (E015 s2, E020 s3, E022 s7) under the current code, with step-level diagnostics
  on, reproduce every training record and validation evaluation of the original runs,
  so the existing runs serve as the controls of the I003 screen; the step-level logs
  show whether a spike of AdamW''s per-tensor update RMS precedes each collapse, which
  decides whether update clipping, Adam''s epsilon and gradient clipping (I003 ranks
  4-6) are screened next'
stage: screening
baseline: null
runs: [i003-replay-wd4e-2/c7116377e7-s3, i003-replay-dropout01/8ee4930a6d-s2, i003-control-8x512/313046bbf4-s3,
  i003-replay-final/e436bf34ef-s7]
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
Queue q012 ran all 34 entries from 2026-12-15 20:03 to 2026-12-16 15:52 CST on MPS; q007 wrote no record in that
interval, so each run had the GPU alone, and no run was resumed. The registered readout is
`analysis/i003_screen_readout.py --json` (run after the queue; the script is unchanged since commit f3c11d9). The
numbers it decides on were recomputed by independent code, `analysis/i003_screen_diagnosis.py` sections 0 and 5, with
the same results. Reading: the whole history of each run (the registration); labmind's tables read the epoch of the
best val AUC (I004) and are not used for this record.

Rule 1, replays against their originals (exact equality of the fields the rule names):

| replay | original | training records | val evaluations | EMA values | differences |
|---|---|---|---|---|---|
| `i003-replay-dropout01/8ee4930a6d-s2` | E015 s2 `i002-dropout01/8ee4930a6d-s2` | 160 | 40 | 40 | 0 |
| `i003-replay-wd4e-2/c7116377e7-s3` | E020 s3 `i002-wd4e-2/c7116377e7-s3` | 160 | 40 | 104 | 0 |
| `i003-replay-final/e436bf34ef-s7` | E022 s7 `i002-final/e436bf34ef-s7` | 480 | 120 | 480 | 0 |

`eval/val.json` of each replay equals its original's (AUC and loss); the replays' records carry only the new keys
`auc_fall`, `auc_fall_max` and `auc_fall_max_epoch` in addition. Rule 1 holds: the existing runs are the controls,
E015 s1-3 (bed A), E020 s1-3 (bed C), E014 s1-3 (bed D) and E008 s1-2 with this record's seed 3 (bed B).

Rule 2 (single steps; a precursor is an update RMS of at least 2.3 in some weight matrix 1-8 steps before the onset
step; a collapse counts if p < 0.1):

| replay | first event | onset group (onset window) | onset step | p | precursor (leads 1-8) | at the onset step (lead 0) |
|---|---|---|---|---|---|---|
| E015 s2 | step 47,060, training record 0.6850 (epoch 5) | 28,801-28,900 (28,851-28,875, mean 0.5243 against 0.4986 ± 0.0047, z 5.4) | 28,872: batch BCE 0.8290 against 0.4986 ± 0.0166 (z 19.9) | 0.0817 (1,478 of 18,099) | none | W1 10.22, W2 7.62, W3 2.70, Wout 15.20 |
| E020 s3 | step 41,060, training record 0.8932 (epoch 5) | 40,051-40,150 (40,101-40,125, mean 0.6086 against 0.4867 ± 0.0039, z 31.2) | 40,117: batch BCE 2.7129 against 0.4867 ± 0.0166 (z 134.1) | 0.0303 (888 of 29,344) | none | all six weight matrices, 15.17-28.33 |
| E022 s7 | step 392,600, training record 0.6841 (epoch 41) | 380,176-380,275 (380,226-380,250, mean 0.4752 against 0.4525 ± 0.0034, z 6.7) | 380,226, fallback (no step of 380,201-380,250 above its bar with a second within 9 steps) | 0.0385 (14,229 of 369,453) | none | none |

3 of 3 replayed collapses count, 0 of them with a precursor: rule 2 is not met, and update clipping, a larger ε and
gradient-norm clipping (I003 ranks 4-6) stay set aside. E022 s7's onset by the rule is not the start of its collapse
(Analysis).

Rule 3 (descriptive). With the first hidden layer's RMS alone: 3 count (p 0.0141, 0.0011, 0.0019), 0 with a
precursor. With every parameter tensor, biases included: no collapse counts (p 0.2737, 0.1853, 0.1799), so that
reading could not test the rule. Slower precursor (largest RMS in the 1,000 steps before the onset step at least 2.3
and above every earlier 1,000-step block maximum): E020 s3 in all six weight matrices (chance bound 6/30 = 0.200),
E015 s2 in none (6/19). Last RMS spike before the onset step: E015 s2 step 28,847 (lead 25), E020 s3 step 40,099
(lead 18). Dead layers (first probe with a dead share of at least 99%): E015 s2 layer 5 at step 45,500 (16,628 after
the onset step), then layer 4 at 48,250; E020 s3 layer 5 at 40,250 (133 after it; layer 4 80.5% dead at that probe),
layer 4 at 59,000. Hidden layer 1 never reached a dead share of 50% in any replay; hidden layer 2 did only in E020 s3
(53.5% at step 40,500).

E022 s7's rule-3 items, recomputed at the start of its collapse, step 390,054 (the rule's onset 380,226 lies before
an intact network; Analysis): the last RMS spike before it is at step 389,989 (lead 65); no weight matrix shows the
slower precursor (largest RMS in steps 389,054-390,053 3.48-10.35, against earlier 1,000-step block maxima of
14.33-21.23; bound 6/380). Hidden layer 5 was 23-33% dead at the probes of steps 379,000-390,250, 52.7% at 390,500 and
99.6% at 391,500 (1,446 steps after 390,054), when layers 3 and 4 were 50.8% and 93.2% dead; layers 1 and 2 stayed
below 8%. The run recovered: val AUC 0.5046 after epoch 41, 0.8427 after epoch 42 and 0.8873 after epoch 120.

Depth-8 seed 3 (`i003-control-8x512/313046bbf4-s3`, reported, not counted): it collapsed like E008's two seeds (val
AUC 0.86019 after epoch 4, its best, and 0.5 from epoch 5; first training record at or above 0.68 at step 43,060,
0.6909; auc_fall_max 0.3602, epoch 5). The rule's onset step, 35,887 (batch BCE 0.5576, z 5.3, with a precursor at
step 35,884, lead 3: W1 12.82, W2 9.09, W3 5.84, W4 4.09, Wout 6.53; p 0.0381), lies in epoch 4, before that best
evaluation, so it is not the collapse either. The collapse starts in the onset group of steps 40,576-41,525 (38
windows above their bar): its onset step is 40,580 (batch BCE 0.5448, z 4.6), after which the batch z rises to 9.7 by
step 40,590. Hidden layer 7 was 97-99% dead from step 34,000 and reached 99% at 38,500, before the collapse; layer 8,
whose dead share swung between 0% and 88% at the probes of steps 34,000-40,500, reached 99% at 41,250 (670 steps
after 40,580), and layer 6 at 43,250.

Cost on the GPU, alone, against the originals' active time: the replays took 30.6, 33.2 and 95.9 min against 26.1,
24.6 and 78.6 min (1.17, 1.35 and 1.22 times; the step-level diagnostics, budgeted at 1.25), the depth-8 seed 58.5 min
against 46.3 min for E008 s1 (1.26). `diagnostics.jsonl`: 57, 83, 247 and 71 MB.

## Analysis
Rule 1 holds, so E024-E027 were applied against the existing controls. `result: supported` refers to the record's
prediction (the replays equal their originals); the record made no prediction on the precursor. The three replays
test the code path of the 9 control runs that were not replayed: E015 and E014 ran at commit ade3ab6 and E020 at
bedfa25 (`meta.json`), and E015 s2 and E020 s3 replayed exactly; E008 ran at c6e9b70, where E007's lr-4e-3 runs
equal E011's at ade3ab6 bit for bit (I003, Symptom).

Rule 2's "set aside" means only that the predictive pattern, an RMS spike 1-8 steps before the onset of the loss
rise, was not found. In every replayed collapse the update RMS spikes on the same step as the loss spike (lead 0):
at E015 s2's onset out.weight 15.20 and W1 10.22; at E020 s3's all six weight matrices, 15.17-28.33; in E022 s7 6.23-22.40
at each of the six batches of its collapse (22.40 in W1 at the batch of 416.6). The screen did not test update
clipping, a larger ε or gradient-norm clipping, and these logs are not evidence that they would fail.

E022 s7's onset by the rule is not its collapse (`analysis/i003_screen_diagnosis.py` section 5; figure
`i003-screen-steps` of the I003 report). The onset group 380,176-380,275 is lifted by one batch, step 380,233 (batch
BCE 0.7607, z 18.6, with its own RMS spike, largest 12.31). The network was intact afterwards: val AUC 0.86750 after
epoch 39, its best to then, and the four training records of epoch 40 at 0.4506-0.4522. The collapse is six batches
above their bar in the unlogged steps that end epoch 40 (388,836-390,600): 390,054 (0.8489, z 23.5), 390,218 (2.6562,
z 126.3), 390,370 (0.5887, z 4.8), 390,384 (3.3878), 390,394 (1.4918) and 390,407 (416.6). The rule took the wrong
group because it takes the first group in its 20,000-step look-back, and E022 s7 has 20 onset groups after epoch 1.
Moving the onset group to the collapse (onset window 390,201-390,225, z 23.1) gives the fallback onset step 390,201,
with no precursor (largest RMS at leads 1-8 1.37) and p 0.0384. None of the six collapse batches has an RMS of 2.3 or
more in the 8 steps before it (the highest, 2.25, comes before 390,370). The batch losses after 390,054 stay within
3.2 SDs of its bar for 20 steps (largest z 2.26), and 8 of the 20 after 390,218 lie above that step's bar. The
100-step mean batch BCE reaches 4.76 in steps 390,336-390,435 and is 0.63 and 0.57 in the two blocks of steps
390,436-390,635. After batches of 24.0 and 69.0 in steps 391,236-391,435 the output is constant: the 100-step mean
batch BCE is 0.6911-0.6918 from step 391,436 to 392,600, with the largest update RMS of each block at most 0.15 except
3.09 in steps 392,436-392,535.

E020 s3's collapse starts at its onset step. Neither the onset batch (40,117) nor the largest batch of the collapse
(40,277, BCE 420.1) has an RMS of 2.3 or more at leads 1-8 (largest 1.55 and 0.004). All six weight matrices spike
(2.84-6.84) at step 40,041 on a batch of 0.4858 (z −0.05), a "silent" spike 76 steps before the onset; the 75 batch
losses after it stay below their bars (largest z 2.63). After the batch at 40,117, 19 of the next 20 batch losses lie
above that step's bar (largest z 17.6). By steps 40,215-40,230 the batch BCE is 0.687-0.696 except at 40,222 (1.9057),
the update RMS is at most 0.03 at 9 of these 16 steps, and the probe at step 40,250 finds hidden layer 5 99.4% dead.

E015 s2's onset step (28,872) also starts its collapse: it is the first batch of the run's look-back above the largest
of the 10,000 batch losses before it, in the unlogged steps after the record of the lowest running training BCE
(0.4967, ending at step 27,530), and the running BCE rose from that record to the first event at step 47,060 (0.6850),
18,188 steps after the onset step, with repeated groups of high batch losses. 31 distinct onset steps follow from
windows above their bar between epoch 2 and the first event; two later ones in the look-back have a precursor with p < 0.1: 30,901 (fallback; Wout 2.49 at lead 2; p 0.0882) and
34,700 (lead 2: step 34,698, a silent spike of W1 11.39, W2 6.65, W3 3.08, Wout 4.27 on a batch of 0.5453, z 2.52,
after which 19 of 20 batch losses lie above that step's bar; p 0.0982). From step 36,061 on, p is 0.1021 or more
(0.1037 for the 20-window group at 36,901-37,400, 0.1369 at step 45,306), so no later onset would count. Of the
largest batch of each replayed collapse, only E015 s2's (step 45,306, 4.5306, z 92.5) has RMS spikes at leads 1-8
(2.35-4.46, on batches with z 2.3-3.0), and it lies inside the collapse: every batch loss from step 45,097 to 45,306
is above the mean of the 10,000 before it.

Would any onset change rule 2's verdict? No. With the onset at the start of each collapse (E015 s2 28,872; E020 s3
40,117; E022 s7 390,054, or 390,201 by the rule's fallback) no replay has a precursor. E015 s2 has a counted one only
for later onsets inside its drift (30,901 and 34,700; its largest batch, 45,306, has spikes at leads 1-8 but p
0.1369), which makes at most 1 of 3 where the rule needs 2. Onsets taken from windows inside a collapse already under
way give "precursors" that are mostly the lead-0 spikes of earlier high-loss batches of the same collapse: E020 s3
40,226 (p 0.0301) after the batch at 40,222 (z 40.9), E022 s7 390,226 and 390,376 (p 0.0384) after the batches at
390,218 and 390,370; E022 s7's 390,251 follows a spike of 2.32 at 390,247 on a batch within its bar (z 1.7), 197
steps after the collapse began.

The depth-8 seed's collapse, described and not counted, shows the pattern of arxiv:2304.13013 (l.707): out.weight's
update RMS reached 2.3 or more at 19 of the 30 steps 40,550-40,579 (largest 18.60, step 40,559) while every batch loss
stayed within its bar (largest z 2.78), and the batch loss rose from step 40,580 on. With the onset step 40,580 there
are precursors at leads 2-8 (largest 11.31, out.weight, lead 5) and p 0.0410. At that depth hidden layer 7 was
already 99% dead before the collapse.

Spike batches and the input rows (section 5): of the batches with a loss more than 10 SDs above their bar between
epoch 2 and the first event, 13 of 20 in E022 s7 hold one of the most extreme input rows of their epoch (top decile
of the epoch's 9,765 batches by the largest |feature z-score| of a row; median percentile 0.94; binomial p 3.9e-9
against 0.1), against 0 of 7 in E015 s2 and 0 of 7 in E020 s3 (median percentiles 0.29 and 0.65). The batches are
rebuilt from the training code's per-epoch permutation; per-row losses are not logged, so which rows carry the loss
is not known. Hypothesis: late in the 120-epoch run at weight decay 2e-2, rows far in the feature tails give
outsized logits and so the high-loss batches; the 40-epoch collapses of beds A and C start otherwise.

Limits. Three replays and one depth-8 seed; the lead window, thresholds and look-back are the rule's, and the
alternative onsets above are descriptive. Whether the large update at a high-loss step (lead 0) causes the loss rise
after it cannot be separated in these logs: the weights that produced the high-loss batch are the ones that keep
producing high losses. The update RMS is StableAdamW's measure of g against AdamW's second moment, not the size of
the step taken.

## Follow-ups
- E024-E027 applied against the existing controls (rule 1 holds); their records hold the outcomes.
- Rule 2's onset definition takes the first group in the look-back, which in a long run can be a single large batch
  long before the collapse (E022 s7, 20 groups after epoch 1). A rule tied to the collapse would take the group that
  starts the last rise of the running loss before the first event.
- Ranks 4-6 of I003 stay set aside by rule 2 and untested. Descriptive leads: the largest updates of each collapse
  fall on its high-loss batches (lead 0), which per-tensor update clipping would cap; E022 s7's loss spikes come from
  batches that hold extreme input rows (a per-row loss log, or a replay that saves the weights before a spike, would
  tell which rows and why).
- The depth-8 seed 3 is bed B's third control seed (E027).

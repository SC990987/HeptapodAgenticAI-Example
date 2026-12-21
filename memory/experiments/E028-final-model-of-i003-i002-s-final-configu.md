---
type: experiment
id: E028-final-model-of-i003-i002-s-final-configu
title: 'Final model of I003: I002''s final configuration with BatchNorm before each
  SiLU, 120 epochs, five seeds, pre-registered test evaluation'
status: completed
result: supported
hypothesis: 'I002''s final configuration (E022: 5x512 SiLU MLP, AdamW lr 4e-3, weight
  decay 2e-2, batch 1024, cosine over 120 epochs) with BatchNorm between each hidden
  layer''s linear map and its SiLU (model.norm: batch, E025) trains seeds 4-8 without
  a failure in the sense of I003 (no collapse, no fall of 0.05 val AUC between two
  epochs; E022 failed in 2 of the same 5 seeds), and the checkpoint it keeps on validation
  (the 1-epoch weight EMA at its best val AUC, with BatchNorm statistics re-estimated
  for the averaged weights, or the final weights) reaches a five-seed mean val AUC
  no lower than E022''s mean minus one E022 seed SD (0.88959)'
stage: final
baseline: E022-final-model-of-i002-weight-decay-2e-2-at
runs: [i003-final/1732524321-s4, i003-final/1732524321-s5, i003-final/1732524321-s6,
  i003-final/1732524321-s7, i003-final/1732524321-s8]
queue: queue/q013-i003-final.yaml
sources: ['arxiv:1502.03167', 'arxiv:1803.05407', 'arxiv:2411.18704', 'arxiv:1402.4735',
  E025-batchnorm-before-the-activation-against, I003-deep-modern-mlp-collapses-to-constant]
tags: [modern, final-model, I003, normalization, batchnorm, ema]
date: '2026-12-16'
---

## Hypothesis and prediction
I003's screen (E024-E027; seeds 1-3, 40 epochs) supported BatchNorm (E025) and LayerNorm (E024) before each SiLU: in
the two settings that collapsed in every control seed (dropout 0.1; weight decay 4e-2), 0 of 6 seeds of either arm
failed where 6 of 6 control seeds did (Fisher one-sided p = 0.0011). The choice fixed before the runs took BatchNorm:
the two tie on auc_fall_max (mean over the six seeds 0.00029 against 0.00194, a difference below 0.005), and BatchNorm
has the higher bed-D val AUC (0.88671 against 0.88418; at weight decay 2e-2 its final weights were +0.0030 above
E014's, 95% CI +0.0013 to +0.0046). β2 0.95 (E026) was inconclusive, so no combination enters. The rigor review of
2026-12-16 accepted the claims with caveats, among them that the 40-epoch results need not hold at 120 epochs.

This experiment is I003's final model: I002's final configuration (E022: 5x512 SiLU MLP, AdamW lr 4e-3, weight decay
2e-2, batch 1024, cosine over 120 epochs, the 1-epoch weight EMA kept at its best val AUC) with `model.norm: batch`,
at full fidelity, with E022's seeds 4-8. BatchNorm draws no random numbers, so each seed has E022's initialization of
the linear layers and its order of the training rows (checked for seeds 1-3 in the rigor review), and the comparison
with E022 is paired by seed. Seed 7 is the seed whose E022 run collapsed after epoch 40.

One more change is needed to read the model out as E022 was. The code's EMA readout loads the averaged weights but
copies BatchNorm's running statistics from the live network (`src/higgs/ema.py` l.108-114). In E025 this made the
EMA readouts wrong at weight decay 2e-2 and 4e-2: at the stop the 5-epoch EMA read val AUC 0.689-0.703 at 4e-2 and
0.785-0.793 at 2e-2, and the 1-epoch EMA 0.00142-0.00176 and 0.00055-0.00067 below the live weights; recomputed for the
averaged weights, the statistics give the 5-epoch EMA 0.89630-0.89661 and 0.89259-0.89306 (E025, Results; post hoc). Averaged weights need their BatchNorm statistics re-estimated:
arxiv:1803.05407 runs "one additional pass over the data" (Sec. SWA Algorithm), and arxiv:2411.18704 recomputed them
once after training (Sec. Experimental Setup). Here they are re-estimated before every EMA readout and EMA checkpoint
(Setup); training is unchanged.

Weight decay stays 2e-2, so that the comparison with E022 isolates BatchNorm. It was tuned without normalization
(I002), and in the screen BatchNorm at 4e-2 ended +0.0050 above BatchNorm at 2e-2 on seeds 1-3 (paired p = 0.0009), an
observation the screen did not register; E029 tests it at 120 epochs as a separate experiment.

Predictions: no seed fails. The live val AUC declines late in the anneal, as it did at 40 epochs (bed D: peak at epoch
30, mean 0.89128, then 0.0042-0.0048 lower at epoch 40), so the final weights may end below E022's (0.88775 ± 0.00059)
and rule 3 keeps the EMA. The kept EMA's five-seed mean val AUC lies between 0.889 and 0.897: E022's 0.89139 ± 0.00180
widened by twice its SD on each side, since BatchNorm's +0.0030 at 40 epochs may or may not carry over. Rule 2
passes.

## Decision rules
Fixed 2026-12-16 before any run of this configuration and before any test evaluation of it.

Readouts. The final weights are `eval/val.json` (epoch 120, `train.select: final`); never `labmind compare`'s best
column or `summary.best` (I004). The 1-epoch EMA is evaluated on the validation split at every epoch, after its
BatchNorm statistics are re-estimated (Setup), and kept at its best val AUC (`runtime.ema_keep_best: true`:
`checkpoints/ema1_best.pt` with the re-estimated statistics, the first epoch with the highest EMA-1 val AUC, recorded
in `summary.json` as `ema.best.ema1`). Its validation file `eval/val@ema1_best.json` is written right after the
queue by `python -m higgs.evaluate <the five runs> --split val --checkpoint ema1_best` on the training device and
must match `summary.json` and that epoch's `auc_ema1` and `loss_ema1` to 1e-5; the readout stops with an error
otherwise. The issue metric is read from the 120 live per-epoch validation evaluations and the 2,000-step running
training BCE records of `metrics.jsonl`.

No verdict: a run that fails or diverges (exit code 1 or 2) leaves the experiment without a verdict and without a
test evaluation, and the next step is decided anew. A run interrupted and resumed from its checkpoint counts:
resumption is bit-identical, the kept EMA and its statistics included.

Rule 1, the issue metric (I003's definition, the screen's rule 1 for five seeds). A seed fails if, after epoch 1, a
validation evaluation gives val AUC below 0.6 or a running training BCE record is at or above 0.68, or if its
auc_fall_max over the 120 epochs is 0.05 or more. Supported if none of the 5 seeds fails, refuted if 2 or more fail,
inconclusive if 1 fails. Stated with it: E022's seeds 4-8 failed in 2 (seed 7 collapsed, auc_fall_max 0.2710; seed 8,
0.0760 at epoch 33) and E019's seeds 1-3 in none, so 2 of the 8 runs of the configuration at 120 epochs failed and 1
collapsed. At those rates five seeds without a failure would occur with probability 0.24 ((6/8)^5), and without a
collapse with 0.51 ((7/8)^5), if BatchNorm did nothing. Rule 1 therefore checks that BatchNorm brings no failure of its
own over 120 epochs; the evidence that it prevents the collapse is the screen's (E025, beds A and C).

Rule 2, the primary metric against E022. Passes if the five-seed mean val AUC of the checkpoint rule 3 keeps is at
least E022's five-seed mean at its registered checkpoint (`ema1_best`: 0.89150, 0.89251, 0.89302, 0.88839, 0.89153;
mean 0.89139, SD 0.00180) minus one E022 seed SD, 0.88959; fails otherwise. Beside it, not decisive: the paired
difference by seed (this experiment minus E022, seeds 4-8) with its 95% t interval (df 4): "higher than E022 on
validation" if the interval lies above 0, "lower" if below, "no difference detectable with five seeds" otherwise.

Rule 3, the checkpoint kept, decided on validation files only before any test look (E022's rule 4). The kept EMA
(`ema1_best`) is the final model if its val AUC exceeds the final weights' by at least 0.001 in every seed and by more
than 0.002 on the five-seed mean; otherwise the final weights are. Only `ema1_best` and `final` are candidates:
`ema5_best`, `ema1`, `ema5`, `best` and `es_trigger` are never evaluated on the test split. The kept EMA's val AUC is a
maximum over 120 readouts of the same validation rows; its optimism is reported per seed as in E022 (the raw maximum
minus the maximum, on a 0.01-epoch grid over [61, 120], of a least-squares quartic fit to the EMA-1 val AUC of epochs
61-120).

I003 follows from the rules: resolved for its final configuration if rules 1 and 2 pass; mitigated if rule 1 is
inconclusive and rule 2 passes; otherwise back to step 4 of the fix study, with LayerNorm (E024), which passed the
same screen, as the next candidate.

Reported beside the rules, not decisive: per seed, the live weights' peak val AUC and its epoch, the final val AUC and
the decline between them; the EMA-1 and EMA-5 at epoch 120 and each EMA's best reading and epoch; the fixed-weight
training BCE on 500,000 training rows drawn with numpy's default_rng(20261213), network in eval mode, and its gap to
the val BCE, for the final weights and the kept checkpoint (as in E022); the share of dead units per hidden layer
(largest input to the SiLU below −10 on the first 20,000 validation rows) and of units switched off by their
BatchNorm gain (absolute value below 1e-3; E025, Results) at the final weights and the kept checkpoint, against E022's
dead shares; for seed 7, the step-level record (Setup) over steps 388,836-392,600, where E022's seed 7
collapsed on the same batches; the five-seed means against E025's bed D at 40 epochs.

## Test part (registered 2026-12-16)
- Order. When the five runs have finished: (1) the validation readout (`analysis/i003_final_readout.py
  --validation`) applies rules 1-3 from validation files only, and its output is copied verbatim into this record's
  Results and committed, with the user's approval, before any test command; (2) one evaluation of the five runs at
  the checkpoint rule 3 chose, whatever the validation outcome (except the no-verdict case), with explicit run ids,
  by the project's evaluation command; (3) the test readout (`analysis/i003_final_readout.py`, default mode), which
  recomputes rule 3 from the same validation files.
- Command if rule 3 keeps the EMA: `python -m higgs.evaluate i003-final/<hash>-s4 i003-final/<hash>-s5
  i003-final/<hash>-s6 i003-final/<hash>-s7 i003-final/<hash>-s8 --split test --checkpoint ema1_best --reason "E028
  (I003 final model): pre-registered 5-seed test evaluation of the 1-epoch weight EMA at its best validation AUC with
  BatchNorm statistics re-estimated (checkpoint ema1_best), I002's final configuration with BatchNorm, against
  E022"`, where `<hash>` is the configuration's training hash (Setup).
- Command if rule 3 keeps the final weights: the same run ids with `--checkpoint final --reason "E028 (I003 final
  model): pre-registered 5-seed test evaluation of the final weights (epoch 120), I002's final configuration with
  BatchNorm, against E022"`.
- Why: it is the I003 study's final result, and the project compares models on the paper's test split only through
  registered evaluations. The evaluation selects nothing.
- Test rule, against E022 (the same seeds 4-8; test AUCs 0.89169, 0.89269, 0.89337, 0.88865, 0.89214, read from
  their `eval/test@ema1_best.json`): the paired t-test by seed, two-sided. "Above E022 on test" if the mean paired
  difference is positive with p < 0.05, "below E022" if negative with p < 0.05, "no difference detectable with five
  seeds" otherwise; the difference with its 95% CI either way. Per seed, descriptive: DeLong's test of the two
  models' AUCs on the same test rows.
- Published values (card `arxiv:1402.4735`), as in E022. Table 1 DN/complete, 0.885 ± 0.002 over five
  initializations: Welch's t, descriptive. Suppl. Table 3, the network labelled "DN 6 layers" (five hidden layers of
  300 in our count) on complete features, 0.893: one value with no stated spread or run count, treated as exact: the
  one-sample t of the five test AUCs against 0.893 (df 4), its two-sided p and the 95% CI of the difference. Binding
  wording: "above 0.893" only if the five-seed mean exceeds 0.893 with p < 0.05; "below 0.893" if it is below with
  p < 0.05; otherwise "not distinguishable from 0.893".
- TASK.md objective 2 is claimed only if the five-seed mean is above 0.893 with p < 0.05, it is above our own
  five-seed measurement of that network (E004's test AUCs, Welch's t two-sided p < 0.05) once E004's registered
  evaluation exists (until then the claim waits), and the rigor review accepts it.
- Disclosed with the result, printed by the readout verbatim beside the measured values:
  - Checkpoint, if rule 3 keeps the EMA: the final model is the 1-epoch weight EMA kept at its best validation AUC,
    with BatchNorm statistics re-estimated on 262,144 training rows (checkpoint ema1_best), a weight average within
    one run selected on validation, not an ensemble; E003's DN and the paper's networks are evaluated at their final
    weights.
  - Checkpoint, if rule 3 keeps the final weights: the final model is the final weights at epoch 120 (checkpoint
    final), as for E003's DN and the paper's networks.
  - Compute: 1,071,105 parameters against 1,065,985 for E022, 279,901 for E003's DN and 370,201 for the "DN 6 layers"
    of Suppl. Table 3; 120 epochs at batch 1024; the active hours per seed as measured.
  - Selection: BatchNorm was chosen on seeds 1-3 at 40 epochs by the screen's rule, fixed before its runs, among
    three fixes (E024-E026); seeds 4-8 chose nothing but the checkpoint, by rule 3 on validation, before the test
    look.
  - Test history: E022's configuration, this experiment's baseline, was evaluated on test on 2026-12-15 (five
    ledger entries) before I003's screen was designed, so its test AUCs were known when the screen's rules were
    written; BatchNorm was chosen by a rule on validation fixed before the screen's runs.
  - Weight decay 2e-2 was tuned without normalization (I002) and kept to isolate BatchNorm; with BatchNorm at 40
    epochs, 4e-2 gave a higher val AUC than 2e-2 on seeds 1-3 (+0.0050, paired p = 0.0009), an observation the screen
    did not register (E029).
  - Suppl. Table 3 gives no spread or run count for 0.893; it is treated as exact.
- Per seed, descriptive: the test AUC with its DeLong 95% CI, the val AUC of the same checkpoint, and test minus val.
- Hygiene checks, which flag but do not change the readout: each run has exactly one test access in the ledger, with
  the checkpoint rule 3 chose and that branch's reason, whose AUC equals the test file (`eval/test.json` for
  `final`, `eval/test@ema1_best.json` for `ema1_best`); the readout stops with an error on a test file of the other
  checkpoint; no run holds any other test file; the five test files report the same rows; the ledger holds 19 test
  accesses (E001 4, E003 5, E022 5, these 5), or 24 once E004's registered evaluation is in it too, before or after
  this one, and none outside these; no other run in the experiment's folder, and none of E029's runs, holds a test
  file. The readout's test-history disclosure names the accesses before this one as it finds them in the ledger.
- E004's registered readout was amended on 2026-12-15 to expect E022's five entries. If this evaluation also comes
  before E004's, its flags for these five entries are expected (amendment in E004's Setup, 2026-12-16, written
  before either test look).
- Amendment, 2026-12-17, after the validation readout and before any test look (rigor review of the validation
  readout, findings 9 and 10). The rules, the command and the binding wording above are unchanged.
  - This experiment carries TASK.md objective 2, as registered. E029 ended 0.00020 above it on validation (E029,
    Results), within the evaluation noise of a five-seed mean. E029 has no registered test evaluation; one
    registered later would be descriptive: it could neither carry nor rescue objective 2, and its ledger entries
    would be disclosed with E004's readout (whose amendment of 2026-12-16 expects none of E029's runs) and with any
    objective-2 claim.
  - Stated beside the p-values: the t-tests above use the variance between seeds only. The five runs are scored on
    the same test rows, so their AUC errors are strongly correlated (0.96 on validation, rigor review), and the
    evaluation standard error of the five-seed mean is at most the mean per-seed DeLong standard error behind the
    95% CIs that the readout prints (about 0.0004 on validation), several times the seed standard error of the mean
    (0.00006 on validation); more seeds would not reduce it. A margin over 0.893 smaller than about 0.0008, two such
    standard errors, is reported as not robust to the choice of test rows.

## Setup
- Configuration `configs/modern/i003_final.yaml`: it extends `configs/modern/i002_final.yaml` (E022) and sets only
  `experiment.name: i003-final`, `model.norm: batch` and the runtime key that re-estimates the BatchNorm statistics
  of the averaged weights (on 262,144 training rows). `model.norm` enters the config hash, so the runs get a new
  training hash; the runtime keys do not.
- Seeds 4-8 (`i003-final/<hash>-s4` to `-s8`). Seed 7 also runs with the step-level diagnostics of E023
  (`runtime.diagnostics: true`, windows of 25 steps, probes every 250 steps), which leave training bit-identical
  (E023, Setup) and are not part of the run id.
- BatchNorm statistics of the averaged weights: before each EMA readout and before each EMA checkpoint is written,
  the averaged weights are loaded into the evaluation network, its BatchNorm running means and variances are reset
  and re-estimated as the cumulative average over a fixed set of 262,144 training rows (drawn once with a dedicated
  generator, so the global random state is untouched) in batches of 1,024, with only the BatchNorm layers in
  training mode. The live network and its statistics are unchanged.
- Queue `queue/q013-i003-final.yaml` (entries 0-4; E029's five follow as entries 5-9). Recorded 2026-12-16, before
  the queue starts:
  - Training hash 1732524321: runs `i003-final/1732524321-s4` to `-s8`; 1,071,105 parameters. Seed 7's three
    diagnostics keys (`runtime.diagnostics`, `runtime.diag_window_steps: 25`, `runtime.diag_probe_every_steps: 250`)
    are entry overrides and runtime keys, so its run id is the configuration's.
  - The runtime key is `runtime.ema_bn_reestimate_rows: 262144` (`higgs.ema.BatchNormStats`). The rows are
    `numpy.random.default_rng(20261216).choice(n_train, 262144, replace=False)` in the order drawn
    (`higgs.ema.BN_ROWS_SEED`), the same rows for every seed and session; no global generator and no data-order
    generator is touched. In the evaluation copy, every BatchNorm layer is reset, then only the BatchNorm layers run
    in training mode, with dropout off and no gradients, over 256 batches of 1,024; the k-th batch enters with the
    factor 1/k, PyTorch's cumulative average (bit-identical to `momentum=None`, without reading the counter back from
    the device), and the momenta and modes are restored afterwards. The running mean is the mean of the rows'
    BatchNorm inputs and the running variance the mean over the 256 batches of each batch's unbiased variance (what
    PyTorch accumulates, not a pooled variance), each layer's inputs computed with the layers below normalized by
    their batch statistics, as `torch.optim.swa_utils.update_bn` does. Two re-estimations per epoch (one per EMA),
    240 per run; a checkpoint saved after a readout reuses that readout's statistics (re-estimated again if the
    weights differ by a single bit). Recorded as `bn_reestimate` (rows, batch size, batches, seed) in `ema1.pt`,
    `ema5.pt`, `ema1_best.pt`, `ema5_best.pt`, `eval/val@ema<k>.json`, `summary.json` (`ema.bn_reestimate`),
    `last.pt`'s state and the output of `higgs.evaluate`. A resume that changes the setting after the first EMA
    readout is refused. A BatchNorm network with EMAs but without the key logs a warning (I005).
  - Code: `src/higgs/ema.py`, `src/higgs/train.py`, `src/higgs/evaluate.py` and `src/higgs/diagnostics.py`, which
    adds `gain_off_share` per normalized layer to the probes (from the parameters alone; seed 7). Committed with
    the queue; the commit is named in Results.
  - Tests, 2026-12-16 on the CPU: 460 passed and 6 skipped (the MPS checks), among them `tests/test_ema_bn.py` (17),
    `tests/test_ema_bn_mps.py` (3), 11 new in `tests/test_diagnostics.py` and 7 new in `tests/test_configs.py`. Of 40
    bugs injected one at a time into a copy of the code, 39 were caught; the survivor removes a check that
    `BatchNormStats` repeats before any training step. On synthetic data the code before the change (f3c11d9) and
    after it gave identical checkpoints, metrics, eval files and summaries for q007's SGD path, E022's AdamW path
    and LayerNorm with shortcuts, apart from the new warning event and probe field; training is bit-identical with
    the key on or off, and runs interrupted under the old code resume under the new one as if uninterrupted. Smoke
    runs on the CPU (a scratch project of 300,000 training and 100,000 validation rows from the paper's training
    range, 3 epochs, seed 4): the re-estimated 1-epoch EMA read within 0.0053 of the live weights, the live
    statistics up to 0.05 below them.
  - Check on the GPU: `tests/test_ema_bn_mps.py` (four short MPS runs with the key off, off, on, and on with the
    diagnostics train bit-identically; the re-estimated readouts are finite; the kept EMA checkpoint reproduces its
    logged val AUC and BCE through `higgs.evaluate` on MPS) runs first in the queue command; q013 does not start
    unless it passes. q007 has the GPU, so it has not run yet.
  - Readout: `analysis/i003_final_readout.py` (`--validation`, test mode), written with this registration; its
    `--selftest` passes 73 checks on fake run directories and `tests/test_i003_final_readout.py` its 74 tests.
  - Duration alone on the GPU: 94-99 min per run (E022's runs took 4,574-4,744 s; BatchNorm took 1.215-1.228 times
    as long as the unnormalized arms of the same queue in I003's screen, E025 against E026 in beds C and D, paired by
    seed; plus 240 re-estimations at an estimated 0.3-0.5 s each on the GPU, 1.19-1.33 s on the CPU), seed 7 111-121
    min with the diagnostics; the five runs 8.1-8.6 h. Disk about 60 MB per run, plus about 0.4 GB for seed 7's
    diagnostics.

## Results
*Validation part (2026-12-17), written before the test evaluation; the test part follows below it.* When it was
written no test evaluation of these runs had been made: none of the ten runs of q013 holds a test file, and the test
ledger holds 14 entries (E001 4, E003 5, E022 5).

Runs (q013, 2026-12-17 00:59:56 to 16:52:00 UTC, one at a time, with q007 stopped from 00:56:48 UTC until q013 ended):
run:i003-final/1732524321-s4, -s5, -s6, -s7 and -s8, then E029's five. Commit 0e0b100 (committed 00:59:02 UTC and
merged into main before the queue; the first run was created at 00:59:56 UTC) holds 2bd3a17's code, configs, queue and
readout, which Setup names, plus one line of `memory/experiments/runs.jsonl` (`git diff 2bd3a17 0e0b100` touches no
other file). The only uncommitted tracked file during the runs was `memory/experiments/runs.jsonl` (each run's
`code.diff` from E028's seed 5 on; seed 4 has none). The MPS check (`tests/test_ema_bn_mps.py`) ran first and passed:
its four check runs (the switch off, off, on, and on with the diagnostics, 12 epochs each) completed on the GPU
(`device: mps` in their `summary.json`), the kept EMA checkpoint was evaluated through `higgs.evaluate`
(`eval/val@ema1_best.json`), all in pytest's temporary folder of 00:59 UTC (`pytest-411`), and the queue command
started q013 only after pytest exited 0; its terminal output was not kept. The full CPU suite, rerun on 2026-12-17 at
18:52 UTC on the code of these runs: 460 passed and 6 skipped (the MPS checks) in 67 s. pytest's cache had kept four
failures of `tests/test_ema_bn.py` from 2026-12-17 00:02 UTC, during the implementation, which no later cached run had
cleared (rigor review, finding 11); the rerun cleared them. All ten runs exited 0 after 120 epochs without a resume (`status.json`: resumes 0). E028's
seeds 4, 5, 6 and 8 took 5,360-5,501 s of active time (89-92 min, against the estimate of 94-99 min) and seed 7, with
the diagnostics, 7,128 s (119 min; estimate 111-121); the 240 re-estimations of a run took 77.5-88.1 s, 0.323-0.367 s
each (`stdout.log`), within the estimate of 0.3-0.5 s. The kept EMA's validation files (`eval/val@ema1_best.json`)
were written by the registered command at 16:52:02-16:52:13 UTC, right after the queue. SHA-256 of the kept
checkpoints (`checkpoints/ema1_best.pt`), taken before any test evaluation:
s4 de6fd538d318e5d555bc650214c0fdab24646a9521206f0504583fe73656713c,
s5 7511f2b5c4c4bf7060b8081d6ddbfee80d8600e539ca6fbadbb1711c30514082,
s6 4848014be357256659ac1af5a4271021f671bfd9750fec45d9e4614a91fae5c6,
s7 2aef0ae2451459d07d2685b1b9b347767ed31cc588ada059362448b453d8b26b,
s8 c800af95f705ef1f437919df4d432b10c0c680ddfe50391ffbdba23fd2a313ca.

The registered validation readout (`analysis/i003_final_readout.py --validation --threads 3`, unchanged since 2bd3a17;
on the CPU beside q007, 2026-12-17 18:33:50-18:34:40 UTC, exit 0) printed, verbatim:

```text
E028 registered validation readout (I003 final model; rules 1-3 from validation files only; no test file is read)
runs: /Users/alexcampbell/Documents/HeptapodAgenticAI-Example/runs/i003-final/1732524321-s4 to -s8

1. Per seed: the final weights (eval/val.json, epoch 120) and the 1-epoch EMA kept at its best val AUC, BatchNorm statistics re-estimated (eval/val@ema1_best.json)
| seed | run | final val BCE | final val AUC | kept EMA epoch | kept EMA val AUC | kept EMA val BCE | kept - final val AUC | auc_fall_max (epoch) | active hours |
|---|---|---|---|---|---|---|---|---|---|
| 4 | i003-final/1732524321-s4 | 0.45417 | 0.88093 | 70 | 0.89856 | 0.39918 | +0.01763 | +0.00110 (55) | 1.53 |
| 5 | i003-final/1732524321-s5 | 0.45515 | 0.88024 | 70 | 0.89882 | 0.39873 | +0.01859 | +0.00152 (23) | 1.51 |
| 6 | i003-final/1732524321-s6 | 0.44944 | 0.88165 | 70 | 0.89889 | 0.39858 | +0.01725 | +0.00115 (35) | 1.50 |
| 7 | i003-final/1732524321-s7 | 0.44991 | 0.88143 | 75 | 0.89880 | 0.39879 | +0.01737 | +0.00185 (21) | 1.98 |
| 8 | i003-final/1732524321-s8 | 0.45174 | 0.88116 | 70 | 0.89886 | 0.39865 | +0.01770 | +0.00119 (27) | 1.49 |
| 5-seed mean ± SD | | 0.45208 ± 0.00253 | 0.88108 ± 0.00054 | | 0.89878 ± 0.00013 | 0.39879 ± 0.00023 | +0.01771 | | |

2. Rule 1, I003's issue metric per seed (the 120 per-epoch val evaluations and the 2,000-step running training BCE records of metrics.jsonl; a seed fails at a val AUC below 0.6 or a record at or above 0.68 after epoch 1, or at auc_fall_max 0.05 or more)
   seed 4: val AUC below 0.6 after epoch 1: none; running training BCE records at or above 0.68 after epoch 1: none; auc_fall_max +0.00110 at epoch 55 -> passes
   seed 5: val AUC below 0.6 after epoch 1: none; running training BCE records at or above 0.68 after epoch 1: none; auc_fall_max +0.00152 at epoch 23 -> passes
   seed 6: val AUC below 0.6 after epoch 1: none; running training BCE records at or above 0.68 after epoch 1: none; auc_fall_max +0.00115 at epoch 35 -> passes
   seed 7: val AUC below 0.6 after epoch 1: none; running training BCE records at or above 0.68 after epoch 1: none; auc_fall_max +0.00185 at epoch 21 -> passes
   seed 8: val AUC below 0.6 after epoch 1: none; running training BCE records at or above 0.68 after epoch 1: none; auc_fall_max +0.00119 at epoch 27 -> passes
   failed: 0 of 5
   RULE 1 -> SUPPORTED
   stated with it (E022's seeds 4-8, recomputed from their metrics.jsonl): failed in 2 (seeds 7, 8): seed 7 collapsed, auc_fall_max 0.2710 at epoch 41; seed 8 0.0760 at epoch 33. With 2 of the configuration's 8 runs failing and 1 collapsing, five seeds without a failure occur with probability 0.24 and without a collapse with 0.51 if BatchNorm did nothing.

3. Rule 2, the primary metric against E022: the five-seed mean val AUC of the checkpoint rule 3 keeps (item 4: ema1_best, eval/val@ema1_best.json) against E022's at its registered checkpoint (ema1_best, seeds 4-8)
   E028 0.89878 ± 0.00013 against E022's mean 0.89139 minus one seed SD 0.00180, 0.88959: at least that: yes
   RULE 2 -> PASSES
   beside it, not decisive: the paired difference by seed (E028 - E022): s4 +0.00706, s5 +0.00631, s6 +0.00588, s7 +0.01041, s8 +0.00732; mean +0.00740, 95% CI [+0.00519, +0.00960]; t = 9.30, df = 4, two-sided p = 0.000745 -> "higher than E022 on validation"

4. Rule 3, the checkpoint kept (validation files only; candidates ema1_best and final)
   kept EMA - final weights, val AUC per seed: s4 +0.01763, s5 +0.01859, s6 +0.01725, s7 +0.01737, s8 +0.01770; every seed >= 0.001: yes; five-seed mean +0.01771 > 0.002: yes
   RULE 3 -> the kept EMA (checkpoint ema1_best)
   optimism of the kept EMA's val AUC (raw maximum over 120 readouts - maximum of the quartic fit to epochs 61-120, 0.01-epoch grid): s4 +0.000004 (fit max 0.89855 at epoch 61.00), s5 -0.000007 (fit max 0.89883 at epoch 61.00), s6 -0.000046 (fit max 0.89894 at epoch 61.00), s7 -0.000100 (fit max 0.89890 at epoch 61.00), s8 -0.000026 (fit max 0.89888 at epoch 61.00)

5. I003 -> RESOLVED FOR ITS FINAL CONFIGURATION (rule 1 supported, rule 2 passes)

6. Reported beside the rules, not decisive
   a. Per seed, the live weights: peak val AUC (first epoch with the highest), final val AUC (epoch 120) and the decline between them
   seed 4: peak 0.89136 at epoch 86, final 0.88093, decline +0.01043
   seed 5: peak 0.89137 at epoch 80, final 0.88024, decline +0.01113
   seed 6: peak 0.89195 at epoch 87, final 0.88165, decline +0.01031
   seed 7: peak 0.89166 at epoch 81, final 0.88143, decline +0.01024
   seed 8: peak 0.89154 at epoch 86, final 0.88116, decline +0.01039
   b. Per seed: EMA-1 and EMA-5 at epoch 120 (eval/val@ema1.json, val@ema5.json) and each EMA's best reading (summary.json ema.best)
   seed 4: EMA-1 at 120 0.88134 / 0.45164, EMA-5 at 120 0.88335 / 0.44522 (val AUC / BCE); best EMA-1 0.89856 / 0.39918 at epoch 70, best EMA-5 0.89889 / 0.39864 at epoch 75
   seed 5: EMA-1 at 120 0.88065 / 0.45404, EMA-5 at 120 0.88274 / 0.44731 (val AUC / BCE); best EMA-1 0.89882 / 0.39873 at epoch 70, best EMA-5 0.89914 / 0.39821 at epoch 74
   seed 6: EMA-1 at 120 0.88209 / 0.44864, EMA-5 at 120 0.88406 / 0.44249 (val AUC / BCE); best EMA-1 0.89889 / 0.39858 at epoch 70, best EMA-5 0.89924 / 0.39803 at epoch 77
   seed 7: EMA-1 at 120 0.88195 / 0.44888, EMA-5 at 120 0.88392 / 0.44279 (val AUC / BCE); best EMA-1 0.89880 / 0.39879 at epoch 75, best EMA-5 0.89909 / 0.39824 at epoch 76
   seed 8: EMA-1 at 120 0.88150 / 0.45067, EMA-5 at 120 0.88350 / 0.44438 (val AUC / BCE); best EMA-1 0.89886 / 0.39865 at epoch 70, best EMA-5 0.89919 / 0.39815 at epoch 77
   c. Checkpoint passes on the CPU (checkpoints/last.pt and ema1_best.pt; 500,000 validation rows; 500,000 training rows from default_rng(20261213); eval mode, BatchNorm with its stored statistics)
| seed | checkpoint | val BCE | val BCE recalibrated | train BCE | gap val - train | val AUC | train AUC | AUC gap train - val |
|---|---|---|---|---|---|---|---|---|
| 4 | final | 0.45417 | 0.43130 | 0.32519 | +0.12898 | 0.88093 | 0.93433 | +0.05341 |
| 4 | ema1_best | 0.39918 | 0.39882 | 0.37900 | +0.02018 | 0.89856 | 0.90951 | +0.01095 |
| 5 | final | 0.45515 | 0.43237 | 0.32260 | +0.13255 | 0.88024 | 0.93545 | +0.05521 |
| 5 | ema1_best | 0.39873 | 0.39837 | 0.37779 | +0.02094 | 0.89882 | 0.91011 | +0.01129 |
| 6 | final | 0.44944 | 0.42982 | 0.32660 | +0.12284 | 0.88165 | 0.93379 | +0.05215 |
| 6 | ema1_best | 0.39858 | 0.39824 | 0.37907 | +0.01951 | 0.89889 | 0.90944 | +0.01055 |
| 7 | final | 0.44991 | 0.43019 | 0.32646 | +0.12345 | 0.88143 | 0.93389 | +0.05247 |
| 7 | ema1_best | 0.39879 | 0.39839 | 0.37508 | +0.02371 | 0.89880 | 0.91153 | +0.01274 |
| 8 | final | 0.45174 | 0.43081 | 0.32563 | +0.12611 | 0.88116 | 0.93421 | +0.05305 |
| 8 | ema1_best | 0.39865 | 0.39831 | 0.37854 | +0.02012 | 0.89886 | 0.90974 | +0.01089 |
| mean | final | 0.45208 | 0.43090 | 0.32530 | +0.12679 | 0.88108 | 0.93434 | +0.05326 |
| mean | ema1_best | 0.39879 | 0.39843 | 0.37790 | +0.02089 | 0.89878 | 0.91007 | +0.01128 |
   d. Share of dead units per hidden layer (largest input to the SiLU below -10 on the first 20,000 validation rows; eval mode) and of units switched off by their BatchNorm gain (|gain| below 1e-3; E025, Results) at the final weights and the kept checkpoint (ema1_best), against E022's dead shares (E022 has no BatchNorm)
| model | seed | checkpoint | dead L1 | dead L2 | dead L3 | dead L4 | dead L5 | gain off L1 | gain off L2 | gain off L3 | gain off L4 | gain off L5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E028 | 4 | final | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.5176 | 0.1445 | 0.1016 | 0.1699 | 0.6367 |
| E028 | 4 | ema1_best | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.5156 | 0.1445 | 0.1016 | 0.1719 | 0.5312 |
| E028 | 5 | final | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.5508 | 0.1328 | 0.0742 | 0.1543 | 0.4199 |
| E028 | 5 | ema1_best | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.5527 | 0.1328 | 0.0742 | 0.1543 | 0.5488 |
| E028 | 6 | final | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.5430 | 0.1562 | 0.1152 | 0.1523 | 0.5059 |
| E028 | 6 | ema1_best | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.5469 | 0.1562 | 0.1152 | 0.1523 | 0.5703 |
| E028 | 7 | final | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.5410 | 0.1348 | 0.1113 | 0.1738 | 0.6504 |
| E028 | 7 | ema1_best | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.5449 | 0.1348 | 0.1113 | 0.1738 | 0.5801 |
| E028 | 8 | final | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.5332 | 0.1406 | 0.1016 | 0.1797 | 0.7051 |
| E028 | 8 | ema1_best | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.5410 | 0.1426 | 0.1016 | 0.1797 | 0.5078 |
| E028 | mean of 5 | final | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.5371 | 0.1418 | 0.1008 | 0.1660 | 0.5836 |
| E028 | mean of 5 | ema1_best | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.5402 | 0.1422 | 0.1008 | 0.1664 | 0.5477 |
| E022 | 4 | final | 0.0000 | 0.0000 | 0.0000 | 0.0410 | 0.2617 | - | - | - | - | - |
| E022 | 4 | ema1_best | 0.0000 | 0.0000 | 0.0000 | 0.0684 | 0.2305 | - | - | - | - | - |
| E022 | 5 | final | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.1230 | - | - | - | - | - |
| E022 | 5 | ema1_best | 0.0000 | 0.0000 | 0.0000 | 0.0020 | 0.0781 | - | - | - | - | - |
| E022 | 6 | final | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.2500 | - | - | - | - | - |
| E022 | 6 | ema1_best | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.1328 | - | - | - | - | - |
| E022 | 7 | final | 0.0000 | 0.0000 | 0.0469 | 0.5254 | 0.6621 | - | - | - | - | - |
| E022 | 7 | ema1_best | 0.0000 | 0.0000 | 0.0469 | 0.5273 | 0.5273 | - | - | - | - | - |
| E022 | 8 | final | 0.0000 | 0.0000 | 0.0000 | 0.0898 | 0.2402 | - | - | - | - | - |
| E022 | 8 | ema1_best | 0.0020 | 0.0000 | 0.0000 | 0.1953 | 0.2051 | - | - | - | - | - |
| E022 | mean of 5 | final | 0.0000 | 0.0000 | 0.0094 | 0.1313 | 0.3074 | - | - | - | - | - |
| E022 | mean of 5 | ema1_best | 0.0004 | 0.0000 | 0.0094 | 0.1586 | 0.2348 | - | - | - | - | - |
| E029 | 4 | final | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.6309 | 0.3340 | 0.1250 | 0.2422 | 0.7715 |
| E029 | 4 | ema1_best | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.6367 | 0.3340 | 0.1250 | 0.2422 | 0.7461 |
| E029 | 5 | final | 0.0020 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.6641 | 0.3379 | 0.0879 | 0.2188 | 0.5527 |
| E029 | 5 | ema1_best | 0.0020 | 0.0059 | 0.0000 | 0.0000 | 0.0020 | 0.6758 | 0.3379 | 0.0898 | 0.2207 | 0.7637 |
| E029 | 6 | final | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.6289 | 0.3672 | 0.1328 | 0.2324 | 0.8105 |
| E029 | 6 | ema1_best | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.6426 | 0.3672 | 0.1328 | 0.2363 | 0.7324 |
| E029 | 7 | final | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.6426 | 0.3301 | 0.1309 | 0.2461 | 0.7676 |
| E029 | 7 | ema1_best | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.6523 | 0.3301 | 0.1309 | 0.2500 | 0.7246 |
| E029 | 8 | final | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0020 | 0.6523 | 0.3496 | 0.1250 | 0.2441 | 0.7949 |
| E029 | 8 | ema1_best | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0020 | 0.6602 | 0.3496 | 0.1250 | 0.2461 | 0.7090 |
| E029 | mean of 5 | final | 0.0004 | 0.0000 | 0.0000 | 0.0000 | 0.0004 | 0.6438 | 0.3438 | 0.1203 | 0.2367 | 0.7395 |
| E029 | mean of 5 | ema1_best | 0.0004 | 0.0012 | 0.0000 | 0.0000 | 0.0008 | 0.6535 | 0.3438 | 0.1207 | 0.2391 | 0.7352 |
   e. Seed 7, the step-level record over steps 388,836-392,600 (diagnostics.jsonl, 25-step windows read per step, probes every 250 steps), where E022's seed 7 collapsed on the same batches
   E028 seed 7 (i003-final/1732524321-s7): 3,765 of the 3,765 steps (steps 388,836-392,600); batch BCE mean 0.4217, highest 0.4892 at step 389,993; steps with a batch BCE at or above 0.68: 0
      largest update RMS per weight matrix: L1 1.012 (step 389,985), L2 0.981 (step 389,824), L3 1.304 (step 389,824), L4 1.215 (step 389,824), L5 3.017 (step 389,824), out 3.844 (step 389,804); steps with an update RMS of 2.3 or more in a weight matrix: 49 (first: step 388,879); largest global gradient norm of a 25-step window: 0.249
      15 probes (steps 389,000-392,500): dead share per hidden layer at step 392,500 0.000/0.000/0.000/0.000/0.000, highest over the probes 0.000/0.000/0.000/0.000/0.000; logit SD 2.342-2.503
   E022 seed 7 (E023's replay, i003-replay-final/e436bf34ef-s7): 3,765 of the 3,765 steps (steps 388,836-392,600); batch BCE mean 0.6983, highest 416.6151 at step 390,407; steps with a batch BCE at or above 0.68: 1260 (first: step 390,054)
      largest update RMS per weight matrix: L1 22.402 (step 390,407), L2 16.117 (step 390,407), L3 16.155 (step 390,407), L4 22.266 (step 390,407), L5 12.971 (step 390,407), out 15.577 (step 390,054); steps with an update RMS of 2.3 or more in a weight matrix: 65 (first: step 389,165); largest global gradient norm of a 25-step window: 2355.914
      15 probes (steps 389,000-392,500): dead share per hidden layer at step 392,500 0.000/0.066/0.459/0.920/0.996, highest over the probes 0.000/0.070/0.508/0.932/0.996; logit SD 0.000-121.245
   f. Five-seed means (120 epochs) against E025's bed D (BatchNorm at weight decay 2e-2, seeds 1-3, 40 epochs; runs/i003-wd2e-2-bn/92e932d6a4-s1..s3), descriptive
   final val AUC: E028 0.88108 ± 0.00054, bed D 0.88671 ± 0.00035, difference -0.00563
   final val BCE: E028 0.45208 ± 0.00253, bed D 0.43013 ± 0.00151, difference +0.02196
   live peak val AUC: E028 0.89158 ± 0.00025, bed D 0.89128 ± 0.00019, difference +0.00030
   live peak epoch: E028 84.0 ± 3.2, bed D 30.0 ± 0.0, difference +54.0
   peak - final val AUC: E028 0.01050 ± 0.00036, bed D 0.00457 ± 0.00034, difference +0.00593
   auc_fall_max: E028 0.00136 ± 0.00032, bed D 0.00095 ± 0.00016, difference +0.00042

7. E029, BatchNorm at weight decay 4e-2 (runs/i003-final-wd4e-2/ece0601371-s4 to -s8; no test evaluation registered): complete
| seed | run | final val AUC | kept EMA epoch | kept EMA val AUC | kept - final | live peak val AUC (epoch) | peak - final | auc_fall_max (epoch) | fails | active hours |
|---|---|---|---|---|---|---|---|---|---|---|
| 4 | i003-final-wd4e-2/ece0601371-s4 | 0.88840 | 88 | 0.89891 | +0.01051 | 0.89319 (102) | +0.00479 | +0.00278 (13) | no | 1.48 |
| 5 | i003-final-wd4e-2/ece0601371-s5 | 0.88792 | 91 | 0.89900 | +0.01108 | 0.89295 (100) | +0.00503 | +0.00613 (49) | no | 1.48 |
| 6 | i003-final-wd4e-2/ece0601371-s6 | 0.88884 | 89 | 0.89906 | +0.01022 | 0.89346 (101) | +0.00462 | +0.00323 (78) | no | 1.62 |
| 7 | i003-final-wd4e-2/ece0601371-s7 | 0.88924 | 93 | 0.89905 | +0.00982 | 0.89339 (100) | +0.00415 | +0.00521 (59) | no | 1.67 |
| 8 | i003-final-wd4e-2/ece0601371-s8 | 0.88854 | 89 | 0.89892 | +0.01038 | 0.89318 (101) | +0.00464 | +0.00796 (73) | no | 1.61 |
   rule 1 (E028's rule 1 on these five runs): 0 of 5 failed -> SUPPORTED
   E028's rule 3 on E029's own runs: kept EMA - final val AUC s4 +0.01051, s5 +0.01108, s6 +0.01022, s7 +0.00982, s8 +0.01038; every seed >= 0.001: yes; mean +0.01040 > 0.002: yes -> ema1_best
   Rule 2, paired t by seed, E029 - E028, val AUC of each experiment's kept checkpoint (E029 ema1_best, E028 ema1_best): s4 +0.00035, s5 +0.00018, s6 +0.00017, s7 +0.00026, s8 +0.00007; mean +0.00020, 95% CI [+0.00007, +0.00034]; t = 4.26, df = 4, two-sided p = 0.013
   RULE 2 -> "4e-2 higher on validation"
   beside it, not decisive: final weights mean +0.00751, 95% CI [+0.00721, +0.00781]; t = 68.95, df = 4, two-sided p = 2.65e-07 (4e-2 higher on validation); kept EMAs mean +0.00020, 95% CI [+0.00007, +0.00034]; t = 4.26, df = 4, two-sided p = 0.013 (4e-2 higher on validation)
   E029 -> SUPPORTED (rule 1 supported, rule 2 "4e-2 higher on validation")
   each EMA's best reading (summary.json ema.best, val AUC at epoch): s4 EMA-1 0.89891 at 88, EMA-5 0.89919 at 94; s5 EMA-1 0.89900 at 91, EMA-5 0.89923 at 93; s6 EMA-1 0.89906 at 89, EMA-5 0.89936 at 95; s7 EMA-1 0.89905 at 93, EMA-5 0.89935 at 95; s8 EMA-1 0.89892 at 89, EMA-5 0.89918 at 94
   dead units per hidden layer at the final weights and the kept checkpoint: item 6d (rows E029)

8. Next (E028, Test part): copy this output into the record's Results and commit it, with the user's approval, before any test command; then the one registered test evaluation:
   python -m higgs.evaluate i003-final/1732524321-s4 i003-final/1732524321-s5 i003-final/1732524321-s6 i003-final/1732524321-s7 i003-final/1732524321-s8 --split test --checkpoint ema1_best --reason "E028 (I003 final model): pre-registered 5-seed test evaluation of the 1-epoch weight EMA at its best validation AUC with BatchNorm statistics re-estimated (checkpoint ema1_best), I002's final configuration with BatchNorm, against E022"
   E029 registers no test evaluation.

Stated with every comparison against E022, E003, Table 1 or Suppl. Table 3 (E028, Disclosed with the result, verbatim):
  - Checkpoint, if rule 3 keeps the EMA: the final model is the 1-epoch weight EMA kept at its best validation AUC, with BatchNorm statistics re-estimated on 262,144 training rows (checkpoint ema1_best), a weight average within one run selected on validation, not an ensemble; E003's DN and the paper's networks are evaluated at their final weights.
  - Compute: 1,071,105 parameters against 1,065,985 for E022, 279,901 for E003's DN and 370,201 for the "DN 6 layers" of Suppl. Table 3; 120 epochs at batch 1024; the active hours per seed as measured.
  - Selection: BatchNorm was chosen on seeds 1-3 at 40 epochs by the screen's rule, fixed before its runs, among three fixes (E024-E026); seeds 4-8 chose nothing but the checkpoint, by rule 3 on validation, before the test look.
  - Test history: E022's configuration, this experiment's baseline, was evaluated on test on 2026-12-15 (five ledger entries) before I003's screen was designed, so its test AUCs were known when the screen's rules were written; BatchNorm was chosen by a rule on validation fixed before the screen's runs.
  - Weight decay 2e-2 was tuned without normalization (I002) and kept to isolate BatchNorm; with BatchNorm at 40 epochs, 4e-2 gave a higher val AUC than 2e-2 on seeds 1-3 (+0.0050, paired p = 0.0009), an observation the screen did not register (E029).
  - Suppl. Table 3 gives no spread or run count for 0.893; it is treated as exact.
  Measured beside them: active hours per seed s4 1.53, s5 1.51, s6 1.50, s7 1.98, s8 1.49.

wrote /private/tmp/claude-501/s/086045295082/scratchpad/i003final/readout_validation.json
```

`labmind compare i003-final i003-final-wd4e-2 i002-final --baseline i002-final --also val_auc_fall_max --also auc_ema1` (2026-12-17), not a registered readout: it reads each run at its best live val AUC epoch, not at the final weights or the kept EMA (I004), and its `val_auc_ema1` is the EMA-1 at that epoch:

```text
grp  config    experiment         n  states       best val_auc       val_auc_fall_max @sel  val_auc_ema1 @sel  test  epochs  time/run  model.norm  optim.weight_decay
---  --------  -----------------  -  -----------  -----------------  ---------------------  -----------------  ----  ------  --------  ----------  ------------------
A    17325243  i003-final         5  completed:5  0.8916 ± 2.46e-04  0.0014 ± 3.19e-04      0.8979 ± 5.26e-04  -     120     1h36m     batch       0.02
B    ece06013  i003-final-wd4e-2  5  completed:5  0.8932 ± 2.00e-04  0.0051 ± 0.0021        0.8976 ± 3.86e-04  -     120     1h34m     batch       0.04
C    e436bf34  i002-final         5  completed:5  0.8882 ± 7.73e-04  -                      0.8898 ± 0.0018    -     120     1h17m     none        0.02
A vs C: val_auc diff +0.00341 (Welch p=0.000285)
A vs C: val_auc_ema1 @sel diff +0.00802 (Welch p=0.000323)
B vs C: val_auc diff +0.00507 (Welch p=6.29e-05)
B vs C: val_auc_ema1 @sel diff +0.00781 (Welch p=0.000475)
@sel: read at the evaluation where val_auc is best (the checkpoint selection keeps)
```

### Test part (2026-12-17, after the registered evaluation)
The validation part, with the rigor review's fixes and the analysis, was committed as 15ff745 (branch
i003-final-report) at 20:01:51 UTC with the user's approval, before any test look. The registered evaluation ran once,
10 s later, from the project root in the venv, exactly as registered (the five explicit run ids, `--checkpoint
ema1_best`, the registered reason; default device, the MPS GPU, beside q007). The ledger records one access per run at
20:02:01-20:02:09 UTC, 19 test accesses in the project. Test AUC per seed: 0.89881, 0.89916, 0.89900, 0.89908,
0.89920. The readout (`analysis/i003_final_readout.py --threads 3`, unchanged since 2bd3a17; exit 0, 20:02 UTC)
printed, verbatim:

```text
E028 registered test readout (checkpoint ema1_best, by rule 3 recomputed from the validation files: kept EMA - final val AUC per seed +0.01763, +0.01859, +0.01725, +0.01737, +0.01770, mean +0.01771)

test-set accesses in the ledger: 19 (registered: 19, or 24 with E004's registered evaluation; expected here 19); test rows (n, positive fraction): [(500000, 0.529014)]

| seed | run | checkpoint epoch | test AUC [95% DeLong CI] | val AUC (same checkpoint) | test - val | E022 test AUC | E028 - E022, paired DeLong [95% CI], p | active hours |
|---|---|---|---|---|---|---|---|---|
| 4 | i003-final/1732524321-s4 | 70 | 0.8988 [0.8980, 0.8996] | 0.8986 | +0.0003 | 0.8917 | +0.0071 [+0.0068, +0.0074], p 0 | 1.53 |
| 5 | i003-final/1732524321-s5 | 70 | 0.8992 [0.8983, 0.9000] | 0.8988 | +0.0003 | 0.8927 | +0.0065 [+0.0062, +0.0068], p 0 | 1.51 |
| 6 | i003-final/1732524321-s6 | 70 | 0.8990 [0.8982, 0.8998] | 0.8989 | +0.0001 | 0.8934 | +0.0056 [+0.0053, +0.0059], p 4.47e-291 | 1.50 |
| 7 | i003-final/1732524321-s7 | 75 | 0.8991 [0.8982, 0.8999] | 0.8988 | +0.0003 | 0.8886 | +0.0104 [+0.0101, +0.0108], p 0 | 1.98 |
| 8 | i003-final/1732524321-s8 | 70 | 0.8992 [0.8984, 0.9000] | 0.8989 | +0.0003 | 0.8921 | +0.0071 [+0.0067, +0.0074], p 0 | 1.49 |
| 5-seed mean ± SD | | | 0.8991 ± 0.0002 | | +0.0003 ± 0.0001 | | | |

Test rule: the paired t-test by seed, two-sided, of the five test AUCs against E022's (seeds 4-8, their eval/test@ema1_best.json)
   per seed (E028 - E022): s4 +0.00712, s5 +0.00647, s6 +0.00563, s7 +0.01043, s8 +0.00706; mean paired difference +0.00734, 95% CI [+0.00508, +0.00961]; t = 9.00, df = 4, two-sided p = 0.000845
   TEST RULE -> "Above E022 on test"

Table 1 DN/complete, 0.885 ± 0.002 over five initializations (descriptive, Welch's t as in E003): difference +0.01405, 95% CI [+0.01157, +0.01653]; t = 15.66, df = 4.05, two-sided p = 8.94e-05
Suppl. Table 3, "DN 6 layers" on complete features, 0.893 (one value, treated as exact): one-sample t = 86.28, df = 4, two-sided p = 1.08e-07; difference +0.00605, 95% CI [+0.00586, +0.00624]
   WORDING (binding) -> "above 0.893"

E004's registered evaluation does not exist yet.
OBJECTIVE 2 (TASK.md) -> the claim waits for E004's registered evaluation (our own five-seed measurement of the "DN 6 layers"), which does not exist yet.
   The claim needs the rigor review.

Disclosed with the result (E028 record, verbatim):
  - Checkpoint, if rule 3 keeps the EMA: the final model is the 1-epoch weight EMA kept at its best validation AUC, with BatchNorm statistics re-estimated on 262,144 training rows (checkpoint ema1_best), a weight average within one run selected on validation, not an ensemble; E003's DN and the paper's networks are evaluated at their final weights.
  - Compute: 1,071,105 parameters against 1,065,985 for E022, 279,901 for E003's DN and 370,201 for the "DN 6 layers" of Suppl. Table 3; 120 epochs at batch 1024; the active hours per seed as measured.
  - Selection: BatchNorm was chosen on seeds 1-3 at 40 epochs by the screen's rule, fixed before its runs, among three fixes (E024-E026); seeds 4-8 chose nothing but the checkpoint, by rule 3 on validation, before the test look.
  - Test history: E022's configuration, this experiment's baseline, was evaluated on test on 2026-12-15 (five ledger entries) before I003's screen was designed, so its test AUCs were known when the screen's rules were written; BatchNorm was chosen by a rule on validation fixed before the screen's runs.
  - Weight decay 2e-2 was tuned without normalization (I002) and kept to isolate BatchNorm; with BatchNorm at 40 epochs, 4e-2 gave a higher val AUC than 2e-2 on seeds 1-3 (+0.0050, paired p = 0.0009), an observation the screen did not register (E029).
  - Suppl. Table 3 gives no spread or run count for 0.893; it is treated as exact.
  Measured beside them: active hours per seed s4 1.53, s5 1.51, s6 1.50, s7 1.98, s8 1.49.
  Test history, as the ledger records it: 14 test accesses before this evaluation (E001 4: baldi2014-dn-all-200/e5ba492053-s1 (final and es_trigger), baldi2014-dn-all-200/e5ba492053-s2 (final and es_trigger); E003 5: baldi2014-dn-all-published/21642f2c1e-s1 (final), baldi2014-dn-all-published/21642f2c1e-s2 (final), baldi2014-dn-all-published/21642f2c1e-s3 (final), baldi2014-dn-all-published/21642f2c1e-s4 (final), baldi2014-dn-all-published/21642f2c1e-s5 (final); E022 5: i002-final/e436bf34ef-s4 (ema1_best), i002-final/e436bf34ef-s5 (ema1_best), i002-final/e436bf34ef-s6 (ema1_best), i002-final/e436bf34ef-s7 (ema1_best), i002-final/e436bf34ef-s8 (ema1_best)); this evaluation adds 5 (checkpoint ema1_best of i003-final/1732524321-s4 to -s8, with the registered reason).

wrote /private/tmp/claude-501/s/086045295082/scratchpad/i003final/readout_test.json
```

Evaluation noise beside the p-values, as the amendment of 2026-12-17 requires (the readout predates the amendment and
does not print it). Post hoc, from `python analysis/i003_final_test_noise.py --threads 3`, which reads the score files
of the registered evaluations (E028's and E022's `eval/test@ema1_best_scores.npz`; no model evaluated, no test access)
and computes DeLong's covariance from sorted scores, independently of the rigor review's rank-based code, with the same
results. The t-tests above use the variance between seeds only. The five runs are scored on the same 500,000 test rows
and their DeLong errors correlate at 0.961 to 0.965 between seeds, so the evaluation SE of the five-seed mean test AUC
is 0.000417 (bound, the mean per-seed SE: 0.000423), 5.9 times the seed SE of the mean, 0.000070; more seeds would not
reduce it. The margin over 0.893, +0.00605, is 14.5 evaluation SEs, above the registered threshold of two (0.00085 on
test), so by the registration it is robust to the draw of test rows. For the paired comparison with E022 the
evaluation SE of the mean paired difference is 0.000112, against a seed SE of 0.000816. The per-seed DeLong p-values
printed as `p 0` underflow double precision: z = 36.5 to 57.4, log10 p = −290.3 to −716.1, so p < 1e-290.

Further post hoc readings from the same script, asked for by the rigor review of the test claims. The comparison with
E022 holds at the checkpoints the two experiments keep, the 1-epoch EMA at epochs 70-75 for E028 and 87-99 for E022
(summary.json and the test files agree); at the final weights E028 lies 0.00667 below E022 on validation (0.88108 ±
0.00054 against 0.88775 ± 0.00059). E022's collapsed seed 7 gives the largest difference, +0.01043; without it the mean
is +0.00657 (+0.00563 to +0.00712; t = 19.02, df 3, p = 0.00032). The p = 1.08e-7 against 0.893 measures the distance
from that number and leaves out the spread of the paper's network between initializations; if 0.893 carried the
spread of Table 1's DN (SD 0.002 over five), Welch's test would give t = 6.74, df 4.05, p = 0.0024. Compute: E028
trained 1,071,105 parameters for 120 epochs, E003's DN 279,901 for 843-893 epochs and E004's 6-layer DN 370,201 for
903 and 804 epochs (its two finished seeds); counted as parameters times rows seen, E028 used 0.51-0.54 of E003's
training arithmetic and 0.38-0.43 of E004's, in 1.49-1.53 active hours per seed (seed 7, with diagnostics, 1.98)
against E003's 9.81-13.89, whose batch of 100 rows is overhead-bound on this GPU.

Rigor review of the test claims (2026-12-17, after the evaluation): ACCEPT WITH CAVEATS. Hygiene passes: one access
per run, with the registered reason and checkpoint; the five checkpoints' SHA-256s equal those recorded before the test
look; the same 500,000 test rows (positive fraction 0.529014) in all ten files of E028 and E022; 15ff745 committed 10 s
before the first access; no change to the readout, `src/` or `configs/` since 2bd3a17; no test file outside E001, E003,
E022 and these five runs. All statistics reproduce with the reviewer's own code. Required: this evaluation-noise
statement, and in the report the compute comparison, what the p-value against 0.893 measures, the checkpoint qualifier
of the comparison with E022, and objective 2 written as not yet claimed (report section 5 and Summary). It also found
that labmind writes no ledger entry when `labmind delong` or `labmind ensemble` reads a `test@<checkpoint>` split
(agenda, Open questions 6); it found no such read in the project.

### Addendum, 2026-12-21: objective 2, after E004's registered evaluation
E004's registered test evaluation ran on 2026-12-21 at 08:10 CST (ledger entries 23-27; E004, Results, Test part):
five-seed test AUC 0.88965 ± 0.00113. The readout above, unchanged since 2bd3a17 (`--selftest` passed, 73 checks,
08:26 CST), was run again in its test mode at 08:26 CST: `.venv.nosync/bin/python analysis/i003_final_readout.py
--threads 3 --json reports/I003-deep-modern-mlp-collapses-to-constant/tables/e028_test_readout_after_e004.json`
(exit 0; printout in `e028_test_readout_after_e004.txt` beside it). It reads the recorded test files and the ledger
and evaluates nothing. Against the printout of 2026-12-17 above, only these lines differ: the flags (27 accesses
against the 24 expected; E045's three entries at `ema1_best`, 2026-12-20), the ledger-count line, the test-history
line (which now adds that E004's evaluation and E045's three accesses came after this one) and the two lines on E004,
verbatim:

```text
E004's registered evaluation (the "DN 6 layers" measured by us, five seeds): E028 - E004 +0.00940, 95% CI [+0.00800, +0.01079]; t = 18.41, df = 4.15, two-sided p = 3.86e-05
OBJECTIVE 2 (TASK.md) -> above 0.893 and above E004's test AUCs, both with p < 0.05: it may be claimed only if the rigor review accepts it.
```

Condition (iii), the rigor review (2026-12-21, after E004's look): the claim is accepted under this rule with the
wording of the agenda's Objective 2. That wording states the checkpoint policy (E028's 1-epoch EMA kept at its best
validation AUC, against the final weights of the paper's networks and of E004; the user's decision of 2026-12-15), the
compute (2.89 times the 6-layer DN's parameters and 2.88 times its multiply-adds per event, at 0.38-0.44 of one E004
seed's training arithmetic, parameters times rows seen, now over all five seeds) and the test history (27 accesses;
three final models evaluated in turn, E022, E028 and E045, each chosen on validation and evaluated once, with E022's
test AUCs known when I003's screen was designed and E028's when E045 was designed). Objective 2 is met by this
experiment on 2026-12-21. Post hoc (`analysis/e004_test_posthoc.py`, section 6): with both evaluation SEs added as if
independent (conservative, since the runs share the test rows) the difference is 11.8 SEs (SE 0.000795).

## Analysis
*2026-12-17, validation only; no test file was read. Every number below is printed by
`analysis/i003_final_diagnosis.py` (its section in brackets), which re-reads the logs and checkpoints of E028, E029
and E022 (seeds 4-8) on the CPU; its readouts reproduce every logged val AUC to 1.2e-8 [2]. Figures:
`reports/I003-deep-modern-mlp-collapses-to-constant/figures/i003-final-curves` and `i003-final-mechanism` [6].*

Rules 1-3 were met as registered (Results), and nothing below changes them. Rule 3's EMA sidesteps a late decline of
the network that this section measures; the last paragraph checks the kept EMA's statistics (I005).

**Memorization during the anneal [1, 2].** The 1-epoch EMA peaks at epoch 71.0 ± 2.2 (seeds 4-8: 70, 70, 70, 75, 70),
with the lr still at 0.365 of its peak and 10.7% of the schedule's lr integral to come, the live weights at 84.0 ± 3.2
(lr 0.212), within two epochs of each seed's lowest live val BCE. To epoch 120 the val AUC falls 0.01728 ± 0.00055 (EMA-1),
0.01560 ± 0.00050 (EMA-5) and 0.01050 ± 0.00036 (live weights); E022, the same network without normalization, falls
0.00352 ± 0.00154, 0.00269 ± 0.00136 and 0.00042 ± 0.00035 from later peaks (EMA-1 at epoch 90.6, lr 0.148; live at
107.0, lr 0.040). The fit to the training rows tightens ever faster: the running training BCE falls 0.0048 in epochs
50-60 and 0.0202 in epochs 100-110 (E022: 0.009-0.010 per ten epochs from epoch 50 to 110). At fixed weights (500,000 training
rows, eval mode) the gap val BCE - train BCE grows from 0.0209 at the kept EMA to 0.0295 at the live peak, 0.0479 at
es_trigger (epoch 93.4) and 0.1268 at epoch 120, where the training AUC is 0.9343 against 0.8811 on validation (E022:
0.0174 at its kept EMA, 0.0372 at epoch 120). Of the val BCE rise from the kept EMA to the final weights (+0.0533),
+0.0326 (61%) survives isotonic recalibration fitted on the other half of the validation rows, a loss of ranking, and
+0.0207 (39%) is calibration (Platt slope 0.984 to 0.683, logit SD 2.68 to 3.57).

**Diffuse, not concentrated [3].** Over deciles of a reference score (the mean logit of the five kept EMAs) the final
weights' val BCE is 12-14% above the kept EMA's in every decile, so the ambiguous deciles 3-7 carry 76% of the excess;
the AUC is lost where positives of deciles 5-9 and negatives of deciles 2-6 change places [3a]. Over rows, the 10% with
the largest rise carry 77.5% of the gross rise, as in E022's much smaller late change (74.8%); the gross rise, 0.128
per row (2.7 times E022's), is offset by a gross fall of 0.075, and the rows misclassified with |logit| > 2 double
(2.1% to 4.4% of the rows) and carry 44% of the rise [3d]. The relative excess is largest in sparse tails (+24% in the
top jet1_pt decile against +11% in its middle deciles; +16% in the outer deciles of lepton_eta and the lowest of m_bb)
and flat over the azimuthal angle jet1_phi (+13-14%) [3c]. No single feature explains the logit change (correlation
ratio at most 0.029, m_bb) [3d], but the function roughens: input-gradient sensitivity grows 1.5-2.9 times per feature
while the logit SD grows 1.33 times, most for the four b-tags (2.8-2.9) and the azimuthal angles (1.8-2.1), least for
m_bb, m_jj and m_jjj (1.5-1.7). Neither feature group carries it: the low-level share of the sensitivity moves from
0.655 to 0.680, while the permutation importance rises most for m_wbb (+0.067) and m_wwbb (+0.052) [3b].

**Mechanism [4].** With BatchNorm before each SiLU, a hidden layer's output does not change with the scale of its
incoming weights (card arxiv:1502.03167, l.479-481: "backpropagation through a layer is unaffected by the scale of its
parameters"). AdamW's decoupled decay, which multiplies the weights by 1 - lr x wd at every step (card arxiv:2405.13698,
Eq. `eq:adamw`) and here acts on the weight matrices only, then no longer shrinks the function in those layers; it sets
the weights' norm against the updates. Measured:
1. The hidden norms follow the norm recursion of a scale-invariant matrix under AdamW, |W|^2 <- (1 - lr wd)^2 |W|^2 +
   lr^2 D rho^2 (rho the update RMS, logged at every step of seed 7; derived in the script's docstring, not taken from
   a source). Started at each seed's initialization, with each run's rho (seed 7's, scaled per layer by the run's
   final AdamW state), it reproduces layers 2-4 at every live checkpoint at a constant 1.04-1.25 times, and E029's at
   twice the decay with the same offsets (1.04-1.29); layer 1 runs 1.65-1.92 times above it [4d]. From the kept EMA to
   epoch 120 the hidden norms fall to 0.40-0.45 of their value (E022: 0.81-0.85 in layers 2-4) [4a].
2. The effective angular step of these layers per update, lr sqrt(D) rho / |W|, therefore anneals more slowly than
   the lr: at epoch 90 it is 0.38 of its epoch-30 value against 0.18 for the lr, at epoch 100 0.22 against 0.08 [4d].
   From the live peak to epoch 120 layers 2-4 still turn 28-32 degrees (E029 16-20, E022 5-7 over its shorter span)
   [4b], at a flat update RMS (layer 2 0.632-0.644 from epoch 30 on, seed 7) while the scale-free gradient |g| |W| of
   layer 3 rises 2.5 times from the kept EMA's epoch to 120 [4c].
3. The onset follows the effective step more closely than the lr: E029's EMA-1 peak comes at 0.41 times E028's lr but
   at 0.86 times its effective step (0.0059 against 0.0068 rad per update, layers 2-4; 1.01 times with seed 7's rho
   for both), its live peak at 0.31 times the lr and 0.70 times the step [4d]. Not at a fixed step, though: E025's
   40-epoch bed D (weight decay 2e-2) peaks at 0.0034 against E028's 0.0049 [4d].
4. The output layer, decayed but not scale-invariant, grows after the onset: |w_out| by 1.76 and the output scale
   |gain_5 * w_out| by 2.22 times from the kept EMA to epoch 120 [4a], the overconfidence above.
5. Not involved: units switched off by their gain (seed 7: frozen in layers 1-4 from epochs 16-36 on, within 0.01 of
   their final shares; layer 5's share fluctuates 0.23-0.77 after epoch 35) [4c]; the mean |gain| (changes of at most 0.05) [4a];
   dead units (none, Results 6d); the BatchNorm statistics (re-estimated on fresh rows, the live weights' val AUC moves
   by +0.00011 to +0.00047) [4f].
Open: whether the slow anneal of the effective step causes the memorization or only times it. These runs do not
separate it from two other differences to E022: the hidden layers lost the direct shrinking of the function that the
decay gives an unnormalized network, and the output scale grows. Since the step at the onset depends on the schedule's
length (bed D), it is not a threshold either.

**Why the kept EMA leads the live peak by 0.0072 [1, 4f].** Not a larger averaging gain: at matched epochs the
1-epoch EMA leads the live weights by as much as in E022 (epoch 70 +0.0088 against +0.0089, 80 +0.0072 against
+0.0070, 90 +0.0053 against +0.0049). The live weights peak earlier: at epoch 84 (lr 0.21) averaging still adds
+0.0060 and re-estimated statistics +0.0002, and the EMA's own earlier peak adds +0.0009; E022's live weights peak at
epoch 107 (lr 0.04), where averaging adds +0.0017, and its EMA's earlier peak +0.0016 (lead +0.0032).

**The kept EMA's statistics (I005) [5].** Re-estimated on training rows the run never used for them, two draws of
262,144 rows and one of 2,097,152, the kept EMA checkpoints of E028 and E029 read within 0.000013 val AUC and 0.000040
val BCE of their logged readouts (E028's five-seed mean 0.89878, 0.89878 and 0.89879 against the logged 0.89878); the stored statistics
read on the CPU, and their re-estimation on the original rows, reproduce the logged readouts exactly. Rule 3's choice
and rule 2's number do not depend on the rows drawn for the statistics. At epoch 120, the only epoch at which the old
code's readout can be rebuilt, it would have read E028's 1-epoch EMA 0.0009-0.0015 and its 5-epoch EMA 0.020-0.024
too low.

**Anomalies.** None. All ten runs of q013 record `stop_reason: early_stopping` at epoch 120: the patience rule, held
back by `min_epochs: 120`, fired at the last epoch, so every run trained the full schedule.

## Follow-ups
- Test (2026-12-17, the registered evaluation, Results): test AUC 0.89905 ± 0.00016 at the kept EMA; "above E022 on
  test" (+0.00734, 95% CI +0.00508 to +0.00961, paired t p = 0.0008) and "above 0.893" (+0.00605, 95% CI +0.00586 to
  +0.00624); the margin over 0.893 is 14.5 evaluation standard errors of the five-seed mean (0.000417), and the
  comparison with E022 holds at the kept checkpoints (Results, post hoc readings). Rigor review of the test claims:
  accept with caveats. Objective 2 is not yet claimed: it waits for E004's registered evaluation (q007), the Welch
  comparison with it, and a rigor review.
- The late decline of the BatchNorm network (Analysis): issue I006-batchnorm-mlp-memorizes-late-in-the-cosi, with its
  metric auc_ema1_drop (E028 0.01728 ± 0.00055).
- The 5-epoch EMA's best validation reading lies 0.00033 above the kept 1-epoch EMA (0.89911 against 0.89878); a
  later final model can register it as its checkpoint before its runs.
- BatchNorm at depth 8 (the title of I003) and LayerNorm over 120 epochs are untested.

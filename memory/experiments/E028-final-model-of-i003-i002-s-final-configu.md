---
type: experiment
id: E028-final-model-of-i003-i002-s-final-configu
title: 'Final model of I003: I002''s final configuration with BatchNorm before each
  SiLU, 120 epochs, five seeds, pre-registered test evaluation'
status: queued
result: pending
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
runs: []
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
<!-- Paste `labmind compare` output: effect size with uncertainty, cost. -->

## Analysis
<!-- Why it worked or failed; anomalies; whether the decision rule was met. -->

## Follow-ups

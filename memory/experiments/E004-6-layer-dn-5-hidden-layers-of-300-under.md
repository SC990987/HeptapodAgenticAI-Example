---
type: experiment
id: E004-6-layer-dn-5-hidden-layers-of-300-under
title: 6-layer DN (5 hidden layers of 300) under the authors' 2014 stopping rule,
  5 seeds, pre-registered test evaluation
status: queued
result: pending
hypothesis: 'Under the authors'' 2014 stopping rule the 6-layer DN on complete features
  reproduces Suppl. Table 3: the five-seed mean test AUC of the final weights lies
  within 0.004 of 0.893; on validation it exceeds the 4-layer DN of E003 (0.8831 +-
  0.0018)'
stage: confirmation
baseline: E003-final-model-paper-protocol-dn-trained-to
runs: []
queue: queue/q007-dn6-published.yaml
sources: ['arxiv:1402.4735']
tags: [reproduction, baldi2014, dn6, objective-2]
date: '2026-12-13'
---

## Hypothesis and prediction
Objective 2 is to beat the paper's best network, the DN with 6 layers (5 hidden layers of 300) at test AUC 0.893
on complete features (Suppl. Table 3, `tab:auc_higgs_layers`; card `arxiv:1402.4735`, Published results). That
table gives single values with no spread or run count, and the paper's text says that "additional hidden layers
significantly increased training time without noticeably increasing performance" (Results, Deep Learning; card
Claims and Ambiguities 3), while the table shows +0.008 over the 4-hidden-layer DN (0.893 against 0.885). E003
reproduced the 4-hidden-layer DN under the authors' 2014 stopping rule (five-seed test AUC 0.8836 ± 0.0019, val
0.8831 ± 0.0018). This experiment measures the 6-layer DN under the same rule with five seeds: the number
objective 2 must beat, with its spread, on our hardware and seeds.

Prediction: the five-seed mean test AUC lies within 0.004 of 0.893, and the validation AUC exceeds E003's.

Decision rules, fixed 2026-12-13 before any run of this configuration exists. This experiment is not conditioned
on any other result: it runs whatever the modern screens (E006-E010) show.

Protocol checkpoint: the final weights at the 200th MonitorBased stop signal on `valid_objective` (the authors'
2014 rule), or at epoch 1000 if the cap comes first, as in E003. Read `eval/val.json` / `summary.final_val_auc`
and the test evaluation of `--checkpoint final`, never `labmind compare`'s "best" column.

Validation rule (does depth help under the 2014 rule?), applied when all five runs have finished:
- Welch's t-test of the five val AUCs at the protocol checkpoint against E003's five (0.8831 ± 0.0018; E003,
  Results). "Depth helps on validation" if the difference is positive with two-sided p < 0.05; "Depth hurts on
  validation" if it is negative with two-sided p < 0.05; otherwise "no depth effect detectable with 5 seeds".
  Report the difference with its 95% CI either way. Power: with seed SDs near 0.0018 in both arms the 95% CI
  reaches about 0.0026 on each side of the difference, so only differences beyond about 0.0026 can be detected
  (the paper's +0.008 could). Amended 2026-12-13, before any run of this configuration: the first wording named
  only the positive case.

Primary rule (test split):
- One evaluation of the five final checkpoints, after all five runs have finished and the validation part is
  analyzed, whatever its outcome, with explicit run ids (Setup). Reason: "E004: pre-registered 5-seed test
  evaluation of the 6-layer DN under the authors' 2014 stopping rule against Suppl. Table 3 DN 6 layers/complete
  (0.893)".
- **Reproduced** if the five-seed mean test AUC lies within 0.004 of 0.893 (0.889 to 0.897, bounds included).
- **Below 0.889:** not reproduced; the target for objective 2 stays the published 0.893, and our measured value
  is reported beside it in every comparison.
- **Above 0.897:** check the split and the protocol before believing it (E001's rule); no claim until checked.
- Reporting rules, binding on the wording of any claim. Suppl. Table 3 gives one value with no spread or run
  count, so it is treated as an exact reference value and no Welch test against it is possible:
  - Always report the one-sample t of the five test AUCs against 0.893 (df 4), its two-sided p and the 95% CI of
    the difference.
  - Say "consistent with Suppl. Table 3" only if the difference is within 0.004 and p >= 0.05. Within 0.004 but
    p < 0.05: "within the pre-registered tolerance but significantly below (or above) the published single value
    (p = ..., n = 5; the published value has no stated spread)".
  - Say "equivalent within ±0.004" only if the 90% CI of the difference lies inside ±0.004.
  - Seed spread, descriptive: the five-seed test SD with its 95% CI (chi-square, df 4).
- The readout is code: `analysis/e004_test_readout.py`, written with this registration, checked on synthetic
  numbers (`--selftest`) and committed with the user's approval before the test evaluation (CLAUDE.md, Rules).

Not evaluated on the test split: the EMA, `post2015`, `best` and `es_trigger` checkpoints and the snapshots. Never
pass the experiment name `baldi2014-dn6-all-published` to `higgs.evaluate`: a name resolves to every run in its
folder.

Disclosed with the result:
- Test history: 9 test accesses before this experiment (E001 4, E003 5); this evaluation adds 5. Every selection
  used validation only.
- Suppl. Table 3 gives no spread or run count; whether 0.893 is one run, a mean or a best of several is unknown
  (agenda, Open questions 3).
- 370,201 parameters, computed for 28-300x5-1 (the table gives no counts); MPS float32, while the paper does not
  state its precision; the protocol differences that remain from E003 (precision, the unknown data file of the
  published runs, the published runs not being the released scripts unchanged; card Ambiguities 8-10).
- The weight EMAs and the snapshots every 10 epochs are diagnostics that do not change training (E005 uses the
  snapshots).

## Setup
- Config `configs/baldi2014/dn6_all_published.yaml` (hash 0e71ceec0f): `dn_all_published.yaml` with five hidden
  layers of 300 (370,201 parameters), trained from scratch; against it only `model.widths` changes the run id
  (`tests/test_configs.py`). Weight EMAs with windows of 1, 5 and 20 epochs as in E003, and a snapshot every 10
  epochs, all kept (E005).
- Runs `baldi2014-dn6-all-published/0e71ceec0f-s1` to `-s5`, seeds 1-5, queue `queue/q007-dn6-published.yaml` (one
  entry per seed).
- Full fidelity: train rows [0, 10M), validation [10M, 10.5M), test [10.5M, 11M); MPS, float32. E003's seeds were
  continuations from epoch 200 and these train in one piece; a continuation equals an uninterrupted run of its seed
  in weights, momentum buffers and RNG at epoch 200 (E003, Setup). Only the EMAs differ: they start at epoch 0
  here, at 200 there, and are diagnostics.
- Test command, after all five runs have finished and the validation part is analyzed:
  `python -m higgs.evaluate baldi2014-dn6-all-published/0e71ceec0f-s1 baldi2014-dn6-all-published/0e71ceec0f-s2
  baldi2014-dn6-all-published/0e71ceec0f-s3 baldi2014-dn6-all-published/0e71ceec0f-s4
  baldi2014-dn6-all-published/0e71ceec0f-s5 --split test --checkpoint final --reason "<the reason above>"`, then
  `python analysis/e004_test_readout.py` (the validation part beforehand with `--validation`).
- Compute: one full-data epoch alone took 59.5 s with validation and EMA updates (run `calibrate/7c633cfe84-s1`;
  172k samples/s in training), about 1.19 times the 4-layer DN's 50 s. A stop at epochs 843-893, as for the
  4-layer DN, takes 13.9-14.8 h per seed alone (16.5 h at the cap) and 70-74 h for the five in a row. Beside the
  modern screen (q006), a batch-100 process ran at 56% of its solo speed in a synthetic timing. Disk: 8.9 MB per
  snapshot, about 0.8 GB per seed and 4.2 GB for the five.
- Progress, 2026-12-14: seed 1 completed at epoch 903 at 08:07 CST (23.1 active h; it shared the GPU with q006 until
  19:51 CST on 2026-12-13). Seed 2 was stopped with Ctrl-C at 08:27 CST after 19 epochs (step 1,971,864, checkpoint
  saved) so that the I002 screen (q008, q009) runs alone first; it resumes from that checkpoint after them
  (resumption is bit-identical in the CPU tests, `tests/test_train_evaluate.py`). Seeds 2-5 therefore no longer
  train in one piece. From the resumption on, training drains an autorelease pool (commit bce94da), which stops a
  host-memory leak and leaves training bit-identical on MPS with unchanged run ids (lesson
  `mps-reductions-leak-autoreleased-objects`); the augmentation code of commit 6118f60 stays switched off.
- Progress, 2026-12-15: seed 2 was stopped a second time at epoch 133 so that the I002 confirmation (q010) ran
  alone, and resumed at 04:12 CST. By the user's decision of 2026-12-15 it is stopped a third time for I002's final
  model (q011, E022) and resumes after it under commit ded6c91, which adds the switch `runtime.ema_keep_best` (off
  in this configuration). With the switch off, the code before and after the change gives the same outputs for three
  configurations in the CPU tests, and a `last.pt` without the switch's state resumes as before; the run ids are
  unchanged (dry run of q007).
- Progress, 2026-12-16: paused for I003's screen (q012) from 2026-12-15 about 20:00 CST to 2026-12-16 15:52 CST;
  seed 2 completed at epoch 804 at 18:28 CST (its 200th MonitorBased stop signal; 14.3 active h), and seed 3 started
  at once.
- Amendment, 2026-12-15, committed before either test look: I002's final model (E022, runs
  `i002-final/e436bf34ef-s4` to `-s8`) registered a five-run test evaluation that will probably come before this
  one. If it does, `analysis/e004_test_readout.py`, unchanged, raises these flags, which are expected and change
  nothing: "the ledger holds 19 test accesses, not the 14 expected (9 before this experiment, E001's 4 and E003's 5,
  and these 5)", and "test access outside E001, E003 and the five registered runs: i002-final/e436bf34ef-s<k> at
  <time> (checkpoint <c>, reason '<r>')" once for each of seeds 4-8, with <c> and <r> the checkpoint and reason of
  the branch E022's rule 4 chose (E022, Test part); its line "test-set accesses in the ledger: 19 (registered: 9
  before this experiment + 5 = 14)" reads the same way. The disclosure "Test history: 9 test accesses before this
  experiment (E001 4, E003 5); this evaluation adds 5. Every selection used validation only." is then superseded by
  "Test history: 14 test accesses before this experiment (E001 4, E003 5, E022 5); this evaluation adds 5, 19 in
  total. Every selection used validation only.", which the report states in its place. Any other flag keeps its
  meaning. The "Disclosed with the result:" block above stays as written, since the readout's `--selftest` compares
  it with the script.
- Amendment, 2026-12-16, committed before either test look: I003's final model (E028, runs
  `i003-final/1732524321-s4` to `-s8`) registered a five-run test evaluation (E028, Test part) that may also come
  before this one. If it does, `analysis/e004_test_readout.py`, unchanged, raises for these five entries the same
  kind of flags as for E022's, which are expected and change nothing: "test access outside E001, E003 and the five
  registered runs: i003-final/1732524321-s<k> at <time> (checkpoint <c>, reason '<r>')" once for each of seeds 4-8,
  with <c> and <r> the checkpoint and reason of the branch E028's rule 3 chose (E028, Test part); with E022's five
  entries, "the ledger holds 24 test accesses, not the 14 expected (9 before this experiment, E001's 4 and E003's 5,
  and these 5)"; and its line "test-set accesses in the ledger: 24 (registered: 9 before this experiment + 5 =
  14)". The test history is then "Test history: 19 test accesses before this experiment (E001 4, E003 5, E022 5,
  E028 5); this evaluation adds 5, 24 in total. Every selection used validation only.", which the report states in
  its place. E029 (queue q013) registers no test evaluation, so none of its runs appears in the ledger. Any other
  flag keeps its meaning.

## Results
<!-- Paste `labmind compare` output: effect size with uncertainty, cost. -->

## Analysis
<!-- Why it worked or failed; anomalies; whether the decision rule was met. -->

## Follow-ups

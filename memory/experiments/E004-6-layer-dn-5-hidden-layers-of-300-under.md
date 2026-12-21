---
type: experiment
id: E004-6-layer-dn-5-hidden-layers-of-300-under
title: 6-layer DN (5 hidden layers of 300) under the authors' 2014 stopping rule,
  5 seeds, pre-registered test evaluation
status: completed
result: supported
hypothesis: 'Under the authors'' 2014 stopping rule the 6-layer DN on complete features
  reproduces Suppl. Table 3: the five-seed mean test AUC of the final weights lies
  within 0.004 of 0.893; on validation it exceeds the 4-layer DN of E003 (0.8831 +-
  0.0018)'
stage: confirmation
baseline: E003-final-model-paper-protocol-dn-trained-to
runs: [baldi2014-dn6-all-published/0e71ceec0f-s1, baldi2014-dn6-all-published/0e71ceec0f-s2,
  baldi2014-dn6-all-published/0e71ceec0f-s3, baldi2014-dn6-all-published/0e71ceec0f-s4,
  baldi2014-dn6-all-published/0e71ceec0f-s5]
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
  baldi2014-dn6-all-published/0e71ceec0f-s5 --split test --checkpoint final --reason "E004: pre-registered 5-seed test evaluation of the 6-layer DN under the
  authors' 2014 stopping rule against Suppl. Table 3 DN 6 layers/complete (0.893)"` (the reason above, which must
  equal `REASON` in `analysis/e004_test_readout.py` character for character; written out 2026-12-21), then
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
- Amendment, 2026-12-21 07:02 CST, before E004's validation readout and test look (q007 finished on 2026-12-20 at
  15:49 CST; seed 5's validation values had been seen in `labmind status` and in the 2026-12-20 check of what changed
  between seeds 4 and 5; this amendment concerns only the ledger, which those values do not touch): E045's registered
  test evaluation (2026-12-20, 04:52:21-04:54:20 UTC) added three entries, `e041-objformer-pairs/da6f2828b5-s1` to
  `-s3` at checkpoint `ema1_best`. The ledger holds 22 test accesses before this experiment (E001 4, E003 5, E022 5,
  E028 5, E045 3). `analysis/e004_test_readout.py`, unchanged, raises for these three entries the same kind of flag as
  for E022's and E028's, which are expected and change nothing: "test access outside E001, E003 and the five
  registered runs: e041-objformer-pairs/da6f2828b5-s<k> at <time> (checkpoint ema1_best, reason '<r>')" for k = 1-3,
  with <r> the reason E045 registered; with E022's and E028's entries, "the ledger holds 27 test accesses, not the 14
  expected (9 before this experiment, E001's 4 and E003's 5, and these 5)"; and its line "test-set accesses in the
  ledger: 27 (registered: 9 before this experiment + 5 = 14)". The test history is then "Test history: 22 test
  accesses before this experiment (E001 4, E003 5, E022 5, E028 5, E045 3); this evaluation adds 5, 27 in total.
  Every selection used validation only.", which the report states in its place. Any other flag keeps its meaning.
- Progress and code, 2026-12-20 to 2026-12-21: seed 4 completed at epoch 806 on 2026-12-20 at 01:39 CST (stopped and
  resumed three times in mid-epoch, in epochs 343, 710 and 712 as the eval records and Analysis number them;
  `stdout.log` counts completed epochs and reports "resumed at epoch 342 batch 82208", 709 and 711) and seed 5 at epoch 849 at 15:49 CST (no resume; its event records hold only the stop
  signals). Seed 4 started at commit 5013dca and seed 5 at 01d810d, neither with uncommitted changes under `src/`
  (`meta.json` `env.git`); between them one commit, 3f3e5ff, changed `src/` (8 files, +1,679/-18: the transformer,
  TabM, distillation and I007's readouts, each behind a switch this config does not set). Seed 5's first epoch
  (100,000 steps), trained on the CPU under each of the two commits with seed 5's stored `config.yaml`, logs the
  same 332 values (training loss every 2,000 steps; val AUC 0.8273966815464322, loss, objective, EMA readouts and
  weight norms at epoch 1): the change leaves this network's training unchanged (`analysis/e004_seed5_code_check.py`,
  output `reports/E004-6-layer-dn-5-hidden-layers-of-300-under/tables/seed5_code_check.txt`, 2026-12-21 07:07 CST;
  first run on 2026-12-20 in a scratch copy, with the same values). The checked-in resume tests
  (`tests/test_continuation.py::test_resume_after_interrupt_with_ema_is_exact`,
  `tests/test_diagnostics.py::test_a_resumed_run_writes_the_same_records`) passed on 2026-12-20. Seed 5's
  validation AUC was above all of seeds 1-4 at every epoch from 252 on. Config, data, packages, labmind and the
  training computation are the same for seeds 4 and 5; the recorded differences are the seed (initial weights and
  data order) and seed 4's three resumes on MPS. Resumption is exact in the CPU tests above; no test checks it on
  MPS for this network (`tests/test_models_mps.py` covers TabM and the transformers), and seed 5's lead over seed 4
  was already +0.00274 at epoch 300, before seed 4's first resume (corrected 2026-12-21 at about 07:26 CST after the
  analyst's reading; the first wording called the seed the only recorded difference).
- Code of each seed (`meta.json` `env.git`; rigor review, 2026-12-21): seeds 1, 2, 4 and 5 started at commits 1a66618,
  c6e9b70, 5013dca and 01d810d with no uncommitted change under `src/`. Seed 3 started on 2026-12-16 at 18:28 CST at
  commit f3c11d9 with uncommitted changes to `src/higgs/train.py`, `ema.py`, `evaluate.py` and `diagnostics.py`; their
  blob hashes in its `code.diff` (9a71596, 6b6f913, 3021dbe, b0a98d5) equal those of commit 2bd3a17 (18:55 CST the
  same day), the next commit to change `src/`. Its changes add the diagnostic field `gain_off_share` (null for a layer
  without a norm) and the switch `runtime.ema_bn_reestimate_rows`, which acts only with BatchNorm; this config has no
  norm and does not set the switch. A resume launch records no git state (`meta.json` `resumes` holds the time,
  process, host, command and runtime settings), so the code of each resumed stretch is not recorded.
- MPS replay check, registered 2026-12-21 at 07:47 CST, before it runs and before the test look (recommended by the
  rigor review). In scratch copies, never the run folders, each run's stored config is trained on MPS from a stored
  snapshot to the next one without interruption: seed 4 from `epoch_0340.pt` to epoch 350 (through its resume in
  epoch 343), seed 2 from `epoch_0130.pt` to 140 (through its resume in 134), and seed 5, which never resumed, from
  `epoch_0340.pt` to 350 as the control. Compared with the stored run: every value except timings in the replayed
  epochs' eval records, and every tensor of the last epoch's snapshot, bitwise. Readings: exact if everything is
  equal; otherwise, for a resumed seed, large if its largest |difference in val AUC| over the replayed epochs is at
  least 1e-4 and more than 3 times the control's, and rounding-level if not (the level shifts at the two resumes were
  −0.00045 and +0.0013). Consequences: all exact, the resume caveat of Analysis and Anomaly 1 is withdrawn;
  rounding-level with none large, the test look goes ahead and the differences are disclosed with its result; any
  large, an issue is opened and the test look waits for it. The replays run today's training code (since 01d810d only
  `src/higgs/evaluate.py` changed, adding `--symmetry-copies`), so a difference that begins before a seed's resume
  epoch points at the code or at MPS, not at the resume.
  Not run: on 2026-12-21 at about 08:00 CST, before the check's script existed, the user decided that E004 gets no
  more GPU time and ends with its registered test evaluation; the network was trained as the paper describes and is
  not being optimized. The resume caveat of Analysis and Anomaly 1 therefore stays, and is disclosed with the test
  result. The test evaluation runs on the CPU (`--device cpu`, which the readout does not read; it changes neither
  the checkpoints nor the split).

## Results
*Validation part (2026-12-21, about 07:04-07:20 CST), before any test evaluation of these runs; the test part follows
after the rigor review and the commit the user approves (Primary rule).* No run holds a test file: each run's `eval/`
folder lists only validation files (07:04 CST), the readout below raised no flag, and `labmind report` gives "test-set
accesses for this run: 0" for each of the five.

Runs (queue q007, 2026-12-13 15:00 UTC to 2026-12-20 21:49 UTC, 14 launches):
run:baldi2014-dn6-all-published/0e71ceec0f-s1 to -s5. All five completed, stopped by the 2014 rule (200 stop signals)
before the 1000-epoch cap; the rule replayed on each logged val objective gives the logged stop, first trigger and
post-2015 stop (`analysis/e004_curves.py`, section 1).

Validation rule, applied by the registered readout `.venv.nosync/bin/python analysis/e004_test_readout.py --validation
--json reports/E004-6-layer-dn-5-hidden-layers-of-300-under/tables/e004_validation_readout.json` (script unchanged
since 1a66618; its `--selftest`, run by the user at about 07:03 CST, passed; this run at 07:04 CST, exit 0, no
flags). Its output, verbatim in
`reports/E004-6-layer-dn-5-hidden-layers-of-300-under/tables/e004_validation_readout.txt` (unrounded numbers in the
`.json` beside it):

| seed | 6-layer run (E004) | stop epoch | val AUC [95% DeLong CI] | 4-layer run (E003) | stop epoch | val AUC |
|---|---|---|---|---|---|---|
| 1 | baldi2014-dn6-all-published/0e71ceec0f-s1 | 903 | 0.8896 [0.8887, 0.8905] | baldi2014-dn-all-published/21642f2c1e-s1 | 893 | 0.8807 |
| 2 | baldi2014-dn6-all-published/0e71ceec0f-s2 | 804 | 0.8887 [0.8878, 0.8896] | baldi2014-dn-all-published/21642f2c1e-s2 | 885 | 0.8857 |
| 3 | baldi2014-dn6-all-published/0e71ceec0f-s3 | 783 | 0.8887 [0.8878, 0.8896] | baldi2014-dn-all-published/21642f2c1e-s3 | 869 | 0.8828 |
| 4 | baldi2014-dn6-all-published/0e71ceec0f-s4 | 806 | 0.8879 [0.8870, 0.8888] | baldi2014-dn-all-published/21642f2c1e-s4 | 843 | 0.8830 |
| 5 | baldi2014-dn6-all-published/0e71ceec0f-s5 | 849 | 0.8914 [0.8905, 0.8923] | baldi2014-dn-all-published/21642f2c1e-s5 | 884 | 0.8831 |
| 5-seed mean ± SD | | | 0.8893 ± 0.0013 | | | 0.8831 ± 0.0018 |

Difference (6-layer - 4-layer) +0.00620, 95% CI [+0.00387, +0.00852]; Welch t = 6.22, df = 7.42, two-sided p =
0.000346 (n = 5 against n = 5; E003 registered 0.8831 ± 0.0018).

RULE: Depth helps on validation.

- Unrounded (`.json`): val AUC at the protocol checkpoint 0.889607 / 0.888705 / 0.888698 / 0.887917 / 0.891402 for
  seeds 1-5, mean 0.889266 ± 0.001336; E003 0.883070 ± 0.001782.
- Verdict of the registered rule: the difference is positive with two-sided p = 0.00035 < 0.05, so **Depth helps on
  validation**, by +0.0062 val AUC (95% CI [+0.0039, +0.0085]). The validation half of the prediction (on validation
  the 6-layer DN exceeds E003's 0.8831 ± 0.0018) holds; the test half (the five-seed mean test AUC within 0.004 of
  0.893) waits for the registered evaluation, so `status` and `result` stay as they are.
- Not protocol values: `labmind status` and `labmind compare baldi2014-dn6-all-published` read each run at its
  val-selected epoch (887 / 804 / 771 / 782 / 838; "best val_auc" 0.8893 ± 0.0014; I004), within 0.0001 of the
  protocol value in every seed here. Their benchmark line sets validation against the published test value, a proxy
  only.
- Cost: active 23.11 / 14.29 / 14.24 / 14.21 / 14.17 h for seeds 1-5 (`summary.json` `active_seconds`). Alone on the
  GPU an epoch took 59.6-61.9 s (median over each seed's epochs with no other queue run active, validation, EMA
  readouts and snapshots included; `analysis/e004_curves.py`, section 7), so seeds 2-5 fell inside the registered
  13.9-14.8 h per seed. Seed 1 shared the GPU with q006 for 196 epochs (median 184.1 s per epoch). q007's 14 launches
  add up to 80.03 process-hours over 7.3 days of wall clock, with nine interrupted launches between them
  (`runs/_queue/q007-dn6-published.jsonl`).

*Test part (2026-12-21, 08:10 CST), after the validation part had been analyzed, reviewed and committed with the
user's approval (60a889c, 08:09:57 CST).* The registered evaluation ran once, from the project root, at 08:10:06-08:10:13
CST, with the five explicit run ids, `--checkpoint final`, the registered reason and `--device cpu` (Setup, the user's
decision of about 08:00 CST; `eval/test.json` stores no device). The reason was passed as `"$REASON"`, read from the
readout's `REASON` constant and echoed before the command; the ledger holds it character for character. As run:

```text
REASON="$(.venv.nosync/bin/python -c 'import sys; sys.path.insert(0, "analysis"); from e004_test_readout import REASON; print(REASON)')"
.venv.nosync/bin/python -m higgs.evaluate baldi2014-dn6-all-published/0e71ceec0f-s1 baldi2014-dn6-all-published/0e71ceec0f-s2 baldi2014-dn6-all-published/0e71ceec0f-s3 baldi2014-dn6-all-published/0e71ceec0f-s4 baldi2014-dn6-all-published/0e71ceec0f-s5 --split test --checkpoint final --device cpu --reason "$REASON"
reason: E004: pre-registered 5-seed test evaluation of the 6-layer DN under the authors' 2014 stopping rule against Suppl. Table 3 DN 6 layers/complete (0.893)
runs/baldi2014-dn6-all-published/0e71ceec0f-s1 [test, final]: AUC 0.88999 ± 0.00044, accuracy 0.8046, discovery Z 6.74 | test accesses: this run 1, project 23
runs/baldi2014-dn6-all-published/0e71ceec0f-s2 [test, final]: AUC 0.88929 ± 0.00045, accuracy 0.8038, discovery Z 6.76 | test accesses: this run 1, project 24
runs/baldi2014-dn6-all-published/0e71ceec0f-s3 [test, final]: AUC 0.88881 ± 0.00045, accuracy 0.8036, discovery Z 6.67 | test accesses: this run 1, project 25
runs/baldi2014-dn6-all-published/0e71ceec0f-s4 [test, final]: AUC 0.88872 ± 0.00045, accuracy 0.8032, discovery Z 6.70 | test accesses: this run 1, project 26
runs/baldi2014-dn6-all-published/0e71ceec0f-s5 [test, final]: AUC 0.89146 ± 0.00044, accuracy 0.8067, discovery Z 6.78 | test accesses: this run 1, project 27
```

The ledger records one access per run (entries 23-27, 14:10:08-14:10:13 UTC, checkpoint `final`, the registered
reason), 27 in the project. The readout, `.venv.nosync/bin/python analysis/e004_test_readout.py --json
reports/E004-6-layer-dn-5-hidden-layers-of-300-under/tables/e004_test_readout.json` (unchanged since 1a66618; exit 0,
08:10 CST), is verbatim in `tables/e004_test_readout.txt` beside it. It raised 14 flags, the ones the amendments of
2026-12-15, 2026-12-16 and 2026-12-21 list in advance (27 accesses against 14; E022's, E028's and E045's 13 entries,
all on other runs at `ema1_best`), and none on E004's runs. Its table and decision:

| seed | run | stop epoch | test AUC [95% DeLong CI] | val AUC | test - val |
|---|---|---|---|---|---|
| 1 | baldi2014-dn6-all-published/0e71ceec0f-s1 | 903 | 0.8900 [0.8891, 0.8909] | 0.8896 | +0.0004 |
| 2 | baldi2014-dn6-all-published/0e71ceec0f-s2 | 804 | 0.8893 [0.8884, 0.8902] | 0.8887 | +0.0006 |
| 3 | baldi2014-dn6-all-published/0e71ceec0f-s3 | 783 | 0.8888 [0.8879, 0.8897] | 0.8887 | +0.0001 |
| 4 | baldi2014-dn6-all-published/0e71ceec0f-s4 | 806 | 0.8887 [0.8878, 0.8896] | 0.8879 | +0.0008 |
| 5 | baldi2014-dn6-all-published/0e71ceec0f-s5 | 849 | 0.8915 [0.8906, 0.8923] | 0.8914 | +0.0001 |
| 5-seed mean ± SD | | | 0.8897 ± 0.0011 | | +0.0004 ± 0.0003 |

Five-seed mean test AUC 0.88965 ± 0.00113 (SD); difference from 0.893: -0.00335. One-sample t = -6.62, df = 4,
two-sided p = 0.0027; difference 95% CI [-0.0047, -0.0019]. 90% CI of the difference [-0.00442, -0.00227], not inside
±0.004: no equivalence claim. Seed SD 0.00113, 95% CI [0.00068, 0.00325] (chi-square, df 4).

- Verdict of the registered rule: Reproduced, in the registered wording: within the pre-registered tolerance but
  significantly below the published single value (p = 0.0027, n = 5; the published value has no stated spread). With
  the validation part, both halves of the prediction hold: `result: supported`.
- Test history (the amendment of 2026-12-21, verbatim): "Test history: 22 test accesses before this experiment (E001
  4, E003 5, E022 5, E028 5, E045 3); this evaluation adds 5, 27 in total. Every selection used validation only."
- Devices: the test AUCs are CPU readouts, the val AUCs MPS readouts made in training. On validation the CPU scores of
  each `last.pt` differ from the stored MPS scores by at most 1.1e-5 and give the stored AUC (Analysis, Checks), so
  the test - val column carries no device effect of that size.
- Unrounded (`.json`): test AUC 0.889993 / 0.889292 / 0.888807 / 0.888720 / 0.891463, mean 0.889655 ± 0.001130;
  test - val +0.000389 ± 0.000315.

## Analysis
*Validation part, 2026-12-21.* Diagnosis on validation only, at each run's protocol checkpoint unless stated:
`analysis/e004_curves.py` (curves, stopping, seed spread over epochs, events, throughput) and
`analysis/e004_val_slices.py` (checks, regions, seed spread at the stop, fixed-weight losses), run 2026-12-21 at about
07:08-07:16 CST, outputs `e004_curves.txt`/`.json` and `e004_val_slices.txt`/`.json` in
`reports/E004-6-layer-dn-5-hidden-layers-of-300-under/tables/`. E003's runs are read by the same code (its curves
joined as in `analysis/e003_curves.py`; the bins and method of `analysis/e003_val_slices.py`).

Checks. All ten runs' stored val AUCs equal those recomputed from their saved scores, whose labels match `y.npy`. A CPU
recompute of each E004 `last.pt` gives its stored AUC (max |score difference| against the saved MPS scores 8.1e-6 to
1.1e-5), and each `last.pt` holds its stop epoch. The fixed-weight BCE of E003's seeds 3-5 reproduces E003's record
(train 0.42120 / 0.42086 / 0.42095).

Stopping (`e004_curves.py`, sections 1-3):
- Stops at epochs 783-903 (E003: 843-893), all after the learning rate reached its 1e-6 floor at epoch 541 (both
  depths). From the floor to the stop the val AUC rose +0.00003 to +0.00015 (E003: +0.00014 to +0.00021); 99% of the
  gain from epoch 200 to the stop came by epochs 492-541 (E003: 537-580). The gain from each run's own epoch 200 to
  its stop is +0.0181 ± 0.0015 (E003: +0.0177 ± 0.0014).
- Seeds 2-4 stopped before any E003 seed (804 / 783 / 806 against 843). The stop epoch follows from the signals still
  needed at the floor (134-160; E003 129-154) and the share of floor epochs that signal: seeds 3 and 4 signalled on
  57% and 60% of theirs, seeds 1, 2 and 5 on 42%, 51% and 44% (E003: 38-51%). At the floor the val objective scatters
  with a residual SD of 8.2e-5 to 9.0e-5 (E003: 6.2e-5 to 9.1e-5) against a new-best threshold of 4.3e-6.
- First MonitorBased trigger at epochs 44-98 (E003: 62-92), 0.0062-0.0184 val AUC below the same run at epoch 200
  (seeds 1-5: 0.86318 / 0.85778 / 0.86313 / 0.86217 / 0.85386 against 0.86940 / 0.87148 / 0.87149 / 0.87114 /
  0.87226). Post-2015 stops at epochs 286-427 (E003: 337-448), 0.0007-0.0081 below the protocol checkpoint (0.88726 /
  0.88062 / 0.88801 / 0.88172 / 0.88929).

Depth over training (`e004_curves.py`, section 5; live val AUC, five-seed means, Welch p descriptive): the 6-layer DN
leads from the first epoch: +0.0023 at epoch 1 (p 0.23), +0.0034 at 10 (p 0.005), +0.0051 at 50, +0.0058 at 200,
+0.0063 at 300, and +0.0062 to +0.0064 at every fixed epoch from 300 to 783 (p 0.0003-0.0005). Every 6-layer seed is
above every 4-layer seed at 735 of the 783 common epochs, without a break from epoch 216. Each 6-layer seed reaches
E003's final five-seed value (0.88307, 5-epoch mean) at epochs 273-316. Inference from these differences: the gain is
in place before the floor and flat on it, so where on the floor the rule stops changes it little.

Generalization (`e004_val_slices.py`, section 8: fixed weights over the 10M training rows; `e004_curves.py`, section
4): train BCE 0.40233-0.40771 against val 0.41205-0.41807, a gap of +0.00963 ± 0.00056 (E003: +0.00539 ± 0.00079,
recomputed). 6-layer minus 4-layer: train −0.01451, val −0.01027, gap +0.00424: the deeper network fits the training
rows better and keeps 71% of that on validation. The val loss still falls at the floor (−0.000035 to −0.000066 per 100
epochs); its minima came 10-60 epochs before the stops, within 0.0002 of the value at the stop. No late rise of the val
loss.

Where the 6-layer DN gains, and where both depths fail (`e004_val_slices.py`, sections 2 and 4-7; the bins of E003's
"Hardest regions at the stop"):
- The lowest 6-layer seed (0.88792) is above the highest 4-layer seed (0.88574): over seeds the exact two-sided
  Mann-Whitney p is 0.0079, the smallest possible with five against five. The 25 cross pairs (+0.00218 to +0.01069,
  paired DeLong z 13.6-53.6) restate that fact, since they share seeds, and their z measures the sampling of
  validation rows only, not seed noise (rigor review, 2026-12-21).
- Hardest regions at the stop: E003's seven lowest bins, the first five in E003's order (five-seed mean within-bin
  AUC, 6-layer against 4-layer; whole split 0.8893 against 0.8831). They are the lowest decile of m_wwbb 0.8210 /
  0.8119, of m_wbb 0.8227 / 0.8138 and of m_bb 0.8247 / 0.8162; 0-b-tag events 0.8289 / 0.8222 (0.9% of events); the
  second decile of m_bb 0.8413 / 0.8331; the lowest jet1-pT decile 0.8466 / 0.8393; and the ninth decile of m_jj
  0.8485 / 0.8379 (sixth and seventh in E003's order the other way round). In every seed of both depths the three
  lowest bins are the lowest deciles of m_wwbb, m_wbb and m_bb. Depth raises these regions and leaves them the
  hardest.
- The depth gain is positive in all 130 decile bins of 13 of the 24 continuous inputs: the five transverse momenta,
  the missing-energy magnitude and the seven masses; the 11 η and φ inputs were not binned. Gains +0.0039 to +0.0111,
  median +0.0064 (whole split +0.0062). In each of the 130 bins every 6-layer seed is above every 4-layer seed, the
  Welch p is at most 0.0024, and all 130 survive Holm's correction at 0.05. The bins overlap: each event falls in 13
  of them, one per input, so they show the gain's breadth, not 130 separate results. The gain is also positive in
  each b-tag multiplicity (0 / 1 / 2: +0.0068 /
  +0.0059 / +0.0063). It is larger where the 4-layer DN is weaker (correlation −0.79 with its within-bin AUC): largest
  in the ninth and tenth deciles of m_jj (+0.0106, +0.0111) and the lowest deciles of m_wwbb and m_wbb (+0.0091,
  +0.0089), smallest in the third to fifth deciles of m_jj and the top deciles of lepton pT and jet1 pT (+0.0039 to
  +0.0044, where the 4-layer within-bin AUC is 0.91-0.94). Per decile the log-loss gain is 0.79-1.52 times the
  decile's share of events (0-b-tag events 0.72).
- Score region (five-seed means): signal efficiency at background efficiency 0.01 rises from 0.2731 to 0.2851 and at
  0.1 from 0.6466 to 0.6635; 66% of the AUC gain lies at background efficiency 0.01-0.3 (0.24 + 0.42) and 5% at 0.6-1.
  The log-loss gain sits in the middle deciles of the 4-layer ensemble's score (1.31-1.69 times uniform in deciles
  3-7) and is small at the confident ends (0.21 and 0.17 in deciles 1 and 10), the shape of E003's anneal gain (E003,
  Results: 63% at 0.01-0.3).
- Calibration: ECE 0.0038-0.0075 (mean 0.0054) against E003's 0.0025-0.0048 (mean 0.0034); mean predicted probability
  0.5273-0.5362 against 0.5302 observed (seed 2 the highest, with ECE 0.0075); per-bin deviations −0.015 to +0.016.
- Five-seed score ensemble (a diagnostic, not a model of the protocol): val AUC 0.89342 [0.89256, 0.89427], +0.00202 ±
  0.00010 over its best member (seed 5) and +0.00415 over the five-seed mean (E003's: 0.88707, +0.00133, +0.00400).
  Logit correlation between seeds 0.9757 (E003: 0.9766), between depths 0.9711; the 6-layer ensemble is +0.00635 ±
  0.00010 above the 4-layer one (z 61.4).

Seed spread and seed 5 (`e004_val_slices.py`, section 3; `e004_curves.py`, section 6):
- At the protocol checkpoint: SD 0.00134, 95% CI [0.00080, 0.00384] (E003: 0.00178 [0.00107, 0.00512]; variance ratio
  0.56, F(4, 4) two-sided p 0.59), range 0.00349 (E003: 0.00502). Over epochs the five-seed SD of the live val AUC was
  0.00119-0.00145 by block from epoch 201 on (E003: 0.00175-0.00196).
- Seed 5 (0.89140) lies +0.00214 above the five-seed mean (standardized +1.60; Grubbs' G 1.60 against the critical
  1.715 at n 5, α 0.05) and +0.00267 above the mean of seeds 1-4 (prediction t +3.46, df 3, p = 0.041, uncorrected).
  Seed 5 was picked as the extreme one after seeing the data, so Grubbs' test is the one that applies, and it does not
  flag it; with n = 5, G cannot exceed (n − 1)/√n = 1.79, so the test has little power, and the comparison with
  E003's leading seed below carries more of the argument. Paired DeLong: above each other seed by +0.00179 to +0.00349 (z 11.7-21.3).
- It lies within the spread E003 measured. E003's leading seed (seed 2) stood +0.00267 above its five-seed mean and
  +0.00333 above its other four (no interrupted resumes in E003; each seed restored its full state at epoch 200); seed 5's +0.00214 and +0.00267 are smaller (1.20 and 1.50 E003
  SDs).
- Over epochs it was above all of seeds 1-4 at every epoch from 252 to 783 (532 epochs) and above every seed still
  training at each of epochs 784-849: from epoch 252 to its stop. Its lead over the next seed over epochs 252-783 was
  +0.00051 to +0.00357 (median +0.00186), and it stood +0.0019 to +0.0028 above the mean of seeds 1-4 in every block
  from epoch 51 on (epochs 1-50: +0.0003). E003's seed 2 led the same way: above all other seeds at 707 of its 843
  common epochs, unbroken from epoch 236 to 843, by a median +0.00261.
- By region it leads almost everywhere: above the mean of seeds 1-4 in all 130 decile bins (+0.0014 to +0.0055, median
  +0.0027), as E003's seed 2 was above its other four (130 of 130, +0.0019 to +0.0060); the exception is the 0-b-tag
  bin (4,652 events, −0.0004).
- Other records that set it apart: its first trigger came at epoch 44, the earliest of the ten runs, and its train BCE
  at fixed weights is the lowest (0.40233; seeds 1-4 0.40534-0.40771) with an ordinary gap (+0.00972; seeds 1-4
  +0.00888 to +0.01043), so it fits the training rows better as well as validation. These records show no cause.

Events and resumes (`e004_curves.py`, section 7). Seeds 1 and 5 ran in one launch each; seeds 2, 3 and 4 were stopped
with SIGINT and resumed 4, 2 and 3 times (in epochs 20, 134, 368 and 666; 27 and 579; 343, 710 and 712). Every eval
record has step = epoch × 100,000; training records increase with no step logged twice and one longer interval
(2,011-3,792 steps) at the first epoch boundary after each resume. No non-finite loss or val value, and every
`stdout.log` ends with its completion line. Continuity of the val AUC at the resumes (step term of a line plus a step
fitted over the 40 epochs around each, against the same statistic at epochs without a resume):
- the four resumes on the lr floor show no level shift (+0.000002 to +0.000019, |z| ≤ 0.95);
- of the three during the anneal (epochs 100-449), seed 2's in epoch 134 (+0.0013 ± 0.0005) and seed 4's in epoch 343
  (−0.00045 ± 0.00018) have |z| 2.46 with opposite signs, a size reached at 1.7% of the 1,747 non-resume epochs
  there; seed 2's in epoch 368 has z +0.23 (82% of them as large). If resumption were exact, two or more of three
  this extreme would occur with probability about 0.0009 (3q²(1 − q) + q³ with q = 0.0172, computed after seeing
  the data; rigor review, 2026-12-21). The resumes in epochs 20 and 27 come before the test's window.

Anomalies:
1. Seeds 1 and 5, the two runs without a resume, are the top two at the stop; seeds 2-4 resumed on MPS. With five
   seeds this ordering arises by chance with probability 1/10, and seed 4's deficit was in place before its first
   resume (−0.00124 from the five-seed mean over epochs 251-300, −0.00135 at the end). Seeds 2 and 3 first resumed in
   epochs 20 and 27, too early to separate. Resumption is exact in the CPU tests (Setup):
   `test_resume_after_interrupt_with_ema_is_exact` runs this network's code path (tanh, the paper's initialization,
   the SGD momentum ramp, the per-step learning-rate decay and the 2014 rule) with a cut in mid-epoch; the data order
   is drawn again at every epoch from (seed, epoch) on a CPU generator (`src/higgs/train.py` l.857), and the network
   has no dropout. What MPS leaves open is rounding-level differences in its kernels, which would perturb a trajectory
   without pushing it in one direction; a resume on MPS is tested for the TabM and object-transformer networks
   (`tests/test_models_mps.py`), not for this one. Against exactness, two of the three resumes during the anneal
   coincide with level shifts of |z| 2.46, of opposite signs (Events and resumes; probability about 0.0009 if
   resumption is exact, computed after seeing the data). The verdict does not depend on the resumed seeds being
   unaffected: seeds 2-4 alone stand +0.00537 above E003's five (Welch t 6.40, p 0.0016). The MPS replay check
   registered in Setup would have tested the two shifts directly; it was not run (Analysis, Test part).
2. Seed 2's last 12 epochs took 63-129 s against about 62 s alone, while no queue run was active. Its
   `summary.samples_per_second` and the `labmind report` progress line (95k samples/s) average only those last
   intervals. This affects throughput only.
3. Weight norms are logged for seeds 4-5 from epoch 1 and for seed 3 from epoch 579 (the code that logs them came
   later); seeds 1-2 have none. They are not used above.
4. Cost: an epoch alone takes 1.16-1.25 times as long as the 4-layer DN's (59.6-61.9 s against E003's 49.4-51.4 s on
   its stretches alone), for 1.32 times the weights (370,201 against 279,901).

*Test part, 2026-12-21.* Post hoc and descriptive: `analysis/e004_test_posthoc.py` (written at 08:14 CST, after the
look; revised at about 08:30 CST after the rigor review; output `tables/e004_test_posthoc.txt`/`.json`). It reads the
registered readouts, the ledger and the run records, and checks itself against them.
- Margin: the five-seed mean clears 0.889 by +0.00065, 1.30 seed SEs (seed SE 0.000505); the 95% CI of the mean is
  [0.88825, 0.89106], so the branch is close to the bound.
- Evaluation noise (as E028's amendment of 2026-12-17 asked for E028): the one-sample t counts seed variance only.
  The evaluation SE of the five-seed mean is at most 0.000446 (the mean of the five DeLong SEs; the runs share the
  test rows), seed and evaluation together at most 0.000674: on that scale the mean lies 4.96 SEs below 0.893 and
  0.97 above 0.889. If 0.893 were a mean over five runs with the SD of Table 1's DN with all 28 features (0.002): Welch t -3.26,
  df 6.32, p = 0.016.
- Depth on test (not registered): +0.00604 over E003 (95% CI [+0.00367, +0.00842], Welch t 6.10, df 6.51, p 0.00065),
  against +0.00620 on validation; seeds 2-4 alone +0.00533 (p 0.0027). Test reads above validation in every seed of
  both depths (+0.00039 ± 0.00032; E003 +0.00054 ± 0.00016).
- Resumes: the seeds keep their validation order on test, and test - val (SD 0.00032) is small against the seed SD
  (0.00113), so the test split adds no evidence on Anomaly 1. Seeds 1 and 5 average 0.89073, seeds 2-4 0.88894
  (descriptive; the registered interval applies to the five-seed mean only, and dropping the resumed seeds leaves the
  branch unchanged).
- Deviation from a registered step: the MPS replay check (Setup) was registered with the consequence "any large, an
  issue is opened and the test look waits for it". The user's decision of about 08:00 CST, recorded and committed in
  60a889c before the look, set it aside, so the look went ahead without it: a deviation decided before the look, not
  a check passed. Anomaly 1 stays open.
- Rigor review (2026-12-21, after the look): accept with caveats. The rule was applied as registered (registration
  byte-identical at 1a66618; numbers recomputed from ledger entries 23-27; the 14 flags predicted by three committed
  amendments; the look after 60a889c; nothing under `src/` or `configs/` changed since). Fixes applied: the amended
  test-history sentence in the report; no reading of the interval on subsets of seeds (removed from the post hoc
  script); evaluation noise beside the p-value; the replay check reported as a deviation; the command as run and the
  devices recorded; the registered wording wherever the decision is stated; the front matter.

## Follow-ups
- Closed on 2026-12-21 after its registered test evaluation (the user's decision: no more runs of this network). Its
  test value serves objective 2's comparison (E028's registered rule; agenda, Objective 2); the report is
  `reports/E004-6-layer-dn-5-hidden-layers-of-300-under/README.md`.
- E005: its inputs exist for all five seeds (`analysis/e005_inputs_check.py`, output
  `reports/E004-6-layer-dn-5-hidden-layers-of-300-under/tables/e005_inputs_check.txt`, exit 0). There are 90 / 80 /
  78 / 80 / 84 snapshots, every 10 epochs from epoch 10 to 900 / 800 / 780 / 800 / 840, each holding the epoch its
  name gives. Pair (i), `epoch_0180`/`epoch_0200`, is there in every seed, and pair (ii) is 880/900, 780/800,
  760/780, 780/800 and 820/840. There is no conflict copy or evicted file, and the model state is the 12 weight and
  bias tensors, with no buffers. s = 0.0013357 (0.25 s = 0.000334, 0.05 s = 0.0000668). Its script
  `analysis/e005_probe_validation.py` was not in the working tree when this analysis began (`git status`, about 07:05
  CST). An untracked version, not written in this analysis, has been there since 07:25 CST (file birth time), and it
  has not been run here.
- Anomaly 1 stays open: the MPS replay check registered in Setup is not run (the user's decision, 2026-12-21). A
  checked-in MPS resume test for this network, as `tests/test_models_mps.py` has for the TabM and transformer
  networks, would be needed before any further SGD runs of it that are resumed on MPS.
- No new issue. The hardest regions are E003's, and the depth gain is positive in every one of them.

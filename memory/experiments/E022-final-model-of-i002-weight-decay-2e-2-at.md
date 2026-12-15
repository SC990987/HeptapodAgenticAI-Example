---
type: experiment
id: E022-final-model-of-i002-weight-decay-2e-2-at
title: 'Final model of I002: weight decay 2e-2 at 120 epochs, five fresh seeds, pre-registered
  test evaluation'
status: completed
result: supported
hypothesis: 'Weight decay 2e-2 trained for 120 epochs (E019''s configuration), retrained
  with five fresh seeds, keeps its I002 gain: the five-seed mean final-weights val
  BCE lies more than two of the control''s seed SDs below E011''s (below 0.44739),
  every seed below E011''s lowest, with no loss of val AUC beyond one SD; the 1-epoch
  weight EMA still declines after its peak (a delay, not a removal), and the EMA kept
  at its best validation AUC beats the final weights by at least 0.001 in every seed
  and by more than 0.002 on the mean'
stage: final
baseline: E011-i002-screen-control-the-lr-4e-3-modern-m
runs: [i002-final/e436bf34ef-s4, i002-final/e436bf34ef-s5, i002-final/e436bf34ef-s6, i002-final/e436bf34ef-s7,
  i002-final/e436bf34ef-s8]
queue: queue/q011-i002-final.yaml
sources: ['arxiv:2405.13698', 'arxiv:2509.14786', 'arxiv:2411.18704', 'arxiv:1402.4735',
  I002-modern-mlp-peaks-early-then-memorizes]
tags: [modern, final-model, I002, weight-decay, ema]
date: '2026-12-15'
---

## Hypothesis and prediction
I002's screen (E011-E018, seeds 1-3) chose AdamW weight decay 2e-2 (E014). Its registered confirmation (E019-E021,
queue q010, the same seeds) then chose to train that configuration for 120 epochs (E019), by the rule E019 fixed
before its runs. E019's final weights reached val BCE 0.42072 ± 0.00327 and val AUC 0.88875 ± 0.00183 (epoch 120;
I002 confirmation readout, 2026-12-15), against 0.42623 ± 0.00081 and 0.88374 ± 0.00038 for E014 and 0.46016 ±
0.00638 and 0.87137 ± 0.00037 for the screen's control (E011). These values come from the seeds both choices were
made on (seven fixes against a control, then four arms), so they carry selection bias. This experiment trains E019's
configuration with five fresh seeds (4-8), decides I002 on them, and registers the configuration's one test
evaluation.

How the design changed after E019, disclosed with every result. A post hoc reading of the 1-epoch weight EMA that
E019 logged at 63-74 validation readouts per run (`analysis/i002_confirm_diagnosis.py`, section 2; reported
alongside in E019, not registered) found it best at epochs 88, 86 and 85 (val AUC 0.89125, 0.89449, 0.89478; mean
0.89351 ± 0.00196) and 0.0042-0.0054 lower at epoch 120. E019's rule, read on the live weights, missed most of this
decline because the live weights kept improving as their iterate noise shrank with the learning rate, which offset
it: at the EMA's best epochs they read 0.88537, 0.88894 and 0.88784, below their own final 0.88681, 0.88900 and
0.89044 (rigor review, 2026-12-15). Two changes follow, both made before any run of seeds 4-8. The decline is
measured on the EMA (rule 3), with E019's live-weights rule kept as a secondary result. The model kept is the
1-epoch EMA at its best validation AUC if, on the fresh seeds, it beats the final weights by a registered margin
(rule 4), and the final weights otherwise. Keeping the EMA at its best validation reading is I002's Candidate fix 5,
a readout rather than a fix: the card it comes from reports its EMA at the best epoch, which a 20% hold-out selects
(card `arxiv:2411.18704`, appendix tables, l.1656-1688). On seeds 1-3 E019's configuration also wins on that readout
(1-epoch EMA at its best, mean val AUC 0.89351 against 0.88533 for E014, 0.88382 for E021 and 0.87378 for E020;
`metrics.jsonl` of the twelve runs, as in the rigor review), so the change does not undo the registered choice. The
user agreed on 2026-12-15 that this validation-selected weight average counts as the final model for comparisons
with the paper under TASK.md objective 2, provided that the checkpoint policy is stated with every such comparison.

Predictions: the five-seed mean final-weights val BCE lies between 0.414 and 0.427 and the mean final-weights val
AUC between 0.885 and 0.892 (the range of E019's seeds widened by one seed SD). The 1-epoch EMA is best at epochs
80-98 (E019: 85-88, at 17-20% of the peak learning rate), with a five-seed mean val AUC between 0.890 and 0.896
(E019: 0.89125-0.89478) and a gain over the final weights between 0.002 and 0.007 in every seed (E019:
0.00434-0.00549), so rule 4 keeps the EMA. Rule 1 is supported. Rule 3 finds delay, not removal: on E019's seeds the
EMA-1 at epoch 120 lay 0.0111-0.0137 above its lowest val BCE and 0.0042-0.0054 below its peak val AUC. I002 would
then be mitigated: the weight decay lowers the issue metric, and the kept checkpoint comes from before the decline
that remains.

## Decision rules
Fixed 2026-12-15 before any run of seeds 4-8 and before any test evaluation of this configuration, after the rigor
review of the first draft.

Readouts. The final weights are `eval/val.json` (epoch 120, `train.select: final`); never `labmind compare`'s best
column or `summary.best` (I004). The 1-epoch EMA is evaluated on the validation split at every epoch
(`runtime.ema_eval_every_epochs: 1`; `auc_ema1` and `loss_ema1` in `metrics.jsonl`) and kept at its best val AUC
(`runtime.ema_keep_best: true`: `checkpoints/ema1_best.pt`, the first epoch with the highest EMA-1 val AUC, recorded
in `summary.json` as `ema.best.ema1`). Its validation file `eval/val@ema1_best.json` is written right after the queue
by `python -m higgs.evaluate <the five runs> --split val --checkpoint ema1_best` on the training device, and must
match `summary.json` and that epoch's `auc_ema1` and `loss_ema1` to 1e-5; the readout stops with an error otherwise.
The EMA-1 at epoch 120 is `eval/val@ema1.json`. Neither runtime key enters the config hash: the runs keep E019's
training hash e436bf34ef.

No verdict: a run that fails or diverges, or whose final weights or kept EMA give one score for every validation row
or a val AUC of 0.5000 at four decimals, leaves the experiment without a verdict and without a test evaluation; its
evidence goes to I003 and the next step is decided anew. A run interrupted and resumed from its checkpoint counts:
resumption is bit-identical, the kept EMA included.

Rule 1, the issue metric against the screen's control. E011's common rule, read unpaired against E011's three seeds
(final-weights val BCE 0.45860, 0.45469, 0.46718). Supported if the five-seed mean final-weights val BCE is below
E011's mean (0.46016) by more than twice E011's seed SD (below 0.44739), each of the five seeds lies below E011's
lowest seed (0.45469), and the five-seed mean final-weights val AUC is no lower than E011's mean minus one seed SD
(0.87100); refuted if the mean val BCE is not below 0.46016; inconclusive otherwise. Rule 1 measures decay and
training length together against a 40-epoch control, the more favourable baseline: at decay 1e-4 (and lr 2e-3),
training for 120 epochs instead of 40 lowered the final-weights val AUC from 0.86448 to 0.84679 (E009). Rule 1 is
therefore conservative.

Rule 2, 120 epochs against 40 with fresh seeds. Welch's t-test, two-sided, of the five final-weights val BCEs against
E014's three (0.42635, 0.42537, 0.42698). "120 epochs confirmed" if this experiment's mean is lower with p < 0.05,
"reversed" if higher with p < 0.05, "not detectable with these seeds" otherwise; the difference with its 95% CI
either way. The same test on the final-weights val AUC is reported beside it, not decisive. Power: with seed SDs
near E019's 0.0033 and E014's 0.0008, the 95% CI reaches about 0.004 on each side of the difference; E019's was
−0.0055. E019's configuration trains three times as long as E014's (120 against 40 epochs; 1.23-1.25 against
0.41-0.50 active hours per seed), and every comparison states it.

Rule 3, removal or delay of the decline, read on the 1-epoch EMA; it decides I002's status. Per seed: the EMA's peak
is the first epoch with the highest EMA-1 val AUC over epochs 1-120, its lowest the lowest EMA-1 val BCE over epochs
1-120, its final value the EMA-1 at epoch 120 (`eval/val@ema1.json`, which must equal the epoch-120 readout).
Removal if in all five seeds the final EMA-1 val BCE is within 0.002 of its lowest and the final EMA-1 val AUC
within 0.0005 of its peak; delay if the five-seed mean of final minus lowest EMA-1 val BCE exceeds 0.005, or the
mean of peak minus final EMA-1 val AUC exceeds 0.001; inconclusive otherwise (E019's thresholds). Reported beside it
as a secondary result, not decisive: E019's rule on the live weights, applied to five seeds in its own terms
(removal if in all five seeds the final-weights val BCE is within 0.002 of the run's lowest per-epoch val BCE and
the final-weights val AUC within 0.0005 of the run's peak val AUC; delay if the five-seed mean of final minus lowest
val BCE exceeds 0.005 or the mean of peak minus final val AUC exceeds 0.001; inconclusive otherwise).

Rule 4, the checkpoint kept, decided on validation files only before any test look. The kept EMA (`ema1_best`) is
the final model if its val AUC exceeds the final weights' by at least 0.001 in every seed and by more than 0.002 on
the five-seed mean; otherwise the final weights are. Only `ema1_best` and `final` are candidates: `ema5_best`,
`ema1`, `ema5`, `best` and `es_trigger` are never evaluated on the test split. The kept EMA's val AUC is a maximum
over 120 readouts of the same validation rows; its optimism is reported per seed as the raw maximum minus the
maximum, on a 0.01-epoch grid over [61, 120], of a least-squares quartic fit to the EMA-1 val AUC of epochs 61-120
(on E019's seeds, from their 26-35 EMA readouts in that window: −0.00002 to +0.00003).

I002 follows from the rules: resolved if rule 1 is supported and rule 3 finds removal; mitigated if rule 1 is
supported and rule 3 finds delay or is inconclusive (the training fix lowers the issue metric, the decline that
remains is reported with rule 3's numbers, and the kept checkpoint, if rule 4 chooses the EMA, comes from before
it); still investigating if rule 1 is refuted or inconclusive, with the screen's other passes (E013, E017, E018) as
the next candidates.

Reported beside the rules, not decisive: per seed, the live weights' peak val AUC and lowest val BCE with their
epochs; the EMA-1 and EMA-5 at epoch 120 and each EMA's best reading and epoch; the isotonic-recalibrated val BCE,
and the fixed-weight training BCE and gap (500,000 training rows drawn with numpy's default_rng(20261213), network
in eval mode), of both the final weights and the kept EMA, which separates memorization from a lost averaging
benefit; the five-seed means of the final-weights val BCE and val AUC and of the EMA-1's best val AUC against E019's
three, the shrinkage from the selection seeds to fresh ones (an estimate of the winner's curse; for the EMA's best
it also reflects the denser readout, a maximum over 120 readouts against E019's 63-74); and the val AUC and val BCE
of the checkpoint rule 4 keeps against E003's DN (0.88307 ± 0.00178 and 0.42595 ± 0.00294 over five seeds), with
Welch's t and the 95% CI of the difference. The same EMA readout adds only +0.00005 to +0.00009 to E003's val AUC
(217-228 readouts per seed, best at the last; rigor review), so on the DN the two checkpoint policies nearly
coincide.

## Test part (registered 2026-12-15)
- Order. When the five runs have finished: (1) the validation readout (`analysis/i002_final_readout.py
  --validation`) applies rules 1-4 from validation files only, and its output is copied verbatim into this
  record's Results and committed, with the user's approval, before any test command (as E003 did); (2) one
  evaluation of the five runs at the checkpoint rule 4 chose, whatever the validation outcome (except the no-verdict
  case), with explicit run ids, by the project's evaluation command; (3) the test readout
  (`analysis/i002_final_readout.py`, default mode), which recomputes rule 4 from the same validation files.
- Command if rule 4 keeps the EMA: `python -m higgs.evaluate i002-final/e436bf34ef-s4 i002-final/e436bf34ef-s5
  i002-final/e436bf34ef-s6 i002-final/e436bf34ef-s7 i002-final/e436bf34ef-s8 --split test --checkpoint ema1_best
  --reason "E022 (I002 final model): pre-registered 5-seed test evaluation of the 1-epoch weight EMA at its best
  validation AUC (checkpoint ema1_best), weight decay 2e-2 at 120 epochs, against E003's DN"`.
- Command if rule 4 keeps the final weights: the same run ids with `--checkpoint final --reason "E022 (I002 final
  model): pre-registered 5-seed test evaluation of the final weights (epoch 120), weight decay 2e-2 at 120 epochs,
  against E003's DN"`.
- Why: it is the I002 study's final result, and the first modern configuration whose selection seeds lie above
  E003's DN on validation; the project compares models on the paper's test split only through registered
  evaluations. The evaluation selects nothing.
- Test rule, against E003's DN (five seeds; test AUC 0.8810, 0.8864, 0.8835, 0.8837, 0.8836, read from their
  `eval/test.json`): Welch's t-test, two-sided, of the five test AUCs against E003's five. "Above E003's DN on test"
  if the difference is positive with p < 0.05, "below" if negative with p < 0.05, "no difference detectable with
  five seeds" otherwise; the difference with its 95% CI either way. Power: with seed SDs near 0.0019 in both, the
  95% CI reaches about 0.0028 on each side.
- Published values (card `arxiv:1402.4735`). Table 1 DN/complete, 0.885 ± 0.002 over five initializations: Welch's
  t, as in E003, descriptive. Suppl. Table 3 (of the Supplementary Information), the network labelled "DN 6 layers"
  (five hidden layers of 300 in our count) on complete features, 0.893: one value with no stated spread or run
  count, treated as exact, as in E004: the one-sample t of the five test AUCs against 0.893 (df 4), its two-sided p
  and the 95% CI of the difference. Binding wording: "above 0.893" only if the five-seed mean exceeds 0.893 with p <
  0.05; "below 0.893" if it is below with p < 0.05; otherwise "not distinguishable from 0.893". Power: with a seed
  SD near 0.002, p < 0.05 above 0.893 needs a five-seed mean above about 0.8955; E019's kept-EMA readings averaged
  0.8935 on validation, so "not distinguishable" is the likely wording.
- TASK.md objective 2 ("Beat their best network, the 5-hidden-layer DN at test AUC 0.893 (Suppl. Table 3), selecting
  on validation only"; the paper labels it "DN 6 layers") is claimed only if the five-seed mean is above 0.893 with
  p < 0.05, it is above our own five-seed measurement of that network (E004's test AUCs, Welch's t two-sided p <
  0.05) once E004's registered evaluation exists (until then the claim waits), and the rigor review accepts it.
- Stated with every comparison against E003, Table 1 or Suppl. Table 3, and printed by the readout beside the
  measured values (active hours per seed, the test history found in the ledger): the checkpoint sentence of the
  branch rule 4 chose and the other sentences below, verbatim (`--selftest` compares them with this record).
- Disclosed with the result:
  - Checkpoint, if rule 4 keeps the EMA: the final model is the 1-epoch weight EMA kept at its best validation AUC
    (checkpoint ema1_best), a weight average within one run selected on validation, not an ensemble; E003's DN and
    the paper's networks are evaluated at their final weights, and on E003's DN the same readout adds 0.00005-0.00009
    to the val AUC.
  - Checkpoint, if rule 4 keeps the final weights: the final model is the final weights at epoch 120 (checkpoint
    final), as for E003's DN and the paper's networks.
  - Compute: 1,065,985 parameters against 279,901 for E003's DN and 370,201 for the "DN 6 layers" of Suppl. Table 3
    (five hidden layers of 300 in our count); 120 epochs at batch 1024 against 843-893 epochs at batch 100 for E003,
    whose active hours per seed were 12.6-17.9, epochs 1-200 included; the EMA readouts at every epoch add about
    1-2% to a run.
  - Selection: E019's configuration was chosen on seeds 1-3 in two rounds (the I002 screen, seven fixes against a
    control, then its confirmation of four arms); seeds 4-8 chose nothing but the checkpoint, by rule 4 on
    validation, before the test look.
  - Post hoc: rule 3 on the EMA and the EMA checkpoint of rule 4 were added after a post hoc reading of the EMA that
    E019 logged on seeds 1-3.
  - Suppl. Table 3 gives no spread or run count for 0.893; it is treated as exact.
- Per seed, descriptive: the test AUC with its DeLong 95% CI, the val AUC of the same checkpoint, and test minus
  val.
- Hygiene checks, which flag but do not change the readout: each run has exactly one test access in the ledger, with
  the checkpoint rule 4 chose and that branch's reason, whose AUC equals the test file (`eval/test.json` for
  `final`, `eval/test@ema1_best.json` for `ema1_best`); the readout stops with an error on a test file of the other
  checkpoint; no run holds any other test file; the five test files report the same rows; the ledger holds 14 test
  accesses (E001 4, E003 5, these 5), or 19 once E004's registered evaluation is in the ledger too, before or after
  this one, and none outside E001's 4, E003's 5, E004's 5 registered runs and these 5; no other run in the
  experiment's folder holds a test file. The readout's test-history disclosure names the accesses before this one as
  it finds them in the ledger.
- E004's registered readout expects 14 accesses in the ledger and none outside E001, E003 and its own runs. If this
  evaluation comes first, its flags for these five entries are expected (amendment in E004's Setup, 2026-12-15,
  committed before either test look).

## Setup
- Configuration `configs/modern/i002_final.yaml`: it extends `configs/modern/i002_wd2e-2_120ep.yaml` (E019) and sets
  only `experiment.name: i002-final` and the runtime keys `ema_eval_every_epochs: 1` and `ema_keep_best: true`. None
  of them enters the config hash, so the runs keep E019's training hash e436bf34ef in their own folder
  (`runs/i002-final/`).
- Seeds 4-8 (`i002-final/e436bf34ef-s4` to `-s8`). Seeds 1-3 were used by every arm of the screen and the
  confirmation.
- Queue `queue/q011-i002-final.yaml`, five runs, about 6.3 h alone on the GPU (E019: 73.7-74.7 active minutes
  per run; the EMA readouts at every epoch add 92-114 readouts per run, estimated at 1.0-1.3 minutes from E019's
  epochs with and without a readout, 1.3-1.8%; the measured active hours are reported). Then the validation
  evaluation of `ema1_best` (Readouts), about a minute for the five runs.
- Code: E019's training code (`src/` unchanged since commit ade3ab6) plus the EMA-best switch (commit ded6c91),
  which leaves training bit-identical. CPU tests (`tests/test_ema_keep_best.py`, 10 tests): the switch on or off,
  and readouts every epoch or every 5, give bit-identical `last.pt`, `best.pt`, metrics and validation files; a run
  resumed at an epoch end, mid-epoch or inside a continuation keeps the same bests; the kept checkpoint reproduces
  its logged val AUC and BCE to 1e-6; its test evaluation is ledgered as `ema1_best`; each test failed on a bug
  injected for it. With the switch off, three configurations give the same outputs as the code before the change. On
  MPS: `tests/test_ema_keep_best_mps.py`, run in the queue command right before q011 (three short MPS runs, switch
  off, off and on, must give bit-identical weights and optimizer state; q011 does not start otherwise, and with
  `HIGGS_MPS_CHECK=1` set on a machine without MPS a guard test fails instead of skipping).
- Readout: `analysis/i002_final_readout.py` (commit bb8b611), written with this registration and checked on fake
  runs before any run: `--selftest` (62 checks, among them both branches of rule 4, the no-verdict cases, a refused
  test file of the other checkpoint, ledger totals of 14 and 19, and the disclosures, reasons and rule wording
  against this record) and `tests/test_i002_final_readout.py` (32 tests, which caught each of 16 bugs injected one
  at a time).

## Results
*Validation part (2026-12-15), written before the test evaluation; the test part follows below it.* When it was
written no test evaluation of these runs had been made: none of the five runs holds a test file, and the test ledger
holds 9 entries (E001 4, E003 5).

Runs (q011, 2026-12-15 14:19 to 20:49 UTC, one at a time, with q007 stopped from 14:19:02 to 20:49:22 UTC):
run:i002-final/e436bf34ef-s4, -s5, -s6, -s7 and -s8. Commit a01ba07 (committed 14:18:32 UTC and merged into main
before the queue; the first run was created at 14:19:26 UTC). The only uncommitted file during the runs was
`memory/experiments/runs.jsonl` (each run's `code.diff`). The readout that ran is a01ba07's: it differs from
bb8b611's, which Setup cites, only in two registered phrases synced with this record, with no change of logic
(`git diff bb8b611 a01ba07 -- analysis/i002_final_readout.py`). SHA-256 of the kept checkpoints
(`checkpoints/ema1_best.pt`), taken before any test evaluation: s4 d5d1817608ea75b72a5e99eb0331a5b8de7eefae228da1c0745f140774b89231,
s5 abcf4142745dfc93b45289639d7b206c9463cdff2aa28929b2db56fa1b5ce42b,
s6 8a720ca8ae2703808e8deb2b797a212706aff065f7dc2a3a58826ae76bd15d01,
s7 04f70e14f4ac562224ef1e40740b931e2019f94c5025f6fe5a3b8c5af0187a70,
s8 c789fcf2fa11319a4d47e7a8a26356529066d9234973808342c9339d4fe3aa9b. The MPS check (`tests/test_ema_keep_best_mps.py`) ran first and passed: its three check runs are in
pytest's temporary folder of 14:19 UTC, and the queue started only after pytest exited 0. All five runs exited 0 and
completed 120 epochs, with no resume and no warning, error or traceback line in `stdout.log`. Four runs log their stop
as `early_stopping` and seed 7 as `max_epochs`, all at the 120-epoch floor (`min_epochs: 120`); seed 7's live val AUC
was still rising (best at epoch 119). The validation files of the kept EMA (`eval/val@ema1_best.json`) were written at
20:49 UTC by `python -m higgs.evaluate <the five runs> --split val --checkpoint ema1_best` on the MPS device, before
q007 resumed.

Compute, measured: 76.2-79.1 active minutes per run (`status.json` `active_seconds`; the readout's 1.27-1.32 h), 2.0-7.3%
more than E019's 73.7-74.7, where Setup estimated 1.3-1.8% for the readouts at every epoch. Training itself also ran
slower: the mean of the logged training throughput was 270,618-279,059 samples/s per run against E019's
279,489-283,469. The registered disclosure's "about 1-2%" is that estimate, not a measurement; the measured hours are
stated beside it.

Registered validation readout, `analysis/i002_final_readout.py --validation --threads 3` (run 2026-12-15 at 20:54 UTC
on the CPU, exit 0; it reads no test file), verbatim:

```
E022 registered validation readout (I002 final model; rules 1-4 from validation files only; no test file is read)
runs: /Users/alexcampbell/Documents/HeptapodAgenticAI-Example/runs/i002-final/e436bf34ef-s4 to -s8

1. Per seed: the final weights (eval/val.json, epoch 120) and the 1-epoch EMA kept at its best val AUC (eval/val@ema1_best.json)
| seed | run | final val BCE | final val AUC | kept EMA epoch | kept EMA val AUC | kept EMA val BCE | kept - final val AUC | active hours |
|---|---|---|---|---|---|---|---|---|
| 4 | i002-final/e436bf34ef-s4 | 0.42177 | 0.88764 | 90 | 0.89150 | 0.41202 | +0.00386 | 1.32 |
| 5 | i002-final/e436bf34ef-s5 | 0.42382 | 0.88739 | 88 | 0.89251 | 0.41023 | +0.00512 | 1.27 |
| 6 | i002-final/e436bf34ef-s6 | 0.42061 | 0.88878 | 89 | 0.89302 | 0.40940 | +0.00424 | 1.29 |
| 7 | i002-final/e436bf34ef-s7 | 0.41972 | 0.88733 | 99 | 0.88839 | 0.41719 | +0.00106 | 1.31 |
| 8 | i002-final/e436bf34ef-s8 | 0.42177 | 0.88758 | 87 | 0.89153 | 0.41187 | +0.00395 | 1.31 |
| 5-seed mean ± SD | | 0.42154 ± 0.00154 | 0.88775 ± 0.00059 | | 0.89139 ± 0.00180 | 0.41214 ± 0.00303 | +0.00364 | |

2. Rule 1, the issue metric against the screen's control (E011, seeds 1-3, unpaired; final weights)
   five-seed mean final val BCE 0.42154 (SD 0.00154) against E011's mean 0.46016 (SD 0.00638):
   below E011's mean - 2 SD (0.44739): yes; every seed below E011's lowest (0.45469): yes (s4 0.42177, s5 0.42382, s6 0.42061, s7 0.41972, s8 0.42177); mean final val AUC 0.88775 no lower than E011's mean - SD (0.87100): yes
   RULE 1 -> SUPPORTED
   (Rule 1 measures decay and training length together against a 40-epoch control.)

3. Rule 2, 120 epochs against 40 with fresh seeds: Welch's t, two-sided, of the five final val BCEs against E014's three (seeds 1-3)
   E022 0.42154 ± 0.00154 (n 5) against E014 0.42623 ± 0.00081 (n 3): difference -0.00470, 95% CI [-0.00673, -0.00266]; t = -5.64, df = 5.99, two-sided p = 0.00134
   RULE 2 -> "120 epochs confirmed"
   beside it, not decisive: the final val AUC, difference +0.00400, 95% CI [+0.00315, +0.00485]; t = 11.62, df = 5.85, two-sided p = 2.92e-05
   E022 trains three times as long as E014: 120 against 40 epochs; active hours per seed 1.27-1.32 against 0.41-0.50.

4. Rule 3, removal or delay read on the 1-epoch EMA (auc_ema1, loss_ema1 of epochs 1-120 in metrics.jsonl; final: eval/val@ema1.json)
| seed | peak EMA-1 val AUC (epoch) | final EMA-1 val AUC | peak - final | lowest EMA-1 val BCE (epoch) | final EMA-1 val BCE | final - lowest |
|---|---|---|---|---|---|---|
| 4 | 0.89150 (90) | 0.88768 | +0.00381 | 0.41202 (90) | 0.42173 | +0.00972 |
| 5 | 0.89251 (88) | 0.88750 | +0.00501 | 0.41021 (87) | 0.42336 | +0.01315 |
| 6 | 0.89302 (89) | 0.88895 | +0.00406 | 0.40939 (88) | 0.42009 | +0.01070 |
| 7 | 0.88839 (99) | 0.88748 | +0.00091 | 0.41717 (96) | 0.41936 | +0.00218 |
| 8 | 0.89153 (87) | 0.88773 | +0.00380 | 0.41187 (87) | 0.42153 | +0.00966 |
   every seed within 0.002 (BCE): no, within 0.0005 (AUC): no; five-seed means: final - lowest BCE +0.00908 (> 0.005: yes), peak - final AUC +0.00352 (> 0.001: yes)
   RULE 3 -> DELAY
   secondary, not decisive: E019's rule on the live weights (each run's 'eval' records, epochs 1-120; final: eval/val.json)
   seed 4: peak val AUC 0.88783 (epoch 111), peak - final +0.00019; lowest val BCE 0.41945 (epoch 99), final - lowest +0.00233
   seed 5: peak val AUC 0.88831 (epoch 98), peak - final +0.00092; lowest val BCE 0.41850 (epoch 95), final - lowest +0.00531
   seed 6: peak val AUC 0.88942 (epoch 102), peak - final +0.00064; lowest val BCE 0.41709 (epoch 102), final - lowest +0.00351
   seed 7: peak val AUC 0.88738 (epoch 119), peak - final +0.00004; lowest val BCE 0.41951 (epoch 115), final - lowest +0.00021
   seed 8: peak val AUC 0.88789 (epoch 105), peak - final +0.00031; lowest val BCE 0.41982 (epoch 97), final - lowest +0.00195
   five-seed means: final - lowest +0.00266, peak - final +0.00042 -> live weights: inconclusive

5. Rule 4, the checkpoint kept (validation files only; candidates ema1_best and final)
   kept EMA - final weights, val AUC per seed: s4 +0.00386, s5 +0.00512, s6 +0.00424, s7 +0.00106, s8 +0.00395; every seed >= 0.001: yes; five-seed mean +0.00364 > 0.002: yes
   RULE 4 -> the kept EMA (checkpoint ema1_best)
   optimism of the kept EMA's val AUC (raw maximum over 120 readouts - maximum of the quartic fit to epochs 61-120, 0.01-epoch grid): s4 +0.000052 (fit max 0.89145 at epoch 90.02), s5 +0.000001 (fit max 0.89251 at epoch 87.75), s6 +0.000007 (fit max 0.89301 at epoch 88.83), s7 +0.000080 (fit max 0.88831 at epoch 99.74), s8 -0.000036 (fit max 0.89157 at epoch 88.11)

6. I002 -> MITIGATED (rule 1 supported, rule 3 delay)

7. Reported beside the rules, not decisive
   a. Per seed: EMA-1 and EMA-5 at epoch 120 (eval/val@ema1.json, val@ema5.json) and each EMA's best reading (summary.json ema.best)
   seed 4: EMA-1 at 120 0.88768 / 0.42173, EMA-5 at 120 0.88834 / 0.42024 (val AUC / BCE); best EMA-1 0.89150 / 0.41202 at epoch 90, best EMA-5 0.89119 / 0.41291 at epoch 97
   seed 5: EMA-1 at 120 0.88750 / 0.42336, EMA-5 at 120 0.88823 / 0.42154 (val AUC / BCE); best EMA-1 0.89251 / 0.41023 at epoch 88, best EMA-5 0.89216 / 0.41239 at epoch 95
   seed 6: EMA-1 at 120 0.88895 / 0.42009, EMA-5 at 120 0.88961 / 0.41844 (val AUC / BCE); best EMA-1 0.89302 / 0.40940 at epoch 89, best EMA-5 0.89288 / 0.40955 at epoch 96
   seed 7: EMA-1 at 120 0.88748 / 0.41936, EMA-5 at 120 0.88772 / 0.41894 (val AUC / BCE); best EMA-1 0.88839 / 0.41719 at epoch 99, best EMA-5 0.88809 / 0.41811 at epoch 107
   seed 8: EMA-1 at 120 0.88773 / 0.42153, EMA-5 at 120 0.88834 / 0.42018 (val AUC / BCE); best EMA-1 0.89153 / 0.41187 at epoch 87, best EMA-5 0.89139 / 0.41307 at epoch 94
   b. Checkpoint passes on the CPU (checkpoints/last.pt and ema1_best.pt; 500,000 validation rows; 500,000 training rows from default_rng(20261213); eval mode)
| seed | checkpoint | val BCE | val BCE recalibrated | train BCE | gap val - train | val AUC | train AUC | AUC gap train - val |
|---|---|---|---|---|---|---|---|---|
| 4 | final | 0.42177 | 0.41887 | 0.38154 | +0.04023 | 0.88764 | 0.90784 | +0.02020 |
| 4 | ema1_best | 0.41202 | 0.41150 | 0.39347 | +0.01855 | 0.89150 | 0.90160 | +0.01011 |
| 5 | final | 0.42382 | 0.41956 | 0.37667 | +0.04715 | 0.88739 | 0.91026 | +0.02287 |
| 5 | ema1_best | 0.41023 | 0.40974 | 0.39118 | +0.01905 | 0.89251 | 0.90284 | +0.01033 |
| 6 | final | 0.42061 | 0.41711 | 0.37871 | +0.04190 | 0.88878 | 0.90924 | +0.02046 |
| 6 | ema1_best | 0.40940 | 0.40889 | 0.39076 | +0.01865 | 0.89302 | 0.90302 | +0.01001 |
| 7 | final | 0.41972 | 0.41885 | 0.40107 | +0.01865 | 0.88733 | 0.89741 | +0.01008 |
| 7 | ema1_best | 0.41719 | 0.41675 | 0.40340 | +0.01380 | 0.88839 | 0.89618 | +0.00779 |
| 8 | final | 0.42177 | 0.41900 | 0.38357 | +0.03819 | 0.88758 | 0.90682 | +0.01924 |
| 8 | ema1_best | 0.41187 | 0.41137 | 0.39508 | +0.01679 | 0.89153 | 0.90075 | +0.00922 |
| mean | final | 0.42154 | 0.41868 | 0.38431 | +0.03722 | 0.88775 | 0.90631 | +0.01857 |
| mean | ema1_best | 0.41214 | 0.41165 | 0.39478 | +0.01737 | 0.89139 | 0.90088 | +0.00949 |
   c. Five-seed means (fresh seeds 4-8) against E019's three (seeds 1-3, the selection seeds); fresh - selection estimates the winner's curse
   final val BCE: E022 0.42154 ± 0.00154, E019 0.42072 ± 0.00327, fresh - selection +0.00082
   final val AUC: E022 0.88775 ± 0.00059, E019 0.88875 ± 0.00183, fresh - selection -0.00100
   1-epoch EMA, best val AUC: E022 0.89139 ± 0.00180, E019 0.89351 ± 0.00196, fresh - selection -0.00212
   d. The rule-4 checkpoint (ema1_best) against E003's DN on validation (final weights at its 2014-rule stop, five seeds): Welch's t, two-sided
   val AUC: E022 0.89139 ± 0.00180, E003 0.88307 ± 0.00178; difference +0.00832, 95% CI [+0.00571, +0.01093]; t = 7.35, df = 8.00, p = 8.01e-05
   val BCE: E022 0.41214 ± 0.00303, E003 0.42595 ± 0.00294; difference -0.01381, 95% CI [-0.01816, -0.00945]; t = -7.31, df = 7.99, p = 8.37e-05

8. Next (E022, Test part): copy this output into the record's Results and commit it, with the user's approval, before any test command; then the one registered test evaluation:
   python -m higgs.evaluate i002-final/e436bf34ef-s4 i002-final/e436bf34ef-s5 i002-final/e436bf34ef-s6 i002-final/e436bf34ef-s7 i002-final/e436bf34ef-s8 --split test --checkpoint ema1_best --reason "E022 (I002 final model): pre-registered 5-seed test evaluation of the 1-epoch weight EMA at its best validation AUC (checkpoint ema1_best), weight decay 2e-2 at 120 epochs, against E003's DN"

Stated with every comparison against E003, Table 1 or Suppl. Table 3 (E022, Disclosed with the result, verbatim):
  - Checkpoint, if rule 4 keeps the EMA: the final model is the 1-epoch weight EMA kept at its best validation AUC (checkpoint ema1_best), a weight average within one run selected on validation, not an ensemble; E003's DN and the paper's networks are evaluated at their final weights, and on E003's DN the same readout adds 0.00005-0.00009 to the val AUC.
  - Compute: 1,065,985 parameters against 279,901 for E003's DN and 370,201 for the "DN 6 layers" of Suppl. Table 3 (five hidden layers of 300 in our count); 120 epochs at batch 1024 against 843-893 epochs at batch 100 for E003, whose active hours per seed were 12.6-17.9, epochs 1-200 included; the EMA readouts at every epoch add about 1-2% to a run.
  - Selection: E019's configuration was chosen on seeds 1-3 in two rounds (the I002 screen, seven fixes against a control, then its confirmation of four arms); seeds 4-8 chose nothing but the checkpoint, by rule 4 on validation, before the test look.
  - Post hoc: rule 3 on the EMA and the EMA checkpoint of rule 4 were added after a post hoc reading of the EMA that E019 logged on seeds 1-3.
  - Suppl. Table 3 gives no spread or run count for 0.893; it is treated as exact.
  Measured beside them: active hours per seed s4 1.32, s5 1.27, s6 1.29, s7 1.31, s8 1.31.
```

`labmind compare i002-final i002-wd2e-2-120ep i002-wd2e-2 i002-control --baseline i002-control --also loss --also
auc_ema1`. None of its columns is a registered value: it groups E022 with E019 (the same config hash e436bf34, eight
runs), and it reads each run at its best-val-AUC evaluation, not at the final weights (issue I004).

```
grp  config    experiment                    n  states       best val_auc       val_loss @sel      val_auc_ema1 @sel  test  epochs  time/run  optim.weight_decay  train.max_epochs  train.early_stopping.min_epochs
---  --------  ----------------------------  -  -----------  -----------------  -----------------  -----------------  ----  ------  --------  ------------------  ----------------  -------------------------------
A    e436bf34  i002-final,i002-wd2e-2-120ep  8  completed:8  0.8886 ± 0.0013    0.4188 ± 0.0025    0.8905 ± 0.0022    -     120     1h16m     0.02                120               120
B    87a97516  i002-wd2e-2                   3  completed:3  0.8838 ± 3.94e-04  0.4259 ± 8.01e-04  0.8842 ± 4.35e-04  -     40      26m47s    0.02                40                40
C    427d380b  i002-control                  3  completed:3  0.8725 ± 3.56e-04  0.4461 ± 7.97e-04  0.8742 ± 6.46e-04  -     40      24m13s    0.0001              40                40
A vs C: val_auc diff +0.01609 (Welch p=1.74e-10)
A vs C: val_loss @sel diff -0.02722 (Welch p=5.82e-10)
A vs C: val_auc_ema1 @sel diff +0.01627 (Welch p=1.76e-08)
B vs C: val_auc diff +0.01131 (Welch p=3.57e-06)
B vs C: val_loss @sel diff -0.02016 (Welch p=6.52e-06)
B vs C: val_auc_ema1 @sel diff +0.00997 (Welch p=6.78e-05)
@sel: read at the evaluation where val_auc is best (the checkpoint selection keeps)
```

### Test part (2026-12-15, after the registered evaluation)
The validation part, with the rigor review's fixes, was committed as e99632f (branch i002-step6-final-report) at
21:43:17 UTC with the user's approval, before any test look. The registered evaluation ran once, 9 s later, from the
project root in the venv, exactly as registered (the five explicit run ids, `--checkpoint ema1_best`, the registered
reason; default device, the MPS GPU, beside q007). The ledger records one access per run at 21:43:26-21:43:32 UTC,
14 test accesses in the project. Test AUC per seed: 0.89169, 0.89269, 0.89337, 0.88865, 0.89214. The readout
(`analysis/i002_final_readout.py --threads 3`, unchanged since a01ba07; exit 0) printed, verbatim:

```
E022 registered test readout (checkpoint ema1_best, by rule 4 recomputed from the validation files: kept EMA - final val AUC per seed +0.00386, +0.00512, +0.00424, +0.00106, +0.00395, mean +0.00364)

test-set accesses in the ledger: 14 (registered: 14, or 19 with E004's registered evaluation; expected here 14); test rows (n, positive fraction): [(500000, 0.529014)]

| seed | run | checkpoint epoch | test AUC [95% DeLong CI] | val AUC (same checkpoint) | test - val | active hours |
|---|---|---|---|---|---|---|
| 4 | i002-final/e436bf34ef-s4 | 90 | 0.8917 [0.8908, 0.8926] | 0.8915 | +0.0002 | 1.32 |
| 5 | i002-final/e436bf34ef-s5 | 88 | 0.8927 [0.8918, 0.8935] | 0.8925 | +0.0002 | 1.27 |
| 6 | i002-final/e436bf34ef-s6 | 89 | 0.8934 [0.8925, 0.8942] | 0.8930 | +0.0004 | 1.29 |
| 7 | i002-final/e436bf34ef-s7 | 99 | 0.8886 [0.8878, 0.8895] | 0.8884 | +0.0003 | 1.31 |
| 8 | i002-final/e436bf34ef-s8 | 87 | 0.8921 [0.8913, 0.8930] | 0.8915 | +0.0006 | 1.31 |
| 5-seed mean ± SD | | | 0.8917 ± 0.0018 | | +0.0003 ± 0.0002 | |

Test rule: Welch's t, two-sided, of the five test AUCs against E003's DN (its five eval/test.json)
   E022 0.89171 ± 0.00182 against E003 0.88361 ± 0.00190: difference +0.00809, 95% CI [+0.00538, +0.01081]; t = 6.87, df = 7.98, two-sided p = 0.00013
   TEST RULE -> "Above E003's DN on test"

Table 1 DN/complete, 0.885 ± 0.002 over five initializations (descriptive, Welch's t as in E003): difference +0.00671, 95% CI [+0.00391, +0.00950]; t = 5.54, df = 7.93, two-sided p = 0.000563
Suppl. Table 3, "DN 6 layers" on complete features, 0.893 (one value, treated as exact): one-sample t = -1.59, df = 4, two-sided p = 0.187; difference -0.00129, 95% CI [-0.00356, +0.00097]
   WORDING (binding) -> "not distinguishable from 0.893"

E004's registered evaluation does not exist yet.
OBJECTIVE 2 (TASK.md) -> not claimed: the five-seed mean is not above 0.893 with p < 0.05.

Disclosed with the result (E022 record, verbatim):
  - Checkpoint, if rule 4 keeps the EMA: the final model is the 1-epoch weight EMA kept at its best validation AUC (checkpoint ema1_best), a weight average within one run selected on validation, not an ensemble; E003's DN and the paper's networks are evaluated at their final weights, and on E003's DN the same readout adds 0.00005-0.00009 to the val AUC.
  - Compute: 1,065,985 parameters against 279,901 for E003's DN and 370,201 for the "DN 6 layers" of Suppl. Table 3 (five hidden layers of 300 in our count); 120 epochs at batch 1024 against 843-893 epochs at batch 100 for E003, whose active hours per seed were 12.6-17.9, epochs 1-200 included; the EMA readouts at every epoch add about 1-2% to a run.
  - Selection: E019's configuration was chosen on seeds 1-3 in two rounds (the I002 screen, seven fixes against a control, then its confirmation of four arms); seeds 4-8 chose nothing but the checkpoint, by rule 4 on validation, before the test look.
  - Post hoc: rule 3 on the EMA and the EMA checkpoint of rule 4 were added after a post hoc reading of the EMA that E019 logged on seeds 1-3.
  - Suppl. Table 3 gives no spread or run count for 0.893; it is treated as exact.
  Measured beside them: active hours per seed s4 1.32, s5 1.27, s6 1.29, s7 1.31, s8 1.31.
  Test history, as the ledger records it: 9 test accesses before this evaluation (E001 4: baldi2014-dn-all-200/e5ba492053-s1 (final and es_trigger), baldi2014-dn-all-200/e5ba492053-s2 (final and es_trigger); E003 5: baldi2014-dn-all-published/21642f2c1e-s1 (final), baldi2014-dn-all-published/21642f2c1e-s2 (final), baldi2014-dn-all-published/21642f2c1e-s3 (final), baldi2014-dn-all-published/21642f2c1e-s4 (final), baldi2014-dn-all-published/21642f2c1e-s5 (final)); this evaluation adds 5 (checkpoint ema1_best of i002-final/e436bf34ef-s4 to -s8, with the registered reason).
```

## Analysis
Validation only: `analysis/i002_final_diagnosis.py` (run 2026-12-15 on the CPU, 3 threads, beside q007; sections 0-2,
deterministic) beside the registered readout in Results. Nothing here changes a rule's verdict.

Inputs and run health (section 0). The 15 score files read here (`eval/val_scores.npz` and
`eval/val@ema1_best_scores.npz` of the five runs, E003's `eval/val_scores.npz`) store the labels of the paper
protocol's validation rows 10,000,000-10,499,999 in file order (equal to `data/processed/y.npy` there), reproduce the
AUC of their eval json exactly, and agree with a CPU recompute of `last.pt` or `ema1_best.pt` on the first 20,000
rows to 3.6e-5 in probability. The five runs completed 120 epochs without a resume, a NaN or a diverged event
(`status.json`, `metrics.jsonl` events, `stdout.log`). Thirteen values of the readout, recomputed from the raw files
without its code, match it at its printed precision: seed 7's rule-4 difference (+0.00106, from the json files and
from the stored scores), seed 5's EMA-1 peak (0.89251, epoch 88), lowest val BCE (0.41021, epoch 87) and final minus
lowest (+0.01315), seed 6's final val BCE (0.42061), the five-seed mean (0.42154), E011's bound (0.44739), rule 2's
difference (−0.00470) and p (0.00134), and seed 7's optimism (+0.000080, from an independent quartic fit). The rigor
review (2026-12-15) recomputed rules 1-4 from the run files without the readout's code and reproduced every value;
a CPU pass of `last.pt` and `ema1_best.pt` over the 500,000 validation rows reproduced every AUC to 1.1e-8.

Predictions (Hypothesis and prediction), checked on validation. The five-seed means fall in their predicted ranges:
final-weights val BCE 0.42154 (predicted 0.414-0.427), final-weights val AUC 0.88775 (0.885-0.892) and the kept EMA's
val AUC 0.89139 (0.890-0.896). Rule 1 is supported, rule 3 finds delay and rule 4 keeps the EMA, as predicted, so
I002 is mitigated. Two predictions fail, both in seed 7: its EMA-1 peaks at epoch 99, outside the predicted 80-98
(the other four at epochs 87-90), and its kept EMA gains +0.00106 over its final weights, below the predicted 0.002-
0.007 in every seed (the other four +0.00386 to +0.00512).

Seed 7 collapsed and recovered (section 1; issue I003). Epochs count as in I003's scripts: a 'train' record's 0-based
epoch + 1, so the records that `metrics.jsonl` labels epoch 40 belong to epoch 41. Level with the other four seeds
until then (live val AUC −0.0041 to +0.0001 from their mean at epochs 10, 20, 30 and 39), seed 7's val AUC fell to
0.7756 after epoch 40 (val BCE 0.6002) and to 0.5046 after epoch 41 (val BCE 0.6913, a near-constant output), and the
four running-training-BCE records of epoch 41 read 0.6841-0.6914, the base-rate entropy (6 records at or above 0.68,
epochs 41-42). The jump began in the 1,765 unlogged steps that end epoch 40, at 0.76 of the peak learning rate, with no
build-up: the last record before it (0.4522) lay 0.0016 above the run's minimum. The jump is a rise of +0.2319 across
the epoch boundary, so I003's within-epoch measure misses it; it finds one rise above 0.05 later (+0.0605 in epoch 48,
lr 0.67 of the peak). The 1-epoch EMA read val AUC 0.4118 after epoch 41 and 0.6856 after epoch 42; the 5-epoch EMA
fell to 0.7158 after epoch 43. The run recovered within epoch 42 (val AUC 0.8427) and regained its pre-collapse best
live val AUC (0.8675) at epoch 54, its best EMA-1 (0.8786) at epoch 59 and its best EMA-5 (0.8722) at epoch 65, but not
all its units: at the final weights 5% of hidden layer 3, 53% of layer 4 and 66% of layer 5 are dead (largest
pre-activation below −10 on the first 20,000 validation rows), against no dead unit in layers 1-3, 0-9% in layer 4 and
12-26% in layer 5 in seeds 4, 5, 6 and 8; the kept EMA (epoch 99) has 5%, 53% and 53%. The square root of AdamW's second
moment exceeds 1e-8 in 45% of the entries of W4 and 16% of W5 (the other four seeds 82-100% and 63-74%): those units get no gradient.
Weight decay cannot revive them: AdamW's decoupled decay acts on the weight matrices only (`src/higgs/train.py`,
`make_optimizer`), so it moves a dead unit's pre-activation toward its bias, and at the final weights of the eight
120-epoch runs at 2e-2, 1,559 of the 1,560 dead units in layers 3-5 have a bias below −10 (medians −11.5 to −15.1 per
layer) and incoming weights 16-56 times smaller in norm than the live units' (section 1g). In seed 7, 213 of the 232
units of layer 4 that were dead at epoch 49 (median bias −12.4) are still dead at epoch 120 and 19 are back above −10
with biases near −11; layer 5 died mostly after the recovery (99 dead units at epoch 49, 339 at epoch 120).
With 53% and 66% of its last two hidden layers lost, seed 7 fits the training rows less (fixed-weight training BCE
0.40107 against 0.37667-0.38357; Results 7b) and its EMA-1 peaks later and lower (0.88839 at epoch 99; the other four
0.89150-0.89302 at epochs 87-90). The other four seeds' mean EMA-1 had reached seed 7's EMA-1 of epochs 60, 80 and 99 by
epochs 41, 62 and 68, a gap that grows: the collapse lowered the ceiling more than it delayed the run. Its final
weights are the least overfit and the best calibrated of the five (val BCE 0.41972, the lowest; ECE 0.0088 against
0.0166-0.0209; section 2d). Smaller events of the same kind: E022 seeds 6 and 8 and E019 seed 3 lose 0.048, 0.076
and 0.013 live val AUC for one epoch (epochs 38, 33 and 35, at 0.78-0.83 of the peak learning rate) and recover by the
next; the running BCE rises by more than 0.005 within an epoch 4, 1, 5, 7 and 6 times in seeds 4-8 (epochs 26-61;
E019's seeds 2, 7 and 4) and by more than 0.05 only in seeds 7 (epoch 48) and 8 (+0.0870, epoch 45). One of the 14
runs at weight decay 2e-2 (E014, E019, E021, E022) collapsed; none of the six 40-epoch ones lost more than 0.01 val
AUC in an epoch.

What the collapse changes under the registered rules: no verdict. The no-verdict clause does not apply: the run
completed, and its final weights and kept EMA give 488,787 and 489,078 distinct validation scores and val AUC 0.88733
and 0.88839. So the rules read all five seeds as registered, and the test evaluation covers seed 7's kept EMA, a
working model of this configuration with part of two hidden layers dead; leaving the seed out after seeing it would
select seeds on their outcome. The collapse moves the values the rules read. Seed 7 gives the lowest final val BCE
(0.41972, in favour of rules 1 and 2), the smallest EMA decline (peak minus final EMA-1 val AUC +0.00091, final minus
lowest EMA-1 val BCE +0.00218; rule 3's five-seed means stay above their thresholds) and the smallest rule-4 margin,
+0.00106 against the every-seed threshold of 0.001. Rule 4 reads the raw maximum; measured from the maximum of the
quartic fit that the readout reports beside it (0.88831), seed 7's margin would be +0.00098. Without seed 7 the SD of
the kept EMA's val AUC over seeds would be 0.00075 instead of 0.00180 (section 1f), so the spread that the registered
test comparison with E003 meets is set by this seed.

Where the kept EMA gains over the final weights (section 2; paired by seed). +0.00364 ± 0.00153 val AUC (paired t 95%
[+0.00174, +0.00554]; per seed paired DeLong z 16.5-35.4). The gain is positive in each of the 93 validation slices
(deciles of the 7 high-level masses, lepton pT and the missing energy; 0, 1 or 2 b-tagged jets) in all five seeds and
largest where events are sparse: without a b-tagged jet (4,652 rows, 0.9%; +0.0195, seeds +0.0033 to +0.0281), in the
top deciles of m_wwbb (+0.0082), m_wbb (+0.0078), m_jlv (+0.0078), m_jjj (+0.0073) and the missing energy (+0.0069),
and in the lowest decile of m_bb (+0.0077); +0.0020 to +0.0030 in the central deciles (outer deciles +0.0059, inner
+0.0032). The pattern repeats across seeds (the 90 decile gains correlate +0.89 to +0.94 between seeds) and differs
between bins beyond noise (Cochran's Q on the per-slice paired DeLong differences, p < 0.013 for every variable and
seed); seed 7 gains least in every slice (+0.0004 to +0.0033). On the ROC curve the gain falls in about equal parts on
the background-efficiency bands 0.01-0.1, 0.1-0.3 and 0.3-1 (shares 0.27-0.30, 0.30-0.34 and 0.32-0.35 per seed),
which hold 5%, 18% and 77% of the area, so it is concentrated at high purity: signal efficiency at background
efficiency 1e-3 0.0869 ± 0.0057 for the final weights and 0.1045 ± 0.0033 for the kept EMA (+0.0175, paired 95%
[+0.0075, +0.0276]), at 1e-2 0.2737 and 0.2902 (+0.0165); signal fraction of the 1% highest-scored events 0.9956 and
0.9985. The final weights are overconfident at both ends: observed minus predicted +0.006 to +0.026 in the 9 lowest of
20 equal-count score bins and −0.006 to −0.023 in the 10 highest (ECE 0.0165 ± 0.0046, Platt slope 0.881 ± 0.033); the
kept EMA has the same pattern smaller (+0.002 to +0.010 in the 9 lowest bins, −0.001 to −0.006 in the 9 highest; ECE
0.0050 ± 0.0006, slope 0.966 ± 0.005). Of the kept EMA's val BCE gain of 0.0094, 0.0070 is ranking (isotonic BCE 0.41868 to 0.41165, fitted
in-sample) and 0.0023 calibration (0.00283 to 0.00049). Per event the kept EMA lowers the loss on 41-44% of the
events and raises it slightly on the rest; the per-event changes correlate weakly between seeds (Spearman +0.13 to
+0.17), their slice means strongly. Reading: the decline that the kept EMA avoids (rule 3) is I002's memorization,
concentrated in the sparse regions of the input and carried by a logit scale that grows overconfident (E019,
Analysis); the seed that memorized least gains least.

Against E003's DN, on validation only (wording accepted by the rigor review, 2026-12-15). E022's kept checkpoint
lies above E003's DN. The 1-epoch weight EMA kept at its best validation AUC (checkpoint ema1_best, the highest of 120
per-epoch readouts on the same 500,000 validation rows) reached val AUC 0.89139 ± 0.00180 over five fresh seeds
(4-8), against 0.88307 ± 0.00178 for E003's DN at its final weights over five seeds: +0.00832 (95% CI +0.00571 to
+0.01093; Welch's t = 7.35, df 8.0, two-sided p = 8.0e-5). At the final weights of both, the same checkpoint policy,
the difference is +0.00468 (95% CI +0.00250 to +0.00685; Welch p = 0.0028; descriptive, not registered). These are
validation readings after selection: E019's configuration was chosen on seeds 1-3 with these validation rows, and
each run's kept epoch was chosen on them again (estimated optimism of that maximum −0.00004 to +0.00008 per seed).
They do not estimate test AUC and are not compared with the paper's published values, which are test AUCs. The
comparison with E003 is decided by the registered test evaluation. In each of the 25 seed pairs a paired DeLong test
on the shared validation rows gives z 15.6-59.5; without seed 7 the difference is +0.00907 (descriptive). Stated with
it (Test part, verbatim), with the measured active hours per seed (1.27-1.32):
- Checkpoint, if rule 4 keeps the EMA: the final model is the 1-epoch weight EMA kept at its best validation AUC
  (checkpoint ema1_best), a weight average within one run selected on validation, not an ensemble; E003's DN and
  the paper's networks are evaluated at their final weights, and on E003's DN the same readout adds 0.00005-0.00009
  to the val AUC.
- Compute: 1,065,985 parameters against 279,901 for E003's DN and 370,201 for the "DN 6 layers" of Suppl. Table 3
  (five hidden layers of 300 in our count); 120 epochs at batch 1024 against 843-893 epochs at batch 100 for E003,
  whose active hours per seed were 12.6-17.9, epochs 1-200 included; the EMA readouts at every epoch add about
  1-2% to a run.
- Selection: E019's configuration was chosen on seeds 1-3 in two rounds (the I002 screen, seven fixes against a
  control, then its confirmation of four arms); seeds 4-8 chose nothing but the checkpoint, by rule 4 on
  validation, before the test look.
- Post hoc: rule 3 on the EMA and the EMA checkpoint of rule 4 were added after a post hoc reading of the EMA that
  E019 logged on seeds 1-3.
The "about 1-2%" is the registered estimate; the runs took 2.0-7.3% longer than E019's (Results).

Where the kept EMA gains over E003's DN (section 2; unpaired, five seeds each). +0.00832 val AUC (Welch 95% [+0.00571,
+0.01093]; Results 7d). The kept EMA is above the DN in all 93 slices (Welch 95% interval above 0 in each; +0.0054 to
+0.0147, median +0.0085), most where the DN is weakest (correlation over slices with the DN's slice AUC −0.76): the top
deciles of m_jj (+0.0137, +0.0147) and the lowest of m_wbb and m_wwbb (+0.0130 each). Of the AUC difference, 25%, 43%
and 31% lie in the background-efficiency bands 0.01-0.1, 0.1-0.3 and 0.3-1; the signal efficiency is higher at every
working point read (+0.0084 [+0.0030, +0.0138] at background efficiency 1e-3, +0.0171 at 1e-2, +0.0236 at 0.1, +0.0130
at 0.3), and the 1% highest-scored events are as pure (0.9985 against 0.9986). The DN is the better calibrated (ECE
0.0034 ± 0.0009, Platt slope 0.985 ± 0.003, calibration part 0.00037 against 0.00049), so the kept EMA's val BCE
advantage over it (0.01381, Results 7d) is ranking (isotonic BCE 0.41165 against 0.42558, a difference of 0.01393,
of which the kept EMA's larger calibration part gives back 0.00012). E022's final weights
are +0.00468 above the DN (Welch 95% [+0.00250, +0.00685]) but below it without a b-tagged jet (−0.0134 [−0.0229,
−0.0039], the one slice whose interval lies below 0) and at background efficiency 1e-3 (signal efficiency −0.0091),
and level with it in the top deciles of m_wwbb, m_wbb, the missing energy and lepton pT (−0.0014 to +0.0005). Of the
kept EMA's lead over the DN, +0.0047 comes with the training recipe (the final weights) and +0.0036 from the
checkpoint, and the checkpoint part lifts the sparse regions and the high-purity end above the DN.

Test part (2026-12-15; Results, Test part; rigor review of the test claims: accept, in the wording below). E022's
final model is the 1-epoch weight EMA kept at its best validation AUC (checkpoint ema1_best). In one pre-registered
evaluation of five fresh seeds (4-8), it reaches test AUC 0.8917 ± 0.0018 (mean ± SD; seeds 0.8917, 0.8927, 0.8934,
0.8886, 0.8921). That is above E003's DN at its final weights (0.8836 ± 0.0019, five seeds): +0.0081, 95% CI +0.0054
to +0.0108, Welch's t = 6.87, df 8.0, two-sided p = 0.00013. In every seed pair a paired DeLong test on the shared
500,000 test rows gives z 28.5-53.6, so the difference also exceeds the evaluation noise. Against the paper's best
network, Suppl. Table 3's "DN 6 layers" at 0.893 (one value, treated as exact), the mean is not distinguishable from
0.893: −0.0013, 95% CI −0.0036 to +0.0010, one-sample t = −1.59, df 4, p = 0.19. Objective 2 is not claimed. Against
Table 1's DN/complete (0.885 ± 0.002), the difference is +0.0067 (Welch p = 0.0006), descriptive. Seed 7, whose
training collapsed transiently at epochs 40-41 (I003), is included. Test history: 9 accesses before this evaluation
(E001 4, E003 5); this one added 5, 14 in total. Every selection used validation only. Stated with it (Test part,
verbatim), with the measured active hours per seed (1.27-1.32):
- Checkpoint, if rule 4 keeps the EMA: the final model is the 1-epoch weight EMA kept at its best validation AUC
  (checkpoint ema1_best), a weight average within one run selected on validation, not an ensemble; E003's DN and
  the paper's networks are evaluated at their final weights, and on E003's DN the same readout adds 0.00005-0.00009
  to the val AUC.
- Compute: 1,065,985 parameters against 279,901 for E003's DN and 370,201 for the "DN 6 layers" of Suppl. Table 3
  (five hidden layers of 300 in our count); 120 epochs at batch 1024 against 843-893 epochs at batch 100 for E003,
  whose active hours per seed were 12.6-17.9, epochs 1-200 included; the EMA readouts at every epoch add about
  1-2% to a run.
- Selection: E019's configuration was chosen on seeds 1-3 in two rounds (the I002 screen, seven fixes against a
  control, then its confirmation of four arms); seeds 4-8 chose nothing but the checkpoint, by rule 4 on
  validation, before the test look.
- Post hoc: rule 3 on the EMA and the EMA checkpoint of rule 4 were added after a post hoc reading of the EMA that
  E019 logged on seeds 1-3.
- Suppl. Table 3 gives no spread or run count for 0.893; it is treated as exact.

This compares two recipes at different budgets, not the same network trained better. E022's network has 3.8 times
the parameters of E003's DN (1,065,985 against 279,901; 2.9 times the 370,201 we count for "DN 6 layers", whose
parameters the paper does not give). It trains 120 epochs at batch 1024 (1.27-1.32 active hours per seed) against
843-893 epochs at batch 100 (12.6-17.9 hours on the same machine, where batch 100 is overhead-bound). It is read at a
validation-selected weight average, while the DN is read at its final weights; the same readout adds 0.00005-0.00009
to the DN's validation AUC. The paper's networks were read at their final weights too, according to the authors'
released code, not the paper's text, which states only its stopping rule: the 4-hidden-layer script saves the model
at the end of training with `MonitorBasedSaveBest` commented out, and `computeauc.py` evaluates that model (card
arxiv:1402.4735, Training protocol, evaluation, "stated in code"). No script was released for "DN 6 layers", so for
that network it is an inference (reference check of the I002 report, 2026-12-15). On validation the readout gave
+0.0036 of E022's +0.0083 lead over the DN. E022's final weights were not evaluated on test, so how much of the test
lead the readout gives is not known. No experiment separates width, activation, optimizer, decay, schedule and
readout.

Test minus validation, per seed, was +0.00019 to +0.00060 for the kept EMA (mean +0.00032 ± 0.00018). For E003's DN,
whose final weights were not chosen to maximize validation AUC, it was +0.00027 to +0.00069 (mean +0.00054 ±
0.00016). Both moved up from validation to test. The kept EMA moved 0.00022 less, about one standard error once the
DeLong noise of the two 500,000-row splits is counted (95% CI about −0.0006 to +0.0002; Welch's t on the seeds alone,
p = 0.07). That is the size an optimism from choosing the epoch and the configuration on validation would have, but
it is not distinguishable from zero. The data bound such an optimism to at most about 0.0006 AUC, under a tenth of
the +0.0081 test lead. The test comparison used no validation numbers. Seed 7's kept EMA is the lowest on test as on
validation (0.88865, 0.0038 below the mean of the other four), and E022's hypothesis is supported: rules 1 and 4
held as predicted, rule 3 found the predicted delay, and the two failed predictions concern seed 7 only.

## Follow-ups
- I002 step 6 (2026-12-15): the report `reports/I002-modern-mlp-peaks-early-then-memorizes/` and the troubleshooting
  lesson `modern-adamw-mlp-on-full-higgs-memorizes-late-in-the-cosine` (supported; a pre-registered confirmation where
  the decline was largest, 5x1024 or lr 2e-3, or on another dataset, would validate it).
- Objective 2 needs a five-seed test mean above 0.893 with p < 0.05 (about 0.8953 or more at this spread) and E004's
  registered test evaluation of the paper's "DN 6 layers" (q007, expected 2026-12-17).
- I003: seed 7's collapse at decay 2e-2 and the bias mechanism (dead units behind biases below −10 that the decay does
  not reach) point to decay on the biases, normalization before the activation and update clipping as fixes.
- A schedule that keeps the EMA's advantage without selecting on validation (a learning-rate floor, or a shorter
  anneal read on the EMA; card arxiv:2411.18704).

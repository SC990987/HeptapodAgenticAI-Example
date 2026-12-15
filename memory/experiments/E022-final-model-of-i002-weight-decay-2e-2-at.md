---
type: experiment
id: E022-final-model-of-i002-weight-decay-2e-2-at
title: 'Final model of I002: weight decay 2e-2 at 120 epochs, five fresh seeds, pre-registered
  test evaluation'
status: queued
result: pending
hypothesis: 'Weight decay 2e-2 trained for 120 epochs (E019''s configuration), retrained
  with five fresh seeds, keeps its I002 gain: the five-seed mean final-weights val
  BCE lies more than two of the control''s seed SDs below E011''s (below 0.44739),
  every seed below E011''s lowest, with no loss of val AUC beyond one SD; the 1-epoch
  weight EMA still declines after its peak (a delay, not a removal), and the EMA kept
  at its best validation AUC beats the final weights by at least 0.001 in every seed
  and by more than 0.002 on the mean'
stage: final
baseline: E011-i002-screen-control-the-lr-4e-3-modern-m
runs: []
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

## Analysis

## Follow-ups

---
type: experiment
id: E029-batchnorm-at-weight-decay-4e-2-instead-o
title: BatchNorm at weight decay 4e-2 instead of 2e-2 in I003's final configuration,
  120 epochs
status: completed
result: supported
hypothesis: 'With BatchNorm before each SiLU, AdamW weight decay 4e-2 instead of 2e-2
  in I003''s final configuration (E028: 5x512, lr 4e-3, batch 1024, cosine over 120
  epochs, seeds 4-8) raises the validation AUC of the checkpoint E028''s rule 3 keeps:
  the mean paired difference with E028 over seeds 4-8 is positive with p < 0.05 (paired
  t, two-sided), and no seed fails in the sense of I003'
stage: confirmation
baseline: E028-final-model-of-i003-i002-s-final-configu
runs: [i003-final-wd4e-2/ece0601371-s4, i003-final-wd4e-2/ece0601371-s5, i003-final-wd4e-2/ece0601371-s6,
  i003-final-wd4e-2/ece0601371-s7, i003-final-wd4e-2/ece0601371-s8]
queue: queue/q013-i003-final.yaml
sources: ['arxiv:2405.13698', 'arxiv:1803.05407', 'arxiv:2411.18704', E025-batchnorm-before-the-activation-against,
  E028-final-model-of-i003-i002-s-final-configu, I003-deep-modern-mlp-collapses-to-constant]
tags: [modern, weight-decay, batchnorm, ema, objective-2]
date: '2026-12-16'
---

## Hypothesis and prediction
In I003's screen, BatchNorm before each SiLU ended higher at weight decay 4e-2 (bed C) than at 2e-2 (bed D) on the same
seeds 1-3 after 40 epochs: final-weights val AUC 0.89197, 0.89163, 0.89144 against 0.88707, 0.88637, 0.88669, a paired
difference of +0.0050 (paired t p = 0.0009, I003 rigor review of 2026-12-16), and its val AUC fell less from its best
(0.0017-0.0019 from epochs 35-36, against 0.0042-0.0048 from epoch 30). The screen did not register this comparison:
4e-2 was a test bed chosen because it collapses without normalization, not a weight decay tuned for BatchNorm, and the
arm was the best of the screen's 10 arm configurations. Weight decay 2e-2 was tuned without normalization (I002). At lr
4e-3 and 9,765 steps per epoch, AdamW's averaging timescale 1 / (lr × wd × steps per epoch) (arxiv:2405.13698) is 0.64
epochs at 4e-2 against 1.28 at 2e-2.

This experiment repeats I003's final model (E028) with `optim.weight_decay: 4.0e-2` and nothing else changed, on the
same seeds 4-8, so the comparison with E028 is paired by seed (same initialization and order of the training rows).
It is a validation experiment toward TASK.md objective 2; it is not part of I003's decision.

Prediction: no seed fails, and the paired difference with E028 at the kept checkpoints is positive, between +0.001
and +0.006 (the screen's +0.0050 at 40 epochs, shrunk for selection and for the longer schedule).

## Decision rules
Fixed 2026-12-16 before any run of this configuration.

Readouts: as E028 (the final weights `eval/val.json`; the 1-epoch EMA with BatchNorm statistics re-estimated, kept at
its best val AUC, `eval/val@ema1_best.json` checked against `summary.json` and `metrics.jsonl` to 1e-5; never
labmind's best column, I004). Each experiment's checkpoint is chosen by E028's rule 3 applied to its own five runs.

No verdict: a run that fails or diverges (exit code 1 or 2) leaves the experiment without a verdict.

Rule 1, the issue metric: E028's rule 1 on these five runs (supported if none fails, refuted if 2 or more fail,
inconclusive if 1 fails).

Rule 2, against E028: the paired t-test by seed (this experiment minus E028, seeds 4-8) of the val AUC of each
experiment's kept checkpoint, two-sided. "4e-2 higher on validation" if the mean difference is positive with p < 0.05,
"lower" if negative with p < 0.05, "no difference detectable with five seeds" otherwise; the difference with its 95%
CI either way. Beside it, not decisive: the same test on the final weights and on the kept EMAs whatever rule 3
chooses.

Supported if rule 1 is supported and rule 2 finds 4e-2 higher; refuted if rule 1 is refuted or rule 2 finds it lower;
inconclusive otherwise. If E028 has no verdict, this experiment is read against E022's five runs instead, descriptively.

Test evaluation: none registered. If this experiment is supported, a test evaluation of its kept checkpoint may be
registered afterwards, with its reason and rule, before any look; none of its runs may hold a test file before that.
Amendment, 2026-12-17, after the validation readout and before any test look of E028 or E029 (rigor review of the
validation readout, finding 9): E028 carries TASK.md objective 2 (E028, Test part, amendment of 2026-12-17). A test
evaluation of this experiment, if one is ever registered, is descriptive: it can neither carry nor rescue objective
2, and its ledger entries are disclosed with E004's readout, which expects none of these runs, and with any
objective-2 claim.

Reported beside the rules, not decisive: per seed, the live weights' peak val AUC and epoch, the final val AUC and the
decline between them; each EMA's best reading and epoch; the share of dead units per hidden layer at the final
weights and the kept checkpoint.

## Setup
- Configuration `configs/modern/i003_final_wd4e-2.yaml`: it extends `configs/modern/i003_final.yaml` (E028) and sets
  only `experiment.name: i003-final-wd4e-2` and `optim.weight_decay: 4.0e-2`. Seeds 4-8, 120 epochs, full protocol
  data, without the step-level diagnostics.
- Queue `queue/q013-i003-final.yaml`, entries 5-9, after E028's five runs; they can be left out (the user's choice
  of compute) and run later with `--only 5,6,7,8,9`. Recorded 2026-12-16, before the queue starts: training hash
  ece0601371, runs `i003-final-wd4e-2/ece0601371-s4` to `-s8`; the code, tests and GPU check are E028's (E028,
  Setup); duration alone on the GPU 94-99 min per run, 7.8-8.3 h for the five. The kept EMA's validation file is
  written after the runs by `python -m higgs.evaluate <the five runs> --split val --checkpoint ema1_best`, and
  `analysis/i003_final_readout.py --validation` reads E029 beside E028. No test evaluation is registered.

## Results
*2026-12-17, validation only; no test evaluation is registered and none of the five runs holds a test file.*

Runs (q013 entries 5-9, 2026-12-17 09:00:27 to 16:52:00 UTC, one at a time on the GPU, after E028's five):
run:i003-final-wd4e-2/ece0601371-s4, -s5, -s6, -s7 and -s8, commit 0e0b100 (E028, Results). All five exited 0 after
120 epochs without a resume, in 5,329-6,008 s of active time (89-100 min; estimate 94-99), the 240 re-estimations of a
run in 75.5-78.6 s (0.315-0.327 s each). The kept EMA's validation files were written by the registered command at
16:52:08-16:52:13 UTC. SHA-256 of the kept checkpoints (`checkpoints/ema1_best.pt`):
s4 d6155d00232cb4a07b1d07ed68e092591e8e49aa382fdb582ad79b7b102bf9ef,
s5 f0c0d460583efe74d16d70bf3a50ad4da05c4e80821ef220ba595e355e3facd0,
s6 4c39ade6fb03a4a75283d5e1b332e2815daae4b6f176de546700932e155feb45,
s7 75f74d0c53190b82f4683d9a85b85dec6697d6ccb014e4b078e67c4f7334c59b,
s8 866dc82d5313fcf1beff10e4ba023692827485a0570751ed46830e443d9362f7.

The registered readout (`analysis/i003_final_readout.py --validation --threads 3`, 2026-12-17 18:33:50-18:34:40 UTC,
exit 0; the whole output is in E028's Results) printed for this experiment, verbatim (section 7; the dead and gain-off
shares of its item 6d are in E028's Results):

```text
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
```

## Analysis
*2026-12-17, validation only. Every number is printed by `analysis/i003_final_diagnosis.py` (its section in brackets);
E028's Analysis holds the full diagnosis of the late decline that both experiments show.*

Rules 1 and 2 were met as registered (Results), and nothing below changes them. Doubling the decay moved the kept EMA
by +0.00020 but changed the late phase far more:
- **Later onset, half the decline [1].** The 1-epoch EMA peaks at epoch 90.0 ± 2.0 (seeds 4-8: 88, 91, 89, 93, 89;
  lr 0.151 of its peak, 2.7% of the schedule's lr integral to come) instead of 71.0 ± 2.2 (lr 0.365, 10.7%), the live
  weights at 100.8 ± 0.8 (lr 0.065) instead of 84.0 ± 3.2. To epoch 120 the val AUC falls 0.00994 ± 0.00048 (EMA-1)
  and 0.00465 ± 0.00032 (live weights), against E028's 0.01728 and 0.01050. The final weights' lead over E028
  (+0.00751, Results) is this smaller decline; the kept EMAs differ by 0.0002.
- **Less memorization [2, 3].** At the final weights the fixed-weight gap val BCE - train BCE is 0.0783 against
  E028's 0.1268 (0.0189 against 0.0209 at the kept EMAs), and the training AUC 0.9245 against 0.8886 on validation. Of
  the val BCE rise from the kept EMA (+0.0274), 71% survives held-out isotonic recalibration (ranking) and 29% is
  calibration (Platt slope 0.985 to 0.784). As in E028 the excess is diffuse: 6-8% above the kept EMA's BCE in every
  decile of the reference score.
- **Smaller norms, larger effective step [4a, 4d].** At epoch 120 the hidden weight norms are 0.44-0.53 of E028's. The
  norm recursion of a scale-invariant matrix under AdamW (E028's Analysis) reproduces them with the same per-layer
  offsets as E028's (layers 2-4 at 1.04-1.29 times, with each run's update RMS). At a given lr, twice the decay gives a
  larger effective step (at equilibrium sqrt(2 lr wd), derived in the script), so E029 reaches the step at which
  E028's EMA peaked only later in the anneal: its EMA-1 peak comes at 0.41 times E028's lr but at 0.86 times its
  effective step (0.0059 against 0.0068 rad per update, layers 2-4), its live peak at 0.31 times the lr and 0.70 times
  the step. With less of the schedule left after the onset (2.7% of the lr integral against 10.7%), the decline is
  smaller.
- **Larger averaging gain [1, 4f].** At matched epochs the 1-epoch EMA leads the live weights by more than in E028
  (epoch 70 +0.0141 against +0.0088, 80 +0.0107 against +0.0072, 90 +0.0090 against +0.0053), as a larger step per
  update predicts; at the live peak by +0.0044 (+0.0004 of it from re-estimated statistics), and the kept EMA leads the
  live peak by +0.0058.
- **More units switched off [4a; Results, item 6d].** At the kept EMA the gain-off shares are higher in every layer
  (layer 1 0.654 against 0.540, layer 2 0.344 against 0.142); in E028's seed 7 these shares settle by epochs 16-36
  [4c], so this is an early effect of the decay, not part of the late phase.
- **I005 [5].** The five kept EMA readouts are reproduced within 0.000013 val AUC on statistics re-estimated from fresh
  training rows (five-seed mean 0.89898, 0.89899 and 0.89899 with the three draws, against the logged 0.89899); at
  epoch 120 the old code would have read the 1-epoch EMA 0.0023-0.0055 and the 5-epoch EMA 0.069-0.211 too low.

## Follow-ups
- Supported, but the gain at the kept checkpoint (+0.00020) is about half the evaluation error of a five-seed mean;
  no test evaluation (E028 carries objective 2; amendment of 2026-12-17).
- Weight decay 4e-2 halves the late decline of the BatchNorm network (live 0.00465 against 0.01050; EMA-1 0.00994
  against 0.01728) and lifts the final weights by +0.00751: a lead for I006-batchnorm-mlp-memorizes-late-in-the-cosi,
  with more units switched off by their gain as its risk.

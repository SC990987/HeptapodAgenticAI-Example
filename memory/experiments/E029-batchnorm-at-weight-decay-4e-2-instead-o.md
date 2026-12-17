---
type: experiment
id: E029-batchnorm-at-weight-decay-4e-2-instead-o
title: BatchNorm at weight decay 4e-2 instead of 2e-2 in I003's final configuration,
  120 epochs
status: queued
result: pending
hypothesis: 'With BatchNorm before each SiLU, AdamW weight decay 4e-2 instead of 2e-2
  in I003''s final configuration (E028: 5x512, lr 4e-3, batch 1024, cosine over 120
  epochs, seeds 4-8) raises the validation AUC of the checkpoint E028''s rule 3 keeps:
  the mean paired difference with E028 over seeds 4-8 is positive with p < 0.05 (paired
  t, two-sided), and no seed fails in the sense of I003'
stage: confirmation
baseline: E028-final-model-of-i003-i002-s-final-configu
runs: []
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
<!-- Paste `labmind compare` output: effect size with uncertainty, cost. -->

## Analysis
<!-- Why it worked or failed; anomalies; whether the decision rule was met. -->

## Follow-ups

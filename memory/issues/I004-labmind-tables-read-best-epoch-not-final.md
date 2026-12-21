---
type: issue
id: I004-labmind-tables-read-best-epoch-not-final
title: 'labmind compare, leaderboard and writeup read metrics at the best-val-AUC
  epoch, not at the final weights that train.select: final keeps'
status: open
severity: medium
phase: evidence
metric: null
evidence: [E014-weight-decay-2e-2-against-1e-4-for-the-l, E015-dropout-0-1-on-every-hidden-layer-of-the,
  E016-dropout-0-2-on-every-hidden-layer-of-the, 'script:analysis/i002_screen_readout.py']
sources: []
experiments: []
tags: [reporting, labmind, model-selection]
created: '2026-12-14'
updated: '2026-12-21'
---

## Symptom
In the I002 screen (q008 and q009, 24 runs whose configs set `train.select: final`; the registered metric is
that of the final weights, `eval/val.json`), the tables labmind generates read every metric at the evaluation with
the best val AUC instead:
- The generated Results block of `reports/I002-modern-mlp-peaks-early-then-memorizes/README.md` (refreshed
  2026-12-14, 20:36 CST) gives E014 a val AUC of 0.8838 and a val BCE change of -0.0202 against the control; the
  registered final-weights values are 0.88374 and -0.0339 (`analysis/i002_screen_readout.py`). It gives E015 and
  E016 val AUCs of 0.8460 and 0.8361, their peaks at epochs 2-3, while their final weights output a constant (val
  AUC 0.5000, val BCE 0.69132). Its facts block says the issue metric is read "at the checkpoint that `val_auc`
  selects".
- `labmind compare --also loss`, `labmind leaderboard` and the best configs of `labmind status` read the same way
  (status on 2026-12-14: i002-wd2e-2 0.8838 ± 3.94e-04).
Found by the rigor review of the I002 screen (2026-12-14, finding F10). Earlier records worked around it: E001,
E002 and E003 note that the Welch line of `labmind compare` compares val-selected bests. For the annealed DNs the
two readings agree within 1e-4 (E003: final weights 0.88307 ± 0.00178 against 0.8831 at the best epoch); for runs
that peak early and then decline (I002) they differ by up to 0.35 AUC.
- New evidence, 2026-12-21 (q020, E049 and E050): for networks whose kept checkpoint is a weight EMA
  (`runtime.ema_keep_best`), the tables read the live weights' best epoch, not the kept EMA. `labmind status` on
  2026-12-21 ranks E049's width arm last of the three configurations (best 0.9076, against 0.9082 for the depth arm
  and 0.9080 for E041), while the registered metric, the kept EMA-1 in `summary.json` `ema.best.ema1.auc`, ranks it
  first (0.911100, against 0.910934 and E041's five-seed 0.908999; `reports/E049-.../tables/q020_readout.txt`). The
  generated screening tables of E049's, E050's and E005's reports carry the same reading; their prose names the
  registered metric beside them.

## Diagnosis
`value_at_selection` (`labmind/report.py`, l.249, labmind 0.2.0) reads a metric "at the evaluation where
`primary` is best", falling back to `eval/<split>.json` only when the metric is not logged per epoch;
`group_values` uses it for `--also` metrics and each run's best evaluation for the primary metric. The run's
`train.select` is not read anywhere on this path, and `writeup.py` (l.622) states the same rule in the facts block.
The run files are correct: `eval/val.json` holds the final checkpoint at epoch 40 (checked for all 24 runs by the
readout), and the per-epoch records hold every evaluation. Not a data, training or evaluation error.

## Literature
Not applicable: a reporting defect in the project's tooling, not a learning problem.

## Candidate fixes
1. In labmind (the user's repository): read the checkpoint each run's config selects (`train.select: final`
   reads `eval/<split>.json`, `best` the best evaluation), or add an option such as `--at final|best` to compare,
   leaderboard, status and writeup, with tests. It changes another repository, so it waits for the user's approval.
2. Workaround until then: report text takes registered metrics from the pre-registered readouts (for I002,
   `analysis/i002_screen_readout.py`), and a report labels a generated table as a best-epoch reading wherever the
   two readings differ.

## Resolution
Open. The workaround (2) is in use from the I002 report's section 4 on.

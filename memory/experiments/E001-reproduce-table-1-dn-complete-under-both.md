---
type: experiment
id: E001-reproduce-table-1-dn-complete-under-both
title: Reproduce Table 1 DN complete at 200 epochs and at the first early-stopping trigger
status: completed
result: inconclusive
hypothesis: Our paper-protocol implementation reproduces Table 1 DN/complete (test
  AUC 0.885 +- 0.002) under at least one of the two stopping rules
baseline: null
runs: [baldi2014-dn-all-200/e5ba492053-s1, baldi2014-dn-all-200/e5ba492053-s2]
queue: queue/q003-reproduce-dn-all.yaml
sources: ['arxiv:1402.4735']
tags: [reproduction, baldi2014, stopping-rule]
date: '2026-12-09'
---

## Hypothesis and prediction
Our implementation of the paper protocol (`configs/base.yaml`; protocol table in paper card `arxiv:1402.4735`)
reproduces Table 1, DN with complete features: test AUC 0.885 ± 0.002 (benchmark `higgs_baldi2014:dn_all`),
under at least one of the two stopping rules found in the paper's sources.

Prediction: the 200-epoch model reaches val AUC of about 0.88-0.89. The released script's rule may trigger long
before epoch 200, because `valid_objective` includes the growing L2 term (run:calibrate/3ec2472cc5-s1: the
objective rose at epoch 3 while the validation loss still fell).

Which checkpoint stands for which rule:
- released script, `Or(MonitorBased(N=10), EpochCounter(200))`: `es_trigger` if it triggered before epoch 200,
  otherwise `final`;
- 200 epochs (the paper text's minimum): `final`.

Decision rule, fixed 2026-12-09 before any result:
- **Reproduced:** the 2-seed mean test AUC is within 0.004 of 0.885 (twice the published std) for at least one
  rule. That rule becomes the protocol for every paper-protocol config (dn6_all next).
- **Below** (< 0.881) under both rules: check, in order, the stopping rule, the L2 convention, the momentum form
  and the initialization before testing any new idea.
- **Above** (> 0.889): look for split or protocol mismatches before believing it.

## Setup
- Queue `queue/q003-reproduce-dn-all.yaml`: `configs/baldi2014/dn_all_200.yaml` (4×300 tanh, paper
  initialization, SGD with batch 100, lr 0.05 · 1.0000002^-step, momentum 0.9 → 0.99 over 200 epochs, L2 1e-5;
  exactly 200 epochs, with the released rule's stop recorded with its weights), seeds 1 and 2.
- Full fidelity: train rows [0, 10M), validation [10M, 10.5M). Baseline: the published value (no internal one
  yet).
- Compute: 2 × 2.8 h on the M5 (50 s per epoch, measured in run:calibrate/3ec2472cc5-s1).
- Test evaluation, once per checkpoint, after both seeds finish:
  `python -m higgs.evaluate baldi2014-dn-all-200 --split test --reason "E001: reproduction of Table 1 DN/complete"`,
  plus `--checkpoint es_trigger` for runs that have one.

## Results
Runs (q003, 2026-12-10): run:baldi2014-dn-all-200/e5ba492053-s1 and run:baldi2014-dn-all-200/e5ba492053-s2,
`configs/baldi2014/dn_all_200.yaml` (hash e5ba492053), commit b9f1fdf, MPS. Each ran 200 epochs in 2h45m at
203.5k samples/s, as calibrated. Seed 2's code.diff touches only `memory/experiments/runs.jsonl`. Seed 1's
first attempt was interrupted after 18 min (exit 3) and archived by a queue reset
(`runs/_archive/20261210T033537Z-q003-reproduce-dn-all`); the reported seed 1 is a fresh run (resumes 0).
Test evaluations: exactly the 4 pre-registered ones (test ledger, 2026-12-10T13:23Z, reason "E001:
reproduction of Table 1 DN/complete").

| rule (checkpoint) | seed | epoch | val AUC [95% DeLong CI] | test AUC [95% DeLong CI] |
|---|---|---|---|---|
| 200 epochs (`final`) | 1 | 200 | 0.8631 [0.8621, 0.8641] | 0.8634 [0.8624, 0.8644] |
| 200 epochs (`final`) | 2 | 200 | 0.8669 [0.8659, 0.8679] | 0.8675 [0.8665, 0.8685] |
| 200 epochs, 2-seed mean ± sd (spread) | | | 0.8650 ± 0.0027 (0.0038) | **0.8654 ± 0.0029** (0.0041) |
| first trigger (`es_trigger`) | 1 | 67 | 0.8544 [0.8534, 0.8554] | 0.8549 [0.8538, 0.8559] |
| first trigger (`es_trigger`) | 2 | 92 | 0.8574 [0.8564, 0.8584] | 0.8578 [0.8568, 0.8588] |
| first trigger, 2-seed mean ± sd (spread) | | | 0.8559 ± 0.0021 (0.0030) | **0.8563 ± 0.0021** (0.0029) |
| published, Table 1 DN complete (n=5) | | | | 0.885 ± 0.002 |

- Against the published value: 200 epochs −0.0196 (Welch p = 0.035); first trigger −0.0287 (Welch p = 0.005).
- 200 epochs vs first trigger, paired DeLong on val: +0.0087 ± 0.0003 (s1), +0.0095 ± 0.0003 (s2), z 35 and 38.
  On test the differences are +0.0085 and +0.0097. Test minus val is +0.0003 to +0.0006 in all four cases.
- Seed 2 minus seed 1 (final, paired DeLong on val): +0.0038 ± 0.0002 (z 15.5).
- `stop_reason` is `early_stopping` for both seeds. At epoch 200 the MonitorBased countdown stood at −9 (s1)
  and −20 (s2): the last new best of the val objective came at epochs 181 and 170.

`labmind compare baldi2014-dn-all-200 --benchmark higgs_baldi2014:dn_all` (its "best val_auc" column is the
val-selected epoch, 181 or 195, not the protocol's model):
```
grp  config    experiment            n  states       best val_auc     test             epochs  time/run
A    e5ba4920  baldi2014-dn-all-200  2  completed:2  0.8673 ± 0.0016  0.8654 ± 0.0029  200     2h45m
[A] vs higgs_baldi2014:dn_all = 0.885 ± 0.002 (n=5) [Table 1 (tab:auc), DN complete] | ours on test: 0.8654 ± 0.0029 (n=2) | diff -0.0196 (Welch p=0.0348) -> significantly worse
```
Cost: 5.5 h of M5 time.

## Analysis
**Correction (2026-12-10, after the runs).** The registration read the released script's
`Or(MonitorBased(N=10), EpochCounter(200))` as stopping at whichever fires first, so at most 200 epochs. That was
wrong. pylearn2's `Or` continues while any criterion says continue, and the 2013-2014 `EpochCounter` counted its
own calls, which the lazy `any()` made only on epochs where `MonitorBased` signalled stop: the script stopped on
the 200th such epoch. The authors' README states that the published deep networks trained for about 1000 epochs
(card `arxiv:1402.4735`, Ambiguities 2). So `es_trigger` (epochs 67 and 92) is only the first MonitorBased
trigger, and no pylearn2 version stops the script there. With 30 (s1) and 42 (s2) stop signals by epoch 200,
the 2014 rule would have trained our runs to at least epochs 370 and 358. Under pylearn2 from April 2015 on, `EpochCounter`
counts epochs but sets its offset when first called, which the lazy `Or` delays to the first stop signal: the
script stops at the first stop signal at least 200 epochs after the first trigger, no earlier than epochs 267
(s1) and 292 (s2). No pylearn2 version we read stops it at epoch 200 or at the first trigger (third reference
check, 2026-12-10; card Ambiguities 2); the four commits to the module from August-November 2014, read later the same day, keep call
counting (6e5702ae and 48a0b2c9 stop on the 201st signal; 4a0ff0e5 reverts them; 12bc23f1 removes `__call__`).
Neither checkpoint tests the published training length. Registered title, before the correction: "Reproduce
Table 1 DN complete under both stopping rules". Text below written
before the correction says "released rule" for `es_trigger`; read it as the first trigger.

**Decision (rule as written on 2026-12-09):** the 2-seed mean test AUC is 0.8654 for the 200-epoch rule and
0.8563 at the first trigger (registered as the released rule). Both are below 0.881, so the outcome is **Below**
at both registered checkpoints, and no stopping rule becomes the protocol for paper-protocol configs. The
paper-text rule read literally (200 epochs) does not reproduce Table 1 with two seeds. The checkpoint registered
for the released script (the first trigger) matches no pylearn2 version, and the released script's actual rule
(2013-2014 pylearn2: stop on the 200th MonitorBased stop signal) was not run, so the hypothesis ("under at least
one of the two stopping rules") remains untested for it. Result: **inconclusive** (changed from refuted on
2026-12-10, second rigor review). As the rule prescribes, the stopping rule, the L2 convention, the momentum form and the
initialization were checked, in that order, before any new idea (issue I001-dn-complete-below-table-1). By code
reading (2026-12-10) the L2 convention (pylearn2 `coeff * T.sqr(W).sum()` on the batch-mean cross-entropy), the
momentum form and the initialization match the released code; the stopping rule does not (correction above).

Prediction check. The val AUC at 200 epochs was predicted at about 0.88-0.89; it is 0.865. The released script's
criterion was predicted to trigger early because the L2 term grows. It did trigger early (epochs 67 and 92), but the L2
term is not the cause. The term (val objective minus val loss) rises only during the first 16-22 epochs, from
0.015-0.016 to 0.020-0.021. It then settles at 0.017-0.018 by epochs 100-150 and ends at 0.0178 (s1) and
0.0190 (s2). Replaying the rule on the val loss alone stops at the same or an earlier epoch (53 for s1, 92 for
s2). Epoch-to-epoch noise in the val loss stops it, not the penalty.

Curves (`analysis/e001_curves.py`):
- No overfitting. The running train loss tracks the val loss: 0.4566 vs 0.4583 (s1) and 0.4520 vs 0.4531 (s2)
  at epoch 200, with a mean gap of +0.0006 and +0.0016 over epochs 150-200. Gaps above 0.005 occur only in the
  first 4 epochs and in 10-12 isolated noisy epochs per seed (largest 0.010).
- Seed 1 plateaus over the last 40 epochs; seed 2 still rises slowly. Mean val AUC over epochs 161-180 and 181-200 is 0.8649 and 0.8647 (s1),
  and 0.8665 and 0.8668 (s2). The slope over epochs 151-200 is −0.0001 (s1) and +0.0004 (s2) per 10 epochs,
  against +0.0012 and +0.0008 over epochs 101-150.
- The effective step lr/(1−momentum) falls from 0.49 at epoch 1 to 0.071 at epoch 172, then rises to 0.092 at
  epoch 200, because the momentum ramp outpaces the lr decay. While it rose, val loss changed by +0.0005 (s1) and +0.0003 (s2) from epochs
  163-177 to 191-200, within noise (z 0.7 and 0.4); train loss went up by 0.0009 (s1) and down by 0.0005 (s2).
- Val AUC moves with sd 0.0009 from epoch to epoch over epochs 181-200, on a fixed validation set.

Diagnosis on validation data (`analysis/e001_val_slices.py`; details in the issue):
- Ruled out: data, split and feature-order errors (CSV rows equal `X.npy`/`y.npy` at every split boundary),
  AUC computation errors (labmind = scikit-learn = stored value to 1e-7), MPS inference errors (scores match
  CPU to 3e-6), and a val/test mismatch.
- Large iterate noise at epoch 200. Averaging the weights of the best and final checkpoints gives val AUC
  0.8682 (s1, epochs 181 and 200) and 0.8709 (s2, epochs 195 and 200): +0.0020 and +0.0025 over the better
  (val-selected) endpoint, +0.0036 and +0.0041 over the epoch 181-200 mean. `best` was selected on this
  validation set, so the gain over final (+0.005, +0.004) includes that selection. Consistent with iterate
  noise; whether it scales with the step size is untested.
- The two final models are miscalibrated in opposite directions: mean predicted probability 0.518 and 0.549,
  against 0.530 observed.
- The deficit is not localized. Every measurable improvement (es_trigger to final, seed 1 to seed 2, the
  2-seed ensemble) is spread over all deciles of the masses, the lepton and jet pT and the b-tag multiplicity.
- Taken together (post hoc), the curves are consistent with a model still limited by iterate noise at epoch
  200, before the schedule's annealing phase. How much of the gap that explains is unknown: rough
  extrapolations of the noise term alone (step 0.092 to 0.012 at fixed time; they model neither the anneal to the
  lr floor nor the extra epochs) give 0.004-0.010, uncertain up to about 0.015. *Withdrawn 2026-12-10:* the
  earlier caveat that the released script stops by epoch 200 rested on the misreading corrected above. The
  published networks trained for about 1000 epochs, which makes training length the leading candidate, on the
  authors' statement; these runs cannot say how much of the gap it closes.

Rigor review (2026-12-10, first): accept with caveats. It shared the misreading of the released script; its
stopping-rule findings (a faithful reimplementation falling 0.029 short with no code difference; no annealing
phase in the released code) are withdrawn. The rest stands: the rule was written before the runs (commit
7102c7f) and applied as written; the 4 test evaluations match the registration. The verdict rests on the gap in published
SDs (8.8-10.8 at 200 epochs, 13.6-15.1 at the first trigger), not on the Welch p-values (df 1.4 and 1.8; a
one-sample t-test gives p = 0.067 and 0.033). Two seeds are below the guideline of three: add a third before
quoting the spread or a p-value. "Both rules" meant the first trigger (then read as the released rule) and the
paper text read literally; training past epoch 200 is untested.

Rigor review (2026-12-10, second, of the corrected version): accept with caveats. Required and applied: result
inconclusive rather than refuted (the released script's actual rule was not run); training length is the
leading candidate, not the leading explanation, and the extrapolations model the noise term only; "no pylearn2
version we read" for the epoch-200 claim; the first review's stopping-rule findings withdrawn. Also applied:
the L2 convention is ruled out as a protocol difference only (the code reading covers the released script, not
the unrecorded copies of the published runs); precision may differ (not stated in the paper); the data file of
the published runs is unknown; remaining explanations are examples, not a complete list. The new numbers
reproduce (30/42 stop signals, 370/358, 267/292, 5.3 seed SDs). Design notes for I001: restore the
MonitorBased state (best, countdown -9/-20) and the stop-signal counts (30/42) when resuming; fix the monitored
channel in advance; register the evaluated checkpoint before the runs; 158-800 more epochs (about 2.2-11 h per
seed); a new run directory; a third seed before quoting a spread or a p-value.

Anomalies:
1. The interrupted first attempt of seed 1, archived and rerun fresh.
2. As implemented, the paper-text rule (`dn_all.yaml`: countdown from epoch 1, deferred to `min_epochs: 200`)
   would also have stopped at exactly epoch 200 in both seeds. The config comment that reads `early_stopping`
   as "the paper-text rule would also stop here" holds only under that reading. See lesson
      `deferred-early-stopping-countdown-stops-at-min-epochs`.
3. The registration misread the released script's stopping rule (correction at the top of Analysis), found
   after the runs when the reference check read the authors' README.


## Follow-ups
- I001-dn-complete-below-table-1: take it through the fix workflow (training length to the published ~1000
  epochs; the L2 convention is settled by code).
- `configs/baldi2014/dn6_all.yaml` waits for I001: q003 validated no stopping rule.

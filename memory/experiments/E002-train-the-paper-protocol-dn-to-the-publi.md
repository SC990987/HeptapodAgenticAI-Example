---
type: experiment
id: E002-train-the-paper-protocol-dn-to-the-publi
title: Train the paper-protocol DN to the published length (authors' 2014 stopping
  rule)
status: completed
result: supported
hypothesis: Continuing each E001 run from epoch 200 under the authors' 2013-2014 pylearn2
  stopping rule (stop on the 200th MonitorBased stop signal on valid_objective, cap
  1000 epochs) raises the 2-seed mean val AUC at the stopping checkpoint to at least
  0.881
stage: screening
baseline: E001-reproduce-table-1-dn-complete-under-both
runs: [baldi2014-dn-all-published/21642f2c1e-s1, baldi2014-dn-all-published/21642f2c1e-s2]
queue: queue/q004-i001-published-length.yaml
sources: ['arxiv:1402.4735', 'arxiv:2310.07831', I001-dn-complete-below-table-1]
tags: [reproduction, baldi2014, stopping-rule, training-length, I001]
date: '2026-12-10'
---

## Hypothesis and prediction
I001's leading candidate is training length. The authors' README states that the published deep networks trained
for about 1000 epochs (card `arxiv:1402.4735`, Ambiguities 2). Their released script's
`Or(MonitorBased(valid_objective, 1e-5, N=10), EpochCounter(200))` under the 2013-2014 pylearn2 stops on the 200th
epoch with a MonitorBased stop signal. E001 stopped at epoch 200, before the schedule anneals: the effective step
lr/(1-mu) is 0.092 there and falls to 0.034 at epoch 250, 0.012 at 300 and 0.0017 at 400, with the lr reaching
its 1e-6 floor near epoch 541. The models were still noisy at epoch 200 (I001, Diagnosis). Annealing a constant
step helps on many problems but not all (arxiv:2310.07831, Table `tab:classical`: none on DLRM).

Prediction: val AUC rises as the step anneals and reaches a two-seed mean of at least 0.881 at the 2014-rule stop.
How much it rises is not known from E001; extrapolations of the noise term alone gave 0.004-0.010 and do not bound
the gain.

Decision rule, fixed 2026-12-10 before any run. Issue metric = primary metric = val AUC (`auc`) at the protocol
checkpoint, the weights at the 2014-rule stop (or at epoch 1000 if the cap comes first). Control: the same seeds'
epoch-200 checkpoints from E001 (val 0.8631 and 0.8669, mean 0.8650 ± 0.0027).
- **Reproduced on validation:** two-seed mean >= 0.881. Go to the final model (I001 step 5: at least 3 seeds and
  a pre-registered test evaluation whose mean must lie within 0.004 of 0.885).
- **Partial:** mean gain over the control > 0.0054 (two seed SDs of E001's final val AUC) but mean < 0.881.
  Training length explains part of the gap; next, the cooldown probe and the remaining candidates (I001).
- **No effect:** mean gain <= 0.0054. Training length does not explain the gap; record it in I001's Diagnosis and
  return to the remaining candidates.
- Secondary readouts, pre-registered, no decision attached: val AUC at the lr floor (about epoch 541), at the
  epoch where the post-April-2015 pylearn2 rule would stop (first stop signal at least 200 epochs after the first
  trigger: no earlier than 267 and 292), and at epoch 1000 if reached; val AUC of weight EMAs with windows of 1, 5
  and 20 epochs (arxiv:2411.18704, arxiv:1803.05407; a diagnostic of iterate noise, not the reproduction); train
  loss against val loss over the long run.
- No test evaluation in this experiment. Model selection on validation only.

## Setup
- Arm: each E001 run continued from its epoch-200 `checkpoints/last.pt` (model, optimizer with momentum buffers,
  RNG, step 20,000,000, epoch 200, MonitorBased state best and countdown -9 / -20, and 30 / 42 stop signals
  reconstructed from the logged val objective) into a new run directory. Same config as E001 otherwise: 4x300
  tanh, paper init, SGD batch 100, lr 0.05 * 1.0000002^-step with floor 1e-6, momentum 0.99, L2 1e-5 (coupled),
  monitored channel `valid_objective`, full fidelity (train [0, 10M), val [10M, 10.5M)). Seeds 1 and 2; the data
  order of each epoch depends only on seed and epoch, so the continuation sees what an uninterrupted run would.
- Control: E001's runs at epoch 200 (no new runs).
- Implementation (2026-12-10): `configs/baldi2014/dn_all_published.yaml` (rule `pylearn2_2014`,
  `max_stop_signals` 200, cap 1000 epochs, EMAs of 1, 5 and 20 epochs, a snapshot every 25 epochs), with
  `train.init_from=runs/baldi2014-dn-all-200/e5ba492053-s{seed}` set by queue `queue/q004-i001-published-length.yaml`.
  Run ids: `baldi2014-dn-all-published/21642f2c1e-s1` and `-s2`, one config hash for both seeds. Code:
  `src/higgs/continuation.py`, `stopping.py` and `ema.py`. Before training, each run checks config compatibility
  and records the sha256 of the source's `last.pt`. It replays the logged val objective (30 and 42 stop signals,
  countdown −9 and −20, first trigger at epochs 67 and 92, equal to the checkpointed state) and checks that the
  restored weights reproduce E001's epoch-200 val AUC (0.863112 and 0.866883, identical on MPS in a read-only
  check). The protocol checkpoint is the final weights at the stop (`eval/val.json`, `summary.final_val_auc`).
  The secondary readouts are logged per epoch (val AUC, `es_countdown`, `es_signals`) and in `summary.stopping`
  (`first_trigger_epoch`, `post2015_stop_epoch`, `post2015`, with weights in `checkpoints/post2015.pt`). EMA
  readouts are `auc_ema<k>`/`loss_ema<k>` every 5 epochs, at this run's new bests and at the stop, plus
  `eval/val@ema<k>.json`, `checkpoints/ema<k>.pt`.
- Compute: 158-800 more epochs per seed at about 50.5 s each (E001: 49.6 s per epoch; the EMA updates cost
  0.3-1.5% in a step benchmark, the EMA evaluations about 0.75 s every 5 epochs). That is 2.2-11.2 h per seed and
  4.6-22.5 h for both seeds one after the other. Two concurrent MPS processes measured 186.5k samples/s each
  (373k in aggregate, against 201.7k alone, over 41 s): run in parallel, both seeds take at most about 12 h.
  Disk: about 230 MB per seed (33 snapshots of 6.7 MB).

## Results
Runs (q004, both entries in parallel on MPS, 2026-12-10 17:07 UTC to 2026-12-11 07:00 UTC):
run:baldi2014-dn-all-published/21642f2c1e-s1 and run:baldi2014-dn-all-published/21642f2c1e-s2,
`configs/baldi2014/dn_all_published.yaml` + `train.init_from=runs/baldi2014-dn-all-200/e5ba492053-s{seed}` (hash
21642f2c1e), commit 74ec760 (clean tree). Both stopped by the 2014 rule (`stop_reason: early_stopping`, 200 stop
signals): seed 1 at epoch 893, seed 2 at epoch 885; the 1000-epoch cap was not reached. Resumes 0, no non-finite
loss, no warning in `stdout.log`. Start checks: the restored weights reproduced 0.863112 and 0.866883, and each
run's `checkpoints/epoch_0200.pt` holds E001's `last.pt` weights bit for bit. The 2014 rule replayed on the joined
val objective (E001 epochs 1-200, E002 epochs 201-stop) gives the logged stops (893, 885), first triggers (67, 92)
and post-2015 stops (345, 339) (`analysis/e002_curves.py`). No test evaluation, as registered (test ledger: 4
accesses, all E001).

Protocol checkpoint: the final weights at the 2014-rule stop (`eval/val.json`, `summary.final_val_auc`). Control:
the same seed's E001 epoch-200 final (`eval/val.json`).

| seed | control, epoch 200 | arm, 2014-rule stop (epoch) | arm val AUC [95% DeLong CI] | paired gain on val (DeLong) |
|---|---|---|---|---|
| 1 | 0.863112 | 893 | 0.880717 [0.8798, 0.8816] | +0.01760 ± 0.00023 (z 76) |
| 2 | 0.866883 | 885 | 0.885735 [0.8848, 0.8866] | +0.01885 ± 0.00024 (z 79) |
| 2-seed mean ± sd | 0.8650 ± 0.0027 | | **0.8832 ± 0.0035** | **+0.0182 ± 0.0009** |

- Paired gain over the two seeds: t 29.2 (df 1), p = 0.022, 95% CI [+0.0103, +0.0262].
- The arm's mean against 0.881: one-sample t 0.89 (df 1, one-sided p = 0.27), t-interval [0.851, 0.915]. Seed 1
  alone (0.8807) is below 0.881.
- Seed 2 minus seed 1 (paired DeLong on val): +0.00502 ± 0.00017 (z 29) at the stop, +0.00377 ± 0.00024 (z 15.5)
  at epoch 200.

`labmind compare baldi2014-dn-all-published baldi2014-dn-all-200 --baseline baldi2014-dn-all-200 --also auc_ema1
--also auc_ema5 --also auc_ema20 --benchmark higgs_baldi2014:dn_all`. None of its columns is the protocol value:
"best val_auc" is the val-selected epoch, 885 / 872 for the arm (0.880736, 0.885748: within 0.00002 of the
protocol values) and 181 / 195 for the control (0.8662, 0.8685, not its protocol 0.8631 / 0.8669); the `@sel` EMA
columns are read at those epochs; the Welch line (+0.01591, p = 0.061) compares val-selected bests, not the
protocol checkpoints (+0.0182, table above).
```
grp  config    experiment                  n  states       best val_auc     val_auc_ema1 @sel  val_auc_ema5 @sel  val_auc_ema20 @sel  test             epochs   time/run  train.max_epochs  train.early_stopping.min_epochs  train.early_stopping.rule  train.early_stopping.max_stop_signals  train.init_from           train.ema_windows_epochs  train.ema_every_steps
---  --------  --------------------------  -  -----------  ---------------  -----------------  -----------------  ------------------  ---------------  -------  --------  ----------------  -------------------------------  -------------------------  -------------------------------------  ------------------------  ------------------------  ---------------------
A    21642f2c  baldi2014-dn-all-published  2  completed:2  0.8832 ± 0.0035  0.8833 ± 0.0035    0.8833 ± 0.0035    0.8833 ± 0.0035     -                885-893  13h49m    1000              0                                pylearn2_2014              200                                    runs/baldi2014-dn-all-2…  [1, 5, 20]                16
B    e5ba4920  baldi2014-dn-all-200        2  completed:2  0.8673 ± 0.0016  -                  -                  -                   0.8654 ± 0.0029  200      2h45m     200               200                              None                       None                                   None                      None                      None
A vs B: val_auc diff +0.01591 (Welch p=0.0613)
@sel: read at the evaluation where val_auc is best (the checkpoint selection keeps)
[A] vs higgs_baldi2014:dn_all = 0.885 ± 0.002 (n=5) [Table 1 (tab:auc), DN complete] | ours on val (proxy: test not evaluated): 0.8832 ± 0.0035 (n=2) | diff -0.0018 (Welch p=0.608) -> consistent with published (difference not significant) [proxy only: val vs published test; not evidence for a claim]
[B] vs higgs_baldi2014:dn_all = 0.885 ± 0.002 (n=5) [Table 1 (tab:auc), DN complete] | ours on test: 0.8654 ± 0.0029 (n=2) | diff -0.0196 (Welch p=0.0348) -> significantly worse
```

Secondary readouts, pre-registered (val AUC of the live weights unless stated; `summary.stopping`, `metrics.jsonl`,
`analysis/e002_curves.py`, `analysis/e002_val_slices.py`):

| readout | epoch s1 / s2 | val AUC s1 | val AUC s2 | mean |
|---|---|---|---|---|
| first MonitorBased trigger (E001 `es_trigger`) | 67 / 92 | 0.8544 | 0.8574 | 0.8559 |
| epoch 200 (control) | 200 | 0.8631 | 0.8669 | 0.8650 |
| post-April-2015 stop (`summary.stopping.post2015`) | 345 / 339 | 0.8775 | 0.8818 | 0.8797 |
| lr reaches its 1e-6 floor (logged lr; step 54.1M) | 541 / 541 | 0.8805 | 0.8855 | 0.8830 |
| 2014-rule stop (protocol) | 893 / 885 | 0.8807 | 0.8857 | 0.8832 |
| EMA of 1 / 5 / 20 epochs at the stop (`eval/val@ema<k>.json`) | 893 / 885 | 0.88078 / 0.88077 / 0.88077 | 0.88579 / 0.88579 / 0.88578 | 0.8833 |
| epoch 1000 | not reached | | | |

- 2014-rule stop minus post-2015 stop (paired DeLong): +0.00321 ± 0.00009 (s1), +0.00393 ± 0.00011 (s2). From
  the lr floor to the stop: +0.00018 and +0.00021, over 352 and 344 epochs.
- Pace of the gain (5-epoch means of val AUC): half by epochs 270 / 265, 90% by 382 / 384, 99% by 547 / 558.
  Effective step lr/(1−μ): 0.092 at epoch 200, 0.034 at 250, 0.012 at 300, 0.0050 at 345, 0.0017 at 400, 1.0e-4
  from 541.
- EMA minus live val AUC (means over the 5-epoch readouts, s1 / s2), 1-epoch window: +0.0062 / +0.0070 over
  epochs 201-205; +0.0029 / +0.0031 over 276-300; +0.0010 / +0.0012 over 351-400; +0.0002 / +0.0002 over 451-500;
  +0.00005 to +0.00007 at the floor. The 5- and 20-epoch windows lag while the curve rises and sit slightly below
  the 1-epoch one. Log-log slope of (ema1 − live) on the effective step over epochs 201-450: 0.58 / 0.59. At the
  stop, ema20 − live = +0.000050 ± 0.000013 (z 4.0) and +0.000043 ± 0.000012 (z 3.5) (paired DeLong).
- Train vs val loss (BCE, no L2 term). Running train loss against val loss, gap val − train: +0.0007 / +0.0020
  over epochs 191-200, +0.0042 / +0.0054 over 391-400, +0.0047 / +0.0067 over the last 10 epochs. At fixed
  weights over all 10M training rows: epoch 200, train 0.45701 / 0.45099 against val 0.45835 / 0.45313 (gap
  +0.0013 / +0.0021); stop, train 0.42500 / 0.41478 against val 0.42986 / 0.42156 (gap +0.0049 / +0.0068). The
  val loss reaches its minimum at epochs 871 / 875 (0.42982 / 0.42152) and still falls at the floor (−0.00008 per
  100 epochs; train −0.00012).
- Stop signals (replayed from epoch 1; equal to the logged `es_signals` from epoch 201): 30 / 42 by epoch 200;
  22 / 29 in epochs 201-541, while the val objective set 88 / 76 new bests; 148 / 129 in epochs 542 to the stop,
  with 25 / 31 new bests. The 100th signal came at epochs 660 / 704, the 199th at 892 / 849; seed 2 then set new
  bests at epochs 862, 865, 868 and 875 and gave its 200th signal at 885.

Throughput and cost (`analysis/e002_curves.py`, timestamps in `metrics.jsonl`):
- Seed 1: 693 epochs in 49,990 s (13.89 h), 72.1 s per epoch; seed 2: 685 epochs in 49,558 s (13.77 h), 72.3 s
  per epoch. Sustained 138.6k and 138.2k samples/s per run, evaluations included; training only (time-weighted
  over the 2000-step log records) 140.0k and 140.1k while both ran.
- Aggregate 276.4k samples/s: 1.37x E001's single-process 201.9k (wall clock, evaluations included). The 41 s
  benchmark in the registration gave 1.85x (373k), so its "at most about 12 h" became 13.9 h.
- Training-only rate per hour of the overlap, k samples/s: 146, 136, 136, 140, 138, 137, 135, 137, 139, 143, 143,
  144, 141, 144 (both seeds alike); 174k over the first 2 min; seed 1 alone after seed 2 finished: 197k.
- Running the seeds one after the other at E001's 49.6 s per epoch would have taken 19.0 h; in parallel saved
  5.1 h (27%). Cost: 13.9 h wall clock, 27.7 process-hours on the M5.

## Analysis
**Decision (rule as written on 2026-12-10):** by E002's pre-registered rule (two-seed mean val AUC >= 0.881 at
the protocol checkpoint) the outcome is **Reproduced on validation**. This is the criterion for going to the final
model, not a reproduction of Table 1. The mean is 0.8832: seed 1 is at 0.8807, below the threshold, and seed 2 at
0.8857. Continuing the same runs from epoch 200 under the authors' 2014 stopping rule, to epochs 893 and 885 (the
README states about 1000), raised val AUC at the protocol checkpoint by +0.0176 and +0.0189 over the same seeds'
epoch-200 checkpoints (paired DeLong z 76 and 79). The mean gain is +0.0182 with an SD of 0.0009 over 2 seeds
(paired t 29.2, df 1, p = 0.022), at 4.4 times the epochs; it is 3.4 times the 0.0054 of the "Partial" branch.
Two seeds is below the guide's three; the final model's five seeds re-measure the gain. Result: **supported**. As
the rule prescribes, next is I001's final model (step 5).

What this does and does not show:
- It shows that training to the published length (through the schedule's annealing phase, which starts after
  epoch 200) recovers most of the shortfall measured at epoch 200: +0.0176 and +0.0189 val AUC per seed, paired
  z 76 and 79. On validation the two-seed mean is 0.8832 ± 0.0035 (0.8807 and 0.8857), 0.0018 below the
  published test AUC of 0.885 ± 0.002 (SD over 5 initializations). This is a proxy, not evidence of a match: it
  compares validation with test and 2 seeds with 5, and the difference is smaller than its own uncertainty
  (about 0.003; Welch df 1.27, p = 0.61). Two seeds cannot place our mean above 0.881 (one-sided p = 0.27). In
  E001 test exceeded val by 0.0003-0.0006 at epochs 67-200.
- It does not show that Table 1 is reproduced. 0.885 ± 0.002 is a test AUC over 5 initializations; E002 decides
  on validation with 2 seeds and made no test evaluation. In E001, test − val was +0.0003 to +0.0006 at both
  checkpoints; whether that holds here is for the final model's registered evaluation. The point estimate meets
  0.881, but two seeds cannot place the mean above it with confidence (t-interval [0.851, 0.915]), and seed 1
  alone is at 0.8807.
- Under pylearn2 from April 2015 on, the released script would have stopped at epochs 345 / 339 with mean val
  0.8797, below 0.881. The 2014 rule's further 548 / 546 epochs add +0.0032 / +0.0039.

Prediction check. Registered: val AUC rises as the step anneals and reaches a mean of at least 0.881;
extrapolations of the noise term alone gave +0.004 to +0.010. Observed: +0.0176 / +0.0189, about 2-5 times
the noise-only extrapolations from E001 (+0.004 to +0.010). Those modelled only the step falling to its epoch-300
value at fixed training time and were registered as not bounding the gain. Even by epoch 300 the gain was
+0.0122 / +0.0135. E001's replay
gave stops no earlier than epochs 370 / 358; the runs stopped at 893 / 885, within the README's "about 1000 epochs".

Iterate noise and annealing (figure `reports/I001-dn-complete-below-table-1/figures/e002-annealing-curves.png`):
- The gain came while the effective step annealed: half by epochs 270 / 265 (step about 0.02), 90% by 382 / 384
  (about 0.0024), 99% by 547 / 558 (at the floor). The 352 / 344 epochs at the floor added +0.0002.
- At epochs 201-205 a 1-epoch EMA was +0.0062 / +0.0070 above the live weights, about a third (35-37%) of what
  the anneal gave (that window has only 3 readouts, two at new bests). The gap fell as the step annealed and stayed
  flat at +0.00005 once the lr reached its floor. Its log-log slope on the effective step (0.58 / 0.59) does not
  separate step from time: over epochs 201-541 the step falls by exactly e^-0.02 per epoch, so the slope is the
  gap's decay per epoch divided by 0.02. The observation that discriminates is the plateau: the EMA gap and the
  AUC gain both stop when the step stops falling, and seed 1 had already plateaued at a near-constant step over
  epochs 151-200 (E001). Part of the epoch-200 shortfall was iterate noise; the rest needed the step itself to
  fall. Without a constant-step or cooldown arm this design cannot say whether the extra epochs also contributed.
- The seeds' disagreement shrank as the step annealed. The 2-seed ensemble gained +0.0036 over its
  better member at epoch 200 and +0.00057 ± 0.00009 at the stop (0.88630 [0.88541, 0.88719]; `labmind ensemble`
  agrees); logit correlation rose from 0.946 to 0.972, and the decisions differ on 7.3% of events instead of
  10.2%.
- Calibration offsets disappeared and every input decile gained (below); both are consistent with this account
  but not specific to it, since any global improvement would produce them.
- No late overfitting: the val loss falls to its minimum near the end. The generalization gap at fixed weights
  grows from +0.0013 / +0.0021 to +0.0049 / +0.0068 while the val loss falls by 0.028 / 0.032; the annealed model
  fits the training sample more closely and generalizes better.

Stopping (figure `e002-stopping-and-seed-spread.png`, panel a). During the anneal the val objective set a new best
every 4-4.5 epochs, so the countdown rarely ran out (22 / 29 signals in epochs 201-541). At the floor it drifts
down by only 1.3e-5 / 1.4e-5 per 10 epochs with an epoch-to-epoch scatter of 6.2e-5 / 6.7e-5 (residual sd),
against a new-best threshold of 4.4e-6 (1e-5 relative). New bests then come only when the scatter dips below
the running minimum (25 / 31 in 352 / 344 epochs), and signals accrued at 0.42 / 0.38 per epoch: the remaining
148 / 129 signals took 352 / 344 epochs. The stop epoch is set by noise at the floor, not by convergence; the
models had 99% of their gain by epochs 547 / 558.

Seed spread (paired DeLong at the 25-epoch snapshots, `analysis/e002_val_slices.py`; figure
`e002-stopping-and-seed-spread.png`, panel b). Seed 2 − seed 1 rose from +0.0038 at epoch 200 (per epoch over
181-200: mean +0.0022, sd 0.0012) to about +0.005 by epochs 250-300, then held: +0.0047 to +0.0053 at every
snapshot from epoch 300 (z > 25), +0.00501 per epoch over 601-885 (sd 0.00003, range +0.00493 to +0.00513),
+0.00501 for the 1- and 20-epoch EMAs, +0.00502 ± 0.00017 at the stop. It is a stable difference between two
solutions, not a fluctuation of the final iterate; seed 2 is better in all 133 slice bins (+0.0030 to +0.0101).
Our 2-seed SD (0.0035) against the published 0.002 over 5 initializations: variance ratio 3.15, F(1, 4)
one-sided p = 0.15; 95% CI of our SD [0.0016, 0.11]. Two seeds cannot tell whether our spread exceeds the
published one.

Where it fails and where the gain came from (validation only; `analysis/e002_val_slices.py`, the method of
`analysis/e001_val_slices.py`; figures `e002-error-by-region.png` and `e002-score-region-and-calibration.png`):
- Checks: stored AUCs equal the recomputed ones; a CPU recompute of `last.pt` lies within 1e-5 of the saved MPS
  scores; labels match `y.npy`.
- Input region: the AUC gain is positive in all 130 deciles of the 13 continuous inputs in both seeds (+0.0129 to
  +0.0257 and +0.0134 to +0.0298; medians +0.0177 / +0.0190, against whole-split gains of +0.0176 / +0.0189) and
  in every b-tag multiplicity (+0.0154 to +0.0191). In AUC it is larger where the control was weaker
  (correlation of the bin gain with the control's within-bin AUC −0.82 / −0.75): lowest deciles of m_bb (+0.024 /
  +0.024), m_wbb (+0.024 / +0.025) and m_wwbb (+0.024 / +0.024), top deciles of m_jj (+0.026 / +0.030). In
  log-loss it is close to uniform: each bin's share of the gain is 0.81-1.24 times its share of events, except
  0-b-tag events (0.61; 0.9% of events; AUC +0.016 / +0.015).
- Still the hardest regions, as at epoch 200: the lowest deciles of m_wwbb (0.809 / 0.817), m_wbb (0.811 / 0.819)
  and m_bb (0.814 / 0.819), 0-b-tag events (0.821 / 0.826) and the lowest jet1-pT decile (0.840, mean of
  seeds). The whole profile moved up and no region fell behind. With references only from this implementation,
  the slicing cannot locate any remaining difference to the published models.
- Score region: signal efficiency at background efficiency 0.01 rose from 0.2345 / 0.2383 to 0.2669 / 0.2793, at
  0.1 from 0.5973 / 0.6074 to 0.6406 / 0.6538. 61-64% of the AUC gain lies at background efficiency 0.01-0.3
  (29% of the axis), 6% at 0.6-1. The log-loss gain sits in the middle deciles of the control's score (1.2-1.5
  times uniform in deciles 3-7) and is small at the confident ends (0.26-0.34 in deciles 1 and 10).
- Calibration: ECE 0.0125 → 0.0036 (s1) and 0.0186 → 0.0048 (s2). The opposite offsets of epoch 200 (mean
  predicted probability 0.518 and 0.549 against 0.530 observed) are gone; both models now under-predict slightly
  (0.5273 and 0.5259; per bin −0.015 to +0.004).

Anomalies:
1. Throughput: 1.37x aggregate for two parallel processes over 13.8 h, against 1.85x in the 41 s benchmark the
   registration used. The per-process rate fell from 174k to about 140k samples/s within the first hour and
   stayed there (lesson `batch-100-sgd-is-overhead-bound-on-apple-m5`).
2. `summary.samples_per_second`, and the `labmind report` progress line, are means of the last 200 logging
   intervals (about 4 epochs): 199.7k for seed 1, whose last 8 epochs ran alone, and 145.2k for seed 2. Neither is
   the run's throughput; use the timestamps.
3. `labmind compare` reads the val-best epoch: the control's "best" (0.8673) is not its protocol value (0.8650),
   and the Welch line compares val-selected bests. The protocol comparison is in the first table.
4. The continuation copied E001's `best.pt` and `es_trigger.pt`. `best.pt` now holds E002's own val-best (epochs
   885 / 872); `es_trigger.pt` still holds E001's epoch-67 / 92 weights.
5. Both runs paused for 4.4 s at the same moment during epoch 261 (the largest gap between log records), without
   effect.


Rigor review (rigor-reviewer, 2026-12-11): ACCEPT WITH CAVEATS. It verified the pre-registration (decision rule
committed in 74ec760 at 17:04:43 UTC, runs created at 17:07 UTC), the protocol values, the paired statistics,
the equivalence of the continuation (epoch_0200.pt equals E001's last.pt in weights, momentum buffers and RNG;
config and training-step code unchanged apart from stopping, length, EMA and runtime keys) and test hygiene
(ledger: E001's 4 entries only). The decision and the gain (A) are accepted with the caveats above (2 seeds, the
threshold met by the mean's point estimate only, 4.4 times the epochs). The comparison with the publication (B)
is a validation proxy only. The first mechanism wording ("mostly iterate noise", the slope as evidence of a step
dependence) was rejected and is replaced above. Its conditions for the final model are recorded in I001.

## Follow-ups
- I001 step 4 (selection): record this result in the issue, then the rigor review before any reproduction claim.
- I001 step 5 (final model), as the rule prescribes: `configs/baldi2014/dn_all_published.yaml`, at least 3 seeds,
  a pre-registered test evaluation (mean within 0.004 of 0.885). These two runs train as uninterrupted
  `dn_all_published` runs of seeds 1 and 2 would (a continuation may change only stopping, length, EMA and
  runtime keys, the per-step lr decay ignores `max_epochs`, and `epoch_0200.pt` holds E001's weights exactly), so a
  registration may count them and add seeds 3-5. About 890 epochs per new seed: 12.3 h alone at 49.6 s per epoch,
  or about 17.8 h per pair in parallel at the 72 s per epoch measured here.
- More seeds also tell whether our seed spread (0.0035) exceeds the published 0.002.
- 99% of the gain came by the lr floor (epoch 541). For work that keeps this schedule but is not the reproduction,
  a fixed 550 epochs would save about 4.8 h per seed for about 0.0002 val AUC; the reproduction keeps the 2014 rule.

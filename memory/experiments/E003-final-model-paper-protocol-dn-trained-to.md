---
type: experiment
id: E003-final-model-paper-protocol-dn-trained-to
title: 'Final model: paper-protocol DN trained to the published length, 5 seeds, pre-registered
  test evaluation'
status: completed
result: supported
hypothesis: 'The paper-protocol DN/complete trained to the published length under
  the authors'' 2014 pylearn2 stopping rule reproduces Table 1: the 5-seed mean test
  AUC at the protocol checkpoint lies within 0.004 of 0.885'
stage: final
baseline: E002-train-the-paper-protocol-dn-to-the-publi
runs: [baldi2014-dn-all-published/21642f2c1e-s1, baldi2014-dn-all-published/21642f2c1e-s2,
  baldi2014-dn-all-published/21642f2c1e-s3, baldi2014-dn-all-published/21642f2c1e-s4,
  baldi2014-dn-all-published/21642f2c1e-s5, baldi2014-dn-all-200/e5ba492053-s3, baldi2014-dn-all-200/e5ba492053-s4,
  baldi2014-dn-all-200/e5ba492053-s5]
queue: queue/q005-i001-final-model.yaml
sources: ['arxiv:1402.4735', I001-dn-complete-below-table-1]
tags: [reproduction, baldi2014, final-model, I001]
date: '2026-12-11'
---

## Hypothesis and prediction
I001's leading cause, training length, is supported on validation by E002 (2 seeds, 2026-12-11): val AUC
0.8832 ± 0.0035 at the 2014-rule stop, a paired gain of +0.0182 ± 0.0009 over epoch 200 (rigor review: accept
with caveats). Table 1 reports the DN on complete features as 0.885 ± 0.002 over five initializations (card
`arxiv:1402.4735`). This experiment measures the protocol on the test split with five seeds and re-measures the
gain on validation with five.

Prediction: the five-seed mean test AUC lies within 0.004 of 0.885. In E001 the test AUC exceeded validation by
0.0003-0.0006, and E002's two seeds stand at 0.8807 and 0.8857 on validation; seeds 3-5 are unknown.

Decision rule, fixed 2026-12-11 before any run of seeds 3-5 and before any test evaluation of this protocol
(rigor review of 2026-12-11, conditions E).

Protocol checkpoint: the final weights at the 200th MonitorBased stop signal on `valid_objective` (the authors'
2014 rule), or at epoch 1000 if the cap comes first. Read `eval/val.json` / `summary.final_val_auc` and the test
evaluation of `--checkpoint final`, never `labmind compare`'s "best" column or `summary.best`. The five runs are
`baldi2014-dn-all-published/21642f2c1e-s1` to `-s5` (seeds 1 and 2 are E002's runs, counted here).

Primary rule (test split; decides I001's resolution):
- One evaluation, after all five runs have finished, whatever the validation outcome, with explicit run ids
  (Setup). Reason: "E003 (I001 final model): pre-registered 5-seed test evaluation of the paper-protocol DN
  trained to the published length against Table 1 DN/complete (0.885 +- 0.002)".
- **Reproduced** if the five-seed mean test AUC lies within 0.004 of 0.885 (0.881 to 0.889): I001 resolved.
- **Below 0.881:** not reproduced. I001 stays mitigated with the residual recorded; next, the cooldown probe
  (which separates the step's fall from the extra epochs) and the remaining candidates of cause 3 (precision, the
  data file of the published runs, the edited script copies).
- **Above 0.889:** check the split and the protocol before believing it (E001's rule); no reproduction claim
  until checked.
- Reporting rules, binding on the wording of any claim:
  - Always report Welch's t, df, p and the 95% CI of the difference against 0.885 ± 0.002 (n = 5); the published
    SD is given to one significant figure.
  - Say "consistent with the published result" only if the difference is within 0.004 and Welch p >= 0.05.
    Within 0.004 but p < 0.05: "within the pre-registered tolerance but significantly below (or above) the
    published value (p = ..., n = 5)".
  - Say "equivalent within ±0.004" only if the 90% CI of the difference lies inside ±0.004.
- Sensitivity readout: the same tolerance on seeds 3-5 alone, which were run after the decision that started
  this experiment. If the five-seed mean is within tolerance and seeds 3-5 alone are not, report "within
  tolerance with all five seeds, not with the three run after the decision".
- Seed spread, descriptive and not a gate: the five-seed test SD with its 95% CI and a one-sided F(4, 4) test
  against 0.002 (power about 0.25 for the 1.75-fold SD ratio seen with two seeds). Say "larger spread than
  published" only if p < 0.05, otherwise "not distinguishable with 5 seeds".

Validation rule (re-measures E002's two-seed evidence that the fix helps):
- The five-seed mean val AUC at the protocol checkpoint, and the paired gain over each seed's own epoch-200
  checkpoint (`baldi2014-dn-all-200/e5ba492053-s1` to `-s5`, `eval/val.json`): per-seed DeLong and a paired t
  (df 4). Training length helps on validation if the mean paired gain exceeds 0.0054 with paired p < 0.05.
  Report the five-seed val mean against 0.881 (one-sample t) as a description.

Not evaluated on the test split: the EMA, `post2015`, `best` and `es_trigger` checkpoints, and the epoch-200
stage runs `baldi2014-dn-all-200/e5ba492053-s3` to `-s5`. Never pass an experiment name (`baldi2014-dn-all-200`,
`baldi2014-dn-all-published`) to `higgs.evaluate`: a name resolves to every run in its folder.

Disclosed with the result:
- Test history: E001 evaluated seeds 1-2's epoch-200 and first-trigger weights on the test split (4 ledger
  entries, 2026-12-10). The protocol changed to `dn_all_published` after that look; the reason is the protocol
  itself (README l.10 and the pylearn2 source, card Ambiguities 2), and every selection used validation only.
  This evaluation adds 5 entries (9 in all).
- Go/no-go conditioning: this experiment exists because seeds 1-2 passed 0.881 on validation, and test tracks
  validation closely, so the expected five-seed test mean is biased upward by about +0.0001 to +0.0006 if the true
  mean is 0.882-0.885 (up to +0.0011 at 0.880) (rigor review); the sensitivity readout addresses it.
- With any Table 1 claim: 279,901 parameters as in the paper; single networks, no ensembling and no EMA in the
  primary result; 885-893 epochs in E002 against the README's ~1000 (at the lr floor val AUC rose about +0.00005
  per 100 epochs); MPS float32, while the paper does not state its precision; and the protocol differences that
  remain: precision, the unknown data file of the published runs, the published runs not being the released
  scripts unchanged (card Ambiguities 8-10), and the 2014 rule against the README's "full 1000 epochs".

## Setup
- Config: `configs/baldi2014/dn_all_published.yaml` with `train.init_from=runs/baldi2014-dn-all-200/e5ba492053-s{seed}`
  (hash 21642f2c1e). Each seed trains epochs 1-200 as `configs/baldi2014/dn_all_200.yaml` (hash e5ba492053) and
  then continues under the 2014 rule, as E002's seeds 1-2 did. A continuation equals an uninterrupted run of its
  seed: E002's `epoch_0200.pt` equals the epoch-200 run's `last.pt` in weights, momentum buffers and RNG, and only
  stopping, length, EMA and runtime keys differ (rigor review 2026-12-11).
- Seeds 1-5. Seeds 1 and 2 are E002's runs (finished 2026-12-11 at commit 74ec760). Seeds 3-5 run in queue
  `queue/q005-i001-final-model.yaml`: for each seed the `dn_all_200` stage, then its continuation (entries 0-1
  seed 3, 2-3 seed 4, 4-5 seed 5).
- Training path frozen: seeds 3-5 must run at a commit whose `src/higgs`, `configs` and `labmind.yaml` match
  74ec760 (`git diff 74ec760 -- src configs labmind.yaml` empty, `pytest` passing; checked 2026-12-11). A
  continuation refuses an unfinished source, so a misordered queue fails loudly.
- Full fidelity: train rows [0, 10M), validation [10M, 10.5M), test [10.5M, 11M); MPS, float32.
- Test command, after all five runs have finished:
  `python -m higgs.evaluate baldi2014-dn-all-published/21642f2c1e-s1 baldi2014-dn-all-published/21642f2c1e-s2
  baldi2014-dn-all-published/21642f2c1e-s3 baldi2014-dn-all-published/21642f2c1e-s4
  baldi2014-dn-all-published/21642f2c1e-s5 --split test --checkpoint final --reason "<the reason above>"`.
- Compute: per new seed about 2.75 h for epochs 1-200 and about 9.5 h for a continuation of about 690 epochs at
  E001's 49.6 s per epoch, about 12.3 h in all; seeds 3-5 one after the other about 37 h. Two processes in
  parallel ran at 1.37 times the aggregate throughput of one (72 s per epoch each, E002): seeds 3 and 4 in
  parallel take about 17.8 h, then seed 5 about 12.3 h, about 30 h in all. Three parallel processes have not
  been measured.

## Results
*Validation part (2026-12-12), written before the test evaluation; the test part follows below it.* At the time of
the validation part no test evaluation had been made:
none of the five runs holds an `eval/test.json` or any other test file, and the test ledger still holds E001's 4
entries only.

Runs (q005, 2026-12-11 14:25 UTC to 2026-12-13 01:52 UTC; seeds 3 and 4 in parallel in two terminals for both
stages, then seed 5 alone): run:baldi2014-dn-all-200/e5ba492053-s3, -s4 and -s5 (epochs 1-200) and
run:baldi2014-dn-all-published/21642f2c1e-s3, -s4 and -s5 (continuations), with E002's
run:baldi2014-dn-all-published/21642f2c1e-s1 and -s2 counted as registered. Commit f19504a (this registration was
committed at 14:23:49 UTC; the first q005 run was created at 14:25:25 UTC). Its `src/`, `configs/` and
`labmind.yaml` equal 74ec760's; the only uncommitted file during the runs was `memory/experiments/runs.jsonl`
(`meta.json` env.git.modified). All six q005 runs exited 0 and completed; the three continuations stopped by the
2014 rule (200 stop signals) at epochs 869 / 843 / 884, before the 1000-epoch cap. Resumes 0, no non-finite
training loss or validation value, one launch per `stdout.log`, no warning, error or traceback line, and every log
ends with its completion line (`analysis/e003_curves.py`, section 7).

Start checks (`analysis/e003_curves.py`, section 0, all five seeds): the restored weights reproduced the source's
epoch-200 val AUC, loss and objective exactly (seeds 3-5: 0.8675809110, 0.8646050895, 0.8647343509). Each
`checkpoints/epoch_0200.pt` equals its source's `last.pt` bit for bit in weights, momentum buffers, optimizer
hyper-parameters, the Python, NumPy, torch and MPS RNG states, the step / epoch / best counters and the
MonitorBased best and countdown. The sha256 of each source's `last.pt` is unchanged since its continuation started.
The 2014 rule replayed on the joined val objective (epochs 1-200 from the control, 201-stop from the continuation)
gives each run's logged stop, first trigger (seeds 3-5: epochs 83 / 62 / 65) and post-2015 stop.

Validation rule. Protocol checkpoint: the final weights at the 2014-rule stop (`eval/val.json`). Control: the same
seed's epoch-200 final (`eval/val.json`). Paired DeLong: `labmind delong <control> <run> --split val`, equal to
`analysis/e003_val_slices.py` section 2.

| seed | control, epoch 200 | stop epoch | val AUC at the stop [95% DeLong CI] | paired gain on val (DeLong) |
|---|---|---|---|---|
| 1 | 0.863112 | 893 | 0.880717 [0.8798, 0.8816] | +0.01760 ± 0.00023 (z 76.2) |
| 2 | 0.866883 | 885 | 0.885735 [0.8848, 0.8866] | +0.01885 ± 0.00024 (z 79.4) |
| 3 | 0.867581 | 869 | 0.882838 [0.8819, 0.8837] | +0.01526 ± 0.00021 (z 71.3) |
| 4 | 0.864605 | 843 | 0.882969 [0.8821, 0.8839] | +0.01836 ± 0.00023 (z 79.2) |
| 5 | 0.864734 | 884 | 0.883089 [0.8822, 0.8840] | +0.01835 ± 0.00023 (z 79.6) |
| 5-seed mean ± SD | 0.8654 ± 0.0018 | | **0.8831 ± 0.0018** | **+0.0177 ± 0.0014** |

- Paired t on the five gains: t 27.7 (df 4), two-sided p = 1.0e-5, 95% CI [+0.0159, +0.0195]. The smallest gain
  is +0.0153 (seed 3). Seeds 3-5 alone gained +0.0173 ± 0.0018 (E002's seeds 1-2: +0.0182 ± 0.0009).
- Rule: mean gain +0.0177 > 0.0054 with paired p = 1.0e-5 < 0.05, so **training length helps on validation**.
- Five-seed val mean against 0.881 (one-sample t, descriptive; the registration fixes no side): t 2.60 (df 4),
  one-sided p = 0.030, two-sided p = 0.060; the 95% t-interval [0.8809, 0.8853] includes 0.881. Seeds 3-5 alone: 0.8830 ± 0.0001. Seed 1 alone (0.8807) is below 0.881.

`labmind compare baldi2014-dn-all-published baldi2014-dn-all-200 --baseline baldi2014-dn-all-200 --also auc_ema1
--also auc_ema5 --also auc_ema20 --benchmark higgs_baldi2014:dn_all`. These columns are not protocol values:
- "best val_auc" is each run's val-selected epoch. For the arm these are epochs 885 / 872 / 828 / 832 / 872, mean
  0.88310, within 0.00003 of the protocol 0.88307. For the control they are epochs 181 / 195 / 184 / 182 / 164,
  0.8675 ± 0.0012, against its protocol 0.8654 ± 0.0018.
- The `@sel` EMA columns are read at those epochs.
- The Welch line (+0.01556, p = 7.3e-7) compares val-selected bests, unpaired; the paired table above is the
  protocol comparison.
- The control's "test" column is E001's two seeds at epoch 200 (4 ledger entries), not E003's.
- [A]'s benchmark line compares validation with the published test result (a proxy only).
- The arm's "time/run" counts the continuation only (epochs 201 to the stop).
```
grp  config    experiment                  n  states       best val_auc     val_auc_ema1 @sel  val_auc_ema5 @sel  val_auc_ema20 @sel  test             epochs   time/run  train.max_epochs  train.early_stopping.min_epochs  train.early_stopping.rule  train.early_stopping.max_stop_signals  train.init_from           train.ema_windows_epochs  train.ema_every_steps
---  --------  --------------------------  -  -----------  ---------------  -----------------  -----------------  ------------------  ---------------  -------  --------  ----------------  -------------------------------  -------------------------  -------------------------------------  ------------------------  ------------------------  ---------------------
A    21642f2c  baldi2014-dn-all-published  5  completed:5  0.8831 ± 0.0018  0.8831 ± 0.0018    0.8831 ± 0.0018    0.8831 ± 0.0018     -                843-893  12h51m    1000              0                                pylearn2_2014              200                                    runs/baldi2014-dn-all-2…  [1, 5, 20]                16
B    e5ba4920  baldi2014-dn-all-200        5  completed:5  0.8675 ± 0.0012  -                  -                  -                   0.8654 ± 0.0029  200      3h21m     200               200                              None                       None                                   None                      None                      None
A vs B: val_auc diff +0.01556 (Welch p=7.26e-07)
@sel: read at the evaluation where val_auc is best (the checkpoint selection keeps)
[A] vs higgs_baldi2014:dn_all = 0.885 ± 0.002 (n=5) [Table 1 (tab:auc), DN complete] | ours on val (proxy: test not evaluated): 0.8831 ± 0.0018 (n=5) | diff -0.0019 (Welch p=0.151) -> consistent with published (difference not significant) [proxy only: val vs published test; not evidence for a claim]
[B] vs higgs_baldi2014:dn_all = 0.885 ± 0.002 (n=5) [Table 1 (tab:auc), DN complete] | ours on test: 0.8654 ± 0.0029 (n=2) | diff -0.0196 (Welch p=0.0348) -> significantly worse
```

Secondary readouts and the replication of E002's pattern on seeds 3-5 (`analysis/e003_curves.py` sections 2-6,
`analysis/e003_val_slices.py` sections 8-9; val AUC of the live weights unless stated):

| readout | epoch s1 / s2 / s3 / s4 / s5 | val AUC s1 / s2 / s3 / s4 / s5 | 5-seed mean ± SD |
|---|---|---|---|
| first MonitorBased trigger | 67 / 92 / 83 / 62 / 65 | 0.8544 / 0.8574 / 0.8580 / 0.8525 / 0.8540 | 0.8553 ± 0.0023 |
| epoch 200 (control) | 200 | 0.8631 / 0.8669 / 0.8676 / 0.8646 / 0.8647 | 0.8654 ± 0.0018 |
| post-April-2015 stop (`summary.stopping.post2015`) | 345 / 339 / 427 / 448 / 337 | 0.8775 / 0.8818 / 0.8819 / 0.8822 / 0.8797 | 0.8806 ± 0.0020 |
| lr reaches its 1e-6 floor (logged lr) | 541 | 0.8805 / 0.8855 / 0.8827 / 0.8828 / 0.8829 | 0.8829 ± 0.0018 |
| 2014-rule stop (protocol) | 893 / 885 / 869 / 843 / 884 | 0.8807 / 0.8857 / 0.8828 / 0.8830 / 0.8831 | 0.8831 ± 0.0018 |
| EMA of 1 / 20 epochs at the stop (`eval/val@ema<k>.json`) | at the stop | 0.88078/0.88077, 0.88579/0.88578, 0.88291/0.88290, 0.88306/0.88305, 0.88317/0.88316 | |

- Stop signals, seeds 3 / 4 / 5: 30 / 30 / 36 by epoch 200; 26 / 16 / 30 in epochs 201-541, while the val
  objective set 86 / 81 / 72 new bests; 144 / 154 / 134 at the floor (epochs 542 to the stop) in 328 / 302 / 343
  epochs, 0.44 / 0.51 / 0.39 per epoch, with 22 / 23 / 24 new bests (E002: 0.42 / 0.38 per epoch). At the floor the
  val objective drifts down by 1.3e-5 / 1.7e-5 / 1.4e-5 per 10 epochs with a residual SD of 9.1e-5 / 7.2e-5 /
  7.4e-5, against a new-best threshold of 4.4e-6. Seed 4 stopped first although it reached the floor needing the
  most signals (154), because its objective signalled on 51% of the floor epochs (the other seeds 38-44%).
- Pace of the gain (5-epoch means), seeds 3 / 4 / 5: half by epochs 271 / 283 / 267, 90% by 397 / 384 / 386, 99%
  by 548 / 580 / 537 (E002: 270 / 265, 382 / 384, 547 / 558). From the lr floor to the stop: +0.00014 / +0.00019 /
  +0.00017 (E002: +0.00018 / +0.00021).
- 2014-rule stop minus post-2015 stop (paired DeLong): +0.00089 ± 0.00005 (z 17.4), +0.00075 ± 0.00004 (z 17.3),
  +0.00342 ± 0.00010 (z 34.4) for seeds 3 / 4 / 5 (E002: +0.00321, +0.00393). The post-2015 rule stops at the
  first signal at least 200 epochs after the first trigger. Seeds 3 and 4 gave no signal from epochs 207 / 214 until
  427 / 448, while the val objective kept setting new bests, so their post-2015 stops came late; seeds 1, 2 and 5
  gave theirs at epochs 345 / 339 / 337.
- EMA minus live val AUC, 1-epoch window, mean over the readouts in each block, seeds 3 / 4 / 5: +0.0072 / +0.0064 /
  +0.0075 over epochs 201-205 (5 / 4 / 4 readouts), which is 47% / 35% / 41% of each seed's anneal gain (E002:
  +0.0062 / +0.0070, 35% / 37%); +0.0030 / +0.0030 / +0.0029 over 276-300; +0.0011 over 351-400; +0.0002 over
  451-500; +0.000065 / +0.000058 / +0.000062 at the floor (epochs 542 to the stop). At the stop, ema20 − live =
  +0.000061 ± 0.000013 (z 4.7), +0.000076 ± 0.000014 (z 5.6), +0.000066 ± 0.000014 (z 4.9) (paired DeLong).
- Train vs val loss (BCE, no L2 term), seeds 3 / 4 / 5. The running gap (val − train) is +0.0005 / +0.0008 /
  +0.0021 over epochs 191-200 and +0.0050 / +0.0051 / +0.0049 over the last 10 epochs. At fixed weights over all
  10M training rows: at epoch 200, train 0.45174 / 0.45719 / 0.45521 against val 0.45361 / 0.45895 / 0.45717 (gap
  +0.0019 / +0.0018 / +0.0020); at the stop, train 0.42120 / 0.42086 / 0.42095 against val 0.42629 / 0.42610 /
  0.42594 (gap +0.0051 / +0.0052 / +0.0050). The val loss reaches its minimum at epochs 857 / 832 / 872, 11-12
  epochs before the stops. It still falls at the floor (−0.00006 / −0.00012 / −0.00008 per 100 epochs; train
  −0.00012 / −0.00016 / −0.00012). Seeds 1-2 recomputed give E002's values.

Seed spread on validation (`analysis/e003_val_slices.py` section 3, `analysis/e003_curves.py` section 6; figure
`reports/I001-dn-complete-below-table-1/figures/e003-five-seed-curves.png`). This is descriptive; the registered
spread readout is on test.
- SD over five seeds at the protocol checkpoint 0.00178, 95% CI [0.00107, 0.00512] (chi-square, df 4). Against the
  published SD 0.002 (n = 5): variance ratio 0.79, one-sided F(4, 4) p = 0.59.
- Standardized deviations from the five-seed mean: seed 1 −1.32, seed 2 +1.50, seeds 3-5 −0.13 / −0.06 / +0.01.
  Grubbs' G is 1.50 against a critical 1.715 (n 5, α 0.05; the largest G possible at n 5 is 1.789). Each seed
  against the other four (prediction t, df 3, uncorrected): seed 1 −1.89 (p = 0.16), seed 2 +2.64 (p = 0.08).
- Seeds 3-5: SD 0.00013, range 0.00025. Post hoc (a statistic chosen after seeing the data, a description only):
  three of five i.i.d. normal values fall this close, relative to their SD, with probability 0.026.
- Pairwise paired DeLong at the stop. Every pair with seed 1 or seed 2 differs: seed 2 − seed 1 is +0.00502 ±
  0.00017 (z 28.8); seeds 3-5 minus seed 1 are +0.00212 to +0.00237 (z 13.6-14.5); seeds 3-5 minus seed 2 are
  −0.00265 to −0.00290 (|z| 16.6-18.5). Seeds 3, 4 and 5 do not differ: +0.00013 (z 0.9), +0.00025 (z 1.7), +0.00012
  (z 0.8). At epoch 200 they did: seed 4 − seed 3 −0.00298 (z −12.7), seed 5 − seed 3 −0.00285 (z −11.6).
- Over epochs: the five-seed SD of the live val AUC was 0.0014 over epochs 151-200 and 0.0017-0.0020 from epoch 201 on (epochs 351-400: 0.00171). Each seed's deviation from the five-seed mean held from about epoch 400: over epochs 601-843, −0.00236,
  +0.00264, −0.00022, −0.00009 and +0.00002, each with a per-epoch SD of 0.00002-0.00003. Ranking at epoch 200
  (best first): seeds 3, 2, 5, 4, 1; from epoch 541 on: 2, 5, 4, 3, 1 (at 302 of the 303 epochs to 843; at epoch 829: 2, 4, 5, 3, 1).
- By region: at the stop, seed 1 is below the mean of seeds 3-5 in all 130 input deciles (−0.0054 to −0.0005,
  median −0.0023; whole split −0.0023), and seed 2 is above it in all 130 (+0.0014 to +0.0052, median +0.0028; whole
  split +0.0028) (`analysis/e003_val_slices.py`, section 6). Panel b of `e003-five-seed-regions.png` shows the
  same pattern as each seed minus the five-seed mean over 133 bins (130 deciles and 3 b-tag bins).

Where the models fail, five seeds (validation only; `analysis/e003_val_slices.py` sections 1 and 4-7, the method of
`analysis/e002_val_slices.py`; figures `e003-five-seed-curves.png` and `e003-five-seed-regions.png` in
`reports/I001-dn-complete-below-table-1/figures/`):
- Checks: the stored AUCs equal those recomputed from the saved scores. A CPU recompute of each `last.pt` gives the
  stored AUC (max |score difference| against the saved MPS scores 9e-6 to 1.3e-5). Labels match `y.npy`.
- Input region: every seed gains over epoch 200 in all 130 deciles of the 13 continuous inputs. Seeds 3 / 4 / 5
  gain +0.0109 to +0.0243, +0.0137 to +0.0281 and +0.0126 to +0.0254 (medians +0.0154 / +0.0184 / +0.0186, against
  whole-split gains of +0.0153 / +0.0184 / +0.0184). They also gain in every b-tag multiplicity: for 0 / 1 / 2
  b-tags, +0.0125 / +0.0148 / +0.0155, +0.0128 / +0.0191 / +0.0185 and +0.0122 / +0.0182 / +0.0186. The gain is
  larger where the control was weaker (correlation with the control's within-bin AUC −0.67 / −0.71 / −0.83; E002:
  −0.82 / −0.75). In log-loss, each decile's share of the five-seed gain is 0.81-1.24 times its share of events;
  for 0-b-tag events it is 0.63.
- Hardest regions at the stop, the same in every seed (five-seed mean within-bin AUC; whole split 0.8831): the
  lowest decile of m_wwbb 0.8119, of m_wbb 0.8138 and of m_bb 0.8162; 0-b-tag events 0.8222 (0.9% of events); the
  second decile of m_bb 0.8331; the ninth decile of m_jj 0.8379; the lowest jet1-pT decile 0.8393. In every seed
  the three lowest bins are the lowest deciles of m_wwbb, m_wbb and m_bb.
- Score region (five-seed means): signal efficiency at background efficiency 0.01 rose from 0.2378 to 0.2731, and
  at 0.1 from 0.6034 to 0.6466. 63% of the AUC gain lies at background efficiency 0.01-0.3 (0.22 + 0.41) and 6% at
  0.6-1; every seed is within 0.01 of these shares. The log-loss gain sits in the middle deciles of the control's
  score (1.16-1.56 times uniform in deciles 3-7) and is small at the confident ends (0.22-0.35 in deciles 1 and
  10).
- Calibration (20 equal-count bins): ECE fell from 0.0290 / 0.0338 / 0.0230 at epoch 200 to 0.0025 / 0.0030 /
  0.0030 at the stop (seeds 3-5); the five-seed mean fell from 0.0234 to 0.0034 (range 0.0025-0.0048). The
  epoch-200 offsets had both signs (mean predicted probability 0.501 / 0.564 / 0.507 for seeds 3-5, against 0.530
  observed). At the stop the means are 0.5273 / 0.5259 / 0.5293 / 0.5300 / 0.5289 (seeds 1-5), with per-bin
  deviations of −0.015 to +0.009.
- Five-seed score ensemble (a diagnostic, not a model of the protocol): val AUC 0.88707 [0.88618, 0.88795],
  +0.00133 ± 0.00011 over its best member (seed 2) and +0.0040 over the five-seed mean AUC (`labmind ensemble`
  agrees). At epoch 200 the same ensemble gained +0.00643 ± 0.00015 over its best member. The logit correlation
  between seeds was 0.948 (mean of 10 pairs) at epoch 200 and 0.977 at the stop; decisions differ on 10.7% and 6.6%
  of events.

Throughput and cost (`analysis/e003_curves.py` section 7; timestamps in `metrics.jsonl`, `status.json` and
`runs/_queue/q005-i001-final-model.jsonl`):
- Seeds 3 and 4 in parallel: epochs 1-200 in 4.25 h each (76.6 s per epoch, 130.6k samples/s wall clock); the
  continuations in 13.62 h / 13.25 h (73.3 / 74.2 s per epoch, 136.5k / 134.8k). Seed 5 alone: 2.78 h (50.1 s per
  epoch, 199.8k) and 9.81 h (51.6 s per epoch, 193.7k).
- The pair's aggregate was 1.31x (epochs 1-200) and 1.40x (continuations) of seed 5 alone (E002's pair: 1.37x).
  Seed 3 ran its last 22 minutes alone (195.7k training-only). Seed 5's continuation ran 3% slower per epoch than
  its first stage (EMA updates and evaluations, 25-epoch snapshots).
- q005 took 35.5 h of wall clock, of which 5.0 h passed between the end of seed 3 (08:17 UTC) and the start of seed
  5 (13:17 UTC): 30.5 h of training against the registered ~30 h, 48.0 process-hours.

Anomalies:
1. None in the runs: no resume, non-finite value or warning. The longest pauses (4.9 s at 17:06:18 UTC, 4.9 / 5.8
   s at 22:36:27 UTC) hit seeds 3 and 4 at the same moment, as E002's pair at epoch 261, without effect.
2. `summary.samples_per_second`, and the `labmind report` progress line, are means of the last 200 logging
   intervals: 196.4k for seed 3, whose last 22 minutes ran alone, and 143.2k for seed 4. Neither is the run's
   throughput (as in E002).
3. `labmind compare`, `labmind status` and the leaderboard use the val-selected best, not the protocol checkpoint:
   0.8831 ± 0.0018 for the arm is close to its protocol value; 0.8675 for the control is not (protocol 0.8654).
4. The continuations copied their source's `best.pt` and `es_trigger.pt`, as in E002. `best.pt` now holds each
   continuation's own val-best (epochs 828 / 832 / 872); `es_trigger.pt` holds the first-trigger weights (epochs 83
   / 62 / 65). E003 evaluates neither.
5. Seeds 1-2 ran epochs 1-200 at b9f1fdf (E001) and seeds 3-5 at f19504a; E002's code arrived in between, at
   74ec760. The code split is ruled out (rigor review, 2026-12-12; `analysis/e003_codepath_check.py`, re-run
   2026-12-12, exit 0). On this path the `train.py` change is a refactor: `stopping.monitor_update` is the former
   countdown code moved into a function, the stop and `es_trigger` conditions are the same under the default rule,
   and EMA, `init_from`, snapshots and the 2014 rule are off by default and draw no random numbers. `data.py`,
   `model.py` and `schedules.py` are unchanged, the configs differ only in comments (hash e5ba492053 at both
   commits), and the runs' `config.yaml` files differ only in the seed. Trained on the same 2,000-row synthetic
   project with the `dn_all_200` settings (CPU, seeds 1 and 2), both commits give bit-identical weights, momentum
   buffers, stopping state, `best.pt`, `es_trigger.pt`, `eval/val.json` and per-epoch validation records. Only the
   saved Python `random` state differs, and it differs as much between two runs of the same commit; nothing in
   `src/higgs` seeds or draws from it. All ten runs used torch 2.11.0, numpy 2.4.4, Python 3.14.3, macOS 26.5.2 and
   labmind 0.2.0. What remains of the split is the dates and the scheduling, and neither lines up with seeds 1-2
   against 3-5: the first stage ran alone for seeds 1, 2 and 5 and in parallel for 3 and 4; the continuation ran in
   parallel for 1-2 and for 3-4, and alone for 5. Seed 5 sits with seeds 3 and 4, and seeds 1 and 2 deviate in
   opposite directions.
6. Checked, not an anomaly: `labmind report` shows an epoch-1 val AUC of 0.8275 for seeds 3-5. The values differ
   in the fifth decimal (0.82747 / 0.82753 / 0.82752), as do their val losses (0.5068 / 0.5127 / 0.5177) and train
   losses, so these are different models and the agreement is a coincidence.

### Test part (2026-12-12, after the registered evaluation)
The validation part, the readout code (`analysis/e003_test_readout.py`, disclosures verbatim from f19504a) and the
rigor review's fixes were committed as 2d3b217 (branch e003-pre-test-readout) at 2026-12-13 03:14:39 UTC, as the
review required before any test look. The registered evaluation ran once, 5 s later, from the project root in the
venv, exactly as in Setup (the five explicit run ids, `--checkpoint final`, the registered reason); the ledger
records one access per run at 03:14:44-03:14:47 UTC, 9 test accesses in the project. Test AUC per seed: 0.88099,
0.88637, 0.88345, 0.88366, 0.88359. The readout (`python analysis/e003_test_readout.py`, unchanged since 2d3b217)
printed, verbatim:
```
E003 registered test readout (protocol checkpoint: final weights at the 2014-rule stop)

test-set accesses in the ledger: 9 (registered expectation: 9); test rows (n, positive fraction): [(500000, 0.529014)]

| seed | run | stop epoch | test AUC [95% DeLong CI] | val AUC | test - val |
|---|---|---|---|---|---|
| 1 | baldi2014-dn-all-published/21642f2c1e-s1 | 893 | 0.8810 [0.8801, 0.8819] | 0.8807 | +0.0003 |
| 2 | baldi2014-dn-all-published/21642f2c1e-s2 | 885 | 0.8864 [0.8855, 0.8873] | 0.8857 | +0.0006 |
| 3 | baldi2014-dn-all-published/21642f2c1e-s3 | 869 | 0.8835 [0.8826, 0.8844] | 0.8828 | +0.0006 |
| 4 | baldi2014-dn-all-published/21642f2c1e-s4 | 843 | 0.8837 [0.8828, 0.8846] | 0.8830 | +0.0007 |
| 5 | baldi2014-dn-all-published/21642f2c1e-s5 | 884 | 0.8836 [0.8827, 0.8845] | 0.8831 | +0.0005 |
| 5-seed mean +- SD | | | 0.8836 +- 0.0019 | | +0.0005 +- 0.0002 |

Five-seed mean test AUC 0.88361 +- 0.00190 (SD); difference from 0.885: -0.00139.
  Welch t = -1.12, df = 7.98, p = 0.293; difference -0.0014, 95% CI [-0.0042, +0.0015] against 0.885 +- 0.002 (n = 5; the published SD has one significant figure).
  90% CI of the difference [-0.00369, +0.00091] (unrounded bounds; 0.885 is published to three decimals and 0.002 to one significant figure) lies inside +-0.004: 'equivalent within +-0.004' may be said.

DECISION (reproduced): Reproduced: the five-seed mean test AUC lies within 0.004 of 0.885 (0.881 to 0.889); I001 resolved.
Allowed wording: consistent with the published result.

Sensitivity (seeds 3-5 alone): mean 0.88357 +- 0.00010, difference -0.00143, within 0.881-0.889: yes (descriptive Welch against 0.885 +- 0.002: t -1.60, df 4.04, p 0.184, 95% CI [-0.0039, +0.0010]).
  Wording: within tolerance with all five seeds and with seeds 3-5 alone.

Seed spread (descriptive, not a gate): test SD 0.00190, 95% CI [0.00114, 0.00547]; F = 0.91 against 0.002 (F(4, 4), one-sided p = 0.537; power about 0.25 for the 1.75-fold SD ratio seen with two seeds (registered)).
  Wording: not distinguishable with 5 seeds.

Disclosed with the result (registered in f19504a, verbatim):
  - Test history: E001 evaluated seeds 1-2's epoch-200 and first-trigger weights on the test split (4 ledger entries, 2026-12-10). The protocol changed to `dn_all_published` after that look; the reason is the protocol itself (README l.10 and the pylearn2 source, card Ambiguities 2), and every selection used validation only. This evaluation adds 5 entries (9 in all).
  - Go/no-go conditioning: this experiment exists because seeds 1-2 passed 0.881 on validation, and test tracks validation closely, so the expected five-seed test mean is biased upward by about +0.0001 to +0.0006 if the true mean is 0.882-0.885 (up to +0.0011 at 0.880) (rigor review); the sensitivity readout addresses it.
  - With any Table 1 claim: 279,901 parameters as in the paper; single networks, no ensembling and no EMA in the primary result; 885-893 epochs in E002 against the README's ~1000 (at the lr floor val AUC rose about +0.00005 per 100 epochs); MPS float32, while the paper does not state its precision; and the protocol differences that remain: precision, the unknown data file of the published runs, the published runs not being the released scripts unchanged (card Ambiguities 8-10), and the 2014 rule against the README's "full 1000 epochs".
Updates since the registration (labelled; not registered text):
  - Update after the runs: the five continuations stopped at epochs 893 / 885 / 869 / 843 / 884 (seeds 1-5), 843-893 in all, against the README's ~1000.
  - Update, post hoc and from validation only (rigor review, 2026-12-12; analysis/e003_conditioning_bias.py): with the five-seed val SD of 0.0018 instead of E002's 0.0035, the same conditioning model gives +0.0007 at a true mean of 0.880, +0.0002 at 0.882 and at most +0.0001 at 0.883-0.885; on validation, seeds 1-2's mean exceeds seeds 3-5's by +0.0003. No correction is applied.
  - Update (rigor review, 2026-12-12): two of E001's four test accesses scored the exact epoch-200 weights from which seeds 1-2's final models continue, and I001 was opened after that look.
```

`labmind compare baldi2014-dn-all-published baldi2014-dn-all-200 --baseline baldi2014-dn-all-200 --also auc
--benchmark higgs_baldi2014:dn_all` after the evaluation (its "best val_auc" column is the val-selected epoch, its
control "test" column E001's two seeds at epoch 200; its benchmark verdict uses Welch p alone, not the registered
tolerance and 90% CI, and agrees with the readout here):
```
grp  config    experiment                  n  states       best val_auc     test             epochs   time/run  train.max_epochs  train.early_stopping.min_epochs  train.early_stopping.rule  train.early_stopping.max_stop_signals  train.init_from           train
---  --------  --------------------------  -  -----------  ---------------  ---------------  -------  --------  ----------------  -------------------------------  -------------------------  -------------------------------------  ------------------------  -----
A    21642f2c  baldi2014-dn-all-published  5  completed:5  0.8831 ± 0.0018  0.8836 ± 0.0019  843-893  12h51m    1000              0                                pylearn2_2014              200                                    runs/baldi2014-dn-all-2…  [1, 5
B    e5ba4920  baldi2014-dn-all-200        5  completed:5  0.8675 ± 0.0012  0.8654 ± 0.0029  200      3h21m     200               200                              None                       None                                   None                      None 
A vs B: val_auc diff +0.01556 (Welch p=7.26e-07)
[A] vs higgs_baldi2014:dn_all = 0.885 ± 0.002 (n=5) [Table 1 (tab:auc), DN complete] | ours on test: 0.8836 ± 0.0019 (n=5) | diff -0.0014 (Welch p=0.293) -> consistent with published (difference not significant)
[B] vs higgs_baldi2014:dn_all = 0.885 ± 0.002 (n=5) [Table 1 (tab:auc), DN complete] | ours on test: 0.8654 ± 0.0029 (n=2) | diff -0.0196 (Welch p=0.0348) -> significantly worse
```

Seeds 1-2 at epoch 200 against the stop, test (descriptive; two seeds, no test statistic; both evaluations
registered, E001 at 7102c7f and E003 at f19504a; seeds 3-5 were not scored on test at epoch 200, as registered):
0.86337 [0.8624, 0.8644] and 0.86750 [0.8665, 0.8685] at epoch 200, 0.88099 [0.8801, 0.8819] and 0.88637 [0.8855,
0.8873] at the stop, +0.017624 / +0.018870, against the same seeds' validation gains of +0.017605 / +0.018853 (differences +0.000020 /
+0.000018).

Post-hoc sensitivity of the registered comparison (`analysis/e003_test_sensitivity.py`, written after the readout;
the five stored test AUCs only, no new evaluation; it changes neither the decision nor the wording):
```
registered: mean 0.883611, diff -0.001389, 90% CI [-0.00369, +0.00091], margin of the lower bound to -0.004: +0.00031

1. published SD (0.002 to one significant figure):
  SD 0.0015: t -1.28, df 7.58, p 0.238, 95% CI [-0.00391, +0.00113], 90% CI [-0.00342, +0.00064] -> equivalence holds
  SD 0.0020: t -1.12, df 7.98, p 0.293, 95% CI [-0.00424, +0.00146], 90% CI [-0.00369, +0.00091] -> equivalence holds
  SD 0.0024: t -1.01, df 7.61, p 0.342, 95% CI [-0.00458, +0.00180], 90% CI [-0.00395, +0.00118] -> equivalence holds
  SD 0.0025: t -0.99, df 7.47, p 0.354, 95% CI [-0.00467, +0.00189], 90% CI [-0.00403, +0.00125] -> equivalence fails
  the lower 90% bound reaches -0.004 at a published SD of 0.00246

2. downward shift of the five-seed mean (a selection bias of that size):
  -0.0001: mean 0.88351, 90% CI [-0.00379, +0.00081] -> equivalence holds; within 0.881-0.889: True
  -0.0002: mean 0.88341, 90% CI [-0.00389, +0.00071] -> equivalence holds; within 0.881-0.889: True
  -0.0003: mean 0.88331, 90% CI [-0.00399, +0.00061] -> equivalence holds; within 0.881-0.889: True
  -0.0004: mean 0.88321, 90% CI [-0.00409, +0.00051] -> equivalence fails; within 0.881-0.889: True
  the lower 90% bound reaches -0.004 when the mean is lowered by 0.00031 (the SD is unchanged by a shift)
  the registered worst-case bias (+0.0011 at a true mean of 0.880) would leave the mean at 0.8825: within 0.881-0.889: True; Welch p 0.079

3. the comparison's standard error, by source:
  ours 0.00085 (SD 0.00190 / sqrt 5), published 0.00089 (0.002 / sqrt 5), combined 0.00123; with infinitely many seeds of ours it would fall to 0.00089
```

## Analysis
*Validation part (2026-12-12), written before the test evaluation; the test part and the decision follow it.*

**Test part, the registered primary rule (2026-12-12): Reproduced, so I001 is resolved (rigor review 2026-12-12:
accept with caveats; its required wording follows). The paper-protocol DN/complete, trained to the published
length under the authors' 2014 stopping rule (843-893 epochs; the authors' README states about 1000), reaches a
five-seed mean test AUC of 0.8836 ± 0.0019 (SD over seeds). That is 0.0014 below Table 1's 0.885 ± 0.002 (five
initializations) and within the pre-registered tolerance of 0.004. It is consistent with the published result
(Welch t = −1.12, df = 7.98, p = 0.29, n = 5 against n = 5; difference −0.0014, 95% CI [−0.0042, +0.0015]; the
published SD is given to one significant figure) and equivalent within ±0.004 (90% CI [−0.00369, +0.00091]). The
equivalence margin is narrow: the lower bound lies 0.0003 inside −0.004, and would reach it if the published SD were
0.0025 instead of 0.002 (threshold 0.00246), or if the go/no-go selection bias disclosed below were 0.0003 or more
(`analysis/e003_test_sensitivity.py`). "Consistent" is not "matches": the 95% CI includes shortfalls down to
0.0042. The decision itself is robust: with the published SD anywhere from 0.0015 to 0.0025, Welch p stays between
0.24 and 0.35, and the registered worst-case bias (+0.0011) would leave the mean at 0.8825, inside the tolerance.

Within tolerance with all five seeds and with seeds 3-5 alone (seeds 3-5, run after the decision that started
E003: 0.8836 ± 0.0001); no "consistent" or "equivalent" claim is made for seeds 3-5 alone, whose Welch (t −1.60, df
4.04, p 0.18) is descriptive. Seed spread: test SD 0.0019 (95% CI 0.0011 to 0.0055) against the published 0.002,
not distinguishable with 5 seeds (F(4, 4) = 0.91, one-sided p = 0.54; registered power about 0.25). Seeds 3-5 lie
within 0.00021 of each other on test (0.88345 to 0.88366); seeds 1 (0.8810) and 2 (0.8864) drive the SD, the Welch
standard error and the spread readout, in the same order as on validation. Test exceeds validation by +0.0003 to
+0.0007 per seed (mean +0.0005 ± 0.0002), as in E001 (+0.0003 to +0.0006).

What closed the gap: training to the published length closes I001's shortfall to within the pre-registered
tolerance. On validation, five seeds gained +0.0177 ± 0.0014 AUC over their own epoch-200 weights (paired t = 27.7,
df 4, p = 1.0e-5; 95% CI [+0.0159, +0.0195]; every seed gained, +0.0153 to +0.0189). On test, the shortfall against
0.885 went from −0.0196 (seeds 1-2 at epoch 200, E001) to −0.0014 (seeds 1-5 at the stop, E003). For seeds 1-2 both
registered evaluations exist: 0.8634 / 0.8675 at epoch 200 and 0.8810 / 0.8864 at the stop, +0.0176 / +0.0189, the
same as their validation gains. This is a descriptive subtraction of stored values for two seeds, with no test
statistic; as registered, seeds 3-5 were not scored on test at epoch 200. Because the learning rate decays with
every step, the longer run also brings the step to its floor near epoch 541. This design does not separate the
step's fall from the extra epochs; a cooldown probe would. Part of the epoch-200 shortfall was iterate noise (a
1-epoch EMA recovered 35-47% of the eventual gain at epochs 201-205); the rest needed the step itself to fall.

Caveats that travel with the result (rigor review, 2026-12-12):
1. The registered disclosures, verbatim, and the labelled updates (readout above); for the five seeds the epochs
   are 843-893 (the registered text names E002's 885-893).
2. Test history, 9 accesses: E001's 4 on 2026-12-10 (seeds 1-2 at epoch 200 and at the first trigger); I001 was
   opened after that look, and the protocol changed afterwards for a documented reason, with every selection on
   validation. Two of those 4 scored the exact epoch-200 weights that seeds 1-2 continue from, and the descriptive
   before-and-after above reuses them. E003's 5 came in one call, 5 s after the pre-test commit. No other test file
   exists.
3. Selection bias: registered figures +0.0001 to +0.0006 if the true mean is 0.882-0.885 (up to +0.0011 at 0.880);
   post hoc with the five-seed SD +0.0007 at 0.880, +0.0004 at 0.881, +0.0002 at 0.882, at most +0.0001 at
   0.883-0.885 (`analysis/e003_conditioning_bias.py`). No correction. The decision is unaffected; the equivalence
   margin (0.0003) is about the size of the bias under the registered σ near the observed mean (+0.0002 to
   +0.0004). Seeds 3-5, which the go decision did not select, average within 0.0001 of the five-seed mean.
4. Seed structure: seeds 1 and 2 drive the SD; seeds 3-5 lie within 0.0002 of each other. The spread result reads
   "not distinguishable with 5 seeds", never "same spread".
5. Evaluation noise: the Welch standard error covers between-seed spread only. All five runs are scored on the same
   500,000 test events (DeLong ±0.0009 per run), so that error does not average out over seeds; whether the
   published runs share it depends on their data file (card `arxiv:1402.4735`, Ambiguity 8).
6. Scope: single networks, no ensemble or EMA, 279,901 parameters; 843-893 epochs against the README's ~1000
   (+0.00014 to +0.00021 val AUC over the epochs at the lr floor); MPS float32, while the paper does not state its
   precision; Table 1's DN/complete only, not Suppl. Table 3's 0.893 or other entries; the five-seed val ensemble
   (0.88707) is a diagnostic only. Remaining protocol differences: precision, the data file, edited scripts (card
   Ambiguities 8-10), and the 2014 rule against "full 1000 epochs".
7. Compute: seeds 3-5 took 2.8-4.25 h for epochs 1-200 and 9.8-13.6 h for the continuation; q005 35.5 h of wall
   clock, 30.5 h of it training, 48.0 process-hours. Seeds 1-2 ran in E001 and E002.
8. The mechanism is not separated: a cooldown probe is needed for any claim beyond "training to the published
   length".
9. Discovery Z (test 6.46-6.63) is not comparable with the paper's σ values; its definition is not reconstructed
   (agenda, Open questions 2).

Validation rule (as written 2026-12-11): training length helps on validation.** Five seeds were each continued
from epoch 200 under the authors' 2014 rule, to epochs 843-893. This raised val AUC at the protocol checkpoint by
+0.0177 (SD 0.0014; paired t 27.7, df 4, p = 1.0e-5; 95% CI [+0.0159, +0.0195]), 3.3 times the rule's 0.0054. Every
seed gained (+0.0153 to +0.0189, DeLong z 71 to 80). Seeds 3-5, run after the decision that started this
experiment, gained +0.0173 ± 0.0018, as E002's two seeds did (+0.0182 ± 0.0009). This re-measures E002's evidence with five seeds. It does not decide I001: the primary rule is on the test split (above).

What validation shows before the test readout (descriptive; the registered evaluation decides): the five-seed val
mean is 0.8831 ± 0.0018, 0.0019 below Table 1's 0.885 and 0.0021 above 0.881 (one-sample t 2.60, df 4,
one-sided p = 0.030, two-sided p = 0.060; the 95% t-interval [0.8809, 0.8853] includes 0.881). Comparing validation with a published test value is a proxy only
(labmind's benchmark line: difference −0.0019, Welch p = 0.15). In E001, test exceeded validation by +0.0003 to
+0.0006 at the same weights.

Replication on seeds 3-5: E002's account holds on every readout of the mechanism.
- The gain came while the effective step annealed: half by epochs 267-283, 99% by 537-580. The 302-343 epochs at
  the lr floor added +0.00014 to +0.00019.
- Part of the epoch-200 shortfall was iterate noise. A 1-epoch EMA recovered 35-47% of the eventual gain at epochs
  201-205 (all five seeds), and the EMA gap fell with the step to +0.00006 at the floor. As in E002, without a
  constant-step or cooldown arm this design cannot say whether the extra epochs contributed apart from the step's
  decline.
- Noise at the floor sets the stop epoch, not convergence. Signals came at 0.38-0.51 per epoch over the five seeds,
  because the epoch-to-epoch scatter of the val objective is 14-21 times the new-best threshold. The models had 99%
  of their gain by epochs 537-580.
- No late overfitting: the generalization gap at fixed weights grew from +0.0018-0.0020 to +0.0050-0.0052 while the
  val BCE fell by 0.027-0.033, and the val loss was still falling at the floor.
- Every input decile gained, calibration offsets disappeared, and the hardest regions did not change. These fit the
  account but are not specific to it, since any global improvement would produce them.
- One difference: seeds 3 and 4 gave no stop signal from epochs 207 / 214 until 427 / 448, so the post-April-2015
  rule would have stopped them late, within 0.0009 of the protocol value. It would have stopped seeds 1, 2 and 5 at
  epochs 337-345, 0.0032-0.0039 below. Over five seeds the post-2015 reading of the released script gives
  0.8806 ± 0.0020 (information only; the 2014 rule is the protocol).

Seed spread: with five seeds, the spread on validation (SD 0.0018, 95% CI [0.0011, 0.0051]) is indistinguishable
from the published 0.002 (F 0.79, one-sided p = 0.59). E002's two-seed SD of 0.0035 came from seeds 1 and 2, which
turn out to be the two ends of the five. Neither seed is an outlier by the tests available at n = 5 (Grubbs' G 1.50
against 1.715; each seed against the other four: t −1.89 and +2.64, p = 0.16 and 0.08 uncorrected). They sit on
opposite sides of seeds 3-5, which cluster within 0.00025. That cluster formed during the anneal: seeds 3-5 differed
by up to 0.003 at epoch 200. The deviations are fixed properties of the solutions from about epoch 400 (per-epoch
SD 0.00002-0.00003) and are global: seeds 1 and 2 each differ from seeds 3-5 with the same sign in all 130 input
deciles. Five seeds cannot tell whether the seed distribution is normal with SD 0.0018 or has a tight core with
spread-out tails (post hoc and a description only: the cluster's tightness has p = 0.026 under normal seeds). The registration (f19504a) had
already made the test-spread readout descriptive, before any of these data existed, because its power at n = 5 is
about 0.25; the seed structure is a further reason to read it with care.

Where it fails: in every seed, the hardest regions are those of epoch 200 and E002: the lowest deciles of m_wwbb,
m_wbb and m_bb (0.81-0.82), 0-b-tag events (0.82) and the lowest jet1-pT decile (0.84). With references only from
this implementation, the slicing cannot locate any remaining difference to the published models.

Go/no-go conditioning, updated post hoc from validation only (rigor review, 2026-12-12;
`analysis/e003_conditioning_bias.py`). The registered figures (about +0.0001 to +0.0006 if the true mean is
0.882-0.885, up to +0.0011 at 0.880) come exactly from one model: the go decision required the two-seed val mean to
reach 0.881, seeds are normal with E002's two-seed SD of 0.0035, test equals validation, and seeds 1-2 make up 2/5
of the five-seed mean. With the five-seed SD of 0.0018 the same model gives +0.0007 at a true mean of 0.880, +0.0002
at 0.882 and at most +0.0001 at 0.883-0.885. On validation, seeds 1-2's mean exceeds seeds 3-5's by +0.0003. These
figures are reported next to the registered ones; no correction is applied.

The registered test readout is written as code: `analysis/e003_test_readout.py` computes it from the five
`eval/test.json` files (final checkpoint) once the registered evaluation has run, and exits with an error before
that. It was written on 2026-12-12, before any test look, and tested on synthetic numbers only (`--selftest`).

## Follow-ups
- Done (2026-12-12): the test part above; I001 resolved; the final report is reports/I001-dn-complete-below-table-1/.
- Open: the cooldown probe (a fast decay of the step from epoch 200) would separate the step's fall from the extra
  epochs; it is a mechanism question, no longer needed for I001.
- Validation part done (2026-12-12); rigor review of it: accept with caveats (2026-12-12), fixes applied above. Its
  pre-test verdict: go once the pre-test state is committed (readout, this validation part, analysis scripts) and
  the readout prints the registered disclosures verbatim. Next, as registered: the one registered test evaluation
  (Setup: the five explicit run ids, `--checkpoint final` and the registered reason), then
  `python analysis/e003_test_readout.py` for the primary rule, the sensitivity and spread readouts, and the wording
  the reporting rules allow. The test part of Results and Analysis, and the status and result, follow it.

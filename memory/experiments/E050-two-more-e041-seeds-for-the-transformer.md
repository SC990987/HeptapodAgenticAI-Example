---
type: experiment
id: E050-two-more-e041-seeds-for-the-transformer
title: Two more E041 seeds for the transformer ensemble
status: completed
result: supported
hypothesis: 'Averaging five E041 seeds instead of three raises the transformer ensemble''s
  val AUC: the mean probability of E041''s seeds 1-5 at their kept 1-epoch EMA (T5)
  exceeds T, the mean of seeds 1-3 (0.910938), by more than twice the paired DeLong
  SE; predicted +0.0002 to +0.0005'
stage: screening
baseline: E045-final-ensemble-q018-s-transformer-seeds
runs: [e041-objformer-pairs/da6f2828b5-s4, e041-objformer-pairs/da6f2828b5-s5]
queue: queue/q020-e049-capacity-e050-seeds.yaml
sources: [E045-final-ensemble-q018-s-transformer-seeds, E041-object-transformer-with-part-pair-featur,
  E031-five-seed-validation-ensemble-of-e028-a]
tags: [ensemble, seeds, objformer, final-model, objective-3]
date: '2026-12-20'
---

## Hypothesis and prediction
Written 2026-12-20 between about 07:53 and 08:00 CST (file times), before any run of this record, while q007's seed 5
trained. The times first written here (08:40-09:30) ran ahead of the clock and were corrected at 08:43, before any
commit.

E045's final model T averages E041's three seeds and reads 0.910938 on validation, +0.001954 over its mean member
(E045, Results; lesson `on-higgs-a-small-transformer-over-the-six-reconstructed-obje`). E028's five MLP seeds gained
+0.0015, +0.0020 and +0.0022 over the mean member with 2, 3 and 4 seeds and +0.00237 with five (E031). Under the fit
AUC(k) = A - B/k through E041's one- and three-seed values (A 0.911915, B 0.002931), five seeds would read about 0.91133,
+0.0004 over T; the two new seeds' own levels (E041's seed SD 0.000183) move that by about 0.0001.

Prediction: T5 - T between +0.0002 and +0.0005.

Rule. T5 = the mean probability of E041's seeds 1-5, each at `ema1_best`, on all 500,000 validation rows; T as in E045
(seeds 1-3). Gain = AUC(T5) - AUC(T), with the paired DeLong SE on the same rows. Before the rule is read, each new run
passes the checks of E049's rule (CPU readout of `ema1_best.pt` within 1e-6 of summary.json, its stored epoch equal to
summary.json `ema.best.ema1.epoch`, no iCloud copy in `checkpoints/`; I009).
1. Gain > twice its SE: supported. Gain <= 0: refuted. Otherwise inconclusive.
2. Reported, no decision attached: each new seed's kept EMA-1 val AUC beside seeds 1-3 (E041's seed SD over five seeds);
   E041's k-seed ensembles for k = 1-5 (each the mean val AUC over all k-subsets of the five seeds) and the fit AUC(k) =
   A - B/k, which E049's rule 3 uses; T5 over E033's eight copies is not computed here.
3. T5 does not become a final model through this record. The next final model's registration lists its candidates (T,
   T over the eight copies, T5, T5 over the eight copies, and any E049 arm adopted under its rule 3) and is written
   before any of their validation values beyond this record's is read; one registered test evaluation of the chosen
   model follows.

No test evaluation in this record.

Amendment, 2026-12-20 08:43 CST, before any run: if seed 4 or 5 fails a check, diverges or does not finish, E050 is
not read (the readout reports why), the k-seed table uses the seeds that passed, and E049 uses seeds 1-3.

## Setup
- Config `configs/modern/e041_objformer_pairs.yaml` [da6f2828b5], unchanged: seeds 4 and 5 (run ids
  `e041-objformer-pairs/da6f2828b5-s4` and `-s5`), 40 epochs, as seeds 1-3 in q018.
- Code: seeds 1-3 ran from commit 3f3e5ff (runs.jsonl). Since then `src/` changed only in `higgs/evaluate.py`
  (`evaluate_run` and the command line, for `--symmetry-copies`, 2a024f0); training imports from it only
  `_EMA_CHECKPOINT` and `checkpoint_file` (through `higgs.distill`) and calls `evaluate_run` only under
  `train.final_test`, which E041 does not set (`src/higgs/train.py`, l.1142-1145). Seeds 4 and 5 therefore train
  under seeds 1-3's code path; each run's git commit and `code.diff` record it.
- Cost: E041's 7,184-7,752 s per seed, about 4.0-4.3 h for both, alone on the GPU.
- Queue q020, entries 2 and 3, after E049's two arms. Readout: `analysis/q020_readout.py`, written and checked on fake
  numbers before any q020 run.

## Results
### q020 (read 2026-12-21, 07:04-07:21 CST)
Runs: `e041-objformer-pairs/da6f2828b5-s4` (2026-12-21 00:17-02:14 CST) and `-s5` (02:14-04:11 CST), queue q020
entries 2 and 3, alone on the GPU after E049's two arms; launched from commit 41a988f with no change under `src/`
(`code.diff` holds only `memory/experiments/runs.jsonl`); 40 epochs (390,600 steps) each, stop reason `max_epochs`, no
resume (status.json). Pre-rule checks, as in E049's Results: the I009 scan (lead, about 07:02 CST) found nothing in
either run; CPU readouts at 07:04-07:06 CST minus summary.json +8.0e-11 (seed 4) and -2.0e-09 (seed 5); stored epochs
30 and 30 equal summary.json's; no iCloud copy. Readout: `analysis/q020_readout.py` (unchanged since its self-test on fake
numbers before q020), run 07:06:37-07:11:07 CST, exit 0; output
`reports/E050-two-more-e041-seeds-for-the-transformer/tables/q020_readout.txt` and `.json`. Both new seeds passed, so the
rule is read over seeds 1-5 (amendment of 2026-12-20).

| seed | run | kept EMA-1 val AUC, MPS (epoch) | CPU readout minus summary.json | session s |
|---|---|---|---|---|
| 1 | `e041-objformer-pairs/da6f2828b5-s1` | 0.909184 (30) | -1.5e-09 | 7,183.7 |
| 2 | `e041-objformer-pairs/da6f2828b5-s2` | 0.908943 (31) | -9.8e-10 | 7,752.0 |
| 3 | `e041-objformer-pairs/da6f2828b5-s3` | 0.908825 (30) | +6.7e-10 | 7,229.4 |
| 4 | `e041-objformer-pairs/da6f2828b5-s4` | 0.909141 (30) | +8.0e-11 | 7,056.2 |
| 5 | `e041-objformer-pairs/da6f2828b5-s5` | 0.908900 (30) | -2.0e-09 | 7,008.4 |
| mean ± SD | | 0.908999 ± 0.000156 | | 7,245.9 |

Rule 1: T (seeds 1-3, the mean probability at `ema1_best`) 0.910938; T5 (seeds 1-5) **0.911383**. Gain = AUC(T5) -
AUC(T) = **+0.000446**, paired DeLong SE 0.000028 (twice the SE 0.000057; z 15.63): **supported**. The prediction
(+0.0002 to +0.0005) held.

Rule 2, reported: E041's k-seed ensembles, each the mean val AUC over all k-subsets of seeds 1-5:

| k | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| subsets | 5 | 10 | 10 | 5 | 1 |
| mean val AUC | 0.908999 | 0.910480 | 0.910981 | 0.911232 | 0.911383 |

Least-squares fit AUC(k) = A - B/k over k = 1-5: A 0.911975, B 0.002979 (residuals -5.5e-06 to +3.6e-06). Through k = 1
and 3 of seeds 1-3 the readout reproduces the registration's A 0.911915, B 0.002931 and G3 +0.001954. Over the five
seeds the three-seed gain over one seed is +0.001982 (0.910981 - 0.908999), the G3 that E049's rule 3 uses.

`labmind compare e041-objformer-pairs` row (2026-12-21; live weights at their best epoch, not the kept EMA-1; I004):

```
grp  config    experiment            n  states       best val_auc       test  epochs  time/run
A    da6f2828  e041-objformer-pairs  5  completed:5  0.9080 ± 1.17e-04  -     40      2h00m
```

## Analysis
### q020 (2026-12-21; validation rows only)
1. Decision: **rule 1, supported.** T5 reads +0.000446 over T, 15.6 paired DeLong SEs, inside the predicted +0.0002 to
   +0.0005 and 0.000054 above the registration's projection (0.91133 from A 0.911915 and B 0.002931). The SE is
   validation-row sampling only: T and T5 share seeds 1-3, and no seed-level uncertainty enters the rule. T5 does not
   become a final model through this record (rule 3).
2. Seeds 4 and 5 (0.909141 and 0.908900) lie inside seeds 1-3's range (0.908825-0.909184); the five-seed SD is
   0.000156 (seeds 1-3: 0.000183). Their curves repeat seeds 1-3's (`reports/E049-capacity-of-the-object-transformer-
   at-10/tables/q020_diagnosis.txt`, section 1): EMA-1 peak at epoch 30, live val BCE minimum at epoch 36, EMA-1 drop to
   epoch 40 of 0.00111 and 0.00096, running gap at epoch 40 +0.0166 and +0.0160 (seeds 1-3: +0.0156 to +0.0165), stop
   reason `max_epochs` (MonitorBased countdown 6 at epoch 40). Time per seed 7,056.2 and 7,008.4 s, below seeds 1-3's
   7,183.7-7,752.0 s.
3. The ensemble curve. T5 is +0.002384 over its mean member (E031's five MLP seeds: +0.00237; E031) and 0.000592 below
   the fit's A 0.911975. Extrapolated through the fit (not measured): 7 seeds 0.911549, 10 seeds 0.911677. The fit's
   limit lies 0.000592 above T5; it extrapolates a two-parameter fit to five seeds whose k-subsets reuse the same seeds,
   so the residuals do not measure its uncertainty, and it is not a bound (rigor review).
4. Against E049's arms, information only until E049's stage 2 (E049, Results): a single seed of the width or the depth
   arm (0.911100 and 0.910934) reads as high as T (0.910938), at c = 2.33 and 1.84 E041 seeds of training and 3.83 and
   1.96 times one E041 network's multiply-adds per event. E049's rule 3 sets an arm's three-seed ensemble against E041's
   ensemble of 3c seeds read from this record's fit (0.911550 and 0.911437).
5. Rigor review (2026-12-21): accept. Caveats: the SE covers validation-row sampling only, and T5 contains T's three
   members (nested ensembles); the fit's limit is an extrapolation (item 3). The generated README prints the ledger's
   test AUCs of seeds 1-3 from E045's registered look; seeds 4 and 5 have no test evaluation.

## Follow-ups
- The next final model's registration (agenda Next up 1b) lists T, T over E033's eight copies, T5, T5 over the eight
  copies, and any E049 arm adopted under its rule 3, and is written before any of their validation values beyond this
  record's and E049's is read. E049's rule 3 is read only after its stage 2 (about 16.8 h of GPU time for both arms).
  The registration must state that the test values of T and its members are known (E045: T 0.911091; seeds 1-3 0.9093,
  0.9090, 0.9091) and that T5 shares three members with T.

---
type: experiment
id: E047-validation-auc-against-the-number-of-tra
title: Validation AUC against the number of training rows for E035's MLP and E034's
  transformer
status: completed
result: refuted
hypothesis: 'Training rows of this kind are no longer the main lever: for both recipes
  (weight decay scaled with the row count) the gain from 5M to 10M training rows is
  below 0.002 in val AUC on the validation rows without a training twin, and a fit
  of 1 - AUC = a n^(-b) + c puts the AUC that unlimited rows of this kind would reach,
  1 - c, below 0.95 (or leaves c unidentified, with 0.95 needing more than ten times
  the available rows under the fit with c = 0)'
stage: screening
baseline: E035-i006-screen-control-batchnorm-mlp-weight
runs:
- e047-curve-mlp/d75d629028-s1
- e047-curve-mlp/aed01378f1-s1
- e047-curve-mlp/1251ea4fed-s1
- e047-curve-mlp/c021a772ff-s1
- e047-curve-mlp/c021a772ff-s2
- e047-curve-mlp/cfc13529e6-s1
- e047-curve-mlp/cfc13529e6-s2
- e047-curve-objformer/6069e67e0f-s1
- e047-curve-objformer/b9c8264d39-s1
- e047-curve-objformer/490185d82f-s1
- e047-curve-mlp-wdfixed/91ab3b1b2a-s1
- e047-curve-mlp-wdfixed/8be0c4442a-s1
- e047-curve-mlp-wdfixed/e8ad015283-s1
- e047-curve-mlp-wdfixed/c1b5cbd8dc-s1
- e047-curve-mlp-wdfixed/de7422ff5a-s1
queue: queue/q019-e047-learning-curve.yaml
sources: ['arxiv:2208.08489', 'arxiv:1712.00409', 'arxiv:2509.14786', E035-i006-screen-control-batchnorm-mlp-weight,
  E034-transformer-over-the-six-objects-with-th, E031-five-seed-validation-ensemble-of-e028-a]
tags: [learning-curve, scaling-law, ceiling, headroom, research-2026-12-19]
date: '2026-12-19'
---

## Hypothesis and prediction
Written 2026-12-19, before any run of it and before q018's results were read.

The user set a target of test AUC 0.95 on 2026-12-19 (TASK.md). The searches of 2026-12-19 found no published estimate
of the AUC attainable on HIGGS or of its Bayes error, and no credible result on the full data above the 0.893 of
arxiv:1402.4735 (Suppl. Table 3); the 0.94 stated in arxiv:1610.00790 has no split, run count or table behind it
(card). Bayes-error estimators do not apply here: the direct estimator needs soft labels (arxiv:2202.00395, l.1171);
network probabilities used in their place can report any value by the choice of temperature (arxiv:2607.18162, l.59);
nearest-neighbour bounds hold only asymptotically (arxiv:2108.13034, l.441); and all of them bound the 0-1 error, not
the AUC. Scaling-law studies measure the error against the training-set size and fit a power law plus a constant: "The
constant ($\gamma$) in the power-law trend captures the irreducible error" (arxiv:2208.08489, l.245), and "Improved
model architectures and optimizers can improve the power-law intercept, but not the exponent" (arxiv:1712.00409,
l.107). Such a fit gives the limit of one recipe under more rows of the same kind, not the Bayes limit, and its
constant is poorly determined until the curve bends.

For scale: from about 0.905, the best exploratory validation mixture (E034, Analysis), to 0.95, 1 - AUC must fall from
0.095 to 0.05, a factor of 1.9. With no floor that takes 1.9^(1/b) times the rows: 8 times at b = 0.309 (ImageNet
top-1, arxiv:1712.00409, l.320) and 210 to 1,250 times at b = 0.12 to 0.09 (recommender data, arxiv:2208.08489,
`tab:summary`). E031's ensemble-size curve is the other measured lever: 2, 3 and 4 seeds gain +0.0015, +0.0020 and
+0.0022, levelling off near +0.003.

Prediction: the gain from 5M to 10M is below 0.002 for both recipes, and the fitted 1 - c is below 0.95.

Rule (amended 2026-12-19, 16:15 CST, before any run, after the ml-engineer's review of the data path: the weight decay
is scaled with n, the metric is read on the validation rows without a training twin, and every size logs its training
loss).
1. Points: the kept EMA-1 AUC on the 477,163 validation rows that have no twin in the training split (I007;
   `data/processed/twins/twins-paper-e71f87dd402a.npz`, `val_twins == 0`), the same rows at every n, from each run's
   per-example scores (`higgs.evaluate --split val --checkpoint ema1_best --device cpu`); the AUC on all 500,000 rows
   is reported beside it. Training rows: the first n of the training split (`data.train_limit`), n = 312,500, 625,000,
   1.25M, 2.5M and 5M; at 10M, E035's three seeds and q018's three E034 seeds, read the same way. A run whose EMA-1
   peaks at its last epoch is rerun at 80 epochs, and the longer run counts.
2. Recipe at each n: the arm's 10M recipe with its weight decay multiplied by 10M/n, which keeps AdamW's averaging
   timescale in epochs, tau_epoch = 1/(lr x wd x n/B), at its 10M value; the optimal tau_epoch "is stable across model
   and dataset sizes" (arxiv:2405.13698, l.294; Eq. `eq:lambda:dataset_size`). With the decay unscaled the timescale
   would grow from 1.3 epochs at 10M to 41 at 312,500 for the MLP, and the small-n runs would be less regularized than
   the 10M ones. E035's decay unscaled is run as a secondary MLP arm (seed 1), to show how much the choice moves the
   curve.
3. Reported per arm (primary recipe): the gain from 5M to 10M with its seed SD, and the fit of 1 - AUC = a n^(-b) + c
   by nonlinear least squares, with 95% intervals from 1,000 bootstrap resamples of the points (and of the seeds where
   a point has several).
4. Data-saturated: the gain from 5M to 10M is below 0.002 and the interval of 1 - c lies below 0.95. More rows of this
   kind would not bring the recipe to 0.95.
5. Not identified: the interval of c includes 0. Reported instead: the multiple of 10M rows that the fit with c = 0
   needs to reach 0.95, with its interval.
6. Otherwise the intervals are reported as measured.

The experiment measures and decides nothing about the final model; no test row is read.

Analysis choices, fixed 2026-12-19 (16:50 CST) before any run, in `analysis/e047_learning_curve.py` (self-test: 54
checks on synthetic curves with a floor, without one and with noise):
- The fit: unweighted least squares on the point means with x = n/10M; a >= 0, b in [0.01, 4], c unconstrained, so
  that "the interval of c includes 0" is a real test (closed interval); "the interval of 1 - c lies below 0.95" means
  that its upper end, 1 - c_lo, is below 0.95.
- The bootstrap resamples the points, and the seeds within a point; a resample with fewer than three distinct sizes
  cannot determine a, b and c and is left out and counted (about a third for the transformer's four sizes, about 2%
  for the MLP's six), so the transformer's intervals are conditional on at least three sizes, and its fit is read
  beside the MLP's rather than alone.
- The gain from 5M to 10M is the difference of the point means; its SE uses the seed SD pooled over the arm's points
  with several seeds, SE = SD x sqrt(1/k_5M + 1/k_10M); rule 4 uses the point estimate.
- A run whose kept EMA-1 epoch is its last is flagged; until its 80-epoch rerun is in (`--rerun OLD=NEW`, a config
  that differs only in train.max_epochs and train.early_stopping.min_epochs, both 80), the verdicts are printed as
  provisional.
- The kept EMA-1 epoch is the one chosen during training on all 500,000 rows; its twin-free AUC is the point.

## Setup
- Primary arms, weight decay x 10M/n and `runtime.log_every_steps: 100` (every size logs its training loss; the key
  does not enter the run id):
  - MLP: E035's configuration (`configs/modern/i006_control.yaml`: 5x512 SiLU MLP with BatchNorm, AdamW lr 4e-3,
    weight decay 2e-2 x 10M/n, batch 1024, 40-epoch cosine, kept EMA-1 with BatchNorm statistics re-estimated on
    262,144 training rows), experiment `e047-curve-mlp`: seed 1 at every n, seed 2 at 2.5M and 5M.
  - Transformer: `configs/modern/e034_objformer.yaml` (lr 2e-3, 40 epochs, decay x 10M/n), experiment
    `e047-curve-objformer`: seed 1 at 1.25M, 2.5M and 5M.
- Secondary arm: the MLP with E035's decay unscaled, experiment `e047-curve-mlp-wdfixed`, seed 1 at every n.
- Differences from the 10M recipes that remain: each epoch has n/1024 steps, so the warm-up, the cosine and the EMA
  windows, all set in epochs, take fewer steps; Adam's beta2 horizon (1,000 steps) spans 3.3 epochs at 312,500 rows
  against 0.1 at 10M; the first n rows hold fewer of the 23,276 training rows with a validation twin (734 at 312,500,
  11,621 at 5M), which the twin-free metric sets aside.
- Configs and queue `queue/q019-e047-learning-curve.yaml` by the ml-engineer (2026-12-19), tests in
  `tests/test_e047_configs.py`, readout `analysis/e047_learning_curve.py` checked on synthetic curves before any E047
  run. No change in `src/`.
- Cost: about 3.5 h alone on the GPU, from the per-epoch costs in E035's and E034's metrics (43.2 s of training and
  3.25 s of readouts per 10M-row epoch for the MLP, 158.4 s and 7.9 s for the transformer). E035's 10M points need one
  CPU readout of their kept checkpoints for per-example scores.

## Results
Read on 2026-12-20 at 00:06 CST with `analysis/e047_learning_curve.py`, unchanged since commit 6345e0a (its self-test,
54 checks, passed again on 2026-12-19 before the readout), after CPU readouts of the 15 runs at their kept EMA-1
(`higgs.evaluate --split val --checkpoint ema1_best --device cpu`: 8 runs at 23:05 CST, 3 at 23:32, 4 at 00:05). Output:
`reports/E047-validation-auc-against-the-number-of-tra/tables/e047_readout.txt` and `.json`; a second run of the readout
gave identical output. Checks: 21 runs completed and configured as queued; every CPU readout within 2.6e-09 of the
training's readout of the same EMA; score labels equal to the validation labels; no run kept its EMA-1 at its last
epoch, so rule 1 needs no 80-epoch rerun and the verdicts are final.

Provenance (rigor review, finding 8): the rule (amended on 2026-12-19 at 16:15 CST) and the analysis choices (16:50)
were written before any run; the readout's file time is 16:43, the queue's 16:41 and the configs' 16:22, and the first
run's snapshot (`runs/e047-curve-mlp/d75d629028-s1/code.diff`, 20:16 CST) holds the agenda's log of the amendment. The
record itself was untracked until commit 6345e0a at 21:59 CST, after six of the 15 runs had finished (the first started
at 20:16, the 5M transformer ended at 21:49), so no file captures its rule text before then; its registered sections are
byte-identical to that commit. No E047 score was read by a readout before 23:05 CST; `labmind status`, which prints a
running run's latest validation AUC, was read during q019.

Twin-free validation AUC (477,163 rows) of the kept EMA-1: mean ± seed SD, with the number of seeds in parentheses.

| Training rows n | MLP, decay x 10M/n | Transformer, decay x 10M/n | MLP, decay 2e-2 unscaled |
|---:|---:|---:|---:|
| 312,500 | 0.84617 (1) | | 0.84436 (1) |
| 625,000 | 0.85514 (1) | | 0.85422 (1) |
| 1,250,000 | 0.86470 (1) | 0.89108 (1) | 0.86183 (1) |
| 2,500,000 | 0.87662 ± 0.00054 (2) | 0.89824 (1) | 0.87103 (1) |
| 5,000,000 | 0.88677 ± 0.00227 (2) | 0.90287 (1) | 0.88200 (1) |
| 10,000,000 | 0.89600 ± 0.00013 (3, E035) | 0.90641 ± 0.00029 (3, E034) | 0.89600 (3, E035) |

Per-run values, twin-free and on all 500,000 rows, are in the readout. Kept epochs: MLP 23-26 below 10M and 26-27 at
10M; transformer 31 below 10M and 33-34 at 10M; unscaled MLP 12-14 below 5M and 20 at 5M.

Rule 3, primary arms, twin-free rows:
- MLP: gain from 5M to 10M +0.00923 (SE 0.00107; seed SD pooled over 2.5M, 5M and 10M, 0.00117, 4 df). The fit with a
  floor runs to its bounds, b = 0.0100 (the lower bound) and c = -1.338, a limit 1 - c = 2.338 that no AUC can reach;
  95% intervals from 980 resamples (20 with fewer than three sizes left out): c [-1.421, +0.048], b [0.010, 0.205]. The
  fit with c = 0, 1 - AUC = 0.10517 (n/10M)^-0.1132, reaches 0.95 at 713 times the 10M rows (95% interval 299 to 2,141
  times).
- Transformer: gain +0.00354 (SE 0.00033; seed SD 0.00029, 2 df; the SE applies the 10M seed SD to the single 5M seed,
  whose own seed noise is not measured; with the MLP's pooled SD, 0.00117, it would be 0.00118). The fit, 1 - AUC =
  0.00751 (n/10M)^-0.533 + 0.0861, puts the limit 1 - c at 0.91387; 95% intervals from the 677 resamples with at least
  three sizes (323 left out): 1 - c [0.91136, 0.92086], c [0.07914, 0.08864], b [0.330, 0.628]. The fit with c = 0 (b =
  0.0733) reaches 0.95 at 4,652 times the rows (351 to 1.2e5 times).
- Verdicts: MLP not identified (rule 5): the gain is above 0.002 and the interval of c includes 0; the whole interval of
  the multiple, 299 to 2,141, lies above ten. Transformer as measured (rule 6): the gain is above 0.002, so rule 4 fails
  although the interval of 1 - c lies below 0.95, and the interval of c excludes 0.
- On all 500,000 rows (information) the verdicts are the same: gains +0.00941 and +0.00366, the transformer's 1 - c
  0.91472 [0.91180, 0.92357], the MLP's multiple 616 [260, 1,740].

Secondary arm (information): with its decay unscaled the MLP gained +0.01400 (SE 0.00015) from 5M to 10M; its c is not
identified ([-1.546, +0.059]) and the fit with c = 0 needs 1,252 times the rows (217 to 1.3e4). Scaled minus unscaled
decay, twin-free (the scaled points at 2.5M and 5M are means of seeds 1 and 2, the unscaled ones seed 1): +0.00181,
+0.00092, +0.00287, +0.00559 and +0.00477 at 312,500, 625,000, 1.25M, 2.5M and 5M rows.

Cost: 15 runs, 13,644 s (3.79 h) of wall-clock time alone on the GPU against the 3.5 h estimated; MLP runs 171 to 1,108
s, transformer runs 1,392 s, 2,659 s and 3,357 s at 1.25M, 2.5M and 5M rows. No test row was read.

Rigor review (2026-12-20, before the report): accept with caveats. The registered verdicts stand and the readout
reproduced exactly (text and JSON); in all 21 runs the kept epoch is the argmax of the EMA-1 AUC and none is epoch 40;
the test ledger names none of the 21 runs and no run folder holds a test file. Paired DeLong SEs on the twin-free rows
are 0.00015 to 0.00020, so seed noise limits every comparison. It rejected two sentences as worded (the 0.95 statement
and the reduced-row follow-up) and attached caveats to the data-efficiency, citation, anomaly and decay statements; the
Analysis and Follow-ups below carry its wording. Corrections from the reference check of the report (2026-12-20), left
out of the registered text above: the quote of arxiv:2208.08489 in the Hypothesis section is at l.243, not l.245, and
its exponents lie on the Pareto frontier over model sizes (l.222, l.289); of the Bayes-error methods named there, the
direct estimator of arxiv:2202.00395 and the proxy of arxiv:2607.18162 estimate the 0-1 error and only the
nearest-neighbour methods of arxiv:2108.13034 bound it (l.441); none gives the AUC.

## Analysis
The hypothesis is refuted: its first part fails for both recipes, and its second part holds for both. The refutation
does not rest on the transformer's single 5M seed: either MLP seed at 5M fails the first part alone (gains +0.01083 and
+0.00762). The second part holds for the MLP through the hypothesis's alternative (c not identified; 0.95 more than ten
times the rows away under the fit with c = 0).
- Rows of this kind still help. From 5M to 10M rows the MLP gained +0.00923 (SE 0.00107) and the transformer +0.00354
  (SE 0.00033, or 0.00118 with the MLP's pooled seed SD), against the 0.002 predicted, so neither recipe is
  data-saturated (rule 4).
- Under these fits, no number of rows that HIGGS holds brings either recipe near 0.95. The MLP shows no floor: the fit
  with c = 0 reaches 0.95 at 713 times the 10M rows (299 to 2,141); the free fit, which fits the six points better
  (residual sum of squares 3.1e-6 against 1.1e-5) and runs to the log-linear bound, at about 45 times; a power law
  through the last doubling at about 390 times. The choice of curve moves the multiple more than the bootstrap does. The
  transformer's fit levels off at 0.914, 0.036 short of 0.95; its interval, 0.911 to 0.921, comes from the 677 resamples
  with at least three sizes, is close to the spread of the four fits that leave out one size (0.911 to 0.918), and holds
  no seed noise below 10M, where each size has one seed: moving the 2.5M point by 0.001 moves the limit to 0.910 or
  0.921, and with the MLP's pooled seed SD at those sizes about one fit in ten finds no floor below 0.95. Each figure
  extrapolates from 1.5 decades of rows (0.9 for the transformer) with a curve that has no published support in AUC
  (arxiv:2208.08489, card, Ambiguities 3).
- The data set holds no more rows of this kind. Training on the 500,000 validation rows as well would add 0.07 of a
  doubling, about +0.00025 at the transformer's last rate, and would remove the model selection.

The two curves have different shapes:
- The MLP does not bend. Its local exponent, -log2 of the ratio of 1 - AUC between successive sizes, is 0.087, 0.099,
  0.133, 0.124 and 0.123 over the five doublings, and each doubling adds +0.009 to +0.012; on a curve that is straight
  or steepening in log-log coordinates the free fit sends c below 0 and b to its bound. The exponent of the fit with c =
  0, 0.113, is not comparable with the 0.09 to 0.12 of arxiv:2208.08489 (`tab:summary`), the exponent, on the Pareto
  frontier over model sizes (l.222, l.289), of the part of normalized entropy above a fitted constant after one epoch;
  it is below the 0.309 of ImageNet top-1 error (arxiv:1712.00409, l.320), but the metrics differ and that paper
  re-sized its models at every size (card, Ambiguities 2).
- The transformer bends: local exponents 0.098, 0.067 and 0.054, gains of +0.00716, +0.00463 and +0.00354 per doubling.
- The transformer reaches a given AUC with far fewer rows, and its lead shrinks as the rows grow: +0.02638, +0.02162,
  +0.01610 and +0.01041 over the MLP at 1.25M, 2.5M, 5M and 10M rows (transformer seeds 1, 1, 1 and 3; MLP seeds 1, 2, 2
  and 3; with the MLP's pooled seed SD, 0.00117, for both arms each lead's SE is 0.0010 to 0.0017, and the fall from
  1.25M to 10M rows, 0.016, is 8.4 of its SEs). Its one seed at 2.5M rows (0.89824) lies 0.00224 above the MLP's three
  seeds at 10M (0.89600 ± 0.00013): 0.00209 to 0.00234 above each, paired DeLong SE 0.00019 on the twin-free rows; its
  seed noise at 2.5M is not measured, and the margin is 7.7 times the transformer's 10M seed SD but about equal to the
  MLP's 5M seed SD. Its fit crosses the MLP's 10M AUC at about 2.0M rows, between its single-seed points at 1.25M and
  2.5M (1.7M to 2.5M if its seed SD there were the MLP's pooled 0.00117). The advantage is per row, not per unit of
  compute: the 2.5M transformer run took 2,659 s on the GPU against 1,835 to 1,899 s for each 10M MLP run.
- A floor in a model of fixed size need not belong to the data. For its main, composite curves arxiv:1712.00409 re-sized
  its models at every training-set size (l.189-195, l.240), while E047 keeps E034's 201,857 parameters at every n; the
  paper's own fixed-size curves follow a power law plus a constant, "the error when the model family has exhausted its
  capacity" (l.234-236; card, Ambiguities 2). The 0.914 is the limit of this size and recipe under more rows, not an
  estimate of what HIGGS allows; whether the bend comes from the model's capacity, from the recipe or from the data is
  open.

Anomaly: the MLP's seed spread is larger below 10M (two seeds each: SD 0.00054 at 2.5M and 0.00227 at 5M against 0.00013
at 10M; one-sided F-tests p 0.057 and 0.003). At 5M rows its two seeds read 0.88516 and 0.88837 twin-free; the
difference, 0.00321, is 21 paired DeLong SEs, so the spread is the seeds', not the evaluation's. The runs part mainly
between epochs 12 and 18 (EMA-1 AUC on all rows, seed 2 minus seed 1: +0.0016 at epochs 7-8, +0.00055 at epoch 11,
+0.00278 at epoch 17, then +0.0030 to +0.0032 at the kept epochs 25-26 and +0.0025 at epoch 40), and seed 2's training
loss is lower in every epoch from the 6th, by 0.0007 to 0.0024 through epoch 14, then 0.0029 in epoch 15 (0.44365
against 0.44651; training records numbered 14, counted from 0) and 0.004 to 0.005 from epoch 18. The difference arises
in the optimization, not in the readout or in the late decline, which the two runs go through in parallel. It widens the
MLP's gain SE and changes no verdict.

Decay scaling (secondary arm, information): with the decay unscaled the MLP was lower at every size, by 0.0009 to
0.0056, and kept earlier epochs (12-14 below 5M, against 23-26), the pattern of a weaker regularizer in the multi-epoch
regime. This favours the scaled decay over the unscaled one, the direction implied by arxiv:2405.13698's observation
that the optimal timescale in epochs is stable across dataset sizes (l.294; Eq. `eq:lambda:dataset_size`), and supports
the primary arm's choice against an unscaled decay; it does not compare 1/n with other scalings. One unscaled seed per
size: paired by seed 1 the differences are +0.00181, +0.00092, +0.00287, +0.00521 and +0.00317, against an SE of about
0.0017 for two single seeds under the pooled seed SD, so those at 312,500 and 625,000 rows are within seed noise; the
sign is the same at all five sizes (one-sided sign test p 0.031). The 5M difference of means (+0.00477) is 1.7 SEs under
the 5M seed SD and 3.3 under the pooled SD.

For the 0.95 target: more rows of this kind are not available, and under these fits no number of rows that HIGGS holds
would bring either recipe near 0.95. arxiv:1712.00409 found that better architectures and optimizers move a learning
curve's intercept but not its exponent (l.107), a finding about its composite curves; E047's two architectures differ in
shape too, so that finding does not carry over here, and it says nothing about the floor that limits the transformer
under its fit. Untested levers remain: the transformer's size and recipe were never varied, and ensembling three E041
seeds added +0.00195 over their mean on validation (E045). Nothing measured says whether 0.95 lies below the best AUC
these 28 features allow.

## Follow-ups
- Measure the transformer's seed noise below 10M first: a second seed of E047's transformer at 2.5M and 5M rows (about
  1.7 h on the GPU). The fitted floor, the crossing point and the data-efficiency margin all lack it (rigor review,
  finding 11).
- Then the capacity test (agenda Next up 1b): E034's configuration, whose curve E047 measured, with a larger width at 5M
  (two seeds) and 10M rows, beside a longer-schedule arm at 10M, since the recipe is also a candidate cause of the bend.
  A floor set by capacity moves with the width and the gain from 5M to 10M grows; a floor of the data does not. E041 has
  no 5M run and cannot be the comparator.
- E046 (azimuths measured from the lepton's) removes a symmetry the network otherwise learns from the rows. At the
  transformer's last rate an effective doubling of rows is worth about +0.0035, a scale for E046's prediction when it is
  re-registered on E041.
- Reduced-row comparisons: screening these two recipes at about 2.5M rows would have overstated the transformer's lead
  about twofold (+0.02162 against +0.01041 at 10M; one transformer seed at 2.5M), although the order held at every size;
  judge architecture gains at 10M rows, as the modern screens already do. The MLP's seed SD was larger below 10M
  (0.00054 at 2.5M and 0.00227 at 5M against 0.00013; two seeds each; F-test p 0.057 and 0.003), so effects smaller than
  such gains may need more seeds at reduced rows. E047 did not run `configs/screen/` (the 2014 DN under SGD) and says
  nothing about it.
- Commit a registration, with the user's approval, before its first run (rigor review, finding 8).

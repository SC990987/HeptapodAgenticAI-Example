---
type: experiment
id: E047-validation-auc-against-the-number-of-tra
title: Validation AUC against the number of training rows for E035's MLP and E034's
  transformer
status: queued
result: pending
hypothesis: 'Training rows of this kind are no longer the main lever: for both recipes
  (weight decay scaled with the row count) the gain from 5M to 10M training rows is
  below 0.002 in val AUC on the validation rows without a training twin, and a fit
  of 1 - AUC = a n^(-b) + c puts the AUC that unlimited rows of this kind would reach,
  1 - c, below 0.95 (or leaves c unidentified, with 0.95 needing more than ten times
  the available rows under the fit with c = 0)'
stage: screening
baseline: E035-i006-screen-control-batchnorm-mlp-weight
runs: []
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
<!-- Paste `labmind compare` output: effect size with uncertainty, cost. -->

## Analysis
<!-- Why it worked or failed; anomalies; whether the decision rule was met. -->

## Follow-ups


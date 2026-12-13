---
type: issue
id: I001-dn-complete-below-table-1
title: Paper-protocol DN/complete is 0.020 test AUC below Table 1 (0.865 vs 0.885)
  after 200 epochs
status: resolved
severity: high
metric: auc
evidence:
- E001-reproduce-table-1-dn-complete-under-both
- run:baldi2014-dn-all-200/e5ba492053-s1
- run:baldi2014-dn-all-200/e5ba492053-s2
- E002-train-the-paper-protocol-dn-to-the-publi
- E003-final-model-paper-protocol-dn-trained-to
- run:baldi2014-dn-all-published/21642f2c1e-s1
- run:baldi2014-dn-all-published/21642f2c1e-s2
- run:baldi2014-dn-all-published/21642f2c1e-s3
- run:baldi2014-dn-all-published/21642f2c1e-s4
- run:baldi2014-dn-all-published/21642f2c1e-s5
- run:baldi2014-dn-all-200/e5ba492053-s3
- run:baldi2014-dn-all-200/e5ba492053-s4
- run:baldi2014-dn-all-200/e5ba492053-s5
sources: ['arxiv:1402.4735', 'arxiv:2310.07831', 'arxiv:1803.05407', 'arxiv:2411.18704',
  'arxiv:2405.18392', 'arxiv:1711.00489', 'arxiv:1704.04289', 'arxiv:1708.02182',
  'arxiv:1711.05101', 'arxiv:2002.07971', 'arxiv:2110.01889']
experiments: [E002-train-the-paper-protocol-dn-to-the-publi, E003-final-model-paper-protocol-dn-trained-to]
tags: [reproduction, baldi2014, optimization, stopping-rule]
created: '2026-12-10'
updated: '2026-12-12'
metric_mode: max
target: 'E002: two-seed mean val_auc >= 0.881 at the protocol checkpoint (final weights
  at the 2014-rule stop), passed 2026-12-11; final model: a pre-registered test evaluation
  whose 5-seed mean lies within 0.004 of 0.885 (rules in the final experiment), passed
  2026-12-12 (E003: 0.8836)'
phase: done
---

## Symptom
Our paper-protocol DN (4×300 tanh, `configs/baldi2014/dn_all_200.yaml`, hash e5ba492053) falls short of
Table 1's DN with complete features, test AUC 0.885 ± 0.002 over n=5 (benchmark `higgs_baldi2014:dn_all`):

| rule (checkpoint) | val AUC s1 / s2 | test AUC s1 / s2 | test, 2-seed mean ± sd | gap |
|---|---|---|---|---|
| 200 epochs (`final`) | 0.8631 / 0.8669 | 0.8634 / 0.8675 | 0.8654 ± 0.0029 | −0.020 (Welch p = 0.035) |
| first MonitorBased trigger (`es_trigger`, epochs 67 / 92) | 0.8544 / 0.8574 | 0.8549 / 0.8578 | 0.8563 ± 0.0021 | −0.029 (Welch p = 0.005) |

- Both seeds fall short at both checkpoints. The DeLong 95% CIs are ±0.001 per run, and the gap is about 7
  seed-sds (8.8-15.1 published SDs per run).
- Neither checkpoint matches the published training length. *Corrected 2026-12-10:* `es_trigger` is the first
  epoch at which the released script's `MonitorBased` criterion signals stop, not the released script's stopping
  point, which no pylearn2 version puts there. `final` (epoch 200) is where the paper text read literally stops
  these runs; no pylearn2 version we read stops the released script there either (from April 2015 on it stops at the
  first stop signal at least 200 epochs after the first trigger, no earlier than epochs 267 and 292). The authors' README
  states that the published deep networks trained for about 1000 epochs (card `arxiv:1402.4735`, Ambiguities 2).
  Training past epoch 200 is untested.
- Validation and test agree: test minus val is +0.0003 to +0.0006.
- Reference: the paper's own depth trend (card `arxiv:1402.4735`, Published results, Suppl. Table 3
  `tab:auc_higgs_layers`) gives DN 3/4/5/6 layers 0.850 / 0.872 / 0.885 / 0.893. Our 5-layer network (4
  hidden) lands between the paper's 3- and 4-layer networks, below a network with one hidden layer fewer. It
  stays above the paper's best shallow networks (0.841-0.842), so depth helps, but less than in the paper.
- Metric a fix must move: `val_auc` at the checkpoint the protocol selects (`final`). Target: a 2-seed mean of
  at least 0.881, confirmed by a pre-registered test evaluation within 0.004 of 0.885 (E001's rule).
- How measured: `labmind report` and `labmind compare`; `analysis/e001_curves.py` (curves, stopping-rule
  replay, effective step, noise-floor fit); `analysis/e001_val_slices.py` (validation only: AUC checks, CIs,
  paired DeLong, seed agreement, weight averaging, calibration, 14 slicings).

## Diagnosis
**Ruled out by checks that need no training:**
- Data, split or feature order. Rows 0, 1, 9,999,999, 10,000,000, 10,499,999, 10,500,000 and 10,999,999 of
  `HIGGS.csv.gz` equal `X.npy`/`y.npy` exactly, with the label in column 0. The sha256 matches TASK.md. The
  positive fraction is 0.530 (val 0.5302, test 0.5290). The features carry the UCI scaling (manifest: signed
  mean 0 / sd 1, positive mean ≈ 1). Signal fraction peaks in the m_bb and m_wwbb peak deciles, as the
  physics predicts.
- AUC computation. labmind `roc_auc`, scikit-learn `roc_auc_score` and the stored value agree to 1e-7 in both
  seeds. CPU and MPS inference give scores within 3e-6.
- Val/test mismatch: see Symptom.
- Overfitting. The running train loss tracks the val loss (epoch 200: 0.4566 vs 0.4583 and 0.4520 vs 0.4531).
- Checkpoint choice. Even the val-selected best epochs (181 and 195) reach only 0.8662 and 0.8685 val AUC.

**Candidate causes, ranked on the evidence (E001's order was 1-4):**

1. **Training length: the schedule's annealing phase was never reached.** Supported on validation by E002 (2 seeds,
   2026-12-11; rigor review: accept with caveats) and confirmed by E003's pre-registered test evaluation (5 seeds,
   2026-12-12; rigor review: accept with caveats): five-seed mean test AUC 0.8836 ± 0.0019, 0.0014 below 0.885 and
   within the 0.004 tolerance. Before E002 it was the leading candidate, on the authors'
   statement that the published deep networks trained for about 1000 epochs, five times as long as ours.
   - Measured (E002; run:baldi2014-dn-all-published/21642f2c1e-s1 and -s2, the same seeds continued from epoch 200
     under the authors' 2014 rule to epochs 893 / 885): val AUC at the protocol checkpoint 0.8807 / 0.8857
     (mean 0.8832 ± 0.0035), against 0.8631 / 0.8669 at epoch 200. Paired gains +0.0176 / +0.0189 (DeLong z 76 /
     79), mean +0.0182, SD 0.0009 (paired t 29.2, df 1, p = 0.022), at 4.4 times the epochs. This passes E002's
     threshold (two-seed mean >= 0.881) by the mean's point estimate only: seed 1 alone is below it, and two seeds
     cannot place the mean above 0.881 (one-sided p = 0.27).
   - The gain tracked the step's decline: half by epochs 270 / 265, 99% by about epoch 550, when the lr reached
     its floor, and +0.0002 over the last ~350 epochs at the floor. Part of the epoch-200 shortfall was iterate
     noise: a 1-epoch weight average recovered about a third of the gain at epochs 201-205, and the average-minus-
     live gap fell as the step annealed and stayed flat at +0.00005 once the step stopped falling. The rest needed
     the step itself to fall; without a constant-step or cooldown arm, E002 cannot say whether the extra epochs
     also contributed. Calibration offsets disappeared (ECE 0.0125 / 0.0186 → 0.0036 / 0.0048) and every input
     decile gained; both are consistent with this account but not specific to it.
   - The observed gains were about 2-5 times the noise-only extrapolations below (+0.004 to +0.010), which
     modelled only the step falling to its epoch-300 value at fixed time and were registered as not bounding the
     gain; by epoch 300 the gain was already +0.0122 / +0.0135.
   - Under the pylearn2 of April 2015 on, the released script would have stopped at epochs 345 / 339 with mean
     val AUC 0.8797; the 2014 rule's further epochs added +0.0032 / +0.0039.
   - For (read 2026-12-10, card Ambiguities 2): the README says "Due to an old bug in the Pylearn2
     termination_criteria module, the deep models were trained for ~1000 epochs", and that runs ending after
     about 200 epochs should train "for the full 1000 epochs to get the same results in the paper". Under the
     2013-2014 pylearn2 the released script stops on the 200th epoch with a `MonitorBased` stop signal; our runs
     had 30 (s1) and 42 (s2) by epoch 200, so they would have trained to at least epochs 370 and 358.
   - For: a plateau in seed 1 (val AUC means 0.8649 / 0.8647 over epochs 161-180 / 181-200). Seed 2 still rises
     slowly (0.8665 / 0.8668; +0.0004 per 10 epochs over epochs 151-200, best epoch 195). The effective step lr/(1−μ) reaches its minimum,
     0.071, at epoch 172, then rises to 0.092 at epoch 200 because the momentum ramp outpaces the lr decay.
     While it rose, val loss changed by +0.0005 (s1) and +0.0003 (s2) (epochs 163-177 vs 191-200), within
     noise (z 0.7 and 0.4); over the same window seed 2's train loss fell and its AUC rose.
   - For: iterate noise at epoch 200. Averaging the weights of the best and final checkpoints (epochs 181+200
     for s1, 195+200 for s2) gives val AUC 0.8682 and 0.8709: +0.0020 and +0.0025 over the better (val-selected)
     endpoint, +0.0036 and +0.0041 over the epoch 181-200 mean. The gain over final (+0.0051, +0.0041) includes
     the selection of `best` on this validation set. Consistent with iterate noise; whether it scales with the
     step size is untested. Val AUC moves with sd 0.0009 from epoch
     to epoch on a fixed set. The two final models' mean predicted probabilities are offset in opposite
     directions (0.518 and 0.549 against 0.530 observed): variation between seeds; movement within a run was
     not measured.
   - For: annealing would have come later. Past epoch 200 the schedule (μ = 0.99, lr −2% per epoch) cuts the
     effective step to 0.034 at epoch 250, 0.012 at 300 and 0.0017 at 400; the lr reaches its 1e-6 floor near
     epoch 541. The paper's text reports 200-1000 epochs (card, Training protocol table, "stopping").
   - For: training length clearly matters in this regime. Going from 67/92 to 200 epochs added +0.0087 and
     +0.0095 val AUC (paired DeLong z 35 and 38).
   - Size, unknown (rigor review 2026-12-10: these neither bound nor establish the gain; within ±2 SE the fit
     spans −0.0004 to +0.0106 for s1 and +0.0040 to +0.0152 for s2, it extrapolates the step six times below the
     observed range, and the checkpoint average carries selection bias). Rough extrapolations give +0.004 to
     +0.010 val AUC: the
     two-checkpoint average gives +0.004 to +0.005 over final, and a fit of val_loss = a + c·eff + d·epoch over
     epochs 150-200 (c = 0.10 ± 0.06 for s1, 0.20 ± 0.06 for s2) gives +0.005 and +0.010 for eff 0.092 → 0.012.
     Both figures are extrapolations of the noise term only (the step falling to its epoch-300 value at fixed
     time); they model neither the anneal to the lr floor nor the extra epochs, so they do not bound the gain
     (second rigor review, 2026-12-10).
   - *Withdrawn 2026-12-10:* the earlier argument against this cause, that the released script caps training at
     200 epochs, rested on a misreading of pylearn2's `Or` (see above).
   - Limit of the current configs. As implemented, the paper-text rule cannot run past epoch 200: its countdown
     starts at epoch 1 and is only deferred to `min_epochs: 200` (`src/higgs/train.py:257-279`). It stood at −9
     and −20 at epoch 200, with the last new best at epochs 181 and 170, so `configs/baldi2014/dn_all.yaml`
     would also stop at exactly epoch 200. The screening protocol cannot stand in either: with 2.6M rows an
     epoch has fewer steps, which changes the lr decay per epoch.
   - Test that decides it: continue the schedule beyond epoch 200 (μ = 0.99, per-step lr decay) at full
     fidelity, 2 seeds, under the authors' 2014 termination rule (stop on the 200th `MonitorBased` stop signal)
     or a fixed budget, and log val AUC per epoch. Fix the monitored channel in advance: `valid_objective`, as in
     the released scripts (the analysis template's `valid_y_kl` gives s1 35 instead of 30 stop signals by epoch
     200, card Training protocol table). Resuming from the epoch-200 state would save 2.8 h per seed;
     `last.pt` holds the model, optimizer and RNG state, but this needs a new run directory and an init-from
     option. If val AUC climbs to 0.881 or more as the step decays, this cause suffices. A gain of 0.005 or less
     makes it at most a quarter of the gap. *Run as E002 (q004, 2026-12-11): see "Measured" above.*
2. **L2 convention.** *Settled by code 2026-12-10; ruled out as a protocol difference.* Ours adds 1e-5·ΣW² over all weight matrices,
   the output layer included, applied as SGD `weight_decay` = 2e-5 (`src/higgs/train.py:76-78`,
   `src/higgs/model.py:70-72`). The pylearn2 source states the same form: `Linear.get_weight_decay` returns
   `coeff * T.sqr(W).sum()`, added to the batch-mean cross-entropy of the `Sigmoid` cost (card, Training protocol
   table, "weight decay"; checked against the stored pylearn2 `models/mlp.py`). The `weight_decay = 1e-5`
   reading (5e-6 arm) is therefore excluded, and an L2-free arm would test a change, not the protocol. Caveats: the code reading
   covers the released script, not the unrecorded copies of the published runs (card Ambiguity 9), though the
   paper's stated coefficient 1e-5 agrees; and L2 stays on in the training-length test, so its effect at ~1000
   epochs is covered there. The notes below are kept for context.
   - For: the penalty is active. The L2 term (0.015-0.021, about 4% of the objective) stops growing after epochs
     16-22 and drifts down to 0.017-0.018 by epochs 100-150 while the fit improves. At the final effective step
     the decay alone would shrink the weights by 13-17% per epoch. With train ≈ val there is no variance for it
     to control at 10M events.
   - Against: our convention matches the card. The paper's tuning grid had weight decay 0 and 1e-5 and chose
     1e-5 (card Claims: "The tuning was limited", Suppl. Table 1, and the "Selected setting" quote). The iterate
     noise explains part of the gap without L2.
   - With the same seed the init and data order match E001's runs, because both depend only on the seed
     (`src/higgs/train.py:135, 191`), so any later L2 comparison can be paired by seed.
3. **Differences between the published runs and the released code, or in the framework.** Read 2026-12-10
   (paper card, Ambiguities 2 and 8-10 and Training protocol table):
   - the released `physics.py` reads `HIGGS.csv` as is (its `standardize` method is never called) and splits at
     our rows;
   - the training script `higgs/layers4_width300_lr005_m200_wd000001_all.py` matches our implementation in every
     training setting it shows except the stopping rule (cause 1), and keeps the model saved at the end of
     training (`MonitorBasedSaveBest` commented out); `computeauc.py` scores that model on the test split;
   - the published runs cannot be confirmed to be the released scripts: the scripts set no seed and pylearn2 then uses a
     fixed one, so the runs did not use them unchanged, and the Theano and pylearn2 versions are not recorded
     (Ambiguity 9);
   - the data file of the published runs is unknown: the first `physics.py`, committed after the paper, loaded an
     unreleased `HIGGS.pkl` (Ambiguity 8). It matters only if its content or preprocessing differs from the UCI
     CSV; row order alone cannot plausibly cost 0.02 AUC at 10M events;
   - one outside report, not a paper, got 0.845 with float32 and an unknown training length (Ambiguity 10).
   - Remaining candidates if cause 1 falls short include framework numerics (the paper does not state its
     precision, so it may differ from our float32), the unknown data file and the edited script copies.
     pylearn2's data order is a per-epoch shuffle, like ours, so it differs only as a random seed does.
   - Suppl. Table 3 gives single values with no run count.
   - After E002 (2026-12-11): on validation the two-seed mean is 0.0018 below the published test AUC (seed 1
     0.0043 below), a difference smaller than its own uncertainty (about 0.003) in a val-vs-test, 2-vs-5-seed
     proxy. These candidates are neither needed nor excluded at the 0.002 level; the final model's test
     evaluation (5 seeds) measures the residual.
   - After E003 (2026-12-12): the residual on test is −0.0014 (95% CI [−0.0042, +0.0015]), within the
     pre-registered tolerance, so these candidates were not pursued. They remain possible explanations of a residual
     of up to about 0.004, which five seeds against a published SD given to one significant figure cannot exclude;
     half of the comparison's standard error (0.00089 of 0.00123) is the published value's own
     (`analysis/e003_test_sensitivity.py`).
4. **Initialization.** Ruled out as a protocol difference. N(0, 0.1), N(0, 0.05) and N(0, 0.001) with zero
   biases (`src/higgs/model.py:80-86`), the values of the paper and of the released 4-layer scripts (card,
   Training protocol table, "init"). The seed alone moves val AUC by 0.0038 (paired z 15.5). A 0.02 effect would
   need a different optimization regime.
5. **Momentum form.** Ruled out on code grounds. PyTorch scales the whole buffer by the current lr, while
   pylearn2 accumulates lr·g. With lr changing by 2e-7 per step and a momentum memory of 10-100 steps, the
   updates differ by about 1e-5 relative (card, Ambiguities 6). Both keep the buffer across the per-epoch
   momentum change and apply weight decay before momentum (`src/higgs/train.py:78-80, 187-190, 199-211`). No run
   needed.

**Where it fails** (validation only, post hoc; `analysis/e001_val_slices.py`, `analysis/i001_evidence_figures.py`).
Differences among our own models are spread over all bins. Every reference here comes from the same
implementation, so this cannot localize the gap to Table 1.
- Within-bin AUC follows the kinematics in the same way for every model: es_trigger, final, seed 2 and the
  ensemble. It is lowest in the lowest deciles of m_bb (0.80), m_wwbb (0.795) and m_wbb (0.797), and in
  0-b-tag events (0.815, 0.9% of events). It is highest in the top jet1 pT decile (0.93). These values are for
  the 2-seed ensemble; the final models alone give 0.7846 and 0.7926 in the lowest m_wwbb decile. These are hard
  regions in general, not failures specific to one model.
- Every improvement we can measure is spread over all bins:
  - Training from es_trigger to epoch 200 raised AUC by +0.007 to +0.013 (seed-averaged) in every decile of all
    13 continuous variables (per seed: all 130 bins gained, +0.0057 to +0.0127 and +0.0056 to +0.0145, medians
    +0.0089 and +0.0095, close to the whole-split gains of 0.0087 and 0.0095), and by +0.005 to +0.010 per b-tag multiplicity. Each bin's share of the log-loss gain is 0.64 to
    1.49 times its share of events: more in the high tails of the masses and jet pT (1.3-1.5×), less in the
    lowest pT and mass deciles and in 0-b-tag events (0.64-0.89×).
  - Seed 2 beats seed 1 in every bin (+0.001 to +0.008).
  - The 2-seed ensemble's gain is 0.84 to 1.35 times uniform.
- The seeds mostly make the same errors. At threshold 0.5 both are wrong on 16.9% of events, against 4.9% if
  their errors were independent. The Jaccard index is 0.625 for the misclassified sets and 0.53 for the top-10%
  loss sets. Logit correlation is 0.946, yet their decisions differ on 10.2% of events. The 2-seed ensemble
  reaches val AUC 0.8705 [0.8695, 0.8714], +0.0036 over seed 2 (z 30).
- Calibration: ECE 0.0125 (s1) and 0.0186 (s2), with the opposite offsets noted under cause 1.
- Reading: consistent with a model still moving at epoch 200. The slicing cannot reveal a difference shared by
  all our runs, such as one against the published models.
- After E002 (validation only; `analysis/e002_val_slices.py`, report figures `e002-error-by-region` and
  `e002-score-region-and-calibration`): training to the published length gained in all 130 decile bins per seed
  (+0.0129 to +0.0257 and +0.0134 to +0.0298; medians +0.0177 / +0.0190), more in AUC where the control was
  weaker. The hardest regions are unchanged: the lowest deciles of m_wwbb (0.809 / 0.817), m_wbb (0.811 / 0.819)
  and m_bb (0.814 / 0.819), and 0-b-tag events (0.821 / 0.826). 61-64% of the AUC gain lies at background
  efficiency 0.01-0.3. The seeds' difference (+0.0050 at the stop, +0.0038 at epoch 200) is stable from epoch 300
  on and present in all 133 bins; against the published SD of 0.002 it is not distinguishable with 2 seeds
  (F(1, 4) one-sided p = 0.15).
- After E003 (five seeds, validation; `analysis/e003_val_slices.py`, report figure `e003-five-seed-regions`): every
  seed gains in all 130 decile bins, and the hardest regions are the same in all five (five-seed mean within-bin
  AUC: lowest deciles of m_wwbb 0.8119, m_wbb 0.8138, m_bb 0.8162; 0-b-tag events 0.8222). Seeds 1 and 2 are the
  two ends of the five and differ from seeds 3-5 with the same sign in all 130 deciles; seeds 3-5 lie within
  0.00025 of each other. On test the order is the same (0.8810, 0.8864; seeds 3-5 0.8835-0.8837).

## Literature
Searched 2026-12-10 (literature scout, fix workflow step 2): arXiv, the papers citing arxiv:1402.4735, the authors'
released repository and the pylearn2 versions of 2013-2015. 13 new cards, all `labmind lit verify` VERIFIED;
technique note `annealing-or-iterate-averaging-for-a-noisy-final-sgd-iterate`.
- No published reproduction of 0.885 with this protocol. arxiv:2002.07971 (a 10-hidden-layer DNN at 0.8342 on a
  1M-event subset after 1000 epochs, Sec. Ablation study) and arxiv:2110.01889 (a tuned MLP at 0.856 under 5-fold
  CV on 11M events, Table `tab:experiment_result`) train differently.
- Mechanism: the stationary scatter of SGD iterates grows with lr/(1-mu) and shrinks with the batch size
  (arxiv:1704.04289, Sec. Stochastic Gradient with Momentum; arxiv:1711.00489, noise scale). In LLM pre-training a
  cooldown beat SWA at a constant step (arxiv:2405.18392); in image classification and LSTM language modelling
  averaging matched or beat the annealed baseline (arxiv:1803.05407, arxiv:2411.18704, arxiv:1708.02182). The
  annealing gain depends on the problem: small and not significant on MRI, none on DLRM (arxiv:2310.07831, Table
  `tab:classical`). (Corrected
  2026-12-12: this said "where both were compared, a cooldown beat averaging"; the reference check of the technique
  note `annealing-or-iterate-averaging-for-a-noisy-final-sgd-iterate` found that only arxiv:2405.18392 says so.)
Phrasings used:
- the symptom: reproducing the Baldi, Sadowski & Whiteson 2014 HIGGS deep network (AUC 0.885); deep MLP on
  HIGGS (UCI), number of training epochs;
- the mechanism: the final iterate of SGD versus the averaged iterate; the SGD noise floor and its dependence on
  the learning rate; learning-rate annealing schedules and the training budget; the effective learning rate of
  momentum SGD, lr/(1−μ);
- other fields' names for it: Polyak-Ruppert averaging and stochastic approximation (statistics); stochastic
  weight averaging and exponential moving averages of weights; simulated annealing and cooling schedules;
- the stopping rule: early stopping on noisy validation curves (patience and smoothing);
- the L2 convention: coupled L2 versus weight decay.
Setting: tabular physics data (28 features, 10M events), tanh MLP 4×300, SGD with classical momentum, batch 100.

## Candidate fixes
Ranked 2026-12-10 (report section 2, Table 2):
1. **Train to the published length**: continue each E001 run from epoch 200 under the authors' 2014 rule (stop
   on the 200th MonitorBased stop signal on `valid_objective`), capped at 1000 epochs. Source: the protocol
   itself (card arxiv:1402.4735, Ambiguities 2, README l.10); mechanism support arxiv:2310.07831. Cost 158-800
   more epochs, 2.2-11 h per seed. **Tested in E002 (2026-12-11): effective, supported on validation (2 seeds),
   +0.0182 mean val AUC; becomes the protocol (`configs/baldi2014/dn_all_published.yaml`).** 693 / 685 more
   epochs, 13.8 h with the two seeds in parallel. **Confirmed by E003's pre-registered test evaluation (2026-12-12):
   five-seed test AUC 0.8836 ± 0.0019, within 0.004 of 0.885; I001 resolved.**
2. **Late-iterate averages (EMA, SWA)** logged during the same runs (arxiv:1803.05407, arxiv:2411.18704): almost
   free; a diagnostic of how much of the gap is iterate noise, a separate model rather than the reproduction.
   **Tested in E002 as a diagnostic:** a 1-epoch EMA was +0.0062 / +0.0070 above the live weights at epochs
   201-205 (about a third of the anneal's gain) and only +0.00004-0.00005 at the stop; no value as a separate
   model once the step has annealed.
3. **Cooldown** of the lr to zero over 20-50 epochs from epoch 200 (arxiv:2405.18392): 0.3-0.7 h per seed; a probe
   of the mechanism if the main test leaves a gap; departs from the published schedule. Not needed for the
   reproduction after E002; the one experiment that would separate the step's fall from the extra epochs (rigor
   review 2026-12-11), so a probe for a mechanism claim beyond "consistent with". Still untested after E003 (2026-12-12): the open
   mechanism question, no longer needed for the reproduction.
4. Grow the batch after epoch 200 (arxiv:1711.00489): set aside, changes the per-step lr decay of the protocol.
5. NT-ASGD, averaging from the first trigger (arxiv:1708.02182): set aside, departs from the protocol.
6. Decoupled weight decay (arxiv:1711.05101): set aside, the L2 convention already matches (cause 2).
7. Other stopping rules; ensembles: set aside (not the protocol; Table 1 reports single networks).

## Resolution
Resolved, 2026-12-12, under the pre-registered rule of E003 (rigor review 2026-12-12: accept with caveats). The
paper-protocol DN/complete, trained to the published length under the authors' 2014 stopping rule (843-893 epochs;
the authors' README states about 1000), reaches a five-seed mean test AUC of 0.8836 ± 0.0019 (SD over seeds;
run:baldi2014-dn-all-published/21642f2c1e-s1 to -s5, final weights: 0.8810, 0.8864, 0.8835, 0.8837, 0.8836). That
is 0.0014 below Table 1's 0.885 ± 0.002 (five initializations) and within the pre-registered tolerance of 0.004. It
is consistent with the published result (Welch t = −1.12, df = 7.98, p = 0.29, n = 5 against n = 5; difference
−0.0014, 95% CI [−0.0042, +0.0015]; the published SD is given to one significant figure) and equivalent within
±0.004 (90% CI [−0.00369, +0.00091]). The equivalence margin is narrow: the lower bound lies 0.0003 inside −0.004,
and would reach it if the published SD were 0.0025 instead of 0.002, or if the go/no-go selection bias (E003,
caveat 3) were 0.0003 or more. Seeds 3-5 alone, run after the decision that started E003, are within the tolerance
too (0.8836 ± 0.0001); the seed spread (SD 0.0019) is not distinguishable from the published 0.002 with 5 seeds.

Training to the published length closes the shortfall to within the pre-registered tolerance. On validation, five
seeds gained +0.0177 ± 0.0014 AUC over their own epoch-200 weights (paired t = 27.7, df 4, p = 1.0e-5). On test, the
shortfall against 0.885 went from −0.0196 (seeds 1-2 at epoch 200, E001) to −0.0014 (seeds 1-5 at the stop, E003);
for seeds 1-2 the two registered evaluations differ by +0.0176 / +0.0189 (descriptive, two seeds). Because the
learning rate decays with every step, the longer run also brings the step to its floor near epoch 541; the design
does not separate the step's fall from the extra epochs (a cooldown probe would).

The protocol for every later comparison is `configs/baldi2014/dn_all_published.yaml` (epochs 1-200 with
`configs/baldi2014/dn_all_200.yaml`, then the continuation). The final model's checkpoints are
`runs/baldi2014-dn-all-published/21642f2c1e-s1/checkpoints/last.pt` to `-s5` (the final weights at each seed's
2014-rule stop). The caveats that travel with the result (test history of 9 accesses, the selection bias, the seed
structure, shared evaluation noise, the scope) are listed in E003, Analysis. Before E003 the issue was mitigated on
validation (2026-12-11; E002, two seeds, val 0.8832 ± 0.0035). Report: `reports/I001-dn-complete-below-table-1/`.

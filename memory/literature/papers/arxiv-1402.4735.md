---
type: paper
id: arxiv:1402.4735
title: Searching for Exotic Particles in High-Energy Physics with Deep Learning
authors: [Pierre Baldi, Peter Sadowski, Daniel Whiteson]
year: 2014
venue: Nature Communications 5, 4308 (2014)
doi: 10.1038/ncomms5308
url: https://arxiv.org/abs/1402.4735v2
code: https://github.com/uci-igb/higgs-susy
datasets: [HIGGS (UCI), SUSY (UCI)]
tags: [hep, tabular, mlp, deep-learning, benchmark, reproduction-target]
relevance: high
status: read
ingested: '2026-12-09'
version: v2
categories: [hep-ph, hep-ex]
source_sha256: d66c0d9c1689dad5978b261a2d18559a22b850ec74eaf3f2a052490b04a4a3b8
benchmarks: [higgs_baldi2014, higgs_baldi2014_significance]
---

## TL;DR

> Abstract (verbatim): Collisions at high-energy particle colliders are a traditionally fruitful source of exotic particle discoveries. Finding these rare particles requires solving difficult signal-versus-background classification problems, hence machine learning approaches are often used. Standard approaches have relied on `shallow' machine learning models that have a limited capacity to learn complex non-linear functions of the inputs, and rely on a pain-staking search through manually constructed non-linear features. Progress on this problem has slowed, as a variety of techniques have shown equivalent performance. Recent advances in the field of deep learning make it possible to learn more complex functions and better discriminate between signal and background classes. Using benchmark datasets, we show that deep learning methods need no manually constructed inputs and yet improve the classification metric by as much as 8\% over the best current approaches. This demonstrates that deep learning approaches can improve the power of collider searches for exotic particles.

Deep tanh MLPs trained with SGD on 10M simulated events reach test AUC 0.885 (all 28 features) and 0.880
(only the 21 raw features), far above shallow networks (0.816 / 0.733) and BDTs. This is the
reproduction target of this project (Table 1 DN, complete features), and Supplementary Table 3's
0.893 (one more hidden layer) is the strongest number in the paper to beat.

## Claims
- **Deep networks learn what the hand-made features provide.** DN on low-level features 0.880 vs DN on
  all features 0.885 vs NN on low-level 0.733 (Table 1, `tab:auc`). "deep learning methods need no
  manually constructed inputs and yet improve the classification metric by as much as 8% over the best
  current approaches" (Abstract). *Shown* for these simulations.
- **Depth matters more than width.** Shallow networks plateau around 0.841 from 1,000 to 10,000 hidden
  units while DN 6 layers reaches 0.893 (Suppl. Table 3, `tab:auc_higgs_layers`); "these additional
  hidden units did very little to increase performance over a shallow network with only 30,001
  parameters" (Results, Analysis). *Shown*, single values without spread.
- **The tuning was limited.** "Due to computational costs, this optimization was not thorough"
  (Results, Deep Learning); depth 2-6, widths 100-500, lr 0.01/0.05, weight decay 0/1e-5, pre-training
  none/autoencoder (Suppl. Table 1). *Stated*; it suggests headroom for modern training methods.
- **Small AUC gains are large in discovery terms.** "small increases in AUC can represent significant
  enhancement in discovery significance" (Results, Performance): DN 5.0σ vs NN 3.7σ on all features
  (Table 1). *Shown*, but the significance definition is not given (see Ambiguities).
- Selected setting: "We selected a five-layer neural network with 300 hidden units in each layer, a
  learning rate of 0.05, and a weight decay coefficient of 1e-5. Pre-training, extra hidden units, and
  additional hidden layers significantly increased training time without noticeably increasing
  performance." (Results, Deep Learning).

## Methods and algorithms
Fully connected networks with tanh hidden units and a sigmoid output trained by mini-batch SGD with
classical momentum on cross-entropy plus an L2 weight penalty; per-batch exponential learning-rate decay;
momentum ramped per epoch; early stopping on the validation set; the final model is evaluated. The released
repository states that the published deep networks trained for about 1000 epochs (README.md l.10; see
Ambiguities 2), which takes the learning rate to its 1e-6 floor (reached near epoch 541).
Autoencoder pre-training and dropout (top hidden layer, p=0.5) were tried; dropout is reported only for
SUSY. Baselines: TMVA boosted decision trees and single-hidden-layer networks.

## Mathematical formulations
Not written as equations in the paper; from Methods and the released pylearn2 script:

- loss: $\mathcal{L} = \frac{1}{B}\sum_{i} \mathrm{BCE}(\sigma(f(x_i)), y_i) + 10^{-5} \sum_{\ell} \lVert W_\ell \rVert_2^2$ (weights only)
- learning rate after $t$ updates: $\eta_t = \max(0.05 \cdot 1.0000002^{-t},\ 10^{-6})$ (floor reached after about 54M updates, i.e. epoch ~541)
- momentum in epoch $e$ (0-based): $\mu_e = 0.9 + 0.09 \min(1, (e+1)/200)$ (pylearn2 `MomentumAdjustor` counts the pre-training monitor call)
- early stopping (pylearn2 `MonitorBased(prop_decrease=1e-5, N=10)`): reset a countdown of 10 whenever the
  monitored value drops below $(1-10^{-5})$ times its best; the criterion signals stop while the countdown is
  $\le 0$. The released script combines it as `Or([MonitorBased, EpochCounter(200)])`, and pylearn2's `Or`
  continues while **any** criterion says continue. With the pylearn2 of 2013-2014 (`any()` over a generator, and
  an `EpochCounter` that counts its own calls) training stops on the **200th epoch on which MonitorBased signals
  stop**. With pylearn2 from April 2015 on (commit ea94944), `EpochCounter` counts epochs from an offset that it
  sets on its own first call, which the lazy `Or` makes only at the first stop signal, so training stops at the
  first stop signal at least 200 epochs after the first trigger. No version stops it at the first trigger, and no version we read
  stops it at epoch 200 (Ambiguities 2).
- discovery significance: "100 signal events and 1000±50 background events" (Table 1 caption); formula unstated.

## Architecture
- DN ("five-layer"): 28 → 300 → 300 → 300 → 300 → 1, tanh, sigmoid output: **279,901 parameters**, the number
  quoted in Results/Analysis, and the released script has exactly 4 `Tanh` layers + `Sigmoid`.
  `configs/baldi2014/dn_all.yaml`.
- DN 6 layers (Suppl. Table 3): five hidden layers of 300; 370,201 parameters, computed for 28-300×5-1 (the table
  gives no parameter counts). `dn6_all.yaml`.
- NN (Table 1): one hidden layer of 300 (9,001 parameters), "trained with the same hyper-parameters and the
  same number of units per hidden layer" (Results, Deep Learning). `nn_*.yaml`.

## Training protocol and hyperparameters
| item | value | status |
|---|---|---|
| data | HIGGS, 11M MC events (Results, Benchmark Case for Higgs Bosons), 21 low-level + 7 high-level features, 53% signal (Methods, Datasets) | stated |
| splits | first 10M train, next 500k validation, next 500k test | row ranges and the 10M training size from released `physics.py` l.44-62; validation and test sizes stated (Methods: "validation set (500,000 examples)"; Results, Performance: "tested on 500,000") |
| preprocessing | signed features standardized, strictly positive ones scaled to mean 1, "over the entire train/test set" (Datasets) | stated; already applied in the UCI file (our manifest: mean 0 / std 1 and mean ≈ 1); the released `physics.py` defines `standardize` (l.104-121) but `__init__` never calls it, so the released code reads `HIGGS.csv` as is |
| data file | released `physics.py` reads `HIGGS.csv` with `np.loadtxt` (higgs-susy `physics.py` l.31, l.36); as first committed (f9883ac, 2014-05-11) it loaded `HIGGS.pkl` with pickle, replaced two days later by commit 5fb79f1 "Fixed bugs in physics dataset" | stated (commit history); the pickle the authors trained on is not released, so its row order and any preprocessing are unknown |
| tuning subset | "2.6 million training examples and 100,000 validation examples" (Results); the released template's commented-out line takes training rows 0-2,600,000 ("Smaller set for choosing hyperparameters", higgs-susy `higgs/analysis/template.py` l.57) | training rows stated in code; which 100k validation rows is unknown |
| init | N(0, 0.1) first layer, N(0, 0.05) hidden, N(0, 0.001) output, the second argument a standard deviation (Methods: "standard deviation 0.1 in the first layer, 0.001 in the output layer, and 0.05 all other hidden layers") | stated; zero biases from the pylearn2 default: `Linear.__init__(..., init_bias = 0., ...)` and `self.b = sharedX( np.zeros((self.dim,)) + init_bias, ...)` (`models/mlp.py` l.1479, l.1523 at 06583b5), inherited by `Tanh(Linear)` and `Sigmoid(Linear)` (l.1843, l.1862); the released script passes no `init_bias` (l.35-57). The released 4-layer scripts use these values (l.35-57); the analysis template instead uses 1/√width for hidden layers (template l.64, l.69) |
| batch | 100 | stated (Methods, Neural Network Training) |
| optimizer | SGD, lr 0.05, momentum 0.9 → 0.99 linearly over 200 epochs | stated (lr: Results, Deep Learning; momentum: Methods, Neural Network Training). Form and timing stated in the pylearn2 source at 06583b5 (2014-02-07): the released script's deprecated `init_momentum=.9` (script l.62) becomes `learning_rule.Momentum` (`training_algorithms/sgd.py` l.160-166), whose update is "inc := momentum * inc - learning_rate * d cost / d param; param := param + inc" (`learning_rule.py` l.78-80, code l.120-124), so the learning rate multiplies each gradient as it enters the velocity. `sgd.MomentumAdjustor` (script l.91-95) wraps `learning_rule.MomentumAdjustor` (`sgd.py` l.27, l.783-791), which increments its counter at every monitor call and sets momentum = init·(1−α) + α·final with α = count/200 clipped to [0, 1] (`learning_rule.py` l.154-188). The monitor also runs once before the first epoch (`train.py` l.164, l.177, l.193-207), so epoch e (1-based) trains at 0.9 + 0.09·min(e, 200)/200 and every epoch from 200 on at 0.99. The December 2013 version f9e5c58 has the same interface and docstring (`sgd.py` l.111-112, l.120-126, l.724-733) |
| lr decay | ×1/1.0000002 per batch, floor 1e-6 | stated (Methods, Neural Network Training); pylearn2 `ExponentialDecay` at 06583b5: "The learning rate at step t is given by init_learning_rate / (decay_factor ** t)", clipped at `min_lr` (`sgd.py` l.685-731), called after every minibatch update (`sgd.py` l.398-410); the value is cast to floatX (l.730) |
| weight decay | 1e-5·ΣW² on each of the 5 weight matrices, output layer included (script l.75-81), added to the mean cross-entropy (`SumOfCosts`) | coefficient stated (Results, Deep Learning); form stated in the pylearn2 source at 06583b5: `WeightDecay` docstring "coeff * sum(sqr(weights))" (`costs/mlp/__init__.py` l.36), `Linear.get_weight_decay` returns `coeff * T.sqr(W).sum()` (`models/mlp.py` l.1651-1658); the Sigmoid cost is the "mean across units, mean across batch of KL divergence" (`models/mlp.py` l.1954). Coupled L2, as in our implementation |
| stopping | paper: "Training ended when the momentum had reached its maximum value and the minimum error on the validation set (500,000 examples) had not decreased by more than a factor of 0.00001 over 10 epochs. This early stopping prevented overfitting and resulted in each neural network being trained for 200-1000 epochs." (Methods, Neural Network Training). Repository: "Note: Due to an old bug in the Pylearn2 termination_criteria module, the deep models were trained for ~1000 epochs. The models here may terminate training after only ~200 epochs, in which case the termination criteria should be changed to train for the full 1000 epochs to get the same results in the paper." (higgs-susy `README.md` l.10, added 2015-02-18 in commit 90e3ce8). Released script: `Or(MonitorBased(valid_objective, 1e-5, N=10), EpochCounter(200))` (l.67-74) | stated: the published deep networks trained about 1000 epochs. The script is consistent with this under the pylearn2 of 2013-2014, where it stops on the 200th MonitorBased stop signal, never at ≤ 200 epochs (Ambiguities 2) |
| monitored quantity | text: "error on the validation set"; released scripts: `valid_objective`, cross-entropy plus weight penalty (l.69); the released analysis template monitors `valid_y_kl`, cross-entropy alone (template l.104) | stated in code; which channel the published runs used is unknown |
| data order | pylearn2 SGD defaults `train_iteration_mode='shuffled_sequential'` and `seed=[2012, 10, 5]` (`training_algorithms/sgd.py` l.58, l.184-188 at 06583b5); the iterator is rebuilt every epoch from the algorithm's RNG (l.372, l.392-395); `physics.py` shuffles rows only when given a `seed` (l.88-94), which the scripts do not pass | stated in code; a new permutation each epoch is inferred from the per-epoch iterator |
| seeds | "Each neural network was trained five times with different random initializations" (Table 1). The released 4-layer scripts set no seed (`#seed = 42` commented out, l.21; `MLP` built without `seed`, l.35-57), so the unmodified script initializes identically on every run; `higgs/readme.txt` l.7-8: "To change the random seed that is used to initialize the NN parameters, change the seed value in the script." | stated; with no seed, pylearn2 falls back to a fixed one (`models/mlp.py` l.284-285 at 06583b5: `if seed is None: seed = [2013, 1, 4]`), so the published runs did not use the scripts unchanged; whether they used edited copies or other code (the analysis template takes a seed, `higgs/analysis/template.py` l.31-33) is unknown |
| evaluation | the model saved at the end of training, on the 500k test events. The script writes one pkl every 100 epochs and at the end (l.98-103; pylearn2 `train.py` l.178-179, l.189-191 at 06583b5); `MonitorBasedSaveBest` is commented out (l.90). `computeauc.py` loads that pkl (l.31), predicts the test split (l.43, l.47) and computes `pyroc.ROCData(zip(dataset.y, Yhat)).auc()` (l.50): a trapezoidal ROC area with tied scores grouped (PyROC b3d180d, `pyroc.py` l.161-225) | stated in code; the test set is also monitored every epoch (l.63-66) and `computeauc.py` prints its last `test_y_kl` (l.51), but no released code selects on it |
| compute | 16 Xeon cores, Tesla C2070, 64 GB; Theano + Pylearn2 (Methods, Computation) | stated |

## Published results
All in `benchmarks/higgs_baldi2014.yaml` (AUC) and `benchmarks/higgs_baldi2014_significance.yaml` (σ).
Table 1 (`tab:auc`), test AUC, mean (std) over 5 initializations:

| | low (21) | high (7) | complete (28) |
|---|---|---|---|
| BDT | 0.73 (0.01) | 0.78 (0.01) | 0.81 (0.01) |
| NN | 0.733 (0.007) | 0.777 (0.001) | 0.816 (0.004) |
| DN | 0.880 (0.001) | 0.800 (<0.001) | **0.885 (0.002)** |
| NN significance | 2.5σ | 3.1σ | 3.7σ |
| DN significance | 4.9σ | 3.6σ | 5.0σ |

Suppl. Table 3 (`tab:auc_higgs_layers`), complete features: NN 1000/2000/10000 hidden 0.841/0.842/0.841;
DN 3/4/5/6 layers 0.850/0.872/0.885/**0.893** (low-level: DN 6 layers 0.888).

## Ambiguities and reproduction notes
1. **Layer count.** "five-layer" = 4 hidden layers. *Revised 2026-12-10 (second rigor review):* the reading rests on
   the released code and the paper's wording, not on the parameter count alone. The released deep HIGGS scripts
   (`higgs/layers4_*`) have four 300-unit `Tanh` layers plus a `Sigmoid` (l.35-57), five pylearn2 layers, and
   `higgs/readme.txt` l.1-2 says "The filename describes the network to train, including: 1) The number of hidden
   layers". The paper says "five-layer neural network with 300 hidden units in each layer" (Results, Deep
   Learning). Its 279,901 parameters for "the largest deep network" (Results, Analysis) match 28-300x4-1 exactly,
   but "largest" cannot be literal: Suppl. Table 3's "DN 6 layers" (5 hidden, 370,201 parameters) is larger.
2. **Stopping rule and training length.** *Corrected 2026-12-10 from the released repository and the pylearn2
   source (stored under `literature_src/higgs-susy/`, provenance and sha256 in its `retrieval.json`; repository
   files at commit eb79c54). The earlier reading of the released script as "at most 200 epochs" was wrong.*
   - Paper (Methods, Neural Network Training): "Training ended when the momentum had reached its maximum value and
     the minimum error on the validation set (500,000 examples) had not decreased by more than a factor of 0.00001
     over 10 epochs. This early stopping prevented overfitting and resulted in each neural network being trained
     for 200-1000 epochs."
   - Repository (`README.md` l.10, added 2015-02-18 in commit 90e3ce8 by the second author): "Note: Due to an old
     bug in the Pylearn2 termination_criteria module, the deep models were trained for ~1000 epochs. The models
     here may terminate training after only ~200 epochs, in which case the termination criteria should be changed
     to train for the full 1000 epochs to get the same results in the paper." **The published deep networks
     trained for about 1000 epochs**, five times as long as E001's runs.
   - The released script (`higgs/layers4_width300_lr005_m200_wd000001_all.py` l.67-74) uses
     `Or(criteria=[MonitorBased(channel_name="valid_objective", prop_decrease=0.00001, N=10), EpochCounter(max_epochs=200)])`.
     In pylearn2, `Or` is a disjunction of *continue* signals: "Optimization continues if any of the constituent
     criteria return `True`", implemented as `return any(criterion.continue_learning(model) for criterion in
     self._criteria)` (`termination_criteria/__init__.py` at f9e5c58, 2013-12-10: l.254-255, l.272-273; at 06583b5,
     2014-02-07: l.263-264, l.277-278; at f473497, 2014-05-20, the release month: l.277-278, l.294-295).
     `EpochCounter` counted its own calls, `self._epochs_done += 1; return self._epochs_done < self._max_epochs`
     (f9e5c58 l.211-212; 06583b5 l.229-230; f473497 l.242-243). Because `any()` over a generator is lazy,
     `EpochCounter` (listed second) is called, and counts, only on epochs where `MonitorBased` signals stop. The
     script therefore stopped on the **200th epoch with a MonitorBased stop signal**, counted across countdown
     resets: never before epoch 200, and much later when the validation objective keeps improving.
   - *Corrected 2026-12-10 (third reference check; verified by the coordinator and the literature scout in the
     stored source):* pylearn2 changed `EpochCounter` twice in April 2015, both after the README note of 2015-02-18.
     Commit 30b1634 ("EpochCounter bugfix", committed 2015-04-13) still counted calls (`old_epochs_done <
     self._max_epochs`, i.e. a stop on the 201st call; diff in `_pylearn2/commits/commit_30b16344b522.json`).
     Commit ea94944 (authored 2015-04-20, committed 2015-04-27) compares epochs seen with an offset:
     `current_epoch = model.monitor.get_epochs_seen() - self._epochs_offset; return current_epoch < self._max_epochs`
     (af81e5c l.232-233). The offset is set to `model.monitor.get_epochs_seen()` by `initialize` (l.221-225;
     `new_epochs=True` by default, l.217), which runs lazily on the criterion's own first `continue_learning` call
     (l.228-230). Nothing else calls `initialize`: `train.py`, `training_algorithms/sgd.py` (which only delegates to
     the criterion, l.482-485) and `training_algorithms/training_algorithm.py` at af81e5c contain no such call. `Or`
     is still a lazy `any()` (af81e5c l.283-285). The check that af81e5c's `train.py` makes before the first epoch
     (l.203-208) is answered by `MonitorBased` alone, whose countdown starts at N and is reset by the first value
     (l.64-65, l.97-108). So `EpochCounter` is first called, and sets its offset, at the first MonitorBased stop
     signal. From April 2015 on, the script therefore stops at the first stop signal at least 200 epochs after the
     first trigger. The January 2013 version (06dbf7e) also counts calls under a lazy `any()` (l.163-167,
     l.205-206), and the file's history has no commit between 06dbf7e and f9e5c58
     (`_pylearn2/commits/termination_criteria_history.json`). **No pylearn2 version stops this script at the first
     trigger** (`EpochCounter(200)` says continue on its first call under any counting rule), **and no version we
     read stops it at epoch 200.** The four commits to the module from August to November 2014 were read later on
     2026-12-10 (diffs stored under `_pylearn2/commits/`, fetched by the reference checker): 6e5702ae and 48a0b2c9
     ("Fix for #1078", 2014-08-22/23) stop on the 201st stop signal, 4a0ff0e5 ("Revert 6e5720", 2014-09-25)
     reverts them, and 12bc23f1 (2014-11-25) only removes the deprecated `__call__`; all keep call counting under
     the lazy `Or`. The 30b16344 diff shows that the code just before April 2015 still counted calls. The README note predates both 2015 changes, so its "~200 epochs" describes neither;
     the note does not say which behaviour it refers to.
   - Replay on E001's logged validation objective (literature scout, 2026-12-10;
     `runs/baldi2014-dn-all-200/e5ba492053-s{1,2}/metrics.jsonl`, `objective` of the `val` records): the first
     MonitorBased stop signal comes at epochs 67 and 92, and only 30 and 42 stop signals have occurred by epoch 200.
     Under the 2013-2014 semantics neither run could have stopped before epoch 370 (s1) or 358 (s2), even if every
     later epoch signalled stop. Under the semantics from April 2015 on (ea94944), neither could have stopped before
     epoch 267 (s1) or 292 (s2), 200 epochs after the first trigger; the interim 30b1634 would give 371 and 359.
     `analysis/e001_curves.py` computes the 2014 and April-2015 bounds (l.73-83).
   - Configured readings: `dn_all.yaml` (paper text), `dn_all_released.yaml` (stops at the first trigger or at 200
     epochs, which matches no pylearn2 version) and `dn_all_200.yaml` (exactly 200 epochs, keeping the weights at
     the first trigger as `es_trigger`). None trains as long as the published deep networks.
   - The monitored channel, `valid_objective`, is validation cross-entropy plus the weight-decay term; the released
     analysis template monitors `valid_y_kl`, the cross-entropy alone (`higgs/analysis/template.py` l.102-109, channel
     at l.104), with the same `Or(MonitorBased(N=10), EpochCounter(max_epochs=momentum_saturate))` structure.

   *E001 (q003, 2026-12-10), corrected 2026-12-10:* E001's `es_trigger` checkpoint (epochs 67 and 92) is the
   **first MonitorBased trigger**, not the released script's stopping point. The first trigger comes early because
   of noise in the validation loss, not a growing penalty: the penalty rose only during the first 16-22 epochs (to
   0.0198 and 0.0210), then fell to 0.0167 and 0.0174 and ended at 0.0178 and 0.0190 (in run:calibrate/3ec2472cc5-s1
   it had risen 0.0153 → 0.0173 → 0.0181 over epochs 1-3). On the validation loss alone the first trigger comes at
   epochs 53 and 92. Our runs fall short of Table 1: test AUC 0.856 at the first trigger and 0.865 at 200 epochs,
   against 0.885 (I001-dn-complete-below-table-1); neither matches the published training length. As implemented,
   `dn_all.yaml` would also stop at exactly epoch 200, because its countdown runs from epoch 1 (lesson
   `deferred-early-stopping-countdown-stops-at-min-epochs`).
3. **"additional hidden layers ... without noticeably increasing performance"** vs Suppl. Table 3, where 6 layers
   gives 0.893 > 0.885. Perhaps judged on the 2.6M tuning subset; Suppl. Table 3 gives no spread or run count
   (mean or best of 5 unknown).
4. **Discovery significance** formula and threshold are not given. Ours: Asimov Z with 5% relative background
   uncertainty at the best threshold keeping ≥ 100 simulated background events. It is more optimistic than the
   paper's: 4.86σ at val AUC 0.837 (run:calibrate/3ec2472cc5-s1) vs the paper's 3.7σ at 0.816 (NN) and 5.0σ at
   0.885 (DN); absolute ±50, no-uncertainty and s/√(b+σ_b²) variants do not reproduce both points either.
   Do not compare σ values until the definition is reconstructed.
5. **Tuning subset** "2.6 million training examples and 100,000 validation examples": the paper does not say which
   rows. The released template's commented-out line uses training rows 0-2,600,000 ("Smaller set for choosing
   hyperparameters", `higgs/analysis/template.py` l.57), as `configs/screen/` does; the 100k validation rows do not
   appear in the code (the template monitors the full validation split, l.59).
6. **Momentum form.** pylearn2's velocity includes the learning rate, PyTorch applies it to the buffer: identical
   at constant lr, negligible with a 2e-7 per-step decay. Source, pylearn2 06583b5 `training_algorithms/
   learning_rule.py`: docstring "inc := momentum * inc - learning_rate * d cost / d param; param := param + inc"
   (l.78-80) and code `updated_inc = self.momentum * inc - learning_rate * lr_scalers.get(param, 1.) * grad`,
   `updates[param] = param + updated_inc` (l.120-124). Writing pylearn2's velocity as −lr_t·b_t gives
   b_t = μ·(lr_{t−1}/lr_t)·b_{t−1} + g_t: an effective momentum of μ·1.0000002 before the lr floor and exactly μ
   after it (algebra), a negligible difference. The per-epoch momentum update is `MomentumAdjustor.on_monitor`
   (same file, l.154-188), which counts monitor calls, including the one before training (`train.py` l.164);
   `src/higgs/schedules.py` l.8-10 describes the same timing.
7. Preprocessing statistics used train+test events: negligible leakage at 11M events; inherited from the UCI file.
8. **The data file of the published runs is unknown.** `physics.py` as first committed (f9883ac, 2014-05-11) loaded
   `HIGGS.pkl` with `pkl.load`; commit 5fb79f1 ("Fixed bugs in physics dataset", 2014-05-13) switched it to
   `np.loadtxt` on `HIGGS.csv` (`_github_api/commit_5fb79f1fcf5d.json`). The pickle is not released, so whether its
   rows and order equal the UCI CSV is unknown; the split boundaries in the code are the same either way. It
   matters only if its content or preprocessing differs from the UCI CSV; this commit came after the paper.
9. **The released scripts are not the exact published runs.** They set no seed (Training protocol table, "seeds"),
   the first committed `physics.py` could not have run as written (`'$s/HIGGS.pkl' % path` raises a TypeError), and
   the README says that if training ends after about 200 epochs "the termination criteria should be changed to
   train for the full 1000 epochs". Theano and pylearn2 versions are not recorded. Numerical precision (checked
   2026-12-12): the paper states none; Methods, Computation (source l.532) names only the GPU-accelerated Theano and
   Pylearn2 libraries on an NVIDIA Tesla C2070. The released `physics.py` loads the data as float32 (l.36
   `np.loadtxt(inputfile, dtype='f4', ...)`, l.39-40 `np.array(..., dtype='float32')`), and no released file sets
   Theano's floatX or a `.theanorc`, so the precision of the training arithmetic is unknown.
10. **One outside replication report (not a paper).** Issue 5 of the released repository (2016-08-04, account since
    deleted, no reply): "I have tried to replicate the results of the paper using 32 bit floats and the best I got
    was 0.845 ROC AUC." Its training length and protocol are unknown (`_github_api/issues.json`). No published
    reproduction of 0.885 with this protocol was found (I001 literature search, 2026-12-10).

## Ideas to test
- **Reproduce first** (DN complete, released stopping rule, ≥ 2 seeds): expect 0.885 ± 0.002; ~3.5 h per seed on an M5.
  Result, E001: not reproduced. Test AUC was 0.8563 ± 0.0021 at the first MonitorBased trigger (`es_trigger`,
  which E001 called the released rule) and 0.8654 ± 0.0029 with 200 epochs (2 seeds, 2.75 h each);
  I001-dn-complete-below-table-1 tracks the gap. Reproduced by E003 (2026-12-12, below): I001 resolved.
- **Train to the published length** (corrected reading, Ambiguities 2): the published deep networks trained about
  1000 epochs (README l.10), E001's 200. Continue the schedule past epoch 200 (μ = 0.99, per-step lr decay to the
  1e-6 floor near epoch 541) under the 2013-2014 pylearn2 rule (stop on the 200th MonitorBased stop signal) or a
  fixed 1000-epoch budget, logging val AUC per epoch. From the epoch-200 state at 50 s per epoch: at least 170 / 158
  more epochs (2.4 / 2.2 h per seed) before the 2014 rule could fire, 800 epochs (11.1 h per seed) for 1000 epochs;
  13.9 h per seed from scratch. Result, E002 (2026-12-11, validation, 2 seeds): the 2014 rule stopped at epochs
  893 / 885 with val AUC 0.8807 / 0.8857 (mean 0.8832 ± 0.0035), +0.0176 / +0.0189 over epoch 200; under the
  April-2015 semantics the script would have stopped at 345 / 339 (mean 0.8797). Result, E003 (2026-12-12, I001's
  final model, five seeds, stops at epochs 843-893): val 0.8831 ± 0.0018; pre-registered test AUC 0.8836 ± 0.0019,
  0.0014 below Table 1's 0.885 ± 0.002, consistent with it (Welch t −1.12, df 7.98, p = 0.29; 95% CI [−0.0042,
  +0.0015]) and equivalent within ±0.004 (90% CI [−0.00369, +0.00091], a narrow margin). Under the April-2015
  semantics the five seeds would have stopped at epochs 337-448 (val 0.8806 ± 0.0020).
- **DN 6 layers** (5 hidden): the paper's own 0.893; about 1.3× the DN cost.
- **Modern training**: AdamW, cosine schedule, batch ≥ 1024 (6× higher throughput on the M5 GPU), 30-60 epochs:
  could match or beat the DN at a fraction of the cost; then widen and deepen (512+, 5-8 layers, SiLU, normalization,
  residuals). Result, q006 (E006-E010, 2026-12-13, validation, 2 seeds per arm, final weights): not matched. Best arm
  5x512 SiLU at lr 4e-3, 0.8712 ± 0.0002 against E003's 0.8831 ± 0.0018; every arm peaked at 0.8705-0.8724 after
  0.16-0.58 active hours, then memorized the training rows (BCE of the final weights on 500k training rows 0.048-0.41
  below validation, the DN's 0.005); 120 epochs and 5x1024 lowered the final AUC, and 8x512 without normalization
  collapsed to a constant output. Regularization, and normalization for depth, come before widening and deepening.
- **Regularization on HIGGS**: dropout helped SUSY by +0.003-0.004 AUC (Table 2) but was not reported for HIGGS.
  The modern recipe overfits at 10M rows (E006, 2026-12-13), so dropout becomes a candidate for it; the paper's SGD
  DN does not overfit (training-validation BCE gap 0.005 at fixed weights, E006).
- **Seed ensembles**: averaging several runs' scores is cheap once the runs exist (`labmind ensemble`). Two seeds
  of the modern lr 4e-3 arm: +0.0064 val AUC over the better seed, against +0.0006 to +0.0022 for pairs of DN seeds
  (E006, exploratory; `analysis/q006_val_slices.py`, section 4).
- **Follow-up literature**: forward citations (`labmind lit citations 1402.4735 --query "HIGGS dataset AUC"`)
  for later results on the same benchmark and protocol.

## Citation

```bibtex
@article{Baldi2014Searching,
  title = {Searching for Exotic Particles in High-Energy Physics with Deep Learning},
  author = {Pierre Baldi and Peter Sadowski and Daniel Whiteson},
  year = {2014},
  eprint = {1402.4735},
  archivePrefix = {arXiv},
  primaryClass = {hep-ph},
  doi = {10.1038/ncomms5308},
  journal = {Nature Communications},
  volume = {5},
  pages = {4308}
}
```

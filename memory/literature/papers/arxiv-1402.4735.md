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
momentum ramped per epoch; early stopping on the validation set; the final model is evaluated.
Autoencoder pre-training and dropout (top hidden layer, p=0.5) were tried; dropout is reported only for
SUSY. Baselines: TMVA boosted decision trees and single-hidden-layer networks.

## Mathematical formulations
Not written as equations in the paper; from Methods and the released pylearn2 script:

- loss: $\mathcal{L} = \frac{1}{B}\sum_{i} \mathrm{BCE}(\sigma(f(x_i)), y_i) + 10^{-5} \sum_{\ell} \lVert W_\ell \rVert_2^2$ (weights only)
- learning rate after $t$ updates: $\eta_t = \max(0.05 \cdot 1.0000002^{-t},\ 10^{-6})$ (floor reached after about 54M updates, i.e. epoch ~541)
- momentum in epoch $e$ (0-based): $\mu_e = 0.9 + 0.09 \min(1, (e+1)/200)$ (pylearn2 `MomentumAdjustor` counts the pre-training monitor call)
- early stopping (pylearn2 `MonitorBased(prop_decrease=1e-5, N=10)`): reset a countdown of 10 whenever the
  monitored value drops below $(1-10^{-5})$ times its best; stop when the countdown reaches 0.
- discovery significance: "100 signal events and 1000±50 background events" (Table 1 caption); formula unstated.

## Architecture
- DN ("five-layer"): 28 → 300 → 300 → 300 → 300 → 1, tanh, sigmoid output: **279,901 parameters**, the number
  quoted in Results/Analysis, and the released script has exactly 4 `Tanh` layers + `Sigmoid`.
  `configs/baldi2014/dn_all.yaml`.
- DN 6 layers: five hidden layers of 300, 370,201 parameters (Suppl. Table 3). `dn6_all.yaml`.
- NN (Table 1): one hidden layer of 300 (9,001 parameters), "trained with the same hyper-parameters and the
  same number of units per hidden layer" (Results, Deep Learning). `nn_*.yaml`.

## Training protocol and hyperparameters
| item | value | status |
|---|---|---|
| data | HIGGS, 11M MC events, 21 low-level + 7 high-level features, 53% signal (Methods, Datasets) | stated |
| splits | first 10M train, next 500k validation, next 500k test | rows from released `physics.py`; sizes stated |
| preprocessing | signed features standardized, strictly positive ones scaled to mean 1, "over the entire train/test set" (Datasets) | stated; already applied in the UCI file (our manifest: mean 0 / std 1 and mean ≈ 1) |
| init | N(0, 0.1) first layer, N(0, 0.05) hidden, N(0, 0.001) output (Methods) | stated; zero biases inferred (pylearn2 default) |
| batch | 100 | stated |
| optimizer | SGD, lr 0.05, momentum 0.9 → 0.99 linearly over 200 epochs | stated; per-epoch update and off-by-one inferred from code |
| lr decay | ×1/1.0000002 per batch, floor 1e-6 | stated |
| weight decay | 1e-5 | stated; form `coeff·ΣW²` on weights only inferred from `WeightDecay` in the released script |
| stopping | text: after momentum saturates, stop when validation error has not decreased by a factor 1e-5 over 10 epochs; 200-1000 epochs | stated, but the released code differs (see Ambiguities) |
| monitored quantity | text: "error on the validation set"; code: `valid_objective` (cost incl. weight penalty) | inferred from code |
| data order | pylearn2 SGD default iteration (shuffled per epoch with a fixed RNG) | unknown, likely |
| seeds | "Each neural network was trained five times with different random initializations" (Table 1) | stated |
| evaluation | final model on the 500k test events; AUC via `pyroc` (`computeauc.py`) | inferred from code |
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
1. **Layer count.** "five-layer" = 4 hidden layers; settled by the 279,901-parameter count and the released script.
2. **Stopping rule.** The text requires momentum saturation first (≥ 200 epochs; "200-1000 epochs"); the released
   script uses `Or(MonitorBased(N=10, prop_decrease=1e-5), EpochCounter(200))`, i.e. **at most** 200 epochs.
   Both are configured: `dn_all.yaml` (text) and `dn_all_released.yaml` (code). The monitored channel,
   `valid_objective`, is validation cross-entropy **plus the weight-decay term**, which grows as the weights do:
   in run:calibrate/3ec2472cc5-s1 the penalty rose 0.0153 → 0.0173 → 0.0181 over epochs 1-3 and at epoch 3 the
   objective rose (0.51496 → 0.51514) while the validation loss still fell (0.49767 → 0.49704). With N=10 the
   released rule may therefore stop long before 200 epochs. `dn_all_200.yaml` trains exactly 200 epochs and
   records where the released rule would have stopped (with its weights), so one run answers both rules (q003).
3. **"additional hidden layers ... without noticeably increasing performance"** vs Suppl. Table 3, where 6 layers
   gives 0.893 > 0.885. Perhaps judged on the 2.6M tuning subset; Suppl. Table 3 gives no spread or run count
   (mean or best of 5 unknown).
4. **Discovery significance** formula and threshold are not given. Ours: Asimov Z with 5% relative background
   uncertainty at the best threshold keeping ≥ 100 simulated background events. It is more optimistic than the
   paper's: 4.86σ at val AUC 0.837 (run:calibrate/3ec2472cc5-s1) vs the paper's 3.7σ at 0.816 (NN) and 5.0σ at
   0.885 (DN); absolute ±50, no-uncertainty and s/√(b+σ_b²) variants do not reproduce both points either.
   Do not compare σ values until the definition is reconstructed.
5. **Tuning subset** "2.6 million training examples and 100,000 validation examples": which rows is unstated;
   `configs/screen/` uses the first 2.6M training rows and the full validation split.
6. **Momentum form.** pylearn2's velocity includes the learning rate, PyTorch applies it to the buffer: identical
   at constant lr, negligible with a 2e-7 per-step decay.
7. Preprocessing statistics used train+test events: negligible leakage at 11M events; inherited from the UCI file.

## Ideas to test
- **Reproduce first** (DN complete, released stopping rule, ≥ 2 seeds): expect 0.885 ± 0.002; ~3.5 h per seed on an M5.
- **DN 6 layers** (5 hidden): the paper's own 0.893; about 1.3× the DN cost.
- **Modern training**: AdamW, cosine schedule, batch ≥ 1024 (6× higher throughput on the M5 GPU), 30-60 epochs:
  could match or beat the DN at a fraction of the cost; then widen and deepen (512+, 5-8 layers, SiLU, normalization,
  residuals).
- **Regularization on HIGGS**: dropout helped SUSY by +0.003-0.004 AUC (Table 2) but was not reported for HIGGS.
- **Seed ensembles**: averaging several runs' scores is cheap once the runs exist (`labmind ensemble`).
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

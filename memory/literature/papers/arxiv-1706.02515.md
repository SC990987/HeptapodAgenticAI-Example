---
type: paper
id: arxiv:1706.02515
title: Self-Normalizing Neural Networks
authors: [Günter Klambauer, Thomas Unterthiner, Andreas Mayr, Sepp Hochreiter]
year: 2017
venue: Advances in Neural Information Processing Systems 30 (NIPS 2017)
doi: null
url: https://arxiv.org/abs/1706.02515v5
code: null
datasets: [121 UCI classification datasets (incl. MiniBooNE), Tox21, HTRU2]
tags: [selu, self-normalizing, tabular, uci, normalization, dropout, deep-fnn]
relevance: medium
status: read
ingested: '2026-12-15'
version: v5
categories: [cs.LG, stat.ML]
source_sha256: 7e78d81c5b93adfeb1ccd2c3b0d2fe0bacc1d1d2bd7673d274714a6ff032feba
bibtex_source: manual
---

## TL;DR


> Abstract (verbatim): Deep Learning has revolutionized vision via convolutional neural networks (CNNs) and natural language processing via recurrent neural networks (RNNs). However, success stories of Deep Learning with standard feed-forward neural networks (FNNs) are rare. FNNs that perform well are typically shallow and, therefore cannot exploit many levels of abstract representations. We introduce self-normalizing neural networks (SNNs) to enable high-level abstract representations. While batch normalization requires explicit normalization, neuron activations of SNNs automatically converge towards zero mean and unit variance. The activation function of SNNs are "scaled exponential linear units" (SELUs), which induce self-normalizing properties. Using the Banach fixed-point theorem, we prove that activations close to zero mean and unit variance that are propagated through many network layers will converge towards zero mean and unit variance -- even under the presence of noise and perturbations. This convergence property of SNNs allows to (1) train deep networks with many layers, (2) employ strong regularization, and (3) to make learning highly robust. Furthermore, for activations not close to unit variance, we prove an upper and lower bound on the variance, thus, vanishing and exploding gradients are impossible. We compared SNNs on (a) 121 tasks from the UCI machine learning repository, on (b) drug discovery benchmarks, and on (c) astronomy tasks with standard FNNs and other machine learning methods such as random forests and support vector machines. SNNs significantly outperformed all competing FNN methods at 121 UCI tasks, outperformed all competing methods at the Tox21 dataset, and set a new record at an astronomy data set. The winning SNN architectures are often very deep. Implementations are available at: github.com/bioinf-jku/SNNs.

Summary: read "Normalization and SNNs" (l.432-545), "Constructing Self-Normalizing Neural Networks" (l.545-589),
"Initialization" and "New Dropout Technique" (l.858-911), the experiments on 121 UCI datasets (l.924-1157) and their
hyperparameter appendix (l.7368-7570). SELU, lambda (e^x alpha - alpha) for x <= 0 and lambda x otherwise with
alpha 1.6733 and lambda 1.0507, with N(0, 1/n) weights, pulls each layer's activations toward zero mean and unit
variance without normalization layers; alpha-dropout replaces dropout. On 121 UCI tabular tasks, tuned SNNs rank best
among seven FNN families and select deeper networks (10.8 layers on average). For I003 it is a tabular, no-normalization
way to keep pre-activations centred, but SELU also has a flat negative region and its guarantees assume normalized
weights, which large AdamW steps can break.

## Claims

- **Normalization layers are perturbed in FNNs** (Sec. "Normalization and SNNs", l.403-415): "training with
  normalization techniques is perturbed by stochastic gradient descent (SGD), stochastic regularization (like dropout),
  and the estimation of the normalization parameters. ... FNNs trained with normalization techniques suffer from these
  perturbations and have high variance in the training error ... Furthermore, strong regularization, such as dropout,
  is not possible as it would further increase the variance which in turn would lead to divergence of  the learning
  process." Shown in Fig. `fig:perturb` (training error curves); stated as the authors' belief about why FNNs lag.
- **Requirements on the activation** (Sec. "Constructing SNNs", l.564-572): "SNNs cannot be derived with (scaled)
  rectified linear units (ReLUs), sigmoid units, $\tanh$ units, and leaky ReLUs." The activation needs "(1) negative
  and positive values for controlling the mean, (2) saturation regions (derivatives approaching zero) to dampen the
  variance if it is too large in the lower layer, (3) a slope larger than one to increase the variance".
- **Initialization** (Sec. "Initialization", l.865-867): weights "from a Gaussian distribution with $\EXP(w_i)=0$ and
  variance $\VAR(w_i)=1/n$" so that the normalized-weight conditions hold in expectation.
- **Alpha dropout** (l.886-889): for SELU "the default and low variance value is $\lim_{x \to -\infty} \selu(x)=
  -\lambda \alpha=\alpha'$. Therefore, we propose ``alpha dropout'', that randomly sets inputs to $\alpha'$."
- **Best FNN on UCI** (Sec. "121 UCI ...", l.1009): "SNNs significantly outperform all competing networks in pairwise
  comparisons (paired Wilcoxon test across datasets)". On the 46 datasets with at least 1000 points SNNs rank first
  among 24 methods (l.1057-1059); on the 75 smaller ones random forests and SVMs do better (l.1056).
- **Deeper selected architectures** (l.1068-1071): "hyperparameter selection chose SNN architectures that were much
  deeper than the selected architectures of other FNNs, with an average depth of 10.8 layers, compared to average depths
  of 6.0 for BatchNorm, 3.8 WeightNorm, 7.0 LayerNorm, 5.9 Highway, and 7.1 for MSRAinit networks. For ResNet, the
  average number of blocks was 6.35."

## Methods and algorithms

SELU (l.556-562) with alpha_01 ~ 1.6733 and lambda_01 ~ 1.0507 (l.677), N(0, 1/n) initialization (l.865-867), alpha
dropout (l.874-911): drop to alpha' = -lambda alpha and apply an affine correction to keep mean and variance.

## Mathematical formulations

selu(x) = lambda x for x > 0, lambda (alpha e^x - alpha) for x <= 0 (l.556-562).

## Architecture

Tuned per dataset (Table of SNN hyperparameters, l.7389-7400): 256, 512 or 1024 units; 2, 3, 4, 8, 16 or 32 hidden
layers; rectangular or conic; dropout 0 or 0.05. The ReLU/MSRA-init baseline used the same grid with dropout 0 or 0.5
(l.7408-7420).

## Training protocol and hyperparameters

| Item | Value | Status |
|---|---|---|
| UCI data | 121 classification datasets, 10 to 130,000 points, 4 to 250 features, splits of Fernandez-Delgado et al. (l.985-995, l.7540) | stated |
| Selection | grid search on 15% of the training data as validation; early stopping from smoothed (10-point moving average) learning curves of 100 epochs (l.7372-7376) | stated |
| Learning rates | 0.01, 0.1, 1 (l.7397) | stated |
| Optimizer | not named in the text read; the learning-rate grid suggests plain SGD | inferred (from the grid) |
| Metric | test accuracy on predefined test sets (l.999-1000) | stated |
| AUC data sets | Tox21, "about 12,000 chemical compounds" (l.1158); HTRU2, 1,639 real pulsars and 16,259 spurious signals, 17,898 rows, AUC by 10-fold nested cross-validation (l.1211-1218) | stated |
| Seeds | one run per dataset and method | inferred (from Table `tab:UCIfull`) |

## Published results

Table `tab:uci` (l.1014-1047), average rank difference to rank 4 over 121 UCI tasks (lower is better; * significantly
worse than SNN, paired Wilcoxon): SNN -0.756; MSRAinit -0.240* (p 2.7e-02); LayerNorm -0.198* (1.5e-02); Highway
0.021* (1.9e-03); ResNet 0.273* (5.4e-04); WeightNorm 0.397* (7.8e-07); BatchNorm 0.504* (3.5e-06). Over 24 ML methods on
datasets with at least 1000 points: SNN -6.7, SVM -6.4, RandomForest -5.9, MSRAinit -5.4*, LayerNorm -5.3, Highway
-4.6* (same table, right panel).

Table `tab:UCIfull` (l.7566-7700), the one particle-physics dataset, MiniBooNE (130,064 points, 51 features; l.7636),
test accuracy: SNN 0.9307, MS (ReLU, no normalization) 0.9250, Highway 0.9270, ResNet 0.9254, BatchNorm 0.9262,
WeightNorm 0.9272, LayerNorm 0.9313. One split, no uncertainty. Not on this project's task; no benchmarks file.

## Ambiguities and reproduction notes

1. Accuracy on one predefined split per dataset with hyperparameters tuned per method; differences on a single
   dataset (MiniBooNE: 0.9250-0.9313) have no uncertainty and are not resolved.
2. The optimizer is not named in the text read; with plain SGD (inferred), the large-step mechanism of I003 (AdamW's
   out-of-date second moment) is absent, so the comparison of normalization methods here does not test it.
3. SELU saturates for large negative inputs (requirement 2, l.569), so a SELU unit pushed far negative is as dead as a
   SiLU unit; the self-normalizing fixed point holds for weights near the normalized conditions (Theorem 1), which
   AdamW with weight decay does not enforce.
4. RealMLP (card arxiv:2407.04491) uses a parametric SELU and did not get good results with alpha dropout (its l.804).

## Ideas to test

- **SELU with N(0, 1/n) init** (needs code: `selu` in `ACTIVATIONS` and a LeCun-normal init option in
  `src/higgs/model.py`; alpha dropout if dropout is kept). Expected effect on I003: smaller drift of a layer's
  activation mean, but no protection against one large AdamW step; lower priority than normalization layers, which
  enforce centring at every step. Cost: none in compute.

## Citation

```bibtex
@inproceedings{Klambauer2017SelfNormalizingNN,
  title = {Self-Normalizing Neural Networks},
  author = {Günter Klambauer and Thomas Unterthiner and Andreas Mayr and Sepp Hochreiter},
  booktitle = {Advances in Neural Information Processing Systems 30 (NIPS 2017)},
  year = {2017},
  eprint = {1706.02515},
  archivePrefix = {arXiv}
}
```

Entry written by hand on 2026-12-17 (reference check of I003's report): Semantic Scholar returns an @Article with the venue only in booktitle, which BibTeX ignores. Authors and title from the arXiv record; venue from the arXiv journal reference "Advances in Neural Information Processing Systems 30 (NIPS 2017)"; the NeurIPS proceedings' own BibTeX gives volume 30 and no pages, so Semantic Scholar's pages 971-980 are left out.

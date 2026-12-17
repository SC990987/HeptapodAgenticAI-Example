---
type: paper
id: arxiv:2407.04491
title: 'Better by Default: Strong Pre-Tuned MLPs and Boosted Trees on Tabular Data'
authors: [David Holzmüller, Léo Grinsztajn, Ingo Steinwart]
year: 2024
venue: NeurIPS 2024 (arXiv comment)
doi: null
url: https://arxiv.org/abs/2407.04491v3
code: null
datasets: ['HIGGS (OpenML 360114, 500K subsample)']
tags: [tabular, mlp, resnet, label-smoothing, subset-only]
relevance: medium
status: read
ingested: '2026-12-13'
version: v3
categories: [cs.LG]
source_sha256: 25193af6f249919d596215b33af695a19cb312865361c8708af0e76b574e7efd
---

## TL;DR

> Abstract (verbatim): For classification and regression on tabular data, the dominance of gradient-boosted decision trees (GBDTs) has recently been challenged by often much slower deep learning methods with extensive hyperparameter tuning. We address this discrepancy by introducing (a) RealMLP, an improved multilayer perceptron (MLP), and (b) strong meta-tuned default parameters for GBDTs and RealMLP. We tune RealMLP and the default parameters on a meta-train benchmark with 118 datasets and compare them to hyperparameter-optimized versions on a disjoint meta-test benchmark with 90 datasets, as well as the GBDT-friendly benchmark by Grinsztajn et al. (2022). Our benchmark results on medium-to-large tabular datasets (1K--500K samples) show that RealMLP offers a favorable time-accuracy tradeoff compared to other neural baselines and is competitive with GBDTs in terms of benchmark scores. Moreover, a combination of RealMLP and GBDTs with improved default parameters can achieve excellent results without hyperparameter tuning. Finally, we demonstrate that some of RealMLP's improvements can also considerably improve the performance of TabR with default parameters.

Summary: RealMLP is a 3x256 MLP with a bundle of tricks (robust scaling plus smooth clipping, PBLD numerical
embeddings, a learnable per-feature scaling layer, neural tangent parametrization, parametric SELU, AdamW with
beta2 = 0.95, a four-cycle "coslog4" lr schedule with best-epoch selection, label smoothing 0.1), with defaults tuned on
a meta-train benchmark and checked on a meta-test benchmark. The meta-test benchmark contains HIGGS subsampled to
500,000 rows (60/20/20 splits, classification error, 10 splits): tuned ResNet is best there (0.244 error), RealMLP-HPO
0.247, plain MLP-HPO 0.252. For AUC the authors find label smoothing harmful and stopping on cross-entropy better.
Not comparable with 0.893 (subsample, error metric, random splits).

## Claims

- **Label smoothing hurts AUC** (App. "Results for AUROC", source l.1293): "Label smoothing harms RealMLP for AUC,
  perhaps because the stopping metric does not use label smoothing, or because it encourages near-constant logits in
  areas where the model is relatively certain."
- **Stop on cross-entropy, not error, when the target is AUC** (l.1292): "Stopping for cross-entropy generally
  performs better than stopping for classification error."
- **AUC favours GBDTs relative to error** (Sec. "Dependence on benchmark choices", l.909): "For classification, using
  AUROC instead of classification error ... favors GBDTs." and (l.1295) "RealMLP without label smoothing is still
  competitive with GBDTs on the meta-test benchmark but does not perform better than GBDTs unlike what we observed
  for classification error."
- **Ablations on the meta-train classification benchmark** (table "Ablation experiments for RealMLP-TD",
  App. "MLP Ablations", l.1117-1160; error increase in % of the shifted geometric mean error relative to RealMLP-TD,
  approximate 95% CI, lr re-tuned per ablation): cosine decay instead of the multi-cycle schedule +1.1 [0.6, 1.5];
  constant lr +1.8 [0.9, 2.8]; Adam beta2 = 0.999 instead of 0.95 +2.0 [1.6, 2.4]; no numerical embeddings
  +2.3 [1.7, 2.9]; PLR instead of PBLD +4.2 [2.8, 5.7]; PL +0.7 [-0.0, 1.4]; no learnable scaling +1.4 [0.7, 2.1];
  no label smoothing +1.8 [1.2, 2.5] (for error, not AUC); standard parametrization + no weight decay +1.1 [0.2, 2.1];
  no data-dependent init +0.9 [0.1, 1.8]; non-parametric activation +0.5 [-0.2, 1.2]; ReLU instead of SELU
  +0.5 [-0.1, 1.2]; no dropout +0.8 [0.2, 1.3]; no weight decay +0.8 [-0.2, 1.8].
- **Embeddings** (l.1102): "Contrary to \citet{gorishniy_embeddings_2022}, PL embeddings perform better than PLR
  embeddings in our setting."

## Methods and algorithms

- Preprocessing (Sec. "Data preprocessing", l.773-782): x -> f(s (x - median)), s = 1/IQR, f(x) = x / sqrt(1 + (x/3)^2)
  (smooth clipping to (-3, 3)).
- PBLD embeddings (l.787-792): per feature, (x_i, W2 cos(2 pi w1 x_i + b1) + b2) in R^4, with w1, b1 in R^16.
- Scaling layer (l.793): x_i,out = s_i x_i, s_i learnable, initialized to 1, larger lr.
- NTP linear layers (l.794): z = d^{-1/2} W x + b.
- Parametric activation (l.799-803): (1 - alpha_i) x + alpha_i sigma(x), alpha_i initialized to 1; SELU for
  classification.
- Training (l.811-812): AdamW, beta1 = 0.9, beta2 = 0.95, 256 epochs, batch size 256, cross-entropy with label
  smoothing 0.1.
- Schedules (l.816-827): coslog_k(t) = (1 - cos(2 pi log2(1 + (2^k - 1) t))) / 2 with k = 4 for the lr; flat_cos for
  dropout and weight decay.
- Best-epoch selection (l.830-831): train all 256 epochs, revert to the epoch with the lowest validation error (last
  of tied epochs).

## Mathematical formulations

coslog_k(t) = 1/2 (1 - cos(2 pi log_2(1 + (2^k - 1) t))) (l.822); flat_cos(t) = 1/2 (1 + cos(pi (max{1, 2t} - 1)))
(l.826).

## Architecture

3 hidden layers of 256 (l.784), PBLD embeddings for numerical features, scaling layer, NTP, parametric SELU, dropout
after each activation. Hyperparameter table: table:mlp-td_hyperparams (l.957).

## Training protocol and hyperparameters

| Item | Value | Status |
|---|---|---|
| Higgs data (meta-test) | OpenML 360114, 28 features, subsampled to 500,000 rows (l.2120, l.2146) | stated |
| Splits | 10 random train-validation-test splits, 60%-20%-20% (l.690) | stated |
| Metric | classification error or 1 − AUROC (one-vs-rest) per split (l.691); AUC in a main-text figure of benchmark scores against training time (l.880-889) and in the appendix "Results for AUROC" (l.1281 on) | stated |
| Data-set cap | large data sets subsampled to at most 500,000 samples (l.2120) | stated |
| HPO | 50 steps of random search per split (l.856); a single train-validation split per train-test split (l.916) | stated |
| ResNet-HPO space (N > 100,000) | layers UniformInt[1, 16], width UniformInt[1, 1024], hidden factor UniformInt[1, 4], dropouts, lr LogUniform[1e-5, 1e-2], BatchNorm, ReLU, AdamW, no lr scheduler, max 400 epochs, patience 16, batch 1024 for >100K train rows (table:resnet-hpo, l.1865-1890) | stated |
| Grinsztajn Higgs variant | OpenML 361069, 24 features, 500,000 rows (l.2268) | stated |

## Published results

Higgs (meta-test, 500K-row subsample), test classification error, mean +- approximate 95% CI over 10 splits:

| Method | Error | Location |
|---|---|---|
| RealMLP-TD (defaults) | 0.250 +- 0.001 | untuned table, caption l.2821, row l.2849 |
| RealTabR-D | 0.248 +- 0.001 | l.2849 |
| MLP-D | 0.253 +- 0.001 | l.2849 |
| MLP-PLR-D | 0.261 +- 0.002 | l.2849 |
| CatBoost-TD / LGBM-TD / XGB-TD | 0.257 / 0.259 / 0.260 (+- 0.001) | l.2849 |
| ResNet-HPO | 0.244 +- 0.001 (best) | tuned table, caption l.2882, row l.2910 |
| RealMLP-HPO | 0.247 +- 0.002 | l.2910 |
| MLP-HPO / MLP-PLR-HPO | 0.252 / 0.252 (+- 0.001) | l.2910 |
| CatBoost-HPO / LGBM-HPO / XGB-HPO | 0.258 / 0.255 / 0.257 (+- 0.001) | l.2910 |

Grinsztajn-benchmark Higgs (24 features, training sets limited as in that benchmark): errors 0.286-0.310 across
methods (l.3071, l.3102). Not comparable with 0.893: 500K-row subsample (300K training rows), random 60/20/20
splits, classification error. No benchmarks file written.

## Ambiguities and reproduction notes

1. The ablation effect sizes are aggregated over the meta-train classification benchmark (many datasets) and
   measured on classification error; they are not Higgs-specific and not AUC.
2. Label smoothing helps error (+1.8% error when removed) but harms AUC (l.1293); for this project's AUC target
   the AUC finding is the relevant one.
3. The tuned ResNet beats the tuned MLP on Higgs by 0.008 error with non-overlapping CIs (l.2910); this is the
   strongest evidence for a residual architecture on HIGGS at 300K training rows found so far. Its search space uses
   BatchNorm and no lr schedule.
4. RealMLP stops on error by default; a project that selects on validation AUC would use cross-entropy or AUC
   (l.1292).
5. v3 notes that "XGB results on some (mainly meta-test) datasets are affected by a bug in handling rare categories"
   (l.865; details l.1094). HIGGS has no categorical features, so its XGB rows should be unaffected (an inference,
   not stated per dataset).

## Ideas to test

- **Residual MLP with BatchNorm (ResNet-HPO style)**: best tuned method on 500K-row Higgs, 0.244 vs MLP-HPO 0.252
  error (l.2910). Code exists in the project (residual blocks, batch norm). Transfer risk: moderate; at 300K training
  rows regularization still matters; at 10M rows the advantage may shrink.
- **beta2 = 0.95 for AdamW**: +2.0% error when reverted to 0.999 (ablation, meta-train classification). Config-only
  change if the optimizer exposes betas. Interaction: the authors note sensitivity to beta2 is tied to their large
  weight decay (l.907).
- **Robust scaling + smooth clipping**: the project's features are already standardized; the clipping only bounds
  the long pT/mass tails. Cheap preprocessing change; small expected gain.
- **Do not add label smoothing** (l.1293). Select checkpoints on validation cross-entropy or AUC (l.1292).
- **Multi-cycle lr with best-epoch selection**: +1.1% error for plain cosine vs coslog4 in their setting; for this
  project the existing annealing evidence (cosine to 1e-5 in E006) makes this a low-priority variant.
- **Update 2026-12-13 (E006-E010)**: the transfer risk noted above (at 10M rows the advantage may shrink) does not
  hold for AdamW MLPs at batch 1024, which overfit at 10M rows (E006). The parts of this recipe that address it are
  its dropout and weight decay (ablations: no dropout +0.8 [0.2, 1.3], no weight decay +0.8 [-0.2, 1.8]) and its
  best-epoch selection (l.830-831); q006's final weights lost 0.001-0.031 val AUC from the best epoch.
- **I002: how large RealMLP's decay is (2026-12-14).** RealMLP-TD's classification default is weight decay 0.02 at
  base lr 0.04 (defaults table, l.962-999; the simplified RealMLP-TD-S uses no decay), applied "as in PyTorch using
  \theta \assign \theta - \text{lr} \cdot \text{wd} \cdot \theta" (l.1018; also l.1076), batch 256 for 256 epochs
  (l.812, l.986): a per-step shrink of lr x wd = 8e-4 at the base values, against 4e-3 x 1e-4 = 4e-7 in the q006
  lr-4e-3 recipe, 2,000 times less (schedules aside: RealMLP schedules both, l.816-827, and uses the neural tangent
  parametrization, so the comparison is of shrink per step, not of lr). A strong tabular MLP default thus sits far
  above q006's decay, in line with cards arxiv:2405.13698 and arxiv:1711.05101 (Ideas to test, I002). Its own ablation:
  no weight decay +0.8 [-0.2, 1.8] classification error, a constant 0.02 decay -0.3 [-0.7, 0.1] (ablation table,
  l.1149-1150).
- **I003: the parts of the recipe that bear on dead units (2026-12-15).** The authors test none of them against
  dead units or a collapse; each is an I003 candidate by mechanism (cards arxiv:2304.13013, arxiv:2506.04805,
  arxiv:2402.18762), not by evidence in this paper.
  (a) beta2 = 0.95 instead of 0.999 (l.811; "adopted from the fastai tabular MLP", l.812). Reverting to 0.999 costs
  +2.0 [1.6, 2.4]% classification error at a re-tuned lr factor of 2.0 and +22.8 [21.3, 24.4]% regression error at
  0.35 (ablation table, l.1131); "the difference is less pronounced at lower weight decay values" (l.1103), and "the
  large weight decay value makes RealMLP-TD sensitive to changes in some other hyperparameters like $\beta_2$"
  (l.907). The paper gives no mechanism for either.
  (b) A per-unit parametric activation (1 - alpha_i) x + alpha_i sigma(x), alpha_i initialized to 1 (l.799-803), so a
  unit can move toward the identity, whose slope does not vanish. "We observed that parametric activations can
  sometimes alleviate optimization difficulties with weight decay" (l.1107); the non-parametric ablation costs
  +0.5 [-0.2, 1.2]% classification error (interval includes 0) and +4.8 [3.4, 6.2]% regression error (l.1140).
  (c) Data-dependent initialization: rows of standard-normal weight matrices rescaled so that each pre-activation has
  variance one over the training set, biases by the data-dependent "he+5" method (l.808); against standard-normal
  weights and zero biases it "gains around 1\% on both benchmarks" (l.1111; ablation +0.9 [0.1, 1.8] classification,
  +1.2 [0.2, 2.2] regression, l.1154). It sets the start of training, not what happens after a spike.
  (d) Biases: learning-rate factor 0.1 (defaults table, l.995; tied to the NT parametrization, l.1068) and weight decay
  factor 0.0 in RealMLP-TD (l.1001), the same exclusion as the project's AdamW parameter groups. Decaying biases, one
  of I003's candidate ideas, would depart from this recipe.
  Comparability: 3x256 network, batch 256, effects aggregated over the meta-train benchmark, classification error;
  not Higgs and not AUC (Ambiguities 1).
- Result in this project (I003, E026, 2026-12-16), against collapses rather than for accuracy: beta2 0.95 was inconclusive (no failure in 3 seeds at weight decay 4e-2; all 3 seeds collapsed, earlier than the controls, with dropout 0.1) and changed the val AUC at weight decay 2e-2 by -0.00034 (95% CI -0.00469 to +0.00400). The residual MLP was tested only as LayerNorm with shortcuts at depth 8 against the collapse (E027).

## Citation

```bibtex
@inproceedings{Holzmller2024Better,
  title = {Better by Default: Strong Pre-Tuned MLPs and Boosted Trees on Tabular Data},
  author = {David Holzmüller and Léo Grinsztajn and Ingo Steinwart},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  volume = {37},
  year = {2024},
  eprint = {2407.04491},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG}
}
```

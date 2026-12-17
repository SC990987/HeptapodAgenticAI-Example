---
type: paper
id: arxiv:2410.24210
title: 'TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling'
authors: [Yury Gorishniy, Akim Kotelnikov, Artem Babenko]
year: 2024
venue: ICLR 2025 (arXiv comment)
doi: null
url: https://arxiv.org/abs/2410.24210v3
code: null
datasets: ['Higgs Small (OpenML, 98K)']
tags: [tabular, ensembles, batchensemble, subset-only]
relevance: medium
status: read
ingested: '2026-12-13'
version: v3
categories: [cs.LG]
source_sha256: cdcea2ddbe710fa6e9c19b0e611e0c82dd513491aa6ac680368ed5bc3127db8c
bibtex_source: manual
---

## TL;DR

> Abstract (verbatim): Deep learning architectures for supervised learning on tabular data range from simple multilayer perceptrons (MLP) to sophisticated Transformers and retrieval-augmented methods. This study highlights a major, yet so far overlooked opportunity for designing substantially better MLP-based tabular architectures. Namely, our new model TabM relies on efficient ensembling, where one TabM efficiently imitates an ensemble of MLPs and produces multiple predictions per object. Compared to a traditional deep ensemble, in TabM, the underlying implicit MLPs are trained simultaneously, and (by default) share most of their parameters, which results in significantly better performance and efficiency. Using TabM as a new baseline, we perform a large-scale evaluation of tabular DL architectures on public benchmarks in terms of both task performance and efficiency, which renders the landscape of tabular DL in a new light. Generally, we show that MLPs, including TabM, form a line of stronger and more practical models compared to attention- and retrieval-based architectures. In particular, we find that TabM demonstrates the best performance among tabular DL models. Then, we conduct an empirical analysis on the ensemble-like nature of TabM. We observe that the multiple predictions of TabM are weak individually, but powerful collectively. Overall, our work brings an impactful technique to tabular DL and advances the performance-efficiency trade-off with TabM -- a simple and powerful baseline for researchers and practitioners.

Summary: TabM is one MLP that holds k = 32 implicit submodels through BatchEnsemble-style adapters (shared weight
matrices, per-submodel elementwise scalings); the submodels train in parallel and the prediction is their mean.
Across the authors' benchmark it is the best tabular DL model. On the 98K-row OpenML Higgs Small subset (accuracy)
TabM reaches 0.7394 single vs 0.7180 for the tuned MLP and 0.7256 for ResNet. On two 6.5M- and 13M-row datasets
(other domains) it also beats the MLP, at 5-13x the MLP's training time. No HIGGS AUC; not comparable with 0.893.

## Claims

- **Weak submodels, strong mean** (abstract, source l.76): "We observe that the multiple predictions of \model\ are
  weak individually, but powerful collectively." Sec. "Performance and training dynamics" (l.622): "individually,
  even the best submodel of \model\ is no better than a simple MLP."
- **Weight sharing regularizes** (Sec. "Architecture", l.296): "constraining the ensemble with weight sharing turns
  out to be a highly effective regularization on tabular tasks."
- **Best DL model on the benchmark** (Sec. "Task performance", l.428): "\model\ confidently demonstrates the best
  performance among tabular DL models, and can serve as a reliable go-to DL baseline."
- **Runtime overhead can be below k** (Sec. BatchEnsemble, l.248-250): "the runtime overhead of BatchEnsemble can be
  (significantly) lower than $\times k$ ... if the original workload underutilizes the hardware, there are more
  chances to pay less than $\times k$ overhead." The converse is implied: on hardware that a single MLP already
  saturates, the overhead approaches k.
- **Higher lr than MLP** (App. "Hyperparameters", l.754-755): "the typical optimal learning rate for \model\ is
  higher than for MLP" and the authors hypothesize "the effectively larger batch size for \model".
- **k should not be too large** (Sec. "How does the performance ... depend on k", l.661-663): larger (deeper,
  wider) TabM accommodates more submodels; "too high values of $k$ can be detrimental."

## Methods and algorithms

- BatchEnsemble layer (l.232): l_i(x_i) = s_i (.) (W (r_i (.) x_i)) + b_i with W shared and r_i, s_i, b_i per
  submodel; packed form l_BE(X) = ((X (.) R) W) (.) S + B for X in R^{k x d} (k representations per object).
- Variants (Sec. "Architecture", l.252-360): MLP x k (deep ensemble, independent training), TabM-packed (k
  independent MLPs trained in one model, ensemble-aware early stopping), TabM-naive (BatchEnsemble with +-1 random
  adapters, l.235), TabM-mini (only the first adapter R kept), TabM (all adapters, but R and S other than the first
  initialized to 1, l.347).
- Shared training batches (spade variant, l.366): all submodels see the same batch; "only minor performance loss on
  average".
- Feature embeddings (dagger variants): a modified piecewise-linear embedding (Sec. "Important practical
  modifications", l.369-371).
- Backbone has no normalization layers; the authors "did not explore backbones with normalization layers" (l.766).

## Mathematical formulations

l_BE(X) = ((X (.) R) W) (.) S + B (Sec. "A quick introduction to BatchEnsemble", l.240); equivalent per-member
weight W_i = W (.) (s_i r_i^T) (l.233).

## Architecture

MLP backbone: Block(x) = Dropout(ReLU(Linear(x))), N blocks plus linear head (l.263-264). k = 32, not tuned
(l.259, l.353-354). Tuning spaces: TabM and TabM-mini layers UniformInt[1, 5], width UniformInt[64, 1024], dropout
{0, Uniform[0, 0.5]}, lr LogUniform[1e-4, 5e-3], weight decay {0, LogUniform[1e-4, 1e-1]} (A:tab:tabm-space,
l.1139-1155); plain MLP layers UniformInt[1, 6], lr LogUniform[3e-5, 1e-3] (A:tab:mlp-space, l.1194-1209).

## Training protocol and hyperparameters

| Item | Value | Status |
|---|---|---|
| Higgs data | Higgs Small: 62,751 train / 15,688 val / 19,610 test, 28 numerical features, batch 512 (l.961) | stated |
| Metric | RMSE for regression, ROC-AUC for the TabReD classification data sets, accuracy for the rest (l.1038); an appendix figure repeats the main comparison with ROC-AUC on the classification data sets, the two multiclass sets left out, without significant changes (l.1039, l.1072-1073) | stated |
| TabReD classification sizes | training rows: Ecom Offers 109,341, Homesite Insurance 224,320, Homecredit Default 267,645 (l.984-988) | stated |
| Benchmark sizes | 46 data sets, training sizes 1.8K to 723K (median 12K, mean 76K); 28 regression and 18 classification sets (benchmark overview table, l.185-201) | stated |
| Large data | full TabReD Weather (13M objects) and Maps Routing, RMSE (`tab:large`, l.511-575; l.1060) | stated |
| Preprocessing | modified quantile normalization by default (l.1014) | stated |
| Optimizer | AdamW; no lr schedules; no data augmentation; global gradient clipping 1.0 (l.1020-1023) | stated |
| Stopping | patience 16 epochs on validation (l.1025) | stated |
| Tuning | Optuna TPE, typically 50-100 iterations (l.1028) | stated |
| Seeds | 15 in most cases; ensembles of 5 independently trained models (l.1032; table caption l.1491) | stated |
| Hardware | mostly one NVIDIA A100 (l.1003) | stated |
| Large-dataset runs | hyperparameters reused from the subsampled versions; 3 seeds (FT-T: 1) (l.1063-1066) | stated |

## Published results

Higgs Small, test accuracy, mean +- std over seeds; "Ensemble" = five independently trained models
(per-dataset table, l.1751-1782):

| Model | Single | Ensemble of 5 |
|---|---|---|
| MLP | 0.7180 +- 0.0027 | 0.7192 +- 0.0005 |
| ResNet | 0.7256 +- 0.0020 | 0.7307 +- 0.0001 |
| FT-T | 0.7281 +- 0.0016 | 0.7334 +- 0.0013 |
| MLP-dagger (piecewise-linear emb.) | 0.7210 +- 0.0016 | 0.7252 +- 0.0005 |
| MLP-double-dagger (MLP-PLR) | 0.7261 +- 0.0010 | 0.7270 +- 0.0003 |
| XGBoost | 0.7246 +- 0.0015 | 0.7264 +- 0.0013 |
| LightGBM | 0.7256 +- 0.0009 | 0.7263 +- 0.0007 |
| CatBoost | 0.7260 +- 0.0011 | 0.7273 +- 0.0010 |
| TabM | 0.7394 +- 0.0018 | 0.7409 +- 0.0008 |
| TabM, shared batches | 0.7383 +- 0.0028 | 0.7409 +- 0.0010 |
| TabM-mini | 0.7338 +- 0.0011 | 0.7345 +- 0.0008 |
| TabM-mini-dagger | 0.7361 +- 0.0011 | 0.7383 +- 0.0008 |

Large datasets (tab:large, l.504-582; RMSE, lower is better; training time; A100; 3 seeds, FT-T 1 seed):

| Dataset (rows, features) | XGBoost | MLP | TabM-mini-dagger, shared batches, AMP + compile | TabM-mini-dagger | FT-T |
|---|---|---|---|---|---|
| Maps Routing (6.5M, 986) | 0.1601, 28 m | 0.1592, 15 m | 0.1583, 2 h | 0.1582, 13.5 h | 0.1594, 45.5 h |
| Weather (13M, 103) | 1.4234, 10 m | 1.4842, 15 m | 1.4090, 1.3 h | 1.4112, 3.3 h | 1.4409, 13.5 h |

Not comparable with 0.893: Higgs Small subset with accuracy; the large datasets are other domains and regression.
No benchmarks file written.

## Ambiguities and reproduction notes

1. TabM's gain on Higgs Small (+0.021 single over the tuned MLP, +0.014 over ResNet) is measured with early
   stopping, no lr schedule and 62,751 training rows. Part of the gain is regularization (l.296), which matters
   less at 10M rows, where the project's SGD DN is not overfitting (E003, E006); the AdamW MLP of q006 is (I002).
2. The large-data experiment reuses hyperparameters tuned on the small versions (l.1063), so it is "a quick
   assessment ... without a strong focus on the task performance"; the MLP widths behind the 15 m timing are not in
   the table.
3. Cost on this project's hardware: in the packed form every object passes through the shared weights once per
   submodel, so compute per training row is about k times an MLP of the same width; the paper's sub-k overheads
   rely on an under-utilized GPU (l.250). On the M5 the project's lesson says batch 1024 is compute-bound from width
   512 up, so k = 32 would cost close to 32x per epoch. This is my inference, not a measurement in the paper.
4. How TabM interacts with normalization layers (the project's residual blocks) is untested by the authors (l.766).

## Ideas to test

- **TabM-mini or TabM with small k (4-8) on the project's 5x512 MLP**: expected gain at 10M rows unknown; the
  supporting evidence is +0.021 accuracy on Higgs Small and lower RMSE than the MLP on the 6.5M and 13M-row datasets
  at 5-13x MLP time. Needs new code (per-submodel adapters, k-fold expansion of the batch, mean of k outputs; shared
  batches are the simpler start, l.366). Cost on the M5: roughly k x the 28.6 s/epoch of 5x512 (an inference, see
  Ambiguity 3), i.e. about 2-4 minutes per epoch at k = 4-8. Raise lr relative to the MLP (l.754).
- **Ensemble-aware selection**: the paper credits part of the gain to stopping on the ensemble's validation score
  (l.380); in the project, five-seed prediction averaging with selection on the averaged validation AUC tests the
  cheap half of that idea with no new training.
- **Update 2026-12-13 (E006)**: the premise that the plain network is not overfitting at 10M rows holds for the SGD
  DN only. The modern 5x512 overfits, and its two seeds agree less than DN seeds do (rank correlation of the
  final-weight logits 0.78-0.93 between the two seeds of each arm, 0.933 at lr 4e-3, against 0.970-0.978 between DN
  seeds; corrected 2026-12-14, the Pearson values followed a few extreme logits): averaging the two lr 4e-3 seeds gained +0.0064 val AUC over the better one, still 0.0054 below the
  DN's mean (`analysis/q006_val_slices.py`, section 4). Ensemble-style training may gain more here than the
  first idea above expected; plain seed averaging is the cheap check.
- **I003: how many units are dead in a healthy tabular MLP (2026-12-15).** The authors count the neurons that never
  activate on a fixed set of 2048 training objects (l.679), at the best validation checkpoint (l.677), averaged over
  46 datasets (`\ndatasets`, `source/lib.sty` l.40): 0.29 +- 0.17 for TabM-mini with k = 1, which is essentially one
  plain MLP, and 0.14 +- 0.09 for k = 32 (l.678; the paper does not say what the +- is). Setup: depth 3, width 512,
  trained "without early stopping" (l.593), dropout and weight decay off, lr tuned per model on a 25-point grid from
  1e-5 to 5e-3 (l.1086-1090), ReLU backbone without normalization (l.263-264, l.766), global gradient clipping at 1.0
  (l.1023). So a large share of dead ReLU units is ordinary in a tabular MLP that trains well; the paper reports no
  per-layer fractions and no collapse, so it says nothing about a whole layer dying as in I003. Its measure (never
  active on 2048 rows) is close to I003's (largest pre-activation over the rows below -10), except that SiLU's negative
  region is small rather than zero. k = 32 halves the fraction because each shared neuron is used k times per forward
  pass (l.674-676); at about k times the compute (Ambiguity 3) it is no cheap fix for I003.

## Citation

```bibtex
@inproceedings{Gorishniy2024TabMAT,
  title = {TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling},
  author = {Yury Gorishniy and Akim Kotelnikov and Artem Babenko},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year = {2025},
  eprint = {2410.24210},
  archivePrefix = {arXiv}
}
```

Entry written by hand on 2026-12-17 (reference check of I003's report): Semantic Scholar returns an @Article with the venue only in booktitle, which BibTeX ignores. Authors and title from the arXiv record; venue from the arXiv comment "ICLR 2025"; Semantic Scholar agrees (International Conference on Learning Representations).

---
type: paper
id: arxiv:2307.14338
title: 'TabR: Tabular Deep Learning Meets Nearest Neighbors in 2023'
authors: [Yury Gorishniy, Ivan Rubachev, Nikolay Kartashev, Daniil Shlenskii, Akim
    Kotelnikov, Artem Babenko]
year: 2023
venue: International Conference on Learning Representations (Semantic Scholar record)
doi: null
url: https://arxiv.org/abs/2307.14338v2
code: null
datasets: ['Gorishniy et al. benchmark: CH, CA, HO, AD, DI, OT, HI (Higgs Small, 98k),
    BL, WE (Shifts Weather, 397k subset and 3M full), CO (Covertype, 581k), MI (Microsoft,
    1.2M)', Grinsztajn et al. benchmark (<=50k objects)]
tags: [tabular, retrieval, knn, numerical-embeddings, gbdt-comparison, higgs-small-subset]
relevance: medium
status: read
ingested: '2026-12-17'
version: v2
categories: [cs.LG]
source_sha256: eb59ac59f0a1b9decd5abaabe7e9214353788e18dfc5032659e1fd2b5e4aa22f
bibtex_source: s2
---

## TL;DR

> Abstract (verbatim): Deep learning (DL) models for tabular data problems (e.g. classification, regression) are currently receiving increasingly more attention from researchers. However, despite the recent efforts, the non-DL algorithms based on gradient-boosted decision trees (GBDT) remain a strong go-to solution for these problems. One of the research directions aimed at improving the position of tabular DL involves designing so-called retrieval-augmented models. For a target object, such models retrieve other objects (e.g. the nearest neighbors) from the available training data and use their features and labels to make a better prediction. In this work, we present TabR -- essentially, a feed-forward network with a custom k-Nearest-Neighbors-like component in the middle. On a set of public benchmarks with datasets up to several million objects, TabR marks a big step forward for tabular DL: it demonstrates the best average performance among tabular DL models, becomes the new state-of-the-art on several datasets, and even outperforms GBDT models on the recently proposed "GBDT-friendly" benchmark (see Figure 1). Among the important findings and technical details powering TabR, the main ones lie in the attention-like mechanism that is responsible for retrieving the nearest neighbors and extracting valuable signal from them. In addition to the much higher performance, TabR is simple and significantly more efficient compared to prior retrieval-based tabular DL models.

Summary: TabR is an MLP encoder, a kNN-like retrieval module over the whole training set (m = 96 neighbours,
L2 similarity on learned keys, neighbour labels in the values) and an MLP predictor. Its gains are dataset
dependent: large on Covertype and Weather, none on Microsoft (1.2M rows), and on Higgs Small (98k rows of
HIGGS) it only matches MLP-PLR (0.729 accuracy for both, `tab:exp-revisiting`). The retrieval cost grows with
the training set: 18 h on one A100 for the 3M-row Weather (l.1084). For HIGGS at 10M rows the expected gain is
small and the cost high.

## Claims

- Retrieval is not always useful: "Notably, the retrieval component is not universally beneficial for all
  datasets." (Sec. "Evaluating retrieval-augmented deep learning models", l.929)
- Retrieval and numerical embeddings overlap: "Interestingly, the two techniques are not fully orthogonal, but
  none of them can recover the full power of the other, and it depends on a given dataset whether one should
  prefer the retrieval, the embeddings, or a combination of both." (l.974)
- The similarity module is what makes retrieval work: "Crucially, in \autoref{A:sec:ablation}, we show that
  removing any of the three ingredients (context labels, key-only representation, $L_2$ distance) results in a
  performance drop back to the level of MLP." (Sec. Architecture, l.844)
- Cost on large data: "For example, it takes more than 18 hours to train a single \model\ on the full ``Weather
  prediction'' dataset [...] (3M+ objects; with the default hyperparameters from \autoref{tab:exp-gbdt-ours})."
  (Sec. "Freezing contexts", l.1084)
- Context freeze: "In particular, on the full ``Weather prediction'' dataset, we achieve nearly sevenfold speedup
  (from 18h9min to 3h15min) while maintaining competitive RMSE." (l.1088)
- Scaling limit: "the retrieval module $R$ still causes overhead compared to purely parametric models, so
  \model\ may not scale to truly large datasets as-is." (Sec. "Limitations & Practical considerations", l.1558)
- Retrieval exposes near-copies across a split (added 2026-12-18 for I007; appendix, attention analysis, Facebook
  comments volume, l.1278-1284): "This is how we discovered that the dataset split that we inherited from
  \citet{gorishniy2022embeddings} contained a ``leak'': roughly speaking, for many objects, it was possible to find
  their almost exact copies in the training set, and the task was dramatically simpler with this kind of hint. In
  practice, it was dramatically simpler for the \model, but not for other models." The trained model put "approximately
  35\%" of its attention mass on the leaked almost-copies. *Shown* (attention statistics); the dataset appears only in this
  appendix ("this is the first time when we mention this dataset", l.1279).

## Methods and algorithms

- f(x) = P(E(x)) with a retrieval module R in a residual branch after the encoder E (Sec. Architecture,
  l.754). R takes the m nearest candidates by a similarity S and averages their values V with softmax
  weights; m = 96 and the candidates are the whole training set (l.804).
- Design steps (`tab:design`, l.856-867): vanilla attention (Step-0), + context labels (Step-1), + L2
  similarity on keys without queries (Step-2), + DNNR-style value module (Step-3), + technical tweaks (Step-4).
- TabR uses numerical-feature embeddings in the input module (TabR-S is the variant without them).

## Architecture

- Encoder and predictor are MLP blocks; N_E, N_P blocks; shared LayerNorm before retrieval when N_E > 0
  (l.776-806). Layer widths and depths are tuned per dataset (not read in detail).

## Training protocol and hyperparameters

- Preprocessing (stated, l.1695): quantile normalization by default for numerical features.
- Optimizer (stated, l.1701-1702): AdamW, no learning-rate schedule, no data augmentation.
- Stopping (stated, l.1705): patience 16 epochs on the validation set.
- Tuning and seeds (stated, l.725): tuning and early stopping on validation; test metric averaged over 15
  seeds; ensembles are three groups of five models.
- Batch size (stated, `A:tab:benchmark-ours`, l.1599-1602): 512 for HI, 1024 for WE and CO. That table lists 54 numerical features for CO where `tab:datasets` lists 10 numerical and 44 binary (total 54).
- Hardware (stated, l.1629): mostly one NVIDIA A100.

## Published results

Test metric, mean ± std over 15 seeds (single model) and over three 5-model ensembles; accuracy (↑) for HI
and CO, RMSE (↓) for WE and MI. Main table `tab:exp-revisiting` (l.937-953); standard deviations from
`A:tab:extended-results-ours` (lines given per entry).

| Dataset (objects, features) | MLP | MLP-PLR (single / ens.) | TabR (single / ens.) |
|---|---|---|---|
| HI, Higgs Small (98,049; 28) — a HIGGS subset | 0.719 ± 0.002 | 0.729 ± 0.002 / 0.735 ± 0.000 | 0.729 ± 0.001 / 0.733 ± 0.001 (l.2394-2397) |
| CO, Covertype (581,012; 54: 10 numerical, 44 binary) | 0.963 ± 0.001 | 0.970 ± 0.001 / 0.974 ± 0.000 | 0.976 ± 0.000 / 0.977 ± 0.000 (l.2511-2514) |
| WE, Weather subset (397,099; 118 numerical, 1 binary) | 1.905 ± 0.005 | 1.860 ± 0.002 / 1.833 ± 0.002 | 1.690 ± 0.003 / 1.661 ± 0.002 (l.2472-2475) |
| MI, Microsoft (1,200,192; 131 numerical, 5 binary) | 0.748 ± 0.000 | 0.744 ± 0.000 / 0.743 ± 0.000 | 0.750 ± 0.001 / 0.748 ± 0.000 (l.2550-2553) |

Object counts and feature counts from `tab:datasets` (l.728-745).

- Retrieval without embeddings on HI (`tab:design`, l.861-867): MLP 0.719, Step-2 0.720, TabR-S (Step-4) 0.722.
- Against tuned GBDT ensembles (`tab:exp-gbdt-ours`, l.991-1001): on HI, XGBoost 0.726, CatBoost 0.727,
  LightGBM 0.726, TabR 0.733; on MI, GBDTs 0.741 and TabR 0.748.
- Full Weather (3M training objects, `tab:context-freeze`, l.1099-1107): TabR-S RMSE 1.315; with context freeze
  after one epoch 1.325 at 0.13 of the training time.
- Training time of the tuned models (`A:tab:training-time-all`, l.1414-1428, hh:mm:ss): WE: MLP 0:00:29,
  MLP-PLR 0:20:01, TabR 1:03:18; CO: MLP 0:04:01, MLP-PLR 0:03:32, TabR 0:37:03; MI: MLP 0:02:09, MLP-PLR
  0:30:30, TabR 1:46:07; HI: MLP 0:00:24, TabR 0:06:22.

## Ambiguities and reproduction notes

1. HI is the 98k OpenML subset of HIGGS with its own split and accuracy metric, so its numbers are not
   comparable with the full-data AUC of 0.893; they are a HIGGS result and are reported apart from the other
   datasets.
2. Full-Weather training time (18 h 9 min) uses default hyperparameters (l.1084); training times for the other
   datasets are for tuned models, on mostly A100 hardware (l.1629).
3. MLP-PLR times above MLP-only times partly reflect tuned widths and embeddings, not only the embedding cost.

## Ideas to test

1. Retrieval on HIGGS (low priority): on Higgs Small TabR equals MLP-PLR in accuracy and its ensemble is not
   better than the MLP-PLR ensemble (l.2395, l.2397). Retrieval over 10M candidates per step costs much more
   than our MLP: on the 3M-row Weather it took 18 h on an A100 (l.1084). Expected gain at 10M rows: small;
   cost: high; code: a retrieval module with an approximate-neighbour index (several hundred lines).
2. Numerical-feature embeddings (PLR) carry most of what retrieval gives on HI; see card arxiv:2203.05556.

## Citation

```bibtex
@Article{Gorishniy2023TabRTD,
 author = {Yu. V. Gorishniy and Ivan Rubachev and N. Kartashev and Daniil Shlenskii and A. Kotelnikov and A. Babenko},
 booktitle = {International Conference on Learning Representations},
 title = {TabR: Tabular Deep Learning Meets Nearest Neighbors},
 year = {2023}
}
```

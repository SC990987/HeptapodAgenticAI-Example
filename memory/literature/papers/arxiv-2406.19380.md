---
type: paper
id: arxiv:2406.19380
title: 'TabReD: Analyzing Pitfalls and Filling the Gaps in Tabular Deep Learning Benchmarks'
authors: [Ivan Rubachev, Nikolay Kartashev, Yury Gorishniy, Artem Babenko]
year: 2024
venue: International Conference on Learning Representations (Semantic Scholar record)
doi: null
url: https://arxiv.org/abs/2406.19380v4
code: null
datasets: ['TabReD: Homesite Insurance, Ecom Offers, HomeCredit Default (binary, ROC
    AUC); Sberbank Housing, Cooking Time, Delivery ETA, Maps Routing, Weather (regression)']
tags: [tabular, benchmark, temporal-shift, gbdt-comparison, retrieval, ensembles,
  numerical-embeddings]
relevance: low
status: read
ingested: '2026-12-17'
version: v4
categories: [cs.LG]
source_sha256: 8ba9a511291f7e1d2aba478077502002fce5ae2820ead096a189b7a8232489e0
bibtex_source: s2
---

## TL;DR

> Abstract (verbatim): Advances in machine learning research drive progress in real-world applications. To ensure this progress, it is important to understand the potential pitfalls on the way from a novel method's success on academic benchmarks to its practical deployment. In this work, we analyze existing tabular benchmarks and find two common characteristics of tabular data in typical industrial applications that are underrepresented in the datasets usually used for evaluation in the literature. First, in real-world deployment scenarios, distribution of data often changes over time. To account for this distribution drift, time-based train/test splits should be used in evaluation. However, popular tabular datasets often lack timestamp metadata to enable such evaluation. Second, a considerable portion of datasets in production settings stem from extensive data acquisition and feature engineering pipelines. This can have an impact on the absolute and relative number of predictive, uninformative, and correlated features compared to academic datasets. In this work, we aim to understand how recent research advances in tabular deep learning transfer to these underrepresented conditions. To this end, we introduce TabReD -- a collection of eight industry-grade tabular datasets. We reassess a large number of tabular ML models and techniques on TabReD. We demonstrate that evaluation on time-based data splits leads to different methods ranking, compared to evaluation on random splits, which are common in current benchmarks. Furthermore, simple MLP-like architectures and GBDT show the best results on the TabReD datasets, while other methods are less effective in the new setting.

Summary: TabReD is a benchmark of eight industrial tabular datasets with time-based splits; three are binary
classification scored by ROC AUC (Homesite Insurance 224K, Ecom Offers 106K, HomeCredit Default 381K of 1.5M
rows). Over 15 seeds, GBDT and MLP-PLR are the best models overall, ensembles help MLP and MLP-PLR, and
retrieval models (TabR, ModernNCA) and pretraining-style training recipes mostly lose their benchmark gains
(`tab:main`, l.470-677; l.1136-1175). The datasets are subsampled to at most 605K rows for tuning, so this is
evidence at the 10⁵-10⁶ scale under temporal shift, not at 10M i.i.d. rows like HIGGS.

## Claims

- "\textbf{GBDT and MLP with embeddings (MLP-PLR)} are the overall best models on the TabReD benchmark."
  (Sec. Results, l.1136)
- Ensembles: "Ensembles also bring consistent performance improvements to MLP and MLP-PLR in line with the
  existing knowledge on prior benchmarks and practice." (l.1138)
- "\textbf{Retrieval-Based Models} prove to be less performant on TabReD. One notable exception is the Weather
  dataset, where TabR has the second-best result." (l.1157-1158)
- "Better training recipes that leverage long pre-training on target datasets mostly do not transfer to the
  setting presented by TabReD. Homesite Insurance and Weather datasets are the only exceptions, where training
  recipes bring some performance improvements." (l.1175)
- Split type changes rankings: "One notable example is XGBoost decreasing its performance margin to MLPs when
  evaluated on temporally shifted test sets" (Sec. "Influence of data validation splits", l.2201; results only
  in Fig. `fig:id-vs-ood`).
- Leakage in tabular benchmarks, including duplicates (added 2026-12-18 for I007; Sec. "Data Leakage, Synthetic and
  Non-Tabular Datasets", l.339): "a considerable number of tabular datasets have some form of data leakage (11 out of
  100). Leakage stems from data preparation errors, near-duplicate instances or inappropriate data splits used for
  testing." For compas (appendix, l.3404-3408): "Seemingly there are a lot of duplicates in the data, which leads to
  leakage when the random split is applied. Retrieval methods such as TabR achieve large performance gains." *Audit*;
  how the duplicates were found is not described.
- HIGGS in the audit (added 2026-12-18; appendix, l.3059-3065): the OpenML Higgs entry (940,160 samples, 24 features,
  year 2014) carries only the tag "Tabular", with the comment "Physics simulation data."; it is not among the eleven
  datasets listed with leaks (l.339). The audit does not say whether duplicates were checked for this dataset.

## Methods and algorithms

Benchmark study. Models: XGBoost, LightGBM, CatBoost, Random Forest, linear; MLP, SNN, DCNv2, ResNet,
FT-Transformer, MLP-PLR, Trompt; ensembles of MLP and MLP-PLR; "MLP aug." and "MLP aug. rec." (long training
with augmentations, without and with a reconstruction loss, from Rubachev et al. 2022, l.459); TabR and
ModernNCA without numerical embeddings (l.439-459).

## Architecture

Not applicable (benchmark of existing models).

## Training protocol and hyperparameters

- Setup (stated, l.439): tuning with Optuna; AdamW for DL models; temporal train/validation/test split;
  selection and early stopping on validation; 15 seeds; large datasets randomly subsampled for tuning.
- Dataset sizes (stated, `tab:dataset-stats`, l.350-389): Homesite Insurance 224K rows, 296 features; Ecom
  Offers 106K, 119; HomeCredit Default 381K (1.5M), 696; Weather 605K (6.0M), 98; Maps Routing 192K (8.8M),
  1026; Cooking Time 228K (10.6M), 195; Delivery ETA 224K (6.9M), 225; Sberbank Housing 20K, 387.
- Missing values replaced by the mean (l.2680); statistical comparison with standard deviations over 15 seeds
  and Tamhane's T2 test (l.2684).

## Published results

`tab:main` (l.470-677), test ROC AUC (classification) and RMSE (regression), mean over 15 seeds, temporal
splits (standard deviations not reproduced here):

| Model (row line) | Homesite AUC | Ecom Offers AUC | HomeCredit AUC | Weather RMSE |
|---|---|---|---|---|
| XGBoost (l.491) | 0.9601 | 0.5763 | 0.8670 | 1.4671 |
| LightGBM (l.501) | 0.9603 | 0.5758 | 0.8664 | 1.4625 |
| CatBoost (l.511) | 0.9606 | 0.5596 | 0.8621 | 1.4688 |
| MLP (l.545) | 0.9500 | 0.6015 | 0.8545 | 1.5470 |
| FT-Transformer (l.585) | 0.9622 | 0.5775 | 0.8571 | 1.5104 |
| MLP-PLR (l.595) | 0.9621 | 0.5957 | 0.8568 | 1.5177 |
| MLP ens. (l.619) | 0.9503 | 0.6019 | 0.8557 | 1.5186 |
| MLP-PLR ens. (l.629) | 0.9629 | 0.5981 | 0.8585 | 1.4953 |
| MLP aug. (l.643) | 0.9523 | 0.6011 | 0.8449 | 1.5193 |
| MLP aug. rec. (l.653) | 0.9531 | 0.5960 | 0.7453 | 1.5160 |
| TabR (l.667) | 0.9487 | 0.5943 | 0.8501 | 1.4666 |
| ModernNCA (l.677) | 0.9514 | 0.5765 | 0.8531 | 1.5062 |

## Ambiguities and reproduction notes

1. Main results use temporal splits; HIGGS is an i.i.d. simulation with a fixed random-like split, for which
   the paper reports only a figure (`fig:id-vs-ood`) with three random splits and four models; no numbers were
   read from it.
2. Ensemble size for "ens." rows not read here (TabR's protocol, which the paper adopts, uses three
   5-model ensembles; card arxiv:2307.14338, l.725).
3. The largest datasets are subsampled (HomeCredit 381K of 1.5M rows), so no result here is at 10M rows.

## Ideas to test

1. Numerical-feature embeddings (PLR) and ensembles are the two techniques that held up under this shift
   benchmark (l.1136-1138); both are already candidates for HIGGS (cards arxiv:2203.05556, arxiv:2410.24210).
2. Pretraining-style recipes ("MLP aug.", "MLP aug. rec.") gave mixed results, with a large loss on HomeCredit
   for the reconstruction variant (0.7453 vs 0.8545 for MLP, l.545, l.653): low priority for HIGGS.
3. Retrieval gave no gain on the three classification sets (TabR below MLP on all three, l.545, l.667).

## Citation

```bibtex
@Article{Rubachev2024TabReDAP,
 author = {Ivan Rubachev and N. Kartashev and Yu. V. Gorishniy and A. Babenko},
 booktitle = {International Conference on Learning Representations},
 title = {TabReD: Analyzing Pitfalls and Filling the Gaps in Tabular Deep Learning Benchmarks},
 year = {2024}
}
```

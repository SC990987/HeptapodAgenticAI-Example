---
type: paper
id: arxiv:2009.05794
title: Open Benchmarking for Click-Through Rate Prediction
authors: [Jieming Zhu, Jinyang Liu, Shuai Yang, Qi Zhang, Xiuqiang He]
year: 2020
venue: CIKM 2021
doi: null
url: https://arxiv.org/abs/2009.05794v8
code: null
datasets: [Criteo (46M rows, 13 numeric + 26 categorical fields), Avazu (40M rows,
  categorical)]
tags: [ctr, recommender, benchmark, tuned-baselines, feature-interaction, auc, large-tabular]
relevance: medium
status: read
ingested: '2026-12-19'
version: v8
categories: [cs.IR, cs.AI]
source_sha256: 8d56f07295913b73c3106efba754cabc1890cd621906d34b9228c56f7f1ef4f1
bibtex_source: s2
---

## TL;DR


> Abstract (verbatim): Click-through rate (CTR) prediction is a critical task for many applications, as its accuracy has a direct impact on user experience and platform revenue. In recent years, CTR prediction has been widely studied in both academia and industry, resulting in a wide variety of CTR prediction models. Unfortunately, there is still a lack of standardized benchmarks and uniform evaluation protocols for CTR prediction research. This leads to non-reproducible or even inconsistent experimental results among existing studies, which largely limits the practical value and potential impact of their research. In this work, we build an open benchmark for CTR prediction, namely BenchCTR, and present a rigorous comparison of different models in a reproducible manner. To this end, we ran over 7,000 experiments for more than 12,000 GPU hours in total to re-evaluate 24 existing models on multiple datasets and settings. Surprisingly, our experiments show that with sufficient hyper-parameter search and model tuning, many deep models have smaller differences than expected. The results also reveal that making real progress on the modeling of CTR prediction is indeed a very challenging research task. We believe that our benchmarking work could not only allow researchers to gauge the effectiveness of new models conveniently but also make them fairly compare with the state of the arts. We have publicly released the source code, evaluation protocols, and hyper-parameter settings of our work to promote reproducible research in this field.

Summary: the BARS/FuxiCTR group re-tuned 24 CTR models (about 73 grid-search runs each) on fixed 8:1:1 random splits of
Criteo (46M rows) and Avazu (40M rows). On Criteo, a tuned plain DNN reads 81.40% test AUC against 81.42-81.48% for the
best feature-interaction models (DCN, DeepFM, xDeepFM, IPNN, ONN), so the whole field's architecture gains over a tuned
MLP are +0.0002 to +0.0008 AUC there at embedding size 16 (+0.0032 at size 40, where the DNN itself is lower); on the
all-categorical Avazu the best models gain +0.0042 to +0.0064. Re-tuning
alone moved published models by up to 0.005 AUC. For HIGGS this is the outside field closest in kind (millions of
rows, AUC, gains in the third decimal) and its lesson is that interaction architectures add little over a well-tuned
MLP once baselines are tuned; the larger Avazu gains come from field-wise ID embeddings, which HIGGS does not have.

## Claims
- **Tuned models differ little** (Abstract): "with sufficient hyper-parameter search and model tuning, many deep models
  have smaller differences than expected." Sec. Results Analysis (l.598): "IPNN, DeepFM, DCN, xDeepFM, and ONN all
  achieve the same level of accuracy ($\sim$0.814 AUC) on Criteo, while DNN, DeepFM, DCN and xDeepFM attain comparable
  performance on Avazu." *Shown* (Table `tab:benchmarking`), single runs without spread.
- **Hundreds of tuning runs did not separate DCN from DeepFM** (Sec. Results Analysis, l.598): "we run DCN for 544 and
  496 experiments on Criteo\_x4\_002 and Avazu\_x4\_002 respectively, yet only make indistinguishable differences
  compared to DeepFM." *Shown*.
- **Re-tuning moves results by up to 0.005 AUC** (Sec. Model retuning, l.609): "After model retuning, we achieve quite
  large improvements (up to 5\textperthousand) over the original hyper-parameters, considering that 1\textperthousand
  ~improvement is deemed to be significantly practical." *Shown* (Table `tab:retuning`).
- **0.001 AUC is the field's practical threshold** (Sec. Evaluation metrics, l.455): "an improvement of AUC at 0.001
  level is generally considered as practically significant for an industrial CTR prediction task". *Stated* (citing
  Google, Microsoft and Huawei papers).
- **Newer is not better** (Sec. Results Analysis, l.600): "there is no obvious pattern on model performance
  improvement. Some recent models only obtain diminished improvements and sometimes even lead to performance drops."
  *Shown* (Fig. `fig:comparison`).
- **Tuning factors** (Sec. Key Factors to Performance Tuning, l.613-624): large batches ("a large batch size usually
  results in faster training and better performance. For example, we set it to 10000"), regularization weight and
  dropout ("They have a large impact"), and "In some cases, adding batch normalization between hidden layers of a DNN
  model can further boost prediction performance." *Stated* from their tuning experience; no ablation table.

## Methods and algorithms
Grid search per model (tuned group by group: important hyper-parameters first), then the test score of the best
validation configuration; 24 models from LR and FM to attention (AutoInt+, InterHAt), convolution (CCPM, FGCNN),
graph (FiGNN) and cross networks (DCN, xDeepFM); the FuxiCTR toolkit (Sec. Benchmarking toolkit).

## Mathematical formulations
BCE / logloss (Eq. `equ:bce`, Sec. Loss Function); AUC as the probability that a random positive outranks a random
negative (Sec. Evaluation metrics).

## Architecture
Embedding + interaction models; embedding dimension fixed at 16 or 40 for all models in a setting (Sec. Training
details, l.464). DNN = embeddings concatenated into an MLP.

## Training protocol and hyperparameters
- Data and splits: Criteo (46M instances, 39 fields, 26% positives) and Avazu (40M, 24 fields, 17% positives)
  (Table `tab:Data Statis`); random 8:1:1 train/validation/test split with seed 2018, reusing AutoInt's code (Sec. Data
  splitting, l.437). *Stated*.
- Numeric features (Criteo's 13): discretized to floor(log^2(x)) for x > 2, following the Criteo contest winner, which
  "yields much better performance" than normalizing (Sec. Data preprocessing, l.442). *Stated*.
- Optimizer and schedule: lr 1e-3 by default, Reduce-LR-on-Plateau (factor 10), early stopping after 2-3 epochs without
  validation improvement; batch 10000 unless out of memory (Sec. Training details, l.464). *Stated*. Optimizer name:
  *unknown* from the sections read (FuxiCTR defaults to Adam: *inferred*, not checked).
- Tuning: regularization weight 0-1 in 10x steps, layers and units "exhaustively", batch norm on or off; on average 73
  runs per model (l.464). *Stated*.
- Seeds and uncertainty: one reported number per model and setting; no spread. *Inferred* from Table
  `tab:benchmarking` (no ± anywhere).
- Training length: mostly 1-9 epochs (Time x Epochs column). *Stated* in the table.

## Published results
Test AUC (%), Table `tab:benchmarking` (l.471-560), single runs, best of the grid on validation:
| Model | Criteo_x4 dim 16 | Criteo_x4 dim 40 | Avazu_x4 dim 16 | Avazu_x4 dim 40 |
|---|---|---|---|---|
| LR | 79.34 | 79.36 | 77.75 | 78.04 |
| DNN | 81.40 | 81.12 | 79.28 | 79.59 |
| WideDeep | 81.42 | 81.29 | 79.29 | 79.57 |
| DeepFM | 81.43 | 81.41 | 79.30 | 79.62 |
| DCN | 81.44 | 81.41 | 79.31 | 79.65 |
| xDeepFM | 81.43 | 81.44 | 79.33 | 79.67 |
| AutoInt+ | 81.32 | 81.34 | 79.02 | 79.53 |
| ONN | 81.48 (best) | 81.41 | 79.92 (best) | 80.01 |
| FiBiNET | 81.31 | 81.34 | 79.53 | 80.03 (best) |
Re-tuning (Table `tab:retuning`, l.564-590), AUC % reported -> rerun -> retuned, Criteo_x4: AutoInt+ 80.83 -> 80.92
-> 81.34; FiGNN 80.62 -> 80.89 -> 81.41; FiBiNET 81.03 -> 80.88 -> 81.34; AFN+ 80.74 -> 80.84 -> 81.34.
Not HIGGS: nothing added to `benchmarks/`.

## Ambiguities and reproduction notes
1. No seeds or confidence intervals: differences of 0.0002-0.0004 AUC between models on Criteo (40M rows, about 4.6M
   test rows) are near the evaluation and seed noise one would expect, so the ranking within the top group is not
   established; the paper itself calls them "indistinguishable" (l.598).
2. The DNN at dimension 40 (81.12) is below the DNN at dimension 16 (81.40) on Criteo, while most interaction models
   hold their level; the gap between the tuned DNN and the best model is therefore setting-dependent (+0.0008 at dim 16,
   +0.0032 at dim 40).
3. Avazu's larger gains (ONN and FiBiNET, +0.0044 to +0.0064 over the DNN) come from models with field-aware or
   bilinear embedding interactions on purely categorical, high-cardinality fields. HIGGS has 28 dense continuous columns
   and no categorical fields, so the Criteo numbers are the closer analogue.
4. Later BARS versions (arXiv v8 is the version read) and FuxiCTR may report other numbers; only this version's tables
   were read.

## Ideas to test
- **Feature-interaction layers (DCN-style crosses, FM-style products) on HIGGS: low prior.** On Criteo, the dataset
  with dense numeric fields, the whole tuned field sits within +0.0008 AUC of a tuned DNN (Table `tab:benchmarking`).
  The analogue of the large Avazu gains would need ID fields that HIGGS lacks. If tried, the control must be the tuned
  E035 MLP and the margin must exceed about 0.0005 over three seeds.
- **Baseline-tuning lesson:** re-tuning moved published CTR models by up to 0.005 AUC (`tab:retuning`); any outside
  architecture screened here should get the same tuning budget as the MLP it is compared with.
- **Numeric preprocessing:** the Criteo winners discretized numeric fields (floor(log^2 x)); for HIGGS's continuous
  kinematics this is a lossy transform and has no evidence of helping; per-feature embeddings (card arxiv:2203.05556)
  are the continuous analogue and were not better on the 500k-row HIGGS subsample (agenda Next up 2g).

## Citation

```bibtex
@InProceedings{Zhu2020OpenBF,
 author = {Jieming Zhu and Jinyang Liu and Shuai Yang and Qi Zhang and Xiuqiang He},
 booktitle = {Proceedings of the 30th ACM International Conference on Information \& Knowledge Management},
 title = {Open Benchmarking for Click-Through Rate Prediction},
 year = {2021}
}
```

---
type: paper
id: arxiv:2002.07971
title: 'Gradient Boosting Neural Networks: GrowNet'
authors: [Sarkhan Badirli, Xuanqing Liu, Zhengming Xing, Avradeep Bhowmik, Khoa Doan,
  Sathiya S. Keerthi]
year: 2020
venue: null
doi: null
url: https://arxiv.org/abs/2002.07971v2
code: null
datasets: [HIGGS (UCI)]
tags: [tabular, higgs, boosting, mlp, context]
relevance: low
status: read
ingested: '2026-12-10'
version: v2
categories: [cs.LG, stat.ML]
source_sha256: c0c90b449c735f84d70795af6647962d9bd100e7067afa693bed072e0bc3f40a
---

## TL;DR

> Abstract (verbatim): A novel gradient boosting framework is proposed where shallow neural networks are employed as ``weak learners''. General loss functions are considered under this unified framework with specific examples presented for classification, regression, and learning to rank. A fully corrective step is incorporated to remedy the pitfall of greedy function approximation of classic gradient boosting decision tree. The proposed model rendered outperforming results against state-of-the-art boosting methods in all three tasks on multiple datasets. An ablation study is performed to shed light on the effect of each model components and model hyperparameters.

Boosted ensembles of shallow MLPs (two hidden layers of 16 units, Adam, batch norm, one epoch per weak learner)
reach test AUC 0.8510 on HIGGS with all training data, against 0.8304 for XGBoost; a 10-hidden-layer DNN trained
1000 epochs on a 1M-row HIGGS subset reaches 0.8342. For I001 this is context, not a reproduction: a short-training,
modern-optimizer MLP family on (nearly) full HIGGS stays well below the 0.885 of Baldi et al., on a different split.

## Claims
- **GrowNet beats XGBoost on full HIGGS.** "GrowNet clearly outperforms XGBoost using all the data." (Sec. Experiments,
  Results, "Classification"); Table `tab: cls_results`: XGBoost 0.8304, GrowNet (all data) 0.8510, GrowNet
  (data sampling 10%) 0.8439, GrowNet (data sampling 1%) 0.8180. *Shown*, single numbers without spread for HIGGS.
- **A plain deep MLP trained long on 1M rows is below GrowNet.** "The best DNN (with 10 hidden layers) produced
  0.8342 on Higgs 1M data in 1000 epochs, and each epoch took 11 seconds. The DNN achieved this score (its best) at
  epoch 900." (Sec. Ablation study, "GrowNet versus DNN"). *Shown*; the DNN's width, optimizer and schedule are not
  given.
- **Each weak learner trains one epoch.** "We trained each predictive function for just 1 epoch, and the entire model
  is also trained for 1 epoch during the corrective step using stochastic gradient descent with the Adam optimizer."
  (Appendix, "Hyperparameters of GrowNet").

## Methods and algorithms
Gradient boosting with shallow MLPs as weak learners, plus a "fully corrective step" (Abstract) in which "the entire
model is also trained for 1 epoch" (Appendix, "Hyperparameters of GrowNet"). The Model section was not read.

## Mathematical formulations
Not needed for I001.

## Architecture
Weak learner: MLP with two hidden layers; for HIGGS "multilayer perceptrons with two hidden layers of 16 units",
30 weak learners (Sec. Experiments, Results, "Classification").

## Training protocol and hyperparameters
| item | value | status |
|---|---|---|
| data | "Higgs Bozon", N = 10M, 28 features (Appendix, Table `tab: datasets`) | stated |
| split | "Following the same data split on Higgs data from the XGBoost paper" (Appendix, "Classification on Higgs-1M"); row ranges and test size not given in this paper | stated by reference; exact rows unknown |
| optimizer | Adam, lr 0.005, L2 0.001, batch 2048 (Appendix, "Hyperparameters of GrowNet") | stated |
| normalization, activation | batch norm on hidden layers; Leaky ReLU hidden, ReLU penultimate (Appendix) | stated |
| epochs | 1 per weak learner plus 1 per corrective step (Appendix) | stated |
| model selection | number of weak learners at test time chosen on validation; 30 in all HIGGS runs (Results) | stated |
| runs | not stated for HIGGS (5 iterations stated only for regression and ranking tables) | unknown |
| DNN baseline | 5, 10, 20, 30 hidden layers on Higgs-1M; best 10 layers; width, optimizer, schedule not given | unknown |

## Published results
- Table `tab: cls_results` (Sec. Experiments, Results), test AUC on HIGGS: XGBoost 0.8304; GrowNet all data 0.8510,
  10% sampling 0.8439, 1% sampling 0.8180. No spread or run count.
- Sec. "GrowNet versus DNN": DNN with 10 hidden layers, Higgs-1M, 0.8342 after 1000 epochs (best at epoch 900);
  GrowNet on Higgs-1M 0.8401 (also Table `tab:higgs_1m_exp`, with AdaNet 0.8143 and XGBoost 0.8304).
- Not added to `benchmarks/higgs_baldi2014.yaml`: different split, test set and models; not comparable with
  Table 1 of arXiv:1402.4735.

## Ambiguities and reproduction notes
- The HIGGS split is defined only by reference to the XGBoost paper; Table `tab: cls_results` and Table
  `tab:higgs_1m_exp` both list XGBoost 0.8304, once for all data and once for Higgs-1M, so it is unclear which
  training size the XGBoost number belongs to.
- The DNN baseline is under-specified (no width, optimizer, learning rate or schedule).

## Ideas to test
None for I001 directly. It shows only that MLP-family models trained briefly with Adam and batch norm land near 0.85
on HIGGS, well below 0.885; it does not isolate training length, architecture or split as the reason.

## Citation

```bibtex
@article{Badirli2020Gradient,
  title = {Gradient Boosting Neural Networks: GrowNet},
  author = {Sarkhan Badirli and Xuanqing Liu and Zhengming Xing and Avradeep Bhowmik and Khoa Doan and Sathiya S. Keerthi},
  year = {2020},
  eprint = {2002.07971},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG}
}
```

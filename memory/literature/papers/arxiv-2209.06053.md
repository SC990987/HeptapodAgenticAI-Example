---
type: paper
id: arxiv:2209.06053
title: Towards Understanding the Overfitting Phenomenon of Deep Click-Through Rate
  Prediction Models
authors: [Zhao-Yu Zhang, Xiang-Rong Sheng, Yujing Zhang, Biye Jiang, Shuguang Han,
  Hongbo Deng, Bo Zheng]
year: 2022
venue: CIKM 2022
doi: null
url: https://arxiv.org/abs/2209.06053v1
code: null
datasets: [Alibaba production CTR (10.07M rows), Amazon book, Taobao]
tags: [ctr, large-tabular, multi-epoch-overfitting, adam, auc]
relevance: medium
status: read
ingested: '2026-12-14'
version: v1
categories: [cs.IR, cs.AI, cs.LG]
source_sha256: a4dd17bce3034b1ab172a26555d0c56a0bd0c02a70bc600daa11d41a9700959c
bibtex_source: s2
---

## TL;DR

> Abstract (verbatim): Deep learning techniques have been applied widely in industrial recommendation systems. However, far less attention has been paid to the overfitting problem of models in recommendation systems, which, on the contrary, is recognized as a critical issue for deep neural networks. In the context of Click-Through Rate (CTR) prediction, we observe an interesting one-epoch overfitting problem: the model performance exhibits a dramatic degradation at the beginning of the second epoch. Such a phenomenon has been witnessed widely in real-world applications of CTR models. Thereby, the best performance is usually achieved by training with only one epoch. To understand the underlying factors behind the one-epoch phenomenon, we conduct extensive experiments on the production data set collected from the display advertising system of Alibaba. The results show that the model structure, the optimization algorithm with a fast convergence rate, and the feature sparsity are closely related to the one-epoch phenomenon. We also provide a likely hypothesis for explaining such a phenomenon and conduct a set of proof-of-concept experiments. We hope this work can shed light on future research on training more epochs for better performance.

Summary: in click-through-rate prediction, deep models trained with Adam lose test AUC abruptly at the start of the
second epoch ("one-epoch phenomenon"). On a 10,073,072-row production set with batch 1024, Adam at lr 1e-3 and BCE,
the setting closest to this project's found so far, the authors trace it to sparse ID features (embeddings of IDs seen
about 11-23 times) feeding an MLP that adapts quickly to already-seen rows. Model size, activation, batch size,
weight decay and dropout did not change it; fast optimizers (Adam, RMSprop) made it worse than SGD. HIGGS has no ID
features, so the mechanism does not transfer; the optimizer finding is the transferable part.

## Claims
- **Fast optimizers are more prone** (Sec. "Optimization Algorithm", l.435-441): "Compared to SGD, Adam and RMSprop
  show faster convergence rates in most of the cases, while they are more prone to the one-epoch phenomenon. We
  further observe that the learning rate may also be connected with the one-epoch problem. With an extremely small
  learning rate, such a phenomenon is less obvious, but it is at the expense of model performance." *Shown* (Fig.
  `fig:model_optimizer`, curves only).
- **Weight decay and dropout did not help** (Sec. "Weight Decay and Dropout", l.446): "We find that the weight decay
  algorithm neither improves the model performance nor helps alleviate the one-epoch problem."; (l.463-467) "we
  observe that dropout does not help solve the one-epoch problem." *Shown* (Fig.
  `fig:model_structure_weight_decay_dropout`); the decay values are in the figure only.
- **Batch size and activation did not matter** (Sec. "Batch Size", l.410): "changing batch sizes does not help
  alleviate the one-epoch problem"; activation "almost has no influence" (Sec. "Activation Function"). *Shown*.
- **Sparse ID features are the cause** (Sec. "Feature-Related Factors", l.509): "when the model does not use item ID
  and history item IDs, the one-epoch phenomenon does not occur. However, it leads to worse performance". Logistic
  regression on the same features does not show it (Sec. "Model Structure"). *Shown*.
- **The MLP adapts to seen rows** (Sec. "Fast Adaptation to the Trained Samples", l.669): "only fine-tuning the MLP
  layers leads to the one [epoch] phenomenon. Only fine-tuning the embedding layer, i.e., freezing the MLP layers after
  the first epoch, alleviates the one-epoch phenomenon." *Shown*.
- **Summary** (Sec. "Summary and Discussion", l.518): "the model structure, optimization algorithm with a fast
  convergence rate (e.g., Adam optimizer with a large learning rate), and large feature sparsity (e.g., using
  fine-grained features like item IDs) are closely related to the one-epoch phenomenon." *Stated* as a synthesis.

## Methods and algorithms
Ablations of one factor at a time on a fixed Embedding + MLP model, reading test AUC per epoch; sparsity reduced by
filtering or hashing IDs; A-distance between trained and untrained samples' embedding distributions; per-layer update
magnitudes; partial fine-tuning after epoch 1 (Secs. "The Anatomy of One-Epoch Phenomenon" and "Hypothesis").

## Mathematical formulations
Their weight decay (Eq. `eqn:weight_decay`, l.444-446): theta_{t+1} = theta_t - alpha grad f(theta_t) - lambda
theta_t, i.e. a decay not multiplied by the learning rate.

## Architecture
Embedding (dimension 8 per feature field) + MLP 200-80-1 with Dice activation and a sigmoid output; mean pooling over
the behaviour sequence (Appendix "Settings", l.773-781).

## Training protocol and hyperparameters
- Data: production set from Alibaba display advertising, "about 1\% of 1-day samples for training and 0.1\% of the
  next-day samples for testing", 7 feature fields, "10,073,072 samples and 22,106,604 different IDs in total"
  (Appendix "Data Sets", l.735-737); public Amazon book (150,016 samples) and Taobao (987,648 samples). *Stated*.
- Optimizer: Adam, lr 1e-3, BCE loss; batch 1024 (production), 128 (Amazon book), 512 (Taobao) (l.773-781). *Stated*.
- Metric: test AUC per epoch (user-weighted AUC for the online model, Sec. "The One-Epoch Phenomenon"). *Stated*.
- Seeds and uncertainty: *unknown* (curves only).

## Published results
Curves only; no tabulated AUC values in the sections read. Not HIGGS; nothing added to `benchmarks/`. Data facts
(Table `tab:production_feature_field_entropy`): item_ID 880,613 unique values, mean 11 occurrences; his_item_ID
21,925,711 unique, mean 23.

## Ambiguities and reproduction notes
1. **The mechanism does not transfer to HIGGS.** The one-epoch drop needs fine-grained ID features whose embeddings
   let the MLP recognize rows it has seen (l.509, l.669). HIGGS has 28 continuous inputs and no IDs; its decline is
   gradual over epochs 11-29 (I002), not a step at the start of epoch 2.
2. The weight decay tried here is decoupled from the gradient and cited to AdamW (Eq. `eqn:weight_decay`, l.441-446:
   theta_{t+1} = theta_t - alpha grad f(theta_t) - lambda theta_t), but lambda is not multiplied by the learning rate
   as in torch's AdamW, and its values appear only in a figure; "weight decay did not help" therefore cannot be mapped
   to the EMA timescales of card arxiv:2405.13698. (Corrected 2026-12-14: this note had said the decay was not
   decoupled.)
3. What does transfer is the optimizer observation: in a 10M-row, batch-1024, BCE/AUC setting, Adam and RMSprop
   overfit across epochs more readily than SGD (l.435-441).

## Ideas to test
- **I002: supporting evidence for the optimizer arm, not a fix by itself (2026-12-14).** The SGD-momentum arm proposed
  on card arxiv:1705.08292 gains a second, closer source: on 10M rows at batch 1024 with BCE and AUC, Adam overfit
  across epochs more than SGD (l.435-441). A small learning rate removed the effect only at a loss of performance,
  which matches I002's lr 1e-3 arm (largest decline, +0.0127 / +0.0122) only partly, since there the larger lr
  (4e-3) declined least. Their negative results for weight decay and dropout (l.446, l.463-467) concern a different
  mechanism (Ambiguity 1), at decay values the text does not give (Ambiguity 2), so they weigh only weakly against
  those arms here.
- **I003:** no bearing.

## Citation

```bibtex
@inproceedings{Zhang2022TowardsUT,
  title = {Towards Understanding the Overfitting Phenomenon of Deep Click-Through Rate Models},
  author = {Zhao-Yu Zhang and Xiang-Rong Sheng and Yujing Zhang and Biye Jiang and Shuguang Han and Hongbo Deng and Bo Zheng},
  booktitle = {Proceedings of the 31st ACM International Conference on Information and Knowledge Management (CIKM '22)},
  pages = {2671--2680},
  doi = {10.1145/3511808.3557479},
  year = {2022},
  eprint = {2209.06053},
  archivePrefix = {arXiv}
}
```

---
type: paper
id: arxiv:2106.01342
title: 'SAINT: Improved Neural Networks for Tabular Data via Row Attention and Contrastive
  Pre-Training'
authors: [Gowthami Somepalli, Micah Goldblum, Avi Schwarzschild, C. Bayan Bruss, Tom
    Goldstein]
year: 2021
venue: null
doi: null
url: https://arxiv.org/abs/2106.01342v1
code: null
datasets: []
tags: [tabular, attention, no-higgs]
relevance: low
status: read
ingested: '2026-12-13'
version: v1
categories: [cs.LG, cs.AI, stat.ML]
source_sha256: 009fdfc84b68fd3b9335f5cb13e8fc11a3cb59f26428828705402ff59f015e48
---

## TL;DR

> Abstract (verbatim): Tabular data underpins numerous high-impact applications of machine learning from fraud detection to genomics and healthcare. Classical approaches to solving tabular problems, such as gradient boosting and random forests, are widely used by practitioners. However, recent deep learning methods have achieved a degree of performance competitive with popular techniques. We devise a hybrid deep learning approach to solving tabular data problems. Our method, SAINT, performs attention over both rows and columns, and it includes an enhanced embedding method. We also study a new contrastive self-supervised pre-training method for use when labels are scarce. SAINT consistently improves performance over previous deep learning methods, and it even outperforms gradient boosting methods, including XGBoost, CatBoost, and LightGBM, on average over a variety of benchmark tasks.

Summary: SAINT embeds every feature, then alternates self-attention over features with "intersample attention" over
the rows of a batch, and optionally pre-trains with contrastive and denoising losses (CutMix and mixup in embedding
space). It is evaluated with AUROC on 16 datasets of up to 495,141 rows; HIGGS is not among them. The HIGGS figure
of 88.3 attributed to SAINT exists only in the survey card `arxiv:2110.01889` (5-fold CV, its own protocol). Kept as
a negative-scope card: the method is expensive and its pre-training gains vanish when all data are labelled.

## Claims

- **Intersample attention** (Sec. "Intersample attention", source l.216): "the attention is computed across different
  data points (rows of a tabular data matrix) in a given batch rather than just the features of a single data point."
  Motivation (l.218): "When a feature is missing or noisy in one row, intersample attention enables SAINT to borrow the
  corresponding features from other similar data samples in the batch."
- **Pre-training is not useful with full labels** (Sec. Results, semi-supervised, l.372): "when all the training data
  samples are labeled, pre-training does not contribute appreciably, hence the results with and without pre-training
  are fairly close."
- **Batch size barely matters for intersample attention** (App., l.875): "the variance in AUROC is minimal when
  varying the batch size from 32 to 256."

## Methods and algorithms

Stage equations (eq. sa_block_apply and isa_block_apply, l.189-193): z1 = LN(MSA(E(x))) + E(x), z2 = LN(FF1(z1)) + z1,
z3 = LN(MISA({z2_i}, i = 1..b)) + z2, r = LN(FF2(z3)) + z3; L stages. Variants SAINT-s (self-attention only) and
SAINT-i (intersample only) (l.321).

## Mathematical formulations

See the stage equations above (l.189-193).

## Architecture

d = 32 embedding for most datasets, L = 6 (SAINT-s), h = 8 heads, attention dropout 0.1, feed-forward dropout 0.8 in
SAINT-i and SAINT (App. "Complete training details", l.745).

## Training protocol and hyperparameters

| Item | Value | Status |
|---|---|---|
| Datasets | 14 binary + 2 multiclass, 200 to 495,141 samples; no HIGGS (l.319) | stated |
| Split | 65% / 15% / 25% train / validation / test (l.331) | stated |
| Metric | AUROC for binary tasks (l.329) | stated |
| Optimizer | AdamW, beta1 0.9, beta2 0.999, decay 0.01, lr 1e-4, batch 256 (l.331) | stated |
| Pre-training | CutMix p = 0.3, mixup alpha = 0.2, lambda_pt = 10, tau = 0.7 (l.331) | stated |
| Hardware | one RTX 2080 Ti; runs of 5 minutes to 6 hours (l.743) | stated |

## Published results

No HIGGS result in this paper. Results on its own datasets were not copied because none is HIGGS-like at scale.

## Ambiguities and reproduction notes

1. The SAINT HIGGS value in the survey card `arxiv:2110.01889` (88.3 AUC %) comes from that survey's own protocol
   (5-fold CV), not from this paper.
2. Intersample attention makes a prediction depend on the other rows in the batch; evaluation therefore depends on
   batch composition, which complicates a fixed-test-set AUC comparison.

## Ideas to test

None for this project. Cost per row is that of a transformer over 28 feature tokens plus attention over the batch,
far above the project's MLPs on MPS at 10M rows, and pre-training brings no gain with full labels (l.372).

## Citation

```bibtex
@article{Somepalli2021Saint,
  title = {SAINT: Improved Neural Networks for Tabular Data via Row Attention and Contrastive Pre-Training},
  author = {Gowthami Somepalli and Micah Goldblum and Avi Schwarzschild and C. Bayan Bruss and Tom Goldstein},
  year = {2021},
  eprint = {2106.01342},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG}
}
```

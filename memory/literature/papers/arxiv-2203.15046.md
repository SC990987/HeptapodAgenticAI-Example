---
type: paper
id: arxiv:2203.15046
title: 'AUC Maximization in the Era of Big Data and AI: A Survey'
authors: [Tianbao Yang, Yiming Ying]
year: 2022
venue: ACM Computing Surveys 55
doi: null
url: https://arxiv.org/abs/2203.15046v3
code: null
datasets: [survey]
tags: [auc-maximization, survey, surrogate-loss, consistency, class-imbalance]
relevance: medium
status: read
ingested: '2026-12-19'
version: v3
categories: [cs.LG, cs.AI, math.OC, stat.ML]
source_sha256: e73543cbad3a4041fdca6392fe4ea42308c65ebc5e61e25d4c89ed350389f2de
bibtex_source: s2
---

## TL;DR


> Abstract (verbatim): Area under the ROC curve, a.k.a. AUC, is a measure of choice for assessing the performance of a classifier for imbalanced data. AUC maximization refers to a learning paradigm that learns a predictive model by directly maximizing its AUC score. It has been studied for more than two decades dating back to late 90s and a huge amount of work has been devoted to AUC maximization since then. Recently, stochastic AUC maximization for big data and deep AUC maximization for deep learning have received increasing attention and yielded dramatic impact for solving real-world problems. However, to the best our knowledge there is no comprehensive survey of related works for AUC maximization. This paper aims to address the gap by reviewing the literature in the past two decades. We not only give a holistic view of the literature but also present detailed explanations and comparisons of different papers from formulations to algorithms and theoretical guarantees. We also identify and discuss remaining and emerging issues for deep AUC maximization, and provide suggestions on topics for future work.

Summary: a survey of AUC maximization from full-batch to deep (DAM) methods. Its motivation throughout is class
imbalance ("a measure of choice for assessing the performance of a classifier for imbalanced data"); it lists which
pairwise surrogates are consistent for AUC (logistic, square, squared hinge, exponential: consistent; hinge: not) and
notes that optimizing an AUC loss end-to-end does not by itself give better features, hence the two-stage practice
(cross-entropy, then AUC fine-tuning). For HIGGS (balanced, 10M rows) it gives no reason to expect an AUC loss to beat
cross-entropy; it is the reference for the consistency and two-stage statements.

## Claims
- **AUC maximization targets imbalance** (Abstract): "Area under the ROC curve, a.k.a. AUC, is a measure of choice for
  assessing the performance of a classifier for imbalanced data." (Introduction, l.336): "accuracy can be misleading
  when the data is imbalanced ... AUC is a more informative measure than accuracy for imbalanced data. However, studies
  show that algorithms that maximize accuracy of a model does not necessarily maximize the AUC score". *Stated*.
- **Consistency of pairwise surrogates** (Sec. Objectives based on a Pairwise Surrogate Loss, l.500): "a pairwise
  surrogate loss $\ell(\cdot)$ is called consistent if optimizing the surrogate loss with infinite amount of data gives
  a solution to optimizing the original AUC score." Table `tab:loss` (l.520-535): square, squared hinge, logistic and
  exponential "Consistent"; hinge "Non-consistent". *Stated* from cited theory.
- **End-to-end AUC losses do not learn better features; two-stage practice** (Sec. Other Issues, Feature Learning,
  l.1199-1203): "It is shown that directly optimizing the AUC loss from scratch does not necessarily yield better
  feature representations ... A practice of DAM uses a two-stage approach: the first stage is to learn the encoder
  network by optimizing the traditional cross-entropy loss and the second stage is to fine tune the encoder network and
  to learn the classifier by DAM". *Stated*, citing card arxiv:2012.03173 and Yuan et al. 2022 (not carded).

## Methods and algorithms
Review: pairwise surrogate, min-max and composite objectives; full-batch, online, stochastic and deep algorithms;
partial AUC; applications (medical imaging, molecules, fraud) and a benchmark/library section (LibAUC).

## Mathematical formulations
Pairwise objective min_w E[l(f_w(x_-) - f_w(x_+))] over positive-negative pairs (Sec. Surrogate Objectives).

## Architecture
Not applicable (survey).

## Training protocol and hyperparameters
Not applicable (survey); no experiments of its own read.

## Published results
None of its own; Table of benchmark datasets for DAM (l.1125) lists best reported results from other papers (not
read in detail). Nothing added to `benchmarks/`.

## Ambiguities and reproduction notes
1. Consistency is an infinite-data statement for the AUC; it does not rank losses at finite data. Cross-entropy is not
   in Table `tab:loss` because it is not a pairwise loss; that its minimizer (the posterior) also maximizes AUC is
   standard theory, not a claim of this survey (not carded here).
2. The survey's applications are imbalanced by design (CheXpert 20%, Melanoma 7%, PatchCamelyon made 1%); none is
   balanced.

## Ideas to test
- None beyond card arxiv:2012.03173: an AUC loss on HIGGS would be a low-prior fine-tuning screen or an ensemble
  diversifier.

## Citation

```bibtex
@Article{Yang2022AUCMI,
 author = {Tianbao Yang and Yiming Ying},
 booktitle = {ACM Computing Surveys},
 journal = {ACM Computing Surveys},
 pages = {1 - 37},
 title = {AUC Maximization in the Era of Big Data and AI: A Survey},
 volume = {55},
 year = {2022}
}
```

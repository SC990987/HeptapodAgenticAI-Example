---
type: paper
id: arxiv:2107.11609
title: A Model-Agnostic Algorithm for Bayes Error Determination in Binary Classification
authors: [Umberto Michelucci, Michela Sperti, Dario Piga, Francesca Venturini, Marco
    A. Deriu]
year: 2021
venue: Algorithms 14
doi: null
url: https://arxiv.org/abs/2107.11609v1
code: null
datasets: [Framingham Heart Study]
tags: [bayes-error, max-auc, categorical-features, ceiling]
relevance: medium
status: read
ingested: '2026-12-19'
version: v1
categories: [cs.LG, cs.AI, stat.ML]
source_sha256: b967374224f27aefa98c8b81c4bcb9b4422b5bac94112fdbf8b420ec3906f2f7
bibtex_source: s2
---

## TL;DR


> Abstract (verbatim): This paper presents the intrinsic limit determination algorithm (ILD Algorithm), a novel technique to determine the best possible performance, measured in terms of the AUC (area under the ROC curve) and accuracy, that can be obtained from a specific dataset in a binary classification problem with categorical features {\sl regardless} of the model used. This limit, namely the Bayes error, is completely independent of any model used and describes an intrinsic property of the dataset. The ILD algorithm thus provides important information regarding the prediction limits of any binary classification algorithm when applied to the considered dataset. In this paper the algorithm is described in detail, its entire mathematical framework is presented and the pseudocode is given to facilitate its implementation. Finally, an example with a real dataset is given.

Summary: The ILD algorithm computes the best ROC curve, and so the maximal AUC, attainable from a dataset with
categorical features by ordering feature-value buckets; on the Framingham data it gives AUC 0.78 against 0.68 for naive
Bayes. With continuous features (HIGGS) almost every bucket holds one event and the algorithm returns a perfect, useless
bound; the authors name categorical features as the first limitation.

## Claims
- **Maximal AUC for categorical features** (Abstract, l.148): determines "the best possible performance, measured in
  terms of the AUC (area under the ROC curve) and accuracy, that can be obtained from a specific dataset in a binary
  classification problem with categorical features {\sl regardless} of the model used." *Shown* (ILD Theorem, l.514).
- **Framingham** (Sec. Application, l.581): "The AUC for the ILD algorithm is 0.78, clearly higher than that for the
  Na\"ive Bayes classifier, namely, 0.68." *Shown*, in-sample on bucketed data.
- **Limitations** (Conclusions, l.616): "The major limitations of the ILD algorithm are firstly the requirement for the
  features to be categorical." and "The ILD algorithm would not give any useful information on a dataset with just one
  observation in each bucket (since it would be a perfect dataset)." *Stated*.

## Methods and algorithms
Aggregate rows into buckets of identical feature values; flip bucket predictions in the order of their positive
fraction to trace the maximal ROC curve (Secs. ILD Algorithm, ILD Theorem).

## Mathematical formulations
Not copied.

## Architecture
Not applicable.

## Training protocol and hyperparameters
Framingham: 100 train/validation splits compared with naive Bayes (l.591). *Stated*.

## Published results
Framingham AUC 0.78 (ILD) and 0.68 (naive Bayes), l.581. No HIGGS data.

## Ambiguities and reproduction notes
1. On HIGGS (inferred): 28 continuous features make nearly every row its own bucket, so the in-sample maximum is AUC 1.
   Binning the features until buckets are populated (even 2 bins per feature gives about 2.7e8 buckets for 11M rows)
   loses information, and the in-sample optimum over sparse buckets overfits.

## Ideas to test
- **None.**

## Citation

```bibtex
@Article{Michelucci2021AMA,
 author = {Umberto Michelucci and Michela Sperti and Dario Piga and Francesca Venturini and Marco A. Deriu},
 booktitle = {Algorithms},
 journal = {Algorithms},
 pages = {301},
 title = {A Model-Agnostic Algorithm for Bayes Error Determination in Binary Classification},
 volume = {14},
 year = {2021}
}
```

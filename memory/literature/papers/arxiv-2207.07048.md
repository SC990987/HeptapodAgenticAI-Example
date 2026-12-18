---
type: paper
id: arxiv:2207.07048
title: Leakage and the Reproducibility Crisis in ML-based Science
authors: [Sayash Kapoor, Arvind Narayanan]
year: 2022
venue: null
doi: null
url: https://arxiv.org/abs/2207.07048v1
code: https://reproducible.cs.princeton.edu
datasets: []
tags: [leakage, duplicates, reproducibility, taxonomy, evaluation, reporting]
relevance: medium
status: read
ingested: '2026-12-18'
version: v1
categories: [cs.LG, cs.AI, stat.ME]
source_sha256: 9a8da6649e4092217d50de46d2fa352dee743f92c0dd54a40c37e9f5748cb800
bibtex_source: arxiv
---

## TL;DR

> Abstract (verbatim): The use of machine learning (ML) methods for prediction and forecasting has become widespread across the quantitative sciences. However, there are many known methodological pitfalls, including data leakage, in ML-based science. In this paper, we systematically investigate reproducibility issues in ML-based science. We show that data leakage is indeed a widespread problem and has led to severe reproducibility failures. Specifically, through a survey of literature in research communities that adopted ML methods, we find 17 fields where errors have been found, collectively affecting 329 papers and in some cases leading to wildly overoptimistic conclusions. Based on our survey, we present a fine-grained taxonomy of 8 types of leakage that range from textbook errors to open research problems. We argue for fundamental methodological changes to ML-based science so that cases of leakage can be caught before publication. To that end, we propose model info sheets for reporting scientific claims based on ML models that would address all types of leakage identified in our survey. To investigate the impact of reproducibility errors and the efficacy of model info sheets, we undertake a reproducibility study in a field where complex ML models are believed to vastly outperform older statistical models such as Logistic Regression (LR): civil war prediction. We find that all papers claiming the superior performance of complex ML models compared to LR models fail to reproduce due to data leakage, and complex ML models don't perform substantively better than decades-old LR models. While none of these errors could have been caught by reading the papers, model info sheets would enable the detection of leakage in each case.

Summary: a survey of leakage across 17 fields and a taxonomy of 8 types; duplicates in a dataset are type L1.4, a
failure of the clean separation of training and test data. Its reporting standard asks whether a dataset has
duplicates and how they are handled. For I007 it names the problem in the terms of ML-based science and supplies the
reporting requirement; it measures nothing about duplicates itself.

## Claims

- **Definition** (Sec. Towards a solution: A taxonomy of data leakage, l.311): "\textit{[L1.4] Duplicates in datasets.}
  If a dataset with duplicates is used for the purposes of training and evaluating an ML model, the same data could
  exist in the training as well as test set." *Definition*.
- **Why it is leakage** (same section, [L1]): "The performance of the model on this data therefore does not reflect how
  well the model would perform on a new test set drawn from the same distribution of data." *Argued*.
- **Where it was found** (Table `table:survey`, l.125-175): L1.4 is marked for three of the 20 surveyed papers (autism
  diagnostics, toxicology, radiology). *Survey*.
- **Reporting requirement** (Appendix, Model info sheets, l.1121): "Model info sheets require details of whether there
  are duplicates in the dataset, and if so, how they are handled (Q10)." *Proposal*.

## Methods and algorithms

Literature survey (Table `table:survey`), taxonomy, model info sheets, and a reproduction of civil-war prediction
papers (not relevant here).

## Mathematical formulations

None.

## Architecture

Not applicable.

## Training protocol and hyperparameters

Not applicable (survey and taxonomy); the civil-war case study was not read.

## Published results

No measurement of the effect of duplicates. Survey counts (abstract): 17 fields, 329 papers, 8 leakage types. Not
HIGGS; nothing added to `benchmarks/`.

## Ambiguities and reproduction notes

1. L1.4 covers exact duplicates; near-copies of the same unit fall under [L3.2] "Nonindependence between train and
   test samples" (same section). HIGGS's byte-identical rows are L1.4.
2. The taxonomy says what to report, not how large the effect is; the size for this project is measured in I007.

## Ideas to test

- **I007 reporting (2026-12-18).** Every report that quotes a HIGGS validation or test AUC states that the file
  repeats background events across the splits, how many evaluation rows have a training twin, and the AUC without
  them (the paper's Q10). Cost: none.

## Citation

```bibtex
@article{Kapoor2022Leakage,
  title = {Leakage and the Reproducibility Crisis in ML-based Science},
  author = {Sayash Kapoor and Arvind Narayanan},
  year = {2022},
  eprint = {2207.07048},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG}
}
```

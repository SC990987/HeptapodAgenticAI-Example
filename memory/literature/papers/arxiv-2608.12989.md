---
type: paper
id: arxiv:2608.12989
title: Balanced Adaptive Prototype Selection for Scalable TabPFN Inference on Large-Scale
  Tabular Data
authors: [Mahboobe Jadid, Melika Rezaye Garkani, Ali Mousavi]
year: 2026
venue: null
doi: null
url: https://arxiv.org/abs/2608.12989v1
code: null
datasets: [HIGGS (up to 1M training rows), SUSY]
tags: [tabpfn, tabular-foundation-model, in-context-learning, context-compression, higgs, prototypes]
relevance: medium
status: read
ingested: '2026-12-19'
version: v1
categories: [cs.LG]
source_sha256: f39056cbf0d76f30274798cb204a7c382909ef10590156747831f25ac573fca4
---

## TL;DR


> Abstract (verbatim): Pretrained tabular foundation models have demonstrated strong predictive capability; however, their application to large-scale datasets remains constrained by the limited inference context. This paper introduces Balanced Adaptive Prototype Selection (BAPS), a framework for constructing compact, information-preserving contexts for scalable TabPFN inference. Without modifying or retraining the pretrained model, BAPS jointly preserves representative structure, informative decision boundaries, local density, class balance, and feature-space diversity. Experiments on the million-row HIGGS and SUSY datasets show that 512 prototypes retain strong predictive performance and reliable calibration, corresponding to an approximately 1,953-fold context compression. All experiments were conducted on an Intel Core i7 CPU with 16 GB RAM and no GPU acceleration. These findings establish effective context construction as a practical mechanism for extending pretrained tabular foundation models to million-scale datasets.

Summary: the original pretrained TabPFN, given 512 prototype rows chosen from up to 1M HIGGS training rows, reads test
ROC-AUC 0.735 (stratified random context) to 0.776 (an ensemble of k-means contexts), five runs, on CPU. That is about
0.12 below this project's single MLP (0.899 val). For HIGGS: the most recent HIGGS result for a tabular foundation model
found; context compression throws away almost all of the 10M rows, which is exactly what this task cannot afford.

## Claims
- **Million-row inference from 512 prototypes** (Abstract): "Experiments on the million-row HIGGS and SUSY datasets show
  that 512 prototypes retain strong predictive performance and reliable calibration, corresponding to an approximately
  1,953-fold context compression." *Shown* (Table `tab:results`), against reduced-context baselines only; no model
  trained on all rows is compared.
- **BAPS Ensemble beats single contexts; k-means ensemble best on HIGGS** (Sec. Predictive Performance under Extreme
  Compression, l.188): "On HIGGS, KMeans Ensemble attains a marginally higher balanced accuracy, but BAPS remains
  superior to every single-context method". *Shown*.
- **Significance** (Sec. Statistical Validation, l.239): "The paired Wilcoxon test with Holm correction confirms that
  the performance improvement of the complete BAPS framework over the strongest single-context baseline is
  statistically significant ($p=0.031$)". *Stated*; the pairs tested are not specified in the text read.

## Methods and algorithms
Prototype selection balancing class shares, representative structure, decision-boundary points, local density and
diversity; several complementary contexts whose TabPFN predictions are averaged ("Ensemble"). Baselines: stratified
random sampling, k-means medoids, k-means ensemble.

## Mathematical formulations
Not read in detail (Sec. Problem Formulation).

## Architecture
"the original pretrained TabPFN model" (Sec. Experimental Setup, l.177, citing Hollmann et al. 2023), i.e. TabPFN v1,
unmodified.

## Training protocol and hyperparameters
- Data: HIGGS and SUSY "with up to one million training instances" (l.175). Which rows, the test split and its size are
  *unknown* from the text.
- Context: 512 prototypes; "all reported results are averaged over five independent runs" (l.182). *Stated*.
- Hardware: "an Intel Core i7 CPU with 16 GB RAM and no GPU acceleration" (Abstract). *Stated*.

## Published results
Table `tab:results` (l.192-216), HIGGS, 512 prototypes, mean of 5 runs: ROC-AUC Stratified Random 0.735; KMeans Medoid
0.758; BAPS-Density 0.755; BAPS Ensemble 0.769; KMeans Ensemble 0.776. Balanced accuracy 0.670-0.703. Inference time
480-1512 s. SUSY ROC-AUC 0.850-0.863.
Not comparable with the paper's protocol (unknown split, at most 1M training rows); not added to `benchmarks/`.

## Ambiguities and reproduction notes
1. The test split, the source of the 1M training rows and the number of test rows are not stated; the AUC is therefore
   a rough level only.
2. TabPFN v1 was pre-trained for at most about 1,000 context rows; TabPFN v2 and later models accept larger contexts
   (cards to be checked: arxiv:2502.05564, arxiv:2506.05584), so this is not the ceiling of foundation models on HIGGS.

## Ideas to test
- **None.** Compressing HIGGS to a few hundred rows costs about 0.12 AUC against a trained MLP; foundation-model routes
  must use most of the 10M rows to matter here.

## Citation

```bibtex
@article{Jadid2026Balanced,
  title = {Balanced Adaptive Prototype Selection for Scalable TabPFN Inference on Large-Scale Tabular Data},
  author = {Mahboobe Jadid and Melika Rezaye Garkani and Ali Mousavi},
  year = {2026},
  eprint = {2608.12989},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG}
}
```

---
type: paper
id: arxiv:2304.04653
title: Do We Train on Test Data? The Impact of Near-Duplicates on License Plate Recognition
authors: [Rayson Laroca, Valter Estevam, Alceu S. Britto, Rodrigo Minetto, David Menotti]
year: 2023
venue: 2023 International Joint Conference on Neural Networks (IJCNN) (Semantic Scholar
  record)
doi: 10.1109/IJCNN54540.2023.10191584
url: https://arxiv.org/abs/2304.04653v2
code: https://raysonlaroca.github.io/supp/lpr-train-on-test/
datasets: [AOLP, CCPD]
tags: [duplicates, train-test-overlap, leakage, evaluation, model-ranking, fair-splits]
relevance: medium
status: read
ingested: '2026-12-18'
version: v2
categories: [cs.CV]
source_sha256: e59bf990bfccade7b8f0b24a01d91e97e06dffd80ec0e3a1b6a3ba3bf5fe8e2a
bibtex_source: s2
---

## TL;DR

> Abstract (verbatim): This work draws attention to the large fraction of near-duplicates in the training and test sets of datasets widely adopted in License Plate Recognition (LPR) research. These duplicates refer to images that, although different, show the same license plate. Our experiments, conducted on the two most popular datasets in the field, show a substantial decrease in recognition rate when six well-known models are trained and tested under fair splits, that is, in the absence of duplicates in the training and test sets. Moreover, in one of the datasets, the ranking of models changed considerably when they were trained and tested under duplicate-free splits. These findings suggest that such duplicates have significantly biased the evaluation and development of deep learning-based models for LPR. The list of near-duplicates we have found and proposals for fair splits are publicly available for further research at https://raysonlaroca.github.io/supp/lpr-train-on-test/

Summary: images of the same licence plate sit in both training and test splits of the two main LPR benchmarks.
Under duplicate-free ("fair") splits six OCR models lose accuracy and, on AOLP, change rank. One fair protocol
(AOLP-Fair-B) keeps the training and validation sets and only removes the duplicated test images, the design that fits
HIGGS. For I007 it is the example where deduplicated evaluation changed which model is best.

## Claims

- **Removal rather than replacement** (Sec. Duplicate-Free Splits for the AOLP and CCPD Datasets, l.504-543): "we cannot
  replace the duplicates with new images due to the risk of selection bias or domain shift"; for AOLP-Fair-B "We kept
  the original training and validation sets and removed the duplicates from the test set; otherwise, one could ask
  whether a potential drop in recognition rate is solely due to the reduction in the number of training examples
  available". *Design*.
- **Accuracy drops** (Sec. Results, l.608-778): on AOLP "the error rates were more than twice as high in the experiments
  conducted under the fair~protocols"; on CCPD "The average recognition rate decreased from $80.3$\% to $77.6$\%".
  *Shown* (Tables `tab:results-aolp-a`, `tab:results-aolp-b`, `tab:results-ccpd`).
- **Ranking changes** (same section): "the ranking of OCR models changed when they were trained and tested under fair
  splits. For example, the CNNG model achieved the best result under the AOLP-B protocol [...] but only reached the
  third-best result under AOLP-Fair-B. Similarly, the ViTSTR-Base model ranked third under the AOLP-A protocol but tied
  for first place with TRBA under AOLP-Fair-A." On CCPD "the ranking of models remained practically the same [...];
  only the fourth and fifth places switched positions." *Shown*.
- **Interpretation** (same section): the duplicates "may have prevented the publication and adoption of more efficient
  LPR models that can generalize as well as other models but fail to memorize duplicates." *Speculation*, after Barz
  et al. (card arxiv:1902.00423).

## Methods and algorithms

Duplicates are images showing the same vehicle or licence plate (Sec. Duplicates, l.356-490). Fair splits: AOLP-Fair-A
re-splits all images 2:1 keeping each vehicle in one set; AOLP-Fair-B keeps training and validation and drops the
duplicated test images; CCPD-Fair re-splits the base subset (l.504-543). Each model is trained by the authors on both
the original and the fair splits.

## Mathematical formulations

"Rel. Gap" = gap / (100% - original accuracy), i.e. relative to the original error (Sec. Results).

## Architecture

Six OCR models: CNNG, Holistic-CNN, Multi-Task (Keras); STAR-Net, TRBA, ViTSTR-Base (PyTorch) (Sec. OCR models,
l.543-566).

## Training protocol and hyperparameters

- Keras models (stated, l.543-566): Adam, lr 1e-3 with ReduceLROnPlateau (patience 3, factor 0.1), batch 64, at most
  100 epochs, early stopping patience 7; hyperparameters "determined through experiments on the validation set".
- PyTorch models (stated): Adadelta (rho 0.99), 300K iterations, batch 128.
- Same protocol on original and fair splits (stated, footnote in Sec. Results).
- Number of runs (unknown): no standard deviations; inferred one run per model and split.

## Published results

AOLP-B against AOLP-B-Fair (Table `tab:results-aolp-b`), recognition rate: CNNG 98.91% / 96.80%; Holistic-CNN 98.42% /
96.30%; Multi-Task 98.42% / 95.29%; STAR-Net 98.47% / 96.46%; TRBA 98.75% / 97.47%; ViTSTR-Base 98.75% / 97.31%.
AOLP-A against AOLP-A-Fair (Table `tab:results-aolp-a`): CNNG 98.88% / 95.63%; Holistic-CNN 96.75% / 93.11%; Multi-Task
97.33% / 93.79%; STAR-Net 98.69% / 95.83%; TRBA 99.18% / 96.94%; ViTSTR-Base 98.74% / 96.94%.
CCPD against CCPD-Fair (Table `tab:results-ccpd`): CNNG 88.24% / 86.93%; Holistic-CNN 77.01% / 75.41%; Multi-Task 83.01% /
81.84%; STAR-Net 78.53% / 73.33%; TRBA 75.83% / 71.48%; ViTSTR-Base 79.06% / 76.37%.
Not HIGGS; nothing added to `benchmarks/`.

## Ambiguities and reproduction notes

1. Near-duplicates here are different photographs of one plate, a looser notion than HIGGS's byte-identical rows.
2. AOLP-Fair-A and CCPD-Fair change the training sets too, so their drops mix duplicate removal with a different
   training set; AOLP-Fair-B (test-only removal) is the clean comparison and the one that applies to I007.
3. Rankings rest on single runs (inferred) with differences of tenths of a percent, so some rank changes may be within
   run-to-run noise.

## Ideas to test

- **I007 (2026-12-18).** Make validation selection rules and reported comparisons use the rows without a training twin
  (training unchanged, as AOLP-Fair-B). In I007 section d no project decision changed sign without the twins; this
  paper shows that close comparisons can change. Cost: none beyond an index.

## Citation

```bibtex
@Article{Laroca2023DoWT,
 author = {R. Laroca and Valter Estevam and A. Britto and R. Minetto and David Menotti},
 booktitle = {IEEE International Joint Conference on Neural Network},
 journal = {2023 International Joint Conference on Neural Networks (IJCNN)},
 pages = {1-8},
 title = {Do We Train on Test Data? The Impact of Near-Duplicates on License Plate Recognition},
 year = {2023}
}
```

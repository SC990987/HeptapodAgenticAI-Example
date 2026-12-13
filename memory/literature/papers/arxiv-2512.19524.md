---
type: paper
id: arxiv:2512.19524
title: Initialization of a Polyharmonic Cascade, Launch and Testing
authors: [Yuriy N. Bakhvalov]
year: 2025
venue: null
doi: null
url: https://arxiv.org/abs/2512.19524v1
code: null
datasets: [HIGGS (UCI)]
tags: [higgs, full-data-auc, single-run]
relevance: low
status: read
ingested: '2026-12-13'
version: v1
categories: [cs.LG, math.NA]
source_sha256: 70a64765cd762840e54dd5a7e72d21ec9830caf3c5158b36b1d509b7842754a8
---

## TL;DR

> Abstract (verbatim): This paper concludes a series of studies on the polyharmonic cascade, a deep machine learning architecture theoretically derived from indifference principles and the theory of random functions. A universal initialization procedure is proposed, based on symmetric constellations in the form of hyperoctahedra with a central point. This initialization not only ensures stable training of cascades with tens and hundreds of layers (up to 500 layers without skip connections), but also radically simplifies the computations. Scalability and robustness are demonstrated on MNIST (98.3% without convolutions or augmentations), HIGGS (AUC approximately 0.885 on 11M examples), and Epsilon (AUC approximately 0.963 with 2000 features). All linear algebra is reduced to 2D operations and is efficiently executed on GPUs. A public repository and an archived snapshot are provided for full reproducibility.

A non-gradient "polyharmonic cascade" (stacked packages of polyharmonic splines) trained on the full HIGGS data
with the first 10.5M rows for training and the last 500,000 for testing. A 20-package cascade (28-200-...-200-1,
21.27M parameters, batch 14,000) reaches test AUC 0.88 at about epoch 160 and fluctuates at 0.884-0.885 around
epoch 500, one run, read off a training curve with no validation split. It is the only other full-HIGGS AUC near
0.885 found in this search, on the paper's test rows but without held-out selection; it does not approach 0.893.
Its long, still-rising curve (train-test AUC gap about 0.012 at epoch 500) is another case of HIGGS rewarding
very long training.

## Claims
- **Full-HIGGS test AUC about 0.885 after 500 epochs (Test 1).** "We see that an AUC of 0.88 on the test set was
  reached at about epoch 160. Around epoch 500, the test AUC fluctuates in the range 0.884 - 0.885. The AUC curves
  for both training and test sets continue to grow (their difference is about 0.012), so it is likely that, if
  training were continued, the 0.885 mark would be confidently surpassed." (Section HIGGS, Test (HIGGS) 1, PDF
  p.29; curves in Figs. 12-13, p.28). *Shown* as a curve; the numbers are read from it by the author.
- **Split.** "It contains 11 million examples with 28 input features (the first 10.5 million were used for
  training and the last 500,000 for testing)." (Section HIGGS, p.27).
- **Log-transforming skewed features did not help in the end (Test 2).** Logarithms of 13 features gave "a
  short-term improvement in learning speed during roughly the first 50 epochs. Later, by epoch 500, the effect
  becomes the opposite. By the end of training, the test AUC fluctuates around 0.883." (Test (HIGGS) 2, p.29).
- **No overfitting over 500 epochs.** "No overfitting behavior - where the training AUC continues to increase while
  the test AUC begins to decrease - is observed over the training horizon shown." (p.29).
- **Literature context given by the author (not checked here).** The conclusion compares with "a CNN applied to
  visualized event data (AUC 0.904) [1]" (Conclusions, p.33-34), where [1] is "Apostolatos, A., & Bronner, L.
  (2017). Identifying the Higgs boson with convolutional neural networks. Presentation." (References, p.34). That
  source is a presentation with no arXiv record; its protocol is unknown and it has no card.

## Methods and algorithms
Packages of polyharmonic splines defined on hyperoctahedral "constellations" of key points, cascaded layer by layer
and trained "without gradient descent" (keywords, p.1) by the series' own update rule; alpha controls the learning
rate ("the larger alpha, the slower the learning", p.6). Not read in detail.

## Mathematical formulations
Not needed for this project.

## Architecture
"a cascade of 20 packages (layers) with architecture 28-200-200-...-200-200-1", initialization (50), "21.27
million trainable parameters", alpha = 1000, batch size 14,000 (Section HIGGS, p.27).

## Training protocol and hyperparameters
| item | value | status |
|---|---|---|
| data | HIGGS (UCI), 11M rows, 28 features (p.27) | stated |
| split | first 10.5M rows train, last 500k test (p.27) | stated; the test rows equal those of arXiv:1402.4735, the training rows include its validation rows |
| validation, model selection | none described; the test AUC is plotted every epoch | stated by omission; no held-out selection (inferred) |
| preprocessing | Test 1: "Only a min-max normalization was applied so that all input features fell in the range (-1,1)" (p.27); Test 2 adds log transforms of 13 features (p.29) | stated |
| training length | 500 epochs; "The time per epoch was approximately 14.5 - 15 minutes" (p.28) | stated; about 120 h in total (inferred) |
| hardware, precision | Intel Core i9-10920X, NVIDIA GeForce RTX 3070 (8 GB); "In all experiments, arithmetic was performed in float32" (Launch and validation, p.20) | stated |
| runs | one per test | inferred (one curve per test) |
| code | https://github.com/xolod7/polyharmonic-cascade.git (p.20) | stated; not read |

## Published results
- Test 1 (raw features, min-max scaled): test AUC 0.88 at about epoch 160; 0.884-0.885 around epoch 500 (p.29).
- Test 2 (13 features log-transformed): test AUC about 0.883 at the end of training (p.29).
- Single runs, no spread, no validation split. Not added to `benchmarks/`: no held-out selection and one run.

## Ambiguities and reproduction notes
1. The AUC values are the author's reading of a curve monitored on the test set every epoch, not a pre-selected
   checkpoint; the number is a range, not a measurement of one model.
2. The training set includes rows 10.0M-10.5M, which are validation rows in arXiv:1402.4735.
3. The 0.904 CNN figure in the conclusion is attributed to a 2017 presentation; it cannot be checked (no arXiv
   record, no card) and must not be cited.

## Ideas to test
None directly: the method is unrelated to the project's code. As evidence, a very different model class also needs
hundreds of epochs on 10.5M rows to reach 0.885 and is still improving at epoch 500, consistent with the lesson
`reproduction-stopped-before-lr-anneal-falls-short`.

## Citation

```bibtex
@article{Bakhvalov2025Initialization,
  title = {Initialization of a Polyharmonic Cascade, Launch and Testing},
  author = {Yuriy N. Bakhvalov},
  year = {2025},
  eprint = {2512.19524},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG}
}
```

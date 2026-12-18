---
type: paper
id: arxiv:2504.00638
title: 'Impact of Data Duplication on Deep Neural Network-Based Image Classifiers:
  Robust vs. Standard Models'
authors: [Alireza Aghabagherloo, Aydin Abadi, Sumanta Sarkar, Vishnu Asutosh Dasu,
  Bart Preneel]
year: 2025
venue: 2025 IEEE Security and Privacy Workshops (SPW) (Semantic Scholar record)
doi: null
url: https://arxiv.org/abs/2504.00638v3
code: null
datasets: [CIFAR-10, synthetic two-Gaussian data]
tags: [duplicates, training-data, class-imbalance, generalization, adversarial-training]
relevance: low
status: read
ingested: '2026-12-18'
version: v3
categories: [cs.LG, cs.AI, eess.IV]
source_sha256: c03b9491184ca38a5971867b7faa8b4ec93855046d01d255ca019375ae2ffecf
bibtex_source: s2
---

## TL;DR

> Abstract (verbatim): The accuracy and robustness of machine learning models against adversarial attacks are significantly influenced by factors such as training data quality, model architecture, the training process, and the deployment environment. In recent years, duplicated data in training sets, especially in language models, has attracted considerable attention. It has been shown that deduplication enhances both training performance and model accuracy in language models. While the importance of data quality in training image classifier Deep Neural Networks (DNNs) is widely recognized, the impact of duplicated images in the training set on model generalization and performance has received little attention. In this paper, we address this gap and provide a comprehensive study on the effect of duplicates in image classification. Our analysis indicates that the presence of duplicated images in the training set not only negatively affects the efficiency of model training but also may result in lower accuracy of the image classifier. This negative impact of duplication on accuracy is particularly evident when duplicated data is non-uniform across classes or when duplication, whether uniform or non-uniform, occurs in the training set of an adversarially trained model. Even when duplicated samples are selected in a uniform way, increasing the amount of duplication does not lead to a significant improvement in accuracy.

Summary: duplicates added to a training set, uniformly or drawn unevenly from the two classes (70:30), studied with an
RBF-SVM on two Gaussians and with CIFAR-10 networks. Duplicates drawn mostly from one class move the decision boundary
toward the less-duplicated class and lower overall accuracy; uniform duplicates add a modest gain (CIFAR-10: 70.72% to
74.12% at a 30% duplication rate by the text, 74.65 in its figure). For I007 it is the only supervised-classifier
study of within-training duplicates found, and it measures the harm by accuracy at the SVM's own boundary only, so it
does not say whether a ranking metric such as AUC would move (corrected 2026-12-18, reference-checker).

## Claims

- **Unevenly drawn duplicates bias the boundary** (Sec. Non-uniform Duplication, l.951-1101; label 1 drawn with
  probability 0.7, label -1 with 0.3, corrected 2026-12-18): duplicates from one
  class make the SVM constraints "more heavily influenced by $\mathcal{C}_1$, resulting in a decision boundary that
  skews towards $\mathcal{C}_2$"; "at \textit{D-rate} = 40, the original accuracy of Class -1 is 0.85, while Class +1
  starts at 0.67. After duplication, the accuracy of Class -1 drops to 0.61, whereas the accuracy of Class +1 increases
  to 0.83. Consequently, the overall accuracy decreases from 0.76 to 0.72." *Shown* on synthetic data.
- **Uniform duplicates add a modest gain** (Sec. Results and Observations in Standard Model, l.1108-1198): test
  accuracy 70.72% without duplicates, "74.12\%, reflecting a modest 3\% increase" at D-rate 30, and 75.11% at 60
  (the text's values; the figure plots 74.65 at D-rate 30 and 74.12 at 40, Ambiguities 1);
  "increasing the number of duplications, which adds more data for training and reduces efficiency, does not lead to
  a substantial improvement in accuracy." *Shown* on CIFAR-10 (figure with plotted values).
- **Adversarial training is hurt** (Sec. Results and Observations in Robust Model, l.1198-1319): "Without duplication,
  test accuracy is 41.16\%. At 30\% duplication, accuracy decreases to 27.39\%, and at 60\% duplication, it further
  drops to only 20.90\%." *Shown*.
- **Scope** (Sec. Conclusion and Future Work, l.1319-1337): "Our results are based on selecting duplications from a
  Gaussian distribution and training a DNN on CIFAR-10 as a toy example." *Stated limitation*.

## Methods and algorithms

Duplicates are added at a duplication rate (D-rate) of 10% to 90% of the dataset (l.795); uniform (classes chosen at
random) or non-uniform (label +1 chosen with probability 0.7, label -1 with 0.3; l.951). RBF-SVM on two 2-D Gaussians
with 100 samples per class (l.795); CIFAR-10 networks trained normally and with L2 PGD adversarial training at
epsilon 0.5 (l.1101-1108).

## Mathematical formulations

Generalization-error propositions for duplicated data (Sec. Theoretical Perspective, not read in detail).

## Architecture

CIFAR-10 network unknown from the sections read.

## Training protocol and hyperparameters

- Synthetic (stated, l.795): two Gaussians, covariance [[1, 0.5], [0.5, 1]], 100 samples per class, RBF-SVM.
- CIFAR-10 (stated, l.1101-1108): standard and L2-PGD (epsilon 0.5) adversarial training; architecture, optimizer,
  epochs and number of runs unknown from the sections read.

## Published results

CIFAR-10 standard model, test accuracy against D-rate (figure coordinates, Sec. Results and Observations in Standard
Model): 0: 70.72; 10: 73.41; 30: 74.65; 40: 74.12; 60: 75.11; 100: 75.02. Robust model: 41.16 (0), 27.39 (30), 20.90
(60) (text). Single runs (inferred; no SD). Not HIGGS; nothing added to `benchmarks/`.

## Ambiguities and reproduction notes

1. The text says "With 30\% duplication (\(D\)-rate = 30), the test accuracy improves to 74.12\%", while the plotted
   value at D-rate 30 is 74.65 and 74.12 is plotted at D-rate 40. The claims above give the text's values and note
   the figure's.
2. The non-uniform harm is measured as accuracy at the SVM's own boundary only; the paper does not separate a
   threshold shift from a change in ranking, so it does not say whether AUC would move (corrected 2026-12-18). In
   HIGGS the within-training repeats (all background) shift the training prior by +0.050 in log-odds (issue I007,
   Diagnosis, section e), and because the repeated backgrounds are a uniform sample of the backgrounds, the project
   reads this as a prior shift, which moves every logit by one constant and no AUC (its own reasoning, I007 report
   section 2, not this paper's). 3. The duplicates are added on top of the full dataset, so more duplication also
   means more optimizer steps per epoch; the uniform-duplication gain from 70.72 to about 74-75 may reflect that
   rather than duplication as such.

## Ideas to test

- **I007 (2026-12-18).** No experiment: the paper measures the harm of unevenly drawn duplicates by accuracy only, and
  in HIGGS the within-training repeats amount to a prior shift (the project's reasoning, I007 report section 2); its
  gains from uniform duplication are confounded with training length. It supports keeping deduplicated training as a
  low-priority arm.

## Citation

```bibtex
@Article{Aghabagherloo2025ImpactOD,
 author = {Alireza Aghabagherloo and Aydin Abadi and Sumanta Sarkar and Vishnu Asutosh Dasu and B. Preneel},
 booktitle = {2025 IEEE Security and Privacy Workshops (SPW)},
 journal = {2025 IEEE Security and Privacy Workshops (SPW)},
 pages = {177-183},
 title = {Impact of Data Duplication on Deep Neural Network-Based Image Classifiers: Robust vs. Standard Models},
 year = {2025}
}
```

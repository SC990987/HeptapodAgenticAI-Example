---
type: paper
id: arxiv:2202.00424
title: Improving Parametric Neural Networks for High-Energy Physics (and Beyond)
authors: [Luca Anzalone, Tommaso Diotalevi, Daniele Bonacorsi]
year: 2022
venue: 'Mach. Learn.: Sci. Technol. 3 (2022) 035017'
doi: 10.1088/2632-2153/ac917c
url: https://arxiv.org/abs/2202.00424v5
code: null
datasets: ['UCI HEPMASS (7M train, 3.5M test)', HEPMASS-IMB]
tags: [hep, hepmass, parametric-network, conditioning, balanced-batches, single-seed]
relevance: low
status: read
ingested: '2026-12-17'
version: v5
categories: [hep-ex, cs.LG]
source_sha256: 363ed02872e673abc299d0b5f16907ad8e3030c90afd8af3fd1733fd82d0a873
bibtex_source: inspire
---

## TL;DR

> Abstract (verbatim): Signal-background classification is a central problem in High-Energy Physics (HEP), that plays a major role for the discovery of new fundamental particles. A recent method -- the Parametric Neural Network (pNN) -- leverages multiple signal mass hypotheses as an additional input feature to effectively replace a whole set of individual classifiers, each providing (in principle) the best response for the corresponding mass hypothesis. In this work we aim at deepening the understanding of pNNs in light of real-world usage. We discovered several peculiarities of parametric networks, providing intuition, metrics, and guidelines to them. We further propose an alternative parametrization scheme, resulting in a new parametrized neural network architecture: the AffinePNN; along with many other generally applicable improvements, like the balanced training procedure. Finally, we extensively and empirically evaluate our models on the HEPMASS dataset, along its imbalanced version (called HEPMASS-IMB) we provide here for the first time, to further validate our approach. Provided results are in terms of the impact of the proposed design decisions, classification performance, and interpolation capability, as well.

Summary: A study of parametric neural networks (the signal mass as an extra input) on UCI HEPMASS (7M
training and 3.5M test events, l.121) and an imbalanced variant. An affine (FiLM-like) conditioning on the mass
and a "identical" background-mass assignment give the best per-mass test AUC (93.23% average,
`tab:result_auc_hepmass`, l.561-576), against 93.14% for one network per mass and 90.21% for one network
without the mass. All results are from a single seed with a small 4-layer MLP (about 70k parameters) trained
for 25 epochs. Nothing here tests a method that would transfer to HIGGS, which has a single signal hypothesis.

## Claims

- "The affine-conditioning mechanism is able to better exploit the information brought by the mass feature,
  resulting in improved classification performance." (Sec. Discussion, l.750)
- "The balanced training procedure, that yields balanced mini-batches, can further improve performance, even
  without changing the network architecture." (l.751)

## Methods and algorithms

- pNN: features plus the signal mass m as input; background events get m assigned from the set of signal
  masses ("identical" distribution) or uniformly; "fixed" or resampled each epoch ("sampled").
- Affine architecture: the mass conditions each hidden layer through a learned affine transformation (Sec.
  "The Affine Architecture", l.256-322).
- Balanced training: mini-batches balanced by class, by signal mass and by background process (l.334-353).

## Architecture

Hidden layers [300, 150, 100, 50], ReLU, sigmoid output, about 70k parameters (l.543); dropout 0.25 after each
activation or conditioning layer (l.357-366).

## Training protocol and hyperparameters

- Data (stated, l.121): HEPMASS, 7M training and 3.5M test events; X → tt̄ signal at five masses (500-1500 GeV)
  against SM tt̄; the features are already standardized; m divided by 1000 (l.363).
- Optimizer (stated, l.543-545): Adam, learning rate 3e-4, never decayed; batch 1024; Glorot-uniform init; L2
  1e-4 on weights and 1e-5 on biases; 25 epochs.
- Seed (stated, l.543): a single fixed seed (42); no repeated runs.
- Validation (stated, l.355): 25% of the original training data, ROC AUC.
- Evaluation (stated, l.501-506): per mass, the signal at that mass against the whole background, background
  weight 1/5.

## Published results

`tab:result_auc_hepmass` (l.561-576), HEPMASS test ROC AUC in percent at m_X = 500 / 750 / 1000 / 1250 / 1500
GeV, and average; one seed, no uncertainties:

- Single-NN (no mass input): 68.55 / 89.37 / 96.38 / 98.07 / 98.69; 90.21 (l.561)
- Individual NNs (one per mass): 77.35 / 92.59 / 97.42 / 98.89 / 99.45; 93.14
- pNN, identical (fixed): 76.78 / 92.56 / 97.46 / 98.92 / 99.46; 93.04 (l.569)
- Affine, identical (fixed): 77.34 / 92.80 / 97.55 / 98.96 / 99.49; 93.23 (l.570)
- pNN, uniform (fixed): 70.95 / 91.80 / 97.26 / 98.79 / 99.37; 91.63

## Ambiguities and reproduction notes

1. One seed and no uncertainties: the 0.0019 average-AUC difference between Affine and pNN (identical, fixed)
   cannot be separated from seed noise.
2. The per-mass AUC uses all background against one signal mass, so the averages are not one overall AUC and
   are not comparable with HIGGS AUCs.
3. Training is short (25 epochs) with a small network; no long-training or large-model baseline is given.

## Ideas to test

None for HIGGS: the techniques address conditioning on a signal-mass hypothesis and class or sub-class
imbalance; HIGGS has one signal process and 53% signal.

## Citation

```bibtex
@article{Anzalone:2022hrt,
    author = "Anzalone, Luca and Diotalevi, Tommaso and Bonacorsi, Daniele",
    title = "{Improving parametric neural networks for high-energy physics (and beyond)}",
    eprint = "2202.00424",
    archivePrefix = "arXiv",
    primaryClass = "hep-ex",
    doi = "10.1088/2632-2153/ac917c",
    journal = "Mach. Learn. Sci. Tech.",
    volume = "3",
    number = "3",
    pages = "035017",
    year = "2022"
}
```

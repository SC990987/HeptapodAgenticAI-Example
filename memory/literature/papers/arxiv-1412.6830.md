---
type: paper
id: arxiv:1412.6830
title: Learning Activation Functions to Improve Deep Neural Networks
authors: [Forest Agostinelli, Matthew Hoffman, Peter Sadowski, Pierre Baldi]
year: 2014
venue: null
doi: null
url: https://arxiv.org/abs/1412.6830v3
code: null
datasets: [H to tau tau (Baldi et al. 2014), CIFAR-10, CIFAR-100]
tags: [activation-functions, same-authors, not-higgs-uci]
relevance: low
status: read
ingested: '2026-12-10'
version: v3
categories: [cs.NE, cs.CV, cs.LG, stat.ML]
source_sha256: 09fca33b6e9d43124a541004a9f6c282ba35ba37fafc9b39b8761a1267a4e835
---

## TL;DR

> Abstract (verbatim): Artificial neural networks typically have a fixed, non-linear activation function at each neuron. We have designed a novel form of piecewise linear activation function that is learned independently for each neuron using gradient descent. With this adaptive activation function, we are able to improve upon deep neural network architectures composed of static rectified linear units, achieving state-of-the-art performance on CIFAR-10 (7.51%), CIFAR-100 (30.83%), and a benchmark from high-energy physics involving Higgs boson decay modes.

Learned piecewise-linear activations (APL units). Checked for I001 because the abstract mentions "a benchmark
from high-energy physics involving Higgs boson decay modes" and the authors include Sadowski and Baldi. The
benchmark is the H→τ+τ− dataset of arXiv:1410.3469, not the UCI HIGGS data, so it says nothing about the HIGGS
network's training.

## Claims
- **APL units help slightly on H→τ+τ−.** "a single network with APL units achieves state-of-the-art performance,
  increasing performance over the dropout-trained baseline and the ensemble of 5 neural networks" (Sec.
  Experiments, Higgs Boson Decay); Table `tab:higgsboson`: DNN (ours) + ReLU 0.803 (0.0001), + APL units 0.804
  (0.0002), 4 initializations. *Shown*.
- **Dataset.** "The dataset contains 80 million collision events, characterized by 25 real-valued features" (Sec.
  Higgs Boson Decay). *Stated*: this is not the 28-feature UCI HIGGS dataset.

## Methods and algorithms
Each hidden unit's activation is a ReLU plus a learned sum of S hinge functions, $h_i(x) = \max(0,x) + \sum_s a_i^s \max(0,-x+b_i^s)$
(Sec. Adaptive Piecewise Linear Units, Eq. `eq:learnedActiv`); S = 2 for the Higgs experiment (Sec. Higgs Boson Decay).

## Mathematical formulations
None needed for I001.

## Architecture
"the 8 layer neural network architecture from [arXiv:1410.3469]" with "dropout [...] in the top two hidden layers"
(Sec. Higgs Boson Decay).

## Training protocol and hyperparameters
| item | value | status |
|---|---|---|
| data | H→τ+τ−, 80M events, 25 features; test AUC on 10 million examples (Sec. Higgs Boson Decay) | stated |
| training | "the same architecture and training parameters" as arXiv:1410.3469, plus dropout in the top two hidden layers (same section) | stated by reference |
| stopping rule, epochs | not given | unknown |
| runs | 4 random initializations (Table `tab:higgsboson` caption) | stated |

## Published results
Table `tab:higgsboson`: DNN + ReLU [1410.3469] 0.802; ensemble 0.803; DNN (ours) + ReLU 0.803 (0.0001); DNN (ours) +
APL 0.804 (0.0002); discovery significance 3.37σ, 3.39σ, 3.38σ, 3.41σ. Different dataset from I001.

## Ambiguities and reproduction notes
- Not the UCI HIGGS benchmark despite the wording of the abstract; no information on the HIGGS network's training.

## Ideas to test
None for I001.

## Citation

```bibtex
@article{Agostinelli2014Learning,
  title = {Learning Activation Functions to Improve Deep Neural Networks},
  author = {Forest Agostinelli and Matthew Hoffman and Peter Sadowski and Pierre Baldi},
  year = {2014},
  eprint = {1412.6830},
  archivePrefix = {arXiv},
  primaryClass = {cs.NE}
}
```

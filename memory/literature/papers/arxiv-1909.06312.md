---
type: paper
id: arxiv:1909.06312
title: Neural Oblivious Decision Ensembles for Deep Learning on Tabular Data
authors: [Sergei Popov, Stanislav Morozov, Artem Babenko]
year: 2019
venue: null
doi: null
url: https://arxiv.org/abs/1909.06312v2
code: null
datasets: [HIGGS (UCI)]
tags: [tabular, higgs, trees, accuracy-only]
relevance: low
status: read
ingested: '2026-12-13'
version: v2
categories: [cs.LG, stat.ML]
source_sha256: 3bc3c78a029dc233822e46145730d0b2565086385fab9a47bfe6590c712f69fa
---

## TL;DR

> Abstract (verbatim): Nowadays, deep neural networks (DNNs) have become the main instrument for machine learning tasks within a wide range of domains, including vision, NLP, and speech. Meanwhile, in an important case of heterogenous tabular data, the advantage of DNNs over shallow counterparts remains questionable. In particular, there is no sufficient evidence that deep learning machinery allows constructing methods that outperform gradient boosting decision trees (GBDT), which are often the top choice for tabular problems. In this paper, we introduce Neural Oblivious Decision Ensembles (NODE), a new deep learning architecture, designed to work with any tabular data. In a nutshell, the proposed NODE architecture generalizes ensembles of oblivious decision trees, but benefits from both end-to-end gradient-based optimization and the power of multi-layer hierarchical representation learning. With an extensive experimental comparison to the leading GBDT packages on a large number of tabular datasets, we demonstrate the advantage of the proposed NODE architecture, which outperforms the competitors on most of the tasks. We open-source the PyTorch implementation of NODE and believe that it will become a universal framework for machine learning on tabular data.

NODE, ensembles of differentiable oblivious decision trees trained end to end. On full HIGGS (10.5M train, 500K
test, 28 features) it reports classification error only, over 10 seeds: tuned NODE 0.2101 +- 5e-4, tuned FCNN
(ReLU MLP with dropout, Adam, batch 1024, checkpoint averaging) 0.2140 +- 2e-4, tuned XGBoost 0.2328 +- 3e-4 and
CatBoost 0.2378 +- 1e-4. Error is not AUC, so nothing here is comparable with 0.893, but it is a second
full-data source (after arXiv:1908.07442) in which a tuned MLP clearly beats tuned boosted trees on HIGGS and a
tree-structured network adds a little over the MLP.

## Claims
- **Full-HIGGS errors, tuned (Table `tab:main_tuned`, Sec. Comparison to the state-of-the-art, source.tex
  l.823-850):** CatBoost 0.2378 +- 1e-4; XGBoost 0.2328 +- 3e-4; FCNN 0.2140 +- 2e-4; NODE 0.2101 +- 5e-4;
  DeepForest 0.2391; mGBDT OOM. "The results are computed over ten runs with different random seeds." (caption).
  *Shown*.
- **Default hyperparameters (Table `tab:main_default`, l.780-810):** CatBoost 0.2434 +- 2e-4; XGBoost 0.2600; NODE
  0.2412 +- 5e-4.
- **FCNN sometimes beats GBDT.** "In the regime with tuned hyperparameters on some datasets FCNN outperforms GBDT,
  while on others GBDT is superior." (l.860).
- **Weight averaging and early stopping are part of the recipe.** "We also average the model parameters over c=5
  consecutive checkpoints and pick the optimal stopping point on the hold-out validation dataset." (Sec. Training,
  l.718); the same for FCNN (App. FCNN, l.1043).

## Methods and algorithms
Layers of differentiable oblivious decision trees (entmax feature selection and soft splits), stacked with
DenseNet-like connections; trained with Quasi-Hyperbolic Adam (Sec. Training, l.718).

## Mathematical formulations
Not needed for this project.

## Architecture
NODE grid: 2/4/8 layers, 1024 or 2048 trees in total, depth 6 or 8, tree output dimension 2 or 3 (App. NODE,
l.1054-1066). FCNN: Dense-ReLU-Dropout blocks, 2-7 layers of 128-1024 units (App. FCNN, l.1043-1051).

## Training protocol and hyperparameters
| item | value | status |
|---|---|---|
| data | Higgs (UCI): 10.5M train, 500K test, 28 features, metric "Error" (App. Description of the datasets, table at l.1015) | stated; the test rows as the last 500K are inferred from the sizes (the UCI file has 11M rows) and then coincide with the test rows of arXiv:1402.4735 |
| validation | "random stratified split of full training data into train set (80%) and validation set (20%)" for tuning (App. Optimization of hyperparameters, l.987) | stated; about 8.4M training rows during tuning (inferred); whether the final models were retrained on all 10.5M rows is not stated (unknown) |
| FCNN tuning | Hyperopt TPE, 50 steps (l.988); layers 2-7, units {128, 256, 512, 1024}, lr U[1e-4, 1e-2], dropout U[0, 0.5]; Adam; averaging over 5 consecutive checkpoints; early stopping on validation; batch 1024 (l.1043-1051) | stated |
| NODE training | QHAdam with the recommended parameters, lr 1e-3, the largest batch that fits in GPU memory, checkpoint averaging, early stopping (l.718, l.1054) | stated |
| loss and metric | cross-entropy; classification error reported (Sec. Experiments, l.761) | stated |
| runs | ten random seeds (captions of both tables) | stated |

## Published results
Higgs classification error (lower is better), mean +- std over 10 seeds:

| model | default | tuned |
|---|---|---|
| CatBoost | 0.2434 +- 2e-4 | 0.2378 +- 1e-4 |
| XGBoost | 0.2600 | 0.2328 +- 3e-4 |
| FCNN | - | 0.2140 +- 2e-4 |
| NODE | 0.2412 +- 5e-4 | 0.2101 +- 5e-4 |
| DeepForest | - | 0.2391 |

Tables `tab:main_default` (l.780-810) and `tab:main_tuned` (l.823-850). Not added to `benchmarks/`: error, not AUC.

## Ambiguities and reproduction notes
1. Error depends on a decision threshold and does not determine AUC; the FCNN at 0.2140 (78.6 % accuracy) cannot
   be placed against the DN's 0.885 AUC without scoring the same model both ways.
2. The FCNN's selected architecture and learning rate on Higgs are not reported, only the search space.
3. Whether final models were retrained on the full 10.5M rows after tuning on 80 % is not stated.

## Ideas to test
- Checkpoint averaging over the last few epochs is part of both the NODE and FCNN recipes here; the project's weight
  EMA (cards arxiv:2411.18704, arxiv:1803.05407) covers the same idea.
- NODE itself is not a priority: +0.004 accuracy over a tuned FCNN at a much higher cost per sample, and arXiv:2106.11959
  reports that tuned ResNet matches or beats NODE on Higgs-small.

## Citation

```bibtex
@article{Popov2019Neural,
  title = {Neural Oblivious Decision Ensembles for Deep Learning on Tabular Data},
  author = {Sergei Popov and Stanislav Morozov and Artem Babenko},
  year = {2019},
  eprint = {1909.06312},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG}
}
```

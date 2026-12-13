---
type: paper
id: arxiv:1908.07442
title: 'TabNet: Attentive Interpretable Tabular Learning'
authors: [Sercan O. Arik, Tomas Pfister]
year: 2019
venue: null
doi: null
url: https://arxiv.org/abs/1908.07442v5
code: null
datasets: [HIGGS (UCI)]
tags: [tabular, higgs, attention, accuracy-only]
relevance: low
status: read
ingested: '2026-12-13'
version: v5
categories: [cs.LG, stat.ML]
source_sha256: 30c48f05b1cc8e1b6313c79ac9d8a07a2764ecd134864586a7df339d6c2d822f
---

## TL;DR

> Abstract (verbatim): We propose a novel high-performance and interpretable canonical deep tabular data learning architecture, TabNet. TabNet uses sequential attention to choose which features to reason from at each decision step, enabling interpretability and more efficient learning as the learning capacity is used for the most salient features. We demonstrate that TabNet outperforms other neural network and decision tree variants on a wide range of non-performance-saturated tabular datasets and yields interpretable feature attributions plus insights into the global model behavior. Finally, for the first time to our knowledge, we demonstrate self-supervised learning for tabular data, significantly improving performance with unsupervised representation learning when unlabeled data is abundant.

TabNet, a sequential-attention tabular network. On full HIGGS (10.5M training instances, test presumably the last
500k rows) it reports test accuracy only: TabNet-M 78.84 %, an MLP from prior work 78.44 %, tuned gradient-boosted
trees 74.22-76.98 %. No AUC is given, so none of these numbers can be compared with 0.893. On HIGGS subsets,
self-supervised pre-training helps less as the labelled set grows (+3.9 points at 1k rows, +0.27 at 100k), which
argues against pre-training at the project's 10M labelled rows.

## Claims
- **DNNs beat tree ensembles on full HIGGS; TabNet slightly beats the MLP.** "Due to its much larger size (10.5M
  instances), DNNs outperform DT variants even with very large ensembles. TabNet outperforms MLPs with more compact
  representations." (Sec. Performance on real-world datasets, "Higgs Boson", source.tex l.436-438). Table
  `table:higgs` (l.416-432), test accuracy (%) and model size: Sparse evolutionary MLP 78.47 (81K); Gradient boosted
  tree-S 74.22 (0.12M), -M 75.97 (0.69M), -L 76.98 (6.96M); MLP 78.44 (2.04M); TabNet-S 78.25 (81K); TabNet-M 78.84
  (0.66M). *Shown*, single numbers, no spread or run count.
- **Pre-training gains shrink with labelled data.** Table `table:higgs_ssl` (Sec. Self-supervised learning,
  l.512-525), TabNet-M on Higgs, mean +- std over 15 runs, supervised vs with pre-training: 1k rows 57.47 +- 1.78 vs
  61.37 +- 0.88; 10k 66.66 +- 0.88 vs 68.06 +- 0.39; 100k 72.92 +- 0.21 vs 73.19 +- 0.15. *Shown*.

## Methods and algorithms
Sequential multi-step architecture with attentive feature selection (sparsemax masks), feature transformers built
from shared and step-specific FC-BN-GLU blocks with ghost batch normalization (Sec. TabNet for Tabular Learning,
not read in detail).

## Mathematical formulations
Not needed for this project.

## Architecture
HIGGS: TabNet-S N_d = 24, N_a = 26, N_steps = 5, gamma = 1.5; TabNet-M N_d = 96, N_a = 32, N_steps = 8, gamma = 2.0;
"two shared and two decision step-dependent FC layer, ghost BN and GLU blocks" (App. Experiment hyperparameters,
"Higgs", l.663-664).

## Training protocol and hyperparameters
| item | value | status |
|---|---|---|
| data | HIGGS (UCI), "10.5M instances" for training (l.437) | stated |
| split | "We split 500k samples for validation from the training dataset, and after optimization of the hyperparameters, we retrain with the entire training dataset." (App., "Higgs", l.662) | stated; the test set is not described in the text: the last 500k rows (UCI's suggested test set, which equals the test rows of arXiv:1402.4735) is inferred from 11M - 10.5M |
| model selection | hyperparameters on the 500k validation rows, then retraining on all 10.5M rows | stated; the final model is therefore trained on the paper's validation rows too (inferred) |
| optimizer | Adam; TabNet-S lr 0.02 decayed by 0.9 every 20k iterations for 870k iterations, batch B = 16384, virtual batch 512, momentum m_B = 0.6; TabNet-M lr 0.025 decayed 0.9 every 10k iterations for 370k iterations, B = 8192, B_V = 256, m_B = 0.9; lambda_sparse = 1e-6 (l.663-664) | stated |
| baselines | "MLP models are from" Mocanu et al. 2018 (sparse evolutionary training; `main.bbl` l.198-202); boosted trees with tuned learning rate and depth, 50/300/3000 trees (l.662) | stated; the MLP's architecture and training are not given here |
| metric | test accuracy (%) | stated |
| runs | not stated for Table `table:higgs`; 15 runs for Table `table:higgs_ssl` | stated / unknown |

## Published results
- Table `table:higgs` (l.416-432): test accuracy, single values: TabNet-M 78.84 %, TabNet-S 78.25 %, MLP 78.44 %,
  sparse evolutionary MLP 78.47 %, GBT-L 76.98 %, GBT-M 75.97 %, GBT-S 74.22 %.
- Table `table:higgs_ssl` (l.512-525): see Claims.
- Not added to `benchmarks/`: accuracy, not AUC.

## Ambiguities and reproduction notes
1. The test rows are not stated; with 10.5M training instances out of 11M, the last 500k rows is the natural reading
   (inferred).
2. Accuracy depends on a threshold (presumably 0.5); it does not map to AUC. These numbers are not comparable with
   0.893.
3. The MLP baseline is taken from another paper whose split and protocol are not restated.

## Ideas to test
- None for the model. TabNet's own MLP comparison shows no large gap (78.84 vs 78.44 % accuracy), and its
  attention machinery is far more expensive per sample than an MLP.
- Self-supervised pre-training is not worth testing with 10M labelled rows (Table `table:higgs_ssl`).
- A cheap cross-check: compute validation accuracy at threshold 0.5 for E003's runs to place them beside these
  accuracy-only numbers (no test access needed); it remains a rough orientation, since the rows differ.

## Citation

```bibtex
@article{Arik2019Tabnet,
  title = {TabNet: Attentive Interpretable Tabular Learning},
  author = {Sercan O. Arik and Tomas Pfister},
  year = {2019},
  eprint = {1908.07442},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG}
}
```

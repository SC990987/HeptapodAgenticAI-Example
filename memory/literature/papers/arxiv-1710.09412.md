---
type: paper
id: arxiv:1710.09412
title: 'mixup: Beyond Empirical Risk Minimization'
authors: [Hongyi Zhang, Moustapha Cisse, Yann N. Dauphin, David Lopez-Paz]
year: 2017
venue: ICLR 2018
doi: null
url: https://arxiv.org/abs/1710.09412v2
code: null
datasets: [CIFAR-10, CIFAR-100, ImageNet, UCI (6 datasets)]
tags: [mixup, data-augmentation, noisy-labels, memorization, tabular]
relevance: medium
status: read
ingested: '2026-12-14'
version: v2
categories: [cs.LG, stat.ML]
source_sha256: de67d3ad91126251c87a2dc82d69155dec72fb47945ca1d190d0779fd0e95464
bibtex_source: s2
---

## TL;DR

> Abstract (verbatim): Large deep neural networks are powerful, but exhibit undesirable behaviors such as memorization and sensitivity to adversarial examples. In this work, we propose mixup, a simple learning principle to alleviate these issues. In essence, mixup trains a neural network on convex combinations of pairs of examples and their labels. By doing so, mixup regularizes the neural network to favor simple linear behavior in-between training examples. Our experiments on the ImageNet-2012, CIFAR-10, CIFAR-100, Google commands and UCI datasets show that mixup improves the generalization of state-of-the-art neural network architectures. We also find that mixup reduces the memorization of corrupt labels, increases the robustness to adversarial examples, and stabilizes the training of generative adversarial networks.

Summary: mixup trains on convex combinations of pairs of examples and of their labels, with the mixing weight drawn
from Beta(alpha, alpha). Among other results it resists memorization of corrupted labels on CIFAR-10 better than
dropout (and best combined with it), and it helped small UCI tabular datasets. For I002 it is a candidate against
memorization of the training rows, with two caveats: mixing two collision events produces inputs that are not
physical events, and soft targets change calibration, which the issue's rigor conditions separate from a fix.

## Claims
- **Definition** (Sec. "From Empirical Risk Minimization to mixup", l.150-265, Eqs. l.219-224): "\tilde{x} = \lambda x_i + (1 -
  \lambda) x_j", with the same combination of the labels, "where \lambda \sim \text{Beta}(\alpha, \alpha)" (l.215);
  "The mixup hyper-parameter \alpha controls the strength of interpolation" (l.224). *Definition*.
- **Corrupted labels** (Sec. "Memorization of corrupted labels", l.472-534): "As the training progresses with a smaller
  learning rate (e.g. less than 0.01), the ERM model starts to overfit the corrupted labels. When using a large
  probability (e.g. 0.7 or 0.8), dropout can effectively reduce overfitting. \mixup{} with a large \alpha (e.g. 8 or 32)
  outperforms dropout on both the best and last epoch test errors, and achieves lower training error on real labels
  while remaining resistant to noisy labels. Interestingly, \mixup{} + dropout performs the best of all" (l.499-505).
  *Shown* (Table `table:corrupt`).
- **Dropout as the reference for corrupted labels** (l.484-486): "Dropout \citep{srivastava2014dropout} is considered
  the state-of-the-art method for learning with corrupted labels \citep{arpit2017closer}." *Stated*, citing card
  arxiv:1706.05394.
- **Tabular data** (Sec. "Tabular data", l.618-656): on six UCI datasets with a 2x128 ReLU MLP, "\mixup{} improves the
  average test error on four out of the six considered datasets, and never underperforms ERM" (l.626-627). *Shown*
  (Table `table:uci`), single numbers without uncertainty.

## Methods and algorithms
Vicinal risk minimization with the mixup vicinity: each minibatch is combined with a shuffled copy of itself using one
lambda per pair (Sec. "From Empirical Risk Minimization to mixup", l.150-265).

## Mathematical formulations
x~ = lambda x_i + (1 - lambda) x_j, y~ = lambda y_i + (1 - lambda) y_j, lambda ~ Beta(alpha, alpha), alpha > 0
(Eqs. at l.124 and l.219-224).

## Architecture
PreAct ResNet-18 for the corrupted-label experiments (l.492); MLP with two hidden layers of 128 ReLU units for the
UCI experiments (l.623).

## Training protocol and hyperparameters
- Corrupted labels: CIFAR-10 with 20%, 50% or 80% of the training labels replaced by random labels; test labels
  intact; mixup alpha in {1, 2, 8, 32}; dropout p in {0.5, 0.7, 0.8, 0.9}, one dropout layer per PreAct block; mixup +
  dropout alpha in {1, 2, 4, 8}, p in {0.3, 0.5, 0.7}; 200 epochs; other settings as in the CIFAR section (l.472-500).
  *Stated*. Number of runs for this table: *unknown* (single numbers reported).
- UCI: Adam with default hyperparameters, 10 epochs, minibatch 16 (l.623-625). *Stated*. Splits and runs: *unknown*.

## Published results
Not HIGGS; nothing added to `benchmarks/`. Table `table:corrupt` (best / last-epoch test error %, training error on
real / corrupted labels %):
- 20% corruption: ERM 12.7 / 16.6, 0.05 / 0.28; ERM + dropout (p = 0.7) 8.8 / 10.4, 5.26 / 83.55; mixup (alpha = 8)
  5.9 / 6.4, 2.27 / 86.32; mixup + dropout (alpha = 4, p = 0.1) 6.2 / 6.2, 1.92 / 85.02 (l.514-518).
- 50%: ERM 18.8 / 44.6; dropout (p = 0.8) 14.1 / 15.5; mixup (alpha = 32) 11.3 / 12.7; mixup + dropout 10.9 / 10.9
  (l.519-523).
- 80%: ERM 36.5 / 73.9; dropout 30.9 / 35.1; mixup 25.3 / 30.9; mixup + dropout 24.0 / 24.8 (l.524-528).
- UCI classification error, ERM / mixup (Table `table:uci`): Abalone 74.0 / 73.6; Arcene 57.6 / 48.0; Arrhythmia 56.6
  / 46.3; Htru2 2.0 / 2.0; Iris 21.3 / 17.3; Phishing 16.3 / 15.2.

## Ambiguities and reproduction notes
1. Corrupted labels are random replacements on a task with clean labels; HIGGS has overlapping classes instead (see
   card arxiv:1706.05394, Ambiguities 1). The "last epoch" column is the analogue of I002's final weights: ERM's error
   grows from best to last (12.7 to 16.6 at 20% corruption), mixup's barely (5.9 to 6.4).
2. The UCI datasets are small (Iris, Arcene, Arrhythmia) and the setup is 10 epochs at batch 16; it says nothing about
   10M rows.
3. Mixing HIGGS events averages angles (the six azimuthal columns wrap around), transverse momenta and masses of two
   different events; the mixed inputs need not resemble any event. Card arxiv:2106.11189 notes the same caveat for
   cut-mix (its Ambiguities 3), whose Higgs-subset result was larger (73.13 against 67.75; mix-up 68.59).

## Ideas to test
- **I002: mixup on the 5x512 lr-4e-3 recipe, after the config-only arms (2026-12-14).** Mechanism: virtual examples
  between rows make the memorization of individual labels harder (l.472-505); the last-epoch column of Table
  `table:corrupt` is the evidence that it removes, not only delays, the decline in that setting. Needs new code (a
  batch-level mix of inputs and targets, about 15 lines in the training loop; BCE with soft targets), negligible
  compute. Expected effect at 10M rows: unknown; on the 98K-row Higgs subset mix-up gained 0.84 balanced-accuracy
  points on one split (card arxiv:2106.11189), within that card's seed-noise caveat. Two cautions for the issue's
  conditions: soft targets alone shrink the logits, so the recalibrated val BCE and the AUC decide whether it fixes
  ranking or only calibration; and the unphysical mixed events (Ambiguities 3) may cost AUC. Symmetry augmentation
  (card arxiv:2002.01427) creates real events instead and ranks above it.
- **I003:** no bearing.

## Citation

```bibtex
@inproceedings{Zhang2017mixupBE,
  title = {mixup: Beyond Empirical Risk Minimization},
  author = {Hongyi Zhang and Moustapha Cisse and Yann N. Dauphin and David Lopez-Paz},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year = {2018},
  eprint = {1710.09412},
  archivePrefix = {arXiv}
}
```

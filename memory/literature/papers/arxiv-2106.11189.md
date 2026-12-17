---
type: paper
id: arxiv:2106.11189
title: Well-tuned Simple Nets Excel on Tabular Datasets
authors: [Arlind Kadra, Marius Lindauer, Frank Hutter, Josif Grabocka]
year: 2021
venue: NeurIPS 2021
doi: null
url: https://arxiv.org/abs/2106.11189v2
code: null
datasets: ['Higgs (OpenML, 98K)']
tags: [tabular, regularization, subset-only]
relevance: low
status: read
ingested: '2026-12-13'
version: v2
categories: [cs.LG]
source_sha256: f1799180a1e638acacf70302db1b45611078ef35bfe22fa3893032c347f4d7c3
---

## TL;DR

> Abstract (verbatim): Tabular datasets are the last "unconquered castle" for deep learning, with traditional ML methods like Gradient-Boosted Decision Trees still performing strongly even against recent specialized neural architectures. In this paper, we hypothesize that the key to boosting the performance of neural networks lies in rethinking the joint and simultaneous application of a large set of modern regularization techniques. As a result, we propose regularizing plain Multilayer Perceptron (MLP) networks by searching for the optimal combination/cocktail of 13 regularization techniques for each dataset using a joint optimization over the decision on which regularizers to apply and their subsidiary hyperparameters. We empirically assess the impact of these regularization cocktails for MLPs in a large-scale empirical study comprising 40 tabular datasets and demonstrate that (i) well-regularized plain MLPs significantly outperform recent state-of-the-art specialized neural network architectures, and (ii) they even outperform strong traditional ML methods, such as XGBoost.

Summary: a fixed 9-layer, 512-unit MLP (AdamW, lr 1e-3, cosine annealing with restarts, 105 epochs) whose
combination of 13 regularizers is chosen per dataset by BOHB ("regularization cocktail"). On 40 datasets of at most
416K rows it beats XGBoost and specialized tabular networks in balanced accuracy. On the 98,050-row OpenML Higgs
subset the cocktail reaches 73.546 vs 67.752 for the plain network; the largest single-regularizer gains there come
from CutMix and Cut-Out. Subset, balanced accuracy, one split: not comparable with 0.893.

## Claims

- **Well-regularized MLPs win** (Sec. Results, `source/Text/5_results.tex` l.92): "the large-scale experimental
  analysis shows that Hypothesis~1 ... is validated: \textbf{well-regularized simple deep MLPs outperform specialized
  neural architectures}." Against GBDT (l.99): "our MLPs outperform all three GBDT variants (XGBoost, auto-sklearn,
  and CatBoost) with a statistically significant margin."
- Evidence is a Wilcoxon-based critical-difference analysis over the 40 datasets (l.88), one split per dataset.

## Methods and algorithms

- Regularizers searched jointly (`Text/overview_regularization.tex`, `Tables/cocktail_regularizers.tex`): batch
  norm, weight decay, dropout, skip connections, shake-shake, shake-drop, Lookahead, SWA, snapshot ensembles,
  adversarial training, mix-up, cut-mix, cut-out. Cut-Out for tabular data "mask[s] a subset of input features";
  Cut-Mix makes "super-positions of instance pairs with mutually-exclusive ... masks"
  (`Text/overview_regularization.tex` l.5).
- Search: BOHB, at most 4 days or 40 x D configurations; best configuration retrained on train + validation
  (`Text/4_experiments.tex` l.24).

## Mathematical formulations

None beyond the hyperparameter-optimization framing (`Text/3_regularization_cocktail.tex`).

## Architecture

"We use a 9-layer feed-forward neural network with 512 units for each layer" (`Text/4_experiments.tex` l.55).

## Training protocol and hyperparameters

| Item | Value | Status |
|---|---|---|
| Higgs data | OpenML higgs, task 233114, 98,050 instances, 29 columns as listed, classes 52.86% / 47.14% (`Tables/dataset_list.tex` l.28) | stated |
| Split | "60% training, 20% validation, and 20% testing"; standardized with training statistics (`Text/4_experiments.tex` l.14) | stated |
| Seeds / splits | "we only evaluated a single train-val-test split" (l.24) | stated |
| Optimizer | AdamW, lr 1e-3 from a grid search across datasets (l.59) | stated |
| Schedule | cosine annealing with restarts, initial budget 15 epochs, multiplier 2, 105 epochs (l.24, l.60) | stated |
| Loss / metric | weighted cross-entropy; balanced accuracy (l.60) | stated |
| Compute | BOHB with 10 workers, 2 CPU cores and 12 GB each (l.22) | stated |
| Batch size | 128, fixed for every run ("All these hyperparameters only have one value in their range, meaning they are fixed.", caption l.38) (`Tables/implicit_cocktail_search_space.tex` l.26; found 2026-12-15) | stated |

## Published results

Higgs (task 233114), test balanced accuracy in %, one split:

- Methods (`Tables/cocktail_vs_competitors.tex` l.27, caption l.53): MLP 67.752; MLP + dropout 66.873; XGBoost
  72.944; Auto-sklearn GBDT 72.926; TabNet 72.036; NODE N/A; AutoGluon with stacking 73.798 (best); MLP + cocktail
  73.546.
- Individual regularizers on the same 9x512 network (`Tables/result_table.tex` l.27; caption l.51): plain 67.75,
  batch norm 68.90, Lookahead 68.81, snapshot ensembles 69.11, SWA 67.36, skip connections 68.08, adversarial
  training 67.44, shake-shake 67.70, shake-drop 68.56, mix-up 68.59, cut-out 71.93, cut-mix 73.13, weight decay 67.80,
  dropout 66.87, cocktail 73.55.

Not comparable with 0.893: 98K-row subset (about 59K training rows in the search, about 78K in the refit behind the reported numbers,
`Text/4_experiments.tex` l.14, l.24), balanced accuracy, one split. No benchmarks
file written.

## Ambiguities and reproduction notes
- Stored source (noted 2026-12-14 by the reference check): `literature_src/2106.11189v2/source.tex` is the
  authors' ICML 2021 rebuttal (`Response/rebuttal.tex`), not the paper, so `labmind lit sections 2106.11189`
  shows only "(front)". The paper is `literature_src/2106.11189v2/source/regcocktails.tex` (NeurIPS 2021
  camera-ready, `[final]{neurips_2021}`); this card's locations point to files under `source/`.

1. The plain network is a 9x512 MLP trained at fixed hyperparameters on about 59K rows (78K in the refit), so it is heavily
   overfitting; gains from regularizers measure overfitting control. At 10M rows the project's SGD DNs are limited
   by learning rather than overfitting (E003, E006), so these gains should not be expected to transfer to them; the
   AdamW MLPs of q006 do overfit at 10M rows (I002).
2. Single split, no seed repetition and no uncertainty given: whether differences of about one point between
   regularizers exceed split and seed noise cannot be told; the large gains (cut-mix, cut-out, cocktail: +4 to +6
   points) are less likely to be noise, but the paper does not test it.
3. Cut-mix and cut-out on HIGGS features mix or mask physics quantities (for example a jet's pT without its eta);
   their effect at scale is untested here.
- Source index (2026-12-16, reference check of the I003 report): `labmind lit sections`, `read` and `tables` for this
  paper read `Response/rebuttal.tex`, the authors' rebuttal, not the paper. The paper is `regcocktails.tex` with its
  `Text/` and `Tables/` files in `literature_src/2106.11189v2/source/`, the files this card cites; check claims
  there.

## Ideas to test

None with priority for this project. The evidence is on a small, overfitting regime. If a later model of the project
does overfit (training loss far below validation loss at 10M rows), cut-mix is the single regularizer with the
largest effect on this Higgs subset (+5.4 balanced-accuracy points, `Tables/result_table.tex` l.27).

Condition met for the modern recipe (E006-E010, 2026-12-13): AdamW MLPs of 1.1-4.2M parameters at batch 1024 overfit
at 10M rows (BCE of the final weights on 500k training rows 0.283-0.407 against 0.455-0.694 on validation; the SGD
DN's gap is 0.005) and lose 0.001-0.031 val AUC after their peak (E006). Cut-mix, the largest single gain on the
paper's Higgs subset, is now a candidate for that recipe, with Ambiguity 3's caveat that it mixes physics
quantities; on that subset weight decay (67.80) and dropout (66.87) alone stayed within a point of the plain
network (67.75; Published results, `Tables/result_table.tex` l.27).
- **I002 (2026-12-14): what the Higgs row says about the candidate fixes.** The single regularizers were tuned per
  dataset on the validation set and refitted ("The hyperparameters for all methods are tuned on the validation set
  and the best configuration is refitted on the full training set", `Text/7_supplementary.tex` l.160), weight decay
  over [1e-5, 0.1] and the dropout rate over [0, 0.8] with several shapes (`Tables/cocktail_search_space.tex`
  l.14-15, l.20). Tuned, weight decay moved the Higgs subset's balanced accuracy by 0.05 points and dropout lowered it
  (67.80 and 66.87 against 67.75), while the input-side regularizers raised it (cut-out 71.93, cut-mix 73.13;
  `Tables/result_table.tex` l.27). This tempers the expected AUC
  gain of I002's weight-decay and dropout arms (cards arxiv:2405.13698, arxiv:1706.05394), whose case rests on the
  mechanism and on other data; their val BCE can still fall through a bounded logit scale, which the issue's AUC and
  recalibrated-BCE conditions separate from a real fix. Cut-out ("mask a subset of input features",
  `Text/overview_regularization.tex` l.5; probability and patch ratio tuned in [0, 1], search-space table l.29-30)
  keeps the labels hard, so unlike cut-mix and mix-up it cannot lower the BCE by softening the targets; it is the
  input-side arm to try after the symmetry copies (card arxiv:2002.01427), with Ambiguities 3's caveat (a masked jet
  pT beside its kept eta is not a physical event). The mask value and patch definition for tabular inputs are not in
  the text read (unknown). New code (a batch-level mask in the training loop), negligible compute, 0.3 h per 40-epoch
  5x512 seed. Comparability: 98K rows, balanced accuracy, one split (Ambiguities 1-2).
- **Our results (I002 screen, 2026-12-14):** cut-out of 6 of the 28 features to their training means in half of the
  rows passes at 10M rows (E018: val BCE -0.0197, val AUC +0.0028 against the control), but isotonic recalibration
  removes 72% of its BCE gain, and it costs 30% more time per run; not carried on.
- **I003 (2026-12-15): normalization and skip connections on the Higgs subset.** The fixed network, "tuned for
  maximizing the performance of an unregularized neural network" (`Text/4_experiments.tex` l.55), uses ReLU
  (`Tables/implicit_cocktail_search_space.tex` l.12), 512 units (l.19), batch 128 (l.26), lr 1e-3 (l.29), AdamW (l.32)
  and seed 11 (l.34). Alone, batch norm raised the Higgs subset's balanced accuracy from 67.75 to 68.90 and skip
  connections to 68.08 (`Tables/result_table.tex` l.27). One split and no uncertainty (Ambiguities 2), and on about
  59K rows these measure regularization of a 9x512 network, not training stability: the text read reports no
  collapse or dead units for the plain 9-layer ReLU network at lr 1e-3, and does not say whether any run failed.

## Citation

```bibtex
@inproceedings{Kadra2021Welltuned,
  title = {Well-tuned Simple Nets Excel on Tabular Datasets},
  author = {Arlind Kadra and Marius Lindauer and Frank Hutter and Josif Grabocka},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  volume = {34},
  year = {2021},
  eprint = {2106.11189},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG}
}
```

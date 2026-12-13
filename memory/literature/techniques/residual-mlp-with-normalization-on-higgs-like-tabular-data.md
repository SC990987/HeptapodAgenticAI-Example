---
type: technique
id: residual-mlp-with-normalization-on-higgs-like-tabular-data
title: Residual MLP with normalization instead of a plain MLP on HIGGS-like tabular
  data
tags: [tabular, resnet, normalization, architecture, higgs-subsets]
sources: ['arxiv:2106.11959', 'arxiv:2203.05556', 'arxiv:2410.24210', 'arxiv:2407.04491',
  'arxiv:2106.11189', 'arxiv:1410.3469', 'arxiv:1402.4735']
status: untested
evidence: []
updated: '2026-12-13'
---

## What it is
Replace a plain MLP (Linear -> activation -> dropout, stacked) by residual blocks that keep an identity path from the
input projection to the head and put normalization inside the residual branch ("clear main path"). The tabular-DL
version (arxiv:2106.11959, eq. `resnet`) is ResNetBlock(x) = x + Dropout(Linear(Dropout(ReLU(Linear(BatchNorm(x)))))),
with the inner layer widened by a tuned "hidden factor" (1 to 4) and a head Linear(ReLU(BatchNorm(x))).
Configurations with "all normalizations (except the last one) placed only in residual branches" performed better and
were easier to train deep (arxiv:2106.11959, Supp. ResNet, l.1798).

## Formulation
- Block and head: arxiv:2106.11959, eq. `resnet` (source l.201-209).
- A tuned search space at more than 100K rows: layers UniformInt[1, 16], width UniformInt[1, 1024], hidden factor
  UniformInt[1, 4], hidden dropout Uniform[0, 0.5], residual dropout {0, Uniform[0, 0.5]}, lr LogUniform[1e-5, 1e-2],
  BatchNorm, ReLU, AdamW, no lr scheduler, at most 400 epochs, patience 16, batch 1024
  (arxiv:2407.04491, table `table:resnet-hpo`, l.1865-1890).

## Reported effects
All on subsets of HIGGS, none on the full 10M rows, none with AUC. Single = mean over seeds; ensemble = average of 5
models.

| comparison | reported effect | setting | source |
|---|---|---|---|
| tuned ResNet vs tuned MLP | error 0.244 +- 0.001 vs 0.252 +- 0.001 (mean +- approx. 95% CI) | HIGGS OpenML 360114 subsampled to 500K rows, 10 random 60/20/20 splits (300K training rows), 50-step random-search HPO per split | arxiv:2407.04491, tuned table, row l.2910 |
| ResNet vs MLP | accuracy 0.727 +- 1.7e-3 vs 0.723 +- 1.8e-3 single; 0.731 vs 0.725 ensembles | Higgs Small (62,752 training rows), 15 seeds, Optuna 100 iterations, AdamW, no lr schedule, patience 16 | arxiv:2106.11959, tab:S-single-models l.1544/1547, l.1578/1581 |
| ResNet vs MLP | accuracy 0.729 +- 2.1e-3 vs 0.720 +- 2.3e-3 single; 0.734 vs 0.727 ensembles | Higgs Small (62,751 training rows), same protocol family | arxiv:2203.05556, extended tables l.1153/1170, l.1204/1221 |
| ResNet vs MLP | accuracy 0.7256 +- 0.0020 vs 0.7180 +- 0.0027 single; 0.7307 vs 0.7192 ensembles | Higgs Small, same protocol family | arxiv:2410.24210, per-dataset table l.1756/1758 |
| skip connections alone vs plain 9x512 MLP | balanced accuracy 68.08 vs 67.75 | OpenML Higgs 98K rows, one 60/20/20 split, AdamW lr 1e-3, cosine with restarts | arxiv:2106.11189, `Tables/result_table.tex` l.27 |

What the comparisons show:
- The direction is consistent across four tuning efforts by three groups on two HIGGS subsets: the residual network
  beats the plain MLP by 0.004-0.008 accuracy (98K rows) and 0.008 error (500K rows). The largest-data result
  (arxiv:2407.04491) has non-overlapping CIs.
- The protocols are favourable to regularization effects (small data, early stopping, constant lr). At 10M rows the
  plain deep network is limited by learning rather than overfitting (arxiv:1410.3469), so the expected benefit there is
  easier optimization of deeper networks rather than regularization. Baldi et al. found AUC rising with depth up to
  their deepest network (arxiv:1402.4735, Suppl. Table 3), which is the regime where an identity path should help most.
- On Higgs Small, PLR embeddings add nothing on top of a ResNet (0.729 vs 0.728 single; arxiv:2203.05556,
  l.1170/1178), so the two ideas overlap there.

## Implementation notes
- The project's `residual: true` option (src/higgs/model.py, class `Block`) adds the identity to a one-linear branch,
  Linear -> [norm] -> activation -> [dropout], and only when input and output widths match. It differs from the
  published block in three ways: one linear layer per branch instead of two, normalization after the linear layer
  instead of before it, and no final BatchNorm + activation before the output layer. A faithful test needs a new
  block type; the existing option is a cheaper, different variant.
- With BatchNorm, evaluation uses running statistics; weight EMAs or SWA then need recomputed statistics
  (see technique `annealing-or-iterate-averaging-for-a-noisy-final-sgd-iterate`, Implementation notes). LayerNorm
  avoids this.
- Cost: a two-linear block with hidden factor 2 has about four times the weights of a one-linear block of the same
  width d; compare at equal parameter count or equal wall-clock against the plain MLP.

## Our results
None yet. The modern screen E006-E010 uses plain MLPs ("no residual connections, no normalization",
configs/modern/mlp_adamw_8x512.yaml header).

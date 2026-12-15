---
type: technique
id: dropout-under-adamw-at-a-high-learning-rate-in-an-unnormaliz
title: Dropout under AdamW at a high learning rate in an unnormalized SiLU MLP
tags: [dropout, adamw, regularization, overfitting, dead-units, training-instability,
  mlp]
sources: ['arxiv:1706.05394', 'arxiv:1710.09412', 'arxiv:2407.04491', 'arxiv:2106.11189',
  'arxiv:1410.3469', 'arxiv:2209.06053']
status: hurts
evidence: [E015-dropout-0-1-on-every-hidden-layer-of-the, E016-dropout-0-2-on-every-hidden-layer-of-the,
  E011-i002-screen-control-the-lr-4e-3-modern-m, I003-deep-modern-mlp-collapses-to-constant]
updated: '2026-12-14'
---

## What it is
Dropout sets each hidden unit's output to zero with probability p during training and scales the survivors by 1/(1−p);
the whole network is used at evaluation. Against multi-epoch overfitting it should stop the network from relying on the
exact path that fits one training row. This note records what it did to an MLP without normalization trained with
AdamW at a high learning rate.

## Formulation
- `model.dropout` p after the activation of every hidden layer, including the top one (this project's block: linear,
  activation, dropout; no normalization), PyTorch's inverted dropout.

## Reported effects
| comparison | reported effect | setting | source |
|---|---|---|---|
| dropout against other regularizers | of the regularizers compared, it hinders memorization of noise most | memorization of noise | arxiv:1706.05394, l.575-576 |
| dropout p = 0.7 against none | best / last test error 12.7 / 16.6 → 8.8 / 10.4 (mixup 5.9 / 6.4) | PreAct ResNet-18, CIFAR-10 with 20% corrupted labels | arxiv:1710.09412, Table `table:corrupt`, l.514-518 |
| RealMLP without its dropout | +0.8 [0.2, 1.3]% error | tabular benchmarks | arxiv:2407.04491 (I002, Candidate fixes 3) |
| tuned dropout against none | 66.87 against 67.75 test balanced accuracy; one split, no uncertainty given | a 98K-row OpenML subset of UCI HIGGS, p tuned in [0, 0.8] | arxiv:2106.11189, `Tables/result_table.tex` l.27, `Tables/cocktail_search_space.tex` l.14-20 |
| dropout on a large DN | no gain for a 40M-row DN that was not overfitting | HIGGS-like physics data | arxiv:1410.3469 (I002, Candidate fixes 3) |
| dropout against one-epoch overfitting | no help (a different mechanism, sparse ID embeddings) | 10.07M click-through rows | arxiv:2209.06053, l.463-467 |

None of these reports a collapse of training.

## Implementation notes
- In an unnormalized SiLU MLP under AdamW at lr 4e-3, dropout 0.1-0.2 made training collapse to a constant output
  within 7 epochs (below). Watch the running training loss in the first epochs and the val AUC for an exact 0.5, and
  check the hidden layers for dead units (lesson `deep-unnormalized-silu-mlp-dies-under-adamw`, issue I003).
- Measure the training loss at fixed weights in eval mode (dropout off); the running training loss is in train mode.

## Our results
Setting of every result below: HIGGS, paper protocol (training rows [0, 10M), the 500k validation rows), a 5x512 SiLU
MLP without normalization, AdamW lr 4e-3, batch 1024, cosine over 40 epochs; validation only. Screen evidence: 3 seeds
per arm, 40 epochs, one control (E011: weight decay 1e-4; val BCE 0.46016 ± 0.00638, val AUC 0.87137 ± 0.00037). Effects
are arm minus control on the same seed, mean ± SD of the 3 pairs [paired t 95% interval, df 2]; rules and values from
`analysis/i002_screen_readout.py`, diagnosis from `analysis/i002_screen_diagnosis.py`.

- E015, p 0.1 (runs `i002-dropout01/8ee4930a6d-s1` to `-s3`), and E016, p 0.2 (`i002-dropout02/ead20ff4ea-s1` to
  `-s3`): all 6 seeds end with a constant output, val AUC 0.50000 and val BCE 0.69132 at the final weights (paired
  differences +0.23116 ± 0.00638 val BCE, −0.37137 ± 0.00037 val AUC). The val AUC peaks at epochs 2-3
  (0.83413-0.84824) and is 0.5 from epochs 7, 5, 7 (p 0.1) and 5, 5, 6 (p 0.2; seed 3 at 0.50002 in epoch 5). Both rules refuted, by the
  collapse. As a regularizer against memorization, dropout is not tested by these runs (rigor review of the
  screen, 2026-12-14): the status records that in this recipe it makes training collapse.
- Mechanism: the running training BCE rises by +0.035 to +0.083 from its minimum before a jump at lr 0.95-0.98 of the
  peak; an entire hidden layer dies (layer 5 at p 0.1, layer 4 at p 0.2); the second moments of AdamW for the hidden
  matrices fall to zero; the output bias learns the base rate. This is I003's failure, seen before at depth 8 without
  dropout (E008). p 0.2 collapses earlier in every seed pair.
- Status `hurts` for this setting. Dropout's effect on the overfitting it was meant to treat was not measured, because
  training did not survive; untested with normalization layers, a lower lr or the stronger weight decay that kept every
  unit alive at the same lr (E014).

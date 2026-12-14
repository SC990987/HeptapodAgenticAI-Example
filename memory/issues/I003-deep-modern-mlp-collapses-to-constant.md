---
type: issue
id: I003-deep-modern-mlp-collapses-to-constant
title: 8x512 SiLU MLP under AdamW collapses to a constant output after a loss spike
  (2 of 2 seeds)
status: open
severity: medium
phase: evidence
metric: auc
evidence: [E008-depth-8-hidden-layers-of-512-against-5-m, 'run:modern-mlp-adamw-8x512/313046bbf4-s1',
  'run:modern-mlp-adamw-8x512/313046bbf4-s2']
sources: []
experiments: []
tags: [modern-mlp, adamw, depth, dead-units, training-instability]
created: '2026-12-13'
updated: '2026-12-14'
metric_mode: max
---

## Symptom
Both seeds of the 8x512 arm of the modern screen (E008: 8 hidden layers of 512 SiLU units, no normalization,
AdamW lr 2e-3, weight decay 1e-4, batch 1024, cosine over 40 epochs; `configs/modern/mlp_adamw_8x512.yaml`) end
with a constant output: val AUC 0.5000 and val BCE 0.69132 at the final weights (`eval/val.json`), the entropy of
the 53% base rate. The collapse is abrupt and comes after a spike in the training loss, in the high-learning-rate
phase (`analysis/q006_curves.py` section 3): seed 1 jumps at step 37,295 (epoch 4, lr 0.99 of its peak) after a
spike of +0.0197, from val AUC 0.8547 at epoch 3 to 0.5; seed 2 spikes by +0.0456 in epoch 9 (val AUC 0.8109) and
jumps at step 91,885 (epoch 10, lr 0.89 of its peak), 0.5 from epoch 10. Afterwards each run outputs one score,
0.5299263 (seed 1) and 0.52961916 (seed 2), against a training base rate of 0.529950. Before the collapse the
8x512 runs differed from the 5x512 control of the same seed by -0.0062 to +0.0018 val AUC per epoch, over the
first 3 (seed 1) and 6 (seed 2) epochs, long before the control peaked. Seen in 2 of 2 seeds; no 5-layer run
collapsed (8 runs). That a spike preceded each jump is observed in two runs; whether it causes the dead layer is
not established (rigor review, 2026-12-14).

## Diagnosis
At the final weights one hidden layer is entirely dead (`analysis/q006_checkpoints.py` section 5): layer 8 in seed
1 (largest pre-activation -94.7) and layer 7 in seed 2 (-1,833). AdamW's second-moment estimate is 0 for every
hidden matrix, so no gradient reaches them and the runs cannot recover; the output bias alone learned the base
rate. The 5-layer runs also carry many dead units at their final weights (58-97% of the last hidden layer, I002),
so the deeper network differs in losing a whole layer at once. Candidate causes, not yet separated: a loss spike
under a large Adam step pushes a layer's pre-activations into SiLU's flat negative region (no normalization keeps
them centred); depth compounds the growth of activations through unnormalized layers. Lesson
`deep-unnormalized-silu-mlp-dies-under-adamw` (status hypothesis) records the mechanism as measured. Depth itself
was therefore not measured by E008.

## Literature
<!-- The problem named as papers name it: several phrasings, including the terms of other fields that
meet the same mechanism. Searches made, and papers that address it (card ids, with the section or
table where the method and its measured effect are reported). -->

## Candidate fixes
<!-- Ranked: method, source, why it fits the diagnosed cause, expected effect, cost, experiment id
once one tests it. -->

## Resolution
<!-- What fixed it (experiment ids, effect with uncertainty, on the metric that showed the problem and
on the primary metric), or why it stays open. Resolved: write a troubleshooting lesson. -->

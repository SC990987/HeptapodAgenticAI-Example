---
type: issue
id: I003-deep-modern-mlp-collapses-to-constant
title: Unnormalized SiLU MLPs under AdamW collapse to a constant output after a loss
  spike (8x512 at lr 2e-3; 5x512 at lr 4e-3 with dropout or with weight decay 4e-2;
  11 runs, the 3 at decay 4e-2 recovered)
status: open
severity: medium
phase: evidence
metric: auc
evidence: [E008-depth-8-hidden-layers-of-512-against-5-m, 'run:modern-mlp-adamw-8x512/313046bbf4-s1',
  'run:modern-mlp-adamw-8x512/313046bbf4-s2', E015-dropout-0-1-on-every-hidden-layer-of-the,
  E016-dropout-0-2-on-every-hidden-layer-of-the, 'script:analysis/i002_screen_diagnosis.py',
  E020-weight-decay-4e-2-against-2e-2-for-the-l, 'script:analysis/i002_confirm_diagnosis.py']
sources: []
experiments: []
tags: [modern-mlp, adamw, depth, dead-units, training-instability]
created: '2026-12-13'
updated: '2026-12-15'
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
of q006 collapsed (8 runs), but the dropout arms of the I002 screen later did (below). That a spike preceded each jump is observed in two runs; whether it causes the dead layer is
not established (rigor review, 2026-12-14).

Second trigger, 2026-12-14 (I002 screen, E015 and E016; `analysis/i002_screen_diagnosis.py` section 1, which puts
E008's runs through the same code): the screen's 5x512 recipe (E011: SiLU, no normalization, AdamW lr 4e-3, weight
decay 1e-4, batch 1024, cosine over 40 epochs) with dropout 0.1 or 0.2 on every hidden layer collapses the same way in
6 of 6 seeds: val AUC 0.50000 and val BCE 0.69132 at the final weights, one stored score per run (0.52981-0.53002).
The val AUC peaks at epochs 2-3 (0.83413-0.84824) and is 0.5 from epochs 7, 5, 7 (dropout 0.1) and 5, 5, 6 (dropout
0.2; seed 3 at 0.50002 in epoch 5). Before each jump the 2000-step running training BCE (train mode) rises from its minimum by +0.0345 to +0.0833
over 7-13 records, with single rises of +0.0190 to +0.0673 between two records, while the control of the same seed
(E011, no dropout) rises by at most +0.0010 between two records over the same steps (E008 by the same code: +0.0190
over 3 records and +0.0380 over 13; its 5x512 control at most +0.0013). The jumps come at lr 0.95-0.98 of the peak
(steps 41,060-62,590, epochs 5-7), and dropout 0.2 jumps earlier than 0.1 in all 3 seed pairs. Now 8 of 8 runs with
one of the two triggers have collapsed (2 at depth 8, 6 with dropout at depth 5); none of the screen's 18 runs
without dropout did (weight decay 1e-4 to 2e-2, symmetry copies, cut-out).

A third trigger, 2026-12-15 (E020: the 5x512 recipe without dropout at lr 4e-3 and weight decay 4e-2;
`analysis/i002_confirm_diagnosis.py` section 3; figure `i002-confirm-e020-instability` of the I002 report). The
running training BCE (2,000-step means) reaches the base-rate entropy (records at or above 0.68 after epoch 1) 3, 19
and 18 times in seeds 1-3, during epochs 5-18, after rises of more than 0.05 within an epoch at learning rates
0.58-0.96 of the peak (largest +1.741, seed 1, epoch 11). Seeds 2 and 3 also give a near-constant output at
validation: val AUC below 0.6 at epochs 6, 8 and 13 and at epochs 5-9 and 12 (lowest 0.4963 and 0.4701). Unlike the
eight collapses above, all three recover. Their final weights reach val AUC 0.87354, 0.87453 and 0.87286 (refuted
against E014 in I002). Seed 1 ends with 4% of hidden layer 4 and 14% of layer 5 dead, seeds 2 and 3 with none. At
weight decay 2e-2 over 120 epochs (E019) the same running BCE rises by more than 0.005 within an epoch 2, 7 and 4
times per seed, at epochs 32-60 (largest +0.0184), with no collapse. Eleven runs have now collapsed at least once (2
at depth 8, 6 with dropout, 3 at weight decay 4e-2); only the 3 at weight decay 4e-2 recovered.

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

The dropout runs (2026-12-14; E015, E016; `analysis/i002_screen_diagnosis.py` sections 1b-1d, first 20,000
validation rows) show the same mechanism. At the final weights one hidden layer is entirely dead in every seed: layer
5 at dropout 0.1 (largest pre-activation −2,600, −1,020, −4,690) and layer 4 at dropout 0.2 (−5,340, −8,170, −9,800;
layer 5 then constant), already at the patience-10 signal (epochs 12-14). At the val AUC peak (epochs 2-3) the deep
layers already carry many dead units (dropout 0.1: layer 4 43-91%, layer 5 3-91%). The square root of AdamW's second
moment is at most 8.3e-12 in every hidden weight matrix at dropout 0.1 and at most 3.1e-14 in dropout-0.2 seed 2, as
in E008 (0); dropout-0.2 seeds 1 and 3 keep a trickle (W1 median 1.1e-8 and 6.4e-7) that changes no output. Dropout
is therefore a second trigger of the same failure, at depth 5 and lr 4e-3, with a dose-response: p 0.2 collapses
earlier and at a shallower layer. How it triggers it is not separated (train-mode noise in every layer's input and
the 1/(1-p) rescaling are candidates), nor is the role of the rising training loss. The title's 8x512 is no longer
the only setting. A lead for the fixes, from the same screen: at lr 4e-3 and depth 5 without dropout, decoupled
weight decay 1e-2 and 2e-2 leaves no dead unit in hidden layers 1-4 at the final weights (layer 5: 1-6% and 0%),
against 8-14 / 30-37 / 80-83 / 96-97% in layers 2-5 at wd 1e-4 (E013, E014; diagnosis section 2c); it has not been
tried on a recipe that collapses.

Strong decoupled decay is itself a trigger, and may also be what lets a network recover (2026-12-15, E020;
`analysis/i002_confirm_diagnosis.py` section 3). At weight decay 4e-2 and the peak learning rate, decay alone
multiplies the weight matrices by exp(−lr × wd × 9,765) = 0.21 per epoch (0.996 at 1e-4), so weights that hold a
layer in SiLU's flat region shrink by a factor e within about 0.64 epochs. That would explain why all three E020
runs recovered, where none of the eight runs at weight decay 1e-4 did, but it is untested: no checkpoint was kept
from inside a collapse. It qualifies the lead above: decay 1e-2 to 2e-2 leaves no dead units at the final weights,
while 4e-2 causes collapses of its own.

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

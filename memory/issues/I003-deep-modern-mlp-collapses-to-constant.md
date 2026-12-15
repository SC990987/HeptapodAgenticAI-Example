---
type: issue
id: I003-deep-modern-mlp-collapses-to-constant
title: Unnormalized SiLU MLPs under AdamW collapse to a constant output after a loss
  spike (8x512 at lr 2e-3; 5x512 at lr 4e-3 with dropout, with weight decay 4e-2,
  or in 1 of 14 runs at 2e-2; 12 runs, the 4 with decay 2e-2 or 4e-2 recovered)
status: open
severity: medium
phase: evidence
metric: auc
evidence: [E008-depth-8-hidden-layers-of-512-against-5-m, 'run:modern-mlp-adamw-8x512/313046bbf4-s1',
  'run:modern-mlp-adamw-8x512/313046bbf4-s2', E015-dropout-0-1-on-every-hidden-layer-of-the,
  E016-dropout-0-2-on-every-hidden-layer-of-the, 'script:analysis/i002_screen_diagnosis.py',
  E020-weight-decay-4e-2-against-2e-2-for-the-l, 'script:analysis/i002_confirm_diagnosis.py',
  E022-final-model-of-i002-weight-decay-2e-2-at, 'run:i002-final/e436bf34ef-s7', 'script:analysis/i002_final_diagnosis.py']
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
times per seed, at epochs 32-60 (largest +0.0184), with no collapse in these three seeds (seed 3 loses 0.013 val
AUC for one epoch, at epoch 35; next paragraph). At 2e-2 over 120 epochs a collapse did come later, in one of E022's
five fresh seeds.

A fourth case, at weight decay 2e-2, 2026-12-15 (E022, I002's final model: E019's configuration with seeds 4-8;
`analysis/i002_final_diagnosis.py` section 1, which puts E019's and E022's eight runs through the code of
`analysis/i002_confirm_diagnosis.py` and `analysis/i002_screen_diagnosis.py`). Seed 7 collapses once and recovers.
Its live val AUC is 0.7756 after epoch 40 (val BCE 0.6002) and 0.5046 after epoch 41 (val BCE 0.6913), and the running
training BCE reaches the base-rate entropy: 6 records at or above 0.68 after epoch 1 (0.6841-0.6914, epochs 41-42;
epochs count a 'train' record's 0-based epoch + 1, as for E020, so `metrics.jsonl` labels these records 40 and 41).
The jump starts in the 1,765 unlogged steps that end epoch 40, at lr 0.76 of the peak, as a rise of +0.2319 between
the last record of epoch 40 and the first of epoch 41, with no build-up (the record before it lies 0.0016 above the
run's minimum); the measure of rises within an epoch misses it and finds one rise above 0.05 afterwards (+0.0605,
epoch 48, lr 0.67). The 1-epoch EMA reads val AUC 0.4118 after epoch 41 and 0.6856 after epoch 42, the 5-epoch EMA
0.8436 after epoch 41 and 0.7158 at its lowest, after epoch 43. The run recovers within epoch 42 (val AUC 0.8427) and
regains its pre-collapse best live val AUC (0.8675) at epoch 54, but keeps 5% of hidden layer 3, 53% of layer 4 and 66%
of layer 5 dead at the final weights (first 20,000 validation rows; 5, 53 and 53% at the kept EMA of epoch 99), against
0-9% of layer 4 and 12-26% of layer 5 in the other four seeds; AdamW's sqrt(v) exceeds 1e-8 in 45% of W4 and 16% of W5
(other seeds 82-100% and 63-74%). Its final val AUC is 0.88733 (other seeds 0.88739-0.88878), and its 1-epoch EMA
peaks at 0.88839 at epoch 99, 0.00375 below the mean of the other four (E022, Analysis). Three other runs of the
configuration lose 0.013-0.076 live val AUC for one epoch at lr 0.78-0.83 of the peak and recover by the next (E019 s3
at epoch 35; E022 s6 at epoch 38 and s8 at epoch 33, the latter with a rise of +0.0715 across the boundary of epochs
33 and 34). Over the eight 120-epoch runs at weight decay 2e-2 the running BCE rises by more than 0.005 within an epoch
2, 7, 4 (E019, as above) and 4, 1, 5, 7, 6 times per seed (E022 s4-s8), at epochs 26-61, and by more than 0.05 only in
E022 s7 (epoch 48) and s8 (+0.0870, epoch 45); none of the six 40-epoch runs at 2e-2 (E014, E021) has a record at or
above 0.68 or loses more than 0.01 val AUC in an epoch. Twelve runs have now collapsed at least once (2 at depth 8, 6
with dropout, 3 at weight decay 4e-2, 1 of 14 at weight decay 2e-2); the 4 at weight decay 2e-2 or 4e-2 recovered, the
one at 2e-2 with 53% of hidden layer 4 and 66% of layer 5 dead.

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
tried on a recipe that collapses. This holds for the 40-epoch runs only: at 2e-2 over 120 epochs the seven runs that
did not collapse end with 0-9% of layer 4 and 12-35% of layer 5 dead (E019, E022; `analysis/i002_final_diagnosis.py`
section 1e).

Strong decoupled decay is itself a trigger, and may also be what lets a network recover (2026-12-15, E020;
`analysis/i002_confirm_diagnosis.py` section 3). At weight decay 4e-2 and the peak learning rate, decay alone
multiplies the weight matrices by exp(−lr × wd × 9,765) = 0.21 per epoch (0.996 at 1e-4), so weights that hold a
layer in SiLU's flat region shrink by a factor e within about 0.64 epochs. That would explain why all three E020
runs recovered, where none of the eight runs at weight decay 1e-4 did, but it is untested: no checkpoint was kept
from inside a collapse. It qualifies the lead above: decay 1e-2 to 2e-2 leaves no dead units at the final weights
of 40-epoch runs, while 4e-2 causes collapses of its own.

The decay does not reach the biases (2026-12-15, E022; `analysis/i002_final_diagnosis.py` section 1g). In this code
AdamW's decoupled decay acts on the weight matrices only; the biases sit in a parameter group with weight decay 0
(`src/higgs/train.py`, `make_optimizer`). At the final weights of the eight 120-epoch runs at decay 2e-2, 1,559 of
the 1,560 dead units of hidden layers 3-5 have a bias below −10 (per-layer medians −11.5 to −15.1) and incoming
weights 16-56 times smaller in norm than the live units' (medians). Shrinking those weights moves a dead unit's
pre-activation toward its bias, which is below −10, so the decay keeps such a unit dead instead of reviving it. In
E022's seed 7, 213 of the 232 units of layer 4 dead at epoch 49 are still dead at epoch 120 (19 came back above −10,
with biases near −11), while layer 5 went from 99 dead units at epoch 49 to 339 at epoch 120. This limits the
shrinking-weights explanation of E020's recoveries above to units whose bias is not far negative. Fixes this points
to, all untested here: decay on the biases too, resetting dead units, normalization before the activation, and
clipping the update during a spike. The jump of seed 7 also shows a limit of the spike measure used above: it is a
rise of +0.2319 across an epoch boundary (the 1,765 steps after an epoch's last training record are not logged), so
a measure of rises within an epoch does not see it.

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

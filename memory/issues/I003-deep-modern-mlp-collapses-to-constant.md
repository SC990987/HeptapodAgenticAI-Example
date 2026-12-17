---
type: issue
id: I003-deep-modern-mlp-collapses-to-constant
title: Unnormalized SiLU MLPs under AdamW collapse to a constant output after a loss
  spike (8x512 at lr 2e-3; 5x512 at lr 4e-3 with dropout, with weight decay 4e-2,
  or in 1 of 14 runs at 2e-2; 12 runs, the 4 with decay 2e-2 or 4e-2 recovered)
status: resolved
severity: medium
phase: done
metric: auc_fall_max
evidence:
- E008-depth-8-hidden-layers-of-512-against-5-m
- run:modern-mlp-adamw-8x512/313046bbf4-s1
- run:modern-mlp-adamw-8x512/313046bbf4-s2
- E015-dropout-0-1-on-every-hidden-layer-of-the
- E016-dropout-0-2-on-every-hidden-layer-of-the
- script:analysis/i002_screen_diagnosis.py
- E020-weight-decay-4e-2-against-2e-2-for-the-l
- script:analysis/i002_confirm_diagnosis.py
- E022-final-model-of-i002-weight-decay-2e-2-at
- run:i002-final/e436bf34ef-s7
- script:analysis/i002_final_diagnosis.py
- script:analysis/i003_evidence.py
- E023-i003-screen-controls-three-collapses-rep
- E024-layernorm-before-the-activation-against
- E025-batchnorm-before-the-activation-against
- E026-adam-beta2-0-95-instead-of-0-999-against
- E027-layernorm-with-residual-connections-at-d
- script:analysis/i003_screen_readout.py
- script:analysis/i003_screen_diagnosis.py
- script:analysis/i003_screen_figures.py
sources:
- arxiv:1607.06450
- arxiv:1502.03167
- arxiv:2402.18762
- arxiv:2304.13013
- arxiv:2506.04805
- arxiv:2407.04491
- arxiv:1603.05027
- arxiv:2106.11959
- arxiv:2106.11189
- arxiv:2612.17786
- arxiv:1804.04235
- arxiv:2609.18314
- arxiv:2302.12902
- arxiv:2306.13812
- arxiv:1706.02515
- arxiv:2102.06171
- arxiv:1910.07467
- arxiv:2410.24210
- arxiv:2405.13698
experiments: [E023-i003-screen-controls-three-collapses-rep, E024-layernorm-before-the-activation-against,
  E025-batchnorm-before-the-activation-against, E026-adam-beta2-0-95-instead-of-0-999-against,
  E027-layernorm-with-residual-connections-at-d, E028-final-model-of-i003-i002-s-final-configu,
  E029-batchnorm-at-weight-decay-4e-2-instead-o]
tags: [modern-mlp, adamw, depth, dead-units, training-instability]
created: '2026-12-13'
updated: '2026-12-17'
metric_mode: min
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

Issue metric (2026-12-15, fix study step 1; `analysis/i003_evidence.py` sections 1 and 3, figures `i003-auc-fall` and
`i003-collapse-curves` of the I003 report): `auc_fall_max`, the largest fall of the live val AUC between two consecutive
validation evaluations (one per epoch) over the whole run; lower is better. A run collapses when a validation
evaluation after epoch 1 is below 0.6 or a running-training-BCE record after epoch 1 is at or above 0.68. All 50
modern-recipe runs (q006 and the I002 study) went through one code path; they are 48 distinct trainings, since E011
s1-2 repeat E007's lr-4e-3 runs bit for bit (160 training records and 40 evaluations each; the configs differ in name
and EMA logging only). The 12 collapses give auc_fall_max 0.2268-0.3709 in the 11 seen at validation and 0.0215 in
E020 s1, whose three records at the base-rate entropy fell between evaluations. The 36 other distinct runs give
0.0004-0.0760: at most 0.0085 except one-epoch dips in E017 s2 (0.0171, into epoch 12), E019 s3 (0.0128, epoch 35),
E022 s6 (0.0476, epoch 38) and s8 (0.0760, epoch 33). I002's decline spreads over many epochs and adds little: E009's
largest fall is 0.0018-0.0025 while its fall below the running maximum is 0.0233-0.0252. The lowest val AUC after
epoch 1 was set aside as the metric: in 29 of the 36 runs without a collapse it is the readout after epoch 2 or 3
(0.83825-0.85112), so it measures early training. By setting, runs that collapse at least once: E008 2/2, E015 3/3,
E016 3/3 (all 8 end collapsed), E020 3/3, E022 1/5 (all 4 recover), none in the other 13 settings; I002's final
configuration (E019 and E022) 1 of 8, Clopper-Pearson 95% interval 0.003-0.527. The training code does not log
`auc_fall_max` yet (step 3 adds it as a running maximum at every validation evaluation). labmind reads an issue metric
at the best-val-AUC epoch (I004), which precedes every collapse that ends a run, so the registered reading of this
study is the whole history of each run, by a readout script.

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

What holds a dead unit dead depends on the decay (2026-12-15, fix study step 1; `analysis/i003_evidence.py` section
2, last.pt of all 50 runs, first 20,000 validation rows; figures `i003-dead-units` and `i003-dead-bias`). At weight
decay 1e-4 to 1e-2 (E006-E013, E015-E018) no dead unit has a bias below −10, except in the last hidden layer of the
dropout runs (E015 4-27%; E016 100%, where layer 4 is wholly dead and layer 5 receives no input). The dead units of
layers 3-5 have median biases −0.33 in E011 (3,247 units; 90% between −1.57 and +0.05) and −0.15 in E008 (4,351;
smallest −1.83). Their incoming weights hold them dead, and the eight collapses that never recovered all ran at 1e-4. At 2e-2 and 4e-2 (E019, E020, E022) 99-100% of the dead units have a bias below −10, but so
do 21% of the 10,728 live units of layers 3-5 in E019 and E022 (median bias −6.33 live, −13.36 dead): a bias below −10
holds a unit dead once decay has shrunk its incoming weights. The bias lead above therefore applies to strong decay
only. Hidden layer 1 has no dead unit in any of the 50 runs.

Checked and ruled out (2026-12-15). A particular batch: arms of one seed share the initialization of an architecture
(`torch.manual_seed(seed)` before the model is built, `src/higgs/train.py` l.248) and the order of the training rows
(a permutation per epoch from a generator seeded with seed × 1,000,003 + epoch, l.370), so E015 and E016 see the
batches of E011, which never spikes. Numerical overflow: every parameter of the 50 final checkpoints is finite, and a
collapsed network outputs the base rate. Input scale: the features are used as released, already scaled
(`src/higgs/data.py`), and units die in layers 2-8, never in layer 1. Training on this machine is deterministic for
a configuration and a seed (E011 s1-2 against E007), so a collapse can be replayed with finer logging (per-step loss,
gradient and update norms, dead shares per layer) to time each layer's death; no replay has been run.

The collapses at single steps (2026-12-16, E023; `analysis/i003_screen_readout.py`, `analysis/i003_screen_diagnosis.py`
section 5, figure `i003-screen-steps`). Replays of E015 s2, E020 s3 and E022 s7 with step-level diagnostics equal their
originals in every logged value. No replayed collapse has an update-RMS spike (2.3 or more in some weight matrix) 1-8
steps before its onset (E023 rule 2: 3 collapses counted, 0 with a precursor). Each starts instead with batches whose
own loss lies far above the mean + 3.2 SD of the 10,000 before them and whose own update is large (lead 0): E020 s3 at
step 40,117 (batch BCE 2.7129, z 134; RMS 15.17-28.33 in all six weight matrices), E015 s2 at 28,872 (0.8290, z 19.9;
out.weight 15.20), at the start of a rise of the running BCE that lasted 18,188 steps to the first event, and E022 s7
in six batches of steps 390,054-390,407 (0.5887 to 416.6) after an intact epoch 39 (val AUC 0.86750); E022 s7's onset
by rule 2, step 380,226, is a single large batch 10,000 steps earlier. 13 of E022 s7's 20 batches more than 10 SDs
above their bar between epoch 2 and the first event hold one of the epoch's most extreme input rows (top decile of
batches by the largest |feature z-score| of a row; binomial p 3.9e-9 against 0.1), against 0 of 7 in E015 s2 and 0 of
7 in E020 s3. The layers die after the spikes: E020 s3's layer 5 is 99.4% dead at the probe 133 steps after its onset
batch, and E022 s7's 99.6% at the probe 1,446 steps after 390,054 (the run recovered from epoch 42); hidden layer 1
never reached 50% dead in any replay. Only the depth-8 seed 3 (not counted) shows the precursor pattern of
arxiv:2304.13013 (l.707): its out.weight update RMS reached 2.3 at 19 of the 30 steps before its loss rose at step
40,580, while every batch loss stayed within its bar.

What the fixes change (2026-12-16, E024-E027; `analysis/i003_screen_diagnosis.py` sections 1-4 and 7, figures
`i003-screen-curves` and `i003-screen-auc-fall`). With LayerNorm or BatchNorm before each SiLU, 0 of 6 seeds fail in
beds A and C where 6 of 6 controls failed (Fisher one-sided p 0.0011 each), auc_fall_max is at most 0.00567 and
0.00068, and no unit is dead by this issue's criterion in any layer at the final weights. AdamW β2 0.95 prevents the
collapse at weight decay 4e-2 but brings it forward with dropout 0.1 (val AUC below 0.6 from epoch 4 in all three
seeds, against epochs 7, 5, 7 in E015's). Under weight decay the normalized networks lose units in another way: the
norm gain goes to near 0 (absolute value below 1e-3) in 47-58% of BatchNorm layer-1 units and 42-77% of layer 5 at
decay 2e-2 and 4e-2 (LayerNorm 20-45% and 71-84%). The BatchNorm units of layers 1-4 then sit with gain 0 and shift
at SiLU's minimum (−1.2785, where SiLU's derivative is zero), and their incoming and outgoing weights receive gradients
below 1e-8 (AdamW's second moment); the issue's dead criterion (largest pre-activation below −10) does not count
them. The BatchNorm runs also peak early at bed D (epoch 30) and lose 0.0042-0.0048 val AUC by epoch 40, with a
train-val BCE gap at the final weights 3.1-3.4 times E014's, and their logged EMA readouts are wrong: the EMA weights
are read with the live model's running statistics (5-epoch EMA 0.689-0.703 at bed C as logged, 0.896-0.897 with the
statistics recomputed).

## Literature
Phrasings (2026-12-15, fix study step 2), for the search:
- The symptom: a deep MLP trained by Adam collapses to a constant output (the class prior) after a spike of the
  training loss; a whole hidden layer stops responding and never recovers at weak weight decay.
- The mechanism: dead (dying) units of a gated activation (SiLU, Swish, GELU) pushed into the flat negative region
  receive no gradient and Adam's second-moment estimate decays to zero; a large Adam step during a loss spike moves a
  layer's pre-activations far below zero; nothing re-centres pre-activations in an unnormalized network; decoupled
  weight decay that skips the biases shrinks a dead unit's weights and leaves it behind a negative bias.
- Other fields' names for it: dying ReLU; dormant neurons, loss of plasticity and unit recycling or resetting (deep
  reinforcement learning, continual learning); loss spikes and training instability in large-model training (update
  clipping, Adam's epsilon and beta2, normalization placement); saturation of units (early neural-network literature);
  signal propagation and activation growth through deep unnormalized networks.
- The setting: tabular binary classification (UCI HIGGS, 28 features, 10M training rows), MLPs of 5-8 hidden layers of
  512 SiLU units without normalization or residual connections, AdamW at lr 2e-3 to 4e-3 with betas (0.9, 0.999),
  batch 1024, cosine schedule with one warm-up epoch, weight decay 1e-4 to 4e-2 on the weight matrices only.

Search (2026-12-15, literature scout): arXiv by title and abstract for each phrasing (dormant neurons, loss of
plasticity, dying ReLU, loss spikes with Adam, update clipping, Adam instability, self-normalizing networks, layer
normalization, weight standardization, training without normalization) and Semantic Scholar forward citations of
ReDo (arxiv:2302.12902) and StableAdamW (arxiv:2304.13013). Cards made: arxiv:2304.13013, 1804.04235, 2506.04805,
2609.18314, 2302.12902, 2306.13812, 2402.18762, 1502.03167, 1607.06450, 1706.02515, 2102.06171, 1603.05027,
1910.07467, 2612.17786; updated with I003 notes: 2407.04491, 2410.24210, 2106.11189; used: 2106.11959, and
2405.13698 (I002's card) for AdamW's averaging timescale. All 18 cards of the search pass `labmind lit verify`
(2026-12-15). Found but not carded, so not cited: 1903.06733, 2005.06195, 2501.06842, 2304.09871, 2002.04745,
1903.10520, 1502.01852, 1812.01187, 2410.09754, 2502.11034, 2502.17055, 2412.17113. No paper studies a tabular task at
10M rows with AUC, and none studies the collapse of a tabular network: the tabular papers report accuracy or error on
data sets of up to 1.2M rows (arxiv:2106.11959, l.306) and RMSE on up to 13M rows in TabM's check on large data
(arxiv:2410.24210, `tab:large`, l.511-575, l.1060); their only AUCs come from data sets of under 20,000 rows (arxiv:1706.02515,
HTRU2, l.1210-1222). The mechanism papers come from continual learning, deep RL, large vision-language and language
models, translation, small models trained full-batch or with small batches, and CNNs, often with figures only or
single runs.

Reference check of the I003 report, section 2 (2026-12-15): FIX REQUIRED with 13 findings, all confirmed in the
sources and corrected here and in the report; the wording below is the corrected one. Three re-checks of sections 2
and 3 followed: the sentence on which tabular papers report AUC needed two more rewrites (TabM scores three TabReD
classification sets of 109,341-267,645 training rows by ROC-AUC and repeats its comparison with ROC-AUC on its
two-class sets; RealMLP averages 1 − AUC over data sets of at most 500,000 rows), the bound on the centred input
features was rounded (0.000136, now printed unrounded), and seven cards were corrected (arxiv:1804.04235, 2410.24210,
2407.04491, 2106.11959, 1706.02515, 2402.18762, 2609.18314). PASS on the fourth check, 2026-12-15.

Reference check of section 3 after the revision of E023's rule 2 (2026-12-15): FIX REQUIRED with one finding, the
paraphrase "the second deviation within 10 steps" for the paper's "multiple deviations in an interval of 10"
(arxiv:2304.13013, l.1163); the report and E023 now quote the paper and state the reading (a second deviation within
the 9 steps after the first), and the card's spike heuristics now include l.1162-1163. PASS on the second check. Left
for the final check at step 6: the card's Semantic Scholar BibTeX is an `@Article` with journal ArXiv and booktitle
NeurIPS, so a rendered reference list would print ArXiv rather than the venue.

## Candidate fixes
Ranked by expected benefit per unit of cost for the collapse (2026-12-15). Ranks 1-3 are config switches that exist.
1. Tested 2026-12-16: LayerNorm supported (E024), BatchNorm supported and chosen (E025); see the screen's outcome
   below. Normalization before the activation, `model.norm: layer` (LayerNorm) or `batch` (BatchNorm); the Block already
   puts it between the linear map and SiLU, where arxiv:1502.03167 (l.450) and arxiv:1607.06450 (l.167) place it.
   Fits: it re-centres the pre-activations at every step, and LayerNorm is invariant to a shift of all incoming
   weights (arxiv:1607.06450, l.273), the step that lowers a whole layer at once. Evidence: layer norm with weight
   decay "highly effective" against plasticity loss (arxiv:2402.18762, l.750; Adam, continual benchmarks, figures);
   an MLP struggled without the mean subtraction of batch norm in the random-label variant (l.1088), but "most of the
   benefits of the mean subtraction from batch normalization seen here were replicated by input centering" (l.1090),
   at an MLP learning rate of 1e-5 (l.808), 400 times below our 4e-3; our inputs are not centred (17 of 28 features
   have training means 0.960-1.051, `analysis/i003_evidence.py` section 0b) but feed layer 1, where no unit has died.
   A ResNet-20 without normalization fell to chance in 10 of 10 runs, while with batch norm its accuracy eroded from
   0.78 to 0.75 without a fall (arxiv:2612.17786, App. D, l.1013-1014, l.1040-1046; SGD with momentum, l.438, at step
   size 0.01 without and 0.03 with batch norm). Tabular, accuracy: BN on a 9x512 AdamW network, 67.75 to 68.90
   balanced accuracy on a 98K-row Higgs subset (arxiv:2106.11189, `Tables/result_table.tex` l.27; one split),
   MiniBooNE LN 0.9313, BN 0.9262, plain ReLU 0.9250 (arxiv:1706.02515, l.7636; one split). Against: over 121 UCI data
   sets the unnormalized ReLU network with MSRA initialization ranked above both (average rank differences −0.240,
   LayerNorm −0.198, BatchNorm +0.504; arxiv:1706.02515, `tab:uci` l.1039-1045, definitions l.940-941); dead units
   still accumulated under online normalization in continual MNIST (arxiv:2306.13812, l.581, l.635). Cost: config
   only; overhead on MPS unmeasured. BatchNorm's running statistics do not follow a weight EMA (the readout I002
   chose), LayerNorm computes the same at training and test. To screen.
2. Tested 2026-12-16: inconclusive (E026; refuted with dropout, supported with weight decay 4e-2). Lower Adam beta2,
   `optim.betas: [0.9, 0.95]`. Fits: v follows g² within about 20 steps instead of 1,000 (our
   arithmetic, 1/(1 − β2)), so a weight whose gradient returns after a quiet period does not take an outsized step
   ("stuck-in-the-past" updates, arxiv:2304.13013, l.673-680; arxiv:2506.04805, l.457-469). Evidence: loss spikes "can
   be avoided by reducing the β2" (arxiv:2304.13013, l.616; CLIP, figures); fewer spikes at lower beta2 in a 187M
   language model (arxiv:2506.04805, l.751-773); RealMLP uses 0.95, and 0.999 instead raises the shifted geometric
   mean of its meta-train classification error by 2.0% relative, approximate 95% CI 1.6-2.4%, with the learning rate
   re-tuned per ablation (arxiv:2407.04491, l.811-812, l.1131, caption l.1117). Limits: without warm-up and with β1 = 0
   (no factored second moment), β2 0.99 stayed unstable at 0.4 BLEU (0.1 at 0.999), while β1 0.9 alone gave 23.1
   (arxiv:1804.04235, `tab:results` rows A, B, F; one BLEU per setting); in six small models (four trained full-batch,
   l.1157-1193; modular arithmetic at batch 512, l.1133, l.1145) the spiking phase lies where 1 - beta2 <= C_L(1 -
   beta1), with C_L 3.49-3.72 estimated from the walls' exponents (arxiv:2609.18314, l.632, l.666-668,
   `tab:wall-exponents` l.797-812; the direct boundary fits are gamma = 2.21 delta^0.92 to 3.84 delta^1.05), and
   periodic spikes were detected at beta1 0.9 with beta2 0.95 in all six panels (Fig. `fig:six-boundaries`, l.626,
   read from the figure). Cost: none. Whether our spikes come from a stale v is not measured. To screen.
3. Tested 2026-12-16 at depth 8 with LayerNorm: supported (E027; no collapse, val AUC below the 5-layer network's).
   Residual connections with normalization, `model.residual: true` with `model.norm`. Fits: a dead branch adds about
   zero, so the output still sees the layers below and their gradients flow (arxiv:1603.05027, l.105-115); it lets the
   layers above read around a dead layer rather than preventing it. Evidence: with batch norm, a silent inner layer
   (50-64 of 64 channels) left the head's inputs working through the shortcut and accuracy eroded from 0.78 to 0.75
   with no fall by task 2,000, "a dead hidden layer does not end plasticity when the head can read around it"; without
   normalization the network fell to chance in 10 of 10 runs (arxiv:2612.17786, App. D, l.1036-1046; SGD with
   momentum); tuned tabular ResNet with BN 0.244 against tuned MLP 0.252 error on 500K-row Higgs (arxiv:2407.04491,
   l.2910; mean over 10 splits ± an approximate 95% CI, l.2882); deeper tabular ResNets easier to train
   (arxiv:2106.11959, l.1798). Cost: config only (hidden layers 2-8 are 512 to 512). Mainly for depth 8. To screen at
   depth 8.
4. Set aside by E023's rule 2 on 2026-12-16 (no update-RMS spike 1-8 steps before any of the three replayed
   collapses; untested, not refuted: the RMS spikes on the step of the loss spike). Per-tensor update clipping
   (Adafactor's d = 1, StableAdamW): divide a tensor's step by max(1, RMS of g/sqrt(v)).
   Evidence: without warm-up and with β1 = 0, d = 1 took the unfactored optimizer from 0.1 to 21.5 BLEU and the
   factored one (Adafactor) from 0.2 to 22.4 (arxiv:1804.04235, `tab:results` rows A, H, C, J; one BLEU per setting);
   "28 out of 30" loss spikes followed an RMS spike of the patch-embedding layer (`visual.conv1.weight`, l.693) by 1-8
   iterations, and "the same predictive relationship does not exist for the RMS in other transformer layers"
   (arxiv:2304.13013, l.707-708). Cost: a custom optimizer step and tests. Only if a replay shows RMS spikes before our
   collapses.
5. Set aside with rank 4 (E023, rule 2). Larger Adam eps, `optim.eps`: caps the step of weights whose sqrt(v) fell below eps; raising eps at spike onset
   removed the instability of a two-layer full-batch network (arxiv:2506.04805, l.694). No value known that spares
   live weights. Config only. After the replay.
6. Set aside with rank 4 (E023, rule 2). Global gradient-norm clipping, `train.grad_clip`: under Adam a stale v still lets the step exceed the threshold
   (arxiv:1804.04235, l.301); clipping at 1 was stable but worse than update clipping (arxiv:2304.13013, l.742-745);
   TabM clips at 1.0 on tabular MLPs (arxiv:2410.24210, l.1023). Config only. After the replay, with logged gradient
   norms.
7. Lower peak lr, `optim.lr`: spikes grow with the lr (arxiv:2304.13013, l.615-617); costs AUC at 4e-3 (I002), and
   lengthens AdamW's averaging timescale 1/(lr × wd) (arxiv:2405.13698), which I002 tuned. Fallback only.
8. Parametric or leaky activation (RealMLP, arxiv:2407.04491, l.799-803): removing it raises the shifted geometric mean
   of classification error by 0.5% relative, approximate 95% CI −0.2 to 1.2%, not significant (l.1140); leaky ReLU
   "slightly decreases the number of dormant neurons but does not mitigate the issue" (arxiv:2302.12902,
   `source/8.appendix.tex` l.298); a non-saturating activation "does not resolve the underlying problem of
   preactivation distribution shift" (arxiv:2402.18762, l.728). Small code. Set aside.
9. Decay on the biases: would release the units that strong decay leaves behind a bias below −10 (Diagnosis); acts on
   recovery, not on the collapse; no paper tests it; RealMLP (arxiv:2407.04491, l.1001) and FT-Transformer
   (arxiv:2106.11959, l.1788; the paper says nothing of the ResNet's biases) do not decay biases. Small code. Set aside
   as a hypothesis for the 120-epoch recipe.
10. Recycling dormant units (ReDo, arxiv:2302.12902; continual backprop, arxiv:2306.13812): repairs after the fall;
    fewer switch-offs need not mean no fall: a step-size ramp that halved the switch-offs (3.28 against 7.50 a task)
    did not delay a continual network's fall (arxiv:2612.17786, l.347-354; SGD with momentum), and 98% of its
    switched-off units returned within ten tasks (l.246). Moderate code. Set aside.
11. SELU networks (arxiv:1706.02515): SELU also saturates for large negative inputs. Set aside.
12. Adaptive gradient clipping (arxiv:2102.06171, l.288): SGD evidence only; same stale-v limit as 6. Set aside.
Not candidates: RMSNorm rescales without re-centring (arxiv:1910.07467, l.136-139); TabM's ensembling halves the
dead-unit share (0.29 ± 0.17 to 0.14 ± 0.09 dead, arxiv:2410.24210, l.678) with k = 32 forward passes per input, whose
runtime "can be (significantly) lower than ×k" on parallel hardware (l.249).
Diagnostic before ranks 4-6: replay a collapsing run (training is deterministic here) and log each weight matrix's
update RMS, sqrt(mean(g²/max(v, eps²))) (arxiv:2304.13013, l.739, l.1202-1204), with gradient norms and dead shares
per layer; report the first layer separately, since in arxiv:2304.13013 only the input layer's RMS predicted spikes.

Screen (2026-12-15, fix study step 3; records written before any run): ranks 1-3 as E024 (LayerNorm), E025
(BatchNorm) and E026 (β2 0.95) on beds A (dropout 0.1, control E015), C (weight decay 4e-2, control E020) and D
(weight decay 2e-2 at 40 epochs, control E014, for the val AUC cost), and E027 (LayerNorm with residual connections)
on bed B (depth 8, control E008 with a third seed); 3 seeds per arm, 40 epochs. E023 replays E015 s2, E020 s3 and
E022 s7 with step-level diagnostics: it checks that the existing runs can serve as controls and decides whether ranks
4-6 are screened next. Rules: E024, Hypothesis and prediction; E023's rule 2 (ranks 4-6) was revised on 2026-12-15
before any run to work at the resolution of single steps (an update RMS of at least 2.3 1-8 steps before the onset of
the loss rise, the onset tied to the collapse), because a smoke run showed that the first version could not be met
(E023, revision note). Queue `queue/q012-i003-screen.yaml`, 34 runs, about 19.3 h alone on the GPU.

Screen outcome (2026-12-16, step 4; q012 ran 2026-12-15 20:03 to 2026-12-16 15:52 CST, all 34 runs complete;
`analysis/i003_screen_readout.py`, reproduced by `analysis/i003_screen_diagnosis.py` section 0 and by the rigor
review, which accepted every claim, seven of eight with caveats). E023: rule 1 holds (the replays equal their
originals), so the existing runs are the controls; rule 2 is not met (3 collapses counted, 0 with a precursor), so
ranks 4-6 stay set aside. E024 LayerNorm supported, E025 BatchNorm supported, E026 β2 0.95 inconclusive, E027
LayerNorm with shortcuts at depth 8 supported. The registered choice is BatchNorm: its mean auc_fall_max over the six
collapse-bed seeds (0.00029) ties LayerNorm's (0.00194) within 0.005, and its bed-D val AUC is higher (0.88671 against
0.88418). β2 0.95 is not supported, so no combination. Numbers in Resolution and in the I003 report, section 4.

## Resolution
Mitigated, 2026-12-16 (fix study step 4). Normalization before each SiLU prevents the collapse in the two settings
that collapsed in every seed at depth 5 (q012; seeds 1-3, 40 epochs, validation, final weights and whole run
history). With LayerNorm (E024) or BatchNorm (E025), 0 of 6 seeds failed with dropout 0.1 or weight decay 4e-2,
against 6 of 6 control seeds (E015, E020; Fisher one-sided p = 0.0011 for each arm). auc_fall_max over those six
seeds: 0.00002-0.00567 with LayerNorm (mean 0.00194) and 0.00003-0.00068 with BatchNorm (mean 0.00029), against
0.0215-0.3709 in the controls. At weight decay 2e-2, where the controls (E014) did not collapse, the final-weights val
AUC moved by +0.00044 (95% CI −0.00059 to +0.00146) with LayerNorm and +0.00296 (+0.00135 to +0.00458, paired t p =
0.016) with BatchNorm, paired by seed. The registered choice is BatchNorm (E025). At depth 8, LayerNorm with identity
shortcuts (E027) left 0 of 3 seeds failing where 3 of 3 controls collapsed (E008 s1-2, E023's seed 3), at a final val
AUC of 0.86104-0.86243, below the 5-layer network's at the same learning rate. AdamW β2 0.95 (E026) prevented the
collapse at weight decay 4e-2 (0 of 3) but not with dropout (3 of 3, earlier than the controls). The replays (E023)
found no update-RMS spike 1-8 steps before any of three collapses, so update clipping, a larger ε and gradient
clipping stay set aside, untested rather than refuted. Rigor review (2026-12-16): accept with caveats; nothing shows
prevention at weight decay 2e-2 over 120 epochs, and the mechanism (pre-activations kept centred) is consistent with
the diagnosis but not measured.

Mitigated rather than resolved: the fix is screened at 40 epochs only. I003's final model (E028: I002's final
configuration with BatchNorm, 120 epochs, seeds 4-8, its EMA readout with BatchNorm statistics re-estimated for the
averaged weights) decides by its rules 1-2 whether the issue is resolved for that configuration. Two effects of
BatchNorm to watch there (E025): the val AUC declines late in the anneal, and under weight decay many units are
switched off by a norm gain near 0. Troubleshooting lesson: `deep-unnormalized-silu-mlp-dies-under-adamw`.

Resolved for its final configuration, 2026-12-17 (fix study step 6), decided on validation by E028's registered rules
before its test evaluation (`analysis/i003_final_readout.py --validation`, copied into E028's Results). The
configuration is I002's final one with BatchNorm before each SiLU: 5x512, AdamW lr 4e-3, weight decay 2e-2, batch
1024, cosine over 120 epochs, seeds 4-8 (E028). 0 of 5 seeds failed (rule 1 supported): auc_fall_max 0.00110-0.00185,
no val AUC below 0.6 and no running training BCE record at or above 0.68 after epoch 1, where E022 failed in 2 of the
same seeds (seed 7 collapsed, auc_fall_max 0.2710; seed 8, 0.0760). Over the steps where E022's seed 7 collapsed
(388,836-392,600), E028's seed 7 had a highest batch BCE of 0.4892 against 416.6, and no dead unit at any probe. The
kept checkpoint (rule 3: the 1-epoch weight EMA at its best val AUC, epochs 70-75, BatchNorm statistics re-estimated
for the averaged weights) reads val AUC 0.89878 ± 0.00013, above rule 2's bar of 0.88959, and +0.00740 above E022's
kept checkpoint paired by seed (95% CI +0.00519 to +0.00960, p = 0.0007; reported beside rule 2, not decisive). Rigor
review (2026-12-17): accept with caveats. The verdict covers this configuration only. Rule 1 alone would pass with
probability 0.24 if BatchNorm did nothing, so the evidence that BatchNorm prevents the collapse remains the screen's
(beds A and C); BatchNorm was not run at depth 8, the title's 8x512 (E027 tested LayerNorm with shortcuts there); the
kept EMA's val AUC lies above the predicted range of 0.889-0.897. I002's mitigation does not carry over to the final
weights: the live val AUC falls by 0.0105 from its peak at epochs 80-87 to epoch 120 (E022: under 0.001), and the
final weights end 0.0067 below E022's (paired), so the final model depends on the EMA kept on validation
(issue I006-batchnorm-mlp-memorizes-late-in-the-cosi). This paragraph was committed (15ff745) before E028's
registered test evaluation, which ran once at 20:02 UTC: test AUC 0.89905 ± 0.00016 at the kept EMA, "above E022 on
test" (+0.00734, 95% CI +0.00508 to +0.00961, paired t p = 0.0008) and "above 0.893" (+0.00605, 95% CI +0.00586 to
+0.00624; 14.5 evaluation standard errors of the five-seed mean, 0.000417), with objective 2 waiting for E004 (E028,
Results). The rigor review of the test claims accepted them with caveats: the comparison with E022 holds at the
checkpoints each keeps (at the final weights E028 lies 0.0067 below E022 on validation), and the p-value against 0.893
measures the distance from one number without a spread, reached by a network with 2.9 times the parameters of "DN 6
layers" in our count (the paper gives none) at 0.51-0.54 of E003's training arithmetic (`analysis/i003_final_test_noise.py`). Report:
`reports/I003-deep-modern-mlp-collapses-to-constant/`.

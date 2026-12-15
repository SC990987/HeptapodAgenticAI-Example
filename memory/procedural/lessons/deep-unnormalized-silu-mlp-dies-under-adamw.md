---
type: lesson
id: deep-unnormalized-silu-mlp-dies-under-adamw
title: 'An unnormalized SiLU MLP under AdamW can collapse to a constant output when
  a hidden layer dies: at depth 8, with dropout, or at weight decay 4e-2 (which recovered)'
kind: troubleshooting
status: hypothesis
scope: [higgs, tabular, mlp, silu, adamw, no-normalization, batch-1024]
evidence: [E008-depth-8-hidden-layers-of-512-against-5-m, 'run:modern-mlp-adamw-8x512/313046bbf4-s1',
  'run:modern-mlp-adamw-8x512/313046bbf4-s2', E006-modern-mlp-baseline-5x512-silu-adamw-cos,
  E015-dropout-0-1-on-every-hidden-layer-of-the, E016-dropout-0-2-on-every-hidden-layer-of-the,
  E020-weight-decay-4e-2-against-2e-2-for-the-l, E019-weight-decay-2e-2-at-120-epochs-the-regi,
  E022-final-model-of-i002-weight-decay-2e-2-at, 'run:i002-final/e436bf34ef-s7', 'script:analysis/i002_final_diagnosis.py']
sources: ['arxiv:2106.11959']
created: '2026-12-13'
updated: '2026-12-15'
---

## Lesson
When a deep MLP without normalization or residual connections ends with a validation AUC of exactly 0.5, check for a
dead layer before reading the result as a property of the architecture: in E008 an 8x512 SiLU network under AdamW
(lr 2e-3, wd 1e-4, batch 1024) collapsed to a constant output in both seeds (epochs 4 and 10), because every unit of
one hidden layer had a pre-activation far below zero on every row, so no gradient reached any weight again. Fixes to
try, none tested yet in this project: normalization with a residual path (the pre-norm residual block of card
`arxiv:2106.11959`, eq. resnet), a lower learning rate, gradient clipping.

## When it applies (and when it does not)
- Symptoms in the order seen in E008's two runs (the order is observed, not shown to be causal): the activations
  grow layer by layer through the unnormalized network from the first
  epochs (median |pre-activation| 0.4, 3.3, 22, 86, 220, 386 in hidden layers 1-6 at epoch 3) and most units of the
  deepest layers are already dead while the network still learns (at the best epoch, 87% and 95% in layers 6-7 of
  seed 1, 98-99% in layers 6-8 of seed 2); the
  2000-step running training loss spikes during the high-lr phase (+0.020 and +0.046 between records); one spike
  ends in a jump to the entropy of the base rate (0.6913), and the validation AUC is 0.5 from the next epoch on.
  Whether the spike kills the layer, or a dying layer causes the spike, two runs cannot tell.
- A milder form appears in 5-layer networks with the same recipe (E006): 58-97% of the last hidden layer dead at
  the final weights, the network still trains. Whether those dead units cost AUC is not measured.
- Depth is not required: at depth 5 (5x512, lr 4e-3, wd 1e-4), dropout 0.1 or 0.2 on every hidden layer triggers the
  same collapse in 6 of 6 seeds (E015, E016; 2026-12-14), at epochs 5-7, with an entire hidden layer dead and zero
  second moments; without dropout, none of 18 runs of the same screen collapsed.
- Not seen with tanh, SGD and batch 100 (the paper's DN, E003), nor tested with normalization, residual connections,
  other activations, other optimizers or learning rates below 2e-3 at depth 8. Two seeds of one configuration: a
  hypothesis about what makes a deep network trainable here, not a measured fix.
- Weight decay at 1e-4 cannot repair it within a run: its whole-run shrink factor is 0.962 (E006,
  `analysis/q006_curves.py`, section 4), while the dead layer's largest pre-activations were −95 (seed 1) and
  −1,833 (seed 2).
- Strong decoupled decay triggers it, and the network then recovers. At lr 4e-3 and depth 5 without dropout,
  weight decay 4e-2 (E020) sent the running training loss of all 3 seeds to the base-rate entropy several times
  during epochs 5-18; seeds 2 and 3 also gave a near-constant output at validation (val AUC below 0.6 for 1-5
  epochs at a time). All three recovered and ended at val AUC 0.873-0.875, with at most 14% of one layer dead. At
  2e-2 the running loss rose by more than 0.005 within an epoch once in E014's three 40-epoch runs and 2-7 times per
  seed in E019's 120-epoch runs (epochs 32-60, largest +0.0117 to +0.0184 per seed), with no collapse in those
  three; decay 1e-2 and 2e-2 leave no dead unit in hidden layers 1-4 at the final weights of 40-epoch runs, against
  8-14 / 30-37 / 80-83 / 96-97% in layers 2-5 at wd 1e-4 (E013, E014; `analysis/i002_screen_diagnosis.py`, section
  2c). At 2e-2 over 120 epochs one of E022's five fresh seeds (seed 7) collapsed once, at the end of epoch 40 at 0.76
  of the peak learning rate (val AUC 0.5046 after epoch 41), and recovered within epoch 42, keeping 53% of hidden
  layer 4 and 66% of layer 5 dead; the seven 120-epoch runs that did not collapse end with 0-9% of layer 4 and 12-35%
  of layer 5 dead. So 1 of the 14 runs at 2e-2 collapsed (E014, E019, E021, E022; `analysis/i002_final_diagnosis.py`,
  section 1). The dead units sit behind biases below −10 (1,559 of 1,560 in layers 3-5 of the eight 120-epoch runs),
  which the decoupled decay of this code does not reach (it acts on the weight matrices only), so shrinking the
  weights moves a dead unit's pre-activation toward that bias and does not revive it. Recovery at 4e-2, against
  none in the eight collapses at 1e-4, fits the per-epoch shrink by decay alone at the peak learning rate (0.21
  against 0.996); untested.

## Evidence
- E008, run:modern-mlp-adamw-8x512/313046bbf4-s1 and -s2 (2026-12-13, validation): final val AUC 0.5000 in both,
  one distinct validation score each (0.5299263 and 0.52961916, the training base rate 0.529950 within 0.0004);
  peaks 0.85474 (epoch 3) and 0.86210 (epoch 6) before the collapse; against the 5x512 control of the same seed,
  −0.0028 and −0.0062 after epoch 1, then within 0.002 until seed 2's spikes in epochs 7-9. Collapse at step 37,295 (epoch 4, lr 0.99 of its peak) and step 91,885 (epoch 10,
  lr 0.89 of its peak) (`analysis/q006_curves.py`, section 3).
- Dead layer and no gradient (`analysis/q006_checkpoints.py`, section 5, first 20,000 validation rows): seed 1's
  hidden layer 8 and seed 2's hidden layer 7 are 100% dead at the final weights (seed 2's layer 8 then receives a
  constant input); AdamW's median sqrt(v) is 0 for all eight hidden weight matrices in both runs, against 1.2e-3 to
  3.0e-5 for the live layers of the 5x512 control. Figure
  `reports/E006-modern-mlp-baseline-5x512-silu-adamw-cos/figures/q006-collapse-and-dead-units`.
- E015 and E016 (2026-12-14, validation; `analysis/i002_screen_diagnosis.py`, section 1, the same code run on E008):
  dropout 0.1 and 0.2 in the 5x512 lr 4e-3 recipe; val AUC 0.5 from epochs 7, 5, 7 and 5, 5, 5; the running training
  BCE rises by +0.0345 to +0.0833 from its minimum before each jump (the control of the same seed by at most +0.0010
  between records); at the final weights hidden layer 5 (dropout 0.1) or 4 (dropout 0.2) is entirely dead in every
  seed, and sqrt(v) is at most 8.3e-12 in every hidden weight matrix except a trickle in two dropout-0.2 seeds. One
  stored score per run, 0.52981-0.53002.
- E020 (2026-12-15, validation; `analysis/i002_confirm_diagnosis.py`, section 3): weight decay 4e-2 in the 5x512 lr
  4e-3 recipe without dropout. Running-training-BCE records at or above 0.68 after epoch 1: 3, 19 and 18 in seeds
  1-3 (epochs 5-18), after rises above 0.05 within an epoch at 0.58-0.96 of the peak learning rate (largest +1.741);
  val AUC below 0.6 at epochs 6, 8, 13 (seed 2) and 5-9, 12 (seed 3); final val AUC 0.87354, 0.87453, 0.87286.
  Dead units at the final weights: seed 1 4% of layer 4 and 14% of layer 5, seeds 2 and 3 none. E019 (decay 2e-2,
  120 epochs), section 2f of the same script: 2, 7 and 4 rises above 0.005 within an epoch, no collapse.
- E022 seed 7, run:i002-final/e436bf34ef-s7 (2026-12-15, validation; `analysis/i002_final_diagnosis.py`, sections
  1 and 1e-1g): six running-BCE records at 0.6841-0.6914 in epochs 41-42 after a rise of +0.2319 across the boundary
  of epochs 40 and 41 (no build-up; the within-epoch measure misses it); val AUC 0.7756 after epoch 40, 0.5046 after
  41, 0.8427 after 42; final val AUC 0.88733; 5% / 53% / 66% of hidden layers 3-5 dead at the final weights, sqrt of
  AdamW's second moment above 1e-8 in 45% of W4 and 16% of W5 (other seeds 82-100% and 63-74%).
- Card `arxiv:2106.11959` (Ideas to test) for the pre-norm residual block, a candidate fix only.

## How to apply
- Detect: a final val AUC of 0.5, or `eval/val_scores.npz` with one distinct value, means a constant output. Then
  run `analysis/q006_checkpoints.py` (sections 4-5) on the run's checkpoints: per hidden layer, the share of units
  whose largest pre-activation is below −10 and of units with output SD below 1e-6, and AdamW's second moments
  (`exp_avg_sq`) in `checkpoints/last.pt`. A 100% dead or constant layer and zero second moments confirm it.
- Watch for it while training: in both E008 runs, spikes of the running training loss during the high-lr phase
  preceded the jump (two runs; untested as a warning sign); the val AUC per epoch shows the jump one epoch later.
  Count rises across epoch boundaries too: the last stretch of each epoch is not logged, and E022 seed 7's jump
  (+0.2319) and seed 8's spike (+0.0715) fall across a boundary.
- Before reading depth as a hypothesis result, make the deeper network trainable first (normalization, residual
  connections, a lower lr or gradient clipping) and compare depths with the same blocks.

---
type: experiment
id: E008-depth-8-hidden-layers-of-512-against-5-m
title: 'Depth: 8 hidden layers of 512 against 5 (modern MLP, lr 2e-3, 40 epochs)'
status: completed
result: refuted
hypothesis: Going from 5 to 8 hidden layers of 512 raises the 2-seed mean val AUC
  of the modern MLP by more than 0.002
stage: screening
baseline: E006-modern-mlp-baseline-5x512-silu-adamw-cos
runs: [modern-mlp-adamw-8x512/313046bbf4-s1, modern-mlp-adamw-8x512/313046bbf4-s2]
queue: queue/q006-modern-screen.yaml
sources: ['arxiv:1402.4735']
tags: [modern, screening, depth]
date: '2026-12-13'
---

## Hypothesis and prediction
In the paper, depth mattered more than width: shallow networks stayed near 0.841 from 1,000 to 10,000 hidden
units, while DNs of 3, 4, 5 and 6 layers (2 to 5 hidden layers of 300) gave 0.850, 0.872, 0.885 and 0.893
(Suppl. Table 3; card
`arxiv:1402.4735`, Claims and Published results). This arm asks whether depth still pays under modern training.

Prediction: 8 hidden layers of 512 beat 5 by more than 0.002.

Decision rule: supported if the 2-seed mean val AUC exceeds E006's by more than 0.002 and both seeds exceed both of
E006's; refuted if the mean gain is below 0.0005; inconclusive otherwise. Report the cost beside the gain (8x512 has
1,853,953 parameters, about 1.7 times E006's time per epoch in the synthetic timing).

Metric and fidelity, common to the modern screen (E006-E010), fixed 2026-12-13 before any of its runs: the val AUC
of the final weights at the end of the cosine schedule (`train.select: final`, no selection over epochs), on the
full protocol data (train rows [0, 10M), the full 500k validation split), seeds 1 and 2 in every arm (the task's
minimum for a comparison). Screening: no test evaluation, and no claim against the paper from it; a winner is
confirmed with more seeds first. Why full data and not the 2.6M-row screen: at batch 1024 a 40-epoch run of 5x512
costs about 20 minutes (synthetic timing, 2026-12-13), and the 2.6M-row screen of `configs/screen/` keeps the
paper's slow schedule, which at 200 epochs ranks models before their learning rate has annealed (lesson
`reproduction-stopped-before-lr-anneal-falls-short`).

## Setup
- Config `configs/modern/mlp_adamw_8x512.yaml`: E006 with `model.widths` of eight 512s, nothing else changed (no
  residual connections or normalization); seeds 1-2, queue `queue/q006-modern-screen.yaml`.
- Runs `modern-mlp-adamw-8x512/313046bbf4-s1`, `-s2`. One full-data epoch took 49.7 s with validation (run
  `calibrate/a3afab5705-s1`), 1.74 times E006's: about 33 min per seed. Reading: as E006, Setup.

## Results
**Not a measurement of depth.** Both 8x512 runs collapsed to a constant output (val AUC 0.50000 from epoch 4 in
seed 1 and from epoch 10 in seed 2, to the end; `analysis/q006_curves.py`, section 3), so E008 measured the collapse,
not the value of depth.

Analyzed 2026-12-13 (validation only; no test file exists for these runs). Run health and provenance: E006, Results.
Registered metric, the final weights (`eval/val.json`; `analysis/q006_rules.py`).

| arm | run | final val AUC | final val BCE | peak val AUC (epoch) | active h |
|---|---|---|---|---|---|
| 5x512 (E006) | `modern-mlp-adamw/2e42d05b76-s1` | 0.86403 [0.8630, 0.8650] | 0.47264 | 0.87051 (16) | 0.44 |
| 5x512 (E006) | `modern-mlp-adamw/2e42d05b76-s2` | 0.86494 [0.8640, 0.8659] | 0.47126 | 0.87169 (17) | 0.46 |
| 8x512 | `modern-mlp-adamw-8x512/313046bbf4-s1` | 0.50000 | 0.69132 | 0.85474 (3) | 0.77 |
| 8x512 | `modern-mlp-adamw-8x512/313046bbf4-s2` | 0.50000 | 0.69132 | 0.86210 (6) | 0.79 |

**Rule: refuted, as registered.** Mean gain −0.36448 against E006 (paired DeLong −0.36403 ± 0.00050 for seed 1 and
−0.36494 ± 0.00050 for seed 2; a Welch test is degenerate, the two 8x512 values being equal), below 0.0005. The
outcome measures a training failure, not depth: both runs collapsed to a constant output early in training and never
recovered. Cost: 0.77 / 0.79 active hours per seed beside q007, 69.2 / 70.8 s per epoch, 1.7 times the 5x512
control's 40.1 / 41.4 s (`analysis/q006_curves.py`, section 5).

`labmind compare modern-mlp-adamw modern-mlp-adamw-8x512 --baseline modern-mlp-adamw --also loss` (its "best
val_auc" is the in-training peak, here from epochs 3 and 6, before the collapse; not the registered metric):

```
grp  config    experiment              n  best val_auc       val_loss @sel      time/run
A    2e42d05b  modern-mlp-adamw        2  0.8711 ± 8.38e-04  0.4469 ± 9.63e-04  27m08s
B    313046bb  modern-mlp-adamw-8x512  2  0.8584 ± 0.0052    0.4654 ± 0.0084    46m54s
B vs A: val_auc diff -0.01268 (Welch p=0.172)
B vs A: val_loss @sel diff +0.01843 (Welch p=0.195)
```

The collapse (`q006_curves.py`, section 3; `analysis/q006_checkpoints.py`, section 5, on the first 20,000 validation
rows; figure `reports/E006-modern-mlp-baseline-5x512-silu-adamw-cos/figures/q006-collapse-and-dead-units`):
- Seed 1: the 2000-step running training BCE reached 0.4685 (step 31,295, epoch 4), rose by +0.0197 to 0.4882,
  held at 0.4875, jumped to 0.6288 at step 37,295 (epoch 4 of 40, lr 1.97e-3, 0.99 of its peak) and stayed at
  0.6912-0.6915 from step 41,060 on; an earlier spike in epoch 3 (0.4760 to 0.4883 at step 25,530) had recovered.
  Val AUC 0.8547 after epoch 3, 0.5000 from epoch 4.
- Seed 2: spikes in epoch 7 (0.4645 to 0.4852, step 66,590) and epoch 9 (0.4598, 0.4728, 0.5184, 0.5483 at steps
  80,120-86,120; val AUC 0.8109 after epoch 9), a partial recovery to 0.4941 (step 89,885), then the jump to 0.6955 at
  step 91,885 (epoch 10, lr 1.78e-3, 0.89 of its peak). Val AUC 0.8598 after epoch 8, 0.5000 from epoch 10.
- Before the collapse, 8x512 minus the 5x512 control of the same seed, epoch by epoch: −0.0028 / +0.0018 / −0.0001
  (seed 1, epochs 1-3) and −0.0062 to +0.0011 over epochs 1-6 of seed 2, so no difference beyond −0.0062 to
  +0.0018 in the first 3-6 epochs, up to the 8x512 runs' own peaks (epochs 3 and 6) and long before the control's
  (epochs 16-17); then −0.0098, −0.0069 and −0.0565 in seed 2's spiking epochs 7-9 (`q006_curves.py`, section 3).
  This is early training, not what depth gives at convergence.
- The collapsed network predicts the base rate: every validation event gets 0.5299263 (seed 1, logit +0.11985) or
  0.52961916 (seed 2, +0.11862), against the training base rate 0.529950 (logit +0.11995), the constant that minimizes
  the BCE (0.69135 on training, 0.69132 on validation).
- Mechanism, as far as two runs show it: a dead-unit cascade. With no normalization, the median |pre-activation|
  grows through the first six hidden layers (seed 1 at its peak, epoch 3: 0.38, 3.3, 21.9, 85.8, 220, 386, then 297
  and 120 in layers 7-8, where
  most units are dead), and SiLU units whose pre-activation stays below −10 for every row output 0 and pass no
  gradient. At the peaks, hidden layers 6-7 of seed 1 were already 87% and
  95% dead and layers 6-8 of seed 2 98%, 99% and 99%. After the collapse a whole layer is dead: seed 1's layer 8 (100%;
  largest pre-activation −94.7 at the final weights), so the output is its bias; seed 2's layer 7 (100%; largest
  pre-activation −1,833), so layer 8 receives a constant input. No gradient reaches any weight matrix: AdamW's
  second-moment estimate (median sqrt(v) per matrix) is 0 for all eight hidden matrices in both runs (seed 2's output
  matrix 1.2e-6), against 1.2e-3 to 3.0e-5 for the live layers of the 5x512 control. Weight decay cannot revive the
  units within the run (whole-run shrink factor 0.962, `q006_curves.py`, section 4).

## Analysis
The registered outcome is "refuted", but depth was not measured: the 8x512 network failed to train. The failure is
the extreme of a pathology every arm of the screen shows (E006, Results): weights grow under AdamW with negligible
weight decay, activations grow geometrically through the unnormalized layers, and units deep in the network die. In
five layers the last hidden layer ends 58-97% dead but some units survive; in eight, the likely sequence is that a
loss spike during the high-lr phase pushes the last live units of a deep layer negative, after which the network has
no gradient and cannot come back. That order is inferred from two runs (the 2000-step loss records, and the
checkpoints at the peak, at the first MonitorBased signal and at the end), not observed step by step. Both seeds
failed the same way, at epochs 4 and 10, so this is the configuration's behavior, not bad luck.

What would make depth testable: normalization and a residual path (the pre-norm residual block of card
`arxiv:2106.11959`, eq. resnet, which its authors find easier to train deeper), a lower learning rate, or gradient
clipping. Until a deep network trains stably, the paper's depth result (card `arxiv:1402.4735`, Suppl. Table 3) has no
modern counterpart in this project.

## Follow-ups
- Troubleshooting lesson `deep-unnormalized-silu-mlp-dies-under-adamw` (hypothesis): the symptoms, the checks
  (constant validation scores, zero AdamW second moments, a 100% dead layer) and the fixes to try.
- Retest depth only with normalization or residual connections, against a 5-layer network with the same blocks.

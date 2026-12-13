---
type: experiment
id: E005-validate-the-late-checkpoint-weight-aver
title: Validate the late-checkpoint weight-average probe on the 6-layer DN runs, rule
  registered before the runs
status: queued
result: pending
hypothesis: On E004's five runs, the averaged weights of two unselected snapshots
  20 epochs apart read noisy at epochs 180 and 200 and converged at the last two snapshots
  before the 2014-rule stop, by a rule fixed before the runs, in at least 4 of 5 seeds
  each with no inversion
stage: confirmation
baseline: E004-6-layer-dn-5-hidden-layers-of-300-under
runs: []
queue: queue/q007-dn6-published.yaml
sources: [late-checkpoint-weight-average-probes-sgd-noise-floor, 'arxiv:1803.05407',
  'arxiv:2411.18704']
tags: [probe, lesson-validation, dn6]
date: '2026-12-13'
---

## Hypothesis and prediction
The lesson `late-checkpoint-weight-average-probes-sgd-noise-floor` stays `supported`: its only registered threshold
(+0.001) failed in one of three seeds, and the sign and significance of the gain did not separate a noisy run from
an annealed one (rigor review of 2026-12-12; lesson, Status). Its Status asks for a rule written before the data,
on two unselected snapshots a fixed number of epochs apart, with a threshold set against a noise scale and z > 3,
tested on runs not used to set it, in at least two seeds. E004's five runs are such runs.

Rule, fixed 2026-12-13 before any E004 run exists:
- Snapshots: `checkpoints/epoch_XXXX.pt` of E004's five runs, kept every 10 epochs; no validation selection
  touches them.
- Pairs per seed, 20 epochs apart: (i) the noisy pair, `epoch_0180.pt` and `epoch_0200.pt` (momentum ramping to
  0.99, learning rate far above its floor); (ii) the annealed pair, `epoch_{E-20}` and `epoch_E`, where E is the
  largest multiple of 10 not after the 2014-rule stop (E = 1000 if the cap stops the run).
- Weight average: w = (wA + wB) / 2 over all parameters (the network has no normalization layers or buffers).
- Statistic: G = AUC(w) - max(AUC(wA), AUC(wB)) on the full validation split, with the paired DeLong z of w against
  the better snapshot (the statistic of `analysis/consolidation_probe_posthoc.py`, section B).
- Noise scale: s = the SD over E004's five seeds of the val AUC at the protocol checkpoint (E004, final weights).
- Reading per pair: noisy if G >= 0.25 s and z > 3; converged if G < 0.05 s; inconclusive otherwise.
- Prediction: pair (i) reads noisy in at least 4 of 5 seeds, pair (ii) reads converged in at least 4 of 5, and no
  seed reads pair (i) converged or pair (ii) noisy.
- Outcome for the lesson: if the prediction holds, the lesson is validated with this rule as its How to apply
  (after the rigor review). If it fails, the lesson stays supported with the failure recorded; if pair (ii)
  reads noisy in 2 or more seeds, the probe mislabels annealed runs and its diagnostic use is deprecated.

Why the noise scale is the seed spread and not a scale from within one run: the averaging gain and the
epoch-to-epoch fluctuation of val AUC both grow with the iterate noise, so their ratio need not differ between the
two states, and the DeLong z of nearly identical models is large even for tiny gains (z 1.9-3.4 at the DN's stop,
`analysis/consolidation_probe.py`, B). The seed SD does not depend on the state of one run and is the scale on
which differences between models matter here.

The thresholds were chosen with the DN's numbers in view, so those numbers are not evidence for the rule. With
the DN's val SD (0.0018, E003) they would read the unselected `epoch_0200`/`epoch_0225` pairs (+0.00165, +0.00023,
+0.00177, +0.00258, +0.00060; `analysis/consolidation_probe_posthoc.py`, B) noisy in 4 of 5 seeds (seed 2
inconclusive), and the pairs at the stop (+0.00001 to +0.00003; `analysis/consolidation_probe.py`, B) converged
in 5 of 5.

The analysis script (`analysis/e005_probe_validation.py`) implements this text; any deviation from it is
reported as post hoc.

## Setup
- Runs: E004's five runs (`configs/baldi2014/dn6_all_published.yaml`, seeds 1-5, queue
  `queue/q007-dn6-published.yaml`), with `runtime.snapshot_every_epochs: 10` and every snapshot kept.
- Validation split only. No training of its own: about a minute of evaluation per seed once E004 has finished.

## Results
<!-- Paste `labmind compare` output: effect size with uncertainty, cost. -->

## Analysis
<!-- Why it worked or failed; anomalies; whether the decision rule was met. -->

## Follow-ups

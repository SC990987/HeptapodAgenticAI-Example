---
type: experiment
id: E033-eight-copy-symmetry-averaging-of-e028-at
title: Eight-copy symmetry averaging of E028 at evaluation
status: planned
result: pending
hypothesis: Averaging each E028 seed's validation predictions (ema1_best) over the
  eight copies of every event made by rotating all azimuthal angles by pi, negating
  them and negating all pseudorapidities raises its val AUC by at least 0.0003; predicted
  +0.0003 to +0.0012, less than the five-seed ensemble's +0.00237 (E031) because copies
  of one network differ less than seeds
stage: screening
baseline: E028-final-model-of-i003-i002-s-final-configu
runs: []
queue: null
sources: ['arxiv:2002.01427', E017-training-on-random-symmetry-copies-for-t, E021-symmetry-copies-on-top-of-weight-decay-2,
  E028-final-model-of-i003-i002-s-final-configu]
tags: [symmetry, test-time-augmentation, transfer-hypothesis, research-2026-12-17]
date: '2026-12-17'
---

## Hypothesis and prediction
Written 2026-12-17, before any transformed copy of an event was scored by an E028 network.

Rotating all six azimuthal angles together, negating all of them, or negating all pseudorapidities maps a collision
event to one the detector records just as often, with the same label. Averaging a network's prediction over the eight
copies of each event that these transformations make removes the part of the prediction that breaks them. On the ATLAS
HiggsML data, training on such copies with the mean over the eight at inference was the largest single gain over a
baseline, +7.98 ± 0.05% against +7.58 ± 0.05% for ensembling (arxiv:2002.01427, Table `tab:add_test`, AMS metric). In
this project the eight-copy mean raised the val AUC of E003's DN seeds by +0.00123 ± 0.00005 and of two lr-4e-3 seeds
by +0.00564 ± 0.00041 (agenda Next up 2b, `analysis/i002_symmetry_check.py`), while training on random copies on top
of weight decay 2e-2 brought no gain (E021, refuted). E028 was never checked. E031 showed that its seeds still differ
near the decision boundary; copies of one network should differ less than seeds, hence the smaller predicted gain. The
result also says whether symmetry-equivariant networks can gain anything here through these symmetries: if E028's
predictions are already invariant, such networks have nothing to add from them.

Rule. For each of E028's five seeds at ema1_best, gain = val AUC of the mean prediction over the eight copies minus the
val AUC of the events as given; the rule uses the mean gain over the seeds.
1. Mean gain >= 0.0003, about two seed standard deviations of E028: supported. E028 is not invariant; the eight-copy
   mean becomes a candidate for the final model (eight forward passes per event, its own registered test evaluation),
   and invariant inputs or architectures move up in Next up.
2. Mean gain < 0.0001: refuted. E028 is invariant to these transformations within seed noise, and symmetry-equivariant
   architectures leave Next up.
3. Otherwise inconclusive.
Reported as well: the AUC change of each single transformed copy (a drop shows that the network is not invariant) and
the eight-copy mean on top of the five-seed ensemble of E031.

## Setup
Plan: `analysis/i002_symmetry_check.py` extended to E028's BatchNorm checkpoints at ema1_best (statistics re-estimated,
I005). Each angle column is rotated by its own half-range (1.7413 to 1.7436 in the scaled units,
`analysis/research_object_slots.py`) with wrap-around and reflected about its own centre, as in that script. Validation
only: 4M forward passes per seed, minutes, as a queue entry or on the CPU at low priority with three threads.

## Results
<!-- Paste `labmind compare` output: effect size with uncertainty, cost. -->

## Analysis
<!-- Why it worked or failed; anomalies; whether the decision rule was met. -->

## Follow-ups

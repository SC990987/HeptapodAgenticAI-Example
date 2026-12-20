---
type: experiment
id: E046-object-transformer-with-every-azimuth-me
title: Object transformer with every azimuth measured from the lepton's, fed as cos
  and sin
status: planned
result: pending
hypothesis: 'Measuring each object''s azimuth from the lepton''s and feeding it as
  (cos, sin) makes E034''s transformer exactly invariant to rotations of the event
  about the beam axis and removes the wrap-around at plus or minus pi, so it learns
  more from the same rows: at 10 epochs (lr 2e-3, seed 1) its kept EMA-1 val AUC averaged
  over E033''s eight copies exceeds the E034 check''s 0.903160, read the same way,
  by at least 0.0003, and at 40 epochs its three-seed mean exceeds q018''s three E034
  seeds, read the same way, by more than two standard errors of the difference; predicted
  +0.0003 to +0.0010'
stage: screening
baseline: E034-transformer-over-the-six-objects-with-th
runs: []
queue: null
sources: ['arxiv:2110.03336', 'arxiv:2410.23179', 'arxiv:2510.09768', 'arxiv:2503.15029',
  'arxiv:2607.18022', E033-eight-copy-symmetry-averaging-of-e028-at, E034-transformer-over-the-six-objects-with-th]
tags: [objformer, symmetry, canonicalization, azimuth, transfer-hypothesis, research-2026-12-19]
date: '2026-12-19'
---

## Hypothesis and prediction
Written 2026-12-19, before any code for it and before q018's results were read.

E034's transformer reads each azimuth as its scaled column (`higgs.objformer`, docstring), so it has to learn from the
data both that an angle wraps around at ±π and that rotating all six objects together about the beam axis changes
nothing. It has not learned the second exactly. Scored on E033's eight copies of the validation rows, the E034 check
(`e034-lrcheck-2e-3/8e71e8f048-s1`: lr 2e-3, seed 1, 10 epochs, kept EMA-1) reads 0.902552 as given and 0.903160
averaged over the eight, +0.000608 (paired DeLong SE 0.000036). The rotation pair alone gives +0.000344 and the four
reflections +0.000391; the SD over events of the logit change from the events as given is 0.137 to 0.265 for the seven
other copies (`analysis/e034_check_symmetry_copies.py`, 2026-12-19, 340 s on the CPU; output in
`reports/E046-object-transformer-with-every-azimuth-me/tables/`). E028's five MLPs gained +0.000944 the same way (E033).

A canonical frame makes a network exactly invariant without new parameters: frame averaging with a frame of one
element (arxiv:2110.03336), here the lepton's azimuth, which every event has. Frame-averaged DGCNN reached a
normal-estimation error of 0.071 ± 0.009 against 0.112 ± 0.001 for DGCNN trained and tested on rotated copies, on the
largest of the three datasets (Table `tab:normal`). For a rigid-body regression task, built-in equivariance beat
training on transformed copies at every compute budget, with "a loss that is lower by approximately a factor of 2"
(arxiv:2410.23179, l.629-648, l.700-713); augmentation matched it only when the number of epochs was sufficiently
large (l.692-700). Averaging over the group at evaluation gave "only a minimal improvement" in neural force fields
(arxiv:2510.09768, l.1423-1451). On collider events, a rotary encoding of each object's φ raised a message-passing
network from 0.7794 to 0.7859 test AUC on about 475k ttH events (arxiv:2607.18022, Table `tab:scaling`(a)).
Multi-frequency rotary encodings break the 2π periodicity (arxiv:2503.15029, l.308-341) and act only on the attention
weights, so the frame, which also puts Δφ into the tokens' values, is tested instead. The network computes Δφ from the
inputs, a physics quantity that the user's decision of 2026-12-18 allows (TASK.md, Out of scope); reports say so.

Prediction: +0.0003 to +0.0010 over the control read the same way. The outside evidence comes from regression tasks
and from far smaller data, and 10M events may already teach most of the symmetry, so a gain near 0 would not surprise.

Rule. Readout: the kept 1-epoch EMA on the CPU, averaged over E033's eight copies (`higgs.symmetry`) with the code of
`analysis/e034_check_symmetry_copies.py`; for a network exactly invariant to rotations the eight copies reduce to the
four reflections. The as-given reading is reported beside it.
1. Stage 1, the check (10 epochs, seed 1 as the E034 check, lr 2e-3): Gain1 = the check's eight-copy val AUC minus
   0.903160. Gain1 >= +0.0003: go to stage 2. Gain1 < 0: refuted, stop. Otherwise inconclusive, stop.
2. Stage 2, the screen (40 epochs, seeds 1-3): Gain2 = the mean eight-copy val AUC of the three seeds minus the mean
   of q018's three E034 seeds read the same way (E045's cache, `runs/_e045_sym8/`). Supported if Gain2 > 0.0002 and
   more than twice its standard error (Welch, from the two sets of three seeds); refuted if Gain2 < 0; inconclusive
   otherwise.
3. Cost: the time per epoch may be at most 1.2 times E034's (166 s); above that the result is reported and the variant
   is not adopted.

If supported, the frame variant takes E034's place in the next final ensemble, which needs a registration of its own;
E045 and its test evaluation are unchanged. E041's pair biases are already invariant to the rotation and can be
combined with the frame.

## Setup
- Change, implemented after q018 has finished (each q018 run imports `src/` when it starts): a switch of `model.kind:
  objformer`, off by default, that takes each event's lepton azimuth φ_ℓ in radians from its scaled column
  (`PHI_RANGES` in `higgs.objformer`) and gives every other object Δφ = φ - φ_ℓ, wrapped to (-π, π], as (cos Δφ, sin
  Δφ) in place of its φ column. Tokens: lepton (pT, η); missing energy (magnitude, cos Δφ, sin Δφ); jets (pT, η, cos
  Δφ, sin Δφ, b-tag); the event token (the seven masses) unchanged. Everything else as E034: width 64, depth 4, 4
  heads, ffn_mult 4, slot embeddings, class token.
- Tests: rotating the six azimuths by one common angle, across the seam included, leaves the output unchanged to float
  tolerance; with the switch off the network and its outputs are E034's.
- Recipe: `configs/modern/e034_objformer.yaml` (AdamW lr 2e-3, batch 1024, one warm-up epoch then cosine, weight decay
  on the linear weights, kept 1-epoch EMA) under an experiment name of its own.
- Cost: the check about 0.5 h; the screen about 1.85 h per seed, 5.5 h for three (a 40-epoch E034 seed costs 1.22 E028
  runs).
- Queue: written by the ml-engineer with the code.

## Results
<!-- Paste `labmind compare` output: effect size with uncertainty, cost. -->

## Analysis
<!-- Why it worked or failed; anomalies; whether the decision rule was met. -->

## Follow-ups
- With E041's pair biases, if E041 beats E034 in q018 and this record is supported.

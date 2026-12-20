---
type: experiment
id: E045-final-ensemble-q018-s-transformer-seeds
title: 'Final ensemble: q018''s transformer seeds with E031''s five MLPs, chosen on
  validation'
status: planned
result: pending
hypothesis: 'Mixing the three q018 seeds of the transformer variant that E034''s and
  E041''s registered outcomes pick with E031''s five E028 networks, at equal weight
  per architecture, reads a higher val AUC than either alone, because the two architectures
  err in different events; predicted: the mixture at least 0.0005 above the better
  of the two on validation, and the chosen model''s test AUC more than 0.003 above
  E028''s 0.89905.'
stage: final
baseline: E028-final-model-of-i003-i002-s-final-configu
runs: []
queue: null
sources: [E031-five-seed-validation-ensemble-of-e028-a, E034-transformer-over-the-six-objects-with-th,
  E041-object-transformer-with-part-pair-featur, E033-eight-copy-symmetry-averaging-of-e028-at,
  E028-final-model-of-i003-i002-s-final-configu]
tags: []
date: '2026-12-19'
---

## Hypothesis and prediction
Written 2026-12-19, after q018 started at 08:31 CST and before any of its results was read; the one q018 number seen
is seed 1's live val AUC after epoch 1, 0.8546, which `labmind status` displayed. Seen before this design as well:
E034's three 10-epoch checks and 14 exploratory mixtures of them with E028's and E032's networks on the validation
rows (E034, Analysis; up to 0.90488), and E028's five test AUCs (2026-12-17, five ledger entries).

The 10-epoch transformer check at lr 2e-3 reads 0.90255 on validation, +0.00139 over E031's five-network ensemble (one
seed; E034, Results), and it errs in other events than the MLPs: the rank correlation of its scores with E031's is
0.977, against 0.986 between two E028 networks, and its gain over E031 lies at high masses and with two b-tags, where
E031's own gain over one network is smallest (r 0.00 across 104 slices; E034, Analysis). The check and E031's mean,
half and half, read 0.90424 (exploratory). A three-seed transformer ensemble from q018 averages out part of the
transformer's seed noise, so a mixture should gain less over it than over one check, but the gain from the MLPs'
different errors should remain. Prediction: M (Setup) at least +0.0005 above the better of T and E031 on validation,
and the chosen model's test AUC more than 0.003 above E028's 0.89905.

## Setup
Members, each read at its kept 1-epoch EMA (`ema1_best`) on the CPU; scores combine as the mean of probabilities.

- E031: E028's five networks, `i003-final/1732524321-s4` to `-s8`.
- T: the three q018 seeds of the transformer variant V (E034: `e034-objformer/b3446b2f12-s1` to `-s3`; E041:
  `e041-objformer-pairs/da6f2828b5-s1` to `-s3`). The q016 checks are not members: they chose the rate and informed
  this design.

Variant V, from the screens' registered outcomes (E034 and E041, rule and amendment of 2026-12-19):

- a variant qualifies if its rule 1 holds against E035 and its three-seed mean kept EMA-1 val AUC is above the compute
  bar at its measured c;
- if both qualify, V is E041 when its three-seed mean exceeds E034's by at least 0.0002 and the mean of the three
  seed-paired differences exceeds twice its standard error (SD over the square root of 3); otherwise V is E034, the
  cheaper;
- if one qualifies, V is that one; if a seed of V does not finish, T is formed from the seeds that did, provided at
  least two did;
- if neither qualifies, there is no T, and the candidates reduce to C2 and E031 over E033's eight copies.

Candidates, a closed list in order of inference cost per event:

- C1 = T: three transformers, 4.83M multiply-adds per event for E034, 5.04M for E041;
- C2 = E031: five MLPs, 5.30M;
- C3 = M = ½T + ½E031: each transformer weighs 1/6 and each MLP 1/10, about 10.1M;
- C4 = M8: M with each member's probability averaged over E033's eight symmetry copies of every event (the event as
  given, its azimuthal angles rotated by π, reflected, its pseudorapidities reflected, and their combinations; E033),
  eight times C3's cost.

No other weights, members or mixtures are scored for this decision.

Selection on validation (all 500,000 rows): let B be the candidate with the highest val AUC. The chosen model is the
cheapest candidate whose val AUC lies below B's by less than 0.0002, or by no more than twice the paired DeLong SE of
their difference on the validation rows; B itself always qualifies.

Uncertainty, reported beside every validation number of the chosen model and beside its differences from E031 and from
E028's mean network: the paired DeLong SE over the validation rows, and a leave-one-seed-out jackknife within each
architecture (three delete-one ensembles for T, five for E031, the variance being the sum of the two), as E031's
review set out. The claims are descriptive, for this one ensemble; no replicate ensembles are trained.

Cost, stated beside the result: training in E028 runs (E031 five; T three times V's c, about 3.7 for E034; M about 8.7
for E034) and inference per event as above. The decision log's compute bar stops at c = 5, so a chosen model above it
is described as better at higher compute, with its cost.

Test evaluation, once, of the chosen model only, after this record and its readout script are committed with the
user's approval:

- the readout script `analysis/final_ensemble_readout.py`, written with this registration and checked on fake numbers,
  applies the selection above to the validation score files, then reads the test scores of the chosen model's members
  only;
- transformer members are scored with `python -m higgs.evaluate <runs> --split test --checkpoint ema1_best --device
  cpu --reason "<E045's registered test evaluation>"`, so the test ledger records each; for C4 the eight copies are
  scored on test through the same command (an option of `higgs.evaluate`, added and tested before the test look),
  never by a separate script;
- E028's five networks' existing `test@ema1_best` scores (seen on 2026-12-17) are read only by the readout script,
  which records the reads in its output, since labmind writes no ledger entry for `test@` reads (agenda, Open
  questions 6);
- before any test AUC is printed: each member's checkpoint sha256 equals the one recorded at the validation selection,
  each member's test AUC equals its ledger entry, and every score file covers the same 500,000 test rows with the same
  labels;
- registered comparisons on test: the chosen model against each of E028's five networks by paired DeLong on the same
  events (mean and range of the differences, with the jackknife SE beside them), and against 0.893, worded as better
  at higher compute, with the cost;
- no other mixture is ever read on test.

Disclosures, stated with the result: every member's checkpoint, the transformer's rate and architecture, and the
mixture were chosen on validation rows; E028's test AUCs were seen on 2026-12-17, before this design; the 10-epoch
checks and the 14 exploratory mixtures were seen; E041, if a member, computes physics formulas from the inputs
(TASK.md); whether E033's eight copies are applied; seed 1 of E034's screen probably shares its first epoch with the
check that chose the rate. A model distilled from E028's networks (E032) would carry the same disclosure, but none is
a candidate here.

## Results
<!-- Paste `labmind compare` output: effect size with uncertainty, cost. -->

## Analysis
<!-- Why it worked or failed; anomalies; whether the decision rule was met. -->

## Follow-ups

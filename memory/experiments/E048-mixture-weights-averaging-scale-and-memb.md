---
type: experiment
id: E048-mixture-weights-averaging-scale-and-memb
title: Mixture weights, averaging scale and member calibration for the final ensemble,
  cross-fitted on two halves of the validation rows
status: planned
result: pending
hypothesis: 'A transformer share fitted on one half of the validation rows and read
  on the other (and the reverse), or averaging logits or temperature-scaled probabilities
  instead of raw probabilities, beats E045''s fixed half-per-architecture mixture
  by more than two paired-bootstrap standard errors on both halves; predicted: no
  change gains more than 0.0002'
stage: screening
baseline: E045-final-ensemble-q018-s-transformer-seeds
runs: []
queue: null
sources: ['arxiv:2307.00286', 'arxiv:2110.12899', 'arxiv:2003.06505', E045-final-ensemble-q018-s-transformer-seeds,
  E031-five-seed-validation-ensemble-of-e028-a]
tags: [ensemble, mixture-weights, cross-fitting, calibration, research-2026-12-19]
date: '2026-12-19'
---

## Hypothesis and prediction
Written 2026-12-19, before E045's readout and before q018's results were read.

E045 fixes its mixture in advance: half the weight on the transformer seeds and half on E028's five networks, equal
within each group, probabilities averaged. Weights fitted freely on validation scores overfit: in a benchmark of post
hoc ensembling, CMA-ES weights for ROC AUC ranked first on validation and fell back on test (binary tasks, mean rank
1.02 on validation and 1.83 on test; arxiv:2307.00286, Table `table/rank_change`, l.247-258), and on the OpenML Higgs
task (1M rows, three base models) every method lay within 0.0013 of the others (test AUC 0.8243-0.8256, Table
`tabo/3`, l.1200). Members of different families were calibrated by temperature scaling before averaging in
arxiv:2110.12899 (l.685-699). AutoGluon's larger gains came from multi-layer stacking on out-of-fold predictions
(arxiv:2003.06505, `tab:ablation_4h_mini`, l.985-1000), which here would need several full trainings per member; only
cross-fitting on the validation rows is affordable.

Prediction: no change gains more than 0.0002. With 500,000 validation rows a one-parameter fit is stable, and the
members' probabilities may already be close to calibrated.

Rule. On E045's members (the transformer seeds of the variant it picks and E028's five networks), as given and
averaged over the eight copies, with the validation rows split into halves A and B (even and odd row positions):
1. Candidates: (a) E045's fixed mixture; (b) the transformer share w on a grid from 0 to 1 in steps of 0.05, chosen on
   A by AUC; (c) logits averaged instead of probabilities; (d) each member's probabilities temperature-scaled on A
   before averaging.
2. Each of (b)-(d) is read on B against (a), then fitted on B and read on A. A candidate is adopted only if it beats
   (a) on both halves by more than twice the paired bootstrap SE (1,000 resamples of the events).
3. An adopted candidate becomes a new final model with a registration of its own; E045's model and its test evaluation
   are unchanged.

## Setup
- Inputs: the stored validation scores of E045's members and the eight-copy cache in `runs/_e045_sym8/`, after E045's
  `--validate`.
- Script: `analysis/e048_mixture_crossfit.py`, to be written and checked on fake scores before it reads q018's.
- Cost: minutes on the CPU; no training and no test row.

## Results
<!-- Paste `labmind compare` output: effect size with uncertainty, cost. -->

## Analysis
<!-- Why it worked or failed; anomalies; whether the decision rule was met. -->

## Follow-ups


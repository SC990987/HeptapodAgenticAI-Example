---
type: lesson
id: tabm-below-its-mlp-control-check-the-first-adapters-per-column
title: 'When TabM falls below its MLP control, check its first-layer adapters and
  the use of each input column: in E040 they switched off the six azimuthal angles
  in every member'
kind: troubleshooting
status: supported
scope: [higgs, tabm, ensemble, adapters, batchnorm, azimuthal-angles]
evidence: [E040-tabm-with-four-weight-sharing-members-on, I008-tabm-s-first-layer-adapters-switch-off-t,
  'run:e040-tabm/f0893afa0a-s1', 'script:analysis/e040_tabm_diagnosis.py', 'script:analysis/q015_q016_phi_permutation.py']
sources: ['arxiv:2410.24210']
created: '2026-12-19'
updated: '2026-12-19'
---

## Lesson
When a TabM network (BatchEnsemble-style per-member adapters on shared weights) reads well below the MLP it is built
on, look at what each member uses before blaming capacity or the learning rate: the first-layer adapter per input
column, the members' input sensitivity per column, and the val AUC with groups of columns permuted across rows. In
E040 the first adapters switched off the six azimuthal angles in all four members, and the members underfit; no
implementation defect was found.

## When it applies (and when it does not)
- Seen once: E040, TabM with k = 4 on a 5x512 SiLU MLP with BatchNorm before each activation, first adapter drawn ±1
  (BatchEnsemble's initialization, kept by TabM), others at 1, no decay on the adapters, AdamW lr 4e-3, 40-epoch
  cosine, HIGGS's 28 columns, one seed. The mechanism is open (I008, Diagnosis, ranked after the rigor review of
  2026-12-19: BatchNorm and the optimizer's step on a one-parameter gate, which act on every member; then the pull of
  the members with mixed signs on the shared weights of columns whose information lies in their differences; then
  capacity and the learning rate). The two members whose angle signs started consistent (all +1, all -1) closed the
  angles as well, so sign conflicts within a member do not explain it.
- Rule out a defect first (members rebuilt by hand, readout as the logit of the mean probability, optimizer groups),
  as in E040; a defect and a closed gate give the same low score.
- Not a sign of memorization: the members' train-validation gap matched the MLP's while their training fit was
  worse.

## Evidence
- E040 seed 1 (`analysis/e040_tabm_diagnosis.py`): kept EMA-1 val AUC 0.87993 against E035's 0.89668 ± 0.00012 on the
  same recipe; the six angle entries of the first adapter fell from ±1 to |r| 0.008-0.039 by epoch 35 in every member,
  the other 22 columns stayed at |r| 0.27-4.85; all 13 sign changes among 112 entries were angle entries; the members'
  mean |d logit / d x| on the angles 0.002-0.008 against 0.69-1.49 in E035 s1.
- Permuting the six angle columns across validation rows (`analysis/q015_q016_phi_permutation.py`) costs TabM's
  members 0.00000 val AUC against 0.095-0.097 for E035, 0.103-0.107 for E028 and 0.136-0.147 for E034's transformer.
- Underfitting: members' training-row BCE 0.414-0.418 against E035's 0.3805-0.3818, the same validation gap (+0.0216
  against +0.0208-0.0222); the curves part at epochs 3-4.

## How to apply
- `analysis/e040_tabm_diagnosis.py` (sections 2, 3, 6, 7) and `analysis/q015_q016_phi_permutation.py` run on the CPU
  in minutes from `ema1_best.pt` and `last.pt`; point them at the run.
- Log or snapshot the first adapter during the first epochs of any TabM run, since the closing happened before the
  first saved checkpoint (epoch 35 here) could show it.
- Issue I008 holds the candidate fixes (first adapter at 1, signs on non-angle columns only, relative angles, adapter
  decay toward 1); it was closed without a study on 2026-12-19, so none was tested.

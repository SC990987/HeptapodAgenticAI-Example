---
type: issue
id: I008-tabm-s-first-layer-adapters-switch-off-t
title: 'TabM''s first-layer adapters switch off the six azimuthal angles in every
  member, and the members underfit (E040: kept EMA-1 val AUC 0.0167 below its MLP
  control)'
status: wontfix
severity: medium
phase: evidence
metric: auc_drop_phi_permuted
evidence: [E040-tabm-with-four-weight-sharing-members-on, 'run:e040-tabm/f0893afa0a-s1',
  'script:analysis/e040_tabm_diagnosis.py', 'script:analysis/q015_q016_phi_permutation.py',
  'script:analysis/q015_q016_slices.py']
sources: []
experiments: []
tags: [tabm, ensemble, adapters, azimuthal-symmetry, underfitting, optimization]
created: '2026-12-19'
updated: '2026-12-19'
metric_mode: max
reason: 'Closed without a study by the user''s decision of 2026-12-19: the priority
  is the highest AUC, and TabM had already left Next up under E040''s rule 2 (kept
  EMA-1 val AUC 0.0167 below its MLP control at 4.7 times the time per epoch). The
  diagnosis stands as recorded; the mechanism and the four candidate fixes are untested.'
---

## Symptom
Found 2026-12-19 in the analysis of q016 (E040: TabM with k = 4 members on E035's 40-epoch recipe, seed 1, run
`e040-tabm/f0893afa0a-s1`; validation and training rows only, CPU; `analysis/e040_tabm_diagnosis.py`,
`analysis/q015_q016_phi_permutation.py`). Seen in one seed (E040's sequential rule stopped seeds 2-3) and in all four
members alike.
- The model reads 0.87993 val AUC at its kept 1-epoch EMA (epoch 35), 0.0167 below the MLP control E035 on the same
  recipe (0.89668 ± 0.00012, seeds 1-3); each member reads 0.8759-0.8762.
- The members do not use the six azimuthal angles (lepton, missing energy, jets 1-4). With the six angle columns of
  every validation row replaced by those of another row (one fixed permutation), the members' val AUC changes by
  0.00000 ± 0.00001 and the model's by 0.00000, while E035 loses 0.095-0.097, E028 0.103-0.107, E032's students 0.092
  and E034's transformer checks 0.136-0.147. The pseudorapidities are used: permuting the five eta columns costs the
  members 0.104-0.105 and E035 0.113-0.114. The members' mean |d logit / d x_j| on the angles is 0.002-0.008 against
  0.69-1.49 for E035 s1 (share of the total 0.0004-0.0006 against 0.1385).
- Where: the members' first-layer input adapters. The six angle entries went from ±1 at initialization (rebuilt with
  torch.manual_seed(1), as `higgs.train` seeds before `build_model`) to |r| 0.008-0.039 at epoch 35 in all four
  members, while the other 22 columns kept |r| 0.27-4.85; all 13 of the 112 entries that changed sign are angle
  entries, which crossed zero. The shared matrix's angle columns did not shrink (norms 2.2-3.0 at epoch 35 against
  2.4-2.5 at initialization), so the per-member gates closed, not the decayed shared weights. Effective first-layer
  weight |r_ij| x |W1[:, j]|: 0.072 on the angles against 6.21 on the other columns.
- The members underfit: on training rows [0, 500k) in evaluation mode their BCE is 0.414-0.418 and their AUC
  0.8875-0.8897, against E035's 0.3805-0.3818 and 0.9080-0.9086 at its kept EMA-1, with the same train-validation BCE
  gap (+0.0216 against +0.0208-0.0222). TabM does not memorize late (EMA-1 drop 0.00015 by epoch 40 against E035's
  0.00932); its live val AUC still rises at epoch 40.
- When: the validation curves part at epochs 3-4 (live val AUC TabM minus E035's mean: +0.0044, +0.0006, -0.0001,
  -0.0044 at epochs 1-4, -0.0093 at 10, -0.0149 at 27). No checkpoint before epoch 35 exists, so the epoch at which
  the gates closed is not known.
- Where in the data (`analysis/q015_q016_slices.py`, validation): TabM is below E028 in every slice, most at high dijet
  and trijet masses (m_jj deciles 8-9 -0.0326 and -0.0343, m_jjj decile 9 -0.0301) and least at middle m_jj (decile 3
  -0.0111). Over the 104 slices with more than 40,000 rows its shortfall correlates -0.67 with the gain of E034's
  transformer check (the model that relies most on the angles) over E028.

Metric `auc_drop_phi_permuted` (maximize): the val AUC of the kept 1-epoch EMA minus its val AUC with the six azimuthal
columns of every validation row replaced by another row's (one fixed permutation, seed 20261219; for TabM the mean
probability of the members), measured by `analysis/q015_q016_phi_permutation.py`, not logged by training. A model that
uses each event's angles loses 0.09-0.15 here (E035 0.0956, E028 0.1040, E032 0.0917, E034's checks 0.1427, means);
E040 loses 0.0000. It describes reliance on the angles, not their information content (a shuffled angle set also
makes the event inconsistent with its masses), so any fix is read on it together with the val AUC.

## Diagnosis
Bugs ruled out first (`analysis/e040_tabm_diagnosis.py`, section 2): each member rebuilt by hand in float64 from the
checkpoint (W_l diag(r_{l,i}), member i's BatchNorm channels [512 i, 512 (i + 1)), member i's output row) equals
`TabM.member_logits` within 2.1e-5 (float32 rounding); the readout equals the float64 logit of the members' mean
probability within 9.3e-6; the optimizer groups in `last.pt` are as E040's Setup amended them (decay 2e-2 on the five
shared matrices and the output rows, 1,064,960 of 1,096,308 parameters; none on adapters, biases or BatchNorm
parameters; both groups on the schedule); the initial adapters are ±1 (first layer) and 1 (others), as specified;
`tests/test_tabm.py` covers the k = 1 identity with the MLP and the members' independence. The data and splits are
those of every other run (E034, Results, check 3). No implementation defect was found (these checks and the unit
tests); the evidence points to an optimization failure of the model as specified. That the closed angles cause the
underfitting is not tested: E035's recipe without the six angle columns (about 31 min) would show how much of the
shortfall the angles explain (rigor review, 2026-12-19).

Candidate causes and what tells them apart:
1. The random signs of the first adapter (BatchEnsemble's initialization, which TabM keeps for its first adapter,
   arxiv:2410.24210, l.235 and l.347), on inputs whose information lies in differences between columns. The six angles
   carry information only relative to each other (the data is symmetric under a common rotation or reflection of all
   of them, E033), while pT, eta, b-tags and masses carry it per column, which a sign flip keeps (|eta|, magnitudes).
   No angle column started with the same sign in all four members. A shared unit that computes an angle difference for
   one member computes a sum, which is noise, for a member with other flips; the members' pulls on the shared columns
   cancel (gradient agreement on the shared matrices 0.26-0.29, against 0.25 for orthogonal pulls, section 5), and
   each member's one gate per column, not decayed and acting on all 512 units at once, closes instead. A closed gate
   gets a gradient in proportion to the column's use, so it stays closed. For: only the angles closed; the members use
   every other column as much as E035 or more (sensitivity ratios 0.95-2.48). Not explained: lepton_phi and jet1_phi
   started with the same sign pattern (+ - - +), as did jet2_phi and jet3_phi (+ - + +), so their differences were
   consistent across members up to a global reflection (a symmetry of the data), and they closed as well. More
   decisive (rigor review, 2026-12-19): member 1 started with all six angle signs at +1 and member 2 with all at -1,
   the event and its global reflection, and both closed all six angle gates (|r| 0.009-0.039;
   `analysis/e040_tabm_diagnosis.py`, section 7), so sign conflicts within a member cannot be the cause for them.
   Test: the same run with the first adapter initialized at 1 (or the signs drawn for the non-angle columns only);
   snapshots of the first epochs show when the gates close.
2. Capacity taken by weight sharing in general (four members in one 5x512 backbone at 10M rows). Against it as the
   whole story: the members' use of the other 22 columns is intact, and their training BCE is close to E035's at
   epoch 3, where the curves part. A larger backbone or k = 1 with random signs would separate it from cause 1.
3. BatchNorm in the backbone, which TabM's authors did not explore (arxiv:2410.24210, l.766): after the first layer it
   normalizes every unit, so shrinking a column's gate removes that column's share of every unit's variance, a cheap
   way to drop a noisy input. Test: the same model with `model.norm: none` (TabM's own setting).
4. The learning rate and schedule (TabM's best rates are higher than the MLP's, arxiv:2410.24210, l.754-755): would
   slow all columns, not close the angles alone; unlikely as the cause.
5. The optimizer's step on a gate (added 2026-12-19, an argument from the update rule, not measured): AdamW moves each
   parameter by about the learning rate per step while its gradient keeps one sign, whatever the gradient's size, so
   one adapter entry, which scales a whole input column for a member, can go from 1 to 0 in a few hundred steps at lr
   4e-3 (an epoch has 9,766), where the MLP would have to shrink 512 weights of a column. This would make any column
   that is noise to a member early in training (cause 1) easy to switch off before the network learns to use it; it
   does not say why only the angles closed. Test: snapshots of the first adapter over the first epochs, and the same
   run with the adapters at a lower learning rate.

Ranking after the rigor review (2026-12-19): the causes that act on every member come first, 3 (BatchNorm) and 5 (the
gate's step), then 1 acting through the shared columns (the mixed signs of members 3 and 4 pulling the shared weights
of the angle columns), then 2 and 4. On Higgs Small, with the same 28 columns, TabM with the same initialization and
no BatchNorm beat its MLP (arxiv:2410.24210), which also points at cause 3 or at the size of the data.

## Literature
Not searched yet (the user decides the order of this study). Phrasings to try:
- the symptom: "TabM members ignore features", "BatchEnsemble rank-1 adapter collapse", "random sign initialization
  of multiplicative adapters";
- the mechanism: "multiplicative input gates collapse to zero", "dead feature gates as saddle points of a product
  parameterization", "learned feature selection with multiplicative masks";
- other fields: "rotation-invariant inputs for neural networks on collider events (azimuthal symmetry, relative
  angles)", "sign-flip augmentation destroys relative features", "low-rank ensembles: diversity against member
  accuracy".
Setting: tabular collider events, 28 inputs, 10M training rows, 5x512 SiLU MLP with BatchNorm, AdamW lr 4e-3, k = 4.

## Candidate fixes
Not started; the user decides whether and when (2026-12-19). By E040's rule 2 TabM has left Next up, and a fixed
TabM would still face the compute bar (c = 4.72 against E035 per epoch; at 120 epochs it would have to beat about
the 4.7-seed E028 ensemble, about 0.9011), while E034's transformer check read 0.9026 after 0.31 of an E028 seed's
training time.
1. First adapter initialized at 1, with diversity from the per-member BatchNorm and output rows only (removes cause 1;
   a few lines and a config key).
2. Random signs on the 22 non-angle columns only, the six angles at 1 (tests cause 1 directly).
3. Angles taken relative to the lepton inside the network before the adapters (allowed since the user's decision of
   2026-12-18, as in E041), so that a sign flip acts on a relative angle.
4. Weight decay of the adapters toward 1, which keeps the gates open.
Each would be read against E035 on the val AUC and on `auc_drop_phi_permuted`.

## Resolution
Open (phase evidence). E040 is refuted by its sequential rule; seeds 2-3 were not run.

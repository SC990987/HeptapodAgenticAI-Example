---
type: experiment
id: E041-object-transformer-with-part-pair-featur
title: Object transformer with ParT pair features as attention biases
status: queued
result: pending
hypothesis: E034's transformer over the six objects, with an attention bias per head
  learned from four features of each object pair (ln ΔR, ln kT, ln z, ln m², massless
  four-vectors rebuilt from the scaled columns), reaches a kept EMA-1 val AUC at 40
  epochs at least 0.0005 above the MLP control E035 (0.89668 ± 0.00012); predicted
  0 to +0.0020 over E035 and 0 to +0.0015 over E034, because the seven high-level
  columns already hold the chosen pair and triple masses
stage: screening
baseline: E035-i006-screen-control-batchnorm-mlp-weight
runs: []
queue: queue/q018-objformer-screens.yaml
sources: ['arxiv:2202.03772', 'arxiv:2211.05143', E034-transformer-over-the-six-objects-with-th,
  E035-i006-screen-control-batchnorm-mlp-weight]
tags: [architecture, object-model, transformer, pairwise-features, physics-informed,
  transfer-hypothesis]
date: '2026-12-18'
evidence: ['script:analysis/e041_eta_scale_check.py']
---

## Hypothesis and prediction
Written 2026-12-18, before any code, after the user ruled that models computing physics quantities are in scope
(agenda, Open questions 8).

E034 screens a transformer over the six objects that computes no pair quantity. In collider physics the largest
published gains of object models came from pair quantities computed from the four-vectors and fed to the attention: on
four-top events (48k training events, three runs) ParT rose from 0.8236 to 0.8469 AUC with the pair masses m_ij and
distances ΔR_ij (arxiv:2211.05143, Table `table:3_50k`), and on JetClass (100M jets, one run per model) removing the
pair bias cost 1.2% accuracy although "this does not lead to any reduction of information content" (arxiv:2202.03772,
l.392). ParT's bias is a learned embedding of four features of each pair a, b: ln ΔR, ln kT with kT = min(pT,a, pT,b)
ΔR, ln z with z = min(pT,a, pT,b) / (pT,a + pT,b), and ln m² of the pair (arxiv:2202.03772, Eq. `interaction`,
l.284-290). Three things limit the transfer to HIGGS. The seven high-level columns already hold the physically chosen
pair and triple masses. The UCI columns give pT and η only up to per-column factors, so the pair masses and kT are off
by per-slot factors (constants on the log scale, which a learned bias can absorb) and ΔR depends on the inferred η
scale. And the data has no jet masses, so the four-vectors are massless. Prediction: 0 to +0.0020 over E035, and 0 to
+0.0015 over E034.

Rule. As E034: 40 epochs on the full training data, seeds 1-3, at the learning rate that E034's three-point check
selects (fixed before either screen runs), against the MLP control E035 (kept EMA-1 val AUC 0.89668 ± 0.00012); the
measure is the kept 1-epoch EMA's val AUC, and gain = its mean minus E035's.
1. Gain >= 0.0005 and more than twice the pooled seed standard deviation: supported. A 120-epoch run at three seeds
   follows, adopted only under the compute bar of the decision log (2026-12-17), as in E034's rule 1.
2. Gain < 0.0002, or negative: refuted; object models with pair features leave Next up.
3. Otherwise inconclusive.
Reported as well, outside the rule: E041 minus E034 with Welch's test over seeds (the pair features' own
contribution), the training time per epoch against E035's, and the inference cost. The model builds physics formulas
in, and its reports say so (TASK.md).

## Setup
Plan, before any code. E034's model and recipe (width 64, 4 blocks, 4 heads; six object tokens with type and slot
embeddings, an event token for the seven high-level features, a class token) plus a pair bias, behind a config switch
that is off by default. For the 15 pairs of the six objects, ParT's four features are computed from massless
four-vectors rebuilt from the scaled columns: azimuths in radians from each column's half-range (one half-period = π),
η and pT with the scales inferred in `analysis/research_object_slots.py` (each slot reaching |η| = 2.5; pT up to a
per-column factor), documented with the code. Pairs with the missing energy, which has no η, use its azimuth only:
|Δφ| in place of ΔR and the transverse mass in place of m. A small pointwise network maps the four features to one
bias per head and pair, added to the attention logits; pairs with the event or class token get no bias. About 80 lines
on top of E034's code, with tests, by the ml-engineer. Cost: E034's plus the pair embedding (15 pairs), measured in the
queue's first epoch.

Reported as well, outside the rule (added 2026-12-18, before any result, after issue I007 was opened): the val AUC on
the 477,163 validation rows without a byte-identical training row (`auc_nodup`), beside the val AUC on all rows, for
this model and for E035.

Implementation (2026-12-18, by the ml-engineer, before any run). `model.pair_bias` on E034's transformer
(`src/higgs/objformer.py`). For the 15 object pairs: azimuths φ = (x - c)·π/h, with c and h each column's centre and
half-range; η = x·2.5/max|x| per column, the lepton included; pT as given; m² = 4·pTa·pTb·(sinh²(Δη/2) + sin²(Δφ/2));
pairs with the missing energy use |Δφ| and m_T² = 4·pT·MET·sin²(Δφ/2); logarithms floored at 1e-8 (170 of the 15M ln
m² values of training rows [0, 1M) reach it); the four features standardized with constants measured on training rows
[0, 1M), in place of ParT's input BatchNorm. A bias network, 4 -> 64 -> 64 -> 4 heads with GELU, gives one bias per
head and pair, the same in every block, symmetric, and zero on the diagonal and for the class and event tokens;
206,597 parameters. With its last layer zeroed the model equals E034 (`tests/test_objformer.py`).
`analysis/e041_pair_units.py` (CPU, seconds; run 2026-12-18, exit 0) prints each constant beside the module's: all
match. Its check 4 tests the azimuth convention: above the m_lv peak (266,057 rows) log(m_lv²/m_T²) has median
-0.73432 and interquartile range 0.00021. The η scales (each column's largest |x| mapped to 2.5: 1.0267 for the
lepton, 0.8418, 0.8582, 0.9158 and 1.0008 for jets 1-4) are assumed, not checked against a mass feature as the
azimuths are; before E041's screen, check them against a given mass that involves η (m_jj, m_bb or m_jjj, for the jet
pair or triple that reproduces it). `configs/modern/e041_objformer_pairs.yaml` holds `optim.lr: null` until E034's
check selects the rate. This model computes physics quantities (pair masses, ΔR) inside the network, in scope since
the user's decision of 2026-12-18; its reports say so.

η-scale check (2026-12-18, before any run; `analysis/e041_eta_scale_check.py`, training rows [0, 1M), CPU, seconds).
The assumed scales are wrong for the jets and right for the lepton. On events whose two b-jets are known (two jets at
the top b-tag level, the other two untagged), the massless mass of the tagged pair computed from the columns equals
m_bb up to one constant per pair when each jet column is read as η = x·3.0/max|x|: the interquartile range of the log
ratio is 0.0002-0.0003 at an edge of 3.00, against 0.0023-0.0039 at 2.98 and 3.02 and 0.058-0.100 at 2.5, in all six
b-pair classes. The untagged pair matches m_jj the same way (0.0004-0.0006) in the three classes where jet 1 is a
b-jet; in the other three m_jj is not the untagged pair's mass, and the file's assignment there is unknown.
Independently, the lepton is isolated from the jets at ΔR 0.4: with the lepton at x·2.5/max|x| (the module's 1.0267)
and the jets at edge 3.0, 0 to 3 per million events have ΔR(lepton, jet) below 0.399 for each jet slot, against
2,183-2,655 per million with the jets at edge 2.5 and 1,350-1,633 with the lepton at edge 3.0. So the jets' scales are
1.0102, 1.0298, 1.0989 and 1.2010 (not 0.8418-1.0008), and the lepton's is 1.0267 as assumed. The fit also gives the
jets' pT units relative to the mass unit, 0.86241, 0.62746, 0.44982 and 0.32459 for jets 1-4 (largest residual 9e-6),
with which every slot's smallest physical pT is the same, 0.1186-0.1195: one jet threshold. The lepton's and the
missing energy's pT units are known only as a product (check 4 of `analysis/e041_pair_units.py`). With these units the
jets are in pT order in 31.8% of events, so E034's slot embeddings stay justified. Before E041's screen: the η edge
per object in `higgs.objformer` (jets 3.0, lepton 2.5), the jets' pT in the common unit, the standardization constants
recomputed with `analysis/e041_pair_units.py`, and the module's docstring corrected. E034 does not use these constants
(`model.pair_bias: null`), so q016 is not affected.

Units corrected (2026-12-18, by the ml-engineer, before any run). `higgs.objformer` now reads the units measured
above. η: `ETA_EDGE` is per column, 3.0 for jets 1-4 (η scales 1.0102, 1.0298, 1.0989 and 1.2010) and 2.5 for the
lepton (1.0267), where it was 2.5 for every column. pT: each jet's column is multiplied by its unit relative to m_bb's
(`PT_UNIT`: 0.86241, 0.62746, 0.44982 and 0.32459 for jets 1-4); the lepton's and the missing energy's stay in their
columns' units (1.0), so every pair with them still carries a constant of its own on the log scale, and its kT and z
take the minimum of two pTs in different units. `analysis/e041_pair_units.py` now also checks each η edge (it must be
the optimum of a grid of ±0.02 around it: the b-jet pair mass match for each jet, the isolation floor for the lepton)
and refits the jets' pT units from m_bb; run 2026-12-18, exit 0, every constant matching. The standardization
constants it measured, for ln ΔR, ln kT, ln z and ln m²: means 0.5811, -0.3523, -1.1704 and -0.1741, standard
deviations 0.6720, 0.8633, 0.4061 and 1.5056 (they were 0.5517, 0.1469, -1.0206 and 0.5851; 0.6695, 0.8343, 0.3015 and
1.4588). 223 of the 15M ln m² values of training rows [0, 1M) reach the 1e-8 floor, all of pairs with the missing
energy (170 with the former units), and no value of the other three features; check 4 is unchanged (median -0.73432,
interquartile range 0.00021, 266,057 rows). The module's own ln m² of the known b-jet pairs equals ln m_bb² to a median
between -0.000024 and +0.000015 in all six pair classes. No run used the former units, so
`configs/modern/e041_objformer_pairs.yaml` (unchanged) keeps its experiment name and first runs with the corrected
units. E034's network (`model.pair_bias: null`) is bit-identical before and after, in its parameters and logits
(`tests/test_objformer.py`) and after five AdamW steps (a direct comparison with the former module, on the CPU), so q016
is not affected. The hypothesis, the prediction and the decision rule are unchanged.

Learning rate (2026-12-19, before any E041 run): 2e-3, the rate E034's three-point check selected (E034, Results, stage
1: 4e-3's kept EMA-1 val AUC 0.902649 led 2e-3's 0.902552 by 0.000097, below 0.0003, so the lower rate; 1e-3 read
0.901138; the checks took 166-167 s per epoch, under 270 s, so the screens run).

Amendment (2026-12-19, before the screen runs): the user closed issue I007, so `auc_nodup` is no longer reported for
this screen; the hypothesis, the rule and the readout on all validation rows are unchanged. The screen runs at lr
2e-3, the rate E034's check selected (queue q018).

Amendment (2026-12-19, after q018 started at 08:31 CST and before any of its results was read; the one q018 number
seen is seed 1's live val AUC after epoch 1, 0.8546, which `labmind status` displayed; from the rigor review of q015
and q016, finding 7). The rule above, against E035, is unchanged. Registered beside it:

1. Against E031 (0.90116, the mean probability of E028's five networks at `ema1_best`), read only, with no decision
   attached: the three seeds' kept EMA-1 val AUC as a two-sided one-sample t over seeds against 0.90116, and each
   seed's paired DeLong difference from E031's mean probability on the validation rows.
2. The compute bar at the screen's cost: c is the mean training time per seed (summary.json `session_seconds`) over
   E028's 5,421 s (the mean of seeds 4, 5, 6 and 8; seed 7 wrote diagnostics), and the bar is interpolated linearly
   between the c-seed E028 ensembles of the decision log (0.89878 at c = 1; 0.90026, 0.90076, 0.90101 and 0.90116 at c
   = 2-5). E041's pace is not measured on the GPU; at about 1.28 times E034's per epoch, c is about 1.56 and the bar
   about 0.89961.
3. Adoption without the 120-epoch run: if rule 1 holds and the three-seed mean kept EMA-1 val AUC is above the bar at
   the measured c, the 40-epoch model may enter the final model as it is (E045, which also decides between E034 and
   E041); rule 1's 120-epoch run at three seeds becomes an optional later attempt at a higher AUC, not a precondition.

## Results
<!-- Paste `labmind compare` output: effect size with uncertainty, cost. -->

## Analysis
<!-- Why it worked or failed; anomalies; whether the decision rule was met. -->

## Follow-ups

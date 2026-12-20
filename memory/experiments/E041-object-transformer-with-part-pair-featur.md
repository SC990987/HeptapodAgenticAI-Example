---
type: experiment
id: E041-object-transformer-with-part-pair-featur
title: Object transformer with ParT pair features as attention biases
status: completed
result: supported
hypothesis: E034's transformer over the six objects, with an attention bias per head
  learned from four features of each object pair (ln ΔR, ln kT, ln z, ln m², massless
  four-vectors rebuilt from the scaled columns), reaches a kept EMA-1 val AUC at 40
  epochs at least 0.0005 above the MLP control E035 (0.89668 ± 0.00012); predicted
  0 to +0.0020 over E035 and 0 to +0.0015 over E034, because the seven high-level
  columns already hold the chosen pair and triple masses
stage: screening
baseline: E035-i006-screen-control-batchnorm-mlp-weight
runs: [e041-objformer-pairs/da6f2828b5-s1, e041-objformer-pairs/da6f2828b5-s2, e041-objformer-pairs/da6f2828b5-s3]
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
### The 40-epoch screen (q018; analyzed 2026-12-19)
Queue q018 ran the six screens one at a time on MPS, seed-major, from 2026-12-19 08:30 to 20:14 CST (E041's seeds
started at 10:21, 14:13 and 18:14 CST); every run completed 40 epochs (stop reason `max_epochs`), with no resume and no
event other than the stop. Launched from commit 3f3e5ff with the configs' rate written in and no change under `src/`
(each run's `code.diff`), so with the corrected units of the Setup. Readout: the kept 1-epoch EMA, summary.json
`ema.best.ema1` (MPS, at training: the number the rule reads) beside the CPU readout of each `ema1_best` checkpoint
(`python -m higgs.evaluate <runs> --split val --checkpoint ema1_best --device cpu`, 2026-12-19 22:00-22:05 CST); they
agree within 1.5e-9, and the saved scores reproduce the readout. Rules applied by `analysis/q018_rules.py` (validation
only; output `reports/E041-object-transformer-with-part-pair-featur/tables/q018_rules.txt` and `.json`).

| seed | run | kept EMA-1 val AUC, MPS (epoch) | CPU readout | live weights at 40 | EMA-1 at 40 | session s |
|---|---|---|---|---|---|---|
| 1 | `e041-objformer-pairs/da6f2828b5-s1` | 0.909184 (30) | 0.909184 | 0.908105 | 0.908164 | 7,183.7 |
| 2 | `e041-objformer-pairs/da6f2828b5-s2` | 0.908943 (31) | 0.908943 | 0.907738 | 0.907879 | 7,752.0 |
| 3 | `e041-objformer-pairs/da6f2828b5-s3` | 0.908825 (30) | 0.908825 | 0.907798 | 0.907874 | 7,229.4 |
| mean ± SD | | 0.908984 ± 0.000183 | | 0.907880 ± 0.000197 | 0.907972 ± 0.000166 | 7,388.4 |

The rule as written (gain = mean kept EMA-1 minus E035's 0.896677 ± 0.000119): gain **+0.012307**; pooled seed SD
0.000154 (the two groups' sample variances pooled), twice it 0.000308. Gain >= 0.0005 and more than twice the pooled
SD: **rule 1, supported**. The second condition holds under every SD convention tried (gain 67-98 times the SD); Welch
over seeds t 97.7, p 4.8e-07. The prediction (0 to +0.0020 over E035) was six times too low.

Amendment of 2026-12-19, as registered:
1. Against E031 (0.90116; read only, no decision): +0.007824 (SE over seeds 0.000106; 95% CI +0.007370 to +0.008278),
   one-sample t 74.15 (df 2), two-sided p 1.8e-04. Each seed's paired DeLong difference from E031's mean probability on
   the 500,000 validation rows: +0.008026 ± 0.000165 (z 48.6), +0.007785 ± 0.000167 (z 46.7), +0.007667 ± 0.000164
   (z 46.7); validation-row sampling only (no seed variance, no correction for the rate chosen on these rows).
2. Compute bar: c = 7,388.4 / 5,421 = 1.363 (seeds 1.325, 1.430, 1.334: 9 of seed 2's epochs took 206-236 s against
   about 180 s, ending at 14:39-14:46, 15:24-15:28 and 15:59-16:10 CST, probably other work on the machine; E034's
   seed 2 shows the same at 12:49-12:58 CST; `analysis/q018_curves.py`, section 6); bar 0.89878 + 0.363 x 0.00148 =
   0.899317. The three-seed mean lies +0.009667 above it, the lowest
   seed +0.009508.
3. Adoption: rule 1 holds and the mean is above the bar at the measured c, so the 40-epoch model may enter the final
   model as it is (E045, which decides between E034 and E041); the 120-epoch run at three seeds is optional.

Reported outside the rule:
- E041 minus E034 (the pair features' own contribution): Welch over seeds +0.002264 (SE 0.000208, df 3.24, 95% CI
  +0.001630 to +0.002898), t 10.90, p 0.0012. Paired by seed (seeds 1, 2, 3 share their initialization seed and data
  order): +0.002465, +0.001912, +0.002415; mean +0.002264, SD 0.000306, SE 0.000177 (95% CI +0.001505 to +0.003024),
  paired t 12.83 (df 2), p 0.006. Paired DeLong on the validation rows, per seed pair: +0.002465 ± 0.000132 (z 18.7),
  +0.001912 ± 0.000133 (z 14.4), +0.002415 ± 0.000133 (z 18.1). The prediction (0 to +0.0015 over E034) was too low.
- Time per epoch: 180.8 s (median between validation records; seeds 179.6, 187.2, 180.7), 3.93 times E035's 46.0 s and
  1.097 times E034's 164.8 s (the CPU step benchmark predicted 1.28); about 58,000 samples/s (seed 2 54,516).
- Inference: 1.6804M multiply-adds per event (1,643,840 in the linear layers, of which 69,120 in the pair network for
  the 15 pairs; 32,768 in the attention products; 3,840 in the dense product that places the 15 biases), 1.045 times
  E034's, 1.59 times one 5x512 MLP's 1.06M and 0.32 times E031's 5.30M; 206,597 parameters.
- Inputs of E045's variant clause (information only; E045's registered readout applies it): both variants qualify
  (rule 1 and above the bar), E041's mean exceeds E034's by +0.002264 (at least 0.0002) and the mean seed-paired
  difference exceeds twice its SE (0.000353).

`labmind compare e034-objformer e041-objformer-pairs i006-control` (live weights at their best epoch, not the kept
EMA-1 the rule reads; I004):

```
grp  config    experiment            n  states       best val_auc       test  epochs  time/run  model.kind  model.pair_bias  optim.lr
A    b3446b2f  e034-objformer        3  completed:3  0.9062 ± 3.20e-04  -     40      1h51m     objformer   None             0.002
B    da6f2828  e041-objformer-pairs  3  completed:3  0.9080 ± 1.58e-04  -     40      2h03m     objformer   [64, 64]         0.002
C    92e932d6  i006-control          3  completed:3  0.8913 ± 1.93e-04  -     40      31m01s    None        None             0.004
B vs A: val_auc diff +0.00176 (Welch p=0.00371)
C vs A: val_auc diff -0.01497 (Welch p=2.5e-06)
```
(columns of the other differing model keys omitted.)

Rigor review (2026-12-19, claims A: E034 and E041 against E035, the compute bar, E041 minus E034; verdict relayed by
the lead): accept with caveats; every number reproduced independently. Caveats carried into the report: (1) E041's seed
1 does not share its first epoch with the 2e-3 check (first logged training loss 0.579507 against 0.586045; epoch-1 val
AUC 0.877518 against 0.854553; both runs' metrics.jsonl), and E041 inherited its rate from E034's checks on the same
validation rows, with no check of its own; (2) the same 500,000 validation rows chose the rate, each run's kept epoch
(the best of 40 EMA-1 readouts) and the variant E045 reads; the bias is probably of order 1e-4, small against the
effects; E041 minus E034 and the comparisons with E031 are validation-only and will not be read on test; (3) measured
time beside multiply-adds: on the CPU at three threads with other jobs running, scoring the 500,000 validation rows in
E033's eight copies took 434.9, 508.7 and 492.3 s per E041 network against 46.1-54.3 s per E028 network (mean ratio
about 9.7) for 1.59 times the multiply-adds per event (`runs/_e045_sym8/<run>/val@ema1_best_sym8.json`, field
`seconds`); E034's rate checks (0.92 E028 runs) are not in c; seed 2's slow epochs (c 1.430) coincide with CPU jobs on
the machine (14:31-14:44, 15:20-15:27 and 15:59-16:25 CST), and at the other seeds' pace c is about 1.33, which changes
no decision; (4) the model computes physics quantities inside the network, which TASK.md admits and requires the report
to state.

## Analysis
### The 40-epoch screen (2026-12-19; validation rows only)
Scripts: `analysis/q018_rules.py` (the rules), `analysis/q018_curves.py` (curves from the logs),
`analysis/q018_fit_gap.py` (fixed weights on training and validation rows, CPU), `analysis/q018_slices.py` (error
structure and rank correlations); outputs in `reports/E041-object-transformer-with-part-pair-featur/tables/` (`q018_*.txt`
and `.json`); figures `q018-learning-curves`, `q018-slice-gains`, `q018-late-decline-slices` and
`q018-rank-correlations` (PNG and PDF) in this report's and E034's figures folders. No ensemble or mixture containing a
q018 run was scored: those are E045's candidates, scored only by its registered readout. This model computes physics
quantities from the inputs (pair masses, ΔR, kT, z), in scope since the user's decision of 2026-12-18 (TASK.md;
agenda, Open questions 8).

1. Decision: **rule 1, supported.** Gain +0.012307 over E035, 25 times the rule's 0.0005 and 40 times twice the pooled
   seed SD; the prediction (0 to +0.0020) failed on the high side. The adoption clause holds (mean 0.908984 against the
   bar 0.899317 at c = 1.363), so the 40-epoch model may enter the final model as it is and rule 1's 120-epoch run is
   optional. The pair features add +0.002264 over E034 paired by seed (SE 0.000177; every seed pair +0.0019 to +0.0025),
   above the 0 to +0.0015 predicted: the seven high-level masses did not already give the network what the 15 pair
   features give it, although the features add no information to the 28 columns (ParT's point, arxiv:2202.03772,
   l.392). By E045's variant clause the inputs point to E041 (Results; E045's readout applies it). Against E031, read
   only: +0.007824 (t 74.2 over seeds; each seed +0.0077 to +0.0080 by paired DeLong), at 1.36 E028 runs of training
   and 0.32 of E031's inference arithmetic. Cost against E034: 1.10 times the time per epoch and 1.045 times the
   multiply-adds per event.
2. Curves (`analysis/q018_curves.py`, sections 1-2, figure `q018-learning-curves`). E041 learns faster than E034 from
   the first epoch (live val AUC 0.8771 against 0.8547 after epoch 1; its EMA-1 above E034's from epoch 2 on) and
   its 1-epoch EMA peaks three epochs earlier, at epochs 30-31 (lr 0.13-0.16 of its peak, 2.1-2.8% of the schedule's lr
   integral left), then loses 0.00101 ± 0.00006 by epoch 40. As for E034, most of that drop is the EMA's averaging lead
   lost as the lr reaches its floor (lead +0.00172 to +0.00234 at the peak, +0.00006 to +0.00014 at 40; lost lead 1.9
   times the drop), while the live weights gain +0.00090 after the EMA-1 peak (section 2b). Unlike E034, E041 shows the
   onset of overfitting in its last epochs: the live val BCE is lowest at epoch 36 in all three seeds (lr 0.031 of its
   peak) and rises by +0.00048 ± 0.00027 to epoch 40 (seeds +0.00046, +0.00076, +0.00023) while the running training
   BCE falls by a further 0.0030; the live val AUC peaks at epochs 36-38 and ends 0.00013 ± 0.00012 lower; the 5-epoch
   EMA peaks at epoch 35 and ends 0.00021-0.00023 lower. Small: E035's live val BCE rises by 0.01713 ± 0.00143 from its
   minimum at epochs 28-30.
3. Fitting the training rows (`analysis/q018_fit_gap.py`: fixed weights in evaluation mode on 500,000 training rows
   drawn once, and on the validation rows; table `q018_fit_gap.txt`). At the kept EMA-1 the gap of val BCE over
   training BCE is +0.0093 (seeds +0.0090, +0.0099, +0.0091), against +0.0097 for E034 and +0.0216 for E035. From the
   kept EMA-1 to the final weights the training BCE falls by 0.0039 (0.0034-0.0043) and the val BCE rises by 0.0025
   (0.0024-0.0028), so the gap grows by +0.0064 (to +0.0157), against +0.0029 for E034 and +0.0613 for E035; the final
   weights read 0.0011 val AUC below the kept EMA-1 (E034 0.0005, E035 0.0100). The logs agree (section 3): the running
   gap stays within ±0.002 until epochs 21-23, then grows by +0.0094 from epoch 30 to 40 (E034 +0.0085, E035 +0.0546).
   Over epochs 20-30 the val BCE fell by half as much as the running training BCE (−0.0063 against −0.0121; E034
   −0.0128 against −0.0152), over epochs 30-40 by a sixth (−0.0018 against −0.0112; E034 −0.0047 against −0.0132; E035
   +0.0170 against −0.0376). So E041 starts to fit its training rows in the last quarter of the schedule. It starts
   sooner than E034: its gap leaves ±0.002 earlier, and its val BCE stops following the training BCE sooner. It fits a
   sixth to a tenth as fast as the MLP (running gap over epochs 30-40, fixed-weight gap after the kept EMA-1), and the
   kept EMA-1 comes before most of it. At equal running training
   BCE (the 2e-3 check's 0.38769 at its epoch 10, reached by E041 at epochs 22-23) E041's running gap is +0.0011 to
   +0.0039, at or below the check's +0.0039 and E034's +0.0041 to +0.0049 (epochs 29-30): the pair features lower the
   val BCE reached for a given training BCE rather than speeding the fit alone.
4. Where it gains (`analysis/q018_slices.py`, sections 1-4 and 7, table `q018_slices.txt`, figure `q018-slice-gains`;
   single networks at the kept EMA-1, slices of the validation rows). Over E031 E041 is higher in all 152 slices of at
   least 40,000 rows and in every seed, by +0.0049 to +0.0143. Its gain is largest where the high-level masses fit the
   event worst: m_jj deciles 8-9 (+0.01260, +0.01431; far above the W mass), m_jjj decile 9 (+0.01224), m_bb deciles 0
   and 8 (+0.01103, +0.01137; off the Higgs peak), the lowest jet-1 pT decile (+0.01102), the smallest jet-jet ΔR
   decile (+0.01077), and events whose leading jet sits in slot 3 or 4 (+0.01085, +0.01244; 37,089 and 10,835 rows).
   It is smallest near the W peak (m_jj deciles 1-4, +0.0049 to +0.0056, where E031 already reads 0.908-0.929) and at
   the highest jet-1 pT (+0.0059). By b-tags: +0.00966 with no jet at the top b-tag level, +0.00727 with two.
   E041 minus E034 is positive in all 152 slices in every seed pair (+0.00115 to +0.00420). The pair features add most
   where the plain transformer already gains most: m_jj deciles 8-9 (+0.00420, +0.00384), m_bb deciles 0, 1 and 9
   (+0.00346, +0.00398, +0.00335), m_wbb decile 0 (+0.00336), no top-level b-tag (+0.00339, against +0.00189 with
   two). They add least at the W peak (m_jj decile 2 +0.00115) and the Higgs peak (m_bb decile 5 +0.00146). Across the
   slices E041 minus E034 correlates with E034 minus E031 (r +0.59) and with E031's gain over one E028 network
   (r +0.73). The Setup's finding suggested a test: m_jj is the untagged pair's mass only where jet 1 is a b-jet, so
   the biases could gain most where it is not. Among events with two top-level b-tags and two untagged jets they do
   not: +0.00167, +0.00175 and +0.00219 with the b-jets in slots 2-3, 2-4 and 3-4, against +0.00275, +0.00162 and
   +0.00128 in slots 1-2, 1-3 and 1-4. Nothing shows the biases gaining by supplying the right W-candidate mass.
5. Scores (section 5). The gain is largest at the background efficiencies a selection would use: signal efficiency
   at background efficiency 0.001, 0.01, 0.1, 0.3 and 0.5 is +0.0117, +0.0220, +0.0227, +0.0120 and +0.0051 above
   E031's (E041 minus E034: +0.0035, +0.0037, +0.0067, +0.0039, +0.0016). Val BCE 0.3791-0.3799 (E034 0.3834-0.3846;
   E031 0.3944). Calibration: logistic slope 0.967-0.970 and ECE 0.0042-0.0047, slightly overconfident like E034's
   (0.966-0.969), where E031's mean probability is slightly underconfident (slope 1.020, ECE 0.0030). Calibration does
   not change the AUC.
6. How differently it errs (section 8, figure `q018-rank-correlations`). Spearman rank correlation of the validation
   scores: E041 seed pairs 0.9862 (0.9855-0.9871); E034 seed pairs 0.9834. E041 with E034 0.9801-0.9802, whether or
   not they share a seed: the shared initialization seed and data order do not make them err alike. E041 with E031
   0.9698, with single E028 networks 0.9643 and with E035 0.9598. For reference, E028 seed pairs read 0.9858 and E035
   with E028 networks 0.9827. The transformers rank events differently from the MLPs, far more than MLP seeds differ
   from each other, and E041 differs from them more than E034 does. Most of the departure is shared across seeds. The
   Pearson r of logit(p) − logit(p_E031) between E041 seeds is +0.78 (E034 seeds +0.69, E041 with E034 +0.66, E028
   seeds −0.22, E035 seeds +0.29), with an SD of 0.71-0.73 logits (E034 0.65-0.67, one E028 network 0.28). So the
   difference is the architecture's, not seed noise. No mixture was scored: that is E045's readout.
7. The late decline by slice (section 6, figure `q018-late-decline-slices`). From the kept EMA-1 to the live weights at
   epoch 40, E041 loses most where the events carry least information: −0.00196 with no top-level b-tag and −0.00203
   in m_bb decile 0, against −0.00083 with two top-level b-tags. E034 (−0.00082, −0.00081, −0.00042) and E035
   (−0.01656, −0.01676, −0.00800) show the same pattern, E035's eight to twenty times larger. These are also the regions
   where averaging MLP seeds gains most (E031 over one network: +0.00358 with no top-level b-tag, +0.00397 in m_bb
   decile 0).
8. No issue opened. The late fitting is measurable and holds in every seed: E041's live val BCE turns up at epoch 36
   in all three, and its fixed-weight gap grows by +0.0064 after the kept EMA-1. But it costs the objective nothing at
   the kept EMA-1, which comes before it and is what E045 reads. It is also a tenth of the BatchNorm MLP's (I006,
   resolved by keeping the EMA), and no slice puts a transformer below E031 in any seed. It would matter for a longer
   schedule (Follow-ups). Caveats: validation rows only; the rate was chosen on these rows (E034, stage 1); three
   seeds; the comparison with E031 registered as read only; no test evaluation (E045 holds the registered one).

## Follow-ups
- E045 (registered 2026-12-19, before q018 was read) chooses the final model; the inputs of its variant clause point
  to E041's three seeds as the transformer members (Results). Its readout and its single registered test evaluation
  are the next step; nothing here scores a mixture.
- Rule 1's 120-epoch run is optional (amendment 3). If it is tried, expect the extra epochs to go into fitting the
  training rows: E041's live val BCE turned up after epoch 36 and its fixed-weight gap grew in the last ten epochs
  (Analysis). Register the fixed-weight gap and the epoch of the live val BCE minimum beside the kept EMA-1, and pair
  the run with a regularizer only if the longer schedule alone does not raise the kept EMA-1 (for the BatchNorm MLP,
  moving the onset did not raise it: lesson `batchnorm-mlp-memorizes-late-decay-moves-the-onset-keep-the-ema`).
- E046 (planned; baseline E034): its follow-up names the lepton frame on top of E041's pair biases; since E041 leads
  E034, that arm is the one that could raise the best single network (a registration of its own).
- Ablations of the bias (m_ij and ΔR_ij only, as arxiv:2211.05143 found sufficient; no bias on pairs with the missing
  energy) are cheap to screen but rank below E045, E046 and E047.
- A distilled single network of the final ensemble, if one network's inference cost matters (lesson
  `distil-a-seed-ensemble-into-one-network-for-two-thirds-of-its-gain`), now with a transformer student.

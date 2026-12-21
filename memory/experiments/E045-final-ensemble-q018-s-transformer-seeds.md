---
type: experiment
id: E045-final-ensemble-q018-s-transformer-seeds
title: 'Final ensemble: q018''s transformer seeds with E031''s five MLPs, chosen on
  validation'
status: completed
result: refuted
hypothesis: 'Mixing the three q018 seeds of the transformer variant that E034''s and
  E041''s registered outcomes pick with E031''s five E028 networks, at equal weight
  per architecture, reads a higher val AUC than either alone, because the two architectures
  err in different events; predicted: the mixture at least 0.0005 above the better
  of the two on validation, and the chosen model''s test AUC more than 0.003 above
  E028''s 0.89905.'
stage: final
baseline: E028-final-model-of-i003-i002-s-final-configu
runs: [e041-objformer-pairs/da6f2828b5-s1, e041-objformer-pairs/da6f2828b5-s2, e041-objformer-pairs/da6f2828b5-s3]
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
2026-12-19, `analysis/final_ensemble_readout.py` (selection `--validate` at 22:33 CST, written to
`reports/E045-final-ensemble-q018-s-transformer-seeds/data/e045_selection.json`, sha256 0bdfd27799c6, committed in
8175bf0; test readout `--test --model C1` at 22:54 CST, `data/e045_test_readout.json` beside it). Every CPU readout of
the six q018 runs equals summary.json's kept EMA-1 within 1.8e-9.

Variant (the screens' registered outcomes): E034 mean kept EMA-1 0.906720 (seed SD 0.000310), gain over E035 +0.010042
against 2 x pooled SD 0.000469, c = 6,685.7 / 5,421 = 1.2333, bar 0.899125: qualifies. E041 0.908984 (SD 0.000183),
gain +0.012307 against 0.000308, c = 7,388.4 / 5,421 = 1.3629, bar 0.899317: qualifies. E041 - E034 = +0.002264,
paired over the three seeds SE 0.000177: V = E041.

Candidates on the 500,000 validation rows (DeLong SE; "below B" with the paired DeLong SE of the difference):

| candidate | multiply-adds per event | training (E028 runs) | val AUC | below B |
|---|---|---|---|---|
| C1 = T, E041 seeds 1-3 | 5.04M | 4.09 | 0.910938 ± 0.000393 | B |
| C2 = E031 | 5.30M | 5.00 | 0.901158 ± 0.000418 | 0.009780 (SE 0.000153) |
| C3 = M = 1/2 T + 1/2 E031 | 10.34M | 9.09 | 0.908884 ± 0.000399 | 0.002054 (SE 0.000073) |
| C4 = M8 | 82.72M | 9.09 | 0.908927 ± 0.000399 | 0.002010 (SE 0.000071) |

Chosen: C1, both the highest and the cheapest candidate. On validation 0.910938 (DeLong SE 0.000393, jackknife SE
0.000205); minus E031 +0.009780 (DeLong SE 0.000153, jackknife SE 0.000223); minus E028's mean network (0.898784)
+0.012153 (0.000153, 0.000213).

Test, once (2026-12-19, 22:51-22:54 CST; three ledger entries, `e041-objformer-pairs/da6f2828b5-s1` to `-s3` at
`ema1_best`, reason "E045's registered test evaluation of the chosen final model C1 (analysis/final_ensemble_readout.py,
selection sha256 0bdfd27799c6)"; checkpoint sha256 equal to the selection's): AUC 0.911091 (DeLong SE 0.000393,
jackknife SE 0.000188). Minus each of E028's networks on the same events: s4 +0.012284, s5 +0.011926, s6 +0.012088, s7
+0.012015, s8 +0.011890 (paired DeLong SE 0.000168-0.000170); mean +0.012041 (DeLong SE 0.000153, jackknife SE
0.000201). Against 0.893: +0.018091 (DeLong SE 0.000393, z 46.0), better than 0.893 at higher compute. The prediction
on test, more than 0.003 above E028's 0.89905: +0.012041.

Cost: training 22,165 s, 4.09 E028 runs (E031 5.0); development not in it: E034's rate checks 0.92 E028 runs. Inference
5.04M multiply-adds per event against 5.30M for E031, but measured CPU time is not at parity: one E041 network took
435-509 s and one E028 network 46-54 s for the same 500,000 rows times eight copies (`runs/_e045_sym8/*/*/
val@ema1_best_sym8.json`, field seconds; 3 threads, other jobs running), about 9.7 times per network, so C1 takes about
5.8 times E031's time. Against the paper's DN6 (370,201 parameters, about 0.37M multiply-adds per event): 13.7 times
the inference arithmetic, 1.67 times the parameters (619,791), three networks against one, less training time than one
paper-protocol DN6 seed here (E004 seeds 51,250-83,210 s) (rigor review, finding 6).

## Analysis
The hypothesis is refuted on validation: M reads 0.002054 below T (paired DeLong SE 0.000073), so mixing E028's five
networks in at half the weight costs AUC. The rule's premise came from the 10-epoch check, which stood 0.00139 above
E031 and gained +0.00169 when mixed half and half with it; at 40 epochs E041 stands 0.0078 above E031 per network and T
0.0098 above it, E041 beats E031 in all 152 validation slices (E041, Analysis), and the MLPs' different errors no
longer make up for the gap at weight 1/2. Whether a small MLP share helps is E048's question (cross-fitted weights).
The eight copies add +0.000043 to M (C4 against C3); T over the eight copies was not a candidate.

The registered rule still chose the final model: C1, the mean probability of E041's three seeds, and the second
prediction holds on test (+0.012041 above E028's 0.89905, more than 0.003). The two SEs measure different noise:
DeLong's is evaluation noise over the 500,000 test events; the jackknife's is seed noise over three seeds, with 2
degrees of freedom (a 95% interval of about ±0.0008 with t(2) = 4.30); combined about 0.00044. The members' own test
AUCs (ledger: 0.909327, 0.909020, 0.909080) are descriptive only; no single-network test claim was registered. The
validation rows chose the learning rate (of three, on E034's checks), each member's epoch (argmax over 40 EMA-1
readouts), the variant and the ensemble. The test AUC is +0.000153 above the validation AUC (SE about 0.00056 on
disjoint rows), but every E028 network also reads higher on the test rows (+0.00011 to +0.00035, mean +0.000266), so the
like-for-like check is the gain over E028's mean network: +0.012153 on validation, +0.012041 on test, a change of
-0.000113 (SE about 0.00022). No optimism from the selection is detectable; these data bound it at about 5e-4 and cannot
resolve 1e-4.

Disclosures, from the registration and the rigor review of 2026-12-19 (findings 3-7):
1. Provenance (agenda, decision log 22:50): the 09:28 checksums pin the three records only; the readout script was
   last changed at 10:10, after E034 seed 1's first ten epochs were read at the user's request (09:29); commit 6345e0a
   came after q018 ended and before its results were read. The selection depends on none of the script's readings,
   since C1 is the highest and the cheapest candidate.
2. E034's seed 1 shares epoch 1 with the 2e-3 check exactly (bit-identical); E041's seed 1 does not. E041 inherited
   the rate from E034's checks on the same validation rows, with no check of its own.
3. E041 computes physics quantities from the inputs inside the network (TASK.md).
4. Against 0.893: three networks against the paper's one, validation-selected EMA checkpoints against final models,
   0.893 has no reported spread or run count (Table 1's DN: SD 0.002 over five runs), so the DeLong SE alone
   understates the uncertainty; no compute-matched comparison was registered on test. I007: about 4.6% of the test rows
   probably have a training twin (worth 0.00067 of E028's val AUC), which affects the paper's number as well.
5. E028's test AUCs were seen on 2026-12-17, before this design, and the 14 exploratory mixtures of the checks.

Rigor reviews (2026-12-19). Before the test look: accept with caveats on the screens and on the selection, every number
reproduced by an independent script, the test look allowed as registered. After it: accept with caveats; the readout ran
as registered (selection committed before the three evaluations, no stopped attempt, three ledger entries with the
registered reason, each equal to its score file; the labels are y.npy rows 10.5M-11M) and every test number reproduced
independently. Wording it requires: "above each of E028's networks at higher compute" (4.09 E028 runs of training, 4.75
times the multiply-adds, about 30 times one network's measured CPU time, measured once under load), with no
compute-matched comparison on test (E031 was not read there; "above the five-MLP ensemble" is a validation statement);
"better than 0.893 at higher compute", where z 46 counts only this evaluation's noise and 0.893 has no reported spread
(with Table 1's DN SD of 0.002 the margin is about 9 SD), and the training time is 0.43 of one E004 seed of the paper's
DN6 on this machine (22,165 s against about 51,300 active s), not the paper's own runs. Objective 2 is not declared met
on this comparison: it waits for E004's registered evaluation. The user's target, a test AUC of 0.95, is 0.039 away.
C1's test AUC informs no later choice: successors are selected on validation and registered before any test look.

Change after the test look (2026-12-20, approved by the user): when `higgs.evaluate --symmetry-copies 8` was added for
T8 (branch `symmetry-copies-option`), two of the readout self-test's 138 checks failed, because they assumed the option
was missing (the refusals of C4 and of C2x8 on test). The self-test now pins the option as missing throughout, as it was
at registration (two lines), and passes all 138 checks. The readout's own code is unchanged, and so are its selection
and its test result.

## Follow-ups
1. T over E033's eight copies (T8): not a candidate here; the eight copies gave E034's 10-epoch check +0.000608 (E046,
   Hypothesis). A new registration, CPU scoring only; `higgs.evaluate --symmetry-copies 8` was added on 2026-12-20
   (Analysis, the change after the test look).
2. More E041 seeds in T (three gave +0.001954 over the mean member on validation); E046's lepton frame on top of E041
   (a new registration, since E046 was written for E034); E048 with the MLP share cross-fitted.
3. E047, the learning curve (q019), for the headroom towards the user's 0.95.
4. 2026-12-21, after E004's registered test evaluation: objective 2 is met by E028's registered rule (E028, Addendum;
   agenda, Objective 2), not by this ensemble, which registered no objective-2 rule and has three seeds. This model is
   stated as better than 0.893 at higher compute, and +0.0214 above E004's five-seed mean (unpaired, post hoc; t 39.8
   with its seed jackknife SE; `analysis/e004_test_posthoc.py`, section 6).

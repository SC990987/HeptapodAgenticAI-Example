---
type: agenda
id: agenda
title: higgs agenda
updated: '2026-12-21'
---

## Objective
1. Reproduce Baldi, Sadowski & Whiteson (2014), Table 1, DN with complete features: test AUC 0.885 ± 0.002
   (benchmark `higgs_baldi2014:dn_all`; paper card `arxiv:1402.4735`). Met on 2026-12-12: five-seed test AUC
   0.8836 ± 0.0019 (E003, I001).
2. Then beat their best network, the 6-layer DN at 0.893 (Suppl. Table 3, `higgs_baldi2014:dn6_all`), with
   selection on validation only and pre-registered test evaluations. Met on 2026-12-21 under the rule registered with
   E028 before its test evaluation: a five-seed test mean above 0.893 with p < 0.05, above our own five-seed
   measurement of the paper's 6-layer DN (E004) by Welch's t with p < 0.05, and rigor-review acceptance. E028 (five
   seeds of a 5x512 SiLU MLP with BatchNorm and AdamW, each read at its 1-epoch weight EMA kept at its best validation
   AUC; the paper's networks and E004 are read at their final weights) reads test AUC 0.89905 ± 0.00016 (SD, five
   seeds): +0.00605 above the published 0.893 (one-sample t = 86.3, df 4, p = 1.1e-7; 0.893 has no stated spread or
   run count; with Table 1's DN SD of 0.002, p = 0.0024) and +0.0094 above E004's 0.88965 ± 0.00113 (95% CI +0.0080
   to +0.0108; Welch t = 18.4, df 4.2, p = 4e-5; about 12 SEs with evaluation noise added). It is a larger model: 2.9
   times the 6-layer DN's parameters and multiply-adds, at 0.38-0.44 of one E004 seed's training arithmetic.
   Disclosed with it: 27 test accesses in the project; three final models evaluated in turn (E022, E028, E045), each
   chosen on validation and evaluated once, with E022's test AUCs known when I003's screen was designed and E028's
   when E045 was designed; I007 (about 4.6% of the test rows probably have a training twin, which affects the paper's
   number as well). E004 is the paper's 6-layer DN trained by us under the authors' 2014 stopping rule: within the
   pre-registered tolerance but significantly below the published single value (p = 0.0027, n = 5; the published
   value has no stated spread), with three of its five seeds resumed on MPS (E004, Anomaly 1); its highest seed,
   0.89146 (descriptive), is also below 0.893, so 0.893 is the threshold that binds. Records: E028, Addendum; E004.
3. The user's target, set on 2026-12-19: test AUC 0.95, through the highest AUC the evidence supports, still selecting
   on validation only, with one registered test evaluation per final model. No measurement or published result so far
   puts 0.95 within reach on this data (Decision log, 2026-12-19); the remaining headroom is to be measured.

## Current best
- E045's final model (2026-12-19), the best with a test evaluation: the mean probability of E041's three 40-epoch seeds
  (the object transformer with ParT's pair-feature attention biases, `configs/modern/e041_objformer_pairs.yaml`
  [da6f2828b5]; runs `e041-objformer-pairs/da6f2828b5-s1` to `-s3`, checkpoints
  `runs/e041-objformer-pairs/da6f2828b5-sN/checkpoints/ema1_best.pt`, the 1-epoch weight EMA kept at epochs 30-31). Test
  AUC 0.911091 (DeLong SE 0.000393, jackknife SE over seeds 0.000188; validation 0.910938), +0.011890 to +0.012284 above
  each of E028's five networks on the same test events (mean +0.012041) and +0.018091 above the paper's 0.893, both at
  higher compute: training 4.09 E028 runs (22,165 s; 0.43 of one E004 seed of DN6 here), inference 5.04M multiply-adds
  per event (4.75 times one E028 network) but about 30 times one network's measured CPU time, 619,791 parameters in
  three networks; no compute-matched comparison on test. The DeLong SE is evaluation noise; the jackknife SE is seed
  noise with 2 degrees of freedom. Against E004's five-seed measurement of the 6-layer DN it is +0.0214 (unpaired and not
  registered for E045; t 39.8 with its seed jackknife SE, post hoc); as one ensemble of three seeds it does not by
  itself carry objective 2's five-seed claim, which E028 carries (Objective 2). The user's 0.95 is 0.039 away. Chosen on validation by E045's registered rule (selection committed in 8175bf0); rigor review accept with
  caveats, disclosures in E045, Analysis. Single networks on validation (kept EMA-1, three seeds; no test evaluation):
  E041 0.908984 ± 0.000183, E034 0.906720 ± 0.000310, E035's MLP 0.896677 ± 0.000119; E031 (E028's five MLPs) 0.901158.
  Validation since then (2026-12-21; no test evaluation): T5, the mean of E041's five seeds, 0.911383, +0.000446 over T
  (paired DeLong SE 0.000028; E050, supported), with E041's five seeds at 0.908999 ± 0.000156; one seed each at ParT's
  width 0.911100 and depth 0.910934 (E049 stage 1; both go to stage 2). E004 (2026-12-21, closed): the 6-layer DN reads
  0.8893 ± 0.0013 on validation against E003's 0.8831 ± 0.0018, and 0.88965 ± 0.00113 on test (entry below).
- E028, I003's final model (2026-12-17; superseded by E045 on 2026-12-19): test AUC 0.89905 ± 0.00016 over five seeds
  (0.89881, 0.89916, 0.89900, 0.89908, 0.89920), checkpoint ema1_best (the 1-epoch weight EMA kept at its best
  validation AUC, epochs 70-75, with BatchNorm statistics re-estimated on 262,144 training rows), 1,071,105 parameters.
  Configuration `configs/modern/i003_final.yaml` [17325243] (5x512 SiLU MLP with BatchNorm before each SiLU, AdamW lr
  4e-3, weight decay 2e-2, batch 1024, cosine over 120 epochs); runs run:i003-final/1732524321-s4 to -s8; val AUC
  0.89878 ± 0.00013 at the kept EMA (0.88108 ± 0.00054 at the final weights, which decline late in the anneal, I006).
  Registered readout: "above E022 on test" (+0.00734, 95% CI +0.00508 to +0.00961) and "above 0.893" (+0.00605, 95% CI
  +0.00586 to +0.00624); objective 2 is met by it on 2026-12-21 (E028 - E004 +0.00940, Welch p 3.9e-5; Objective 2 and
  E028, Addendum). Checkpoints:
  `runs/i003-final/1732524321-sN/checkpoints/ema1_best.pt`. Rigor reviews (2026-12-17): validation and test claims, both
  accept with caveats. The comparison with E022 holds at the kept checkpoints only; 0.893 is one number without a spread
  (post hoc, with Table 1's DN spread: p = 0.0024), beaten with 2.9 times the parameters of "DN 6 layers" (our count) at
  0.51-0.54 of E003's training arithmetic; the evaluation SE of the five-seed mean is 0.00042 (E028, Results). E029
  (weight decay 4e-2, [ece06013]) is 0.00020 higher on validation (0.89899 ± 0.00007), a tie in practice, with no test
  evaluation. `labmind leaderboard` reads live weights at their best epoch (I004).
- E022, I002's final model (2026-12-15): test AUC 0.8917 ± 0.0018 over five seeds, checkpoint ema1_best (the 1-epoch
  weight EMA kept at its best validation AUC), 1,065,985 parameters; comparisons and disclosures in E022 Results and
  Analysis. Configuration `configs/modern/i002_final.yaml` [e436bf34] (5x512 SiLU MLP, AdamW lr 4e-3, weight decay
  2e-2, batch 1024, cosine over 120 epochs); runs run:i002-final/e436bf34ef-s4 to -s8 (fresh seeds, seed 7 included);
  val AUC 0.89139 ± 0.00180 at the kept EMA (0.88775 ± 0.00059 at the final weights); test AUCs 0.89169, 0.89269,
  0.89337, 0.88865, 0.89214. Checkpoints: `runs/i002-final/e436bf34ef-sN/checkpoints/ema1_best.pt`. Rigor reviews:
  accept with caveats. `labmind leaderboard` reads its live weights at their best epoch (I004).
- Reproduction of Table 1, `baldi2014-dn-all-published` [21642f2c], the paper protocol trained to the published length under the authors'
  2014 stopping rule (E003, I001's final model, 2026-12-12), final weights at each seed's stop (epochs 843-893),
  five seeds (run:baldi2014-dn-all-published/21642f2c1e-s1 to -s5): val AUC 0.8831 ± 0.0018; pre-registered test
  AUC 0.8836 ± 0.0019 (0.8810, 0.8864, 0.8835, 0.8837, 0.8836). It reproduces Table 1 DN/complete: consistent with
  0.885 ± 0.002 (Welch t −1.12, df 7.98, p = 0.29; difference −0.0014, 95% CI [−0.0042, +0.0015]) and equivalent
  within ±0.004 (90% CI [−0.00369, +0.00091]; the margin is 0.0003). Rigor review: accept with caveats (E003,
  Analysis). Checkpoints: `runs/baldi2014-dn-all-published/21642f2c1e-sN/checkpoints/last.pt`.
- The paper's 6-layer DN trained by us under the authors' 2014 stopping rule, `baldi2014-dn6-all-published`
  [0e71ceec] (E004, 2026-12-21; closed), final weights at each seed's stop (epochs 783-903), five seeds
  (run:baldi2014-dn6-all-published/0e71ceec0f-s1 to -s5): val AUC 0.8893 ± 0.0013 ("Depth helps on validation",
  +0.00620 over E003, Welch p 0.00035); pre-registered test AUC 0.88965 ± 0.00113 (0.88999, 0.88929, 0.88881, 0.88872,
  0.89146), within the pre-registered tolerance but significantly below the published single value (p = 0.0027,
  n = 5; the published value has no stated spread). Seeds 2-4 were resumed on MPS (Anomaly 1, open; the replay check
  registered for it was set aside before the look). Rigor reviews: accept with caveats (validation and test).
  Checkpoints: `runs/baldi2014-dn6-all-published/0e71ceec0f-sN/checkpoints/last.pt`. Report:
  `reports/E004-6-layer-dn-5-hidden-layers-of-300-under/`.

Reference points below the reproduction (E001, E003, I001):
- `baldi2014-dn-all-200` [e5ba4920], paper protocol stopped at epoch 200: val AUC 0.8654 ± 0.0018 (n=5:
  run:baldi2014-dn-all-200/e5ba492053-s1 to -s5). Pre-registered test, seeds 1-2 only (E001): 0.8654 ± 0.0029.
- Same runs at the first MonitorBased trigger (`es_trigger`, epochs 62-92): val 0.8553 ± 0.0023 (n=5); test,
  seeds 1-2 only (E001): 0.8563 ± 0.0021.
- Post-April-2015 pylearn2 reading of the released script (stops at epochs 337-448): val 0.8806 ± 0.0020 (n=5;
  information only, E003).
- Diagnostics only, not models of the protocol: the five-seed score ensemble at the stop reaches val 0.88707,
  +0.0013 over its best member (E003); the 2-seed ensemble at epoch 200 reached 0.8705 (E001).
- Infrastructure: run:smoke/6a019940f9-s1 (pipeline check); run:calibrate/3ec2472cc5-s1 (3 epochs, 201k
  samples/s).
- Modern recipe (q006, E006-E010, validation only, final weights): the best arm, `modern-mlp-adamw-lr4e-3`
  [b3b31322] (5x512 SiLU, AdamW lr 4e-3, batch 1024, 40 epochs), reaches val AUC 0.87117 ± 0.00017 (n=2), 0.0119
  below E003, in 0.44-0.48 active h per seed. Every arm peaks at 0.8705-0.8724 at epochs 11-29 and then overfits
  (I002); 8x512 collapsed to a constant output (I003).
- I002 screen (q008, q009, E011-E018, validation only, final weights): weight decay 2e-2, `i002-wd2e-2` [87a97516]
  (E014; 5x512 SiLU, AdamW lr 4e-3, batch 1024, 40 epochs), reaches val AUC 0.88374 ± 0.00038 and val BCE 0.42623 ±
  0.00081 (n=3: run:i002-wd2e-2/87a97516e5-s1 to -s3) in 0.41-0.50 active h per seed: the best modern configuration
  so far, level with E003's DN on validation (+0.0007 val AUC, Welch p = 0.46), not above it (rigor review,
  2026-12-14). `labmind leaderboard` lists it at 0.8838, its best epoch (I004).
- I002 confirmation (q010, E019-E021, validation only, final weights): weight decay 2e-2 over 120 epochs,
  `i002-wd2e-2-120ep` [e436bf34] (E019), reaches val AUC 0.88875 ± 0.00183 and val BCE 0.42072 ± 0.00327 (n=3:
  run:i002-wd2e-2-120ep/e436bf34ef-s1 to -s3) in 1.23-1.25 active h per seed: I002's registered final
  configuration. It lies 0.0057 above E003's DN on validation, a reading on seeds that chose it twice, not a claim
  (rigor review, 2026-12-15). Its 1-epoch weight EMA, read post hoc, is best at epochs 85-88 at val AUC 0.89351 ±
  0.00196 (not saved in these runs). `labmind leaderboard` lists 0.8894, its best epochs (I004). The final model
  with fresh seeds is E022.
- I003 screen (q012, E024-E027, validation only, final weights, 40 epochs, n=3 per arm): BatchNorm before each SiLU
  at weight decay 2e-2, `i003-wd2e-2-bn` [92e932d6] (E025), reaches val AUC 0.88671 ± 0.00035
  (run:i003-wd2e-2-bn/92e932d6a4-s1 to -s3, 0.48-0.49 active h per seed), +0.00296 over E014 paired by seed (95% CI
  +0.00135 to +0.00458): I003's chosen fix, whose final model on I002's final configuration is E028. LayerNorm at the
  same decay, `i003-wd2e-2-ln` [489c1e4d] (E024), reaches 0.88418 ± 0.00051, no detectable change. BatchNorm at weight
  decay 4e-2, `i003-wd4e-2-bn` [66abf808], ends at val AUC 0.89144-0.89197 (n=3): an observation made after the
  selection, not a registered comparison; E029 tests that decay against E028. Rigor review: accept with caveats
  (2026-12-16).

## In flight
- q007-dn6-published and q020-e049-capacity-e050-seeds finished (q007's seed 5 at epoch 849 on 2026-12-20 at 15:49
  CST, then q020) and were analyzed on 2026-12-21, validation only:
  - E049 stage 1: kept EMA-1 val AUC 0.911100 (width) and 0.910934 (depth), +0.002116 and +0.001950 over E041's
    0.908984: both lead, so both go to stage 2 (Next up 1a). Both overfit from epochs 25-28 (I010). Rigor review:
    accept with caveats (E049, Analysis 10).
  - E050: T5 0.911383, +0.000446 over T (z 15.63): supported; rigor review accept (E050, Analysis 5).
  - E004: "Depth helps on validation", +0.00620 (95% CI [+0.00387, +0.00852]) over E003; rigor review accept with
    caveats, fixes applied. Test look on 2026-12-21 at 08:10 CST (CPU), after commit 60a889c: 0.88965 ± 0.00113,
    within the pre-registered tolerance but significantly below the published single value (p = 0.0027, n = 5; the
    published value has no stated spread); rigor review accept with caveats. E004 is closed (the user's decision of
    2026-12-21), and objective 2 is met by E028's registered rule (Objective 2).
  - E005: by its registered rule the prediction holds on all five seeds; rigor review accept with caveats, and the
    lesson `late-checkpoint-weight-average-probes-sgd-noise-floor` is validated in a narrowed form (this recipe's
    plateau against its floor; little margin on the converged side). Not promoted to global memory.
  Reports: `reports/E050-two-more-e041-seeds-for-the-transformer/`, `reports/E005-validate-the-late-checkpoint-weight-aver/`; `reports/E004-6-layer-dn-5-hidden-layers-of-300-under/`;
  E049's after stage 2.
- q018-objformer-screens (E034 and E041) finished on 2026-12-19 at about 20:14 CST (six runs, 11.7 h alone; a seed took
  6,646-6,711 s for E034 and 7,184-7,752 s for E041) and was analyzed that evening after the registration commit
  6345e0a: both rules supported (+0.010042 and +0.012307 over E035's kept EMA-1), E045's rule chose the mean of E041's
  three seeds and its registered test evaluation read 0.911091 (Current best; E034, E041 and E045, Results).
- q019-e047-learning-curve (E047, the learning curve; 15 runs) finished on 2026-12-20 at 00:04 CST (13,644 s, 3.79 h
  alone on the GPU from 20:17 CST) and was analyzed at once on the CPU: no run kept its EMA-1 at its last epoch; the
  MLP's verdict is not identified (rule 5) and the transformer's as measured (rule 6); hypothesis refuted (E047, Results
  and Analysis). The queue command then resumed q007 (seed 4 at epoch 712 at 00:05 CST).
- q016-tabm-objformer-check (E040's seed 1, then E034's three 10-epoch learning-rate checks) finished on 2026-12-18:
  after the MPS check, the four runs trained alone from 19:27 to 23:17 CST (E040 2.44 active h; the checks 27.7-27.8
  min each; no resume); q017 followed (23:17-02:19 CST), then q007 resumed. Analyzed on 2026-12-19 (CPU readouts of
  each `ema1_best`, equal to summary.json within 1.9e-9; validation only). E040 is refuted under its sequential rule
  (kept EMA-1 val AUC 0.87993 against 0.89808): seeds 2-3 were not run and TabM leaves Next up; no implementation
  defect was found; the first-layer adapters switched off the six azimuthal angles in every member, and the members
  underfit (issue I008, closed without a study on 2026-12-19 by the user's decision). E034's check selected lr 2e-3
  (4e-3 led by 0.000097, below 0.0003) and met the time condition (166 s per epoch, under 270 s); the readout, batch
  independence, inputs and splits of the 10-epoch result were checked (E034, Results, stage 1). E041 takes the same
  rate (Setup); the ml-engineer wrote it into both configs and the screens' queue, q018 (Next up 1a).
- q015-e032-distill (E032) finished on 2026-12-18: the teacher pass (81.8 s) and the three students trained alone from
  14:44 to 19:27 CST (1.55-1.60 active h each; no resume). Analyzed on 2026-12-19: rule 1 supported, kept EMA-1 val AUC
  0.900304 ± 0.000027 against E028's 0.89878, +0.00152, 0.00086 below E031's ensemble (64% of its gain kept), with no
  late decline (E032, Results and Analysis).
- q014-i006-screen (E035-E039, I006 step 3) finished on 2026-12-18: q007 was stopped with Ctrl-C at seed 3's epoch 578
  (21:03 CST on 2026-12-17), the MPS check `tests/test_weight_decay_groups_mps.py` ran first (the command chains it
  with &&), and the 15 runs trained alone from 21:03 CST to 04:44 CST on 2026-12-18 (7.7 h, 30-32 min each, no resume);
  q007 resumed at 04:44 CST. Registered readout (`analysis/i006_screen_readout.py`), reproduced from the raw records by
  the analyst (`analysis/i006_screen_diagnosis.py`) and by the rigor review (accept with caveats). The control E035 is
  informative (`auc_ema1_drop` 0.00932 ± 0.00045, EMA-1 peaks at epochs 26-27); all four arms are refuted: 8e-2 on all
  six or on the hidden five (E036, E037) cut the drop to 0.0018 and move the peak 9 epochs later but lower the kept
  EMA-1 by 0.00119 and 0.00101 (Welch p 0.14 and 0.13), 8e-2 on the output matrix (E038) shows no detectable change,
  and AdamC on the hidden matrices (E039) brings the onset 4 epochs earlier with a larger drop (0.01195). I006 was
  closed as wontfix (Decision log, 2026-12-18).
- q013-i003-final (E028, I003's final model; E029, weight decay 4e-2) finished on 2026-12-17: the MPS check passed at
  18:59 CST on 2026-12-16, the ten runs trained alone from 18:59 CST to 10:52 CST on 2026-12-17 (1.48-1.98 active h
  each, no resume), the kept EMAs' validation files were written at 10:52 CST, then q007 resumed. Registered
  validation readout at 12:34 CST (E028 and E029, Results): E028's rules 1-3 pass (0 of 5 seeds fail; kept 1-epoch
  EMA, epochs 70-75, val AUC 0.89878 ± 0.00013 against the bar 0.88959, +0.00740 over E022 paired by seed; rule 3
  keeps `ema1_best`), so I003 is resolved for its final configuration; E029 supported, +0.00020 (95% CI +0.00007 to
  +0.00034) on the kept checkpoint, a practical tie. Rigor review (2026-12-17): accept with caveats; E028 carries
  objective 2 and any later test of E029 is descriptive (amendments in both records). Analysis
  (`analysis/i003_final_diagnosis.py`): the BatchNorm network memorizes late in the anneal (I006 opened); I005's
  check passed. The validation part was committed with the user's approval (15ff745, 14:01 CST), and E028's registered
  test evaluation ran 10 s later (ledger: 19 accesses): test AUC 0.89905 ± 0.00016 (E028, Results). I003's step 6
  follows.
- q012-i003-screen (E023-E027, I003 step 3) finished on 2026-12-16: the 34 runs trained alone from 2026-12-15 20:03 to
  2026-12-16 15:52 CST (MPS check passed before it; no resume), then q007 resumed. Registered readout
  (`analysis/i003_screen_readout.py`) at 16:25 CST, analyzed the same day (I003 step 4; rigor review: accept with
  caveats, no claim rejected): E023 rule 1 holds (the existing runs are the controls), rule 2 not met (ranks 4-6 stay
  set aside); E024 LayerNorm and E025 BatchNorm supported, E026 β2 0.95 inconclusive, E027 LayerNorm with shortcuts at
  depth 8 supported; the registered choice is BatchNorm (E025). Results in E023-E027 and the I003 report, section 4.
- q011-i002-final (E022, I002's final model) finished on 2026-12-15: the MPS check passed at 08:19 CST, the five
  runs `i002-final/e436bf34ef-s4` to `-s8` trained one at a time from 08:19 to 14:49 CST (1.27-1.32 active h each),
  and `eval/val@ema1_best.json` was written for each before q007 resumed. Registered validation readout at 14:54 CST
  (E022, Results): rule 1 supported, rule 2 "120 epochs confirmed", rule 3 delay, rule 4 keeps the 1-epoch EMA at
  its best val AUC (`ema1_best`, val AUC 0.89139 ± 0.00180 against 0.88775 ± 0.00059 for the final weights), so I002
  is mitigated. Seed 7 collapsed transiently (I003): a loss spike late in epoch 40, a near-constant output at the end
  of epoch 41 (val AUC 0.50463), recovered at epoch 42; it passed rule 4 by 0.00006. Rigor review: accept with
  caveats. The validation part was committed with the user's approval (e99632f, 15:43 CST), and the registered test
  evaluation of `ema1_best` ran 9 s later (ledger: 14 accesses); test AUC 0.89171 ± 0.00182 (E022, Analysis). I002
  step 6 done the same day.
- q007-dn6-published (E004, and E005 on its snapshots; seeds 1-5, one entry per seed; started 2026-12-13 at 09:00 CST):
  seed 1 completed at epoch 903 on 2026-12-14 at 08:07 CST (23.1 active h, val AUC 0.8896 at its final weights; it
  shared the GPU with q006 until 19:51 CST on 2026-12-13, and the two queues together did 1.00 solo runs' worth of work,
  lesson `batch-100-sgd-is-overhead-bound-on-apple-m5`). Seed 2 was stopped with Ctrl-C at 08:27 CST after 19 epochs
  (checkpoint saved) so that q008 and q009 ran alone; it resumed at 19:57 CST and was at epoch 95 at 21:17 CST, at about
  64 s per epoch (157k samples/s). It was stopped again at epoch 133 for q010 and resumed at 04:12 CST on 2026-12-15
  (epoch 300 at 07:07 CST, about 63 s per epoch); by the user's decision of 2026-12-15 it was stopped a third time for
  q011, at epoch 367 at 08:19 CST, and resumed at 14:49 CST (epoch 376 at 15:00 CST). Seed 2 needs about 9 h more (seed
  1 stopped at epoch 903) and seeds 3-5 13.9-14.8 h each alone (E004 Setup). It was paused again for q012 from
  2026-12-15 about 20:00 CST (seed 2 past epoch 660) to 2026-12-16 15:52 CST. Seed 2 completed at epoch 804 on
  2026-12-16 at 18:28 CST (its 200th stop signal; 14.3 active h) and seed 3 started at once: seeds 3-5 are left,
  13.9-14.8 h each alone (E004 Setup), about 42-44 h, later if q013 runs first. From the first resumption on, training
  drains an autorelease pool (commit bce94da), which stops the host-memory leak of about 370 bytes per step (13 GB of a
  16 GB footprint by seed 1's epoch 380; lesson `mps-reductions-leak-autoreleased-objects`); training is bit-identical
  with it and the run ids are unchanged. Do not queue a batch-1024 run beside it: on this fanless MacBook Air the GPU is
  then saturated and sharing gains nothing. While it runs, write `analysis/e005_probe_validation.py` to E005's
  registered text and check the code on E003's snapshots (a code check, not evidence). When it finishes: E004's
  validation part (`python analysis/e004_test_readout.py --validation`), the rigor review, the readout committed as it
  stands, then the registered test evaluation (E004, Setup), then E005. Status on 2026-12-19: seeds 1-3 completed
  (epochs 903, 804, 783); seed 4 was stopped with Ctrl-C at epoch 709 for q018 and, after it resumed, at epoch 711
  (20:16 CST) for q019; seed 5 not started; labmind estimates about 34 h left. Resumed after q019 at 00:05 CST on
  2026-12-20. Seed 4 completed at 01:39 CST (epoch 806, early stopping) and seed 5, the last entry, started then: epoch
  342 at 07:15 CST, about 59 s per epoch, so it ends at about 14:30-16:30 CST if it stops where seeds 1-4 did (epochs
  783-903), 18:00 at the 1000-epoch cap (epoch 368 at 07:43 CST). Before E004's test look, seed 5's `last.pt` must
  pass `analysis/i009_checkpoint_scan.py` (I009); seeds 1-4 passed on 2026-12-20. It loaded `higgs.evaluate` at its start (train.py imports it through
  `higgs.distill`), so the option added on 2026-12-20 reaches it only through a restart. Seed 5 completed at epoch 849
  at 15:49 CST on 2026-12-20 and passed the I009 scan on 2026-12-21; q007 is finished and analyzed (above).
- Finished and analyzed: q010 (E019-E021, the I002 confirmation), alone from 21:58 CST on 2026-12-14 to 04:12 CST on
  2026-12-15, registered readout at 05:55 CST, analyzed the same morning (I002 step 4; rigor review: accept with
  caveats); q008 and q009 (E011-E018, the I002 screen) on 2026-12-14 from 09:11 to 19:57 CST, analyzed
  the same evening (I002 step 4, rigor review accept with caveats; I003 broadened; I004 opened); q006 (E006-E010) on
  2026-12-13 at 19:51 CST after 10.86 h (7.4 h planned alone),
  analyzed on 2026-12-14 (I002 and I003 opened); q005 (E003) on 2026-12-12 at 19:52 CST, with the registered test
  evaluation at 21:14 CST, 5 s after the pre-test commit 2d3b217; q004 (E002) on 2026-12-11; q003 (E001) on
  2026-12-10.

## Open issues
- I009-icloud-sync-leaves-stale-checkpoints-and was closed as wontfix on 2026-12-20, without a study, by the user's
  decision to move on to the next experiments (medium; opened the same morning): the project sits in iCloud Drive,
  whose sync client left conflict copies of two q019 checkpoints, and in `e047-curve-mlp/aed01378f1-s1` the canonical
  `last.pt` holds epoch 38 while the run's final state (epoch 40) is in `last 2.pt`. Scan of 180 runs and 488
  checkpoints (`analysis/i009_checkpoint_scan.py`, 2 s): one stale checkpoint, two copies, no evicted file. No reported
  number changes. Kept at no cost: q020's readout checks each kept checkpoint against its record, and E004's seed 5 is
  scanned before E004's test look (it reads `last.pt`).
- I008-tabm-s-first-layer-adapters-switch-off-t was closed as wontfix on 2026-12-19 by the user's decision, without a
  study (medium; opened 2026-12-19; the user's priority is the highest AUC, and TabM had left Next up under E040's
  rule 2): in E040 (TabM, k = 4, one seed) the first-layer adapters switched off the six azimuthal angles in every
  member (|r| 0.008-0.039 against 0.27-4.85 for the other columns; permuting the angles costs the members 0.0000 val
  AUC against 0.095-0.097 for E035), and the members underfit: kept EMA-1 val AUC 0.87993 against E035's 0.89668. Not
  a code defect. Metric `auc_drop_phi_permuted` (maximize). Lesson
  `tabm-below-its-mlp-control-check-the-first-adapters-per-column`. The mechanism and the issue's four candidate fixes
  are untested.
- I002-modern-mlp-peaks-early-then-memorizes (high; mitigated 2026-12-15, study done, report
  `reports/I002-modern-mlp-peaks-early-then-memorizes/`; opened 2026-12-13): the modern AdamW
  MLPs peak at epochs 11-29 and lose 0.001-0.031 val AUC by their final weights. Issue metric: val BCE (`loss`) at
  the final weights, minimize. Screen (E011-E018): weight decay 2e-2 (E014) is the best single fix. Confirmation
  (q010, 2026-12-15): E019 (decay 2e-2, 120 epochs) inconclusive on removal against delay and chosen as the final
  configuration (val BCE 0.42072, val AUC 0.88875); E020 (decay 4e-2) refuted, unstable (I003); E021 (with symmetry
  copies) refuted, no gain detected. Rigor review: accept with caveats. A post hoc EMA reading shows the decline
  sets in late in the anneal and is not removed. Final model E022 registered 2026-12-15: E019's configuration with
  fresh seeds 4-8; the 1-epoch weight EMA kept at its best val AUC is the final model if it beats the final weights
  by at least 0.001 in every seed and 0.002 on the mean (rule 4, the user's decision); one pre-registered test
  evaluation of the chosen checkpoint. q011 finished on 2026-12-15: by the registered rules on validation, rule 1 is
  supported and rule 3 finds delay, so I002 is mitigated, and rule 4 keeps `ema1_best` (E022, Results; rigor review:
  accept with caveats). The registered test evaluation of `ema1_best` gave test AUC 0.89171 ± 0.00182 (E022,
  Analysis, with its comparisons and disclosures); objective 2 is not claimed. Troubleshooting lesson
  `modern-adamw-mlp-on-full-higgs-memorizes-late-in-the-cosine` (supported). Open: the decline is delayed, not
  removed, and the fix is untested where the decline was largest (5x1024, lr 2e-3).
- I003-deep-modern-mlp-collapses-to-constant (medium; resolved for its final configuration on validation 2026-12-17,
  fix study at step 6; opened 2026-12-13):
  unnormalized SiLU MLPs under AdamW collapse to a constant output after a loss spike (8x512 at lr 2e-3; 5x512 at lr
  4e-3 with dropout, at weight decay 4e-2, and once in 8 runs at 2e-2 over 120 epochs). Issue metric auc_fall_max
  (minimize). Screen q012 (2026-12-16, 40 epochs, seeds 1-3): LayerNorm (E024) and BatchNorm (E025) before each SiLU
  left 0 of 6 seeds failing in the dropout and weight-decay-4e-2 beds against 6 of 6 controls; at weight decay 2e-2
  BatchNorm's final val AUC was +0.00296 (95% CI +0.00135 to +0.00458) above E014's, LayerNorm's +0.00044 (no
  detectable change); β2 0.95 inconclusive (E026); LayerNorm with shortcuts prevented the depth-8 collapse (E027).
  Chosen: BatchNorm. Final model E028 registered (I002's final configuration with BatchNorm, 120 epochs). Watch: a
  late val-AUC decline with BatchNorm, units switched off by a norm gain near 0, and the EMA readout, which needs
  BatchNorm statistics re-estimated for the averaged weights. Report `reports/I003-deep-modern-mlp-collapses-to-constant/`.
- I006-batchnorm-mlp-memorizes-late-in-the-cosi was closed as wontfix on 2026-12-18 (medium; study done, report
  `reports/I006-batchnorm-mlp-memorizes-late-in-the-cosi/`): with BatchNorm, I002's final recipe memorizes late in the
  120-epoch cosine (E028: the 1-epoch EMA peaks at epochs 70-75 and loses 0.01728 ± 0.00055 val AUC by epoch 120). The
  40-epoch screen (q014, E035-E039) refuted every decay change: they moved the onset (later with 8e-2 on the hidden
  matrices, earlier with AdamC) or changed nothing (8e-2 on the output matrix, offset by layer 5's BatchNorm gains),
  and none raised the kept EMA-1. The kept 1-epoch EMA (E028's rule 3) precedes the decline; the accepted costs and
  the open questions are in the issue. Lesson `batchnorm-mlp-memorizes-late-decay-moves-the-onset-keep-the-ema`.
- I004-labmind-tables-read-best-epoch-not-final (medium; phase evidence, opened 2026-12-14): `labmind compare`,
  `leaderboard`, `status` and `writeup` read every metric at the best-val-AUC epoch, ignoring `train.select: final`;
  for I002's runs the two readings differ by up to 0.35 AUC. Workaround: report text takes registered metrics from
  the pre-registered readouts. The fix belongs in labmind and waits for the user's decision.
- I005-batchnorm-ema-readouts-use-live-statistics was resolved on 2026-12-17 (E030: with the fix, 40 EMA checkpoints
  of q013 read within 4.43e-05 val AUC of their readouts on independent rows; the fix,
  `runtime.ema_bn_reestimate_rows`, is mandatory for BatchNorm networks with weight EMAs; final model E028, no new
  test access; report `reports/I005-batchnorm-ema-readouts-use-live-statistics/`, steps 5-6 to finish).
- I001-dn-complete-below-table-1 was resolved on 2026-12-12 (E003, pre-registered test evaluation; report
  `reports/I001-dn-complete-below-table-1/`).

## Next up
1. Updated on 2026-12-21 after q020's analysis (items a-c; the ranking of 2026-12-20 about 08:07 CST otherwise stands),
   for the user's priority, the highest AUC (objective 3: target test AUC 0.95). Done since: q020 (E049 stage 1, both
   arms lead; E050 supported) and E004's validation part. Done before: q018 (E034 and E041, both supported); E045 (its
   rule chose the mean of E041's three seeds, test AUC 0.911091, Current best); E047 (from 5M to 10M rows the MLP gained
   +0.00923 and the transformer +0.00354; the data set has no more rows; the transformer's fit levels off at 0.914 at
   its fixed size, a figure that rests on one seed per size below 10M). Next, by expected gain per hour:
   a. E049 stage 2 (rule 2, registered): seeds 2 and 3 of the width arm, then of the depth arm, same configs; about
      2 x 16,917.6 s (9.4 h) and 2 x 13,359.7 s (7.4 h) alone on the GPU, 16.8 h in all (E049, Follow-ups). Then rule
      2 compares each arm's three-seed mean with E041's five seeds (0.908999) and rule 3 reads the adoption at equal
      training time from E050's fit.
   b. The next final model, registered once E049's stage 2 is read: candidates T, T over E033's eight copies (T8), T5, T5 over
      the eight copies, and the ensemble of any E049 arm adopted under its rule 3 (after stage 2); one registered test
      evaluation of the chosen model through `higgs.evaluate --symmetry-copies 8` where copies are chosen. T8 was item
      a until this re-ranking. It moved here because E045 measured the copies inside an ensemble: they added only
      +0.000043 to E045's mixture (C4 0.908927 against C3 0.908884), while E033's single MLPs gained +0.000944 each. A
      test look of its own would spend one on a gain probably near +0.0002 a day before the next final model.
      The registration must state that the test values of T and its members are known (E045: T 0.911091; E041 seeds
      1-3 0.9093, 0.9090, 0.9091) and that T5 shares three members with T (rigor review of q020, 2026-12-21).
   c. After stage 2: the combined size (ParT's width and depth, 4.32 times E041's step time) if both arms still lead.
      I010 (the larger transformers overfit from epochs 25-28 under E041's recipe): its fix study waits for the user's
      decision and for stage 2; its candidates (fewer epochs, more weight decay, lr 1e-3 for the larger size) are also
      E049's registration hypotheses.
   d. A longer E041 schedule (60 epochs), with the training-validation gap and the epoch of the val BCE minimum
      registered: E041's live val BCE turned up after epoch 36, while E034's live weights still improved at epoch 40
      (E034 and E041, Analysis). After E049, since a larger network changes where the val BCE turns. Then generic pair
      biases and QK layer norm (item 5e).
   e. E046 re-registered on E041 (the lepton frame; E046 was written for E034): a 10-epoch check, then three 40-epoch
      seeds. Scale for its prediction from E047: an effective doubling of rows is worth about +0.0035 to the transformer
      at 10M; C4's +0.000043 suggests that symmetry gains shrink inside an ensemble.
   f. E047's follow-up: a second transformer seed at 2.5M and 5M rows (about 1.7 h), the seed noise that E047's fitted
      floor lacks (rigor review, finding 11; Open questions 9). It answers the headroom question, not the AUC; the 5M
      arms of the earlier capacity design are dropped, because HIGGS has no rows beyond 10M to use a moved floor.
   g. E048 (cross-fitted MLP share and temperatures: probably small, since the half-and-half mixture lost 0.002054) and
      distillation of the final ensemble into one transformer, if one network's inference cost matters to the user
      (E032 kept 64% of a five-MLP ensemble's gain).
   E004 is closed (2026-12-21): its registered test evaluation ran on the CPU after commit 60a889c, and with it
   objective 2 is met by E028's registered rule (Objective 2). No further runs of the DN6 (the user's decision).
   I004 stays at step 1: `labmind compare` and `labmind writeup` read the live weights' best epoch, so their generated
   tables differ from the rules' kept EMA-1 numbers (E034 +0.0150 over E035 in the generated table against the rule's
   +0.010042).
2. Candidates from the literature searches of 2026-12-13 (16 new cards) and 2026-12-17 (14 new cards: transfer
   hypotheses from collider event classification and from large tabular data). No published result reaches 0.893 on
   the full HIGGS data, and none of these techniques has been measured at 10M rows: the gains below come from HIGGS
   subsets or other data. After E031 (2026-12-17: E028's five seeds averaged read 0.90116 val AUC against 0.89878 for
   one; its rule puts distillation first among the ensemble-type methods, TabM after it) the order by expected gain per
   hour, decided then, is: b (E033, minutes), a (E032, about 5 h; the ensemble itself as a model is the user's
   decision), f, i (E034), then c, d, e, g, h (b, a, f and E034's check done by 2026-12-19; item 1 holds the current
   order); new architectures also face the compute bar of the decision log
   (2026-12-17). The ones that regularize (c,
   e) also bear on I006. E032-E034 hold their decision rules; the others get theirs when a batch is planned.
   a. Prediction ensembles of seeds and architectures on stored validation scores (`labmind ensemble`): minutes,
      no new code. Five annealed DN seeds gained +0.0013 over their best member (E003). On HIGGS-small (98k rows,
      accuracy) five-model ensembles helped a residual network more than an MLP: 0.7256 to 0.7307 against 0.7180
      to 0.7192 (arxiv:2410.24210, per-dataset table). A claim with an ensemble needs five independent ensembles.
      After q006 (exploratory, E006 Analysis): a modern lr-4e-3 seed adds +0.00020 ± 0.00012 to a DN seed (p 0.12),
      while two lr-4e-3 seeds gain +0.00636 together over the better one (rank correlation of their logits 0.933,
      against 0.970-0.978 between DN seeds; `analysis/q006_val_slices.py` section 4).
      Measured for E028 (E031, supported, validation only; rigor review accept with caveats): the five seeds' mean
      score reads 0.90116 (DeLong SE 0.00042, as for each member) against 0.89878 (seed SD 0.00013), +0.00237 over
      the mean member (jackknife SE 0.00008) and +0.00227 over the best (paired DeLong SE 0.00007), where E003's DN
      seeds gained +0.0040 and +0.0013; 2, 3 and 4 seeds give +0.0015, +0.0020 and +0.0022, levelling off near
      +0.0030; rank correlation of two seeds' scores 0.986. Post hoc, ensembles of the epoch-120 checkpoints read
      0.90007-0.90054 against members at 0.8811-0.8835: I006's late decline is largely seed-specific. Next: E032, distillation of that ensemble into
      one 5x512 network (on tabular data, distillation kept about two thirds of an ensemble teacher's gain,
      arxiv:2006.14284, `tab:selavgs`). The ensemble itself as the model needs a registered test evaluation of its
      own; E028's runs hold test@ema1_best scores, so no test ensemble is computed before that (Open questions 6).
      E032 (2026-12-19, supported): the distilled network reads 0.90030 ± 0.00003, 64% of E031's gain at one network's
      inference cost.
   b. Symmetry check, then averaging at evaluation over eight copies (all azimuthal angles rotated together by
      pi, all of them negated, all pseudorapidities negated): minutes on existing checkpoints, about 20 lines of
      evaluation code. First score rotated and flipped validation copies: an AUC drop means the model is not
      invariant. On the ATLAS HiggsML data (another collider dataset, AMS metric) augmentation by these
      transformations, with the mean over the eight copies at inference (arxiv:2002.01427, l.565), was the largest
      single gain over a baseline, +7.98 ± 0.05% against +7.58 ± 0.05% for ensembling (Table `tab:add_test`).
      In scope (the user's decision of 2026-12-13, Open questions 5). Units: the UCI data rescales the six azimuthal
      columns, each spanning about -1.74 to +1.74 rather than ±pi (`data/processed/manifest.json`,
      `train_feature_stats`, every 10th training row), so the rotation by pi is a shift by the measured half-period
      with wrap-around; negating the angles or the pseudorapidities (all centred on zero) needs no scale. Measured 2026-12-14 on validation, information only (`analysis/i002_symmetry_check.py`, E017 Setup): a single transformed copy lowers the val AUC by at most 0.00023 ± 0.00006 (E003's five DN seeds) and 0.00084 ± 0.00019 (E007's two lr 4e-3 seeds), and the mean prediction over the eight copies raises it by +0.00123 ± 0.00005 and +0.00564 ± 0.00041. The six angle columns span slightly different ranges (half-ranges 1.7413-1.7436), so each is rotated by its own half-range and reflected about its own centre. A test-time-averaging experiment on the final models needs its own record and pre-registered readout. For E028:
      E033 (rule in the record), which also tells whether symmetry-equivariant networks (i) have anything to gain from
      these symmetries.
   c. Pre-norm residual MLP blocks (arxiv:2106.11959, eq. `resnet`), now a candidate fix for I002 and I003 (E008
      did not measure depth: both runs collapsed): a new block type (the existing `residual: true` is a
      different, one-linear variant), about 46 min per 40-epoch seed at hidden factor 1. Tuned, it beat the tuned
      MLP on a 500,000-row HIGGS subsample over ten splits, classification error 0.244 ± 0.001 against 0.252 ± 0.001 (arxiv:2407.04491, table of tuned
      methods). Technique note `residual-mlp-with-normalization-on-higgs-like-tabular-data`.
   d. AdamW beta2 = 0.95 instead of 0.999: config only, about 19 min per seed. In RealMLP's ablation, 0.999 raised
      the benchmark-wide classification error by 2.0% [1.6, 2.4] (arxiv:2407.04491, ablation table; not HIGGS,
      not AUC, with a large weight decay).
   e. Training augmentation with the transformations of b, if b shows the model is not invariant: about 30 lines,
      the same cost per epoch, perhaps more epochs. In scope, like b. After q006 also a candidate fix for I002:
      random copies give the network eight distinct inputs per event, against memorizing the training rows.
   f. TabM, k = 4-8 weight-sharing members (arxiv:2410.24210): HIGGS-small accuracy 0.7394 ± 0.0018 against
      0.7180 ± 0.0027 for the MLP. Here about k times the MLP's cost (batch 1024 is compute-bound), so it must
      beat a k-seed ensemble at equal compute. At millions of rows only regression results exist (three seeds,
      arxiv:2410.24210, `tab:large`): Weather, 13M rows, RMSE 1.4090 against 1.4842 for the MLP and 1.4234 for
      XGBoost; Maps Routing, 6.5M rows, 0.1583 against 0.1592 and 0.1601. After E032 it must also beat the distilled
      network. Refuted on 2026-12-19 (E040, rule 2): k = 4 on E035's recipe read 0.87993, 0.0167 below the MLP; its
      first adapters switched off the azimuthal angles (I008).
   g. Per-feature numerical embeddings (PLR, arxiv:2203.05556): MLP 0.720 to 0.728 accuracy on HIGGS-small, but
      no gain on the 500,000-row subsample (MLP-PLR and MLP both 0.252 error, arxiv:2407.04491); new code. The
      search of 2026-12-17 found no result at millions of rows that changes this.
   h. Diagnostics and schedule: the gradient noise scale, to weigh batch size against epochs (it grew by at least
      an order of magnitude during training in arxiv:1812.06162, appendix on dynamic batch sizes); linear decay or
      warmup-stable-decay (arxiv:2310.07831, arxiv:2405.18392), the latter to map training length within one
      run; weight EMA. Dropout and weight decay only if the larger networks start to overfit.
   i. Object models from collider physics (research of 2026-12-17; transfer hypotheses, none shown on HIGGS). Without
      computed pair quantities, gains over a network on the same flattened inputs were modest and came from small
      data: a message-passing network reached 0.7794 AUC against 0.7632 for an MLP that lost to XGBoost (ttH
      multilepton, about 475k events, arxiv:2607.18022, `tab:scaling`(a)); plain ParticleNet and ParT were 0 to +0.015
      above a fully connected network (four-top, 48k events, arxiv:2211.05143, `table:1`). HIGGS has six objects in
      slots that are not exchangeable (zero b-tag share 0.490 in slot 1 to 0.649 in slot 4; slots not in pT order;
      `analysis/research_object_slots.py`). E034 screens a transformer over the six objects with the high-level
      features as an event token, timed first. In scope since 2026-12-18 (Open questions 8; E041 screens ParT's pair
      features on top of E034), these compute physics quantities from the inputs: azimuthal angles taken relative to
      the lepton's; pairwise physics biases (ln ΔR, ln kT, ln z, ln m², or m_ij and ΔR_ij), which gave the largest
      published gains (ParT 0.8236 to 0.8469 on four-top, arxiv:2211.05143, `table:3_50k`); Lorentz-equivariant
      networks (LorentzNet, PELICAN, L-GATr: Minkowski products); the Lorentz Boost Network (boosts and masses,
      arxiv:1812.09722). Not applicable: SPA-NET's assignment heads, which need truth jet-parton labels the UCI data
      lacks (arxiv:2309.01886). E034's 10-epoch check (2026-12-19) read 0.90255 at lr 2e-3, one seed; its 40-epoch
      screen is q018 (item 1a).
   Not recommended: retrieval models such as TabR (more than 18 h on one A100 for a 3M-row dataset, arxiv:2307.14338,
   l.1084) and pretraining on HIGGS itself (its gain vanished on the largest datasets, Covertype 0.963 to 0.965,
   arxiv:2207.03208); on time-split industrial data both mostly lost their benchmark gains (arxiv:2406.19380,
   l.1136-1175). Label smoothing (it harmed RealMLP's AUC, arxiv:2407.04491, l.1292); tabular transformers
   (FT-Transformer took 2.8 times a ResNet's time on HIGGS-small, arxiv:2106.11959); gradient-boosted trees and
   kernel methods, whose best full-data AUCs are 0.8573 (LightGBM, its own split, arxiv:1809.04559) and 0.8213
   (LogFalkon, 80/20 splits, arxiv:2006.10350).
3. Optional mechanism probe (no longer needed for I001): a cooldown of the step from epoch 200 would separate the
   step's fall from the extra epochs (`arxiv:2405.18392`; 0.3-0.7 h per seed).
4. For any work that keeps the paper's SGD schedule without being a reproduction: 99% of the gain came by epochs
   537-580 (E003), so a fixed ~600-epoch budget saves 4-5 h per seed at full fidelity. Ranking ideas at 200 epochs
   of the 2.6M-row screen (`configs/screen/dn_all.yaml`) is superseded (Decision log, 2026-12-13).

5. Research of 2026-12-19 (two searches, 39 new cards, all VERIFIED): strategies from fields outside physics whose
   problems resemble ours, and the attainable AUC, for the user's target of test AUC 0.95. The searches found no
   published estimate of HIGGS's attainable AUC or Bayes error and no credible full-data result above 0.893; every
   carded lever from these fields adds thousandths, none within an order of magnitude of the +0.045 that 0.95 needs
   (Decision log, 2026-12-19). Ranked by expected gain per hour:
   a. E046, a canonical lepton frame for the transformer: each azimuth measured from the lepton's and fed as cos and
      sin (frames and equivariance from point clouds, molecules and force fields: arxiv:2110.03336, arxiv:2410.23179,
      arxiv:2510.09768; rotary encodings in motion forecasting break the periodicity, arxiv:2503.15029; collider
      evidence arxiv:2607.18022). About 40 lines and the same time per epoch; a 10-epoch check (0.5 h) gates three
      40-epoch seeds (5.5 h). The E034 check is not invariant: averaged over E033's eight copies it reads 0.903160
      against 0.902552 as given (+0.000608, paired DeLong SE 0.000036; `analysis/e034_check_symmetry_copies.py`). Code
      after q018 has finished; to be re-registered on E041 (item 1e).
   b. E047, the learning curve (scaling-law practice: arxiv:2208.08489, arxiv:1712.00409): E035's MLP at 0.31M-5M
      training rows and E034's transformer at 1.25M-5M, weight decay scaled with the rows. Done (q019, 3.79 h, analyzed
      2026-12-20): rows of this kind still help (+0.00923 and +0.00354 from 5M to 10M), the data set has no more, and
      neither recipe comes near 0.95 with the rows HIGGS holds (E047, Analysis); Bayes-error estimators do not apply
      here (E047, Hypothesis).
   c. E048, mixture weights, logit averaging and member temperatures cross-fitted on two halves of the validation rows
      (post hoc ensembling: arxiv:2307.00286, arxiv:2110.12899): minutes on the CPU after E045's readout.
   d. Members from the most decorrelated family: after E045, more transformer seeds rather than more MLP seeds
      (arxiv:2110.12899; transformer-MLP score correlation 0.972-0.977 against 0.986 between MLP seeds, E034), 1.22
      E028 runs per seed; E045's readout decided it, and E050 adds E041's seeds 4 and 5 (item 1a).
   e. Conditional on q018 (E041 beat E034 by +0.002264; items 1a and 1d): a 60-epoch seed if q018's transformers still rise at
      epoch 40, and only then a matrix optimizer such as Muon or Shampoo, whose published gains are in time to a target
      (arxiv:2509.02046, arxiv:2502.15015); generic pair biases (differences of eta, cos and sin of the azimuth
      difference, pT ratio; Graphormer, arxiv:2106.05234) if E041 beats E034; a wider or deeper transformer with QK
      layer norm (arxiv:2309.14322). The wider or deeper transformer is E049 (q020), without QK layer norm.

   f. Engineering for E045's test look: `higgs.evaluate --symmetry-copies 8`; E045's chosen model needed no copies,
      and the option was added on 2026-12-20 for T8 (item 1b).
   Not recommended (reasons on the cards): DCN-V2 or FinalMLP interaction layers (on tuned benchmarks within about
   +0.0008 of a DNN, arxiv:2009.05794, arxiv:2304.00902; HIGGS's masses already supply products of the inputs); a
   LightGBM member (0.8573 on full HIGGS, arxiv:1809.04559; on the ATLAS Kaggle data an ensemble with XGBoost lost to
   TabNet alone, arxiv:2106.03253); AUC-maximization losses (their published gains come with class imbalance; HIGGS is
   53% signal: arxiv:2012.03173, arxiv:2203.15046); tabular foundation models (TabICL up to 500K rows,
   arxiv:2502.05564; prototype TabPFN 0.735-0.776 on HIGGS, arxiv:2608.12989); bagging and recommender-scale scaling
   (arxiv:2110.12899, l.809; arxiv:2403.02545); distillation, born-again networks and self-distillation, which lift
   one network rather than the final mixture (arxiv:2106.05237, arxiv:1805.04770, arxiv:2106.05945; E032); stochastic
   depth, dropout and LayerScale at this data size (arxiv:2106.10270, l.439-455); label smoothing; LAWA, schedule-free
   AdamW and soups of independent seeds (arxiv:2502.15015, arxiv:2203.05482).

## Open questions
1. **Stopping rule.** Resolved 2026-12-12: the authors' 2014 rule (stop on the 200th MonitorBased stop signal, epochs
   843-893 here) reproduces Table 1 DN/complete on test (E003; I001 resolved). The history (the 2026-12-10 correction
   of how the released script stops, the first trigger at epochs 62-92 on validation noise, the epoch-200 shortfall)
   is in I001, E001-E003, the Decision log and the lessons `patience-10-early-stopping-fires-on-validation-noise` and
   `deferred-early-stopping-countdown-stops-at-min-epochs`.
2. **Discovery significance.** Ours (Asimov Z, 5% relative background uncertainty, ≥ 100 simulated background events)
   gives 4.86σ at val AUC 0.837, more than the paper's 3.7σ at 0.816 (NN) and close to its 5.0σ at 0.885 (DN). Simple
   variants fit neither point. Do not compare σ values until the paper's definition is reconstructed (note in
   `benchmarks/higgs_baldi2014_significance.yaml`).
3. **Suppl. Table 3** (6-layer DN 0.893 etc.) gives no spread or run count: single run, mean or best of 5? Treat 0.893
   as a point target; a claim to beat it needs a margin larger than our seed-to-seed spread. E004 measured our 6-layer
   DN under the 2014 rule with five seeds (2026-12-21): 0.88965 ± 0.00113, 0.00335 below 0.893, and its highest seed,
   0.89146, is below 0.893 too; which of the three 0.893 is stays open.
4. Which 2.6M / 100k rows the authors tuned on (we use the first 2.6M training rows and the full validation split).
5. **Physics symmetries.** Resolved 2026-12-13 by the user: in scope. Averaging predictions over rotated and mirrored
   copies of each event, or augmenting training with them (Next up 2b, 2e), encodes physics knowledge but adds no
   input feature; the models still see the 28 features, so the task's rule against new hand-engineered features does
   not apply.
6. **labmind's test ledger and `test@<checkpoint>` reads.** `labmind delong` and `labmind ensemble` write a ledger
   entry only when the split is `test` (labmind `src/labmind/api.py`, `_ledger_if_test`); reading a checkpoint's test
   scores as `--split test@<checkpoint>` leaves none, although an ensemble of test scores is a new model scored on
   test. Found by the rigor review of E028's test claims (2026-12-17), which found no such read in the project. The
   fix belongs in labmind; the user decides. Until then, test@ scores are read only by a registered readout, and any
   other read is registered first and recorded in its experiment record.

7. **Live-weight readouts of BatchNorm networks.** They use BatchNorm's running statistics (momentum 0.1), which lag
   weights that move fast: E025's live weights read 0.00003-0.00038 below recomputed statistics at the stop, E028's
   and E029's live checkpoints +0.00011 to +0.00047 (I006, Diagnosis). The EMA readouts re-estimate their statistics
   (I005), so a rule that compares an EMA with the live weights (E028's rule 3) favors the EMA by that much, and
   live-weight val AUCs of BatchNorm networks (E028's final weights: 0.88108 ± 0.00054) read slightly low. Option:
   also read live weights with re-estimated statistics, reported beside the standard reading (arxiv:2105.07576, Sec.
   Inaccuracy of EMA: with a large momentum, running averages are dominated by features of past weights while the
   model changes, shown at total batch 8,192 with BatchNorm over 32 images per GPU). Until decided, live weights keep
   the running statistics and reports state the bias (raised 2026-12-17 by the rigor review of I005's fix).

8. **Object models that compute physics quantities.** Resolved 2026-12-18 by the user: allowed. Models that compute
   pair masses, ΔR or Δφ, Minkowski products or boosts from the inputs inside the network (Next up 2i) add no input
   column; TASK.md's rule against new hand-engineered input features still holds, and reports say when a model builds
   physics formulas in (raised 2026-12-17). They need physical units: the six angle columns share one scale
   (half-ranges 1.7413-1.7436), and above the W peak m_lν equals the lepton and missing-energy transverse mass up to
   one constant (interquartile range of the log ratio 0.0011), but the jet pT scales can only be bounded (minimum
   scaled pT 0.139-0.365 per slot against the 20 GeV threshold) and the data has no jet masses
   (`analysis/research_object_slots.py`, training rows 0-1M).

9. Attainable AUC (raised with the 0.95 target on 2026-12-19). The cards hold no published estimate of the AUC
   attainable on HIGGS or of its Bayes error, and the estimators do not apply (E047, Hypothesis). E047 (2026-12-20)
   bounds only what more rows of this kind give these two recipes, and loosely: the transformer's fit levels off at
   0.914 (0.911 to 0.921, from resamples of four sizes with one seed each below 10M, and moved to 0.910 or 0.921 by a
   change of 0.001 at 2.5M rows); the MLP shows no floor up to 10M rows, and its fits reach 0.95 at about 45 to 713
   times the rows, depending on the curve. Whether 0.95 lies below what the 28 features allow is unknown; a larger
   transformer (E049, Next up 1a) tests whether E041's size limits it at the full rows.

## Decision log
- 2026-12-09: Splits follow the UCI convention and the authors' code: train [0, 10M), val [10M, 10.5M), test
  [10.5M, 11M). The course notebook's split is available (`data.protocol: hackathon`) but not comparable.
- 2026-12-09: Model selection on validation only; test evaluations only through `python -m higgs.evaluate
  --reason`, recorded in the test ledger.
- 2026-12-09: Calibrated the paper protocol on this M5 (run:calibrate/3ec2472cc5-s1): 201k samples/s, 50 s per
  10M-row epoch, 2.8 h per 200-epoch seed. Full-protocol runs go to the human's queue.
- 2026-12-09: q003 uses `dn_all_200.yaml` (exactly 200 epochs, released-rule stop recorded with its weights)
  instead of `dn_all_released.yaml`, because the L2 term in the monitored objective may stop the released rule
  early and waste the night; one run answers both stopping rules. (Superseded 2026-12-10: both configs rest on
  a misreading of the released rule; see the 2026-12-10 correction below.)
- 2026-12-09: Screening protocol = first 2.6M training rows + full 500k validation split (`configs/screen/`):
  ranks ideas cheaply; winners are confirmed on the full protocol.
- 2026-12-09: Discovery significance stays a secondary metric, not compared with the paper, until its
  definition is reconstructed.
- 2026-12-10: E001 (q003) decided by its pre-registered rule: **Below** under both rules. The 2-seed mean test
  AUC is 0.8654 ± 0.0029 (200 epochs) and 0.8563 ± 0.0021 (released rule), against 0.885 ± 0.002, from exactly
  4 pre-registered test accesses. No stopping rule becomes the protocol, and dn6_all waits. Opened
  I001-dn-complete-below-table-1: models still noisy at epoch 200, share of the gap unknown; the released script
  matches our implementation in every visible setting; data, split and AUC computation ruled out. Rigor review:
  accept with caveats (2 seeds; verdict rests on the gap in published SDs, not on p-values). The rule's checks (stopping rule, L2, momentum form, initialization) come before
  any new idea.
- 2026-12-10: Correction found by the reference check of E001's report. The released script's stopping rule was
  misread as "at most 200 epochs": pylearn2's `Or` continues while any criterion says continue, and the
  2013-2014 `EpochCounter` counted only the calls made on MonitorBased stop epochs, so the script stopped on
  the 200th stop signal; the README says ~1000 epochs. E001's `es_trigger` is the first trigger, not the
  released rule. Code reading also settles the L2 convention (pylearn2 `coeff * T.sqr(W).sum()`, as ours).
  Training length to the published ~1000 epochs becomes I001's first test; the L2 arms are dropped. The E001
  record, I001, the paper card, the reports and the lesson
  `patience-10-early-stopping-fires-on-validation-noise` are corrected. Comments in `configs/base.yaml`,
  `configs/baldi2014/dn_all_released.yaml`, `dn_all_200.yaml`, `src/higgs/train.py` and CLAUDE.md still carry
  the misreading: the code comments go to the ml-engineer with I001's step 3, and the CLAUDE.md change waits
  for the user.
- 2026-12-10: I001 step 3 implemented (E002): `train.init_from`, the `pylearn2_2014` stopping rule, weight EMAs and
  `runtime.snapshot_every_epochs`, each off by default. Existing configs keep their hashes and their outputs (checked
  against the previous `train.py`). The misread comments in `configs/base.yaml`, `dn_all_released.yaml`,
  `dn_all_200.yaml` and `src/higgs/train.py` are corrected; the CLAUDE.md lines still wait for the user. Queue
  q004 written (2 seeds, 4.6-22.5 h sequential).
- 2026-12-10: CLAUDE.md corrected with the user's approval: the stopping-rule note (the authors' 2014 rule, ~1000
  epochs), the `dn_all_released`, `dn_all_200` and `dn_all_published` descriptions, and the checkpoint list
  (`post2015`, `ema<k>`).
- 2026-12-11: E002 (q004) decided by its pre-registered rule: **Reproduced on validation**. The 2-seed mean val
  AUC at the 2014-rule stop (epochs 893 / 885) is 0.8832 ± 0.0035 (0.8807 / 0.8857), +0.0182 over the same seeds
  at epoch 200 (paired DeLong z 76 and 79); no test evaluation. The gain came as the effective step annealed
  (99% by the lr floor at epoch 541) and is spread over every input region. Seed 1 alone is below 0.881, and
  the seed gap (+0.0050) is stable, not iterate noise. By the rule, next is I001's final model (at least 3 seeds,
  pre-registered test evaluation within 0.004 of 0.885), after fix-issue step 4 and the rigor review.
- 2026-12-11: I001 step 4 (selection): rigor review of E002 accepts the decision and the gain with caveats and
  limits the mechanism to "the gain tracked the step's decline; about a third was iterate noise" (no constant-step
  or cooldown arm). I001 moved to mitigated, phase final; `dn_all_published` becomes the protocol. E003 registered
  for step 5 (5 seeds: E002's two plus seeds 3-5 in q005; test rule within 0.004 of 0.885 with Welch reporting, a
  seeds-3-5 sensitivity readout and an F(4, 4) spread readout).
- 2026-12-12: E003 (q005) validation part decided by its registered rule: training length helps. Five seeds at the
  2014-rule stop (epochs 843-893): val 0.8831 ± 0.0018, a paired gain of +0.0177 ± 0.0014 over each seed's epoch-200
  weights (t 27.7, df 4, p = 1.0e-5); seeds 3-5 alone +0.0173. Rigor review: accept with caveats. The code split
  (seeds 1-2's epochs 1-200 at b9f1fdf, seeds 3-5's at f19504a) is ruled out by `analysis/e003_codepath_check.py`.
  The pre-test state (readout code with the registered disclosures verbatim, the validation part) was committed as
  2d3b217 with the user's approval, 5 s before the test evaluation.
- 2026-12-12: E003 registered test evaluation, run once (ledger: 9 test accesses). Five-seed test AUC 0.8836 ±
  0.0019: Reproduced by the registered rule, consistent with Table 1's 0.885 ± 0.002 (Welch p = 0.29) and equivalent
  within ±0.004 (90% CI [−0.00369, +0.00091], margin 0.0003). Rigor review: accept with caveats (E003, Analysis).
  I001 resolved; the lesson `reproduction-stopped-before-lr-anneal-falls-short` is validated in this setting (not
  promoted). Objective 1 is met; objective 2 (beat 0.893) starts from `dn6_all` under the 2014 rule.
- 2026-12-12: Memory consolidation (/consolidate), with a rigor review and a reference check. Validated on
  five-seed checks of the run records (`analysis/consolidation_checks.py`, read-only):
  `patience-10-early-stopping-fires-on-validation-noise` (first triggers at epochs 62-92, 0.009-0.012 val AUC below
  epoch 200, the L2 term falling before every trigger), `deferred-early-stopping-countdown-stops-at-min-epochs`
  (countdown −6 to −26 at epoch 200 in all five seeds) and `device-resident-data-randperm` (a full-scale rerun and a
  mid-epoch resume on MPS, both bit-identical). `late-checkpoint-weight-average-probes-sgd-noise-floor` stays
  supported: its registered probe prediction failed in one of three seeds (+0.00091 against +0.001;
  `analysis/consolidation_probe.py`), and "beats both checkpoints" also held in the annealed state; its Status
  section says how to validate it on `dn6_all`. `batch-100-sgd-is-overhead-bound-on-apple-m5` stays supported (the
  batch-1024 figure rests on one synthetic benchmark). Promoted to global memory (`~/.labmind/memory`): those three
  validated general lessons plus `pyyaml-reads-1e-3-as-a-string`, and the technique note
  `annealing-or-iterate-averaging-for-a-noisy-final-sgd-iterate` with its eight general paper cards, after the
  reference checker's PASS. That check corrected a claim made in the technique note, the I001 record and the card
  `arxiv:2405.18392`: annealing beat averaging only in LLM pre-training (arxiv:2405.18392), while in image
  classification and LSTM language modelling averaging matched or beat it (arxiv:1803.05407, arxiv:2411.18704,
  arxiv:1708.02182). The I001 report passed a full re-check (11 citations). CLAUDE.md edits applied with the user's
  approval on 2026-12-13: queue splitting across terminals, committing a registered test readout before the test
  look, card BibTeX venues, reference checks for technique notes, current costs, and the resolved stopping-rule
  note.
- 2026-12-13: Next batch planned (/next). The user agreed that the 6-layer DN may run past the one-night queue
  limit (TASK, Constraints). Re-ranked by expected gain per compute: the modern family first, at full data, with
  the 6-layer DN beside it as the measured target. Timings (synthetic: `analysis/bench_modern_throughput.py`,
  `analysis/bench_contention.py`; real one-epoch runs `calibrate/*` agreed within 6%): batch 1024 is
  compute-bound from width 512 up (5x512 359k samples/s, 8x512 208k, 5x1024 93k), 4x300 trains 5.7x faster at
  batch 1024 than at batch 100, and a batch-100 and a batch-1024 process sharing the GPU keep 56% and 83% of their
  solo speeds. Ranking ideas on the 2.6M-row screen (`configs/screen/dn_all.yaml`) is superseded: it keeps the
  paper's per-step decay and the patience-10 stop, so at 200 epochs (about 5.2M steps, the learning rate still
  about a third of its start) it ranks models before the anneal, the failure I001 found. Registered before any
  run: E004 (6-layer DN under the 2014 rule, five seeds; test rule within 0.004 of 0.893 with a one-sample t,
  readout as code in `analysis/e004_test_readout.py`; its validation rule amended the same day, before any run,
  to name a significant loss), E005 (the probe lesson's validation rule on E004's snapshots) and E006-E010 (the
  modern screen: control 5x512 AdamW with a cosine schedule over 40 epochs; learning rate 1e-3 and 4e-3; 8x512;
  120 epochs; 5x1024 at 1e-3). Queues q006 (7.4 h alone) and q007 (70-74 h alone), for two terminals.
  CLAUDE.md's cost notes do not carry these numbers yet (next /consolidate).
- 2026-12-13: Literature search for objective 2 (/research; 16 new cards, all `labmind lit verify` VERIFIED, key
  numbers re-checked in the sources). Nothing published reaches 0.893 on the full HIGGS data. On the paper's split
  only the paper's own single value exists; full-data numbers elsewhere use other splits or metrics, such as SAINT
  at 88.3% AUC in a 5-fold cross-validation that changed a feature (arxiv:2110.01889), a polyharmonic cascade at
  about 0.884-0.885 in one run trained on rows that include our validation split (arxiv:2512.19524; PDF only, not
  re-checked), and NODE and an MLP at 0.2101 and 0.2140 classification error (arxiv:1909.06312). The technique
  evidence comes from HIGGS subsets of at most 500,000 rows or from other data; ranked in Next up 2. Experiment
  records wait for the planning after q006, whose winner is their baseline. New technique note
  `residual-mlp-with-normalization-on-higgs-like-tabular-data` (untested).
- 2026-12-13: The user ruled the physics symmetries in scope for objective 2 (Open questions 5): averaging
  predictions at evaluation over rotated and mirrored copies of each event (Next up 2b) and training on such
  copies (2e). Neither adds an input feature. The UCI data rescales the azimuthal angles (about ±1.74, not ±pi;
  `data/processed/manifest.json`), so the rotation by pi must use the measured period (Next up 2b).
- 2026-12-14: q006 analyzed (/analyze; E006-E010, two seeds per arm, validation only). By the registered rules, at
  the final weights: the 5x512 control is below the DN, 0.86448 ± 0.00064 against E003's 0.88307 ± 0.00178
  (-0.01859); lr 4e-3 beats 2e-3 (+0.00668, Welch p 0.032, both seeds above both control seeds; E007 refuted) and
  is carried forward; 8x512, 120 epochs and 5x1024 are refuted (-0.36448, -0.01770, -0.01865). Every arm that
  trained peaks at 0.87051-0.87237 at epochs 11-29 and then overfits; both 8x512 runs collapsed to a constant
  output, so E008 measured the collapse, not depth. Opened I002 (overfitting, high; metric val BCE at the final
  weights, under the conditions in its Symptom) and I003 (the collapse, medium), to be worked in that order. Rigor
  review: accept with caveats. Two seeds per arm, below the 3-seed minimum for a claim. The learning-rate ranking
  reflects the loss after the peak at a 40-epoch budget (the peaks do not differ); the bracket is open above 4e-3
  and is re-bracketed after a regularizer is chosen. E009 and E010 hold only for the unregularized recipe, the
  width result only at lr 1e-3. The comparison with the DN is recipe-level, at about 1/6 of its training FLOPs and
  1/40 of its wall clock, with optimizer, batch, width, activation, initialization and L2 all different. Report:
  `reports/E006-modern-mlp-baseline-5x512-silu-adamw-cos/`.
- 2026-12-14: I002 steps 2 and 3. The literature search (10 new cards, 7 re-read) ranked stronger decoupled weight
  decay first, then symmetry copies, dropout and cut-out; the EMA becomes a readout, residual blocks go to I003,
  SGD, SAM and mixup are set aside (report section 2; three reference checks with 14, 7 and 2 findings, fixed in the
  report, the issue and the cards; the last PASS). Screen E011-E018 opened before any run: control E007's lr 4e-3
  arm with EMAs of 1 and 5 epochs, decay 1e-3 / 1e-2 / 2e-2 (the third added at design time to reach the upper end
  of the normalized rule), dropout 0.1 / 0.2, symmetry copies, cut-out; rule in E011 (BCE drop over twice the
  control's seed SD, all 3 seed pairs, AUC no lower than control minus one SD). Config-only arms in q008, runnable
  from the current code; code arms in q009, held as a patch because q007's seeds launch from `src/`. The symmetry
  gate passed (largest KS 0.0038 against 0.005); each angle column uses its own measured half-range, amended in E017
  before any run.
- 2026-12-14: The user approved the leak fix and the augmentation code (commits bce94da and 6118f60, branch
  `i002-screen-leak-fix`); all 128 tests pass and no run id of q007 or q008 changed. q007 was stopped at 08:27 CST
  in seed 2 (19 epochs, 20 min after seed 1 completed at epoch 903) so that q008 and q009 run alone first, about
  8.9 h; seeds 2-5 then resume with the leak fix, which leaves training bit-identical. Measured on the GPU before
  q009: cut-out adds 1.1-1.2 ms per step of 1,024 rows (q009 2.4 h instead of 2.1 h); symmetry copies cost nothing
  measurable.
- 2026-12-14: I002 step 4. The screen's pre-registered readout decided E011-E018: decay 2e-2 (E014) passes with the
  largest gain (val BCE -0.0339, val AUC +0.0124, all 3 seed pairs), decay 1e-2, symmetry copies and cut-out pass,
  decay 1e-3 is inconclusive, and both dropout arms collapsed to a constant output (moved to I003 as evidence, not
  read as a test of dropout). Rigor review: accept with caveats (one shared 3-seed control for 7 arms; only E014
  near p = 0.05 on the issue metric after Holm; "removes the decline" not supported; no unmeasured combination as a
  final model). Following E011 and E014 as registered, the final model waits for E019 (E014 at 120 epochs); E020
  and E021 were opened before their runs to bracket the decay and test the combination with symmetry copies.
  Cut-out is not carried on (72% of its BCE gain is calibration). Opened I004 for labmind's best-epoch reading.
- 2026-12-15: I002 step 4, confirmation (q010). The registered readout and the analyst's independent recomputation
  agree: E019 (decay 2e-2, 120 epochs) inconclusive on removal against delay (final minus lowest val BCE +0.00396,
  peak minus final val AUC +0.00065, three-seed means); E020 (decay 4e-2) refuted (+0.01504 val BCE against E014,
  after repeated collapses, now I003's third trigger); E021 (symmetry copies on decay 2e-2) refuted, no gain detected
  (+0.00070, Welch p 0.85). By E019's registered rule the final configuration is E019 (val BCE 0.42072, val AUC
  0.88875, against E014's 0.42623 and 0.88374). Rigor review: accept with caveats (paired t p 0.048 for the AUC gain
  and 0.12 for BCE, descriptive after two rounds of selection on seeds 1-3; three times E014's training time; no
  claim against the DN). A post hoc reading of the logged 1-epoch EMA shows that the decline sets in late in the
  anneal and is not removed (best at epochs 85-88, val AUC 0.89351 ± 0.00196, then 0.0042-0.0054 lower by epoch
  120); the live weights' rule missed it because their own improvement, as their iterate noise shrank, offset it.
  The user decided: the final model E022 keeps the 1-epoch EMA at its best validation AUC if, on fresh seeds, it
  beats the final weights by a registered margin, and this validation-selected weight average counts as the final
  model for comparisons with the paper under objective 2, with its checkpoint policy stated in every comparison;
  q007 is stopped once more so that q011 runs alone first. New lesson `read-annealed-adamw-decline-on-a-weight-ema`
  (hypothesis).
- 2026-12-15: I002 step 5. E022 registered after the rigor review's ten required changes: rule 3 read on the 1-epoch
  EMA, with E019's live-weights rule kept as a secondary result; rule 4 for the checkpoint (the EMA at its best val
  AUC if it beats the final weights by at least 0.001 in every seed and 0.002 on the mean); two test branches whose
  reasons name the checkpoint; the objective-2 rule (above 0.893 with p < 0.05, above E004 by Welch's t, and the
  rigor review); the checkpoint and compute disclosures printed verbatim by the readout. The switch
  `runtime.ema_keep_best` (commit ded6c91) keeps each EMA at its best readout and leaves training bit-identical in
  the CPU tests; an MPS check runs before q011, and a `last.pt` written by the old code resumes bit-identically
  under the new one, which q007's seed 2 relies on. Setup commit bb8b611 (config, queue q011, readout with a
  62-check selftest). E004's Setup records the flags its readout will raise if E022's test look comes first. Report
  section 5 passed the reference check.
- 2026-12-15: I002 step 6. q011 (E022) finished; MPS check passed. The registered validation readout decided: rule 1
  supported (final-weights val BCE 0.42154 ± 0.00154 against the control's 0.46016), rule 2 "120 epochs confirmed"
  (−0.00470 against E014, Welch p 0.0013), rule 3 delay on the EMA, rule 4 keeps the 1-epoch EMA at its best val AUC
  (+0.00364 over the final weights); I002 mitigated. Seed 7 collapsed transiently (I003, fourth case; dead units held
  by biases below −10 that the decay does not reach). Rigor review: accept with caveats. With the user's approval
  the validation part was committed (e99632f) and the registered test evaluation of `ema1_best` ran once: test AUC
  0.89171 ± 0.00182. Its registered comparisons with E003's DN, Table 1 and Suppl. Table 3 are stated with the
  registered disclosures in E022's Analysis (rigor review of the test claims: accept, with that wording; "no
  measurable optimism" rejected for a bound of about 0.0006); objective 2 is not claimed.
  New lesson `modern-adamw-mlp-on-full-higgs-memorizes-late-in-the-cosine` (supported);
  `read-annealed-adamw-decline-on-a-weight-ema` moved to supported. Next: I003.
- 2026-12-15: I003's fix screen (step 3) set up and committed on branch i003-fix-study: E023-E027, queue q012 (34
  runs, about 19.3 h alone on the GPU). E023's rule 2 (whether update clipping, a larger ε and gradient clipping are
  screened next) was revised before any run to the resolution of single steps, after a smoke run showed the first
  version could not be met. The user paused q007 (E004) for q012, which resumes q007 when it finishes: I003's results
  come first, E004's about 19 h later than planned.
- 2026-12-16: I003 step 4. q012 finished; by the registered readout E023's replays equal their originals (rule 1),
  so the existing runs are the controls, and no replayed collapse had an update-RMS spike 1-8 steps before its onset
  (rule 2), so update clipping, a larger ε and gradient clipping stay set aside (untested, not refuted: the RMS spikes
  on the step of the loss spike). LayerNorm (E024) and BatchNorm (E025) supported, β2 0.95 (E026) inconclusive,
  LayerNorm with shortcuts at depth 8 (E027) supported; the registered tie-break chose BatchNorm (bed-D val AUC 0.88671
  against 0.88418). Rigor review: accept with caveats (40 epochs only; bed D measures cost, not prevention; the
  mechanism is not measured; E022 s7's rule-2 onset is not its collapse, which does not change the verdict). I003 set
  to mitigated. Found in the analysis: the EMA readouts of BatchNorm networks use the live network's statistics and are
  wrong (5-epoch EMA 0.689-0.793 logged, 0.893-0.897 recomputed); under weight decay many normalized units are
  switched off by a gain near 0; BatchNorm's val AUC declines late in the anneal (bed D from epoch 30).
- 2026-12-16: I003 step 5 registered before any run. E028: I002's final configuration with BatchNorm, seeds 4-8 (paired
  with E022), 120 epochs, the 1-epoch EMA with BatchNorm statistics re-estimated kept at its best val AUC; rule 1 no
  seed fails (I003's definition), rule 2 the kept checkpoint's mean val AUC at least 0.88959 (E022's mean minus one
  seed SD), rule 3 the checkpoint (E022's rule 4); one pre-registered test evaluation. Weight decay stays 2e-2 to
  isolate the fix; E029 tests 4e-2 with BatchNorm against E028 on validation, after the screen's unregistered
  observation of +0.0050 at 40 epochs.
- 2026-12-17: q013 analyzed (E028, E029). E028's registered rules pass on validation, so I003 is resolved for its final
  configuration (5x512, BatchNorm, weight decay 2e-2, 120 epochs); rigor review accept with caveats. Before the test
  look (amendments committed in 15ff745): E028 carries objective 2; E029, 0.00020 higher on validation, gets no test
  evaluation (any later one would be registered first and be descriptive; the user asked about one and can still
  choose it); the evaluation noise of a five-seed mean (about 0.0004)
  is stated beside the p-values. E028's registered test evaluation ran once (19 test accesses): 0.89905 ± 0.00016,
  above E022 and above 0.893 by the registered wording; rigor review of the test claims accept with caveats (the
  comparison with E022 holds at the kept checkpoints; 0.893 has no spread; a larger network at about half E003's
  training arithmetic). I006 opened for the late memorization of the BatchNorm
  network, recorded apart from I002, whose configuration and verdict stand.
- 2026-12-17: I005 resolved. E030 (registered before its readout) supports the fix: the 30 EMA checkpoints of q013's
  BatchNorm runs not covered by I003's post hoc check read within 4.43e-05 val AUC of their readouts with statistics
  re-estimated on two independent draws (threshold 1e-4); the old code's readouts of the same end-of-run checkpoints
  were 0.00095-0.21133 off. Rigor review: accept with caveats (scope, near-ties, about 1e-5 of selection optimism,
  live readouts still on running statistics: Open questions 7). The re-estimation is now mandatory: `higgs.train`
  refuses a BatchNorm network with EMAs without `runtime.ema_bn_reestimate_rows` (null only to reproduce q012), and
  `higgs.evaluate` flags EMA checkpoints read with live statistics.
- 2026-12-17: Research on objective 2's transfer hypotheses (14 new cards: object models from collider physics,
  methods from large tabular data). E031 (rule written before the readout; rigor review accept with caveats) found a
  large gain from averaging E028's seeds on validation: 0.90116 (DeLong SE 0.00042) against 0.89878 (seed SD
  0.00013) for one seed. By its rule, distillation (E032) comes first among the ensemble-type methods, TabM after it.
  Decided after the result: Next up 2 is reordered by expected gain per hour (E033 first, then E032, TabM, E034), and
  new architectures face a compute bar: a candidate whose training takes c times E028's per seed (wall-clock on this
  machine) is adopted only if its val AUC at its own validation-selected checkpoint beats the c-seed E028 ensemble at
  ema1_best (0.90026, 0.90076, 0.90101, 0.90116 for c = 2-5, interpolated linearly from 0.89878 at c = 1), with its
  inference cost reported beside it. Models that compute physics quantities wait for the user's decision (Open
  questions 8). I005 done: report finished, reference
  check PASS.
- 2026-12-18: q014 analyzed (I006 step 4). The control is informative and E036-E039 are refuted by their registered
  rules (readout reproduced independently by the analyst and by the rigor review; review accept with caveats: the 8e-2
  arms' kept-EMA shortfall is not significant, their small drops are nearly automatic with 0.34% of the learning-rate
  integral left after the peak, and the hidden decay "moves" rather than "sets" the onset). Decided: close I006 as
  wontfix rather than run a second literature round or a registered 120-epoch confirmation of decay 4e-2 (about 6 h,
  whose peak also moved later in E029). The remaining candidates were conditional on outcomes that did not occur or
  act only on the logit scale. Accepted costs: the final weights end 0.0177 below the kept EMA, about 40% of the
  120-epoch schedule follows the EMA-1 peak, and the model depends on validation-selected EMA readouts; E031's
  ensemble is a post hoc diagnostic, not a mitigation. Post hoc, the EMA-1 peaks where the running training BCE
  reaches about the run's best validation BCE in all 15 screen runs (within 0.0045); at 120 epochs the tie is looser
  (E028 and E029 peak 3-11 epochs before it, E022 1-7 after). Rule design: guard decline rules with the share of the
  learning-rate integral left after the peak, not a fixed count of final epochs.
- 2026-12-18: The user ruled that models computing physics quantities from the inputs are allowed (Open questions 8;
  TASK.md updated) and asked to move on to E031-E034 and TabM. Records E040 (TabM, k = 4) and E041 (E034 with ParT's
  pair features) were written before any code, each with a 40-epoch rule against E035 and the compute bar of
  2026-12-17 for adoption. Order by expected gain per hour: E033 (CPU, minutes), E032 (q015, about 5 h), then E040 and
  E034's learning-rate check, then the E034 and E041 screens. E031's ensemble as a model waits for E033 and E032, so
  that a single registered test evaluation covers the final model chosen on validation.
- 2026-12-18: E033 completed (validation only): the eight-copy mean of E028 gains +0.00094 ± 0.00009 (rule 1,
  supported; rigor review accept with caveats, fixes 7-14 applied; report
  `reports/E033-eight-copy-symmetry-averaging-of-e028-at/`). Issue I007 opened from its duplicate check and taken to
  step 2. From now on every validation comparison is read on all rows and on the rows without a training twin
  (`auc_nodup`), and a final model's registration fixes in advance which test slice its readout uses. E029 leads E028
  on validation by +0.00020 [+0.00007, +0.00034] (paired t over seeds, p 0.013) and +0.00027 [+0.00015, +0.00038]
  without the twins (p 0.003; I007 section d), which bears on the final-model choice. TabM (E040) decays its four
  output rows like E035's output matrix (setup amended before any run). E041 waits for a check of its η scales against
  a given mass. q015 and q016 were handed to the user as one command (about 8.2 h, then q007).
- 2026-12-18: E041's η scales checked before any run (`analysis/e041_eta_scale_check.py`, training rows 0-1M). The UCI
  columns put the jets' |η| edge at 3.0, not 2.5: with η = x·3.0/max|x| the massless mass of the known b-jet pair
  equals m_bb up to one constant per pair (IQR of the log ratio 0.0002-0.0003 in all six pair classes, 0.058-0.100 at
  2.5), and the lepton-jet isolation floor at ΔR 0.4 holds exactly (0-3 per million below it, 2,183-2,655 with the
  jets at 2.5). The lepton's scale (edge 2.5) is right. The fit also gives the jets' pT units in one unit (0.86241,
  0.62746, 0.44982, 0.32459 of the mass unit; one shared threshold, 0.1186-0.1195). E041's module is corrected before
  its screen; E034 does not use these constants, so q016 is unaffected; the jets are in pT order in 31.8% of events,
  so E034's slot embeddings stand. I007 step 2 finished (reference-checker PASS after three rounds); step 3 opened
  E042-E044 and went to the ml-engineer (q017).
- 2026-12-18: `higgs.objformer` takes the measured units, before any run (E041 Setup, amendment): per-column η edges
  (jets 3.0, lepton 2.5), the jets' pT in m_bb's unit (`PT_UNIT`) and new standardization constants;
  `analysis/e041_pair_units.py` reproduces every constant (exit 0). The pairs with the lepton or the missing energy
  still carry a constant of their own on the log scale, since those two objects' pT units are not known. E034's
  network is bit-identical under the former and the corrected module (initial weights, weights after five AdamW steps
  and logits, on the CPU), and `tests/test_objformer.py` pins it, so q016 is unaffected. Tests: 1034 passed, 13
  skipped. q017 was checked (tests, dry run of six runs, about 3.1 h) and handed to the user with q015 and q016 as one
  command, about 11.3 h before q007 resumes; I007's report section 3 holds the screen's design.
- 2026-12-19: The user dropped I007 to focus on raising the val AUC: the issue is closed as wontfix and E042-E044 are
  abandoned. q017 had run (2026-12-19, six runs); its runs are left unanalyzed. Validation comparisons go back to the AUC
  on all rows, and the final model's registration no longer covers the test split's twins. What I007 measured stays on
  record (issue; report sections 1-3): 22,837 validation rows (4.57%) have a training twin, worth 0.00067 of E028's
  val AUC.
- 2026-12-19: q015 and q016 analyzed (CPU readouts of the kept 1-epoch EMAs; validation and training rows only, no test
  access). E032 supported (rule 1): one distilled 5x512 network reads 0.900304 ± 0.000027, +0.00152 over E028 and 64%
  of E031's gain, with no late decline; by its rule the student becomes the final-model candidate, and the choice
  waits for E034's screen. E040 refuted under its sequential rule (0.87993 against 0.89808): seeds 2-3 not run, TabM
  leaves Next up; no code defect, the first-layer adapters switched off the azimuthal angles in every member (I008
  opened; its study is the user's to order). E034's check selected lr 2e-3 (4e-3 led by 0.000097, below 0.0003) and met
  the time condition (166 s per epoch); E041 takes the same rate; the screens are q018. The 2e-3 check reads 0.90255,
  +0.00139 ± 0.00014 over E031 (paired DeLong, one seed, no seed variance), and its readout, batch independence,
  inputs and splits were checked; its gain over E031 lies at high masses and with two b-tags and is near zero in the
  low-energy events where E031's own gain is largest (the two patterns are uncorrelated over 104 slices, r 0.00), and
  exploratory mixtures with E031's mean read 0.9042-0.9049.
  Order for the highest val AUC: q018, then a cross-architecture ensemble with its rule written first, then the final
  model and its registered test evaluation. Lessons: `distil-a-seed-ensemble-into-one-network-for-two-thirds-of-its-gain`
  (new, supported), `tabm-below-its-mlp-control-check-the-first-adapters-per-column` (new, troubleshooting),
  `batchnorm-mlp-memorizes-late-decay-moves-the-onset-keep-the-ema` (E032: no decline with soft targets).
- 2026-12-19: Rigor review of the q015/q016 analysis: accept with caveats on all four claims (E032, the transformer
  lead, E040, the exploratory mixtures); its fixes are in the E032, E034 and E040 records, I008, the TabM lesson and
  this agenda. Corrections to the entry above: E032's student is level with a two-seed E028 ensemble (each student
  minus each of the ten two-seed means, -0.00010 to +0.00019, SE 0.00006), not above it; E040 found no implementation
  defect (the entry above says "no code defect") and refutes TabM as specified only; two TabM members whose angle
  signs started consistent (all +1, all -1) closed the angles as well, so I008's causes are re-ranked (BatchNorm and
  the gate's step first) and its title states co-occurrence, not cause; the transformer check is a lead, not a result;
  the exploratory mixtures were 14, and they motivate a registered ensemble without being any model's performance.
  Registered after q018 started (08:31 CST) and before any of its results was read (the one q018 number seen: seed 1's
  live val AUC after epoch 1, 0.8546, which `labmind status` displayed): amendments to E034 and E041 (E031 read beside
  rule 1 with no decision attached, the compute bar at the measured c, adoption without the 120-epoch run, E034's
  seeds 2-3 reported apart) and E045, the final model's selection among T, E031, ½T + ½E031 and that mixture over
  E033's eight copies, with one registered test evaluation of the chosen model only. E032's and E040's reports passed
  the reference check after two rounds (the Fakoor card's BibTeX rewritten as NeurIPS 2020; the TabM card's year and
  venue 2025, ICLR 2025; the Revisiting card's venue NeurIPS 2021; E040 cites arxiv:2106.11959 for Higgs Small being a
  HIGGS subset).
- 2026-12-19 (09:29 CST): At the user's request, q018's E034 seed 1 was read through epoch 10, to explain why it reads
  below E034's 10-epoch check at the same epoch (`analysis/q018_e034_s1_vs_check.py`, which reads no later epoch and
  no other q018 run). Before the read, at 09:28:52 CST, the registration files' sha256 were recorded, and the files
  were not changed after it: E045 584dd0a89e924b87153fafaefad9059f104fa6409a7b5a990dc33951c70a447c, E034
  938e3ea615db0a627454da0c813533d7a8f65555d882d33b95fb04afff955c70, E041
  2443dd5b36ca01e5c8e1d3d5b77f50cd34a492dc97af3a18de84071c73facfe7. Nothing changed between the runs but the
  schedule's length: both launched from commit 3f3e5ff with no change under src/, with the same packages and data, and
  the resolved configs differ only in `train.max_epochs` and `min_epochs` (10, 40) and the experiment name; the one
  edit to `configs/modern/e034_objformer.yaml` filled the rate placeholder with the check's 2.0e-3. Epoch 1 is
  bit-identical (training losses at every logged step, val loss, val AUC 0.854553, the EMA AUCs, all 21 weight norms).
  From epoch 2 the 40-epoch cosine keeps the learning rate high (0.00175, 87.5% of the peak, at the end of epoch 10,
  against the check's 0.00001), and the gap grows with it: at epoch 10 the live weights read 0.89088 against 0.90265
  and the 1-epoch EMA 0.90014 against 0.90255. Equal epochs of schedules of different length are not comparable; the
  screen is read at epoch 40, as registered. Disclosure for E034's screen and E045: these values of seed 1 were seen
  before the registration was committed, after it was written.
- 2026-12-19: E045's readout, `analysis/final_ensemble_readout.py` with `tests/test_final_ensemble_readout.py`,
  written by the ml-engineer without reading q018: self-test PASS (138 checks on fake numbers); on the real E028 and
  E035 runs its validation path reproduces E031 (0.901158), E028's mean network (0.898784) and E035's mean (0.896677)
  and opens no q018 or test file; the compute bars at c 1.22 and 1.56 read 0.899106 and 0.899609; full suite 1072
  passed, 13 skipped. Its docstring lists 16 readings of E045's wording, none depending on q018's values: among them,
  the clause on seeds that do not finish applies whichever variants qualify; the jackknife SE on test uses delete-one
  mixtures whose AUCs are not kept; E028's stored validation files, which differ from CPU readouts by at most 2.4e-9
  in AUC, are used as they are. The eight-copy scores are cached in `runs/_e045_sym8/`, which labmind skips
  (`iter_run_dirs` ignores folders starting with "_").
- 2026-12-19 (14:30 CST): The user closed I008 without a study (wontfix; the reason is in the issue), set a target of
  test AUC 0.95 with the highest AUC possible as the only priority, and asked for strategies from fields outside
  physics whose problems resemble ours. Our assessment, given to the user: E028's test AUC is 0.89905; the best
  validation readings are E034's one-seed check at 0.90255 and exploratory transformer-and-MLP mixtures at
  0.9042-0.9049 (E034, Analysis); 0.95 lies 0.045 above the best of these, about seven times the 0.0061 that ensembles
  and the transformer added over E028 on validation; the searches of 2026-12-13 and 2026-12-17 found no published
  result on the full data above 0.893. The target is recorded in TASK.md and the Objective; selection stays on
  validation, with one registered test evaluation per final model. Two literature searches started: AUC-scored
  large-sample classification outside physics (click-through-rate prediction, credit and fraud scoring, Kaggle and
  AutoML practice, AUC losses, tabular foundation models) with the attainable AUC on HIGGS and how other fields
  measure a dataset's ceiling; and set models and transformer training recipes from outside physics (point clouds,
  molecules, multi-agent motion, vision and language), with distillation into a transformer. Their candidates go to
  Next up when they return.
- 2026-12-19 (15:50 CST): The research of 2026-12-19 returned: two literature-scout searches, 39 new cards, all
  VERIFIED by `labmind lit verify`, the numbers used spot-checked at their locations. No published estimate of HIGGS's
  attainable AUC or Bayes error; no credible full-data result above 0.893 (the 0.94 in arxiv:1610.00790 is stated
  without a split, run count or table); Bayes-error estimators need soft labels or bound the 0-1 error; the learning
  curve is the cheapest credible measurement of the headroom. Opened before any run: E046 (lepton frame for the
  transformer), E047 (learning curve) and E048 (cross-fitted mixture); the rest is in Next up 5 with reasons.
  Diagnostic, information only (`analysis/e034_check_symmetry_copies.py`, CPU, the 10-epoch check, no q018 file): the
  E034 check's eight-copy average reads 0.903160 against 0.902552 as given (+0.000608, paired DeLong SE 0.000036), so
  the transformer is not invariant; the run also showed that E045's eight-copy code reproduces a transformer's stored
  readout exactly (difference 0). q007 (E004: seed 4 interrupted at epoch 709, seed 5 not started, about 16-18 h left)
  serves only objective 2's comparison with the paper; whether it yields the GPU to q019 (E047, prepared by the
  ml-engineer) is the user's decision. Code changes (E046, `--symmetry-copies`) wait until q018 has finished, because
  each q018 run imports `src/` when it starts.
- 2026-12-19 (16:50 CST): E047 amended before any run (rule and setup at 16:15, after the ml-engineer's review of the
  data path): AdamW's decay acts per step, so with 40 fixed epochs it would be far weaker at small n (timescale 41
  epochs at 312,500 rows against 1.3 at 10M for the MLP); the primary arms scale the weight decay by 10M/n, which
  keeps the timescale in epochs constant (arxiv:2405.13698, l.294), and E035's unscaled decay is a secondary MLP arm.
  The metric is the AUC on the 477,163 validation rows without a training twin (the first n rows hold fewer of the
  twins), and every size logs its training loss (`runtime.log_every_steps: 100`, not part of the run id). Analysis
  choices fixed in the record. Queue q019 (15 runs, about 3.6 h alone) and the readout
  `analysis/e047_learning_curve.py` (self-test 54 checks) by the ml-engineer; 688 tests passed here (E047 and
  configs), the full suite 1257 passed and 13 skipped in the ml-engineer's run; `tests/test_configs.py` gained only
  the 13 configs' registry lines; no change in `src/`. Not started: it runs after q018 if the user pauses q007.
- 2026-12-19 (22:50 CST): Correction from the rigor review of q018 and E045's selection (finding 3), recorded before
  E045's test look. The 09:28:52 checksums pin the three records only, not `analysis/final_ensemble_readout.py`, whose
  last change is at 10:10:41 CST (file time), after E034 seed 1's first ten epochs were read at 09:29-09:30 (entry of
  09:29). The script's docstring ("fixed here before any q018 result was read") and the message of commit 6345e0a
  ("committed before any q018 result is read") overstate it: the records' rules were fixed before any q018 result but
  seed 1's epoch-1 AUC; the script before any result but E034 seed 1's first ten epochs (its state at 09:28 rests on
  the file time only); and the commit came at 21:59, after q018 ended at 20:14 and before any of its results beyond
  those was read. The selection depends on none of the script's readings: C1 is both the highest and the cheapest
  candidate (finding 2). E045's record and report carry this correction after the test look.
- 2026-12-19 (23:00 CST): q018 analyzed after the registration commit 6345e0a (the user's approval at about 21:56).
  Both screens' rule 1 holds on the kept EMA-1 val AUC over three seeds: E034 0.906720 ± 0.000310 (+0.010042 over E035)
  and E041 0.908984 ± 0.000183 (+0.012307); both are above the compute bar (c 1.2333 and 1.3629, bars 0.899125 and
  0.899317), so both may enter a final model without the 120-epoch run; E041 - E034 = +0.002264 (paired SE 0.000177), so
  E045's variant is E041. E045's selection (committed in 8175bf0 before its test look): T, the mean of E041's three
  seeds, 0.910938, both the highest and the cheapest candidate; 1/2 T + 1/2 E031 0.908884, which refutes E045's
  hypothesis (-0.002054, paired SE 0.000073); M8 0.908927; E031 0.901158. The registered test evaluation, once: 0.911091
  (DeLong SE 0.000393, jackknife SE 0.000188), +0.011890 to +0.012284 above each of E028's networks and +0.018091 above
  0.893, at higher compute; three ledger entries (22 in all). Rigor reviews before and after the test look: accept with
  caveats (E045, Analysis), and the provenance correction of 22:50. Diagnosis (experiment-analyst): E034 does not
  overfit within 40 epochs; E041's live val BCE turns up after epoch 36, with a growth of the training-validation gap a
  tenth of the BatchNorm MLP's, and nothing is lost at the kept EMA-1, so no issue was opened; both transformers beat
  E031 in all 152 validation slices, most where the high-level masses fit the event worst. `higgs.evaluate
  --symmetry-copies 8` written and tested in a worktree, not merged (Next up 1b). Next up re-ranked (item 1).
- 2026-12-20 (00:30 CST): q019 finished at 00:04 CST (15 runs, 3.79 h alone) and E047 was read with its committed
  readout (`analysis/e047_learning_curve.py`, unchanged since 6345e0a) after CPU readouts of every run's kept EMA-1; no
  run kept its EMA-1 at its last epoch, so no rerun. Twin-free val AUC gain from 5M to 10M rows: MLP +0.00923 (SE
  0.00107), transformer +0.00354 (SE 0.00033), both above rule 4's 0.002. MLP: not identified (rule 5; no floor, a local
  exponent of 0.12-0.13 over the last three doublings; 0.95 at 299 to 2,141 times the rows under the fit without a
  floor). Transformer: as measured (rule 6; its fit levels off at 0.914, interval 0.911 to 0.921 from resamples with at
  least three sizes, with one seed per size below 10M). Hypothesis refuted: rows still help, the data set has no more,
  and neither recipe comes near 0.95 with the rows HIGGS holds. The transformer's lead over the MLP falls from +0.02638
  at 1.25M rows to +0.01041 at 10M, and its one seed at 2.5M (0.89824) is above the MLP's three at 10M (0.89600; by
  0.00209 to 0.00234 per MLP seed, paired DeLong SE 0.00019, its own seed noise unmeasured); scaling the decay with 1/n
  beat the unscaled decay at every size (secondary arm, one seed). Anomaly: the MLP's two seeds at 5M differ by 0.0032
  (SD 0.00227 against 0.00013 at 10M), parting in the optimization between epochs 12 and 18. Rigor review: accept with
  caveats; it rejected two sentences as worded ("neither recipe reaches 0.95", wrong for the MLP, whose fits reach it at
  about 45 to 713 times the rows; and a follow-up about `configs/screen/`, which E047 did not run), found the
  transformer's floor fragile to its unmeasured seed noise, and noted that the record was committed (6345e0a, 21:59 CST)
  after six of the runs had finished, with its rule, readout, queue and configs written before the first (E047,
  Results). Next up re-ranked (item 1): T8, then a second transformer seed at 2.5M and 5M rows (1.7 h) before a capacity
  test. Report `reports/E047-validation-auc-against-the-number-of-tra/README.md`: reference check PASS after nine fixes
  (Siegel's venue added to the card, IEEE Big Data 2016; an Ardalani line; the split's row ranges credited to the
  released code; Kim's loss without a unit and with its seed spread; Hestness's fixed-size curves; Ardalani's exponents
  on a Pareto frontier over model sizes; two wordings; Ishida's card year).
- 2026-12-20 (07:28 CST): The user merged `q018-registration-and-analysis` into main (01d810d) and approved adding
  `higgs.evaluate --symmetry-copies 8` with two lines of E045's self-test, committed on branch `symmetry-copies-option`
  (E045, Analysis). It went in while q007's seed 5 trains: that run loaded `higgs.evaluate` at its start, and q007 has
  no later entry. The commit was made in the engineer's worktree (`.claude/worktrees/agent-a488e6683292021af`), so the
  project folder stayed untouched until the user's merge. Checks on the CPU: the option's 31 tests; E045's self-test,
  138 checks (two fail without the change); the full suite, 1286 passed and 16 skipped (13 GPU checks; 3 that need the
  real data or E001's runs, which the worktree lacks).
- 2026-12-20 (about 08:07 CST): Next batch planned (/next) while q007's seed 5 trains (epoch 368 at 07:43 CST; main at
  2a024f0, the user's merge of `symmetry-copies-option` confirmed). Decided: E049 (registered before any config or run)
  tests E041's capacity at the full rows: seed 1 at ParT's width (128, 8 heads; 801,929 parameters) and at ParT's depth
  (8 blocks; 406,533), on E041's recipe unchanged (lr 2e-3, not re-tuned, so that the size is the only change);
  E050 adds E041's seeds 4 and 5 for T5. Both in q020 after q007, about 12.4-13.4 h alone. Costs measured that morning
  on MPS while q007 trained (`analysis/e049_size_benchmark.py`, `analysis/e049_concurrency_benchmark.py`): step time
  2.31 and 1.89 times E041's (4.32 for both dimensions together); two runs sharing the GPU gave 1.02-1.05 times one
  run's throughput at these sizes (1.17 at E041's), so q020 is not split. E049's stage-1 threshold (+0.0006 over
  0.908984, about three SE of one seed against E041's three) is also about the gain at which an arm's three-seed
  ensemble would match E041's at equal training time under the fit AUC(k) = A - B/k (A 0.911915, B 0.002931, from E041's
  one- and three-seed values); E049's rule 3 replaces, for a resized E041, the E028-based compute bar of 2026-12-17 with
  that equal-time ensemble comparison, the 2026-12-17 form reported beside it. Changed from the ranking of 00:30: the
  capacity test runs on E041 at 10M rows only (E041 carries the final model, and HIGGS has no rows beyond 10M to use a
  floor that moves with the width); the second transformer seeds at 2.5M and 5M rows move to item 1f; T8 joins the next
  final model's candidates instead of a registration and test look of its own, because E045's C4 showed the eight
  copies adding +0.000043 to its mixture. I009 opened (iCloud conflict copies; step 2 running); its candidate fix,
  moving `runs/` and `data/` out of the synced tree between q007 and q020, is the user's decision.
- 2026-12-20 (about 08:10 CST): The user closed I009 without a study, to move on to the next experiments (wontfix; the
  literature step was stopped before any card was read, and the unread card it had started was removed). No folder is
  moved; the two checks above stay (E049 and E050's readout; E004's seed 5 before its test look).
- 2026-12-20 (08:13 CST): The user removed the rule that a queue should fit in one night (about 8 h): queues may run
  longer (TASK.md, Constraints). q020 stays whole, about 12.4-13.4 h after q007.
- 2026-12-20 (08:43 CST): Correction before any commit, from the ml-engineer's report: the times first written into
  E049's and E050's registrations (08:40-09:30 CST) and into this morning's entries (09:40, 09:55, 10:05) ran ahead of
  the clock. Corrected from the clock and the files' times: the benchmarks ran at about 07:46 and 07:50-07:53, both
  records were written between about 07:53 and 08:00 (their configs were created at 08:06), and the entries date from
  about 08:07, 08:10 and 08:13. The order of registration before configs and runs is unchanged. Both records also gained
  amendments before any run (E050 if a seed fails; E049's seconds and seeds; the checks on E041's seeds 1-3). q020 was
  verified: dry run of four jobs (about 12 h 54 min), 638 tests of the changed files passed (3 MPS checks skipped), the
  ml-engineer's full suite 1345 passed and 13 skipped, and the MPS check passed beside q007 (5 tests, 52 s).
- 2026-12-21 (about 07:00-07:50 CST): q007 and q020 analyzed, validation only. E004: "Depth helps on validation",
  +0.00620 (95% CI [+0.00387, +0.00852], Welch p 0.00035) over E003; rigor review accept with caveats (the slices and
  cross pairs restate breadth, not replication; the resume evidence; seed 3's uncommitted code, equal to 2bd3a17; the
  literal test reason), fixes applied; the depth lesson stays supported, since the registered test look compares
  with 0.893 only. An MPS replay check of seeds 2 and 4 against seed 5 was registered at 07:47 CST, before it runs.
  E005: by its registered rule the prediction holds on all five seeds (pair (i) noisy, G/s 1.59-3.06; pair (ii)
  converged, G/s 0.022-0.049; s = 0.001336); the lesson waits for its rigor review. E049 stage 1: both arms lead
  (+0.002116 width, +0.001950 depth over 0.908984; one seed each), so stage 2 runs both, the width first by the rule's
  order; rigor review accept with caveats (the width's gain is the EMA's larger lead, about a quarter of the depth's a
  better live fit; the slices show breadth, not replication). E050 supported: T5 0.911383, +0.000446 over T (z 15.63);
  the fit's limit, 0.000592 above T5, is an extrapolation. I010 opened (the larger transformers overfit from epochs
  25-28); its study waits for the user and for stage 2. E049's and E050's generated READMEs print the test AUCs of
  E041's seeds 1-3 from E045's look (known since 2026-12-19); the next final model's registration states this.
- 2026-12-21 (about 08:00 CST): The user ended the DN6 work: E004 was trained as the paper describes, is not being
  optimized, gets no more GPU time, and is closed after its registered test evaluation (run on the CPU). The MPS
  replay check registered at 07:47 CST is not run; the agent writing its script was stopped before it wrote a file or
  used the GPU. E004's resume caveat (Anomaly 1) stays and is disclosed with its test result.
- 2026-12-21 (about 08:03 CST): E005's rigor review: accept with caveats. The lesson
  `late-checkpoint-weight-average-probes-sgd-noise-floor` is `validated`, narrowed in the same edit to the Baldi DN's
  SGD recipe (the momentum-ramp plateau against the learning-rate floor), with the registered rule as its How to
  apply; the converged side holds only while the true seed SD exceeds 0.656 times its five-seed estimate
  (`analysis/e005_posthoc_sensitivity.py`, post hoc). Not promoted to global memory (one network family, recipe and
  validation split).
- 2026-12-21 (08:10 CST): E004's registered test evaluation, on the CPU, after commit 60a889c (08:09:57 CST, with the
  user's approval): five-seed test AUC 0.88965 ± 0.00113; the registered rule reads "reproduced": within the
  pre-registered tolerance but significantly below the published single value (p = 0.0027, n = 5; the published value
  has no stated spread). The readout raised only the 14 flags the amendments predicted; 27 test accesses in the
  project. E004 is closed.
- 2026-12-21 (about 08:25-08:35 CST): Rigor review of E004's test readout: accept with caveats (no reading of the
  interval on subsets of seeds; evaluation noise beside the p-value, a margin of 1.30 seed SEs over 0.889; the MPS
  replay check reported as a deviation decided before the look; the command and devices recorded). Of objective 2:
  E045 cannot carry it (one ensemble of three seeds, no objective-2 rule registered); E028 can, by the rule registered
  with it before its test look. E028's registered readout, run again at 08:26 CST with E004's evaluation in the
  ledger, prints E028 - E004 +0.00940 (Welch p 3.86e-5) and "above 0.893 and above E004's test AUCs, both with
  p < 0.05"; with the review's acceptance objective 2 is met, in the review's wording (Objective 2; E028, Addendum).

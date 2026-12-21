---
type: lesson
id: late-checkpoint-weight-average-probes-sgd-noise-floor
title: 'Baldi DN under SGD: averaging two snapshots 20 epochs apart reads noisy on the
  momentum-ramp plateau and converged on the learning-rate floor, by a rule registered in advance'
kind: strategy
status: validated
scope: [higgs, baldi2014-dn-tanh-4-5x300, sgd-momentum-0.99, batch-100, per-step-exp-lr-decay-to-floor]
evidence:
- E001-reproduce-table-1-dn-complete-under-both
- run:baldi2014-dn-all-200/e5ba492053-s1
- run:baldi2014-dn-all-200/e5ba492053-s2
- E002-train-the-paper-protocol-dn-to-the-publi
- run:baldi2014-dn-all-published/21642f2c1e-s1
- run:baldi2014-dn-all-published/21642f2c1e-s2
- E003-final-model-paper-protocol-dn-trained-to
- run:baldi2014-dn-all-200/e5ba492053-s3
- run:baldi2014-dn-all-200/e5ba492053-s4
- run:baldi2014-dn-all-200/e5ba492053-s5
- run:baldi2014-dn-all-published/21642f2c1e-s3
- run:baldi2014-dn-all-published/21642f2c1e-s4
- run:baldi2014-dn-all-published/21642f2c1e-s5
- E019-weight-decay-2e-2-at-120-epochs-the-regi
- E022-final-model-of-i002-weight-decay-2e-2-at
- E004-6-layer-dn-5-hidden-layers-of-300-under
- E005-validate-the-late-checkpoint-weight-aver
- run:baldi2014-dn6-all-published/0e71ceec0f-s1
- run:baldi2014-dn6-all-published/0e71ceec0f-s2
- run:baldi2014-dn6-all-published/0e71ceec0f-s3
- run:baldi2014-dn6-all-published/0e71ceec0f-s4
- run:baldi2014-dn6-all-published/0e71ceec0f-s5
sources: ['arxiv:2310.07831', 'arxiv:1402.4735']
created: '2026-12-10'
updated: '2026-12-21'
---

## Lesson
On the Baldi et al. DN under its SGD recipe (tanh hidden layers of 300, batch 100, momentum rising to 0.99 over 200
epochs, learning rate decayed at every step to a floor of 1e-6, reached near epoch 541), average the weights of two
snapshots that no selection touched, 20 epochs apart, and score the average on validation. With G the gain of the
average over the better snapshot and s the SD over the seeds of the val AUC at the protocol checkpoint, the rule
registered before E004's runs reads a pair noisy if G >= 0.25 s and its paired DeLong z > 3, converged if
G < 0.05 s, and inconclusive otherwise. On E004's five seeds (five hidden layers of 300) it read epochs 180/200, on
the momentum-ramp plateau, noisy in all five (G 1.59-3.06 s, z 19.7-32.9) and the last pair before the 2014-rule
stop, on the floor, converged in all five (G 0.022-0.049 s), as predicted (E005). Read the size of G against s, not
its sign or its z: the average beat both snapshots in every pair measured, and z > 3 also held in three of the five
converged pairs. "Converged" means G < 0.05 s, not that the run has stopped improving (E004's val loss still fell on
the floor), and the probe does not size what annealing will return (on the 4-layer DN a +0.004 probe preceded a
+0.018 anneal).

## Status
`validated` on 2026-12-21, for the claim above only: E005's rule, registered on 2026-12-13 before E004's runs
existed, held on all five seeds (`analysis/e005_probe_validation.py`, SHA-256 0e8b7a58...f252a9; rigor review accept
with caveats). Not promoted to global memory: the validation covers one network family, one recipe and one
validation split. Its limits (E005, Analysis; `analysis/e005_posthoc_sensitivity.py`, post hoc):
- The converged side has little margin. The prediction holds only while the true seed SD exceeds 0.656 times the
  measured s (fiducial probability 0.054 that it does not); seed 5's pair read converged only for s above 0.985
  times the measured value; and one of 30 floor pairs read inconclusive (G 0.0539 s). A reading near 0.05 s does not
  separate converged from inconclusive reliably.
- E004's seed k draws the same minibatch order as E003's seed k, the runs the thresholds were chosen on; only the two
  ends of the schedule were tested; and s came from the same five finished runs, so the rule classified afterwards
  (E003's s, borrowed, gives the same readings).
- Before E005 (rigor review, 2026-12-12) the lesson was `supported` only: the one threshold registered on E001-E003
  (more than +0.001 and z > 3 at epoch 200 in every seed) failed in one of three seeds (+0.00091), which is why the
  rule reads G against a noise scale.

## When it applies (and when it does not)
- Applies to checkpoints of one continuous run, late in training, on a plateau. The weight average beat both
  checkpoints in all ten pairs measured, so no barrier separated them. It did not always match the average of the
  two checkpoints' predictions: weight minus prediction average at epoch 200 was −0.000019 (z −0.6), +0.000057
  (z 2.1), −0.000268 (z −9.7), +0.000041 (z 1.4) and −0.000739 (z −17.7) for seeds 1-5 (E001 had seen agreement to
  5e-5 in seeds 1-2). At the stop the two agreed to under 1e-6.
- The epoch-200 pairs used the val-selected `best.pt` and `last.pt`, 5-36 epochs apart, because the 200-epoch runs
  kept no other snapshots. The widest pair (seed 5, 36 epochs) gave the smallest gain, +0.00091, and the largest
  gap to the prediction average.
- Which pair is averaged changes the reading. Away from a plateau, mid-anneal snapshots that no selection touched
  (epochs 200 and 225) read +0.00023 (z 1.9) for seed 2, whose anneal later gained the most (+0.0189), against
  +0.0006 to +0.0026 for the other seeds.
- Does not apply across seeds or across restarts. Different seeds do not lie in one basin; average their
  predictions instead (`labmind ensemble`).
- If one of the checkpoints was selected on validation (`best`), the average carries part of that selection
  bias. Compare it with the selected endpoint or with the late-epoch mean, not with the non-selected endpoint,
  which the selection inflates. Better, average two non-selected snapshots (`runtime.keep_snapshots`).
- Other signs of the same state, seen in E001: a plateau while the effective step lr/(1−μ) stops falling;
  epoch-to-epoch val AUC noise on a fixed validation set; seeds whose mean predicted probability is offset from
  the base rate in opposite directions.
- Measured on the HIGGS tanh DN with four hidden layers of 300 (five seeds in each state: E001, E003 and the
  consolidation probe) and with five (E004's five seeds, E005), under the same SGD recipe. Outside the validated
  claim: other networks, optimizers or schedules, mid-anneal states (epochs 200-541 here), and a noise scale s taken
  from other runs. There a +0.004 probe preceded a +0.018 anneal: do not read the probe as an estimate of
  what annealing will give.
- The gain from annealing depends on the problem (none on DLRM in arxiv:2310.07831, Table `tab:classical`); the
  probe says the run is noise-limited, not how much a schedule change will return.
- Outside the validated claim: under AdamW, one observation (E019, 2026-12-15; 5x512 SiLU, weight decay 2e-2, 120-epoch cosine;
  `analysis/i002_confirm_diagnosis.py`, section 2): the logged 1-epoch weight EMA read 0.0056-0.0069 val AUC above
  the live weights at its best epochs (85-88 of 120), close to the DN's +0.0062 to +0.0075 at epochs 201-205.
  Unlike the DN's, the EMA's own val AUC then fell by 0.0042-0.0054 by epoch 120, so in mid-anneal the gap also
  held a loss still to come, not only iterate noise.

## Evidence
- E001, `analysis/e001_val_slices.py`, validation only. Averaging the weights of the best and final
  checkpoints:
  - run:baldi2014-dn-all-200/e5ba492053-s1 (epochs 181 and 200): val AUC 0.8682, against 0.8662 (best) and
    0.8631 (final);
  - run:baldi2014-dn-all-200/e5ba492053-s2 (epochs 195 and 200): val AUC 0.8709, against 0.8685 (best) and
    0.8669 (final).
  - Gains: +0.0020 and +0.0025 over the val-selected best, +0.0036 and +0.0041 over the mean of epochs 181-200
    (0.8647 and 0.8668); +0.0051 and +0.0041 over final, a comparison inflated by the selection of `best`. The DeLong SE of a
    paired difference here is about 0.0002.
- At epoch 200 the effective step was 0.092, rising from its minimum of 0.071 at epoch 172.
- Val AUC moved with sd 0.0009 from epoch to epoch over epochs 181-200.
- The mean predicted probability was 0.518 (s1) and 0.549 (s2), against 0.530 observed.
- E002 (2026-12-11; run:baldi2014-dn-all-published/21642f2c1e-s1 and -s2, the same seeds continued from epoch
  200 under the authors' 2014 stopping rule to epochs 893 / 885; `analysis/e002_curves.py`,
  `analysis/e002_val_slices.py`, validation only):
  - Annealing the effective step from 0.092 to its 1e-4 floor raised val AUC from 0.8631 / 0.8669 to
    0.8807 / 0.8857: +0.0176 / +0.0189 (paired DeLong z 76 / 79), 4-5 times the probe's +0.0036 / +0.0041.
  - A 1-epoch weight EMA logged during training was +0.0062 / +0.0070 above the live weights at epochs 201-205
    (step 0.086), +0.0010 / +0.0012 at epochs 351-400 (step 0.003) and +0.00005 at the floor (log-log slope on
    the step 0.58 / 0.59 over epochs 201-450). Step and epoch move together over epochs 201-541 (the step falls
    by e^-0.02 per epoch), so the slope cannot separate them; the observation that discriminates is that the gap
    stays flat once the step stops falling at the floor.
  - At the stop the 20-epoch EMA adds only +0.000050 / +0.000043: small, though still paired DeLong z 4.0 / 3.5.
  - The opposite calibration offsets vanished (mean predicted probability 0.5273 / 0.5259, ECE 0.0036 / 0.0048,
    against 0.0125 / 0.0186 at epoch 200), and the 2-seed ensemble's gain over the better seed fell from +0.0036
    to +0.0006: both are consistent with iterate noise, though any global improvement would also produce them.
  - E002's evidence is for the EMA variant; the two-checkpoint probe at the stop is below (consolidation probe).
- E003 (2026-12-12; seeds 3-5, `analysis/e003_curves.py`, `analysis/e003_val_slices.py`, validation only): a
  1-epoch EMA was +0.0072 / +0.0064 / +0.0075 above the live weights at epochs 201-205 and +0.00006 at the floor;
  at the stop the 20-epoch EMA added +0.000061 / +0.000076 / +0.000066 (paired DeLong z 4.7 / 5.6 / 4.9). The
  anneal then gained +0.0153 to +0.0189 over each seed's epoch-200 weights (five seeds).
- Consolidation probe, 2026-12-12 (`analysis/consolidation_probe.py`; validation only). Its predictions were
  written in its docstring before its first run but not committed first, so the order rests on file times.
  - A, epoch 200, seeds 3-5 (`best.pt` at epochs 184 / 182 / 164 and `last.pt`): the weight average beat the
    val-selected best by +0.00223 (z 23.3), +0.00246 (z 25.0) and +0.00091 (z 8.5). The registered prediction,
    more than +0.001 and z > 3 in every seed, failed in seed 5.
  - B, the 2014-rule stop, seeds 1-5 (`last.pt` and the latest snapshot, 9-19 epochs earlier): +0.00002 (z 2.4),
    +0.00001 (z 1.9), +0.00002 (z 2.1), +0.00003 (z 3.4) and +0.00002 (z 2.1) over the better of the two. The
    registered prediction, less than +0.0002 in every seed, held; but the two snapshots there differ by at most
    5e-5 AUC, so almost any explanation predicts it.
- Post hoc, after the rigor review (`analysis/consolidation_probe_posthoc.py`): the weight-minus-prediction
  averages and the epoch 200 / 225 readings quoted under "When it applies".
- E022 (2026-12-15, AdamW, cosine over 120 epochs, five fresh seeds; `analysis/i002_final_diagnosis.py` section
  1f): the 1-epoch weight EMA at its best epoch (87-99) lies 0.0050-0.0059 val AUC above the live weights of the same
  epoch in seeds 4, 5, 6 and 8 and 0.0031 in seed 7, at 8-18% of the peak learning rate: the live weights there are
  still noise-limited, which is why a rule read on them hides the decline (lesson
  read-annealed-adamw-decline-on-a-weight-ema).

- E005 (2026-12-21; E004's five runs, rule registered on 2026-12-13; `analysis/e005_probe_validation.py`, output
  `reports/E005-validate-the-late-checkpoint-weight-aver/tables/e005_probe_validation.txt`; validation only):
  s = 0.001336. Pair (i), epochs 180/200: noisy in 5 of 5 (G +0.002126 to +0.004082, 1.59-3.06 s, z 19.7-32.9).
  Pair (ii), E-20/E with E the last multiple of 10 before the stop: converged in 5 of 5 (G +0.000029 to +0.000066,
  0.022-0.049 s, z 2.66-4.91). Post hoc: E-10/E also converged in 5 of 5; 29 of 30 floor pairs 20 epochs apart
  converged (`analysis/e005_posthoc_sensitivity.py`).

## How to apply
- The validated rule (E005): keep a snapshot every 10 epochs (`runtime.snapshot_every_epochs: 10`,
  `runtime.keep_snapshots`); take two that no selection touched, 20 epochs apart (a spacing specific to this
  schedule); average them key by key and score the validation split, with the paired DeLong test of the average
  against the better snapshot (`analysis/e005_probe_validation.py`, functions `probe` and `reading`). s is the SD
  (n - 1) over at least five seeds of the val AUC at the protocol checkpoint. Noisy: G >= 0.25 s and z > 3;
  converged: G < 0.05 s; otherwise inconclusive.
- Load two `checkpoints/*.pt` state dicts, average them key by key, and score the validation split. See
  `analysis/consolidation_probe.py` or `analysis/e001_val_slices.py`, section 4: both only read checkpoints and
  write nothing into run directories.
- Keep late snapshots (`runtime.keep_snapshots`, `runtime.snapshot_every_epochs`), so that the pair does not
  depend on the val-selected `best` and its separation can be fixed in advance.
- Outside the validated claim, the weight EMA: during training it gives a continuous reading (`train.ema_windows_epochs`, logged as `auc_ema<k>`).
  Read its size: in the origin project EMA minus live was +0.0062 to +0.0075 at epochs 201-205 (1-epoch EMA, while
  noise-limited) and +0.000043 to +0.000076 at the stop (20-epoch EMA), which was still 3.5-5.6 paired DeLong SE.
  A criterion such as "the gap falls within one SE" is never met there; judge the gap's size against the gains
  that matter, not its significance. The rule's thresholds do not carry over: in E004 the 20-epoch EMA minus the
  live weights at the stop was 0.018-0.095 s, so four of five seeds would read inconclusive by its G thresholds
  (`analysis/e005_posthoc_sensitivity.py`, section 6).

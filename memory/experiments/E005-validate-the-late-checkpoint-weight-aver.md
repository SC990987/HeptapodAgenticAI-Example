---
type: experiment
id: E005-validate-the-late-checkpoint-weight-aver
title: Validate the late-checkpoint weight-average probe on the 6-layer DN runs, rule
  registered before the runs
status: completed
result: supported
hypothesis: On E004's five runs, the averaged weights of two unselected snapshots
  20 epochs apart read noisy at epochs 180 and 200 and converged at the last two snapshots
  before the 2014-rule stop, by a rule fixed before the runs, in at least 4 of 5 seeds
  each with no inversion
stage: confirmation
baseline: E004-6-layer-dn-5-hidden-layers-of-300-under
runs: [baldi2014-dn6-all-published/0e71ceec0f-s1, baldi2014-dn6-all-published/0e71ceec0f-s2,
  baldi2014-dn6-all-published/0e71ceec0f-s3, baldi2014-dn6-all-published/0e71ceec0f-s4,
  baldi2014-dn6-all-published/0e71ceec0f-s5]
queue: queue/q007-dn6-published.yaml
sources: [late-checkpoint-weight-average-probes-sgd-noise-floor, 'arxiv:1803.05407',
  'arxiv:2411.18704', 'arxiv:2310.07831', 'arxiv:1402.4735']
tags: [probe, lesson-validation, dn6]
date: '2026-12-13'
---

## Hypothesis and prediction
The lesson `late-checkpoint-weight-average-probes-sgd-noise-floor` stays `supported`: its only registered threshold
(+0.001) failed in one of three seeds, and the sign and significance of the gain did not separate a noisy run from
an annealed one (rigor review of 2026-12-12; lesson, Status). Its Status asks for a rule written before the data,
on two unselected snapshots a fixed number of epochs apart, with a threshold set against a noise scale and z > 3,
tested on runs not used to set it, in at least two seeds. E004's five runs are such runs.

Rule, fixed 2026-12-13 before any E004 run exists:
- Snapshots: `checkpoints/epoch_XXXX.pt` of E004's five runs, kept every 10 epochs; no validation selection
  touches them.
- Pairs per seed, 20 epochs apart: (i) the noisy pair, `epoch_0180.pt` and `epoch_0200.pt` (momentum ramping to
  0.99, learning rate far above its floor); (ii) the annealed pair, `epoch_{E-20}` and `epoch_E`, where E is the
  largest multiple of 10 not after the 2014-rule stop (E = 1000 if the cap stops the run).
- Weight average: w = (wA + wB) / 2 over all parameters (the network has no normalization layers or buffers).
- Statistic: G = AUC(w) - max(AUC(wA), AUC(wB)) on the full validation split, with the paired DeLong z of w against
  the better snapshot (the statistic of `analysis/consolidation_probe_posthoc.py`, section B).
- Noise scale: s = the SD over E004's five seeds of the val AUC at the protocol checkpoint (E004, final weights).
- Reading per pair: noisy if G >= 0.25 s and z > 3; converged if G < 0.05 s; inconclusive otherwise.
- Prediction: pair (i) reads noisy in at least 4 of 5 seeds, pair (ii) reads converged in at least 4 of 5, and no
  seed reads pair (i) converged or pair (ii) noisy.
- Outcome for the lesson: if the prediction holds, the lesson is validated with this rule as its How to apply
  (after the rigor review). If it fails, the lesson stays supported with the failure recorded; if pair (ii)
  reads noisy in 2 or more seeds, the probe mislabels annealed runs and its diagnostic use is deprecated.

Why the noise scale is the seed spread and not a scale from within one run: the averaging gain and the
epoch-to-epoch fluctuation of val AUC both grow with the iterate noise, so their ratio need not differ between the
two states, and the DeLong z of nearly identical models is large even for tiny gains (z 1.9-3.4 at the DN's stop,
`analysis/consolidation_probe.py`, B). The seed SD does not depend on the state of one run and is the scale on
which differences between models matter here.

The thresholds were chosen with the DN's numbers in view, so those numbers are not evidence for the rule. With
the DN's val SD (0.0018, E003) they would read the unselected `epoch_0200`/`epoch_0225` pairs (+0.00165, +0.00023,
+0.00177, +0.00258, +0.00060; `analysis/consolidation_probe_posthoc.py`, B) noisy in 4 of 5 seeds (seed 2
inconclusive), and the pairs at the stop (+0.00001 to +0.00003; `analysis/consolidation_probe.py`, B) converged
in 5 of 5.

The analysis script (`analysis/e005_probe_validation.py`) implements this text; any deviation from it is
reported as post hoc.

## Setup
- Runs: E004's five runs (`configs/baldi2014/dn6_all_published.yaml`, seeds 1-5, queue
  `queue/q007-dn6-published.yaml`), with `runtime.snapshot_every_epochs: 10` and every snapshot kept.
- Validation split only. No training of its own: about a minute of evaluation per seed once E004 has finished.

## Results
Read on 2026-12-21 at 07:28 CST with `analysis/e005_probe_validation.py --threads 3` (written by the ml-engineer that
morning from the rule's text, before any G or z on E004's snapshots was computed; s and both thresholds were already
known from E004's validation readout, 07:04 CST, and `e005_inputs_check.txt`, 07:16; selftest 80 checks, and on
E003's 25-epoch snapshots it reproduces the earlier scripts' G and z: `tables/e005_code_check_e003.txt`, first
written at 07:21 by an earlier version of the script and rewritten at 07:26, after the script's last change at
07:25; the rigor review reran the code check with the current file and got the same output apart from its timing
line). The script's SHA-256 at the readout: 0e8b7a5868ace796d1e69be74fe2403a092dc1d19d200f3ac410a25478f252a9. Output:
`reports/E005-validate-the-late-checkpoint-weight-aver/tables/e005_probe_validation.txt` (and `.json`). Validation
rows only, CPU float32, 30.4 s.

Noise scale s = 0.001336 (SD, n - 1, of E004's five val AUCs at the protocol checkpoint: 0.889607, 0.888705,
0.888698, 0.887917, 0.891402), so noisy needs G >= 0.000334 and z > 3, converged needs G < 0.000067.

| seed | stop | pair (i) 180/200: G (G/s), z | reading | pair (ii) E-20/E | G (G/s), z | reading |
|---|---|---|---|---|---|---|
| 1 | 903 | +0.004082 (3.06), 32.9 | noisy | 880/900 | +0.000044 (0.033), 4.11 | converged |
| 2 | 804 | +0.002320 (1.74), 23.1 | noisy | 780/800 | +0.000029 (0.022), 2.94 | converged |
| 3 | 783 | +0.002126 (1.59), 19.7 | noisy | 760/780 | +0.000030 (0.022), 2.66 | converged |
| 4 | 806 | +0.003545 (2.65), 32.5 | noisy | 780/800 | +0.000036 (0.027), 3.39 | converged |
| 5 | 849 | +0.003500 (2.62), 32.9 | noisy | 820/840 | +0.000066 (0.049), 4.91 | converged |

The registered prediction holds: pair (i) reads noisy in 5 of 5 seeds, pair (ii) converged in 5 of 5, and no seed
inverts. The record's outcome branch is "validated" for the lesson `late-checkpoint-weight-average-probes-sgd-noise-floor`,
after the rigor review. Seed 5's pair (ii) is the closest to a threshold: G/s 0.049 against the 0.05 that bounds
"converged".

Rigor review (2026-12-21): accept with caveats. The script implements the registered rule exactly, the readings
recompute from its output, and the snapshots hold the trained weights (their CPU AUCs equal the logged val AUCs to
6 decimals). It supports `validated` only for a narrower claim than the lesson then made, the registered rule
separating the momentum-ramp plateau from the learning-rate floor on this recipe, with the status changed in the
same edit that narrows the lesson (done 2026-12-21), and not promoted to global memory.

## Analysis
Within each seed the two states differ by a factor of 53 to 99 in G at the same 20-epoch spacing: at epochs 180-200
(momentum still ramping, learning rate far above its floor) averaging two snapshots gains 0.0021-0.0041 AUC over the
better one, 1.6 to 3.1 seed SDs; at the stop, after the learning rate reached its 1e-6 floor (epoch 541, the same
in every seed since the schedule depends on the step only; E004 Analysis),
it gains 0.00003-0.00007, at most 0.049 seed SDs. The ranges of z do not overlap (19.7-32.9 against
2.66-4.91), but z > 3, the second half of the noisy criterion, also holds in three of the five converged pairs (z
3.39, 4.11, 4.91): for nearly identical networks z is large for tiny gains, as the rule's rationale expected, so the
separation rests on G against s. The thresholds were set with E003's numbers in view; E004's runs, which did not
exist when they were fixed, give the same split.

Post hoc, after the readout and its rigor review (`analysis/e005_posthoc_sensitivity.py`, output
`reports/E005-validate-the-late-checkpoint-weight-aver/tables/e005_posthoc_sensitivity.txt`; not part of the rule):
- The converged side holds with little margin. The 95% interval of the true seed SD is 0.599 to 2.874 times s
  (chi-square, df 4). The prediction holds only for s above 0.656 times the measured value (fiducial probability
  0.054 that the true SD is lower); at 0.599 s, seeds 1 and 5 read inconclusive and it fails (3 of 5). Seed 5's pair
  (ii) reads converged only for s above 0.985 times the measured value, 0.07 DeLong SE inside the bound (seed 1: 2.16
  SE). The margin is smaller than on E003, whose stop pairs were 0.0080-0.0167 of its own s (0.001782), against
  0.0216-0.0493 here. The noisy side is robust: the prediction holds for any s up to 6.949 times the
  measured value.
- The literal choices change no reading. The front matter's hypothesis says "the last two snapshots before the
  2014-rule stop", which would give E-10/E; the rule fixes E-20/E and governs (note added 2026-12-21). E-10/E reads
  converged in all five seeds as well (G/s 0.0457, 0.0240, 0.0223, 0.0232, 0.0466). With n instead of n - 1, s is
  0.0011946 and seed 5's pair (ii) reads inconclusive (G/s 0.0551), so the prediction holds at 4 of 5. E003's s
  borrowed gives the same readings as E004's own. No value lies on a bound.
- On the floor, pairs 20 epochs apart over the last 100 epochs (the registered pair and five more per seed) read
  converged in 29 of 30; the exception is seed 5's 800/820 (G/s 0.0539, z 5.42, inconclusive). Readings near 0.05 s
  do not reliably separate converged from inconclusive.
- The weight-EMA variant does not inherit the thresholds: the 20-epoch EMA minus the live weights at the stop is
  0.078, 0.018, 0.077, 0.061 and 0.095 s, so four of five seeds would read inconclusive by the G thresholds alone.

Scope (rigor review): one experiment, one recipe and one validation split; E004's seed k draws the same minibatch
order as E003's seed k (`src/higgs/train.py` l.857-858), the runs the thresholds were chosen on; only the two ends of
the schedule were tested (effective step 0.072-0.092 against 1e-4), no mid-anneal state; and s is the SD of the
same five finished runs, so the rule classifies afterwards. The MPS resumes of seeds 2-4 (E004, Anomaly 1) do not
reach any pair: no pair spans a resume, and pair (ii)'s first snapshot comes 114.9, 181.5 and 68.1 epochs after the
last resume of seeds 2, 3 and 4, at learning rate 1e-6 and momentum 0.99.

## Follow-ups
- Done 2026-12-21: the rigor review (accept with caveats) and the lesson's status, `validated` for the narrowed claim
  with this rule as its How to apply; not promoted to global memory.
- Not planned: the user ended the DN6 work on 2026-12-21 (E004 closes after its test evaluation). Tests that would
  widen the claim (other networks, optimizers or schedules, mid-anneal states, a noise scale taken from other runs)
  belong to future SGD work, if any.

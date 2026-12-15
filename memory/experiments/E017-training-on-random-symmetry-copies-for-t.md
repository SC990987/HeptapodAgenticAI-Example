---
type: experiment
id: E017-training-on-random-symmetry-copies-for-t
title: Training on random symmetry copies for the lr 4e-3 modern MLP
status: completed
result: supported
hypothesis: Training on a random element of the 8-element symmetry group per row and
  epoch (azimuthal angles shifted by the half-period with wrap-around, negated, pseudorapidities
  negated; labels unchanged) lowers the final-weights val BCE of the lr 4e-3 modern
  MLP below E011's by more than twice E011's seed SD in the 3-seed mean and in all
  3 seed pairs, without lowering the mean val AUC by more than one E011 seed SD
stage: screening
baseline: E011-i002-screen-control-the-lr-4e-3-modern-m
runs: [i002-symmetry/94f061ec2c-s1, i002-symmetry/94f061ec2c-s2, i002-symmetry/94f061ec2c-s3]
queue: queue/q009-i002-augment.yaml
sources: ['arxiv:1907.10905', 'arxiv:2002.01427', I002-modern-mlp-peaks-early-then-memorizes]
tags: [modern, screening, I002, augmentation, symmetry]
date: '2026-12-14'
---

## Hypothesis and prediction
Collider events keep their physics under a common rotation of all azimuthal angles about the beam, under reflecting
the azimuthal angles, and under reversing the beam direction (pseudorapidities negated). Six HIGGS columns are
azimuthal angles (lepton, missing energy, four jets) and five are pseudorapidities (lepton, four jets); the other 17
do not change. The UCI data rescale the angles to about ±1.74 instead of ±pi (agenda Next up 2b), so the rotation by
pi is a shift by the measured half-period with wrap-around. Training on a random element of the 8-element group
these three operations generate, drawn per row and epoch with labels unchanged, gives the network eight distinct
inputs per event, against memorizing the training rows.

Evidence: under exact invariance and for a loss bounded in [0, 1], augmentation lowers the Rademacher complexity of
the orbit-averaged loss class (arxiv:1907.10905, Theorem `thm:rademacher_bound_under_exact_inv`); BCE is unbounded,
so the bound gives a direction only. On HiggsML, training copies together with the mean over eight transformed
copies at inference gave the largest single gain, +7.98 ± 0.05% private AMS (arxiv:2002.01427, `tab:add_test`); this
arm uses the training copies only.

Prediction: the final-weights val BCE falls below E011's in every seed and the fixed-weight gap shrinks; only 11 of
28 inputs move, so the gap shrinks without closing.

Gate, before any run: the symmetry check of agenda Next up 2b, with the transformation code of the training path.
(1) Data: for each of the 7 non-identity elements, the largest two-sample Kolmogorov-Smirnov distance between a
transformed copy of the 500k validation rows and the original, over the 28 columns, is below 0.005, and every
transformed azimuthal value stays inside the measured range. (2) Networks: the val AUC of E003's DN seeds and of
E007's lr 4e-3 seeds on each of the eight copies is recorded. The arm runs only if (1) holds; (2) says whether the
trained networks are already invariant (agenda Next up 2e).

Decision rule (the common rule of the I002 screen, E011): supported if the 3-seed mean val BCE of the final weights
is below E011's by more than twice E011's seed SD, lower than E011's in all 3 seed pairs, and the mean val AUC of
the final weights is no lower than E011's mean minus one E011 seed SD; refuted if the mean val BCE is not below
E011's; inconclusive otherwise.

Metric, fidelity and readout: as E011.

## Setup
- New code behind a switch that defaults to off, in the training data path; `src/` was not changed while q007's
  seeds ran from it, so the code waited as a patch until the user approved it on 2026-12-14. Config
  `configs/modern/i002_symmetry.yaml`: `i002_control.yaml` with the switch on; seeds 1-3; queue
  `queue/q009-i002-augment.yaml`; about 20 min per seed alone (measured below).
- Amendment of 2026-12-14, before any run of this arm (the ml-engineer's implementation): the six azimuthal columns do
  not share one range. Their largest |value| over training rows [0, 10M) is 1.7414538 (jet1) to 1.7439436 (missing
  energy), a spread of 2.5e-3, and their centres lie within 4.1e-4 of zero. Each column is therefore rotated by its
  own half-range (hi - lo)/2 (1.7413455 to 1.7436002) with wrap-around into its own [lo, hi], and every angle column
  is reflected about its own measured centre (x -> lo + hi - x) instead of about zero. The ranges are measured on the
  run's own training rows when it starts and recorded in its `augment` event. With one common half-period and
  reflections about zero, 1,903 rotated validation values would leave their column's range. The hypothesis and the
  rule are unchanged.
- Gate, measured 2026-12-14 (`analysis/i002_symmetry_check.py`, in the patch; output
  `/private/tmp/claude-501/s/086045295082/scratchpad/i002_symmetry_check_2026-12-14.txt`): PASS. The largest
  Kolmogorov-Smirnov distance over the 7 non-identity elements and 28 columns is 0.003780 (jet1 azimuth, rotation with
  reflection), under the 0.005 limit; no transformed angle leaves [-h, h] or its column's [lo, hi]. For scale, the
  validation rows differ from training rows [9.5M, 10M) by 0.0011-0.0023 on the angle columns. On the 10M training
  rows the rotation moves jet1's azimuth by 0.00235, against 0.00027-0.00109 between two 5M-row halves: a small real
  asymmetry of that column.
- Information (2) of the gate, validation only: a single transformed copy changes the val AUC of E003's five DN seeds
  by -0.00023 ± 0.00006 at worst and of E007's two lr 4e-3 seeds by -0.00084 ± 0.00019, so both are close to
  invariant; the mean prediction over the eight copies raises them by +0.00123 ± 0.00005 and +0.00564 ± 0.00041 (val
  BCE -0.00211 and -0.0194). Averaging at inference is not part of this arm.
- Committed 2026-12-14 with the user's approval (commit 6118f60, branch `i002-screen-leak-fix`): new
  `src/higgs/symmetry.py` and `src/higgs/augment.py`, 13 lines in `data.py`, 10 in `train.py`; switch
  `train.augment.symmetry`, default off; with the switches off, training on the CPU is bit-identical to the previous
  code; 23 new tests, 128 in all, passing. Queue `queue/q009-i002-augment.yaml`: runs `i002-symmetry/94f061ec2c-s1`,
  `-s2`, `-s3`. The run ids of q007 and q008 are unchanged.
- GPU check, 2026-12-14, before any run of this arm: both switches on, 200k training rows, one epoch on MPS,
  completed with exit code 0 (run `i002-mps-check/4aaf8cf0af-s1`). Cost, one epoch of 3M training rows each at
  seed 2: 342,390 samples/s without augmentation and 350,906 with symmetry copies, so no measurable cost; about 20
  min per seed alone.

## Results
Analyzed 2026-12-14 (validation only). Scripts, figures, run health and the full compare table: E011, Results; paired
differences and intervals as in E012, Results. The fixed-weight gap uses the untransformed training rows (eval mode),
so it is comparable with the control's; the running training BCE (on transformed rows) is not.

| seed | run | val BCE | − control | val AUC | − control | recalibrated val BCE | fixed-weight gap | peak val AUC (epoch) | active min |
|---|---|---|---|---|---|---|---|---|---|
| 1 | `i002-symmetry/94f061ec2c-s1` | 0.43964 | −0.01897 | 0.87621 | +0.00492 | 0.43701 | +0.02146 | 0.87626 (38) | 24.5 |
| 2 | `i002-symmetry/94f061ec2c-s2` | 0.43749 | −0.01720 | 0.87751 | +0.00646 | 0.43487 | +0.02236 | 0.87752 (39) | 23.9 |
| 3 | `i002-symmetry/94f061ec2c-s3` | 0.43655 | −0.03063 | 0.87729 | +0.00553 | 0.43535 | +0.01996 | 0.87731 (38) | 23.2 |

3-seed means ± sample SD: val BCE 0.43789 ± 0.00158, val AUC 0.87700 ± 0.00069. Paired differences [paired t 95%]: val
BCE −0.02227 ± 0.00730 [−0.0404, −0.0041], val AUC +0.00564 ± 0.00077 [+0.0037, +0.0076].

**Rule: supported.** The mean val BCE drop, +0.02227, is more than 0.01277; the val BCE is lower in all 3 seed pairs
(−0.01897, −0.01720, −0.03063); the mean val AUC, 0.87700, is above the floor 0.87100.

Reported alongside (readout): recalibrated val BCE minus the control's −0.00967 (per seed −0.00851, −0.01102, −0.00949),
43% of the raw gain; fixed-weight gap +0.02126 against the control's +0.05336, with a training BCE of 0.41513-0.41818
(control 0.40651-0.40704); training minus validation AUC +0.01143 (control +0.02265); peak − final val AUC +0.00002;
ema5 − final val BCE −0.00143 to −0.00073. Cost: 23.2-24.5 active minutes per seed (289-307k samples/s), as the
control's: the copies cost nothing measurable. Each run's `augment` event records the measured angle ranges.

`labmind compare`, the rows of this arm (read at each run's best-val-AUC evaluation; issue I004):

```
grp  config    experiment      n  best val_auc       val_loss @sel      time/run  train.augment.symmetry
A    427d380b  i002-control    3  0.8725 ± 3.56e-04  0.4461 ± 7.97e-04  24m13s    None
G    94f061ec  i002-symmetry   3  0.8770 ± 6.74e-04  0.4379 ± 0.0013    23m51s    True
G vs A: val_auc diff +0.00449 (Welch p=0.0019)
G vs A: val_loss @sel diff -0.00821 (Welch p=0.00155)
@sel: read at the evaluation where val_auc is best (the checkpoint selection keeps)
```

## Analysis
The copies regularize in the narrow sense: the network fits its own training rows less well (training BCE at fixed
weights 0.008-0.012 above the control's, seed by seed) and the validation rows better, so the fixed-weight gap falls
from +0.05336 to +0.02126. The val AUC is higher in all 93 slices and in all 3 seed pairs of each (+0.0044 to +0.0102,
median +0.0056); over slices its gain correlates +0.73 with E003's DN lead over the control and closes 0.34-0.67 of it
(median 0.49) (diagnosis, section 3). The curve is flat at the stop (peaks at epochs 38-39, val AUC e40 − e37 within
0.00001, final val BCE 0.0002-0.0010 above its minimum; section 2), with the same caveat as E014: the lr is at most
6.8e-5 over the last 3 epochs, so the screen does not show that the decline is gone. The units are not spared: 0 / 21
/ 32-39 / 79-81 / 97% dead in hidden layers 1-5 (control 0 / 8-14 / 30-37 / 80-83 / 96-97%), weight norm 874-896, and
extreme logits remain (264-347 events beyond |logit| 16.12, up to 16,974); 47% of the BCE gain comes from the 3,110
events beyond the clip.

Overlap with the decay arms. The per-event loss changes of two E017 seeds barely agree (Spearman 0.019, against
0.108-0.161 in the other arms), so an event-level overlap with E014 cannot be estimated (0.015); over slices the two
gain in similar places (0.56 against independent control seeds, 0.84 of what each arm reproduces). A mean-score
ensemble of an E014 and an E017 seed reaches 0.88510-0.88589 val AUC, +0.00142 to +0.00239 over the E014 member, less
than two E014 seeds (0.88750-0.88813). The ensembles are diagnostic only; nothing was selected with them.

Against the gate's numbers (Setup): averaging E007's predictions over the 8 copies at inference raised its val AUC by
+0.00564 ± 0.00041; training on the copies raises it by +0.00564 ± 0.00077 over the paired control seeds. The two
halves of the recipe of arxiv:2002.01427 (Hypothesis) are thus measured separately but not together: inference
averaging on E017's own networks is not measured.

## Follow-ups
- The 8-copy mean prediction of E017's networks on validation (the gate's code, CPU, minutes) completes the recipe's
  second half; diagnostic only.
- Copies together with wd 2e-2: the two reach overlapping slices by different routes (E017 raises the training BCE,
  E014 keeps the units alive and the logits small); a combined arm is the next screen if more than E014 is wanted.

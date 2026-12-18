---
type: experiment
id: E033-eight-copy-symmetry-averaging-of-e028-at
title: Eight-copy symmetry averaging of E028 at evaluation
status: completed
result: supported
hypothesis: Averaging each E028 seed's validation predictions (ema1_best) over the
  eight copies of every event made by rotating all azimuthal angles by pi, negating
  them and negating all pseudorapidities raises its val AUC by at least 0.0003; predicted
  +0.0003 to +0.0012, less than the five-seed ensemble's +0.00237 (E031) because copies
  of one network differ less than seeds
stage: screening
baseline: E028-final-model-of-i003-i002-s-final-configu
runs: [i003-final/1732524321-s4, i003-final/1732524321-s5, i003-final/1732524321-s6,
  i003-final/1732524321-s7, i003-final/1732524321-s8]
queue: null
sources: ['arxiv:2002.01427', E017-training-on-random-symmetry-copies-for-t, E021-symmetry-copies-on-top-of-weight-decay-2,
  E028-final-model-of-i003-i002-s-final-configu]
tags: [symmetry, test-time-augmentation, transfer-hypothesis, research-2026-12-17]
date: '2026-12-17'
---

## Hypothesis and prediction
Written 2026-12-17, before any transformed copy of an event was scored by an E028 network.

Rotating all six azimuthal angles together, negating all of them, or negating all pseudorapidities maps a collision
event to one the detector records just as often, with the same label. Averaging a network's prediction over the eight
copies of each event that these transformations make removes the part of the prediction that breaks them. On the ATLAS
HiggsML data, training on such copies with the mean over the eight at inference was the largest single gain over a
baseline, +7.98 ± 0.05% against +7.58 ± 0.05% for ensembling (arxiv:2002.01427, Table `tab:add_test`, AMS metric). In
this project the eight-copy mean raised the val AUC of E003's DN seeds by +0.00123 ± 0.00005 and of two lr-4e-3 seeds
by +0.00564 ± 0.00041 (agenda Next up 2b, `analysis/i002_symmetry_check.py`), while training on random copies on top
of weight decay 2e-2 brought no gain (E021, refuted). E028 was never checked. E031 showed that its seeds still differ
near the decision boundary; copies of one network should differ less than seeds, hence the smaller predicted gain. The
result also says whether symmetry-equivariant networks can gain anything here through these symmetries: if E028's
predictions are already invariant, such networks have nothing to add from them.

Rule. For each of E028's five seeds at ema1_best, gain = val AUC of the mean prediction over the eight copies minus the
val AUC of the events as given; the rule uses the mean gain over the seeds.
1. Mean gain >= 0.0003, about two seed standard deviations of E028: supported. E028 is not invariant; the eight-copy
   mean becomes a candidate for the final model (eight forward passes per event, its own registered test evaluation),
   and invariant inputs or architectures move up in Next up.
2. Mean gain < 0.0001: refuted. E028 is invariant to these transformations within seed noise, and symmetry-equivariant
   architectures leave Next up.
3. Otherwise inconclusive.
Reported as well: the AUC change of each single transformed copy (a drop shows that the network is not invariant) and
the eight-copy mean on top of the five-seed ensemble of E031.

## Setup
Plan: `analysis/i002_symmetry_check.py` extended to E028's BatchNorm checkpoints at ema1_best (statistics re-estimated,
I005). Each angle column is rotated by its own half-range (1.7413 to 1.7436 in the scaled units,
`analysis/research_object_slots.py`) with wrap-around and reflected about its own centre, as in that script. Validation
only: 4M forward passes per seed, minutes, as a queue entry or on the CPU at low priority with three threads.

## Results
Run 2026-12-18 on the CPU beside q007 on the GPU (three threads, `nice -n 10`), after this record's rule was written:
`python analysis/e033_symmetry_average.py --threads 3 --json <out>` (161 s; training rows [0, 10M) for the group's
ranges and the duplicate check, validation rows [10M, 10.5M), no test row or test file read; commit 5013dca, script
untracked). Output: `reports/E033-eight-copy-symmetry-averaging-of-e028-at/data/e033_symmetry_average.txt`, with every
number in the `.json` beside it (final run, 152 s). After the rule had been applied, the script was extended with
information only: the paired DeLong z of each single copy (section 2), the duplicate check with its slices (section 5)
and, for the rigor review, standard errors of five-seed means on the shared rows, the four-seed subsets and the
ensemble on both slices (section 6). The rule's numbers came from a first version of the script that was not kept; the
current version reproduces them digit for digit (rigor review, 2026-12-18), and sections 0-5 of the final run are
identical to those of the runs before it. Figure (`analysis/e033_figures.py`, from the `.json` only):
`reports/E033-eight-copy-symmetry-averaging-of-e028-at/figures/copies-by-slice.png`.

Decision: **supported** (rule 1). The mean gain over the five seeds, +0.000944, is at least 0.0003.

Checks, all passed. The group is the one `analysis/i002_symmetry_check.py` measured on 2026-12-14: half-periods
1.7413455 (jet 1) to 1.7436002 (missing energy), equal to 7 decimals; largest KS distance of a transformed copy of the
validation rows 0.003780; no azimuthal value outside its column's range. Every `ema1_best.pt` holds re-estimated
BatchNorm statistics: `num_batches_tracked` is 256 in all five layers (262,144 rows / 1,024, seed 20261216), and the
payload's epoch and val AUC equal `summary.json` ema.best.ema1. Read on the CPU, the events as given reproduce the
stored kept EMA-1 val AUC within 2.4e-09 (0.89856, 0.89882, 0.89889, 0.89880, 0.89886, as listed in E031) and the
scores in `eval/val@ema1_best_scores.npz` within 1.3e-05 (same events, same order).

Val AUC of each copy. R: all six azimuthal angles rotated by pi (each column by its own half-range, with wrap-around);
Fphi: all azimuthal angles reflected about their centres; Feta: all five pseudorapidities reflected about their
centres; a combination applies each of its generators.

| seed | as given | R | Fphi | R Fphi | Feta | R Feta | Fphi Feta | R Fphi Feta | mean of 8 | gain (paired DeLong SE) |
|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 0.89856 | 0.89828 | 0.89848 | 0.89833 | 0.89837 | 0.89812 | 0.89831 | 0.89818 | 0.89950 | +0.00094 (0.00005) |
| 5 | 0.89882 | 0.89840 | 0.89870 | 0.89845 | 0.89864 | 0.89827 | 0.89859 | 0.89835 | 0.89970 | +0.00088 (0.00005) |
| 6 | 0.89889 | 0.89858 | 0.89883 | 0.89863 | 0.89866 | 0.89838 | 0.89864 | 0.89842 | 0.89973 | +0.00084 (0.00005) |
| 7 | 0.89880 | 0.89842 | 0.89863 | 0.89847 | 0.89862 | 0.89829 | 0.89853 | 0.89837 | 0.89987 | +0.00107 (0.00006) |
| 8 | 0.89886 | 0.89863 | 0.89875 | 0.89868 | 0.89874 | 0.89861 | 0.89868 | 0.89866 | 0.89985 | +0.00099 (0.00005) |

The rule: gains +0.000939, +0.000878, +0.000841, +0.001071, +0.000994 (seeds 4-8); mean +0.000944, SD over seeds
0.000092 (SE 0.000041, 95% t interval +0.000830 to +0.001058). Each seed's gain is 17-19 of its paired DeLong SEs
(0.000050-0.000055) above zero. The mean of the eight copies also lowers the val BCE, by 0.00179 ± 0.00018.

Single copies, val AUC of the copy minus that of the events as given (all 500,000 rows):

| seed | R | Fphi | R Fphi | Feta | R Feta | Fphi Feta | R Fphi Feta | worst | best |
|---|---|---|---|---|---|---|---|---|---|
| 4 | -0.00028 | -0.00008 | -0.00023 | -0.00019 | -0.00043 | -0.00024 | -0.00038 | -0.00043 | -0.00008 |
| 5 | -0.00042 | -0.00012 | -0.00037 | -0.00018 | -0.00056 | -0.00023 | -0.00047 | -0.00056 | -0.00012 |
| 6 | -0.00031 | -0.00006 | -0.00026 | -0.00024 | -0.00051 | -0.00026 | -0.00047 | -0.00051 | -0.00006 |
| 7 | -0.00038 | -0.00017 | -0.00032 | -0.00017 | -0.00051 | -0.00026 | -0.00042 | -0.00051 | -0.00017 |
| 8 | -0.00023 | -0.00010 | -0.00018 | -0.00012 | -0.00024 | -0.00017 | -0.00020 | -0.00024 | -0.00010 |
| mean ± SD | -0.00032 ± 0.00008 | -0.00011 ± 0.00004 | -0.00027 ± 0.00008 | -0.00018 ± 0.00004 | -0.00045 ± 0.00012 | -0.00023 ± 0.00004 | -0.00039 ± 0.00011 | -0.00045 ± 0.00012 | -0.00011 ± 0.00004 |

All 35 changes are negative, with paired DeLong z from -1.3 to -5.8; every transformed copy raises the val BCE, by
0.00010 to 0.00098.

On top of the five-seed ensemble (mean probability): the five seeds as given read 0.901158 (E031: 0.901158); the five
seeds' eight copies (40 predictions per event) read 0.901542, +0.000384 (paired DeLong SE 0.000037); val BCE 0.39442
and 0.39373. For scale, the mean member goes from 0.898784 to 0.899729 with eight copies, and the five-seed ensemble
gains +0.002373 over the mean member (E031).

Information (section 5, not part of the rule):
- Mean of two copies, the events as given and one generator's copy, minus the events as given: R +0.00059 ± 0.00005,
  Fphi +0.00022 ± 0.00001, Feta +0.00033 ± 0.00005 (mean ± SD over seeds).
- Disagreement, median over events of the SD of the logit: 0.160 across one network's eight copies (0.154-0.174 per
  seed), 0.260 across the five seeds as given (E031's post hoc value).
- Exact duplicates: 22,837 validation rows (4.57% of the rows, 9.72% of the validation backgrounds) are
  byte-identical to a training row (64-bit hash, every match confirmed row by row). All are background events, and all
  22,837 twins carry the same label; 557 hash values repeat within the validation rows. Within the training rows,
  458,594 rows (4.59%; 9.76% of the training backgrounds; no signal event) sit in groups of two or three byte-identical
  rows (230,848 neighbouring pairs, all confirmed and all with the same label). The raw file holds such pairs
  verbatim: lines 9,927,617 and 10,000,009 of `data/raw/HIGGS.csv.gz` (training row 9,927,616 and validation row
  10,000,008) are the same line, label 0 included (`gzip -dc data/raw/HIGGS.csv.gz | sed -n '9927617p;10000009p;10000009q'`).
- Slices. "without": the 477,163 validation rows without a byte-identical training row (all positives and the other
  backgrounds); "pos vs dup": the positives against the 22,837 duplicated backgrounds alone.

| seed | AUC as given: all rows | without | all - without | single copies' change: all, mean (worst) | without, mean (worst) | gain of the mean of 8: all | without (paired DeLong SE) | pos vs dup: as given | copies, mean | mean of 8 |
|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 0.89856 | 0.89789 | +0.00067 | -0.00026 (-0.00043) | -0.00003 (-0.00010) | +0.00094 | +0.00114 (0.00005) | 0.90474 | 0.90238 | 0.90385 |
| 5 | 0.89882 | 0.89815 | +0.00068 | -0.00033 (-0.00056) | -0.00011 (-0.00024) | +0.00088 | +0.00107 (0.00005) | 0.90510 | 0.90272 | 0.90420 |
| 6 | 0.89889 | 0.89828 | +0.00061 | -0.00030 (-0.00051) | -0.00011 (-0.00023) | +0.00084 | +0.00100 (0.00005) | 0.90456 | 0.90251 | 0.90389 |
| 7 | 0.89880 | 0.89803 | +0.00076 | -0.00032 (-0.00051) | -0.00007 (-0.00017) | +0.00107 | +0.00129 (0.00006) | 0.90586 | 0.90324 | 0.90494 |
| 8 | 0.89886 | 0.89820 | +0.00065 | -0.00018 (-0.00024) | +0.00003 (-0.00004) | +0.00099 | +0.00117 (0.00005) | 0.90493 | 0.90284 | 0.90427 |

  Without the duplicated rows: gain of the mean of 8 +0.001133 ± 0.000107 (SD over seeds); single copies' change by
  element, mean over seeds (paired DeLong z per seed, min to max): R -0.00012 (-2.5 to -0.5), Fphi -0.00000 (-0.6 to
  +0.6), R Fphi -0.00009 (-2.1 to +0.1), Feta +0.00000 (-1.3 to +0.9), R Feta -0.00014 (-2.4 to +0.5), Fphi Feta
  +0.00000 (-0.9 to +0.7), R Fphi Feta -0.00008 (-2.0 to +0.9). The five-seed ensemble without the duplicated rows:
  0.900488 as given, 0.901059 with eight copies (+0.000571, paired DeLong SE 0.000039).
- Section 6, for the rigor review. Standard errors of five-seed means are taken on the shared rows: DeLong's structural
  components of each seed and copy are averaged over the seeds before their variance is taken, since the five networks
  are read on the same rows. "Excess": the positives-against-duplicated-backgrounds AUC minus the
  positives-against-other-backgrounds AUC, on the same copy.
  - Without the duplicated rows, the three reflections change the val AUC by +0.000001 (SE 0.000035), the four copies
    with the rotation by -0.000106 (SE 0.000061, z -1.73), and R alone by -0.000122 (SE 0.000063, z -1.95). On all rows
    the mean change of the seven copies is -0.000278 (SE 0.000043).
  - Excess: +0.00693 as given (SE 0.00099), +0.00469 on the mean of the seven copies, from +0.00585 (Fphi) to
    +0.00371 (R Feta).
  - All rows minus the rows without a training twin, +0.000673 (SE 0.000097), is 0.0972246 (the duplicated rows'
    share of the validation backgrounds) times the excess as given. Of it, +0.000456 (SE 0.000098) persists on the
    copies, and +0.000218 (SE 0.000010) falls on them.
  - The eight copies on top of each four-seed ensemble add +0.000399 to +0.000436 (paired DeLong SE 0.000038-0.000039),
    and +0.000589 to +0.000630 without the duplicated rows.
  - Mean member with eight copies: 0.899729 on all rows, 0.899244 without the duplicated rows (+0.000485). Five-seed
    ensemble with eight copies: 0.901542 and 0.901059 (+0.000483).

Cost: eight forward passes per event at inference, training unchanged; 20-22 s per seed on three CPU threads for the
4,000,000 forward passes and the AUCs of the rule (first run; 25-31 s with the information of the final run).

## Analysis
Rule 1 applies: the mean gain, +0.00094 (SD over seeds 0.00009; 95% t interval +0.00083 to +0.00106), is three times
the 0.0003 threshold, and every seed gains between +0.00084 and +0.00107. The prediction holds: the gain lies inside
the predicted +0.0003 to +0.0012 and is 40% of the five-seed ensemble's +0.00237 over its mean member (E031). Eight
copies of one network gain less than two seeds do (+0.00148, E031), and they disagree less: the median per-event SD
of the logit is 0.160 across one network's copies against 0.260 across five seeds. On top of E031's five-seed ensemble
the eight copies add +0.00038 (paired DeLong SE 0.00004; one ensemble; each four-seed subset gains +0.00040 to
+0.00044), to 0.90154 on validation rows that also selected each member's checkpoint; on the rows without a training
twin the ensemble goes from 0.90049 to 0.90106 (+0.00057, SE 0.00004). The copies are read on the rows that selected
ema1_best by the events as given; that selection can only lower the gain, by a few 1e-5 at most. The absolute values
(0.89973 for the mean member with copies, 0.90154 for the ensemble) carry the selection and the duplicated rows, which
add 0.00049 and 0.00048 to them.

What the single copies say about invariance. Every one of the 35 transformed copies reads below the events as given,
by 0.00006 to 0.00056 (paired DeLong z -1.3 to -5.8), most for the copies that combine the rotation and the
pseudorapidity reflection (R Feta -0.00045 ± 0.00012). Were the data exactly symmetric, a transformed copy of the
validation rows would be another sample of the same distribution, and a network's AUC on it could differ from the
original's only by sampling noise, of either sign. Most of the systematic loss comes from duplicated events (the mean
change of a single copy, over the 35, is -0.00028 on all rows and -0.00006 without them): 22,837 validation rows, all
background, are byte-identical to a training row, so a network that has memorized its training events recognizes
them best in their original orientation: against the positives, the duplicated backgrounds' excess of 0.0069 falls to
0.0047 on the copies, not to zero.

On all rows E028's val AUC is 0.00067 above its AUC on the 477,163 rows without a training twin (SD over seeds 0.00005;
evaluation SE about 0.0001, since the difference rests on which 22,837 backgrounds are duplicated). It equals the
duplicates' share of the validation backgrounds, 9.72%, times the 0.0069 by which the
positives-against-duplicated-backgrounds AUC exceeds the positives-against-other-backgrounds AUC. On the transformed
copies that excess falls to 0.0047, so about 0.0002 of the 0.00067 (0.0972 × 0.0022) is tied to the events'
orientation, as memorization of the training twins would be. The other 0.00046 persists on the copies, through
memorization via the 17 columns the transformations leave unchanged or because these events are easier to separate;
these data do not tell which. The positives-against-duplicated-backgrounds AUC itself falls from 0.90504 as given to
0.90274 on the copies (means over seeds), and the excess falls on every copy, least on the azimuthal reflection
(0.0059) and most on R Feta (0.0037; section 6).

On the 477,163 rows without a training twin, no transformed copy reads a val AUC different from the events as given
beyond evaluation noise: the three reflections change it by +0.000001 (SE of the five-seed mean on the shared rows
0.000035), the four copies with the rotation by −0.00011 (SE 0.00006, z −1.7). Per seed, the reflections' paired
DeLong z run from −1.3 to +0.9 and the rotated copies' from −2.5 to +0.9, so there each copy's AUC equals the
original's within about two paired SEs per seed. No orientation is preferred, but a loss of up to about 0.0002 on the
rotated copies is not excluded. Per event the predictions are not invariant (median SD of the logit over an event's
eight copies 0.160).

The copies of one event disagree by 0.62 of the seed-to-seed spread (median logit SD 0.160 against 0.260), and the mean
over the copies removes that disagreement, as a seed ensemble removes seed variance.
Without the duplicated rows the gain is larger, +0.00113 ± 0.00011; on all rows the mean of the copies also gives up
part of the duplicates' advantage (positives against duplicated backgrounds: 0.90504 as given, 0.90423 for the mean of
8). The gain is therefore a variance reduction over orientations, not the correction of a preferred orientation. Of
the generators, the rotation adds most: the mean with the rotated copy gains +0.00059 ± 0.00005, with the
pseudorapidity reflection +0.00033 ± 0.00005, with the azimuthal reflection +0.00022 ± 0.00001.

Against the earlier networks (`analysis/i002_symmetry_check.py`, final weights, all validation rows): E003's DN seeds
gained +0.00123 ± 0.00005 with a worst single copy of -0.00023 ± 0.00006, E007's two lr 4e-3 seeds +0.00564 ± 0.00041
with -0.00084 ± 0.00019. E028 gains less than E003's DN although its worst copy loses more; the duplicates' share of
those single-copy losses was not measured for E003 and E007.

The rule's consequence (rule 1), for the agenda, which this analysis does not change: E028 is not invariant; the
eight-copy mean becomes a candidate for the final model, at eight forward passes per event, with its own registered
test evaluation; invariant inputs or architectures move up in Next up.

Anomaly, beyond this experiment (issue I007): the duplicated rows affect every validation number of the project. For
E028, all rows read 0.00067 above the rows without a training twin, and a model that memorizes more would be expected
to gain more from them (not measured across models), so selection on validation would favour memorization slightly,
which bears on I006 (late memorization). The test split was not read here; if the duplicates are spread through the
file as they are through the training and validation rows, it holds a similar share. I007's analysis has since
measured it across models (`analysis/i007_duplicates.py`, section c; issue I007, Diagnosis): over 134 checkpoints of
nine networks, all rows minus the rows without a twin follows 1.02 × w × (s1 − v0) + 0.00005, where w = 0.0972 is the
duplicates' share of the validation backgrounds and s1 − v0 the network's memorization of ordinary training rows seen
once per epoch (the AUC of the positives against them minus against the backgrounds without a twin). For E028,
0.00058 of the 0.00067 is memorization of this kind, and of the 0.00046 that persists on the copies, 0.00037 is
memorization that ordinary training rows also keep on the copies.

## Follow-ups
- Issue opened, I007: background events duplicated across the splits (22,837 validation rows, 4.57%, byte-identical
  to training rows, all background; for E028, all rows read 0.00067 above the rows without a training twin). Read the
  main models' val AUC on the rows without a training twin (E022, E028, E029, the I006 screen), count the test split's
  duplicates in a pre-registered access, and decide whether comparisons and `auc_ema1_drop` should be read without the
  duplicated rows.
- The eight-copy mean of E028, or of E031's five-seed ensemble, as a final-model candidate: its own record and
  registered test evaluation (the user's decision), decided together with E032. The ensemble with copies reads 0.90154
  on validation, a value that carries the selection of each member's checkpoint on these rows and the duplicated rows,
  which add 0.00048 to it (0.90106 without them).
- Before any test look at an eight-copy model, the registration must say that it re-reads networks whose test AUCs
  were already seen (E028, five ledger entries of 2026-12-17) and that the averaging was chosen on validation only,
  and must fix in advance whether the readout uses all test rows, the rows without a training twin, or both; finding
  the test split's twins is part of that same registered access. Final-model candidates (copies, E031, E032) are
  compared on validation on both slices.
- The azimuthal symmetry is continuous, and the copies use only the rotations by 0 and pi. A mean over K rotations
  (rotation k shifts each azimuthal column by 2k/K times its own half-range, with wrap-around) and the two reflections
  tests on validation, in minutes on the CPU, whether more copies gain more than +0.00094 (4K forward passes per
  event).
- Invariant inputs or architectures (rule 1): an output invariant by construction (for example azimuths relative to
  the lepton's, which covers every rotation) would remove the disagreement between copies at one forward pass; how much
  of the +0.00113 it keeps needs training. Training on random copies (E021) gave no gain on top of decay 2e-2; the
  eight-copy mean of E021's networks was never measured.

---
type: issue
id: I007-uci-higgs-repeats-background-events-acro
title: 'UCI HIGGS repeats background events across its splits: 4.6% of validation
  rows are byte-identical to training rows'
status: wontfix
severity: medium
phase: testing
metric: auc_nodup
evidence: [E033-eight-copy-symmetry-averaging-of-e028-at, E028-final-model-of-i003-i002-s-final-configu,
  'script:analysis/e033_symmetry_average.py', 'script:analysis/i007_duplicates.py']
sources:
- arxiv:1812.06469
- arxiv:2008.02637
- arxiv:1902.00423
- arxiv:2304.04653
- arxiv:2107.06499
- arxiv:2612.00810
- arxiv:2202.06539
- arxiv:2207.07048
- arxiv:2504.00638
- arxiv:2203.08242
- arxiv:2406.19380
- arxiv:2307.14338
- arxiv:1402.4735
experiments: [E042-i007-screen-control-e035-s-recipe-with-t, E043-i007-f3-train-without-the-23-276-trainin,
  E044-i007-f2-select-each-ema-s-epoch-on-the-a]
tags: [data-quality, duplicates, leakage, memorization, validation]
created: '2026-12-18'
updated: '2026-12-19'
metric_mode: max
reason: 'Dropped by the user on 2026-12-19 to spend the remaining effort on raising
  the val AUC; the study stopped at step 3 (q017 ran; its six runs were not analyzed).
  What was measured stands: 22,837 validation rows (4.57%) have a byte-identical training
  row, worth 0.00067 of E028''s val AUC.'
---

## Symptom
Found on 2026-12-18 by the analysis of E033 (`analysis/e033_symmetry_average.py`, section 5: a 64-bit hash of each
row's bytes, every match confirmed row by row; validation and training rows only). An independent count the same day
(row hash, 2,000 matched pairs compared byte by byte, all equal) gave the same numbers:
- 22,837 of the 500,000 validation rows (4.57%; 9.72% of the validation backgrounds) are byte-identical to a training
  row. All are background, and every twin carries the same label.
- Within the 10M training rows, 458,594 rows (4.59%; 9.76% of the training backgrounds; no signal) sit in 224,644
  pairs and 3,102 triples of identical rows.
- The raw file holds the repeated lines verbatim (lines 9,927,617 and 10,000,009 of `data/raw/HIGGS.csv.gz` are the
  same line, label included), so the repetition comes from the source data, not from `higgs.data prepare`.
- The test rows were not read. If the repetition runs through the file as it does through the training and validation
  rows, about 4.6% of the test rows have a training twin too.

Effect on E028 (kept 1-epoch EMA, five seeds), found by E033: on all rows E028's val AUC is 0.00067 above its AUC on
the 477,163 rows without a training twin (0.89789-0.89828 there; SD over seeds 0.00005; evaluation SE about 0.0001,
since the difference rests on which 22,837 backgrounds are duplicated). It equals the duplicates' share of the
validation backgrounds, 9.72%, times the 0.0069 by which the positives-against-duplicated-backgrounds AUC exceeds the
positives-against-other-backgrounds AUC. On E033's transformed copies of the events (azimuths rotated or reflected,
pseudorapidities reflected), which the network has not seen in that orientation, that excess falls to 0.0047, so
about 0.0002 of the 0.00067 (0.0972 × 0.0022) is tied to the events' orientation, as memorization of the training
twins would be. The other 0.00046 persists on the copies, through memorization via the 17 columns the
transformations leave unchanged or because these events are easier to separate; these data do not tell which. The
measurements below split it (Diagnosis, second item).

Measured on 2026-12-18 by `analysis/i007_duplicates.py` (training and validation rows only; networks scored on the
CPU, each of the 138 checkpoints checked against its run's files, the 133 with a stored val AUC to within 1e-5, all
passed). Output: `reports/I007-uci-higgs-repeats-background-events-acro/data/i007_duplicates.txt` and `.json`;
figures `i007-where`, `i007-auc-nodup` and `i007-features` in that report's `figures/`, drawn from the JSON by
`analysis/i007_figures.py`.
- Section a, where the repeated rows sit. The 10.5M visible rows hold 250,626 groups of byte-identical rows (247,034
  pairs, 3,592 triples, none larger; 504,844 rows, all background). By their members' splits (T training, V
  validation) the groups match every copy placed at a uniformly random row: TT 224,180 (224,067 expected), TV 22,323
  (22,407), VV 531 (560), and the triples alike (chi-square p 0.39 for the pairs, 0.89 for the triples). The share of
  the backgrounds that are repeated is the same along the file (10.23% overall, 9.87% to 10.59% per 100,000-row
  window, homogeneity p 0.25), and the offsets between twins follow uniform placement (KS 0.0011, p 0.91; no block of
  consecutive rows is copied). Pairs closer than 10,000 rows are slightly more frequent than uniform placement gives
  (530 against 470), pairs closer than 1,000 rows are not (49 against 47). Drawn with replacement from a pool, the
  backgrounds would show 9,183 triples and 256 quadruples; there are 3,592 and none.
- Uniform placement over all 11M rows predicts about 22,919 test rows (4.58%) with a training twin and 1,168 with a
  validation twin. This is a model's prediction; the test rows were not read.
- Section b, the repeated backgrounds are not a special region. Kolmogorov-Smirnov distance per column between the
  22,837 duplicated validation backgrounds and the other 212,052: at most 0.0112 (jet2_pt), 2 of the 28 columns above
  the 5% critical value 0.0095 (1.4 expected by chance), none above the Bonferroni value 0.0130. Between one row per
  group and the 4,430,540 backgrounds that appear once: at most 0.0035 (jet2_eta), 1 column above the 5% value
  0.0028, none above the Bonferroni value 0.0038. The b-tag levels' shares agree to the third decimal (chi-square p
  0.75 to 0.93). Each column alone, as a score oriented to separate the positives from the other backgrounds,
  separates them from the duplicated backgrounds about as well: differences -0.0050 to +0.0043 on the validation rows
  (|z| at most 2.54, 2 of 28 above 1.96, 1.4 expected), the seven masses -0.0018 to +0.0023 (3 of 7 positive).

Metric: `auc_nodup` (higher is better), the val AUC on the validation rows without a byte-identical training row, read
next to the val AUC on all rows. It is not logged by the training code yet.

## Diagnosis
What the twins affect, as far as measured on 2026-12-18 (`analysis/i007_duplicates.py`, sections c-e). Below,
s1 - v0 is how much higher the AUC of the validation positives is against training backgrounds seen once per epoch
than against the validation backgrounds without a twin: the network's memorization of ordinary training rows.
w = 0.0972 is the duplicates' share of the validation backgrounds.
- Every validation number of the project, in step with how much the network memorizes. Over the 134 checkpoints read
  in section c (E003's DN every 50 epochs and at its stop; E022, E028 and E029 kept and final; the I006 screen kept
  and at epoch 40), all rows minus the rows without a twin equals 1.02 × w × (s1 - v0) + 0.00005 (correlation 0.999).
  At the kept checkpoints it is 0.00021 for E003's DN (SD 0.00004) and 0.00053 to 0.00070 for the eight modern
  networks (lowest with the stronger decay of E036 and E037); at E028's final weights it is 0.00297, at the I006
  control's epoch-40 EMA 0.00205. Selection on validation, including the rule that keeps an EMA at its best val AUC,
  therefore favors memorization slightly. This bears on I006 (late memorization).
- Memorized rather than easier (section c, the excess split; section b). The duplicated validation rows read like the
  training rows they copy. For E028 their excess of 0.0069 splits into 0.00596 of memorization measured on ordinary
  training rows (0.98 × (s1 - v0)), 0.00090 of remainder at equal exposure (0.98 × (v1 - s1): the duplicated rows
  with one training twin against ordinary training backgrounds, both seen once per epoch; SE 0.0010) and 0.00007 from
  the 464 rows with two training twins. Of the 0.00067, 0.0972 × 0.00596 = 0.00058 is therefore memorization of this
  kind. Memorization makes up 0.82 to 0.91 of the excess in every modern network, as given and on the copies, and
  0.69 (0.61 on the copies) in E003's DN. On E033's copies ordinary training rows keep part of their memorization too
  (s1 - v0 0.0039 against 0.0061 as given), and per copy the excess and s1 - v0 fall together (correlation 1.00 over
  the eight): least on the azimuthal reflection (0.0059 and 0.0050), most on the three copies that change both the
  azimuths and the pseudorapidities (0.0037-0.0045 and 0.0031-0.0038). Of the 0.00046 that persists on the copies,
  0.0972 × 0.00385 = 0.00037 is memorization and 0.0972 × 0.00084 = 0.00008 the remainder. v1 - s1 is +0.0004 to
  +0.0010 at every kept, final and epoch-40 checkpoint, whether the network memorizes little or much (E028's final
  weights: s1 - v0 0.0294, v1 - s1 0.0009); in E003's DN it is +0.00018 and -0.00004 at epochs 200 and 250 and +0.0006
  to +0.0008 from epoch 300 on. It is within one SE of zero, and that SE is set by which rows are duplicated and is
  shared by all the networks, so the remainder may be noise of these rows or a slight advantage of these events that
  a well-trained network uses. Networks that never saw the twins (four one-epoch runs on the first 3M training rows,
  val AUC 0.803-0.812) read the duplicated validation rows whose twins lie outside those rows like other backgrounds
  (-0.00018, +0.00112, -0.00065, -0.00039; SE 0.0018), and section b finds no column in which the duplicated
  backgrounds differ beyond chance. These argue against easier events and for memorization that weakens as a copy
  moves away from its training twin. A network trained without the 23,276 training rows that have a validation twin
  (section e) is the decisive test.
- The project's comparisons (section d) keep their outcomes without the twins, and no difference changes sign. E028
  against E022: rule 2 passes on both (paired +0.00740 [+0.00519, +0.00960] on all rows, +0.00729 [+0.00523,
  +0.00936] without). The kept EMA beats the final weights on both (E022 +0.00364 and +0.00412; E028 +0.01771 and
  +0.02000; E029 +0.01040 and +0.01181). E029 against E028: +0.00020 (p 0.013) on all rows, +0.00027 (p 0.003)
  without. E031's ensemble gain: +0.00237 and +0.00238; E033's eight-copy gain: +0.00094 and +0.00113. The I006
  control rule is informative on both (drop 0.00932 ± 0.00045 and 0.01069 ± 0.00056), and every arm is refuted on both
  (drop against the control: E036 -0.00747 and -0.00848, E037 -0.00754 and -0.00855, E038 +0.00012 on both, E039
  +0.00263 and +0.00295); on all rows the script reproduces `analysis/i006_screen_readout.py`. Because the twins favor
  the memorizing checkpoints, on all rows they understate the late decline: by 0.0023 for E028's kept EMA against its
  final weights and by 0.0014 for the I006 control's drop (without twins a lower bound, read between the epochs chosen
  on all rows).
- Comparisons with the paper. The paper used the same file and split, so its test AUCs contain the same twins; test
  differences between models that memorize to different degrees contain part of the twins' effect. On validation,
  E028 leads E003's DN, the reproduction of the paper's network, by 0.01571 on all rows and by 0.01525 without the
  twins.
- E033. Single transformed copies lose val AUC mostly through the twins (mean change -0.00028 on all rows, -0.00006
  without them), and the eight-copy gain is larger without them (+0.00113 ± 0.00011 against +0.00094 ± 0.00009), as
  it is for all nine networks read (section c).
- E032. The teachers' targets on the repeated training rows carry their fit to those rows.
- The within-training repeats (section e). The 10M training rows hold 9,769,152 distinct events, and 227,746
  backgrounds (5.10% of the distinct ones) carry weight 2 or 3. That moves the training prior by +0.050 in log-odds
  toward background (47.01% of the rows, 45.75% of the distinct events), which shifts the networks' probabilities but
  no AUC, and lowers the backgrounds' effective sample size under these weights (Kish) to 4,274,954, 4.4% below the
  4,469,647 distinct backgrounds. Since the repeated events are not a special region (section b), the weights act as
  random up-weighting, not as a pull toward a region. Memorization grows with exposure: for E028, training backgrounds
  seen once, twice and three times per epoch read 0.00608, 0.01202 and 0.01698 above the unseen ones (E003's DN
  0.00155, 0.00355, 0.00532). The within-training repeats reach the validation numbers only through the validation
  twins.

Open: the test split's share (counting it reads test rows, so it needs a registered access, the user's decision);
the remainder at equal exposure (a network trained without the twins would tell); where the repetition comes from.
The evidence of section a points to the assembly of the background sample before the file was shuffled: only
backgrounds repeat, at most three times, with fewer triples than drawing with replacement gives and no quadruples,
and the copies are spread over the file as a global shuffle spreads them. It does not identify the mechanism (event
generation or the assembly of the file).

## Literature
Phrasings for the search (2026-12-18, step 2). The symptom: exact duplicate rows shared between the training,
validation and (probably) test splits of a public benchmark; train-test overlap, leakage or contamination; repeated
training examples. The mechanism: memorization of training rows that scales with exposure (count of repeats), so that
evaluation on rows overlapping training rewards memorizing models and model selection on such rows favours them. Terms
of other fields for the same thing: near-duplicate test images (image benchmarks), benchmark or test-set contamination
and deduplication of training data (language models), code duplication (models of code), duplicate events in Monte
Carlo samples (particle physics), data leakage in tabular benchmarks, the generalization gap measured on seen against
unseen samples, and memorization as a function of the number of duplicates. Fixes to look for: deduplicated evaluation
splits and reporting on them, deduplication or reweighting of the training rows, model selection on deduplicated
validation rows, and measured effects of each on accuracy, AUC or memorization.

Searches made (2026-12-18, literature-scout; every query in `memory/literature/queries.jsonl`): arXiv under the
phrasings above, citations of arxiv:1402.4735 on Semantic Scholar and INSPIRE filtered for duplicates and leakage, and
citations of arxiv:1902.00423 and arxiv:1812.06469; no particle-physics paper was carded. 10 papers carded and 2
existing cards given claims, all 12 verified (`labmind lit verify`: all VERIFIED). None studies duplicates in HIGGS or
in simulated collision events, and none reports the HIGGS duplicates; TabR trains on a 98K-row OpenML version of HIGGS
("Higgs Small") without discussing duplicates (arxiv:2307.14338, appendix l.1576); TabReD's audit lists 11 of 100
tabular datasets with leakage; its 940,160-row OpenML version of HIGGS (24 features) is not among them, and the audit
does not say whether its duplicates were checked (arxiv:2406.19380, l.339 and appendix l.3059-3065). Evidence used:
the metric without cross-set duplicates is what a user meets under the true distribution, and comparing one model's
metric with and without them is the correct estimate of their effect (arxiv:1812.06469, Sec. Terminology, Table
`tbl:userImpact`: accuracy 55.1 ± 0.4 with, 49.1 ± 0.4 without, 49.2 ± 0.4 with the training set deduplicated too);
duplicated CIFAR test images and their replacement (arxiv:1902.00423, Table `tbl:performance`: error +0.30 to +0.52
points on CIFAR-10); ranking changes under duplicate-free licence-plate test sets, duplicates removed rather than
replaced (arxiv:2304.04653, Sec. Results); 4.6% of C4 validation examples with a near-duplicate in training and the
argued selection bias (arxiv:2107.06499, Sec. Train / Test Set Leakage, Introduction); exact same-label copies in
tabular benchmarks and reweighting as a prior shift (arxiv:2612.00810, Table `tab:dup`, four tree-ensemble detectors,
boosted ones the exception for the prior-shift reading); per-stratum reporting by overlap (arxiv:2008.02637,
Abstract); duplicates drawn 70:30 from two classes skewing an SVM's boundary toward the less-duplicated class, uniform
ones raising CIFAR-10 accuracy from 70.72% to 74.12% at a 30% duplication rate by the text, 74.65 in its figure
(arxiv:2504.00638); seen against unseen test examples from one distribution, the analogue of the excess
(arxiv:2203.08242, Sec. Our Method); regeneration growing over training for a 117M-parameter model (arxiv:2202.06539,
Sec. Effect of Increasing Epochs); the leakage taxonomy (arxiv:2207.07048, L1.4). Report section 2 has the table.

## Candidate fixes
1. F1, report `auc_nodup` beside the AUC on all rows (arxiv:1812.06469, arxiv:2008.02637, arxiv:1902.00423,
   arxiv:2304.04653, arxiv:2107.06499, arxiv:2612.00810). Fits the diagnosed mechanism: the twins behave like a
   uniform random sample of the backgrounds, so the AUC without them estimates the AUC on unseen events without bias.
   No training. Adopted 2026-12-18 (decision log); step 3 logs it at every validation evaluation.
2. F2, select checkpoints and models on `auc_nodup` (arxiv:2107.06499, Introduction, argued; arxiv:2202.06539).
   Addresses the selection bias toward memorizing checkpoints measured in Diagnosis. No training; a second kept
   checkpoint per EMA. Tested in step 3 on the screen's per-epoch logs.
3. F3, train without the 23,276 training rows that have a validation twin (arxiv:1812.06469, Table `tbl:userImpact`).
   The training-side counterpart of F1: if memorization is the whole effect, `auc_nodup` stays and the AUC on all rows
   falls to within about 0.0001 of it. One run per seed; it changes the paper's training rows, so it is an analysis
   arm. Tested in step 3, one arm.
4. F5, disclose the duplicates and their handling in every report (arxiv:2207.07048, L1.4 and model info sheets).
   Adopted (E033's report, I007's report).
5. F4, deduplicate within training or weight each copy 1/c (arxiv:1812.06469, Best Practices; arxiv:2107.06499;
   arxiv:2504.00638; arxiv:2612.00810, tree ensembles). Set aside: it reaches only the 464 validation rows with two
   training twins (0.00007 of E028's 0.0069 excess), and the prior shift it undoes moves no AUC.
6. Replace the twins with fresh events (arxiv:1902.00423, ciFAIR). Not applicable: it needs new events from the
   authors' generator chain, and arxiv:2304.04653 built duplicate-free splits rather than replacing duplicates, for
   fear of selection bias or domain shift.

## Resolution Closed as wontfix on 2026-12-19 by the user's decision, to spend the remaining effort on raising the val
AUC. The study stopped at step 3: q017's six runs (`i007-control/92e932d6a4-s1` to `-s3`,
`i007-drop-val-twins/e21f9a8fbb-s1` to `-s3`) completed on 2026-12-19 and were not analyzed, and E042-E044 are
abandoned. What was measured stands (Symptom, Diagnosis; report sections 1-3). Validation comparisons go back to the
AUC on all rows, which includes the twins; the twin readouts stay in the code, off by default
(`runtime.twin_readouts`, `data.drop_val_twins`).
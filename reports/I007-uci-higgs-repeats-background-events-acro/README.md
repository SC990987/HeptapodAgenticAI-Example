# UCI HIGGS repeats background events across its splits: 4.6% of validation rows are byte-identical to training rows

<!-- labmind:begin facts -->
This report documents issue [I007-uci-higgs-repeats-background-events-acro](../../memory/issues/I007-uci-higgs-repeats-background-events-acro.md), which has status wontfix and severity medium. The study is at step 3 of 6 of the fix workflow (fix experiments). Steps 1 and 2 are done (problem and evidence; fixes from the literature), and steps 4 to 6 remain (best fix and memory update; final model; final report).

The problem is measured by `val_auc_nodup` (higher is better), read at the checkpoint that `val_auc` selects. The primary metric is `val_auc` (higher is better), and models are selected on validation data only. The study's experiments are [E042](../../memory/experiments/E042-i007-screen-control-e035-s-recipe-with-t.md) (screening, abandoned), [E043](../../memory/experiments/E043-i007-f3-train-without-the-23-276-trainin.md) (screening, abandoned), and [E044](../../memory/experiments/E044-i007-f2-select-each-ema-s-epoch-on-the-a.md) (screening, abandoned). None of the runs in this report has been evaluated on the test set.

The tables, figures, reproducibility record and references are generated from the run records and memory by `labmind writeup I007-uci-higgs-repeats-background-events-acro` (labmind 0.2.0, 2026-12-19); the rest of the text is kept when they are refreshed.
<!-- labmind:end facts -->

## Summary UCI HIGGS repeats some background events verbatim, and the copies fall in every split: 22,837 validation
rows (4.57%, all background) are byte-identical to a training row. A network that memorizes its training rows scores
these twins better than other rows, which raises its validation AUC: by 0.00067 for E028, of which 0.00058 is
memorization (section 1). No project decision changed when the AUC was read without the twins. No paper found in the
search reports these repeats; reading the AUC without the twins and disclosing them were adopted, and selecting on the
rows without twins (F2) and training without the training copies of validation rows (F3) went to a screen (sections 2
and 3). The study stopped at step 3 on 2026-12-19, by the user's decision to spend the remaining effort on raising the
validation AUC: the screen's six runs completed but were not analyzed (section 4 shows only labmind's generated table
of their logged AUCs), and the issue is closed as wontfix.

## 1. Problem and evidence
<!-- labmind:begin evidence -->
The issue also cites [E033](../../memory/experiments/E033-eight-copy-symmetry-averaging-of-e028-at.md), [E028](../../memory/experiments/E028-final-model-of-i003-i002-s-final-configu.md), `script:analysis/e033_symmetry_average.py`, and `script:analysis/i007_duplicates.py` as evidence.
<!-- labmind:end evidence -->

The UCI HIGGS file repeats some of its background events verbatim. Among the 10.5 million rows that the paper's
protocol uses for training and validation (rows [0, 10M) and [10M, 10.5M), `data.protocol: paper`), 504,844 rows fall
into 250,626 groups of byte-identical rows, 247,034 pairs and 3,592 triples, none larger, and every one of them is a
background event. 22,837 of the 500,000 validation rows (4.57%; 9.72% of the validation backgrounds) are
byte-identical to a training row, each with the label of its twin, and 458,594 training rows (4.59%) repeat within the
training rows. The repeated lines are in the source file itself: lines 9,927,617 and 10,000,009 of
`data/raw/HIGGS.csv.gz` are the same line, label included, so the repetition does not come from this project's
preparation of the data. The copies sit where uniformly random placement puts them (Figure 1). By their members'
splits the groups match placement at random rows (training-training pairs 224,180 against 224,067 expected,
training-validation 22,323 against 22,407, validation-validation 531 against 560; chi-square p 0.39 for the pairs and
0.89 for the triples); the share of repeated backgrounds is the same along the file (9.87% to 10.59% per 100,000-row
window, homogeneity p 0.25); and the offsets between twins follow uniform placement (Kolmogorov-Smirnov distance
0.0011, p 0.91), with no block of consecutive rows copied. Drawing the backgrounds with replacement from a pool would
give 9,183 triples and 256 quadruples; there are 3,592 and none. The repeated backgrounds are not a special region of
the feature space either (Figure 2): the largest per-column Kolmogorov-Smirnov distance between the 22,837 duplicated
validation backgrounds and the other 212,052 is 0.0112 (jet2_pt), with 2 of 28 columns above the 5% critical value of
0.0095 (1.4 expected by chance) and none above the Bonferroni value of 0.0130, and each column alone, as a score,
separates the positives from the duplicated backgrounds about as well as from the others (differences −0.0050 to
+0.0043, |z| at most 2.54). The test rows were not read. Uniform placement over the whole file predicts about 22,919
test rows (4.58%) with a training twin; only a registered access to the test split can count them.

![Where the repeated rows sit](figures/i007-where.png)

Figure 1. (a) Share of the backgrounds in each 100,000-row window of rows [0, 10.5M) that have a byte-identical row
elsewhere in those rows (dots), with the overall share of 10.23% (line) and the 95% band for one share everywhere
(grey); the dotted line marks the first validation row. (b) Offsets between the two rows of each of the 247,034 pairs
(histogram) against the distribution that copies placed at uniformly random rows give (line). Drawn from
`data/i007_duplicates.json` by `analysis/i007_figures.py`. [PDF](figures/i007-where.pdf)

![The repeated backgrounds against the other backgrounds, column by column](figures/i007-features.png)

Figure 2. (a) Kolmogorov-Smirnov distance per column between the 22,837 duplicated validation backgrounds and the
other 212,052, with the 5% critical value (dashed) and the Bonferroni value for 28 columns (solid). (b) The same
between one row per group and the 4,430,540 backgrounds that appear once among all 10.5M visible rows. (c) Each column
alone as a score, oriented to separate the positives from the other backgrounds: AUC of the positives against the
repeated backgrounds minus against the others, with 95% intervals, on the validation rows (blue) and on all visible
rows, one per group (orange). [PDF](figures/i007-features.pdf)

The twins raise every validation AUC of the project, in step with how much the network memorizes its training rows
(Figure 3). The issue metric, `auc_nodup`, is the validation AUC on the 477,163 rows without a byte-identical training
row, read beside the AUC on all rows. For I003's final model, E028 (its kept 1-epoch EMA, five seeds), the AUC on all
rows is 0.00067 above `auc_nodup` (SD over seeds 0.00005; evaluation SE about 0.0001, since the difference rests on
which 22,837 backgrounds are duplicated). At the kept checkpoints the difference is 0.00021 for E003, the reproduction
of the paper's network, and 0.00053 to 0.00070 for the eight modern networks; at E028's final weights it is 0.00297.
Over 134 checkpoints of nine networks it equals 1.02 × w × (s1 − v0) + 0.00005 (correlation 0.999), where w = 0.0972
is the duplicates' share of the validation backgrounds and s1 − v0 is the AUC of the validation positives against
training backgrounds seen once per epoch minus that against validation backgrounds without a twin: the network's
memorization of ordinary training rows. E028's positives-against-duplicated-backgrounds AUC exceeds its
positives-against-other-backgrounds AUC by 0.0069; of that excess, 0.00596 is memorization measured on ordinary
training rows, 0.00090 a remainder at equal exposure (SE 0.0010) and 0.00007 the effect of the 464 rows with two
training twins, so 0.00058 of the 0.00067 is memorization. Memorization makes up 0.82 to 0.91 of the excess in every
modern network and 0.69 in E003, and it grows with exposure: for E028, training backgrounds seen once, twice and three
times per epoch read 0.00608, 0.01202 and 0.01698 above unseen ones. Networks trained for one epoch on the first 3M
training rows read the duplicated validation rows whose twins lie outside those rows like other backgrounds (−0.00018,
+0.00112, −0.00065 and −0.00039; SE 0.0018).

![All rows minus the rows without a training twin, across networks and checkpoints](figures/i007-auc-nodup.png)

Figure 3. (a) Validation AUC on all rows minus `auc_nodup` at each network's kept checkpoint (dots: seeds; bars:
mean): E003 and E022, E028 and E029 (five seeds each), and the five 40-epoch arms of I006's screen, E035-E039 (three
seeds each). (b) AUC of the validation positives against training backgrounds seen 0-3 times per epoch minus that
against unseen validation backgrounds, at the kept checkpoints (seed means), with the validation rows that have one
training twin (squares). (c) All rows minus `auc_nodup` against w × (s1 − v0) for 134 checkpoints of the nine
networks; the dashed line is equality. Drawn from `data/i007_duplicates.json` by `analysis/i007_figures.py`.
[PDF](figures/i007-auc-nodup.pdf)

No decision of the project changes on the rows without twins, and no difference changes sign
(`analysis/i007_duplicates.py`, section d). E028 leads I002's final model, E022, by +0.00740 [+0.00519, +0.00960] on
all rows and +0.00729 [+0.00523, +0.00936] without the twins; E031's ensemble gains +0.00237 and +0.00238; E033's
eight-copy mean +0.00094 and +0.00113; every arm of I006's screen is refuted on both slices. Because the twins favour
the checkpoints that memorize, they make I006's late decline look smaller: E028's kept EMA leads its final weights by
0.01771 on all rows and 0.02000 without the twins, and the I006 control's `auc_ema1_drop` is 0.00932 and 0.01069. The
diagnosis ruled out an artefact of the hash (every match confirmed on the rows themselves and, for one pair, in the
raw file), repetition in blocks of rows (Figure 1) and a special region of the feature space (Figure 2), and it
checked all 138 checkpoints it read against their runs' files (the 133 with a stored validation AUC to within 1e-5).
Three questions stay open: the test split's share, which needs a registered access; the remainder at equal exposure,
which a network trained without the 23,276 training rows that have a validation twin would settle; and the origin of
the repetition, for which the placement points to the assembly of the background sample before the file was shuffled,
without identifying the mechanism.

## 2. Fixes from the literature
The search ran on arXiv through `labmind lit search` under the phrasings in the issue's Literature section:
near-duplicate test images in image benchmarks, training-data deduplication and test-set contamination in language
models, code duplication in models of code, duplicate events in Monte Carlo samples, and leakage from duplicates in
tabular benchmarks. It also searched the papers that cite the HIGGS paper, on Semantic Scholar and INSPIRE, for
duplicates and leakage, and the papers that cite the CIFAR and code-duplication studies below; every query is logged
in `memory/literature/queries.jsonl`. Ten papers were carded, two existing cards gained claims, and all twelve were
verified against arXiv. None of them studies duplicates in HIGGS or in simulated collision events, and the
particle-physics queries yielded no paper to card. Two use HIGGS without discussing duplicates. TabR trains on a
98K-row OpenML version of it, "Higgs Small" [@Gorishniy2023TabRTD, Appendix, Sec. Benchmarks]. TabReD's audit of 100
tabular datasets finds leakage in 11, which "stems from data preparation errors, near-duplicate instances or
inappropriate data splits used for testing"; the audit includes a 940,160-row OpenML version of HIGGS, does not list
it among the 11, and does not say whether its duplicates were checked [@Rubachev2024TabReDAP, Sec. A closer look at
the existing tabular ML benchmarks, and Appendix, Detailed Academic Datasets Overview]. The papers below therefore say
what to do; how large the effect is here comes from section 1 alone.

| Fix | Source | Mechanism it addresses | Reported effect and setting | Cost here | Decision |
| :-- | :-- | :-- | :-- | :-- | :-- |
| F1. Report the AUC on the validation rows without a training twin (`auc_nodup`) beside the AUC on all rows | [@Allamanis2018TheAE, Sec. Terminology and Table `tbl:userImpact`]; [@Lewis2020QuestionAA, Abstract and Table `main_results_table`]; [@Barz2019DoWT, Sec. Duplicate Statistics and Table `tbl:performance`]; [@Laroca2023DoWT, Sec. Results]; [@Lee2021DeduplicatingTD, Sec. Train / Test Set Leakage]; [@Li2026Prior, Table `tab:dup`] | The twins' memorization bonus in every validation number | A neural language model of JavaScript code, five random splits: accuracy 55.1 ± 0.4 with cross-set duplicates in the test set, 49.1 ± 0.4 without. Open-domain question answering, test sets split by their overlap with training: "all models perform dramatically worse on questions that cannot be memorized from training sets". CIFAR-10: 3.25% of the test images have a duplicate in the training set or within the test set, and replacing them raises the error of six networks by 0.30 to 0.52 points. Licence plates (AOLP): error rates "more than twice as high" under the duplicate-free protocols, and the best model under AOLP-B reached only the third-best result under AOLP-Fair-B. C4: 4.6% of the validation examples have a near-duplicate in training. Three intrusion-detection benchmarks, on the authors' stratified splits before de-duplication: 13% to 44% of the test flows have their seven raw features and label in the training set | No training; a mask built from the training and validation rows | Adopted; logged at every validation evaluation from step 3 on |
| F2. Select checkpoints and models on `auc_nodup` | [@Lee2021DeduplicatingTD, Introduction]; [@Kandpal2022DeduplicatingTD, Sec. Effect of Increasing Epochs and Fig. `fig:epochs`] | Selection that favours the checkpoints that memorize | Argued for language models, where overlap "biases model selection towards models and hyperparameters that intentionally overfit their training datasets", not measured. For a 117M-parameter language model, the regeneration rate of training sequences rises over training at nearly all levels of duplication; the figure's caption puts twice as many epochs at about three times as many regenerations | No training; a second kept checkpoint per weight EMA | Tested in step 3, on the screen's logs |
| F3. Train without the 23,276 training copies of validation rows | [@Allamanis2018TheAE, Table `tbl:userImpact`] | The twins' exposure in training | The code model trained and tested on the deduplicated corpus: accuracy 49.2 ± 0.4, against 49.1 ± 0.4 when only the test set is deduplicated | One run per seed; it changes the paper's training rows, so it runs as an analysis arm | Tested in step 3, one arm |
| F4. Deduplicate within the training rows, or weight each copy by 1/c in the loss | [@Allamanis2018TheAE, Sec. Best Practices]; [@Lee2021DeduplicatingTD, Table `tab:memorizations_no_prompt`]; [@Aghabagherloo2025ImpactOD, Secs. Non-uniform Duplication and Results and Observations in Standard Model]; [@Li2026Prior, Secs. Detectors and Gains move the decision boundary, not the ranking] | The extra exposure of rows seen two or three times per epoch, and the prior shift of a class repeated more often | Language models emit memorized training text about ten times less often after deduplication. An RBF-SVM on synthetic data: duplicates drawn 70:30 from the two classes skew the decision boundary toward the less-duplicated class, and overall accuracy falls from 0.76 to 0.72 at a duplication rate (D-rate) of 40. On CIFAR-10, uniform duplicates raise test accuracy from 70.72% to 74.12% at a D-rate of 30 by the text (its figure plots 74.65 there), "a modest 3% increase" in the authors' words, and to 75.11% at 60. Four tree-ensemble intrusion detectors: class weighting and random oversampling, which duplicates rare-class rows, move rare-class PR-AUC by at most 0.05, with both signs, and reweighting "acts like a partial prior shift"; the boosted detectors are the exception, where both raise PR-AUC by 0.02 to 0.04 with XGBoost | One run per seed | Set aside (below) |
| F5. Disclose the duplicates and how they are handled | [@Kapoor2022Leakage, Sec. Towards a solution: A taxonomy of data leakage; Table `table:survey`; Appendix, Model info sheets] | How a reader can judge the reported numbers | Leakage type L1.4, "Duplicates in datasets", marked for 3 of the 20 surveyed papers; model info sheets ask whether a dataset holds duplicates and how they are handled | None | Adopted (E033's report and this one) |
| Replace the twins with fresh events | [@Barz2019DoWT, Sec. The Duplicate-Free ciFAIR Test Dataset]; [@Laroca2023DoWT, Sec. Duplicate-Free Splits for the AOLP and CCPD Datasets] | The twins themselves | ciFAIR replaces each duplicated test image with a new image that is not a duplicate of any of its three nearest neighbours in the training and test sets. The licence-plate study builds duplicate-free splits instead (AOLP-Fair-B keeps the training set and removes the duplicated test images), since it "cannot replace the duplicates with new images due to the risk of selection bias or domain shift" | New simulated events from the authors' generator chain | Not applicable |

F1 and F5 change no model and are adopted. From now on every validation comparison reads `auc_nodup` beside the AUC on
all rows (agenda, decision log of 2026-12-18); the AUC on all rows stays the number comparable with the paper, whose
test rows are expected to hold twins as well (section 1). Allamanis gives the reason to prefer the duplicate-free
number: the metric on a test set without duplicates "is equivalent to the performance observed by a user who is using
a machine learning model under the true data distribution" [@Allamanis2018TheAE, Sec. Terminology], and the events a
classifier meets in use, recorded collisions, are not copies of its simulated training events; whether new events from
the same simulation chain could repeat old ones depends on where the file's repeats come from, which is open (issue
I007, Diagnosis). The HIGGS twins behave like a uniform random sample of the backgrounds (section 1), so the AUC
without them estimates the AUC on unseen events without bias, from 4.6% fewer rows, and needs no replacement.
Allamanis also calls the comparison of one trained model's metric with and without the cross-set duplicates
"technically correct" as an estimate of the duplicates' effect, because models trained on different sets cannot
separate learning from more data from the effect of duplication (same section); the gap between the AUC on all rows
and `auc_nodup` in section 1 corresponds to that comparison, except that both numbers keep the validation rows that
repeat each other (531 pairs), which Allamanis's test sets reduce to one copy each. Magar and Schwartz measure
contamination as the difference in performance between test examples placed in the pretraining data and examples drawn
from the same distribution and left out [@Magar2022DataCF, Sec. Our Method]; that difference corresponds to the excess
of section 1, and the gap between the two AUCs is the excess times the twins' share of the validation backgrounds.

F2 and F3 are tested in step 3. F2 needs `auc_nodup` at every epoch, which the training code does not log yet. F3 is
the training-side counterpart of F1: it removes 0.23% of the training rows, and if memorization is the whole effect,
it leaves `auc_nodup` where it is and brings the AUC on all rows to within about 0.0001 of it, since the part of
E028's gap that section 1 does not attribute to memorization is 0.00009. By Allamanis's argument, a change in
`auc_nodup` under F3 would mix the loss of those rows with the loss of the twins' exposure. F4 is set aside. The extra
exposure it removes reaches only the 464 validation rows with two training twins, 0.00007 of E028's excess of 0.0069
(section 1). Its other effect is on the training prior: the repeated backgrounds move it by +0.050 in log-odds toward
background (`analysis/i007_duplicates.py`, section e), and because they are a uniform sample of the backgrounds, they
change the prior and not the shape of the background distribution. A prior shift moves every logit of the optimal
classifier by one constant and leaves its AUC unchanged; in Li and Liu's intrusion-detection study, repeating the rows
of one class acts mainly at the decision threshold, except with the boosted detectors, while Aghabagherloo and
colleagues measure their SVM's boundary shift by accuracy alone (F4). For the paper's own network the effect of the
twins is small: E003, its reproduction, reads 0.00021 higher on all validation rows than on `auc_nodup`, a tenth of
the standard deviation of 0.002 over five random initializations that the paper reports for that network
[@Baldi2014Searching, Table `tab:auc`].

## 3. Experiments
<!-- labmind:begin experiments -->
| Experiment | Title | Stage | Status | Result | Runs | Queue | Hypothesis |
| :-- | :-- | :-- | :-- | :-- | --: | :-- | :-- |
| [E042](../../memory/experiments/E042-i007-screen-control-e035-s-recipe-with-t.md) | I007 screen control: E035's recipe with the AUC without twi… | screening | abandoned | pending | 3 runs (found through its queue) | `queue/q017-i007-screen.yaml` | Logging the AUC without twins changes nothing in training: the control reruns E035, and its logged auc_ema1_nodup at each seed's kept 1-epoch EMA equals an independent CPU readout of the same checkpoint within 1e-5 (exp… |
| [E043](../../memory/experiments/E043-i007-f3-train-without-the-23-276-trainin.md) | I007 F3: train without the 23,276 training rows that have a… | screening | abandoned | pending | 3 runs (found through its queue) | `queue/q017-i007-screen.yaml` | If memorization of the twins' training copies makes the whole gap between the val AUC on all rows and auc_nodup, training without those copies closes it: at the kept 1-epoch EMA the gap falls from the control's (about 0… |
| [E044](../../memory/experiments/E044-i007-f2-select-each-ema-s-epoch-on-the-a.md) | I007 F2: select each EMA's epoch on the AUC without twins | screening | abandoned | pending | 0 runs | `queue/q017-i007-screen.yaml` | Within a run the twins' bonus grows with training, so selecting the 1-epoch EMA's epoch on all rows picks the same epoch as selecting on the AUC without twins or a later one, and a later pick costs auc_nodup on held-out… |

Each decision rule is written in the experiment record (linked above), before the runs.
<!-- labmind:end experiments -->

The screen runs at the fidelity of I006's screen, whose control E035 already has a measured gap between the AUC on all
rows and `auc_nodup` (0.00068 ± 0.00003 at its kept 1-epoch EMA, three seeds; `analysis/i007_duplicates.py`): the full
protocol data (training rows [0, 10M), all 500,000 validation rows), 40 epochs of I003's final configuration (a 5x512
SiLU MLP with BatchNorm, AdamW at 4e-3, weight decay 2e-2 on all six weight matrices, batch 1,024, cosine schedule),
and seeds 1-3. The control, E042, reruns E035 with I007's readouts switched on: at every validation evaluation, for
the live weights and the 1- and 5-epoch weight EMAs, the AUC on the 477,163 validation rows without a training twin
(`auc_nodup`), and the AUCs on two fixed halves of the validation rows, stratified by label and twin status, on all
their rows and without twins. Only runtime keys change, so E042 trains under E035's training hash (92e932d6a4). F3,
E043, differs from the control only by `data.drop_val_twins: true`: the 23,276 training rows with a byte-identical
validation row are removed before training, and both arms are read on the same 477,163 rows. F2, E044, has no runs of
its own. On E042's logs, each EMA's epoch is picked on one half of the validation rows by the AUC on all its rows and
by the AUC on its rows without twins, both picks are read by `auc_nodup` on the other half, and the halves swap. Queue
`queue/q017-i007-screen.yaml` holds the six runs, about 31 min each alone on the GPU and 3.1 h in all;
`analysis/i007_screen_readout.py` applies the rules and passed a self-test on fake runs (55 checks) before any run.
There is no test evaluation.

The rules were written before any code. The control is informative if, on every seed, the logged `auc_ema1_nodup` of
the kept 1-epoch EMA agrees within 1e-5 with an independent CPU readout of the same checkpoint (E042). F3 is supported
if, at the kept 1-epoch EMA and averaged over seeds 1-3, the gap between the AUC on all rows and `auc_ema1_nodup` is
at most 0.0002 and `auc_ema1_nodup` is no more than 0.0002 below the control's; refuted if the gap is at least 0.0004
or `auc_ema1_nodup` is more than 0.0003 below the control's; inconclusive otherwise (E043). Its prediction is a gap of
about 0.0001, and a lead of the control on all rows of about 0.0006 that `auc_nodup` does not show: the bias of
choosing between two configurations on all rows. F2 has no effect if the two rules pick the same epoch in at least 5
of the 6 seed-folds; otherwise it helps or hurts if the mean held-out difference in `auc_ema1_nodup`, the pick without
twins minus the pick on all rows, is positive or negative by more than twice its standard error over seeds (E044). The
expected effect is below 0.00005: E028's gap grew from 0.00067 at its kept 1-epoch EMA (epochs 70-75) to 0.00297 at
its final weights (epoch 120), about 0.00005 per epoch, so selection on all rows rewards later epochs only a little
more than selection on `auc_nodup` does.

## 4. Results
<!-- labmind:begin results -->
### Screening

The baseline is E042 (I007 screen control: E035's recipe with the AUC without twins logged at every r…). Each value is the mean ± sample standard deviation over seeds of a run's best `val_auc`, the checkpoint that model selection keeps; `val_auc_nodup` is read at that same checkpoint. Δ is the difference from the baseline mean, with Welch's two-sided p-value where both sides have at least two seeds.

| Configuration | Experiment | Runs | val_auc | Δ vs. baseline | val_auc_nodup | Δ vs. baseline | Epochs | Time per run |
| :-- | :-- | :-- | --: | --: | --: | --: | --: | --: |
| E042 (baseline) | I007 screen control: E035's recipe with the AUC… | 3 completed | 0.8913 ± 0.0002 | – | 0.8903 ± 0.0002 | – | 40 | 30m26s |
| E043 | I007 F3: train without the 23,276 training rows… | 3 completed | 0.8905 ± 0.0002 | -0.0008 (p = 0.0063) | 0.8904 ± 0.0002 | +0.0001 (p = 0.42) | 40 | 30m14s |

E043 differs from the baseline E042 in `data.drop_val_twins` (`True` instead of `None`).

![Screening: val_auc by epoch](figures/screening-auc-curves.png)

Screening: `val_auc` by epoch. Mean over seeds (line) and ±1 standard deviation (band, where two or more seeds exist). [PDF](figures/screening-auc-curves.pdf)

![Screening: val_auc_nodup by epoch](figures/screening-auc_nodup-curves.png)

Screening: `val_auc_nodup` by epoch. Mean over seeds (line) and ±1 standard deviation (band, where two or more seeds exist). [PDF](figures/screening-auc_nodup-curves.pdf)

![Screening: comparison of configurations](figures/screening-comparison.png)

Screening: `val_auc` and `val_auc_nodup` by configuration. Each small dot is one seed; the large dot and whisker show the mean ± 1 standard deviation over seeds; the dashed line marks the baseline mean (grey). [PDF](figures/screening-comparison.pdf)

The table is also available as [CSV](tables/screening.csv), [Markdown](tables/screening.md) and [LaTeX](tables/screening.tex).
<!-- labmind:end results -->

The study stopped before its readout (`analysis/i007_screen_readout.py`). The table above is labmind's generated
summary of the six runs as logged (q017: `i007-control/92e932d6a4-s1` to `-s3`, `i007-drop-val-twins/e21f9a8fbb-s1` to
`-s3`): each run's best val AUC of the live weights, not the kept 1-epoch EMA that the rules read (issue I004). It is
shown as generated. No rule was applied, the control's agreement with an independent CPU readout was not checked, and
the screen was not analyzed further.

## 5. Best fix and final model
Not reached: no fix was chosen and no final model was trained for this issue.

## 6. Discussion and limitations
What remains is a bias in every validation AUC of the project: the 22,837 twin rows raise it in proportion to how much
a network memorizes its training rows (134 checkpoints, correlation 0.999; section 1), by 0.00067 for E028 and 0.00021
for E003's networks. A comparison between two networks that memorize to different degrees carries part of that
difference, and the test split is expected to hold about 22,919 twins (4.58%) of its own, which were never counted.

## 7. What changed in memory I007 is closed as wontfix with the user's reason (2026-12-19). E042, E043 and E044 are
abandoned, their runs left unanalyzed. The technique notes of the fixes stay untested. The agenda no longer lists I007
among the open issues or q017 in flight, and its decision log records the stop. The twin readouts stay in the code,
off by default (`higgs.twins`, `runtime.twin_readouts`, `data.drop_val_twins`).

## Reproducibility
<!-- labmind:begin provenance -->
Each run directory (`runs/<run id>/`, kept out of git) holds the run's exact config (`config.yaml`), its environment record (`meta.json`), its metrics and its checkpoints; `memory/experiments/runs.jsonl` keeps one compact record per run in git.

### Runs

| Run | Seed | State | Epochs | Training time | Code (git) | Device |
| :-- | --: | :-- | --: | --: | :-- | :-- |
| `i007-control/92e932d6a4-s1` | 1 | completed | 40 | 30m34s | `3f3e5ffb3e` with uncommitted changes | mps |
| `i007-control/92e932d6a4-s2` | 2 | completed | 40 | 30m31s | `3f3e5ffb3e` with uncommitted changes | mps |
| `i007-control/92e932d6a4-s3` | 3 | completed | 40 | 30m13s | `3f3e5ffb3e` with uncommitted changes | mps |
| `i007-drop-val-twins/e21f9a8fbb-s1` | 1 | completed | 40 | 30m25s | `3f3e5ffb3e` with uncommitted changes | mps |
| `i007-drop-val-twins/e21f9a8fbb-s2` | 2 | completed | 40 | 30m15s | `3f3e5ffb3e` with uncommitted changes | mps |
| `i007-drop-val-twins/e21f9a8fbb-s3` | 3 | completed | 40 | 30m03s | `3f3e5ffb3e` with uncommitted changes | mps |

### Configurations

| Config hash | Config file | Overrides |
| :-- | :-- | :-- |
| `92e932d6a4` | `configs/modern/i007_control.yaml` | none |
| `e21f9a8fbb` | `configs/modern/i007_drop_val_twins.yaml` | none |

### Re-running the experiments

Run ids are functions of config and seed, so in a clone at the recorded commit these commands re-create the runs; finished runs are skipped.

```
labmind queue run queue/q017-i007-screen.yaml
```

### Software and hardware

Software: Python 3.14.3, numpy 2.4.4, pandas 3.0.2, pyyaml 6.0.3, scikit-learn 1.8.0, scipy 1.17.1, torch 2.11.0 (6 runs). Hardware: Apple M5, Apple GPU (MPS) (6 runs). 6 runs started from a working tree with uncommitted changes; each of those run directories holds the exact diff as `code.diff`.

### Test-set evaluations

None of these runs has been evaluated on the test set (19 test-set evaluations in the whole project, from `memory/experiments/test_ledger.jsonl`).
<!-- labmind:end provenance -->

## References
<!-- labmind:begin references -->
The text cites 13 papers, listed in order of first citation; every entry comes from a paper card, and the BibTeX entries are in [references.bib](references.bib).

- Yury Gorishniy, Ivan Rubachev, Nikolay Kartashev, et al. (2023). *TabR: Tabular Deep Learning Meets Nearest Neighbors in 2023*. International Conference on Learning Representations (Semantic Scholar record). [arXiv:2307.14338](https://arxiv.org/abs/2307.14338). BibTeX key `Gorishniy2023TabRTD`; paper card [arxiv:2307.14338](../../memory/literature/papers/arxiv-2307.14338.md).
- Ivan Rubachev, Nikolay Kartashev, Yury Gorishniy, et al. (2024). *TabReD: Analyzing Pitfalls and Filling the Gaps in Tabular Deep Learning Benchmarks*. International Conference on Learning Representations (Semantic Scholar record). [arXiv:2406.19380](https://arxiv.org/abs/2406.19380). BibTeX key `Rubachev2024TabReDAP`; paper card [arxiv:2406.19380](../../memory/literature/papers/arxiv-2406.19380.md).
- Miltiadis Allamanis (2018). *The Adverse Effects of Code Duplication in Machine Learning Models of Code*. Proceedings of the 2019 ACM SIGPLAN International Symposium on New Ideas, New Paradigms, and Reflections on Programming and Software (Semantic Scholar record). [arXiv:1812.06469](https://arxiv.org/abs/1812.06469). BibTeX key `Allamanis2018TheAE`; paper card [arxiv:1812.06469](../../memory/literature/papers/arxiv-1812.06469.md).
- Patrick Lewis, Pontus Stenetorp, and Sebastian Riedel (2020). *Question and Answer Test-Train Overlap in Open-Domain Question Answering Datasets*. Conference of the European Chapter of the Association for Computational Linguistics (Semantic Scholar record). [arXiv:2008.02637](https://arxiv.org/abs/2008.02637). BibTeX key `Lewis2020QuestionAA`; paper card [arxiv:2008.02637](../../memory/literature/papers/arxiv-2008.02637.md).
- Björn Barz and Joachim Denzler (2019). *Do We Train on Test Data? Purging CIFAR of Near-Duplicates*. Journal of Imaging. 2020; 6(6):41. [arXiv:1902.00423](https://arxiv.org/abs/1902.00423). [doi:10.3390/jimaging6060041](https://doi.org/10.3390/jimaging6060041). BibTeX key `Barz2019DoWT`; paper card [arxiv:1902.00423](../../memory/literature/papers/arxiv-1902.00423.md).
- Rayson Laroca, Valter Estevam, Alceu S. Britto, et al. (2023). *Do We Train on Test Data? The Impact of Near-Duplicates on License Plate Recognition*. 2023 International Joint Conference on Neural Networks (IJCNN) (Semantic Scholar record). [arXiv:2304.04653](https://arxiv.org/abs/2304.04653). [doi:10.1109/IJCNN54540.2023.10191584](https://doi.org/10.1109/IJCNN54540.2023.10191584). BibTeX key `Laroca2023DoWT`; paper card [arxiv:2304.04653](../../memory/literature/papers/arxiv-2304.04653.md).
- Katherine Lee, Daphne Ippolito, Andrew Nystrom, et al. (2021). *Deduplicating Training Data Makes Language Models Better*. Annual Meeting of the Association for Computational Linguistics (Semantic Scholar record). [arXiv:2107.06499](https://arxiv.org/abs/2107.06499). BibTeX key `Lee2021DeduplicatingTD`; paper card [arxiv:2107.06499](../../memory/literature/papers/arxiv-2107.06499.md).
- Huiheng Li and Zikang Liu (2026). *Prior Shift in Disguise: Rethinking the Evaluation of Data Augmentation for Rare-Attack Network Intrusion Detection*. [arXiv:2612.00810](https://arxiv.org/abs/2612.00810). BibTeX key `Li2026Prior`; paper card [arxiv:2612.00810](../../memory/literature/papers/arxiv-2612.00810.md).
- Nikhil Kandpal, Eric Wallace, and Colin Raffel (2022). *Deduplicating Training Data Mitigates Privacy Risks in Language Models*. International Conference on Machine Learning (Semantic Scholar record). [arXiv:2202.06539](https://arxiv.org/abs/2202.06539). BibTeX key `Kandpal2022DeduplicatingTD`; paper card [arxiv:2202.06539](../../memory/literature/papers/arxiv-2202.06539.md).
- Alireza Aghabagherloo, Aydin Abadi, Sumanta Sarkar, et al. (2025). *Impact of Data Duplication on Deep Neural Network-Based Image Classifiers: Robust vs. Standard Models*. 2025 IEEE Security and Privacy Workshops (SPW) (Semantic Scholar record). [arXiv:2504.00638](https://arxiv.org/abs/2504.00638). BibTeX key `Aghabagherloo2025ImpactOD`; paper card [arxiv:2504.00638](../../memory/literature/papers/arxiv-2504.00638.md).
- Sayash Kapoor and Arvind Narayanan (2022). *Leakage and the Reproducibility Crisis in ML-based Science*. [arXiv:2207.07048](https://arxiv.org/abs/2207.07048). BibTeX key `Kapoor2022Leakage`; paper card [arxiv:2207.07048](../../memory/literature/papers/arxiv-2207.07048.md).
- Inbal Magar and Roy Schwartz (2022). *Data Contamination: From Memorization to Exploitation*. Annual Meeting of the Association for Computational Linguistics (Semantic Scholar record). [arXiv:2203.08242](https://arxiv.org/abs/2203.08242). BibTeX key `Magar2022DataCF`; paper card [arxiv:2203.08242](../../memory/literature/papers/arxiv-2203.08242.md).
- Pierre Baldi, Peter Sadowski, and Daniel Whiteson (2014). *Searching for Exotic Particles in High-Energy Physics with Deep Learning*. Nature Communications 5, 4308 (2014). [arXiv:1402.4735](https://arxiv.org/abs/1402.4735). [doi:10.1038/ncomms5308](https://doi.org/10.1038/ncomms5308). BibTeX key `Baldi2014Searching`; paper card [arxiv:1402.4735](../../memory/literature/papers/arxiv-1402.4735.md).
<!-- labmind:end references -->

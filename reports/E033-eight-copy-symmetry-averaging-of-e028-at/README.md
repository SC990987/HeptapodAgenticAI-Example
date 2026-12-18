# Eight-copy symmetry averaging of E028 at evaluation

<!-- labmind:begin facts -->
This report documents experiment [E033-eight-copy-symmetry-averaging-of-e028-at](../../memory/experiments/E033-eight-copy-symmetry-averaging-of-e028-at.md) (status completed, result supported, stage screening). Its hypothesis, recorded before the runs: Averaging each E028 seed's validation predictions (ema1_best) over the eight copies of every event made by rotating all azimuthal angles by pi, negating them and negating all pseudorapidities raises its val AUC by at least 0.0003; predicted +0.0003 to +0.0012, less than the five-seed ensemble's +0.00237 (E031) because copies of one network differ less than seeds.

The primary metric is `val_auc` (higher is better), and models are selected on validation data only. The runs in this report have been evaluated on the test set 5 times.

The tables, figures, reproducibility record and references are generated from the run records and memory by `labmind writeup E033-eight-copy-symmetry-averaging-of-e028-at` (labmind 0.2.0, 2026-12-18); the rest of the text is kept when they are refreshed.
<!-- labmind:end facts -->

## Summary
E028, I003's final model and the project's current best configuration (a 5x512 SiLU MLP with BatchNorm; validation AUC
0.89878 ± 0.00013 over five seeds at its kept checkpoint), was scored on eight copies of every validation event: the
event as given and its images under a rotation of all azimuthal angles by π, a reflection of all azimuthal angles, a
reflection of all pseudorapidities, and their combinations, each of which maps a collision event to one with the same
label. The mean prediction over the eight copies raises the validation AUC by +0.00094 ± 0.00009 (mean ± SD over the
five seeds; each seed gains +0.00084 to +0.00107, 17 to 19 paired DeLong standard errors), three times the 0.0003 that
the pre-registered rule required. Every single transformed copy reads below the events as given, by 0.00006 to
0.00056, but 22,837 validation background events are byte-identical to training rows, and on the 477,163 rows without
such a twin no copy differs from the original beyond evaluation noise. The gain comes from averaging out the
disagreement between the copies of one event (median SD of the logit 0.160, against 0.260 between seeds): it is
+0.00113 ± 0.00011 on the rows without a twin, and +0.00038 (paired DeLong SE 0.00004) on top of E031's five-seed
ensemble. The eight-copy mean, at eight forward passes per event, is a candidate for the final model; no number in
this report comes from the test split.

## 1. Question and hypothesis
Eleven of the 28 features of each event give the directions of its objects: the azimuthal angle φ of the lepton, of
the four jets and of the missing transverse momentum, and the pseudorapidity η of the lepton and of the four jets. The
other 17 (transverse momenta, b-tags, the magnitude of the missing transverse momentum and the seven reconstructed
masses) do not change when the whole event is rotated about the beam axis or reflected in the transverse or the
longitudinal direction. For events simulated at a proton collider with a detector symmetric in φ and η, "the class is
invariant to flips in the transverse or longitudinal planes, and to rotations in the azimuthal angle"
[@Strong:2020mge, Sec. Overview of data symmetries]. The HIGGS events are simulated 8 TeV proton collisions with the
detector response simulated by Delphes [@Baldi2014Searching, Sec. Benchmark Case for Higgs Bosons (HIGGS)]. The
rotation of every azimuthal angle by π (R), the reflection of every azimuthal angle (Fφ) and the reflection of every
pseudorapidity (Fη) generate a group of eight transformations, and a classifier that respects the symmetry gives all
eight copies of an event the same score. On the ATLAS HiggsML challenge data, Strong took "the mean prediction for
each data point over a set of eight transformations: each possible combination of flips in y and z for two different φ
orientations (original φ and φ+π)", with random transformations in training [@Strong:2020mge, Sec. Data augmentation].
That augmentation was the largest single gain over the baseline network, +7.98 ± 0.05% in mean private AMS against
+7.58 ± 0.05% for ensembling [@Strong:2020mge, Table `tab:add_test`], on the challenge's 250,000 training events,
split 80:20 into training and validation sets, each network fit on nine of the ten folds of the training set (180,000
events) with its loss monitored on the tenth [@Strong:2020mge, Secs. Data and processing and Baseline model]; it
combines training and inference augmentation [@Strong:2020mge, Sec. Conclusion], and its metric is not the AUC.

In this project the eight-copy mean had raised the validation AUC of E003's networks (the deep network of Baldi et al.
[@Baldi2014Searching], reproduced) by +0.00123 ± 0.00005 and of two networks of the modern recipe at learning rate
4e-3 (E007) by +0.00564 ± 0.00041 (`analysis/i002_symmetry_check.py`, final weights), while training on random copies
on top of weight decay 2e-2 brought no gain (E021). E028, I003's final model, had not been checked. The hypothesis,
written before any copy was scored with an E028 network: averaging each seed's predictions at its kept checkpoint over
the eight copies raises its validation AUC by at least 0.0003, by a predicted +0.0003 to +0.0012, less than the
+0.00237 that the five-seed ensemble gains over its mean member (E031), because the copies of one network should
differ less than seeds do.

For each of the five seeds the gain is the validation AUC of the mean predicted probability over the eight copies
minus that of the events as given, and the rule uses the mean gain over the seeds. A mean gain of at least 0.0003,
about two seed standard deviations of E028, supports the hypothesis and makes the eight-copy mean a candidate for the
final model; a mean gain below 0.0001 refutes it (E028 is then invariant to these transformations within seed noise);
anything between is inconclusive. The record also fixed what is reported besides: the change of each single
transformed copy, where a drop shows that the network is not invariant, and the eight-copy mean on top of E031's
five-seed ensemble.

## 2. Method
I003's final model, E028, is a 5x512 SiLU MLP with BatchNorm before each SiLU, trained with AdamW (learning rate 4e-3,
weight decay 2e-2 on the six weight matrices, batch 1,024) on a cosine schedule over 120 epochs of the first 10M of
the 11 million simulated events that Baldi et al. published [@Baldi2014Searching], whose released code keeps the next
500,000 for validation and the last 500,000 for test (queue q013, seeds 4-8; `configs/modern/i003_final.yaml`). The
optimizer's decay is decoupled, W ← (1 − ηλ)W − ηu (Eq. `eq:adamw`) [@Wang2024HowTS], with η the learning rate, λ the
weight decay and u the Adam update. Each seed's kept checkpoint, `ema1_best`, is its 1-epoch weight EMA at its best
validation AUC (epochs 70, 70, 70, 75 and 70), read with BatchNorm statistics re-estimated for the EMA's own weights
on 262,144 training rows (issue I005). At evaluation a BatchNorm layer is an affine map fixed by its statistics: "the
normalization is simply a linear transform applied to each activation" [@Ioffe2015BatchNA, Sec. Training and Inference
with Batch-Normalized Networks]. Averaged weights need statistics of their own, which stochastic weight averaging
computes with "one additional pass over the data" [@Izmailov2018Averaging, Sec. SWA Algorithm] and a study of weight
EMAs recomputes once after training [@MoralesBrotons2024Exponential, Sec. Experimental Setup].

The UCI data rescale each azimuthal column to span about ±1.74 rather than ±π. R therefore shifts each of the six
columns by its own half-range (1.7413 to 1.7436, measured on the training rows), with wrap-around, and Fφ and Fη
reflect each column about its own centre (all within 0.0005 of zero). Transformed copies of the validation rows keep
the marginal distributions of the original rows (largest two-sample Kolmogorov-Smirnov distance 0.0038), as an exact
symmetry requires. Each network scored the eight copies of the 500,000 validation rows, 4,000,000 forward passes per
seed in 20-22 s on three CPU threads, and the eight predicted probabilities of each event were averaged. Differences
between two AUCs on the same rows carry paired DeLong standard errors. Rows identical to a training row were found by a
64-bit hash of each row's 28 float32 values, every match confirmed on the rows themselves. The script,
`analysis/e033_symmetry_average.py`, read the training rows [0, 10M) (for the half-ranges and the duplicate check) and
the validation rows [10M, 10.5M); no test row was read. Before scoring, it checks that every checkpoint holds
re-estimated statistics and that the events as given reproduce each run's stored validation AUC (within 2.4e-9) and
scores (within 1.3e-5).

## 3. Experiments
<!-- labmind:begin experiments -->
| Experiment | Title | Stage | Status | Result | Runs | Queue | Hypothesis |
| :-- | :-- | :-- | :-- | :-- | --: | :-- | :-- |
| [E033](../../memory/experiments/E033-eight-copy-symmetry-averaging-of-e028-at.md) | Eight-copy symmetry averaging of E028 at evaluation | screening | completed | supported | 5 runs | – | Averaging each E028 seed's validation predictions (ema1_best) over the eight copies of every event made by rotating all azimuthal angles by pi, negating them and negating all pseudorapidities raises its val AUC by at le… |
| [E028](../../memory/experiments/E028-final-model-of-i003-i002-s-final-configu.md) (baseline) | Final model of I003: I002's final configuration with BatchN… | final | completed | supported | 5 runs | `queue/q013-i003-final.yaml` | I002's final configuration (E022: 5x512 SiLU MLP, AdamW lr 4e-3, weight decay 2e-2, batch 1024, cosine over 120 epochs) with BatchNorm between each hidden layer's linear map and its SiLU (model.norm: batch, E025) trains… |

Each decision rule is written in the experiment record (linked above), before the runs.
<!-- labmind:end experiments -->

E033 trains nothing: it scores the five networks of E028 (queue q013) at their kept checkpoint. Its rule was written
and committed on 2026-12-17 (commit 5013dca), before the first transformed copy was scored on 2026-12-18.

## 4. Results
<!-- labmind:begin results -->
### Screening

E028/E033 (Final model of I003: I002's final configuration with BatchNorm before each SiLU…; 5 completed) reaches a best `val_auc` of 0.8916 ± 0.0002 over 5 seeds. Values are the mean ± sample standard deviation over seeds of each run's best validation value, the checkpoint that model selection keeps.

![Screening: val_auc by epoch](figures/screening-auc-curves.png)

Screening: `val_auc` by epoch. Mean over seeds (line) and ±1 standard deviation (band, where two or more seeds exist). [PDF](figures/screening-auc-curves.pdf)

These numbers are also available as [CSV](tables/screening.csv), [Markdown](tables/screening.md) and [LaTeX](tables/screening.tex).
<!-- labmind:end results -->

The generated table above reads the best validation AUC of E028's live weights, 0.8916 ± 0.0002; E033 scores the kept
EMA checkpoint, 0.89878 ± 0.00013, which Table 1 lists by seed.

Table 1. Validation AUC of E028's kept checkpoint, as given and as the mean over eight copies, on all 500,000 rows and
on the 477,163 rows without a byte-identical training row. Gains carry their paired DeLong SE; the last row gives the
mean ± SD over seeds.

| Seed | Epoch | As given | Mean of 8 | Gain | Worst single copy | Without twins: as given | Without twins: gain |
| --: | --: | --: | --: | --: | --: | --: | --: |
| 4 | 70 | 0.89856 | 0.89950 | +0.00094 (0.00005) | −0.00043 | 0.89789 | +0.00114 (0.00005) |
| 5 | 70 | 0.89882 | 0.89970 | +0.00088 (0.00005) | −0.00056 | 0.89815 | +0.00107 (0.00005) |
| 6 | 70 | 0.89889 | 0.89973 | +0.00084 (0.00005) | −0.00051 | 0.89828 | +0.00100 (0.00005) |
| 7 | 75 | 0.89880 | 0.89987 | +0.00107 (0.00006) | −0.00051 | 0.89803 | +0.00129 (0.00006) |
| 8 | 70 | 0.89886 | 0.89985 | +0.00099 (0.00005) | −0.00024 | 0.89820 | +0.00117 (0.00005) |
| Mean ± SD | | 0.89878 ± 0.00013 | 0.89973 ± 0.00015 | +0.00094 ± 0.00009 | −0.00045 ± 0.00012 | 0.89811 ± 0.00015 | +0.00113 ± 0.00011 |

Rule 1 applies: the mean gain, +0.000944 (SD over seeds 0.000092; 95% t interval +0.000830 to +0.001058), is three
times the 0.0003 threshold, and the smallest gain of a seed, +0.00084, is 2.8 times it. The prediction holds as well:
the gain lies inside the predicted +0.0003 to +0.0012 and is 40% of the five-seed ensemble's +0.00237 over its mean
member (E031). The eight-copy mean also lowers the validation BCE, by 0.00179 ± 0.00018.

All 35 single transformed copies (seven per seed) read below the events as given, by 0.00006 to 0.00056 (paired DeLong
z from −1.3 to −5.8), most for the copies that combine the rotation with the pseudorapidity reflection (R Fη, −0.00045
± 0.00012), and every copy raises the validation BCE. Under an exact symmetry a transformed copy of the validation
rows is another sample of the same distribution, and a network's AUC on it can differ from the original's only by
noise, of either sign. Most of the systematic loss comes from duplicated events. 22,837 validation rows (4.57% of the
rows, 9.72% of the validation backgrounds) are byte-identical to a training row; all are background events, with the
same label as their twin. Within the training rows, 458,594 (4.59%) sit in groups of two or three identical rows, all
background, and the raw file holds the repeated lines verbatim (lines 9,927,617 and 10,000,009 of `HIGGS.csv.gz`, a
training row and its validation twin, are the same line). The mean
change of a single copy is −0.00028 on all rows and −0.00006 on the rows without a twin.

![Single transformed copies and the eight-copy gain, on all validation rows and without the duplicated rows](figures/copies-by-slice.png)

Figure 1. (a) Validation AUC of each single transformed copy minus that of the events as given, for E028's five seeds
at `ema1_best` (dots: seeds 4-8; bars: mean), on all 500,000 validation rows (blue) and on the 477,163 rows without a
byte-identical training row (orange). (b) The gain of the mean over the eight copies on the same two slices; the
dashed line is rule 1's threshold of +0.0003. Drawn from `data/e033_symmetry_average.json` by
`analysis/e033_figures.py`. [PDF](figures/copies-by-slice.pdf)

On the 477,163 rows without a training twin, no transformed copy reads a validation AUC different from the events as
given beyond evaluation noise: the three reflections change it by +0.000001 (SE of the five-seed mean on the shared
rows 0.000035), the four copies with the rotation by −0.00011 (SE 0.00006, z −1.7). No orientation is preferred,
though a loss of up to about 0.0002 on the rotated copies is not excluded. Per event the predictions are not invariant:
the median SD of the logit over an event's eight copies is 0.160 (0.154-0.174 by seed), 0.62 of the 0.260 between the
five seeds' predictions for the events as given (E031). The mean over the copies removes this disagreement as a seed
ensemble removes seed variance, and it gains more without the duplicated rows, +0.00113 ± 0.00011.

One identity shows how the duplicated rows enter these numbers. Write w = 22,837 / 234,889 = 0.0972 for
their share of the validation backgrounds; the AUC on all rows is then w times the AUC of the positives against the
duplicated backgrounds plus (1 − w) times the AUC of the positives against the other backgrounds. On all rows E028's
validation AUC is 0.00067 above its AUC on the rows without a training twin (SD over seeds 0.00005; evaluation SE about
0.0001, since the difference rests on which 22,837 backgrounds are duplicated). It equals w times the 0.0069 by which
the positives-against-duplicated-backgrounds AUC exceeds the positives-against-other-backgrounds AUC. On the
transformed copies that excess falls to 0.0047, so about 0.0002 of the 0.00067 (0.0972 × 0.0022) is tied to the
events' orientation, as memorization of the training twins would be: the network recognizes the duplicated events
best in their original orientation. The other 0.00046 persists on the copies, through memorization via the 17 columns
the transformations leave unchanged or because these events are easier to separate; these data do not tell which
(section 5 gives issue I007's measurement of the split). The
mean over the copies gives up part of the duplicates' advantage (positives against duplicated backgrounds: 0.90504 as
given, 0.90423 for the mean of eight), which is why the gain on all rows is the smaller one.

Of the three generators, the rotation adds most: the mean of the events as given and their rotated copy gains
+0.00059 ± 0.00005, with the pseudorapidity reflection +0.00033 ± 0.00005, with the azimuthal reflection +0.00022 ±
0.00001. On top of E031's five-seed ensemble the eight copies add +0.00038 (paired DeLong SE 0.00004; one ensemble;
each four-seed subset gains +0.00040 to +0.00044), to 0.90154 on validation rows that also selected each member's
checkpoint; on the rows without a training twin the ensemble goes from 0.90049 to 0.90106 (+0.00057, SE 0.00004).

The rigor review accepted the claim with caveats. It reproduced every number above with code of its own (its
transformation matches the script's to 1.2e-7), confirmed that the rule and its threshold were committed before the
first copy was scored and that no test file was read, and found the gain 12 combined standard errors above the 0.0003
threshold. Its caveats are in the text: the single copies and the duplicated rows are read as above rather than as
evidence of a preferred orientation; the copies are read on the rows that selected `ema1_best` by the events as given,
a selection that can only lower the gain, by a few 1e-5 at most; and the absolute values (0.89973 for the mean member
with copies, 0.90154 for the ensemble) carry that selection and the duplicated rows, which add 0.00049 and 0.00048 to
them.

## 5. Discussion and limitations
E028 respects the symmetry on average but not event by event. On the rows without a training twin no orientation of
the events scores better than another, yet the copies of a single event receive logits that differ with a median SD of
0.160, and averaging them removes that variance. This is the mechanism of a seed ensemble at one network's training
cost, and the two combine: the copies gain +0.00038 on top of five seeds, against +0.00094 on one network. The
rotation by π contributes most, and the azimuthal symmetry is continuous; a mean over more rotations (rotation k
shifting each azimuthal column by 2k/K of its half-range) would test on validation, in minutes on the CPU, whether
more copies gain more. Strong's data fixing removes the symmetry from the input instead: each event is rotated and
reflected so that the light lepton sits at φ = 0 and η ≥ 0, then reflected so that a second object has positive φ
[@Strong:2020mge, Sec. Data fixing]. Here the analogue would put the lepton at φ = 0 and η ≥ 0 and give jet 1 a
positive φ, so that the eight copies of an event become one input read in one forward pass; azimuths measured from the
lepton's alone cover only the rotations and leave four distinct inputs. On the HiggsML data fixing scored slightly
below augmentation in the mean AMS on the public part of the test data, 3.76 ± 0.01 against 3.79 ± 0.01, while
augmentation's inference time rose by a fractional 13 ± 5 over fixing's, to about 14 times as long [@Strong:2020mge,
Table `tab:data_symmetry`]. Either needs a new network to be trained, and E021's training on random copies brought no
gain on top of weight decay 2e-2.

The largest threat to these numbers is the duplicated events, which belong to every validation comparison in the
project. Issue I007 measured their effect across models (`analysis/i007_duplicates.py`): over 134 checkpoints of nine
networks, the AUC on all rows minus that on the rows without a twin follows 1.02 × w × (s1 − v0) + 0.00005
(correlation 0.999), where s1 − v0 is the AUC of the positives against training backgrounds seen once per epoch minus
that against the backgrounds without a twin, the network's memorization of ordinary training rows. A network that
memorizes more therefore reads higher on all rows, selection on validation favours it slightly, and the copies give
part of that advantage up. By the same measurement, 0.00037 of the 0.00046 that persists on the copies is memorization
that ordinary training rows also keep on the copies, and 0.00008 a remainder within one standard error (about 0.0001)
of zero; a network trained without the twins would settle the remainder. The test split has not been read; uniform
placement of the copies, which the training and validation rows follow, predicts about 22,919 test rows (4.58%) with a
training twin (I007). E028's networks were read on test once already (five ledger entries of 2026-12-17), so a test
evaluation of the eight-copy mean re-reads networks whose test AUCs are known: its registration has to say so, state
that the averaging was chosen on validation only, and fix in advance whether the readout uses all test rows, the rows
without a training twin, or both. The final model is to be chosen on validation, on both slices, together with E031's
ensemble and E032's distilled network.

## Reproducibility
<!-- labmind:begin provenance -->
Each run directory (`runs/<run id>/`, kept out of git) holds the run's exact config (`config.yaml`), its environment record (`meta.json`), its metrics and its checkpoints; `memory/experiments/runs.jsonl` keeps one compact record per run in git.

### Runs

| Run | Seed | State | Epochs | Training time | Code (git) | Device |
| :-- | --: | :-- | --: | --: | :-- | :-- |
| `i003-final/1732524321-s4` | 4 | completed | 120 | 1h31m | `0e0b100c9f` with uncommitted changes | mps |
| `i003-final/1732524321-s5` | 5 | completed | 120 | 1h30m | `0e0b100c9f` with uncommitted changes | mps |
| `i003-final/1732524321-s6` | 6 | completed | 120 | 1h30m | `0e0b100c9f` with uncommitted changes | mps |
| `i003-final/1732524321-s7` | 7 | completed | 120 | 1h58m | `0e0b100c9f` with uncommitted changes | mps |
| `i003-final/1732524321-s8` | 8 | completed | 120 | 1h29m | `0e0b100c9f` with uncommitted changes | mps |

### Configurations

| Config hash | Config file | Overrides |
| :-- | :-- | :-- |
| `1732524321` | `configs/modern/i003_final.yaml` | none |
| `1732524321` | `configs/modern/i003_final.yaml` | `+runtime.diagnostics=true` `+runtime.diag_window_steps=25` `+runtime.diag_probe_every_steps=250` |

### Re-running the experiments

Run ids are functions of config and seed, so in a clone at the recorded commit these commands re-create the runs; finished runs are skipped.

```
labmind queue run queue/q013-i003-final.yaml
```

### Software and hardware

Software: Python 3.14.3, numpy 2.4.4, pandas 3.0.2, pyyaml 6.0.3, scikit-learn 1.8.0, scipy 1.17.1, torch 2.11.0 (5 runs). Hardware: Apple M5, Apple GPU (MPS) (5 runs). 5 runs started from a working tree with uncommitted changes; each of those run directories holds the exact diff as `code.diff`.

### Test-set evaluations

These runs account for 5 of the project's 19 test-set evaluations, recorded in `memory/experiments/test_ledger.jsonl`:

| When (UTC) | Run | Split | Reason | Metrics |
| :-- | :-- | :-- | :-- | :-- |
| 2026-12-17 20:02 | `i003-final/1732524321-s4` | test | E028 (I003 final model): pre-registered 5-seed test evaluat… | auc 0.8988, discovery_z 7.1667 |
| 2026-12-17 20:02 | `i003-final/1732524321-s5` | test | E028 (I003 final model): pre-registered 5-seed test evaluat… | auc 0.8992, discovery_z 7.1713 |
| 2026-12-17 20:02 | `i003-final/1732524321-s6` | test | E028 (I003 final model): pre-registered 5-seed test evaluat… | auc 0.8990, discovery_z 7.1714 |
| 2026-12-17 20:02 | `i003-final/1732524321-s7` | test | E028 (I003 final model): pre-registered 5-seed test evaluat… | auc 0.8991, discovery_z 7.1900 |
| 2026-12-17 20:02 | `i003-final/1732524321-s8` | test | E028 (I003 final model): pre-registered 5-seed test evaluat… | auc 0.8992, discovery_z 7.1350 |
<!-- labmind:end provenance -->

## References
<!-- labmind:begin references -->
The text cites 6 papers, listed in order of first citation; every entry comes from a paper card, and the BibTeX entries are in [references.bib](references.bib).

- Giles Chatham Strong (2020). *On the impact of selected modern deep-learning techniques to the performance and celerity of classification models in an experimental high-energy physics use case*. Mach. Learn. Sci. Tech. 1, 045006 (2020). [arXiv:2002.01427](https://arxiv.org/abs/2002.01427). [doi:10.1088/2632-2153/ab983a](https://doi.org/10.1088/2632-2153/ab983a). BibTeX key `Strong:2020mge`; paper card [arxiv:2002.01427](../../memory/literature/papers/arxiv-2002.01427.md).
- Pierre Baldi, Peter Sadowski, and Daniel Whiteson (2014). *Searching for Exotic Particles in High-Energy Physics with Deep Learning*. Nature Communications 5, 4308 (2014). [arXiv:1402.4735](https://arxiv.org/abs/1402.4735). [doi:10.1038/ncomms5308](https://doi.org/10.1038/ncomms5308). BibTeX key `Baldi2014Searching`; paper card [arxiv:1402.4735](../../memory/literature/papers/arxiv-1402.4735.md).
- Xi Wang and Laurence Aitchison (2025). *How to set AdamW's weight decay as you scale model and dataset size*. ICML 2025. [arXiv:2405.13698](https://arxiv.org/abs/2405.13698). BibTeX key `Wang2024HowTS`; paper card [arxiv:2405.13698](../../memory/literature/papers/arxiv-2405.13698.md).
- Sergey Ioffe and Christian Szegedy (2015). *Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift*. ICML 2015. [arXiv:1502.03167](https://arxiv.org/abs/1502.03167). BibTeX key `Ioffe2015BatchNA`; paper card [arxiv:1502.03167](../../memory/literature/papers/arxiv-1502.03167.md).
- Pavel Izmailov, Dmitrii Podoprikhin, Timur Garipov, et al. (2018). *Averaging Weights Leads to Wider Optima and Better Generalization*. UAI 2018. [arXiv:1803.05407](https://arxiv.org/abs/1803.05407). BibTeX key `Izmailov2018Averaging`; paper card [arxiv:1803.05407](../../memory/literature/papers/arxiv-1803.05407.md).
- Daniel Morales-Brotons, Thijs Vogels, and Hadrien Hendrikx (2024). *Exponential Moving Average of Weights in Deep Learning: Dynamics and Benefits*. Transactions on Machine Learning Research 2024. [arXiv:2411.18704](https://arxiv.org/abs/2411.18704). BibTeX key `MoralesBrotons2024Exponential`; paper card [arxiv:2411.18704](../../memory/literature/papers/arxiv-2411.18704.md).
<!-- labmind:end references -->

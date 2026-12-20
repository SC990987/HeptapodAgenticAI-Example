# Distil E028's five-seed ensemble into one 5x512 network

<!-- labmind:begin facts -->
This report documents experiment [E032-distil-e028-s-five-seed-ensemble-into-on](../../memory/experiments/E032-distil-e028-s-five-seed-ensemble-into-on.md) (status completed, result supported, stage screening). Its hypothesis, recorded before the runs: One 5x512 network trained with E028's recipe on the mean training-row probability of E028's five seeds as its target reaches a val AUC at ema1_best at least 0.0005 above E028's 0.89878 ± 0.00013 at one network's inference cost; predicted +0.0008 to +0.0016, a third to two thirds of the five-seed ensemble's +0.00237 (E031).

The primary metric is `val_auc` (higher is better), and models are selected on validation data only. The runs in this report have been evaluated on the test set 5 times.

The tables, figures, reproducibility record and references are generated from the run records and memory by `labmind writeup E032-distil-e028-s-five-seed-ensemble-into-on` (labmind 0.2.0, 2026-12-19); the rest of the text is kept when they are refreshed.
<!-- labmind:end facts -->

## Summary
E032 asked whether one network can keep most of what averaging E028's five networks gains. Three students with E028's
5x512 network and recipe were trained for 120 epochs on the mean probability of E028's five networks instead of the
0/1 labels. At their kept 1-epoch weight EMA they read a validation AUC of 0.900304 ± 0.000027 (mean ± SD over three
seeds), +0.00152 over E028's 0.89878 ± 0.00013, level with the mean of two E028 networks, and 0.00086 below the
five-network ensemble E031 (0.90116): they keep 64% of the ensemble's gain at one network's inference cost, which
supports the hypothesis under its pre-registered rule 1. Counted with its five teachers, a student costs about six
E028 trainings, at which the ensemble itself reads higher, so the gain is in inference cost, not in training cost. No
number in this report comes from the test split.

## 1. Question and hypothesis
E031 found that the mean probability of E028's five networks reads 0.90116 on validation against 0.89878 ± 0.00013 for
one network, at five times the training and inference cost. Distillation trains one network to reproduce a teacher's
predictions. On 12 binary tabular datasets of up to 130K rows, plain distillation of an AutoGluon stack ensemble
raised the mean test accuracy of the best student on validation (a network, CatBoost, LightGBM or random forest) from
82.85% to 83.89%, against 84.40% for the teacher [@Fakoor2020FastAA], about two thirds of the teacher's gain; in
language-model pre-training, a distilled model preserved 83% of an ensemble's improvement in loss at an eight times
smaller inference budget [@Kim2025PretrainingUI]. If the seeds' disagreement is noise around a common function, a
student trained on their mean probability sees less of it and should land between one network and the ensemble. The
teachers are more confident on the rows they were trained on than on held-out rows (E028's networks memorize late in
the schedule, issue I006), so the student might keep less of the gain; the prediction, +0.0008 to +0.0016 over E028,
allowed for that.

The rule, written on 2026-12-17 before any distilled network existed, reads each of three student seeds at its kept
1-epoch EMA, as for E028, and takes the gain as the mean student val AUC minus E028's 0.89878. A gain of at least
0.0005 and more than twice the pooled seed standard deviation of the students and E028's seeds supports the hypothesis
(rule 1), and the student becomes a candidate for the next final model; a gain below 0.0002 refutes it (rule 2);
anything between is inconclusive (rule 3). The students' share of E031's gain is reported beside the rule.

## 2. Method
Data and splits follow the paper protocol of the HIGGS data [@Baldi2014Searching]: training rows [0, 10M) and all
500,000 validation rows [10M, 10.5M); the test rows were not used. The teachers are E028's five networks
(`i003-final/1732524321-s4` to `-s8`) at their kept checkpoint (`ema1_best`, epochs 70-75, BatchNorm statistics
re-estimated on 262,144 training rows). One pass of each teacher over the 10M training rows, run once at the start of
seed 1 (81.8 s), gives every training row the teachers' mean probability; validation and test rows were never passed
to the teachers. Over the training rows that mean reads an AUC of 0.91264 and an entropy of 0.398 nats, against
0.90116 on validation.

The student is E028's configuration (`configs/modern/i003_final.yaml`): a 5x512 SiLU MLP with BatchNorm before each
SiLU, AdamW at learning rate 4e-3 with weight decay 2e-2, batch 1,024, a cosine schedule over 120 epochs, and 1- and
5-epoch weight EMAs read at every epoch and kept at their best val AUC. The only change is the training loss: binary
cross-entropy against the teachers' mean probability instead of the 0/1 label (`train.distill` in
`src/higgs/distill.py`; config `configs/modern/e032_distill.yaml`). Validation, the EMA readouts and the choice of the
kept checkpoint use the labels. The recipe's components come from earlier studies of this project and are kept
unchanged here: BatchNorm [@Ioffe2015BatchNA], averaging of the weights along the training trajectory
[@Izmailov2018Averaging; @MoralesBrotons2024Exponential] and AdamW's weight decay, set by the averaging timescale it
implies [@Wang2024HowTS]. Seeds 1-3 (E028 used 4-8) ran at full fidelity, each alone on the M5's GPU in 5,585-5,767 s,
about 1.04 times one E028 run.

## 3. Experiments
<!-- labmind:begin experiments -->
| Experiment | Title | Stage | Status | Result | Runs | Queue | Hypothesis |
| :-- | :-- | :-- | :-- | :-- | --: | :-- | :-- |
| [E032](../../memory/experiments/E032-distil-e028-s-five-seed-ensemble-into-on.md) | Distil E028's five-seed ensemble into one 5x512 network | screening | completed | supported | 3 runs | `queue/q015-e032-distill.yaml` | One 5x512 network trained with E028's recipe on the mean training-row probability of E028's five seeds as its target reaches a val AUC at ema1_best at least 0.0005 above E028's 0.89878 ± 0.00013 at one network's inferen… |
| [E028](../../memory/experiments/E028-final-model-of-i003-i002-s-final-configu.md) (baseline) | Final model of I003: I002's final configuration with BatchN… | final | completed | supported | 5 runs | `queue/q013-i003-final.yaml` | I002's final configuration (E022: 5x512 SiLU MLP, AdamW lr 4e-3, weight decay 2e-2, batch 1024, cosine over 120 epochs) with BatchNorm between each hidden layer's linear map and its SiLU (model.norm: batch, E025) trains… |

Each decision rule is written in the experiment record (linked above), before the runs.
<!-- labmind:end experiments -->

The three students ran as queue q015 on 2026-12-18 from 14:44 to 19:27 CST, one at a time and without resume. The rule
was written on 2026-12-17 and the code, config and queue on 2026-12-18, all before the first student trained. The
validation scores of each kept checkpoint were computed afterwards on the CPU (`python -m higgs.evaluate <runs>
--split val --checkpoint ema1_best --device cpu`), and the rule was applied by `analysis/q015_q016_rules.py`.

## 4. Results
<!-- labmind:begin results -->
### Screening

The baseline is E028 (Final model of I003: I002's final configuration with BatchNorm before each SiLU…). Each value is the mean ± sample standard deviation over seeds of a run's best `val_auc`, the checkpoint that model selection keeps. Δ is the difference from the baseline mean, with Welch's two-sided p-value where both sides have at least two seeds.

| Configuration | Experiment | Runs | val_auc | Δ vs. baseline | Epochs | Time per run |
| :-- | :-- | :-- | --: | --: | --: | --: |
| E028 (baseline) | Final model of I003: I002's final configuration… | 5 completed | 0.8916 ± 0.0002 | – | 120 | 1h36m |
| E032 | Distil E028's five-seed ensemble into one 5x512… | 3 completed | 0.9003 ± 0.000011 | +0.0087 (p < 0.001) | 120 | 1h34m |

E032 differs from the baseline E028 in `train.distill.teachers` (`["i003-final/1732524321-s4", "i003-…` instead of `None`), `train.distill.checkpoint` (`ema1_best` instead of `None`), and `train.distill.targets` (`data/processed/distill/e028_ema1_be…` instead of `None`).

![Screening: val_auc by epoch](figures/screening-auc-curves.png)

Screening: `val_auc` by epoch. Mean over seeds (line) and ±1 standard deviation (band, where two or more seeds exist). [PDF](figures/screening-auc-curves.pdf)

![Screening: comparison of configurations](figures/screening-comparison.png)

Screening: `val_auc` by configuration. Each small dot is one seed; the large dot and whisker show the mean ± 1 standard deviation over seeds; the dashed line marks the baseline mean (grey). [PDF](figures/screening-comparison.pdf)

The table is also available as [CSV](tables/screening.csv), [Markdown](tables/screening.md) and [LaTeX](tables/screening.tex).
<!-- labmind:end results -->

The generated table reads the best validation AUC of the live weights, 0.8916 ± 0.0002 for E028 (issue I004); the rule
reads the kept 1-epoch EMA, 0.89878 ± 0.00013 for E028, which Table 1 lists beside the students.

Table 1. Validation AUC at the kept 1-epoch EMA (CPU readout of `ema1_best`, equal to the value logged in training
within 1e-9) and at the final weights.

| Model | Seeds | Kept epoch | Val AUC, kept EMA-1 | Val AUC, final weights |
| :-- | :-- | --: | --: | --: |
| E032 student | 1 | 119 | 0.900307 | 0.90022 |
| E032 student | 2 | 120 | 0.900329 | 0.90027 |
| E032 student | 3 | 120 | 0.900274 | 0.90023 |
| E032, mean ± SD | 1-3 | | 0.900304 ± 0.000027 | |
| E028, mean ± SD | 4-8 | 70-75 | 0.898784 ± 0.000133 | 0.88108 ± 0.00054 |
| E031, mean probability of E028's five networks | 4-8 | | 0.90116 | |

The gain is +0.001524, above 0.0005 and above twice the pooled seed SD (0.000219): rule 1 holds, near the top of the
predicted range. Paired DeLong tests on the validation rows place each student above each E028 network by +0.00138 to
+0.00177 (SE 0.00008) and below E031 by 0.00083 to 0.00088 (SE 0.00004); these tests carry no seed variance. The
students keep 64.0% of E031's gain (62.8-65.1% by seed).

The students also end without E028's late decline: their EMA peaks at epochs 119-120 and their final weights read
0.90022-0.90027, where E028's final weights fall to 0.88108 (issue I006). Against the 0/1 labels of training rows [0,
500k), the validation BCE exceeds the training BCE by 0.0103 at both their kept and final weights, against 0.0209 and
0.1267 for E028 (`analysis/e032_fit_gap.py`).

The rigor review (2026-12-19) accepted the claim with caveats. Every number is a validation number over three student
seeds against E028's five (Welch t 24.7, df 4.5, p 5e-6), and the paired DeLong tests carry no seed variance. The
student is level with a two-network E028 ensemble: in the review's own check, each student minus each of the ten
two-network means reads -0.00010 to +0.00019 (paired DeLong SE 0.00006). The teachers were kept at checkpoints chosen
on these validation rows, although no validation or test row reached a teacher. At its full cost, about six E028 runs
with its teachers, the five-network ensemble reads 0.00086 higher, so the gain is in inference cost: one network at
1.06M multiply-adds per event against 5.3M. A test evaluation of the student, or of any model distilled from E028's
networks, would disclose that those networks' test AUCs were seen on 2026-12-17.

## 5. Discussion and limitations
The students reproduce their teachers about as closely on rows they never saw as on their training rows: the mean
divergence from the teachers' mean probability is 0.00135 nats on validation against 0.00118 on training rows. The
0.00086 they leave to E031 is therefore the approximation error of one 5x512 network rather than overfitting to the
targets. Their gain over E028 is spread like E031's: across 104 slices of the validation rows (b-tag counts and
deciles of the masses and transverse momenta) they keep 49-76% of E031's gain, median 64%, and both gain most in the
hardest events, those with no b-tagged jet and the lowest masses (`analysis/q015_q016_slices.py`). The students are
near copies of one function (rank correlation of two students' scores 0.9988), and averaging all three reads 0.90048,
only +0.00015 over the best student, so more student seeds are no route to a higher AUC.

The largest limitation is cost. One student trains in about one E028 run, but its targets need the five teachers,
about six E028 runs in all, and at that cost the five-network ensemble itself reads 0.00086 higher. The student is the
better choice only where inference cost counts: it scores an event with one network instead of five. Its teachers were
kept at their best validation epoch, a mild use of the validation rows that the student inherits, although the rows
themselves never reached the teachers. Every number here is a validation number over three student seeds; no test
evaluation was made.

For the highest validation AUC the student is not the best model. E034's 10-epoch transformer check read 0.90255 on
validation with one seed (E034, Results); averaged half and half with E031's mean probability it read 0.90424, and
with the 4e-3 check added, in thirds, 0.90488. These mixtures are exploratory, picked from 14 scored on the same rows
with one transformer seed, and are no model's performance; they motivate the registered final ensemble E045. A
stronger teacher of that kind could be distilled the same way once E034's 40-epoch screen (queue q018) is in.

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
| `e032-distill/00eeef66c9-s1` | 1 | completed | 120 | 1h36m | `3f3e5ffb3e` with uncommitted changes | mps |
| `e032-distill/00eeef66c9-s2` | 2 | completed | 120 | 1h33m | `3f3e5ffb3e` with uncommitted changes | mps |
| `e032-distill/00eeef66c9-s3` | 3 | completed | 120 | 1h33m | `3f3e5ffb3e` with uncommitted changes | mps |

### Configurations

| Config hash | Config file | Overrides |
| :-- | :-- | :-- |
| `1732524321` | `configs/modern/i003_final.yaml` | none |
| `1732524321` | `configs/modern/i003_final.yaml` | `+runtime.diagnostics=true` `+runtime.diag_window_steps=25` `+runtime.diag_probe_every_steps=250` |
| `00eeef66c9` | `configs/modern/e032_distill.yaml` | none |

### Re-running the experiments

Run ids are functions of config and seed, so in a clone at the recorded commit these commands re-create the runs; finished runs are skipped.

```
labmind queue run queue/q015-e032-distill.yaml
labmind queue run queue/q013-i003-final.yaml
```

### Software and hardware

Software: Python 3.14.3, numpy 2.4.4, pandas 3.0.2, pyyaml 6.0.3, scikit-learn 1.8.0, scipy 1.17.1, torch 2.11.0 (8 runs). Hardware: Apple M5, Apple GPU (MPS) (8 runs). 8 runs started from a working tree with uncommitted changes; each of those run directories holds the exact diff as `code.diff`.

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
The text cites 7 papers, listed in order of first citation; every entry comes from a paper card, and the BibTeX entries are in [references.bib](references.bib).

- Rasool Fakoor, Jonas Mueller, Nick Erickson, et al. (2020). *Fast, Accurate, and Simple Models for Tabular Data via Augmented Distillation*. NeurIPS 2020. [arXiv:2006.14284](https://arxiv.org/abs/2006.14284). BibTeX key `Fakoor2020FastAA`; paper card [arxiv:2006.14284](../../memory/literature/papers/arxiv-2006.14284.md).
- Konwoo Kim, Suhas Kotha, Percy Liang, et al. (2026). *Pre-training under infinite compute*. ICLR 2026. [arXiv:2509.14786](https://arxiv.org/abs/2509.14786). BibTeX key `Kim2025PretrainingUI`; paper card [arxiv:2509.14786](../../memory/literature/papers/arxiv-2509.14786.md).
- Pierre Baldi, Peter Sadowski, and Daniel Whiteson (2014). *Searching for Exotic Particles in High-Energy Physics with Deep Learning*. Nature Communications 5, 4308 (2014). [arXiv:1402.4735](https://arxiv.org/abs/1402.4735). [doi:10.1038/ncomms5308](https://doi.org/10.1038/ncomms5308). BibTeX key `Baldi2014Searching`; paper card [arxiv:1402.4735](../../memory/literature/papers/arxiv-1402.4735.md).
- Sergey Ioffe and Christian Szegedy (2015). *Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift*. ICML 2015. [arXiv:1502.03167](https://arxiv.org/abs/1502.03167). BibTeX key `Ioffe2015BatchNA`; paper card [arxiv:1502.03167](../../memory/literature/papers/arxiv-1502.03167.md).
- Pavel Izmailov, Dmitrii Podoprikhin, Timur Garipov, et al. (2018). *Averaging Weights Leads to Wider Optima and Better Generalization*. UAI 2018. [arXiv:1803.05407](https://arxiv.org/abs/1803.05407). BibTeX key `Izmailov2018Averaging`; paper card [arxiv:1803.05407](../../memory/literature/papers/arxiv-1803.05407.md).
- Daniel Morales-Brotons, Thijs Vogels, and Hadrien Hendrikx (2024). *Exponential Moving Average of Weights in Deep Learning: Dynamics and Benefits*. Transactions on Machine Learning Research 2024. [arXiv:2411.18704](https://arxiv.org/abs/2411.18704). BibTeX key `MoralesBrotons2024Exponential`; paper card [arxiv:2411.18704](../../memory/literature/papers/arxiv-2411.18704.md).
- Xi Wang and Laurence Aitchison (2025). *How to set AdamW's weight decay as you scale model and dataset size*. ICML 2025. [arXiv:2405.13698](https://arxiv.org/abs/2405.13698). BibTeX key `Wang2024HowTS`; paper card [arxiv:2405.13698](../../memory/literature/papers/arxiv-2405.13698.md).
<!-- labmind:end references -->

# TabM with four weight-sharing members on E028's 5x512 BatchNorm MLP

<!-- labmind:begin facts -->
This report documents experiment [E040-tabm-with-four-weight-sharing-members-on](../../memory/experiments/E040-tabm-with-four-weight-sharing-members-on.md) (status completed, result refuted, stage screening). Its hypothesis, recorded before the runs: A TabM version of E028's network with k = 4 members (the five weight matrices shared; per-member input scaling, BatchNorm and output head; shared batches; prediction the mean of the members' probabilities) reaches a kept EMA-1 val AUC at 40 epochs at least 0.0005 above the MLP control E035 (0.89668 ± 0.00012) and no lower than E035's three-seed ensemble; predicted +0.0005 to +0.0015 over E035, at about four times its training cost.

The primary metric is `val_auc` (higher is better), and models are selected on validation data only. None of the runs in this report has been evaluated on the test set.

The tables, figures, reproducibility record and references are generated from the run records and memory by `labmind writeup E040-tabm-with-four-weight-sharing-members-on` (labmind 0.2.0, 2026-12-19); the rest of the text is kept when they are refreshed.
<!-- labmind:end facts -->

## Summary
E040 tested TabM, which trains several weight-sharing members of one network and averages them [@Gorishniy2024TabMAT],
on the 40-epoch MLP recipe of E035 with four members. By a sequential rule fixed in advance, seed 1 ran first and had
to reach 0.89808 at its kept 1-epoch EMA for seeds 2 and 3 to follow; it read 0.87993, 0.0167 below E035's 0.89668 ±
0.00012, so TabM as specified here is refuted under rule 2 and was not run further. No implementation defect was
found. The first-layer adapters of all four members closed the six azimuthal-angle columns, so the members ignore the
angles; the members also underfit and fall furthest behind where the models that use the angles gain most, but whether
the closed angles cause the shortfall was not tested. The run also took 4.7 times E035's time per epoch. The failure
is recorded as issue I008; no number in this report comes from the test split.

## 1. Question and hypothesis
TabM trains k members that share their weight matrices and differ by small multiplicative adapters and their own
biases, and averages their predictions. Its authors describe the members as "weak individually, but powerful
collectively" and find the weight sharing to be "a highly effective regularization on tabular tasks"
[@Gorishniy2024TabMAT]. On Higgs Small, a 98K-row subset of the HIGGS data [@Gorishniy2021Revisiting], TabM reached a
test accuracy of 0.7394 ± 0.0018 with 62,751 training rows, against 0.7180 ± 0.0027 for a tuned MLP and 0.7192 ±
0.0005 for an ensemble of five MLPs; with every member seeing the same batches, as in E040, it reached 0.7383 ± 0.0028
[@Gorishniy2024TabMAT]. Three things limited the transfer to 10M rows: part of the published gain is regularization,
which counts for less at this size; the authors "did not explore backbones with normalization layers"
[@Gorishniy2024TabMAT], and E035 has BatchNorm before each SiLU; and k members cost about k times the MLP per epoch on
this machine. The prediction was a gain of +0.0005 to +0.0015 over E035, less than averaging four independent seeds.

The rule compared TabM's mean kept-EMA-1 val AUC over three seeds with E035's (0.89668 ± 0.00012) and with Ens2 and
Ens3, the val AUC of the mean probability of two E035 seeds (0.89838, mean over the three pairs) and of all three
(0.89896), scored before any TabM result. A gain of at least 0.0005, more than twice the pooled seed SD and a mean at
or above Ens3 support TabM (rule 1); a gain below 0.0002 or a mean below Ens2 refute it (rule 2); anything between is
inconclusive (rule 3). Because the predicted gain lay below Ens2, a sequential design was added before any TabM code
ran: seed 1 first, and if it read below Ens2 - 0.0003 = 0.89808, seeds 2 and 3 would not run and the result would be
refuted under rule 2.

## 2. Method
Data and splits follow the paper protocol of the HIGGS data [@Baldi2014Searching]: training rows [0, 10M) and all
500,000 validation rows; the test rows were not used. The control is E035, the 40-epoch MLP of I006's screen
(`configs/modern/i006_control.yaml`): a 5x512 SiLU MLP with BatchNorm before each SiLU, AdamW at 4e-3 with weight
decay 2e-2 on its six weight matrices, batch 1,024, a cosine schedule over 40 epochs with one warm-up epoch, and 1-
and 5-epoch weight EMAs read at every epoch on re-estimated BatchNorm statistics and kept at their best val AUC.

TabM (`model.kind: tabm`, `model.k: 4`; `src/higgs/tabm.py`; config `configs/modern/e040_tabm.yaml`) shares E035's
five hidden weight matrices among four members. Each member has its own multiplicative adapter before every shared
linear layer (the first initialized with random signs, the others with ones), its own BatchNorm statistics and affine
parameters, and its own output layer. Every member sees the same batches, the loss is the mean of the members' binary
cross-entropies, and every readout scores the logit of the members' mean probability. Weight decay 2e-2 applies to the
shared matrices and the members' output rows, as E035 decays its six weight matrices, and not to the adapters, biases
or BatchNorm parameters. One seed ran at full fidelity, alone on the M5's GPU, in 8,781 s of training: 219 s per epoch
against E035's 46 s.

## 3. Experiments
<!-- labmind:begin experiments -->
| Experiment | Title | Stage | Status | Result | Runs | Queue | Hypothesis |
| :-- | :-- | :-- | :-- | :-- | --: | :-- | :-- |
| [E040](../../memory/experiments/E040-tabm-with-four-weight-sharing-members-on.md) | TabM with four weight-sharing members on E028's 5x512 Batch… | screening | completed | refuted | 1 run | `queue/q016-tabm-objformer-check.yaml` | A TabM version of E028's network with k = 4 members (the five weight matrices shared; per-member input scaling, BatchNorm and output head; shared batches; prediction the mean of the members' probabilities) reaches a kep… |
| [E035](../../memory/experiments/E035-i006-screen-control-batchnorm-mlp-weight.md) (baseline) | I006 screen control: BatchNorm MLP, weight decay 2e-2 on al… | screening | completed | supported | 3 runs | `queue/q014-i006-screen.yaml` | At 40 epochs on the full data the control shows the late memorization this screen measures: the 1-epoch EMA, read with re-estimated BatchNorm statistics, peaks at epoch 38 or earlier in every seed and loses more than fo… |

Each decision rule is written in the experiment record (linked above), before the runs.
<!-- labmind:end experiments -->

Seed 1 ran as the first entry of queue q016 on 2026-12-18 from 19:27 to 21:54 CST, alone on the GPU and without
resume. The rule, Ens2 and Ens3, and the sequential design were fixed on 2026-12-18 before any TabM code ran. The
validation scores of the kept checkpoint were computed afterwards on the CPU (`python -m higgs.evaluate
e040-tabm/f0893afa0a-s1 --split val --checkpoint ema1_best --device cpu`), and the rule was applied by
`analysis/q015_q016_rules.py`.

## 4. Results
<!-- labmind:begin results -->
### Screening

The baseline is E035 (I006 screen control: BatchNorm MLP, weight decay 2e-2 on all weight matrices, 4…). Each value is the mean ± sample standard deviation over seeds of a run's best `val_auc`, the checkpoint that model selection keeps. Δ is the difference from the baseline mean, with Welch's two-sided p-value where both sides have at least two seeds.

| Configuration | Experiment | Runs | val_auc | Δ vs. baseline | Epochs | Time per run |
| :-- | :-- | :-- | --: | --: | --: | --: |
| E035 (baseline) | I006 screen control: BatchNorm MLP, weight deca… | 3 completed | 0.8913 ± 0.0002 | – | 40 | 31m01s |
| E040 | TabM with four weight-sharing members on E028's… | 1 completed | 0.8797 | -0.0116 (one seed, no test) | 40 | 2h26m |

E040 differs from the baseline E035 in `model.kind` (`tabm` instead of `None`) and `model.k` (`4` instead of `None`).

![Screening: val_auc by epoch](figures/screening-auc-curves.png)

Screening: `val_auc` by epoch. Mean over seeds (line) and ±1 standard deviation (band, where two or more seeds exist). [PDF](figures/screening-auc-curves.pdf)

![Screening: comparison of configurations](figures/screening-comparison.png)

Screening: `val_auc` by configuration. Each small dot is one seed; the large dot and whisker show the mean ± 1 standard deviation over seeds; the dashed line marks the baseline mean (grey). [PDF](figures/screening-comparison.pdf)

The table is also available as [CSV](tables/screening.csv), [Markdown](tables/screening.md) and [LaTeX](tables/screening.tex).
<!-- labmind:end results -->

The generated table reads the best validation AUC of the live weights (issue I004); the rule reads the kept 1-epoch
EMA. Seed 1's kept 1-epoch EMA reads 0.879932 at epoch 35 (CPU readout, equal to the logged value within 1e-9),
0.018148 below the sequential bar of 0.89808, so E040 is refuted under rule 2 and seeds 2 and 3 were not run. It lies
0.016746 below E035's mean, 0.018448 below Ens2 and 0.01903 below Ens3: the prediction was wrong in sign.

Table 1. TabM's members and their mean at three checkpoints (summary.json `tabm`, float64).

| Checkpoint (epoch) | Members' val AUC | Mean member | Mean probability | Gain over the mean member | Logit spread / scale |
| :-- | :-- | --: | --: | --: | --: |
| ema1_best (35) | 0.87611, 0.87620, 0.87590, 0.87617 | 0.87610 | 0.87993 | +0.00384 | 0.299 / 2.527 |
| ema5_best (40) | 0.87635, 0.87647, 0.87613, 0.87646 | 0.87635 | 0.87989 | +0.00353 | 0.300 / 2.647 |
| final (40) | 0.87440, 0.87421, 0.87427, 0.87413 | 0.87425 | 0.87970 | +0.00545 | 0.362 / 2.589 |

Averaging the members works as published, +0.00384 over the mean member where averaging E035's three seeds gains
+0.00228, but every member sits about 0.02 below one E035 network. Training took 219 s per epoch, 4.72 times E035's 46
s, and scoring an event costs 4.25M multiply-adds against 1.06M.

The rigor review (2026-12-19) accepted the refutation with caveats. It holds under the sequential rule fixed before
any TabM code ran: seed 1 reads 0.018 below the bar, about 150 times E035's seed SD. It covers TabM as specified here
(section 5), not TabM in general, and it rests on one seed. No implementation defect was found, and why the angle
columns closed in all four members, including the two whose angle signs started consistent, is not yet explained
(issue I008). Training took 4.7 times E035's time per epoch, and scoring an event costs 4.0 times as much.

## 5. Discussion and limitations
The diagnosis (`analysis/e040_tabm_diagnosis.py`, `analysis/q015_q016_phi_permutation.py`; CPU, validation rows and
training rows [0, 500k)) found no implementation defect: each member rebuilt by hand in float64 matches the network's
member logits within 2.1e-5, the readout equals the float64 logit of the members' mean probability within 9.3e-6, the
optimizer's decay groups are as specified, and the first adapter starts at random signs and the others at one, as in
TabM [@Gorishniy2024TabMAT]. These checks cover the forward pass; the unit tests (`tests/test_tabm.py`) cover
training: one member with unit adapters equals the MLP in training and in evaluation mode, the members never mix, the
loss is the mean of the members' losses, and the readout is the logit of their mean probability. What failed is the
members' use of the azimuthal angles. By epoch 35 the first adapter's entries for the six angle columns had fallen
from ±1 to |r| 0.008-0.039 in all four members, while the other 22 columns kept 0.27-4.85. Permuting the six angle
columns across rows leaves the members' val AUC unchanged (0.00000 ± 0.00001), where it costs E035 0.095-0.097 and
E034's transformer checks 0.136-0.147. The members lean on the masses instead. They also underfit: on training rows
they read a BCE of 0.414-0.418 against E035's 0.3805-0.3818, with the same gap to validation. Whether the closed
angles cause the underfitting was not tested; E035's recipe without the six angle columns, about 31 minutes of
training, would show how much of the shortfall the angles explain. The members' shortfall against E028 is largest at
high dijet masses (m_jj deciles 8 and 9: -0.033 and -0.034), and across 104 slices it correlates -0.67 with the
transformer's gain over E028 (`analysis/q015_q016_slices.py`).

Why only the angles closed is open. The first explanation was the random signs of the first adapter on columns whose
information lies in their differences between objects. But member 1 started with all six angle signs at +1 and member
2 with all at -1, the event and its global reflection, which E033 found to be a near-symmetry of the data, and both
closed all six angle gates (|r| 0.009-0.039). Sign conflicts within a member therefore do not explain the closing, and
the causes that act on every member come first: BatchNorm, which TabM's authors did not explore
[@Gorishniy2024TabMAT], and the optimizer's per-entry step on a one-parameter gate; then the pull of the members with
mixed signs on the shared weights of the angle columns; then capacity and the learning rate. On Higgs Small, with the
same 28 columns, TabM with the same initialization and no BatchNorm beat its MLP, 0.7394 against 0.7180
[@Gorishniy2024TabMAT]. Issue I008 holds the tests and four candidate fixes.

The result rests on one seed: the sequential design traded seeds 2 and 3 for cost, and a margin of 0.018 makes the
decision safe without them, but whether every seed fails the same way is not known. The refutation covers TabM as
specified here: four members on E035's backbone with per-member BatchNorm in place of TabM's output adapters, ±1 first
adapters on the 28 raw columns, AdamW at 4e-3 for 40 epochs, shared batches, no feature embeddings and one seed. It
says nothing about TabM with feature embeddings or without BatchNorm.

A repaired TabM would still face the compute bar: at 219 s per epoch, a 120-epoch run would cost about five E028 runs,
at which it would have to beat the five-network ensemble (0.90116), while E034's 10-epoch transformer check read
0.90255 after 0.31 of one E028 run's training (E034, Results). TabM leaves Next up under rule 2, and the user closed
I008 without a study on 2026-12-19.

## Reproducibility
<!-- labmind:begin provenance -->
Each run directory (`runs/<run id>/`, kept out of git) holds the run's exact config (`config.yaml`), its environment record (`meta.json`), its metrics and its checkpoints; `memory/experiments/runs.jsonl` keeps one compact record per run in git.

### Runs

| Run | Seed | State | Epochs | Training time | Code (git) | Device |
| :-- | --: | :-- | --: | --: | :-- | :-- |
| `i006-control/92e932d6a4-s1` | 1 | completed | 40 | 31m39s | `5013dcac2e` with uncommitted changes | mps |
| `i006-control/92e932d6a4-s2` | 2 | completed | 40 | 30m48s | `5013dcac2e` with uncommitted changes | mps |
| `i006-control/92e932d6a4-s3` | 3 | completed | 40 | 30m35s | `5013dcac2e` with uncommitted changes | mps |
| `e040-tabm/f0893afa0a-s1` | 1 | completed | 40 | 2h26m | `3f3e5ffb3e` with uncommitted changes | mps |

### Configurations

| Config hash | Config file | Overrides |
| :-- | :-- | :-- |
| `92e932d6a4` | `configs/modern/i006_control.yaml` | none |
| `f0893afa0a` | `configs/modern/e040_tabm.yaml` | none |

### Re-running the experiments

Run ids are functions of config and seed, so in a clone at the recorded commit these commands re-create the runs; finished runs are skipped.

```
labmind queue run queue/q016-tabm-objformer-check.yaml
labmind queue run queue/q014-i006-screen.yaml
```

### Software and hardware

Software: Python 3.14.3, numpy 2.4.4, pandas 3.0.2, pyyaml 6.0.3, scikit-learn 1.8.0, scipy 1.17.1, torch 2.11.0 (4 runs). Hardware: Apple M5, Apple GPU (MPS) (4 runs). 4 runs started from a working tree with uncommitted changes; each of those run directories holds the exact diff as `code.diff`.

### Test-set evaluations

None of these runs has been evaluated on the test set (19 test-set evaluations in the whole project, from `memory/experiments/test_ledger.jsonl`).
<!-- labmind:end provenance -->

## References
<!-- labmind:begin references -->
The text cites 3 papers, listed in order of first citation; every entry comes from a paper card, and the BibTeX entries are in [references.bib](references.bib).

- Yury Gorishniy, Akim Kotelnikov, and Artem Babenko (2025). *TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling*. ICLR 2025. [arXiv:2410.24210](https://arxiv.org/abs/2410.24210). BibTeX key `Gorishniy2024TabMAT`; paper card [arxiv:2410.24210](../../memory/literature/papers/arxiv-2410.24210.md).
- Yury Gorishniy, Ivan Rubachev, Valentin Khrulkov, et al. (2021). *Revisiting Deep Learning Models for Tabular Data*. NeurIPS 2021. [arXiv:2106.11959](https://arxiv.org/abs/2106.11959). BibTeX key `Gorishniy2021Revisiting`; paper card [arxiv:2106.11959](../../memory/literature/papers/arxiv-2106.11959.md).
- Pierre Baldi, Peter Sadowski, and Daniel Whiteson (2014). *Searching for Exotic Particles in High-Energy Physics with Deep Learning*. Nature Communications 5, 4308 (2014). [arXiv:1402.4735](https://arxiv.org/abs/1402.4735). [doi:10.1038/ncomms5308](https://doi.org/10.1038/ncomms5308). BibTeX key `Baldi2014Searching`; paper card [arxiv:1402.4735](../../memory/literature/papers/arxiv-1402.4735.md).
<!-- labmind:end references -->

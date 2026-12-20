# Final ensemble: q018's transformer seeds with E031's five MLPs, chosen on validation

<!-- labmind:begin facts -->
This report documents experiment [E045-final-ensemble-q018-s-transformer-seeds](../../memory/experiments/E045-final-ensemble-q018-s-transformer-seeds.md) (status completed, result refuted, stage final). Its hypothesis, recorded before the runs: Mixing the three q018 seeds of the transformer variant that E034's and E041's registered outcomes pick with E031's five E028 networks, at equal weight per architecture, reads a higher val AUC than either alone, because the two architectures err in different events; predicted: the mixture at least 0.0005 above the better of the two on validation, and the chosen model's test AUC more than 0.003 above E028's 0.89905.

The primary metric is `val_auc` (higher is better), and models are selected on validation data only. The runs in this report have been evaluated on the test set 8 times.

The tables, figures, reproducibility record and references are generated from the run records and memory by `labmind writeup E045-final-ensemble-q018-s-transformer-seeds` (labmind 0.2.0, 2026-12-19); the rest of the text is kept when they are refreshed.
<!-- labmind:end facts -->

## Summary
E045 selected the final model of the search for the highest AUC on the HIGGS benchmark from four candidates fixed before
the results of the transformer screens were read: three object transformers with physics pair biases (E041), the
five-MLP ensemble E031, their mixture with equal weight per architecture, and that mixture averaged over eight symmetry
copies of each event. The mixture read 0.908884 on the 500,000 validation events, 0.002054 below the transformers alone
(paired DeLong SE 0.000073), which refutes the hypothesis that the two architectures' different errors make a mixture
better than either. The registered rule chose the mean probability of the three E041 networks (validation AUC 0.910938);
its single test evaluation read 0.911091 (DeLong SE 0.000393, seed jackknife SE 0.000188), +0.0119 to +0.0123 above each
of E028's five MLPs on the same events and +0.0181 above 0.893, the best result of [@Baldi2014Searching], both at higher
compute. The gain over E028's mean network agrees between validation and test within 0.00011 (SE about 0.00022), so
selecting on the validation rows left no detectable optimism. The project's target, a test AUC of 0.95 (TASK.md),
remains 0.039 away.

## 1. Question and hypothesis
After the 40-epoch screens of the object transformer, E034 without and E041 with pair biases (queue q018), the
question was which combination of the screened transformers and the tuned MLPs should become the final model, with
a single test evaluation. The 10-epoch learning-rate check of E034 (lr 2e-3, one seed) had read 0.90255 on
validation, 0.00139 above E031, the mean probability of E028's five 5x512 MLPs, and its scores ranked the events
differently from the MLPs' (Spearman correlation 0.977 with E031, against 0.986 between two MLP seeds). Mixed half and
half with E031, the check read 0.90424; this and 13 other exploratory mixtures of the checks were seen before the
design. The hypothesis was recorded after q018 started and before any of its results was read: a mixture with equal
weight per architecture reads at least 0.0005 above the better of its two parts on validation, because the two
architectures err in different events, and the chosen model's test AUC lies more than 0.003 above E028's 0.89905.

The decision rule fixed a closed list of candidates, in order of inference cost: C1 = T, the mean probability of the
three q018 seeds of the transformer variant V; C2 = E031; C3 = M = (T + E031) / 2; C4 = M8, which is M with every
member's probability averaged over E033's eight symmetry copies of each event (all azimuths rotated by half their
period, reflected, the pseudorapidities reflected, and their combinations), the set of inference-time transformations
that [@Strong:2020mge] averaged over on the HiggsML data. A screen qualified if its rule 1 held against the MLP control
E035 and its mean val AUC lay above the compute bar at its measured training cost; with both qualified, V was E041 if
its mean exceeded E034's by at least 0.0002 and the mean of the seed-paired differences exceeded twice its standard
error, and E034 otherwise. On all 500,000 validation rows, B is the candidate with the highest AUC, and the chosen model
is the cheapest candidate within 0.0002 of B or within two paired DeLong SE of it. The test evaluation reads that model
alone, once, through a readout script written with the registration, checked on fake numbers and committed before the
test look.

## 2. Method
The splits are the project's paper protocol: rows 0 to 10,000,000 of the UCI HIGGS file train, rows 10,000,000 to
10,500,000 validate and rows 10,500,000 to 11,000,000 test, with all 28 features. Every choice in this study (the
learning rate, each member's epoch, the variant and the candidate) was made on the validation rows.

The transformer members are E041's three seeds. The network has one token per reconstructed object (the lepton, the
missing transverse energy and four jets), an event token for the seven high-level masses and a class token. It follows
SPA-NET [@Fenton:2023ikr] in an embedding per object type, the missing transverse energy treated as an object that is
always present, and a learnable vector among the inputs (here the class token, which the head reads); unlike SPA-NET,
which omits positional encodings, each object also carries a learned slot embedding, since HIGGS's jet slots are not
exchangeable (E034, Hypothesis). The network has width 64 and four pre-norm blocks with four heads and a GELU
feed-forward layer of width 256. Each head adds to its attention logits a bias computed from the four pair features of
ParT [@Qu2022ParticleTF] (ln ΔR, ln kT, ln z, ln m²) by a 4-64-64-4 network whose bias all blocks share, as in ParT; for
the pairs with the missing transverse energy, which has no pseudorapidity, E041 uses |Δφ| in place of ΔR and the
transverse mass in place of m. The network therefore computes physics quantities from its inputs, which the task allows.
Each network has 206,597 parameters and costs 1.68M multiply-adds per event. Each seed trained 40 epochs with AdamW at
lr 2e-3 (chosen by E034's three-point check on the same validation rows; E041 had no check of its own), weight decay
2e-2 on every linear weight, batch 1024 and a cosine schedule with one warm-up epoch. Every member is read at its kept
1-epoch weight EMA (`ema1_best`), an exponential moving average of the weights kept outside the training loop
[@MoralesBrotons2024Exponential], here over about one epoch of steps and saved at its best validation AUC (epochs 30 and
31 for E041, 70 to 75 for E028).

E031's members are E028's five 5x512 SiLU MLPs with batch normalization before each SiLU [@Ioffe2015BatchNA], trained
for 120 epochs with AdamW at lr 4e-3 and weight decay 2e-2; one costs 1.06M multiply-adds per event. Scores combine as
the mean of probabilities. Every member is scored on the CPU (`higgs.evaluate --checkpoint ema1_best --device cpu`),
and these readouts equal the validation AUCs recorded during training within 2.4e-9; the eight symmetry copies are
scored by the readout script with E033's code, on the validation rows only. Differences carry the paired DeLong SE
over the same events, and seed uncertainty a leave-one-seed-out jackknife within each architecture (the variance is
the sum of the two architectures' parts). Training cost is counted in E028 runs (5,421 s each on this machine) and
inference in multiply-adds per event and in measured CPU time.

Stochastic weight averaging [@Izmailov2018Averaging] continues training from a trained network at a constant or cyclical
learning rate and averages the weights captured along the way; no member is trained that way, and each member's only
weight average is its EMA. One step of it is used: averaged weights need their batch-normalization statistics recomputed
with an extra pass over the data, which E028's EMA readouts make on 262,144 training rows. The scaling of AdamW's weight
decay with dataset size [@Wang2024HowTS] plays no part, since every member trains on all 10M rows.

## 3. Experiments
E045 trains nothing: its members are the runs of q018 (E041's three seeds; E034's three seeds enter only the variant
clause) and of q013 (E028). The selection ran on 2026-12-19 at 22:33 CST (`analysis/final_ensemble_readout.py
--validate`, written to `data/e045_selection.json` and committed in 8175bf0, after the registration commit 6345e0a), and
the test evaluation of the chosen model's three networks ran once, at 22:51-22:54 CST, with the registered reason in
each of its three ledger entries.

<!-- labmind:begin experiments -->
| Experiment | Title | Stage | Status | Result | Runs | Queue | Hypothesis |
| :-- | :-- | :-- | :-- | :-- | --: | :-- | :-- |
| [E045](../../memory/experiments/E045-final-ensemble-q018-s-transformer-seeds.md) | Final ensemble: q018's transformer seeds with E031's five M… | final | completed | refuted | 3 runs | – | Mixing the three q018 seeds of the transformer variant that E034's and E041's registered outcomes pick with E031's five E028 networks, at equal weight per architecture, reads a higher val AUC than either alone, because… |
| [E028](../../memory/experiments/E028-final-model-of-i003-i002-s-final-configu.md) (baseline) | Final model of I003: I002's final configuration with BatchN… | final | completed | supported | 5 runs | `queue/q013-i003-final.yaml` | I002's final configuration (E022: 5x512 SiLU MLP, AdamW lr 4e-3, weight decay 2e-2, batch 1024, cosine over 120 epochs) with BatchNorm between each hidden layer's linear map and its SiLU (model.norm: batch, E025) trains… |

Each decision rule is written in the experiment record (linked above), before the runs.
<!-- labmind:end experiments -->

## 4. Results
<!-- labmind:begin results -->
### Final model

The baseline is E028 (Final model of I003: I002's final configuration with BatchNorm before each SiLU…). Each value is the mean ± sample standard deviation over seeds of a run's best `val_auc`, the checkpoint that model selection keeps. Δ is the difference from the baseline mean, with Welch's two-sided p-value where both sides have at least two seeds.

| Configuration | Experiment | Runs | val_auc | Δ vs. baseline | Epochs | Time per run |
| :-- | :-- | :-- | --: | --: | --: | --: |
| E028 (baseline) | Final model of I003: I002's final configuration… | 5 completed | 0.8916 ± 0.0002 | – | 120 | 1h36m |
| E045 | Final ensemble: q018's transformer seeds with E… | 3 completed | 0.9080 ± 0.0002 | +0.0164 (p < 0.001) | 40 | 2h03m |

E045 differs from the baseline E028 in `model.widths` (`None` instead of `[512, 512, 512, 512, 512]`), `model.activation` (`gelu` instead of `silu`), `model.init_std.first` (`None` instead of `0.1`), `model.init_std.hidden` (`None` instead of `0.05`), `model.init_std.output` (`None` instead of `0.001`), `model.norm` (`layer` instead of `batch`), `model.dropout_top` (`None` instead of `0`), `model.residual` (`None` instead of `False`), `optim.lr` (`0.002` instead of `0.004`), `train.max_epochs` (`40` instead of `120`), `train.early_stopping.min_epochs` (`40` instead of `120`), `model.init_std` (`None` instead of `None`), `model.kind` (`objformer` instead of `None`), `model.width` (`64` instead of `None`), `model.depth` (`4` instead of `None`), `model.heads` (`4` instead of `None`), `model.ffn_mult` (`4` instead of `None`), and `model.pair_bias.widths` (`[64, 64]` instead of `None`).

![Final model: val_auc by epoch](figures/final-auc-curves.png)

Final model: `val_auc` by epoch. Mean over seeds (line) and ±1 standard deviation (band, where two or more seeds exist). [PDF](figures/final-auc-curves.pdf)

![Final model: comparison of configurations](figures/final-comparison.png)

Final model: `val_auc` by configuration. Each small dot is one seed; the large dot and whisker show the mean ± 1 standard deviation over seeds; the dashed line marks the baseline mean (grey). [PDF](figures/final-comparison.pdf)

The table is also available as [CSV](tables/final.csv), [Markdown](tables/final.md) and [LaTeX](tables/final.tex).
<!-- labmind:end results -->

The generated table above reads each run at the best epoch of its live weights (open issue I004), hence 0.9080 for
E041 and 0.8916 for E028; the decision reads the kept EMA-1, at which E041's seeds average 0.908984 and E028's
0.898784, because E028's live weights decline late in their schedule while its EMA keeps the peak.

The variant clause chose E041. E034's mean kept EMA-1 val AUC was 0.906720 (seed SD 0.000310), +0.010042 over E035,
and E041's 0.908984 (SD 0.000183), +0.012307; both rules held, and both screens lay above the compute bar at their
measured cost (1.2333 and 1.3629 E028 runs per seed against bars of 0.899125 and 0.899317). E041 exceeded E034 by
+0.002264, with a seed-paired SE of 0.000177.

| Candidate | Multiply-adds per event | Training (E028 runs) | Val AUC | Below B |
| :-- | --: | --: | --: | --: |
| C1 = T, E041's three seeds | 5.04M | 4.09 | 0.910938 ± 0.000393 | B |
| C2 = E031, E028's five seeds | 5.30M | 5.00 | 0.901158 ± 0.000418 | 0.009780 ± 0.000153 |
| C3 = M = (T + E031) / 2 | 10.34M | 9.09 | 0.908884 ± 0.000399 | 0.002054 ± 0.000073 |
| C4 = M8, M over eight copies | 82.72M | 9.09 | 0.908927 ± 0.000399 | 0.002010 ± 0.000071 |

Validation AUCs carry their DeLong SE, and the distance below B the paired DeLong SE of the difference. C1 is both
the highest and the cheapest candidate, so the rule chose it under any reading of its tolerance clause. The mixture M
lies 0.002054 below T, which refutes the first part of the hypothesis by about 28 SE; the eight copies add 0.000043 to
M. On validation the chosen model lies +0.009780 above E031 (DeLong SE 0.000153, jackknife SE 0.000223) and +0.012153
above E028's mean network (0.000153, 0.000213).

On test, the chosen model reads 0.911091. The two standard errors measure different noise: the DeLong SE, 0.000393, is
evaluation noise over the 500,000 test events, and the jackknife SE, 0.000188, is seed noise over three seeds with two
degrees of freedom, so its 95% interval is about ±0.0008. On the same events the model lies above each of E028's five
networks by +0.012284, +0.011926, +0.012088, +0.012015 and +0.011890 (paired DeLong SE 0.000168 to 0.000170), by
+0.012041 on average (DeLong SE 0.000153, jackknife SE 0.000201), which confirms the second prediction (more than
0.003). Against 0.893, the best result of [@Baldi2014Searching] (its six-layer network, Supplementary Table 3), the
difference is +0.018091 with a z of 46.0; that z counts only this evaluation's noise, since 0.893 comes without a spread
or a run count, and with the spread the paper reports for the deep network of its Table 1, 0.885 ± 0.002, the margin is
about nine standard deviations. The three networks' own test AUCs, 0.909327, 0.909020 and 0.909080, are descriptive
only.

The test AUC lies 0.000153 above the validation AUC (SE about 0.00056 on these disjoint rows), but each of E028's
networks also reads 0.00011 to 0.00035 higher on the test rows. The like-for-like check is therefore the gain over
E028's mean network, +0.012153 on validation and +0.012041 on test: a change of -0.000113 (SE about 0.00022). The
selections made on the validation rows left no detectable optimism; these data bound it at about 0.0005 and cannot
resolve 0.0001.

Both comparisons on test hold at higher compute. The chosen model trained for 22,165 s, 4.09 E028 runs and 0.43 of one
seed of the paper's six-layer network as reproduced on this machine (E004, about 51,300 s), but it costs 4.75 times the
multiply-adds per event of one E028 network and 13.7 times that of the six-layer network as the project reads it (five
hidden layers of 300). Measured CPU time is further from parity than the multiply-adds suggest: one E041 network took
435 to 509 s, and one E028 network 46 to 54 s, to score the same 500,000 rows eight times (one measurement, three
threads, other jobs running), so the chosen model costs about 30 times one E028 network and 5.8 times E031. No
compute-matched comparison was registered on test; the statement that the transformers beat the five-MLP ensemble E031
rests on validation alone.

The rigor review accepted the screens and the selection with caveats before the test look, reproducing every number
with an independent script, and accepted the test claims with the wording used here after it: the readout ran as
registered, with the selection committed before the evaluations, no stopped attempt, three ledger entries with the
registered reason, and every test number reproduced independently. It also corrected the record of provenance. The
checksums taken at 09:28 CST, before any q018 result beyond one epoch-1 AUC was seen, pin the three experiment records;
the readout script was last changed at 10:10, after the first ten epochs of E034's seed 1 had been read at 09:29 to
explain a difference from the check, and the registration commit came after q018 ended. The selection depends on none
of the script's readings, since C1 is the highest and the cheapest candidate.

## 5. Discussion and limitations
The mixture lost because the transformers had moved far ahead of the MLPs by epoch 40. At 10 epochs the transformer
check stood 0.00139 above E031, and mixing in the MLPs' differently ranked scores gained 0.00169. At 40 epochs one
E041 network stands 0.0078 above E031, three of them 0.0098, and E041 lies above E031 in all 152 validation slices of
at least 40,000 events (E041, Analysis), so at half the weight the MLPs dilute a better ranking more than their
different errors repair it. Whether a small MLP share would help is E048's question, with the share fitted on one half
of the validation rows and read on the other.

The largest threat to validity is the comparison with 0.893, which crosses protocols. The final model averages three
networks where the paper's number is a single network's AUC (the paper averages no networks), its members were read at
EMA checkpoints selected on validation where the paper reports its trained networks, its pair biases compute physics
quantities inside the network, and 0.893 has no reported spread. About 4.6% of the test rows probably have a
byte-identical training row (I007), which affects the paper's number and every model here; on validation the whole
effect was worth 0.00067 of E028's AUC. The comparison with E028's networks is at four to thirty times their cost,
depending on the measure. A single E041 network read on test, or E028's five-network ensemble, would have given a
comparison at comparable cost, but neither was registered, and this report's test AUC informs no later choice:
successors are selected on validation and registered before any test look.

Toward the target of 0.95, every remaining step is measured on validation first: the eight symmetry copies applied to
T (CPU only; they added 0.000608 to E034's 10-epoch check), more E041 seeds (three gave +0.001954 over their mean
member), the lepton frame of E046 on E041, a longer E041 schedule (its validation loss turned up after epoch 36), and
E047's learning curve, which measures how much more training rows of this kind could add.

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
| `e041-objformer-pairs/da6f2828b5-s1` | 1 | completed | 40 | 1h59m | `3f3e5ffb3e` with uncommitted changes | mps |
| `e041-objformer-pairs/da6f2828b5-s2` | 2 | completed | 40 | 2h09m | `3f3e5ffb3e` with uncommitted changes | mps |
| `e041-objformer-pairs/da6f2828b5-s3` | 3 | completed | 40 | 2h00m | `3f3e5ffb3e` with uncommitted changes | mps |

### Configurations

| Config hash | Config file | Overrides |
| :-- | :-- | :-- |
| `1732524321` | `configs/modern/i003_final.yaml` | none |
| `1732524321` | `configs/modern/i003_final.yaml` | `+runtime.diagnostics=true` `+runtime.diag_window_steps=25` `+runtime.diag_probe_every_steps=250` |
| `da6f2828b5` | `configs/modern/e041_objformer_pairs.yaml` | none |

### Re-running the experiments

Run ids are functions of config and seed, so in a clone at the recorded commit these commands re-create the runs; finished runs are skipped.

```
labmind queue run queue/q013-i003-final.yaml
```

### Software and hardware

Software: Python 3.14.3, numpy 2.4.4, pandas 3.0.2, pyyaml 6.0.3, scikit-learn 1.8.0, scipy 1.17.1, torch 2.11.0 (8 runs). Hardware: Apple M5, Apple GPU (MPS) (8 runs). 8 runs started from a working tree with uncommitted changes; each of those run directories holds the exact diff as `code.diff`.

### Test-set evaluations

These runs account for 8 of the project's 22 test-set evaluations, recorded in `memory/experiments/test_ledger.jsonl`:

| When (UTC) | Run | Split | Reason | Metrics |
| :-- | :-- | :-- | :-- | :-- |
| 2026-12-17 20:02 | `i003-final/1732524321-s4` | test | E028 (I003 final model): pre-registered 5-seed test evaluat… | auc 0.8988, discovery_z 7.1667 |
| 2026-12-17 20:02 | `i003-final/1732524321-s5` | test | E028 (I003 final model): pre-registered 5-seed test evaluat… | auc 0.8992, discovery_z 7.1713 |
| 2026-12-17 20:02 | `i003-final/1732524321-s6` | test | E028 (I003 final model): pre-registered 5-seed test evaluat… | auc 0.8990, discovery_z 7.1714 |
| 2026-12-17 20:02 | `i003-final/1732524321-s7` | test | E028 (I003 final model): pre-registered 5-seed test evaluat… | auc 0.8991, discovery_z 7.1900 |
| 2026-12-17 20:02 | `i003-final/1732524321-s8` | test | E028 (I003 final model): pre-registered 5-seed test evaluat… | auc 0.8992, discovery_z 7.1350 |
| 2026-12-20 04:52 | `e041-objformer-pairs/da6f2828b5-s1` | test | E045's registered test evaluation of the chosen final model… | auc 0.9093, discovery_z 7.7148 |
| 2026-12-20 04:53 | `e041-objformer-pairs/da6f2828b5-s2` | test | E045's registered test evaluation of the chosen final model… | auc 0.9090, discovery_z 7.6901 |
| 2026-12-20 04:54 | `e041-objformer-pairs/da6f2828b5-s3` | test | E045's registered test evaluation of the chosen final model… | auc 0.9091, discovery_z 7.7379 |
<!-- labmind:end provenance -->

## References
<!-- labmind:begin references -->
The text cites 8 papers, listed in order of first citation; every entry comes from a paper card, and the BibTeX entries are in [references.bib](references.bib).

- Pierre Baldi, Peter Sadowski, and Daniel Whiteson (2014). *Searching for Exotic Particles in High-Energy Physics with Deep Learning*. Nature Communications 5, 4308 (2014). [arXiv:1402.4735](https://arxiv.org/abs/1402.4735). [doi:10.1038/ncomms5308](https://doi.org/10.1038/ncomms5308). BibTeX key `Baldi2014Searching`; paper card [arxiv:1402.4735](../../memory/literature/papers/arxiv-1402.4735.md).
- Giles Chatham Strong (2020). *On the impact of selected modern deep-learning techniques to the performance and celerity of classification models in an experimental high-energy physics use case*. Mach. Learn. Sci. Tech. 1, 045006 (2020). [arXiv:2002.01427](https://arxiv.org/abs/2002.01427). [doi:10.1088/2632-2153/ab983a](https://doi.org/10.1088/2632-2153/ab983a). BibTeX key `Strong:2020mge`; paper card [arxiv:2002.01427](../../memory/literature/papers/arxiv-2002.01427.md).
- Michael James Fenton, Alexander Shmakov, Hideki Okawa, et al. (2024). *Reconstruction of Unstable Heavy Particles Using Deep Symmetry-Preserving Attention Networks*. Commun Phys 7, 139 (2024). [arXiv:2309.01886](https://arxiv.org/abs/2309.01886). [doi:10.1038/s42005-024-01627-4](https://doi.org/10.1038/s42005-024-01627-4). BibTeX key `Fenton:2023ikr`; paper card [arxiv:2309.01886](../../memory/literature/papers/arxiv-2309.01886.md).
- Huilin Qu, Congqiao Li, and Sitian Qian (2022). *Particle Transformer for Jet Tagging*. Proceedings of the 39th International Conference on Machine Learning, PMLR 162:18281-18292, 2022. [arXiv:2202.03772](https://arxiv.org/abs/2202.03772). BibTeX key `Qu2022ParticleTF`; paper card [arxiv:2202.03772](../../memory/literature/papers/arxiv-2202.03772.md).
- Daniel Morales-Brotons, Thijs Vogels, and Hadrien Hendrikx (2024). *Exponential Moving Average of Weights in Deep Learning: Dynamics and Benefits*. Transactions on Machine Learning Research 2024. [arXiv:2411.18704](https://arxiv.org/abs/2411.18704). BibTeX key `MoralesBrotons2024Exponential`; paper card [arxiv:2411.18704](../../memory/literature/papers/arxiv-2411.18704.md).
- Sergey Ioffe and Christian Szegedy (2015). *Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift*. ICML 2015. [arXiv:1502.03167](https://arxiv.org/abs/1502.03167). BibTeX key `Ioffe2015BatchNA`; paper card [arxiv:1502.03167](../../memory/literature/papers/arxiv-1502.03167.md).
- Pavel Izmailov, Dmitrii Podoprikhin, Timur Garipov, et al. (2018). *Averaging Weights Leads to Wider Optima and Better Generalization*. UAI 2018. [arXiv:1803.05407](https://arxiv.org/abs/1803.05407). BibTeX key `Izmailov2018Averaging`; paper card [arxiv:1803.05407](../../memory/literature/papers/arxiv-1803.05407.md).
- Xi Wang and Laurence Aitchison (2025). *How to set AdamW's weight decay as you scale model and dataset size*. ICML 2025. [arXiv:2405.13698](https://arxiv.org/abs/2405.13698). BibTeX key `Wang2024HowTS`; paper card [arxiv:2405.13698](../../memory/literature/papers/arxiv-2405.13698.md).
<!-- labmind:end references -->

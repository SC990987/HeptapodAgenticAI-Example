# 6-layer DN (5 hidden layers of 300) under the authors' 2014 stopping rule, 5 seeds, pre-registered test evaluation

<!-- labmind:begin facts -->
This report documents experiment [E004-6-layer-dn-5-hidden-layers-of-300-under](../../memory/experiments/E004-6-layer-dn-5-hidden-layers-of-300-under.md) (status running, result pending, stage confirmation). Its hypothesis, recorded before the runs: Under the authors' 2014 stopping rule the 6-layer DN on complete features reproduces Suppl. Table 3: the five-seed mean test AUC of the final weights lies within 0.004 of 0.893; on validation it exceeds the 4-layer DN of E003 (0.8831 +- 0.0018).

The primary metric is `val_auc` (higher is better), and models are selected on validation data only. The runs in this report have been evaluated on the test set 5 times.

The tables, figures, reproducibility record and references are generated from the run records and memory by `labmind writeup E004-6-layer-dn-5-hidden-layers-of-300-under` (labmind 0.2.0, 2026-12-21); the rest of the text is kept when they are refreshed.
<!-- labmind:end facts -->

## Summary
<!-- Three to five sentences: the question, what was run, the result with uncertainty, the conclusion. Delete this
comment when done. -->

## 1. Question and hypothesis
The strongest network that Baldi, Sadowski and Whiteson report on the HIGGS benchmark is the deep network listed as
"DN 6 layers", at test AUC 0.893 with all 28 features [@Baldi2014Searching, Suppl. Table 3]. Its hidden layers have
300 tanh units each, and in this project's reading it has five of them (card `arxiv:1402.4735`, Ambiguities 1). The table gives one value per network, with no spread or run count. The paper's text says that additional
hidden layers "significantly increased training time without noticeably increasing performance" (Results, Deep
Learning), yet the same table places it 0.008 above "DN 5 layers" (0.885), in this project's reading the
four-hidden-layer network of its Table 1. E003 reproduced that network under the 2014 stopping rule of section 2:
five-seed test AUC 0.8836 ± 0.0019 against the published 0.885 ± 0.002, validation AUC 0.8831 ± 0.0018. Beating
0.893 is this project's second objective, and E004 measures the value to beat, with its seed spread, by training
the five-hidden-layer network under the same rule.

The prediction, recorded on 2026-12-13 before any run of this configuration, was that the five-seed mean test AUC
lies within 0.004 of 0.893 and that the validation AUC exceeds E003's. Two rules were fixed with it. On validation,
Welch's t-test of the five AUCs at the protocol checkpoint against E003's five reads "Depth helps on validation" if
the difference is positive with two-sided p < 0.05, "Depth hurts on validation" if it is negative with p < 0.05, and
"no depth effect detectable with 5 seeds" otherwise. On the test split, one evaluation of the five final
checkpoints, made after the validation part is analyzed, reads "reproduced" if the five-seed mean lies in
[0.889, 0.897]; below 0.889 the published value stays the target of the second objective, and above 0.897 the split
and protocol are checked before any claim. Because the published value has no stated spread, the readout reports the
one-sample t of the five test AUCs against 0.893 (df 4) and calls the result "consistent with Suppl. Table 3" only
if the difference is within 0.004 with p ≥ 0.05. Both rules are code, `analysis/e004_test_readout.py`, written with
the registration and checked on synthetic numbers before any run.

## 2. Method
The data are the 11 million simulated events of the HIGGS benchmark [@Baldi2014Searching], with the 21 low-level
and 7 high-level features of the UCI file, split as in the authors' released code (card `arxiv:1402.4735`, Training protocol; the paper states validation and
test sets of 500,000 events): rows [0, 10M) for training, [10M, 10.5M) for validation and [10.5M, 11M) for test
(`data.protocol: paper`). The network maps the 28 features through five
hidden layers of 300 tanh units to one sigmoid output, 370,201 parameters, with weights drawn from zero-mean normal
distributions with standard deviation 0.1 in the first layer, 0.05 in the hidden layers and 0.001 at the output, and
zero biases (card `arxiv:1402.4735`,
Training protocol). Training follows E003 in every respect but the depth. Mini-batch SGD with batch 100 minimizes the
mean cross-entropy plus 1e-5 times the sum of the squared weights. After t updates the learning rate is
η_t = max(0.05 · 1.0000002^(-t), 10^(-6)), which reaches its floor near epoch 541, and in epoch e (counted from 0) the
momentum is 0.9 + 0.09 · min(1, (e + 1)/200). The paper says that training ended once
the momentum had reached its maximum and the minimum validation error had not decreased by more than a factor of
0.00001 over 10 epochs (Methods). The rule used here stops on the 200th epoch at which pylearn2's MonitorBased
criterion (relative decrease 1e-5 within 10 epochs of the validation objective, which includes the weight penalty)
signals a stop: this project's reading of the authors' released script under the pylearn2 of 2014, called the 2014
stopping rule below (card, Mathematical formulations and Ambiguities 2). The cap at 1000 epochs is this project's
choice; no run reached it.
The protocol checkpoint is the final weights at the stop.

The configuration is `configs/baldi2014/dn6_all_published.yaml` [0e71ceec0f]; against E003's it changes only
`model.widths` and the cadence of the diagnostic snapshots. Five seeds (1-5) trained one after another on the GPU of
an Apple M5 laptop (MPS, float32) between 2026-12-13 and 2026-12-20, and stopped at epochs 903, 804, 783, 806 and 849.
An epoch took 59.6-61.9 s with the GPU to itself, 1.16-1.25 times the four-hidden-layer network's time. Weight EMAs
with windows of 1, 5 and 20 epochs and a snapshot every 10 epochs were kept as diagnostics; they do not enter the
training computation. Seeds 2, 3 and 4 were stopped and resumed from their checkpoints 4, 2 and 3 times; section 5
discusses the resumes.

## 3. Experiments
E004 has one arm, five seeds of the configuration above. On validation it is compared with E003's five seeds of the
four-hidden-layer network, trained under the same rule, code path and splits; on test it is compared with the
published 0.893. The five final checkpoints are the only ones evaluated on the test split: the EMA, `best`,
`es_trigger` and `post2015` checkpoints and the snapshots are not. Before this test evaluation the project's test
ledger held 22 accesses (E001 4, E003 5, E022 5, E028 5, E045 3), every one of them on runs other than E004's, and
every selection in this study used validation data only.

<!-- labmind:begin experiments -->
| Experiment | Title | Stage | Status | Result | Runs | Queue | Hypothesis |
| :-- | :-- | :-- | :-- | :-- | --: | :-- | :-- |
| [E004](../../memory/experiments/E004-6-layer-dn-5-hidden-layers-of-300-under.md) | 6-layer DN (5 hidden layers of 300) under the authors' 2014… | confirmation | running | pending | 5 runs | `queue/q007-dn6-published.yaml` | Under the authors' 2014 stopping rule the 6-layer DN on complete features reproduces Suppl. Table 3: the five-seed mean test AUC of the final weights lies within 0.004 of 0.893; on validation it exceeds the 4-layer DN o… |
| [E003](../../memory/experiments/E003-final-model-paper-protocol-dn-trained-to.md) (baseline) | Final model: paper-protocol DN trained to the published len… | final | completed | supported | 8 runs | `queue/q005-i001-final-model.yaml` | The paper-protocol DN/complete trained to the published length under the authors' 2014 pylearn2 stopping rule reproduces Table 1: the 5-seed mean test AUC at the protocol checkpoint lies within 0.004 of 0.885 |

Each decision rule is written in the experiment record (linked above), before the runs.
<!-- labmind:end experiments -->

## 4. Results
<!-- labmind:begin results -->
### Confirmation

The baseline is E003a (Final model: paper-protocol DN trained to the published length, 5 seeds, pre-re…). Each value is the mean ± sample standard deviation over seeds of a run's best `val_auc`, the checkpoint that model selection keeps. Δ is the difference from the baseline mean, with Welch's two-sided p-value where both sides have at least two seeds. `test_auc` comes from the pre-registered evaluations recorded in the test ledger.

| Configuration | Experiment | Runs | val_auc | Δ vs. baseline | test_auc | Epochs | Time per run |
| :-- | :-- | :-- | --: | --: | --: | --: | --: |
| E003a (baseline) | Final model: paper-protocol DN trained to the p… | 5 completed | 0.8831 ± 0.0018 | – | 0.8836 ± 0.0019 (n = 5) | 843–893 | 12h51m |
| E003b | Final model: paper-protocol DN trained to the p… | 3 completed | 0.8677 ± 0.0013 | -0.0154 (p < 0.001) | – | 200 | 3h45m |
| E004 | 6-layer DN (5 hidden layers of 300) under the a… | 5 completed | 0.8893 ± 0.0014 | +0.0062 (p < 0.001) | – | 783–903 | 16h00m |

The configurations differ in these config keys:

| Configuration | `model.widths` | `train.max_epochs` | `train.early_stopping.min_epochs` | `train.early_stopping.rule` | `train.early_stopping.max_stop_signals` | `train.init_from` | `train.ema_windows_epochs` | `train.ema_every_steps` |
| :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- |
| E003a | `[300, 300, 300, 300]` | `1000` | `0` | `pylearn2_2014` | `200` | `runs/baldi2014-dn-all-200/e5ba49205…` | `[1, 5, 20]` | `16` |
| E003b | `[300, 300, 300, 300]` | `200` | `200` | `None` | `None` | `None` | `None` | `None` |
| E004 | `[300, 300, 300, 300, 300]` | `1000` | `0` | `pylearn2_2014` | `200` | `None` | `[1, 5, 20]` | `16` |

![Confirmation: val_auc by epoch](figures/confirmation-auc-curves.png)

Confirmation: `val_auc` by epoch. Mean over seeds (line) and ±1 standard deviation (band, where two or more seeds exist); lighter segments are epochs that not every seed reached. [PDF](figures/confirmation-auc-curves.pdf)

![Confirmation: comparison of configurations](figures/confirmation-comparison.png)

Confirmation: `val_auc` by configuration. Each small dot is one seed; the large dot and whisker show the mean ± 1 standard deviation over seeds; the dashed line marks the baseline mean (grey). [PDF](figures/confirmation-comparison.pdf)

The table is also available as [CSV](tables/confirmation.csv), [Markdown](tables/confirmation.md) and [LaTeX](tables/confirmation.tex).
<!-- labmind:end results -->

<!-- What the numbers show against the decision rule, and the rigor review's verdict. Delete this comment when
done. -->

## 5. Discussion and limitations
<!-- The mechanism, the largest threat to validity and what would remove it, what to try next. Delete this comment
when done. -->

## Reproducibility
<!-- labmind:begin provenance -->
Each run directory (`runs/<run id>/`, kept out of git) holds the run's exact config (`config.yaml`), its environment record (`meta.json`), its metrics and its checkpoints; `memory/experiments/runs.jsonl` keeps one compact record per run in git.

### Runs

| Run | Seed | State | Epochs | Training time | Code (git) | Device |
| :-- | --: | :-- | --: | --: | :-- | :-- |
| `baldi2014-dn-all-published/21642f2c1e-s1` | 1 | completed | 893 | 13h53m | `74ec760d7b` | mps |
| `baldi2014-dn-all-published/21642f2c1e-s2` | 2 | completed | 885 | 13h46m | `74ec760d7b` | mps |
| `baldi2014-dn-all-published/21642f2c1e-s3` | 3 | completed | 869 | 13h37m | `f19504abb7` with uncommitted changes | mps |
| `baldi2014-dn-all-published/21642f2c1e-s4` | 4 | completed | 843 | 13h14m | `f19504abb7` with uncommitted changes | mps |
| `baldi2014-dn-all-published/21642f2c1e-s5` | 5 | completed | 884 | 9h48m | `f19504abb7` with uncommitted changes | mps |
| `baldi2014-dn-all-200/e5ba492053-s3` | 3 | completed | 200 | 4h15m | `f19504abb7` | mps |
| `baldi2014-dn-all-200/e5ba492053-s4` | 4 | completed | 200 | 4h15m | `f19504abb7` | mps |
| `baldi2014-dn-all-200/e5ba492053-s5` | 5 | completed | 200 | 2h46m | `f19504abb7` with uncommitted changes | mps |
| `baldi2014-dn6-all-published/0e71ceec0f-s1` | 1 | completed | 903 | 23h06m | `1a66618124` | mps |
| `baldi2014-dn6-all-published/0e71ceec0f-s2` | 2 | completed | 804 | 14h17m | `c6e9b7001f` with uncommitted changes | mps |
| `baldi2014-dn6-all-published/0e71ceec0f-s3` | 3 | completed | 783 | 14h14m | `f3c11d9de8` with uncommitted changes | mps |
| `baldi2014-dn6-all-published/0e71ceec0f-s4` | 4 | completed | 806 | 14h12m | `5013dcac2e` with uncommitted changes | mps |
| `baldi2014-dn6-all-published/0e71ceec0f-s5` | 5 | completed | 849 | 14h10m | `01d810dcef` with uncommitted changes | mps |

### Configurations

| Config hash | Config file | Overrides |
| :-- | :-- | :-- |
| `21642f2c1e` | `configs/baldi2014/dn_all_published.yaml` | `train.init_from=runs/baldi2014-dn-all-200/e5ba492053-s{seed}` |
| `e5ba492053` | `configs/baldi2014/dn_all_200.yaml` | none |
| `0e71ceec0f` | `configs/baldi2014/dn6_all_published.yaml` | none |

### Re-running the experiments

Run ids are functions of config and seed, so in a clone at the recorded commit these commands re-create the runs; finished runs are skipped.

```
labmind queue run queue/q007-dn6-published.yaml
labmind queue run queue/q005-i001-final-model.yaml
```

### Software and hardware

Software: Python 3.14.3, numpy 2.4.4, pandas 3.0.2, pyyaml 6.0.3, scikit-learn 1.8.0, scipy 1.17.1, torch 2.11.0 (13 runs). Hardware: Apple M5, Apple GPU (MPS) (13 runs). 8 runs started from a working tree with uncommitted changes; each of those run directories holds the exact diff as `code.diff`.

### Test-set evaluations

These runs account for 5 of the project's 22 test-set evaluations, recorded in `memory/experiments/test_ledger.jsonl`:

| When (UTC) | Run | Split | Reason | Metrics |
| :-- | :-- | :-- | :-- | :-- |
| 2026-12-13 03:14 | `baldi2014-dn-all-published/21642f2c1e-s1` | test | E003 (I001 final model): pre-registered 5-seed test evaluat… | auc 0.8810, discovery_z 6.4617 |
| 2026-12-13 03:14 | `baldi2014-dn-all-published/21642f2c1e-s2` | test | E003 (I001 final model): pre-registered 5-seed test evaluat… | auc 0.8864, discovery_z 6.6298 |
| 2026-12-13 03:14 | `baldi2014-dn-all-published/21642f2c1e-s3` | test | E003 (I001 final model): pre-registered 5-seed test evaluat… | auc 0.8835, discovery_z 6.4851 |
| 2026-12-13 03:14 | `baldi2014-dn-all-published/21642f2c1e-s4` | test | E003 (I001 final model): pre-registered 5-seed test evaluat… | auc 0.8837, discovery_z 6.5323 |
| 2026-12-13 03:14 | `baldi2014-dn-all-published/21642f2c1e-s5` | test | E003 (I001 final model): pre-registered 5-seed test evaluat… | auc 0.8836, discovery_z 6.4852 |
<!-- labmind:end provenance -->

## References
<!-- labmind:begin references -->
The text cites 1 paper, listed in order of first citation; every entry comes from a paper card, and the BibTeX entries are in [references.bib](references.bib).

- Pierre Baldi, Peter Sadowski, and Daniel Whiteson (2014). *Searching for Exotic Particles in High-Energy Physics with Deep Learning*. Nature Communications 5, 4308 (2014). [arXiv:1402.4735](https://arxiv.org/abs/1402.4735). [doi:10.1038/ncomms5308](https://doi.org/10.1038/ncomms5308). BibTeX key `Baldi2014Searching`; paper card [arxiv:1402.4735](../../memory/literature/papers/arxiv-1402.4735.md).
<!-- labmind:end references -->

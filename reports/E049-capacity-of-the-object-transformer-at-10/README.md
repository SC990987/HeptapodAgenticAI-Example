# Capacity of the object transformer at 10M rows: ParT's width or ParT's depth on E041's recipe

<!-- labmind:begin facts -->
This report documents experiment [E049-capacity-of-the-object-transformer-at-10](../../memory/experiments/E049-capacity-of-the-object-transformer-at-10.md) (status running, result pending, stage screening). Its hypothesis, recorded before the runs: E041's object transformer (width 64, 4 blocks, 206,597 parameters) is limited by its capacity at the 10M training rows: with E041's recipe otherwise unchanged (lr 2e-3, 40 epochs, kept 1-epoch EMA), ParT's width (128, 8 heads; 801,929 parameters) or ParT's depth (8 blocks; 406,533 parameters) raises seed 1's kept EMA-1 val AUC above E041's three-seed mean 0.908984 by at least 0.0006; predicted +0.0005 to +0.0030 for the width and +0.0003 to +0.0020 for the depth.

The primary metric is `val_auc` (higher is better), and models are selected on validation data only. The runs in this report have been evaluated on the test set 3 times.

The tables, figures, reproducibility record and references are generated from the run records and memory by `labmind writeup E049-capacity-of-the-object-transformer-at-10` (labmind 0.2.0, 2026-12-21); the rest of the text is kept when they are refreshed.
<!-- labmind:end facts -->

## Summary
<!-- Three to five sentences: the question, what was run, the result with uncertainty, the conclusion. Delete this
comment when done. -->

## 1. Question and hypothesis
<!-- The hypothesis, why it was expected (cite papers as [@BibTeXKey]), and the decision rule fixed before the
runs. Delete this comment when done. -->

## 2. Method
<!-- Data and splits, model, training protocol, what was varied, seeds, fidelity, compute. Delete this comment
when done. -->

## 3. Experiments
<!-- labmind:begin experiments -->
| Experiment | Title | Stage | Status | Result | Runs | Queue | Hypothesis |
| :-- | :-- | :-- | :-- | :-- | --: | :-- | :-- |
| [E049](../../memory/experiments/E049-capacity-of-the-object-transformer-at-10.md) | Capacity of the object transformer at 10M rows: ParT's widt… | screening | running | pending | 2 runs | `queue/q020-e049-capacity-e050-seeds.yaml` | E041's object transformer (width 64, 4 blocks, 206,597 parameters) is limited by its capacity at the 10M training rows: with E041's recipe otherwise unchanged (lr 2e-3, 40 epochs, kept 1-epoch EMA), ParT's width (128, 8… |
| [E041](../../memory/experiments/E041-object-transformer-with-part-pair-featur.md) (baseline) | Object transformer with ParT pair features as attention bia… | screening | completed | supported | 3 runs | `queue/q018-objformer-screens.yaml` | E034's transformer over the six objects, with an attention bias per head learned from four features of each object pair (ln ΔR, ln kT, ln z, ln m², massless four-vectors rebuilt from the scaled columns), reaches a kept… |

Each decision rule is written in the experiment record (linked above), before the runs.
<!-- labmind:end experiments -->

## 4. Results
<!-- labmind:begin results -->
### Screening

The baseline is E041 (Object transformer with ParT pair features as attention biases). Each value is the mean ± sample standard deviation over seeds of a run's best `val_auc`, the checkpoint that model selection keeps. Δ is the difference from the baseline mean, with Welch's two-sided p-value where both sides have at least two seeds.

| Configuration | Experiment | Runs | val_auc | Δ vs. baseline | Epochs | Time per run |
| :-- | :-- | :-- | --: | --: | --: | --: |
| E041 (baseline) | Object transformer with ParT pair features as a… | 3 completed | 0.9080 ± 0.0002 | – | 40 | 2h03m |
| E049a | Capacity of the object transformer at 10M rows:… | 1 completed | 0.9076 | -0.0004 (one seed, no test) | 40 | 4h42m |
| E049b | Capacity of the object transformer at 10M rows:… | 1 completed | 0.9082 | +0.0002 (one seed, no test) | 40 | 3h42m |

The configurations differ in these config keys:

| Configuration | `model.width` | `model.depth` | `model.heads` |
| :-- | :-- | :-- | :-- |
| E041 | `64` | `4` | `4` |
| E049a | `128` | `4` | `8` |
| E049b | `64` | `8` | `4` |

![Screening: val_auc by epoch](figures/screening-auc-curves.png)

Screening: `val_auc` by epoch. Mean over seeds (line) and ±1 standard deviation (band, where two or more seeds exist). [PDF](figures/screening-auc-curves.pdf)

![Screening: comparison of configurations](figures/screening-comparison.png)

Screening: `val_auc` by configuration. Each small dot is one seed; the large dot and whisker show the mean ± 1 standard deviation over seeds; the dashed line marks the baseline mean (grey). [PDF](figures/screening-comparison.pdf)

The table is also available as [CSV](tables/screening.csv), [Markdown](tables/screening.md) and [LaTeX](tables/screening.tex).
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
| `e041-objformer-pairs/da6f2828b5-s1` | 1 | completed | 40 | 1h59m | `3f3e5ffb3e` with uncommitted changes | mps |
| `e041-objformer-pairs/da6f2828b5-s2` | 2 | completed | 40 | 2h09m | `3f3e5ffb3e` with uncommitted changes | mps |
| `e041-objformer-pairs/da6f2828b5-s3` | 3 | completed | 40 | 2h00m | `3f3e5ffb3e` with uncommitted changes | mps |
| `e049-objformer-w128/4f3d0b421f-s1` | 1 | completed | 40 | 4h42m | `41a988fb20` with uncommitted changes | mps |
| `e049-objformer-d8/405d818676-s1` | 1 | completed | 40 | 3h42m | `41a988fb20` with uncommitted changes | mps |

### Configurations

| Config hash | Config file | Overrides |
| :-- | :-- | :-- |
| `da6f2828b5` | `configs/modern/e041_objformer_pairs.yaml` | none |
| `4f3d0b421f` | `configs/modern/e049_objformer_w128.yaml` | none |
| `405d818676` | `configs/modern/e049_objformer_d8.yaml` | none |

### Re-running the experiments

Run ids are functions of config and seed, so in a clone at the recorded commit these commands re-create the runs; finished runs are skipped.

```
labmind queue run queue/q020-e049-capacity-e050-seeds.yaml
labmind queue run queue/q018-objformer-screens.yaml
```

### Software and hardware

Software: Python 3.14.3, numpy 2.4.4, pandas 3.0.2, pyyaml 6.0.3, scikit-learn 1.8.0, scipy 1.17.1, torch 2.11.0 (5 runs). Hardware: Apple M5, Apple GPU (MPS) (5 runs). 5 runs started from a working tree with uncommitted changes; each of those run directories holds the exact diff as `code.diff`.

### Test-set evaluations

These runs account for 3 of the project's 22 test-set evaluations, recorded in `memory/experiments/test_ledger.jsonl`:

| When (UTC) | Run | Split | Reason | Metrics |
| :-- | :-- | :-- | :-- | :-- |
| 2026-12-20 04:52 | `e041-objformer-pairs/da6f2828b5-s1` | test | E045's registered test evaluation of the chosen final model… | auc 0.9093, discovery_z 7.7148 |
| 2026-12-20 04:53 | `e041-objformer-pairs/da6f2828b5-s2` | test | E045's registered test evaluation of the chosen final model… | auc 0.9090, discovery_z 7.6901 |
| 2026-12-20 04:54 | `e041-objformer-pairs/da6f2828b5-s3` | test | E045's registered test evaluation of the chosen final model… | auc 0.9091, discovery_z 7.7379 |
<!-- labmind:end provenance -->

## References
<!-- labmind:begin references -->
The text cites no papers.
<!-- labmind:end references -->

# Two more E041 seeds for the transformer ensemble

<!-- labmind:begin facts -->
This report documents experiment [E050-two-more-e041-seeds-for-the-transformer](../../memory/experiments/E050-two-more-e041-seeds-for-the-transformer.md) (status completed, result supported, stage screening). Its hypothesis, recorded before the runs: Averaging five E041 seeds instead of three raises the transformer ensemble's val AUC: the mean probability of E041's seeds 1-5 at their kept 1-epoch EMA (T5) exceeds T, the mean of seeds 1-3 (0.910938), by more than twice the paired DeLong SE; predicted +0.0002 to +0.0005.

The primary metric is `val_auc` (higher is better), and models are selected on validation data only. The runs in this report have been evaluated on the test set 3 times.

The tables, figures, reproducibility record and references are generated from the run records and memory by `labmind writeup E050-two-more-e041-seeds-for-the-transformer` (labmind 0.2.0, 2026-12-21); the rest of the text is kept when they are refreshed.
<!-- labmind:end facts -->

## Summary
Averaging five seeds of E041's object transformer instead of three raises the ensemble's validation AUC from
0.910938 (T, the final model chosen in E045) to 0.911383 (T5), a gain of +0.000446 with a paired DeLong standard
error of 0.000028 on the 500,000 validation rows. Seeds 4 and 5, trained with E041's configuration unchanged, read
0.909141 and 0.908900 at their kept 1-epoch weight EMA, within the spread of seeds 1-3 (five-seed mean 0.908999,
SD 0.000156). The gain lies inside the range predicted before the runs (+0.0002 to +0.0005), and the registered rule
reads it as supported. Over k = 1-5 seeds the ensembles follow AUC(k) = A - B/k with A = 0.911975 and B = 0.002979;
extrapolated, more seeds of this network would approach a validation AUC of about 0.9120.

## 1. Question and hypothesis
E045 chose T, the mean probability of E041's three seeds at their kept 1-epoch weight EMA (`ema1_best`), as the
project's final model: validation AUC 0.910938 and test AUC 0.911091, +0.001954 over its mean member on validation.
If the members are exchangeable and their seed noise partly independent, an average of k members reads
AUC(k) = A - B/k, the form of the variance term of a mean of k draws. Through E041's one- and three-seed values
(A = 0.911915, B = 0.002931) five seeds would read about 0.91133, +0.0004 over T; the two new seeds' own levels move
that by about 0.0001 at E041's seed SD of 0.000183.

The hypothesis, recorded before the runs: T5, the mean probability of seeds 1-5 at `ema1_best`, exceeds T by more
than twice the paired DeLong standard error on the same validation rows; predicted gain +0.0002 to +0.0005. Rule 1
reads the gain as supported if it exceeds twice its standard error, refuted if it is at most zero, and inconclusive
otherwise. Rule 2 reports, with no decision attached, each new seed's kept EMA-1 beside seeds 1-3, the k-seed
ensembles for k = 1-5 (each the mean over all k-subsets of the five seeds) and the least-squares fit of
AUC(k) = A - B/k, which E049's rule 3 uses to price a larger network against more E041 seeds. Before the rule is
read, each new run passes three checks: a CPU readout of `ema1_best.pt` within 1e-6 of `summary.json`, the epoch
stored in the checkpoint equal to `summary.json`'s, and no iCloud copy in `checkpoints/` (issue I009). T5 does not
become a final model through this experiment: the next final model's registration lists it among its candidates.

## 2. Method
The data are the UCI HIGGS events of [@Baldi2014Searching]: simulated collisions described by 21 low-level and 7
high-level features, about 53% of them signal. This project's `paper` protocol (`data.protocol: paper`), the split
of the authors' released code, trains on rows [0, 10M), validates on [10M, 10.5M) and holds out [10.5M, 11M) as the
test split; the paper itself states validation and test sets of 500,000 events.

The network is E041's object transformer (`configs/modern/e041_objformer_pairs.yaml`, hash `da6f2828b5`): eight
tokens per event (a class token, an event token built from the seven high-level features, the lepton, the missing
energy and four jets), width 64, four pre-norm blocks with four heads, and per-head attention biases learned from four
features of each object pair (ln ΔR, ln k_T, ln z, ln m²), the pair interaction features of the Particle Transformer
[@Qu2022ParticleTF]. The network computes these pair quantities from massless
four-vectors that it rebuilds from the 28 input columns; E041's report gives their definitions and sources. It has
206,597 parameters. Training uses AdamW at learning rate 2e-3 with weight decay 2e-2 on the linear weights, batch
1024, one warm-up epoch and then a cosine schedule over 40 epochs; the 1-epoch weight EMA is read on validation at
every epoch and kept at its best AUC (`checkpoints/ema1_best.pt`).

Seeds 4 and 5 were trained with this configuration unchanged; seeds 1-3 are E041's runs. Seeds 1-3 ran from commit
3f3e5ff and seeds 4-5 from 41a988f; between the two, `src/` changed only in `higgs/evaluate.py` (the
`--symmetry-copies` option), which training does not call. T and T5 average their members' sigmoid probabilities at
`ema1_best` on the 500,000 validation rows, and the gain's standard error is the paired DeLong standard error of two
AUCs read on the same rows. Each new seed took about 2 h alone on the M5's GPU (7,056 and 7,008 s).

## 3. Experiments
Two runs, `e041-objformer-pairs/da6f2828b5-s4` and `-s5`, at full fidelity (10M training rows, 40 epochs), were
entries 2 and 3 of queue q020. They trained one at a time after E049's two runs, on 2026-12-21 from 00:17 to
04:11 CST. The analysis reads validation data only; the three test evaluations listed for these runs are E045's
registered evaluation of seeds 1-3, made before this experiment.

<!-- labmind:begin experiments -->
| Experiment | Title | Stage | Status | Result | Runs | Queue | Hypothesis |
| :-- | :-- | :-- | :-- | :-- | --: | :-- | :-- |
| [E050](../../memory/experiments/E050-two-more-e041-seeds-for-the-transformer.md) | Two more E041 seeds for the transformer ensemble | screening | completed | supported | 2 runs | `queue/q020-e049-capacity-e050-seeds.yaml` | Averaging five E041 seeds instead of three raises the transformer ensemble's val AUC: the mean probability of E041's seeds 1-5 at their kept 1-epoch EMA (T5) exceeds T, the mean of seeds 1-3 (0.910938), by more than twi… |
| [E045](../../memory/experiments/E045-final-ensemble-q018-s-transformer-seeds.md) (baseline) | Final ensemble: q018's transformer seeds with E031's five M… | final | completed | refuted | 3 runs | – | Mixing the three q018 seeds of the transformer variant that E034's and E041's registered outcomes pick with E031's five E028 networks, at equal weight per architecture, reads a higher val AUC than either alone, because… |

Each decision rule is written in the experiment record (linked above), before the runs.
<!-- labmind:end experiments -->

## 4. Results
<!-- labmind:begin results -->
### Screening

E045/E050 (Final ensemble: q018's transformer seeds with E031's five MLPs, chosen on valid…; 5 completed) reaches a best `val_auc` of 0.9080 ± 0.0001 over 5 seeds. Values are the mean ± sample standard deviation over seeds of each run's best validation value, the checkpoint that model selection keeps.

![Screening: val_auc by epoch](figures/screening-auc-curves.png)

Screening: `val_auc` by epoch. Mean over seeds (line) and ±1 standard deviation (band, where two or more seeds exist). [PDF](figures/screening-auc-curves.pdf)

These numbers are also available as [CSV](tables/screening.csv), [Markdown](tables/screening.md) and [LaTeX](tables/screening.tex).
<!-- labmind:end results -->

All five runs pass the pre-rule checks. The CPU readouts of `ema1_best.pt` agree with `summary.json` within 2.0e-9,
the stored epochs (30, 31, 30, 30 and 30) equal `summary.json`'s, and no `checkpoints/` folder holds an iCloud
copy (`tables/q020_readout.txt`). Seeds 4 and 5 read 0.909141 and 0.908900 at their kept EMA-1, beside seeds 1-3's
0.909184, 0.908943 and 0.908825; the five-seed mean is 0.908999 with SD 0.000156. The screening table above gives each
run's best live-weight AUC (0.9080 ± 0.0001), not the kept EMA-1 that the rule reads (issue I004).

Rule 1: AUC(T5) = 0.911383 against AUC(T) = 0.910938, a gain of +0.000446 with paired DeLong standard error
0.000028 (z = 15.6). The gain exceeds twice its standard error, so the rule reads it as supported, and it falls
inside the predicted +0.0002 to +0.0005.

Rule 2 reports the ensembles of k seeds, each the mean validation AUC over all k-subsets of the five seeds:

| k | subsets | val AUC |
|---|---|---|
| 1 | 5 | 0.908999 |
| 2 | 10 | 0.910480 |
| 3 | 10 | 0.910981 |
| 4 | 5 | 0.911232 |
| 5 | 1 | 0.911383 |

The least-squares fit of AUC(k) = A - B/k over k = 1-5 gives A = 0.911975 and B = 0.002979, with residuals between
-5.5e-6 and +3.6e-6. The two-point fit registered from seeds 1-3 (A = 0.911915, B = 0.002931) predicted 0.911329 for
k = 5, 0.000054 below the measured value. E049's rule 3 uses the five-point fit.

The rigor review accepted rule 1's reading with two caveats: the paired DeLong standard error covers the sampling of
validation rows only, not seed noise, and T5 contains T's three members, so the two ensembles are nested. The test
AUCs that the provenance table lists for seeds 1-3 come from E045's registered evaluation; seeds 4 and 5 have none.

## 5. Discussion and limitations
The five-point fit puts the limit of this network's ensembles at A = 0.911975 on validation. Each further seed adds
less: seven seeds would read about 0.911549, +0.000166 over T5, and T5 is 0.000592 below the limit. At about 2 h of
GPU time per seed, more E041 seeds are a slow route to a higher AUC. E049's two larger networks read 0.911100 and
0.910934 as single networks, close to T's 0.910938, and E049's stage 2 tests them with two more seeds each.

The largest threat to validity is selection on the validation rows. Each member's `ema1_best` is the best of its 40
validation readouts, so T and T5 carry an optimistic bias on these rows. E045's test evaluation of T read 0.911091,
above T's validation AUC, which gives no sign that the bias is large; T5's own test value will come only through the
next final model's registered evaluation. The fit assumes exchangeable members whose seed noise averages out as 1/k.
The k-subsets reuse the same five seeds, so residuals below 6e-6 do not measure the fit's uncertainty, and five
points cannot distinguish 1/k from a slower decay beyond k = 5; a sixth and seventh seed would test the
extrapolation that E049's rule 3 relies on.

## Reproducibility
<!-- labmind:begin provenance -->
Each run directory (`runs/<run id>/`, kept out of git) holds the run's exact config (`config.yaml`), its environment record (`meta.json`), its metrics and its checkpoints; `memory/experiments/runs.jsonl` keeps one compact record per run in git.

### Runs

| Run | Seed | State | Epochs | Training time | Code (git) | Device |
| :-- | --: | :-- | --: | --: | :-- | :-- |
| `e041-objformer-pairs/da6f2828b5-s1` | 1 | completed | 40 | 1h59m | `3f3e5ffb3e` with uncommitted changes | mps |
| `e041-objformer-pairs/da6f2828b5-s2` | 2 | completed | 40 | 2h09m | `3f3e5ffb3e` with uncommitted changes | mps |
| `e041-objformer-pairs/da6f2828b5-s3` | 3 | completed | 40 | 2h00m | `3f3e5ffb3e` with uncommitted changes | mps |
| `e041-objformer-pairs/da6f2828b5-s4` | 4 | completed | 40 | 1h57m | `41a988fb20` with uncommitted changes | mps |
| `e041-objformer-pairs/da6f2828b5-s5` | 5 | completed | 40 | 1h56m | `41a988fb20` with uncommitted changes | mps |

### Configurations

All runs use configuration `da6f2828b5`: `configs/modern/e041_objformer_pairs.yaml`.

### Re-running the experiments

Run ids are functions of config and seed, so in a clone at the recorded commit these commands re-create the runs; finished runs are skipped.

```
labmind queue run queue/q020-e049-capacity-e050-seeds.yaml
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
The text cites 2 papers, listed in order of first citation; every entry comes from a paper card, and the BibTeX entries are in [references.bib](references.bib).

- Pierre Baldi, Peter Sadowski, and Daniel Whiteson (2014). *Searching for Exotic Particles in High-Energy Physics with Deep Learning*. Nature Communications 5, 4308 (2014). [arXiv:1402.4735](https://arxiv.org/abs/1402.4735). [doi:10.1038/ncomms5308](https://doi.org/10.1038/ncomms5308). BibTeX key `Baldi2014Searching`; paper card [arxiv:1402.4735](../../memory/literature/papers/arxiv-1402.4735.md).
- Huilin Qu, Congqiao Li, and Sitian Qian (2022). *Particle Transformer for Jet Tagging*. Proceedings of the 39th International Conference on Machine Learning, PMLR 162:18281-18292, 2022. [arXiv:2202.03772](https://arxiv.org/abs/2202.03772). BibTeX key `Qu2022ParticleTF`; paper card [arxiv:2202.03772](../../memory/literature/papers/arxiv-2202.03772.md).
<!-- labmind:end references -->

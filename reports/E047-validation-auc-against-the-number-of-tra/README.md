# Validation AUC against the number of training rows for E035's MLP and E034's transformer

<!-- labmind:begin facts -->
This report documents experiment [E047-validation-auc-against-the-number-of-tra](../../memory/experiments/E047-validation-auc-against-the-number-of-tra.md) (status completed, result refuted, stage screening). Its hypothesis, recorded before the runs: Training rows of this kind are no longer the main lever: for both recipes (weight decay scaled with the row count) the gain from 5M to 10M training rows is below 0.002 in val AUC on the validation rows without a training twin, and a fit of 1 - AUC = a n^(-b) + c puts the AUC that unlimited rows of this kind would reach, 1 - c, below 0.95 (or leaves c unidentified, with 0.95 needing more than ten times the available rows under the fit with c = 0).

The primary metric is `val_auc` (higher is better), and models are selected on validation data only. None of the runs in this report has been evaluated on the test set.

The tables, figures, reproducibility record and references are generated from the run records and memory by `labmind writeup E047-validation-auc-against-the-number-of-tra` (labmind 0.2.0, 2026-12-20); the rest of the text is kept when they are refreshed.
<!-- labmind:end facts -->

## Summary
E047 measured how much more training rows of the same kind could add to the project's two recipes, and whether either
could reach the project's target AUC of 0.95: E035's MLP and E034's transformer were trained for 40 epochs on the first
312,500 to 5M rows of the 10M-row training split, with the weight decay scaled by 10M/n, and read at their kept 1-epoch
weight EMA on the 477,163 validation rows without a training twin, beside E035's and E034's runs on all 10M rows. From
5M to 10M rows the MLP gained +0.00923 (SE 0.00107) and the transformer +0.00354 (SE 0.00033 under its 10M seed SD,
0.00118 under the MLP's pooled one), both above the 0.002 that the registered hypothesis predicted, so neither recipe is
saturated by data and the hypothesis is refuted. The MLP's curve does not bend and the floor of its fit is not
identified (rule 5): its power law without a floor reaches AUC 0.95 at 713 times the 10M rows (95% interval 299 to
2,141), while the free fit and a power law through the last doubling put it at about 45 and 390 times. The
transformer's curve bends, and its fit puts the AUC that unlimited rows of this kind would give it, at its fixed size of
201,857 parameters, at 0.914 (0.911 to 0.921; rule 6), an interval that holds no seed noise below 10M rows, where each
size has one seed. HIGGS holds no more rows of this kind, and under these fits no number of rows that it holds brings
either recipe near 0.95; the fits describe these two recipes, not the AUC that the 28 features allow.

## 1. Question and hypothesis
The project's target of test AUC 0.95, set on 2026-12-19 (TASK.md), raised the question of how high an AUC HIGGS allows.
The literature searches of that day found no published estimate of the attainable AUC or of the Bayes error, and no
credible full-data result above 0.893, the six-layer network of [@Baldi2014Searching] (Supplementary Table 3); the AUC
of 0.94 stated in [@Siegel2016Adaptive] (arXiv v1, Sec. "Performance Evaluation", l.865-867) has no split, run count or
table behind it. Bayes-error estimators do not apply to these data. The direct estimator of [@Ishida2022IsTP] is the
mean of $\min(c_i, 1 - c_i)$ over soft labels $c_i = p(y = +1 \mid x_i)$ (l.1123); hard labels count as noisy soft
labels (l.1212), for which an unbiased estimate needs sign labels, $\mathrm{sign}[p(y = +1 \mid x_i) - 0.5]$ (l.1171),
and HIGGS has one hard label per event and no such signal. A network's probabilities cannot stand in for the soft
labels: through the choice of its temperature, a fixed classifier "can be made to report any proxy value whatsoever"
[@Khandale2026The] (Abstract, l.59). Nearest-neighbour bounds "hold only in the asymptotic regime"
[@Renggli2021EvaluatingBE] (Sec. "BER estimators", l.441). All of these concern the 0-1 error (the Bayes error rate),
not the AUC.

What can be measured is how far more rows of the same kind take a given recipe. Scaling-law studies measure the error
against the size of the training set and fit a power law plus a constant. For recommendation models, "The constant
($\gamma$) in the power-law trend captures the irreducible error" [@Ardalani2022Understanding] (Sec. "Summary", l.243);
over four deep-learning domains, [@Hestness2017Deep] found that better architectures and optimizers move a learning
curve's intercept but not its exponent (Introduction, l.107); and for language models trained on fixed data,
[@Kim2025PretrainingUI] estimate a recipe's "best possible performance via the asymptote of its scaling law" (Abstract),
there a law in the parameter count. A constant fitted against the training-set size is the limit of one recipe under
more data of the same kind, not the Bayes limit, and it is poorly determined until the curve bends: the applications in
[@Hestness2017Deep] had not reached the region of irreducible error (Sec. "The Learning Curves of Real Applications",
l.444).

For scale, the registration put the distance to 0.95 in rows. From about 0.905, the best exploratory validation mixture
at the time (E034's record, Analysis), to 0.95, 1 − AUC must fall from 0.095 to 0.05, by a factor of 1.9, and without a
floor that takes $1.9^{1/b}$ times the rows: 8 times at b = 0.309, the exponent of ImageNet top-1 error in
[@Hestness2017Deep] (Sec. "Image Classification", l.320), and 210 to 1,250 times at b = 0.12 to 0.09, the data exponents
in [@Ardalani2022Understanding] (Table `tab:summary`). Neither exponent carries over to HIGGS: the metrics differ,
[@Hestness2017Deep] re-sized its models at every training-set size for its main, composite curves (l.189-195, l.240),
and the exponents of [@Ardalani2022Understanding] describe, on the Pareto frontier over model sizes (Table `tab:summary`
caption, l.222; `fig:dse` caption, l.289), the part of a normalized entropy above a fitted constant, after one epoch of
training. The other lever measured in the project, seeds in an ensemble, gave E028's MLPs +0.0015, +0.0020 and +0.0022
with 2, 3 and 4 seeds, levelling off near +0.003 (E031).

The hypothesis was written on 2026-12-19, before any run of E047 and before q018's results were read: training rows of
this kind are no longer the main lever. For both recipes, with the weight decay scaled with the row count, the gain
from 5M to 10M training rows is below 0.002 in validation AUC on the rows without a training twin, and a fit of
$1 - \mathrm{AUC} = a\,n^{-b} + c$ puts the AUC that unlimited rows of this kind would reach, $1 - c$, below 0.95, or
leaves c unidentified with 0.95 needing more than ten times the available rows under the fit with c = 0.

The rule was amended at 16:15 CST that day, before any run, after a review of the data path: the decay is scaled with
n, the metric is read on the rows without a training twin, and every size logs its training loss. The analysis choices
were fixed at 16:50 CST in `analysis/e047_learning_curve.py`, whose self-test (54 checks on synthetic curves with a
floor, without one and with noise) passed before the first run; the record that holds the rule was committed at
21:59 CST, after six of the 15 runs had finished (section 4, rigor review). Rule 1 sets the points (section 2) and
reruns at 80 epochs any run whose 1-epoch EMA peaks at its last epoch, the longer run counting; rule 2 sets the recipe
at each n; rule 3 reports, per primary arm, the gain from 5M to 10M with its SE and the fit with 95% intervals from
1,000 bootstrap resamples. Three outcomes follow. (4) Data-saturated: the gain is below 0.002 and the interval of
$1 - c$ lies below 0.95, so more rows of this kind would not bring the recipe to 0.95. (5) Not identified: the interval
of c includes 0; reported instead is the multiple of 10M rows at which the fit with c = 0 reaches 0.95, with its
interval. (6) Otherwise the intervals are reported as measured. E047 decides nothing about the final model, and no
test row is read.

## 2. Method
HIGGS holds 11 million simulated events, each described by 21 low-level features (momenta, missing transverse momentum
and b-tags) and seven high-level invariant masses computed from them [@Baldi2014Searching]. The project's paper protocol
takes the authors' split as their released code sets it (`physics.py` in the uci-igb/higgs-susy repository, l.44-62):
training rows [0, 10M), validation rows [10M, 10.5M) and test rows [10.5M, 11M); the paper itself gives the validation
and test sets as 500,000 events each [@Baldi2014Searching]. E047 trains on the first n rows of the training split
(`data.train_limit`), n = 312,500, 625,000, 1.25M, 2.5M and 5M, nested subsets one doubling apart, and takes its 10M
points from existing runs. This is the measurement of [@Hestness2017Deep], training subsets "in steps of roughly
2$\times$" with one validation set disjoint from all of them (l.185), over 2 to 3 orders of magnitude there and over 1.5
here (0.9 for the transformer, which starts at 1.25M rows). The test rows are not read.

Every point is the AUC of a run's kept 1-epoch weight EMA (`ema1_best`) on the 477,163 of the 500,000 validation rows
that have no byte-identical row among the 10M training rows (issue I007; `val_twins == 0` in
`data/processed/twins/twins-paper-e71f87dd402a.npz`), the same rows at every n; the AUC on all 500,000 rows is reported
beside it. The first n rows hold from 734 (at 312,500 rows) to 11,621 (at 5M) of the 23,276 training rows that have a
validation twin, so on all rows the larger sizes could gain from memorized twins; the twin-free rows remove that
difference. The kept epoch is the one at which the EMA peaked on all 500,000 rows during training. Each kept EMA was
scored again on the CPU for its per-example scores
(`python -m higgs.evaluate <run> --split val --checkpoint ema1_best --device cpu`), and a point is the mean over its
seeds.

Both primary arms keep their 10M recipe except for the weight decay. The MLP is E035's
(`configs/modern/i006_control.yaml`): a 5x512 SiLU network with BatchNorm before each SiLU, trained with AdamW at lr
4e-3 and batch 1,024 under a cosine learning-rate schedule over 40 epochs with one warm-up epoch, ending at 1e-5; its
1-epoch EMA is read with BatchNorm statistics re-estimated on 262,144 training rows and kept at its best validation AUC.
The transformer is E034's (`configs/modern/e034_objformer.yaml`): one token for each of the six reconstructed objects,
an event token for the seven masses and a class token, four pre-norm blocks of width 64 with four heads, and 201,857
parameters ([E034's report](../E034-transformer-over-the-six-objects-with-th/README.md), section 2), trained with the
same batch and schedule at lr 2e-3, its EMA read as it is. It computes no pair quantity and reads only the 28 columns.

The weight decay of each primary arm is its 10M value, 2e-2, multiplied by 10M/n: 0.64, 0.32, 0.16, 0.08 and 0.04 from
312,500 to 5M rows. In the analysis of [@Wang2024HowTS], the torch form of AdamW, which shrinks the weights by
$\eta\lambda$ per step for learning rate $\eta$ and weight decay $\lambda$, makes the weights an exponential moving
average of recent updates over about $1/(\eta\lambda)$ steps (Sec. "AdamW as an EMA", l.429), that is
$\tau_{\mathrm{epoch}} = 1/(\eta\lambda N/B)$ epochs for N training rows and batch size B (Eq. `eq:tauepoch`, l.668),
and the optimal $\tau_{\mathrm{epoch}}$ "is stable across model and dataset sizes" (Introduction, l.294). Scaling
$\lambda$ by 1/n keeps $\tau_{\mathrm{epoch}}$ at its 10M value (Eq. `eq:lambda:dataset_size`). With the decay
unscaled, the MLP's timescale would grow from 1.3 epochs at 10M rows to 41 at 312,500, and the small sizes would be
less regularized than the 10M runs; the secondary arm, E035's MLP with the decay left at 2e-2 at every n, measures how
much this choice moves the curve.

Everything else follows the 10M recipe, which leaves differences that grow as n shrinks. An epoch has n/1,024 steps,
so the warm-up, the cosine and the EMA windows, all set in epochs, span fewer steps, and a run takes n/10M of the 10M
run's optimizer steps; Adam's second-moment horizon of 1,000 steps spans 3.3 epochs at 312,500 rows against 0.1 at
10M. The primary MLP has seed 1 at every size and seed 2 at 2.5M and 5M, the transformer seed 1 at 1.25M, 2.5M and
5M, and the secondary arm seed 1 at every size. The 10M points are E035's seeds 1-3 (queue q014), the 10M point of
both MLP arms since their decays coincide there, and E034's seeds 1-3 (queue q018).

The fit is $1 - \mathrm{AUC} = A\,x^{-b} + c$ with $x = n/10\mathrm{M}$, so that $a = A\,(10\mathrm{M})^{b}$, by
unweighted least squares on the point means, with $A \ge 0$, $b \in [0.01, 4]$ and c unconstrained: a negative c
describes a curve with no floor, one that would pass AUC 1, so "the interval of c includes 0" is a real test. The 95%
intervals are percentiles over 1,000 bootstrap resamples, each drawing the points with replacement and, within a drawn
point with several seeds, its seeds; a resample with fewer than three distinct sizes cannot determine three parameters
and is left out and counted. For the transformer's four sizes that removes about a third of the resamples, so its
intervals are conditional on at least three sizes, and its fit is read beside the MLP's rather than alone. The fit
with c = 0, $1 - \mathrm{AUC} = A\,x^{-b}$, reaches 0.95 at $(A/0.05)^{1/b}$ times the 10M rows. The gain from 5M to
10M is the difference of the point means; its SE is $s\sqrt{1/k_{5\mathrm{M}} + 1/k_{10\mathrm{M}}}$, with $k$ the
seeds of a point and $s$ the seed SD pooled over the arm's points that have several seeds, and rule 4 compares the
point estimate with 0.002.

The 15 runs took 13,644 s (3.79 h) of wall-clock time, one at a time on the GPU of an Apple M5 (MPS), against about
3.5 h estimated: 171 to 1,108 s per MLP run, and 1,392 s, 2,659 s and 3,357 s for the transformer at 1.25M, 2.5M and
5M rows. The readout, `analysis/e047_learning_curve.py` (unchanged since commit 6345e0a), reads the 21 run folders, the
twin index and the validation labels, and refuses any file whose name contains "test".

## 3. Experiments
E047 has two primary arms, on which the rule decides, and one secondary arm, read as information. Its 15 runs of 40
epochs ran one at a time in queue q019 (`queue/q019-e047-learning-curve.yaml`) and were read on 2026-12-20 at 00:06
CST. Each run's configuration differs from its arm's 10M configuration only in `experiment.name`, `data.train_limit`,
`runtime.log_every_steps` (100, which does not enter the run id) and, in the primary arms, `optim.weight_decay`
(`tests/test_e047_configs.py`); no code under `src/` changed. The 10M points reuse E035's three runs, listed below as
the baseline, and E034's three runs, which belong to E034 and are documented in [E034's
report](../E034-transformer-over-the-six-objects-with-th/README.md) rather than in the generated tables of this one.

<!-- labmind:begin experiments -->
| Experiment | Title | Stage | Status | Result | Runs | Queue | Hypothesis |
| :-- | :-- | :-- | :-- | :-- | --: | :-- | :-- |
| [E047](../../memory/experiments/E047-validation-auc-against-the-number-of-tra.md) | Validation AUC against the number of training rows for E035… | screening | completed | refuted | 15 runs | `queue/q019-e047-learning-curve.yaml` | Training rows of this kind are no longer the main lever: for both recipes (weight decay scaled with the row count) the gain from 5M to 10M training rows is below 0.002 in val AUC on the validation rows without a trainin… |
| [E035](../../memory/experiments/E035-i006-screen-control-batchnorm-mlp-weight.md) (baseline) | I006 screen control: BatchNorm MLP, weight decay 2e-2 on al… | screening | completed | supported | 3 runs | `queue/q014-i006-screen.yaml` | At 40 epochs on the full data the control shows the late memorization this screen measures: the 1-epoch EMA, read with re-estimated BatchNorm statistics, peaks at epoch 38 or earlier in every seed and loses more than fo… |

Each decision rule is written in the experiment record (linked above), before the runs.
<!-- labmind:end experiments -->

## 4. Results
The generated table, its CSV, Markdown and LaTeX copies (`tables/screening.*`) and the two generated figures read each
run's live weights at their best epoch on all 500,000 validation rows (issue I004) and compare every size with E035 at
10M rows. That is not E047's metric: the rule reads the kept 1-epoch EMA on the twin-free rows, which the text quotes.
The labels follow the configurations: E047a-e are the primary MLP at 312,500 to 5M rows, E047f-h the transformer at
1.25M, 2.5M and 5M rows, and E047i-m the MLP with the decay unscaled at 312,500 to 5M rows. The live weights read below
the kept EMA, most for the MLP, whose live weights decline late in the schedule (issue I006): at 10M rows E035 reads
0.8913 at its best live epoch against 0.89668 at its kept EMA-1 on all rows.

<!-- labmind:begin results -->
### Screening

The baseline is E035 (I006 screen control: BatchNorm MLP, weight decay 2e-2 on all weight matrices, 4…). Each value is the mean ± sample standard deviation over seeds of a run's best `val_auc`, the checkpoint that model selection keeps. Δ is the difference from the baseline mean, with Welch's two-sided p-value where both sides have at least two seeds.

| Configuration | Experiment | Runs | val_auc | Δ vs. baseline | Epochs | Time per run |
| :-- | :-- | :-- | --: | --: | --: | --: |
| E035 (baseline) | I006 screen control: BatchNorm MLP, weight deca… | 3 completed | 0.8913 ± 0.0002 | – | 40 | 31m01s |
| E047a | Validation AUC against the number of training r… | 1 completed | 0.8347 | -0.0566 (one seed, no test) | 40 | 2m52s |
| E047b | Validation AUC against the number of training r… | 1 completed | 0.8434 | -0.0479 (one seed, no test) | 40 | 3m47s |
| E047c | Validation AUC against the number of training r… | 1 completed | 0.8540 | -0.0373 (one seed, no test) | 40 | 5m27s |
| E047d | Validation AUC against the number of training r… | 2 completed | 0.8676 ± 0.0006 | -0.0237 (p = 0.0068) | 40 | 9m34s |
| E047e | Validation AUC against the number of training r… | 2 completed | 0.8800 ± 0.0015 | -0.0113 (p = 0.058) | 40 | 16m57s |
| E047f | Validation AUC against the number of training r… | 1 completed | 0.8890 | -0.0022 (one seed, no test) | 40 | 23m12s |
| E047g | Validation AUC against the number of training r… | 1 completed | 0.8964 | +0.0051 (one seed, no test) | 40 | 44m18s |
| E047h | Validation AUC against the number of training r… | 1 completed | 0.9019 | +0.0106 (one seed, no test) | 40 | 55m57s |
| E047i | Validation AUC against the number of training r… | 1 completed | 0.8348 | -0.0564 (one seed, no test) | 40 | 3m00s |
| E047j | Validation AUC against the number of training r… | 1 completed | 0.8453 | -0.0460 (one seed, no test) | 40 | 4m12s |
| E047k | Validation AUC against the number of training r… | 1 completed | 0.8553 | -0.0360 (one seed, no test) | 40 | 5m54s |
| E047l | Validation AUC against the number of training r… | 1 completed | 0.8633 | -0.0279 (one seed, no test) | 40 | 9m18s |
| E047m | Validation AUC against the number of training r… | 1 completed | 0.8753 | -0.0160 (one seed, no test) | 40 | 16m23s |

The configurations differ in these config keys:

| Configuration | `data.train_limit` | `model.widths` | `model.activation` | `model.init_std.first` | `model.init_std.hidden` | `model.init_std.output` | `model.norm` | `model.dropout_top` | `model.residual` | `optim.lr` | `optim.weight_decay` | `model.init_std` | `model.kind` | `model.width` | `model.depth` | `model.heads` | `model.ffn_mult` | `model.pair_bias` |
| :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- |
| E035 | `None` | `[512, 512, 512, 512, 512]` | `silu` | `0.1` | `0.05` | `0.001` | `batch` | `0` | `False` | `0.004` | `0.02` | `None` | `None` | `None` | `None` | `None` | `None` | `None` |
| E047a | `312500` | `[512, 512, 512, 512, 512]` | `silu` | `0.1` | `0.05` | `0.001` | `batch` | `0` | `False` | `0.004` | `0.64` | `None` | `None` | `None` | `None` | `None` | `None` | `None` |
| E047b | `625000` | `[512, 512, 512, 512, 512]` | `silu` | `0.1` | `0.05` | `0.001` | `batch` | `0` | `False` | `0.004` | `0.32` | `None` | `None` | `None` | `None` | `None` | `None` | `None` |
| E047c | `1250000` | `[512, 512, 512, 512, 512]` | `silu` | `0.1` | `0.05` | `0.001` | `batch` | `0` | `False` | `0.004` | `0.16` | `None` | `None` | `None` | `None` | `None` | `None` | `None` |
| E047d | `2500000` | `[512, 512, 512, 512, 512]` | `silu` | `0.1` | `0.05` | `0.001` | `batch` | `0` | `False` | `0.004` | `0.08` | `None` | `None` | `None` | `None` | `None` | `None` | `None` |
| E047e | `5000000` | `[512, 512, 512, 512, 512]` | `silu` | `0.1` | `0.05` | `0.001` | `batch` | `0` | `False` | `0.004` | `0.04` | `None` | `None` | `None` | `None` | `None` | `None` | `None` |
| E047f | `1250000` | `None` | `gelu` | `None` | `None` | `None` | `layer` | `None` | `None` | `0.002` | `0.16` | `None` | `objformer` | `64` | `4` | `4` | `4` | `None` |
| E047g | `2500000` | `None` | `gelu` | `None` | `None` | `None` | `layer` | `None` | `None` | `0.002` | `0.08` | `None` | `objformer` | `64` | `4` | `4` | `4` | `None` |
| E047h | `5000000` | `None` | `gelu` | `None` | `None` | `None` | `layer` | `None` | `None` | `0.002` | `0.04` | `None` | `objformer` | `64` | `4` | `4` | `4` | `None` |
| E047i | `312500` | `[512, 512, 512, 512, 512]` | `silu` | `0.1` | `0.05` | `0.001` | `batch` | `0` | `False` | `0.004` | `0.02` | `None` | `None` | `None` | `None` | `None` | `None` | `None` |
| E047j | `625000` | `[512, 512, 512, 512, 512]` | `silu` | `0.1` | `0.05` | `0.001` | `batch` | `0` | `False` | `0.004` | `0.02` | `None` | `None` | `None` | `None` | `None` | `None` | `None` |
| E047k | `1250000` | `[512, 512, 512, 512, 512]` | `silu` | `0.1` | `0.05` | `0.001` | `batch` | `0` | `False` | `0.004` | `0.02` | `None` | `None` | `None` | `None` | `None` | `None` | `None` |
| E047l | `2500000` | `[512, 512, 512, 512, 512]` | `silu` | `0.1` | `0.05` | `0.001` | `batch` | `0` | `False` | `0.004` | `0.02` | `None` | `None` | `None` | `None` | `None` | `None` | `None` |
| E047m | `5000000` | `[512, 512, 512, 512, 512]` | `silu` | `0.1` | `0.05` | `0.001` | `batch` | `0` | `False` | `0.004` | `0.02` | `None` | `None` | `None` | `None` | `None` | `None` | `None` |

![Screening: val_auc by epoch](figures/screening-auc-curves.png)

Screening: `val_auc` by epoch. Mean over seeds (line) and ±1 standard deviation (band, where two or more seeds exist); 5 more configuration(s) left out to keep the chart readable: E047i Validation AUC against the nu…, E047j Validation AUC against the nu…, E047k Validation AUC against the nu…, E047l Validation AUC against the nu…, E047m Validation AUC against the nu…. [PDF](figures/screening-auc-curves.pdf)

![Screening: comparison of configurations](figures/screening-comparison.png)

Screening: `val_auc` by configuration. Each small dot is one seed; the large dot and whisker show the mean ± 1 standard deviation over seeds; the dashed line marks the baseline mean (grey). [PDF](figures/screening-comparison.pdf)

The table is also available as [CSV](tables/screening.csv), [Markdown](tables/screening.md) and [LaTeX](tables/screening.tex).
<!-- labmind:end results -->

### Points and checks
All 21 runs completed and were configured as queued; every CPU readout lies within 2.6e-09 of the training's own
readout of the same EMA, and the score files' labels equal the validation labels. In every run the kept epoch is the
best of the EMA's readouts and none is the last, so rule 1 needed no 80-epoch rerun and the verdicts are final. A
second run of the readout gave identical output ([text](tables/e047_readout.txt), [JSON](tables/e047_readout.json)).

Twin-free validation AUC (477,163 rows) of the kept 1-epoch EMA, as mean ± seed SD with the number of seeds in
parentheses:

| Training rows n | MLP, decay 2e-2 × 10M/n | Transformer, decay 2e-2 × 10M/n | MLP, decay 2e-2 unscaled |
|---:|---:|---:|---:|
| 312,500 | 0.84617 (1) | not run | 0.84436 (1) |
| 625,000 | 0.85514 (1) | not run | 0.85422 (1) |
| 1,250,000 | 0.86470 (1) | 0.89108 (1) | 0.86183 (1) |
| 2,500,000 | 0.87662 ± 0.00054 (2) | 0.89824 (1) | 0.87103 (1) |
| 5,000,000 | 0.88677 ± 0.00227 (2) | 0.90287 (1) | 0.88200 (1) |
| 10,000,000 | 0.89600 ± 0.00013 (3, E035) | 0.90641 ± 0.00029 (3, E034) | 0.89600 ± 0.00013 (3, E035) |

The kept epochs were 23-26 for the MLP below 10M rows and 26-27 at 10M, 31 for the transformer below 10M and 33-34 at
10M, and 12-14 for the unscaled MLP below 5M and 20 at 5M. The readout lists every run's AUC, twin-free and on all
rows.

![1 − AUC against the number of training rows for the three arms, with the fits](figures/e047-learning-curves.png)

Figure 1. 1 − AUC on the 477,163 twin-free validation rows against the number of training rows n, both axes
logarithmic: E035's MLP with the weight decay scaled by 10M/n (grey circles), E034's transformer with the same scaling
(blue squares) and the MLP with the decay unscaled (orange triangles; secondary arm). Small filled markers are single
runs (seed 1 at every size, seed 2 for the scaled MLP at 2.5M and 5M, seeds 1-3 at 10M), large open markers the mean
over a point's seeds; the 10M point of both MLP arms is E035's three runs, drawn once. The solid lines, dashed beyond
the 10M rows of the training split (vertical line), are the two fits the verdicts use: the transformer's fit with a
floor, $1 - \mathrm{AUC} = 0.00751\,(n/10\mathrm{M})^{-0.533} + 0.0861$, and the MLP's fit with c = 0,
$1 - \mathrm{AUC} = 0.10517\,(n/10\mathrm{M})^{-0.1132}$. The dotted grey line is the MLP's free fit, whose b sits at
its bound of 0.01 and whose c is not identified; it fits the six points better and reaches 0.05 at about 45 times the
10M rows. No fit is drawn for the unscaled arm, and no band, since the bootstrap intervals are for the parameters, not
for the curves. The dash-dot line marks 1 − AUC = 0.05, the target AUC 0.95. Beyond 10M rows the transformer's curve
crosses the MLP's two; the crossings follow from the forms fitted, a floor for one and none for the other, and are not
measurements. Script `analysis/e047_figures.py`, from the readout's JSON. [PDF](figures/e047-learning-curves.pdf)

### The decision rule
For the MLP the gain from 5M to 10M rows is +0.00923 (SE 0.00107; the seed SD pooled over 2.5M, 5M and 10M is
0.00117, with 4 degrees of freedom), above rule 4's 0.002, so the MLP is not data-saturated. Its fit with a floor runs
to the edge of its range, b = 0.0100 at the lower bound and c = −1.338, a limit $1 - c = 2.338$ that no AUC can reach;
over 980 resamples (20 left out with fewer than three sizes), c lies between −1.421 and +0.048 and b between 0.010 and
0.205. The interval of c includes 0, so rule 5 applies: the MLP's floor is not identified. Its fit with c = 0,
$1 - \mathrm{AUC} = 0.10517\,(n/10\mathrm{M})^{-0.1132}$, reaches 0.95 at 713 times the 10M rows (95% interval 299 to
2,141 times), an interval wholly above the ten times of the hypothesis's alternative.

For the transformer the gain is +0.00354, also above 0.002, so rule 4 fails here as well, although the interval of
$1 - c$ lies below 0.95. Its SE, 0.00033, applies the seed SD of E034's three 10M runs (0.00029, 2 degrees of freedom)
to the single seed at 5M, whose own seed noise is not measured; with the MLP's pooled SD, 0.00117, it would be 0.00118,
and the gain would still be above 0.002. The fit bends, to
$1 - \mathrm{AUC} = 0.00751\,(n/10\mathrm{M})^{-0.533} + 0.0861$, a limit $1 - c = 0.91387$. Over the 677 resamples
with at least three sizes (323 left out), $1 - c$ lies between 0.91136 and 0.92086, c between 0.07914 and 0.08864 and b
between 0.330 and 0.628. The interval of c excludes 0, so rule 5 does not apply either, and rule 6 reports the
intervals as measured. The fit with c = 0 ($b = 0.0733$) would reach 0.95 at 4,652 times the rows (351 to 1.2e5
times).

The rule's quantities on the twin-free rows, the unscaled arm as information only:

| Arm | Gain from 5M to 10M (SE) | 95% interval of c | $1 - c$ (95% interval) | × 10M rows for 0.95, c = 0 | Verdict |
|:--|--:|--:|--:|--:|:--|
| MLP, decay × 10M/n | +0.00923 (0.00107) | −1.421 to +0.048 | not identified | 713 (299 to 2,141) | not identified (rule 5) |
| Transformer, decay × 10M/n | +0.00354 (0.00033) | 0.07914 to 0.08864 | 0.91387 (0.91136 to 0.92086) | 4,652 (351 to 1.2e5) | as measured (rule 6) |
| MLP, decay unscaled | +0.01400 (0.00015) | −1.546 to +0.059 | not identified | 1,252 (217 to 1.3e4) | information |

The verdicts are therefore not identified for the MLP (rule 5) and as measured for the transformer (rule 6), and the
hypothesis is refuted: its first part, a gain below 0.002, fails for both recipes, and its second part holds for both.
The refutation does not rest on the transformer's single seed at 5M, since either MLP seed at 5M fails the first part
on its own (gains of about +0.0108 and +0.0076). The second part holds for the transformer through its interval of
$1 - c$ below 0.95, and for the MLP through the hypothesis's alternative: c is not identified, and 0.95 lies more than
ten times the rows away under the fit with c = 0. On all 500,000 rows, read as information, the verdicts are the same:
gains of +0.00941 and +0.00366, the transformer's $1 - c$ at 0.91472 (0.91180 to 0.92357) and the MLP's multiple at
616 (260 to 1,740).

### What the fits say about the target AUC 0.95
Under these fits, no number of rows that HIGGS holds brings either recipe near 0.95. The MLP shows no floor: the fit
with c = 0 reaches 0.95 at 713 times the 10M rows (299 to 2,141); the free fit, which fits the six points better
(residual sum of squares 3.1e-6 against 1.1e-5) and runs to the log-linear bound, at about 45 times; and a power law
through the last doubling at about 390 times. The choice of curve moves the multiple more than the bootstrap does. The
transformer's fit levels off at 0.914, 0.036 short of 0.95. Its interval, 0.911 to 0.921, comes from the 677 resamples
with at least three sizes and is close to the spread of the four fits that leave out one size (0.911 to 0.918), but it
holds no seed noise below 10M, where each size has one seed: moving the 2.5M point by 0.001 moves the limit to 0.910
or 0.921, and with the MLP's pooled seed SD at those sizes about one fit in ten finds no floor below 0.95. Each figure
extrapolates from 1.5 decades of rows (0.9 for the transformer), with a curve form that the scaling studies cited here
fit to error rates and losses, not to an AUC: the generalization error in [@Hestness2017Deep], a normalized entropy in
[@Ardalani2022Understanding] and a validation loss in [@Kim2025PretrainingUI].

The data set holds no more rows of this kind: training on the 500,000 validation rows as well would add 0.07 of a
doubling, about +0.00025 at the transformer's last rate, and would leave no rows to select models on. The fits describe
two recipes at their sizes, not the problem, and neither the measurements here nor any published estimate (section 1)
says whether 0.95 lies below the best AUC that the 28 features allow. [@Hestness2017Deep] found that better
architectures and optimizers move a learning curve's intercept but not its exponent (l.107), a finding about its
composite curves; E047's two architectures differ in shape too, so that finding does not carry over here, and it
concerns the power-law region and says nothing about the floor that limits the transformer under its fit. Untested
levers remain: the transformer's size and recipe were never varied, and ensembling three E041 seeds added +0.00195 over
their mean member on validation (E045).

### Shapes of the two curves
The MLP's curve does not bend. Its local exponent, $-\log_2$ of the ratio of 1 − AUC between successive sizes, is 0.087,
0.099, 0.133, 0.124 and 0.123 over the five doublings, and each doubling adds +0.009 to +0.012; on a curve that is
straight or steepening in log-log coordinates the free fit sends c below 0 and b to its bound, as above. The exponent of
the fit with c = 0, 0.113, is not comparable with the 0.09 to 0.12 of [@Ardalani2022Understanding] (Table
`tab:summary`), the exponent, on the Pareto frontier over model sizes (l.222, l.289), of the part of a normalized
entropy above a fitted constant, after one epoch. It is below the 0.309 of ImageNet top-1 error in [@Hestness2017Deep]
(l.320), but the metrics differ and that paper re-sized its models at every training-set size (l.189-195). The
transformer's curve bends: its local exponents are 0.098, 0.067 and 0.054, and it gains +0.00716, +0.00463 and +0.00354
per doubling.

The transformer reaches a given AUC with far fewer rows, and its lead over the MLP shrinks as the rows grow: +0.02638,
+0.02162, +0.01610 and +0.01041 at 1.25M, 2.5M, 5M and 10M rows, from 1, 1, 1 and 3 transformer seeds against 1, 2, 2
and 3 MLP seeds (Figure 2). Its one seed at 2.5M rows (0.89824) lies 0.00224 above the MLP's three seeds at 10M
(0.89600 ± 0.00013), 0.00209 to 0.00234 above each, with a paired DeLong SE of 0.00019 on the twin-free rows. Its seed
noise at 2.5M is not measured: the margin is 7.7 times the transformer's 10M seed SD but about equal to the MLP's 5M
seed SD. Its fit crosses the MLP's 10M AUC at about 2.0M rows, between its single-seed points at 1.25M and 2.5M (1.7M
to 2.5M if its seed SD there were the MLP's pooled 0.00117). The advantage is per row, not per unit of compute: the
2.5M transformer run took 2,659 s on the GPU, against 1,835 to 1,899 s for each 10M MLP run.

![The transformer's lead over the MLP against the number of training rows](figures/e047-transformer-lead.png)

Figure 2. The transformer's lead over the MLP, both with the decay scaled by 10M/n: twin-free validation AUC of the
transformer minus that of the MLP at the four sizes both arms have. Large open markers, joined by a line, are the
differences of the point means, labelled with the seed counts (transformer × MLP); small markers are the differences
for every pair of a transformer seed and an MLP seed at that size. Script `analysis/e047_figures.py`.
[PDF](figures/e047-transformer-lead.pdf)

### Seed spread of the MLP below 10M rows
The MLP's seed spread is larger below 10M rows: with two seeds each, its SD is 0.00054 at 2.5M and 0.00227 at 5M,
against 0.00013 at 10M (one-sided F-tests, p about 0.05 and 0.003). At 5M its two seeds read 0.88516 and 0.88837
twin-free; their difference, 0.00321, is 21 paired DeLong SEs, so the spread belongs to the seeds, not to the
evaluation. The runs part mainly between epochs 12 and 18: their EMA-1 AUC on all rows, seed 2 minus seed 1, is
+0.0016 at epochs 7-8, +0.00055 at epoch 11, +0.00278 at epoch 17, +0.0030 to +0.0032 at the kept epochs 25-26 and
+0.0025 at epoch 40. Seed 2's training loss is lower in every epoch from the 6th, by 0.0007 to 0.0024 through epoch
14, by 0.0029 in epoch 15 (0.44365 against 0.44651) and by 0.004 to 0.005 from epoch 18; epochs are numbered from 1
here, as in the validation records, while the training records count from 0. The difference therefore arises in the
optimization, not in the readout or in the late decline, which the two runs go through in parallel. It widens the
MLP's gain SE and changes no verdict.

### Scaled and unscaled weight decay
With the decay unscaled the MLP read lower at every size, by 0.0009 to 0.0056, and kept earlier epochs, 12-14 below 5M
against 23-26, the pattern of a weaker regularizer over many epochs. This favours the scaled decay over the unscaled
one, the direction implied by the observation of [@Wang2024HowTS] that the optimal timescale in epochs is stable across
dataset sizes (l.294; Eq. `eq:lambda:dataset_size`). It supports the primary arms' choice against an unscaled decay,
but it does not compare 1/n with other scalings. There is one unscaled seed per size. Paired by seed 1, the differences
are +0.00181, +0.00092, +0.00287, +0.00521 and +0.00317 at 312,500 to 5M rows, against an SE of about 0.0017 for two
single seeds under the pooled seed SD, so those at 312,500 and 625,000 rows are within seed noise; the sign is the
same at all five sizes (one-sided sign test, p 0.031). The 5M difference of means, +0.00477, is 1.7 SEs under the 5M
seed SD and 3.3 under the pooled SD. Since the two arms share the 10M point, the unscaled arm's gain from 5M to 10M,
+0.01400 (SE 0.00015), is the scaled arm's +0.00923 plus that difference; its c is not identified either (−1.546 to
+0.059), and its fit with c = 0 needs 1,252 times the rows for 0.95 (217 to 1.3e4).

### Rigor review
The rigor review of the record (2026-12-20, before this report) accepted it with caveats. The registered verdicts
stand, and the readout reproduced exactly, text and JSON; in all 21 runs the kept epoch is the best of the EMA-1
readouts and none is epoch 40; the test ledger names none of the 21 runs, and no run folder holds a test file. Paired
DeLong SEs on the twin-free rows are 0.00015 to 0.00020, so seed noise limits every comparison. The review rejected two
statements as first worded, on reaching 0.95 and on screens at reduced rows, and attached caveats to the
data-efficiency, citation, anomaly and decay statements; this report uses its wording. On provenance, the rule
(amended at 16:15 CST on 2026-12-19) and the analysis choices (16:50) were written before any run: the file times of
the readout (16:43), the queue (16:41) and the configurations (16:22) agree, and the first run's code snapshot
(`runs/e047-curve-mlp/d75d629028-s1/code.diff`, 20:16 CST) holds the agenda's log of the amendment. The record itself
was untracked until commit 6345e0a at 21:59 CST, after six of the 15 runs had finished, so no file captures its rule
text before then; its registered sections are byte-identical to that commit. No E047 score was read by a readout before
23:05 CST, but `labmind status`, which prints a running run's latest validation AUC, was read during q019.

## 5. Discussion and limitations
The two recipes differ in the shape of their curves as well as in their level. For its main, composite learning curves
[@Hestness2017Deep] sized each model anew at every training-set size (l.189-195, l.240) and found one exponent for the
models of a domain (l.107); E047 keeps each model's size fixed, and the transformer's local exponent falls to 0.054
while the MLP's is 0.123 over its last doubling. The same paper also trained models of fixed size and found that
"learning curves for a single model family can be closely represented by a power-law + constant" (l.236), as prior work
predicts for a model that "runs out of capacity on larger data sets", the constant being "the error when the model
family has exhausted its capacity" (l.234); with more data, "optimization becomes more difficult and models run out of
capacity" (l.242). A floor in a model of fixed size need not belong to the data: the 0.914 is the limit of E034's
network, at 201,857 parameters and with its recipe, under more rows of this kind, not an estimate of what HIGGS allows,
and whether the bend comes from the model's capacity, from the recipe or from the data is open. E047 measured E034's
transformer; E041, the same network with pair biases and the member of the project's final model (E045), was not run on
fewer rows, so its curve and limit are unknown.

The largest threat to validity is the transformer's floor, on which the reading for 0.95 rests. It comes from three
parameters fitted to four sizes, three of them single seeds; its bootstrap holds no seed noise below 10M, and a shift
of 0.001 at 2.5M rows moves the limit across about the whole of its interval. The MLP's reading depends as much on the
form of the curve: two fits of the same six points need about 45 and 713 times the rows for 0.95. Two runs remove most
of the threat. A second seed of the transformer at 2.5M and 5M rows (about 1.7 h on the GPU) measures the seed noise
that the floor, the crossing point and the data-efficiency margin lack. A capacity test then trains E034's
configuration, whose curve E047 measured, with a larger width at 5M rows (two seeds) and at 10M rows, beside a
longer-schedule arm at 10M, since the recipe is also a candidate cause of the bend: a floor set by capacity moves with
the width and the gain from 5M to 10M grows, while a floor of the data does not. E041 has no run at 5M rows and cannot
be the comparator.

Three smaller limitations remain. The recipe is fixed in epochs, so a run on n rows takes n/10M of the 10M run's
optimizer steps and its Adam second-moment horizon spans more epochs; whether a longer schedule would raise the small
sizes was not measured, and only a run whose 1-epoch EMA peaked at its last epoch would have been rerun at 80 epochs.
Each point's epoch was chosen on all 500,000 validation rows, which include the twin-free rows that measure it, so every
point carries the optimism of the best of 40 readouts; it applies at every size and was not measured. And the decay
follows one rule rather than a search at each size: the secondary arm shows that the scaled decay beats the unscaled
one, not that it is the best at each n.

For the target, what remains are changes that lower the curve rather than move along it. In language-model pre-training
on fixed data, more over-parameterized models needed more weight decay (3.2 against 1.6), and "Without optimally tuning
weight decay, one may draw the incorrect conclusion that larger models are worse than smaller models in the
data-constrained setting" [@Kim2025PretrainingUI] (Appendix "Weight decay.", l.712), which argues for checking the decay
of the wider transformer as well. In the same setting, ensembles of independently trained models reached a lower
validation-loss asymptote than the regularized single model, 3.34 against 3.43 [@Kim2025PretrainingUI] (l.415, l.444),
although the regularized asymptote varies by at most 0.02 across three seeds (l.415) and the authors call their
asymptotes rough estimates (l.850); here three E041 seeds gained +0.00195 over their mean member (E045). E046, which
measures every azimuth from the lepton's, removes a symmetry that the network otherwise learns from the rows; at the
transformer's last rate an effective doubling of rows is worth about +0.0035, a scale for E046's prediction when it is
re-registered on E041.

Comparisons at reduced rows need care. Screening these two recipes at about 2.5M rows would have overstated the
transformer's lead about twofold (+0.02162 against +0.01041 at 10M; one transformer seed at 2.5M), although the order
held at every size, so architecture gains are better judged at 10M rows, as the project's modern screens already are.
With the MLP's seed SD larger below 10M (p about 0.05 and 0.003, above), effects smaller than such gains may need more
seeds at reduced rows. E047 did not run the project's 2.6M-row screening configuration (`configs/screen/`, the 2014
network under SGD) and says nothing about it.

## Reproducibility
<!-- labmind:begin provenance -->
Each run directory (`runs/<run id>/`, kept out of git) holds the run's exact config (`config.yaml`), its environment record (`meta.json`), its metrics and its checkpoints; `memory/experiments/runs.jsonl` keeps one compact record per run in git.

### Runs

| Run | Seed | State | Epochs | Training time | Code (git) | Device |
| :-- | --: | :-- | --: | --: | :-- | :-- |
| `i006-control/92e932d6a4-s1` | 1 | completed | 40 | 31m39s | `5013dcac2e` with uncommitted changes | mps |
| `i006-control/92e932d6a4-s2` | 2 | completed | 40 | 30m48s | `5013dcac2e` with uncommitted changes | mps |
| `i006-control/92e932d6a4-s3` | 3 | completed | 40 | 30m35s | `5013dcac2e` with uncommitted changes | mps |
| `e047-curve-mlp/d75d629028-s1` | 1 | completed | 40 | 2m52s | `3f3e5ffb3e` with uncommitted changes | mps |
| `e047-curve-mlp/aed01378f1-s1` | 1 | completed | 40 | 3m47s | `3f3e5ffb3e` with uncommitted changes | mps |
| `e047-curve-mlp/1251ea4fed-s1` | 1 | completed | 40 | 5m27s | `3f3e5ffb3e` with uncommitted changes | mps |
| `e047-curve-mlp/c021a772ff-s1` | 1 | completed | 40 | 8m54s | `3f3e5ffb3e` with uncommitted changes | mps |
| `e047-curve-mlp/c021a772ff-s2` | 2 | completed | 40 | 10m14s | `8175bf0ce2` with uncommitted changes | mps |
| `e047-curve-mlp/cfc13529e6-s1` | 1 | completed | 40 | 15m27s | `3f3e5ffb3e` with uncommitted changes | mps |
| `e047-curve-mlp/cfc13529e6-s2` | 2 | completed | 40 | 18m28s | `8175bf0ce2` with uncommitted changes | mps |
| `e047-curve-objformer/6069e67e0f-s1` | 1 | completed | 40 | 23m12s | `6345e0a1ef` with uncommitted changes | mps |
| `e047-curve-objformer/b9c8264d39-s1` | 1 | completed | 40 | 44m18s | `3f3e5ffb3e` with uncommitted changes | mps |
| `e047-curve-objformer/490185d82f-s1` | 1 | completed | 40 | 55m57s | `3f3e5ffb3e` with uncommitted changes | mps |
| `e047-curve-mlp-wdfixed/91ab3b1b2a-s1` | 1 | completed | 40 | 3m00s | `8175bf0ce2` with uncommitted changes | mps |
| `e047-curve-mlp-wdfixed/8be0c4442a-s1` | 1 | completed | 40 | 4m12s | `8175bf0ce2` with uncommitted changes | mps |
| `e047-curve-mlp-wdfixed/e8ad015283-s1` | 1 | completed | 40 | 5m54s | `8175bf0ce2` with uncommitted changes | mps |
| `e047-curve-mlp-wdfixed/c1b5cbd8dc-s1` | 1 | completed | 40 | 9m18s | `8175bf0ce2` with uncommitted changes | mps |
| `e047-curve-mlp-wdfixed/de7422ff5a-s1` | 1 | completed | 40 | 16m23s | `8175bf0ce2` with uncommitted changes | mps |

### Configurations

| Config hash | Config file | Overrides |
| :-- | :-- | :-- |
| `92e932d6a4` | `configs/modern/i006_control.yaml` | none |
| `d75d629028` | `configs/modern/e047_curve_mlp_312500.yaml` | none |
| `aed01378f1` | `configs/modern/e047_curve_mlp_625000.yaml` | none |
| `1251ea4fed` | `configs/modern/e047_curve_mlp_1250000.yaml` | none |
| `c021a772ff` | `configs/modern/e047_curve_mlp_2500000.yaml` | none |
| `cfc13529e6` | `configs/modern/e047_curve_mlp_5000000.yaml` | none |
| `6069e67e0f` | `configs/modern/e047_curve_objformer_1250000.yaml` | none |
| `b9c8264d39` | `configs/modern/e047_curve_objformer_2500000.yaml` | none |
| `490185d82f` | `configs/modern/e047_curve_objformer_5000000.yaml` | none |
| `91ab3b1b2a` | `configs/modern/e047_curve_mlp_wdfixed_312500.yaml` | none |
| `8be0c4442a` | `configs/modern/e047_curve_mlp_wdfixed_625000.yaml` | none |
| `e8ad015283` | `configs/modern/e047_curve_mlp_wdfixed_1250000.yaml` | none |
| `c1b5cbd8dc` | `configs/modern/e047_curve_mlp_wdfixed_2500000.yaml` | none |
| `de7422ff5a` | `configs/modern/e047_curve_mlp_wdfixed_5000000.yaml` | none |

### Re-running the experiments

Run ids are functions of config and seed, so in a clone at the recorded commit these commands re-create the runs; finished runs are skipped.

```
labmind queue run queue/q019-e047-learning-curve.yaml
labmind queue run queue/q014-i006-screen.yaml
```

### Software and hardware

Software: Python 3.14.3, numpy 2.4.4, pandas 3.0.2, pyyaml 6.0.3, scikit-learn 1.8.0, scipy 1.17.1, torch 2.11.0 (18 runs). Hardware: Apple M5, Apple GPU (MPS) (18 runs). 18 runs started from a working tree with uncommitted changes; each of those run directories holds the exact diff as `code.diff`.

### Test-set evaluations

None of these runs has been evaluated on the test set (22 test-set evaluations in the whole project, from `memory/experiments/test_ledger.jsonl`).
<!-- labmind:end provenance -->

## References
<!-- labmind:begin references -->
The text cites 9 papers, listed in order of first citation; every entry comes from a paper card, and the BibTeX entries are in [references.bib](references.bib).

- Pierre Baldi, Peter Sadowski, and Daniel Whiteson (2014). *Searching for Exotic Particles in High-Energy Physics with Deep Learning*. Nature Communications 5, 4308 (2014). [arXiv:1402.4735](https://arxiv.org/abs/1402.4735). [doi:10.1038/ncomms5308](https://doi.org/10.1038/ncomms5308). BibTeX key `Baldi2014Searching`; paper card [arxiv:1402.4735](../../memory/literature/papers/arxiv-1402.4735.md).
- Charles Siegel, Jeff Daily, and Abhinav Vishnu (2016). *Adaptive Neuron Apoptosis for Accelerating Deep Learning on Large Scale Systems*. 2016 IEEE International Conference on Big Data (Big Data). [arXiv:1610.00790](https://arxiv.org/abs/1610.00790). [doi:10.1109/BigData.2016.7840668](https://doi.org/10.1109/BigData.2016.7840668). BibTeX key `Siegel2016Adaptive`; paper card [arxiv:1610.00790](../../memory/literature/papers/arxiv-1610.00790.md).
- Takashi Ishida, Ikko Yamane, Nontawat Charoenphakdee, et al. (2023). *Is the Performance of My Deep Network Too Good to Be True? A Direct Approach to Estimating the Bayes Error in Binary Classification*. ICLR 2023. [arXiv:2202.00395](https://arxiv.org/abs/2202.00395). BibTeX key `Ishida2022IsTP`; paper card [arxiv:2202.00395](../../memory/literature/papers/arxiv-2202.00395.md).
- Shreyas Pradeepkumar Khandale (2026). *The Calibration Channel Determines the Bayes-Error Proxy: An Exact Law for Temperature-Induced Distortion*. [arXiv:2607.18162](https://arxiv.org/abs/2607.18162). BibTeX key `Khandale2026The`; paper card [arxiv:2607.18162](../../memory/literature/papers/arxiv-2607.18162.md).
- Cedric Renggli, Luka Rimanic, Nora Hollenstein, et al. (2021). *Evaluating Bayes Error Estimators on Real-World Datasets with FeeBee*. NeurIPS 2021 Datasets and Benchmarks. [arXiv:2108.13034](https://arxiv.org/abs/2108.13034). BibTeX key `Renggli2021EvaluatingBE`; paper card [arxiv:2108.13034](../../memory/literature/papers/arxiv-2108.13034.md).
- Newsha Ardalani, Carole-Jean Wu, Zeliang Chen, et al. (2022). *Understanding Scaling Laws for Recommendation Models*. [arXiv:2208.08489](https://arxiv.org/abs/2208.08489). BibTeX key `Ardalani2022Understanding`; paper card [arxiv:2208.08489](../../memory/literature/papers/arxiv-2208.08489.md).
- Joel Hestness, Sharan Narang, Newsha Ardalani, et al. (2017). *Deep Learning Scaling is Predictable, Empirically*. [arXiv:1712.00409](https://arxiv.org/abs/1712.00409). BibTeX key `Hestness2017Deep`; paper card [arxiv:1712.00409](../../memory/literature/papers/arxiv-1712.00409.md).
- Konwoo Kim, Suhas Kotha, Percy Liang, et al. (2026). *Pre-training under infinite compute*. ICLR 2026. [arXiv:2509.14786](https://arxiv.org/abs/2509.14786). BibTeX key `Kim2025PretrainingUI`; paper card [arxiv:2509.14786](../../memory/literature/papers/arxiv-2509.14786.md).
- Xi Wang and Laurence Aitchison (2025). *How to set AdamW's weight decay as you scale model and dataset size*. ICML 2025. [arXiv:2405.13698](https://arxiv.org/abs/2405.13698). BibTeX key `Wang2024HowTS`; paper card [arxiv:2405.13698](../../memory/literature/papers/arxiv-2405.13698.md).
<!-- labmind:end references -->

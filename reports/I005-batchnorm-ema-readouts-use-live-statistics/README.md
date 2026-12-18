# Weight-EMA readouts of BatchNorm networks use the live network's running statistics, so the logged EMA val AUCs and the kept EMA checkpoints are wrong

<!-- labmind:begin facts -->
This report documents issue [I005-batchnorm-ema-readouts-use-live-statistics](../../memory/issues/I005-batchnorm-ema-readouts-use-live-statistics.md), which has status resolved and severity medium. All 6 steps of the fix workflow are done, so this is the final report.

The primary metric is `val_auc` (higher is better), and models are selected on validation data only. The study's experiments are [E030](../../memory/experiments/E030-i005-s-fix-checked-on-the-unexamined-ema.md) (confirmation, completed), [E028](../../memory/experiments/E028-final-model-of-i003-i002-s-final-configu.md) (final, completed), and [E022](../../memory/experiments/E022-final-model-of-i002-weight-decay-2e-2-at.md) (final, completed). The runs in this report have been evaluated on the test set 10 times.

The tables, figures, reproducibility record and references are generated from the run records and memory by `labmind writeup I005-batchnorm-ema-readouts-use-live-statistics` (labmind 0.2.0, 2026-12-17); the rest of the text is kept when they are refreshed.
<!-- labmind:end facts -->

## Summary
A weight EMA of a BatchNorm network is read with BatchNorm statistics, and the training code read every EMA with the
running statistics of the live network, which belong to other weights. The error grows with the EMA's window and with
the weight decay: at epoch 120 the old readouts of the EMAs of q013's ten BatchNorm runs are 0.00095 to 0.21133 val
AUC off (E030), and E025's 5-epoch EMAs at weight decay 4e-2 read 0.68858-0.70287 against 0.89630-0.89661 with
statistics of their own. The fix re-estimates each EMA's statistics for its own weights on 262,144 training rows
before every readout and every saved EMA checkpoint, as SWA does with one extra pass over the data
[@Izmailov2018Averaging] and as precise population statistics do from a fixed model state [@Wu2021Rethinking]. On all
40 EMA checkpoints of those ten runs, statistics re-estimated on independent draws of training rows (two or three per
checkpoint, five in all) move the readouts by at most 4.4e-5 val AUC, 0.10 of one run's DeLong standard error, at
1.1-1.6% of the training time, and training stays bit-identical in the tests. The fix was in the code before I003's
final model E028 was trained, so that model, test AUC 0.89905 ± 0.00016 over five seeds, is also this study's final
model; the code now refuses to start a BatchNorm network with weight EMAs unless its config states the choice.

## 1. Problem and evidence
<!-- labmind:begin evidence -->
The issue also cites [E025](../../memory/experiments/E025-batchnorm-before-the-activation-against.md), `script:analysis/i003_screen_diagnosis.py`, and `script:analysis/i005_evidence.py` as evidence.
<!-- labmind:end evidence -->

The training code keeps exponential moving averages (EMAs) of the weights over windows of 1 and 5 epochs, reads them
on the validation rows and keeps each at its best val AUC. Without the fix, as in every run before queue q013,
`WeightEMA.copy_to(ema_model, i, buffers_from=model)` (`src/higgs/ema.py`, l.108-114 at commit f3c11d9) loaded EMA i's
parameters into the evaluation copy and then copied every buffer of the live network into it, the running means and
variances of each BatchNorm layer included. The logged readouts (`auc_ema1`, `auc_ema5`), the kept checkpoints
`ema<k>_best.pt` and the end-of-run checkpoints `ema<k>.pt` therefore normalized the averaged weights with statistics
computed for other weights. A network without running statistics cannot have this fault, which makes the LayerNorm
arms of I003's screen (E024) a control for its BatchNorm arms (E025): both trained on the full training data for 40
epochs, with seeds 1-3, in three beds of queue q012 (A: dropout 0.1 at weight decay 1e-4; C: weight decay 4e-2; D:
weight decay 2e-2). At epochs 5, 10, ..., 40 the BatchNorm arms logged their 1-epoch EMA 0.0016-0.1603 below the live
weights of the same evaluation in bed C and 0.0006-0.0390 below in bed D, and their 5-epoch EMA 0.1955-0.3024 and
0.0982-0.2135 below (means over the three seeds); in bed A the gaps were 0.0568 and 0.2399 at epoch 5 and within
0.0001 by epoch 40. At the same epochs the LayerNorm arms read their 1-epoch EMA 0.0000-0.0165 above the live weights,
and their 5-epoch EMA at most 0.0379 below, at epoch 5, while its window still spans the first epochs of training
(Figure 1).

![Logged weight-EMA val AUC minus live val AUC by epoch, BatchNorm and LayerNorm arms of I003's screen](figures/i005-ema-readout-gap.png)

*Figure 1. Logged weight-EMA val AUC minus the live weights' val AUC at the same evaluation, for the 1-epoch (a) and
the 5-epoch EMA (b), in I003's screen (queue q012, 40 epochs on the full training data). Solid lines: BatchNorm before
each SiLU (E025); dashed: LayerNorm (E024); one color per bed. Lines are means over seeds 1-3 at the epochs where all
three seeds logged a readout (every 5 epochs, at each new best of the live weights and at the stop); bands span the
three seeds of the BatchNorm arms. Script: `analysis/i005_evidence.py`, which reads the logged readouts only.*

At the stop, re-reading the same checkpoints with each BatchNorm layer's statistics recomputed for the weights being
read (the first 499,712 rows of the training subset in 488 batches of 1,024, training mode, cumulative averages;
`analysis/i003_screen_diagnosis.py`, section 4) removes the gap:

| Bed | Checkpoint | Val AUC as logged, seeds 1-3 | With recomputed statistics |
| :-- | :-- | :-- | :-- |
| C, weight decay 4e-2 | 5-epoch EMA | 0.68858-0.70287 | 0.89630-0.89661 |
| C | 1-epoch EMA | 0.88987-0.89055 | 0.89218-0.89267 |
| C | final weights | 0.89144-0.89197 | 0.89169-0.89220 |
| D, weight decay 2e-2 | 5-epoch EMA | 0.78536-0.79280 | 0.89259-0.89306 |
| D | 1-epoch EMA | 0.88572-0.88640 | 0.88692-0.88781 |
| D | final weights | 0.88637-0.88707 | 0.88650-0.88745 |

In bed A the recomputation raises every checkpoint by at most 0.00023. With statistics of their own, the 5-epoch EMAs
read highest of the three checkpoints in every seed of beds C and D, so the averaged weights were sound and only their
statistics were wrong. The error grows with the window and with the weight decay: the EMA weights differ most from the
live weights when the live weights move fast and the average reaches far back, and the logged error is largest there
(bed C, 5-epoch window). All nine BatchNorm runs show it. No registered result is affected: E025's verdicts read the
final weights, whose own running statistics the table shows to be close to recomputed ones, and no run before q012
used BatchNorm. I003's final model (E028) chooses its checkpoint from these readouts (its rule 3), so the fix went
into E028's code before its runs (section 5). The measure of the fault, `ema_readout_error` (lower is better), is the
absolute difference between the val AUC the code records for an EMA (its logged readout, or its checkpoint read with
the stored statistics) and the val AUC of the same weights with statistics re-estimated on 262,144 training rows the
run never used for them. Without the fix it reaches 0.21 in bed C (5-epoch EMA at the stop, with statistics recomputed
on the first 499,712 rows of the training subset) and 0.21133 measured against two independent draws as defined (E029,
seed 5, 5-epoch EMA at epoch 120; section 4). The training code does not log it, because it needs a second,
independent re-estimation at every readout; the check of section 3 computes it from the saved checkpoints.

## 2. Fixes from the literature
The search started from two papers already carded for I001 and I003, stochastic weight averaging (SWA)
[@Izmailov2018Averaging] and a study of weight EMAs [@MoralesBrotons2024Exponential], and ran on arXiv under five
phrasings: precise against running-average population statistics, weight averaging with batch normalization, EMA and
mean-teacher BatchNorm statistics, re-estimation of statistics after quantization or pruning, and interpolation of
BatchNorm networks; a title search had found the paper on precise population statistics first, and the scout then
followed the forward citations of SWA and of that paper. Three papers were carded: precise population statistics
[@Wu2021Rethinking], exponential moving average normalization (EMAN) for EMA teachers [@Cai2021ExponentialMA] and
REPAIR, a correction for interpolated networks [@Jordan2022REPAIRRP]. Recomputing population statistics is also used
after quantization, to "compensate for the distribution shift caused by test-time quantization" (Sec. Other
advantages) [@Wu2021Rethinking].

| Candidate | Source | Mechanism | Reported effect and setting | Cost | Decision |
| :-- | :-- | :-- | :-- | :-- | :-- |
| 1. Re-estimate each EMA's statistics for its own weights before every readout and saved checkpoint | [@Izmailov2018Averaging], Sec. SWA Algorithm; [@Wu2021Rethinking], Sec. Towards Precise Population Statistics, Sec. Inaccuracy of EMA, Tables `tab:population-size` and `tab:precisebn-batchsize`; [@MoralesBrotons2024Exponential], Sec. Batch Norm Statistics and EMA decay; [@Jordan2022REPAIRRP], Sec. ImageNet | statistics computed for the weights being read, from a fixed model state, all rows weighted equally | an EMA broken by averaged statistics recovers "full performance" when its statistics are recomputed once per epoch (CIFAR-100, ResNet-18); stable with 10³-10⁴ images, and batches of at least 10² images appeared sufficient (ResNet-50, ImageNet) | one forward pass over 262,144 rows per EMA and readout | tested (E030) |
| 2. An EMA of the BatchNorm buffers alongside the weights (EMAN) | [@Cai2021ExponentialMA], Alg. `alg:eman`, Table `tab:ablation` | statistics averaged at the weights' momentum | +3.3 to +10.3 points over standard BatchNorm in the EMA teacher (FixMatch, MoCo, BYOL; ImageNet, 10% labels; training outcomes, not readout errors) | nearly none | set aside |
| 3. A normalizer without running statistics (LayerNorm) | [@Jordan2022REPAIRRP], Sec. Normalization layer | nothing to mismatch | uncorrected midpoints of two aligned networks: 90.3% test accuracy with LayerNorm against 32.3% with BatchNorm (CIFAR-10, 8x-wide ResNet-20) | a change of architecture | set aside |
| 4. Batch statistics at evaluation (BatchNorm in training mode) | [@Cai2021ExponentialMA], Sec. Batch Normalization; [@Wu2021Rethinking], Sec. Use Mini-batch in Inference; Sec. Effect of Normalization Batch Size, Train-test inconsistency; Fig. `fig:nbs` | statistics of the evaluation batch itself | helps for small normalization batches and in R-CNN heads; with larger normalization batches population statistics give the lower validation error (ResNet-50, ImageNet) | none | set aside |

Candidate 1 addresses the fault itself: the readout of averaged weights needs statistics of those weights. SWA runs
"one additional pass over the data" for them after training (Sec. SWA Algorithm) [@Izmailov2018Averaging], and precise
population statistics are "computed entirely from a fixed model state" with every sample weighted equally, where a
running average with a large momentum λ, each batch weighted 1 − λ, is "largely dominated by input features from the
past" while the model changes. The paper shows such a lag, largest early in training, at λ = 0.9, each batch weighted
0.1 as in PyTorch's default and in these networks, but in a ResNet-50 trained on ImageNet at a total batch of 8,192
with BatchNorm over the 32 images on each GPU, a setting it finds "suffers more from EMA" than batch 256, which the
authors believe is because the learning rate is 32 times larger and the running average receives 32 times fewer
updates (Sec. Inaccuracy of EMA, Fig. `fig:ema-scatter`; Sec. Towards Precise Population Statistics, Large-batch
training suffers more from EMA) [@Wu2021Rethinking]. In networks with BatchNorm after every convolutional layer,
REPAIR applied only to the convolutional layers' outputs "is mathematically equivalent to resetting the BatchNorm
statistics of the network" (Sec. ImageNet) [@Jordan2022REPAIRRP]. The cost is one forward pass over the re-estimation
rows per EMA and readout. How many rows suffice was measured on images: "PreciseBN is able to obtain stable
performance with only N = 10³ ~ 10⁴ samples", where N counts images, each of which adds one value per spatial position
to a channel's statistics, and batches of at least 10² images appeared sufficient (Sec. Towards Precise Population
Statistics) [@Wu2021Rethinking]; REPAIR, which estimates the running statistics of the BatchNorm layers it adds to an
averaged network by passing training data through it, states without a measurement that about 5,000 examples suffice
(Sec. Forward-pass exact variant) [@Jordan2022REPAIRRP]. Those counts do not transfer to tabular rows exactly, so E030
measures the sampling error of the 262,144 rows directly (section 3).

Candidate 2 is the normalization Cai et al. propose for EMA teachers, which otherwise use standard BatchNorm in both
student and teacher [@Cai2021ExponentialMA]. It is nearly free, but its claim that the averaged statistics match the
averaged weights is asserted, not measured against recomputation. The one measurement found goes against it: an EMA
that keeps such averaged statistics "can *diverge* when a very slow decay (*i.e.*, large α) is used", and recomputing
its statistics recovers it (Sec. Batch Norm Statistics and EMA decay) [@MoralesBrotons2024Exponential]. REPAIR's
analysis of interpolated networks suggests a reason. At the midpoint of two networks, a first-layer unit's
preactivation has (0.5 + 0.5 corr) times the variance of the same unit in either network when the two have about equal
spread, where corr is the correlation of the two units' preactivations, about 0.4 for the independently trained
networks REPAIR aligns; the argument "cannot be rigorously extended to deeper layers", but REPAIR measures the
collapse growing with depth as the ratio of the averaged network's summed unit variances to the mean of those of the
two networks averaged, below 1 at every layer of its aligned midpoints (Sec. Why does this phenomenon occur?; Sec.
Identifying the problem: Variance Collapse, Fig. `fig:layerwise`) [@Jordan2022REPAIRRP]: the mean of the averaged
networks' variances overstates the averaged network's. This report's reading, which REPAIR does not test, is that
BatchNorm running statistics averaged along with the weights, as EMAN keeps them, overstate it in the same way; REPAIR
does not say which statistics its uncorrected BatchNorm midpoints used. Successive weights of one training run should
be more alike than two independently trained networks, which would make the effect smaller along a run; it was not
measured here. The EMAs here average over 9,765 and 48,825 optimizer steps (1 and 5 epochs), and in I003's screen the
old code's error was larger for the longer window (section 1). Candidate 3 removes the fault by construction, as the
LayerNorm arms of I003's screen show (section 1), but I003 chose BatchNorm on its own evidence, so it is set aside.
Candidate 4 makes each output depend on the other rows of its batch [@Cai2021ExponentialMA] and is set aside.

## 3. Experiments
<!-- labmind:begin experiments -->
| Experiment | Title | Stage | Status | Result | Runs | Queue | Hypothesis |
| :-- | :-- | :-- | :-- | :-- | --: | :-- | :-- |
| [E030](../../memory/experiments/E030-i005-s-fix-checked-on-the-unexamined-ema.md) | I005's fix checked on the unexamined EMA checkpoints: store… | confirmation | completed | supported | 10 runs | – | With I005's fix (runtime.ema_bn_reestimate_rows: 262144) every saved EMA checkpoint of a BatchNorm network reads the val AUC of the averaged weights with their own statistics: for the 30 checkpoints of q013 not yet read… |
| [E028](../../memory/experiments/E028-final-model-of-i003-i002-s-final-configu.md) | Final model of I003: I002's final configuration with BatchN… | final | completed | supported | 5 runs | `queue/q013-i003-final.yaml` | I002's final configuration (E022: 5x512 SiLU MLP, AdamW lr 4e-3, weight decay 2e-2, batch 1024, cosine over 120 epochs) with BatchNorm between each hidden layer's linear map and its SiLU (model.norm: batch, E025) trains… |
| [E022](../../memory/experiments/E022-final-model-of-i002-weight-decay-2e-2-at.md) (baseline) | Final model of I002: weight decay 2e-2 at 120 epochs, five… | final | completed | supported | 5 runs | `queue/q011-i002-final.yaml` | Weight decay 2e-2 trained for 120 epochs (E019's configuration), retrained with five fresh seeds, keeps its I002 gain: the five-seed mean final-weights val BCE lies more than two of the control's seed SDs below E011's (… |

Each decision rule is written in the experiment record (linked above), before the runs.
<!-- labmind:end experiments -->

The fix under test (candidate 1 of section 2) has been in the training code since queue q013:
`runtime.ema_bn_reestimate_rows: 262144` re-estimates each EMA's BatchNorm statistics before every readout and every
saved EMA checkpoint, on 262,144 training rows fixed for every run (numpy default_rng(20261216)), in batches of 1,024
with only the BatchNorm layers in training mode and cumulative averages (`src/higgs/ema.py`, BatchNormStats). It works
on a copy of each EMA, with rows and a generator of its own, so it leaves training unchanged: the weights are
bit-identical with the switch on or off in `tests/test_ema_bn.py` on the CPU and in the check on the MPS device run
before q013 on 2026-12-16; no full-length run was repeated with it off. Each re-estimation took 0.315-0.367 s on the
M5, 75.5-88.1 s for the 240 of a run, 1.1-1.6% of its active training time (`analysis/i005_posthoc.py`). The runs that
used it are q013's ten BatchNorm runs, seeds 4-8 of E028 (I003's final model: a 5x512 SiLU MLP with BatchNorm before
each SiLU, AdamW at learning rate 4e-3 and weight decay 2e-2, batch 1,024, a cosine schedule over 120 epochs of the
first 10M of the 11 million simulated events the paper published [@Baldi2014Searching], the authors' released code
keeping the next 500,000 for validation and the last 500,000 for test; `configs/modern/i003_final.yaml`) and of E029
(the same at weight decay 4e-2), each with EMAs over 1 and 5 epochs kept at their best val AUC.

Testing the fix needs no training: the question is whether the recorded readouts are readouts of the averaged weights
with statistics of their own, and the saved checkpoints answer it on a CPU. I003's analysis checked the kept 1-epoch
EMAs post hoc (section 4). E030 checks the 30 checkpoints that check left out, the kept 5-epoch EMAs (`ema5_best.pt`)
and the end-of-run EMAs (`ema1.pt`, `ema5.pt`, saved by a separate code path) of the ten runs, under a rule written
before they were read. Each checkpoint must first reproduce its logged readout within 1e-5 val AUC with its stored
statistics; otherwise E030 is inconclusive. The fix is supported if its `ema_readout_error`, against statistics
re-estimated on two independent draws of 262,144 training rows (D and E, from the 9,737,856 rows outside the original
ones), stays below 1e-4 for all 60 values, and refuted by any value at or above 1e-4. The threshold is about a quarter
of one run's DeLong standard error of val AUC on 500,000 rows (0.24 of the 0.000424-0.000425 measured for these runs)
and below the seed standard deviation of E028's kept-EMA val AUC, 0.00013. The control is the old code's readout, the
EMA weights with the live network's running statistics, which can be rebuilt only at epoch 120, where `last.pt` holds
them; it is reported beside the rule. The readout script is `analysis/i005_readout_check.py`.

## 4. Results
<!-- labmind:begin results -->
The results are grouped by stage (confirmation and final model). Each part compares that stage's configurations with its baseline.

### Confirmation

The baseline is E030a (I005's fix checked on the unexamined EMA checkpoints: stored BatchNorm statisti…). Each value is the mean ± sample standard deviation over seeds of a run's best `val_auc`, the checkpoint that model selection keeps. Δ is the difference from the baseline mean, with Welch's two-sided p-value where both sides have at least two seeds.

| Configuration | Experiment | Runs | val_auc | Δ vs. baseline | Epochs | Time per run |
| :-- | :-- | :-- | --: | --: | --: | --: |
| E030a (baseline) | I005's fix checked on the unexamined EMA checkp… | 5 completed | 0.8916 ± 0.0002 | – | 120 | 1h36m |
| E030b | I005's fix checked on the unexamined EMA checkp… | 5 completed | 0.8932 ± 0.0002 | +0.0017 (p < 0.001) | 120 | 1h34m |

E030b differs from the baseline E030a in `optim.weight_decay` (`0.04` instead of `0.02`).

![Confirmation: val_auc by epoch](figures/confirmation-auc-curves.png)

Confirmation: `val_auc` by epoch. Mean over seeds (line) and ±1 standard deviation (band, where two or more seeds exist). [PDF](figures/confirmation-auc-curves.pdf)

![Confirmation: comparison of configurations](figures/confirmation-comparison.png)

Confirmation: `val_auc` by configuration. Each small dot is one seed; the large dot and whisker show the mean ± 1 standard deviation over seeds; the dashed line marks the baseline mean (grey). [PDF](figures/confirmation-comparison.pdf)

The table is also available as [CSV](tables/confirmation.csv), [Markdown](tables/confirmation.md) and [LaTeX](tables/confirmation.tex).

### Final model

The baseline is E022 (Final model of I002: weight decay 2e-2 at 120 epochs, five fresh seeds, pre-reg…). Each value is the mean ± sample standard deviation over seeds of a run's best `val_auc`, the checkpoint that model selection keeps. Δ is the difference from the baseline mean, with Welch's two-sided p-value where both sides have at least two seeds.

| Configuration | Experiment | Runs | val_auc | Δ vs. baseline | Epochs | Time per run |
| :-- | :-- | :-- | --: | --: | --: | --: |
| E022 (baseline) | Final model of I002: weight decay 2e-2 at 120 e… | 5 completed | 0.8882 ± 0.0008 | – | 120 | 1h17m |
| E028 | Final model of I003: I002's final configuration… | 5 completed | 0.8916 ± 0.0002 | +0.0034 (p < 0.001) | 120 | 1h36m |

E028 differs from the baseline E022 in `model.norm` (`batch` instead of `none`).

![Final model: val_auc by epoch](figures/final-auc-curves.png)

Final model: `val_auc` by epoch. Mean over seeds (line) and ±1 standard deviation (band, where two or more seeds exist). [PDF](figures/final-auc-curves.pdf)

![Final model: comparison of configurations](figures/final-comparison.png)

Final model: `val_auc` by configuration. Each small dot is one seed; the large dot and whisker show the mean ± 1 standard deviation over seeds; the dashed line marks the baseline mean (grey). [PDF](figures/final-comparison.pdf)

The table is also available as [CSV](tables/final.csv), [Markdown](tables/final.md) and [LaTeX](tables/final.tex).
<!-- labmind:end results -->

The generated tables and figures above read every run on its live weights at their best epoch, as labmind's tables do
(issue I004). The confirmation block groups the ten runs whose checkpoints E030 read by their training configuration
(E030a: E028's runs, weight decay 2e-2; E030b: E029's runs, weight decay 4e-2); it describes those runs, not E030's
check. The final-model block compares E028's five runs with those of its baseline E022, I002's final model, which has
no BatchNorm; this study's final model is E028's kept 1-epoch EMA, whose readings section 5 gives. E030 meets its rule
(Figure 2). The precondition holds: read on the CPU with their stored statistics, the 30 checkpoints reproduce their
logged readouts within 1.2e-8 val AUC. With the fix, the largest of the 60 values of `ema_readout_error` (30
checkpoints, draws D and E) is 4.4e-5 and the median 1.5e-5, below the threshold of 1e-4; by checkpoint, the kept
5-epoch EMAs reach at most 2.2e-5, the end-of-run 1-epoch EMAs 4.4e-5 and the end-of-run 5-epoch EMAs 3.8e-5. The
prediction written with the rule, errors below 2e-5, held for the kept checkpoints and not for the end-of-run ones,
whose median error is 1.8e-5 against 8.9e-6 for the kept ones; by epoch 120 these networks have memorized the training
rows (issue I006). Val BCE moves by at most 1.6e-4. Read the old code's way, with the live network's running
statistics, the same end-of-run checkpoints are off by 0.00095-0.00153 (E028, 1-epoch EMA), 0.01992-0.02440 (E028,
5-epoch EMA), 0.00228-0.00552 (E029, 1-epoch EMA) and 0.06899-0.21133 (E029, 5-epoch EMA; seed 5's reads 0.67952
against 0.89085). Together with the post hoc check of the kept 1-epoch EMAs (largest error 1.3e-5 over three draws;
`analysis/i003_final_diagnosis.py`, section 5), the four EMA checkpoints of all ten BatchNorm runs of q013 are
covered: 40 checkpoints, five independent draws, largest error 4.4e-5, which is 0.10 of one run's DeLong standard
error of val AUC (0.000424-0.000425 for E028's kept 1-epoch EMAs).

![ema_readout_error of the EMA checkpoints of q013's BatchNorm runs, with the fix and with the old code](figures/i005-readout-check.png)

*Figure 2. `ema_readout_error` of the EMA checkpoints of q013's BatchNorm runs (E028, weight decay 2e-2; E029, weight
decay 4e-2; seeds 4-8), on a log scale. Filled: with the fix, the stored statistics against statistics re-estimated on
draws D and E (two points per checkpoint). Open: the old code's readout, the EMA weights with the live network's
running statistics, at epoch 120 only, against the mean of the two draws. Dashed: E030's threshold. Script:
`analysis/i005_readout_check.py`.*

The rigor review accepted the claim with caveats (2026-12-17, after the run; E030, Results). The hypothesis and setup
were recorded before the readout script existed and before the checkpoints were read, and the rule was applied as
written. The caveats bound the claim. The error was measured at the kept epochs (70-95) and at epoch 120, at weight
decays 2e-2 and 4e-2, on the 5x512 SiLU MLP at batch 1,024 with windows of 1 and 5 epochs, so nothing here covers
dropout, augmentation, other batch sizes or other windows. The kept epoch is fixed only up to near-ties: in each run
3-9 other epochs read within 8.86e-05, twice the largest error, of the best 1-epoch readout, so an error of this size
can change which of those epochs is kept, and keeping the best of 120 readouts on one set of rows adds about 1e-5 of
optimism (`analysis/i005_posthoc.py`). The live weights still read with running statistics. The review also required
the fix to be the code's only silent path before the issue could be called resolved, which section 5 describes.
Section 6 discusses each caveat.

## 5. Best fix and final model
Candidate 1, statistics re-estimated for each EMA's own weights, is the fix: E030 supports it, and it is the only
candidate of section 2 that removes the fault while keeping BatchNorm and predictions that do not depend on the rest
of their batch. Since 2026-12-17 it is the code's only silent path. `higgs.train` refuses to start a BatchNorm network
with weight EMAs whose config leaves `runtime.ema_bn_reestimate_rows` out, before it opens a run directory; an
explicit null reproduces the old readouts with a warning, and the three configs of queue q012 carry it, so their run
ids are unchanged. `higgs.evaluate` writes `bn_live_statistics: true`, with a warning, into the eval file of any EMA
checkpoint saved without re-estimation. The tests pass on the CPU (509).

The fix needed no final run of its own. It was in the code before I003's final model was trained: the five runs of
E028 (seeds 4-8, queue q013, 120 epochs on the 10M training rows) re-estimated their EMAs at every readout, so their
kept checkpoints are this study's final model as well: `runs/i003-final/1732524321-s4` to `-s8`, checkpoint
`checkpoints/ema1_best.pt`, the 1-epoch EMA at its best val AUC (0.89878 ± 0.00013 over the five seeds). Its
registered test evaluation, made once for I003 (commit a043d9e), gave test AUC 0.89905 ± 0.00016. This study made no
new run and no new test access.

## 6. Discussion and limitations
At evaluation a BatchNorm layer is an affine map fixed by its running statistics: once the means and variances are
fixed, "the normalization is simply a linear transform applied to each activation" (Sec. Training and Inference with
Batch-Normalized Networks) [@Ioffe2015BatchNA]. Those statistics belong to the weights that produced them. A weight
EMA is a different network. For two networks, REPAIR derives that a first-layer unit's preactivation at the midpoint
has (0.5 + 0.5 corr) times the variance of the same unit in either network when the two have about equal spread, where
corr is the correlation of the two units' preactivations, and measures the collapse growing with depth (Sec. Why does
this phenomenon occur?; Fig. `fig:layerwise`) [@Jordan2022REPAIRRP]; a weight EMA averages along one trajectory, where
the same algebra holds for the first layer. Under weight decay the hidden weights of a BatchNorm network also change
norm as training goes on. In training, BatchNorm leaves a layer's output unchanged when its incoming weights are
rescaled (Sec. Batch Normalization enables higher learning rates) [@Ioffe2015BatchNA], while AdamW, in the
parameterization of torch.optim that the training code uses, multiplies the weights by 1 − lr × wd at every step (Eq.
`eq:adamw`, Sec. AdamW as an EMA) [@Wang2024HowTS]; in I003's final model (E028) the hidden layers' weight norms fall
to 0.40-0.45 of their value between the kept EMA's epoch and epoch 120 (issue I006), so an average over past weights
also differs in scale from the live weights. Both effects should grow with the window, and the second with the weight
decay, the pattern of section 1; neither was measured on its own. The decay of these networks, 2e-2, is 200 times the
1e-4 of the project's first AdamW recipe: I002 raised it against memorization over many epochs, in line with the
finding that, for over-parameterized language models pre-trained for many epochs on fixed data, "the optimal weight
decay is 30× larger than standard practice" (Abstract), that standard being 0.1 (Sec. Regularized parameter scaling)
[@Kim2025PretrainingUI]. Re-estimation removes the mismatch whatever its source. It is the correction SWA applies
after averaging [@Izmailov2018Averaging], and in networks with BatchNorm after every convolutional layer, REPAIR
applied only to the convolutional layers' outputs is equivalent to it (Sec. ImageNet) [@Jordan2022REPAIRRP]. Averaging
the statistics with the weights, as EMAN does [@Cai2021ExponentialMA], does not remove the mismatch: the variance of
an average of preactivations is below the average of their variances unless they are perfectly correlated and equally
spread.

Four settings were not tested, and the fix should not be assumed to carry over to them unchanged. With dropout the
statistics are computed with dropout off, as at evaluation; a training-mode recomputation differs by up to 0.00017
val AUC in E025's bed A, and which of the two is right was not measured. With data augmentation the re-estimation
rows are clean rows. The rows must be a multiple of the batch size, and 262,144 is not a multiple of 100, the paper
protocol's batch. And the measurement covers one architecture, batch 1,024, weight decays 2e-2 and 4e-2 and windows of
1 and 5 epochs, at the kept epochs (70-95) and at epoch 120 only: the early epochs, when the weights move fastest,
left no checkpoint to re-read.

The largest threat to validity is selection on the readouts themselves. Every readout passes through the same
re-estimation, so the logged values are those of the averaged weights to within the measured error, but the kept epoch
is fixed only up to near-ties: the best logged 1-epoch EMA readout leads the runner-up by 6.6e-7 to 2.6e-5, and 3 to 9
other epochs per run lie within twice the largest error of it, so other re-estimation rows could have kept a
neighbouring epoch. Taking the best of 120 readouts on one set of rows also adds about 1e-5 of optimism: fresh rows read
all 20 kept 5-epoch EMAs lower, by 9.0e-6 on average, while the end-of-run EMAs read lower in 9 of 20 cases for each
window (`analysis/i005_posthoc.py`). Each draw's error is partly shared across runs (at epoch 120 draw D reads above the
stored readout in 9 of 10 runs, draw E in 2 of 10), so comparisons between runs that use the same rows cancel part of
it. All of these lie below the closest comparison drawn from these readouts, E029 against E028 (+0.00020, Welch
standard error 6.7e-5). A study that needs the kept epoch itself to be exact would re-estimate on more rows or average
each readout over several draws.

The fix leaves one asymmetry. The live weights still read with BatchNorm's running statistics, which with a large
momentum are "largely dominated by input features from the past" while the model changes (Sec. Inaccuracy of EMA)
[@Wu2021Rethinking]. Wu et al. show this lag at the per-batch weight of 0.1 used here, but at a total batch of 8,192
with BatchNorm over 32 images per GPU, a setting they find "suffers more from EMA" (Fig. `fig:ema-scatter`; Sec.
Towards Precise Population Statistics), and they find the final validation errors with EMA statistics "often as good
as those from PreciseBN, given large enough batch size and converged model" (Sec. Whole Population as a Batch,
Discussions and Related Works) [@Wu2021Rethinking]. In E025's runs the live weights read 0.00003-0.00038 below their
values with recomputed statistics (E025, Results), so a rule that compares an EMA with the live weights, such as
E028's rule 3, favors the EMA by that much. For E028 the kept EMA leads the final weights by 0.0177, far more. Whether
live weights should be read with re-estimated statistics as well is open (agenda, Open questions 7).

## 7. What changed in memory
Issue I005 is resolved (2026-12-17); its Resolution gives the fix, how the code enforces it, its effect and its
caveats. E030 is completed and supported, with the rigor review and the post hoc readings in its record. A technique
note, re-estimate-batchnorm-statistics-for-each-weight-average-ema, records the fix with status helps and E030's
numbers, and a troubleshooting lesson, read-a-weight-ema-of-a-batchnorm-network-with-batchnorm-stat, gives the
symptom, the cause, the fix and the evidence. Two older notes, the technique note
batchnorm-between-the-linear-map-and-the-activation-of-each and the lesson
read-annealed-adamw-decline-on-a-weight-ema, now say that the EMA readouts of q012's BatchNorm runs (E025) are not
usable and point to the fix. The paper cards of SWA, Wu et al. and Morales-Brotons et al. record E030's result under
Ideas to test, and the cards of Cai et al., REPAIR, Wu et al. and Baldi et al. had a location, a summary, the venue or
a BibTeX field corrected, and the Kim et al. card had its year set to that of its venue. The agenda lists I005 as
resolved, logs the decision, and adds open question 7: whether the live weights of a BatchNorm network should also be
read with re-estimated statistics.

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
| `i003-final-wd4e-2/ece0601371-s4` | 4 | completed | 120 | 1h28m | `0e0b100c9f` with uncommitted changes | mps |
| `i003-final-wd4e-2/ece0601371-s5` | 5 | completed | 120 | 1h28m | `0e0b100c9f` with uncommitted changes | mps |
| `i003-final-wd4e-2/ece0601371-s6` | 6 | completed | 120 | 1h37m | `0e0b100c9f` with uncommitted changes | mps |
| `i003-final-wd4e-2/ece0601371-s7` | 7 | completed | 120 | 1h40m | `0e0b100c9f` with uncommitted changes | mps |
| `i003-final-wd4e-2/ece0601371-s8` | 8 | completed | 120 | 1h36m | `0e0b100c9f` with uncommitted changes | mps |
| `i002-final/e436bf34ef-s4` | 4 | completed | 120 | 1h19m | `a01ba07e71` with uncommitted changes | mps |
| `i002-final/e436bf34ef-s5` | 5 | completed | 120 | 1h16m | `a01ba07e71` with uncommitted changes | mps |
| `i002-final/e436bf34ef-s6` | 6 | completed | 120 | 1h17m | `a01ba07e71` with uncommitted changes | mps |
| `i002-final/e436bf34ef-s7` | 7 | completed | 120 | 1h18m | `a01ba07e71` with uncommitted changes | mps |
| `i002-final/e436bf34ef-s8` | 8 | completed | 120 | 1h18m | `a01ba07e71` with uncommitted changes | mps |

### Configurations

| Config hash | Config file | Overrides |
| :-- | :-- | :-- |
| `1732524321` | `configs/modern/i003_final.yaml` | none |
| `1732524321` | `configs/modern/i003_final.yaml` | `+runtime.diagnostics=true` `+runtime.diag_window_steps=25` `+runtime.diag_probe_every_steps=250` |
| `ece0601371` | `configs/modern/i003_final_wd4e-2.yaml` | none |
| `e436bf34ef` | `configs/modern/i002_final.yaml` | none |

### Re-running the experiments

Run ids are functions of config and seed, so in a clone at the recorded commit these commands re-create the runs; finished runs are skipped.

```
labmind queue run queue/q013-i003-final.yaml
labmind queue run queue/q011-i002-final.yaml
```

### Software and hardware

Software: Python 3.14.3, numpy 2.4.4, pandas 3.0.2, pyyaml 6.0.3, scikit-learn 1.8.0, scipy 1.17.1, torch 2.11.0 (15 runs). Hardware: Apple M5, Apple GPU (MPS) (15 runs). 15 runs started from a working tree with uncommitted changes; each of those run directories holds the exact diff as `code.diff`.

### Test-set evaluations

These runs account for 10 of the project's 19 test-set evaluations, recorded in `memory/experiments/test_ledger.jsonl`:

| When (UTC) | Run | Split | Reason | Metrics |
| :-- | :-- | :-- | :-- | :-- |
| 2026-12-15 21:43 | `i002-final/e436bf34ef-s4` | test | E022 (I002 final model): pre-registered 5-seed test evaluat… | auc 0.8917, discovery_z 6.8394 |
| 2026-12-15 21:43 | `i002-final/e436bf34ef-s5` | test | E022 (I002 final model): pre-registered 5-seed test evaluat… | auc 0.8927, discovery_z 6.8629 |
| 2026-12-15 21:43 | `i002-final/e436bf34ef-s6` | test | E022 (I002 final model): pre-registered 5-seed test evaluat… | auc 0.8934, discovery_z 6.8791 |
| 2026-12-15 21:43 | `i002-final/e436bf34ef-s7` | test | E022 (I002 final model): pre-registered 5-seed test evaluat… | auc 0.8886, discovery_z 6.6631 |
| 2026-12-15 21:43 | `i002-final/e436bf34ef-s8` | test | E022 (I002 final model): pre-registered 5-seed test evaluat… | auc 0.8921, discovery_z 6.8536 |
| 2026-12-17 20:02 | `i003-final/1732524321-s4` | test | E028 (I003 final model): pre-registered 5-seed test evaluat… | auc 0.8988, discovery_z 7.1667 |
| 2026-12-17 20:02 | `i003-final/1732524321-s5` | test | E028 (I003 final model): pre-registered 5-seed test evaluat… | auc 0.8992, discovery_z 7.1713 |
| 2026-12-17 20:02 | `i003-final/1732524321-s6` | test | E028 (I003 final model): pre-registered 5-seed test evaluat… | auc 0.8990, discovery_z 7.1714 |
| 2026-12-17 20:02 | `i003-final/1732524321-s7` | test | E028 (I003 final model): pre-registered 5-seed test evaluat… | auc 0.8991, discovery_z 7.1900 |
| 2026-12-17 20:02 | `i003-final/1732524321-s8` | test | E028 (I003 final model): pre-registered 5-seed test evaluat… | auc 0.8992, discovery_z 7.1350 |
<!-- labmind:end provenance -->

## References
<!-- labmind:begin references -->
The text cites 9 papers, listed in order of first citation; every entry comes from a paper card, and the BibTeX entries are in [references.bib](references.bib).

- Pavel Izmailov, Dmitrii Podoprikhin, Timur Garipov, et al. (2018). *Averaging Weights Leads to Wider Optima and Better Generalization*. UAI 2018. [arXiv:1803.05407](https://arxiv.org/abs/1803.05407). BibTeX key `Izmailov2018Averaging`; paper card [arxiv:1803.05407](../../memory/literature/papers/arxiv-1803.05407.md).
- Yuxin Wu and Justin Johnson (2021). *Rethinking "Batch" in BatchNorm*. [arXiv:2105.07576](https://arxiv.org/abs/2105.07576). BibTeX key `Wu2021Rethinking`; paper card [arxiv:2105.07576](../../memory/literature/papers/arxiv-2105.07576.md).
- Daniel Morales-Brotons, Thijs Vogels, and Hadrien Hendrikx (2024). *Exponential Moving Average of Weights in Deep Learning: Dynamics and Benefits*. Transactions on Machine Learning Research 2024. [arXiv:2411.18704](https://arxiv.org/abs/2411.18704). BibTeX key `MoralesBrotons2024Exponential`; paper card [arxiv:2411.18704](../../memory/literature/papers/arxiv-2411.18704.md).
- Zhaowei Cai, Avinash Ravichandran, Subhransu Maji, et al. (2021). *Exponential Moving Average Normalization for Self-supervised and Semi-supervised Learning*. CVPR 2021. [arXiv:2101.08482](https://arxiv.org/abs/2101.08482). BibTeX key `Cai2021ExponentialMA`; paper card [arxiv:2101.08482](../../memory/literature/papers/arxiv-2101.08482.md).
- Keller Jordan, Hanie Sedghi, Olga Saukh, et al. (2023). *REPAIR: REnormalizing Permuted Activations for Interpolation Repair*. ICLR 2023. [arXiv:2211.08403](https://arxiv.org/abs/2211.08403). BibTeX key `Jordan2022REPAIRRP`; paper card [arxiv:2211.08403](../../memory/literature/papers/arxiv-2211.08403.md).
- Pierre Baldi, Peter Sadowski, and Daniel Whiteson (2014). *Searching for Exotic Particles in High-Energy Physics with Deep Learning*. Nature Communications 5, 4308 (2014). [arXiv:1402.4735](https://arxiv.org/abs/1402.4735). [doi:10.1038/ncomms5308](https://doi.org/10.1038/ncomms5308). BibTeX key `Baldi2014Searching`; paper card [arxiv:1402.4735](../../memory/literature/papers/arxiv-1402.4735.md).
- Sergey Ioffe and Christian Szegedy (2015). *Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift*. ICML 2015. [arXiv:1502.03167](https://arxiv.org/abs/1502.03167). BibTeX key `Ioffe2015BatchNA`; paper card [arxiv:1502.03167](../../memory/literature/papers/arxiv-1502.03167.md).
- Xi Wang and Laurence Aitchison (2025). *How to set AdamW's weight decay as you scale model and dataset size*. ICML 2025. [arXiv:2405.13698](https://arxiv.org/abs/2405.13698). BibTeX key `Wang2024HowTS`; paper card [arxiv:2405.13698](../../memory/literature/papers/arxiv-2405.13698.md).
- Konwoo Kim, Suhas Kotha, Percy Liang, et al. (2026). *Pre-training under infinite compute*. ICLR 2026. [arXiv:2509.14786](https://arxiv.org/abs/2509.14786). BibTeX key `Kim2025PretrainingUI`; paper card [arxiv:2509.14786](../../memory/literature/papers/arxiv-2509.14786.md).
<!-- labmind:end references -->

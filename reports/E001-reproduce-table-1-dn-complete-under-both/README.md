# Reproduce Table 1 DN complete at 200 epochs and at the first early-stopping trigger

<!-- labmind:begin facts -->
This report documents experiment [E001-reproduce-table-1-dn-complete-under-both](../../memory/experiments/E001-reproduce-table-1-dn-complete-under-both.md) (status completed, result inconclusive). Its hypothesis, recorded before the runs: Our paper-protocol implementation reproduces Table 1 DN/complete (test AUC 0.885 +- 0.002) under at least one of the two stopping rules.

The primary metric is `val_auc` (higher is better), and models are selected on validation data only. The runs in this report have been evaluated on the test set 4 times.

The tables, figures, reproducibility record and references are generated from the run records and memory by `labmind writeup E001-reproduce-table-1-dn-complete-under-both` (labmind 0.2.0, 2026-12-10); the rest of the text is kept when they are refreshed.
<!-- labmind:end facts -->

## Summary
Baldi, Sadowski and Whiteson report a test AUC of 0.885 ± 0.002 over five initializations for a deep network
with four hidden layers of 300 tanh units on the complete 28-feature HIGGS input [@Baldi2014Searching]. Our
implementation of their protocol trained for exactly 200 epochs with two seeds; the paper's stopping rule, read
literally, ends these runs there. Each run also kept its weights from the first epoch at which the
early-stopping criterion of the authors' released script said stop.

The pre-registered test evaluations give 0.8654 ± 0.0029 at epoch 200 and 0.8563 ± 0.0021 at the first trigger
(epochs 67 and 92). Every run lies 8.8 to 15.1 published standard deviations below 0.885, so neither checkpoint
reproduces Table 1.

Neither checkpoint matches how long the published networks trained. We registered the first trigger as the point
where the released script stops, but no version of its training library stops it there. The authors' README
states that a bug in that library made the deep networks train for about 1000 epochs, and that runs which stop
after about 200 epochs must train longer to reach the paper's results. The experiment is therefore inconclusive: the paper text's rule
read literally failed, and the released script's actual rule was never run.

The data, the splits and the AUC computation check out, test and validation AUC agree within 0.0006, and the
models do not overfit. They were still noisy at epoch 200, before the schedule anneals. Training to the published
length is the leading candidate for the 0.020 gap, on the authors' own statement; these runs cannot say how much
of the gap it closes. Issue I001-dn-complete-below-table-1 tests it.

## 1. Question and hypothesis
Table 1 of [@Baldi2014Searching] reports a test AUC of 0.885, with a standard deviation of 0.002 over five
random initializations, for its deep network (DN) on the complete feature set. The paper calls this network
"five-layer", with 300 tanh units per layer (Results, Deep Learning; Methods). We read this as four hidden
layers: the authors' released deep-network scripts have four hidden layers of 300 tanh units and a sigmoid output,
five layers in all (paper card, Architecture and Ambiguities 1). The paper's 279,901 parameters for "the largest
deep network" (Results, Analysis) match a 28–300–300–300–300–1 network on the 28 inputs (21 low-level and 7
high-level features) exactly, although "largest" cannot be literal, since Supplementary Table 3 also lists a deeper
network. This is the
project's first reproduction target (benchmark entry `higgs_baldi2014:dn_all`). The paper's best number is 0.893,
for the network that Supplementary Table 3 labels "DN 6 layers" (five hidden layers). That second target needs a
settled protocol first.

When training stops seemed to differ between the paper and the authors' released training script. The Methods
state: "Training ended when the momentum had reached its maximum value and the minimum error on the validation
set (500,000 examples) had not decreased by more than a factor of 0.00001 over 10 epochs. This early stopping
prevented overfitting and resulted in each neural network being trained for 200-1000 epochs"
[@Baldi2014Searching]. The released script, written for the pylearn2 library, joins two criteria in pylearn2's
`Or`: `MonitorBased(prop_decrease=1e-5, N=10)` on the validation objective, and `EpochCounter(200)`. Before the
runs we read this as stopping at whichever criterion fires first, and so after at most 200 epochs. That reading
was wrong (Section 5): the authors' README states that the deep networks trained for about 1000 epochs (paper
card `arxiv:1402.4735`, Ambiguities 2).

The hypothesis was that our implementation reproduces Table 1 under at least one of the two rules as we then read
them, the paper text's and the released script's. Before the runs, the prediction was a validation AUC of about
0.88–0.89 at epoch 200 and an early first trigger of the released script's criterion. The expected cause of that
trigger was the L2 penalty in the monitored objective, which had grown from 0.0153 to 0.0181 over the three
epochs of a calibration run (run:calibrate/3ec2472cc5-s1).

The decision rule was fixed on 2026-12-09, before any result, in the experiment record. The reproduction
succeeds if the two-seed mean test AUC lies within 0.004 of 0.885 (twice the published standard deviation)
under at least one rule; that rule then becomes the protocol for every paper-protocol configuration. A mean
below 0.881 under both rules calls for four checks, in this order, before any new idea is tested: the stopping
rule, the L2 convention, the momentum form and the initialization. A mean above 0.889 calls for a search for
split or protocol mismatches.

## 2. Method
The data are the 11,000,000 simulated events of the UCI HIGGS file, used as distributed. The 21 low-level and 7
high-level features already carry the authors' scaling (signed features standardized, strictly positive features
scaled to mean 1) and get no further preprocessing. The splits follow the authors' released `physics.py` (paper
card, Training protocol table): rows [0, 10M) for training, [10M, 10.5M) for validation and [10.5M, 11M) for test
(`data.protocol: paper`). The paper itself gives the validation and test sizes, 500,000 events each.

The network is a 28–300–300–300–300–1 multilayer perceptron with tanh hidden units and a sigmoid output (279,901
parameters). Weights are drawn from zero-mean normal distributions with standard deviation 0.1 (first layer),
0.05 (other hidden layers) and 0.001 (output layer); biases start at zero. Training uses SGD with momentum on
mini-batches of 100. The
loss is the mean binary cross-entropy plus 10⁻⁵ ΣW² over the weight matrices, implemented as coupled weight
decay of 2·10⁻⁵. After t updates the learning rate is η_t = max(0.05 · 1.0000002^(−t), 10⁻⁶). In epoch e
(counted from 0) the momentum is μ_e = 0.9 + 0.09 · min(1, (e + 1)/200), so it reaches 0.99 in the 200th epoch.
An epoch is 100,000 updates. The paper itself states the depth and width, the initialization, the batch size,
the initial learning rate and its decay, the momentum ramp and the weight-decay coefficient (Results, Deep
Learning, for depth, width, learning rate and weight decay; Methods, Neural Network Training, for the rest)
[@Baldi2014Searching]. Four details follow the released pylearn2 script instead:
- the sigmoid output with cross-entropy (paper card, Architecture and Mathematical formulations);
- the penalty form 10⁻⁵ ΣW² over weight matrices only (paper card, Training protocol table);
- the zero biases, which are pylearn2's default since the script sets no bias initialization (same table);
- the per-epoch momentum update (same table).

One run gives both checkpoints (`configs/baldi2014/dn_all_200.yaml`). It trains for exactly 200 epochs
(`min_epochs` = `max_epochs` = 200) and applies the released script's `MonitorBased` criterion to the validation
objective (cross-entropy plus the L2 term). A new best is any value below (1 − 10⁻⁵) times the previous best, and
the criterion says stop once 10 epochs pass without one. The weights at the first epoch where it says stop are
saved as the `es_trigger` checkpoint. They were registered as the released script's stopping point, which they
are not (Section 5).

The `final` checkpoint (epoch 200) stands for the paper text's rule read literally. The 10-epoch countdown of
that rule runs from the start. Neither seed set a new best of the validation objective in epochs 191–200 (the
last came at epochs 181 and 170), so the rule stops both runs at exactly epoch 200. The same holds if the rule
watches the validation cross-entropy alone, whose last new bests came at the same epochs. Training is
deterministic per seed: the archived first attempt at seed 1 and the reported run agree exactly over their 22
common epochs. This conclusion therefore follows from the logged curves. A reading of the text in which the
countdown starts only once the momentum saturates would train past epoch 200, and this experiment does not cover
it.

The seed (1 or 2) sets the initialization and the data order of every epoch. Each run took 2 h 45 min on
an Apple M5 GPU (MPS backend) at 203,500 samples/s, 5.5 h in total. Four test evaluations were registered in the
experiment record before the runs: both checkpoints of both seeds. Each was made once, after both runs had
finished.

## 3. Experiments
The experiment ran as queue `q003-reproduce-dn-all` on 2026-12-10, one seed after the other, at commit
`b9f1fdf`. The first attempt at seed 1 was interrupted after 18 minutes and archived by a queue reset. The seed-1
run reported here started from scratch and was never resumed. Seed 2 started from a working tree whose only
change was the run record that seed 1 had appended to `memory/experiments/runs.jsonl` (its `code.diff`), so both
runs used the same code.

<!-- labmind:begin experiments -->
[E001](../../memory/experiments/E001-reproduce-table-1-dn-complete-under-both.md) has status completed and result inconclusive, with 2 runs. Its queue file is `queue/q003-reproduce-dn-all.yaml`. Its decision rule is written in the record, before the runs.
<!-- labmind:end experiments -->

## 4. Results
<!-- labmind:begin results -->
E001 (Reproduce Table 1 DN complete at 200 epochs and at the first early-stopping tri…; 2 completed) reaches a best `val_auc` of 0.8673 ± 0.0016 over 2 seeds; its pre-registered test evaluation gives `test_auc` 0.8654 ± 0.0029. Values are the mean ± sample standard deviation over seeds of each run's best validation value, the checkpoint that model selection keeps.

![Results: val_auc by epoch](figures/results-auc-curves.png)

Results: `val_auc` by epoch. Mean over seeds (line) and ±1 standard deviation (band, where two or more seeds exist). [PDF](figures/results-auc-curves.pdf)

These numbers are also available as [CSV](tables/results.csv), [Markdown](tables/results.md) and [LaTeX](tables/results.tex).
<!-- labmind:end results -->

Table 1 gives both checkpoints of both seeds. At epoch 200 the two-seed mean test AUC is 0.8654 ± 0.0029, which
is 0.0196 below the published 0.885 ± 0.002. At the first trigger it is 0.8563 ± 0.0021, which is 0.0287 below.
Both means fall below 0.881. By the rule fixed before the runs, the outcome is "below" at both registered
checkpoints, and neither checkpoint's rule becomes the protocol. The paper text's rule read literally (200
epochs) does not reproduce Table 1 with two seeds. The checkpoint registered for the released script, the first
trigger, matches no pylearn2 version, and the released script's actual rule was not run (Section 5). The
hypothesis, that Table 1 is reproduced under at least one of the two rules, is therefore untested for the
released script, and the experiment's result is inconclusive. Neither checkpoint trained as long as the
published networks, so this result does not test the published training.

The verdict rests on the size of the gap, not on a significance test. At epoch 200 the seeds lie 10.8 and 8.8
published standard deviations below 0.885, and at the first trigger 15.1 and 13.6. Even the better seed falls
0.0135 short of 0.881.

Welch's test against the published mean and standard deviation (n = 5) gives p = 0.035 (200 epochs, 1.4
degrees of freedom) and p = 0.005 (first trigger, 1.8 degrees of freedom). With two seeds, though, our standard
deviation rests on one degree of freedom, and the p-values mostly reflect how uncertain that estimate is: a
one-sample t-test of the two seeds against 0.885 gives p = 0.067 and 0.033 instead.

Two seeds meet the minimum that TASK.md sets and the pre-registration specified, but the project's guideline is
three and the paper used five. More seeds would not plausibly lift a mean that lies 5.3 of our seed standard
deviations below 0.881. A third seed is needed, however, before the spread or a p-value is quoted on its own.

The generated summary above quotes each run's best validation epoch (epochs 181 and 195; 0.8673 ± 0.0016). The
protocol evaluates the final model instead. Even the validation-selected epochs fall short of 0.881, by 0.0148
and 0.0125.

Table 1. Validation and test AUC of each checkpoint, with 95% DeLong confidence intervals. Test AUCs come from
the four pre-registered evaluations. The published row gives the mean and standard deviation over five
initializations.

| checkpoint | seed | epoch | validation AUC | test AUC |
| :-- | --: | --: | :-- | :-- |
| 200 epochs (`final`) | 1 | 200 | 0.8631 [0.8621, 0.8641] | 0.8634 [0.8624, 0.8644] |
| 200 epochs (`final`) | 2 | 200 | 0.8669 [0.8659, 0.8679] | 0.8675 [0.8665, 0.8685] |
| first trigger (`es_trigger`) | 1 | 67 | 0.8544 [0.8534, 0.8554] | 0.8549 [0.8538, 0.8559] |
| first trigger (`es_trigger`) | 2 | 92 | 0.8574 [0.8564, 0.8584] | 0.8578 [0.8568, 0.8588] |
| Table 1 of [@Baldi2014Searching], DN complete | | | | 0.885 (SD 0.002, 5 initializations) |

Validation AUC is a close proxy for test AUC here: test exceeds validation by 0.0003 to 0.0006 in all four
cases, about one DeLong standard error (0.0005). Training on from the first trigger to epoch 200 adds 0.0087
(seed 1) and 0.0095 (seed 2) validation AUC (paired DeLong, standard error 0.0003). At epoch 200, seed 2 leads
seed 1 by 0.0038 ± 0.0002.

The prediction about the first trigger was right about when but wrong about why. It came early, at epochs 67 and
92, but the L2 term did not drive it. The term rises until epoch 16 (seed 1, from 0.0153 to 0.0198)
or 22 (seed 2, from 0.0162 to 0.0210), falls to 0.0167 and 0.0174 by epochs 126 and 142, and ends at 0.0178 and
0.0190 (Figure 1c). It was falling in the ten epochs before each trigger: from 0.01808 to 0.01769 for seed 1
(epochs 57–67) and from 0.01876 to 0.01846 for seed 2 (epochs 82–92). It therefore delayed the triggers rather
than causing them. Replayed on the validation cross-entropy alone, without the L2 term, the criterion first says
stop at epochs 53 and 92: noise in the validation loss from one epoch to the next is what triggers it.

Two independent rigor reviews checked these results. The first accepted an earlier version with caveats; it
shared our misreading of the released script, and its findings about the stopping rule are withdrawn. The second
reviewed the corrected version and accepted it with caveats. The decision rule was written before the runs
(commit `7102c7f`) and applied as written. The test set was used exactly as registered: four evaluations, all
made after both runs, none used for selection. The numbers, including the stop-signal counts in Section 5,
reproduce from the run records. The caveats are incorporated here: the inconclusive result, the two seeds and
the weak p-values (above), the reading of the paper text's rule (Section 2), and the scope of the pylearn2
versions read and the post hoc status of the mechanism (Section 5).

![Validation AUC, effective step size and L2 term by epoch](figures/stopping-and-step-size.png)

Figure 1. Training dynamics of runs `baldi2014-dn-all-200/e5ba492053-s1` and `-s2`.
(a) Validation AUC per epoch for each seed. Triangles mark the first epoch at which the released script's
`MonitorBased` criterion (relative threshold 10⁻⁵, patience 10), replayed on the logged validation objective,
says stop. The dashed line is the published test AUC of Table 1 in [@Baldi2014Searching].
(b) The effective step size lr/(1 − μ) on a log scale; it is the same for both seeds. The dashed continuation
past epoch 200 follows the schedule formula with μ held at 0.99; no run trained it.
(c) The L2 term of the validation objective, 10⁻⁵ ΣW², for each seed.
Script: `analysis/e001_figures.py`. [PDF](figures/stopping-and-step-size.pdf)

## 5. Discussion and limitations
This section is post hoc. Of the questions it discusses, only the role of the L2 term was posed before the runs,
and the correction of the released script's stopping rule comes from reading the authors' repository afterwards.

Checks that need no training rule out the simplest explanations:

- The CSV rows at every split boundary equal the prepared arrays (`analysis/e001_rowcheck.py`, 11,000,000
  rows), and the file's SHA-256 matches the one recorded for the project.
- labmind's AUC, scikit-learn's and the stored values agree to 10⁻⁷, and CPU inference reproduces the MPS
  scores to 3·10⁻⁶. Training numerics on MPS were not compared with another backend.
- Overfitting explains at most a few percent of the gap. At epoch 200 the running training loss is 0.4566
  against a validation loss of 0.4583 for seed 1, and 0.4520 against 0.4531 for seed 2. That is a gap of
  0.001–0.002 in loss. By the slope of validation AUC against validation loss over epochs 50–200 (−0.62 and −0.61),
  a 0.020 AUC gap corresponds to 0.032–0.033 in loss.
- The released training script and its dataset class match this implementation in every training setting they
  show except the stopping rule: initialization, weight decay on all five weight matrices, learning-rate decay,
  momentum ramp and row splits. pylearn2's source gives the weight-decay term as the coefficient times ΣW², added
  to the mean cross-entropy, as implemented here. pylearn2 applies momentum in a different form, a difference that
  is negligible at this learning-rate decay. The dataset class defines a standardization method but never calls
  it, and the script keeps the model saved at the end of training (paper card, Training protocol table and
  Ambiguities 6).

The decision rule called for four checks after a "below" outcome. Three of them, the L2 convention, the momentum
form and the initialization, find no difference that matters. The fourth, the stopping rule, finds one, discussed
below.

The learning curves show a model still moving at epoch 200:

- Over epochs 181–200, validation AUC moves with a standard deviation of about 0.0009 from one epoch to the
  next. Over epochs 151–200 it is flat for seed 1 (−0.0001 per 10 epochs) and still rising for seed 2
  (+0.0004 per 10 epochs, best epoch 195).
- The effective step lr/(1 − μ) falls from 0.49 at epoch 1 to 0.071 at epoch 172, then rises to 0.092 at epoch
  200 (Figure 1b), because the momentum ramp outpaces the learning-rate decay.
- Averaging the weights of each run's best and final checkpoints gives validation AUC 0.8682 and 0.8709. That
  is 0.0020 and 0.0025 above the better of the two endpoints, and 0.0036 and 0.0041 above the mean over epochs
  181–200. The `best` checkpoint was selected on this validation set, so these gains carry some selection bias.
  The result is consistent with iterate noise; whether that noise scales with the step size is untested.

Past epoch 200 the schedule would cut the effective step to 0.034 by epoch 250 and to 0.012 by epoch 300, and the
learning rate reaches its floor of 10⁻⁶ near epoch 541 (paper card, Mathematical formulations). The published
networks trained through this phase; these runs never reached it.

How much annealing would recover is unknown. Two rough extrapolations from these runs model only the iterate
noise: the average of two checkpoints, and a fit of validation loss against the effective step over epochs
150–200, taken from 0.092 to 0.012 at fixed training time. They give 0.004–0.010, uncertain up to about 0.015,
but model neither the anneal to the learning-rate floor nor the extra epochs, so they neither bound nor
establish the gain.

Before the runs we read the released script as stopping after at most 200 epochs. That reading was wrong, so the
`es_trigger` checkpoint matches no published training. The authors' README states: "Note: Due to an old bug in
the Pylearn2 termination_criteria module, the deep models were trained for ~1000 epochs. The models here may
terminate training after only ~200 epochs, in which case the termination criteria should be changed to train for
the full 1000 epochs to get the same results in the paper." The pylearn2 source of December 2013 to May 2014
shows how this happened (paper card, Ambiguities 2). Its `Or` keeps training while any of its criteria says continue; it asks
them in order and stops asking at the first that says continue. Its `EpochCounter` counted the times it was
asked, not the epochs. It was therefore asked, and counted, only on epochs where `MonitorBased` said stop, and
training ended on the 200th such epoch.

Replayed on these runs, `MonitorBased` says stop on 30 (seed 1) and 42 (seed 2) of the first 200 epochs. Under
the 2014 rule they would therefore have trained to at least epochs 370 and 358. The monitored channel matters
too: on the validation cross-entropy alone, which the released analysis template monitors (paper card, Training
protocol table), seed 1 has 35 stop signals by epoch 200 instead of 30. A pylearn2 change in April 2015
made `EpochCounter` count epochs, but only from the first time it is asked, which `Or` still delays until the
first stop signal. Since then the script stops at the first stop signal at least 200 epochs after the first
trigger: in these runs, no earlier than epochs 267 and 292. No pylearn2 version we read stops the released script at
either E001 checkpoint. The README note dates from February 2015, before that change, so it does not describe it
(paper card, Ambiguities 2).

The largest threat to the training-length reading is a second cause behind the gap. If training to the published
length does not close it, the remaining candidates lie outside the visible code. Three examples:

- The numerics of the framework. The published networks were trained with the GPU-accelerated Theano and
  pylearn2 libraries on an NVIDIA Tesla C2070 (Methods, Computation) [@Baldi2014Searching], in versions that
  were not recorded (paper card, Ambiguities 9); ours train with PyTorch on MPS in float32. The paper does not
  state its numerical precision, so it may differ from ours.
- The data. The dataset class as first committed loaded a pickle file that was never published, so the data
  file of the published runs is unknown (paper card, Ambiguities 8). It matters only if its content or
  preprocessing differs from the UCI file.
- The scripts. The released scripts set no seed, and pylearn2 then uses a fixed one, so the five published
  runs per network did not use them unchanged. The code they did use cannot be confirmed to match them in every
  other setting (paper card, Ambiguities 9).

Runs that continue the schedule to the published length decide how much of the gap training length explains. No
configuration in the project trains that long yet. The paper-text configuration stops at epoch 200, because its
countdown runs from epoch 1 and stood at −9 and −20 there. The configuration written for our pre-run reading of
the released script (`configs/baldi2014/dn_all_released.yaml`) stops at the first trigger or at epoch 200,
which matches no pylearn2 version (paper card, Ambiguities 2). Issue I001-dn-complete-below-table-1 takes this
up.

## Reproducibility
<!-- labmind:begin provenance -->
Each run directory (`runs/<run id>/`, kept out of git) holds the run's exact config (`config.yaml`), its environment record (`meta.json`), its metrics and its checkpoints; `memory/experiments/runs.jsonl` keeps one compact record per run in git.

### Runs

| Run | Seed | State | Epochs | Training time | Code (git) | Device |
| :-- | --: | :-- | --: | --: | :-- | :-- |
| `baldi2014-dn-all-200/e5ba492053-s1` | 1 | completed | 200 | 2h45m | `b9f1fdf80e` | mps |
| `baldi2014-dn-all-200/e5ba492053-s2` | 2 | completed | 200 | 2h44m | `b9f1fdf80e` with uncommitted changes | mps |

### Configurations

All runs use configuration `e5ba492053`: `configs/baldi2014/dn_all_200.yaml`.

### Re-running the experiments

Run ids are functions of config and seed, so in a clone at the recorded commit these commands re-create the runs; finished runs are skipped.

```
labmind queue run queue/q003-reproduce-dn-all.yaml
```

### Software and hardware

Software: Python 3.14.3, numpy 2.4.4, pandas 3.0.2, pyyaml 6.0.3, scikit-learn 1.8.0, scipy 1.17.1, torch 2.11.0 (2 runs). Hardware: Apple M5, Apple GPU (MPS) (2 runs). 1 run started from a working tree with uncommitted changes; each of those run directories holds the exact diff as `code.diff`.

### Test-set evaluations

These runs account for 4 of the project's 4 test-set evaluations, recorded in `memory/experiments/test_ledger.jsonl`:

| When (UTC) | Run | Split | Reason | Metrics |
| :-- | :-- | :-- | :-- | :-- |
| 2026-12-10 13:23 | `baldi2014-dn-all-200/e5ba492053-s1` | test | E001: reproduction of Table 1 DN/complete | auc 0.8634, discovery_z 5.7025 |
| 2026-12-10 13:23 | `baldi2014-dn-all-200/e5ba492053-s2` | test | E001: reproduction of Table 1 DN/complete | auc 0.8675, discovery_z 5.8066 |
| 2026-12-10 13:23 | `baldi2014-dn-all-200/e5ba492053-s1` | test | E001: reproduction of Table 1 DN/complete | auc 0.8549, discovery_z 5.4420 |
| 2026-12-10 13:23 | `baldi2014-dn-all-200/e5ba492053-s2` | test | E001: reproduction of Table 1 DN/complete | auc 0.8578, discovery_z 5.4478 |
<!-- labmind:end provenance -->

## References
<!-- labmind:begin references -->
The text cites 1 paper, listed in order of first citation; every entry comes from a paper card, and the BibTeX entries are in [references.bib](references.bib).

- Pierre Baldi, Peter Sadowski, and Daniel Whiteson (2014). *Searching for Exotic Particles in High-Energy Physics with Deep Learning*. Nature Communications 5, 4308 (2014). [arXiv:1402.4735](https://arxiv.org/abs/1402.4735). [doi:10.1038/ncomms5308](https://doi.org/10.1038/ncomms5308). BibTeX key `Baldi2014Searching`; paper card [arxiv:1402.4735](../../memory/literature/papers/arxiv-1402.4735.md).
<!-- labmind:end references -->

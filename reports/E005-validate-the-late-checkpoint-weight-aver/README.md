# Validate the late-checkpoint weight-average probe on the 6-layer DN runs, rule registered before the runs

<!-- labmind:begin facts -->
This report documents experiment [E005-validate-the-late-checkpoint-weight-aver](../../memory/experiments/E005-validate-the-late-checkpoint-weight-aver.md) (status completed, result supported, stage confirmation). Its hypothesis, recorded before the runs: On E004's five runs, the averaged weights of two unselected snapshots 20 epochs apart read noisy at epochs 180 and 200 and converged at the last two snapshots before the 2014-rule stop, by a rule fixed before the runs, in at least 4 of 5 seeds each with no inversion.

The primary metric is `val_auc` (higher is better), and models are selected on validation data only. None of the runs in this report has been evaluated on the test set.

The tables, figures, reproducibility record and references are generated from the run records and memory by `labmind writeup E005-validate-the-late-checkpoint-weight-aver` (labmind 0.2.0, 2026-12-21); the rest of the text is kept when they are refreshed.
<!-- labmind:end facts -->

## Summary
On the Baldi et al. DN under its SGD recipe, averaging the weights of two snapshots 20 epochs apart separated the
momentum-ramp plateau, where a run is still limited by iterate noise, from the learning-rate floor, by a rule fixed
before the runs it was tested on existed. On E004's five runs of the paper's 6-layer DN, the average of the epoch-180 and epoch-200 snapshots beat the better snapshot by 0.0021-0.0041
validation AUC (1.59 to 3.06 times the seed SD s = 0.001336, paired DeLong z 19.7-32.9) and read noisy in all five
seeds. The average of the last two snapshots 20 epochs apart before the 2014-rule stop gained 0.000029-0.000066 (at
most 0.049 s) and read converged in all five. The registered prediction (at least four of five seeds each way, no
inversion) holds, with little margin on the converged side: it needs the true seed SD to exceed 0.656 times its
five-seed estimate. The DeLong z exceeded 2.6 in every converged pair, so the gain's size against the seed spread,
and not its significance, carries the reading.

## 1. Question and hypothesis
An SGD run can stop improving because its iterates still scatter around a better solution that a smaller step would
reach, or because it has reached what its schedule allows. Averaging iterates addresses the first limit: at a fixed
learning rate, SGD's iterates oscillate around a minimum while their average converges toward it
[@Izmailov2018Averaging], and an exponential moving average of the weights needs less learning-rate decay than the
last iterate because averaging reduces the noise [@MoralesBrotons2024Exponential]. For the last iterate alone, the
worst-case optimal schedule of convex theory decays the step linearly to zero at the final step
[@Defazio2023Optimal]. The lesson
`late-checkpoint-weight-average-probes-sgd-noise-floor` turns this into a probe: average two late snapshots of one
run and score the average on validation; a large gain says the run is limited by noise. On the paper's
4-hidden-layer DN (E001-E003) the gain was +0.0009 to +0.0025 at epoch 200 and +0.00001 to +0.00003 at the 2014-rule
stop. The one threshold registered in advance failed in one of three seeds, and neither the sign nor the z of the
gain separated the two states, so the lesson stayed `supported`.

The rule was fixed on 2026-12-13, before any of E004's runs existed. In each of E004's five runs, two snapshots that
no selection touched, 20 epochs apart, are averaged, w = (wA + wB) / 2: the noisy pair (i) at epochs 180 and 200,
while the momentum still ramps and the learning rate is far above its floor, and the annealed pair (ii) at E - 20
and E, where E is the largest multiple of 10 not after the 2014-rule stop. The statistic is
G = AUC(w) - max(AUC(wA), AUC(wB)) on the validation split, with the paired DeLong z of w against the better
snapshot. With s the SD over the five seeds of the validation AUC at E004's protocol checkpoint, a pair reads noisy
if G >= 0.25 s and z > 3, converged if G < 0.05 s, and inconclusive otherwise. The prediction: pair (i) reads noisy
in at least four of five seeds, pair (ii) converged in at least four, and no seed reads pair (i) converged or pair
(ii) noisy. If it holds, the lesson is validated with this rule as its How to apply, after a rigor review; if pair
(ii) reads noisy in two or more seeds, the probe's diagnostic use is deprecated. The thresholds were chosen with
E003's numbers in view, so only E004's runs test them.

## 2. Method
E004 trained the network listed as "DN 6 layers" by [@Baldi2014Searching, Suppl. Table 3], which has 300 tanh units
in each hidden layer; in this project's reading it has five hidden layers (370,201 parameters by our count). It
trained on rows [0, 10M) of the UCI HIGGS data with the authors' recipe [@Baldi2014Searching]: SGD at learning rate
0.05 decayed by a factor of 1.0000002 at every batch update to a floor of 1e-6, momentum rising linearly from 0.9 to
0.99 over the first 200 epochs, batch 100 and an L2 penalty of 1e-5 on the weight matrices. The paper says that
training ended once the momentum had reached its maximum and the minimum validation error had not decreased by more
than a factor of 0.00001 over 10 epochs (Methods). The rule used here stops on the 200th epoch at which pylearn2's
MonitorBased criterion (relative decrease 1e-5 within 10 epochs of the validation objective, which includes the
weight penalty) signals a stop, counted from the first epoch; this is this project's reading of the authors' released
script under the pylearn2 of 2014 (card `arxiv:1402.4735`, Ambiguities 2); the cap at 1000 epochs is this project's choice, and no run reached it. The runs
(`configs/baldi2014/dn6_all_published.yaml`, seeds 1-5) kept a snapshot every 10 epochs (`checkpoints/epoch_XXXX.pt`). The network has no normalization layers or buffers, so w
averages every parameter.

The probe scores each network on the 500,000 validation rows [10M, 10.5M) on the CPU in float32, reads the AUC with
labmind's `roc_auc` and the paired DeLong test with `labmind.stats.delong_test`, and takes s from each run's
`eval/val.json` at the final weights. `analysis/e005_probe_validation.py` implements the rule. It was written from
the record's text on 2026-12-21, before any G or z on E004's snapshots was computed; s and the thresholds were
already known from E004's validation readout. It passes a self-test of 80
checks on synthetic runs, and on E003's 25-epoch snapshots it reproduces the G and z of the earlier probe scripts
(`tables/e005_code_check_e003.txt`). Where the record's wording leaves room, the script takes the rule's literal
reading: the annealed pair is E - 20 and E, as the rule states (the hypothesis's "last two snapshots" would be E - 10
and E), s is computed with n - 1, the bound G >= 0.25 s is inclusive and the other two comparisons are strict.
None of these choices changes the outcome. Post hoc, E - 10/E also reads converged in all five seeds, and with n
instead of n - 1 (s = 0.0011946) only seed 5's pair (ii) moves, to inconclusive (G = 0.0551 s), which leaves the
prediction holding at four of five; no value lies on a bound (`tables/e005_posthoc_sensitivity.txt`).

## 3. Experiments
<!-- labmind:begin experiments -->
| Experiment | Title | Stage | Status | Result | Runs | Queue | Hypothesis |
| :-- | :-- | :-- | :-- | :-- | --: | :-- | :-- |
| [E005](../../memory/experiments/E005-validate-the-late-checkpoint-weight-aver.md) | Validate the late-checkpoint weight-average probe on the 6-… | confirmation | completed | supported | 5 runs | `queue/q007-dn6-published.yaml` | On E004's five runs, the averaged weights of two unselected snapshots 20 epochs apart read noisy at epochs 180 and 200 and converged at the last two snapshots before the 2014-rule stop, by a rule fixed before the runs,… |
| [E004](../../memory/experiments/E004-6-layer-dn-5-hidden-layers-of-300-under.md) (baseline) | 6-layer DN (5 hidden layers of 300) under the authors' 2014… | confirmation | running | pending | 5 runs | `queue/q007-dn6-published.yaml` | Under the authors' 2014 stopping rule the 6-layer DN on complete features reproduces Suppl. Table 3: the five-seed mean test AUC of the final weights lies within 0.004 of 0.893; on validation it exceeds the 4-layer DN o… |

Each decision rule is written in the experiment record (linked above), before the runs.
<!-- labmind:end experiments -->

The probe trains nothing: it reads E004's five finished runs, which stopped at epochs 903, 804, 783, 806 and 849.
Pair (i) is epochs 180/200 in every seed; pair (ii) is 880/900, 780/800, 760/780, 780/800 and 820/840. The script
refuses a snapshot whose stored epoch differs from its file name, and all 20 passed. Seeds 2-4 were stopped and
resumed on the GPU during training (E004); no pair spans a resume, and each pair (ii) begins 68-182 epochs after its
seed's last resume, at the floor learning rate. The readout took 30.4 s on 3 CPU
threads.

## 4. Results
<!-- labmind:begin results -->
### Confirmation

E004/E005 (6-layer DN (5 hidden layers of 300) under the authors' 2014 stopping rule, 5 se…; 5 completed) reaches a best `val_auc` of 0.8893 ± 0.0014 over 5 seeds. Values are the mean ± sample standard deviation over seeds of each run's best validation value, the checkpoint that model selection keeps.

![Confirmation: val_auc by epoch](figures/confirmation-auc-curves.png)

Confirmation: `val_auc` by epoch. Mean over seeds (line) and ±1 standard deviation (band, where two or more seeds exist); lighter segments are epochs that not every seed reached. [PDF](figures/confirmation-auc-curves.pdf)

These numbers are also available as [CSV](tables/confirmation.csv), [Markdown](tables/confirmation.md) and [LaTeX](tables/confirmation.tex).
<!-- labmind:end results -->

The noise scale is s = 0.001336, the SD of E004's five validation AUCs at the final weights (0.889607, 0.888705,
0.888698, 0.887917, 0.891402), so a noisy reading needs G >= 0.000334 and z > 3, and a converged one G < 0.000067.
The generated table above gives each run's best validation AUC over epochs (0.8893 ± 0.0014), not the protocol
checkpoint that sets s (issue I004). The readings (`tables/e005_probe_validation.txt`):

| seed | stop | pair (i) 180/200: G (G/s), z | reading | pair (ii) | G (G/s), z | reading |
|---|---|---|---|---|---|---|
| 1 | 903 | +0.004082 (3.06), 32.9 | noisy | 880/900 | +0.000044 (0.033), 4.11 | converged |
| 2 | 804 | +0.002320 (1.74), 23.1 | noisy | 780/800 | +0.000029 (0.022), 2.94 | converged |
| 3 | 783 | +0.002126 (1.59), 19.7 | noisy | 760/780 | +0.000030 (0.022), 2.66 | converged |
| 4 | 806 | +0.003545 (2.65), 32.5 | noisy | 780/800 | +0.000036 (0.027), 3.39 | converged |
| 5 | 849 | +0.003500 (2.62), 32.9 | noisy | 820/840 | +0.000066 (0.049), 4.91 | converged |

Pair (i) reads noisy in five of five seeds, pair (ii) converged in five of five, and no seed inverts: the registered
prediction holds, and the record's outcome for the lesson is "validated", after the rigor review. Seed 5's pair (ii)
is the reading closest to a bound, at 0.049 s against the 0.05 s below which a pair reads converged.

The rigor review accepted the readout with caveats: the script implements the registered rule exactly, the readings
recompute from its output, and the snapshots hold the trained weights (their AUCs equal the values logged during
training to six decimals). It supported validating the lesson only in the narrower form of the Summary, this
recipe's plateau against its floor, which is how the lesson now reads.

## 5. Discussion and limitations
At the same 20-epoch spacing, G differs between the two states by a factor of 53 to 99 within each seed. At epochs
180-200 the iterates scatter widely enough that their average gains 1.6 to 3.1 seed SDs over the better snapshot;
after the learning rate reached its floor at epoch 541 (the schedule depends on the step only, so the epoch is the
same in every seed; E004), the average gains at most 0.049 seed SDs. The ranges of z do not overlap (19.7-32.9 against
2.66-4.91), but z > 3, the second half of the noisy criterion, also holds in three of the five converged pairs: for
two nearly identical networks scored on the same 500,000 rows, a gain of a few 1e-5 is already significant, so the
separation rests on G against s.

The converged readings depend on s more than the noisy ones do. The SD of five values has a 95% interval
(chi-square, four degrees of freedom) from 0.599 to 2.874 times its estimate, and the prediction holds only while the
true seed SD exceeds 0.656 times the estimate; the fiducial probability that it does not is 0.054
(`tables/e005_posthoc_sensitivity.txt`). At 0.599 s, seeds 1 and 5 would read inconclusive, leaving three of five
converged and the prediction failed. Seed 5's pair (ii) reads converged only while s exceeds 0.985 times the
estimate, 0.07 DeLong SE inside the bound, and of 30 pairs 20 epochs apart on the floor one, seed 5's 800/820, reads
inconclusive (G = 0.0539 s): a reading near 0.05 s does not reliably separate the two states. The margin is also
smaller than on the 4-hidden-layer DN whose numbers set the thresholds, whose stop pairs were 0.0080-0.0167 of that
experiment's s, against 0.0216-0.0493 here. Pair (i)'s smallest G, 1.59 s, stays above 0.25 s across the whole
interval. This is the largest threat to the result; more seeds of the same recipe would narrow the uncertainty in s,
and could as well move seeds 1 and 5 across the bound.

The thresholds were set on the 4-hidden-layer DN under the same recipe, and E004's seed k draws the same minibatch
order as E003's seed k, so E004 tests their transfer to a deeper network trained the same way, not to another
recipe. A weight EMA does not inherit them: at E004's stop the 20-epoch EMA's gain over the live weights was 0.018 to
0.095 s, which reads inconclusive in four of five seeds. Runs with another optimizer or schedule, such as AdamW with
a cosine anneal, have not been probed, and the rule says nothing about them.

## Reproducibility
<!-- labmind:begin provenance -->
Each run directory (`runs/<run id>/`, kept out of git) holds the run's exact config (`config.yaml`), its environment record (`meta.json`), its metrics and its checkpoints; `memory/experiments/runs.jsonl` keeps one compact record per run in git.

### Runs

| Run | Seed | State | Epochs | Training time | Code (git) | Device |
| :-- | --: | :-- | --: | --: | :-- | :-- |
| `baldi2014-dn6-all-published/0e71ceec0f-s1` | 1 | completed | 903 | 23h06m | `1a66618124` | mps |
| `baldi2014-dn6-all-published/0e71ceec0f-s2` | 2 | completed | 804 | 14h17m | `c6e9b7001f` with uncommitted changes | mps |
| `baldi2014-dn6-all-published/0e71ceec0f-s3` | 3 | completed | 783 | 14h14m | `f3c11d9de8` with uncommitted changes | mps |
| `baldi2014-dn6-all-published/0e71ceec0f-s4` | 4 | completed | 806 | 14h12m | `5013dcac2e` with uncommitted changes | mps |
| `baldi2014-dn6-all-published/0e71ceec0f-s5` | 5 | completed | 849 | 14h10m | `01d810dcef` with uncommitted changes | mps |

### Configurations

All runs use configuration `0e71ceec0f`: `configs/baldi2014/dn6_all_published.yaml`.

### Re-running the experiments

Run ids are functions of config and seed, so in a clone at the recorded commit these commands re-create the runs; finished runs are skipped.

```
labmind queue run queue/q007-dn6-published.yaml
```

### Software and hardware

Software: Python 3.14.3, numpy 2.4.4, pandas 3.0.2, pyyaml 6.0.3, scikit-learn 1.8.0, scipy 1.17.1, torch 2.11.0 (5 runs). Hardware: Apple M5, Apple GPU (MPS) (5 runs). 4 runs started from a working tree with uncommitted changes; each of those run directories holds the exact diff as `code.diff`.

### Test-set evaluations

None of these runs has been evaluated on the test set (22 test-set evaluations in the whole project, from `memory/experiments/test_ledger.jsonl`).
<!-- labmind:end provenance -->

## References
<!-- labmind:begin references -->
The text cites 4 papers, listed in order of first citation; every entry comes from a paper card, and the BibTeX entries are in [references.bib](references.bib).

- Pavel Izmailov, Dmitrii Podoprikhin, Timur Garipov, et al. (2018). *Averaging Weights Leads to Wider Optima and Better Generalization*. UAI 2018. [arXiv:1803.05407](https://arxiv.org/abs/1803.05407). BibTeX key `Izmailov2018Averaging`; paper card [arxiv:1803.05407](../../memory/literature/papers/arxiv-1803.05407.md).
- Daniel Morales-Brotons, Thijs Vogels, and Hadrien Hendrikx (2024). *Exponential Moving Average of Weights in Deep Learning: Dynamics and Benefits*. Transactions on Machine Learning Research 2024. [arXiv:2411.18704](https://arxiv.org/abs/2411.18704). BibTeX key `MoralesBrotons2024Exponential`; paper card [arxiv:2411.18704](../../memory/literature/papers/arxiv-2411.18704.md).
- Aaron Defazio, Ashok Cutkosky, Harsh Mehta, et al. (2023). *Optimal Linear Decay Learning Rate Schedules and Further Refinements*. [arXiv:2310.07831](https://arxiv.org/abs/2310.07831). BibTeX key `Defazio2023Optimal`; paper card [arxiv:2310.07831](../../memory/literature/papers/arxiv-2310.07831.md).
- Pierre Baldi, Peter Sadowski, and Daniel Whiteson (2014). *Searching for Exotic Particles in High-Energy Physics with Deep Learning*. Nature Communications 5, 4308 (2014). [arXiv:1402.4735](https://arxiv.org/abs/1402.4735). [doi:10.1038/ncomms5308](https://doi.org/10.1038/ncomms5308). BibTeX key `Baldi2014Searching`; paper card [arxiv:1402.4735](../../memory/literature/papers/arxiv-1402.4735.md).
<!-- labmind:end references -->

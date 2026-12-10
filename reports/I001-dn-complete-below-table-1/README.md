# Paper-protocol DN/complete is 0.020 test AUC below Table 1 (0.865 vs 0.885) after 200 epochs

<!-- labmind:begin facts -->
This report documents issue [I001-dn-complete-below-table-1](../../memory/issues/I001-dn-complete-below-table-1.md), which has status investigating and severity high. The study is at step 3 of 6 of the fix workflow (fix experiments). Steps 1 and 2 are done (problem and evidence; fixes from the literature), and steps 4 to 6 remain (best fix and memory update; final model; final report).

The problem is measured by `val_auc` (higher is better), read at the checkpoint that `val_auc` selects. The primary metric is `val_auc` (higher is better), and models are selected on validation data only. The study's experiments are [E002](../../memory/experiments/E002-train-the-paper-protocol-dn-to-the-publi.md) (screening, queued) and [E001](../../memory/experiments/E001-reproduce-table-1-dn-complete-under-both.md) (completed). The runs in this report have been evaluated on the test set 4 times.

The tables, figures, reproducibility record and references are generated from the run records and memory by `labmind writeup I001-dn-complete-below-table-1` (labmind 0.2.0, 2026-12-10); the rest of the text is kept when they are refreshed.
<!-- labmind:end facts -->

## Summary
<!-- Written last, three to six sentences, for a reader who opens nothing else: the problem and its size, its
cause, the fix and the paper it came from, its effect with uncertainty on the issue metric and on the primary
metric, and the final model's result. This paragraph becomes the abstract. Delete this comment when done. -->

## 1. Problem and evidence
<!-- labmind:begin evidence -->
The problem shows in these runs, listed in the issue's `evidence` field:

| Run | State | Seed | Best val_auc | At epoch |
| :-- | :-- | :-- | --: | --: |
| `baldi2014-dn-all-200/e5ba492053-s1` | completed | 1 | 0.8662 | 181 |
| `baldi2014-dn-all-200/e5ba492053-s2` | completed | 2 | 0.8685 | 195 |

The issue also cites [E001](../../memory/experiments/E001-reproduce-table-1-dn-complete-under-both.md) as evidence.
<!-- labmind:end evidence -->

Our implementation of the paper protocol falls well short of Table 1 of [@Baldi2014Searching] for the deep
network on the complete feature set. That network, which the paper calls "five-layer" (Results, Deep Learning),
is 28–300–300–300–300–1 with tanh units: four hidden layers, as in the authors' released deep-network scripts
(paper card `arxiv:1402.4735`, Architecture and Ambiguities 1). The paper's 279,901 parameters for "the largest
deep network" (Results, Analysis) match it exactly. It is trained by
SGD with momentum at batch 100 (`configs/baldi2014/dn_all_200.yaml`), and the paper reports a
test AUC of 0.885 with a standard deviation of 0.002 over five initializations. In experiment E001 two seeds
trained for exactly 200 epochs reach a mean test AUC of 0.8654 ± 0.0029 at epoch 200. At the first epoch where
the early-stopping criterion of the authors' released script says stop (epochs 67 and 92), they reach
0.8563 ± 0.0021. Every run lies 8.8 to 15.1 published standard deviations below 0.885
(`reports/E001-reproduce-table-1-dn-complete-under-both/`).

Neither checkpoint trained as long as the published networks. The authors' README states that a bug in pylearn2,
the library the released script uses, made the deep networks train for about 1000 epochs, and that runs which
stop after about 200 epochs must train longer to reach the paper's results (paper card, Ambiguities 2). Under the pylearn2 of 2014 our runs would have trained to at least epochs 370 and 358.

Validation AUC tracks test AUC within 0.0006, so this study measures the problem by `val_auc` of the protocol's
final checkpoint: 0.8631 and 0.8669 for the two seeds. The generated table above lists the best validation
epochs instead. The target was fixed in the issue before any fix is tested: a two-seed mean of at least 0.881 at
the final checkpoint, then a pre-registered test evaluation whose mean lies within 0.004 of 0.885.

Figure 1 shows the training dynamics. Validation AUC rises steeply over the first 50 epochs and slowly after
that. Over epochs 151–200 it is flat for seed 1 (−0.0001 per 10 epochs) and still rising for seed 2 (+0.0004
per 10 epochs). The effective step lr/(1 − μ) reaches its minimum of 0.071 at epoch 172 and rises to 0.092 by
epoch 200, because the momentum ramp to 0.99 outpaces the learning-rate decay. The schedule anneals only after
epoch 200, and no run got there. The models are not overfitting: at epoch 200, training and validation loss
differ by 0.001–0.002, while the AUC gap corresponds to roughly 0.03 of validation loss.

![Validation AUC, effective step size and L2 term by epoch](figures/stopping-and-step-size.png)

Figure 1. Training dynamics of runs `baldi2014-dn-all-200/e5ba492053-s1` and `-s2`.
(a) Validation AUC per epoch. Triangles mark the first epoch at which the released script's early-stopping
criterion, replayed on the logged validation objective, says stop; the dashed line is the published test AUC of
Table 1 in [@Baldi2014Searching].
(b) The effective step lr/(1 − μ), on a log scale. The dashed part past epoch 200 follows the schedule formula
with μ held at 0.99; no run trained it.
(c) The L2 term of the validation objective, 10⁻⁵ ΣW².
Script: `analysis/e001_figures.py`. [PDF](figures/stopping-and-step-size.pdf)

Where the models fail does not explain the gap (Figure 2). Within-decile AUC follows the kinematics in the same
way for every checkpoint. Training on from the first trigger to epoch 200 raised AUC in all 130
decile bins of 13 continuous inputs, in each seed. The per-bin gains range from +0.0056 to +0.0145, and their
medians, +0.0089 and +0.0095, are close to the whole-split gains of 0.0087 and 0.0095. Every model compared here comes from the same
implementation, so this slicing cannot reveal a difference shared by all our runs, such as one against the
published models.

Averaging each run's best and final weights gives validation AUC 0.8682 and 0.8709 (Figure 3). That is 0.0020
and 0.0025 above the better endpoint, which is consistent with iterate noise at epoch 200. The `best` checkpoint
was selected on the same validation set, so these gains carry some selection bias.

![AUC within deciles of m_wwbb and per-decile gain from more training](figures/error-by-region.png)

Figure 2. Where the models fail, on validation data.
(a) AUC within deciles of m_wwbb for the final checkpoint (epoch 200, solid) and the `es_trigger` checkpoint
(epochs 67 and 92, dashed) of both seeds.
(b) AUC gain from `es_trigger` to final within each decile of 13 continuous inputs: the 7 high-level masses,
lepton pT, missing transverse energy (MET) and the four jet pTs. There is one dot per decile and seed, jittered
horizontally.
Script: `analysis/i001_evidence_figures.py`. [PDF](figures/error-by-region.pdf)

![Validation AUC of four checkpoints per seed](figures/noise-floor-probe.png)

Figure 3. Validation AUC of four checkpoints per seed: the first trigger (`es_trigger`), epoch 200, the
validation-selected best epoch, and the weight average of best and final. The dashed line is the reproduction
threshold of 0.881, which E001's rule applies to test AUC. Script: `analysis/i001_evidence_figures.py`.
[PDF](figures/noise-floor-probe.pdf)

Checks that needed no training ruled out the following:

- data, split or feature-order errors: the eight boundary rows of the 11,000,000-row CSV equal the prepared
  arrays, and the file's SHA-256 matches (`analysis/e001_rowcheck.py`);
- errors in the AUC: labmind, scikit-learn and the stored values agree to 10⁻⁷, and CPU and MPS scores agree
  to 3·10⁻⁶;
- a mismatch between validation and test;
- overfitting;
- the momentum form: pylearn2 and PyTorch apply momentum differently, a difference that is negligible at this
  learning-rate decay (paper card, Ambiguities 6).

The released training script and dataset class match the implementation in every training setting they show
except the stopping rule, and pylearn2's source gives the weight-decay term in the form implemented here, the
coefficient times ΣW² added to the mean cross-entropy. The released code applies no preprocessing and keeps the
model saved at the end of training (paper card, Training protocol table).

The explanations that remain include these (issue I001, Diagnosis):

- training length: the published networks trained for about 1000 epochs, through the phase where the schedule
  anneals, while these runs stop at 200;
- the framework's numerics: the published runs used Theano and pylearn2 (Methods, Computation)
  [@Baldi2014Searching] in versions that were not recorded (paper card, Ambiguities 9), and the paper does not
  state their numerical precision, so it may differ from our float32;
- the data: the data file of the published runs is unknown (paper card, Ambiguities 8), which matters only if
  its content or preprocessing differs from the UCI file;
- the scripts: the released scripts set no seed, and pylearn2 then uses a fixed one, so the five published runs
  per network did not use them unchanged; the code they did use cannot be confirmed to match them in every other
  setting (paper card, Ambiguities 9).

All analyses in this section are post hoc and use validation data only.

## 2. Fixes from the literature
The search ran on 2026-12-10 with the phrasings in the issue's Literature section: reproductions of this network,
the noisy final iterate of SGD and iterate averaging, learning-rate annealing and the training budget, the noise
scale of momentum SGD, early stopping on noisy validation curves, and the L2 convention. It covered arXiv and the
papers that cite [@Baldi2014Searching], and it read the authors' released repository and the pylearn2 versions of
2013 to 2015 (paper card `arxiv:1402.4735`, Ambiguities 2, 6, 8 and 9). Thirteen new papers were read into cards,
and ten of them are cited below.

The search found no published work that reproduces 0.885 with this protocol. Two later papers report deep networks
on the same data, trained differently. [@Badirli2020Gradient] report 0.8342 for a network with 10 hidden layers
trained for 1000 epochs on a 1M-event subset; its width, optimizer and schedule are not given (Sec. Ablation
study). [@Borisov2021Deep] report 0.856 for a tuned MLP under five-fold cross-validation on all 11M events, against
0.859 for XGBoost (Table `tab:experiment_result`). Neither tests the Baldi et al. protocol.

The literature on the mechanism agrees with the diagnosis. Without annealing, the iterates of SGD scatter around a
minimum with a spread that grows with the effective step lr/(1 − μ) and shrinks with the batch size
[@Mandt2017Stochastic; @Smith2017Dont]. Two remedies follow: bring the step to near zero, or average the
iterates. Table 2 lists the candidates.

Table 2. Candidate fixes from the literature. Costs are per seed on the M5, at 50 s per epoch.

| fix | source | mechanism | reported effect (setting) | cost | decision |
| :-- | :-- | :-- | :-- | :-- | :-- |
| Train to the published length: continue from epoch 200 under the authors' 2014 stopping rule | [@Baldi2014Searching], paper card Ambiguities 2 (README l.10) | anneals the effective step from 0.092 to near zero | needed "to get the same results in the paper" (README). Elsewhere, a flat learning rate after warm-up against linear decay: CIFAR-10 test error 8.04 ± 0.13 against 4.35 ± 0.05 %, but no difference on DLRM (mean ± standard error; [@Defazio2023Optimal], Table `tab:classical`) | 2.2–11 h | test first |
| Average the late iterates (EMA or SWA) | [@Izmailov2018Averaging], Sec. DNN Training with a Fixed Learning Rate; [@MoralesBrotons2024Exponential], Sec. Experimental Setup and Tables `tab:generalization_results` and `tab:wrn_c100_fulltrain` | averages out the scatter of the iterates | SWA at a fixed learning rate: 81.7 % against about 65 % for the iterates (one run). EMA taken at epochs 123–131 of a 200-epoch cosine schedule, its epoch chosen on a held-out split of the training set and its batch-norm statistics recomputed: 82.72 ± 0.16 % against 81.07 ± 0.12 % for the annealed final iterate (mean ± SD, 3 runs). Both WRN-28-10 on CIFAR-100 | almost none | log during the same runs, as a diagnostic |
| Cool the learning rate down to zero over 20–50 epochs after epoch 200 | [@Hgele2024Scaling], Sec. Experimental Comparison and Sec. Do We Even Need to Cooldown? | annealing, compressed | a constant learning rate with a cooldown matches a tuned cosine schedule; SWA "does not reach the loss values of explicit cooldowns" (language-model pre-training with AdamW) | 0.3–0.7 h | probe of the mechanism only, if a gap remains |
| Grow the batch after epoch 200 | [@Smith2017Dont], Eq. `eqn:noise_scale` and Sec. Simulated annealing in a wide ResNet | lowers the noise scale εN/(B(1 − μ)) | the results "suggest that it is the noise scale which is relevant, not the learning rate" (wide ResNet on CIFAR-10) | small | set aside: changes the per-step decay of the protocol |
| Start averaging at the first trigger (NT-ASGD) | [@Merity2017Regularizing], Table `table:ablation-ptb` | averaging started by a patience trigger | Penn Treebank validation perplexity 60.0 with NT-ASGD against 66.3 when SGD instead halves its learning rate at the same trigger (AWD-LSTM; the 60.0 includes a fine-tuning run of averaged SGD) | none | set aside: departs from the protocol |
| Decoupled weight decay | [@Loshchilov2017Decoupled], Prop. 1 | the L2 convention | – | – | set aside: the convention already matches the released code |

Training to the published length is tested first. It is the published protocol, the authors state that it is
needed, and it is the only candidate that a reproduction can adopt. The annealing literature supports the
mechanism, but the size of the gain depends on the problem: there was none on DLRM [@Defazio2023Optimal]. A
smaller gain than hoped would therefore not contradict it.

Averages of the late iterates cost almost nothing to log during the same runs. They show how much of the gap at
each epoch is iterate noise, and whether averaging could stand in for the long anneal, as it partly did in
[@Hgele2024Scaling]. Such a model would be a separate result, not the reproduction.

The cooldown and the growing batch change the published schedule. They are kept as probes of the mechanism in
case the main test leaves a gap. NT-ASGD and other stopping rules also change the protocol, decoupled weight decay
addresses an L2 convention that already matches, and ensembles cannot be compared with Table 1, which reports
single networks.

## 3. Experiments
<!-- labmind:begin experiments -->
| Experiment | Title | Stage | Status | Result | Runs | Queue | Hypothesis |
| :-- | :-- | :-- | :-- | :-- | --: | :-- | :-- |
| [E002](../../memory/experiments/E002-train-the-paper-protocol-dn-to-the-publi.md) | Train the paper-protocol DN to the published length (author… | screening | queued | pending | 0 runs | `queue/q004-i001-published-length.yaml` | Continuing each E001 run from epoch 200 under the authors' 2013-2014 pylearn2 stopping rule (stop on the 200th MonitorBased stop signal on valid_objective, cap 1000 epochs) raises the 2-seed mean val AUC at the stopping… |
| [E001](../../memory/experiments/E001-reproduce-table-1-dn-complete-under-both.md) (baseline) | Reproduce Table 1 DN complete at 200 epochs and at the firs… | – | completed | inconclusive | 2 runs | `queue/q003-reproduce-dn-all.yaml` | Our paper-protocol implementation reproduces Table 1 DN/complete (test AUC 0.885 +- 0.002) under at least one of the two stopping rules |

Each decision rule is written in the experiment record (linked above), before the runs.
<!-- labmind:end experiments -->

All runs in this study use the paper protocol of section 1 on the complete feature set (28 inputs): training
rows [0, 10M), validation rows [10M, 10.5M) and test rows [10.5M, 11M), which this step does not touch. The
28–300–300–300–300–1 tanh network starts from the paper's initialization and is trained by SGD with classical
momentum at batch 100. The learning rate starts at 0.05 and is divided by 1.0000002 after every batch, down to a
floor of 10⁻⁶; momentum rises linearly from 0.9 to 0.99 over the first 200 epochs; and the loss carries the L2
term 10⁻⁵ ΣW² over the weight matrices (`configs/baldi2014/dn_all_published.yaml`).

The study tests the first candidate of section 2 on its own, in one arm (experiment E002). The control is E001's
two runs at epoch 200, with validation AUC 0.8631 and 0.8669 (mean 0.8650 ± 0.0027), and needs no new runs. The
arm continues each control run from its epoch-200 checkpoint (weights, momentum buffers, random-number state,
batch counter 20,000,000 and early-stopping state) into a new run directory, so the two arms differ only in how
far the schedule runs. Training stops by the rule of the authors' released script under the pylearn2 of 2014: on
the 200th epoch at which MonitorBased(`valid_objective`, 10⁻⁵, N = 10) signals stop, counted from epoch 1, with a
cap of 1000 epochs. The continuation rebuilds that count from the logged validation objective (30 and 42 signals
by epoch 200), so the runs end no earlier than epochs 370 and 358. Before training, each run checks that the
restored weights reproduce E001's epoch-200 validation AUC. The data order of each epoch depends only on the seed
and the epoch, and each continuation therefore sees the batches an uninterrupted run would have seen. Both seeds
of the control are continued at full fidelity, and each is compared with its own epoch-200 checkpoint. Two seeds
suffice for the main question: reaching 0.881 takes a gain of 0.016, about six seed standard deviations of the
control.

The decision rule, fixed in the experiment record before any run, reads one metric that is both the issue metric
and the primary metric: validation AUC at the protocol checkpoint, the weights at the 2014-rule stop (or at epoch
1000 if the cap comes first). A two-seed mean of at least 0.881 reproduces the result on validation, and the
study then moves to the final model (step 5: at least three seeds and a pre-registered test evaluation whose
mean must lie within 0.004 of 0.885). A mean gain over the control above 0.0054 (two seed standard deviations of
E001's final validation AUC) with a mean below 0.881 means that training length explains part of the gap; the
cooldown probe and the remaining candidates of section 2 come next. A gain of 0.0054 or less means that training
length does not explain the gap. The same runs record, with no decision attached, validation AUC at the
learning-rate floor (about epoch 541), at the epoch where the post-April-2015 pylearn2 would stop (no earlier
than 267 and 292) and at epoch 1000 if reached, and training loss against validation loss. They also record the
validation AUC of exponential moving averages (EMAs) of the weights, w̄ ← αw̄ + (1 − α)w with α = 1 − 1/(10⁵k)
per batch for windows of k = 1, 5 and 20 epochs of 10⁵ batches (applied every 16 batches as α¹⁶), started at
epoch 200 and evaluated every 5 epochs and at the stop. The EMAs measure how much of the gap is iterate noise
(section 2); they are not the reproduction. Nothing is evaluated on the test set in this step. The queue
`queue/q004-i001-published-length.yaml` holds the two continuations. At about 50.5 s per epoch, seed 1 needs 170
to 800 more epochs (2.4 to 11.2 h) and seed 2 needs 158 to 800 (2.2 to 11.2 h); the README's figure of about
1000 epochs points to the upper end.

## 4. Results
<!-- labmind:begin results -->
### Screening

E001 (Reproduce Table 1 DN complete at 200 epochs and at the first early-stopping tri…; 2 completed) reaches a best `val_auc` of 0.8673 ± 0.0016 over 2 seeds; its pre-registered test evaluation gives `test_auc` 0.8654 ± 0.0029. Values are the mean ± sample standard deviation over seeds of each run's best validation value, the checkpoint that model selection keeps.

![Screening: val_auc by epoch](figures/screening-auc-curves.png)

Screening: `val_auc` by epoch. Mean over seeds (line) and ±1 standard deviation (band, where two or more seeds exist). [PDF](figures/screening-auc-curves.pdf)

These numbers are also available as [CSV](tables/screening.csv), [Markdown](tables/screening.md) and [LaTeX](tables/screening.tex).
<!-- labmind:end results -->

<!-- What the numbers show, rule by rule, and the rigor review's verdict with its caveats. Delete this comment
when done. -->

## 5. Best fix and final model
<!-- The fix chosen and why; how it was combined with the best configuration so far; the final runs (seeds,
fidelity); the pre-registered test evaluation and its result; where the final model's checkpoints are. Delete
this comment when done. -->

## 6. Discussion and limitations
<!-- Why the fix works (the mechanism), when it should not be expected to, the largest threat to validity and what
would remove it, open questions. Delete this comment when done. -->

## 7. What changed in memory
<!-- The issue's status, the experiments' verdicts, the lessons and techniques created or updated, and the agenda
decisions, by id. Delete this comment when done. -->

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
labmind queue run queue/q004-i001-published-length.yaml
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
The text cites 11 papers, listed in order of first citation; every entry comes from a paper card, and the BibTeX entries are in [references.bib](references.bib).

- Pierre Baldi, Peter Sadowski, and Daniel Whiteson (2014). *Searching for Exotic Particles in High-Energy Physics with Deep Learning*. Nature Communications 5, 4308 (2014). [arXiv:1402.4735](https://arxiv.org/abs/1402.4735). [doi:10.1038/ncomms5308](https://doi.org/10.1038/ncomms5308). BibTeX key `Baldi2014Searching`; paper card [arxiv:1402.4735](../../memory/literature/papers/arxiv-1402.4735.md).
- Sarkhan Badirli, Xuanqing Liu, Zhengming Xing, et al. (2020). *Gradient Boosting Neural Networks: GrowNet*. [arXiv:2002.07971](https://arxiv.org/abs/2002.07971). BibTeX key `Badirli2020Gradient`; paper card [arxiv:2002.07971](../../memory/literature/papers/arxiv-2002.07971.md).
- Vadim Borisov, Tobias Leemann, Kathrin Seßler, et al. (2021). *Deep Neural Networks and Tabular Data: A Survey*. [arXiv:2110.01889](https://arxiv.org/abs/2110.01889). [doi:10.1109/TNNLS.2022.3229161](https://doi.org/10.1109/TNNLS.2022.3229161). BibTeX key `Borisov2021Deep`; paper card [arxiv:2110.01889](../../memory/literature/papers/arxiv-2110.01889.md).
- Stephan Mandt, Matthew D. Hoffman, and David M. Blei (2017). *Stochastic Gradient Descent as Approximate Bayesian Inference*. Journal of Machine Learning Research 18 (2017) 1-35. [arXiv:1704.04289](https://arxiv.org/abs/1704.04289). BibTeX key `Mandt2017Stochastic`; paper card [arxiv:1704.04289](../../memory/literature/papers/arxiv-1704.04289.md).
- Samuel L. Smith, Pieter-Jan Kindermans, Chris Ying, et al. (2017). *Don't Decay the Learning Rate, Increase the Batch Size*. [arXiv:1711.00489](https://arxiv.org/abs/1711.00489). BibTeX key `Smith2017Dont`; paper card [arxiv:1711.00489](../../memory/literature/papers/arxiv-1711.00489.md).
- Aaron Defazio, Ashok Cutkosky, Harsh Mehta, et al. (2023). *Optimal Linear Decay Learning Rate Schedules and Further Refinements*. [arXiv:2310.07831](https://arxiv.org/abs/2310.07831). BibTeX key `Defazio2023Optimal`; paper card [arxiv:2310.07831](../../memory/literature/papers/arxiv-2310.07831.md).
- Pavel Izmailov, Dmitrii Podoprikhin, Timur Garipov, et al. (2018). *Averaging Weights Leads to Wider Optima and Better Generalization*. [arXiv:1803.05407](https://arxiv.org/abs/1803.05407). BibTeX key `Izmailov2018Averaging`; paper card [arxiv:1803.05407](../../memory/literature/papers/arxiv-1803.05407.md).
- Daniel Morales-Brotons, Thijs Vogels, and Hadrien Hendrikx (2024). *Exponential Moving Average of Weights in Deep Learning: Dynamics and Benefits*. Transactions on Machine Learning Research 2024. [arXiv:2411.18704](https://arxiv.org/abs/2411.18704). BibTeX key `MoralesBrotons2024Exponential`; paper card [arxiv:2411.18704](../../memory/literature/papers/arxiv-2411.18704.md).
- Alexander Hägele, Elie Bakouch, Atli Kosson, et al. (2024). *Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations*. [arXiv:2405.18392](https://arxiv.org/abs/2405.18392). BibTeX key `Hgele2024Scaling`; paper card [arxiv:2405.18392](../../memory/literature/papers/arxiv-2405.18392.md).
- Stephen Merity, Nitish Shirish Keskar, and Richard Socher (2017). *Regularizing and Optimizing LSTM Language Models*. [arXiv:1708.02182](https://arxiv.org/abs/1708.02182). BibTeX key `Merity2017Regularizing`; paper card [arxiv:1708.02182](../../memory/literature/papers/arxiv-1708.02182.md).
- Ilya Loshchilov and Frank Hutter (2017). *Decoupled Weight Decay Regularization*. [arXiv:1711.05101](https://arxiv.org/abs/1711.05101). BibTeX key `Loshchilov2017Decoupled`; paper card [arxiv:1711.05101](../../memory/literature/papers/arxiv-1711.05101.md).
<!-- labmind:end references -->

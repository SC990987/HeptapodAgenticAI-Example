# Paper-protocol DN/complete is 0.020 test AUC below Table 1 (0.865 vs 0.885) after 200 epochs

<!-- labmind:begin facts -->
This report documents issue [I001-dn-complete-below-table-1](../../memory/issues/I001-dn-complete-below-table-1.md), which has status resolved and severity high. All 6 steps of the fix workflow are done, so this is the final report.

The problem is measured by `val_auc` (higher is better), read at the checkpoint that `val_auc` selects. The primary metric is `val_auc` (higher is better), and models are selected on validation data only. The study's experiments are [E002](../../memory/experiments/E002-train-the-paper-protocol-dn-to-the-publi.md) (screening, completed), [E003](../../memory/experiments/E003-final-model-paper-protocol-dn-trained-to.md) (final, completed), and [E001](../../memory/experiments/E001-reproduce-table-1-dn-complete-under-both.md) (completed). The runs in this report have been evaluated on the test set 9 times.

The tables, figures, reproducibility record and references are generated from the run records and memory by `labmind writeup I001-dn-complete-below-table-1` (labmind 0.2.0, 2026-12-12); the rest of the text is kept when they are refreshed.
<!-- labmind:end facts -->

## Summary
The deep network of Baldi et al. with complete features reaches a test AUC of 0.885 ± 0.002 (mean ± SD over five initializations) in their Table 1
[@Baldi2014Searching], but the same protocol trained here for 200 epochs reached 0.8654 ± 0.0029 over two seeds,
0.020 short. The runs stopped too early: as the pylearn2 of 2014 executes it, the authors' released stopping rule
ends training on the 200th early-stopping signal (843 to 893 epochs here; the authors' README states about 1000),
so the 200-epoch runs stopped before the learning-rate schedule annealed. Training to that length under the 2014
rule raised validation AUC by +0.0177 ± 0.0014 over each seed's own epoch-200 weights (five seeds; paired t = 27.7,
p = 1.0 × 10⁻⁵), and a 1-epoch weight average recovered 35–47% of that gain at the start of the anneal, so part of
the shortfall was iterate noise. In a pre-registered evaluation of five seeds, the final model reaches a test AUC
of 0.8836 ± 0.0019, 0.0014 below Table 1, consistent with it (Welch p = 0.29; 95% CI of the difference −0.0042 to
+0.0015) and equivalent within ±0.004 by a margin of 0.0003. The design does not separate the step's fall from the
extra epochs, and a residual shortfall of up to 0.004 is not excluded.

## 1. Problem and evidence
<!-- labmind:begin evidence -->
The problem shows in these runs, listed in the issue's `evidence` field:

| Run | State | Seed | Best val_auc | At epoch |
| :-- | :-- | :-- | --: | --: |
| `baldi2014-dn-all-200/e5ba492053-s1` | completed | 1 | 0.8662 | 181 |
| `baldi2014-dn-all-200/e5ba492053-s2` | completed | 2 | 0.8685 | 195 |
| `baldi2014-dn-all-published/21642f2c1e-s1` | completed | 1 | 0.8807 | 885 |
| `baldi2014-dn-all-published/21642f2c1e-s2` | completed | 2 | 0.8857 | 872 |
| `baldi2014-dn-all-published/21642f2c1e-s3` | completed | 3 | 0.8829 | 828 |
| `baldi2014-dn-all-published/21642f2c1e-s4` | completed | 4 | 0.8830 | 832 |
| `baldi2014-dn-all-published/21642f2c1e-s5` | completed | 5 | 0.8831 | 872 |
| `baldi2014-dn-all-200/e5ba492053-s3` | completed | 3 | 0.8685 | 184 |
| `baldi2014-dn-all-200/e5ba492053-s4` | completed | 4 | 0.8662 | 182 |
| `baldi2014-dn-all-200/e5ba492053-s5` | completed | 5 | 0.8683 | 164 |

The issue also cites [E001](../../memory/experiments/E001-reproduce-table-1-dn-complete-under-both.md), [E002](../../memory/experiments/E002-train-the-paper-protocol-dn-to-the-publi.md), and [E003](../../memory/experiments/E003-final-model-paper-protocol-dn-trained-to.md) as evidence.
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
  [@Baldi2014Searching] in versions that were not recorded, and the precision of their training arithmetic is
  unknown: the paper states none, and the released code loads the data as float32 but does not set Theano's floatX
  (paper card, Ambiguities 9), so it may differ from our float32;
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
| Start averaging at the first trigger (NT-ASGD) | [@Merity2017Regularizing], Table `table:ablation-ptb` and Sec. Model Ablation Analysis | averaging started by a patience trigger | Penn Treebank validation perplexity 60.0 with NT-ASGD against 66.3 for "SGD with learning rate reduced by 2 using the same nonmonotonic fashion" (AWD-LSTM; the 60.0 includes a fine-tuning run of averaged SGD) | none | set aside: departs from the protocol |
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
| [E002](../../memory/experiments/E002-train-the-paper-protocol-dn-to-the-publi.md) | Train the paper-protocol DN to the published length (author… | screening | completed | supported | 2 runs | `queue/q004-i001-published-length.yaml` | Continuing each E001 run from epoch 200 under the authors' 2013-2014 pylearn2 stopping rule (stop on the 200th MonitorBased stop signal on valid_objective, cap 1000 epochs) raises the 2-seed mean val AUC at the stopping… |
| [E003](../../memory/experiments/E003-final-model-paper-protocol-dn-trained-to.md) | Final model: paper-protocol DN trained to the published len… | final | completed | supported | 8 runs | `queue/q005-i001-final-model.yaml` | The paper-protocol DN/complete trained to the published length under the authors' 2014 pylearn2 stopping rule reproduces Table 1: the 5-seed mean test AUC at the protocol checkpoint lies within 0.004 of 0.885 |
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
The results are grouped by stage (screening and final model). Each part compares that stage's configurations with its baseline.

### Screening

The baseline is E001 (Reproduce Table 1 DN complete at 200 epochs and at the first early-stopping tri…). Each value is the mean ± sample standard deviation over seeds of a run's best `val_auc`, the checkpoint that model selection keeps. Δ is the difference from the baseline mean, with Welch's two-sided p-value where both sides have at least two seeds. `test_auc` comes from the pre-registered evaluations recorded in the test ledger.

| Configuration | Experiment | Runs | val_auc | Δ vs. baseline | test_auc | Epochs | Time per run |
| :-- | :-- | :-- | --: | --: | --: | --: | --: |
| E001 (baseline) | Reproduce Table 1 DN complete at 200 epochs and… | 2 completed | 0.8673 ± 0.0016 | – | 0.8654 ± 0.0029 (n = 2) | 200 | 2h45m |
| E002 | Train the paper-protocol DN to the published le… | 2 completed | 0.8832 ± 0.0035 | +0.0159 (p = 0.061) | 0.8837 ± 0.0038 (n = 2) | 885–893 | 13h49m |

E002 differs from the baseline E001 in `train.max_epochs` (`1000` instead of `200`), `train.early_stopping.min_epochs` (`0` instead of `200`), `train.early_stopping.rule` (`pylearn2_2014` instead of `None`), `train.early_stopping.max_stop_signals` (`200` instead of `None`), `train.init_from` (`runs/baldi2014-dn-all-200/e5ba49205…` instead of `None`), `train.ema_windows_epochs` (`[1, 5, 20]` instead of `None`), and `train.ema_every_steps` (`16` instead of `None`).

![Screening: val_auc by epoch](figures/screening-auc-curves.png)

Screening: `val_auc` by epoch. Mean over seeds (line) and ±1 standard deviation (band, where two or more seeds exist); lighter segments are epochs that not every seed reached. [PDF](figures/screening-auc-curves.pdf)

![Screening: comparison of configurations](figures/screening-comparison.png)

Screening: `val_auc` by configuration. Each small dot is one seed; the large dot and whisker show the mean ± 1 standard deviation over seeds; the dashed line marks the baseline mean (grey). [PDF](figures/screening-comparison.pdf)

The table is also available as [CSV](tables/screening.csv), [Markdown](tables/screening.md) and [LaTeX](tables/screening.tex).

### Final model

The baseline is E002/E003 (Train the paper-protocol DN to the published length (authors' 2014 stopping rul…). Each value is the mean ± sample standard deviation over seeds of a run's best `val_auc`, the checkpoint that model selection keeps. Δ is the difference from the baseline mean, with Welch's two-sided p-value where both sides have at least two seeds. `test_auc` comes from the pre-registered evaluations recorded in the test ledger.

| Configuration | Experiment | Runs | val_auc | Δ vs. baseline | test_auc | Epochs | Time per run |
| :-- | :-- | :-- | --: | --: | --: | --: | --: |
| E002/E003 (baseline) | Train the paper-protocol DN to the published le… | 5 completed | 0.8831 ± 0.0018 | – | 0.8836 ± 0.0019 (n = 5) | 843–893 | 12h51m |
| E003 | Final model: paper-protocol DN trained to the p… | 3 completed | 0.8677 ± 0.0013 | -0.0154 (p < 0.001) | – | 200 | 3h45m |

E003 differs from the baseline E002/E003 in `train.max_epochs` (`200` instead of `1000`), `train.early_stopping.min_epochs` (`200` instead of `0`), `train.early_stopping.rule` (`None` instead of `pylearn2_2014`), `train.early_stopping.max_stop_signals` (`None` instead of `200`), `train.init_from` (`None` instead of `runs/baldi2014-dn-all-200/e5ba49205…`), `train.ema_windows_epochs` (`None` instead of `[1, 5, 20]`), and `train.ema_every_steps` (`None` instead of `16`).

![Final model: val_auc by epoch](figures/final-auc-curves.png)

Final model: `val_auc` by epoch. Mean over seeds (line) and ±1 standard deviation (band, where two or more seeds exist); lighter segments are epochs that not every seed reached. [PDF](figures/final-auc-curves.pdf)

![Final model: comparison of configurations](figures/final-comparison.png)

Final model: `val_auc` by configuration. Each small dot is one seed; the large dot and whisker show the mean ± 1 standard deviation over seeds; the dashed line marks the baseline mean (grey). [PDF](figures/final-comparison.pdf)

The table is also available as [CSV](tables/final.csv), [Markdown](tables/final.md) and [LaTeX](tables/final.tex).
<!-- labmind:end results -->

Both continuations stopped by the authors' 2014 rule, on their 200th stop signal, at epochs 893 (seed 1) and 885
(seed 2); the 1000-epoch cap was not reached. The generated table above ranks each configuration by its
validation-selected best epoch, which for the control is epoch 181 or 195 (mean 0.8673), not the protocol
checkpoint at epoch 200, and its Welch line (+0.0159, p = 0.061) compares those selected epochs without pairing.
The pre-registered comparison uses the final weights of both arms, paired by seed (Table 3).

Table 3. Validation AUC at the protocol checkpoint (final weights), E002 against its control. Intervals are 95%
DeLong intervals; gains are paired DeLong differences against the same seed's epoch-200 checkpoint.

| seed | control: epoch 200 (E001) | E002: stop epoch | E002: val AUC | paired gain |
| :-- | --: | --: | :-- | :-- |
| 1 | 0.8631 | 893 | 0.8807 [0.8798, 0.8816] | +0.0176 ± 0.0002 (z = 76) |
| 2 | 0.8669 | 885 | 0.8857 [0.8848, 0.8866] | +0.0189 ± 0.0002 (z = 79) |
| mean ± SD | 0.8650 ± 0.0027 | | 0.8832 ± 0.0035 | +0.0182 ± 0.0009 |

By E002's pre-registered rule (two-seed mean validation AUC of at least 0.881 at the protocol checkpoint), the
outcome is "reproduced on validation", which is the criterion for going to the final model and not a
reproduction of Table 1. The mean of 0.8832 meets the threshold by its point estimate only: seed 1 alone (0.8807)
falls below it, and two seeds cannot place the mean above 0.881 (one-sample t = 0.89, one-sided p = 0.27). The
gain itself is large and consistent: continuing the same runs from epoch 200 under the 2014 rule raised
validation AUC by +0.0176 and +0.0189 over the same seeds' epoch-200 checkpoints, a mean of +0.0182 with an SD of
0.0009 (paired t = 29.2, df = 1, p = 0.022; 95% CI +0.0103 to +0.0262), at 4.4 times the epochs. It is 3.4 times
the 0.0054 that separated "partial" from "no effect". On validation the two-seed mean lies 0.0018 below the
published test AUC of 0.885 ± 0.002 (SD over five initializations). That is a proxy, not evidence of a match: it
compares validation with test and two seeds with five, and the difference is smaller than its own uncertainty of
about 0.003 (Welch df = 1.27, p = 0.61). In E001 the test AUC exceeded the validation AUC by 0.0003 to 0.0006 at
epochs 67 to 200. Whether the test AUC matches Table 1 is for the final model's pre-registered evaluation
(section 5).

![Validation AUC, effective step, EMA minus live weights and loss gap over the continuation](figures/e002-annealing-curves.png)

Figure 4. The anneal, runs `baldi2014-dn-all-published/21642f2c1e-s1` and `-s2` joined to their E001 epochs
1–200. (a) Validation AUC of the live weights per epoch, with the first MonitorBased trigger (triangles), the
epoch where pylearn2 from April 2015 on would stop (squares) and the 2014-rule stop (circles); the dashed line is
E002's threshold. (b) Effective step lr/(1 − μ), with the learning rate at its 10⁻⁶ floor from epoch 541.
(c) Validation AUC of the 1- and 20-epoch weight EMAs minus that of the live weights, log scale. (d) Validation
loss minus the running training loss of the same epoch. Validation data only.
[PDF](figures/e002-annealing-curves.pdf)

The gain tracked the step's decline (Figure 4a, b). Half of it came by epochs 270 and 265, 90% by epochs 382 and
384, and 99% by epochs 547 and 558, when the learning rate reached its floor; the 352 and 344 epochs spent at the
floor added only +0.0002. By epoch 300 the gain was already +0.0122 and +0.0135, two to five times the noise-only
extrapolations of section 1 (+0.004 to +0.010), which modelled the step falling at fixed training time and were
registered as not bounding it. Part of the epoch-200 shortfall was iterate noise: a 1-epoch weight EMA was
+0.0062 and +0.0070 above the live weights at epochs 201–205, about a third of the eventual gain, and the gap fell
as the step annealed (+0.0010 and +0.0012 at epochs 351–400) and stayed flat at about +0.00005 once the step
stopped falling (Figure 4c). The rest needed the step itself to fall. Over epochs 201–541 the step shrinks by a
constant factor per epoch, so the decay of the EMA gap cannot separate a dependence on the step from one on
time; the plateau of both the gap and the AUC at the floor is what ties them to the step, and E002 has no
constant-step or cooldown arm that would decide whether the extra epochs also contributed. The models did not
overfit: at fixed weights over the whole training split the gap between validation and training loss grew from
0.0013 and 0.0021 at epoch 200 to 0.0049 and 0.0068 at the stop, while the validation loss fell by 0.028 and
0.032 and reached its minimum at epochs 871 and 875. Figure 4d shows the same widening against the running
training loss.

![Cumulative stop signals and the difference between seeds](figures/e002-stopping-and-seed-spread.png)

Figure 5. (a) Cumulative MonitorBased stop signals, replayed from epoch 1 on the logged validation objective; the
2014 rule stops on the 200th. (b) Validation AUC of seed 2 minus seed 1 per epoch (line) and at the 25-epoch
snapshots and the stop (paired DeLong, 95% intervals). [PDF](figures/e002-stopping-and-seed-spread.pdf)

The stopping epoch is set by noise at the floor, not by convergence (Figure 5a). While the step annealed, the
validation objective set a new best every four to five epochs, and epochs 201–541 added only 22 and 29 stop
signals. At the floor the objective drifts down by 1.3 × 10⁻⁵ per 10 epochs with an epoch-to-epoch scatter of
6.2 × 10⁻⁵ and 6.7 × 10⁻⁵ (SD), against a new-best threshold of 4.4 × 10⁻⁶; new bests then come only from dips
in the scatter, and the remaining 148 and 129 signals accrued at 0.42 and 0.38 per epoch. Under the pylearn2 of
April 2015 and later, the released script would have stopped at epochs 345 and 339 with a mean validation AUC of 0.8797;
the further epochs of the 2014 rule added +0.0032 and +0.0039. The difference between the seeds (Figure 5b) grew
from +0.0038 at epoch 200 to +0.0050 ± 0.0002 at the stop and held between +0.0047 and +0.0053 at every snapshot
from epoch 300 on, in both EMAs as well: it is a stable difference between two solutions, not a fluctuation of
the final iterate. Against the published SD of 0.002, our two-seed SD of 0.0035 is not distinguishable (F(1, 4)
one-sided p = 0.15; 95% CI of our SD 0.0016 to 0.11).

![AUC within deciles of m_wwbb and per-decile gains for 13 inputs](figures/e002-error-by-region.png)

Figure 6. Where the gain came from, on validation data. (a) AUC within deciles of m_wwbb at epoch 200 (open
markers, dashed) and at the 2014-rule stop (filled markers). (b) AUC gain from epoch 200 to the stop within each
decile of the 13 continuous inputs, one dot per seed and decile; dashed lines mark the whole-split gains.
[PDF](figures/e002-error-by-region.pdf)

![Signal-efficiency gain by background efficiency and calibration](figures/e002-score-region-and-calibration.png)

Figure 7. (a) Gain in signal efficiency from epoch 200 to the stop at each background efficiency. (b)
Calibration: predicted minus observed signal fraction in 20 equal-count bins of the predicted probability, at
epoch 200 (dashed) and at the stop (solid), with the expected calibration error (ECE). Validation data.
[PDF](figures/e002-score-region-and-calibration.pdf)

The whole profile moved up (Figure 6). The AUC gain is positive in all 130 deciles of the 13 continuous inputs
for both seeds (+0.0129 to +0.0257 and +0.0134 to +0.0298; medians +0.0177 and +0.0190, against whole-split gains
of +0.0176 and +0.0189), and it is larger where the control was weaker (correlation of bin gain with the
control's bin AUC −0.82 and −0.75). The hardest regions are unchanged: the lowest deciles of m_wwbb (0.809 and
0.817), m_wbb (0.811 and 0.819) and m_bb (0.814 and 0.819), and events with no b-tag (0.821 and 0.826). Since
every reference here comes from our own implementation, the slicing cannot locate a difference from the
published models. In the score (Figure 7a), 61–64% of the AUC gain lies at background efficiencies of 0.01 to
0.3; signal efficiency at a background efficiency of 0.01 rose from 0.2345 and 0.2383 to 0.2669 and 0.2793. The
opposite calibration offsets of epoch 200 disappeared (Figure 7b; ECE 0.0125 and 0.0186 before, 0.0036 and 0.0048
after), and the two-seed ensemble now gains only +0.0006 over seed 2, against +0.0036 at epoch 200. Both changes
are consistent with the account above but not specific to it, since any global improvement would produce them.

The rigor review accepted the decision and the gain with caveats: two seeds, below the three the guide asks
for; the threshold met by the mean's point estimate only; 4.4 times the epochs of E001 (13.8 h per seed with the
two seeds in parallel, at a sustained 1.37 times the throughput of one process); the comparison with Table 1 a
validation proxy only. It rejected a first reading of the mechanism ("mostly iterate noise", with the EMA gap's
slope against the step as evidence); the account above replaces it. It verified the pre-registration (the
decision rule was committed before the runs started), the equivalence of each continuation with an uninterrupted
run of its seed (the epoch-200 checkpoint of each continuation equals E001's final checkpoint in weights,
momentum buffers and random state, and no setting that affects training changed), and that no test data were
read.

## 5. Best fix and final model
Training to the published length under the authors' 2014 stopping rule is the only fix tested and the only one
that passed its rule; it is the published protocol rather than a change to it, so the final configuration is
`configs/baldi2014/dn_all_published.yaml` itself, with no other fix combined. The final experiment, E003, was
registered on 2026-12-11 (commit f19504a) before any of its new runs and before any test evaluation of this
protocol. It has five seeds, as Table 1 has five initializations. Seeds 1 and 2 are E002's runs; seeds 3 to 5 were
trained the same way (epochs 1–200 with `configs/baldi2014/dn_all_200.yaml`, then the continuation under the 2014
rule), so all five share one configuration (`baldi2014-dn-all-published/21642f2c1e-s1` to `-s5`) at full fidelity
on the paper's split. Seeds 1 and 2 trained their first 200 epochs at commit b9f1fdf, before E002's code was added,
and seeds 3 to 5 at f19504a, whose training code is that of E002's continuations (74ec760). Trained on the same
synthetic data with the `dn_all_200` settings, the two commits give bit-identical weights, checkpoints and
validation records (`analysis/e003_codepath_check.py`), so the five runs share one training path. Queue q005
trained the three new seeds in 30.5 h (seeds 3 and 4 in parallel, then seed 5), 35.5 h of wall clock with an idle
gap of 5.0 h.

The registered test evaluation scores the final weights of the five runs on the test split once, after all five
have finished and whatever the validation outcome. The protocol reproduces Table 1 if the five-seed mean test AUC
lies within 0.004 of 0.885. The comparison is reported with Welch's t, its degrees of freedom, p and the 95%
confidence interval of the difference; "consistent with the published result" requires the tolerance and p ≥ 0.05,
and "equivalent within ±0.004" requires the 90% confidence interval inside ±0.004. Seeds 3 to 5 alone are scored
against the same tolerance, since seeds 1 and 2 decided that this experiment would run, and the five-seed spread
is compared with the published SD by a one-sided F(4, 4) test, as a description. On validation the same five runs
re-measure the gain of section 4 against each seed's own epoch-200 checkpoint; the fix helps if the mean gain
exceeds 0.0054 with paired p < 0.05. No EMA, `post2015` or epoch-200 checkpoint of seeds 3 to 5 is scored on the
test split. The readout was written as code before the test look (`analysis/e003_test_readout.py`, tested on
synthetic numbers only) and, at the rigor review's request, committed with the validation analysis (2d3b217)
before the evaluation; the evaluation ran 5 s later, once, and the test ledger records one access per run.

![Five final runs: validation AUC, deviation from the five-seed mean, stop signals and protocol values](figures/e003-five-seed-curves.png)

Figure 8. The five final runs, epochs 1–200 of `baldi2014-dn-all-200/e5ba492053-s1` to `-s5` joined to their
continuations `baldi2014-dn-all-published/21642f2c1e-s1` to `-s5`. (a) Validation AUC of the live weights per
epoch, with the first MonitorBased trigger (triangles), the post-April-2015 stop (squares) and the 2014-rule stop
(circles). (b) Each seed's validation AUC minus the five-seed mean, over the 843 epochs that all five reached.
(c) Cumulative MonitorBased stop signals; the 2014 rule stops on the 200th. (d) Validation AUC at epoch 200 (open)
and at the 2014-rule stop (filled) with 95% DeLong intervals; the line and band are the five-seed mean ± SD at the
stop. Validation data only. [PDF](figures/e003-five-seed-curves.pdf)

On validation the rule is met (Figure 8). The five continuations stopped by the 2014 rule at epochs 893, 885, 869,
843 and 884, none at the 1000-epoch cap, with a validation AUC of 0.8831 ± 0.0018 at the stop. Each seed gained over
its own epoch-200 checkpoint, by +0.0153 to +0.0189 (paired DeLong z = 71 to 80); the mean gain is +0.0177 ± 0.0014
(paired t = 27.7, df = 4, p = 1.0 × 10⁻⁵; 95% CI +0.0159 to +0.0195), 3.3 times the threshold, and seeds 3 to 5
alone gained +0.0173 ± 0.0018, close to E002's +0.0182. The account of section 4 holds on every readout of the
mechanism. Half of the gain came by epochs 265–283 and 99% by epochs 537–580; the 302–352 epochs at the
learning-rate floor added +0.00014 to +0.00021. A 1-epoch weight EMA recovered 35–47% of the eventual gain at
epochs 201–205, and noise at the floor set the stop epoch: there the criterion signalled stop on 38–51% of epochs.
Calibration improved in every seed; the five-seed mean expected calibration error fell from 0.0234 at epoch 200 to
0.0034 at the stop.

![Where the five final models gain and fail, and their calibration](figures/e003-five-seed-regions.png)

Figure 9. Where the five final models gain and fail, on validation data. (a) AUC gain within each decile of the 13
continuous inputs, stop minus epoch 200, one dot per decile and seed; dashed lines are each seed's whole-split
gain. (b) Within-bin AUC at the stop minus the five-seed mean of that bin, for the 130 deciles and 3 b-tag bins of
each seed; black bars mark the whole-split difference. (c) Mean predicted probability minus the observed signal
fraction in 20 equal-count score bins at the stop, with each seed's expected calibration error (ECE) at the stop
and, in parentheses, at epoch 200. [PDF](figures/e003-five-seed-regions.pdf)

Where the model fails did not change (Figure 9). Every seed gained in all 130 input deciles, and the lowest
within-bin AUC is still in the lowest deciles of m_wwbb (0.8119), m_wbb (0.8138) and m_bb (0.8162) and in events
with no b-tagged jet (0.8222; five-seed means). The seeds differ in a fixed way. Seeds 1 and 2 sit at the two ends
of the five, below and above seeds 3 to 5 in all 130 deciles (standardized deviations −1.32 and +1.50; neither is
an outlier by Grubbs' test at n = 5), and from about epoch 400 each seed's deviation from the five-seed mean is
constant to within 0.00003. The rigor review accepted the validation part with caveats, which concerned wording,
and ruled out the code split described above.

Table 4. Test AUC of the final model in the registered evaluation: final weights at each seed's 2014-rule stop,
runs `baldi2014-dn-all-published/21642f2c1e-s1` to `-s5`, one access per run. Intervals are 95% DeLong intervals.

| seed | stop epoch | test AUC | val AUC | test − val |
| :-- | --: | :-- | --: | --: |
| 1 | 893 | 0.8810 [0.8801, 0.8819] | 0.8807 | +0.0003 |
| 2 | 885 | 0.8864 [0.8855, 0.8873] | 0.8857 | +0.0006 |
| 3 | 869 | 0.8835 [0.8826, 0.8844] | 0.8828 | +0.0006 |
| 4 | 843 | 0.8837 [0.8828, 0.8846] | 0.8830 | +0.0007 |
| 5 | 884 | 0.8836 [0.8827, 0.8845] | 0.8831 | +0.0005 |
| mean ± SD | | 0.8836 ± 0.0019 | 0.8831 ± 0.0018 | +0.0005 ± 0.0002 |

By the registered rule the outcome is Reproduced, and I001 is resolved. The paper-protocol DN/complete, trained to
the published length under the authors' 2014 stopping rule (843–893 epochs; the authors' README states about
1000), reaches a five-seed mean test AUC of 0.8836 ± 0.0019 (SD over seeds; Table 4). That is 0.0014 below Table
1's 0.885 ± 0.002 over five initializations [@Baldi2014Searching] and within the pre-registered tolerance of 0.004.
It is consistent with the published result (Welch t = −1.12, df = 7.98, p = 0.29, n = 5 against n = 5; difference
−0.0014, 95% CI [−0.0042, +0.0015]; the published SD is given to one significant figure) and equivalent within
±0.004 (90% CI [−0.00369, +0.00091]; Figure 10b). The equivalence margin is narrow: the lower bound lies 0.0003
inside −0.004, and would reach it if the published SD were 0.0025 instead of 0.002 (the threshold is 0.00246) or if
the go/no-go selection bias disclosed below were 0.0003 or more (`analysis/e003_test_sensitivity.py`). The decision
itself does not depend on these inputs: with the published SD anywhere from 0.0015 to 0.0025, all of which round to
0.002, Welch's p stays between 0.24 and 0.35. Consistency is not a match, since the 95% interval includes shortfalls
as large as 0.0042.

![Test AUC per seed against Table 1, and the registered comparison](figures/e003-test-result.png)

Figure 10. The registered test result. (a) Test AUC per seed with 95% DeLong intervals: the final weights at the
2014-rule stop (filled; E003) and, for seeds 1 and 2, the epoch-200 weights of the same seeds (open; E001's
registered evaluation, a descriptive before-and-after for two seeds). The solid line and band are Table 1's 0.885
± 0.002 (SD), the dashed lines the pre-registered tolerance 0.881–0.889 and the dotted line the five-seed mean.
(b) Five-seed mean test AUC minus 0.885 with Welch's 95% (thin) and 90% (thick) intervals against 0.885 ± 0.002
(n = 5): the registered comparison, whose 90% interval is [−0.00369, +0.00091], and, as a description, seeds 3 to 5
alone. Dashed lines mark ±0.004. [PDF](figures/e003-test-result.pdf)

The result is within tolerance with all five seeds and with seeds 3 to 5 alone (0.8836 ± 0.0001), the three seeds
run after the decision that started E003. Their Welch comparison (t = −1.60, df = 4.04, p = 0.18) is descriptive,
and no consistency or equivalence claim is made for them. Seeds 3 to 5 lie within 0.00021 of each other on test,
while seeds 1 (0.8810) and 2 (0.8864) set the five-seed SD, in the same order as on validation. The seed spread, a
test SD of 0.0019 (95% CI 0.0011 to 0.0055) against the published 0.002, is not distinguishable with 5 seeds
(F(4, 4) = 0.91, one-sided p = 0.54; the registered power of this test is about 0.25). Each seed's test AUC exceeds
its validation AUC by 0.0003 to 0.0007, as in E001 (0.0003 to 0.0006).

Training to the published length closes I001's shortfall to within the pre-registered tolerance. On test, the
shortfall against 0.885 went from −0.0196 (seeds 1 and 2 at epoch 200, E001) to −0.0014 (seeds 1 to 5 at the stop).
For seeds 1 and 2 both registered evaluations exist: 0.8634 and 0.8675 at epoch 200, 0.8810 and 0.8864 at the stop,
differences of +0.0176 and +0.0189 that equal their validation gains to within 0.00002 (Figure 10a). This is a
descriptive subtraction of stored values for two seeds, with no test statistic; as registered, seeds 3 to 5 were
not scored on the test split at epoch 200. Because the learning rate decays with every step, the longer run also
brings the step to its floor near epoch 541, and this design does not separate the step's fall from the extra
epochs (section 6).

E003's registration lists what is disclosed with the result. Its text, verbatim:

> - Test history: E001 evaluated seeds 1-2's epoch-200 and first-trigger weights on the test split (4 ledger
>   entries, 2026-12-10). The protocol changed to `dn_all_published` after that look; the reason is the protocol
>   itself (README l.10 and the pylearn2 source, card Ambiguities 2), and every selection used validation only.
>   This evaluation adds 5 entries (9 in all).
> - Go/no-go conditioning: this experiment exists because seeds 1-2 passed 0.881 on validation, and test tracks
>   validation closely, so the expected five-seed test mean is biased upward by about +0.0001 to +0.0006 if the
>   true mean is 0.882-0.885 (up to +0.0011 at 0.880) (rigor review); the sensitivity readout addresses it.
> - With any Table 1 claim: 279,901 parameters as in the paper; single networks, no ensembling and no EMA in the
>   primary result; 885-893 epochs in E002 against the README's ~1000 (at the lr floor val AUC rose about
>   +0.00005 per 100 epochs); MPS float32, while the paper does not state its precision; and the protocol
>   differences that remain: precision, the unknown data file of the published runs, the published runs not
>   being the released scripts unchanged (card Ambiguities 8-10), and the 2014 rule against the README's "full
>   1000 epochs".

Facts that came after the registration are given here as updates. On precision, the quoted text needs one
note: the paper indeed names no numerical precision, but the card entries the quote cites (Ambiguities 8 to 10) did
not record that when it was registered; the card now does, together with the released loader, which reads the data
as float32 while no released file sets Theano's floatX (Ambiguities 9). The five continuations stopped at epochs
843–893, against the 885–893 the registered text names for E002. With the five-seed validation SD of 0.0018 instead
of E002's 0.0035, the same selection model gives an upward bias of +0.0007 at a true mean of 0.880, +0.0004 at
0.881, +0.0002 at 0.882 and at most +0.0001 at 0.883 to 0.885 (`analysis/e003_conditioning_bias.py`, computed from
validation data only); no correction is applied, and seeds 3 to 5, which the go decision did not select, average
within 0.0001 of the five-seed mean. Two of E001's four test accesses scored the exact epoch-200 weights from which
seeds 1 and 2 continue, which the comparison above reuses, and I001 was opened after that look. Welch's standard
error covers the spread between seeds only: all five runs are scored on the same 500,000 test events, whose
sampling error (a 95% DeLong half-width of 0.0009 per run) does not average out over seeds.

The final model's checkpoints are the final weights at each seed's 2014-rule stop,
`runs/baldi2014-dn-all-published/21642f2c1e-s1/checkpoints/last.pt` to `-s5` (279,901 parameters each; single
networks, with no ensemble or EMA in the result). The generated table of section 4 (Final model) lists these five
runs as "E002/E003" and, as a separate row "E003", the epoch-200 stage runs of seeds 3 to 5, which E003 records as
the sources of its continuations; that row is the control at its validation-selected epochs (164–195), not a
second final configuration.

## 6. Discussion and limitations
The 200-epoch runs fell short because they stopped while the step was still large. At epoch 200 the protocol's
effective step lr/(1 − μ) is 0.092; the per-step exponential decay brings the learning rate to its 10⁻⁶ floor at
epoch 541, where the effective step is 10⁻⁴. As the step fell, the noise of the iterate around its trajectory
shrank: a 1-epoch weight EMA was 0.0062 to 0.0075 above the live weights at epochs 201–205, 35–47% of each seed's
eventual gain, and only 0.00005 to 0.00007 above them at the floor. The rest of the gain needed the step itself to
fall. The longer training did not overfit: at fixed weights the gap between validation and training loss grew from
0.0013–0.0021 at epoch 200 to 0.0049–0.0068 at the stop, while the validation loss fell by 0.027 to 0.033 and
reached its minimum 10 to 22 epochs before each stop. Because the learning rate decays with every update, a longer
run also has a smaller step, so this design confounds the step's fall with the extra epochs. The cooldown of
Table 2, a decay of the learning rate to zero over 20 to 50 epochs from epoch 200, would separate the two at 0.3 to
0.7 h per seed.

In this protocol, training longer helps while the schedule still has step to lose: the 302 to 352 epochs spent at
the floor added only +0.00014 to +0.00021, and for work that keeps this schedule without reproducing the paper, a
budget of about 600 epochs keeps 99% of the gain. The size of the gain also depends on the problem: on the DLRM
recommendation model (Criteo data, Adam), a flat learning rate after warm-up and a linear decay tie (20.95 ± 0.006
against 20.94 ± 0.006, mean ± standard error, lower is better; the paper's text calls this metric test accuracy),
while on CIFAR-10 (Wide ResNet 16-8, SGD with momentum) the same two schedules give test errors of 8.04 ± 0.13% and
4.35 ± 0.05% ([@Defazio2023Optimal], Table `tab:classical`). For a reproduction, the training length depends on the
library version that ran the published experiments: from April 2015 on, pylearn2 would have stopped the released
script at epochs 337 to 448 in these runs, at a five-seed validation AUC of 0.8806 ± 0.0020, 0.0025 below the 2014
rule.

The largest threat to the reproduction claim is the size of the comparison's uncertainty against its margin. The 95%
interval of the difference from Table 1, −0.0042 to +0.0015, includes shortfalls as large as 0.004, and the
equivalence statement rests on a margin of 0.0003 that depends on the second significant figure of the published SD.
Half of the uncertainty is the published value's own: the comparison's standard error of 0.00123 combines 0.00085
from our five seeds with 0.00089 from Table 1's 0.002 over five initializations, so even infinitely many seeds of
ours would leave 0.00089 (`analysis/e003_test_sensitivity.py`). All five runs are also scored on the same 500,000
test events, whose sampling error does not average out over seeds. A residual shortfall of up to about 0.004 could
therefore come from the protocol differences that remain, none of them measured here: the precision of the training
arithmetic (float32 on MPS here, unknown for the published runs), the unknown data file of the published runs, and
the published runs not being the released scripts unchanged (paper card `arxiv:1402.4735`, Ambiguities 8 and 9). The
published per-initialization AUCs, or the published models scored on this test split, would remove most of this
uncertainty; short of them, a float64 run of the protocol would test the arithmetic precision. The test split itself
was read once before the protocol changed (E001; section 5), and every later choice used validation data.

Three questions remain open. The cooldown above would say how much of the +0.0177 comes from the size of the step
and how much from the number of updates. Five seeds cannot tell a normal seed distribution with an SD of 0.0019 from
a tight core with spread-out tails: seeds 3 to 5 agree to within 0.00021 on test, while seeds 1 and 2 lie 0.0026
below and 0.0028 above them. The paper's highest-AUC network, the 6-layer DN at a test AUC of 0.893 (Suppl. Table 3)
[@Baldi2014Searching], has not been trained under the 2014 rule; it is the reference for the project's next
objective.

## 7. What changed in memory
After E002 (2026-12-11), the issue I001-dn-complete-below-table-1 moved from `investigating` to `mitigated`: its
Diagnosis records training length as supported on validation (two seeds), with the effect, the mechanism as the
rigor review allows it, and the residual of 0.0018 against the published value as a validation proxy; its
Resolution states that it is resolved only if the final model's five-seed test evaluation lies within 0.004 of
0.885, and its target now names that five-seed evaluation instead of a two-seed one. Of its candidate fixes,
training to the published length is marked effective and becomes the protocol
(`configs/baldi2014/dn_all_published.yaml`); weight averaging is marked tested as a diagnostic, with no value as a
separate model once the step has annealed; the cooldown is kept as the probe that would separate the step's fall
from the extra epochs. Experiment E002 is completed with result `supported`, its analysis carrying the review's
wording.

A new troubleshooting lesson, `reproduction-stopped-before-lr-anneal-falls-short` (supported), records the
symptom, the misread stopping rule, the fix and the evidence. The lesson
`late-checkpoint-weight-average-probes-sgd-noise-floor` moved from hypothesis to supported, with its scope narrowed
to the tested setting. `patience-10-early-stopping-fires-on-validation-noise` and
`deferred-early-stopping-countdown-stops-at-min-epochs` gained E002's evidence (the criterion also signals on noise
at the learning-rate floor; a replay of a logged curve bounds only a stop that lies beyond it), and
`batch-100-sgd-is-overhead-bound-on-apple-m5` records the sustained 1.37-fold throughput of two parallel
processes. The technique note `annealing-or-iterate-averaging-for-a-noisy-final-sgd-iterate` moved from untested
to helps. The paper cards `arxiv:1402.4735`, `arxiv:2310.07831`, `arxiv:2405.18392`, `arxiv:1803.05407` and
`arxiv:2411.18704` record E002's results under Ideas to test. In the agenda, the current best is now
`baldi2014-dn-all-published` (validation only), and the next step is the final model of section 5.

After E003 (2026-12-12), I001 moved to `resolved` with phase `done`: its Resolution gives the registered result in
the rigor review's wording, its Diagnosis records cause 1 as confirmed on test and the cause-3 candidates as not
pursued, and the cooldown stays listed as the open mechanism probe. E003 is completed with result `supported`; its
Analysis holds the validation part, the test readout verbatim, the post-hoc sensitivity and the caveats that travel
with the result. The lesson `reproduction-stopped-before-lr-anneal-falls-short` moved from supported to validated,
with its scope narrowed to this protocol and its title and lead scoped to it; it is not promoted to global memory.
`batch-100-sgd-is-overhead-bound-on-apple-m5` records the 1.31- to 1.40-fold aggregate throughput of two parallel
runs, and `patience-10-early-stopping-fires-on-validation-noise` the five seeds' first triggers (epochs 62–92) and
signal rates at the floor. The technique note `annealing-or-iterate-averaging-for-a-noisy-final-sgd-iterate`
(helps) and the paper card `arxiv:1402.4735` record E003's results. In the agenda, objective 1 is met, the current
best is the final model with its test value, no issue is open, and the 6-layer DN under the 2014 rule leads Next up.

## Reproducibility
<!-- labmind:begin provenance -->
Each run directory (`runs/<run id>/`, kept out of git) holds the run's exact config (`config.yaml`), its environment record (`meta.json`), its metrics and its checkpoints; `memory/experiments/runs.jsonl` keeps one compact record per run in git.

### Runs

| Run | Seed | State | Epochs | Training time | Code (git) | Device |
| :-- | --: | :-- | --: | --: | :-- | :-- |
| `baldi2014-dn-all-200/e5ba492053-s1` | 1 | completed | 200 | 2h45m | `b9f1fdf80e` | mps |
| `baldi2014-dn-all-200/e5ba492053-s2` | 2 | completed | 200 | 2h44m | `b9f1fdf80e` with uncommitted changes | mps |
| `baldi2014-dn-all-published/21642f2c1e-s1` | 1 | completed | 893 | 13h53m | `74ec760d7b` | mps |
| `baldi2014-dn-all-published/21642f2c1e-s2` | 2 | completed | 885 | 13h46m | `74ec760d7b` | mps |
| `baldi2014-dn-all-published/21642f2c1e-s3` | 3 | completed | 869 | 13h37m | `f19504abb7` with uncommitted changes | mps |
| `baldi2014-dn-all-published/21642f2c1e-s4` | 4 | completed | 843 | 13h14m | `f19504abb7` with uncommitted changes | mps |
| `baldi2014-dn-all-published/21642f2c1e-s5` | 5 | completed | 884 | 9h48m | `f19504abb7` with uncommitted changes | mps |
| `baldi2014-dn-all-200/e5ba492053-s3` | 3 | completed | 200 | 4h15m | `f19504abb7` | mps |
| `baldi2014-dn-all-200/e5ba492053-s4` | 4 | completed | 200 | 4h15m | `f19504abb7` | mps |
| `baldi2014-dn-all-200/e5ba492053-s5` | 5 | completed | 200 | 2h46m | `f19504abb7` with uncommitted changes | mps |

### Configurations

| Config hash | Config file | Overrides |
| :-- | :-- | :-- |
| `e5ba492053` | `configs/baldi2014/dn_all_200.yaml` | none |
| `21642f2c1e` | `configs/baldi2014/dn_all_published.yaml` | `train.init_from=runs/baldi2014-dn-all-200/e5ba492053-s{seed}` |

### Re-running the experiments

Run ids are functions of config and seed, so in a clone at the recorded commit these commands re-create the runs; finished runs are skipped.

```
labmind queue run queue/q004-i001-published-length.yaml
labmind queue run queue/q005-i001-final-model.yaml
labmind queue run queue/q003-reproduce-dn-all.yaml
```

### Software and hardware

Software: Python 3.14.3, numpy 2.4.4, pandas 3.0.2, pyyaml 6.0.3, scikit-learn 1.8.0, scipy 1.17.1, torch 2.11.0 (10 runs). Hardware: Apple M5, Apple GPU (MPS) (10 runs). 5 runs started from a working tree with uncommitted changes; each of those run directories holds the exact diff as `code.diff`.

### Test-set evaluations

These runs account for 9 of the project's 9 test-set evaluations, recorded in `memory/experiments/test_ledger.jsonl`:

| When (UTC) | Run | Split | Reason | Metrics |
| :-- | :-- | :-- | :-- | :-- |
| 2026-12-10 13:23 | `baldi2014-dn-all-200/e5ba492053-s1` | test | E001: reproduction of Table 1 DN/complete | auc 0.8634, discovery_z 5.7025 |
| 2026-12-10 13:23 | `baldi2014-dn-all-200/e5ba492053-s2` | test | E001: reproduction of Table 1 DN/complete | auc 0.8675, discovery_z 5.8066 |
| 2026-12-10 13:23 | `baldi2014-dn-all-200/e5ba492053-s1` | test | E001: reproduction of Table 1 DN/complete | auc 0.8549, discovery_z 5.4420 |
| 2026-12-10 13:23 | `baldi2014-dn-all-200/e5ba492053-s2` | test | E001: reproduction of Table 1 DN/complete | auc 0.8578, discovery_z 5.4478 |
| 2026-12-13 03:14 | `baldi2014-dn-all-published/21642f2c1e-s1` | test | E003 (I001 final model): pre-registered 5-seed test evaluat… | auc 0.8810, discovery_z 6.4617 |
| 2026-12-13 03:14 | `baldi2014-dn-all-published/21642f2c1e-s2` | test | E003 (I001 final model): pre-registered 5-seed test evaluat… | auc 0.8864, discovery_z 6.6298 |
| 2026-12-13 03:14 | `baldi2014-dn-all-published/21642f2c1e-s3` | test | E003 (I001 final model): pre-registered 5-seed test evaluat… | auc 0.8835, discovery_z 6.4851 |
| 2026-12-13 03:14 | `baldi2014-dn-all-published/21642f2c1e-s4` | test | E003 (I001 final model): pre-registered 5-seed test evaluat… | auc 0.8837, discovery_z 6.5323 |
| 2026-12-13 03:14 | `baldi2014-dn-all-published/21642f2c1e-s5` | test | E003 (I001 final model): pre-registered 5-seed test evaluat… | auc 0.8836, discovery_z 6.4852 |
<!-- labmind:end provenance -->

In the runs table, "with uncommitted changes" marks runs started while labmind's run index
(`memory/experiments/runs.jsonl`) held uncommitted records; no code or configuration file was modified
(`meta.json`, `env.git.modified`). The `discovery_z` values in the test-set table use this project's definition of
the discovery significance, which is not comparable with the paper's σ values: the paper's definition has not been
reconstructed (agenda, Open questions 2).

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

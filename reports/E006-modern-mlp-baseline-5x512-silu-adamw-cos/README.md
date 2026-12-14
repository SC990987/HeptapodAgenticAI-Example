# Modern MLP baseline: 5x512 SiLU, AdamW, cosine schedule, batch 1024, 40 epochs

<!-- labmind:begin facts -->
This report documents experiment [E006-modern-mlp-baseline-5x512-silu-adamw-cos](../../memory/experiments/E006-modern-mlp-baseline-5x512-silu-adamw-cos.md) (status completed, result refuted, stage screening). Its hypothesis, recorded before the runs: A 5x512 SiLU MLP trained with AdamW (lr 2e-3, weight decay 1e-4), batch 1024 and a cosine schedule over 40 epochs reaches the validation AUC of the 4-layer DN under the 2014 rule (E003, 0.8831 +- 0.0018) in about 20 minutes per seed instead of about 12.6 hours.

The primary metric is `val_auc` (higher is better), and models are selected on validation data only. The runs in this report have been evaluated on the test set 5 times.

The tables, figures, reproducibility record and references are generated from the run records and memory by `labmind writeup E006-modern-mlp-baseline-5x512-silu-adamw-cos` (labmind 0.2.0, 2026-12-14); the rest of the text is kept when they are refreshed.
<!-- labmind:end facts -->

## Summary
A screen of six modern MLP configurations (AdamW, batch 1024, a cosine schedule, SiLU networks of 5 or 8 hidden
layers of 512 or 1024 units; two seeds each) tested whether such a recipe reaches the validation AUC of the
paper-protocol DN on the full HIGGS data in a fraction of its training time. It does not. At the final weights,
the registered readout, the best arm (5x512 at learning rate 4e-3) reaches 0.87117 ± 0.00017 against the DN's
0.88307 ± 0.00178, and the control (lr 2e-3) 0.86448 ± 0.00064. Every arm that trained peaks at 0.8705-0.8724 at
epochs 11-29 and then overfits the training rows, so in this unregularized recipe training longer (120 epochs) or
wider (5x1024 at lr 1e-3) lowers the final AUC by 0.0177 and 0.0187, and both 8x512 runs collapsed to a constant
output. Every comparison rests on two seeds per arm, enough to choose the next experiments but not to make a claim.
The recipe's regularization is the next thing to change (issues I002 and I003).

## 1. Question and hypothesis
The paper-protocol DN of [@Baldi2014Searching] is the paper's "five-layer neural network with 300 hidden units in
each layer" (Results, Deep Learning): four hidden layers of tanh units in our count, as its 279,901 parameters
(Results, Analysis) and the authors' released scripts show. Reproduced under the stopping rule of the authors'
released code as the pylearn2 of 2014 ran it (stop on the 200th epoch with a validation stop signal; E003, with a
cap of 1000 epochs taken from the authors' README that never took effect), it reaches a validation AUC of 0.88307 ±
0.00178 over five seeds but needs 12.6-17.9 active hours per seed on this machine: batch-100 SGD is overhead-bound
on the Apple M5, and its learning rate decays per step over about 540 epochs. The paper's best network, its 6-layer
DN (five hidden layers of 300 in our count), reached a test AUC of 0.893 with the complete feature set
[@Baldi2014Searching, Supplementary Table 3 of the Supplementary Information] and is the target of this line of
work. A modern recipe anneals by construction within its budget: AdamW with decoupled weight decay
[@Loshchilov2017Decoupled], large batches and a cosine schedule. The screen asked whether such a recipe matches the
DN at about 20 minutes per seed, and which direction (learning rate, depth, training length, width) the next batch
should scale.

Each arm's hypothesis and decision rule were registered in its experiment record before the runs (2026-12-13).
E006, the control, predicted that the two-seed mean val AUC reaches the DN: "matches the DN on validation" if it
is at least 0.8813 (E003's mean minus its seed SD), "below the DN" otherwise. E007 predicted that lr 2e-3 lies
within a factor of 2 of the best, refuted if lr 1e-3 or 4e-3 beats it by more than 0.001 with both seeds above
both control seeds. E008 (8 hidden layers), E009 (120 epochs) and E010 (width 1024 at lr 1e-3, against E007's
1e-3 arm) each predicted a gain above 0.002: supported if the mean gain exceeds 0.002 and both seeds exceed both
baseline seeds, refuted if the mean gain is below 0.0005, inconclusive otherwise. E008 was motivated by the
paper's depth series, in which DNs of 3, 4, 5 and 6 layers in the paper's count (2 to 5 hidden layers of 300)
reached test AUCs of 0.850, 0.872, 0.885 and 0.893 with the complete features [@Baldi2014Searching, Supplementary
Table 3]. The metric common to all arms is the val AUC of the final weights at
the end of the cosine schedule (`train.select: final`), with no selection over epochs.

## 2. Method
The data are the 11M events of the UCI HIGGS release with all 28 inputs (21 low-level, 7 high-level), already scaled
in the release and not normalized further. The split is the authors': validation and test sets of 500,000 events
each, as in the paper (Methods; Results, Performance), at the rows their released code (`physics.py`) uses: training
[0, 10M), validation [10M, 10.5M), test [10.5M, 11M). No run in this screen touched the test rows. The control
(E006, `configs/modern/mlp_adamw.yaml`) is an MLP with 5 hidden layers of 512 SiLU units and a logistic output
(1,065,985 parameters, PyTorch's default initialization), trained with binary cross-entropy (BCE) by AdamW with
betas (0.9, 0.999) and weight decay 1e-4 on the weight matrices only, batch 1024 drawn by a per-epoch permutation,
and a learning rate that warms up over one epoch to its peak (2e-3) and follows a cosine to 1e-5 at epoch 40. The
early-stopping monitor never stops a run (`min_epochs` equals `max_epochs`), and the readout is the final weights.
The arms change one setting each: the peak learning rate (1e-3 and 4e-3, E007), the depth (8 hidden layers,
1,853,953 parameters, E008), the schedule length (120 epochs, E009) and the width (5 hidden layers of 1024,
4,229,121 parameters, at lr 1e-3, E010). Each arm ran with seeds 1 and 2 on the Apple M5 GPU (MPS, torch 2.11.0) in
queue q006. The queue shared the GPU with E004, the DN with five hidden layers, so every arm ran at 63-71% of its
solo throughput (median 69%): the active hours below are inflated by about that factor, while the results are not
affected. Differences are tested with Welch's t over seeds and, per seed, with paired DeLong tests on the shared
validation rows; all numbers come from `analysis/q006_rules.py`, `q006_curves.py`, `q006_checkpoints.py` and
`q006_val_slices.py`. The analyses of the peak weights read `eval/val@best.json`, which `python -m higgs.evaluate
--checkpoint best` added to each run after the screen (2026-12-13, 23:20-23:21 CST), on validation only.

## 3. Experiments
The screen has one control and five arms, each differing from its baseline in the config keys named below; two
seeds per arm, full protocol data, and no test evaluation. The generated table lists the control and its DN
baseline; the arms' records are E007-E010.

| Arm | Record | Config | Change from its baseline | Parameters |
| :-- | :-- | :-- | :-- | --: |
| control 5x512, lr 2e-3 | E006 | `configs/modern/mlp_adamw.yaml` | baseline E003 (the DN) | 1,065,985 |
| lr 1e-3 | E007 | `mlp_adamw_lr1e-3.yaml` | `optim.lr` 1e-3 | 1,065,985 |
| lr 4e-3 | E007 | `mlp_adamw_lr4e-3.yaml` | `optim.lr` 4e-3 | 1,065,985 |
| 8x512 | E008 | `mlp_adamw_8x512.yaml` | `model.widths` 8 x 512 | 1,853,953 |
| 120 epochs | E009 | `mlp_adamw_120ep.yaml` | `train.max_epochs` and `min_epochs` 120 | 1,065,985 |
| 5x1024, lr 1e-3 | E010 | `mlp_adamw_5x1024_lr1e-3.yaml` | `model.widths` 5 x 1024; baseline E007's 1e-3 arm | 4,229,121 |

<!-- labmind:begin experiments -->
| Experiment | Title | Stage | Status | Result | Runs | Queue | Hypothesis |
| :-- | :-- | :-- | :-- | :-- | --: | :-- | :-- |
| [E006](../../memory/experiments/E006-modern-mlp-baseline-5x512-silu-adamw-cos.md) | Modern MLP baseline: 5x512 SiLU, AdamW, cosine schedule, ba… | screening | completed | refuted | 2 runs | `queue/q006-modern-screen.yaml` | A 5x512 SiLU MLP trained with AdamW (lr 2e-3, weight decay 1e-4), batch 1024 and a cosine schedule over 40 epochs reaches the validation AUC of the 4-layer DN under the 2014 rule (E003, 0.8831 +- 0.0018) in about 20 min… |
| [E003](../../memory/experiments/E003-final-model-paper-protocol-dn-trained-to.md) (baseline) | Final model: paper-protocol DN trained to the published len… | final | completed | supported | 8 runs | `queue/q005-i001-final-model.yaml` | The paper-protocol DN/complete trained to the published length under the authors' 2014 pylearn2 stopping rule reproduces Table 1: the 5-seed mean test AUC at the protocol checkpoint lies within 0.004 of 0.885 |

Each decision rule is written in the experiment record (linked above), before the runs.
<!-- labmind:end experiments -->

## 4. Results
<!-- labmind:begin results -->
### Screening

The baseline is E003a (Final model: paper-protocol DN trained to the published length, 5 seeds, pre-re…). Each value is the mean ± sample standard deviation over seeds of a run's best `val_auc`, the checkpoint that model selection keeps. Δ is the difference from the baseline mean, with Welch's two-sided p-value where both sides have at least two seeds. `test_auc` comes from the pre-registered evaluations recorded in the test ledger.

| Configuration | Experiment | Runs | val_auc | Δ vs. baseline | test_auc | Epochs | Time per run |
| :-- | :-- | :-- | --: | --: | --: | --: | --: |
| E003a (baseline) | Final model: paper-protocol DN trained to the p… | 5 completed | 0.8831 ± 0.0018 | – | 0.8836 ± 0.0019 (n = 5) | 843–893 | 12h51m |
| E003b | Final model: paper-protocol DN trained to the p… | 3 completed | 0.8677 ± 0.0013 | -0.0154 (p < 0.001) | – | 200 | 3h45m |
| E006 | Modern MLP baseline: 5x512 SiLU, AdamW, cosine… | 2 completed | 0.8711 ± 0.0008 | -0.0120 (p < 0.001) | – | 40 | 27m08s |

The configurations differ in these config keys:

| Configuration | `model.widths` | `model.activation` | `model.init` | `optim.name` | `optim.lr` | `optim.l2_coeff` | `schedule.lr.kind` | `schedule.lr.min_lr` | `schedule.momentum.kind` | `train.batch_size` | `train.max_epochs` | `train.early_stopping.monitor` | `train.early_stopping.min_epochs` | `train.early_stopping.rule` | `train.early_stopping.max_stop_signals` | `train.init_from` | `train.ema_windows_epochs` | `train.ema_every_steps` | `optim.weight_decay` | `optim.betas` | `schedule.lr.warmup_epochs` |
| :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- |
| E003a | `[300, 300, 300, 300]` | `tanh` | `paper` | `sgd` | `0.05` | `1e-05` | `exp_decay_per_step` | `1e-06` | `linear_epochs` | `100` | `1000` | `val_objective` | `0` | `pylearn2_2014` | `200` | `runs/baldi2014-dn-all-200/e5ba49205…` | `[1, 5, 20]` | `16` | `None` | `None` | `None` |
| E003b | `[300, 300, 300, 300]` | `tanh` | `paper` | `sgd` | `0.05` | `1e-05` | `exp_decay_per_step` | `1e-06` | `linear_epochs` | `100` | `200` | `val_objective` | `200` | `None` | `None` | `None` | `None` | `None` | `None` | `None` | `None` |
| E006 | `[512, 512, 512, 512, 512]` | `silu` | `torch` | `adamw` | `0.002` | `0` | `cosine` | `1e-05` | `constant` | `1024` | `40` | `val_loss` | `40` | `None` | `None` | `None` | `None` | `None` | `0.0001` | `[0.9, 0.999]` | `1` |

![Screening: val_auc by epoch](figures/screening-auc-curves.png)

Screening: `val_auc` by epoch. Mean over seeds (line) and ±1 standard deviation (band, where two or more seeds exist); lighter segments are epochs that not every seed reached. [PDF](figures/screening-auc-curves.pdf)

![Screening: comparison of configurations](figures/screening-comparison.png)

Screening: `val_auc` by configuration. Each small dot is one seed; the large dot and whisker show the mean ± 1 standard deviation over seeds; the dashed line marks the baseline mean (grey). [PDF](figures/screening-comparison.pdf)

The table is also available as [CSV](tables/screening.csv), [Markdown](tables/screening.md) and [LaTeX](tables/screening.tex).
<!-- labmind:end results -->

The registered readout is the val AUC of each run's final weights (`eval/val.json`). The generated table and the
two generated figures above compare the control with E003's DN, its first 200 epochs (E003b) and its continuation
to the stop (E003a), and report each run's best epoch (E006: 0.8711 ± 0.0008), a selection the protocol does not
make; the table below holds the registered values (`analysis/q006_rules.py`, which also checks that each file is
the final checkpoint and that its AUC equals the AUC recomputed from the stored scores).

| Arm (record) | Final val AUC, seeds 1 / 2 | Mean ± SD | Difference from baseline, Welch 95% CI | Val BCE, seeds 1 / 2 | Rule outcome |
| :-- | --: | --: | :-- | --: | :-- |
| control 5x512, lr 2e-3 (E006) | 0.86403 / 0.86494 | 0.86448 ± 0.00064 | −0.01859 vs E003, [−0.0210, −0.0162] | 0.4726 / 0.4713 | below the DN (threshold 0.8813) |
| lr 1e-3 (E007) | 0.85966 / 0.85912 | 0.85939 ± 0.00038 | −0.00509 vs control, [−0.0080, −0.0022] | 0.5051 / 0.5067 | does not beat 2e-3 |
| lr 4e-3 (E007) | 0.87129 / 0.87105 | 0.87117 ± 0.00017 | +0.00668 vs control, [+0.0022, +0.0112] | 0.4586 / 0.4547 | beats 2e-3: E007 refuted |
| 8x512 (E008) | 0.50000 / 0.50000 | 0.50000 | −0.36448 vs control | 0.6913 / 0.6913 | refuted (collapsed) |
| 120 epochs (E009) | 0.84723 / 0.84634 | 0.84679 ± 0.00063 | −0.01770 vs control, [−0.0204, −0.0150] | 0.5777 / 0.5917 | refuted |
| 5x1024, lr 1e-3 (E010) | 0.84039 / 0.84109 | 0.84074 ± 0.00050 | −0.01865 vs lr 1e-3, [−0.0207, −0.0166] | 0.6937 / 0.6768 | refuted |
| DN, four hidden layers of 300 (E003) | five seeds | 0.88307 ± 0.00178 | | 0.4259 ± 0.0029 | |

By the registered rules the control is below the DN, by 0.01859, and lr 4e-3 beats lr 2e-3: +0.00668 in the mean
(Welch p = 0.032), +0.00726 ± 0.00031 and +0.00611 ± 0.00030 per seed in paired DeLong tests, with both 4e-3 seeds
above both 2e-3 seeds. E007's hypothesis is therefore refuted and lr 4e-3 is carried forward. Depth, length and
width are refuted as registered, but only the rules' arithmetic is settled. Both 8x512 runs collapsed to a constant
output, so E008 measured the collapse and not the value of depth (issue I003). The 120-epoch and 5x1024 arms lose
because the recipe overfits, which more passes and, at lr 1e-3, more parameters make worse (below); both results
hold only for this unregularized recipe. The 5x512 arms took
0.44-0.48 active hours per seed, 8x512 0.77-0.79 h, 120 epochs 1.46-1.51 h and 5x1024 1.76-1.78 h, against
12.6-17.9 h for the DN.

![Validation AUC and BCE against active hours for every q006 run and the DNs](figures/q006-val-auc-vs-active-hours.png)

Figure 1. Validation AUC (a) and validation BCE (b) after every epoch against active hours since each run's start
(log scale): every q006 run (two seeds per arm, one hue per arm, the control in grey), the five seeds of E003's DN
with four hidden layers (green; their first 200 epochs and the continuation, hours added) and seed 1 of E004's DN
with five hidden layers (dashed), still running when the figure was made (the legend gives its last epoch). Dots
mark the registered readouts (final weights) and E003's stops; the dotted line in (a) is the test AUC of the
paper's 6-layer DN (five hidden layers in our count) with the complete features, 0.893 [@Baldi2014Searching,
Supplementary Table 3]. The q006 runs shared the GPU with E004 at about 69% of their solo speed,
and E004 ran at 31% of its own until q006 ended (lesson `batch-100-sgd-is-overhead-bound-on-apple-m5`), so its
curve steepens on this axis after about 11 hours.

All ten runs that trained reach their best val AUC early, 0.87051-0.87237 at epochs 11-29, within 0.16-0.58 active
hours (the DN first reaches 0.87237 after 3.29-5.61 h), and their val BCE reaches its minimum within six epochs of
that peak (Figure 1; `analysis/q006_curves.py`). From there the val AUC falls to the last epoch. Peak minus final
(paired DeLong, seeds 1 / 2) is +0.0065 / +0.0068 for the control, +0.0127 / +0.0122 at lr 1e-3, +0.0011 / +0.0012
at lr 4e-3, +0.0233 / +0.0252 over 120 epochs and +0.0307 / +0.0297 for 5x1024. At their peaks the arms do not
differ (Welch p = 0.28-0.97 between arms), so the registered ranking reflects how much each arm lost after its
peak. The 120-epoch arm peaks at the same epochs as the 40-epoch control (16 and 18 against 16 and 17) and begins
to decline at epochs 27-30, while its learning rate is still 0.86-0.89 of its peak: the decline follows the
number of passes over the data, not the end of the schedule.

![Overfitting of the modern MLPs: curves by epoch and the training-validation gap](figures/q006-overfitting.png)

Figure 2. By epoch, for the five arms that trained (two seeds each): (a) validation AUC, triangles at each run's
peak; (b) the learning rate at each epoch's last step; (c) the running training BCE, the mean of each epoch's
2000-step records, with the BCE of E003's DN at its stop on the 500,000 training rows of (e) as a dotted line;
(d) validation BCE, with E003's DN at its stop as a dotted line (both lines the mean of its five seeds). (e) BCE at
fixed weights on 500,000 training rows drawn once from [0, 10M) (seed 20261213) against validation BCE, at each
run's peak (open circles) and final weights (filled), and E003's DN at its stop (diamonds, one per seed; seeds 3-5
coincide); on the dashed diagonal, training and validation BCE are equal.

The networks overfit the training rows (Figure 2; `analysis/q006_checkpoints.py`). At fixed weights the gap between
validation BCE and the BCE of the 500,000 training rows is 0.021-0.044 at the peaks and 0.048-0.41 at the final
weights, largest for 5x1024, against 0.0045-0.0063 for the DN at its stop, at a similar training BCE of 0.415-0.425
(the fixed-weight training BCE, 0.3830 for the control, agrees with the logged 0.3832). The modern networks thus
generalize worse than the DN already at their peaks. Part of the overfitting is overconfidence in a few rows: from
the peaks to the final weights the largest |logit| grows from 29-908 to 296-5,217 and the standard deviation of the
logits, which follows those extremes, from 2.30-3.18 to 3.71-16.08, while the bulk spreads little (interquartile
range / 1.349 from 2.03-2.36 to 2.35-3.95); the calibration slope at the final weights is 0.33-0.84 against
0.98-0.99 for the DN (unclipped checkpoint logits; `analysis/q006_checkpoints.py` section 2, `q006_val_slices.py`
section 3). A monotone recalibration fitted on validation itself removes 52-80% of the rise in val BCE from peak to
final weights, a linear rescaling of the logits 23-72%, least at lr 4e-3 (both seeds;
`analysis/q006_review_recalib_iso.py`, `q006_review_recalib.py`); what remains comes from the ranking, which no
monotone map changes. The learning rates rank as the overfitting does: the final training BCE is 0.356 at lr 1e-3,
0.382 at 2e-3 and 0.407 at 4e-3, so the larger step fits the training rows least. Weight decay does little at this
setting: as lr x 1e-4 per step, it shrinks the weights over a whole run by factors of 0.980 (lr 1e-3), 0.962 (2e-3),
0.925 (4e-3) and 0.889 (120 epochs), and the 4e-3 weights end the largest (norm 973-976 against 636-644 at 2e-3).

![The 8x512 collapse, silent units and activation scale by layer](figures/q006-collapse-and-dead-units.png)

Figure 3. (a) Running training BCE per 2000-step record over epochs 1-12 for the two 8x512 runs and the control;
(b) the share of silent units per hidden layer at the final weights of every run, on the first 20,000 validation
rows: dead (largest pre-activation below −10) or constant over the rows; (c) the median absolute pre-activation per
hidden layer at the same weights (log scale). Solid lines seed 1, dashed seed 2.

Both 8x512 runs collapsed abruptly in the high-learning-rate phase, each soon after a spike in the training loss
(Figure 3a; `q006_curves.py` section 3); whether the spike causes the collapse, two runs cannot tell. Seed 1 spiked
by +0.0197 and jumped at step 37,295 (epoch 4, at 0.99 of the peak learning rate), from val AUC 0.8547 at epoch 3 to
0.5; seed 2 spiked by +0.0456 in epoch 9 (val AUC 0.8109) and jumped at step 91,885 (epoch 10, at 0.89 of the peak).
Afterwards each outputs one score, 0.5299263 and 0.52961916, against a training base rate of 0.529950. One hidden
layer is entirely dead in each (layer 8 in seed 1, largest pre-activation −94.7; layer 7 in seed 2, −1,833), and
AdamW's second-moment estimates are zero for every hidden matrix, so no gradient reaches the network again. Before
the collapse the 8x512 runs differed from the control of the same seed by −0.0062 to +0.0018 val AUC per epoch over
their first 3 (seed 1) and 6 (seed 2) epochs, long before the control's peak, so the screen says nothing about the
value of depth. Silent units are common in the 5-layer networks too: 58-97% of the last hidden layer at the final
weights, a share that does not grow from peak to final weights and so does not account for the decline (Figure 3b).

Against the DN, the best modern arm (lr 4e-3, final weights) falls short everywhere in the input space
(`analysis/q006_val_slices.py`): the DN's AUC is higher in every decile of all 13 continuous inputs, by +0.0079 to
+0.0187 (median +0.0120), most in the tails of the reconstructed masses (m_jj decile 10 +0.0187, m_jjj decile 10
+0.0183, m_wbb decile 1 +0.0181) and least mid-range (m_jj decile 4 +0.0079). By the number of b-tagged jets (0, 1,
2) the DN leads by +0.0178, +0.0157 and +0.0112. The rank correlation of the two models' logits is 0.937-0.938
(Spearman; the Pearson correlation follows a few extreme logits and is not used). In an exploratory average, a
modern seed adds +0.00020 ± 0.00012 to a DN seed (p = 0.12), while the two lr 4e-3 seeds together gain +0.00636 over
the better one; their logits correlate at 0.933, against 0.970-0.978 between DN seeds.

An independent rigor review of these conclusions (2026-12-14) accepted them with caveats. It confirmed that the
decision rules were committed before the first run (commit 1a66618 at 08:58 CST; the first run started at 09:00),
that no q006 run touched the test split, that a float64 recomputation from the checkpoints reproduces every stored
validation AUC and BCE of the q006 runs and of E003, and that the training and validation rows cannot be told
apart: a gradient-boosted classifier trained to separate them reaches a held-out AUC of 0.5005
(`analysis/q006_review_shift.py`). Its caveats are these. Two seeds per arm are below the three a claim needs, and
for lr 4e-3 against 2e-3 the Welch test has 1.1 degrees of freedom, so carrying 4e-3 forward is a screening
decision resting on all four cross-seed DeLong pairs (+0.00611 to +0.00726), not a claim. The learning-rate
ranking reflects the loss after the peak within 40 epochs; 4e-3 may only overfit later (it declines from epochs
37-40), and rates above 4e-3 are untested. E009 and E010 hold only for this unregularized recipe, and the width
result only at lr 1e-3. E008 measured the collapse, not depth. The comparison with the DN is between recipes at
unequal compute (Section 5).

## 5. Discussion and limitations
The recipe falls short for one reason in every arm that trained: it keeps fitting the training rows after it has
stopped improving on the validation rows. The training BCE falls throughout, to 0.356-0.407 at the final weights of
the 40-epoch 5x512 arms, while the validation BCE rises from its minimum near each run's AUC peak and a few logits
grow extreme. Three results point to the recipe's regularization rather than to its schedule. The 120-epoch arm
starts to decline at epochs 27-30 with its learning rate still at 0.86-0.89 of the peak, so the decline follows the
number of passes over the data. Width at lr 1e-3, the rate that overfits most, makes it worse: the 5x1024 network
reaches the lowest training BCE and the largest gap. Weight decay, the recipe's only regularizer, shrinks the
weights by factors of 0.889-0.980 over a whole run. The DN, by contrast, ends at a training BCE of 0.415-0.425,
close to the modern networks' at their peaks, with a gap of 0.0045-0.0063 against their 0.021-0.044, after 843-893
epochs. The two recipes also differ in optimizer, activation, batch size and parameter count, none of which the
screen varied, so it cannot say which of these gives the DN its smaller gap.

The largest threat to validity is the readout. Because every arm overfits, the registered val AUC of the final
weights ranks the arms by how much each loses after its peak, and at their peaks the arms do not differ (Welch
p = 0.28-0.97). The finding that lr 4e-3 beats 2e-3 therefore says that 4e-3 loses less within a 40-epoch schedule,
not that it trains a better model, and it rests on two seeds per arm (Welch p = 0.032 with 1.1 degrees of freedom,
with a paired DeLong test significant in each seed). The comparison with the DN does not depend on the readout: the
highest peak of any run, 0.87237, is a maximum over 40 to 120 validation evaluations and so biased upward, and it
is still 0.0107 below E003's mean. The DN's checkpoint, in turn, comes from a stopping rule driven by validation,
while the modern readout involves no selection; that favors the DN only slightly, since E003's test AUC (0.8836) is
above its validation AUC (0.8831). Three seeds per arm and a recipe whose final weights sit at its peak would
remove the threat; the fix study of issue I002 aims at both.

The comparison is not at equal compute: the modern arms used 0.44-1.78 active hours per seed while sharing the GPU,
the DN 12.6-17.9 h; alone, a control seed would take about 0.31-0.32 h, 1/39 to 1/40 of the 12.59 h of E003's seed
5. In training FLOPs, estimated as 6 x parameters x training samples (`analysis/q006_curves.py` section 6), the
control used 2.56e15 and the DN 1.42-1.50e16, 5.5-5.9 times more. More compute within this recipe lowered the final
val AUC, by 0.01770 over 120 epochs (0.51-0.54 of the DN's FLOPs) and by 0.01865 at width 1024 (0.68-0.72), so the
gap to the DN is not a shortfall of compute. The recipe is fast, though: every run
reaches its best val AUC, 0.87051-0.87237, within 0.16-0.58 active hours, and the DN first reaches 0.87237 after
3.29-5.61 h. If a fix keeps that speed and removes the decline, the modern recipe becomes the cheaper route to the
target; the screen leaves open whether it can also pass the DN's 0.88307.

The next study is issue I002 (high severity), the overfitting, with the validation BCE of the final weights as its
metric and lr 4e-3 as the starting configuration. The candidate fixes named in its diagnosis are stronger weight
decay (1e-3 and 1e-2), dropout, normalized residual blocks, training on symmetry copies of the events and stopping
on validation BCE; a literature search ranks them before any run. Issue I003 (medium), the collapse of the 8x512
networks, comes second and can share I002's control arm. Depth and width are worth screening again once the gap
between training and validation BCE is near the DN's; until then more capacity adds to the overfitting.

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
| `modern-mlp-adamw/2e42d05b76-s1` | 1 | completed | 40 | 26m24s | `1a66618124` | mps |
| `modern-mlp-adamw/2e42d05b76-s2` | 2 | completed | 40 | 27m52s | `1a66618124` with uncommitted changes | mps |

### Configurations

| Config hash | Config file | Overrides |
| :-- | :-- | :-- |
| `21642f2c1e` | `configs/baldi2014/dn_all_published.yaml` | `train.init_from=runs/baldi2014-dn-all-200/e5ba492053-s{seed}` |
| `e5ba492053` | `configs/baldi2014/dn_all_200.yaml` | none |
| `2e42d05b76` | `configs/modern/mlp_adamw.yaml` | none |

### Re-running the experiments

Run ids are functions of config and seed, so in a clone at the recorded commit these commands re-create the runs; finished runs are skipped.

```
labmind queue run queue/q006-modern-screen.yaml
labmind queue run queue/q005-i001-final-model.yaml
```

### Software and hardware

Software: Python 3.14.3, numpy 2.4.4, pandas 3.0.2, pyyaml 6.0.3, scikit-learn 1.8.0, scipy 1.17.1, torch 2.11.0 (10 runs). Hardware: Apple M5, Apple GPU (MPS) (10 runs). 5 runs started from a working tree with uncommitted changes; each of those run directories holds the exact diff as `code.diff`.

### Test-set evaluations

These runs account for 5 of the project's 9 test-set evaluations, recorded in `memory/experiments/test_ledger.jsonl`:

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
The text cites 2 papers, listed in order of first citation; every entry comes from a paper card, and the BibTeX entries are in [references.bib](references.bib).

- Pierre Baldi, Peter Sadowski, and Daniel Whiteson (2014). *Searching for Exotic Particles in High-Energy Physics with Deep Learning*. Nature Communications 5, 4308 (2014). [arXiv:1402.4735](https://arxiv.org/abs/1402.4735). [doi:10.1038/ncomms5308](https://doi.org/10.1038/ncomms5308). BibTeX key `Baldi2014Searching`; paper card [arxiv:1402.4735](../../memory/literature/papers/arxiv-1402.4735.md).
- Ilya Loshchilov and Frank Hutter (2017). *Decoupled Weight Decay Regularization*. ICLR 2019. [arXiv:1711.05101](https://arxiv.org/abs/1711.05101). BibTeX key `Loshchilov2017Decoupled`; paper card [arxiv:1711.05101](../../memory/literature/papers/arxiv-1711.05101.md).
<!-- labmind:end references -->

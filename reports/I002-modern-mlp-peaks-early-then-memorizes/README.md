# Modern AdamW MLPs peak at epochs 11-29, then lose up to 0.031 val AUC by their final weights

<!-- labmind:begin facts -->
This report documents issue [I002-modern-mlp-peaks-early-then-memorizes](../../memory/issues/I002-modern-mlp-peaks-early-then-memorizes.md), which has status investigating and severity high. The study is at step 5 of 6 of the fix workflow (final model). Steps 1 to 4 are done (problem and evidence; fixes from the literature; fix experiments; best fix and memory update), and step 6 remains (final report).

The problem is measured by `val_loss` (lower is better), read at the checkpoint that `val_auc` selects. The primary metric is `val_auc` (higher is better), and models are selected on validation data only. The study's experiments are [E011](../../memory/experiments/E011-i002-screen-control-the-lr-4e-3-modern-m.md) (screening, completed), [E012](../../memory/experiments/E012-weight-decay-1e-3-against-1e-4-for-the-l.md) (screening, completed), [E013](../../memory/experiments/E013-weight-decay-1e-2-against-1e-4-for-the-l.md) (screening, completed), [E014](../../memory/experiments/E014-weight-decay-2e-2-against-1e-4-for-the-l.md) (screening, completed), [E015](../../memory/experiments/E015-dropout-0-1-on-every-hidden-layer-of-the.md) (screening, completed), [E016](../../memory/experiments/E016-dropout-0-2-on-every-hidden-layer-of-the.md) (screening, completed), [E017](../../memory/experiments/E017-training-on-random-symmetry-copies-for-t.md) (screening, completed), [E018](../../memory/experiments/E018-cut-out-on-the-inputs-of-the-lr-4e-3-mod.md) (screening, completed), [E019](../../memory/experiments/E019-weight-decay-2e-2-at-120-epochs-the-regi.md) (confirmation, completed), [E020](../../memory/experiments/E020-weight-decay-4e-2-against-2e-2-for-the-l.md) (confirmation, completed), [E021](../../memory/experiments/E021-symmetry-copies-on-top-of-weight-decay-2.md) (confirmation, completed), and [E022](../../memory/experiments/E022-final-model-of-i002-weight-decay-2e-2-at.md) (final, queued). None of the runs in this report has been evaluated on the test set.

The tables, figures, reproducibility record and references are generated from the run records and memory by `labmind writeup I002-modern-mlp-peaks-early-then-memorizes` (labmind 0.2.0, 2026-12-15); the rest of the text is kept when they are refreshed.
<!-- labmind:end facts -->

## Summary
<!-- Written last, three to six sentences, for a reader who opens nothing else: the problem and its size, its
cause, the fix and the paper it came from, its effect with uncertainty on the issue metric and on the primary
metric, and the final model's result. This paragraph becomes the abstract. Delete this comment when done. -->

## 1. Problem and evidence
<!-- labmind:begin evidence -->
The issue also cites [E006](../../memory/experiments/E006-modern-mlp-baseline-5x512-silu-adamw-cos.md), [E007](../../memory/experiments/E007-learning-rate-1e-3-and-4e-3-against-2e-3.md), [E009](../../memory/experiments/E009-training-length-120-epochs-against-40-co.md), and [E010](../../memory/experiments/E010-width-5x1024-against-5x512-both-at-learn.md) as evidence.
<!-- labmind:end evidence -->

The modern MLP recipe screened in q006 (E006-E010) reaches its best validation AUC early and then loses it. The
recipe trains an MLP of SiLU units by AdamW [@Loshchilov2017Decoupled] with weight decay 1e-4 on the weight
matrices, batch 1024 and a cosine schedule with one warm-up epoch, and reads out its final weights
(`configs/modern/`), on the authors' split of the full HIGGS data (500,000 validation and 500,000 test events, as in
the paper; rows from their released code). In all ten runs that trained (5x512 at learning rates 1e-3, 2e-3 and 4e-3, 5x512 for 120 epochs,
5x1024 at 1e-3; two seeds each) the val AUC peaks at 0.87051-0.87237 at epochs 11-29 and then falls to the last
epoch (Figure 1). Peak minus final, seeds 1 / 2 (paired DeLong; `analysis/q006_val_slices.py` section 1), is
+0.0065 / +0.0068 for the control (2e-3), +0.0127 / +0.0122 at 1e-3, +0.0011 / +0.0012 at 4e-3, +0.0233 / +0.0252
over 120 epochs and +0.0307 / +0.0297 for 5x1024. At the final weights the val AUC is 0.8404-0.8713 and the val
BCE 0.4547-0.6937, against 0.88307 ± 0.00178 and 0.4259 ± 0.0029 for the paper-protocol DN with four hidden layers
at its stop (E003, five seeds). The issue metric is the val BCE of the final weights (`loss` in each run's
`eval/val.json`, lower is better), read by a script written before the runs and compared seed by seed with the
control; the generated tables of this report read `val_loss` at the epoch of the best val AUC instead, which hides
the problem. A rigor review (2026-12-14) attached two guards to it. Part of the BCE rise is miscalibration, so a
change that only rescales the outputs could lower the metric without improving the ranking: every fix is also
judged on the final-weights val AUC, with a recalibrated BCE and the training-validation gap reported alongside.
And at a fixed 40-epoch budget a fix that only delays the decline would look like a cure, so the gap must be
confirmed at fixed weights or over a longer schedule before the issue is closed. On the lr 4e-3 configuration,
where the fixes start, the late rise is small (0.009-0.012 of a 0.031 excess in val BCE over the DN), so there the
metric mostly measures a gap already present at the peak.

![Validation AUC and BCE against active hours for every q006 run and the DNs](figures/q006-val-auc-vs-active-hours.png)

Figure 1. Validation AUC (a) and validation BCE (b) after every epoch against active hours since each run's start
(log scale): every q006 run (two seeds per arm, one hue per arm, the control in grey), the five seeds of E003's DN
with four hidden layers (green; their first 200 epochs and the continuation, hours added) and seed 1 of E004's DN
with five hidden layers (dashed), still running when the figure was made (the legend gives its last epoch). Dots
mark the final weights of the q006 runs and E003's stops; the dotted line in (a) is the test AUC of the paper's
6-layer DN (five hidden layers in our count) with the complete features, 0.893 [@Baldi2014Searching, Supplementary
Table 3]. The q006 runs shared the GPU with E004, which slowed both (E006 report, Section 2).

The networks overfit the training rows (Figure 2; `analysis/q006_checkpoints.py`). On 500,000 training rows drawn
once from [0, 10M), the BCE at fixed weights falls while the validation BCE rises: the gap between them is
0.021-0.044 at the peaks and 0.048-0.41 at the final weights, largest for 5x1024, against 0.0045-0.0063 for the DN
at a similar training BCE (0.415-0.425). In four of the five arms this is memorization in the strict sense, a
training AUC (0.907-0.951) above anything reached on unseen data (0.8857 on validation for the best DN seed; 0.893, the paper's
best test AUC [@Baldi2014Searching, Supplementary Table 3]); at lr 4e-3 the training AUC is 0.894. Part of the
loss is overconfidence in a few rows: from the peaks to the final weights the largest |logit| grows from 29-908 to
296-5,217 while the bulk of the logits spreads little, the calibration slope at the final weights is 0.33-0.84
against 0.98-0.99 for the DN, and a monotone recalibration fitted on validation itself removes 52-80% of the rise in
val BCE (`analysis/q006_checkpoints.py` section 2, `analysis/q006_review_recalib_iso.py`). The decline follows the passes over the data, not the
end of the schedule: the 120-epoch arm peaks at the same epochs as the 40-epoch control (16 and 18 against 16 and
17) and begins to decline at epochs 27-30 while its learning rate is still 0.86-0.89 of the peak
(`analysis/q006_curves.py`). Even at their peaks the modern networks generalize worse than the DN, so stopping
early alone cannot close the gap to E003.

![Overfitting of the modern MLPs: curves by epoch and the training-validation gap](figures/q006-overfitting.png)

Figure 2. By epoch, for the five arms that trained (two seeds each): (a) validation AUC, triangles at each run's
peak; (b) the learning rate at each epoch's last step; (c) the running training BCE, the mean of each epoch's
2000-step records, with the BCE of E003's DN at its stop on the 500,000 training rows of (e) as a dotted line;
(d) validation BCE, with E003's DN at its stop as a dotted line (both lines the mean of its five seeds). (e) BCE at
fixed weights on 500,000 training rows drawn once from [0, 10M) (seed 20261213) against validation BCE, at each
run's peak (open circles) and final weights (filled), and E003's DN at its stop (diamonds, one per seed; seeds 3-5
coincide); on the dashed diagonal, training and validation BCE are equal.

The diagnosis ruled out three other explanations (issue I002, Diagnosis). A difference in the evaluation path: both
recipes use the same data, split and evaluation code, and a float64 recomputation from the checkpoints reproduces
every stored validation AUC and BCE. A shift between training and validation rows: a gradient-boosted classifier
trained to tell 500,000 training rows from the 500,000 validation rows reaches a held-out AUC of 0.5005
(`analysis/q006_review_shift.py`), and the training BCE is the same on random, first and last training rows
(`analysis/q006_review_gap.py`). Overconfidence alone: the AUC, which no rescaling changes, falls, and after the
best monotone recalibration a rise in val BCE of +0.0024 to +0.0489 from peak to final weights remains (seed 1;
`analysis/q006_review_recalib_iso.py`). The diagnosis leaves open which part of the recipe causes the overfitting.
Its only regularizer, weight decay at lr x 1e-4 per step, shrinks the weights by 2-11% over a run (`q006_curves.py`
section 4), while the batch size, optimizer, width and activation, which all differ from the DN's, were not varied.

## 2. Fixes from the literature
The search (2026-12-14) named the problem as several fields do: overfitting and the generalization gap, memorization
of training labels and learning with noisy labels, the large-batch generalization gap, adaptive optimizers that
generalize worse than SGD, the strength of decoupled weight decay over long training, overtraining in high-energy
physics, and augmentation with physical symmetries. Each phrasing became arXiv queries, followed by forward
citations of the strongest hits and a search of the papers citing [@Baldi2014Searching] in INSPIRE; the queries, the
hits and the papers seen but not read are in the issue's Literature section. Ten new paper cards were made and seven
existing ones re-read; every card verifies against its source. The candidates were ranked by their expected effect
on the issue metric per unit of compute. On the lr 4e-3 configuration only 0.009-0.012 of the 0.031 excess val BCE
over the DN is the late rise; the rest is the gap already present at the peak (Section 1), so a fix that acts on the
decline alone can recover about a third of it at most, and fixes that act on both rank first.

| Rank | Fix | Source | Mechanism addressed | Reported effect and setting | Cost here | Decision |
| --: | :-- | :-- | :-- | :-- | :-- | :-- |
| 1 | Weight decay 1e-3 and 1e-2 at lr 4e-3 (now 1e-4) | [@Wang2024HowTS]; [@Loshchilov2017Decoupled, appendix on normalized weight decay]; [@Holzmller2024Better]; [@Kim2025PretrainingUI] | The decay averages the updates over a timescale of 256 epochs at wd 1e-4, against a 40-epoch run | Optimal timescale between one epoch and the run length (observed for ResNet-18, ViT and NanoGPT trained over several epochs); removing decay from RealMLP costs +0.8 [−0.2, 1.8]% error, not significant (tabular benchmark); optimal decay over 30 times the default (language-model pre-training). Against: no gain on 10M click-through rows, a different mechanism [@Zhang2022TowardsUT] | Config only; 0.3 h per seed | Test |
| 2 | Training on random symmetry copies | [@Chen2019A]; [@Strong:2020mge] | Fitting rows through their absolute angles | Under exact invariance and a loss bounded in [0, 1], augmentation lowers the Rademacher complexity of the orbit-averaged loss class (theory); +7.98 ± 0.05% private AMS for training copies together with the mean over eight transformed copies at inference, the largest single gain (HiggsML, 250,000 training events, six trainings) | About 30 lines; 0.3 h per seed | Test, after an invariance check |
| 3 | Dropout 0.1 and 0.2 | [@Arpit2017A]; [@Zhang2017mixupBE]; [@Holzmller2024Better] | Memorization of individual rows | Best / last test error 8.8 / 10.4 against 12.7 / 16.6 with dropout p = 0.7 (PreAct ResNet-18, CIFAR-10, 20% corrupted labels); removing it from RealMLP costs +0.8 [0.2, 1.3]% error | Config only; 0.3 h per seed | Test |
| 4 | Cut-out: mask random input features | [@Kadra2021Welltuned] | Fitting rows through single features | 71.93 against 67.75 balanced accuracy (98K-row Higgs subset, one split) | New code; 0.3 h per seed | Test, with the symmetry arm |
| 5 | Weight EMA as the readout | [@MoralesBrotons2024Exponential]; [@Izmailov2018Averaging] | The late decline only | 65.15 ± 0.20 accuracy for the EMA stopped at its best validation accuracy, against 55.47 ± 0.35 for its SGD baseline; by the end of training the EMA falls back to 55.5% (CIFAR-100N, 40% label noise, ResNet-34) | No extra runs | Secondary readout in every arm |
| 6 | Pre-norm residual blocks | [@Gorishniy2021Revisiting]; [@Kadra2021Welltuned] | Trainability of deeper networks | Batch norm 68.90 and skip connections 68.08 against 67.75 (Higgs subset, one split, no uncertainty given) | Code exists in the plan; 46 min per seed | Set aside here; first fix for I003 |
| 7 | SGD with momentum at batch 1024 | [@Wilson2017TheMV]; [@Zhang2022TowardsUT] | The optimizer | Adaptive methods generalize worse (images, parsing); fast optimizers overfit across epochs more (10M click-through rows) | 0.3 h per seed and lr | Set aside; a diagnostic |
| 8 | Sharpness-aware minimization | [@Foret2020Sharpnessaware] | Sharp minima under label noise | 95.1 / 93.4 against 84.8 / 68.8 test accuracy for SGD at 20 / 40% flipped labels (CIFAR-10) | Two passes per step; 0.6 h per seed | Set aside |
| 9 | Mixup | [@Zhang2017mixupBE]; [@Kadra2021Welltuned] | Memorization | Best / last test error 5.9 / 6.4 against 12.7 / 16.6 (CIFAR-10, 20% corrupted labels); 68.59 against 67.75 (Higgs subset) | About 15 lines; 0.3 h per seed | Set aside |

Stronger decoupled weight decay ranks first because it matches the diagnosis most directly and costs nothing to try.
With PyTorch's AdamW the weights are an average of recent updates over a timescale of 1/(lr x wd) steps
[@Wang2024HowTS], which at the recipe's wd 1e-4 and lr 4e-3 is 256 epochs, six times the run, so the weights keep
the updates that fitted individual rows. The optimum that paper observes, between one epoch and the run length,
corresponds to wd 6.4e-4 to 2.6e-2 here, and the normalized rule of [@Loshchilov2017Decoupled] gives 0.01-0.02; the
two arms, at timescales of 25.6 and 2.6 epochs, sample the first range and reach the lower end of the second. The
networks of [@Wang2024HowTS] all have normalization layers and this one has none; here stronger decay also shrinks
the logits, so part of a gain in BCE may be calibration. High decay can also move the overfitting point later rather
than remove it [@Kim2025PretrainingUI], so the winning arm is confirmed over 120 epochs. On 10M click-through rows
decoupled weight decay neither improved the model nor eased its loss of performance at the start of the second
epoch, though that loss has another mechanism and the decay values appear only in a figure [@Zhang2022TowardsUT].
The only evidence on this data set, a 98K-row OpenML subset of UCI HIGGS, cuts the other way: tuned on validation,
weight decay moved the plain network's balanced accuracy by 0.05 points (67.80 against 67.75) and dropout lowered it
(66.87), while cut-out (71.93) and cut-mix (73.13) raised it by 4.2 and 5.4 points, all on one split with no
uncertainty given [@Kadra2021Welltuned]. Its reported models were refit on about 78K rows, over a hundred times
fewer than here, but that result is the reason the two input-side augmentations are tested despite their code cost.
Symmetry copies change only 11 of the 28 inputs (the angles of the leptons, jets and missing energy), so they can
shrink the gap but not close it, and they need a check first that the trained network's output is invariant under
the symmetries. Dropout was the most effective of the regularizers compared against memorization in [@Arpit2017A],
and at p = 0.7 it cut the error under corrupted labels, though mixup did better [@Zhang2017mixupBE]; both results
are on images, and the arms here use far lower rates. Dropout did not help a 40M-row DN that was not overfitting
[@Baldi2014Enhanced] or one-epoch overfitting on 10M click-through rows, whose mechanism differs
[@Zhang2022TowardsUT].

The rest are set aside. A weight average delays the decline but cannot touch the gap at the peak, so it is recorded
as a secondary readout in every arm instead of as a fix. Normalized residual blocks are the first fix for I003, and
their runs will report this issue's metric too. SGD with momentum is a diagnostic for the optimizer as a cause, and
Wilson et al.'s comparison in its favor predates decoupled weight decay [@Loshchilov2017Decoupled]. Sharpness-aware
minimization [@Foret2020Sharpnessaware] doubles the cost per step and is kept in reserve, and mixup's soft targets
confound the calibration part of the metric. Four further ideas were ruled out: a smaller batch, since the
large-batch gap of [@Keskar2016OnLT] is not overfitting of this kind; early-learning regularization
[@Liu2020EarlyLearningRP], which assumes a class that dominates the early predictions, unlike these overlapping
classes; label smoothing, a recalibration-type change this issue excludes, which also lowered RealMLP's AUC
[@Holzmller2024Better]; and stopping on validation BCE, which hides at most the late rise. With high decay the
losses fall slowly at first and overtake the low-decay run only near the end of training [@Kim2025PretrainingUI], so
in our reading a stop on early validation loss would also come too early.

## 3. Experiments
<!-- labmind:begin experiments -->
| Experiment | Title | Stage | Status | Result | Runs | Queue | Hypothesis |
| :-- | :-- | :-- | :-- | :-- | --: | :-- | :-- |
| [E011](../../memory/experiments/E011-i002-screen-control-the-lr-4e-3-modern-m.md) | I002 screen control: the lr 4e-3 modern MLP with weight-EMA… | screening | completed | inconclusive | 3 runs | `queue/q008-i002-screen.yaml` | Rerun with weight-EMA readouts of 1 and 5 epochs, E007's lr 4e-3 arm reproduces its final-weights val AUC within 0.001 and its val BCE within 0.005 on seeds 1-2, and its EMAs at the stop stay within 0.003 val BCE of the… |
| [E012](../../memory/experiments/E012-weight-decay-1e-3-against-1e-4-for-the-l.md) | Weight decay 1e-3 against 1e-4 for the lr 4e-3 modern MLP | screening | completed | inconclusive | 3 runs | `queue/q008-i002-screen.yaml` | Weight decay 1e-3 (an AdamW averaging timescale of 25.6 epochs instead of 256) lowers the final-weights val BCE of the lr 4e-3 modern MLP below E011's by more than twice E011's seed SD in the 3-seed mean and in all 3 se… |
| [E013](../../memory/experiments/E013-weight-decay-1e-2-against-1e-4-for-the-l.md) | Weight decay 1e-2 against 1e-4 for the lr 4e-3 modern MLP | screening | completed | supported | 3 runs | `queue/q008-i002-screen.yaml` | Weight decay 1e-2 (an AdamW averaging timescale of 2.6 epochs instead of 256) lowers the final-weights val BCE of the lr 4e-3 modern MLP below E011's by more than twice E011's seed SD in the 3-seed mean and in all 3 see… |
| [E014](../../memory/experiments/E014-weight-decay-2e-2-against-1e-4-for-the-l.md) | Weight decay 2e-2 against 1e-4 for the lr 4e-3 modern MLP | screening | completed | supported | 3 runs | `queue/q008-i002-screen.yaml` | Weight decay 2e-2 (an AdamW averaging timescale of 1.3 epochs instead of 256) lowers the final-weights val BCE of the lr 4e-3 modern MLP below E011's by more than twice E011's seed SD in the 3-seed mean and in all 3 see… |
| [E015](../../memory/experiments/E015-dropout-0-1-on-every-hidden-layer-of-the.md) | Dropout 0.1 on every hidden layer of the lr 4e-3 modern MLP | screening | completed | refuted | 3 runs | `queue/q008-i002-screen.yaml` | Dropout 0.1 on every hidden layer lowers the final-weights val BCE of the lr 4e-3 modern MLP below E011's by more than twice E011's seed SD in the 3-seed mean and in all 3 seed pairs, without lowering the mean val AUC b… |
| [E016](../../memory/experiments/E016-dropout-0-2-on-every-hidden-layer-of-the.md) | Dropout 0.2 on every hidden layer of the lr 4e-3 modern MLP | screening | completed | refuted | 3 runs | `queue/q008-i002-screen.yaml` | Dropout 0.2 on every hidden layer lowers the final-weights val BCE of the lr 4e-3 modern MLP below E011's by more than twice E011's seed SD in the 3-seed mean and in all 3 seed pairs, without lowering the mean val AUC b… |
| [E017](../../memory/experiments/E017-training-on-random-symmetry-copies-for-t.md) | Training on random symmetry copies for the lr 4e-3 modern M… | screening | completed | supported | 3 runs | `queue/q009-i002-augment.yaml` | Training on a random element of the 8-element symmetry group per row and epoch (azimuthal angles shifted by the half-period with wrap-around, negated, pseudorapidities negated; labels unchanged) lowers the final-weights… |
| [E018](../../memory/experiments/E018-cut-out-on-the-inputs-of-the-lr-4e-3-mod.md) | Cut-out on the inputs of the lr 4e-3 modern MLP | screening | completed | supported | 3 runs | `queue/q009-i002-augment.yaml` | Cut-out (each training row, each epoch, with probability 0.5, has 6 of its 28 features chosen at random replaced by their training means) lowers the final-weights val BCE of the lr 4e-3 modern MLP below E011's by more t… |
| [E019](../../memory/experiments/E019-weight-decay-2e-2-at-120-epochs-the-regi.md) | Weight decay 2e-2 at 120 epochs: the registered rerun of th… | confirmation | completed | inconclusive | 3 runs | `queue/q010-i002-confirm.yaml` | If weight decay 2e-2 removes the memorization of the lr 4e-3 modern MLP instead of delaying it, a 120-epoch cosine run of E014's configuration shows no post-peak decline at its final weights: in every seed the final-wei… |
| [E020](../../memory/experiments/E020-weight-decay-4e-2-against-2e-2-for-the-l.md) | Weight decay 4e-2 against 2e-2 for the lr 4e-3 modern MLP a… | confirmation | completed | refuted | 3 runs | `queue/q010-i002-confirm.yaml` | Weight decay 4e-2 (an AdamW timescale of 0.64 epochs at the peak lr) lowers the final-weights val BCE of the lr 4e-3 modern MLP below E014's by more than twice E014's seed SD in the 3-seed mean and in all 3 seed pairs,… |
| [E021](../../memory/experiments/E021-symmetry-copies-on-top-of-weight-decay-2.md) | Symmetry copies on top of weight decay 2e-2 for the lr 4e-3… | confirmation | completed | refuted | 3 runs | `queue/q010-i002-confirm.yaml` | Training on random symmetry copies together with weight decay 2e-2 lowers the final-weights val BCE of the lr 4e-3 modern MLP below E014's (decay 2e-2 alone) by more than twice E014's seed SD in the 3-seed mean and in a… |
| [E022](../../memory/experiments/E022-final-model-of-i002-weight-decay-2e-2-at.md) | Final model of I002: weight decay 2e-2 at 120 epochs, five… | final | queued | pending | 0 runs | `queue/q011-i002-final.yaml` | Weight decay 2e-2 trained for 120 epochs (E019's configuration), retrained with five fresh seeds, keeps its I002 gain: the five-seed mean final-weights val BCE lies more than two of the control's seed SDs below E011's (… |

Each decision rule is written in the experiment record (linked above), before the runs.
<!-- labmind:end experiments -->

The screen compares seven fix arms with one control, three seeds each (seeds 1-3, paired by seed), on the full
protocol data: 10M training rows, the full 500,000-row validation split, 40 epochs at batch 1024 (E011-E018, opened
on 2026-12-14 before any run). The control (E011) is the best modern configuration so far, E007's lr 4e-3 arm (5x512
SiLU, AdamW with weight decay 1e-4, cosine schedule), rerun with two weight EMAs of 1 and 5 epochs that only read
the weights; its record also predicts that the rerun reproduces E007's seeds 1 and 2 within 0.001 val AUC. Each fix
arm changes one setting. The decay arms set weight decay to 1e-3, 1e-2 and 2e-2 (E012-E014), averaging timescales of
25.6, 2.6 and 1.3 epochs; the third, added at design time, reaches the upper end of the normalized rule (0.01-0.02,
Section 2). The dropout arms apply 0.1 and 0.2 to every hidden layer (E015, E016). Symmetry copies (E017) and
cut-out (E018) need new code in the data path: each training row, in each epoch, gets a random element of the
eight-element group, or with probability 0.5 has 6 of its 28 features replaced by their training means. The cut-out
setting was fixed without tuning. E017 runs only if every transformed copy of the validation rows matches the
original column by column (largest two-sample Kolmogorov-Smirnov distance below 0.005).

Each fix arm is decided by the rule fixed in E011 before the runs, on the val BCE of the final weights and their val
AUC: "supported if its 3-seed mean val BCE is below this control's by more than twice the control's seed SD, its val
BCE is lower than the control's in all 3 seed pairs, and its mean val AUC is no lower than the control's mean minus
one control seed SD; refuted if its mean val BCE is not below the control's; inconclusive otherwise." The val BCE
after isotonic recalibration, the fixed-weight gap, the peak and its epoch, and the EMA readouts are reported
alongside and do not enter the verdict; a BCE gain that disappears after recalibration counts as calibration, not as
a fix. The script that applies the rule, `analysis/i002_screen_readout.py`, was written and checked on fake numbers
before the runs. With seven arms against one control, a pass makes a candidate, not a result: the best candidate is
rerun at 120 epochs to tell a removal of the decline from a delay, and any claim rests on the final model's own
seeds.

The config-only arms (E011-E016, 18 runs, ordered by seed) are in queue q008, about 6.5 h alone (6.0-7.2 h, since
the cost of dropout per step on the GPU has not been measured). The code arms (E017, E018, 6 runs) are in queue
q009, about 2.4 h alone (2.3-2.5 h). Their code sits behind two switches that default to off; with both off, a
training run on the CPU is bit-identical to one with the previous code. On the GPU, one epoch of 3M training rows
ran at 342,390 samples per second without augmentation, 350,906 with symmetry copies and 242,224 with cut-out, which
adds 1.1-1.2 ms to each step of 1,024 rows. Neither queue shares the GPU with another. The symmetry check passed:
over the seven non-identity transformations and 28 columns, the largest Kolmogorov-Smirnov distance between a
transformed copy of the validation rows and the original was 0.0038 (jet 1 azimuth), and no transformed angle left
its column's range. For scale, the validation rows differ from the last 500,000 training rows by 0.0011-0.0023 on
the angle columns. On the 10M training rows the rotation moves jet 1's azimuth by 0.0024, against at most 0.0011
between two halves of the data, a small asymmetry of that column. The six angle columns span slightly different
ranges (half-ranges 1.7413-1.7436), so each is rotated by its own half-range and reflected about its own centre, an
amendment recorded in E017 before any of its runs. The trained networks are already close to invariant: one
transformed copy lowers the val AUC by at most 0.00023 for E003's networks and 0.00084 for E007's lr 4e-3 networks,
while averaging the predictions over the eight copies raises it by 0.00123 ± 0.00005 and 0.00564 ± 0.00041
(validation only; averaging at inference is not one of the arms).

## 4. Results
<!-- labmind:begin results -->
The results are grouped by stage (screening, confirmation, and final model). Each part compares that stage's configurations with its baseline.

### Screening

The baseline is E011 (I002 screen control: the lr 4e-3 modern MLP with weight-EMA readouts). Each value is the mean ± sample standard deviation over seeds of a run's best `val_auc`, the checkpoint that model selection keeps; `val_loss` is read at that same checkpoint. Δ is the difference from the baseline mean, with Welch's two-sided p-value where both sides have at least two seeds.

| Configuration | Experiment | Runs | val_auc | Δ vs. baseline | val_loss | Δ vs. baseline | Epochs | Time per run |
| :-- | :-- | :-- | --: | --: | --: | --: | --: | --: |
| E011 (baseline) | I002 screen control: the lr 4e-3 modern MLP wit… | 3 completed | 0.8725 ± 0.0004 | – | 0.4461 ± 0.0008 | – | 40 | 24m13s |
| E012 | Weight decay 1e-3 against 1e-4 for the lr 4e-3… | 3 completed | 0.8752 ± 0.0007 | +0.0027 (p = 0.0091) | 0.4408 ± 0.0009 | -0.0053 (p = 0.0016) | 40 | 25m51s |
| E013 | Weight decay 1e-2 against 1e-4 for the lr 4e-3… | 3 completed | 0.8807 ± 0.0013 | +0.0081 (p = 0.006) | 0.4308 ± 0.0020 | -0.0153 (p = 0.0021) | 40 | 27m43s |
| E014 | Weight decay 2e-2 against 1e-4 for the lr 4e-3… | 3 completed | 0.8838 ± 0.0004 | +0.0113 (p < 0.001) | 0.4259 ± 0.0008 | -0.0202 (p < 0.001) | 40 | 26m47s |
| E015 | Dropout 0.1 on every hidden layer of the lr 4e-… | 3 completed | 0.8460 ± 0.0022 | -0.0266 (p = 0.0018) | 0.4837 ± 0.0020 | +0.0377 (p < 0.001) | 40 | 27m28s |
| E016 | Dropout 0.2 on every hidden layer of the lr 4e-… | 3 completed | 0.8361 ± 0.0030 | -0.0365 (p = 0.002) | 0.4970 ± 0.0042 | +0.0509 (p = 0.0017) | 40 | 27m40s |
| E017 | Training on random symmetry copies for the lr 4… | 3 completed | 0.8770 ± 0.0007 | +0.0045 (p = 0.0019) | 0.4379 ± 0.0013 | -0.0082 (p = 0.0016) | 40 | 23m51s |
| E018 | Cut-out on the inputs of the lr 4e-3 modern MLP | 3 completed | 0.8742 ± 0.0002 | +0.0017 (p = 0.0049) | 0.4405 ± 0.0004 | -0.0056 (p = 0.0022) | 40 | 31m26s |

The configurations differ in these config keys:

| Configuration | `model.dropout` | `optim.weight_decay` | `train.augment.symmetry` | `train.augment.cutout.prob` | `train.augment.cutout.features` |
| :-- | :-- | :-- | :-- | :-- | :-- |
| E011 | `0` | `0.0001` | `None` | `None` | `None` |
| E012 | `0` | `0.001` | `None` | `None` | `None` |
| E013 | `0` | `0.01` | `None` | `None` | `None` |
| E014 | `0` | `0.02` | `None` | `None` | `None` |
| E015 | `0.1` | `0.0001` | `None` | `None` | `None` |
| E016 | `0.2` | `0.0001` | `None` | `None` | `None` |
| E017 | `0` | `0.0001` | `True` | `None` | `None` |
| E018 | `0` | `0.0001` | `None` | `0.5` | `6` |

![Screening: val_auc by epoch](figures/screening-auc-curves.png)

Screening: `val_auc` by epoch. Mean over seeds (line) and ±1 standard deviation (band, where two or more seeds exist). [PDF](figures/screening-auc-curves.pdf)

![Screening: val_loss by epoch](figures/screening-loss-curves.png)

Screening: `val_loss` by epoch. Mean over seeds (line) and ±1 standard deviation (band, where two or more seeds exist). [PDF](figures/screening-loss-curves.pdf)

![Screening: comparison of configurations](figures/screening-comparison.png)

Screening: `val_auc` and `val_loss` by configuration. Each small dot is one seed; the large dot and whisker show the mean ± 1 standard deviation over seeds; the dashed line marks the baseline mean (grey). [PDF](figures/screening-comparison.pdf)

The table is also available as [CSV](tables/screening.csv), [Markdown](tables/screening.md) and [LaTeX](tables/screening.tex).

### Confirmation

The baseline is E014 (Weight decay 2e-2 against 1e-4 for the lr 4e-3 modern MLP). Each value is the mean ± sample standard deviation over seeds of a run's best `val_auc`, the checkpoint that model selection keeps; `val_loss` is read at that same checkpoint. Δ is the difference from the baseline mean, with Welch's two-sided p-value where both sides have at least two seeds.

| Configuration | Experiment | Runs | val_auc | Δ vs. baseline | val_loss | Δ vs. baseline | Epochs | Time per run |
| :-- | :-- | :-- | --: | --: | --: | --: | --: | --: |
| E014 (baseline) | Weight decay 2e-2 against 1e-4 for the lr 4e-3… | 3 completed | 0.8838 ± 0.0004 | – | 0.4259 ± 0.0008 | – | 40 | 26m47s |
| E019 | Weight decay 2e-2 at 120 epochs: the registered… | 3 completed | 0.8894 ± 0.0018 | +0.0056 (p = 0.028) | 0.4178 ± 0.0038 | -0.0081 (p = 0.062) | 120 | 1h14m |
| E020 | Weight decay 4e-2 against 2e-2 for the lr 4e-3… | 3 completed | 0.8736 ± 0.0008 | -0.0102 (p < 0.001) | 0.4413 ± 0.0013 | +0.0154 (p < 0.001) | 40 | 24m45s |
| E021 | Symmetry copies on top of weight decay 2e-2 for… | 3 completed | 0.8829 ± 0.0034 | -0.0009 (p = 0.68) | 0.4269 ± 0.0057 | +0.0010 (p = 0.8) | 40 | 25m25s |

The configurations differ in these config keys:

| Configuration | `optim.weight_decay` | `train.max_epochs` | `train.early_stopping.min_epochs` | `train.augment.symmetry` |
| :-- | :-- | :-- | :-- | :-- |
| E014 | `0.02` | `40` | `40` | `None` |
| E019 | `0.02` | `120` | `120` | `None` |
| E020 | `0.04` | `40` | `40` | `None` |
| E021 | `0.02` | `40` | `40` | `True` |

![Confirmation: val_auc by epoch](figures/confirmation-auc-curves.png)

Confirmation: `val_auc` by epoch. Mean over seeds (line) and ±1 standard deviation (band, where two or more seeds exist). [PDF](figures/confirmation-auc-curves.pdf)

![Confirmation: val_loss by epoch](figures/confirmation-loss-curves.png)

Confirmation: `val_loss` by epoch. Mean over seeds (line) and ±1 standard deviation (band, where two or more seeds exist). [PDF](figures/confirmation-loss-curves.pdf)

![Confirmation: comparison of configurations](figures/confirmation-comparison.png)

Confirmation: `val_auc` and `val_loss` by configuration. Each small dot is one seed; the large dot and whisker show the mean ± 1 standard deviation over seeds; the dashed line marks the baseline mean (grey). [PDF](figures/confirmation-comparison.pdf)

The table is also available as [CSV](tables/confirmation.csv), [Markdown](tables/confirmation.md) and [LaTeX](tables/confirmation.tex).

### Final model

E011 (I002 screen control: the lr 4e-3 modern MLP with weight-EMA readouts; 3 completed) reaches a best `val_auc` of 0.8725 ± 0.0004 over 3 seeds, with `val_loss` 0.4461 ± 0.0008 at the same checkpoint. Values are the mean ± sample standard deviation over seeds of each run's best validation value, the checkpoint that model selection keeps.

![Final model: val_auc by epoch](figures/final-auc-curves.png)

Final model: `val_auc` by epoch. Mean over seeds (line) and ±1 standard deviation (band, where two or more seeds exist). [PDF](figures/final-auc-curves.pdf)

![Final model: val_loss by epoch](figures/final-loss-curves.png)

Final model: `val_loss` by epoch. Mean over seeds (line) and ±1 standard deviation (band, where two or more seeds exist). [PDF](figures/final-loss-curves.pdf)

These numbers are also available as [CSV](tables/final.csv), [Markdown](tables/final.md) and [LaTeX](tables/final.tex).
<!-- labmind:end results -->

### Registered readouts at the final weights

The tables and curves generated above read each run at the epoch of its best val AUC, the default of the reporting
tool (I004). The registered checkpoint of this study is the final weights, which the readouts
`analysis/i002_screen_readout.py` (the screen) and `analysis/i002_confirm_readout.py` (the confirmation), each
written and tested on fake runs before its runs started, read from `eval/val.json`. Every number below comes from
those readouts or from `analysis/i002_screen_diagnosis.py` and `analysis/i002_confirm_diagnosis.py`. The two
readings differ most for the dropout arms, whose best epochs reach val AUC 0.8460 and 0.8361 while their final
weights give a constant output, and for E019, whose generated val BCE of 0.4178 is read at epochs 108, 94 and 107.

#### Screen (E011-E018)

Final weights on the validation split, seeds 1-3 per arm (mean ± sample SD; differences paired by seed):

| Arm | Record | val BCE | Arm − control, seeds 1, 2, 3 | val AUC | Rule (E011) |
| :-- | :-- | --: | --: | --: | :-- |
| control, weight decay 1e-4 | E011 | 0.46016 ± 0.00638 | | 0.87137 ± 0.00037 | inconclusive (own rule) |
| weight decay 1e-3 | E012 | 0.44990 ± 0.00223 | −0.01005, −0.00603, −0.01471 | 0.87347 ± 0.00065 | inconclusive |
| weight decay 1e-2 | E013 | 0.43990 ± 0.00329 | −0.02220, −0.01177, −0.02679 | 0.87847 ± 0.00178 | supported |
| weight decay 2e-2 | E014 | 0.42623 ± 0.00081 | −0.03225, −0.02933, −0.04020 | 0.88374 ± 0.00038 | supported |
| dropout 0.1 | E015 | 0.69132 | +0.23272, +0.23662, +0.22414 | 0.50000 | refuted (collapse) |
| dropout 0.2 | E016 | 0.69132 | +0.23272, +0.23663, +0.22414 | 0.50000 | refuted (collapse) |
| symmetry copies | E017 | 0.43789 ± 0.00158 | −0.01897, −0.01720, −0.03063 | 0.87700 ± 0.00069 | supported |
| cut-out | E018 | 0.44047 ± 0.00036 | −0.01799, −0.01396, −0.02711 | 0.87421 ± 0.00020 | supported |

Under E011's rule an arm passes when its mean val BCE lies below the control's by more than 0.01277 (twice the
control's seed SD of 0.00638), it is lower in all three seed pairs, and its mean val AUC is at least 0.87100 (the
control's mean minus one seed SD). Four arms pass: weight decay 1e-2 (E013) and 2e-2 (E014), symmetry copies (E017)
and cut-out (E018). Weight decay 1e-3 (E012) is lower in every pair, but its mean drop of 0.01026 falls short of the
margin. E014 passes with the largest drop, 0.03393, and the largest AUC gain, +0.01238 ± 0.00074 over the three
pairs, so it is the decay candidate of E012-E014. Both dropout arms collapsed: every seed ends with one score for all
validation rows (val AUC 0.50000; val BCE 0.69132, the entropy of the 53% base rate). The rule reads them as
refuted, but these runs measure a training failure, not the effect of dropout on memorization: their val AUC peaked
at epochs 2-3 (0.834-0.848) and fell to 0.5 by epochs 5-7, after rises of the training loss, and they ended with a
whole hidden layer dead and AdamW's second-moment estimates at zero, the signature of the collapses in I003, which now
holds this evidence.

![Final-weights val BCE and val AUC of every arm of the I002 screen](figures/i002-screen-final-weights.png)

Final weights of the I002 screen on the validation split: val BCE (a) and val AUC (b) of each arm. Small dots are
seeds 1-3, the large dot and whisker the mean ± one seed SD; the dashed line marks the control's mean, the
dash-dotted line the rule's threshold in (a) (control mean − 2 seed SD) and its floor in (b) (control mean − 1 seed
SD). The dropout arms lie off both axes (constant output). [PDF](figures/i002-screen-final-weights.pdf)

Within 40 epochs the curves cannot separate a removed decline from a delayed one. The control peaks at epochs 23-29,
and its val BCE then rises by 0.009-0.021 to the stop. Stronger decay moves the peak later: to epochs 26-28 at 1e-3,
30-32 at 1e-2 and 38-39 at 2e-2. E013 still declines after its peak (peak minus final val AUC 0.0016-0.0025, against
the control's 0.0011-0.0012), while E014, E017 and E018 are flat at the stop. After epoch 35, however, the learning
rate is at most 4% of its peak, and over epochs 30-40 E014's training BCE falls by 0.021-0.022 while its val BCE falls
by 0.003-0.005: its train-val gap grows by 0.017-0.019, as fast as the control's (0.013-0.028). The rerun of E014 at
120 epochs registered in E011 and E014 (E019, section 5) decides between the two readings.

![Validation curves of every arm of the I002 screen](figures/i002-screen-curves.png)

Validation curves of the I002 screen: val AUC (a, c) and val BCE (b, d) per epoch for every arm, mean over seeds 1-3
with the seed range as a band. Panels (c) and (d) show epochs 10-40 without the dropout arms, which reach a constant
output by epochs 5-7. [PDF](figures/i002-screen-curves.pdf)

Most of E014's gain is neither calibration nor a few events. Isotonic recalibration fitted on the validation rows
themselves, an upper bound on what a monotone recalibration can remove, keeps 0.0206 of its 0.0339 BCE drop (61%),
against 54% for E013, 43% for E017, 30% for E012 and 28% for E018. Only 31% of E014's BCE gain comes from the 3,110
validation events (0.62%) on which the control's logits are extreme; its largest absolute logit is 29-88 against
2,708-8,269 for the control. In all 93 validation slices examined (deciles of the seven high-level masses, of the
lepton pT and of the missing transverse energy, and the three b-tag multiplicities) E014's val AUC exceeds the
control's in every seed pair, by 0.0086 to 0.0191; over the slices its gain correlates at +0.90 with the lead of
E003's DN over the control and closes a median 108% of it. Its fixed-weight gap, the val BCE minus the BCE of the same
weights on 500,000 training rows, halves from 0.0534 to 0.0258 but stays four to six times the DN's (0.0045-0.0063).
Weight decay of 1e-2 or more also changes the trained network: the control's hidden layers 1-5 end with 0, 8-14,
30-37, 80-83 and 96-97% dead units, against at most 6% in any layer at 1e-2 and none at 2e-2, and E013 fits the
training rows better than the control (fixed-weight training BCE 0.387-0.389 against 0.4065-0.4070). Part of the
decay gain may therefore be capacity regained rather than regularization; the screen does not separate the two.

E011 is inconclusive under its own rule. Its seeds 1 and 2 reproduce E007's bit for bit at every epoch, so training
on this GPU is deterministic for this configuration and the seed SD is the whole run-to-run variation. At the stop,
however, the 5-epoch weight EMA lowers the control's val BCE by 0.0054-0.0122, against a predicted bound of 0.003,
and raises its val AUC by 0.0010 in each seed, about 85% of the control's post-peak AUC loss; the 1-epoch EMA stays
within 0.0014. As registered, the control's three seeds remain the comparator. Every passing arm's final weights
also lie below the control's 5-epoch EMA in every seed (E014 by 0.024-0.028), and for E014 the EMAs change the val
BCE by −0.0009 to +0.0003.

The rigor review recomputed every mean, SD and paired difference from the runs' evaluation files and accepted the
four passes with caveats. Seven arms share one three-seed control, so a pass marks a candidate rather than an
established effect: with no real effect the rule passes at least one of seven arms about one time in seven, in a
simulation of the rule as coded. On the issue metric only E014 stays near p = 0.05 after a Holm correction over the
seven arms (Welch 0.053, paired t 0.045); the val AUC gains of all four passing arms survive it (Holm-adjusted Welch
p ≤ 0.03, paired DeLong z ≥ 11 in every seed). The control's SD comes mostly from a few extreme logits of seed 3: its
val BCE exceeds the loss clipped at 16.1 nats per row by 0.0074, 0.0037 and 0.0173 in seeds 1-3, and E014's by 0,
yet every passing arm stays below the control in all three seeds on the clipped loss and after recalibration. The
review did not accept that decay removes the decline, for the reasons above, nor an unmeasured combination of fixes
as the final model. On validation E014 is level with E003's DN (four hidden layers of 300 tanh units, 843-893
epochs): val AUC 0.88374 ± 0.00038 against 0.88307 ± 0.00178 (difference +0.0007, Welch p = 0.46, 95% CI −0.0015 to
+0.0029) and val BCE 0.42623 against 0.42595, after 40 passes over the training rows instead of 843-893 and 0.41-0.50
h per seed instead of 12.6-17.9 h (epochs 1-200 included) on this GPU. It was selected among seven arms on these
validation rows and has no test evaluation.

#### Confirmation (E019-E021)

The confirmation (queue q010, seeds 1-3, run alone from 21:58 CST on 2026-12-14 to 04:12 CST on 2026-12-15) tested,
against E014 on the same seeds, what the screen left open: whether weight decay 2e-2 removes the decline or delays
it past epoch 40 (E019, E014's configuration trained for 120 epochs), whether a stronger decay does better (E020,
4e-2), and whether symmetry copies add to the decay (E021). E019 also held the rule, fixed before the runs, that
picks the final configuration among E014 and E019-E021: the lowest mean final-weights val BCE among the arms whose
mean val AUC reaches 0.88336 (E014's mean minus one seed SD), an arm within 0.00162 of the lowest (twice E014's val
BCE seed SD) being tied with it and a tie going to the cheaper arm.

Final weights on the validation split, seeds 1-3 per arm (mean ± sample SD; differences paired by seed):

| Arm | Record | val BCE | Arm − E014, seeds 1, 2, 3 | val AUC | Rule |
| :-- | :-- | --: | --: | --: | :-- |
| weight decay 2e-2, 40 epochs (comparator) | E014 | 0.42623 ± 0.00081 | | 0.88374 ± 0.00038 | supported in the screen |
| weight decay 2e-2, 120 epochs | E019 | 0.42072 ± 0.00327 | −0.00234, −0.00470, −0.00950 | 0.88875 ± 0.00183 | inconclusive |
| weight decay 4e-2, 40 epochs | E020 | 0.44127 ± 0.00134 | +0.01496, +0.01455, +0.01561 | 0.87364 ± 0.00084 | refuted |
| weight decay 2e-2 and symmetry copies, 40 epochs | E021 | 0.42693 ± 0.00579 | +0.00724, −0.00127, −0.00388 | 0.88288 ± 0.00346 | refuted |

E019's rule asked whether the decline is removed (in every seed the final-weights val BCE within 0.002 of the run's
lowest and the val AUC within 0.0005 of its peak) or delayed (a three-seed mean above 0.005 or above 0.001). Its
final weights end 0.00405, 0.00509 and 0.00273 above their lowest val BCE (epochs 96, 96, 93) and 0.00058, 0.00097
and 0.00038 below their peak val AUC (epochs 108, 94, 107), means of 0.00396 and 0.00065: neither, so the rule reads
inconclusive. E020 is refuted: its mean val BCE lies 0.01504 above E014's, lower in no seed pair, and its val AUC
falls below the floor in every seed. E021 is refuted as worded, its mean val BCE not being below E014's, but the
rule detected no gain rather than a loss: seeds 2 and 3 lie below E014 and seed 1 alone above it (Welch p 0.85 for
the mean difference of +0.00070). Only E014 and E019 reach the AUC floor, and E019's mean val BCE is lower by
0.00551, outside the tie band, so E019 is the final configuration. The readout marks E019 as tied because the tie
set of the lowest arm contains that arm itself; no other arm lies within the band.

Paired by seed, E019 lies 0.00551 ± 0.00365 below E014 in val BCE (paired t p 0.12) and 0.00500 ± 0.00196 above it
in val AUC (paired t p 0.048). Both p-values are descriptive: seeds 1-3 chose E014 from seven arms and then E019
from four. E019 also trains three times as long, 120 epochs against 40 and 1.23-1.25 against 0.41-0.50 active hours
per seed. Its gain survives isotonic recalibration in every seed (−0.00443, −0.00729, −0.01120 in recalibrated val
BCE) and is spread over the input space: E019's val AUC exceeds E014's in all three seed pairs in 87 of 93
validation slices (median +0.0054), most in deciles 9-10 of m_jj (+0.0105, +0.0102) and 7-9 of m_bb. The exception
is the 0.9% of validation events without a b-tagged jet, where E019 loses 0.0095 in every pair while its training
BCE there is 0.057 lower than E014's (fixed-weight gap +0.153 against +0.056), a local memorization of a sparse
category. By band of false-positive rate the AUC gain comes from rates above 0.01; below 0.01 it is −0.00004.

![Where E019 gains over E014](figures/i002-confirm-e019-gain-by-slice.png)

Where E019 gains over E014 on the validation split, final weights. (a) E019 minus E014 val AUC within each slice
(deciles of the seven masses, of the lepton pT and of the missing transverse energy; b-tag counts 0, 1 and 2), mean
of the three seed pairs with their range; dashes mark E003's DN minus E014. (b) E019 minus E014 contribution to the
AUC by band of false-positive rate, one dot per seed pair, with a bar at the mean.
[PDF](figures/i002-confirm-e019-gain-by-slice.pdf)

The curves show where the decline went. E019's live weights reach their lowest val BCE at epochs 93-96, when the
learning rate is 10-12% of its peak, and its fixed-weight val-train gap grows to +0.042 to +0.047 by epoch 120,
against +0.025 to +0.027 for E014 at epoch 40. A post hoc reading of the 1-epoch weight EMA, logged at 63-74
validation readouts per run and not part of E019's rule, shows the decline more fully: the EMA is best at epochs 88,
86 and 85 (val AUC 0.89125, 0.89449, 0.89478; learning rate 17-20% of its peak), and by epoch 120 it has lost
0.0042-0.0054 in val AUC and gained 0.0111-0.0137 in val BCE, meeting the live weights. The live weights' rule
missed most of this because their own improvement, as their iterate noise shrank with the learning rate, offset the
decline: at the EMA's best epochs they read 0.88537, 0.88894 and 0.88784, below their own final values. With weight
decay 2e-2 the decline therefore sets in late in the anneal and is not removed. The EMA's best sits late in the anneal
at both lengths, at epochs 32-33 of 40 for E014 (8-10% of the peak learning rate) and 85-88 of 120 for E019
(17-20%), so it moves with the schedule, where at decay 1e-4 the
live peak stayed at a fixed number of passes (E009, epochs 16-18 at both lengths). Part of the EMA's fall may be a
lost averaging benefit rather than memorization; the training BCE of the EMA at its best epoch, which would separate
the two, was not measured.

![Validation curves of the I002 confirmation](figures/i002-confirm-e019-curves.png)

Validation curves of the I002 confirmation, live weights: val AUC (a) and val BCE (b) per epoch for the control
(E011, weight decay 1e-4, 40 epochs), E014 (weight decay 2e-2, 40 epochs) and E019 (weight decay 2e-2, 120 epochs),
mean over seeds 1-3 with the seed range as a band. Panels (c) and (d) show E019 over epochs 60-120: each seed's live
weights (solid), its logged 1-epoch weight EMA (dotted), its peak val AUC or lowest val BCE (dot), and E014's final
weights (mean of three seeds, dashed). [PDF](figures/i002-confirm-e019-curves.pdf)

In form the late rise is milder than the control's. From the weights at the first stop signal of the
early-stopping monitor (epochs 103-106) to the final weights the val BCE rises by 0.0011-0.0021, of which
0.0012-0.0016 is calibration (the Platt slope falls from 0.89-0.90 to 0.855-0.869) and −0.0001 to +0.0008 ranking,
while the training AUC rises by 0.0027-0.0042. The rise is spread over the bulk of the scores, 27 of 30 logit
deciles worsening, and the largest absolute logit is 40-43, against 2,708-8,269 for the control.

![E019's late rise in val BCE](figures/i002-confirm-e019-late-rise.png)

E019's late rise in val BCE. (a) Change from the weights at the first stop signal of the early-stopping monitor
(epochs 103-106) to the final weights at epoch 120, in val BCE, in its ranking part (isotonic-recalibrated BCE) and
calibration part, and in fixed-weight training BCE, one dot per seed; squares show E014 from its best epoch (38-39)
to epoch 40. (b) Density of seed 2's validation logits by class at epochs 106 and 120, log scale. (c) Val BCE at the
1-epoch EMA's lowest readout (open), at the live weights' lowest (small) and at the final weights (filled), against
the epoch as a fraction of the schedule, for E019 and E014. [PDF](figures/i002-confirm-e019-late-rise.pdf)

A stronger decay fails in another way. At 4e-2 the running training BCE returns to the entropy of the base rate
several times in epochs 5-18 in all three seeds, the val AUC falls below 0.6 at epochs 6, 8 and 13 (seed 2) and 5-9
and 12 (seed 3), and each time training recovers. The final weights are underfit rather than overfit, with a
fixed-weight gap of +0.004 and a val BCE still falling by 0.0034-0.0054 over the last five epochs. At the peak
learning rate decay alone shrinks the weights to 0.21 of their size per epoch, against 0.46 at 2e-2. These collapses
are I003's failure, the first with a recovery, and are recorded there.

![Training of E020](figures/i002-confirm-e020-instability.png)

Training of E020 (weight decay 4e-2) against E014 (2e-2), 40 epochs, seeds 1-3. (a) Running training BCE (means over
2,000 steps, log scale), one line per seed, with the entropy of the base rate dashed. (b) Val AUC of the live
weights per seed. (c) Val BCE of the live weights (solid) and of the 5-epoch EMA (dashed); EMA values above 0.72 are
cut off. (d) Factor by which decay alone shrinks the weight matrices per epoch, exp(−lr × wd × 9,765), over the
schedule. [PDF](figures/i002-confirm-e020-instability.pdf)

E021's seed 1 shows no instability: its largest rise of the training loss within an epoch is +0.0017, no unit is
dead and its weight norm is ordinary. It fits more slowly from epoch 10 on, in every one of the 93 validation slices,
and the same seed, which shares its initial weights and data order across arms, also lags in E014 and E017. Three
seeds cannot tell one slow draw from a heavier tail of the seed distribution under the combination.

![Seed 1 against seeds 2 and 3](figures/i002-confirm-e021-seed1.png)

Seed 1 minus the mean of seeds 2 and 3, per epoch, in (a) val BCE, (b) val AUC and (c) running training BCE, for
E014, E017 and E021. Seeds share initial weights and data order across arms; E017 and E021 also share their symmetry
draws. [PDF](figures/i002-confirm-e021-seed1.pdf)

The rigor review recomputed every value from the runs' evaluation files and accepted the three verdicts and the
choice of E019, with caveats: the p-values above are descriptive; the EMA reading is post hoc and exploratory; and
E019's selection seeds lie 0.0057 above E003's DN on validation (0.88875, n 3, against 0.88307, n 5), a reading on
seeds that chose the configuration twice, at 7-10% of the DN's active GPU time per seed (1.23-1.25 against 12.6-17.9
hours) and with 3.8 times its parameters (1,065,985 against 279,901), not a claim. The final model (section 5)
retrains E019's configuration with fresh seeds.

## 5. Best fix and final model
The confirmation chose weight decay 2e-2 trained for 120 epochs (E019) by the rule it registered before its runs:
the lowest mean final-weights val BCE among the arms that kept the val AUC floor, with no other arm within the tie
band (section 4). The final configuration is therefore the control's network and optimizer (five hidden layers of
512 SiLU units, AdamW at a peak learning rate of 4e-3, batch 1024, one warm-up epoch and then a cosine decay to
1e-5) with decoupled weight decay 2e-2 instead of 1e-4, trained for 120 epochs instead of 40 on the 10 million
training rows of the authors' split (`configs/modern/i002_wd2e-2_120ep.yaml`). No other fix passed its rule, so
nothing is combined with it.

The final model (E022) trains this configuration with five fresh seeds, 4 to 8; seeds 1-3 chose it twice and are
not reused. Its configuration, `configs/modern/i002_final.yaml`, adds two runtime settings that leave training
bit-identical in the tests: the 1-epoch weight EMA is evaluated on validation after every epoch, and its weights at
their best val AUC are kept as a checkpoint (`checkpoints/ema1_best.pt`). The runs keep E019's training hash,
e436bf34ef.

The second setting follows from a post hoc reading of E019 (section 4): its EMA peaked at epochs 85-88 at a mean val
AUC of 0.89351 and had lost 0.0042-0.0054 of it by epoch 120, a decline that the final weights hid. E022 registered
four rules before any of its runs. Rule 1 compares the final weights' val BCE with the control's, as every arm of
the study was judged. Rule 2 tests 120 against 40 epochs (E014) on the fresh seeds. Rule 3 measures, on the EMA and
with E019's thresholds, the decline that remains, and decides between resolved and mitigated. Rule 4 chooses the
checkpoint, applying candidate 5 of section 2 as a readout: the EMA at its best val AUC if it beats the final
weights by at least 0.001 in every seed and by more than 0.002 on the mean, the final weights otherwise. With the
user's agreement, a weight average chosen on validation in this way counts as the final model in comparisons with
the paper, and each such comparison states it. On E003's DN the same readout adds only 0.00005-0.00009 to the val
AUC, so for that network the two checkpoint policies nearly coincide.

E022 predicts that rule 1 passes, that rule 3 finds the decline delayed rather than removed, which would leave I002
mitigated, and that rule 4 keeps the EMA, with a mean val AUC of 0.890-0.896 at epochs 80-98.

The test evaluation was registered with the rules. It runs once, after the validation readout has been committed,
on the checkpoint that rule 4 chooses, with a reason that names that checkpoint. The five test AUCs are compared
with E003's DN by Welch's t-test, with the DN of Table 1 on the complete features (0.885 ± 0.002, mean and standard
deviation over five random initializations) and with the network labelled "DN 6 layers" in Supplementary Table 3 of
the Supplementary Information (five hidden layers of 300 units in our count; 0.893 on the complete features, a
single value without a stated spread or run count, treated as exact) [@Baldi2014Searching]. "Above 0.893" requires
p < 0.05, which with a seed SD near 0.002 needs a five-seed mean above about 0.8955. Objective 2 of the task is
claimed only if, in addition, the mean lies above our own five-seed measurement of that network (E004) and the
rigor review accepts the claim. The compute is stated with every comparison: 1,065,985 parameters against 279,901
for E003's DN and 370,201 for "DN 6 layers"; 120 epochs at batch 1024 against 843-893 at batch 100; about 1.25
active hours per seed against 12.6-17.9 for E003.

The five runs form queue q011, about 6.3 hours on this machine, after a short check on the GPU that the new settings
leave training unchanged. The final model's checkpoints will be in `runs/i002-final/e436bf34ef-s4` to `-s8`.

## 6. Discussion and limitations
<!-- Why the fix works (the mechanism), when it should not be expected to, the largest threat to validity and what
would remove it, open questions. Delete this comment when done. -->

## 7. What changed in memory
The screen's records E011-E018 are completed with their results, per-seed tables and analyses: E011 and E012
inconclusive, E013, E014, E017 and E018 supported, E015 and E016 refuted with the collapse noted. E019 (E014 at 120
epochs), E020 (weight decay 4e-2) and E021 (weight decay 2e-2 with symmetry copies) were opened before their runs,
with E014 as their baseline; E019 also holds the rule that chooses the final configuration. In
I002-modern-mlp-peaks-early-then-memorizes the candidate fixes are marked as tested, the Resolution holds the screen's
outcome and the rigor review's caveats, and the phase moved to selection with the status still investigating.
I003-deep-modern-mlp-collapses-to-constant now covers the dropout arms (8 of 8 runs with a trigger collapsed) and its
title names both triggers. I004-labmind-tables-read-best-epoch-not-final records that the generated tables read the
best epoch. Four project technique notes record the screen's evidence:
stronger-decoupled-weight-decay-under-adamw-against-multi-ep (helps),
training-on-random-symmetry-copies-of-collider-events-azimut (helps),
cut-out-on-tabular-inputs-masking-a-random-subset-of-feature (helps, mostly calibration) and
dropout-under-adamw-at-a-high-learning-rate-in-an-unnormaliz (hurts: the runs collapsed). The lesson
deep-unnormalized-silu-mlp-dies-under-adamw gained the dropout evidence and stays a hypothesis; the troubleshooting
lesson of this issue waits for E019. The cards arxiv:2405.13698, arxiv:1711.05101, arxiv:2002.01427, arxiv:2106.11189
and arxiv:1706.05394 record the screen's results under Ideas to test. The agenda's Current best lists E014 as the best
modern configuration, level with E003 on validation, and its Decision log records the choice of E014 and the
registered confirmation before any final model.

After the confirmation (2026-12-15), E019, E020 and E021 are completed with their results, per-seed tables and the
analyst's diagnosis: E019 inconclusive and chosen as the final configuration, E020 and E021 refuted. In
I002-modern-mlp-peaks-early-then-memorizes the Diagnosis gained the confirmation (the decline sets in late in the
anneal and is not removed), Candidate fixes 1, 2 and 5 are marked as tested or chosen, and the Resolution records
q010's outcome, the rigor review's caveats and the final model E022. I003-deep-modern-mlp-collapses-to-constant
records weight decay 4e-2 as a third trigger, the first with a recovery, and its title names it. The technique
notes on stronger decoupled weight decay (helps; E019 and E020 added, the optimum bracketed between 1e-2 and 4e-2)
and on symmetry copies (helps on its own, no measurable effect on top of decay 2e-2) gained their results. The
lesson deep-unnormalized-silu-mlp-dies-under-adamw now covers strong decay as a trigger with recovery; the lessons
deferred-early-stopping-countdown-stops-at-min-epochs, patience-10-early-stopping-fires-on-validation-noise and
late-checkpoint-weight-average-probes-sgd-noise-floor gained scope notes from E019 and E020; and the new lesson
read-annealed-adamw-decline-on-a-weight-ema (hypothesis) records why the decline should be read on a weight EMA.
The agenda lists E019 under Current best as I002's final configuration on validation, moves q010 to the finished
queues, and records in its Decision log the confirmation and the user's decision that the final model keeps the
1-epoch EMA at its best validation AUC when it beats the final weights by a registered margin. The troubleshooting
lesson of this issue waits for E022.

## Reproducibility
<!-- labmind:begin provenance -->
Each run directory (`runs/<run id>/`, kept out of git) holds the run's exact config (`config.yaml`), its environment record (`meta.json`), its metrics and its checkpoints; `memory/experiments/runs.jsonl` keeps one compact record per run in git.

### Runs

| Run | Seed | State | Epochs | Training time | Code (git) | Device |
| :-- | --: | :-- | --: | --: | :-- | :-- |
| `i002-control/427d380b5e-s1` | 1 | completed | 40 | 23m12s | `ade3ab631e` | mps |
| `i002-control/427d380b5e-s2` | 2 | completed | 40 | 24m43s | `ade3ab631e` with uncommitted changes | mps |
| `i002-control/427d380b5e-s3` | 3 | completed | 40 | 24m44s | `ade3ab631e` with uncommitted changes | mps |
| `i002-wd1e-3/5684e72559-s1` | 1 | completed | 40 | 29m46s | `ade3ab631e` with uncommitted changes | mps |
| `i002-wd1e-3/5684e72559-s2` | 2 | completed | 40 | 24m08s | `ade3ab631e` with uncommitted changes | mps |
| `i002-wd1e-3/5684e72559-s3` | 3 | completed | 40 | 23m38s | `ade3ab631e` with uncommitted changes | mps |
| `i002-wd1e-2/352ab05af7-s1` | 1 | completed | 40 | 32m03s | `ade3ab631e` with uncommitted changes | mps |
| `i002-wd1e-2/352ab05af7-s2` | 2 | completed | 40 | 26m10s | `ade3ab631e` with uncommitted changes | mps |
| `i002-wd1e-2/352ab05af7-s3` | 3 | completed | 40 | 24m56s | `ade3ab631e` with uncommitted changes | mps |
| `i002-wd2e-2/87a97516e5-s1` | 1 | completed | 40 | 29m48s | `ade3ab631e` with uncommitted changes | mps |
| `i002-wd2e-2/87a97516e5-s2` | 2 | completed | 40 | 25m58s | `ade3ab631e` with uncommitted changes | mps |
| `i002-wd2e-2/87a97516e5-s3` | 3 | completed | 40 | 24m36s | `ade3ab631e` with uncommitted changes | mps |
| `i002-dropout01/8ee4930a6d-s1` | 1 | completed | 40 | 30m51s | `ade3ab631e` with uncommitted changes | mps |
| `i002-dropout01/8ee4930a6d-s2` | 2 | completed | 40 | 26m09s | `ade3ab631e` with uncommitted changes | mps |
| `i002-dropout01/8ee4930a6d-s3` | 3 | completed | 40 | 25m25s | `ade3ab631e` with uncommitted changes | mps |
| `i002-dropout02/ead20ff4ea-s1` | 1 | completed | 40 | 31m20s | `ade3ab631e` with uncommitted changes | mps |
| `i002-dropout02/ead20ff4ea-s2` | 2 | completed | 40 | 25m56s | `ade3ab631e` with uncommitted changes | mps |
| `i002-dropout02/ead20ff4ea-s3` | 3 | completed | 40 | 25m45s | `ade3ab631e` with uncommitted changes | mps |
| `i002-symmetry/94f061ec2c-s1` | 1 | completed | 40 | 24m31s | `ade3ab631e` with uncommitted changes | mps |
| `i002-symmetry/94f061ec2c-s2` | 2 | completed | 40 | 23m54s | `ade3ab631e` with uncommitted changes | mps |
| `i002-symmetry/94f061ec2c-s3` | 3 | completed | 40 | 23m09s | `ade3ab631e` with uncommitted changes | mps |
| `i002-cutout/c388524511-s1` | 1 | completed | 40 | 32m05s | `ade3ab631e` with uncommitted changes | mps |
| `i002-cutout/c388524511-s2` | 2 | completed | 40 | 30m49s | `ade3ab631e` with uncommitted changes | mps |
| `i002-cutout/c388524511-s3` | 3 | completed | 40 | 31m24s | `ade3ab631e` with uncommitted changes | mps |
| `i002-wd2e-2-120ep/e436bf34ef-s1` | 1 | completed | 120 | 1h14m | `bedfa259ad` with uncommitted changes | mps |
| `i002-wd2e-2-120ep/e436bf34ef-s2` | 2 | completed | 120 | 1h14m | `bedfa259ad` with uncommitted changes | mps |
| `i002-wd2e-2-120ep/e436bf34ef-s3` | 3 | completed | 120 | 1h13m | `bedfa259ad` with uncommitted changes | mps |
| `i002-wd4e-2/c7116377e7-s1` | 1 | completed | 40 | 24m47s | `bedfa259ad` with uncommitted changes | mps |
| `i002-wd4e-2/c7116377e7-s2` | 2 | completed | 40 | 24m51s | `bedfa259ad` with uncommitted changes | mps |
| `i002-wd4e-2/c7116377e7-s3` | 3 | completed | 40 | 24m38s | `bedfa259ad` with uncommitted changes | mps |
| `i002-wd2e-2-symmetry/5d777b19e9-s1` | 1 | completed | 40 | 25m30s | `bedfa259ad` with uncommitted changes | mps |
| `i002-wd2e-2-symmetry/5d777b19e9-s2` | 2 | completed | 40 | 25m32s | `bedfa259ad` with uncommitted changes | mps |
| `i002-wd2e-2-symmetry/5d777b19e9-s3` | 3 | completed | 40 | 25m15s | `bedfa259ad` with uncommitted changes | mps |

### Configurations

| Config hash | Config file | Overrides |
| :-- | :-- | :-- |
| `427d380b5e` | `configs/modern/i002_control.yaml` | none |
| `5684e72559` | `configs/modern/i002_wd1e-3.yaml` | none |
| `352ab05af7` | `configs/modern/i002_wd1e-2.yaml` | none |
| `87a97516e5` | `configs/modern/i002_wd2e-2.yaml` | none |
| `8ee4930a6d` | `configs/modern/i002_dropout0.1.yaml` | none |
| `ead20ff4ea` | `configs/modern/i002_dropout0.2.yaml` | none |
| `94f061ec2c` | `configs/modern/i002_symmetry.yaml` | none |
| `c388524511` | `configs/modern/i002_cutout.yaml` | none |
| `e436bf34ef` | `configs/modern/i002_wd2e-2_120ep.yaml` | none |
| `c7116377e7` | `configs/modern/i002_wd4e-2.yaml` | none |
| `5d777b19e9` | `configs/modern/i002_wd2e-2_symmetry.yaml` | none |

### Re-running the experiments

Run ids are functions of config and seed, so in a clone at the recorded commit these commands re-create the runs; finished runs are skipped.

```
labmind queue run queue/q008-i002-screen.yaml
labmind queue run queue/q009-i002-augment.yaml
labmind queue run queue/q010-i002-confirm.yaml
labmind queue run queue/q011-i002-final.yaml
```

### Software and hardware

Software: Python 3.14.3, numpy 2.4.4, pandas 3.0.2, pyyaml 6.0.3, scikit-learn 1.8.0, scipy 1.17.1, torch 2.11.0 (33 runs). Hardware: Apple M5, Apple GPU (MPS) (33 runs). 32 runs started from a working tree with uncommitted changes; each of those run directories holds the exact diff as `code.diff`.

### Test-set evaluations

None of these runs has been evaluated on the test set (9 test-set evaluations in the whole project, from `memory/experiments/test_ledger.jsonl`).
<!-- labmind:end provenance -->

## References
<!-- labmind:begin references -->
The text cites 19 papers, listed in order of first citation; every entry comes from a paper card, and the BibTeX entries are in [references.bib](references.bib).

- Ilya Loshchilov and Frank Hutter (2017). *Decoupled Weight Decay Regularization*. ICLR 2019. [arXiv:1711.05101](https://arxiv.org/abs/1711.05101). BibTeX key `Loshchilov2017Decoupled`; paper card [arxiv:1711.05101](../../memory/literature/papers/arxiv-1711.05101.md).
- Pierre Baldi, Peter Sadowski, and Daniel Whiteson (2014). *Searching for Exotic Particles in High-Energy Physics with Deep Learning*. Nature Communications 5, 4308 (2014). [arXiv:1402.4735](https://arxiv.org/abs/1402.4735). [doi:10.1038/ncomms5308](https://doi.org/10.1038/ncomms5308). BibTeX key `Baldi2014Searching`; paper card [arxiv:1402.4735](../../memory/literature/papers/arxiv-1402.4735.md).
- Xi Wang and Laurence Aitchison (2024). *How to set AdamW's weight decay as you scale model and dataset size*. ICML 2025. [arXiv:2405.13698](https://arxiv.org/abs/2405.13698). BibTeX key `Wang2024HowTS`; paper card [arxiv:2405.13698](../../memory/literature/papers/arxiv-2405.13698.md).
- David Holzmüller, Léo Grinsztajn, and Ingo Steinwart (2024). *Better by Default: Strong Pre-Tuned MLPs and Boosted Trees on Tabular Data*. NeurIPS 2024 (arXiv comment). [arXiv:2407.04491](https://arxiv.org/abs/2407.04491). BibTeX key `Holzmller2024Better`; paper card [arxiv:2407.04491](../../memory/literature/papers/arxiv-2407.04491.md).
- Konwoo Kim, Suhas Kotha, Percy Liang, et al. (2025). *Pre-training under infinite compute*. ICLR 2026. [arXiv:2509.14786](https://arxiv.org/abs/2509.14786). BibTeX key `Kim2025PretrainingUI`; paper card [arxiv:2509.14786](../../memory/literature/papers/arxiv-2509.14786.md).
- Zhao-Yu Zhang, Xiang-Rong Sheng, Yujing Zhang, et al. (2022). *Towards Understanding the Overfitting Phenomenon of Deep Click-Through Rate Prediction Models*. CIKM 2022. [arXiv:2209.06053](https://arxiv.org/abs/2209.06053). BibTeX key `Zhang2022TowardsUT`; paper card [arxiv:2209.06053](../../memory/literature/papers/arxiv-2209.06053.md).
- Shuxiao Chen, Edgar Dobriban, and Jane H Lee (2019). *A Group-Theoretic Framework for Data Augmentation*. JMLR 2020. [arXiv:1907.10905](https://arxiv.org/abs/1907.10905). BibTeX key `Chen2019A`; paper card [arxiv:1907.10905](../../memory/literature/papers/arxiv-1907.10905.md).
- Giles Chatham Strong (2020). *On the impact of selected modern deep-learning techniques to the performance and celerity of classification models in an experimental high-energy physics use case*. Mach. Learn. Sci. Tech. 1, 045006 (2020). [arXiv:2002.01427](https://arxiv.org/abs/2002.01427). [doi:10.1088/2632-2153/ab983a](https://doi.org/10.1088/2632-2153/ab983a). BibTeX key `Strong:2020mge`; paper card [arxiv:2002.01427](../../memory/literature/papers/arxiv-2002.01427.md).
- Devansh Arpit, Stanisław Jastrzębski, Nicolas Ballas, et al. (2017). *A Closer Look at Memorization in Deep Networks*. ICML 2017. [arXiv:1706.05394](https://arxiv.org/abs/1706.05394). BibTeX key `Arpit2017A`; paper card [arxiv:1706.05394](../../memory/literature/papers/arxiv-1706.05394.md).
- Hongyi Zhang, Moustapha Cisse, Yann N. Dauphin, et al. (2017). *mixup: Beyond Empirical Risk Minimization*. ICLR 2018. [arXiv:1710.09412](https://arxiv.org/abs/1710.09412). BibTeX key `Zhang2017mixupBE`; paper card [arxiv:1710.09412](../../memory/literature/papers/arxiv-1710.09412.md).
- Arlind Kadra, Marius Lindauer, Frank Hutter, et al. (2021). *Well-tuned Simple Nets Excel on Tabular Datasets*. NeurIPS 2021. [arXiv:2106.11189](https://arxiv.org/abs/2106.11189). BibTeX key `Kadra2021Welltuned`; paper card [arxiv:2106.11189](../../memory/literature/papers/arxiv-2106.11189.md).
- Daniel Morales-Brotons, Thijs Vogels, and Hadrien Hendrikx (2024). *Exponential Moving Average of Weights in Deep Learning: Dynamics and Benefits*. Transactions on Machine Learning Research 2024. [arXiv:2411.18704](https://arxiv.org/abs/2411.18704). BibTeX key `MoralesBrotons2024Exponential`; paper card [arxiv:2411.18704](../../memory/literature/papers/arxiv-2411.18704.md).
- Pavel Izmailov, Dmitrii Podoprikhin, Timur Garipov, et al. (2018). *Averaging Weights Leads to Wider Optima and Better Generalization*. UAI 2018. [arXiv:1803.05407](https://arxiv.org/abs/1803.05407). BibTeX key `Izmailov2018Averaging`; paper card [arxiv:1803.05407](../../memory/literature/papers/arxiv-1803.05407.md).
- Yury Gorishniy, Ivan Rubachev, Valentin Khrulkov, et al. (2021). *Revisiting Deep Learning Models for Tabular Data*. NeurIPS 2021 (arXiv comment). [arXiv:2106.11959](https://arxiv.org/abs/2106.11959). BibTeX key `Gorishniy2021Revisiting`; paper card [arxiv:2106.11959](../../memory/literature/papers/arxiv-2106.11959.md).
- Ashia C. Wilson, Rebecca Roelofs, Mitchell Stern, et al. (2017). *The Marginal Value of Adaptive Gradient Methods in Machine Learning*. NIPS 2017. [arXiv:1705.08292](https://arxiv.org/abs/1705.08292). BibTeX key `Wilson2017TheMV`; paper card [arxiv:1705.08292](../../memory/literature/papers/arxiv-1705.08292.md).
- Pierre Foret, Ariel Kleiner, Hossein Mobahi, et al. (2020). *Sharpness-Aware Minimization for Efficiently Improving Generalization*. ICLR 2021. [arXiv:2010.01412](https://arxiv.org/abs/2010.01412). BibTeX key `Foret2020Sharpnessaware`; paper card [arxiv:2010.01412](../../memory/literature/papers/arxiv-2010.01412.md).
- Pierre Baldi, Peter Sadowski, and Daniel Whiteson (2014). *Enhanced Higgs to $τ^+τ^-$ Searches with Deep Learning*. Phys. Rev. Lett. 114, 111801 (2015). [arXiv:1410.3469](https://arxiv.org/abs/1410.3469). [doi:10.1103/PhysRevLett.114.111801](https://doi.org/10.1103/PhysRevLett.114.111801). BibTeX key `Baldi2014Enhanced`; paper card [arxiv:1410.3469](../../memory/literature/papers/arxiv-1410.3469.md).
- Nitish Shirish Keskar, Dheevatsa Mudigere, Jorge Nocedal, et al. (2016). *On Large-Batch Training for Deep Learning: Generalization Gap and Sharp Minima*. ICLR 2017. [arXiv:1609.04836](https://arxiv.org/abs/1609.04836). BibTeX key `Keskar2016OnLT`; paper card [arxiv:1609.04836](../../memory/literature/papers/arxiv-1609.04836.md).
- Sheng Liu, Jonathan Niles-Weed, Narges Razavian, et al. (2020). *Early-Learning Regularization Prevents Memorization of Noisy Labels*. NeurIPS 2020. [arXiv:2007.00151](https://arxiv.org/abs/2007.00151). BibTeX key `Liu2020EarlyLearningRP`; paper card [arxiv:2007.00151](../../memory/literature/papers/arxiv-2007.00151.md).
<!-- labmind:end references -->

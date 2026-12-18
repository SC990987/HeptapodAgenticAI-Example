# BatchNorm MLP memorizes late in the cosine anneal: its 1-epoch EMA peaks at 0.37x the peak lr and loses 0.017 val AUC by epoch 120

<!-- labmind:begin facts -->
This report documents issue [I006-batchnorm-mlp-memorizes-late-in-the-cosi](../../memory/issues/I006-batchnorm-mlp-memorizes-late-in-the-cosi.md), which has status investigating and severity medium. The study is at step 3 of 6 of the fix workflow (fix experiments). Steps 1 and 2 are done (problem and evidence; fixes from the literature), and steps 4 to 6 remain (best fix and memory update; final model; final report).

The problem is measured by `val_auc_ema1_drop` (lower is better), read at the checkpoint that `val_auc` selects. The primary metric is `val_auc` (higher is better), and models are selected on validation data only. The study's experiments are [E035](../../memory/experiments/E035-i006-screen-control-batchnorm-mlp-weight.md) (screening, queued), [E036](../../memory/experiments/E036-i006-screen-weight-decay-8e-2-on-all-six.md) (screening, queued), [E037](../../memory/experiments/E037-i006-screen-weight-decay-8e-2-on-the-hid.md) (screening, queued), [E038](../../memory/experiments/E038-i006-screen-weight-decay-8e-2-on-the-out.md) (screening, queued), and [E039](../../memory/experiments/E039-i006-screen-corrected-decay-adamc-on-the.md) (screening, queued).

The tables, figures, reproducibility record and references are generated from the run records and memory by `labmind writeup I006-batchnorm-mlp-memorizes-late-in-the-cosi` (labmind 0.2.0, 2026-12-17); the rest of the text is kept when they are refreshed.
<!-- labmind:end facts -->

## Summary
<!-- Written last, three to six sentences, for a reader who opens nothing else: the problem and its size, its
cause, the fix and the paper it came from, its effect with uncertainty on the issue metric and on the primary
metric, and the final model's result. This paragraph becomes the abstract. Delete this comment when done. -->

## 1. Problem and evidence
<!-- labmind:begin evidence -->
The issue also cites [E028](../../memory/experiments/E028-final-model-of-i003-i002-s-final-configu.md), [E029](../../memory/experiments/E029-batchnorm-at-weight-decay-4e-2-instead-o.md), [E022](../../memory/experiments/E022-final-model-of-i002-weight-decay-2e-2-at.md), [E025](../../memory/experiments/E025-batchnorm-before-the-activation-against.md), and `script:analysis/i003_final_diagnosis.py` as evidence.
<!-- labmind:end evidence -->

I003's final model, E028, is a 5x512 SiLU MLP with BatchNorm before each SiLU, trained with AdamW (learning rate 4e-3,
weight decay 2e-2 on the six weight matrices, batch 1,024) on a cosine schedule over 120 epochs of the first 10M of
the 11 million simulated events that Baldi et al. published [@Baldi2014Searching], whose released code keeps the next
500,000 for validation and the last 500,000 for test (queue q013, seeds 4-8; `configs/modern/i003_final.yaml`). It
reaches its best validation AUC with a third of the learning rate still to come and then loses it (Figure 1). The
1-epoch weight EMA peaks at epochs 70, 70, 70, 75 and 70, where the learning rate is 0.365 ± 0.028 of its peak and
10.7% of the schedule's learning-rate integral remains; by epoch 120 it has lost 0.01728 ± 0.00055 val AUC, and the
5-epoch EMA 0.01560 ± 0.00050. The live weights peak later, at epochs 80-87, lose 0.01050 ± 0.00036 and end at 0.88108
± 0.00054. Without normalization, at the same recipe and seeds (I002's final model, E022), the 1-epoch EMA loses
0.00352 ± 0.00154 and the live weights 0.00042 ± 0.00035, from peaks at epochs 90.6 and 107.0 on average; with
BatchNorm at weight decay 4e-2 (E029) the losses are 0.00994 ± 0.00048 and 0.00465 ± 0.00032, from peaks at epochs
90.0 and 100.8. All ten BatchNorm runs of q013 decline (the standard deviation of the 1-epoch EMA's loss is 3-5% of
its mean), and E025's 40-epoch BatchNorm runs of I003's screen already did (live losses 0.00418-0.00480 at weight
decay 2e-2, 0.00165-0.00191 at 4e-2).

![Validation AUC by epoch of the live weights and the 1- and 5-epoch weight EMAs, E022, E028 and E029](figures/i006-curves.png)

*Figure 1. Validation AUC by epoch of the live weights (left), the 1-epoch weight EMA (middle) and the 5-epoch weight
EMA (right), for E022 (no normalization, weight decay 2e-2, grey), E028 (BatchNorm, weight decay 2e-2) and E029
(BatchNorm, weight decay 4e-2): means over seeds 4-8 with bands of ±1 standard deviation, and each seed's best epoch
marked. EMA readouts of the BatchNorm runs use statistics re-estimated for the averaged weights (issue I005). Made by
`analysis/i003_final_diagnosis.py`, section 6, for I003's report.*

The fit to the training rows speeds up while validation declines. The running training BCE falls 0.0048 in epochs
50-60 and 0.0202 in epochs 100-110 (E022: 0.0089-0.0104 per ten epochs), and the fixed-weight gap, val BCE minus the
BCE of 500,000 training rows read in evaluation mode, grows from 0.0209 at the kept EMA to 0.1268 at epoch 120 (seeds
0.1228-0.1326), where the training AUC is 0.934 against 0.881 on validation (E022: 0.0174 to 0.0372; E029: 0.0189 to
0.0783). Of the val BCE rise from the kept EMA to the final weights (+0.0533), 61% survives isotonic recalibration
fitted on the other half of the validation rows, so it is lost ranking, and 39% is calibration: the Platt slope falls
from 0.984 to 0.683 while the standard deviation of the logits grows from 2.68 to 3.57. The excess loss is spread over
the inputs (12-14% above the kept EMA's BCE in every decile of a reference score, +24% in the top decile of
jet1_pt), and no single feature explains the change of the logits (correlation ratio at most 0.029). E028's registered
result does not depend on the decline, because its rule 3 keeps the 1-epoch EMA at its best val AUC (0.89878 ±
0.00013), before it; the cost is a schedule whose last 40% is wasted, final weights 0.0177 below the kept EMA and
0.0067 below E022's final weights (paired by seed), and a model that depends on selecting its EMA on
validation. The issue metric, `auc_ema1_drop` (lower is better), is at every validation evaluation the best 1-epoch
EMA val AUC so far minus the current one; the study reads it at the final evaluation, where it is 0.01728 ± 0.00055
for E028, 0.00994 ± 0.00048 for E029 and 0.00352 ± 0.00154 for E022 (`analysis/i003_final_diagnosis.py`, sections
1-3). A fix has to lower it without lowering the kept EMA's val AUC: a lower peak, or a peak pushed to the end of the
schedule, shrinks the drop without removing the memorization.

The diagnosis ruled out the pipeline (E022's data, splits and evaluation; CPU readouts reproduce every logged val AUC
to 1.2e-8), dead units, the BatchNorm statistics of the live weights (re-estimated on fresh training rows, they move
the live readouts by +0.00011 to +0.00047) and the EMA readouts (I005's check). What it measured is a change in what
the weight decay does. BatchNorm after a hidden linear map makes the layer's output independent of the scale of its
weights, BN(aWx) = BN(Wx) for any a > 0 (Sec. Batch Normalization enables higher learning rates) [@Ioffe2015BatchNA],
and the code's AdamW decays only the six weight matrices, W ← (1 − ηλ)W − ηu (Eq. `eq:adamw`) [@Wang2024HowTS], with η
the learning rate, λ the weight decay and u the Adam update. In the hidden layers the decay therefore no longer
shrinks the function, as it does in E022; it sets the weights' norm against the updates. The recursion |W|² ← (1 −
ηλ)²|W|² + η²Dρ², with D the number of entries of W and ρ the RMS of the update u, is exact when u is orthogonal to W,
as the gradient of a normalized layer is (Eq. `eq:basic-update`, derived for SGD, where the update is the gradient)
[@Defazio2025Why], and holds in expectation when u is orthogonal to W on average. Kosson et al. derive AdamW's
equilibrium norm from a recursion of the same form written for each gradient's total contribution over the momentum
steps, which their random-walk model makes orthogonal to W in expectation, and call it "only an approximation" (Sec.
AdamW Equilibrium); with momentum, they note, the per-step update "is not necessarily orthogonal to the weights" (Sec.
Geometric Model for Equilibrium) [@Kosson2023Rotational]. Run on the update RMS logged at every step of seed 7 (in the
analysis script), it reproduces the norms of hidden layers 2-4 at every live checkpoint within factors of 1.04-1.25
(E028) and 1.04-1.29 (E029), and from the kept EMA to epoch 120 those norms fall to 0.40-0.45 of their value (E022:
0.81-0.85). The effective angular step per update, η√D ρ/|W|, the relative update size by which Kosson et al.
approximate the angle (Sec. AdamW Equilibrium) [@Kosson2023Rotational], then anneals more slowly than the learning
rate: for layer 3 it is still 0.38 of its epoch-30 value at epoch 90, while the learning rate has fallen to 0.18 of
its epoch-30 value (Figure 2b), and layers 2-4 turn through 28-32 degrees between the live peak and epoch 120 (E029:
16-20; E022: 5-7, over a shorter span). The output layer, decayed but not scale-invariant, grows meanwhile (its output
scale 2.22 times; E022's output weights 1.22 times), which accounts for the calibration part of the rise. These runs
do not separate the slow anneal of the effective step from the two other differences to E022, the hidden function that
the decay no longer shrinks and the growing output scale, so whether the step causes the memorization or only times it
is open.

![Mechanism: layer-3 weight norm against the recursion, effective angular step, training BCE, fixed-weight gap](figures/i006-mechanism.png)

*Figure 2. (a) Frobenius norm of layer 3's weights at the saved checkpoints of seeds 4-8 (markers) and the norm
recursion started at each seed's initialization with seed 7's update RMS (lines). (b) Layer 3's effective angular
step η√Dρ/|W3| by epoch for E028, E029 and E028 with |W3| held at its epoch-30 value, with the epochs of the EMA and
live peaks marked. (c) Running training BCE in training mode by epoch, means over seeds with ±1 standard deviation
bands. (d) Fixed-weight gap, val BCE minus the BCE of 500,000 training rows in evaluation mode, at each saved
checkpoint. Made by `analysis/i003_final_diagnosis.py`, sections 4 and 6, for I003's report.*

## 2. Fixes from the literature
The search took its terms from section 1's diagnosis: BatchNorm makes each hidden weight row scale-invariant, so
weight decay no longer shrinks the function those rows compute but sets their norm, and with it the angle through
which each update turns them. Other work names this the effective learning rate, the angular update, rotational
equilibrium, spherical motion dynamics or the intrinsic learning rate. A literature scout ran 33 queries on arXiv and
Semantic Scholar under these names, on decay of BatchNorm's gain and of the output layer, and on late overfitting in
the learning-rate anneal, and followed the forward citations of the papers it found. Six papers carry the candidates
below. None of them studies tabular data.

Two results frame the candidates. In networks with BatchNorm on every layer but the top one, decay on the hidden
layers works through the effective learning rate it creates, which "explains nearly the entire generalization effect
of weight decay", while decay on the top layer, the only place where it constrains the function, "did not appear to
matter" (VGG16 and ResNet32 on CIFAR-100, SGD and Adam, learning rate cut tenfold every 60 epochs); in a test that
gives a network without decay the weight norms of one with decay, the remaining gap "is fully closed by also adding
weight decay to the top layer" (ResNet32; Sec. Mechanism I, Fig. `fig:norm-correction`) [@Zhang2018Three]. In
equilibrium, AdamW holds a scale-invariant weight vector of C entries at the norm sqrt(ηC/(2λ)) and turns it by an
expected sqrt(2ηλ(1−β1)/(1+β1)) per step, for learning rate η and decay λ (Table `tab:equilibrium_summary`)
[@Kosson2023Rotational], so while the weights stay in equilibrium a schedule anneals the angle with the square root of
the learning rate rather than with the learning rate, and more decay makes the angle larger. Late in a schedule the
weights fall out of equilibrium, as they "can not decay fast enough to keep up with the shifting equilibrium norm",
and norms above the equilibrium turn more slowly (AdamW, ResNet-20 on CIFAR-10, cosine schedule; Sec. Transient
Effects & The Interaction of η and λ, Fig. `fig:lr-wd-trade-off`) [@Kosson2023Rotational]. Section 1's measurements
lie between the two rates, on the side this lag predicts: in E028 the angular step of layer 3 at epochs 90 and 100 is
0.38 and 0.22 of its epoch-30 value, below the 0.42 and 0.29 of the square root of the learning-rate ratio and above
the 0.18 and 0.08 of the ratio itself.

This project's runs add a constraint that the literature does not address. More decay makes the late angle larger, yet
in every comparison it shrank the decline. Over 40 epochs (I003's screen, seeds 1-3) the BatchNorm network's live
weights peak at epoch 30 and lose 0.00457 ± 0.00034 val AUC by epoch 40 at weight decay 2e-2, but peak at epochs 35-36
and lose 0.00176 ± 0.00014 at 4e-2; over 120 epochs E029 at 4e-2 loses 0.00994 ± 0.00048 against E028's 0.01728 ±
0.00055, with a kept EMA as good (0.89899 ± 0.00007 against 0.89878 ± 0.00013). The LayerNorm arms of the same screen,
whose hidden matrices are scale-invariant as well, do not decline within 40 epochs (live weights 0.00001 ± 0.00001,
1-epoch EMA 0.00039 ± 0.00010 at 2e-2), though they also peak lower (0.88362-0.88462 against 0.89111-0.89149;
`analysis/i006_screen_basis.py`). If the slow anneal of the angle caused the memorization, more decay should have made
it worse. Two readings fit the data instead: the anneal only sets when the memorization starts, so that a larger angle
delays it, or the decay acts through the output layer, the one layer where it still penalizes the function.

| Candidate | Source | Mechanism addressed | Reported effect and setting | Cost | Decision |
| :-- | :-- | :-- | :-- | :-- | :-- |
| 1. Stronger decay on all six weight matrices, 8e-2 | [@Kosson2023Rotational], Table `tab:equilibrium_summary`; this project's runs (above) | a larger angle in the hidden layers, annealing later, and a stronger penalty on the output layer | none published for this setting; in this project the decline shrank from 2e-2 to 4e-2 at 40 and at 120 epochs | none | tested |
| 2. Stronger decay on one part only: 8e-2 on the five hidden matrices or on the output layer, 2e-2 on the other | [@Zhang2018Three], Sec. Mechanism I | separates the two routes of candidate 1: the hidden layers' angle or the output layer's penalty | decay on the top layer "did not appear to matter" and decay on the other layers "explained most of the generalization effect" (VGG16 and ResNet32 on CIFAR-100, SGD and Adam, step schedule); in a norm-transfer test on ResNet32 the last of the gap "is fully closed by also adding weight decay to the top layer" | none | tested, two arms |
| 3. Decay that follows the learning rate on the hidden matrices (AdamC): λη_t/η_max, output layer unchanged | [@Defazio2025Why], Sec. Correcting Weight Decay, Alg. `alg:corrected`; Sec. Experimental Validation | the hidden norms stay near their peak-η equilibrium, so the angle anneals with η | "notably lower loss values" and stable weight norms for a 120M-parameter language model (cosine schedule, 200B tokens); the rapid rise of the gradient norm at the end of training removed for ResNet-50 on ImageNet with SGDC, the same correction for SGD with momentum (mean of five seeds); curves only | none | tested |
| 4. Decay on the last BatchNorm layer's gain and shift | [@Summers2019Four], Sec. Batch Normalization and Weight Decay | a penalty on the function where a path reaches the output without another normalization | validation accuracy with decay on the gains and shifts of the normalization layers, no subset named (the last layer alone was not tested): CIFAR-100 +0.3% (ResNet-18, P = 0.002, 10 runs); Caltech-256: Inception-v3 −0.13% (mean of 3 trials), ResNet-50 +0.91%; no change on SVHN (ResNet-18), where the baseline reached 98.79% | none | set aside for now |
| 5. Hidden rows at a fixed norm, without decay on them (weight rescaling) | [@Liu2021Weight], Sec. Weight Rescaling Regularization, Alg. `alg:wrs`, Table `tab:adamp_wrs` | the angle anneals with η, with no lag behind the schedule | the full recipe (each row rescaled to unit norm every τ steps, the output layer's rows too, decay moved onto BatchNorm's parameters) with AdamW against AdamW on Tiny ImageNet: ResNet-18 62.17(.46) against 57.67(.25), WideResNet 63.30(.34) against 60.98(.48), parentheses as printed and run count not given; the parts are not tested separately | one norm per row per step; the norm acts as a learning-rate multiplier and must be chosen | set aside for now |
| 6. Decay switched off late in the run | [@Liu2021Weight], Fig. `fig:wd_overfitting`; [@Li2020Reconciling], Fig. `fig:7decay` | the norm grows once decay stops, so the angle falls faster than η | decay kept on to epoch 200 "overfits after 60 epochs" until the learning-rate drop at epoch 120 reverses it, decay on epochs 0-60 only does not (ResNet-18 on CIFAR-10, WideResNet on CIFAR-100 and Tiny ImageNet, all SGD with momentum and a step schedule; under AdamW on CIFAR-10, decay up to 5e-2 had "almost no effect" and 5e-1 helped ResNet-18 "by an obvious margin"); the best test accuracy with decay removed together with a tenfold learning-rate cut at epoch 8000 (PreResNet-32 on CIFAR-10 with the last layer and every BatchNorm gain and shift fixed, SGD without momentum) | none; one more setting, the epoch | set aside |

Candidate 1 extends the one change known to shrink the decline here, and candidate 2 tells which route it takes.
Candidate 3 is the direct test of the causal reading: it makes the hidden layers' angle anneal with the learning rate,
as in the unnormalized network E022, whose 1-epoch EMA lost 0.00352 by epoch 120. The literature gives it no evidence
on a network that memorizes its training rows. AdamC corrects a rise of the gradient norm that, by its author's
account, problems with "significant overfitting" do not show (Sec. Experimental Validation) [@Defazio2025Why]. The
closest analogues to this issue, accuracy that declines while decay stays on, come from convolutional networks on
images with step schedules, where the decline runs between the learning-rate drops at epochs 60 and 120 and reverses
at the second. Under SGD with momentum Liu et al. call it overfitting, and decay kept to epochs 0-60 does not show it
(ResNet-18 on CIFAR-10, WideResNet on CIFAR-100 and Tiny ImageNet; Fig. `fig:wd_overfitting`) [@Liu2021Weight]. Under
Adam with decoupled decay, the update form of this project's AdamW (Eq. `eq:ng-wd`), VGG16 and ResNet32 on CIFAR-100
show a smaller decline of the same shape when the decay reaches the BatchNorm layers, and none with decay on the top
layer alone (Fig. `fig:first-order-reg`, read from the curves; the text does not discuss it) [@Zhang2018Three]. Li et
al. explain a slow rise in error after each tenfold cut by the effective learning rate, which returns to a value only
√10 lower, and the heading of their explanation names a rise of the training loss as well as of the test error (Sec.
What happens in real life training) [@Li2020Reconciling]; in this issue the training BCE keeps falling (section 1).
Under AdamW on CIFAR-10 (VGG16-BN and ResNet-18, step schedule) Liu et al. find that decay up to 5e-2 "has almost no
effect on the generalization performance" (Sec. Introduction), while 5e-1 "improves the generalization by an obvious
margin" for ResNet-18 and keeps the effective gradient norm rising in the middle of training (Sec. Issues of Weight
Decay) [@Liu2021Weight]. Candidate 5 acts like candidate 3 but needs a norm chosen, and its published gain measures a
recipe that also normalizes the output layer and moves decay onto BatchNorm's parameters [@Liu2021Weight]; it waits
for candidate 3's result. A rotation-controlled AdamW, which keeps each weight vector's norm fixed and turns it by the
equilibrium angle on average (Sec. Rotational Variants of Optimizers, Alg. `alg:rotational_wrapper`), matched AdamW
with the same settings in most of its authors' tasks; on IWSLT2014, where the baseline's decay was too low for the
weights to reach equilibrium, it reached 20.0 ± 0.1 BLEU against AdamW's 34.6 ± 0.1 and matched it (34.7 ± 0.1) after
the decay was retuned (three seeds; Sec. Measuring & Constraining the Update Dynamics, Table `tab:constraining_smd`)
[@Kosson2023Rotational]. It is not tested here because its default angle, the equilibrium angle, follows the square
root of the learning rate: the variant removes the late lag rather than the slow anneal, so it enlarges the late angle
as the stronger hidden decay of candidates 1 and 2 does, and it replaces the optimizer. The authors allow another
angle (App. Rotational Optimizer Wrapper) and used a cos² schedule once, for DeiT-tiny's few-shot run, whose baseline
turned more slowly at the end (App. Experimental Details) [@Kosson2023Rotational]; an angle proportional to the
learning rate would act like candidates 3 and 5. Candidate 4 acts on the output route as well. Decay on a gain and
shift can regularize where a path reaches the output without passing another normalization, which would otherwise undo
it [@Summers2019Four]. In this network that holds for the last BatchNorm layer alone; the SiLU after each earlier gain
keeps the next BatchNorm from undoing a smaller gain exactly, so the earlier layers are a weaker case. Those two
parameters can also take over part of the scale that a stronger decay removes from the output layer, since SiLU is
close to linear for large inputs, so they are the next step if candidate 2's output arm helps. Their risk is units
switched off by gains near 0, which happens even without decay on the gains: in I003's screen, 71-84% of layer 5's
LayerNorm gains fell below 1e-3 at weight decay 2e-2 (E024). Candidate 6 is a cruder form of candidate 3 with one more
setting to choose and is set aside.

The three readings predict different results. If the slow anneal causes the memorization, candidate 3 shrinks the drop
and the stronger hidden decay of candidates 1 and 2 enlarges it. If the anneal only times it, candidate 3 brings the
peak earlier with an equal or larger drop, and stronger hidden decay delays the peak and shrinks the drop. If the
decay acts through the output layer, the output arm of candidate 2 and candidate 1 shrink the drop and the other arms
change little. Section 3's screen therefore reads the epoch of the peak beside the drop.

## 3. Experiments
<!-- labmind:begin experiments -->
| Experiment | Title | Stage | Status | Result | Runs | Queue | Hypothesis |
| :-- | :-- | :-- | :-- | :-- | --: | :-- | :-- |
| [E035](../../memory/experiments/E035-i006-screen-control-batchnorm-mlp-weight.md) | I006 screen control: BatchNorm MLP, weight decay 2e-2 on al… | screening | queued | pending | 0 runs | `queue/q014-i006-screen.yaml` | At 40 epochs on the full data the control shows the late memorization this screen measures: the 1-epoch EMA, read with re-estimated BatchNorm statistics, peaks at epoch 38 or earlier in every seed and loses more than fo… |
| [E036](../../memory/experiments/E036-i006-screen-weight-decay-8e-2-on-all-six.md) | I006 screen: weight decay 8e-2 on all six weight matrices | screening | queued | pending | 0 runs | `queue/q014-i006-screen.yaml` | Weight decay 8e-2 on all six weight matrices lowers auc_ema1_drop below the control's and moves the 1-epoch EMA's peak later, continuing the trend from 2e-2 to 4e-2 (live drop at 40 epochs 0.00457 ± 0.00034 to 0.00176 ±… |
| [E037](../../memory/experiments/E037-i006-screen-weight-decay-8e-2-on-the-hid.md) | I006 screen: weight decay 8e-2 on the hidden matrices only | screening | queued | pending | 0 runs | `queue/q014-i006-screen.yaml` | Weight decay 8e-2 on the five hidden matrices, 2e-2 on the output matrix, lowers auc_ema1_drop and delays the 1-epoch EMA's peak as 8e-2 on all matrices does (the timing reading: decay on the normalized layers sets when… |
| [E038](../../memory/experiments/E038-i006-screen-weight-decay-8e-2-on-the-out.md) | I006 screen: weight decay 8e-2 on the output matrix only | screening | queued | pending | 0 runs | `queue/q014-i006-screen.yaml` | Weight decay 8e-2 on the output matrix, 2e-2 on the five hidden matrices, lowers auc_ema1_drop below the control's (the output reading: decay restrains the function only through the one layer BatchNorm does not follow) |
| [E039](../../memory/experiments/E039-i006-screen-corrected-decay-adamc-on-the.md) | I006 screen: corrected decay (AdamC) on the hidden matrices | screening | queued | pending | 0 runs | `queue/q014-i006-screen.yaml` | AdamC on the five hidden matrices (their decay scaled by lr_t / lr_max, so their equilibrium angle anneals with the learning rate) lowers auc_ema1_drop below the control's if the slow anneal of the angle causes the memo… |

Each decision rule is written in the experiment record (linked above), before the runs.
<!-- labmind:end experiments -->

The screen compares five versions of E028's network at reduced fidelity: 40 epochs instead of 120 on the full 10M
training rows, with the cosine schedule fitted to the 40 epochs (one warm-up epoch, down to 1e-5) and batch 1,024,
seeds 1-3 (queue q014, 15 runs). In I003's screen this length already showed the late decline: the live weights
peaked at epoch 30 and lost 0.00457 ± 0.00034 of validation AUC by epoch 40 (section 2). The control, E035, is bed D
of that screen, weight decay 2e-2 on all six weight matrices, with its 1- and 5-epoch weight EMAs read at every epoch
with BatchNorm statistics re-estimated on 262,144 training rows (issue I005) and kept at their best validation AUC.
Each arm changes only the decay. E036 sets 8e-2 on all six matrices; E037 sets 8e-2 on the five hidden matrices and
keeps 2e-2 on the output matrix; E038 does the reverse; E039 applies the corrected decay (AdamC) of section 2 to the
hidden matrices, their AdamW decay set at every step to 2e-2 times the step's learning rate over its peak of 4e-3,
with 2e-2 on the output matrix. The new switches, `optim.weight_decay_hidden`, `optim.weight_decay_output` and
`optim.weight_decay_schedule` in `src/higgs/train.py`, are off by default, so earlier configurations train and are
named as before (`tests/test_weight_decay_groups.py`, `tests/test_configs.py`).

The issue metric is `auc_ema1_drop` at epoch 40, the best validation AUC of the 1-epoch EMA over the 40 epochs minus
its value at epoch 40, now logged at every validation evaluation; the primary metric is the kept 1-epoch EMA's
validation AUC. The rule, the same in each record and written before any code for the screen: an arm is supported if
its mean drop is lower than the control's by more than twice the larger of the two arms' seed standard deviations, its
mean kept-EMA AUC is not lower than the control's by more than one such deviation, and its EMA peaks at epoch 38 or
earlier in every seed; a peak in the last two epochs makes the result "inconclusive (peak at the end)", since a peak
pushed to the end of the schedule shrinks the drop without showing a cure. An arm is refuted if its drop is not lower
than the control's or its AUC is lower by more than one deviation, and inconclusive otherwise. The screen informs only
if the control's mean drop exceeds four of its seed standard deviations with its peak at epoch 38 or earlier in every
seed; otherwise every arm is inconclusive. The three readings of section 2 predict different patterns. If the slow
anneal of the hidden layers' angle causes the memorization, E039 is supported and E036 and E037 lose more; if the
anneal only sets when memorization starts, E039 peaks earlier with an equal or larger drop while E036 and E037 peak
later and lose less; if decay acts through the output layer, E038 and E036 lose less while E037 and E039 change
little. `analysis/i006_screen_readout.py` applies the rule as written; it was checked on fake runs before the queue.
The 15 runs take about 7.7 h on this machine (31 min each, from the epoch times of E028 and E029 with the same EMA
readouts).

## 4. Results
<!-- labmind:begin results -->
### Screening

No runs yet: E035 (queued), E036 (queued), E037 (queued), E038 (queued), and E039 (queued).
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
No runs yet.
<!-- labmind:end provenance -->

## References
<!-- labmind:begin references -->
The text cites 9 papers, listed in order of first citation; every entry comes from a paper card, and the BibTeX entries are in [references.bib](references.bib).

- Pierre Baldi, Peter Sadowski, and Daniel Whiteson (2014). *Searching for Exotic Particles in High-Energy Physics with Deep Learning*. Nature Communications 5, 4308 (2014). [arXiv:1402.4735](https://arxiv.org/abs/1402.4735). [doi:10.1038/ncomms5308](https://doi.org/10.1038/ncomms5308). BibTeX key `Baldi2014Searching`; paper card [arxiv:1402.4735](../../memory/literature/papers/arxiv-1402.4735.md).
- Sergey Ioffe and Christian Szegedy (2015). *Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift*. ICML 2015. [arXiv:1502.03167](https://arxiv.org/abs/1502.03167). BibTeX key `Ioffe2015BatchNA`; paper card [arxiv:1502.03167](../../memory/literature/papers/arxiv-1502.03167.md).
- Xi Wang and Laurence Aitchison (2025). *How to set AdamW's weight decay as you scale model and dataset size*. ICML 2025. [arXiv:2405.13698](https://arxiv.org/abs/2405.13698). BibTeX key `Wang2024HowTS`; paper card [arxiv:2405.13698](../../memory/literature/papers/arxiv-2405.13698.md).
- Aaron Defazio (2025). *Why Gradients Rapidly Increase Near the End of Training*. [arXiv:2506.02285](https://arxiv.org/abs/2506.02285). BibTeX key `Defazio2025Why`; paper card [arxiv:2506.02285](../../memory/literature/papers/arxiv-2506.02285.md).
- Atli Kosson, Bettina Messmer, and Martin Jaggi (2024). *Rotational Equilibrium: How Weight Decay Balances Learning Across Neural Networks*. ICML 2024. [arXiv:2305.17212](https://arxiv.org/abs/2305.17212). BibTeX key `Kosson2023Rotational`; paper card [arxiv:2305.17212](../../memory/literature/papers/arxiv-2305.17212.md).
- Guodong Zhang, Chaoqi Wang, Bowen Xu, et al. (2019). *Three Mechanisms of Weight Decay Regularization*. ICLR 2019. [arXiv:1810.12281](https://arxiv.org/abs/1810.12281). BibTeX key `Zhang2018Three`; paper card [arxiv:1810.12281](../../memory/literature/papers/arxiv-1810.12281.md).
- Cecilia Summers and Michael J. Dinneen (2020). *Four Things Everyone Should Know to Improve Batch Normalization*. ICLR 2020. [arXiv:1906.03548](https://arxiv.org/abs/1906.03548). BibTeX key `Summers2019Four`; paper card [arxiv:1906.03548](../../memory/literature/papers/arxiv-1906.03548.md).
- Ziquan Liu, Yufei Cui, Jia Wan, et al. (2021). *Weight Rescaling: Effective and Robust Regularization for Deep Neural Networks with Batch Normalization*. [arXiv:2102.03497](https://arxiv.org/abs/2102.03497). BibTeX key `Liu2021Weight`; paper card [arxiv:2102.03497](../../memory/literature/papers/arxiv-2102.03497.md).
- Zhiyuan Li, Kaifeng Lyu, and Sanjeev Arora (2020). *Reconciling Modern Deep Learning with Traditional Optimization Analyses: The Intrinsic Learning Rate*. NeurIPS 2020. [arXiv:2010.02916](https://arxiv.org/abs/2010.02916). BibTeX key `Li2020Reconciling`; paper card [arxiv:2010.02916](../../memory/literature/papers/arxiv-2010.02916.md).
<!-- labmind:end references -->

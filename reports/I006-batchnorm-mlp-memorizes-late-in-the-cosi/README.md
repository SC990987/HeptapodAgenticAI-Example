# BatchNorm MLP memorizes late in the cosine anneal: its 1-epoch EMA peaks at 0.37x the peak lr and loses 0.017 val AUC by epoch 120

<!-- labmind:begin facts -->
This report documents issue [I006-batchnorm-mlp-memorizes-late-in-the-cosi](../../memory/issues/I006-batchnorm-mlp-memorizes-late-in-the-cosi.md), which has status wontfix and severity medium. All 6 steps of the fix workflow are done, so this is the final report.

The problem is measured by `val_auc_ema1_drop` (lower is better), read at the checkpoint that `val_auc` selects. The primary metric is `val_auc` (higher is better), and models are selected on validation data only. The study's experiments are [E035](../../memory/experiments/E035-i006-screen-control-batchnorm-mlp-weight.md) (screening, completed), [E036](../../memory/experiments/E036-i006-screen-weight-decay-8e-2-on-all-six.md) (screening, completed), [E037](../../memory/experiments/E037-i006-screen-weight-decay-8e-2-on-the-hid.md) (screening, completed), [E038](../../memory/experiments/E038-i006-screen-weight-decay-8e-2-on-the-out.md) (screening, completed), [E039](../../memory/experiments/E039-i006-screen-corrected-decay-adamc-on-the.md) (screening, completed), [E028](../../memory/experiments/E028-final-model-of-i003-i002-s-final-configu.md) (final, completed), and [E022](../../memory/experiments/E022-final-model-of-i002-weight-decay-2e-2-at.md) (final, completed). The runs in this report have been evaluated on the test set 10 times.

The tables, figures, reproducibility record and references are generated from the run records and memory by `labmind writeup I006-batchnorm-mlp-memorizes-late-in-the-cosi` (labmind 0.2.0, 2026-12-18); the rest of the text is kept when they are refreshed.
<!-- labmind:end facts -->

## Summary
With BatchNorm before each activation, the 5x512 SiLU MLP of I003's final model (E028) reaches its best validation AUC
at epochs 70-75 of a 120-epoch cosine, with the learning rate still at 0.37 of its peak, and then memorizes its
training rows: its 1-epoch weight EMA loses 0.01728 ± 0.00055 of validation AUC by epoch 120 while the gap between
validation and training BCE grows from 0.0209 to 0.1268. Under BatchNorm the decay on the hidden matrices sets their
norm, and with it the angle each update turns, which anneals more slowly than the learning rate; a 40-epoch screen on
the full data with seeds 1-3 tested whether this slow anneal causes the memorization or only times it. Corrected decay
that follows the learning rate [@Defazio2025Why] brought the onset of the decline four epochs earlier and enlarged it
(`auc_ema1_drop` 0.01195 ± 0.00063 against 0.00932 ± 0.00045; kept EMA −0.00113, Welch p 0.0003); four times the
decay on the hidden matrices moved the onset nine epochs later and cut the drop to 0.0018, at a kept-EMA cost of
0.0010-0.0012 that is not significant (p 0.13-0.14); four times the decay on the output matrix had no detectable
effect, because the gains of the last BatchNorm layer took back the scale. No fix passed its rule. In every screen run
the EMA peaked about when the running training BCE reached the run's best validation BCE, a post hoc observation that
holds more loosely at 120 epochs. The issue is closed as wontfix: the final model remains E028, whose 1-epoch EMA kept at its best validation AUC precedes
the decline (validation 0.89878 ± 0.00013, test 0.89905 ± 0.00016).

## 1. Problem and evidence
<!-- labmind:begin evidence -->
The issue also cites [E028](../../memory/experiments/E028-final-model-of-i003-i002-s-final-configu.md), [E029](../../memory/experiments/E029-batchnorm-at-weight-decay-4e-2-instead-o.md), [E022](../../memory/experiments/E022-final-model-of-i002-weight-decay-2e-2-at.md), [E025](../../memory/experiments/E025-batchnorm-before-the-activation-against.md), `script:analysis/i003_final_diagnosis.py`, `script:analysis/i006_screen_readout.py`, and `script:analysis/i006_screen_diagnosis.py` as evidence.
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
| [E035](../../memory/experiments/E035-i006-screen-control-batchnorm-mlp-weight.md) | I006 screen control: BatchNorm MLP, weight decay 2e-2 on al… | screening | completed | supported | 3 runs | `queue/q014-i006-screen.yaml` | At 40 epochs on the full data the control shows the late memorization this screen measures: the 1-epoch EMA, read with re-estimated BatchNorm statistics, peaks at epoch 38 or earlier in every seed and loses more than fo… |
| [E036](../../memory/experiments/E036-i006-screen-weight-decay-8e-2-on-all-six.md) | I006 screen: weight decay 8e-2 on all six weight matrices | screening | completed | refuted | 3 runs | `queue/q014-i006-screen.yaml` | Weight decay 8e-2 on all six weight matrices lowers auc_ema1_drop below the control's and moves the 1-epoch EMA's peak later, continuing the trend from 2e-2 to 4e-2 (live drop at 40 epochs 0.00457 ± 0.00034 to 0.00176 ±… |
| [E037](../../memory/experiments/E037-i006-screen-weight-decay-8e-2-on-the-hid.md) | I006 screen: weight decay 8e-2 on the hidden matrices only | screening | completed | refuted | 3 runs | `queue/q014-i006-screen.yaml` | Weight decay 8e-2 on the five hidden matrices, 2e-2 on the output matrix, lowers auc_ema1_drop and delays the 1-epoch EMA's peak as 8e-2 on all matrices does (the timing reading: decay on the normalized layers sets when… |
| [E038](../../memory/experiments/E038-i006-screen-weight-decay-8e-2-on-the-out.md) | I006 screen: weight decay 8e-2 on the output matrix only | screening | completed | refuted | 3 runs | `queue/q014-i006-screen.yaml` | Weight decay 8e-2 on the output matrix, 2e-2 on the five hidden matrices, lowers auc_ema1_drop below the control's (the output reading: decay restrains the function only through the one layer BatchNorm does not follow) |
| [E039](../../memory/experiments/E039-i006-screen-corrected-decay-adamc-on-the.md) | I006 screen: corrected decay (AdamC) on the hidden matrices | screening | completed | refuted | 3 runs | `queue/q014-i006-screen.yaml` | AdamC on the five hidden matrices (their decay scaled by lr_t / lr_max, so their equilibrium angle anneals with the learning rate) lowers auc_ema1_drop below the control's if the slow anneal of the angle causes the memo… |
| [E028](../../memory/experiments/E028-final-model-of-i003-i002-s-final-configu.md) | Final model of I003: I002's final configuration with BatchN… | final | completed | supported | 5 runs | `queue/q013-i003-final.yaml` | I002's final configuration (E022: 5x512 SiLU MLP, AdamW lr 4e-3, weight decay 2e-2, batch 1024, cosine over 120 epochs) with BatchNorm between each hidden layer's linear map and its SiLU (model.norm: batch, E025) trains… |
| [E022](../../memory/experiments/E022-final-model-of-i002-weight-decay-2e-2-at.md) (baseline) | Final model of I002: weight decay 2e-2 at 120 epochs, five… | final | completed | supported | 5 runs | `queue/q011-i002-final.yaml` | Weight decay 2e-2 trained for 120 epochs (E019's configuration), retrained with five fresh seeds, keeps its I002 gain: the five-seed mean final-weights val BCE lies more than two of the control's seed SDs below E011's (… |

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
The 15 runs took 7.7 h on this machine, from 03:03 to 10:44 UTC on 2026-12-18, about 31 min each as estimated from
the epoch times of E028 and E029 with the same EMA readouts.

## 4. Results
<!-- labmind:begin results -->
The results are grouped by stage (screening and final model). Each part compares that stage's configurations with its baseline.

### Screening

The baseline is E035 (I006 screen control: BatchNorm MLP, weight decay 2e-2 on all weight matrices, 4…). Each value is the mean ± sample standard deviation over seeds of a run's best `val_auc`, the checkpoint that model selection keeps; `val_auc_ema1_drop` is read at that same checkpoint. Δ is the difference from the baseline mean, with Welch's two-sided p-value where both sides have at least two seeds.

| Configuration | Experiment | Runs | val_auc | Δ vs. baseline | val_auc_ema1_drop | Δ vs. baseline | Epochs | Time per run |
| :-- | :-- | :-- | --: | --: | --: | --: | --: | --: |
| E035 (baseline) | I006 screen control: BatchNorm MLP, weight deca… | 3 completed | 0.8913 ± 0.0002 | – | 0.0007 ± 0.0001 | – | 40 | 31m01s |
| E036 | I006 screen: weight decay 8e-2 on all six weigh… | 3 completed | 0.8934 ± 0.0010 | +0.0021 (p = 0.058) | 0.0010 ± 0.0003 | +0.0003 (p = 0.24) | 40 | 30m36s |
| E037 | I006 screen: weight decay 8e-2 on the hidden ma… | 3 completed | 0.8936 ± 0.0006 | +0.0023 (p = 0.017) | 0.0008 ± 0.0001 | +0.0001 (p = 0.2) | 40 | 30m34s |
| E038 | I006 screen: weight decay 8e-2 on the output ma… | 3 completed | 0.8914 ± 0.0003 | +0.0001 (p = 0.65) | 0.0009 ± 0.0003 | +0.0002 (p = 0.32) | 40 | 30m46s |
| E039 | I006 screen: corrected decay (AdamC) on the hid… | 3 completed | 0.8903 ± 0.0002 | -0.0010 (p = 0.0026) | 0.0007 ± 0.0003 | +0.0001 (p = 0.75) | 40 | 30m39s |

The configurations differ in these config keys:

| Configuration | `optim.weight_decay` | `optim.weight_decay_hidden` | `optim.weight_decay_output` | `optim.weight_decay_schedule` |
| :-- | :-- | :-- | :-- | :-- |
| E035 | `0.02` | `None` | `None` | `None` |
| E036 | `0.08` | `None` | `None` | `None` |
| E037 | `0.02` | `0.08` | `0.02` | `None` |
| E038 | `0.02` | `0.02` | `0.08` | `None` |
| E039 | `0.02` | `0.02` | `0.02` | `corrected` |

![Screening: val_auc by epoch](figures/screening-auc-curves.png)

Screening: `val_auc` by epoch. Mean over seeds (line) and ±1 standard deviation (band, where two or more seeds exist). [PDF](figures/screening-auc-curves.pdf)

![Screening: val_auc_ema1_drop by epoch](figures/screening-auc_ema1_drop-curves.png)

Screening: `val_auc_ema1_drop` by epoch. Mean over seeds (line) and ±1 standard deviation (band, where two or more seeds exist). [PDF](figures/screening-auc_ema1_drop-curves.pdf)

![Screening: comparison of configurations](figures/screening-comparison.png)

Screening: `val_auc` and `val_auc_ema1_drop` by configuration. Each small dot is one seed; the large dot and whisker show the mean ± 1 standard deviation over seeds; the dashed line marks the baseline mean (grey). [PDF](figures/screening-comparison.pdf)

The table is also available as [CSV](tables/screening.csv), [Markdown](tables/screening.md) and [LaTeX](tables/screening.tex).

### Final model

The baseline is E022 (Final model of I002: weight decay 2e-2 at 120 epochs, five fresh seeds, pre-reg…). Each value is the mean ± sample standard deviation over seeds of a run's best `val_auc`, the checkpoint that model selection keeps; `val_auc_ema1_drop` is read at that same checkpoint. Δ is the difference from the baseline mean, with Welch's two-sided p-value where both sides have at least two seeds.

| Configuration | Experiment | Runs | val_auc | Δ vs. baseline | val_auc_ema1_drop | Δ vs. baseline | Epochs | Time per run |
| :-- | :-- | :-- | --: | --: | --: | --: | --: | --: |
| E022 (baseline) | Final model of I002: weight decay 2e-2 at 120 e… | 5 completed | 0.8882 ± 0.0008 | – | – | – | 120 | 1h17m |
| E028 | Final model of I003: I002's final configuration… | 5 completed | 0.8916 ± 0.0002 | +0.0034 (p < 0.001) | – | – | 120 | 1h36m |

E028 differs from the baseline E022 in `model.norm` (`batch` instead of `none`).

![Final model: val_auc by epoch](figures/final-auc-curves.png)

Final model: `val_auc` by epoch. Mean over seeds (line) and ±1 standard deviation (band, where two or more seeds exist). [PDF](figures/final-auc-curves.pdf)

![Final model: comparison of configurations](figures/final-comparison.png)

Final model: `val_auc` by configuration. Each small dot is one seed; the large dot and whisker show the mean ± 1 standard deviation over seeds; the dashed line marks the baseline mean (grey). [PDF](figures/final-comparison.pdf)

The table is also available as [CSV](tables/final.csv), [Markdown](tables/final.md) and [LaTeX](tables/final.tex).
<!-- labmind:end results -->

The generated tables above read each run at its best live-weight epoch, as `labmind compare` does (issue I004): their
`val_auc` is the best validation AUC of the live weights, and the screen's `val_auc_ema1_drop` is the drop at that
epoch, close to zero in every arm. The final-model part repeats I003's comparison of E028 with its baseline E022; E028
is this study's final model, unchanged (section 5), and its runs predate the logging of `auc_ema1_drop`. The
registered metrics of the screen are the kept 1-epoch EMA's validation AUC and `auc_ema1_drop` at epoch 40. Table 4.1 gives them as `analysis/i006_screen_readout.py` reads them; `analysis/i006_screen_diagnosis.py`
recomputes every value from the runs' validation records and `summary.json` files with a largest difference of 0 and
applies the rule with the same verdicts.

Table 4.1. The registered readout, validation only, mean ± sample standard deviation over seeds 1-3. Live drop: the
best validation AUC of the live weights minus their final one.

| Experiment | Weight decay | `auc_ema1_drop` | Kept EMA-1 val AUC | EMA-1 peak (epoch) | Live drop | Result |
| :-- | :-- | --: | --: | :-- | --: | :-- |
| E035 | 2e-2 on all six matrices (control) | 0.00932 ± 0.00045 | 0.89668 ± 0.00012 | 27, 26, 26 | 0.00457 ± 0.00034 | informative |
| E036 | 8e-2 on all six | 0.00184 ± 0.00003 | 0.89548 ± 0.00088 | 35, 35, 36 | 0.00039 ± 0.00008 | refuted |
| E037 | 8e-2 hidden, 2e-2 output | 0.00177 ± 0.00014 | 0.89567 ± 0.00070 | 35, 35, 36 | 0.00037 ± 0.00009 | refuted |
| E038 | 2e-2 hidden, 8e-2 output | 0.00943 ± 0.00030 | 0.89670 ± 0.00023 | 27, 26, 26 | 0.00473 ± 0.00027 | refuted |
| E039 | AdamC hidden, 2e-2 output | 0.01195 ± 0.00063 | 0.89554 ± 0.00012 | 22, 22, 23 | 0.00711 ± 0.00046 | refuted |

The control makes the screen informative: its mean drop, 0.00932, is more than four of its seed standard deviations
(0.00181), and its 1-epoch EMA peaks at epoch 26 or 27 in every seed. The drop is 1.9 times the upper end of the
0.002-0.005 that E035's record predicted from the live weights of I003's screen, because the EMA's drop contains the loss of its lead
over the live weights as well as their own decline (below). E036 and E037 lower the drop by 0.00747 and 0.00754
(Welch p 0.001 and 0.0005), against a threshold of 0.00090 (twice the larger seed standard deviation), and peak at
epochs 35-36, before the last two epochs; their kept EMA-1 is lower than the control's by 0.00119 and 0.00101, more
than one seed standard deviation (0.00088 and 0.00070), so the rule refutes both. That shortfall is not significant
over three seeds (95% intervals −0.00331 to +0.00093 and −0.00270 to +0.00068, Welch p 0.14 and 0.13), the standard
deviation in the rule is the arm's own, enlarged by seed 1 (below), and every seed of both arms lies below every
control seed. E038 shows no detectable change (drop +0.00012, interval −0.00081 to +0.00104; kept EMA-1 +0.00002,
−0.00045 to +0.00049) and is refuted only because the sign of its drop difference is positive. E039 is refuted on
both clauses: drop +0.00263 (+0.00133 to +0.00393, p 0.006), kept EMA-1 −0.00113 (−0.00140 to −0.00087, p 0.0003).

Of the three readings stated with the rule (section 2), the screen matches the one in which the anneal of the hidden
layers' angle times the memorization: the hidden decay moves its onset. E039 keeps the hidden norms near their size at epoch 4 (layer 3:
158.6 at epoch 10, 162.5 at epoch 40), so its angle per update falls with the learning rate alone; its EMA-1 peaks
four epochs earlier, at 0.428 of the peak learning rate against 0.276, and declines further, the extra entirely in the
live weights (0.00610 against 0.00316 from the EMA-1 peak epoch to epoch 40). Weight decay 8e-2 on the hidden
matrices holds their norms (layers 2-4) at 0.36-0.43 of the control's at epoch 10 and 0.23-0.27 at epoch 40,
learning is slower (live validation AUC 0.8596 and 0.8577 against 0.8767 at epoch 10), and the EMA-1 peaks nine
epochs later, at 0.038 of the peak learning rate. E039 carries most of this evidence: the 8e-2 arms' smaller drops are
nearly automatic, since their whole drop is the EMA-1's lead over the live weights lost as the learning rate reaches
zero (1.46 and 1.63 times the drop), while their live weights still gain after the EMA-1 peak. The reading in which
the slow anneal causes the memorization predicted E039 supported and larger drops for E036 and E037, and it failed.
The predictions of the reading in which the decay acts through the output layer failed as well (E038 unchanged; E037
equal to E036 on every measure), so the 8e-2 arms act through the hidden layers. Whether restraining the logit scale
would help is not tested, because layer 5's BatchNorm gains, which carry no decay, grow to offset the output decay
(mean |gain| 0.321 against 0.221 at epoch 40): the logits keep the control's spread (standard deviation 3.271
against 3.254) although |w_out| ends at 1.524 against 2.236.

![Validation AUC of the live weights, the 1- and 5-epoch weight EMAs, and the running training BCE, by epoch](figures/screen-curves.png)

Figure 4.1. Validation AUC by epoch of (a) the live weights, (b) the 1-epoch and (c) the 5-epoch weight EMAs, read
with re-estimated BatchNorm statistics, and (d) the running training BCE in training mode; mean over seeds 1-3 (line)
and ±1 standard deviation (band); dots mark each seed's peak (filled: EMA; open: live weights). [PDF](figures/screen-curves.pdf)

Two post hoc measures relate the onset to the hidden layers' effective step (figure 4.2). The proxy
η = lr_t √D / |W| is the angle in radians that an update of unit RMS per entry turns a hidden matrix with D entries and
Frobenius norm |W| (mean of layers 2-4). At the EMA-1 peak it is 0.00652 for the control and 0.00590 for E039,
although E039's learning rate there is 1.55 times the control's (E038's 0.00649 agrees by construction, its hidden
decay and hidden norms being the control's); the 8e-2 arms peak at 0.69-0.70 times the control's value, at epochs
35-36 of 40, so the screen does not show one onset step common to all arms. One epoch of peak resolution moves the
proxy by 8.5-10.1% near the EMA-1 peaks of the control, E038 and E039, so E039's value, 0.91 times the control's, lies
within it, and by 31.5-42.1% near those of the 8e-2 arms. The proxy sets the RMS of an update per entry, ρ, to 1; the ρ
implied by the logged norms is the control's within 1% in E038 and E039 but 0.72-0.85 of it in the 8e-2 arms, and with
it their step at the EMA-1 peak is 0.55 times the control's. The size of the drop follows the share of the schedule's learning-rate
integral left after the EMA-1 peak: 0.0665 for the control, 0.1365 for E039 and 0.0034 for the 8e-2 arms, and the
fifteen drops lie on one rising curve of it (figure 4.2 (d)). For the 8e-2 arms this is consistent with a delay of the
decline; a cure is neither shown nor excluded at 40 epochs. Their running training BCE falls fastest in epochs 35-40
(0.0207 and 0.0205 per five epochs), as the control's does in epochs 30-35 (0.0220), and their live and 5-epoch EMA
peaks, at epochs 38-40, are cut off by the end of the schedule. A descriptor found after the results varies far less
across the arms than the learning rate or the step. In all fifteen runs the 1-epoch EMA peaks where the running
training BCE reaches 0.399-0.408, within 0.0045 of the run's own lowest EMA-1 validation BCE, which the training BCE
reaches 0 to 2 epochs after the peak, while the learning rate at these peaks ranges from 0.03 to 0.44 of its peak. At
120 epochs the band is similar, 0.402-0.411 in E022, E028 and E029, but the tie to the validation BCE is looser: E028
and E029 peak 3 to 11 epochs before their training BCE reaches their lowest EMA-1 validation BCE, and E022, without
normalization, 1 to 7 epochs after (section 6).

![Norm of the third hidden matrix, the step proxy, EMA-1 validation AUC against the proxy, and the drop against the schedule left after the peak](figures/screen-step.png)

Figure 4.2. (a) Frobenius norm of the third hidden weight matrix by epoch; (b) the step proxy lr_t √D / |W|, mean of
layers 2-4, with each seed's EMA-1 peak (filled) and live peak (open); (c) EMA-1 validation AUC against the proxy,
epochs 10-40, one line per run; (d) `auc_ema1_drop` at epoch 40 against the share of the schedule's learning-rate
integral after the EMA-1 peak, one dot per run. Post hoc. [PDF](figures/screen-step.pdf)

The kept EMA-1 of the 8e-2 arms is lower although their live weights reach a higher best (0.89338 and 0.89363 against
0.89128), because the average adds less at a peak late in the anneal (figure 4.3): their kept EMA-1 exceeds their
best live weights by 0.00211 and 0.00204, the control's by 0.00540. At matched epochs their EMA's lead over the live
weights is larger than the control's (+0.0157 and +0.0155 against +0.0095 at epoch 20); the lead shrinks with the learning rate,
and their peak comes where the weights move little within an epoch. They also switch more units off with a BatchNorm
gain below 1e-3: 1,298-1,352 of the 2,560 hidden units are left on at the kept EMA-1, against 1,800-1,831 in the
control. The same split accounts for the control's drop: of its 0.00932, 0.00316 is the live weights' decline from the
EMA-1 peak epoch to epoch 40, and 0.00616 is the EMA-1's lead over the live weights at its peak (+0.00681), which has
fallen to +0.00065 by epoch 40. Any peak before the end of the anneal loses this lead, with or without memorization;
the fixed weights below show the memorization.

![EMA-1 minus live validation AUC by epoch, and kept EMA-1 minus best live weights per seed](figures/screen-ema-lead.png)

Figure 4.3. (a) Validation AUC of the 1-epoch EMA minus that of the live weights at the same epoch, mean over seeds
and ±1 standard deviation; (b) the kept EMA-1 minus the best live weights for each run, against the learning rate (as
a share of its peak) at the live peak. [PDF](figures/screen-ema-lead.pdf)

The decline is memorization in every arm, measured with fixed weights in evaluation mode on the validation rows and
on 500,000 training rows (figure 4.4). In the control the gap between validation BCE and training BCE grows from
+0.0216 at the kept EMA-1 (+0.0321 at the best live weights) to +0.0829 at the final weights: the training BCE falls from 0.38103 to 0.34726 while the
validation BCE rises by 0.02750, of which 0.01838 remains after isotonic recalibration fitted on the other half of the
validation rows (lost ranking) and the rest is calibration (Platt slope 0.975 to 0.769). E039's gap ends at +0.0972,
with a rise of 0.03560; the 8e-2 arms' gaps end at +0.0339 and +0.0331, with rises of 0.00596 and 0.00579 over their
short tails.

![Fixed-weight gap per seed at the kept EMA-1 and at the final weights, and the split of the validation BCE rise](figures/screen-gap.png)

Figure 4.4. (a) Validation BCE minus the BCE of 500,000 training rows, both read with fixed weights in evaluation
mode, at the kept EMA-1 (open) and the final weights (filled), one marker per seed; (b) the rise of the validation
BCE from the kept EMA-1 to the final weights, mean of three seeds, split into ranking (the rise of the held-out
isotonic BCE) and calibration (the rest). [PDF](figures/screen-gap.pdf)

Seed 1 of E036 and E037 sits 0.00151 and 0.00121 below the mean of seeds 2 and 3 on the kept EMA-1 and sets both
arms' seed standard deviation of that metric (figure 4.5). All five arms share seed 1's initialization and order of
training rows, so this is an interaction of that seed with the stronger hidden decay, seen in two near-identical arms.
It fits the training rows more slowly (running training BCE 0.3858 at epoch 40 against 0.3832-0.3837); its BatchNorm
statistics, dead units, units switched off and weight norms do not explain it. On seeds 2 and 3 alone both arms would
still read refuted (kept EMA-1 −0.00072 and −0.00063 against a standard deviation of 0.00015); this reading is
descriptive, and the rule stands on the three seeds.

![Per-seed kept EMA-1, best live weights and live validation AUC by epoch for E036 and E037](figures/screen-seeds.png)

Figure 4.5. (a) Live validation AUC of seed 1 minus the mean of seeds 2 and 3, by epoch, for each arm; (b) the kept
EMA-1's validation AUC against the hidden units with a BatchNorm gain of at least 1e-3 in absolute value (of 2,560)
at the kept EMA-1, one marker per run (squares: seed 1; dots: seeds 2 and 3). [PDF](figures/screen-seeds.pdf)

The rigor review of 2026-12-18 accepted these results with caveats. It reproduced the readout's output byte for byte,
recomputed every verdict from the runs' raw records, confirmed that the readout and the five records were committed
before the first run started and that each arm's decay groups were as designed, and found no read of the test split.
Its caveats are those stated above: the 8e-2 arms' kept-EMA shortfall is not significant and their small drops are
nearly automatic; the hidden decay moves the onset of the memorization, and the screen does not show what sets it;
E038 leaves the output route untested; and the agreement of the step proxy at the onset rests on the control and E039.
It also found a gap in the rule: the guard against a censored drop, a peak in the last two epochs, did not catch EMA-1
peaks with 0.34% of the learning-rate integral left. No verdict changed, since those arms were refuted on the kept EMA.

## 5. Best fix and final model
No fix passed its rule, so none was combined with the best configuration, and this study made no final runs and no
test evaluation. Every arm that moved the onset of the decline lowered the kept EMA-1 (E036, E037, E039), and the arm
that did not move it changed nothing (E038). The remaining candidates of section 2 were conditional on outcomes that
did not occur (candidate 4 on the output arm helping, candidate 5 on AdamC helping) or had been set aside (6 and 7).
Two further studies were considered and not run: a second literature round for changes that hold the hidden layers'
step near its value at the onset, and a registered confirmation of weight decay 4e-2 over 120 epochs on fresh seeds
(about 6 h), whose peak in E029 also moved later (2.7% of the schedule's learning-rate integral left after the EMA-1
peak, against 10.7% for E028), so that it would face the same question of delay against cure.

The final model of this study is therefore I003's final model, E028, unchanged: the 5x512 SiLU MLP with BatchNorm
before each SiLU, AdamW at learning rate 4e-3 with decay 2e-2 on the weight matrices, a 120-epoch cosine, seeds 4-8,
and its 1-epoch weight EMA kept at its best validation AUC (E028's rule 3). The EMA is read with BatchNorm statistics
re-estimated for its own weights (issue I005): averaged weights need statistics of their own, which stochastic weight
averaging computes with "one additional pass over the data" [@Izmailov2018Averaging, Sec. SWA Algorithm] and a study
of weight EMAs recomputes once after training [@MoralesBrotons2024Exponential, Sec. Experimental Setup]. The
final-model table of section 4 reads E028's best live weights (0.8916 ± 0.0002), not this checkpoint, which precedes
the decline: validation AUC 0.89878 ± 0.00013 at epochs 70-75 and, in E028's registered
test evaluation, test AUC 0.89905 ± 0.00016. Its checkpoints are `checkpoints/ema1_best.pt` in
`runs/i003-final/1732524321-s4` to `-s8`. The issue is closed as wontfix, and three costs are accepted with it: the
final weights end 0.0177 below the kept EMA, about 40% of the schedule follows the EMA-1 peak (49 of 120 epochs after
the mean peak at epoch 71.0), and the model depends on EMA readouts selected on validation. The five-seed average of E031, which removes
nearly all of the late loss at epoch 120, is a post hoc diagnostic at five times the training cost and not a
mitigation of this issue.

## 6. Discussion and limitations
The screen answers part of the question that section 1 left open: changing how the hidden layers' angle per update
anneals moves the onset of the memorization, and no change was shown to prevent it. Holding the hidden layers'
gradient-to-weight ratio at its steady state for the peak learning rate, as corrected decay does [@Defazio2025Why],
makes their angle per update fall with the learning rate; this brought the onset forward by four epochs and enlarged
the decline, the opposite of what the correction would do if the slow anneal caused the memorization. Stronger decay,
which enlarges the equilibrium angle [@Kosson2023Rotational], moved the onset later. Decay on the output matrix alone
changed nothing measurable, in line with the finding of [@Zhang2018Three] that decay on the top layer alone did not
appear to matter; here the gains of the last BatchNorm layer, which carry no decay, took back the scale that the
output decay removed, so the logit scale was never restrained.

A post hoc observation varies far less across the arms than the learning rate or the angle. In all 15 screen runs the
1-epoch EMA peaks where the running training BCE reaches 0.399-0.408, within 0.0045 of the run's own lowest EMA-1
validation BCE, although the learning rate at these peaks ranges from 0.03 to 0.44 of its peak: the network starts to
lose validation AUC about when it fits its training rows as well as it fits unseen events, and the decay changes how
fast it gets there (the crossing comes at epoch 23 with corrected decay, 28 in the control and 35-36 with decay 8e-2).
The 120-epoch runs fit this reading less well. Their training BCE at the peak lies in a similar band, 0.402-0.411, but
E028 and E029 peak 3 to 11 epochs before it reaches their lowest validation BCE, and E022, without normalization, 1 to
7 epochs after. The observation was made after the results and is not a tested mechanism; it is consistent with no
decay setting removing the decline, and it points to changes that limit the fit itself, which the candidates of
section 2, chosen for the angle mechanism, were not.

The screen has four limits. It ran at 40 epochs, and the kept-EMA shortfall of the 8e-2 arms (−0.00119 and −0.00101)
is not significant over three seeds (Welch p 0.14 and 0.13); it may belong to the short schedule, since these arms
were still improving at their peaks and their 5-epoch EMAs peaked at the last epoch. Their small drops are nearly
automatic: with 0.34% of the schedule's learning-rate integral left after the peak, the EMA's lost lead over the live
weights is the whole drop, and the rule's guard against censoring (a peak in the last two epochs) did not catch peaks
at epochs 35-36; a guard on the share of the integral left would have, though it would have changed no verdict, since
the rule refuted these arms on the kept EMA. The effective-step proxy assumes the same update size per entry in every
arm; the size implied by the weight norms is the control's within 1% in E038 and E039 but 0.72-0.85 of it in the 8e-2
arms, and one epoch of peak resolution moves the proxy by 8.5-10.1% near the EMA-1 peaks of the control, E038 and
E039. Seed 1 of the two 8e-2 arms sits 0.0012-0.0015 below their other seeds, an interaction of that seed with the
stronger hidden decay whose cause was not found.

Four questions stay open: whether any change that keeps the hidden angle large late in the schedule would prevent the
memorization or only delay it; whether stronger hidden decay delays or cures the decline at 120 epochs, where decay
4e-2 cut it from 0.01728 to 0.00994 with a later peak (E029); whether the 8e-2 arms' kept-EMA shortfall comes from the
40-epoch fidelity; and what sets the onset, for which the training-BCE description above is a post hoc candidate. On
the second, language-model pre-training offers a precedent but no answer: there heavy weight decay "shifts the
overfitting point based on validation loss to the right and down" [@Kim2025PretrainingUI, App. F.2], so overfitting
came later and lower without vanishing, but across separate runs of different lengths, each annealed to zero
[@Kim2025PretrainingUI, App. A], rather than within one run.

## 7. What changed in memory
The issue I006-batchnorm-mlp-memorizes-late-in-the-cosi is closed as wontfix (phase done), with its reason and the
accepted costs in its Resolution; its Diagnosis holds the screen's results and the four open questions, and its
Candidate fixes are marked as tested or set aside. E028 is linked to it as the study's final model, unchanged. The
experiment records E035 (control: supported, the screen informative) and E036, E037, E038 and E039 (refuted) hold the
registered readout, the Welch comparisons and the analysis. Two technique notes are new:
`corrected-weight-decay-adamc-on-the-hidden-matrices-of-a-bat` (hurts) and
`stronger-weight-decay-on-the-output-matrix-of-a-batchnorm-mlp` (no-effect). The note
`stronger-decoupled-weight-decay-under-adamw-against-multi-ep` keeps its status, helps, for the network without
normalization and records the BatchNorm results as mixed under their own setting. The new lesson
`batchnorm-mlp-memorizes-late-decay-moves-the-onset-keep-the-ema` (pitfall, supported) states the observations and the
working practice; `read-annealed-adamw-decline-on-a-weight-ema` gains the split of an EMA's drop into live decline and
lost lead, and the guard on the share of the learning-rate integral left after the peak; and
`modern-adamw-mlp-on-full-higgs-memorizes-late-in-the-cosine` links to the new lesson. The Ideas to test of the cards
arxiv:2506.02285, arxiv:1810.12281, arxiv:1906.03548, arxiv:2305.17212, arxiv:2102.03497 and arxiv:2010.02916 record
what was tested or set aside. The agenda records the decision (Decision log, 2026-12-18), the finished queue (In
flight) and the next items (Next up 1).

## Reproducibility
<!-- labmind:begin provenance -->
Each run directory (`runs/<run id>/`, kept out of git) holds the run's exact config (`config.yaml`), its environment record (`meta.json`), its metrics and its checkpoints; `memory/experiments/runs.jsonl` keeps one compact record per run in git.

### Runs

| Run | Seed | State | Epochs | Training time | Code (git) | Device |
| :-- | --: | :-- | --: | --: | :-- | :-- |
| `i006-control/92e932d6a4-s1` | 1 | completed | 40 | 31m39s | `5013dcac2e` with uncommitted changes | mps |
| `i006-control/92e932d6a4-s2` | 2 | completed | 40 | 30m48s | `5013dcac2e` with uncommitted changes | mps |
| `i006-control/92e932d6a4-s3` | 3 | completed | 40 | 30m35s | `5013dcac2e` with uncommitted changes | mps |
| `i006-wd8e-2/4217e69737-s1` | 1 | completed | 40 | 31m01s | `5013dcac2e` with uncommitted changes | mps |
| `i006-wd8e-2/4217e69737-s2` | 2 | completed | 40 | 30m36s | `5013dcac2e` with uncommitted changes | mps |
| `i006-wd8e-2/4217e69737-s3` | 3 | completed | 40 | 30m12s | `5013dcac2e` with uncommitted changes | mps |
| `i006-wd8e-2-hidden/4423402d14-s1` | 1 | completed | 40 | 31m00s | `5013dcac2e` with uncommitted changes | mps |
| `i006-wd8e-2-hidden/4423402d14-s2` | 2 | completed | 40 | 30m32s | `5013dcac2e` with uncommitted changes | mps |
| `i006-wd8e-2-hidden/4423402d14-s3` | 3 | completed | 40 | 30m10s | `5013dcac2e` with uncommitted changes | mps |
| `i006-wd8e-2-output/6e0fb7724f-s1` | 1 | completed | 40 | 31m14s | `5013dcac2e` with uncommitted changes | mps |
| `i006-wd8e-2-output/6e0fb7724f-s2` | 2 | completed | 40 | 30m54s | `5013dcac2e` with uncommitted changes | mps |
| `i006-wd8e-2-output/6e0fb7724f-s3` | 3 | completed | 40 | 30m09s | `5013dcac2e` with uncommitted changes | mps |
| `i006-adamc-hidden/f73812f3cc-s1` | 1 | completed | 40 | 31m05s | `5013dcac2e` with uncommitted changes | mps |
| `i006-adamc-hidden/f73812f3cc-s2` | 2 | completed | 40 | 30m35s | `5013dcac2e` with uncommitted changes | mps |
| `i006-adamc-hidden/f73812f3cc-s3` | 3 | completed | 40 | 30m18s | `5013dcac2e` with uncommitted changes | mps |
| `i002-final/e436bf34ef-s4` | 4 | completed | 120 | 1h19m | `a01ba07e71` with uncommitted changes | mps |
| `i002-final/e436bf34ef-s5` | 5 | completed | 120 | 1h16m | `a01ba07e71` with uncommitted changes | mps |
| `i002-final/e436bf34ef-s6` | 6 | completed | 120 | 1h17m | `a01ba07e71` with uncommitted changes | mps |
| `i002-final/e436bf34ef-s7` | 7 | completed | 120 | 1h18m | `a01ba07e71` with uncommitted changes | mps |
| `i002-final/e436bf34ef-s8` | 8 | completed | 120 | 1h18m | `a01ba07e71` with uncommitted changes | mps |
| `i003-final/1732524321-s4` | 4 | completed | 120 | 1h31m | `0e0b100c9f` with uncommitted changes | mps |
| `i003-final/1732524321-s5` | 5 | completed | 120 | 1h30m | `0e0b100c9f` with uncommitted changes | mps |
| `i003-final/1732524321-s6` | 6 | completed | 120 | 1h30m | `0e0b100c9f` with uncommitted changes | mps |
| `i003-final/1732524321-s7` | 7 | completed | 120 | 1h58m | `0e0b100c9f` with uncommitted changes | mps |
| `i003-final/1732524321-s8` | 8 | completed | 120 | 1h29m | `0e0b100c9f` with uncommitted changes | mps |

### Configurations

| Config hash | Config file | Overrides |
| :-- | :-- | :-- |
| `92e932d6a4` | `configs/modern/i006_control.yaml` | none |
| `4217e69737` | `configs/modern/i006_wd8e-2.yaml` | none |
| `4423402d14` | `configs/modern/i006_wd8e-2_hidden.yaml` | none |
| `6e0fb7724f` | `configs/modern/i006_wd8e-2_output.yaml` | none |
| `f73812f3cc` | `configs/modern/i006_adamc_hidden.yaml` | none |
| `e436bf34ef` | `configs/modern/i002_final.yaml` | none |
| `1732524321` | `configs/modern/i003_final.yaml` | none |
| `1732524321` | `configs/modern/i003_final.yaml` | `+runtime.diagnostics=true` `+runtime.diag_window_steps=25` `+runtime.diag_probe_every_steps=250` |

### Re-running the experiments

Run ids are functions of config and seed, so in a clone at the recorded commit these commands re-create the runs; finished runs are skipped.

```
labmind queue run queue/q014-i006-screen.yaml
labmind queue run queue/q013-i003-final.yaml
labmind queue run queue/q011-i002-final.yaml
```

### Software and hardware

Software: Python 3.14.3, numpy 2.4.4, pandas 3.0.2, pyyaml 6.0.3, scikit-learn 1.8.0, scipy 1.17.1, torch 2.11.0 (25 runs). Hardware: Apple M5, Apple GPU (MPS) (25 runs). 25 runs started from a working tree with uncommitted changes; each of those run directories holds the exact diff as `code.diff`.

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
The text cites 12 papers, listed in order of first citation; every entry comes from a paper card, and the BibTeX entries are in [references.bib](references.bib).

- Aaron Defazio (2025). *Why Gradients Rapidly Increase Near the End of Training*. [arXiv:2506.02285](https://arxiv.org/abs/2506.02285). BibTeX key `Defazio2025Why`; paper card [arxiv:2506.02285](../../memory/literature/papers/arxiv-2506.02285.md).
- Pierre Baldi, Peter Sadowski, and Daniel Whiteson (2014). *Searching for Exotic Particles in High-Energy Physics with Deep Learning*. Nature Communications 5, 4308 (2014). [arXiv:1402.4735](https://arxiv.org/abs/1402.4735). [doi:10.1038/ncomms5308](https://doi.org/10.1038/ncomms5308). BibTeX key `Baldi2014Searching`; paper card [arxiv:1402.4735](../../memory/literature/papers/arxiv-1402.4735.md).
- Sergey Ioffe and Christian Szegedy (2015). *Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift*. ICML 2015. [arXiv:1502.03167](https://arxiv.org/abs/1502.03167). BibTeX key `Ioffe2015BatchNA`; paper card [arxiv:1502.03167](../../memory/literature/papers/arxiv-1502.03167.md).
- Xi Wang and Laurence Aitchison (2025). *How to set AdamW's weight decay as you scale model and dataset size*. ICML 2025. [arXiv:2405.13698](https://arxiv.org/abs/2405.13698). BibTeX key `Wang2024HowTS`; paper card [arxiv:2405.13698](../../memory/literature/papers/arxiv-2405.13698.md).
- Atli Kosson, Bettina Messmer, and Martin Jaggi (2024). *Rotational Equilibrium: How Weight Decay Balances Learning Across Neural Networks*. ICML 2024. [arXiv:2305.17212](https://arxiv.org/abs/2305.17212). BibTeX key `Kosson2023Rotational`; paper card [arxiv:2305.17212](../../memory/literature/papers/arxiv-2305.17212.md).
- Guodong Zhang, Chaoqi Wang, Bowen Xu, et al. (2019). *Three Mechanisms of Weight Decay Regularization*. ICLR 2019. [arXiv:1810.12281](https://arxiv.org/abs/1810.12281). BibTeX key `Zhang2018Three`; paper card [arxiv:1810.12281](../../memory/literature/papers/arxiv-1810.12281.md).
- Cecilia Summers and Michael J. Dinneen (2020). *Four Things Everyone Should Know to Improve Batch Normalization*. ICLR 2020. [arXiv:1906.03548](https://arxiv.org/abs/1906.03548). BibTeX key `Summers2019Four`; paper card [arxiv:1906.03548](../../memory/literature/papers/arxiv-1906.03548.md).
- Ziquan Liu, Yufei Cui, Jia Wan, et al. (2021). *Weight Rescaling: Effective and Robust Regularization for Deep Neural Networks with Batch Normalization*. [arXiv:2102.03497](https://arxiv.org/abs/2102.03497). BibTeX key `Liu2021Weight`; paper card [arxiv:2102.03497](../../memory/literature/papers/arxiv-2102.03497.md).
- Zhiyuan Li, Kaifeng Lyu, and Sanjeev Arora (2020). *Reconciling Modern Deep Learning with Traditional Optimization Analyses: The Intrinsic Learning Rate*. NeurIPS 2020. [arXiv:2010.02916](https://arxiv.org/abs/2010.02916). BibTeX key `Li2020Reconciling`; paper card [arxiv:2010.02916](../../memory/literature/papers/arxiv-2010.02916.md).
- Pavel Izmailov, Dmitrii Podoprikhin, Timur Garipov, et al. (2018). *Averaging Weights Leads to Wider Optima and Better Generalization*. UAI 2018. [arXiv:1803.05407](https://arxiv.org/abs/1803.05407). BibTeX key `Izmailov2018Averaging`; paper card [arxiv:1803.05407](../../memory/literature/papers/arxiv-1803.05407.md).
- Daniel Morales-Brotons, Thijs Vogels, and Hadrien Hendrikx (2024). *Exponential Moving Average of Weights in Deep Learning: Dynamics and Benefits*. Transactions on Machine Learning Research 2024. [arXiv:2411.18704](https://arxiv.org/abs/2411.18704). BibTeX key `MoralesBrotons2024Exponential`; paper card [arxiv:2411.18704](../../memory/literature/papers/arxiv-2411.18704.md).
- Konwoo Kim, Suhas Kotha, Percy Liang, et al. (2026). *Pre-training under infinite compute*. ICLR 2026. [arXiv:2509.14786](https://arxiv.org/abs/2509.14786). BibTeX key `Kim2025PretrainingUI`; paper card [arxiv:2509.14786](../../memory/literature/papers/arxiv-2509.14786.md).
<!-- labmind:end references -->

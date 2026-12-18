---
type: issue
id: I006-batchnorm-mlp-memorizes-late-in-the-cosi
title: 'BatchNorm MLP memorizes late in the cosine anneal: its 1-epoch EMA peaks at
  0.37x the peak lr and loses 0.017 val AUC by epoch 120'
status: investigating
severity: medium
phase: testing
metric: auc_ema1_drop
evidence: [E028-final-model-of-i003-i002-s-final-configu, E029-batchnorm-at-weight-decay-4e-2-instead-o,
  E022-final-model-of-i002-weight-decay-2e-2-at, E025-batchnorm-before-the-activation-against,
  'script:analysis/i003_final_diagnosis.py']
sources: ['arxiv:2506.02285', 'arxiv:2305.17212', 'arxiv:2102.03497', 'arxiv:1810.12281',
  'arxiv:2010.02916', 'arxiv:1906.03548']
experiments: [E035-i006-screen-control-batchnorm-mlp-weight, E036-i006-screen-weight-decay-8e-2-on-all-six,
  E037-i006-screen-weight-decay-8e-2-on-the-hid, E038-i006-screen-weight-decay-8e-2-on-the-out,
  E039-i006-screen-corrected-decay-adamc-on-the]
tags: [batchnorm, weight-decay, adamw, memorization, overfitting, lr-schedule]
created: '2026-12-17'
updated: '2026-12-17'
metric_mode: min
---

## Symptom
I003's final model E028 is a 5x512 SiLU MLP with BatchNorm before each SiLU, trained with AdamW (lr 4e-3, weight decay
2e-2 on the weight matrices, batch 1024) on a 120-epoch cosine over the paper's 10M training rows (q013, seeds 4-8). It
reaches its best validation AUC with a third of the learning rate still to come, then loses it while the fit to the
training rows speeds up (`analysis/i003_final_diagnosis.py`, sections 1-3; validation only; found 2026-12-17 in the
analysis of q013):
- The 1-epoch weight EMA peaks at epochs 70, 70, 70, 75, 70 (lr 0.365 ± 0.028 of its peak, 10.7% of the schedule's
  lr integral left) and loses 0.01721, 0.01817, 0.01681, 0.01684, 0.01736 val AUC by epoch 120 (0.01728 ± 0.00055);
  the 5-epoch EMA loses 0.01560 ± 0.00050. The live weights peak at epochs 86, 80, 87, 81, 86 and lose 0.01050 ±
  0.00036, ending at 0.88108 ± 0.00054 [1].
- Without normalization (E022, I002's final model, the same recipe and seeds) the falls are 0.00352 ± 0.00154 (EMA-1)
  and 0.00042 ± 0.00035 (live), from later peaks (epochs 90.6 and 107.0 on average). At weight decay 4e-2 with
  BatchNorm (E029) they are 0.00994 ± 0.00048 and 0.00465 ± 0.00032, from peaks at epochs 90.0 and 100.8 [1].
- The running training BCE falls 0.0048 in epochs 50-60 and 0.0202 in epochs 100-110 (E022: 0.0089-0.0104 per ten
  epochs). The fixed-weight gap, val BCE minus the BCE of 500,000 training rows read in eval mode, grows from 0.0209
  at the kept EMA to 0.1268 at epoch 120 (seeds 0.1228-0.1326), where the training AUC is 0.934 against 0.881 on
  validation (E022: 0.0174 to 0.0372; E029: 0.0189 to 0.0783) [1, 2].
- Of the val BCE rise from the kept EMA to the final weights (+0.0533), 61% survives isotonic recalibration fitted on
  the other half of the validation rows (lost ranking) and 39% is calibration (Platt slope 0.984 to 0.683, logit SD
  2.68 to 3.57) [2].
- The excess is spread over the inputs: 12-14% above the kept EMA's BCE in every decile of a reference score,
  relatively larger in sparse tails (top jet1_pt decile +24%); no single feature explains the change of the logits
  (correlation ratio at most 0.029); the input-gradient sensitivity grows 1.5-2.9 times per feature against 1.33
  times for the logit SD [3].
- Seen in all 10 BatchNorm runs of q013 (the SD of the EMA-1 fall is 3-5% of its mean), and at 40 epochs in E025's
  BatchNorm beds (live falls 0.00418-0.00480 at weight decay 2e-2, 0.00165-0.00191 at 4e-2; I003 report, section 4).

Cost. E028's registered result is not affected: its rule 3 keeps the 1-epoch EMA at its best val AUC (0.89878 ±
0.00013), which comes before the decline. The recipe wastes the last 40% of its schedule, its final weights end
0.0177 below its own kept EMA and 0.0067 below E022's final weights (paired by seed), and the model depends on
selecting the EMA on validation. I002's mitigation (weight decay 2e-2 with the EMA kept at its best) therefore does
not carry over to the final weights of the BatchNorm network (rigor review of 2026-12-17, finding 5).

Issue metric `auc_ema1_drop` (min): at every validation evaluation, the best 1-epoch-EMA val AUC so far minus the
current one (0 at a new best; for BatchNorm networks the EMA is read with re-estimated statistics, I005's fix); the
issue's reading is its value at the final evaluation, the EMA-1 peak minus the EMA-1 at the last epoch. Values: E028
0.01728 ± 0.00055, E029 0.00994 ± 0.00048, E022 0.00352 ± 0.00154 [1c]. A fix must not lower the kept EMA's val AUC
(E028 0.89878 ± 0.00013; E029 0.89899 ± 0.00007): lowering the peak, or pushing it to the end of the schedule, shrinks
the drop without curing anything (I002). Reported beside it: the live analogue (best live val AUC minus the final
one; E028 0.01050, E022 0.00042) and the fixed-weight gap at the final weights. The training code does not log
`auc_ema1_drop` yet; `labmind compare --also` would read it at the best live epoch, where it is near 0 (I004), so a
readout script reads it from the last validation record.

## Diagnosis
Not a pipeline fault: the same data, splits and evaluation as E022; the CPU readouts reproduce every logged val AUC to
1.2e-8; no unit is dead (E028 Results, item 6d); the BatchNorm statistics are not the cause (the live checkpoints read
with statistics re-estimated on fresh training rows move by +0.00011 to +0.00047), nor are the EMA readouts (I005's
check, `analysis/i003_final_diagnosis.py` section 5) [2, 4f, 5].

Measured mechanism (2026-12-17, sections 4a-4f; cards cited at their locations):
1. With BatchNorm after each hidden linear map, a hidden layer's output does not depend on the scale of its incoming
   weights ("backpropagation through a layer is unaffected by the scale of its parameters", card arxiv:1502.03167,
   l.479-481). AdamW's decoupled decay (card arxiv:2405.13698, Eq. `eq:adamw`, l.390) acts in this code on the six
   weight matrices only (BatchNorm gains and shifts and all biases have none; asserted from the optimizer state [4e]).
   In the hidden layers it therefore no longer shrinks the function, as it does in E022; it sets the weights' norm
   against the updates. The norm recursion of a scale-invariant matrix, |W|^2 <- (1 - lr wd)^2 |W|^2 + lr^2 D rho^2
   (rho the update RMS logged at every step of E028's seed 7, computed in the script; exact for an update orthogonal
   to the weights, arxiv:2506.02285 Eq. `eq:basic-update`, and of the form of the approximate recurrence in
   arxiv:2305.17212, Sec. AdamW Equilibrium), reproduces the norms of hidden layers 2-4 at every live checkpoint
   within constant factors of 1.04-1.25 (E028) and 1.04-1.29 (E029) [4d]. From the kept EMA to epoch 120 the hidden
   norms fall to 0.40-0.45 of their value (E022: 0.81-0.85 in layers 2-4) [4a].
2. The effective angular step per update, lr sqrt(D) rho / |W|, anneals more slowly than the learning rate: for layer
   3 it is 0.38 of its epoch-30 value at epoch 90 against 0.18 for the lr, 0.22 against 0.08 at epoch 100 [4d]. From
   the live peak to epoch 120, layers 2-4 still turn 28-32 degrees (E029 16-20; E022 5-7 over a shorter span), at a
   flat update RMS, while the scale-free gradient |g| |W| of layer 3 rises 2.5 times [4b, 4c].
3. The onset follows the effective step more closely than the lr: E029's EMA-1 peak comes at 0.41 times E028's lr but
   0.86 times its effective step (0.0059 against 0.0068 rad per update, layers 2-4), its live peak at 0.31 times the
   lr and 0.70 times the step. The step at the onset is not fixed: E025's 40-epoch bed D peaks at 0.0034 against
   E028's 0.0049 [4d].
4. The output layer, decayed but not scale-invariant, grows from the kept EMA to epoch 120: |w_out| 1.76 times and the
   output scale |gain_5 x w_out| 2.22 times (E022: |w_out| 1.22 times) [4a]; this is the calibration part of the rise.
5. Not involved: units switched off by a BatchNorm gain near 0 (frozen in layers 1-4 from epochs 16-36 on in seed 7)
   [4c]; the size of the gains (mean |gain| changes by at most 0.046) [4a].

Open: whether the slow anneal of the effective step causes the memorization or only times it. These runs do not
separate it from two other differences to E022: the hidden layers lost the shrinking of the function that the decay
gives an unnormalized network, and the output scale grows. Why the kept EMA leads the live peak by 0.0072: the live
weights peak early (epoch 84, lr 0.21), where averaging still adds +0.0060; at matched epochs the EMA's lead over the
live weights equals E022's (epoch 80: +0.0072 against +0.0070) [4f].

Seed ensembles (post hoc, validation only; E031 and its rigor review, 2026-12-17; `analysis/e031_val_ensemble.py
--posthoc`). At epoch 120 E028's five seeds read 0.88108 ± 0.00054 (final weights) and 0.88151 ± 0.00057 (1-epoch EMA),
yet the mean scores of the five read 0.90007 and 0.90015, close to the 0.90116 of the five kept 1-epoch EMAs: averaging
seeds removes nearly all of the late loss, so the memorization adds error specific to each seed rather than a shared
bias. The screen's issue metric is read per seed and is unaffected.

Relation to other issues. I002 (mitigated) is the same peak-then-memorize symptom in the unnormalized network; this
issue is its interaction with I003's fix (BatchNorm), so it is recorded apart rather than reopening I002, whose
configuration and verdict stand. I005's fix is what makes the EMA readouts of these networks valid.

## Literature
Phrasings for the search (2026-12-17, from the diagnosis): weight decay with batch normalization and the effective
learning rate; scale-invariant weights under weight decay, angular update, rotational equilibrium; spherical motion
dynamics of normalized networks; intrinsic learning rate; weight decay on BatchNorm's gain; late-phase overfitting in
the learning-rate anneal of normalized networks; growth of the logit norm and overconfidence, weight decay on the
output layer. Cards in hand before the search: arxiv:1502.03167, arxiv:2405.13698 (AdamW's EMA timescale
1/(lr x wd), "Our results"), 2411.18704 (EMA dynamics; not a source of this study).

Search of 2026-12-17 (literature-scout; 33 queries on arXiv and Semantic Scholar, logged in
memory/literature/queries.jsonl, and forward citations of arxiv:2506.02285, arxiv:2305.17212, arxiv:2102.03497,
arxiv:2010.02916, arxiv:1906.03548 and van Laarhoven 2017, 1706.05350). New cards, all verified (the last two are not
sources of this study, so their ids are written without the arxiv: prefix):
- arxiv:1810.12281 (Zhang et al., ICLR 2019): with BatchNorm, decay on the hidden layers acts through the effective
  learning rate, which "explains nearly the entire generalization effect of weight decay"; top-layer decay "did not
  appear to matter" (Sec. Mechanism I: Higher Effective Learning Rate, l.872-874). Read from the curves (card,
  Published results): under Adam with decoupled decay (Eq. `eq:ng-wd`, l.791), accuracy falls between the step drops
  at epochs 60 and 120 when decay reaches the BatchNorm layers and recovers at 120, with no decline under top-layer
  decay alone; under SGD the same decline appears without decay when the hidden norms follow the decayed network's.
- arxiv:2305.17212 (Kosson et al., ICML 2024): AdamW's equilibrium for a scale-invariant weight, norm sqrt(lr C/(2
  wd)) and expected angular update sqrt(2 lr wd (1-beta1)/(1+beta1)) (Table `tab:equilibrium_summary`); BatchNorm
  makes each row scale-invariant, LayerNorm the whole matrix (l.1934); late in a schedule the weights lag the
  shrinking equilibrium norm and turn more slowly (Sec. Transient Effects, l.1143-1149; AdamW, ResNet-20 on CIFAR-10,
  cosine; Fig. `fig:lr-wd-trade-off`); their norm recurrence is written for each gradient's total contribution over
  the momentum steps and is "only an approximation" (l.915-916); a rotation-controlled AdamW (fixed norm, equilibrium
  angle on average, Alg. `alg:rotational_wrapper`) matches AdamW zero-shot in most tasks, but on IWSLT2014, whose
  baseline decay was too low to reach equilibrium, only after the decay was retuned (Table `tab:constraining_smd`,
  l.1077-1081).
- arxiv:2506.02285 (Defazio 2025): corrected decay wd lr_t/lr_max on the normalized layers, output layer excluded
  (Sec. Correcting Weight Decay, Alg. `alg:corrected`; Sec. Experimental Validation); the norm recursion for an update
  orthogonal to the weights (Eq. `eq:basic-update`).
- arxiv:2102.03497 (Liu et al. 2021): weight rescaling instead of decay (Alg. `alg:wrs`, Table `tab:adamp_wrs`; the
  table measures the full recipe, output rows normalized too and decay moved onto BatchNorm's parameters, l.471,
  l.548; no run count); decay kept on declines between the SGD step drops at epochs 60 and 120 and recovers at the
  second (Fig. `fig:wd_overfitting`, SGD with momentum); under AdamW on CIFAR-10 (VGG16-BN, ResNet18) decay up to 5e-2
  "has almost no effect on the generalization performance" (Sec. Introduction, l.119), but 5e-1 "improves the
  generalization by an obvious margin" for ResNet18 (l.261).
- arxiv:2010.02916 (Li, Lyu and Arora, NeurIPS 2020): intrinsic learning rate lr x wd; the effective learning rate
  equilibrates at the square root of its drop, so error rises slowly after every drop, with the training loss rising
  too (Sec. What happens in real life training, l.930; I006's training BCE keeps falling instead); best accuracy with
  decay removed together with a tenfold learning-rate cut at epoch 8000 (Fig. `fig:7decay`).
- arxiv:1906.03548 (Summers and Dinneen, ICLR 2020): decay on BatchNorm's gain and shift can regularize where a path
  reaches the output without another normalization, which would undo it (Sec. Batch Normalization and Weight Decay);
  measured with decay on the normalization layers' gains and shifts, no subset named (l.763, l.770); validation
  accuracy, ResNet-18 on CIFAR-100 and SVHN (l.799, l.804).
- 2609.09116 (Amin et al. 2026; card arxiv-2609.09116.md): an exact schedule law for scale-invariant optimization; for
  step 3's choice of fidelity, not a fix.
- 2011.11152 (AdamS; card arxiv-2011.11152.md): not citable. Its downloaded e-print (v6, "Understanding and Scheduling
  Weight Decay") does not match its arXiv record (a gradient-norm title and abstract, NeurIPS 2023); `labmind lit
  verify` checks only the record. Re-fetch before any use.
Found, not carded: van Laarhoven 2017 (1706.05350, citations followed), Hoffer et al. 2018, Li and Arora 2020,
Wan et al. 2021, logit normalization against overconfidence. No paper covers tabular MLPs, label noise or EMA readouts.

## Candidate fixes
Ranked at step 2 (2026-12-17), with the report's section 2. Evidence from this project that reorders the literature's
ranking (`analysis/i006_screen_basis.py`, q012 runs, seeds 1-3): more decay shrinks the decline although it enlarges
the late angle. BatchNorm over 40 epochs: live peak at epoch 30 and drop 0.00457 ± 0.00034 at weight decay 2e-2,
peaks at 35-36 and drop 0.00176 ± 0.00014 at 4e-2; over 120 epochs E029 0.00994 ± 0.00048 against E028 0.01728 ±
0.00055 with an equal kept EMA (0.89899 ± 0.00007 against 0.89878 ± 0.00013). LayerNorm over 40 epochs at 2e-2: no
live decline (0.00001 ± 0.00001), 1-epoch EMA 0.00039 ± 0.00010, peak val AUC 0.88362-0.88462 against BatchNorm's
0.89111-0.89149. So the slow anneal probably does not cause the memorization; it may time it (a larger angle delays
it), or the decay acts through the output layer, the only layer where it penalizes the function (arxiv:1810.12281,
Sec. Mechanism I). The hidden matrices must first be split from the output layer in `make_optimizer`, which decays
every Linear weight, for candidates 2, 3 and 5.
1. Stronger decay on all six weight matrices, 8e-2: extends E029 and the 40-epoch bed C; a larger equilibrium angle
   (arxiv:2305.17212, Table `tab:equilibrium_summary`) and a stronger output penalty. Risk: units switched off by
   gains near 0 and underfitting. Test.
2. Stronger decay on one part only, 8e-2 on the five hidden matrices or on the output layer (2e-2 on the other): tells
   which route candidate 1 takes; top-layer decay "did not appear to matter" in arxiv:1810.12281 (VGG16 and ResNet32
   on CIFAR-100, SGD and Adam, step schedule), though in its norm-transfer test top-layer decay closed the last of the
   gap (l.874). Test, two arms.
3. Corrected decay on the hidden matrices (AdamC, arxiv:2506.02285, Sec. Correcting Weight Decay): wd lr_t/lr_max,
   output layer unchanged; the angle anneals with the lr. The direct test of the causal reading: shrinks the drop if
   the anneal causes it, brings the peak earlier with an equal or larger drop if it only times it. Reported: lower
   loss in LLM pre-training and no late gradient-norm rise for ResNet-50 on ImageNet with SGDC, the same correction
   for SGD with momentum (curves, l.404); problems with significant overfitting do not show the effect it corrects
   (Sec. Experimental Validation). Cost: none. Test.
4. Decay on the last BatchNorm layer's gain and shift (arxiv:1906.03548): the output route, and those parameters can
   take over the scale a stronger output decay removes. CIFAR-100 +0.3% validation accuracy with decay on the gains
   and shifts of the normalization layers, no subset named; the last layer alone was not tested (ResNet-18, P = 0.002,
   10 runs). Risk: gains near 0, which already happens without decay on them (E024 bed D: 71-84% of layer 5's
   LayerNorm gains below 1e-3). Next if candidate 2's output arm helps.
5. Hidden rows at a fixed norm (weight rescaling, arxiv:2102.03497): acts like 3 with a norm to choose; its published
   gain is for the full recipe (output rows normalized, decay on BatchNorm's parameters). Next if 3 helps.
6. Decay switched off late (arxiv:2010.02916, Fig. `fig:7decay`; arxiv:2102.03497, Fig. `fig:wd_overfitting`): a
   cruder form of 3; both papers' evidence is SGD on images with step schedules. Set aside.
7. A rotation-controlled AdamW (arxiv:2305.17212): with its default angle not a form of 3. It turns each row by the
   equilibrium angle, which follows sqrt(lr) (l.1001, l.1317-1318), so it removes the late lag rather than the slow
   anneal and enlarges the late angle as stronger hidden decay does; it also replaces the optimizer. The angle can be
   set otherwise (l.1908; cos^2 for DeiT, l.2171); one proportional to lr would act like 3 and 5. Zero-shot it matches
   AdamW in most of the paper's tasks; on IWSLT2014 20.0 against 34.6 BLEU, 34.7 after retuning the decay (Table
   `tab:constraining_smd`). Set aside.
Screen (step 3): control, candidate 1, the two arms of candidate 2 and candidate 3, at 40 epochs with seeds 1-3,
reading the epoch of the peak beside `auc_ema1_drop`.

## Resolution
Open (2026-12-17). Its study follows I003's step 6 and I005's study.

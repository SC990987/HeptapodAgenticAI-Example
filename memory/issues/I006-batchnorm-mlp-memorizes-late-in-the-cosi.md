---
type: issue
id: I006-batchnorm-mlp-memorizes-late-in-the-cosi
title: 'BatchNorm MLP memorizes late in the cosine anneal: its 1-epoch EMA peaks at
  0.37x the peak lr and loses 0.017 val AUC by epoch 120'
status: open
severity: medium
phase: evidence
metric: auc_ema1_drop
evidence: [E028-final-model-of-i003-i002-s-final-configu, E029-batchnorm-at-weight-decay-4e-2-instead-o,
  E022-final-model-of-i002-weight-decay-2e-2-at, E025-batchnorm-before-the-activation-against,
  'script:analysis/i003_final_diagnosis.py']
sources: []
experiments: []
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
   (rho the update RMS logged at every step of E028's seed 7; derived in the script, not from a source), reproduces
   the norms of hidden layers 2-4 at every live checkpoint within constant factors of 1.04-1.25 (E028) and 1.04-1.29
   (E029) [4d]. From the kept EMA to epoch 120 the hidden norms fall to 0.40-0.45 of their value (E022: 0.81-0.85 in
   layers 2-4) [4a].
2. The effective angular step per update, lr sqrt(D) rho / |W|, anneals more slowly than the learning rate: for
   layer 3 it is 0.38 of its epoch-30 value at epoch 90 against 0.18 for the lr, 0.22 against 0.08 at epoch 100 [4d].
   From the live peak to epoch 120, layers 2-4 still turn 28-32 degrees (E029 16-20; E022 5-7 over a shorter span),
   at a flat update RMS, while the scale-free gradient |g| |W| of layer 3 rises 2.5 times [4b, 4c].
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

Relation to other issues. I002 (mitigated) is the same peak-then-memorize symptom in the unnormalized network; this
issue is its interaction with I003's fix (BatchNorm), so it is recorded apart rather than reopening I002, whose
configuration and verdict stand. I005's fix is what makes the EMA readouts of these networks valid.

## Literature
Phrasings for the search (2026-12-17, from the diagnosis): weight decay with batch normalization and the effective
learning rate; scale-invariant weights under weight decay, angular update, rotational equilibrium; spherical motion
dynamics of normalized networks; intrinsic learning rate; weight decay on BatchNorm's gain; late-phase overfitting in
the learning-rate anneal of normalized networks; growth of the logit norm and overconfidence, weight decay on the
output layer. Leads named by the analysis, not carded and so not citable yet: van Laarhoven 2017 (L2 regularization
versus batch and weight normalization), Hoffer et al. 2018 (norm matters), Zhang et al. 2019 (three mechanisms of weight
decay regularization), Li and Arora 2020 (an exponential learning rate schedule), Li, Lyu and Arora 2020 (intrinsic
learning rate), Wan et al. 2021 (spherical motion dynamics), Kosson et al. 2024 (rotational equilibrium). Cards in hand:
arxiv:1502.03167, arxiv:2405.13698 (AdamW's EMA timescale 1/(lr x wd), "Our results"), arxiv:2411.18704 (EMA dynamics).

## Candidate fixes
To be ranked at step 2 from the literature. Leads from the diagnosis, untested (analysis, Next steps): (a) decay on
the BatchNorm gains as well, restoring a penalty on the function in the hidden layers; (b) hidden weight matrices at a
fixed norm (renormalized after each step, no decay), so that their effective step anneals with the lr as in E022; (c) a
bounded output scale, such as a larger decay on the output layer only, for the calibration part; (d) a stronger decay
in the direction of E029 (8e-2; risk: more units switched off by their gain and underfitting); (e) a schedule or
length that ends the run near the EMA's peak. The decline already shows at 40 epochs (E025, bed D), so a 40-epoch
screen may rank fixes before a 120-epoch confirmation.

## Resolution
Open (2026-12-17). Its study follows I003's step 6 and I005's study.

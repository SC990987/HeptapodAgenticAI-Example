---
type: lesson
id: read-annealed-adamw-decline-on-a-weight-ema
title: Read the post-peak decline of an annealed AdamW run on a logged weight EMA
  as well as on the live weights
kind: strategy
status: supported
scope: [higgs, mlp, adamw, cosine-schedule, weight-ema, transformer]
evidence:
- E019-weight-decay-2e-2-at-120-epochs-the-regi
- E014-weight-decay-2e-2-against-1e-4-for-the-l
- E011-i002-screen-control-the-lr-4e-3-modern-m
- E022-final-model-of-i002-weight-decay-2e-2-at
- script:analysis/i002_final_readout.py
- E025-batchnorm-before-the-activation-against
- script:analysis/i003_screen_diagnosis.py
- E035-i006-screen-control-batchnorm-mlp-weight
- E036-i006-screen-weight-decay-8e-2-on-all-six
- E037-i006-screen-weight-decay-8e-2-on-the-hid
- script:analysis/i006_screen_diagnosis.py
- E034-transformer-over-the-six-objects-with-th
- E041-object-transformer-with-part-pair-featur
- script:analysis/q018_curves.py
- script:analysis/q018_fit_gap.py
sources: ['arxiv:2411.18704']
created: '2026-12-15'
updated: '2026-12-19'
---

## Lesson
To judge whether an annealed AdamW run declines after its peak, log a weight EMA during training (a 1-epoch window
here) and read the decline on the EMA's curve as well as on the live weights. In E019 a rule read on the live weights
measured a decline of +0.00065 val AUC from peak to final weights (three-seed mean) and could not decide between
removal and delay, while the 1-epoch EMA fell by 0.0042-0.0054 from its best epoch to the end of the schedule.
E022 repeated this with both rules registered before its runs, on five fresh seeds: the EMA rule found a delay (the
EMA's val AUC fell by 0.00352 and its val BCE rose by 0.00908 on average from its best to epoch 120), while the same
rule read on the live weights was inconclusive (+0.00042 and +0.00266).

## When it applies (and when it does not)
- Mechanism, as the rigor review of 2026-12-15 read it: while the learning rate is still large, the live weights carry
  iterate noise, and as the schedule anneals that noise shrinks, so the live weights keep improving. Their own gain
  offsets the decline that sets in over the same epochs. At the EMA's best epochs E019's live weights read 0.88537,
  0.88894 and 0.88784, below their own final 0.88681, 0.88900 and 0.89044. The EMA has removed most of that noise
  already, so its curve shows the decline.
- Not every fall of the EMA is memorization: part of it can be the loss of the averaging benefit as the schedule ends
  and the EMA meets the live weights. Separating the two needs the training BCE of the EMA at its best epoch against
  its value at the end. E022 measured it (fixed weights, 500,000 training rows; the EMA at epoch 120 lies within
  0.0005 of the final weights in val BCE, 0.0003 on average): from the kept EMA to the final weights the training BCE
  falls by 0.0023-0.0145 (mean 0.0105) while the val BCE rises by 0.0025-0.0136 (mean 0.0094), in every seed, so in
  this configuration the EMA's fall is mostly continued fitting of the training rows, not only lost averaging (rigor
  review, 2026-12-15); about three quarters of the val BCE rise is ranking and one quarter calibration
  (`analysis/i002_final_diagnosis.py`, section 2). Seed 7, whose training collapsed transiently (I003), declined
  least (+0.00091 val AUC).
- The split can be read directly at the EMA's peak epoch: the drop equals the live weights' decline from that epoch
  plus the EMA's lead over the live weights there, minus the lead left at the end. In I006's 40-epoch control (E035,
  BatchNorm, decay 2e-2; `analysis/i006_screen_diagnosis.py`, section 2d) the 1-epoch EMA's drop of 0.00932 is 0.00316
  of live decline and 0.00616 of lost lead (+0.00681 at the peak, +0.00065 at epoch 40). The lead is lost at any peak
  before the end of the anneal, memorization or not; memorization is shown separately by the fixed weights (the
  val-train BCE gap grows from +0.0216 at the kept EMA-1 to +0.0829 at the final weights, two thirds of the val BCE rise
  being ranking). For a peak late in the anneal the lost lead is the whole drop (E036, E037: 1.46 and 1.63 times the
  drop, the live weights still gaining after the EMA's peak), so a small drop there says little about the cause.
- The same split in object transformers (added 2026-12-19; E034 and E041, q018: pre-norm LayerNorm, no BatchNorm,
  AdamW lr 2e-3, weight decay 2e-2, cosine over 40 epochs, three seeds each; `analysis/q018_curves.py`, section 2b):
  E034's 1-epoch EMA loses 0.00042 ± 0.00001 from its peaks at epochs 33-34 and E041's 0.00101 ± 0.00006 from epochs
  30-31; the lead lost is 3.2 and 1.9 times the drop, and the live weights gain +0.00090 after the peak in both. A drop
  made of lost lead does not mean no fitting: at fixed weights (`analysis/q018_fit_gap.py`; 500,000 training rows,
  evaluation mode) the training BCE falls by 0.0018 (E034) and 0.0039 (E041) from the kept EMA-1 to the final weights
  while the val BCE rises by 0.0012 and 0.0025, so the gap grows by +0.0029 and +0.0064, against +0.0613 for E035 over
  the same 40-epoch schedule (training BCE −0.0338, val BCE +0.0275). Read the gap beside the split.
- One configuration and eight seeds (a 5x512 SiLU MLP, AdamW lr 4e-3, weight decay 2e-2, cosine over 120 epochs,
  batch 1024, HIGGS only; E019's seeds 1-3, read post hoc, and E022's fresh seeds 4-8, pre-registered); the size of
  the effect elsewhere is unknown. Supported, not validated: validating it needs a second pre-registered confirmation
  in another setting or project (rigor review, 2026-12-15). Where the EMA peaks at the last readout, as for the
  paper's DN under SGD (E003: EMAs of 1, 5 and 20 epochs best at their last readout in all five seeds; rigor review),
  the EMA shows no decline either.
- The EMA's best is a maximum over many validation readouts, so selecting it is a selection on validation: register
  the readout before the runs it decides, and estimate its optimism against a quartic fit (−0.00002 to +0.00003 on
  E019's seeds, −0.00004 to +0.00008 on E022's).
- Not as logged for a network with BatchNorm: the EMA weights are evaluated with the live model's running statistics
  (`src/higgs/ema.py`, `copy_to(..., buffers_from=model)`), which belong to other weights. In E025 the logged 1-epoch
  EMA read up to 0.16 below the live weights mid-run and the 5-epoch EMA 0.10-0.30 below; with the statistics
  recomputed for the EMA weights the stop readouts are close to or above the live weights (Evidence). LayerNorm keeps
  no running statistics, and its logged EMA readouts behave as in the unnormalized runs (E024).

## Evidence
- E019 (2026-12-15; runs `i002-wd2e-2-120ep/e436bf34ef-s1` to `-s3`; `analysis/i002_confirm_readout.py`, registered;
  `analysis/i002_confirm_diagnosis.py`, section 2, post hoc): live weights, final minus lowest val BCE +0.00405,
  +0.00509, +0.00273 and peak minus final val AUC +0.00058, +0.00097, +0.00038 (rule inconclusive). 1-epoch EMA, from
  63-74 logged readouts per run: best at epochs 88, 86, 85 (val AUC 0.89125, 0.89449, 0.89478; learning rate 17-20%
  of its peak), then −0.00435, −0.00540, −0.00420 in val AUC and +0.0111 to +0.0137 in val BCE by epoch 120.
- E022 (2026-12-15; runs `i002-final/e436bf34ef-s4` to `-s8`, fresh seeds; registered readout
  `analysis/i002_final_readout.py`, EMA read at every epoch): rule 3 on the EMA, peak minus final val AUC +0.00381,
  +0.00501, +0.00406, +0.00091, +0.00380 and final minus lowest val BCE +0.00972, +0.01315, +0.01070, +0.00218,
  +0.00966 (delay); the secondary rule on the live weights +0.00019 to +0.00092 and +0.00021 to +0.00531
  (inconclusive). The EMA kept at its best epoch (87-99) reached test AUC 0.89171 ± 0.00182 in the registered test
  evaluation.
- E014 and E011 (40 epochs, same readout, post hoc): the 1-epoch EMA loses 0.0015-0.0017 val AUC after its best at
  epoch 32 (E014) and 0.0033-0.0037 after epochs 20-21 (E011).
- E025 (2026-12-16, BatchNorm before each SiLU, 40 epochs, validation; `analysis/i003_screen_diagnosis.py` section 4):
  at weight decay 4e-2 the stop EMAs as logged read 0.88987-0.89055 (1 epoch) and 0.68858-0.70287 (5 epochs) against
  0.89144-0.89197 for the final weights; after recomputing every BatchNorm layer's statistics for the weights being
  read (488 batches of 1,024 training-subset rows, training mode, cumulative averages; post hoc) they read
  0.89218-0.89267 and 0.89630-0.89661 against 0.89169-0.89220. At weight decay 2e-2: 0.88572-0.88640 and
  0.78536-0.79280 as logged, 0.88692-0.88781 and 0.89259-0.89306 recomputed, against 0.88650-0.88745. With dropout 0.1 the
  logged and recomputed stop readouts agree within 0.00023. The live final val AUC
  of these runs declines after epochs 30 (weight decay 2e-2) and 35-36 (4e-2); the recomputed 5-epoch EMA reads
  0.0044-0.0061 above the recomputed final weights. Post hoc and descriptive, three seeds per setting.
- Card `arxiv:2411.18704` (l.1111): in its label-noise runs, memorization in the EMA "occurs as the learning rate is
  decayed, and not due to continued training". On CIFAR-100N with about 40% label noise the EMA at its best epoch
  reached 65.15 ± 0.20 test accuracy against 55.47 ± 0.35 for its SGD baseline (best epochs 91, 82 and 85, the same
  as a 20% hold-out selects; appendix tables, l.1656-1688), and fell back to 55.5% by the end of training (l.1111).

- With BatchNorm statistics re-estimated for the averaged weights (`runtime.ema_bn_reestimate_rows: 262144`, I005's
  fix; q013, 2026-12-17), the EMA readouts are sound: re-estimated on training rows the run never used (two draws of
  262,144 rows, one of 2,097,152), the kept EMA checkpoints of E028 and E029 read within 0.000013 val AUC of their
  logged readouts (`analysis/i003_final_diagnosis.py`, section 5). At epoch 120, the live network's statistics would
  have read E028's 5-epoch EMA 0.020-0.024 too low. With the re-estimation the 1-epoch EMA shows a decline of 0.0173
  from its peak where the live weights show 0.0105 (E028), as this lesson expects.

## How to apply
- Log the EMA at every validation pass (`runtime.ema_eval_every_epochs: 1`, `train.ema_windows_epochs: [1, 5]`); its
  readouts are `auc_ema1` and `loss_ema1` in `metrics.jsonl`. Every 5 epochs plus the run's new bests, the default, gave
  smooth enough curves on E019 (63-74 readouts).
- In a decision rule about the decline, name which curve it reads. Report both: the EMA for the size of the decline,
  the live weights for what the final checkpoint will score.
- Guard such a rule against censoring with the share of the schedule's learning-rate integral left after the peak, not
  with a fixed number of final epochs: I006's guard (a peak in the last two epochs reads inconclusive) let EMA-1 peaks
  at epochs 35-36 of 40 pass with 0.34% of the integral left while the live and 5-epoch EMA peaks sat at epochs 38-40
  (E036, E037; the arms were refuted on another clause, so no verdict changed).
- To keep the model from before the decline, keep the EMA at its best validation reading and register that choice
  before the runs it applies to (I002's final model, E022).
- With BatchNorm, recompute the BatchNorm statistics for the EMA weights at every readout (as `torch.optim.swa_utils`
  does for weight averages) before reading or keeping an EMA: `runtime.ema_bn_reestimate_rows` since q013 (lesson
  read-a-weight-ema-of-a-batchnorm-network-with-batchnorm-stat; E030). The logged EMA readouts of runs without it
  (E025, queue q012) are not usable.

---
type: lesson
id: read-annealed-adamw-decline-on-a-weight-ema
title: Read the post-peak decline of an annealed AdamW run on a logged weight EMA
  as well as on the live weights
kind: strategy
status: hypothesis
scope: [higgs, tabular, mlp, adamw, cosine-schedule, weight-ema]
evidence: [E019-weight-decay-2e-2-at-120-epochs-the-regi, E014-weight-decay-2e-2-against-1e-4-for-the-l,
  E011-i002-screen-control-the-lr-4e-3-modern-m]
sources: ['arxiv:2411.18704']
created: '2026-12-15'
updated: '2026-12-15'
---

## Lesson
To judge whether an annealed AdamW run declines after its peak, log a weight EMA during training (a 1-epoch window
here) and read the decline on the EMA's curve as well as on the live weights. In E019 a rule read on the live weights
measured a decline of +0.00065 val AUC from peak to final weights (three-seed mean) and could not decide between
removal and delay, while the 1-epoch EMA fell by 0.0042-0.0054 from its best epoch to the end of the schedule.

## When it applies (and when it does not)
- Mechanism, as the rigor review of 2026-12-15 read it: while the learning rate is still large, the live weights carry
  iterate noise, and as the schedule anneals that noise shrinks, so the live weights keep improving. Their own gain
  offsets the decline that sets in over the same epochs. At the EMA's best epochs E019's live weights read 0.88537,
  0.88894 and 0.88784, below their own final 0.88681, 0.88900 and 0.89044. The EMA has removed most of that noise
  already, so its curve shows the decline.
- Not every fall of the EMA is memorization: part of it can be the loss of the averaging benefit as the schedule ends
  and the EMA meets the live weights. Separating the two needs the training BCE of the EMA at its best epoch against
  its value at the end, which E019 did not measure.
- One configuration and three seeds (a 5x512 SiLU MLP, AdamW lr 4e-3, weight decay 2e-2, cosine over 120 epochs,
  batch 1024, HIGGS); the size of the effect elsewhere is unknown. Where the EMA peaks at the last readout, as for the
  paper's DN under SGD (E003: EMAs of 1, 5 and 20 epochs best at their last readout in all five seeds; rigor review),
  the EMA shows no decline either.
- The EMA's best is a maximum over many validation readouts, so selecting it is a selection on validation: register
  the readout before the runs it decides, and estimate its optimism (on E019 about 0.0001, against a quartic fit).

## Evidence
- E019 (2026-12-15; runs `i002-wd2e-2-120ep/e436bf34ef-s1` to `-s3`; `analysis/i002_confirm_readout.py`, registered;
  `analysis/i002_confirm_diagnosis.py`, section 2, post hoc): live weights, final minus lowest val BCE +0.00405,
  +0.00509, +0.00273 and peak minus final val AUC +0.00058, +0.00097, +0.00038 (rule inconclusive). 1-epoch EMA, from
  63-74 logged readouts per run: best at epochs 88, 86, 85 (val AUC 0.89125, 0.89449, 0.89478; learning rate 17-20%
  of its peak), then −0.00435, −0.00540, −0.00420 in val AUC and +0.0111 to +0.0137 in val BCE by epoch 120.
- E014 and E011 (40 epochs, same readout, post hoc): the 1-epoch EMA loses 0.0015-0.0017 val AUC after its best at
  epoch 32 (E014) and 0.0033-0.0037 after epochs 20-21 (E011).
- Card `arxiv:2411.18704` (l.1111): in its label-noise runs, memorization in the EMA "occurs as the learning rate is
  decayed, and not due to continued training". On CIFAR-100N with about 40% label noise the EMA at its best epoch
  reached 65.15 ± 0.20 test accuracy against 55.47 ± 0.35 for its SGD baseline (best epochs 91, 82 and 85, the same
  as a 20% hold-out selects; appendix tables, l.1656-1688), and fell back to 55.5% by the end of training (l.1111).

## How to apply
- Log the EMA at every validation pass (`runtime.ema_eval_every_epochs: 1`, `train.ema_windows_epochs: [1, 5]`); its
  readouts are `auc_ema1` and `loss_ema1` in `metrics.jsonl`. Every 5 epochs plus the run's new bests, the default, gave
  smooth enough curves on E019 (63-74 readouts).
- In a decision rule about the decline, name which curve it reads. Report both: the EMA for the size of the decline,
  the live weights for what the final checkpoint will score.
- To keep the model from before the decline, keep the EMA at its best validation reading and register that choice
  before the runs it applies to (I002's final model, E022).

---
type: experiment
id: E013-weight-decay-1e-2-against-1e-4-for-the-l
title: Weight decay 1e-2 against 1e-4 for the lr 4e-3 modern MLP
status: completed
result: supported
hypothesis: Weight decay 1e-2 (an AdamW averaging timescale of 2.6 epochs instead
  of 256) lowers the final-weights val BCE of the lr 4e-3 modern MLP below E011's
  by more than twice E011's seed SD in the 3-seed mean and in all 3 seed pairs, without
  lowering the mean val AUC by more than one E011 seed SD
stage: screening
baseline: E011-i002-screen-control-the-lr-4e-3-modern-m
runs: [i002-wd1e-2/352ab05af7-s1, i002-wd1e-2/352ab05af7-s2, i002-wd1e-2/352ab05af7-s3]
queue: queue/q008-i002-screen.yaml
sources: ['arxiv:2405.13698', 'arxiv:1711.05101', 'arxiv:2407.04491', 'arxiv:2509.14786',
  I002-modern-mlp-peaks-early-then-memorizes]
tags: [modern, screening, I002, weight-decay]
date: '2026-12-14'
---

## Hypothesis and prediction
With PyTorch's AdamW the weights are an exponential moving average of recent updates, with timescale tau_epoch = 1 /
(lr x wd x steps per epoch) (arxiv:2405.13698, Eq. `eq:tauepoch`). At lr 4e-3 and 9,765 steps per epoch, the
control's wd 1e-4 gives 256 epochs, six times the 40-epoch run, so the weights keep the updates that fitted
individual rows (I002 Diagnosis). Weight decay 1e-2 gives 2.6 epochs, inside the range the paper observed to be
optimal for multi-epoch training (between one epoch and the run length, l.984; wd 6.4e-4 to 2.6e-2 here) and at the
lower end of the normalized rule of arxiv:1711.05101, which gives torch wd 0.01-0.02 here.

Prediction: the final-weights val BCE falls below E011's in every seed, and the fixed-weight gap shrinks. Stronger
decay also shrinks the logits of this unnormalized MLP, so part of a BCE gain may be calibration; the AUC condition
and the recalibrated BCE separate the two.

Decision rule (the common rule of the I002 screen, E011): supported if the 3-seed mean val BCE of the final weights
is below E011's by more than twice E011's seed SD, lower than E011's in all 3 seed pairs, and the mean val AUC of
the final weights is no lower than E011's mean minus one E011 seed SD; refuted if the mean val BCE is not below
E011's; inconclusive otherwise. Among the decay arms that pass (E012-E014), the one with the largest BCE drop is the
decay candidate; it is rerun at 120 epochs before any final model, since high decay can move the overfitting point
later instead of removing it (arxiv:2509.14786, l.826).

Metric, fidelity and readout: as E011.

## Setup
- Config `configs/modern/i002_wd1e-2.yaml`: `i002_control.yaml` with `optim.weight_decay: 1.0e-2`, nothing else
  changed; seeds 1-3; queue `queue/q008-i002-screen.yaml`; about 19 min per seed alone.
- Queued 2026-12-14 in q008 (entries 2, 8, 14): runs `i002-wd1e-2/352ab05af7-s1`, `-s2`, `-s3`. CPU smoke check,
  2026-12-14 (5 epochs on the first 51,200 training and 20,000 validation rows, in a scratch project outside `runs/`):
  completed; AdamW's weight-matrix group carries weight_decay 1e-2 (biases 0). About 20 min per seed alone.

## Results
Analyzed 2026-12-14 (validation only). Scripts, figures, run health and the full compare table: E011, Results; paired
differences and intervals as in E012, Results.

| seed | run | val BCE | − control | val AUC | − control | recalibrated val BCE | fixed-weight gap | peak val AUC (epoch) | active min |
|---|---|---|---|---|---|---|---|---|---|
| 1 | `i002-wd1e-2/352ab05af7-s1` | 0.43640 | −0.02220 | 0.88041 | +0.00912 | 0.43111 | +0.04961 | 0.88204 (32) | 32.1 |
| 2 | `i002-wd1e-2/352ab05af7-s2` | 0.44292 | −0.01177 | 0.87691 | +0.00587 | 0.43700 | +0.05422 | 0.87937 (31) | 26.2 |
| 3 | `i002-wd1e-2/352ab05af7-s3` | 0.44039 | −0.02679 | 0.87808 | +0.00631 | 0.43503 | +0.05220 | 0.88056 (30) | 24.9 |

3-seed means ± sample SD: val BCE 0.43990 ± 0.00329, val AUC 0.87847 ± 0.00178. Paired differences [paired t 95%]: val
BCE −0.02025 ± 0.00769 [−0.0394, −0.0011], val AUC +0.00710 ± 0.00177 [+0.0027, +0.0115].

**Rule: supported.** The mean val BCE drop, +0.02025, is more than 0.01277; the val BCE is lower in all 3 seed pairs
(−0.02220, −0.01177, −0.02679); the mean val AUC, 0.87847, is above the floor 0.87100. Not the decay candidate: E014's
mean drop (+0.03393) is larger.

Reported alongside (readout): recalibrated val BCE minus the control's −0.01104 (per seed −0.01441, −0.00889, −0.00981),
54% of the raw gain; fixed-weight gap +0.05201 (control +0.05336), with a training BCE of 0.38679-0.38870 (control
0.40651-0.40704); peak − final val AUC +0.00219 (control +0.00117). The 5-epoch EMA at the stop reaches val AUC
0.88445, 0.88186, 0.88273: +0.00404 to +0.00495 above the final weights and +0.00217 to +0.00249 above each seed's own
peak (diagnosis, section 4); val BCE −0.00306 to −0.00183.

`labmind compare`, the rows of this arm (read at each run's best-val-AUC evaluation; issue I004):

```
grp  config    experiment      n  best val_auc       val_loss @sel      time/run  optim.weight_decay
A    427d380b  i002-control    3  0.8725 ± 3.56e-04  0.4461 ± 7.97e-04  24m13s    0.0001
C    352ab05a  i002-wd1e-2     3  0.8807 ± 0.0013    0.4308 ± 0.0020    27m43s    0.01
C vs A: val_auc diff +0.00813 (Welch p=0.00601)
C vs A: val_loss @sel diff -0.01527 (Welch p=0.0021)
@sel: read at the evaluation where val_auc is best (the checkpoint selection keeps)
```

## Analysis
wd 1e-2 improves the fit on both sides: at fixed weights the training BCE is 0.018-0.020 below the control's, seed by
seed, and the val BCE 0.012-0.027 below, so the fixed-weight gap stays where it was (+0.05201 against +0.05336). At this
strength the decay changes what the network fits more than how far it overfits. It also keeps the units alive: at the
final weights no unit of hidden layers 1-4 is dead and 1-6% of layer 5 (control 8-14 / 30-37 / 80-83 / 96-97% in layers
2-5), with a total weight norm of 231-237 (diagnosis, section 2c). Whether the dead units cause the control's worse fit
is not tested.

The decline is delayed, not removed (section 2). The val AUC peaks at epochs 30-32, 3-8 epochs after the control's
seed, declines from epochs 36-38 (−0.00105 to −0.00164 over the last 5 epochs) and ends 0.0076-0.0101 above its val
BCE minimum. From epoch 30 to 40 the val BCE rises by 0.0075-0.0096 while the running training BCE falls by
0.0288-0.0292, so the gap grows by +0.036 to +0.039, more than the control's (+0.013 to +0.028). AdamW's timescale is
2.56 epochs at the peak lr but 16.4 at the lr of epoch 30 and 60.4 at epoch 35: the averaging weakens as the lr
anneals.

Where it gains (section 3): higher val AUC in all 3 seed pairs in 92 of 93 slices, +0.0028 to +0.0126; the exception
is the 4,652 events without a b-tagged jet (seed pair 2 −0.0027), which also gain least. Half of the BCE gain (51%)
comes from the 3,110 events beyond the clip, and extreme logits persist (943-1,183 events beyond |logit| 16.12, up to
682-1,583). Its per-event loss changes are as reproducible as E014's and agree with them (Spearman between two E013
seeds 0.108; between E013 and E014, against independent control seeds, 0.120, 0.97 of the reproducible part): the two
decay strengths fix the same events.

The 5-epoch EMA helps here more than in any other arm: at the stop it is 0.0022-0.0025 val AUC above each seed's own
peak, close to E014's final weights (0.88374). Information only: the EMA readouts are not decisive in this screen.

## Follow-ups
- If the 120-epoch rerun of E014 shows the decline returning, strong decay with a 5-epoch weight EMA (recorded in every
  run) is the readout to check first: at wd 1e-2 the EMA turned a declining run into the arm's best weights.

---
type: experiment
id: E012-weight-decay-1e-3-against-1e-4-for-the-l
title: Weight decay 1e-3 against 1e-4 for the lr 4e-3 modern MLP
status: completed
result: inconclusive
hypothesis: Weight decay 1e-3 (an AdamW averaging timescale of 25.6 epochs instead
  of 256) lowers the final-weights val BCE of the lr 4e-3 modern MLP below E011's
  by more than twice E011's seed SD in the 3-seed mean and in all 3 seed pairs, without
  lowering the mean val AUC by more than one E011 seed SD
stage: screening
baseline: E011-i002-screen-control-the-lr-4e-3-modern-m
runs: [i002-wd1e-3/5684e72559-s1, i002-wd1e-3/5684e72559-s2, i002-wd1e-3/5684e72559-s3]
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
individual rows (I002 Diagnosis). Weight decay 1e-3 gives 25.6 epochs, inside the range the paper observed to be
optimal for multi-epoch training, between one epoch and the run length (l.984), which here is wd 6.4e-4 to 2.6e-2.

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
- Config `configs/modern/i002_wd1e-3.yaml`: `i002_control.yaml` with `optim.weight_decay: 1.0e-3`, nothing else
  changed; seeds 1-3; queue `queue/q008-i002-screen.yaml`; about 19 min per seed alone.
- Queued 2026-12-14 in q008 (entries 1, 7, 13): runs `i002-wd1e-3/5684e72559-s1`, `-s2`, `-s3`. CPU smoke check,
  2026-12-14 (5 epochs on the first 51,200 training and 20,000 validation rows, in a scratch project outside `runs/`):
  completed; AdamW's weight-matrix group carries weight_decay 1e-3 (biases 0). About 20 min per seed alone.

## Results
Analyzed 2026-12-14 (validation only). Scripts, figures, run health and the full compare table: E011, Results. Paired
differences are arm minus control on the same seed; the paired t interval (df 2) is information, not part of the rule
(diagnosis, section 0).

| seed | run | val BCE | − control | val AUC | − control | recalibrated val BCE | fixed-weight gap | peak val AUC (epoch) | active min |
|---|---|---|---|---|---|---|---|---|---|
| 1 | `i002-wd1e-3/5684e72559-s1` | 0.44855 | −0.01005 | 0.87384 | +0.00255 | 0.44175 | +0.04955 | 0.87561 (26) | 29.8 |
| 2 | `i002-wd1e-3/5684e72559-s2` | 0.44867 | −0.00603 | 0.87385 | +0.00280 | 0.44175 | +0.05063 | 0.87563 (28) | 24.1 |
| 3 | `i002-wd1e-3/5684e72559-s3` | 0.45247 | −0.01471 | 0.87272 | +0.00095 | 0.44354 | +0.05262 | 0.87443 (27) | 23.6 |

3-seed means ± sample SD: val BCE 0.44990 ± 0.00223 (control 0.46016 ± 0.00638), val AUC 0.87347 ± 0.00065 (control
0.87137 ± 0.00037). Paired differences, mean ± SD of the 3 pairs [paired t 95% interval]: val BCE −0.01026 ± 0.00434
[−0.0211, +0.0005], val AUC +0.00210 ± 0.00100 [−0.0004, +0.0046].

**Rule: inconclusive.** The mean val BCE drop, +0.01026, is not more than twice the control's seed SD (0.01277); the val
BCE is lower in all 3 seed pairs; the mean val AUC, 0.87347, is above the floor 0.87100. One condition fails while the
mean is below the control's, so the outcome is inconclusive (readout: "failed: mean margin").

Reported alongside (readout): recalibrated val BCE minus the control's −0.00307 (per seed −0.00377, −0.00414,
−0.00130), 30% of the raw gain; fixed-weight gap +0.05093 against the control's +0.05336, with a training BCE of
0.39804-0.39985 (control 0.40651-0.40704); peak − final val AUC +0.00175 (control +0.00117); ema5 − final val BCE
−0.00636 to −0.00511.

`labmind compare`, the rows of this arm (read at each run's best-val-AUC evaluation; issue I004):

```
grp  config    experiment      n  best val_auc       val_loss @sel      time/run  optim.weight_decay
A    427d380b  i002-control    3  0.8725 ± 3.56e-04  0.4461 ± 7.97e-04  24m13s    0.0001
B    5684e725  i002-wd1e-3     3  0.8752 ± 6.86e-04  0.4408 ± 8.81e-04  25m51s    0.001
B vs A: val_auc diff +0.00269 (Welch p=0.00913)
B vs A: val_loss @sel diff -0.00527 (Welch p=0.0016)
@sel: read at the evaluation where val_auc is best (the checkpoint selection keeps)
```

## Analysis
One decade of decay lowers the val BCE in every seed, but mostly in the tails: 96% of the mean BCE reduction comes from
the 3,110 validation events (0.62%) on which a control seed has |logit| above 16.12, and on the other events the
reduction is 0.0004 (diagnosis, section 3b); on these bulk events the val BCE is lower in all 3 seed pairs in only 10
of the 93 slices. After recalibration 30% of the gain remains. The AUC gain is small and consistent: higher in all 3
seed pairs in 87 of 93 slices, +0.0006 to +0.0049 per slice.

The trajectory is the control's (section 2): peaks at epochs 26-28, AUC decline from epochs 35-36, final val BCE
0.0087-0.0112 above its minimum; from epoch 30 to 40 the val BCE rises by 0.0061-0.0091 while the running training BCE
falls by 0.0113-0.0116. AdamW's timescale is 25.6 epochs at the peak lr and 164 at the lr of epoch 30; the weights end
28% smaller in norm than the control's (695-704 against 968-976) and dead units remain (0 / 1-3 / 25-34 / 73-79 /
94-96% in hidden layers 1-5). Read with E013 and E014: at lr 4e-3, wd 1e-3 is too weak to change the decline.

## Follow-ups
- None of its own; the decay series continues in E014, Follow-ups.

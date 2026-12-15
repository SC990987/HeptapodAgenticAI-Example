---
type: experiment
id: E014-weight-decay-2e-2-against-1e-4-for-the-l
title: Weight decay 2e-2 against 1e-4 for the lr 4e-3 modern MLP
status: completed
result: supported
hypothesis: Weight decay 2e-2 (an AdamW averaging timescale of 1.3 epochs instead
  of 256) lowers the final-weights val BCE of the lr 4e-3 modern MLP below E011's
  by more than twice E011's seed SD in the 3-seed mean and in all 3 seed pairs, without
  lowering the mean val AUC by more than one E011 seed SD
stage: screening
baseline: E011-i002-screen-control-the-lr-4e-3-modern-m
runs: [i002-wd2e-2/87a97516e5-s1, i002-wd2e-2/87a97516e5-s2, i002-wd2e-2/87a97516e5-s3]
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
individual rows (I002 Diagnosis). Weight decay 2e-2 gives 1.3 epochs, near the short end of the range the paper
observed to be optimal for multi-epoch training (between one epoch and the run length, l.984; wd 6.4e-4 to 2.6e-2
here) and at the upper end of the normalized rule of arxiv:1711.05101 (torch wd 0.01-0.02 here).

Prediction: the final-weights val BCE falls below E011's in every seed, and the fixed-weight gap shrinks. Stronger
decay also shrinks the logits of this unnormalized MLP, so part of a BCE gain may be calibration; the AUC condition
and the recalibrated BCE separate the two. Too strong a decay can underfit: the training BCE rises and the val AUC
falls, which the AUC condition catches.

Decision rule (the common rule of the I002 screen, E011): supported if the 3-seed mean val BCE of the final weights
is below E011's by more than twice E011's seed SD, lower than E011's in all 3 seed pairs, and the mean val AUC of
the final weights is no lower than E011's mean minus one E011 seed SD; refuted if the mean val BCE is not below
E011's; inconclusive otherwise. Among the decay arms that pass (E012-E014), the one with the largest BCE drop is the
decay candidate; it is rerun at 120 epochs before any final model, since high decay can move the overfitting point
later instead of removing it (arxiv:2509.14786, l.826).

Metric, fidelity and readout: as E011.

## Setup
- Config `configs/modern/i002_wd2e-2.yaml`: `i002_control.yaml` with `optim.weight_decay: 2.0e-2`, nothing else
  changed; seeds 1-3; queue `queue/q008-i002-screen.yaml`; about 19 min per seed alone.
- Queued 2026-12-14 in q008 (entries 3, 9, 15): runs `i002-wd2e-2/87a97516e5-s1`, `-s2`, `-s3`. CPU smoke check,
  2026-12-14 (5 epochs on the first 51,200 training and 20,000 validation rows, in a scratch project outside `runs/`):
  completed; AdamW's weight-matrix group carries weight_decay 2e-2 (biases 0). About 20 min per seed alone.

## Results
Analyzed 2026-12-14 (validation only). Scripts, figures, run health and the full compare table: E011, Results; paired
differences and intervals as in E012, Results.

| seed | run | val BCE | − control | val AUC | − control | recalibrated val BCE | fixed-weight gap | peak val AUC (epoch) | active min |
|---|---|---|---|---|---|---|---|---|---|
| 1 | `i002-wd2e-2/87a97516e5-s1` | 0.42635 | −0.03225 | 0.88369 | +0.01240 | 0.42497 | +0.02546 | 0.88379 (39) | 29.8 |
| 2 | `i002-wd2e-2/87a97516e5-s2` | 0.42537 | −0.02933 | 0.88415 | +0.01311 | 0.42406 | +0.02497 | 0.88426 (38) | 26.0 |
| 3 | `i002-wd2e-2/87a97516e5-s3` | 0.42698 | −0.04020 | 0.88340 | +0.01163 | 0.42547 | +0.02685 | 0.88347 (38) | 24.6 |

3-seed means ± sample SD: val BCE 0.42623 ± 0.00081, val AUC 0.88374 ± 0.00038. Paired differences [paired t 95%]: val
BCE −0.03393 ± 0.00562 [−0.0479, −0.0200], val AUC +0.01238 ± 0.00074 [+0.0105, +0.0142].

**Rule: supported; the decay candidate.** The mean val BCE drop, +0.03393, is 2.7 times the threshold 0.01277; the val
BCE is lower in all 3 seed pairs (−0.03225, −0.02933, −0.04020); the mean val AUC, 0.88374, is above the floor 0.87100.
Of the supported decay arms (E013, E014) it has the largest mean drop, so it is the decay candidate for the 120-epoch
rerun; it also has the largest drop of all supported arms (readout).

Reported alongside (readout): recalibrated val BCE minus the control's −0.02058 (per seed −0.02055, −0.02183,
−0.01937), 61% of the raw gain, the largest recalibrated gain of the screen; fixed-weight gap +0.02576, half the
control's (+0.05336), with a training BCE of 0.40013-0.40089 (control 0.40651-0.40704); training minus validation AUC
+0.01396 (control +0.02265); peak − final val AUC +0.00009; both EMAs within 0.0009 val BCE of the final weights.

`labmind compare`, the rows of this arm (read at each run's best-val-AUC evaluation; issue I004):

```
grp  config    experiment      n  best val_auc       val_loss @sel      time/run  optim.weight_decay
A    427d380b  i002-control    3  0.8725 ± 3.56e-04  0.4461 ± 7.97e-04  24m13s    0.0001
D    87a97516  i002-wd2e-2     3  0.8838 ± 3.94e-04  0.4259 ± 8.01e-04  26m47s    0.02
D vs A: val_auc diff +0.01131 (Welch p=3.57e-06)
D vs A: val_loss @sel diff -0.02016 (Welch p=6.52e-06)
@sel: read at the evaluation where val_auc is best (the checkpoint selection keeps)
```

## Analysis
Where it gains (diagnosis, section 3): everywhere. The val AUC is above the control's in all 93 slices (validation
deciles of the 7 high-level masses, lepton pT and missing energy, and the number of b-tagged jets) and in all 3 seed
pairs of each, by +0.0086 (m_jj decile 4) to +0.0191 (m_wbb decile 1), median +0.0128, slightly more in the outer
deciles (+0.0143) than in the middle ones (+0.0126). The BCE gain lies mostly in the bulk: 31% comes from the 3,110
events on which a control seed has |logit| above 16.12; on the other events the val BCE falls by 0.0235, in all 3 seed
pairs of every slice. The extreme logits are gone: 20-29 events beyond 16.12, largest |logit| 29-88 (control 831-1,533
events, up to 2,708-8,269).

Against E003's DN on the same validation rows: per slice, E014's gain over the control correlates +0.90 with the DN's
lead over the control (+0.0080 to +0.0196) and closes 0.74-1.20 of it (median 1.08). Over the whole split E014's final
weights (val AUC 0.88374 ± 0.00038, val BCE 0.42623 ± 0.00081; 3 seeds, 40 epochs) are level with the DN at the 2014-rule
stop (0.88307 ± 0.00178 and 0.42595 ± 0.00294; 5 seeds, epochs 843-893; `eval/val.json` of
`baldi2014-dn-all-published/21642f2c1e-s1` to `-s5`). This is a validation reading of a screening arm, not a claim: a
comparison with the DN goes through the rigor review and the final model's own seeds.

Mechanism (sections 2-3). Unlike E013, E014 halves the fixed-weight gap: its training BCE (0.4001-0.4009) is below the
control's (0.4065-0.4070) but above E013's (0.3868-0.3887), while its val BCE is the lowest. No unit of any hidden layer
is dead at the final weights (the control loses 80-97% of layers 4-5); the median |pre-activation| in hidden layers 2-5
is 3.4-6.9 (control 47-2,360); total weight norm 172-175 (control 968-976); the whole-run shrink factor
exp(−wd Σ lr) is 1.6e-7, so nothing of the initialization survives.

Removed or delayed (section 2). E014 peaks at epochs 38-39 and ends flat: val AUC e40 − e37 −0.00004 to +0.00005, val
BCE 0.00032-0.00044 above its minimum (epochs 36-38), small against the seed SD at epoch 40 (0.00038 and 0.00081) but
positive in all 3 seeds. From epoch 30 to 40 the running training BCE falls by 0.0213-0.0221 and the val BCE by only
0.0031-0.0046, so the generalization gap grows by +0.017 to +0.019, as fast as the control's (+0.013 to +0.028). The
anneal weakens the decay: AdamW's timescale 1/(lr × wd × 9,765 steps) is 1.28 epochs at the peak lr, 2.55 at the
run's mean lr, but 8.2 at the lr of epoch 30, 30 at epoch 35 and 512 at epoch 40. The peak moves later as the decay
grows (control 23-29, E012 26-28, E013 30-32, E014 38-39), and E013, at half this decay, peaked at epochs 30-32 and
then declined. In a 40-epoch schedule a later decline of E014 would fall after the end, so the screen cannot tell
removal from delay; the registered 120-epoch rerun decides.

Decay series (section 2b; final weights, 3-seed means): per decade of weight decay the val BCE falls by 0.0103 (1e-4 to
1e-3), 0.0100 (1e-3 to 1e-2) and 0.0454 (1e-2 to 2e-2), and the val AUC rises by 0.0021, 0.0050 and 0.0175. The best
decay is at 2e-2 or above: the bracket is open upward.

## Follow-ups
- The registered 120-epoch rerun (0.9 h per seed; I002 Candidate fix 1) tells removal from delay.
- The bracket is open: wd 4e-2 would give a timescale of 0.64 epochs at the peak lr (1.28 at the mean lr), below the
  one-epoch end of the range arxiv:2405.13698 observed to be optimal (I002, Literature; card l.984). A 40-epoch arm at
  4e-2 would show whether the optimum lies above 2e-2.
- At lr 4e-3 this decay leaves no dead unit in any hidden layer, while I003's collapses kill a whole layer (E008 at
  lr 2e-3, E015 and E016 at lr 4e-3): a candidate fix for I003 (recorded in I003, Diagnosis).

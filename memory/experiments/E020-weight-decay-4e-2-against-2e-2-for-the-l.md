---
type: experiment
id: E020-weight-decay-4e-2-against-2e-2-for-the-l
title: Weight decay 4e-2 against 2e-2 for the lr 4e-3 modern MLP at 40 epochs
status: completed
result: refuted
hypothesis: Weight decay 4e-2 (an AdamW timescale of 0.64 epochs at the peak lr) lowers
  the final-weights val BCE of the lr 4e-3 modern MLP below E014's by more than twice
  E014's seed SD in the 3-seed mean and in all 3 seed pairs, without lowering the
  mean val AUC by more than one E014 seed SD
stage: confirmation
baseline: E014-weight-decay-2e-2-against-1e-4-for-the-l
runs: [i002-wd4e-2/c7116377e7-s1, i002-wd4e-2/c7116377e7-s2, i002-wd4e-2/c7116377e7-s3]
queue: queue/q010-i002-confirm.yaml
sources: ['arxiv:2405.13698', I002-modern-mlp-peaks-early-then-memorizes]
tags: [modern, confirmation, I002, weight-decay]
date: '2026-12-14'
---

## Hypothesis and prediction
The screen's decay series did not bracket the optimum. For weight decay 1e-4, 1e-3, 1e-2 and 2e-2 the final-weights
val BCE was 0.46016, 0.44990, 0.43990 and 0.42623 and the val AUC 0.87137, 0.87347, 0.87847 and 0.88374 (I002 screen
readout, 2026-12-14). Weight decay 4e-2 halves the AdamW timescale tau_epoch = 1/(lr x wd x 9,765 steps) to 0.64
epochs at the peak lr (1.28 at the mean lr of the cosine schedule), below the one-epoch end of the range
arxiv:2405.13698 observed to be optimal for multi-epoch training (card, l.984).

Prediction: no further gain (refuted or inconclusive), which places the optimum between 1e-2 and 4e-2; a pass leaves
the bracket open.

Decision rule: the screen's common rule (E011) with E014 as the comparator, on the same seeds. E014's values come from
its `eval/val.json` (I002 screen readout of 2026-12-14): val BCE 0.42623 ± 0.00081, val AUC 0.88374 ± 0.00038
(sample SD, ddof 1). Supported if the 3-seed mean final-weights val BCE is below E014's by more than twice E014's val
BCE seed SD (below 0.42461), lower than E014's in all 3 seed pairs, and the mean val AUC is no lower than E014's mean
minus one E014 val AUC seed SD (0.88336); refuted if the mean val BCE is not below E014's; inconclusive otherwise. A
run whose final weights give one score for every validation row (val AUC 0.5000) gives its arm no verdict. Choice of
the final configuration: as E019.

Metric, fidelity and readout: as E011 (final weights after 40 epochs, full protocol data, seeds 1-3 paired with
E014's). No test evaluation.

## Setup
- Config `configs/modern/i002_wd4e-2.yaml`: `i002_control.yaml` with `optim.weight_decay: 4.0e-2`, nothing else
  changed (as `i002_wd2e-2.yaml`); seeds 1-3; queue `queue/q010-i002-confirm.yaml`. About 25-30 min per seed alone
  (E014's runs).
- Queued 2026-12-14 in q010 (entries 0, 3, 6, first at each seed): runs `i002-wd4e-2/c7116377e7-s1`, `-s2`, `-s3`,
  about 27 min each alone (25-30). Against `i002_control.yaml`, and against E014's `i002_wd2e-2.yaml`, only
  `experiment.name` and `optim.weight_decay` differ (`tests/test_configs.py`). Readout: as E019
  (`analysis/i002_confirm_readout.py`).
- CPU smoke check, 2026-12-14 (5 epochs on the first 51,200 training and 20,000 validation rows, 3 threads, in a
  scratch project outside `runs/`): completed; AdamW's weight-matrix group (the 6 weight matrices) carries
  weight_decay 4e-2, the biases 0. About 93,000 samples/s on the CPU, peak memory footprint 0.46 GB.

## Results
Analyzed 2026-12-15 (validation only; no test evaluation). Readout, scripts and figures: as E019, Results. Final
weights from each run's `eval/val.json` (epoch 40).

| seed | run | val BCE | − E014 | val AUC | − E014 | recalibrated val BCE | fixed-weight training BCE | fixed-weight gap | active min |
|---|---|---|---|---|---|---|---|---|---|
| 1 | `i002-wd4e-2/c7116377e7-s1` | 0.44131 | +0.01496 | 0.87354 | −0.01015 | 0.44091 | 0.43752 | +0.00379 | 24.8 |
| 2 | `i002-wd4e-2/c7116377e7-s2` | 0.43991 | +0.01455 | 0.87453 | −0.00963 | 0.43950 | 0.43554 | +0.00437 | 24.9 |
| 3 | `i002-wd4e-2/c7116377e7-s3` | 0.44259 | +0.01561 | 0.87286 | −0.01054 | 0.44216 | 0.43895 | +0.00363 | 24.6 |

3-seed means ± sample SD: val BCE 0.44127 ± 0.00134, val AUC 0.87364 ± 0.00084 (E014: 0.42623 ± 0.00081, 0.88374 ±
0.00038). Paired differences from E014 [paired t 95%, df 2]: val BCE +0.01504 ± 0.00054 [+0.01371, +0.01637] (Welch p
0.00027), val AUC −0.01010 ± 0.00046 [−0.01124, −0.00897] (Welch p 0.00049). Paired DeLong, same seed: −0.01015 (z
−44.8), −0.00963 (z −43.3), −0.01054 (z −45.6).

**Rule: refuted.** The mean val BCE, 0.44127, is not below E014's 0.42623 (+0.01504); it is higher in all 3 seed
pairs, and the mean val AUC, 0.87364, is below the floor 0.88336. Against the control E011 the arm still gains (val
BCE −0.01889, val AUC +0.00227, 3-seed means). With the screen's decay series (final weights, 3-seed means; I002
screen readout) the best decay at lr 4e-3 and 40 epochs lies between 1e-2 and 4e-2: val BCE 0.43990 at 1e-2, 0.42623
at 2e-2, 0.44127 at 4e-2; val AUC 0.87847, 0.88374, 0.87364.

Reported alongside (readout): recalibrated val BCE 0.44086 (E014 0.42483; per seed +0.01594, +0.01544, +0.01668);
fixed-weight gap +0.00393 (E014 +0.02576); training − validation AUC +0.00242 (E014 +0.01396); peak val AUC and lowest
val BCE at epoch 40 in every seed; EMA-1 within 0.0003 of the final weights, EMA-5 worse by 0.02305 val BCE and
0.00749 val AUC.

`labmind compare`, the rows of this arm and its comparator (read at each run's best-val-AUC evaluation; issue I004;
here epoch 40, the final weights; the full table is in E019, Results):

```
grp  config    experiment            n  states       best val_auc       val_loss @sel      time/run  optim.weight_decay
A    87a97516  i002-wd2e-2           3  completed:3  0.8838 ± 3.94e-04  0.4259 ± 8.01e-04  26m47s    0.02
C    c7116377  i002-wd4e-2           3  completed:3  0.8736 ± 8.38e-04  0.4413 ± 0.0013    24m45s    0.04
C vs A: val_auc diff -0.01020 (Welch p=0.000436)
C vs A: val_loss @sel diff +0.01537 (Welch p=0.000261)
@sel: read at the evaluation where val_auc is best (the checkpoint selection keeps)
```

## Analysis
Run health (diagnosis, section 0). The 3 runs completed without a resume in 24.6-24.9 active minutes at 282-284k
samples/s. They logged `early_stopping_deferred` at epochs 15, 14, 14, during the unstable phase described below, and
stopped at `max_epochs` (40). Against E014's `config.yaml` only `experiment.name` and `optim.weight_decay` differ.

The first half is unstable (section 3; figure `i002-confirm-e020-instability`). In every seed the running training BCE
(2,000-step means) jumps during epochs 5-19, while the learning rate is 58-96% of its peak. Seed 1 has 4 jumps above
0.05 within an epoch, the largest +1.741 at epoch 11 (to a running BCE of 2.23). Seed 2 has 7, with 19 records at or
above 0.68 (the base rate's entropy is 0.6913) and val AUC below 0.6 at the end of epochs 6, 8 and 13 (lowest 0.4963).
Seed 3 has 3, with 18 records at or above 0.68 and val AUC below 0.6 at epochs 5-9 and 12 (lowest 0.4701). The network
falls to a constant output, for up to five epochs in a row, and then recovers. E014, at half the decay, has no record
at or above 0.68, and its largest jump within an epoch is +0.0052. At `es_trigger.pt` (epochs 14-15) no unit is dead,
apart from 2% of layer 2 in seed 3; at the final weights seed 1 has 4% of layer 4 and 14% of layer 5 dead, seeds 2 and
3 none (first 20,000 validation rows; largest pre-activation below −10). The total weight norm ends at 106-114 (E014
172-175).

At the final weights the network is underfit and well calibrated. The fixed-weight training BCE is 0.4355-0.4390 (E014
0.4001-0.4009), the gap +0.0036 to +0.0044, the training AUC 0.875-0.877, below E014's val AUC; the Platt slope is
0.993-1.001 and the calibration part of the val BCE 0.0004. The runs were still improving when the schedule ended:
over the last 5 epochs the val BCE falls by 0.0034-0.0054 and the val AUC rises by 0.0020-0.0027 (E014: −0.00015 to
+0.00013 and +0.0003 to +0.0006). These runs cannot separate the two candidate causes of the underfit: the epochs lost
to the collapses and the stronger decay itself. The EMA-5 does not measure underfitting here: it still carries weights
from the unstable phase (val BCE 0.623, 0.811, 0.691 at epoch 15; 0.4543, 0.4525, 0.4862 at epoch 40, against the live
weights' 0.4413, 0.4399, 0.4426).

Why the decay destabilizes: at the peak learning rate, decoupled decay alone shrinks the weight matrices by exp(−lr ×
wd × 9,765) = 0.210 per epoch at 4e-2, against 0.458 at 2e-2 and 0.996 at 1e-4 (section 3f): an AdamW timescale of
0.64 epochs, below the one-epoch end of the range arxiv:2405.13698 observed to be optimal (card, l.984). A hypothesis,
not tested: the same strong shrink may be what lets the collapsed network recover, since I003's collapses at weight
decay 1e-4 never recovered; no checkpoint exists from inside a collapse to check it. E019, at 2e-2 over 120 epochs,
shows the same kind of jumps in a weak form (E019, Analysis), so at lr 4e-3 the onset of this instability lies near
2e-2.

## Follow-ups
- The collapse with recovery is evidence for I003 (a third trigger: weight decay 4e-2 at lr 4e-3, 5×512, no
  normalization).
- The decay bracket at 40 epochs is (1e-2, 4e-2); whether a value between 2e-2 and 4e-2 does better is not known, and
  is not pursued: the registered final configuration is E019's.

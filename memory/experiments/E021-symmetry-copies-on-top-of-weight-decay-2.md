---
type: experiment
id: E021-symmetry-copies-on-top-of-weight-decay-2
title: Symmetry copies on top of weight decay 2e-2 for the lr 4e-3 modern MLP at 40
  epochs
status: completed
result: refuted
hypothesis: Training on random symmetry copies together with weight decay 2e-2 lowers
  the final-weights val BCE of the lr 4e-3 modern MLP below E014's (decay 2e-2 alone)
  by more than twice E014's seed SD in the 3-seed mean and in all 3 seed pairs, without
  lowering the mean val AUC by more than one E014 seed SD
stage: confirmation
baseline: E014-weight-decay-2e-2-against-1e-4-for-the-l
runs: [i002-wd2e-2-symmetry/5d777b19e9-s1, i002-wd2e-2-symmetry/5d777b19e9-s2, i002-wd2e-2-symmetry/5d777b19e9-s3]
queue: queue/q010-i002-confirm.yaml
sources: ['arxiv:2002.01427', 'arxiv:1907.10905', I002-modern-mlp-peaks-early-then-memorizes]
tags: [modern, confirmation, I002, weight-decay, augmentation, symmetry]
date: '2026-12-14'
---

## Hypothesis and prediction
Weight decay 2e-2 (E014) and symmetry copies (E017) both pass the screen and act on different things. E014 acts on
the weights: its fixed-weight training BCE is 0.400 against the control's 0.407, while its gap halves (0.026 against
0.053). E017 acts on the data: trained on one of the 8 symmetry copies of each event per epoch, it fits the training
rows less (training BCE 0.417) and has a gap of 0.021 (I002 screen readout). If the two effects add, the
combination's final-weights val BCE falls below E014's. Against it: a score ensemble of an E014 network with an E017
network gains less over E014 alone than an ensemble of two E014 seeds (val AUC 0.88510-0.88589 against
0.88750-0.88813, `analysis/i002_screen_diagnosis.py`), so the two arms' predictions are no more complementary than
two seeds'. That bears on their predictions, not on training with both.

Prediction: a gain smaller than either fix's own gain in the screen.

Decision rule: as E020, with E014 as the comparator on the same seeds. Choice of the final configuration: as E019.

Metric, fidelity and readout: as E011 (final weights after 40 epochs, full protocol data, seeds 1-3 paired with
E014's). No test evaluation.

## Setup
- Config `configs/modern/i002_wd2e-2_symmetry.yaml`: `i002_wd2e-2.yaml` (E014) with `train.augment.symmetry: true`
  (E017's switch), nothing else changed; seeds 1-3; queue `queue/q010-i002-confirm.yaml`.
- E014's runs are the comparator: same seeds and fidelity, and the same code path (training with the augmentation off
  is unchanged since commit 6118f60, under which E014 ran). Symmetry copies cost no measurable time on the GPU (q009
  check), so about 25-30 min per seed alone.
- Queued 2026-12-14 in q010 (entries 1, 4, 7, second at each seed): runs `i002-wd2e-2-symmetry/5d777b19e9-s1`,
  `-s2`, `-s3`, about 27 min each alone (25-30). Against `i002_wd2e-2.yaml` only `experiment.name` and
  `train.augment.symmetry` differ, and against E017's `i002_symmetry.yaml` only `experiment.name` and
  `optim.weight_decay` (`tests/test_configs.py`). Readout: as E019 (`analysis/i002_confirm_readout.py`).
- CPU smoke check, 2026-12-14 (5 epochs on the first 51,200 training and 20,000 validation rows, 3 threads, in a
  scratch project outside `runs/`): completed; the run printed `[higgs] train.augment: symmetry copies (8 elements;
  azimuthal half-periods 1.7413455-1.7435225)` and logged its `augment` event, and AdamW's weight-matrix group carries
  weight_decay 2e-2, the biases 0. About 89,000 samples/s on the CPU, peak memory footprint 0.46 GB.

## Results
Analyzed 2026-12-15 (validation only; no test evaluation). Readout, scripts and figures: as E019, Results. Final
weights from each run's `eval/val.json` (epoch 40).

| seed | run | val BCE | − E014 | val AUC | − E014 | recalibrated val BCE | fixed-weight training BCE | fixed-weight gap | active min |
|---|---|---|---|---|---|---|---|---|---|
| 1 | `i002-wd2e-2-symmetry/5d777b19e9-s1` | 0.43359 | +0.00724 | 0.87889 | −0.00479 | 0.43259 | 0.41371 | +0.01989 | 25.5 |
| 2 | `i002-wd2e-2-symmetry/5d777b19e9-s2` | 0.42410 | −0.00127 | 0.88461 | +0.00046 | 0.42320 | 0.40550 | +0.01860 | 25.5 |
| 3 | `i002-wd2e-2-symmetry/5d777b19e9-s3` | 0.42310 | −0.00388 | 0.88512 | +0.00173 | 0.42229 | 0.40543 | +0.01767 | 25.2 |

3-seed means ± sample SD: val BCE 0.42693 ± 0.00579, val AUC 0.88288 ± 0.00346 (E014: 0.42623 ± 0.00081, 0.88374 ±
0.00038). Paired differences from E014 [paired t 95%, df 2]: val BCE +0.00070 ± 0.00582 [−0.01375, +0.01514] (Welch p
0.85), val AUC −0.00087 ± 0.00346 [−0.00945, +0.00771] (Welch p 0.71). Paired DeLong, same seed: −0.00479 (z −23.2),
+0.00046 (z +2.3, p 0.02), +0.00173 (z +9.5).

**Rule: refuted.** The mean val BCE, 0.42693, is not below E014's 0.42623 (+0.00070); per seed the arm is +0.00724,
−0.00127 and −0.00388 from E014, and its mean val AUC, 0.88288, is below the floor 0.88336. The two fixes do not add:
against the control E011 the combination gains −0.03323 val BCE and +0.01151 val AUC, decay 2e-2 alone (E014) −0.03393
and +0.01238, symmetry copies alone (E017) −0.02227 and +0.00564 (3-seed means of the final weights).

Reported alongside (readout): recalibrated val BCE 0.42603 (per seed +0.00762, −0.00086, −0.00318 from E014's);
fixed-weight gap +0.01872 (E014 +0.02576), with a training BCE of 0.40543-0.41371 (E014 0.40013-0.40089); peak val AUC
at epochs 39-40, within 0.0001 of the final weights; EMA-1 0.0002-0.0003 below the final weights' val BCE, EMA-5
−0.0002 to +0.0017 from it.

`labmind compare`, the rows of this arm and its comparator (read at each run's best-val-AUC evaluation; issue I004;
here epochs 39-40; the full table is in E019, Results):

```
grp  config    experiment            n  states       best val_auc       val_loss @sel      time/run  optim.weight_decay  train.augment.symmetry
A    87a97516  i002-wd2e-2           3  completed:3  0.8838 ± 3.94e-04  0.4259 ± 8.01e-04  26m47s    0.02                None
D    5d777b19  i002-wd2e-2-symmetry  3  completed:3  0.8829 ± 0.0034    0.4269 ± 0.0057    25m25s    0.02                True
D vs A: val_auc diff -0.00094 (Welch p=0.681)
D vs A: val_loss @sel diff +0.00096 (Welch p=0.798)
@sel: read at the evaluation where val_auc is best (the checkpoint selection keeps)
```

## Analysis
Run health (diagnosis, section 0). The 3 runs completed without a resume in 25.2-25.5 active minutes at 277-280k
samples/s; each logged its `augment` event and printed `train.augment: symmetry copies (8 elements; azimuthal
half-periods 1.7413455-1.7436002)`. Against E014's `config.yaml` only `experiment.name` and `train.augment.symmetry`
differ.

The verdict rests on seed 1 (section 1; figure `i002-confirm-e021-seed1`). Seeds 2 and 3 are below E014 in val BCE
(−0.00127, −0.00388); seed 1 is above it by 0.00724 and below it by 0.00479 in val AUC. Seed 1 is a valid run, and the
rule counts all 3 seeds.

Seed 1 is not unstable. The largest rise of its running training BCE within an epoch is +0.0017 (seeds 2 and 3:
+0.0016, +0.0049; I003's collapses +0.019 to +0.067); no unit of any hidden layer is dead at `best.pt` or `last.pt`;
its total weight norm (170.6) and AdamW second moments are like the other seeds' (166.1, 167.5); its `stdout.log` has
no warning. It fits more slowly: its running training BCE is above both other seeds' from epoch 10 on, and the deficit
grows (seed 1 minus the mean of seeds 2-3: +0.0020 at epoch 10, +0.0052 at 25, +0.0082 at 40). Its val BCE trails by
0.0043 at epoch 10, 0.0135 at 20 and 0.0100 at 40, and its val AUC by 0.0060 at 40. The deficit is the same across
input space: seed 1 is below both other seeds in all 93 slices of E019's analysis (by 0.0035-0.0166 val AUC, median
0.0059). Its EMA-1 is lowest at 0.43070 (epoch 32), against 0.42215 and 0.42122.

Seed 1 lags in the other arms too. Seeds share their initial weights and data order across arms, and E017 and E021
also share their symmetry draws. E014's seed 1 trailed mid-run (training BCE +0.0035 to +0.0044 at epochs 10-20, val
BCE +0.0069 at epoch 15 and +0.0101 at 20) and caught up by epoch 40 (val BCE +0.0002). E017's seed 1 ends last in its
arm (val BCE +0.0026, training BCE +0.0023 at epoch 40; below both other seeds in 77 of 93 slices). With symmetry
copies the lag does not close within 40 epochs. Three seeds cannot tell one unlucky draw from a heavy tail of the seed
distribution under the augmentation: E021's val BCE seed SD (0.00579) is 7 times E014's (0.00081) and 3.7 times E017's
(0.00158).

In seeds 2 and 3 the copies act as they did in E017: the fixed-weight gap falls further (+0.0186, +0.0177 against
E014's +0.0250 to +0.0269) while the training BCE rises (0.4055, 0.4054 against 0.4001-0.4009), for a net val BCE gain
of 0.0013 and 0.0039 over E014's seeds.

## Follow-ups
- Symmetry copies do not add to weight decay 2e-2 at 40 epochs. Whether they slow E019's late memorization (which sets
  in during the anneal of a 120-epoch run) is untested.
- More seeds would show whether seed 1's lag is a tail of the seed distribution under the augmentation; not needed for
  I002's choice.

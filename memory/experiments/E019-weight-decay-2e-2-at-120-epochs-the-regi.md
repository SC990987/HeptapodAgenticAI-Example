---
type: experiment
id: E019-weight-decay-2e-2-at-120-epochs-the-regi
title: 'Weight decay 2e-2 at 120 epochs: the registered rerun of the I002 decay candidate'
status: completed
result: inconclusive
hypothesis: 'If weight decay 2e-2 removes the memorization of the lr 4e-3 modern MLP
  instead of delaying it, a 120-epoch cosine run of E014''s configuration shows no
  post-peak decline at its final weights: in every seed the final-weights val BCE
  is within 0.002 of the run''s lowest val BCE and the val AUC within 0.0005 of its
  peak'
stage: confirmation
baseline: E014-weight-decay-2e-2-against-1e-4-for-the-l
runs: [i002-wd2e-2-120ep/e436bf34ef-s1, i002-wd2e-2-120ep/e436bf34ef-s2, i002-wd2e-2-120ep/e436bf34ef-s3]
queue: queue/q010-i002-confirm.yaml
sources: ['arxiv:2509.14786', 'arxiv:2405.13698', I002-modern-mlp-peaks-early-then-memorizes]
tags: [modern, confirmation, I002, weight-decay, training-length]
date: '2026-12-14'
---

## Hypothesis and prediction
E014 (weight decay 2e-2, 40 epochs) passed the I002 screen's rule with the largest gain: final-weights val BCE
0.42623 ± 0.00081 against the control's 0.46016 ± 0.00638, val AUC 0.88374 ± 0.00038 against 0.87137 ± 0.00037
(I002 screen readout, 2026-12-14). Within its 40 epochs it shows no decline (peak at epochs 38-39, within 0.0001 AUC
of its final weights), but over epochs 30-40 its training BCE fell by 0.021-0.022 while its val BCE fell by
0.003-0.005, so its train-val gap grew by 0.017-0.019, as fast as the control's (`analysis/i002_screen_diagnosis.py`),
and after epoch 35 the learning rate is at most 4% of its peak, too small for a decline to show. Stronger decay can
move the overfitting point later instead of removing it (arxiv:2509.14786, l.826); E011 and E014 registered this
rerun before any final model. Over 120 epochs the cosine schedule stays above half its peak learning rate for the
first 60. E009, the lr 2e-3 control with weight decay 1e-4 at 120 epochs, lost 0.0233 and 0.0252 val AUC from its
peak by its final weights (I002, Symptom).

Prediction: none firm. E014's growing gap predicts that the decline returns (refuted); its timescale of 1.3 epochs,
which keeps the weights close to an average of recent updates, predicts that it does not (supported). Under the
normalized rule of arxiv:1711.05101 (l.985) the decay would fall as sqrt(1/T), to about 1.15e-2 at 120 epochs; E019
keeps 2e-2 as registered, a relatively stronger decay than E014's, so a decline that returns despite it is the
stronger evidence for delay.

Decision rule (removal or delay), read from each run's per-epoch 'eval' records in `metrics.jsonl` (epochs 1-120)
and its final weights (`eval/val.json`, epoch 120), the peak being the first epoch with the highest val AUC, as in
the screen readout:
- supported (removal) if in all 3 seeds the final-weights val BCE is within 0.002 of the run's lowest per-epoch val
  BCE and the final-weights val AUC within 0.0005 of the run's peak val AUC;
- refuted (delay) if the 3-seed mean of the final-weights val BCE minus the run's lowest val BCE exceeds 0.005, or
  the 3-seed mean of the peak val AUC minus the final-weights val AUC exceeds 0.001;
- inconclusive otherwise.
A run whose final weights give one score for every validation row (val AUC 0.5000) gives its arm no verdict (rigor
review of the screen, 2026-12-14). The bounds are about five times E014's own residuals at 40 epochs (0.00032-0.00044
in BCE, 0.00008-0.00010 in AUC) and below the control's decline at lr 4e-3 (0.009-0.021 in BCE, 0.0011-0.0012 in AUC).

Choice of the final configuration (I002 step 5), common to E019, E020 and E021 and fixed before their runs: among
E014, E019, E020 and E021, leaving out arms with no verdict, the arm with the lowest 3-seed mean final-weights val BCE
whose mean val AUC is no lower than E014's mean minus one E014 val AUC seed SD (0.88336). An arm within twice E014's
val BCE seed SD (0.00162) of the lowest is tied with it, and a tie goes to the cheaper arm (40 epochs before 120,
one switch before two); a tie between E014 and E020, which cost the same, goes to E014, the comparator. The final
model trains that configuration with fresh seeds.

Reported alongside, not decisive: the per-epoch curves, the fixed-weight gap of the final weights (500k training rows
drawn with seed 20261213, eval mode), the isotonic-recalibrated val BCE and the EMA readouts at the stop, as in the
screen. No test evaluation.

## Setup
- Config `configs/modern/i002_wd2e-2_120ep.yaml`: `i002_wd2e-2.yaml` (E014) with `train.max_epochs: 120` and
  `train.early_stopping.min_epochs: 120` (as E009's `mlp_adamw_120ep.yaml`: the cosine schedule spans
  `train.max_epochs`, one warm-up epoch, then down to 1e-5 at the end of epoch 120), nothing else changed; seeds 1-3;
  queue `queue/q010-i002-confirm.yaml`.
- Full protocol data (train rows [0, 10M), the full 500k validation split).
- Cost: E014's runs took 24.6-29.8 min for 40 epochs (`labmind runs`), so about 1.2-1.5 h per seed alone.
- Queued 2026-12-14 in q010 (entries 2, 5, 8, each after E020 and E021 at its seed): runs
  `i002-wd2e-2-120ep/e436bf34ef-s1`, `-s2`, `-s3`, about 80 min each alone (74-89: three times E014's 40-epoch
  times); 6.7 h for the queue (6.2-7.5). Against `i002_wd2e-2.yaml` only `experiment.name`, `train.max_epochs` and
  `train.early_stopping.min_epochs` differ (`tests/test_configs.py`).
- Readout `analysis/i002_confirm_readout.py`, written before any run of q010 and checked on fake run directories
  (`tests/test_i002_confirm_readout.py`): this rule, E020's and E021's, the "no verdict" case, the choice of the final
  configuration with its tie rule, and the items reported alongside; CPU only, 3 threads, no test split. Run on the
  real runs with `--json-only` on 2026-12-14, it reads E014's values as the records state them (0.42623 ± 0.00081,
  0.88374 ± 0.00038; threshold 0.42461, floor 0.88336, tie band 0.00162) and finds E014's runs peaking at epochs 39,
  38, 38, as in E014's record.
- CPU smoke check, 2026-12-14 (first 51,200 training and 20,000 validation rows, 3 threads, in a scratch project
  outside `runs/`; stopped by `runtime.max_hours` after 8 epochs, exit code 3, resumable): the learning rate logged at
  the end of epochs 1-8 equals the cosine over 120 epochs exactly (0.0039662 at epoch 8, against 0.0036929 for a
  40-epoch cosine). On the full data the schedule gives 0.00303 (76% of the peak) at the end of epoch 40, stays above
  half the peak through epoch 60 and reaches 1e-5 at the end of epoch 120 (`higgs.schedules.lr_at`); with
  `min_epochs` = `max_epochs` = 120 nothing stops the run before epoch 120. On the CPU: about 89,000 samples/s,
  peak memory footprint 0.46 GB, `last.pt` (with the EMA state) 25.6 MB, saved in 11-13 ms.

## Results
Analyzed 2026-12-15 (validation only; no test evaluation). Registered readout `analysis/i002_confirm_readout.py` (run
2026-12-15, before this analysis); independent recomputation, diagnosis and figures `analysis/i002_confirm_diagnosis.py`
(sections 0-5; CPU, 3 threads); figures `reports/I002-modern-mlp-peaks-early-then-memorizes/figures/i002-confirm-*`.
Final weights from each run's `eval/val.json` (epoch 120); lowest and peak from its per-epoch 'eval' records.

| seed | run | val BCE | − E014 | val AUC | − E014 | lowest val BCE (epoch) | final − lowest | peak val AUC (epoch) | peak − final | recalibrated val BCE | fixed-weight gap | active min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `i002-wd2e-2-120ep/e436bf34ef-s1` | 0.42402 | −0.00234 | 0.88681 | +0.00313 | 0.41997 (96) | +0.00405 | 0.88739 (108) | +0.00058 | 0.42054 | +0.04316 | 74.6 |
| 2 | `i002-wd2e-2-120ep/e436bf34ef-s2` | 0.42066 | −0.00470 | 0.88900 | +0.00484 | 0.41557 (96) | +0.00509 | 0.88997 (94) | +0.00097 | 0.41677 | +0.04735 | 74.7 |
| 3 | `i002-wd2e-2-120ep/e436bf34ef-s3` | 0.41748 | −0.00950 | 0.89044 | +0.00705 | 0.41475 (93) | +0.00273 | 0.89083 (107) | +0.00038 | 0.41427 | +0.04165 | 73.7 |

3-seed means ± sample SD: val BCE 0.42072 ± 0.00327, val AUC 0.88875 ± 0.00183 (E014: 0.42623 ± 0.00081, 0.88374 ±
0.00038). Paired differences from E014 [paired t 95%, df 2]: val BCE −0.00551 ± 0.00365 [−0.01457, +0.00355] (Welch p
0.092), val AUC +0.00500 ± 0.00196 [+0.00012, +0.00989] (Welch p 0.037). Paired DeLong on the stored validation
scores, same seed: +0.00313 (z 13.5), +0.00484 (z 19.9), +0.00705 (z 28.6).

**Rule: inconclusive.** Not supported: no seed has its final val BCE within 0.002 of its lowest (+0.00405, +0.00509,
+0.00273), and only seed 3 has its final val AUC within 0.0005 of its peak. Not refuted: the 3-seed mean of final −
lowest val BCE is +0.00396 (limit 0.005) and of peak − final val AUC +0.00065 (limit 0.001). No run gives a constant
output.

**Choice of the final configuration: E019.** E020 and E021 fall below the val AUC floor 0.88336 (0.87364, 0.88288).
Of the two eligible arms E019 has the lower mean val BCE (0.42072 against E014's 0.42623), and the difference,
0.00551, is outside the tie band 0.00162 (readout, section 5; its "tied: yes" for E019 marks the arm itself).

Reported alongside (readout): recalibrated val BCE 0.41719, below E014's 0.42483 in every seed (−0.00443, −0.00729,
−0.01120), so the gain over E014 survives isotonic recalibration; fixed-weight gap +0.04405 against E014's +0.02576,
with a training BCE of 0.37331-0.38085 (E014 0.40013-0.40089); training − validation AUC +0.02154 (E014 +0.01396). At
the stop the EMA-1 matches the live weights (−0.00024 val BCE, 3-seed mean), because the learning rate is down to
1e-5; the EMA-5, which still averages the last few epochs, is 0.00188 lower in val BCE and 0.00081 higher in val AUC.

`labmind compare` of the four arms of I002's confirmation (read at each run's best-val-AUC evaluation, not at the final
weights, issue I004: for E019 at epochs 108, 94, 107, so its `val_loss @sel` is not the registered value):

```
grp  config    experiment            n  states       best val_auc       val_loss @sel      test  epochs  time/run  optim.weight_decay  train.max_epochs  train.early_stopping.min_epochs  train.augment.symmetry
---  --------  --------------------  -  -----------  -----------------  -----------------  ----  ------  --------  ------------------  ----------------  -------------------------------  ----------------------
A    87a97516  i002-wd2e-2           3  completed:3  0.8838 ± 3.94e-04  0.4259 ± 8.01e-04  -     40      26m47s    0.02                40                40                               None
B    e436bf34  i002-wd2e-2-120ep     3  completed:3  0.8894 ± 0.0018    0.4178 ± 0.0038    -     120     1h14m     0.02                120               120                              None
C    c7116377  i002-wd4e-2           3  completed:3  0.8736 ± 8.38e-04  0.4413 ± 0.0013    -     40      24m45s    0.04                40                40                               None
D    5d777b19  i002-wd2e-2-symmetry  3  completed:3  0.8829 ± 0.0034    0.4269 ± 0.0057    -     40      25m25s    0.02                40                40                               True
B vs A: val_auc diff +0.00556 (Welch p=0.0281)
B vs A: val_loss @sel diff -0.00809 (Welch p=0.0616)
C vs A: val_auc diff -0.01020 (Welch p=0.000436)
C vs A: val_loss @sel diff +0.01537 (Welch p=0.000261)
D vs A: val_auc diff -0.00094 (Welch p=0.681)
D vs A: val_loss @sel diff +0.00096 (Welch p=0.798)
@sel: read at the evaluation where val_auc is best (the checkpoint selection keeps)
```

## Analysis
Verdict check and run health (diagnosis, section 0). Recomputed from the run files without the readout's code, the
values in the table, the three verdicts and the final choice agree with the readout to the fifth decimal. Each
`eval/val.json` equals its run's last 'eval' record, and no run's final scores are constant. Against E014's
`config.yaml` only `experiment.name`, `train.max_epochs` and `train.early_stopping.min_epochs` differ; E014 ran at
commit ade3ab6 and q010 at bedfa25, and `git diff --stat ade3ab6 bedfa25 -- src/` is empty. The 3 runs completed
without a resume, alone on the GPU, in 73.7-74.7 active minutes at 282-285k samples/s (E014: 239-287k). Each logged
`early_stopping_deferred` (epochs 106, 106, 103) and stopped with reason `early_stopping` at epoch 120, its
`min_epochs`: the deferred countdown ran out at the end of the schedule, as configured (lesson
`deferred-early-stopping-countdown-stops-at-min-epochs`), so nothing stopped early.

The rule on smoothed curves (section 0; information, the rule reads single epochs). On a 5-epoch trailing mean, final
− lowest val BCE is +0.00286, +0.00447, +0.00166 and peak − final val AUC +0.00024, +0.00059, +0.00008. The live
curve's epoch-to-epoch noise over epochs 80-120 (SD of first differences / √2) is 0.0007-0.0009 in val BCE and
0.0003-0.0004 in val AUC: the rise in val BCE is 1.9-6.2 times that per-epoch noise SD, the fall in val AUC under 2
times.

The decline returns, and the weight average shows it larger (section 2; figures `i002-confirm-e019-curves` and
`i002-confirm-e019-late-rise`). The live weights reach their lowest val BCE at epochs 96, 96, 93, when the learning
rate is 10-12% of its peak and AdamW's timescale 1/(lr × wd × 9,765) is 10.3-12.9 epochs. From there to epoch 120 the
val BCE rises by 0.00405, 0.00509, 0.00273 while the running training BCE falls by 0.019-0.022, so the gap between
them grows from +0.017-0.022 to +0.042-0.047. The EMA over about one epoch (EMA-1, logged on the full validation split
every 5 epochs and at each new best live AUC) reaches its best earlier and lower: val BCE 0.41237, 0.40678, 0.40607 at
epochs 88, 86, 85 (learning rate 6.8-8.0e-4, 17-20% of the peak; mean 0.40841 ± 0.00345), with its peak val AUC at the
same epochs, 0.89125, 0.89449, 0.89478 (0.89351 ± 0.00196). At those epochs the live weights read 0.42360, 0.41687,
0.41834 val BCE and 0.88537, 0.88894, 0.88784 val AUC (section 2e): at that learning rate the live weights are noisy,
and the EMA-1's epoch-to-epoch changes in val BCE are 4.5-6.4 times smaller (0.00018-0.00024 against 0.00088-0.00121,
consecutive epochs with both readouts, epochs 60-120). The EMA-1 then declines to 0.42383, 0.42045, 0.41717 val BCE
and 0.88690, 0.88909, 0.89058 val AUC at epoch 120, where it matches the live weights: a rise of 0.0111-0.0137 in val
BCE and a fall of 0.0042-0.0054 in val AUC, three times the rise and seven times the fall that the rule measured on
the live weights. The EMA-5 is best at epochs 92-94, by similar margins (final weights +0.01098 to +0.01367 val BCE).
The same readout gives E014's 40 epochs: EMA-1 best at epoch 32 (learning rate 4.1e-4; 0.42234 ± 0.00052 val BCE,
0.88533 ± 0.00029 val AUC), final weights worse by 0.0036-0.0042 val BCE and 0.0015-0.0017 val AUC. For the control
E011 the EMA-1 is best at epochs 20-21 and the final weights are worse by 0.015-0.028 val BCE and 0.0033-0.0037 val
AUC: by this measure E019 loses less val BCE than the control but more val AUC. The EMA readouts are maxima over 63-74
readouts per run, so they are optimistic by about the readouts' noise (0.0001 val AUC), small against these declines.

Calibration and ranking (section 2c-d; `es_trigger.pt`, `best.pt` and `last.pt`, logits recomputed on the CPU).
Between `es_trigger.pt` (epochs 106, 106, 103) and the final weights the val BCE rises by 0.00203, 0.00214, 0.00106:
+0.00080, +0.00057, −0.00010 from ranking (the isotonic-recalibrated val BCE, fitted in-sample on the 500k validation
rows, an upper bound on what recalibration recovers) and +0.00123, +0.00157, +0.00116 from calibration. Over the same
epochs the fixed-weight training BCE falls by 0.0054-0.0085, the training AUC rises by 0.0027-0.0042 while the val AUC
moves by −0.0003 to +0.0003, and the Platt slope falls by 0.026-0.045, to 0.855-0.869 (E014's final weights
0.908-0.918): the network grows overconfident. The calibration part of the final weights' val BCE is 0.0032-0.0039
(E014 0.0013-0.0015). Seed 2, whose val AUC peaked early (epoch 94), shows the whole decline: from `best.pt` to the
final weights its val BCE rises by 0.00473, half from ranking (+0.00231) and half from calibration (+0.00241), its val
AUC falls by 0.00097 and its training BCE by 0.0185. The rise is spread over the score range: positive in 27 of the 30
deciles (3 seeds × 10) of the logit at `es_trigger.pt`, with the background events' mean loss up by 0.011-0.020 and
the signal events' down by 0.006-0.016. Both classes' logits spread (logit SD 2.91-2.92 at `es_trigger.pt`, 3.04-3.10
at the end; background 1% quantile −9.6, −10.2, −9.8, then −10.6, −10.9, −11.1), but they stay bounded: largest
|logit| 40-43 (E014 29-88; the control's final weights reach 2,708-8,269, E014, Analysis).

Reading: this is I002's mechanism (the fit to the training rows improves while the validation fit and the calibration
worsen), with weight decay 2e-2 delaying it rather than removing it. It sets in during the anneal, once the learning
rate has fallen to 8-20% of its peak (EMA-1 best at lr 6.8-8.0e-4, epochs 85-88, in E019; at 3.2-4.1e-4, epochs
32-33, in E014; corrected 2026-12-15 from "10-20%" and "4.1e-4", which held for E014's seed 2 only), where AdamW's
timescale is 6-16 epochs (512 epochs at the final learning rate of 1e-5), and it lies in the bulk of the score distribution
rather than in extreme logits.

Instability (section 2f, 'train' records). E019's running training BCE jumps by more than 0.005 within an epoch 2, 7
and 4 times, at epochs 32-60 (learning rate 2.0-3.4e-3, 51-85% of the peak; largest +0.0164, +0.0184, +0.0117). None
comes near the base rate's entropy (0.6913), and the val AUC at the end of those epochs is at most 0.0018 below the
epoch before. E014, which spends only its first 20 epochs above a learning rate of 2e-3, has one jump above 0.005 in 3
seeds (+0.0052, seed 3, epoch 21). The 120-epoch schedule keeps the learning rate above 2e-3 three times as long, and
E020's instability appears here in a weak form.

Where E019 gains over E014 (section 4; figure `i002-confirm-e019-gain-by-slice`; final weights, stored validation
scores, which reproduce `eval/val.json` within 1e-4). Almost everywhere: the val AUC is higher in all 3 seed pairs in
87 of 93 slices (validation deciles of the 7 high-level masses, lepton pT and missing energy, and the number of
b-tagged jets), by −0.0095 to +0.0105, median +0.0054. The largest gains are in the upper deciles of m_jj (deciles
9-10: +0.0105, +0.0102) and m_bb (deciles 7-9: +0.0067 to +0.0097), the smallest in the top deciles of m_wbb, m_wwbb,
lepton pT and missing energy (+0.0010 to +0.0014). Across slices the gain correlates −0.61 with the lead of E003's DN
over E014, and E019 is above the DN in 90 of 93 slices (median +0.0062). In the score range the gain lies in the
middle: 96% of the val BCE gain comes from deciles 3-8 of the DN's mean score, where E019 raises the within-decile AUC
by 0.041-0.046 (E014: 0.571-0.587), while the lowest decile loses (+0.0019 val BCE). By band of false-positive rate
(0-0.01, 0.01-0.1, 0.1-0.3, 0.3-1) the AUC gain is −0.00004, +0.00115, +0.00243, +0.00147. At a background efficiency
of 0.001 the signal efficiency is lower in all 3 pairs (−0.0109 ± 0.0085), at 0.01 level (+0.0016 ± 0.0047) and at 0.1
higher (+0.0162 ± 0.0056). By class the val BCE falls by 0.00842 for signal and 0.00223 for background (background
pairs +0.00569, −0.00367, −0.00871). `discovery_z` rises by 0.021, 0.040, 0.149 (not comparable with the paper's σ).

One slice loses in every pair: events with no b-tagged jet (4,652 validation events, 0.9%), val AUC −0.0095 (pairs
−0.0124 to −0.0063) and val BCE +0.0403. On the training rows of that category (4,538 in the 500k fixed-weight subset)
E019's training BCE is 0.0567 below E014's (0.3953 against 0.4520), so its gap there is +0.153 against +0.056: the
longer training memorizes the sparse category. Events with one b-tagged jet (96,197) gain little (val AUC +0.0015, val
BCE +0.0048, gap +0.069 against +0.035), and those with two (399,151) carry the gain (+0.0060, −0.0085; gap +0.037
against +0.023).

## Follow-ups
- Final model: E019's configuration with fresh seeds, the registered choice (I002 step 6).
- The EMA-1 at epochs 85-88 read val AUC 0.89351 ± 0.00196 and val BCE 0.40841 ± 0.00345, against the final weights'
  0.88875 and 0.42072 (logged readouts, 3 seeds). Those weights are not saved (`ema1.pt` and `ema5.pt` are written only
  at the stop). Using them needs code that saves each EMA at its best validation reading and a registered experiment
  against the final weights; choosing that epoch is a selection on validation, which the final model's registration
  would have to state.
- The 0-b-tag category: memorization in 0.9% of events, in all 3 seed pairs; a candidate issue.
- The training-loss jumps at epochs 32-60 bear on I003 (E020, Analysis).

---
type: experiment
id: E026-adam-beta2-0-95-instead-of-0-999-against
title: Adam beta2 0.95 instead of 0.999 against the collapse to a constant output
status: completed
result: inconclusive
hypothesis: 'AdamW with beta2 0.95 instead of 0.999 (optim.betas: [0.9, 0.95]) prevents
  the collapse: none of 3 seeds collapses or loses 0.05 val AUC between two epochs
  with dropout 0.1 (bed A; control E015, 3 of 3 collapsed) or with weight decay 4e-2
  (bed C; control E020, 3 of 3), and at weight decay 2e-2 over 40 epochs (bed D) none
  fails and the mean final-weights val AUC is no lower than E014''s mean minus one
  E014 seed SD (0.88336)'
stage: screening
baseline: E023-i003-screen-controls-three-collapses-rep
runs: [i003-dropout01-b2/4bebfc40a5-s1, i003-dropout01-b2/4bebfc40a5-s2, i003-dropout01-b2/4bebfc40a5-s3, i003-wd4e-2-b2/d496aa2a64-s1, i003-wd4e-2-b2/d496aa2a64-s2, i003-wd4e-2-b2/d496aa2a64-s3, i003-wd2e-2-b2/5cbf7157a0-s1, i003-wd2e-2-b2/5cbf7157a0-s2, i003-wd2e-2-b2/5cbf7157a0-s3]
queue: queue/q012-i003-screen.yaml
sources: ['arxiv:2304.13013', 'arxiv:2506.04805', 'arxiv:2407.04491', 'arxiv:2609.18314',
  'arxiv:1804.04235', I003-deep-modern-mlp-collapses-to-constant]
tags: [modern, screening, I003, adam, beta2]
date: '2026-12-15'
---

## Hypothesis and prediction
Rank 2 of I003's candidate fixes. AdamW divides each weight's step by the square root of v, a moving average of its
squared gradients with a memory of about 1 / (1 − β2) steps: 1,000 at 0.999, 20 at 0.95. When a weight's gradient
has been small for a while, v decays and the step it takes when the gradient returns "can be catastrophically big"
(arxiv:2304.13013, l.673-676; arxiv:2506.04805, l.457 and l.465 on v decaying toward zero). A unit pushed into SiLU's
flat region and back is such a weight. Evidence: loss spikes "can be avoided by reducing the β2" (arxiv:2304.13013,
l.615-617; CLIP models, figures); reducing β2 "consistently decreases spike frequency" in a 187M-parameter language
model (arxiv:2506.04805, l.751 onward); RealMLP uses 0.95, and reverting to 0.999 raises the shifted geometric mean of
its meta-train classification error by 2.0% relative, approximate 95% CI 1.6-2.4%, with the learning rate re-tuned
per ablation (arxiv:2407.04491, l.811-812, the ablation table l.1131 and its caption l.1117). Against: in the
translation runs of arxiv:1804.04235 without warm-up, with β1 = 0 and an unfactored second moment, β2 0.99 stayed
unstable (BLEU 0.4 against 25.0 with warm-up; `tab:results` row F), while β1 0.9 alone, at β2 0.999, gave 23.1 (row B);
our runs warm up for one epoch and use β1 0.9. In six small models, four of them trained full-batch (arxiv:2609.18314,
l.1157-1193; the two modular-arithmetic models at batch 512, l.1133, l.1145), the spiking phase lies where 1 − β2 ≤
C_L(1 − β1), with C_L 3.49-3.72 estimated from the walls' exponents (l.632, l.666-668, `tab:wall-exponents`
l.797-812), and periodic spikes were detected at β1 0.9 with β2 0.95 in all six (Fig. `fig:six-boundaries`, l.626,
read from the figure; one seed per point).
Whether our collapses start from a lagging v is what E023's replays measure; a failure of this arm while E023 finds
RMS spikes before the collapses would point to the phase-diagram reading.

Prediction: as E024.

Test beds, decision rule, choice among arms and readout: the common rule of the I003 screen (E024), on beds A, C
and D. Only `optim.betas` changes, from [0.9, 0.999] to [0.9, 0.95].

## Setup
- Configurations. Each extends its bed's configuration and sets only `experiment.name` and `optim.betas: [0.9, 0.95]`
  (`tests/test_configs.py`): bed A `configs/modern/i003_dropout01_b2.yaml` (runs `i003-dropout01-b2/4bebfc40a5-s1`
  to `-s3`), bed C `i003_wd4e-2_b2.yaml` (`i003-wd4e-2-b2/d496aa2a64`), bed D `i003_wd2e-2_b2.yaml`
  (`i003-wd2e-2-b2/5cbf7157a0`). Seeds 1-3, 40 epochs, full protocol data, without the step-level diagnostics. Both of
  AdamW's parameter groups get betas (0.9, 0.95) (checked on the built optimizers); ε stays 1e-8.
- Controls: the existing runs E015 s1-3 (A), E020 s1-3 (C) and E014 s1-3 (D), if E023's rule 1 holds.
- Queue `queue/q012-i003-screen.yaml`: entries 4, 7, 10 (bed C), 13, 16, 19 (bed D), 23, 26, 29 (bed A). About 25,
  27 and 27.5 min per run alone on the GPU, the bed control's mean active time; β2 adds no work (a 5x512 step on the
  CPU: 1.00 times as long).
- Smoke run (CPU, scratch project; 256,000 training and 20,000 validation rows, 2 epochs): bed C val AUC 0.71970,
  then 0.76031; the issue metric logged.
- Readout: the common rule (E024, Setup).

## Results
Queue q012 ran the nine runs between 2026-12-15 20:03 and 2026-12-16 15:52 CST (MPS, each alone on the GPU, no
resume). E023's rule 1 holds, so the controls are E015 s1-3 (A), E020 s1-3 (C) and E014 s1-3 (D). Registered reading:
`analysis/i003_screen_readout.py`, each run's whole history and final weights; the deciding numbers were recomputed by
independent code (`analysis/i003_screen_diagnosis.py` section 0) with the same results.

| bed | seed | run | collapse | auc_fall_max (epoch) | fails | final val AUC | control: final val AUC, auc_fall_max |
|---|---|---|---|---|---|---|---|
| A | 1 | `i003-dropout01-b2/4bebfc40a5-s1` | yes | 0.30274 (4) | yes | 0.50000 | E015 0.50000, 0.32913 |
| A | 2 | `i003-dropout01-b2/4bebfc40a5-s2` | yes | 0.26459 (4) | yes | 0.50000 | E015 0.50000, 0.34329 |
| A | 3 | `i003-dropout01-b2/4bebfc40a5-s3` | yes | 0.25468 (4) | yes | 0.50000 | E015 0.50000, 0.31209 |
| C | 1 | `i003-wd4e-2-b2/d496aa2a64-s1` | no | 0.00455 (12) | no | 0.88013 | E020 0.87354, 0.02148 |
| C | 2 | `i003-wd4e-2-b2/d496aa2a64-s2` | no | 0.00351 (7) | no | 0.87846 | E020 0.87453, 0.33184 |
| C | 3 | `i003-wd4e-2-b2/d496aa2a64-s3` | no | 0.00301 (11) | no | 0.88161 | E020 0.87286, 0.37091 |
| D | 1 | `i003-wd2e-2-b2/5cbf7157a0-s1` | no | 0.00233 (6) | no | 0.88148 | E014 0.88369, 0.00284 |
| D | 2 | `i003-wd2e-2-b2/5cbf7157a0-s2` | no | 0.00289 (10) | no | 0.88406 | E014 0.88415, 0.00309 |
| D | 3 | `i003-wd2e-2-b2/5cbf7157a0-s3` | no | 0.00272 (14) | no | 0.88466 | E014 0.88340, 0.00126 |

Rule 1: bed A refuted (3 of 3 seeds fail: val AUC below 0.6 from epoch 4, and a running training BCE record at or
above 0.68 at steps 33,295, 35,295 and 33,295), bed C supported (0 of 3). Rule 2 (bed D): passes, no seed fails and
the mean final val AUC is 0.88340 ± 0.00169 against the bar 0.88336 (+0.00004). Verdict: inconclusive (refuted in one
collapse bed and supported in the other). Mean auc_fall_max over the 6 collapse-bed seeds: 0.13885. Not among the
supported arms, so not a candidate in the choice (E025).

Final weights paired by seed with the control (the arms of a seed share the initialization and the order of the
training rows): bed C +0.00660, +0.00393, +0.00875, mean +0.00643 (95% CI +0.00043 to +0.01242, paired t p 0.044;
the control's seeds 2 and 3 collapsed and recovered); bed D −0.00220, −0.00009, +0.00127, mean −0.00034 (95% CI
−0.00469 to +0.00400, p 0.77).

`labmind compare --also auc_fall_max`, read at each run's best-val-AUC evaluation (issue I004), not the registered
reading; in bed A both rows are peaks before the collapses (epoch 2 for this arm), and the issue metric read there is
negative because the val AUC was still rising:

```
grp  config    experiment         n  states       best val_auc       val_auc_fall_max @sel  test  epochs  time/run  optim.betas
A    8ee4930a  i002-dropout01     3  completed:3  0.8460 ± 0.0022    -                      -     40      27m28s    [0.9, 0.999]
B    4bebfc40  i003-dropout01-b2  3  completed:3  0.8375 ± 0.0019    -0.0061 ± 0.0028       -     40      25m23s    [0.9, 0.95]
B vs A: val_auc diff -0.00850 (Welch p=0.00735)

A    c7116377  i002-wd4e-2     3  completed:3  0.8736 ± 8.38e-04  -                      -     40      24m45s    [0.9, 0.999]
B    d496aa2a  i003-wd4e-2-b2  3  completed:3  0.8801 ± 0.0016    0.0037 ± 7.86e-04      -     40      24m26s    [0.9, 0.95]
B vs A: val_auc diff +0.00643 (Welch p=0.00799)

A    87a97516  i002-wd2e-2     3  completed:3  0.8838 ± 3.94e-04  -                      -     40      26m47s    [0.9, 0.999]
B    5cbf7157  i003-wd2e-2-b2  3  completed:3  0.8834 ± 0.0017    0.0026 ± 2.91e-04      -     40      23m54s    [0.9, 0.95]
B vs A: val_auc diff -0.00043 (Welch p=0.704)
@sel: read at the evaluation where val_auc is best (the checkpoint selection keeps)
```

Time course of bed A against E015, seed by seed (`analysis/i003_screen_diagnosis.py` section 1; live weights,
`metrics.jsonl`):

| seed | val AUC after epochs 1, 2, 3 | first val AUC < 0.6 | lowest running BCE (record ending at step) | first record ≥ 0.68: step (lr / peak) | rise to the record before it | E015: first val AUC < 0.6, first record ≥ 0.68, lowest running BCE (step) |
|---|---|---|---|---|---|---|
| 1 | 0.8311, 0.8390, 0.8027 | epoch 4 | 0.5087 (17,765) | 33,295 (0.99) | +0.1204 over 5 records | epoch 7, 62,590, 0.4950 (31,295) |
| 2 | 0.8306, 0.8381, 0.7646 | epoch 4 | 0.5096 (17,765) | 35,295 (0.99) | +0.1678 over 6 records | epoch 5, 47,060, 0.4967 (27,530) |
| 3 | 0.8325, 0.8354, 0.7547 | epoch 4 | 0.5088 (17,765) | 33,295 (0.99) | +0.1053 over 5 records | epoch 7, 62,590, 0.4964 (31,295) |

The training BCE of epoch 2 (mean of the epoch's records, training mode) was 0.5112, 0.5120, 0.5118 against E015's
0.5081, 0.5080, 0.5076; at bed D, without dropout, it was 0.4952, 0.4953, 0.4949 against E014's 0.4952, 0.4964,
0.4957, and in epoch 40 0.4163, 0.4108, 0.4103 against 0.4011, 0.4006, 0.4001. At bed C no running-BCE record reached
0.68 and no val AUC fell below 0.6; E020's collapses there began as single-record jumps from the lowest running BCE
(seeds 2 and 3: 0.4853 to 0.7694 and 0.4867 to 0.8932 at step 41,060) or after a rise of 0.0072 over 5 records
(seed 1, 2.2300 at step 103,650).

Hidden units at the final weights (section 2; first 20,000 validation rows, dead = largest pre-activation below −10):
bed A as E015, layer 3 79-81% and layer 4 100% dead, layer 5 1-4% dead with 51-54% of its units below 0 on every row
(its input is constant once layer 4 is dead), and every entry of W1-W5 with sqrt(v̂) < 1e-8. Beds C and D: no dead
unit, except 12% of layer 5 in bed D's seed 1 and 12% of layer 4 in its seed 2.

Cost on the GPU (`summary.json`, active time): 24.5-26.6 min per run in bed A, 24.2-24.8 in bed C and 23.8-24.1 in
bed D, mean 0.92, 0.98 and 0.89 times the control's; throughput 260-297k samples/s.

## Analysis
The arm is refuted with dropout 0.1 and supported with weight decay 4e-2, so the common rule gives inconclusive. It is
not a partial fix: in bed A it made the collapse come earlier in all three seed pairs (val AUC below 0.6 from epoch 4
against epochs 7, 5 and 7; the first running-BCE record at or above 0.68 at steps 33,295, 35,295, 33,295 against
62,590, 47,060, 62,590), from a training BCE that was already higher in epoch 2 and a lowest running BCE reached in
epoch 2 instead of epochs 3-4. At bed D the mean clears the bar by 0.00004 with a seed SD of 0.00169, which says
nothing about the cost (paired −0.00034, 95% CI −0.00469 to +0.00400).

Against the hypothesis. The record's mechanism (a second moment that decays during a quiet period and then lets a
returning gradient take a catastrophic step) predicts an RMS spike before the loss rises and a rescue in both beds.
E023 found no such precursor at the onset of any replayed collapse (E015 s2, E020 s3, E022 s7), and bed A collapsed
sooner. The one collapse that showed the pattern, E023's depth-8 seed 3 at step 40,580, is at a depth this arm did not
run. Hypotheses for the split between the beds, not measured (the arms ran without step-level diagnostics): bed
C's controls collapse from single high-loss batches (E020 s3's step 40,117, E023), and a second moment with a memory
of 20 steps instead of 1,000 grows within a few steps of a large gradient, which would shrink the updates that follow
it; bed A's controls drift over thousands of steps (E015 s2's running BCE rose over 18,188 steps from E023's onset to
its first event), and a short-memory second moment also shrinks with the gradients of units that are dying, which
would keep their normalized updates large. The higher epoch-2 training BCE at bed A, with dropout, and the unchanged
one at bed D fit a cost of β2 0.95 that depends on gradient noise, but nothing here tests it.

Limits. Three seeds per bed, 40 epochs, depth 5, validation only; the arm changes only β2.

## Follow-ups
- β2 0.95 is not a fix for I003: it is unsafe with dropout 0.1 at lr 4e-3. It is not combined with a normalization
  arm (the combination was planned only if both were supported).
- A step-level replay of one bed-A seed with β2 0.95 would show how the drift starts, if the mechanism is needed.

---
type: lesson
id: modern-adamw-mlp-on-full-higgs-memorizes-late-in-the-cosine
title: 'Modern AdamW MLP on full HIGGS memorizes late in the cosine anneal: decoupled
  weight decay 2e-2 over 120 epochs lowers the final val BCE by 0.039, and the 1-epoch
  weight EMA kept at its best val AUC avoids the decline that remains'
kind: troubleshooting
status: supported
scope: [higgs, tabular, mlp-5x512-silu-unnormalized, adamw-lr-4e-3, batch-1024, cosine-schedule, full-10m-rows]
evidence: [E011-i002-screen-control-the-lr-4e-3-modern-m, E014-weight-decay-2e-2-against-1e-4-for-the-l,
  E019-weight-decay-2e-2-at-120-epochs-the-regi, E022-final-model-of-i002-weight-decay-2e-2-at,
  I002-modern-mlp-peaks-early-then-memorizes, 'run:i002-final/e436bf34ef-s4', 'run:i002-final/e436bf34ef-s5',
  'run:i002-final/e436bf34ef-s6', 'run:i002-final/e436bf34ef-s7', 'run:i002-final/e436bf34ef-s8',
  'script:analysis/i002_final_readout.py', 'script:analysis/i002_final_diagnosis.py',
  E024-layernorm-before-the-activation-against, E025-batchnorm-before-the-activation-against,
  'script:analysis/i003_screen_diagnosis.py']
sources: ['arxiv:1711.05101', 'arxiv:2405.13698', 'arxiv:2411.18704']
created: '2026-12-15'
updated: '2026-12-18'
---

## Lesson
Symptom: modern MLPs trained by AdamW with weak decoupled weight decay (1e-4), batch 1024 and a cosine schedule on the
10 million training rows of HIGGS peak at epochs 11-29 and then decline; by their final weights the q006 arms lost
0.0011-0.0252 val AUC at width 512 and up to 0.031 at 5x1024 with lr 1e-3 (I002). The recipe this fix was tested on,
a 5x512 SiLU MLP without normalization at peak lr 4e-3 over 40 epochs, lost only 0.0011-0.0012 val AUC; its problem
was the val BCE (0.46016 ± 0.00638 for the fix study's control E011, against 0.42595 for E003's DN) and the growing
gap between training and validation BCE (0.053 at fixed weights, against 0.0045-0.0063 for the DN).

Cause: overfitting that grows with passes over the data under weak decoupled decay. At decay 1e-4 the decline began at
epochs 27-30 of the 120-epoch arm, with the learning rate still at 0.86-0.89 of its peak (I002, Symptom), and the
decay's averaging timescale, about 256 epochs at lr 4e-3, is six times a 40-epoch run (card arxiv:2405.13698), so the
decay does not hold the weights back. Decay 2e-2 lowers the gap and moves the decline that remains late into the
anneal, where the training BCE keeps falling while the val BCE rises (E022).

Fix, which mitigates the problem without removing it: decoupled weight decay 2e-2 on the weight matrices and 120
epochs instead of 40. On five fresh seeds (E022) the final weights reach val BCE 0.42154 ± 0.00154, against the
control's 0.46016, and val AUC 0.88775 ± 0.00059, 0.0164 above it. Keeping the 1-epoch weight EMA at its best val
AUC, registered before the runs, is a validation-selected readout rather than a training fix: it avoids the decline
that remains (val AUC 0.89139 ± 0.00180, +0.00364 over the final weights) and reached test AUC 0.89171 ± 0.00182 in
the registered evaluation (comparisons with E003's DN and the paper, and their disclosures, in E022's Analysis).

What remains: the 1-epoch EMA peaks at epochs 87-99 (15-18% of the peak learning rate in four seeds, 8% in the fifth)
and loses 0.0035 val AUC by epoch 120; the fixed-weight gap is 0.037 at the final weights and 0.014-0.019 at the kept
EMA, still 2-4 times the DN's.

## When it applies (and when it does not)
- Shown in one setting only: the 5x512 SiLU MLP without normalization, AdamW at peak lr 4e-3, batch 1024, cosine
  schedule, on the full HIGGS training rows of the paper's split. Untested at lr 1e-3 or 2e-3, at 5x1024 (where the
  decline was largest), and against a 120-epoch control at decay 1e-4.
- Supported, not validated: the configuration was selected on seeds 1-3 in two rounds (E014 out of seven arms
  against one 3-seed control, Holm-adjusted p about 0.05 on the issue metric; E019 out of four arms), so E014 and E019
  are the selection and E022 is the one independent confirmation. Its test evaluation shows that the final model
  generalizes; it does not test the fix against the unfixed control, which was not evaluated on test, and the issue
  metric is a validation metric (rigor review, 2026-12-15). A pre-registered confirmation where the decline was
  largest (5x1024, or lr 2e-3) or on another dataset would validate it.
- The decay value is bracketed for this recipe only: 1e-2 also helps (E013); 4e-2 collapses the network repeatedly in
  epochs 5-18 and ends below 2e-2 (E020, I003). Networks with normalization layers respond to decay differently.
- With BatchNorm before each SiLU (E025, 40 epochs, three seeds per decay, validation) the decline comes earlier and
  larger: at decay 2e-2 the live val AUC peaks at epoch 30 in every seed and loses 0.0042-0.0048 by epoch 40, while
  the val BCE rises from 0.4127-0.4136 to 0.4286-0.4316 and the fixed-weight gap reaches 0.080-0.086 (E014 0.025-0.027);
  at 4e-2 it peaks at epochs 35-36 and loses 0.0017-0.0019. The registered issue metric, a one-epoch fall, does not
  register it. With LayerNorm (E024) there is no decline within 40 epochs (best epochs 38-40) and the gap is
  0.014.
- The recipe is not fully stable at 2e-2: 1 of the 5 fresh seeds (1 of 14 runs at this decay) collapsed transiently
  and kept part of two hidden layers dead; its test AUC lies 0.0038 below the mean of the other four (I003).
- The 120-epoch schedule costs three times the 40-epoch one (1.27-1.32 against 0.41-0.50 active hours per seed).
- Keeping the EMA at its best validation reading needs a large validation split (here 500,000 rows; the maximum over
  120 readouts was optimistic by at most 0.00008 per seed against a quartic fit, and the test bounds any optimism of
  the selection to about 0.0006 AUC), and it must be registered before the runs it decides.

## Evidence
- E011 (control, decay 1e-4, 40 epochs, seeds 1-3): final weights val BCE 0.46016 ± 0.00638, val AUC 0.87137 ±
  0.00037; its 1-epoch EMA is best at epochs 20-21 and then 0.0033-0.0037 lower.
- E014 (decay 2e-2, 40 epochs, seeds 1-3; I002 screen, registered rule): val BCE 0.42623 ± 0.00081, lower than the
  control in all 3 seed pairs by 0.029-0.040; val AUC 0.88374 ± 0.00038; fixed-weight gap halved (0.026 against
  0.053).
- E019 (decay 2e-2, 120 epochs, seeds 1-3; registered confirmation): val BCE 0.42072 ± 0.00327, val AUC 0.88875 ±
  0.00183; chosen as the final configuration by its rule; a post hoc EMA reading found the late decline.
- E022 (the same configuration, fresh seeds 4-8, I002's final model; registered readout
  `analysis/i002_final_readout.py`; rigor reviews: accept with caveats): rule 1 supported (val BCE 0.42154 against the
  control's 0.46016, every seed below the control's lowest), rule 2 "120 epochs confirmed" against E014 (−0.00470, 95%
  CI −0.00673 to −0.00266, Welch p 0.0013), rule 3 delay on the EMA (+0.00352 val AUC and +0.00908 val BCE from the
  EMA's best to epoch 120), rule 4 kept the EMA (+0.00364 val AUC over the final weights, every seed at least +0.001).
  Test AUC of the kept EMA 0.89171 ± 0.00182 (seeds 0.89169, 0.89269, 0.89337, 0.88865, 0.89214).

- With BatchNorm the decline returns and grows at 120 epochs (E028, E029, 2026-12-17;
  `analysis/i003_final_diagnosis.py`; validation only). The same recipe as E022 with BatchNorm before each SiLU: the
  live val AUC peaks at epochs 80-87 and falls 0.01050 ± 0.00036 by epoch 120 (E022: 0.00042 ± 0.00035), the 1-epoch
  EMA 0.01728 ± 0.00055 from epochs 70-75 (E022: 0.00352 ± 0.00154); the fixed-weight val-train BCE gap at the final
  weights is 0.127 (E022: 0.037), and the final weights end 0.0067 below E022's (paired). At weight decay 4e-2 (E029)
  the falls are 0.00465 and 0.00994, from later peaks. Measured with it: under BatchNorm the hidden weights are
  scale-invariant, the decay sets their norm instead of shrinking the function, and their angular step anneals more
  slowly than the learning rate; the output scale grows 2.2 times. The kept EMA avoids the decline (val AUC 0.89878).
  The weight-decay mitigation of this lesson does not carry over to BatchNorm networks; followed as issue
  I006-batchnorm-mlp-memorizes-late-in-the-cosi. I006's screen (2026-12-18, 40 epochs, seeds 1-3) found no decay
  setting that removes it: 8e-2 on the hidden matrices moved the onset later at a kept-EMA cost, 8e-2 on the output
  matrix had no detectable effect, and AdamC brought the onset earlier; I006 was closed as wontfix (lesson
  batchnorm-mlp-memorizes-late-decay-moves-the-onset-keep-the-ema).

## How to apply
- Configuration: `configs/modern/i002_final.yaml` (it extends `configs/modern/i002_wd2e-2_120ep.yaml`):
  `optim.weight_decay: 0.02`, `train.max_epochs: 120`, `train.early_stopping.min_epochs: 120`,
  `train.select: final`, `train.ema_windows_epochs: [1, 5]`, `runtime.ema_eval_every_epochs: 1`,
  `runtime.ema_keep_best: true`. Evaluate the kept EMA with `python -m higgs.evaluate <run> --checkpoint ema1_best`.
- Diagnose first: the val BCE of the final weights against the run's lowest, and the fixed-weight training and
  validation BCE at both, so that continued fitting of the training rows is told apart from a lost averaging benefit.
- Read a decline on the 1-epoch EMA as well as on the live weights (lesson read-annealed-adamw-decline-on-a-weight-ema):
  on E022 the live weights' rule read +0.00042 val AUC where the EMA read +0.00352.
- State the checkpoint policy with every comparison: the kept EMA is a weight average within one run selected on
  validation, while the paper's networks and E003's DN are read at their final weights.

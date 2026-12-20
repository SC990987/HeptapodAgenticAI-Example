---
type: lesson
id: batchnorm-mlp-memorizes-late-decay-moves-the-onset-keep-the-ema
title: 'A BatchNorm MLP under AdamW memorizes late in its cosine anneal: weight-decay
  changes move the onset without raising the kept EMA, so keep the 1-epoch EMA at
  its best'
kind: pitfall
status: supported
scope: [higgs, mlp, batchnorm, adamw, weight-decay, cosine-schedule, weight-ema]
evidence:
- E028-final-model-of-i003-i002-s-final-configu
- E029-batchnorm-at-weight-decay-4e-2-instead-o
- E035-i006-screen-control-batchnorm-mlp-weight
- E036-i006-screen-weight-decay-8e-2-on-all-six
- E037-i006-screen-weight-decay-8e-2-on-the-hid
- E038-i006-screen-weight-decay-8e-2-on-the-out
- E039-i006-screen-corrected-decay-adamc-on-the
- script:analysis/i003_final_diagnosis.py
- script:analysis/i006_screen_readout.py
- script:analysis/i006_screen_diagnosis.py
- E032-distil-e028-s-five-seed-ensemble-into-on
- script:analysis/e032_fit_gap.py
- E034-transformer-over-the-six-objects-with-th
- E041-object-transformer-with-part-pair-featur
- script:analysis/q018_curves.py
- script:analysis/q018_fit_gap.py
sources: ['arxiv:2305.17212', 'arxiv:2506.02285', 'arxiv:1810.12281']
created: '2026-12-18'
updated: '2026-12-19'
---

## Lesson
A SiLU MLP with BatchNorm before each activation, trained with AdamW and a cosine schedule on the full HIGGS data,
reaches its best validation AUC with part of the anneal left and then memorizes its training rows. Do not expect a
weight-decay setting to remove this: in I006's screen every change of the decay moved the onset and none raised the
kept 1-epoch EMA. Keep the 1-epoch weight EMA, read with BatchNorm statistics re-estimated for its own weights, at its
best validation AUC (E028's rule 3), which comes before the decline.

## When it applies (and when it does not)
- Observed with BatchNorm before each SiLU, decoupled AdamW decay on the six weight matrices only (none on the
  BatchNorm gains and shifts or on the biases), lr 4e-3, batch 1024, cosine schedules of 40 and 120 epochs, 5x512, the
  paper protocol's 10M training rows.
- Not tested: decay on the BatchNorm gains, other schedules, 8e-2 at 120 epochs, other data. Without normalization the
  same symptom responds to stronger decay (lesson `modern-adamw-mlp-on-full-higgs-memorizes-late-in-the-cosine`);
  LayerNorm at 2e-2 showed no live decline over 40 epochs but a lower peak (I006, Candidate fixes).
- The mechanism is open (I006, Diagnosis, open questions): the screen shows that the hidden layers' decay moves the
  onset, not whether a change that keeps their angle per update large would prevent the memorization or only delay it.
- Not seen with soft targets (added 2026-12-19): trained on the mean probability of E028's five seeds instead of the
  0/1 labels, the same recipe shows no decline in 120 epochs (E032: EMA-1 peaks at epochs 119-120, final live weights
  0.90022-0.90027; fixed-weight gap +0.0103 at the final weights against E028's +0.1267; `analysis/e032_fit_gap.py`).
  Without 0/1 labels to fit, the student did not memorize within the schedule (one recipe, three seeds); lesson
  `distil-a-seed-ensemble-into-one-network-for-two-thirds-of-its-gain`.
- A tenth to a twentieth as strong in object transformers trained on the same rows with the same decay, batch and
  40-epoch cosine (added 2026-12-19; E034, E041: pre-norm LayerNorm, no BatchNorm, lr 2e-3; three seeds each;
  `analysis/q018_curves.py`, `analysis/q018_fit_gap.py`). Their 1-epoch EMA peaks at epochs 30-34 (E035: 26-27) and the
  live weights still gain +0.00090 after it; E034's live val BCE falls to epoch 40, E041's rises by +0.00048 ± 0.00027
  after epoch 36. At fixed weights the gap grows by +0.0029 (E034) and +0.0064 (E041) from the kept EMA-1 to the final
  weights, against +0.0613 for E035 (+0.0216 to +0.0829), and the final weights read 0.0005 and 0.0011 below the kept
  EMA-1 against 0.0100. The training-BCE tie above holds only loosely: their EMA-1 peaks 1-3 epochs after the running
  training BCE reaches their lowest EMA-1 val BCE, at about 0.376-0.380, not in the 0.399-0.408 band. Normalization,
  architecture and rate all differ, so which of them matters is not separated.

## Evidence
- Symptom, E028 (five seeds, 120 epochs, decay 2e-2): the 1-epoch EMA peaks at epochs 70-75 (lr 0.365 of its peak)
  and loses 0.01728 ± 0.00055 val AUC by epoch 120; the final weights end 0.0177 below the kept EMA; the fixed-weight
  gap, validation BCE minus the BCE of 500,000 training rows in evaluation mode, grows from 0.0209 to 0.1268
  (`analysis/i003_final_diagnosis.py`; I006, Symptom).
- I006's screen (q014, 40 epochs, seeds 1-3; rules written before the runs; `analysis/i006_screen_readout.py`,
  `analysis/i006_screen_diagnosis.py`). The control E035 (2e-2 on all six) loses 0.00932 ± 0.00045 from EMA-1 peaks at
  epochs 26-27. All four arms are refuted:
  - E039, AdamC on the hidden matrices (decay 2e-2 x lr_t / lr_max): the hidden norms stay flat, the EMA-1 peaks four
    epochs earlier and loses 0.01195 ± 0.00063; kept EMA-1 −0.00113 (Welch p 0.0003).
  - E038, 8e-2 on the output matrix: no detectable change (drop +0.00012, kept EMA-1 +0.00002); layer 5's BatchNorm
    gains, which carry no decay, grow and offset the output decay (logit standard deviation 3.271 against 3.254).
  - E036 and E037, 8e-2 on all six or on the hidden five: the EMA-1 peaks nine epochs later and loses 0.00184 and
    0.00177, the whole drop being the EMA's lead over the live weights lost as the lr reaches zero; the kept EMA-1 is
    0.00119 and 0.00101 lower (Welch p 0.14 and 0.13, every seed below every control seed). Consistent with a delay; a
    cure is neither shown nor excluded at 40 epochs.
  - Post hoc: in all 15 screen runs the EMA-1 peaks where the running training BCE reaches 0.399-0.408, within 0.0045
    of the run's own lowest EMA-1 validation BCE, although the lr there ranges from 0.03 to 0.44 of its peak. At 120
    epochs the band is 0.402-0.411 (E022, E028, E029) but the tie is looser: E028 and E029 peak 3-11 epochs before
    their training BCE reaches their lowest EMA-1 validation BCE, E022 1-7 epochs after (`analysis/i006_screen_diagnosis.py`,
    8d). An observation, not a mechanism.
- E029 (decay 4e-2, 120 epochs, seeds 4-8): the EMA-1 drop 0.00994 ± 0.00048 against E028's 0.01728, its peak later
  (epoch 90.0 against 71.0, with 2.7% of the lr integral left after it against 10.7%; 8d), the kept EMA-1 +0.00020
  (95% CI +0.00007 to +0.00034); read for I006 post hoc, so a delay cannot be told from a cure here either.
- The kept checkpoint: E028's kept 1-epoch EMA reads val AUC 0.89878 ± 0.00013 and, in its registered test evaluation,
  test AUC 0.89905 ± 0.00016.

## How to apply
- Train with `train.ema_windows_epochs` including 1, `runtime.ema_keep_best: true`, `runtime.ema_eval_every_epochs: 1`
  and `runtime.ema_bn_reestimate_rows: 262144` (lesson `read-a-weight-ema-of-a-batchnorm-network-with-batchnorm-stat`),
  and evaluate `checkpoints/ema1_best.pt` (`--checkpoint ema1_best`).
- Read a decline metric together with the share of the schedule's learning-rate integral left after the peak: a peak
  late in the anneal leaves a small drop whatever the cause (lesson `read-annealed-adamw-decline-on-a-weight-ema`).
- Accepted costs (I006, Resolution): about 40% of a 120-epoch schedule follows the EMA-1 peak, and the final weights
  are not the model to deploy.

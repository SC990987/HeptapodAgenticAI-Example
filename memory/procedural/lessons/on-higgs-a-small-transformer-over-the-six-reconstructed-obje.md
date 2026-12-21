---
type: lesson
id: on-higgs-a-small-transformer-over-the-six-reconstructed-obje
title: On HIGGS a small transformer over the six reconstructed objects beats the tuned
  MLP and its five-seed ensemble; physics pair biases add more
kind: strategy
status: supported
scope: [higgs, collider-events, object-transformer, transformer, pairwise-features,
  adamw, cosine-schedule, weight-ema]
evidence:
- E034-transformer-over-the-six-objects-with-th
- E041-object-transformer-with-part-pair-featur
- E035-i006-screen-control-batchnorm-mlp-weight
- E031-five-seed-validation-ensemble-of-e028-a
- E045-final-ensemble-q018-s-transformer-seeds
- script:analysis/q018_rules.py
- script:analysis/q018_curves.py
- script:analysis/q018_fit_gap.py
- script:analysis/q018_slices.py
- E047-validation-auc-against-the-number-of-tra
- script:analysis/e047_learning_curve.py
- E049-capacity-of-the-object-transformer-at-10
- E050-two-more-e041-seeds-for-the-transformer
- script:analysis/q020_readout.py
- script:analysis/q020_diagnosis.py
sources: ['arxiv:2202.03772', 'arxiv:2211.05143', 'arxiv:2309.01886', 'arxiv:2607.18022']
created: '2026-12-19'
updated: '2026-12-21'
---

## Lesson
On collider data given as a few reconstructed objects plus high-level features, try a transformer over the objects
before tuning or ensembling MLPs further: on HIGGS's 10M training rows a 0.2M-parameter transformer over the six objects
(one token per object with a type and a slot embedding, the seven high-level masses as an event token, a class token)
read +0.0100 val AUC above a 5x512 BatchNorm MLP trained the same way and +0.0056 above the five-seed ensemble of the
120-epoch MLP, after 40 epochs. Embedding ParT's pairwise physics features (ln ΔR, ln kT, ln z, ln m²) as attention
biases added +0.0023 more, although the high-level masses already describe the chosen pairs.

## When it applies (and when it does not)
- Observed on one dataset (HIGGS, paper protocol; the comparisons with the MLPs, E031 and E034 are on validation rows
  only and will not be read on test; the one test evaluation is E045's final model, below), at one recipe (width 64,
  depth 4, 4 heads, AdamW lr 2e-3 chosen by a three-point check on the same validation rows, decay 2e-2 on every linear
  weight, batch 1024, 40-epoch cosine with one warm-up epoch, kept 1-epoch weight EMA), three seeds per model.
- The slots of HIGGS's jets are not exchangeable (b-tag shares differ by slot, the jets are not in pT order), so the
  tokens carry a slot embedding; a permutation-invariant set model would discard that order.
- Cost on Apple MPS: 165 s (E034) and 181 s (E041) per 10M-row epoch against 46 s for the MLP (3.6 and 3.9 times; the
  transformer spends its time on small attention tensors); 1.23 and 1.36 times an MLP's 120-epoch training for 40
  epochs; inference 1.61M and 1.68M multiply-adds per event against 1.06M for one MLP and 5.3M for five, but measured
  CPU time is not at parity: one E041 network took 435-509 s and one E028 MLP 46-54 s for the same rows (about 9.7
  times; E045, Results).
- The published gains of object models over MLPs came from 48k-475k events and were 0 to +0.016 AUC (arxiv:2211.05143,
  `table:1`; arxiv:2607.18022, `tab:scaling`(a)); this project predicted 0 to +0.0010 for the plain transformer and was
  wrong by an order of magnitude. At 10M rows the gain was still +0.010; on HIGGS it shrinks as the rows grow, from
  +0.0264 at 1.25M rows to +0.0104 at 10M (E047, twin-free validation rows), so a comparison at reduced rows overstates
  it (one transformer seed per size below 10M).
- The pair biases compute physics quantities from the inputs (masses, angular distances), which this project's task
  allows only since the user's decision of 2026-12-18; they need physical units, which the UCI columns give only up
  to per-column factors (E041, Setup: measured from the given masses).
- Larger sizes at the same recipe, one seed each (E049, stage 1): ParT's width (128 with 8 heads, 0.80M parameters)
  and ParT's depth (8 blocks, 0.41M) read +0.0021 and +0.0019 above E041's three-seed mean at the kept EMA-1, start to
  overfit at epochs 25-28 (live val BCE minimum; E041: 36) and lose 0.010 and 0.005 of EMA-1 val AUC by epoch 40; their
  seed noise is stage 2's question.
- Not tested: longer schedules (E034's live weights still improved at epoch 40; E041's live val BCE turned up after
  epoch 36), other learning rates at 40 epochs or at the larger sizes, other datasets.

## Evidence
- E034 (rule written before the runs; rule 1, supported): kept EMA-1 val AUC 0.906720 ± 0.000310 (n = 3) against the
  MLP control E035's 0.896677 ± 0.000119, +0.010042 (pooled seed SD 0.000235); against E031 (0.90116, the five-seed
  E028 ensemble) +0.005560, one-sample t 31.1 over seeds (`analysis/q018_rules.py`).
- E041 (rule 1, supported): 0.908984 ± 0.000183, +0.012307 over E035, +0.007824 over E031 (t 74.2), +0.002264 over
  E034 paired by seed (SE 0.000177; every seed pair +0.0019 to +0.0025).
- Both stay above the compute bar of the decision log at their training cost (c = 1.23 and 1.36 E028 runs: bars
  0.89913 and 0.89932).
- Training: the transformers fit their training rows far less than the BatchNorm MLP late in the anneal. At fixed
  weights (500,000 training rows, evaluation mode) the gap of val BCE over training BCE grows from the kept EMA-1 to the
  final weights by +0.0029 (E034; 0.0097 to 0.0126) and +0.0064 (E041; 0.0093 to 0.0157), against +0.0613 for E035
  (0.0216 to 0.0829); the final weights read 0.0005 (E034) and 0.0011 (E041) below the kept EMA-1, E035's 0.0100
  (`analysis/q018_fit_gap.py`; lesson `batchnorm-mlp-memorizes-late-decay-moves-the-onset-keep-the-ema`).
- Where: both transformers are above E031 in all 152 validation slices of at least 40,000 rows and in every seed
  (E034 +0.0034 to +0.0105, E041 +0.0049 to +0.0143). They gain most where the high-level masses fit the event worst:
  m_jj far above the W mass, m_bb off the Higgs peak, low jet pT, no jet at the top b-tag level, the leading jet in slot
  3 or 4. They gain least near the W mass peak. Across slices the gain correlates with the five-seed ensemble's own gain
  over one MLP (r +0.71 and +0.79; `analysis/q018_slices.py`). At 10 epochs the gain in those hard regions was near zero
  (E034, Analysis, stage 2, item 4).
- How they err: Spearman rank correlation with single E028 networks 0.964-0.968, against 0.983-0.986 among MLP seeds.
  Their departures from E031's logit are mostly shared across seeds (Pearson r +0.69 for E034, +0.78 for E041), so the
  difference is the architecture's, not seed noise.
- Test (E045, registered, once): the mean probability of E041's three seeds read 0.911091 (DeLong SE 0.000393;
  validation 0.910938), +0.011890 to +0.012284 above each of E028's five MLPs on the same events.
- E047 (learning curve, rule written before the runs; validation rows without a training twin; one transformer seed per
  size below 10M): the transformer read 0.89108, 0.89824, 0.90287 and 0.90641 at 1.25M, 2.5M, 5M and 10M training rows,
  against the MLP's 0.86470, 0.87662, 0.88677 and 0.89600; its one seed at 2.5M is above the MLP's three at 10M (by
  0.00209 to 0.00234, paired DeLong SE 0.00019; its seed noise at 2.5M is not measured). Its gains per doubling shrink
  (+0.00716, +0.00463, +0.00354) while the MLP's do not (+0.009 to +0.012), and its fit levels off at 0.914 (0.911 to
  0.921) at its fixed size, a figure that rests on one seed per size below 10M (a change of 0.001 at 2.5M rows moves it
  to 0.910 or 0.921); whether that floor is the model's capacity is untested (`analysis/e047_learning_curve.py`).
- E049, stage 1 (rule written before the runs; one seed per arm; `analysis/q020_readout.py`, 2026-12-21): ParT's width
  (128, 8 heads; 801,929 parameters) read 0.911100 and ParT's depth (8 blocks; 406,533) 0.910934 at the kept EMA-1,
  +0.002116 and +0.001950 over E041's 0.908984 (lead at +0.0006: both go to stage 2), at 2.33 and 1.84 times E041's
  training time and 3.83 and 1.96 times its multiply-adds per event. Both are above every E041 seed in all 152 slices of
  at least 40,000 rows, most where E041 is weakest (m_bb decile 0: +0.0043, +0.0039; across slices r +0.61 and +0.60
  with E041's own gain over E031). At equal running training BCE (0.375) the width's live weights read below all five
  E041 seeds and the depth's above them (0.90677 and 0.90775 against 0.90710-0.90726); they get there 3-7 epochs
  earlier, where the 1-epoch EMA's lead over the live weights is larger (+0.0042 and +0.0035 at their kept epochs against
  +0.0017 to +0.0025). Against E041's five-seed means the width's gain is that larger lead (-0.00002 live, +0.00213 lead)
  and the depth's three quarters lead, one quarter a better live fit (+0.00052, +0.00143). From epochs 25 and 28 on they
  overfit (fixed-weight gap at the final weights +0.0756 and +0.0437 against
  E041's +0.0157; `analysis/q020_diagnosis.py`).
- E050 (rule written before the runs; supported, 2026-12-21): E041's seeds 4 and 5 read 0.909141 and 0.908900 (five
  seeds 0.908999 ± 0.000156); the mean of the five, T5, read 0.911383, +0.000446 over the three-seed T (paired DeLong
  SE 0.000028). The k-seed ensembles (k = 1-5: 0.908999, 0.910480, 0.910981, 0.911232, 0.911383) fit
  AUC(k) = 0.911975 - 0.002979/k.

## How to apply
- `model.kind: objformer` (`src/higgs/objformer.py`), `configs/modern/e034_objformer.yaml`; with pair biases
  `model.pair_bias: {widths: [64, 64]}` (`configs/modern/e041_objformer_pairs.yaml`), after measuring the columns'
  physical units (`analysis/e041_pair_units.py`, `analysis/e041_eta_scale_check.py`).
- Judge a transformer against an MLP at the full 10M rows: at about 2.5M rows its lead was about twice its 10M value
  (E047; one transformer seed at 2.5M), although the order held at every size, and the MLP's seed SD was larger below
  10M (two seeds each: 0.00054 at 2.5M and 0.00227 at 5M against 0.00013 at 10M; F-test p 0.057 and 0.003).
- Pick the learning rate with a short check at the full data (10 epochs, cosine fitted to them), then run 40 epochs;
  keep the 1-epoch weight EMA at its best val AUC (`runtime.ema_keep_best: true`), which peaks before the end of the
  anneal (epochs 30-34 of 40) mainly because its averaging lead vanishes as the lr reaches its floor. In E049's two
  single runs at ParT's width and depth it mattered more: the EMA-1 peaked at epochs 24-27 and the final live weights
  read 0.0103 and 0.0056 below it, against 0.0011 for E041.
- Ensemble transformer seeds rather than mixing in the MLPs: E041's three seeds averaged read +0.001954 over their
  mean member on validation, while E028's five MLPs mixed in at half the weight cost 0.002054 (paired DeLong SE
  0.000073; E045), although the two architectures err in different events (rank correlation 0.964-0.968 against
  0.983-0.986 between MLP seeds). Whether a small MLP share helps is E048's question. Five seeds read +0.002384 over
  their mean member and +0.000446 over three (E050); the fit AUC(k) = A - B/k extrapolates to a limit
  about +0.0006 above five seeds (an extrapolation from five seeds, not a bound).

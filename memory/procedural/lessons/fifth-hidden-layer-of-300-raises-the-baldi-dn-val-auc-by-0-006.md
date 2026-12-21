---
type: lesson
id: fifth-hidden-layer-of-300-raises-the-baldi-dn-val-auc-by-0-006
title: 'Baldi et al. DN on HIGGS: five hidden layers of 300 beat four by about 0.006
  val AUC under the 2014 stopping rule, in every input decile measured'
kind: strategy
status: supported
scope: [higgs, baldi2014-dn-300-tanh, sgd-momentum-0.99, batch-100, pylearn2-2014-stopping]
evidence: [E004-6-layer-dn-5-hidden-layers-of-300-under, E003-final-model-paper-protocol-dn-trained-to,
  'run:baldi2014-dn6-all-published/0e71ceec0f-s1', 'run:baldi2014-dn6-all-published/0e71ceec0f-s2',
  'run:baldi2014-dn6-all-published/0e71ceec0f-s3', 'run:baldi2014-dn6-all-published/0e71ceec0f-s4',
  'run:baldi2014-dn6-all-published/0e71ceec0f-s5']
sources: ['arxiv:1402.4735']
created: '2026-12-21'
updated: '2026-12-21'
---

## Lesson
In the Baldi et al. (2014) protocol on HIGGS (tanh DN, SGD with momentum rising to 0.99, batch 100, trained to the
authors' 2014 stopping rule), use five hidden layers of 300 rather than four. On validation the fifth layer adds
+0.0062 AUC (95% CI [+0.0039, +0.0085], Welch p = 0.00035, five seeds each; E004 against E003), and the gain is
positive in every input decile measured (13 of the 24 continuous inputs; the η and φ inputs were not binned). Do not read the paper's sentence that additional hidden layers did not
noticeably increase performance as evidence that depth does not matter here: its Suppl. Table 3 shows +0.008 for the
same step (0.885 to 0.893; card `arxiv:1402.4735`, Claims and Ambiguities 3), and our runs agree with the table's
direction on validation.

## When it applies (and when it does not)
- Validation only. E004's registered test evaluation compares the 6-layer DN with the paper's 0.893, not with the
  4-layer DN, so it cannot validate this lesson; a test comparison of the two depths would have to be registered
  before E004's test look (rigor review, 2026-12-21). Read after that look, without registration, the test split
  agrees: +0.00604 (95% CI [+0.00367, +0.00842], Welch p 0.00065; Evidence).
- Seeds 2-4 of the 6-layer DN were resumed on MPS, and two of the three resumes during the anneal coincide with level
  shifts in val AUC (|z| 2.46, opposite signs; E004, Anomaly 1). The gain does not depend on them: seeds 2-4 alone
  stand +0.0054 above the 4-layer DN's five (Welch p 0.0016).
- One width (300) and one step in depth (four to five hidden layers), at full fidelity (10M training rows), under one
  schedule and stopping rule. Deeper or wider DNs under this protocol are untested here.
- Not for the modern SiLU MLP under AdamW: there both runs with eight hidden layers of 512 collapsed to a constant
  output, a training failure rather than a measurement of depth (E008; lesson
  `deep-unnormalized-silu-mlp-dies-under-adamw`).
- The deeper network fits the training rows better and generalizes less of it: at fixed weights its train-minus-val
  BCE gap is +0.0096 ± 0.0006 against +0.0054 ± 0.0008, yet its val BCE is 0.0103 lower. Its val loss still falls on
  the lr floor, so the larger gap has not turned into a late decline here.

## Evidence
- E004 (2026-12-21, validation part; run:baldi2014-dn6-all-published/0e71ceec0f-s1 to -s5) against E003
  (run:baldi2014-dn-all-published/21642f2c1e-s1 to -s5), each read at its protocol checkpoint (the final weights at
  the 2014-rule stop):
  - The registered rule (`analysis/e004_test_readout.py --validation`): val AUC 0.8893 ± 0.0013 against 0.8831 ±
    0.0018. The difference is +0.00620, 95% CI [+0.00387, +0.00852] (Welch t 6.22, df 7.42), so "Depth helps on
    validation".
  - The lowest 6-layer seed (0.88792) is above the highest 4-layer seed (0.88574; exact Mann-Whitney p 0.0079, the
    smallest possible with five against five). The 25 cross pairs (paired DeLong z 13.6-53.6) restate this, since
    they share seeds, and their z measures the sampling of validation rows only.
  - The gain is positive in all 130 decile bins of 13 of the 24 continuous inputs (+0.0039 to +0.0111), with every
    6-layer seed above every 4-layer seed in each and all 130 Welch tests past Holm's correction (largest p 0.0024);
    the bins overlap (each event falls in 13 of them), so they show breadth, not separate results. It is also
    positive in each b-tag multiplicity (+0.0059 to +0.0068). It is larger where the 4-layer DN is weaker (correlation −0.79). The hardest
    regions stay the hardest: the lowest deciles of m_wwbb, m_wbb and m_bb.
  - Over training the 6-layer DN leads from the first epochs (+0.0034 at epoch 10, +0.0058 at 200). From epoch 300 to
    783 the lead holds at +0.0062 to +0.0064, and every 6-layer seed is above every 4-layer seed from epoch 216 on.
  - Sources: `analysis/e004_curves.py`, `analysis/e004_val_slices.py` and their outputs in
    `reports/E004-6-layer-dn-5-hidden-layers-of-300-under/tables/`.
- E004's test look (2026-12-21, 08:10 CST; final weights, ledger entries 23-27) beside E003's registered test values,
  descriptive and not registered (`analysis/e004_test_posthoc.py`, output `e004_test_posthoc.txt` in the same
  folder): test AUC 0.88965 ± 0.00113 against 0.88361 ± 0.00190, a difference of +0.00604 (95% CI [+0.00367,
  +0.00842], Welch t 6.10, df 6.51, p 0.00065); seeds 2-4 alone +0.00533 (p 0.0027). Both depths read higher on test
  than on validation by similar amounts (+0.00039 ± 0.00032 and +0.00054 ± 0.00016).
- Card `arxiv:1402.4735`: Suppl. Table 3, complete features, DN 3/4/5/6 layers 0.850/0.872/0.885/0.893 (single
  values, no spread or run count). The text says that "additional hidden layers significantly increased training
  time without noticeably increasing performance" (Results, Deep Learning). The card's Ambiguities 3 records the
  conflict.

## How to apply
- For a stronger paper-protocol baseline, set `model.widths: [300, 300, 300, 300, 300]`
  (`configs/baldi2014/dn6_all_published.yaml`, 370,201 weights).
- Budget about 1.2 times the 4-layer DN's time: 59.6-61.9 s per 10M-row epoch alone on the M5. Under the 2014 rule it
  stops at epochs 783-903, 14.2-14.3 h per seed (lesson `batch-100-sgd-is-overhead-bound-on-apple-m5`).
- Compare depths at each run's protocol checkpoint, never at `labmind`'s val-selected "best" epoch (I004), and over
  five seeds: the seed SD on validation is 0.0013-0.0018.

---
type: experiment
id: E034-transformer-over-the-six-objects-with-th
title: Transformer over the six objects with the high-level features as an event token
status: queued
result: pending
hypothesis: A transformer over six object tokens (lepton, missing energy, four jet
  slots, each with its own slot embedding), an event token for the seven high-level
  features and a class token, computing no pair quantity, reaches a peak val AUC at
  40 epochs at least 0.0005 above the 5x512 MLP trained the same way; predicted 0
  to +0.0010, since its published gains were over weaker MLPs on 48k-475k events
stage: screening
baseline: E035-i006-screen-control-batchnorm-mlp-weight
runs: [e034-lrcheck-1e-3/2c65c63894-s1, e034-lrcheck-2e-3/8e71e8f048-s1, e034-lrcheck-4e-3/1190a6fccd-s1]
queue: queue/q018-objformer-screens.yaml
sources: ['arxiv:2607.18022', 'arxiv:2211.05143', 'arxiv:2202.03772', 'arxiv:2309.01886',
  'arxiv:2212.10659', E031-five-seed-validation-ensemble-of-e028-a]
tags: [architecture, object-model, transformer, transfer-hypothesis, research-2026-12-17]
date: '2026-12-17'
---

## Hypothesis and prediction
Written 2026-12-17, before any code.

Object models from collider physics read an event as a set of objects. Without pair quantities computed from the
inputs, their published gains over a network on the same flattened inputs were modest and came from small data. On ttH
multilepton events (about 475k training events, five seeds) a message-passing network reached 0.7794 AUC against
0.7632 for an MLP and 0.7710 for XGBoost (arxiv:2607.18022, Table `tab:scaling`(a)), but that MLP lost to XGBoost and
its weight-decay search stopped at 1e-3. On four-top events (48k training events, three runs) plain ParticleNet and ParT
were 0 to +0.015 AUC above a fully connected network on the same objects (arxiv:2211.05143, Table `table:1`). On jets,
plain ParT reached 0.9859 against 0.9849 for ParticleNet at 100M jets (arxiv:2202.03772, `tab:jet-class`). The design
follows SPA-NET's event-level extension: an embedding per object type, missing energy as an object that is always
present, and an event token (arxiv:2309.01886).

Three things limit the transfer to HIGGS. There are only six objects, and the MLP already sees all 28 values. The jet
slots are not exchangeable: the share of jets with zero b-tag rises from 0.490 in slot 1 to 0.649 in slot 4, and their
order is not a pT order (`analysis/research_object_slots.py`, training rows 0-1M), so the model needs a slot embedding,
and a set model's permutation symmetry would discard information. And the compute bar decided after E031 applies:
at c times E028's training time the model has to beat the c-seed E028 ensemble (0.90026 for two seeds, 0.90076 for
three, on validation at 120 epochs).

Rule. 40 epochs on the full training data, seeds 1-3, against the 5x512 MLP trained the same way (the control arm of
I006's screen when the two run together); peak val AUC of the 1-epoch EMA.
1. Gain >= 0.0005 and more than twice the pooled seed standard deviation: the architecture helps, and a 120-epoch run
   at three seeds follows. The model is worth adopting only if that run's val AUC at its own validation-selected
   checkpoint (ema1_best) beats the c-seed E028 ensemble at ema1_best, c being its training time per seed over E028's
   on this machine: 0.90026, 0.90076, 0.90101 and 0.90116 for c = 2 to 5, interpolated linearly for a non-integer c
   from 0.89878 at c = 1 (agenda, decision log 2026-12-17), with its inference cost reported beside it.
2. Gain < 0.0002, or negative: refuted; object models without computed pair quantities leave Next up.
3. Otherwise inconclusive.

## Setup
Plan: width 64, 4 blocks, 4 heads, about 1.5 times the MLP's 1.06M multiply-adds per event. Overhead on small tensors
can make wall time worse on MPS, so a smoke test times it first, and the screen runs only if a 40-epoch seed takes
under 3 h. Inputs: lepton (pT, eta, phi), missing energy (magnitude, phi) and four jets (pT, eta, phi, b-tag), each
through a linear layer for its type, plus a learned embedding per slot; the seven high-level features through their
own linear layer as the event token; a class token read by a linear head. No pair quantity, angle difference or mass
is computed. A three-point learning-rate check (1e-3, 2e-3, 4e-3) on seed 1 over 10 epochs comes before the three
seeds. Fixed on 2026-12-18, before any code: each check run has its cosine fitted to its 10 epochs (one warm-up epoch)
and is read at its kept 1-epoch EMA; the highest val AUC selects the learning rate for the screens of E034 and E041
(E041 uses the same rate), a difference below 0.0003 going to the lower rate; the screens run only if the check's time
per epoch puts a 40-epoch seed under 3 h. About 250 lines with tests, by the ml-engineer.

Reported as well, outside the rule (added 2026-12-18, before any result, after issue I007 was opened): the val AUC on
the 477,163 validation rows without a byte-identical training row (`auc_nodup`), beside the val AUC on all rows, for
this model and for E035.

Implementation (2026-12-18, by the ml-engineer, before any run). `model.kind: objformer` (`src/higgs/objformer.py`);
with no kind the MLP builds exactly as before, with the same random draws (`tests/test_model_kinds.py`). Tokens in
order: class, event (the seven high-level columns through one linear layer), lepton, missing energy, jets 1-4 (the
four jets through one shared linear layer), the six objects each with a learned slot embedding; slot embeddings and
class token drawn from a truncated normal with SD 0.02. Four pre-norm blocks (ParT's arrangement), width 64, 4 heads,
GELU feed-forward of width 4 x 64, no dropout, a final LayerNorm on the class token and a linear head; attention is
written out rather than fused, so that E041's learned bias and its gradient behave alike on every backend; 201,857
parameters. Weight decay 2e-2 on every linear weight, embeddings and head included. Without BatchNorm the EMAs are
read as they are (the log says 'nothing to re-estimate'). Configs: `configs/modern/e034_objformer.yaml` with
`optim.lr: null`, which higgs.train refuses until the check's rate is written in, and the three checks
`configs/modern/e034_lrcheck_1e-3.yaml`, `_2e-3.yaml`, `_4e-3.yaml` (10 epochs, `min_epochs` 10, the cosine fitted to
them with one warm-up epoch to 1e-5); run ids e034-lrcheck-1e-3/2c65c63894-s1, e034-lrcheck-2e-3/8e71e8f048-s1 and
e034-lrcheck-4e-3/1190a6fccd-s1, queue q016 after E040's seed 1. CPU step benchmark (a rough guide; batch 1024,
forward, backward and AdamW, three threads): 107.5 ms against the MLP's 13.0 ms, most of it attention over 8-token
sequences; the checks' first epoch gives the MPS time per epoch that the 3 h condition reads (under 270 s per epoch).
Tests: `tests/test_objformer.py` (16) and the MPS check `tests/test_models_mps.py`, which runs before q016. The
baseline field is E035, the control the rule names (the control arm of I006's screen, q014).

Amendment (2026-12-18, before any run): E041's unit correction in `higgs.objformer` (E041 Setup) changed only the pair
features, which E034 does not build (`model.pair_bias: null`). E034's network is bit-identical under the former and
the corrected module, on the CPU at one and three threads: its initial weights, its weights after five AdamW steps and
its logits (a direct comparison with the module saved before the change). `tests/test_objformer.py`, now 18 tests,
pins its parameters and logits to digests recorded before the change. The hypothesis, the setup and the decision rule
are unchanged.

Amendment (2026-12-19, before the screen runs): the user closed issue I007, so `auc_nodup` is no longer reported for
this screen; the hypothesis, the rule and the readout on all validation rows are unchanged. The screen runs at lr
2e-3, the rate E034's check selected (queue q018).

Amendment (2026-12-19, after q018 started at 08:31 CST and before any of its results was read; the one q018 number
seen is seed 1's live val AUC after epoch 1, 0.8546, which `labmind status` displayed; from the rigor review of q015
and q016, findings 7 and 10). The rule above, against E035, is unchanged. Registered beside it:

1. Against E031 (0.90116, the mean probability of E028's five networks at `ema1_best`), read only, with no decision
   attached: the three seeds' kept EMA-1 val AUC as a two-sided one-sample t over seeds against 0.90116, and each
   seed's paired DeLong difference from E031's mean probability on the validation rows.
2. The compute bar at the screen's cost: c is the mean training time per seed (summary.json `session_seconds`) over
   E028's 5,421 s (the mean of seeds 4, 5, 6 and 8; seed 7 wrote diagnostics), and the bar is interpolated linearly
   between the c-seed E028 ensembles of the decision log (0.89878 at c = 1; 0.90026, 0.90076, 0.90101 and 0.90116 at c
   = 2-5). The checks' pace, 166 s per epoch, gives c about 1.22 and a bar about 0.89911.
3. Adoption without the 120-epoch run: if rule 1 holds and the three-seed mean kept EMA-1 val AUC is above the bar at
   the measured c, the 40-epoch model may enter the final model as it is (E045, which also decides between E034 and
   E041); rule 1's 120-epoch run at three seeds becomes an optional later attempt at a higher AUC, not a precondition.
4. Seed 1 of the screen starts from the same initial weights and data order as the 2e-3 check that chose the rate,
   with the same one-epoch warm-up, so the two runs probably share their first epoch. The screen reports the mean of
   seeds 2-3 beside the three-seed mean.

## Results
### Stage 1: the three-point learning-rate check (q016 entries 1-3; analyzed 2026-12-19)
Queue q016 ran the three checks one at a time on MPS after E040's seed 1, from 2026-12-19 03:54 to 05:17 UTC (no
resume; commit 3f3e5ff, dirty only in `memory/experiments/runs.jsonl`). Readout: the kept 1-epoch EMA, summary.json
`ema.best.ema1` (MPS, at training) and the CPU readout of each `ema1_best` checkpoint (`python -m higgs.evaluate <runs>
--split val --checkpoint ema1_best --device cpu`, 2026-12-19), which agree within 2e-9. Rule applied by
`analysis/q015_q016_rules.py`.

| lr | run | kept EMA-1 val AUC (epoch) | live val AUC, epoch 10 | s per epoch | samples/s |
|---|---|---|---|---|---|
| 1e-3 | `e034-lrcheck-1e-3/2c65c63894-s1` | 0.901138 (10) | 0.90120 | 166.9 | 62,993 |
| 2e-3 | `e034-lrcheck-2e-3/8e71e8f048-s1` | 0.902552 (10) | 0.90265 | 166.6 | 63,115 |
| 4e-3 | `e034-lrcheck-4e-3/1190a6fccd-s1` | 0.902649 (10) | 0.90281 | 165.9 | 63,411 |

Rate (Setup, fixed 2026-12-18): the highest kept EMA-1 is 4e-3's, 0.000097 above 2e-3's, a difference below 0.0003, so
the rate goes to the lower rate, 2e-3; 2e-3 leads 1e-3 by 0.001414. **Selected: lr 2e-3** for the screens of E034 and
E041. Time condition: 165.9-166.9 s per epoch (active time over the 10 epochs, readouts included; 165.8-166.8 s between
validation records) against 270 s: met. A 40-epoch seed takes about 1.85 h at that pace, under 3 h, so the screens may
run. This stage does not test E034's hypothesis, which its 40-epoch screen decides (rule as written); the status stays
queued.

`labmind compare e034-lrcheck-1e-3 e034-lrcheck-2e-3 e034-lrcheck-4e-3` reads the live weights at their best epoch
(I004), not the kept EMA-1 the rule reads:

```
grp  config    experiment         n  states       best val_auc  test  epochs  time/run  optim.lr
A    2c65c638  e034-lrcheck-1e-3  1  completed:1  0.9012        -     10      27m49s    0.001
B    8e71e8f0  e034-lrcheck-2e-3  1  completed:1  0.9026        -     10      27m46s    0.002
C    1190a6fc  e034-lrcheck-4e-3  1  completed:1  0.9028        -     10      27m39s    0.004
B vs A: val_auc diff +0.00144 (single seed: no test)
C vs A: val_auc diff +0.00160 (single seed: no test)
```

Checks of the 10-epoch result (2026-12-19, before anyone relies on it; `analysis/e034_check_validity.py`, CPU, three
threads, validation rows only):
1. Independent readout: each network rebuilt from its config.yaml and `ema1_best.pt`, the 500,000 validation rows read
   by their row range [10M, 10.5M), sklearn's AUC on float64 logits: 0.901138, 0.902552 and 0.902649, equal to
   summary.json within 1.9e-9; the saved scores reproduce within 8.9e-8 in probability.
2. Batch independence: 4,096 validation rows scored one at a time, in batches of 7 and 64, in reverse order and inside
   65,536 other rows give logits within 8.1e-6 of the all-at-once logits (float32 rounding); the AUC of all 500,000 rows
   at batch 1,024 and 65,536 differs by at most 3.2e-11. The network has no BatchNorm and no buffers; attention mixes the
   eight tokens of one event only.
3. Inputs and splits: `data.protocol: paper`, `data.features: all`, no row limits, and the training log reads "train
   10,000,000 x 28, val 500,000", as for E028, E032, E035 and E040; the manifest's source sha256 is TASK.md's; the labels
   in the saved validation scores of the three checks, E032 s1, E040 s1 and E028's five seeds equal y[10M:10.5M]. The network's parameters are the
   four type embeddings, the slot embeddings, the class token, four blocks, the final LayerNorm and the head (201,857);
   every one of the 28 columns moves its logit (mean |d logit / d x_j| over 8,192 rows from 0.35 for jet 4's b-tag to
   4.07 for m_bb). It reads the 28 columns and nothing else.
4. Paired DeLong on validation against each E028 seed's kept EMA (`labmind delong <E028 seed> <check> --split
   val@ema1_best`): 2e-3 +0.00366 to +0.00400 (SE 0.00016, z 22.8-24.6), 4e-3 +0.00376 to +0.00409 (z 23.6-25.4). These
   tests treat the validation rows as the sample: they carry no seed variance of the transformer (one seed) and no
   correction for choosing among three rates and ten epochs on the same rows.
5. Curves: every epoch is a new best for the live weights and the EMA-1; the last epoch still adds +0.00039 (2e-3) and
   +0.00065 (4e-3) to the EMA-1 as the cosine reaches its floor of 1e-5, so the 10-epoch schedule limits the result. At
   epoch 10 the running training BCE (0.3877 at 2e-3) lies 0.0039 below the live val BCE (0.3916): no memorization yet.

For orientation only (not a rule): the 2e-3 check reads +0.00588 above E035's 40-epoch MLP mean (0.89668) and +0.00139
above E031's five-seed E028 ensemble (0.90116), after 1,666 s of training, 0.31 of an E028 seed's 5,358-5,497 s. Per
epoch the transformer takes 166 s against E035's 46 s, 3.6 times; a 40-epoch seed costs about 1.22 E028 runs and a
120-epoch seed about 3.7 (bar about 0.9009); inference costs 1.61M multiply-adds per event against 1.06M for one MLP
and 5.3M for E031; the rate search took three runs. E035 trains in about the check's time (1,835-1,899 s), so at
matched training time the check leads the MLP by +0.0059 (one seed; rigor review).

Rigor review (2026-12-19): accept with caveats, as a lead, not a result. One 10-epoch run at the selected rate (seed
1, `e034-lrcheck-2e-3/8e71e8f048-s1`) reads 0.90255, +0.00139 above E031 (paired DeLong SE 0.00014 over the validation
rows only) and +0.0037 to +0.0040 above each E028 network: one seed, so the model's seed-to-seed spread is unmeasured
and not in the SE; the rate was picked by the registered rule from three tried on the same rows (4e-3 read 0.90265);
the comparison with E031 was not registered for the checks (it is for the screen, Setup, amendment of 2026-12-19); the
10-epoch schedule was still rising at its end; training took 0.31 of one E028 run, but each epoch is 3.6 times slower,
and inference costs 1.61M multiply-adds per event against 1.06M for one MLP or 5.3M for E031. The validity checks
above are sound for their purpose; the review reproduced the AUCs to 1e-6. The exploratory mixtures (Analysis, item 6)
show that the transformer errs differently from the MLPs and motivate a registered ensemble (E045); they are no
model's performance.

## Analysis
### Stage 1: where the 10-epoch checks gain (2026-12-19; validation rows only, information for the screen, not a test of the hypothesis)
Scripts: `analysis/q015_q016_slices.py` (saved scores of the kept EMA-1, against E028's five seeds, E031's mean and
E032's students), `analysis/q015_q016_phi_permutation.py`. Paired DeLong tests here carry no seed variance (one
transformer seed) and no correction for picking the rate and the epoch on the same rows.
1. Against E031's five-seed ensemble: 2e-3 +0.00139 ± 0.00014 (z 9.6), 4e-3 +0.00149 ± 0.00014 (z 10.4), 1e-3
   -0.00002 ± 0.00015 (z -0.1).
2. Where the gain is: the 2e-3 check is above the mean E028 seed in every slice; over E031 its gain is largest at high
   masses (m_bb deciles 8-9 +0.00313 and +0.00346, m_wbb decile 9 +0.00285, m_wwbb decile 9 +0.00262, m_jj deciles 8-9
   +0.00225 and +0.00224), among events with two top-level b-tags (+0.00163) and at high summed jet pT (decile 8
   +0.00267), and near zero where events carry least information: no top-level b-tag -0.00013, the lowest deciles of
   m_bb +0.00020, m_wwbb +0.00037, m_jlv -0.00003 and summed jet pT -0.00008. E031's gain over one seed is largest in
   those low-information regions (no b-tagged jet +0.00529, m_bb decile 0 +0.00397); across the 104 slices with more
   than 40,000 rows the two gain patterns are uncorrelated (r 0.00). The ensemble reduces seed noise where the events
   are hard; the transformer gains where the events carry more information (high masses, two b-tags). E040's TabM,
   which ignores the angles, loses most where the check gains most over E028 (r -0.67 across the same slices).
3. The angles: permuting the six azimuthal columns across rows costs the checks 0.1359, 0.1467 and 0.1457 val AUC (1e-3,
   2e-3, 4e-3) against 0.1030-0.1065 for E028's seeds and 0.0947-0.0966 for E035's; the pseudorapidities 0.1374-0.1391
   against 0.1164-0.1190. The transformer uses the angular configuration of the event more than the MLPs do.
4. Scores: signal efficiency at background efficiency 0.001, 0.01, 0.1, 0.3, 0.5 for the 2e-3 check minus E028 s6 (the
   median seed) +0.0050, +0.0108, +0.0103, +0.0053, +0.0025 (E031 +0.0035, +0.0079, +0.0066, +0.0033, +0.0014); Brier
   0.12606 and BCE 0.39180, the lowest of all models read (E031 0.12701 and 0.39442). More scores are confident (share
   above 0.9: 0.2249 against 0.2174 for E028 s6 and 0.2138 for E031).
5. Calibration: ECE 0.0031-0.0035, logistic slope 0.978-0.981, intercept +0.010 (mean score 0.5293 against the 0.5302
   signal share); slightly overconfident and slightly low, like E028's seeds (slopes 0.977-0.987); no effect on AUC.
6. Exploratory ensembles (mean probability, labelled exploratory: every member, the rate and the weights were chosen
   on these rows; paired DeLong against the best member). Rank correlation of the 2e-3 check's scores with E028 s6
   0.9721, with E031 0.9773, with E032 s2 0.9769, with the 4e-3 check 0.9859, against 0.9863 between two E028 seeds:
   the transformer errs differently from the MLPs.

   | ensemble | val AUC | over its best member (z) |
   |---|---|---|
   | 2e-3 check + one E032 student (each of the three) | 0.90384-0.90387 | +0.00129 to +0.00132 (17.9-18.3) |
   | 2e-3 check + E031's five networks, six equal weights | 0.90274 | +0.00019 (1.6) |
   | 2e-3 check and E031's mean, half and half | 0.90424 | +0.00169 (23.6) |
   | 2e-3 check and the three students' mean, half and half | 0.90390 | +0.00135 (18.9) |
   | checks 2e-3 + 4e-3 | 0.90407 | +0.00142 (24.9) |
   | the three checks | 0.90418 | +0.00153 (22.4) |
   | checks 2e-3 + 4e-3 and E031's mean, equal thirds | 0.90488 | +0.00223 (31.2) |
   | three checks, three students and five E028 networks, 11 equal weights | 0.90338 | +0.00073 (6.5) |
   | E040's TabM + 2e-3 check | 0.89886 | -0.00370 (-31.6) |

The weight of the transformer matters: as one of six equal members it adds nothing detectable, as half it adds
+0.0017. Two 10-epoch transformers (0.62 of an E028 seed's training) read 0.90407, above E031's five networks. The
script scored 14 mixtures: the table counts the three single-student mixtures in one row, and three are not in it (the
2e-3 check with the three students at four equal weights 0.90281, checks 1e-3 + 2e-3 0.90335, checks 1e-3 + 4e-3
0.90354). A weight chosen on a random half of the rows loses 5e-6 on the other half (10 splits), so the weights add
little optimism; the members and the rate were chosen on these rows as well (rigor review).

## Follow-ups
- The 40-epoch screen at lr 2e-3 decides the hypothesis (rule as written); the checks were still rising at epoch 10.
- If the screen holds the gain: a registered cross-architecture ensemble (transformer and MLP members, weights fixed in
  advance) and distillation of it are the next candidates for the highest val AUC (agenda, Next up).

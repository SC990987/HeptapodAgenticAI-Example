---
type: experiment
id: E034-transformer-over-the-six-objects-with-th
title: Transformer over the six objects with the high-level features as an event token
status: completed
result: supported
hypothesis: A transformer over six object tokens (lepton, missing energy, four jet
  slots, each with its own slot embedding), an event token for the seven high-level
  features and a class token, computing no pair quantity, reaches a peak val AUC at
  40 epochs at least 0.0005 above the 5x512 MLP trained the same way; predicted 0
  to +0.0010, since its published gains were over weaker MLPs on 48k-475k events
stage: screening
baseline: E035-i006-screen-control-batchnorm-mlp-weight
runs: [e034-lrcheck-1e-3/2c65c63894-s1, e034-lrcheck-2e-3/8e71e8f048-s1, e034-lrcheck-4e-3/1190a6fccd-s1,
  e034-objformer/b3446b2f12-s1, e034-objformer/b3446b2f12-s2, e034-objformer/b3446b2f12-s3]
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

### Stage 2: the 40-epoch screen (q018; analyzed 2026-12-19)
Queue q018 ran the six screens one at a time on MPS, seed-major, from 2026-12-19 08:30 to 20:14 CST (E034's seeds
started at 08:30, 12:21 and 16:22 CST); every run completed 40 epochs (stop reason `max_epochs`), with no resume and no
event other than the stop. Launched from commit 3f3e5ff with the two configs' rate written in and no change under
`src/` (each run's `code.diff`). Readout: the kept 1-epoch EMA, summary.json `ema.best.ema1` (MPS, at training: the
number the rule reads) beside the CPU readout of each `ema1_best` checkpoint (`python -m higgs.evaluate <runs> --split
val --checkpoint ema1_best --device cpu`, 2026-12-19 22:00-22:05 CST); they agree within 1.8e-9, and the saved scores
reproduce the readout. Rules applied by `analysis/q018_rules.py` (validation only; output
`reports/E041-object-transformer-with-part-pair-featur/tables/q018_rules.txt` and `.json`).

| seed | run | kept EMA-1 val AUC, MPS (epoch) | CPU readout | live weights at 40 | EMA-1 at 40 | session s |
|---|---|---|---|---|---|---|
| 1 | `e034-objformer/b3446b2f12-s1` | 0.906718 (33) | 0.906718 | 0.906192 | 0.906290 | 6,645.8 |
| 2 | `e034-objformer/b3446b2f12-s2` | 0.907030 (34) | 0.907030 | 0.906491 | 0.906629 | 6,710.5 |
| 3 | `e034-objformer/b3446b2f12-s3` | 0.906410 (34) | 0.906410 | 0.905932 | 0.905991 | 6,700.7 |
| mean ± SD | | 0.906720 ± 0.000310 | | 0.906205 ± 0.000280 | 0.906303 ± 0.000319 | 6,685.7 |

The rule as written (gain = mean kept EMA-1 minus E035's 0.896677 ± 0.000119, summary.json of
`i006-control/92e932d6a4-s1` to `-s3`): gain **+0.010042**; pooled seed SD 0.000235 (the two groups' sample variances
pooled, as for E032's identical clause), twice it 0.000469. Gain >= 0.0005 and more than twice the pooled SD: **rule 1,
supported**. The second condition holds under every SD convention tried (gain 32-52 times the pooled SD with population
variances, the larger sample SD, or the SE of the difference of means); Welch over seeds t 52.4, p 5.7e-05. The
prediction (0 to +0.0010) was ten times too low.

Amendment of 2026-12-19, as registered:
1. Against E031 (0.90116; read only, no decision): +0.005560 (SE over seeds 0.000179; 95% CI +0.004790 to +0.006329),
   one-sample t 31.07 (df 2), two-sided p 0.0010. Each seed's paired DeLong difference from E031's mean probability on
   the 500,000 validation rows: +0.005560 ± 0.000154 (z 36.0), +0.005872 ± 0.000157 (z 37.3), +0.005253 ± 0.000156
   (z 33.7); these SEs carry the validation rows' sampling only, with no seed variance and no correction for the rate
   and the epoch chosen on the same rows.
2. Compute bar: c = 6,685.7 / 5,421 = 1.233 (seeds 1.226, 1.238, 1.236); bar 0.89878 + 0.233 x 0.00148 = 0.899125. The
   three-seed mean lies +0.007594 above it, the lowest seed +0.007285.
3. Adoption: rule 1 holds and the mean is above the bar at the measured c, so the 40-epoch model may enter the final
   model as it is (E045, which decides between E034 and E041); the 120-epoch run at three seeds is optional.
4. Seeds 2-3: mean 0.906720 (seed 1 0.906718), equal to the three-seed mean within 2e-6; the rule read on seeds 2-3
   alone gives rule 1 as well (gain +0.010043, pooled SD 0.000271).

Cost: 164.8 s per epoch (median between validation records; seeds 164.4-165.7), 3.58 times E035's 46.0 s; about 63,000
samples/s; 1.85-1.86 active h per seed. Inference: 1.6075M multiply-adds per event (1,574,720 in the linear layers,
32,768 in the attention products), 201,857 parameters, against 1.06M for one 5x512 MLP and 5.30M for E031's five.

`labmind compare e034-objformer e041-objformer-pairs i006-control` (live weights at their best epoch, not the kept
EMA-1 the rule reads; I004):

```
grp  config    experiment            n  states       best val_auc       test  epochs  time/run  model.kind  model.pair_bias  optim.lr
A    b3446b2f  e034-objformer        3  completed:3  0.9062 ± 3.20e-04  -     40      1h51m     objformer   None             0.002
B    da6f2828  e041-objformer-pairs  3  completed:3  0.9080 ± 1.58e-04  -     40      2h03m     objformer   [64, 64]         0.002
C    92e932d6  i006-control          3  completed:3  0.8913 ± 1.93e-04  -     40      31m01s    None        None             0.004
B vs A: val_auc diff +0.00176 (Welch p=0.00371)
C vs A: val_auc diff -0.01497 (Welch p=2.5e-06)
```
(columns of the other differing model keys omitted: E035 is the 5x512 SiLU MLP with BatchNorm, the transformers width
64, depth 4, 4 heads, GELU, LayerNorm.)

Rigor review (2026-12-19, claims A: E034 and E041 against E035, the compute bar, E041 minus E034; verdict relayed by
the lead): accept with caveats; every number reproduced independently. Caveats carried into the report: (1) only seed 1
shares its first epoch with the 2e-3 check, and exactly: the same logged training losses in epoch 1 (0.586045,
0.521202, 0.499579, 0.48835), the same epoch-1 eval record (val AUC 0.854553, val BCE 0.470803, weight norms; both
runs' metrics.jsonl, compared 2026-12-19); (2) the same 500,000 validation rows chose the rate (of three), each run's
kept epoch (the best of 40 EMA-1 readouts) and the variant E045 reads; the resulting bias is probably of order 1e-4,
small against the effects; the comparisons with E031 (and E041 minus E034) are validation-only and will not be read on
test; (3) measured time beside multiply-adds: 164.8 s per epoch, 3.58 times E035's, for 1.52 times the multiply-adds
per event; the three rate checks (4,988.8 s of session time, 0.92 E028 runs) are not in c.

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

### Stage 2: the 40-epoch screen (2026-12-19; validation rows only)
Scripts: `analysis/q018_rules.py` (the rules), `analysis/q018_curves.py` (curves from the logs),
`analysis/q018_fit_gap.py` (fixed weights on training and validation rows, CPU), `analysis/q018_slices.py` (error
structure and rank correlations); outputs in `reports/E041-object-transformer-with-part-pair-featur/tables/` (`q018_*.txt`
and `.json`), figures `q018-learning-curves`, `q018-slice-gains`, `q018-late-decline-slices` and
`q018-rank-correlations` (PNG and PDF) in the figures folders of this experiment's and E041's reports. No ensemble or
mixture containing a q018 run was scored: those are E045's candidates, scored only by its registered readout.

1. Decision: **rule 1, supported.** The transformer over the six objects, computing no pair quantity, reads a kept
   EMA-1 val AUC +0.010042 above the 5x512 MLP trained the same way, 20 times the rule's 0.0005 and 21 times twice the
   pooled seed SD. The hypothesis holds; its prediction (0 to +0.0010) failed on the high side by an order of magnitude:
   the published gains of object models over MLPs came from small data (48k-475k events), and at 10M rows the gain is
   larger, not smaller. Rule 1 names a 120-epoch run at three seeds; the amendment's adoption clause holds (mean
   0.906720 against the bar 0.899125 at c = 1.233), so the 40-epoch model may enter the final model as it is and the
   120-epoch run is optional. Which transformer enters E045 is E045's clause: E041 qualifies as well and leads E034 by
   +0.002264 paired by seed, more than twice its SE (E041, Results), so by that clause E045's transformer members are
   E041's seeds (E045's readout applies it). Against E031, read only: +0.005560 (t 31.1 over seeds; each seed +0.0053
   to +0.0059 by paired DeLong): one 40-epoch transformer reads above the five-MLP ensemble on validation, after 1.23
   E028 runs of training and with 0.30 of E031's inference arithmetic. Seed 1, which shares its first epoch with the
   check that chose the rate, reads 0.906718 against 0.906720 for seeds 2-3: no sign that sharing it mattered.
2. Curves (`analysis/q018_curves.py`, sections 1-2, figure `q018-learning-curves`). The 1-epoch EMA rises to epochs
   33-34 (lr 0.06-0.08 of its peak, 0.7-1.1% of the schedule's lr integral left) and loses 0.00042 ± 0.00001 by epoch
   40. That drop is not a decline of the network: after the EMA-1 peak the live weights still gain +0.00090, and the
   EMA-1 loses its averaging lead over them (+0.00129 to +0.00160 at the peak, +0.00006 to +0.00014 at 40), 3.2 times
   the drop (section 2b; lesson `read-annealed-adamw-decline-on-a-weight-ema`). In E035 the lost lead is 0.66 of a drop
   of 0.00932 and the live weights fall 0.00316 over the same span. E034's live weights peak at epochs 39-40 (0.00004
   lower at 40), the 5-epoch EMA at epochs 39-40, and the live val BCE is lowest at epochs 38-40 (+0.00009 by 40):
   within 40 epochs the validation loss does not rise.
3. Fitting the training rows (`analysis/q018_fit_gap.py`: fixed weights in evaluation mode on 500,000 training rows
   drawn once, and on the validation rows; table `q018_fit_gap.txt` in E041's report folder). At the kept EMA-1 the gap
   of val BCE over training BCE is +0.0097 (seeds +0.0094, +0.0097, +0.0102), against +0.0216 for E035. From the kept
   EMA-1 to the final weights the training BCE falls by 0.0018 (0.0016-0.0022) and the val BCE rises by 0.0012
   (0.0011-0.0012), so the gap grows by +0.0029 (to +0.0126), against +0.0613 for E035 and +0.0064 for E041; the final
   weights read 0.0005 val AUC below the kept EMA-1 (E035 0.0100). The rise in val BCE is the EMA's averaging lead (item
   2): the live weights' own val BCE still falls to epoch 40. In the logs (section 3) the running gap stays within
   ±0.002 until epochs 25-26 and grows by +0.0085 from epoch 30 to 40 (E035 +0.0546); over epochs 30-40 the val BCE
   still falls by a third as much as the running training BCE (−0.0047 against −0.0132; over epochs 20-30 −0.0128
   against −0.0152). Against the 10-epoch checks: the 40-epoch runs reach the 2e-3 check's final running training BCE
   (0.38769) at epochs 29-30 with a running gap of +0.0041 to +0.0049, the check +0.0039 at its epoch 10 (the 1e-3 and
   4e-3 checks +0.0044 and +0.0037); at fixed weights the 2e-3 check's gap is +0.0047 at its kept EMA-1 and +0.0051 at
   its final weights (training BCE 0.3871 and 0.3865). At equal training BCE the gap is about the same: it follows how
   far the training loss has been pushed, not the length of the schedule. From the check's kept EMA-1 to the 40-epoch
   runs' the training BCE fell by 0.0129 and the val BCE by 0.0078. E034 is still learning at epoch 40 and fits its
   training rows slowly; the end of the schedule, not memorization, sets its kept epoch.
4. Where it gains (`analysis/q018_slices.py`, sections 1-4 and 7, table `q018_slices.txt` in E041's report folder,
   figure `q018-slice-gains`; single networks at the kept EMA-1). Over E031 E034 is higher in all 152 slices of at least
   40,000 rows and in every seed, by +0.00341 to +0.01047. The gain is largest where the high-level masses fit the event
   worst: m_jj deciles 8-9 (+0.00839, +0.01047), m_jjj decile 9 (+0.00916), m_bb deciles 0 and 8 (+0.00757, +0.00834),
   the lowest jet-1 pT decile (+0.00827), and events whose leading jet sits in slot 3 or 4 (+0.00795, +0.00930; 37,089
   and 10,835 rows) or whose jets are out of pT order (+0.00623 against +0.00424). It is smallest near the W peak (m_jj
   deciles 1-5, +0.0034 to +0.0041). Across the slices this gain correlates with E031's own gain over one E028 network
   (r +0.71): at 40 epochs the transformer gains most in the same hard, low-information regions where averaging MLP
   seeds gains most. Stage 1's 10-epoch check (one seed) did not show this: its gain over E031 was near zero in exactly
   those regions (r 0.00 over 104 slices). From the check to the 40-epoch runs the gain over E031 grew by +0.0060 to
   +0.0074 there (no top-level b-tag −0.00013 → +0.00627; lowest deciles of m_bb +0.00020 → +0.00757, of m_wwbb
   +0.00037 → +0.00662, of m_jlv −0.00003 → +0.00598, of summed jet pT −0.00008 → +0.00663). It grew by +0.0038 to
   +0.0052 where the check already gained (two top-level b-tags +0.00163 → +0.00538; m_bb deciles 8-9 +0.00313 and
   +0.00346 → +0.00834 and +0.00749). The longer schedule added most in the hard events.
5. Scores (section 5): signal efficiency at background efficiency 0.001, 0.01, 0.1, 0.3 and 0.5 is +0.0082, +0.0182,
   +0.0160, +0.0081 and +0.0035 above E031's; val BCE 0.3834-0.3846 (E031 0.3944); calibration slope 0.966-0.969 and ECE
   0.0046-0.0047, slightly overconfident, like the check's (stage 1, item 5).
6. How differently it errs (section 8, figure `q018-rank-correlations`). Spearman rank correlation of the validation
   scores: E034 seed pairs 0.9834 (0.9829-0.9837); E034 with E031 0.9734, with single E028 networks 0.9679 and with E035
   0.9639. For reference, E028 seed pairs read 0.9858 and E035 with E028 networks 0.9827. The 40-epoch runs sit further
   from the MLPs than the 10-epoch check did (0.9773 with E031, 0.9721 with E028 s6; stage 1, item 6). Their departures
   from E031 on the logit scale are mostly shared across seeds: Pearson r of logit(p) − logit(p_E031) +0.69 between E034
   seeds (E028 seeds −0.22, E035 seeds +0.29), SD 0.65-0.67 logits (one E028 network 0.28). The transformer's
   difference from the MLPs is systematic, not seed noise. No mixture was scored: that is E045's readout.
7. The late decline by slice (section 6, figure `q018-late-decline-slices`): from the kept EMA-1 to the live weights at
   epoch 40, E034 loses 0.00031-0.00082 per slice. It loses most with no top-level b-tag (−0.00082) and in m_bb decile 0
   (−0.00081), against −0.00042 with two top-level b-tags: the pattern of E035 (−0.01656, −0.01676, −0.00800) at a
   twentieth of its size.
8. No issue opened. Within 40 epochs E034 shows no overfitting that costs the objective: its live val BCE falls to the
   end, its fixed-weight gap grows by +0.0029 after the kept EMA-1, and no slice puts it below E031 in any seed.
   Caveats: validation rows only; the rate chosen on these rows (stage 1); three seeds; the comparison with E031
   registered as read only; no test evaluation (E045 holds the registered one).

## Follow-ups
- The 40-epoch screen at lr 2e-3 decides the hypothesis (rule as written); the checks were still rising at epoch 10.
  Done 2026-12-19: rule 1, supported (Results, stage 2).
- If the screen holds the gain: a registered cross-architecture ensemble (transformer and MLP members, weights fixed in
  advance) and distillation of it are the next candidates for the highest val AUC (agenda, Next up). The ensemble is
  E045 (registered before q018 was read); by its variant clause its transformer members are E041's seeds, not E034's
  (E041, Results).
- Rule 1's 120-epoch run is optional (amendment 3). E034's curves say the 40-epoch schedule, not memorization, limits
  it (live weights, 5-epoch EMA and val BCE still improving at epoch 40), so a longer run could still add; it ranks
  below the same question for E041, which leads E034 by +0.0023 at 1.1 times the cost.
- E046 (planned) compares its lepton-frame transformer with q018's three E034 seeds; E047 (q019) reads them as the
  10M-row point of the transformer's learning curve.

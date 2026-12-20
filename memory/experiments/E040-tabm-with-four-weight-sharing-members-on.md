---
type: experiment
id: E040-tabm-with-four-weight-sharing-members-on
title: TabM with four weight-sharing members on E028's 5x512 BatchNorm MLP
status: completed
result: refuted
hypothesis: A TabM version of E028's network with k = 4 members (the five weight matrices
  shared; per-member input scaling, BatchNorm and output head; shared batches; prediction
  the mean of the members' probabilities) reaches a kept EMA-1 val AUC at 40 epochs
  at least 0.0005 above the MLP control E035 (0.89668 ± 0.00012) and no lower than
  E035's three-seed ensemble; predicted +0.0005 to +0.0015 over E035, at about four
  times its training cost
stage: screening
baseline: E035-i006-screen-control-batchnorm-mlp-weight
runs: [e040-tabm/f0893afa0a-s1]
queue: queue/q016-tabm-objformer-check.yaml
sources: ['arxiv:2410.24210', E031-five-seed-validation-ensemble-of-e028-a, E028-final-model-of-i003-i002-s-final-configu,
  E035-i006-screen-control-batchnorm-mlp-weight]
tags: [tabm, ensemble, architecture, transfer-hypothesis, research-2026-12-17]
date: '2026-12-18'
---

## Hypothesis and prediction
Written 2026-12-18, before any TabM code and before E035's seed ensembles were scored.

E031 showed that averaging five independently trained E028 networks raises the val AUC from 0.89878 (seed SD 0.00013)
to 0.90116 (DeLong SE 0.00042) at five times the training and inference cost: one network still carries seed variance
near the decision boundary. TabM trains k members that share their weight matrices, differ by small per-member
adapters and are averaged; its members are "weak individually, but powerful collectively" (arxiv:2410.24210, abstract,
l.76), and the weight sharing works as "a highly effective regularization on tabular tasks" (l.296). On Higgs Small
(62,751 training rows, accuracy) TabM reached 0.7394 ± 0.0018 against 0.7180 ± 0.0027 for the tuned MLP and 0.7192 ±
0.0005 for an ensemble of five MLPs (per-dataset table, l.1751-1782). At millions of rows only regression results
exist (Weather, 13M rows: RMSE 1.4090 for TabM-mini with piecewise-linear embeddings against 1.4842 for the MLP;
`tab:large`). Three things limit the transfer: part of the published gain is regularization, which matters less at
10M rows; the authors "did not explore backbones with normalization layers" (l.766), and E028 has BatchNorm before each
SiLU; and batch 1024 at width 512 is compute-bound on this machine, so k members cost about k times the MLP per epoch
(card, Ambiguity 3). The compute bar of the decision log (2026-12-17) therefore applies: at c times E028's training time
the model has to beat the c-seed E028 ensemble.

Prediction: members that share weights differ less than independent seeds, so TabM at k = 4 gains less than a
four-seed ensemble and more than one network: +0.0005 to +0.0015 over E035 at 40 epochs.

Rule. TabM at k = 4, 40 epochs on the full training data, seeds 1-3, read at its kept 1-epoch EMA (the mean of the four
members' probabilities, BatchNorm statistics re-estimated as for E028). Baseline E035, the 40-epoch MLP control of
I006's screen (seeds 1-3, kept EMA-1 val AUC 0.89668 ± 0.00012). Gain = TabM's mean kept EMA-1 val AUC minus E035's.
Ens2 and Ens3 = the val AUC of the mean probability of two E035 seeds (mean over the three pairs) and of all three, at
ema1_best, scored on the CPU from their checkpoints before any TabM result exists.
1. Gain >= 0.0005, more than twice the pooled seed standard deviation of TabM's and E035's seeds, and TabM's mean >=
   Ens3: supported. A 120-epoch run at three seeds follows. TabM is adopted only if its val AUC there, at its own
   ema1_best, beats the c-seed E028 ensemble at ema1_best (0.90026, 0.90076, 0.90101, 0.90116 for c = 2-5, c its
   measured training time per seed over E028's), and also the distilled student if E032 is supported first (E032,
   rule 1).
2. Gain < 0.0002, or TabM's mean below Ens2: refuted, and TabM leaves Next up (four weight-sharing members buy less than
   two independent seeds).
3. Otherwise inconclusive.
Reported as well: each member's own val AUC, the spread of the members' logits, the training time per epoch against
E035's (c) and the inference cost.

Limits fixed in advance: one width, one k, and E028's learning rate 4e-3 and schedule (the paper finds TabM's best
learning rate higher than the MLP's, l.754-755; 4e-3 is near the top of its TabM search space, 5e-3); 40 epochs, at
which E035's EMA peaks at epochs 26-27.

## Setup
Plan, before any code. E035's recipe (`configs/modern/i006_control.yaml`: 5x512, SiLU, BatchNorm before each SiLU,
AdamW lr 4e-3, decay 2e-2 on the weight matrices only, cosine over 40 epochs with one warm-up epoch, batch 1024, EMA
readouts every epoch with re-estimated BatchNorm statistics), with TabM behind a config switch that is off by default:
- each batch is repeated for the k = 4 members (shared batches, "only minor performance loss on average", l.366);
- the five weight matrices are shared; each member has its own multiplicative input adapter before each linear layer
  (the first initialized randomly with ±1 as in BatchEnsemble, l.235, the others with 1, l.347), its own BatchNorm
  after each linear layer (statistics and affine parameters, as BatchNorm over k x 512 channels, which takes the place
  of the per-member output scaling and bias) and its own output layer;
- the loss is the mean of the members' binary cross-entropies, "the mean of the k individual losses" (l.598), and the
  prediction is the mean of their probabilities;
- weight decay stays on the shared matrices only.
About 100 lines with tests, by the ml-engineer. The time per epoch is measured in the queue's first epoch; if compute
bound, about 4 x 31 min per seed, about 6 h for the three seeds.

Baselines scored before any TabM result (2026-12-18). E035's three seeds at ema1_best, read again on the CPU
(`analysis/e040_e035_ensembles.py --threads 3`, 11 s, validation rows only; output
`/private/tmp/claude-501/s/086045295082/scratchpad/e040_e035_ensembles_2026-12-18.txt`), reproduce their stored kept
EMA-1 val AUC within 1.3e-09 (0.89662, 0.89660, 0.89681; re-estimated BatchNorm statistics, `num_batches_tracked` 256
in every layer). Mean probability of two seeds: 0.89833 (seeds 1+2), 0.89843 (1+3), 0.89839 (2+3), so Ens2 = 0.89838,
+0.00171 over the mean of each pair's members; of all three, Ens3 = 0.89896 (DeLong SE 0.00042), +0.00228 over the mean
member and +0.00215 over the best seed (paired DeLong SE 0.00007). Against E035's mean of 0.89668, rule 1 therefore
needs a TabM mean of at least 0.89896 (+0.00228), and rule 2 refutes below 0.89838 (+0.00171), above the predicted
+0.0005 to +0.0015.

Sequential design (added 2026-12-18 after Ens2 and Ens3 were scored, before any TabM code ran). The predicted gain,
+0.0005 to +0.0015, lies below Ens2 (+0.00171 over E035), so the prediction expects rule 2 to refute TabM; the screen
is still run because TabM beat a five-MLP ensemble on Higgs Small (0.7394 against 0.7192, accuracy), and that may
transfer. To limit the cost, seed 1 runs first. If its kept EMA-1 val AUC is below Ens2 - 0.0003 (0.89808), seeds 2
and 3 are not run and the result is refuted under rule 2; otherwise they follow and rules 1-3 apply as written.
Reported as well, outside the rule (added 2026-12-18, before any result, after issue I007 was opened): the val AUC on
the 477,163 validation rows without a byte-identical training row (`auc_nodup`), beside the val AUC on all rows, for
TabM and for E035.

Implementation (2026-12-18, by the ml-engineer, before any TabM run). `model.kind: tabm`, `model.k: 4`
(`src/higgs/tabm.py`); with no kind the MLP builds exactly as before (`tests/test_model_kinds.py`). Adapters sit
before all five shared linear layers, none on the output; the first layer's draw ±1 from torch's global generator
after the shared initialization; each member's output row is initialized like `nn.Linear(512, 1)`. The prediction is
the logit of the members' mean probability, logsumexp(log σ(z)) - logsumexp(log σ(-z)). Setup amended before any run:
weight decay 2e-2 applies to the five shared matrices and to the four members' output rows (1,064,960 of 1,096,308
parameters), as E035 decays its six weight matrices, and not to the adapters, biases or BatchNorm parameters; 'shared
matrices only' in the plan above would have left the output rows undecayed, a second difference from the control.
Validation records log `weight_norm_h1` to `_h5` and `weight_norm_out`, the norm of the four output rows together
(compare its growth with E035's, not its size). summary.json `tabm` holds each member's val AUC, their mean, the
ensemble's AUC, `logit_spread` and `logit_scale`, at the final weights and at each kept EMA, computed in float64 (it
can differ from the readout's AUC by up to about 1e-4 on near ties). Not allowed with this kind:
`runtime.diagnostics`, I006's split-decay keys. Config `configs/modern/e040_tabm.yaml` (extends `i006_control.yaml`),
run id e040-tabm/f0893afa0a-s1, entry 0 of queue q016. Estimate 2.1 h if compute-bound (k = 4 times E035's 31 min),
1.2 h if part of E035's step time is a fixed cost per step; CPU step benchmark 53.2 ms against the MLP's 13.0 ms
(batch 1024, three threads). Tests: `tests/test_tabm.py` (11) and the MPS check `tests/test_models_mps.py`, which runs
before q016.

## Results
Analyzed 2026-12-19. Queue q016 entry 0 ran seed 1 alone on MPS from 2026-12-19 01:27 to 03:54 UTC (19:27-21:54 CST
on 2026-12-18), after q015 and the MPS check, no resume, commit 3f3e5ff (dirty only in `memory/experiments/runs.jsonl`).
Readout: the kept 1-epoch EMA (the logit of the four members' mean probability, BatchNorm statistics re-estimated),
summary.json `ema.best.ema1` and the CPU readout of `ema1_best` (`python -m higgs.evaluate e040-tabm/f0893afa0a-s1
--split val --checkpoint ema1_best --device cpu`, 2026-12-19), which agree within 1.0e-9. Rule applied by
`analysis/q015_q016_rules.py`.

Sequential rule (Setup, fixed 2026-12-18): seed 1's kept EMA-1 val AUC **0.879932** (epoch 35) lies 0.018148 below
Ens2 - 0.0003 = 0.89808, so the result is **refuted under rule 2**; seeds 2 and 3 were not run, and TabM leaves Next up
(rule 2). Against E035's mean (0.896677) -0.016746, against Ens2 (0.89838) -0.018448, against Ens3 (0.89896) -0.01903.
The prediction (+0.0005 to +0.0015 over E035) fails in sign.

Reported as well (summary.json `tabm`, float64):

| checkpoint (epoch) | members' val AUC | mean member | mean probability | gain over the mean member | logit spread / scale |
|---|---|---|---|---|---|
| ema1_best (35) | 0.87611, 0.87620, 0.87590, 0.87617 | 0.87610 | 0.87993 | +0.00384 | 0.299 / 2.527 |
| ema5_best (40) | 0.87635, 0.87647, 0.87613, 0.87646 | 0.87635 | 0.87989 | +0.00353 | 0.300 / 2.647 |
| final (40) | 0.87440, 0.87421, 0.87427, 0.87413 | 0.87425 | 0.87970 | +0.00545 | 0.362 / 2.589 |

- Training time: 219.0 s per epoch (median between validation records) against E035's 46.0 s; the run took 8,781 s
  active against E035's 1,835-1,899 s, so c = 4.72 per epoch against the MLP (48,957 against 231,960 samples/s),
  above the queue's estimate of 2.1 h (k times E035) by 16%.
- Inference: 4.25M multiply-adds per event against 1.06M for E035's network (4.0 times).
- `auc_nodup` (Setup) is not reported: I007 was closed as wontfix on 2026-12-19 (agenda, Decision log).

`labmind compare e040-tabm i006-control` reads the live weights at their best epoch (I004), not the kept EMA-1:

```
grp  config    experiment    n  states       best val_auc       test  epochs  time/run  model.kind  model.k
A    f0893afa  e040-tabm     1  completed:1  0.8797             -     40      2h26m     tabm        4
B    92e932d6  i006-control  3  completed:3  0.8913 ± 1.93e-04  -     40      31m01s    None        None
B vs A: val_auc diff +0.01158 (single seed: no test)
```

Rigor review (2026-12-19): accept with caveats. Refuted under the sequential rule fixed before any TabM code ran (seed
1 0.879932 against 0.89808, about 150 times E035's seed SD below it; seeds 2 and 3 not run); the refutation covers
TabM as specified (Analysis). No implementation defect was found: the hand-built float64 members, the readout, the
decay groups, the initialization and the unit tests, including the k = 1 identity with the MLP; the hand-built check
alone shows only that the forward pass is consistent, and the unit tests cover the training path. The first adapters
closed the six angle columns in all four members, including the two whose angle signs started consistent; why is open
(I008). Training took 4.7 times E035's time per epoch, and inference costs 4.0 times as much.

## Analysis
TabM is not near its control, so its run was diagnosed before the result was accepted
(`analysis/e040_tabm_diagnosis.py`, `analysis/q015_q016_phi_permutation.py`; CPU, validation rows and training rows
[0, 500k) only). Finding: **no implementation defect found** (members rebuilt by hand in float64, the readout, the
decay groups, the initialization, and `tests/test_tabm.py` with the k = 1 identity with the MLP); **the members never
use the six azimuthal angles, because their first-layer adapters closed those columns, and the members underfit**;
that losing the angles causes the shortfall is not tested. Opened as issue I008 (medium, phase evidence, metric
`auc_drop_phi_permuted`); no fix study started (the user decides its order).
1. The code computes the specified model: each member rebuilt by hand in float64 matches `TabM.member_logits` within
   2.1e-5; the readout equals the float64 logit of the members' mean probability within 9.3e-6; the optimizer groups in
   `last.pt` are as amended (decay 2e-2 on the five shared matrices and the output rows, 1,064,960 parameters; none on
   adapters, biases, BatchNorm), both at lr 1e-5 at the end; the initial adapters are ±1 (first layer) and 1. Data,
   splits and labels are those of the other runs (E034, Results, check 3).
2. What failed: the six angle entries of the first adapter went from ±1 to |r| 0.008-0.039 in all four members by
   epoch 35, while the other 22 columns kept |r| 0.27-4.85 (the b-tags 0.27-0.49 with their shared weight columns
   grown to 5.0-6.7, against 3.3-4.0 in E035 s1); all 13 sign changes among the 112 entries are angle entries. The
   members' mean |d logit / d x| on the angles is 0.002-0.008 against 0.69-1.49 in E035 s1; permuting the six angle
   columns across rows changes the members' val AUC by 0.00000 ± 0.00001, against a loss of 0.095-0.097 for E035,
   0.103-0.107 for E028, 0.092 for E032's students and 0.136-0.147 for E034's transformer checks. The members lean
   on the masses instead (share of the input sensitivity on the seven masses 0.70 against 0.52).
3. Underfitting, not memorization: on training rows the members read BCE 0.414-0.418 and AUC 0.888-0.890, against
   E035's 0.3805-0.3818 and 0.908-0.909 at its kept EMA-1, with the same train-validation BCE gap (+0.0216 against
   +0.0208-0.0222). The running training BCE is level with E035's at epoch 3 (0.46502 against 0.46256) and 0.41663
   against 0.35675 at epoch 40; the EMA-1 drop is 0.00015 (E035 0.00932); the live val AUC still rose by +0.00256 over
   epochs 30-40. The validation curves part at epochs 3-4 (live TabM minus E035: +0.0044, +0.0006, -0.0001, -0.0044 at
   epochs 1-4; -0.0149 at 27); with no checkpoint before epoch 35, the epoch at which the gates closed is not known.
4. The members do differ: their logits correlate 0.973-0.981 (Pearson) against 0.984 between E035 seeds, and their
   mean gains +0.00384 over the mean member, more than E035's three seeds gain (+0.00228, Setup). The members' gradients
   on the shared matrices are close to orthogonal (agreement 0.26-0.29, 0.25 for orthogonal pulls). Weight sharing
   bought diversity, as published; each member lost the angles.
5. Where it fails (`analysis/q015_q016_slices.py`): below E028 in every slice; the shortfall is largest at high
   dijet and trijet masses (m_jj deciles 8-9 -0.0326 and -0.0343, m_jjj decile 9 -0.0301) and smallest at middle m_jj
   (decile 3 -0.0111). Over the 104 slices with more than 40,000 rows its shortfall correlates -0.67 with the
   transformer check's gain over E028: TabM loses most where the model that uses the angles most gains most.
   Signal efficiency at background efficiency 0.01: 0.2726 against 0.3062 for E028 s6; BCE 0.43082 against 0.39858;
   calibration slope 0.986, ECE 0.0029 (no calibration fault).
6. Why only the angles is open (I008, Diagnosis): the random signs of the first adapter on columns whose information
   lies in their differences (no angle column started with one sign in all four members) is the leading hypothesis,
   but two pairs of angles with matching sign patterns closed as well; capacity, BatchNorm (which TabM's authors did
   not explore) and the optimizer's per-entry step on a one-parameter gate are the alternatives, with tests listed
   there. Member 1 started with all six angle signs at +1 and member 2 with all at -1, the event and its global
   reflection (a near-symmetry of the data, E033), and both closed all six angle gates as well (|r| 0.009-0.039;
   diagnosis section 7; rigor review): sign conflicts within a member do not explain the closing, and the causes that
   act on every member move ahead (I008, re-ranked).

Rule 2 decides E040 whatever the cause: TabM as specified leaves Next up. The refutation covers TabM as specified here
(k = 4 on E035's backbone with per-member BatchNorm in place of the output adapters, a setting the authors did not
explore; ±1 first adapters on the 28 raw columns; AdamW lr 4e-3; 40 epochs; shared batches; no feature embeddings; one
seed), not TabM in general. A repaired TabM would still face the compute bar: c = 4.72 per epoch against the MLP, and
E034's 10-epoch transformer check read 0.90255 after 0.31 of an E028 seed's training time.

## Follow-ups
- I008 records the failure with its tests and four candidate fixes; the user closed it without a study on 2026-12-19,
  so none of the fixes was tested.
- No further TabM runs under this record.

---
type: experiment
id: E040-tabm-with-four-weight-sharing-members-on
title: TabM with four weight-sharing members on E028's 5x512 BatchNorm MLP
status: queued
result: pending
hypothesis: A TabM version of E028's network with k = 4 members (the five weight matrices
  shared; per-member input scaling, BatchNorm and output head; shared batches; prediction
  the mean of the members' probabilities) reaches a kept EMA-1 val AUC at 40 epochs
  at least 0.0005 above the MLP control E035 (0.89668 ± 0.00012) and no lower than
  E035's three-seed ensemble; predicted +0.0005 to +0.0015 over E035, at about four
  times its training cost
stage: screening
baseline: E035-i006-screen-control-batchnorm-mlp-weight
runs: []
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
<!-- Paste `labmind compare` output: effect size with uncertainty, cost. -->

## Analysis
<!-- Why it worked or failed; anomalies; whether the decision rule was met. -->

## Follow-ups

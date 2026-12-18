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
runs: []
queue: queue/q016-tabm-objformer-check.yaml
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

## Results
<!-- Paste `labmind compare` output: effect size with uncertainty, cost. -->

## Analysis
<!-- Why it worked or failed; anomalies; whether the decision rule was met. -->

## Follow-ups

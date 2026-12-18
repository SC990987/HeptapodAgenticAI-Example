---
type: technique
id: stronger-weight-decay-on-the-output-matrix-of-a-batchnorm-mlp
title: Stronger weight decay on the output matrix of a BatchNorm MLP
tags: [weight-decay, adamw, batchnorm, output-layer, calibration]
sources: ['arxiv:1810.12281', 'arxiv:1906.03548']
status: no-effect
evidence: [E038-i006-screen-weight-decay-8e-2-on-the-out, E035-i006-screen-control-batchnorm-mlp-weight, E037-i006-screen-weight-decay-8e-2-on-the-hid,
  E036-i006-screen-weight-decay-8e-2-on-all-six]
updated: '2026-12-18'
---

## What it is
In a network with BatchNorm after each hidden linear map, the hidden weight matrices are scale-invariant, so decay on
them changes their effective learning rate and not the function; the output matrix is the one weight matrix whose
scale reaches the logits directly. A stronger decay on it alone would restrain the logit scale. arxiv:1810.12281
found that decay on the unnormalized top layer "did not appear to matter" for accuracy (l.872), though in its
norm-transfer test top-layer decay closed the last of the gap (l.874).

## Formulation
- Here: `optim.weight_decay_output: 8e-2` and `optim.weight_decay_hidden: 2e-2` (AdamW, decoupled; biases and
  BatchNorm parameters without decay; `src/higgs/train.py`, `weight_decay_split`).

## Reported effects
| comparison | reported effect | setting | source |
|---|---|---|---|
| decay on the top (fully connected) layer alone | "did not appear to matter" (read from curves) | VGG16 and ResNet32 on CIFAR-100, SGD and Adam, step schedule | arxiv:1810.12281, l.872-874, Fig. `fig:first-order-reg` |
| decay on BatchNorm's gains and shifts | +0.3% validation accuracy (P = 0.002, 10 runs); it regularizes only through paths to the output that pass no further normalization layer | ResNet-18 on CIFAR-100 | arxiv:1906.03548, l.763, l.770 |

## Implementation notes
- When the output matrix is fed by a BatchNorm layer whose gains carry no decay, those gains can take back the scale
  the decay removes. In E038 layer 5's mean |gain| grew to 0.321 against the control's 0.221 at epoch 40 while |w_out|
  ended at 1.524 against 2.236, and the logits kept their spread (standard deviation 3.271 against 3.254). Restraining
  the logit scale needs decay on that last gain as well (arxiv:1906.03548); it was not tested here, since it acts on the
  logit scale, which an AUC metric does not register (I006, Candidate fixes).

## Our results
Setting: HIGGS, paper protocol, a 5x512 SiLU MLP with BatchNorm before each SiLU, AdamW lr 4e-3, batch 1024, cosine over
40 epochs, seeds 1-3; I006's screen (queue q014), registered readout `analysis/i006_screen_readout.py`, diagnosis
`analysis/i006_screen_diagnosis.py`; validation only.

- E038 (8e-2 on the output matrix, 2e-2 on the hidden ones) against the control E035 (2e-2 on all six): no detectable
  change. `auc_ema1_drop` at epoch 40 0.00943 ± 0.00030 against 0.00932 ± 0.00045 (+0.00012, 95% interval −0.00081
  to +0.00104, Welch p 0.73); kept 1-epoch EMA val AUC 0.89670 ± 0.00023 against 0.89668 ± 0.00012 (+0.00002, −0.00045
  to +0.00049, p 0.89); EMA-1 peaks at epochs 26-27 in both. Refuted by its rule only through the sign of the drop
  difference.
- The same comparison at 8e-2 on the hidden matrices, E037 (2e-2 output) against E036 (8e-2 output): equal on every
  measure (drop 0.00177 against 0.00184; kept EMA-1 0.89567 against 0.89548; logit standard deviation 2.844 against
  2.846 at epoch 40) while |w_out| ended at 1.522 against 1.084 and layer 5's mean |gain| at 0.116 against 0.191.

Status `no-effect` for this setting: output decay 8e-2 against 2e-2, an output matrix fed by a BatchNorm layer whose
gains have no decay, 40 epochs, three seeds.

---
type: technique
id: layernorm-between-the-linear-map-and-the-activation-of-each
title: LayerNorm between the linear map and the activation of each hidden layer of
  an MLP
tags: [normalization, layernorm, mlp, adamw, training-instability, dead-units]
sources: ['arxiv:1607.06450', 'arxiv:2402.18762', 'arxiv:1706.02515', 'arxiv:2306.13812']
status: helps
evidence: [E024-layernorm-before-the-activation-against, E027-layernorm-with-residual-connections-at-d,
  I003-deep-modern-mlp-collapses-to-constant]
updated: '2026-12-16'
---

## What it is
LayerNorm normalizes each example's pre-activations over the units of a layer: it subtracts their mean, divides by
their standard deviation, then applies a learned gain and shift (initialized at 1 and 0). Placed between a hidden
layer's linear map and its activation, where arxiv:1607.06450 places it (l.167), it stops a layer's pre-activations
from all moving below zero together, and it is unchanged when all incoming weights of a layer shift together
(arxiv:1607.06450, l.273). It computes the same function in training and evaluation and keeps no running statistics,
so a weight average (EMA, SWA) needs no extra pass.

## Formulation
For one example with pre-activations z = Wx + c of a layer of d units: h = SiLU(g ⊙ (z − μ) / sqrt(σ² + ε) + b), with
μ and σ² the mean and variance of z over the d units, g and b the learned gain and shift, ε = 1e-5 (PyTorch's
default). In this project `model.norm: layer` puts it in every hidden block, Linear, LayerNorm, activation, [dropout]
(`src/higgs/model.py`, Block); the gains and shifts sit in AdamW's parameter group without weight decay, with the
biases (`make_optimizer`).

## Reported effects
| comparison | reported effect | setting | source |
|---|---|---|---|
| layer normalization with weight decay, against plasticity loss | "highly effective" | Adam, continual-learning benchmarks, figures only | arxiv:2402.18762, l.750 |
| MLP with LayerNorm against plain ReLU MLP | accuracy 0.9313 against 0.9250 | MiniBooNE, one split | arxiv:1706.02515, l.7636 |
| unnormalized ReLU network with MSRA initialization against LayerNorm | the unnormalized network ranked above (average rank differences −0.240 and −0.198) | 121 UCI data sets, accuracy | arxiv:1706.02515, `tab:uci` l.1039-1045, definitions l.940-941 |
| online normalization | dead units still accumulated | continual MNIST | arxiv:2306.13812, l.581, l.635 |

None of these is a 10M-row tabular task or reports AUC; none reports a collapse of training to a constant output.

## Implementation notes
- LayerNorm centres a layer, not each unit, so single units can still die.
- Cost on this machine (MPS, 5x512, batch 1024): wall time per 40-epoch run +26-31% against an arm of the same code
  without it (1,816-1,957 s against 1,426-1,488 s; I003 rigor review of 2026-12-16); 5,120 more parameters
  (1,071,105 against 1,065,985).
- The weight EMAs need nothing extra (no running statistics); with BatchNorm they do (technique
  `batchnorm-between-the-linear-map-and-the-activation-of-each`).

## Our results
Setting of every result below: HIGGS, paper protocol (training rows [0, 10M), the 500k validation rows), SiLU MLP,
AdamW, batch 1024, cosine over 40 epochs, seeds 1-3, validation only, against the existing runs of the same
configuration without the norm (same seeds, initialization of the linear layers and order of the training rows;
valid by E023's rule 1). Numbers from `analysis/i003_screen_readout.py` (final weights, whole run history) and the
I003 rigor review of 2026-12-16. A seed fails if its val AUC falls below 0.6 after epoch 1, a 2,000-step running
training BCE reaches 0.68, or its `auc_fall_max` (the largest fall of the val AUC between two epochs) reaches 0.05.
- E024, 5x512 at lr 4e-3 (runs `i003-dropout01-ln/e195d658fc`, `i003-wd4e-2-ln/e70557712c`,
  `i003-wd2e-2-ln/489c1e4dce`, seeds 1-3). With dropout 0.1 and weight decay 1e-4: 0 of 3 seeds fail, auc_fall_max at
  most 0.0002, final val AUC 0.87888, 0.87822, 0.87946, where all 3 control seeds (E015) collapsed to a constant
  output and never recovered (auc_fall_max 0.3121-0.3433). With weight decay 4e-2: 0 of 3 fail, auc_fall_max 0.0044,
  0.0012 and 0.0057, final val AUC 0.88387, 0.88129, 0.87969 (seeds 1-3), where all 3 control seeds (E020) collapsed and recovered
  (0.0215, 0.3318, 0.3709; final 0.87354, 0.87453, 0.87286). Pooled over both settings, 0 of 6 failures against 6 of
  6: Fisher one-sided p = 0.0011. With weight decay 2e-2 (no collapse in the controls, E014): final val AUC 0.88460,
  0.88433, 0.88362 (mean 0.88418) against 0.88369, 0.88415, 0.88340; paired by seed +0.0004, 95% CI −0.0006 to
  +0.0015, so no detectable change. Supported by its pre-registered rule.
- E027, 8x512 at lr 2e-3 and weight decay 1e-4 with identity shortcuts around hidden layers 2-8: 0 of 3 seeds fail,
  auc_fall_max 0.0012-0.0015, where 3 of 3 control seeds collapsed (E008 s1-2, E023's seed 3; 0.3109-0.3602).
  LayerNorm and the shortcuts changed together, so the result cannot be attributed to either. Final val AUC mean
  0.86192, below the 5x512 network at the same learning rate (E006: 0.86403, 0.86494).
- No unit dies by I003's criterion in E024 (largest input to the SiLU below −10), but under weight decay many
  LayerNorm gains go to near 0 (absolute value below 1e-3): 20-45% of hidden layer 1 and 71-84% of layer 5 at weight
  decay 2e-2 and 4e-2, and 17-26% of layer 5 with dropout at 1e-4; in E027 at most 1% in any layer. Whether this
  costs accuracy is not measured (`analysis/i003_screen_diagnosis.py` section 7; E024, Results). Unlike BatchNorm,
  E024's val AUC shows no late decline at these beds (best epochs 38-40).
- Status `helps` against the collapse to a constant output of I003, in these settings. That it works by re-centring
  the pre-activations is consistent with I003's diagnosis but not measured: the arms ran without step-level
  diagnostics. BatchNorm (E025) passed the same rule with a higher val AUC and was chosen for I003's final model.

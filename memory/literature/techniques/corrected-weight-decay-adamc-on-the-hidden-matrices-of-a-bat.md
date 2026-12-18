---
type: technique
id: corrected-weight-decay-adamc-on-the-hidden-matrices-of-a-bat
title: Corrected weight decay (AdamC) on the hidden matrices of a BatchNorm MLP
tags: [weight-decay, adamw, adamc, batchnorm, lr-schedule, memorization]
sources: ['arxiv:2506.02285', 'arxiv:2305.17212']
status: hurts
evidence: [E039-i006-screen-corrected-decay-adamc-on-the, E035-i006-screen-control-batchnorm-mlp-weight]
updated: '2026-12-18'
---

## What it is
AdamC scales the decoupled weight decay of the layers that a normalization layer follows by the current learning
rate over its peak, and leaves the other layers' decay as it is (arxiv:2506.02285, Sec. "Correcting Weight Decay",
l.366-372, Alg. `alg:corrected`). Under AdamW the norm of such a scale-invariant weight settles where decay and updates
balance, and the angle it turns per step settles near sqrt(2 eta lambda (1 - beta1)/(1 + beta1)) (arxiv:2305.17212,
Table `tab:equilibrium_summary`); with the decay scaled by the learning rate, the steady state of the gradient-to-weight
ratio no longer depends on the scheduled learning rate (arxiv:2506.02285, l.366-372), so the angle falls with the
learning rate itself instead of with its square root.

## Formulation
- arxiv:2506.02285, l.366-372: decay lambda_hat_t = lambda gamma_t / gamma_max on the normalized layers, gamma_t the
  scheduled learning rate; per step those layers shrink by (gamma_t^2 / gamma_max) lambda x, the others by gamma_t
  lambda x (Alg. `alg:corrected`).
- Here: `optim.weight_decay_hidden: 2e-2` with `optim.weight_decay_schedule: corrected` sets the AdamW `weight_decay`
  of the five hidden matrices (each followed by BatchNorm) to 2e-2 x lr_t / 4e-3 at every step;
  `optim.weight_decay_output: 2e-2` stays constant; biases and BatchNorm parameters have no decay
  (`src/higgs/train.py`, `weight_decay_split`, `corrected_weight_decay`).

## Reported effects
| comparison | reported effect | setting | source |
|---|---|---|---|
| AdamC against AdamW, every linear layer but the output layer treated as normalized | "notably lower loss values"; the rise of the gradient norm in the second half of training "largely" removed; weight norms "far more stable" (curves only, no numbers in the text) | LLM pre-training, one run implied | arxiv:2506.02285, Sec. "Experimental Validation", l.390-392, Fig. `fig:llm` |
| SGDC against SGD with momentum | "the rapid increase at the end of training is eliminated, but the slow increase over time remains" (gradient norm; test accuracy curves, no number in the text) | ResNet-50 on ImageNet, cosine, mean of five seeds | arxiv:2506.02285, l.404, Fig. `fig:imagenet` |
| where the correction matters | many test problems do not show the phenomenon, "either because they lack normalized layers, have too short training durations, or suffer from significant overfitting" | stated | arxiv:2506.02285, l.376 |

## Implementation notes
- AdamW only; without the three keys the optimizer's parameter groups and every run id are as before
  (`tests/test_weight_decay_groups.py`). E039 logs the hidden group's decay at every record (2e-2 x lr_t / 4e-3; 5e-5
  at the last step, lr 1e-5) and its `weight_decay_groups` event names `blocks.0-4` as hidden and `out.weight` as
  output.
- The correction stops the hidden norms shrinking once the learning rate falls: in E039 layer 3 stays at 158.6-162.5
  from epoch 10 to epoch 40 (control: 148.8 to 63.2), so the angle per update falls with the learning rate alone.

## Our results
Setting: HIGGS, paper protocol (training rows [0, 10M), the 500k validation rows), a 5x512 SiLU MLP with BatchNorm
before each SiLU, AdamW lr 4e-3, batch 1024, cosine over 40 epochs with one warm-up epoch, base decay 2e-2 (not
retuned for the correction), seeds 1-3; I006's screen (queue q014), registered readout
`analysis/i006_screen_readout.py`, diagnosis `analysis/i006_screen_diagnosis.py`; validation only.

- E039 against the control E035 (2e-2 constant on all six matrices), same seeds: `auc_ema1_drop` at epoch 40 0.01195 ±
  0.00063 against 0.00932 ± 0.00045 (+0.00263, 95% interval +0.00133 to +0.00393, Welch p 0.006); kept 1-epoch EMA val
  AUC 0.89554 ± 0.00012 against 0.89668 ± 0.00012 (−0.00113, interval −0.00140 to −0.00087, p 0.0003); best live
  weights −0.00100 (p 0.003). Refuted on both clauses of its rule, in every seed.
- The onset came earlier: the EMA-1 peaks at epochs 22-23 against 26-27 (learning rate 0.428 of its peak against
  0.276), and the extra decline is in the live weights (0.00610 against 0.00316 from the EMA-1 peak epoch to epoch
  40). The training BCE falls faster from epoch 13 on, and the fixed-weight gap (validation BCE minus the BCE of
  500,000 training rows, evaluation mode) ends at +0.0972 against +0.0829.
- Read with the screen's other arms (I006, Diagnosis), the hidden layers' decay moves the onset of the late
  memorization; keeping the hidden norms large brought it forward.

Status `hurts` for this setting: 40 epochs, three seeds, the base decay not retuned; not tested at 120 epochs. The
paper names significant overfitting as a reason a problem may not show the phenomenon it corrects (l.376); this
network memorizes late in its schedule (I006).

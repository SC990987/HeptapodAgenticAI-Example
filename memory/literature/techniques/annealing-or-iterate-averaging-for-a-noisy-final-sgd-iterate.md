---
type: technique
id: annealing-or-iterate-averaging-for-a-noisy-final-sgd-iterate
title: Annealing or iterate averaging for a noisy final SGD iterate
tags: [learning-rate-schedule, annealing, weight-averaging, swa, ema, sgd-noise]
sources: ['arxiv:2405.18392', 'arxiv:2310.07831', 'arxiv:1711.00489', 'arxiv:1704.04289',
  'arxiv:1803.05407', 'arxiv:2411.18704', 'arxiv:1610.03774', 'arxiv:1708.02182',
  'arxiv:1402.4735']
status: helps
evidence: [E002-train-the-paper-protocol-dn-to-the-publi]
updated: '2026-12-11'
---

## What it is
Two published ways to avoid reporting a noisy final SGD iterate when training ends at a large effective step
lr/(1−m):

- **Anneal.** Bring the step, or the noise scale, to near zero by the end of the budget. Options: continue a decaying
  schedule, add an explicit cooldown, decay linearly to zero, or grow the batch.
- **Average.** Report a running average of iterates taken at the current step: SWA, an EMA of the weights, a tail
  average, or ASGD started at a trigger.

Both target the same quantity, the stationary scatter of the iterates. Its covariance scales with the learning rate
over the damping and the batch size (arxiv:1704.04289, Sec. Stochastic Gradient with Momentum), and the noise scale
grows with lr/(1−m) and N/B (arxiv:1711.00489, Eq. `eqn:noise_scale`).

## Formulation
- Noise scale: $g = \frac{\epsilon}{1-m}(\frac{N}{B} - 1) \approx \frac{\epsilon N}{B(1-m)}$ (arxiv:1711.00489, Sec. The
  effective learning rate and the accumulation variable).
- Stationary covariance with momentum: $\Sigma A + A \Sigma = \frac{\epsilon}{\mu S} BB^\top$, where $\mu$ is the
  damping $1-m$ (arxiv:1704.04289, Sec. Stochastic Gradient with Momentum).
- Linear decay to zero: $\eta_{t} \propto 1-\frac{t}{T}$ (arxiv:2310.07831, Eq. `eq:lindec`); constant learning rate
  plus a cooldown to zero (arxiv:2405.18392, Eqs. `eq:wsd`, `eq:sqrt`).
- SWA running average every $c$ iterations (arxiv:1803.05407, Algorithm `alg:SWA`); EMA
  $\tilde x_{t+1} = \alpha \tilde x_t + (1-\alpha) x_{t+1}$ (arxiv:2411.18704, Introduction l.809); tail average
  $\bar w = \frac{1}{n-s}\sum_{t=s+1}^n w_t$ (arxiv:1610.03774); ASGD average from a trigger $T$, started by a
  non-monotone validation criterion (arxiv:1708.02182, Sec. Optimization).

## Reported effects
| comparison | reported effect | setting | source |
|---|---|---|---|
| cooldown vs SWA at a constant LR | SWA "does not reach the loss values of explicit cooldowns" | LLM pre-training, AdamW | arxiv:2405.18392, Sec. Do We Even Need to Cooldown? |
| constant ("Flat") vs linear decay | test error 8.04 ± .13 vs 4.35 ± .05 % on CIFAR-10; 20.95 ± .006 vs 20.94 ± .006 on DLRM | 10 problems, tuned lr per schedule, SGD or Adam | arxiv:2310.07831, Table `tab:classical` |
| SWA at a fixed lr vs its iterates | 81.7 vs about 65 % test accuracy | WRN-28-10, CIFAR-100, one run | arxiv:1803.05407, Sec. DNN Training with a Fixed Learning Rate |
| EMA vs cosine-annealed SGD | 81.07 ± 0.12 → 82.72 ± 0.16 % (SWA 82.71 ± 0.19), mean ± sd of 3 runs; EMA early-stopped at epochs 123–131 of 200 on a held-out split, BN statistics recomputed | WRN-28-10, CIFAR-100 | arxiv:2411.18704, Tables `tab:generalization_results` and `tab:wrn_c100_fulltrain` |
| NT-ASGD vs halving the lr at the same trigger | PTB val / test perplexity 60.0 / 57.3 vs 66.3 / 63.7 (the 60.0 / 57.3 includes an averaged fine-tuning run; 60.7 / 58.8 without it) | AWD-LSTM | arxiv:1708.02182, Table `table:ablation-ptb`, Sec. Model Ablation Analysis |
| decaying lr vs growing batch | "These results suggest that it is the noise scale which is relevant, not the learning rate" | WRN, CIFAR-10 | arxiv:1711.00489, Sec. Simulated annealing in a wide ResNet |
| tail average vs final iterate | final iterate misses the minimax variance rate; tail averaging reaches it | strongly convex least squares (proof) | arxiv:1610.03774, Sec. This Paper's Contributions |

What the comparisons have in common:
- Where both were compared, annealing to near zero beat averaging at a fixed step (arxiv:2405.18392).
- Averaging recovers part of the gain at almost no compute. It works best at an intermediate step
  (arxiv:1803.05407, Sec. Effect of the Learning Rate Schedule) or before the decay ends (arxiv:2411.18704).
- The size of the annealing gain depends on the problem: it was large on vision and language problems and absent
  on DLRM (arxiv:2310.07831).
- None of the evidence is on a tanh MLP or on tabular physics data.

## Implementation notes
- The HIGGS MLP has no batch norm, so SWA and an EMA need no extra pass for normalization statistics
  (arxiv:1803.05407, Sec. SWA Algorithm; arxiv:2411.18704, Sec. Batch Norm Statistics and EMA decay).
- An EMA with a window of k epochs at 100,000 updates per epoch uses $\alpha = 1 - 1/(k \cdot 10^5)$; updating it
  every 16 steps made no difference in arxiv:2411.18704 (Sec. Training with EMA).
- The Baldi et al. schedule anneals by itself after epoch 200. The effective step falls from 0.092 at epoch 200 to
  0.034 at 250, 0.012 at 300 and 0.0017 at 400 (I001, Diagnosis), and the learning rate reaches its 1e-6 floor near
  epoch 541 (arxiv:1402.4735 card, Methods). The published deep networks trained about 1000 epochs (arxiv:1402.4735
  card, Ambiguities 2, README l.10), so they were annealed.
- Growing the batch also changes the number of updates per epoch, and with it the per-step learning-rate decay of
  that schedule (arxiv:1711.00489 card, Ambiguities).

## Our results
- I001 (Diagnosis): averaging the best and final checkpoints of the two 200-epoch runs gave val AUC +0.0020 and
  +0.0025 over the better endpoint. The best checkpoint was selected on the same validation set. This is a probe,
  not a test of the technique, so the status stays `untested`.
- E002 (2026-12-11; I001; run:baldi2014-dn-all-published/21642f2c1e-s1 and -s2, validation only, 2 seeds):
  annealing helps. Continuing the same seeds from epoch 200 through the protocol's own anneal (effective step
  0.092 to its 1e-4 floor at epoch 541) to the authors' 2014 stop at epochs 893 / 885 raised val AUC by +0.0176 /
  +0.0189 (paired DeLong z 76 / 79; mean 0.8650 → 0.8832). Half the gain came by epochs 270 / 265, 99% by about
  epoch 550; the ~350 epochs at the floor added +0.0002.
- E002, averaging: a 1-epoch weight EMA was +0.0062 / +0.0070 above the live weights at epochs 201-205 (step
  0.086-0.092), about a third of the anneal's gain; the gap fell as the step annealed and stayed flat at
  +0.00005 at the floor, and at the stop the 1-, 5- and 20-epoch EMAs add +0.00004-0.00005. On this tanh MLP,
  annealing (+0.018) beat averaging at the start of the anneal (+0.006-0.007), as in arxiv:2405.18392's
  comparison; once annealed, averaging adds nothing. No constant-step or cooldown arm was run, so whether the
  extra epochs also contributed is not separated (rigor review 2026-12-11).

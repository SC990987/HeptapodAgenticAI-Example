---
type: technique
id: annealing-or-iterate-averaging-for-a-noisy-final-sgd-iterate
title: Annealing or iterate averaging for a noisy final SGD iterate
tags: [learning-rate-schedule, annealing, weight-averaging, swa, ema, sgd-noise]
sources: ['arxiv:2405.18392', 'arxiv:2310.07831', 'arxiv:1711.00489', 'arxiv:1704.04289',
  'arxiv:1803.05407', 'arxiv:2411.18704', 'arxiv:1610.03774', 'arxiv:1708.02182',
  'arxiv:1402.4735']
status: helps
evidence: [E002-train-the-paper-protocol-dn-to-the-publi, E003-final-model-paper-protocol-dn-trained-to]
updated: '2026-12-12'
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
  $\bar w = \frac{1}{n-s}\sum_{t=s+1}^n w_t$ (arxiv:1610.03774, Sec. Stochastic Gradient Descent: Mini-Batching and
  Iterate Averaging); ASGD average from a trigger $T$, started by a
  non-monotone validation criterion (arxiv:1708.02182, Sec. Optimization).

## Reported effects
| comparison | reported effect | setting | source |
|---|---|---|---|
| cooldown vs SWA at a constant LR | SWA "does not reach the loss values of explicit cooldowns" | LLM pre-training, AdamW | arxiv:2405.18392, Sec. Do We Even Need to Cooldown? |
| "Flat" vs linear decay ("Flat" is not defined next to the table; read as a constant learning rate after the standard warm-up, the card's inference) | test error 8.04 ± .13 vs 4.35 ± .05 % on CIFAR-10 (10 seeds); 20.95 ± .006 vs 20.94 ± .006 on DLRM (5 seeds; both bold, i.e. tied; the metric's direction is unclear); mean ± s.e.m. | 10 problems, tuned lr per schedule, SGD or Adam, a warm-up for every non-adaptive schedule | arxiv:2310.07831, Table `tab:classical`, Sec. Experiments; card, Ambiguities |
| SWA at a fixed lr vs its iterates | 81.7 vs about 65 % test accuracy | WRN-28-10, CIFAR-100, one run | arxiv:1803.05407, Sec. DNN Training with a Fixed Learning Rate |
| EMA vs the final iterate of cosine-annealed SGD | All on the full training set, test accuracy, mean ± sd of 3 runs: SGD final iterate (epoch 200) 81.07 ± 0.12 %; EMA at its best-accuracy epoch (123–131 of 200, tuned on an 80/20 split of the training data): decay 0.998 with BN statistics recomputed once 82.72 ± 0.16 (82.73 ± 0.16 in `tab:wrn_c100_fulltrain`), the per-run best decay (0.984–0.992) without BN recomputation 81.88 ± 0.09; SWA 82.71 ± 0.19 | WRN-28-10, CIFAR-100 | arxiv:2411.18704, Tables `tab:generalization_results` and `tab:wrn_c100_fulltrain`, App. `app:extended_results`, Sec. Experimental Setup |
| NT-ASGD vs "SGD with learning rate reduced by 2 using the same nonmonotonic fashion" | PTB val / test perplexity 60.0 / 57.3 vs 66.3 / 63.7 (the 60.0 / 57.3 includes an averaged fine-tuning run; 60.7 / 58.8 without it) | AWD-LSTM | arxiv:1708.02182, Table `table:ablation-ptb`, Sec. Model Ablation Analysis |
| decaying lr vs growing batch | "These results suggest that it is the noise scale which is relevant, not the learning rate" | WRN, CIFAR-10 | arxiv:1711.00489, Sec. Simulated annealing in a wide ResNet |
| tail average vs final iterate | the final iterate misses the minimax variance rate; tail averaging reaches it up to constants ("near-minimax rates (up to constants)") | strongly convex least squares, constant step size (proof) | arxiv:1610.03774, Sec. This Paper's Contributions |

What the comparisons show, and where they disagree:
- Which is better depends on the setting. In LLM pre-training with AdamW, a cooldown beat SWA at a constant
  learning rate (arxiv:2405.18392, Sec. Do We Even Need to Cooldown?). In image classification and LSTM language
  modelling, averaging matched or beat the annealed baseline. SWA at a constant learning rate over the last ≈25% of
  the budget beat conventionally annealed SGD in the same budget ("In all conducted experiments SWA substantially
  outperforms SGD in one budget"; WRN-28-10 on CIFAR-100, 81.46 ± 0.23 vs 80.82 ± 0.23 %; arxiv:1803.05407, Sec.
  CIFAR Datasets, Table `table:main_experiments`). An early-stopped EMA beat the final iterate of cosine-annealed
  SGD (arxiv:2411.18704, row above), and NT-ASGD beat the lr-reduction variant (arxiv:1708.02182, row above).
- How much averaging recovers differs too: part of the cooldown's gain in arxiv:2405.18392 ("While it does not
  match the cooldown, it reduces the gap", Sec. Do We Even Need to Cooldown?, subsection Stochastic Weight
  Averaging), all of it or more in the papers above. For SWA's constant learning rate, an intermediate value
  "usually gave us the best results" (arxiv:1803.05407, Sec. Effect of the Learning Rate Schedule; one network,
  PreResNet-164 on CIFAR-100). With cosine annealing, "early stopping for EMA was always at <3/4 of the epochs
  budget" (arxiv:2411.18704, Sec. Implicit Regularization with SGD Noise and Learning Rate Schedule), although in
  its per-run tables single best-accuracy EMA runs stopped as late as epoch 162 of 200 (App.
  `app:extended_results`).
- The size of the annealing gain depends on the problem. In arxiv:2310.07831 (Table `tab:classical`, mean ±
  s.e.m.) "Flat" was much worse than linear decay on the image-classification, detection and language problems,
  not significantly different on MRI (9.00 ± .04 vs 8.88 ± .02 100·(1−SSIM), both bold), and tied on DLRM.
- None of the evidence is on a tanh MLP or on tabular physics data.

## Implementation notes
- A network without batch norm needs no extra pass for normalization statistics after SWA or an EMA; with batch
  norm, recompute them (arxiv:1803.05407, Sec. SWA Algorithm; arxiv:2411.18704, Sec. Batch Norm Statistics and EMA
  decay).
- An EMA with a window of about k epochs at n updates per epoch uses $\alpha = 1 - 1/(k \cdot n)$ per update (the
  standard reading of an EMA's window, not taken from these papers). Updated every T steps instead, it needs
  $\alpha' = \alpha^T$, about $1 - T/(k \cdot n)$, to keep the same effective decay (arxiv:2411.18704, App. Detailed
  experimental setup, Table `tab:ema_decay`: 0.998 at T = 16 matches 0.999875 at T = 1). The paper updated its EMAs
  every T = 16 steps and reports "We set T=16 by default and find no difference to T=1 in the results" (Sec.
  Training with EMA); it does not say whether that comparison kept the effective decay.

Details of the origin project (HIGGS, Baldi et al. DN; I001):
- The HIGGS MLP has no batch norm; at batch 100 an epoch is n = 100,000 updates.
- The Baldi et al. schedule anneals by itself after epoch 200. The effective step falls from 0.092 at epoch 200 to
  0.034 at 250, 0.012 at 300 and 0.0017 at 400 (I001, Diagnosis), and the learning rate reaches its 1e-6 floor near
  epoch 541 (arxiv:1402.4735 card, Methods). The published deep networks trained about 1000 epochs (arxiv:1402.4735
  card, Ambiguities 2, README l.10), so they were annealed.
- Growing the batch also changes the number of updates per epoch, and with it the per-step learning-rate decay of
  that schedule (arxiv:1711.00489 card, Ambiguities).

## Our results
Setting of every result below: HIGGS, the Baldi et al. 4×300 tanh MLP, SGD with momentum at batch 100 and the
paper's per-step lr decay; validation data, single networks, two seeds (E002) and then five (E003). The status
`helps` holds for this setting only. The falling step and the extra epochs are confounded, because no constant-step
or cooldown run exists. Only the EMA readings are free of that confound: they compare weights at the same epoch and
step.

- I001 (Diagnosis): averaging the best and final checkpoints of the two 200-epoch runs gave val AUC +0.0020 and
  +0.0025 over the better endpoint. The best checkpoint was selected on the same validation set. This was a probe,
  not a test of the technique; the status was `untested` until E002.
- E002 (2026-12-11; I001; run:baldi2014-dn-all-published/21642f2c1e-s1 and -s2, validation only, 2 seeds):
  annealing helps. Continuing the same seeds from epoch 200 through the protocol's own anneal (effective step
  0.092 to its 1e-4 floor at epoch 541) to the authors' 2014 stop at epochs 893 / 885 raised val AUC by +0.0176 /
  +0.0189 (paired DeLong z 76 / 79; mean 0.8650 → 0.8832). Half the gain came by epochs 270 / 265, 99% by about
  epoch 550; the ~350 epochs at the floor added +0.0002.
- E002, averaging: a 1-epoch weight EMA was +0.0062 / +0.0070 above the live weights at epochs 201-205 (step
  0.086-0.092), about a third of the anneal's gain; the gap fell as the step annealed and stayed flat at
  +0.00005 at the floor, and at the stop the 1-, 5- and 20-epoch EMAs add +0.00004-0.00005. On this tanh MLP,
  annealing (+0.018) beat averaging at the start of the anneal (+0.006-0.007), as in arxiv:2405.18392's
  comparison; once annealed, averaging adds almost nothing. This is not an equal-budget comparison: no SWA or EMA
  run at a constant step from epoch 200 exists, and in image classification and LSTM language modelling averaging
  matched or beat annealing (above). No constant-step or cooldown arm was run, so whether the
  extra epochs also contributed is not separated (rigor review 2026-12-11).
- E003 (2026-12-12; I001 final model; five seeds, seeds 3-5 new): the same anneal raised val AUC by +0.0177 ±
  0.0014 over each seed's epoch-200 weights (paired t 27.7, df 4, p = 1.0e-5; every seed +0.0153 to +0.0189), half
  of it by epochs 265-283 and 99% by 537-580. A 1-epoch EMA was +0.0062 to +0.0075 above the live weights at epochs
  201-205, 35-47% of each seed's eventual gain, and +0.00005 to +0.00007 at the floor; at the stop the 20-epoch EMA
  added +0.00006 to +0.00008 for seeds 3-5 (paired DeLong z 4.7-5.6) (`analysis/e003_curves.py`, section 3; `analysis/e003_val_slices.py`, section 8). The
  annealed single networks reproduce Table 1's DN/complete on test (pre-registered: 0.8836 ± 0.0019 against 0.885 ± 0.002, Welch
  p = 0.29). Status stays `helps`, in this setting; the step's fall and the extra epochs remain confounded.
- Two-checkpoint weight averages, five seeds (2026-12-12; `analysis/consolidation_probe.py` and
  `analysis/consolidation_probe_posthoc.py`): at epoch 200, +0.0009 to +0.0025 val AUC over the val-selected
  checkpoint; at the stop, at most +0.00003 over the better of two snapshots 9-19 epochs apart. Averaging helps
  while the step is large and adds at most +0.00003 once the schedule has annealed.

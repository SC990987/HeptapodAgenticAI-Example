---
type: paper
id: arxiv:2411.18704
title: 'Exponential Moving Average of Weights in Deep Learning: Dynamics and Benefits'
authors: [Daniel Morales-Brotons, Thijs Vogels, Hadrien Hendrikx]
year: 2024
venue: Transactions on Machine Learning Research 2024
doi: null
url: https://arxiv.org/abs/2411.18704v1
code: null
datasets: []
tags: [weight-averaging, ema, optimization, sgd-noise]
relevance: high
status: read
ingested: '2026-12-10'
version: v1
categories: [cs.LG]
source_sha256: 7010217982c6d511c7e052b68f6da53cd54d6a36449efc8a73d21c72bed09a32
---

## TL;DR

> Abstract (verbatim): Weight averaging of Stochastic Gradient Descent (SGD) iterates is a popular method for training deep learning models. While it is often used as part of complex training pipelines to improve generalization or serve as a `teacher' model, weight averaging lacks proper evaluation on its own. In this work, we present a systematic study of the Exponential Moving Average (EMA) of weights. We first explore the training dynamics of EMA, give guidelines for hyperparameter tuning, and highlight its good early performance, partly explaining its success as a teacher. We also observe that EMA requires less learning rate decay compared to SGD since averaging naturally reduces noise, introducing a form of implicit regularization. Through extensive experiments, we show that EMA solutions differ from last-iterate solutions. EMA models not only generalize better but also exhibit improved i) robustness to noisy labels, ii) prediction consistency, iii) calibration and iv) transfer learning. Therefore, we suggest that an EMA of weights is a simple yet effective plug-in to improve the performance of deep learning models.

Systematic study of an exponential moving average (EMA) of momentum-SGD weights kept outside the training loop.
The EMA beats the last iterate at every point of training on CIFAR and Tiny-ImageNet (+0.4 to +1.9 points of
accuracy at the best epoch, similar to SWA), and it reaches good solutions without decaying the learning rate to
nearly zero. For I001 it is the online, nearly free version of averaging: it can run alongside any continuation of
the paper's schedule and be read at every validation pass.

## Claims
- **Definition.** "$\xema_0 = \xx_0$, and $\xema_{t+1} = \alpha \, \xema_t + (1-\alpha) \,\xx_{t+1}$" over the SGD
  trajectory, studied "outside of the training loop, such that they have no effect on the underlying SGD trajectory"
  (Introduction, source.tex l.807-811). *Definition*.
- **Averaging replaces the last phase of decay.** "While last-iterate SGD requires decaying the learning rate to nearly
  0 for convergence, averaging reduces noise and yields good solutions under reasonably high learning rates"
  (Introduction, l.817); "Averaging during training is an alternative way of to reduce noise in SGD iterates and reach
  a good solution without too much learning rate decay." (Sec. Implicit Regularization with SGD Noise and Learning
  Rate Schedule). *Shown* on image benchmarks.
- **The last phase of SGD is "mostly wasteful".** "In our experiments with cosine annealing, early stopping for EMA was
  always at <3/4 of the epochs budget [...] This suggests that the last phase of SGD training is mostly wasteful, as
  the iterates are already around a good solution that cannot be accessed (without averaging) because of stochastic
  noise." (same section). *Shown* for their budgets; the interpretation is the authors'.
- **EMA beats the baseline; SWA is similar.** "EMA performs consistently better than the baseline. We also perform and
  report SWA experiments, which bring a generalization improvement approximately similar to EMA, with no weight
  averaging method performing clearly better." (Sec. Results, Generalization; Table `tab:generalization_results`).
  *Shown*.
- **Cost.** "The overhead of using an EMA of weights outside of the training loop is generally very low, as it only
  requires keeping a running average of parameters"; updating every T = 16 steps showed "no difference to T=1"
  (Sec. Training with EMA). *Stated*.
- **Batch norm limits the window; models without BN avoid it.** "model parameters tolerate larger averaging window
  sizes than BN statistics"; "Models that do not use BN (e.g., VGG-16, Transformer models) naturally avoid this
  problem." (Sec. Batch Norm Statistics and EMA decay). Our tanh MLP has no BN.
- **Recomputing BN statistics recovers an EMA that averaged statistics break.** The paper's EMA keeps "a moving average
  of the BN statistics of the student" (EMAN, arxiv:2101.08482); with it "the EMA model can *diverge* when a very slow
  decay (*i.e.*, large α) is used. Interestingly, if we recompute the BN stats of that same EMA model (once after every
  epoch) we recover full performance, indicating that it is BN that breaks an EMA model as we increase the size of the
  averaging window." and "We also observe that recomputing BN stats always improves generalization." (Sec. Batch Norm
  Statistics and EMA decay, source.tex l.950-953; Fig. `fig:ema_bn_vs_not`). Added 2026-12-17 from the paper's text
  (I005, step 2).
- **Label noise: EMA at a high learning rate resists memorization** (Sec. "Label Noise", l.1043-1117). On CIFAR-10N
  and CIFAR-100N, "two datasets with human annotator label noise of approximately 40\%" (l.1043), with a ResNet-34,
  an EMA of momentum-SGD weights reached 86.71 +- 0.17 / 65.15 +- 0.20 test accuracy (Table `tab:noisy_c100`, l.1089;
  "EMA (acc.)" is the EMA at its best epoch). The table's 77.69 +- 1.55 / 55.50 +- 0.66 for "CE (standard)" (l.1099)
  is not the paper's own run: "all other results are from~\citet{wei2022learning}" (caption, l.1104). The paper's own
  SGD baseline on CIFAR-100N reached 55.47 +- 0.35 after 200 epochs, against 65.15 +- 0.2 for the EMA at its best
  accuracy with batch-norm statistics recomputed, stopped at epochs 91, 82 and 85, the same epochs as its best-accuracy
  stops when trained on 80% with a 20% hold-out (appendix tables "ResNet-34 on CIFAR-100-N (40\% noisy labels) results
  for 3 runs", captions l.1656 and l.1676, rows l.1667, l.1682, l.1688; corrected 2026-12-14, the card had paired
  65.15 with the leaderboard's cross-entropy row). The EMA
  "peaks at $65.15\%$ accuracy at epoch 100, with a learning rate around $0.4$, and then decays until it plateaus at
  $55.5\%$ at the end of training" (l.1111); "Memorization in the EMA occurs as the learning rate is decayed, and not
  due to continued training" (l.1111). *Shown* (Fig. `fig:label_noise_acc`, 3 runs).
- **Less memorized noise at equal clean fit** (Appendix "Memorization of noisy labels", l.1804): "when EMA reaches
  $90\%$ clean accuracy at epoch $99$, it has memorized $28.8\%$ of the noisy labels, while for the SGD model, in epoch
  $142$, the noisy accuracy was of $68.2\%$." *Shown*.
- **Constant lr after the best epoch avoids the decline** (Appendix "Continued training at constant Learning Rate",
  l.1814-1830; figure caption l.1824): "Overfitting is due to learning rate decay, not continued training."
  *Shown* for ResNet-18 on CIFAR-100 with 40% noise.

## Methods and algorithms
Keep several EMAs with different decays $\alpha$ (5 in the experiments, $\alpha \in [0.9, 0.9999]$ typical), train with
cosine-annealed momentum SGD, and select the EMA and the early-stopping epoch on validation data (Sec. Training with
EMA; Sec. Batch Norm Statistics and EMA decay).

## Mathematical formulations
$\xema_{t+1} = \alpha \, \xema_t + (1-\alpha)\,\xx_{t+1}$ (Introduction, l.809); an averaging window of roughly
$1/(1-\alpha)$ updates (standard reading of an EMA; not stated in the text read). Sampled every T steps, the decay
must be raised to the power T to keep the same window: "to keep the same effective decay rate, the decay of the EMA
sequence has to be updated as $\alpha' = \alpha^T$" (App. Detailed experimental setup; Table `tab:ema_decay`: 0.998
at T = 16 is 0.999875 at T = 1; also Sec. Experimental Setup).

## Architecture
ResNet-18, VGG-16, WRN-28-10 on CIFAR-10/100 and Tiny-ImageNet (Sec. Experimental Setup).

## Training protocol and hyperparameters
| item | value | status |
|---|---|---|
| baseline | momentum SGD with cosine annealing; EMA early-stopped on validation (best accuracy or lowest loss) (Sec. Training with EMA; Sec. Results) | stated |
| EMA update period | every T = 16 steps (Sec. Training with EMA) | stated |
| EMA decays | five decays kept at once; $\alpha$ = 0.998 dominated in Fig. `fig:ema_example1` (Sec. Implicit Regularization) | stated |
| BN statistics | moving average of the student's BN statistics; recomputed once for Table `tab:generalization_results` (caption) | stated |
| runs | "All results are the mean of 3 runs" (Fig. `fig:test` caption) | stated for that figure |

## Published results
Table `tab:generalization_results` (test accuracy %, mean ± sd): CIFAR-100 ResNet-18 baseline 77.63 ± 0.14, EMA
(acc.) 78.55 ± 0.28, SWA 78.69 ± 0.25; VGG-16 72.82 ± 0.17, 73.64 ± 0.13, SWA 73.28 ± 0.19; WRN-28-10 81.07 ± 0.12,
82.72 ± 0.16, SWA 82.71 ± 0.19; CIFAR-10 ResNet-18 95.25 ± 0.11, 95.62 ± 0.11, SWA 95.75 ± 0.13; Tiny-ImageNet
ResNet-18 66.03 ± 0.26, 67.97 ± 0.14, SWA 68.11 ± 0.2. Not on this project's task.
- In that table "EMA models' BN statistics are recomputed once" (caption), and the baseline is the final iterate of
  the cosine schedule. It "is the subsequent training with 100% of data" (App. `app:extended_results`, l.1373). WRN-28-10 on CIFAR-100, full training set (Table `tab:wrn_c100_fulltrain`): SGD 81.07 ± 0.12
  at epochs [200, 200, 200]; EMA (acc.) at epochs [126, 131, 123], 81.88 ± 0.09 without BN recomputation (EMA decays
  [0.984, 0.992, 0.992]) and 82.73 ± 0.16 with it (decay 0.998: "we report the EMA with the largest decay (α = 0.998)
  and recompute BN stats once after training", Sec. Experimental Setup). The budget is 200 epochs for CIFAR-10/100
  (Table `tab:hp_config`, App. `app:setup`). The early-stopping epoch is tuned on a random 80/20 split of the
  training set, then the model is retrained on all of it (Sec. Experimental Setup). The ± in the appendix tables is
  "the mean and standard deviation of the results over 3 independent runs" (App., before Table `tab:rn18_c100_val`).

## Ambiguities and reproduction notes
- Evidence is image classification with convolutional networks and cosine schedules; the gain on a tanh MLP at
  10M tabular rows is unknown. The EMA is early-stopped on validation, which selects on the validation set.
- The best EMA appears while the learning rate is still "reasonably high" (Fig. `fig:ema_example1`), so the
  combination of averaging and the step size matters; with the paper's schedule the step keeps shrinking past
  epoch 200.

## Ideas to test
- **EMA alongside the continuation run (I001).** Keep 3-5 EMAs (e.g. windows of 1, 5 and 20 epochs: $\alpha = 1 - 1/(k
  \cdot 10^5)$ per step for k epochs of 100,000 updates; sampled every T steps, use $\alpha^T$, as `src/higgs/ema.py`
  does) while continuing the paper's schedule past epoch 200; evaluate the
  EMAs on validation every epoch. Cost: negligible compute, one extra copy of 279,901 parameters per EMA. It shows
  at every epoch how much of the remaining gap is iterate noise, and it is a candidate final model if it beats the
  annealed iterate. Result, E002 (2026-12-11, validation, 2 seeds): the 1-epoch EMA was +0.0062 / +0.0070 above
  the live weights at epochs 201-205 and +0.00005 at the lr floor; at the 2014-rule stop the 1-, 5- and 20-epoch
  EMAs add +0.00004-0.00005 over the annealed iterate, so they are not a candidate final model.
- **I002: EMA readout with no anneal to the floor (2026-12-14).** Under label noise the EMA's advantage came from
  averaging at a high learning rate, and memorization set in as the lr decayed (Claims, label noise; l.1111,
  l.1824). The q006 recipe anneals to 1e-5, the regime in which the paper's models memorized. Two uses: (a) free in
  every I002 arm: `train.ema_windows_epochs: [1, 5]` (existing code; one extra copy of 1.07M parameters per window)
  as a pre-registered secondary readout (`--checkpoint ema1`, `ema5`), which shows how much of the final-weights gap is
  iterate noise; (b) a recipe arm: hold the lr at its peak after warm-up (or decay only to a high floor) and read the
  EMA. Caveats: the evidence is momentum SGD on CIFAR with human label noise; I002's 120-epoch arm started to decline
  while its lr was still 0.86-0.89 of the peak (I002 Symptom), so for AdamW the passes over the data also drive the
  decline, and an EMA of a trajectory that is itself overfitting only lags it (the paper's EMA, too, fell from 65.15
  to 55.5 by the end of its decayed run). Expected effect: small to moderate on its own; it does not change the
  training trajectory, so it cannot close the gap already present at the peak. The registered metric stays the
  final live weights unless an arm pre-registers the EMA as its readout.
  Result, E019 and E022 (2026-12-15): with weight decay 2e-2 over 120 epochs the 1-epoch EMA peaks at epochs 85-99,
  at 8-20% of the peak learning rate, and falls by 0.0035 val AUC on average by epoch 120 (E022, five fresh seeds),
  as the paper's EMA fell after its best epoch. E022 pre-registered the EMA kept at its best val AUC as its
  checkpoint (rule 4; +0.00364 val AUC over the final weights, every seed at least +0.001). From validation to test
  the kept EMA moved up by 0.00032 ± 0.00018, 0.00022 less than E003's DN, whose final weights were not chosen on
  validation: about one standard error once the evaluation noise of both splits is counted, so any optimism of the
  selection is at most about 0.0006 AUC (E022, Analysis). Use (b), keeping the advantage without selecting on
  validation, is still open (agenda, Next up).
- BatchNorm statistics for EMA weights (I003, 2026-12-16): copying the live network's statistics made E025's EMA readouts wrong (5-epoch EMA 0.68858-0.70287 against 0.89630-0.89661 recomputed, post hoc). E028 re-estimates them before every EMA readout and keeps the 1-epoch EMA at its best val AUC, as E022 did.
- Result (I003's final model E028, 2026-12-17): the 1-epoch EMA, re-estimated BatchNorm statistics, kept at its best val AUC (epochs 70-75 of 120), led the live weights' own peak by 0.0072 and the final weights by 0.0177, because the BatchNorm network memorizes late in the anneal (I006); use (b), an EMA that needs no selection on validation, is the open alternative.
- Checked by E030 (I005, 2026-12-17, supported): the 30 EMA checkpoints of q013's BatchNorm runs not covered by the post hoc check (kept 5-epoch EMAs, end-of-run EMAs) read within 4.43e-05 val AUC of their readouts with statistics re-estimated on two fresh draws of 262,144 rows; the old code's readouts of the same end-of-run checkpoints were off by 0.00095-0.21133 (`analysis/i005_readout_check.py`).

## Citation

```bibtex
@article{MoralesBrotons2024Exponential,
  title = {Exponential Moving Average of Weights in Deep Learning: Dynamics and Benefits},
  author = {Daniel Morales-Brotons and Thijs Vogels and Hadrien Hendrikx},
  year = {2024},
  eprint = {2411.18704},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG},
  journal = {Transactions on Machine Learning Research}
}
```

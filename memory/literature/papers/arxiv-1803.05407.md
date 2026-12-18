---
type: paper
id: arxiv:1803.05407
title: Averaging Weights Leads to Wider Optima and Better Generalization
authors: [Pavel Izmailov, Dmitrii Podoprikhin, Timur Garipov, Dmitry Vetrov, Andrew
    Gordon Wilson]
year: 2018
venue: UAI 2018
doi: null
url: https://arxiv.org/abs/1803.05407v3
code: null
datasets: [CIFAR-10, CIFAR-100, ImageNet]
tags: [weight-averaging, swa, optimization, sgd-noise]
relevance: high
status: read
ingested: '2026-12-10'
version: v3
categories: [cs.LG, cs.AI, cs.CV, stat.ML]
source_sha256: 96467ba5fbe69b9b07aaabfd411ec9dcd99fb357eef5d51fe7f6d1d1d7bf7f7d
---

## TL;DR

> Abstract (verbatim): Deep neural networks are typically trained by optimizing a loss function with an SGD variant, in conjunction with a decaying learning rate, until convergence. We show that simple averaging of multiple points along the trajectory of SGD, with a cyclical or constant learning rate, leads to better generalization than conventional training. We also show that this Stochastic Weight Averaging (SWA) procedure finds much flatter solutions than SGD, and approximates the recent Fast Geometric Ensembling (FGE) approach with a single model. Using SWA we achieve notable improvement in test accuracy over conventional SGD training on a range of state-of-the-art residual networks, PyramidNets, DenseNets, and Shake-Shake networks on CIFAR-10, CIFAR-100, and ImageNet. In short, SWA is extremely easy to implement, improves generalization, and has almost no computational overhead.

Stochastic Weight Averaging (SWA): continue SGD from a trained model with a constant or cyclical learning rate and
average the weights captured along the way (each epoch for a constant rate). On CIFAR and ImageNet it beats
conventionally annealed SGD at equal or slightly larger budgets, and with a fixed learning rate the average reaches
81.7% where the individual iterates sit near 65%. For I001 it is the direct fix for iterate noise at a large fixed
effective step: average the late iterates instead of, or in addition to, annealing.

## Claims
- **Procedure.** "Starting from $\hat w$ we continue training, using a cyclical or constant learning rate schedule.
  [...] For constant learning rates we capture models at each epoch. Next, we average the weights of all the
  captured networks $w_i$ to get our final model $w_{\text{SWA}}$." (Sec. SWA Algorithm). *Stated*.
- **Why it works under a fixed step.** Citing Mandt et al., "SGD with a fixed learning rate approximately samples
  from a Gaussian distribution centered at the minimum of the loss"; the samples concentrate on an ellipsoid away
  from the centre, while "$w_{\text{SWA}}$ is guaranteed to converge to $\hat w$ as $k \rightarrow \infty$" (Sec.
  Connection to Convex Minimization). *Argued* under the stated simplifying assumptions.
- **Averaging instead of annealing.** Wide ResNet-28-10 on CIFAR-100 trained "with a fixed learning rate of 0.05 [...]
  for 300 epochs", weights averaged from epoch 140: "The final test accuracy of this SWA model was 81.7"; "The accuracy
  of the individual models with weights averaged by SWA stays at the level of $\approx 65\%$"; "SGD with a constant
  learning rate oscillates around the optimum, but SWA converges." (Sec. DNN Training with a Fixed Learning Rate).
  *Shown*, one run reported.
- **Gains at equal budget.** Table `table:main_experiments` (CIFAR, mean ± sd over runs): e.g. CIFAR-100 VGG-16
  SGD 72.55 ± 0.10 vs SWA (1 budget) 73.91 ± 0.12; ResNet-164 78.49 ± 0.36 vs 79.77 ± 0.17; WRN-28-10 80.82 ± 0.23
  vs 81.46 ± 0.23; CIFAR-10 VGG-16 93.25 ± 0.16 vs 93.59 ± 0.16. *Shown*.
- **Learning rate for the averaging phase.** "setting the learning rate to some intermediate value between the
  largest and the smallest learning rate used in the annealing scheme in conventional training usually gave us the
  best results" (Sec. Effect of the Learning Rate Schedule). *Shown* for one network on CIFAR-100.
- **Batch norm needs one extra pass.** "If the DNN uses batch normalization, we run one additional pass over the
  data [...] to compute the running mean and standard deviation" (Sec. SWA Algorithm, "Batch normalization").
  Our tanh MLP has no normalization, so this step is not needed.

## Methods and algorithms
Pretrain for the full budget B or less (e.g. 0.75 B), then continue with a constant or cyclical learning rate and
average captured weights (Sec. SWA Algorithm, Algorithm `alg:SWA`).

## Mathematical formulations
$w_{\text{SWA}} = \frac{1}{n}\sum_i w_i$ over captured iterates (Sec. Connection to Convex Minimization); in practice a
running average $w_{\text{SWA}} \leftarrow \frac{w_{\text{SWA}} \cdot n_{\text{models}} + w}{n_{\text{models}} + 1}$ every
$c$ iterations, $c = 1$ for a constant learning rate (Algorithm `alg:SWA`, source.tex l.430-452).

## Architecture
VGG-16, ResNet-164, WRN-28-10, PyramidNet-272, Shake-Shake on CIFAR; ResNets and DenseNet on ImageNet (Sec.
Experiments). All convolutional with batch normalization; none resembles a tanh MLP on tabular data.

## Training protocol and hyperparameters
| item | value | status |
|---|---|---|
| start point | a model trained with the conventional schedule for the full budget or 0.75 budget (Sec. SWA Algorithm) | stated |
| SWA learning rate | constant 0.01 (VGG, WRN), 0.01 / 0.05 (ResNet, CIFAR-10 / -100); cyclic for PyramidNet, Shake-Shake and ImageNet (Appendix, SWA learning rates) | stated |
| capture | each epoch for constant rates; at the cycle minimum for cyclical rates (Sec. SWA Algorithm) | stated |
| optimizer | SGD with momentum (the conventional schedule's optimizer) | inferred from the paper's SGD baselines; momentum value not read |
| runs | mean ± sd over 3 runs in Table `table:main_experiments` ("For all models we report the mean and standard deviation of test accuracy over 3 runs", Sec. CIFAR Datasets) | stated |

## Published results
Table `table:main_experiments` (accuracy %, mean ± sd): CIFAR-100 VGG-16 (200 epochs) SGD 72.55 ± 0.10, SWA 1 /
1.25 / 1.5 budgets 73.91 ± 0.12 / 74.17 ± 0.15 / 74.27 ± 0.25; ResNet-164 (150) 78.49 ± 0.36, 79.77 ± 0.17 /
80.18 ± 0.23 / 80.35 ± 0.16; WRN-28-10 (200) 80.82 ± 0.23, 81.46 ± 0.23 / 81.91 ± 0.27 / 82.15 ± 0.27; CIFAR-10
VGG-16 93.25 ± 0.16, 93.59 ± 0.16 / 93.70 ± 0.22 / 93.64 ± 0.18; ResNet-164 95.28 ± 0.10, 95.56 ± 0.11 /
95.77 ± 0.04 / 95.83 ± 0.03; WRN-28-10 96.18 ± 0.11, 96.45 ± 0.11 / 96.64 ± 0.08 / 96.79 ± 0.05. Fixed-rate
WRN-28-10 on CIFAR-100: SWA 81.7 vs individual iterates about 65 (Sec. DNN Training with a Fixed Learning Rate).
Not on this project's task.

## Ambiguities and reproduction notes
- All evidence is image classification with batch-normalized CNNs; no tabular or tanh-MLP result. The size of the
  gain on HIGGS AUC is unknown; I001's two-checkpoint average gained +0.0020 / +0.0025 val AUC over the better
  endpoint (issue Diagnosis), the only measurement in this setting.
- The theoretical motivation assumes SGD near a local optimum samples a Gaussian (Mandt et al.); with momentum 0.99
  and a still-decaying learning rate this holds at best approximately.

## Ideas to test
- **SWA from the epoch-200 state (I001).** Continue at a constant effective step (μ = 0.99 and a fixed lr, or the
  paper's schedule) for 50-100 epochs and average epoch-end weights. Expected: removes the iterate noise that
  annealing would remove; +0.002 or more val AUC if the two-checkpoint probe is representative. Cost at 50 s per
  epoch: 0.7-1.4 h per seed. Needs a resume-from option and a running weight average; no BN pass.
- **SWA on top of the published-length run.** Average the last epochs of a run trained to about 1000 epochs; by then
  the step is at the 1e-6 floor, so the expected extra gain is small. Result for weight EMAs instead of SWA, E002
  (2026-12-11, validation): +0.00004-0.00005 at the stop (epochs 893 / 885). SWA from the epoch-200 state at a
  constant step remains untested.
- **I002 (2026-12-14):** SWA's averaging of epoch-end weights at a constant or cyclic lr is the same lever as the
  weight EMA (card arxiv:2411.18704, Ideas to test, I002): it removes iterate noise and keeps the lr away from the
  low-lr regime in which models memorize noisy labels. It does not change the trajectory, so it cannot remove the
  overfitting already present at the peak (I002: fixed-weight gap 0.021-0.044 at the peaks). The EMA readout needs
  no new code (`train.ema_windows_epochs`), so it is tested first; SWA adds nothing distinct for I002 unless the EMA
  helps.
- The BatchNorm pass for averaged weights (I003, 2026-12-16): the project's EMA readout copied the live network's BatchNorm statistics; recomputed for the averaged weights, the 5-epoch EMA of E025 read val AUC 0.89630-0.89661 instead of 0.68858-0.70287 (post hoc). E028 re-estimates them on 262,144 training rows before every EMA readout, this paper's extra pass on a subset.
- Checked (I005, 2026-12-17): with the BatchNorm pass run before every EMA readout and EMA checkpoint (262,144 training rows, cumulative averages), the kept EMAs of E028 and E029 read within 0.000013 val AUC of a re-estimation on fresh rows (2,097,152 rows included), so one pass over a quarter-million rows suffices here.
- Checked by E030 (I005, 2026-12-17, supported): the 30 EMA checkpoints of q013's BatchNorm runs not covered by the post hoc check (kept 5-epoch EMAs, end-of-run EMAs) read within 4.43e-05 val AUC of their readouts with statistics re-estimated on two fresh draws of 262,144 rows; the old code's readouts of the same end-of-run checkpoints were off by 0.00095-0.21133 (`analysis/i005_readout_check.py`).

## Citation

```bibtex
@inproceedings{Izmailov2018Averaging,
  title = {Averaging Weights Leads to Wider Optima and Better Generalization},
  author = {Pavel Izmailov and Dmitrii Podoprikhin and Timur Garipov and Dmitry Vetrov and Andrew Gordon Wilson},
  booktitle = {Proceedings of the Conference on Uncertainty in Artificial Intelligence (UAI)},
  year = {2018},
  eprint = {1803.05407},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG}
}
```

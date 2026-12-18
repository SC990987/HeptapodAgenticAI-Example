---
type: paper
id: arxiv:2102.03497
title: 'Weight Rescaling: Effective and Robust Regularization for Deep Neural Networks
  with Batch Normalization'
authors: [Ziquan Liu, Yufei Cui, Jia Wan, Yu Mao, Antoni B. Chan]
year: 2021
venue: null
doi: null
url: https://arxiv.org/abs/2102.03497v2
code: null
datasets: [CIFAR-10, CIFAR-100, Tiny ImageNet, COCO, CityScapes, UCF-QNRF]
tags: [weight-decay, batchnorm, weight-rescaling, fixed-norm, effective-learning-rate, overfitting, adamw, adamp]
relevance: high
status: read
ingested: '2026-12-17'
version: v2
categories: [cs.LG, stat.ML]
source_sha256: 3123393dbf984073434f1418b34766d7384ca5e48ba80e5f47a78d0c1741a187
---

## TL;DR

> Abstract (verbatim): Weight decay is often used to ensure good generalization in the training practice of deep neural networks with batch normalization (BN-DNNs), where some convolution layers are invariant to weight rescaling due to the normalization. In this paper, we demonstrate that the practical usage of weight decay still has some unsolved problems in spite of existing theoretical work on explaining the effect of weight decay in BN-DNNs. On the one hand, when the non-adaptive learning rate e.g. SGD with momentum is used, the effective learning rate continues to increase even after the initial training stage, which leads to an overfitting effect in many neural architectures. On the other hand, in both SGDM and adaptive learning rate optimizers e.g. Adam, the effect of weight decay on generalization is quite sensitive to the hyperparameter. Thus, finding an optimal weight decay parameter requires extensive parameter searching. To address those weaknesses, we propose to regularize the weight norm using a simple yet effective weight rescaling (WRS) scheme as an alternative to weight decay. WRS controls the weight norm by explicitly rescaling it to the unit norm, which prevents a large increase to the gradient but also ensures a sufficiently large effective learning rate to improve generalization. On a variety of computer vision applications including image classification, object detection, semantic segmentation and crowd counting, we show the effectiveness and robustness of WRS compared with weight decay, implicit weight rescaling (weight standardization) and gradient projection (AdamP).

Summary: in BatchNorm CNNs, weight decay kept on after the first lr drop shrinks the scale-invariant weights, raises
the effective gradient norm and makes test accuracy decline between lr drops (Fig. `fig:wd_overfitting`, SGDM);
decay on only before the first drop, or weight rescaling (WRS), shows no decline. WRS rescales every output unit's
weight vector (and the classifier's) to unit norm every tau steps and puts the weight decay on the BatchNorm gains and
shifts only. With Adam/AdamW it beats weight decay on all nine image-classification cells (Table `table:img_recog`)
and AdamW by 2.3-4.5 points on Tiny ImageNet (Table `tab:adamp_wrs`). For I006 it is the closest published analogue of
the symptom and a ready recipe that touches all three channels of the diagnosis (hidden effective step, output scale,
decay on gains).

## Claims
- **Decay kept on causes a decline between lr drops** (Fig. `fig:wd_overfitting` caption, l.107): "WD init (weight
  decay is turned on during 0-60 epochs) has no overfitting effect, while WD (0-200 epochs) overfits after 60 epochs.
  Since WD increases gradient norms as shown in Fig.~\ref{fig:grad_norm_and_acc}, the experiment indicates that keeping
  increasing gradient norms leads to overfitting." *Shown* for SGDM only (panel titles: ResNet18 CIFAR10, WideResNet
  CIFAR100, WideResNet Tiny ImageNet, all "SGDM"); the causal reading is *suggested*. Read from the figure (not given
  as numbers): with decay on throughout, test accuracy falls between the first (epoch 60) and second (epoch 120) lr
  drops and recovers at the second; the final accuracies of WD and WD init are close on CIFAR-10 and CIFAR-100.
- **Same effect under AdamW at large decay** (Sec. "Issues of Weight Decay", "Adaptive learning rate", l.261): "when a
  good hyperparameter of WD is used, \ziquan{i.e., WD=5e-1}, the effective gradient norms continues to increase as a
  result of decreasing weight norms, especially in the middle stage of optimization, which may lead to unstable
  optimization and performance degradation." *Shown* (Fig. `fig:grad_norm_and_acc`, VGG16-BN and ResNet18 on CIFAR-10,
  AdamW, step lr); "performance degradation" is *suggested*.
- **Adam damps the effect of the norm** (Sec. "The Effective Learning Rate in Adam", l.352): "Recall that the
  gradient norm in BN is proportional to the reciprocal of weight norm, which makes the effective learning rate
  invariant to weight norm. [...] Only when a large $\lambda$ is used, the effective gradient norm can be increased as
  a result of decreased weight norm." *Stated* with figure support.
- **Turning decay off later is the obvious alternative** (Sec. "Weight Rescaling Regularization", l.469): "One simple
  solution is to only apply weight decay at the initial training stage, i.e. before the learning rate decay. However,
  such a solution does not solve the issue of hyperparameter sensitivity of weight decay." *Stated*.
- **Late decay does not help** (l.558): "Similar to \cite{golatkar2019time}, we find that WD cannot improve
  generalization when applied in the later stage of training (curve for ``WD 60-200'')." *Shown* (Fig.
  `fig:time_effect_and_resnet` a, VGG16 CIFAR-10).
- **The method** (l.471 and Algorithm `alg:wrs`, l.527-553): "rescaling weight norm to the unit norm every $\tau$
  steps of SGD update"; the decay applies to "$\bTheta_{BN}$ [...] the batch normalization layers' parameters" only;
  each output channel of each conv layer is rescaled, and "Normalize the output layer for classification tasks"
  (l.548). Methods (l.712): "For WRS, we rescale conv kernels and weight vectors to the unit norm every $\tau$
  optimization steps, and apply weight decay on parameters of BN layers."
- **Image classification** (Sec. "Results", l.739): "For most settings, especially for AdamW optimization, WRS
  outperforms WD in terms of test accuracy." Table `table:img_recog` caption: "WRS has overall higher accuracy (mean
  76.9) versus WD (75.2) and WS (75.7); t(17)=4.287, p=0.0005 and t(17)=3.588, p=0.0023, respectively."
- **AdamP comparison** (Sec. "Comparison of Variations of Adam", l.749): "We find that AdamP and AdamW+WRS are both
  effective in improving the performance of AdamW. In particular, on WideResNet, AdamW+WRS has a benefit over AdamP."
- **Bounded weight normalization is worse** (Sec. "Results", l.743): "Although the convergence of BWN is faster than
  WRS and WD at the first training stage, BWN hurts the final accuracy in general." *Shown* (Fig.
  `fig:time_effect_and_resnet` b, ResNet18-variant CIFAR-10).

## Methods and algorithms
Algorithm `alg:wrs`: optimizer step with decay lambda only on BatchNorm parameters; every tau steps divide each output
unit's incoming weight vector (conv kernels per output channel; the classifier per class) by its L2 norm. Variant
WRS(IC) rescales per input channel and spatial location (Table `tab:adamp_wrs`). Analysis of the norm dynamics:
Lemma 3.1 (gradient flow keeps BN-layer norms constant without decay), Corollary 3.2 (with L2 the norm decays as
exp(-2 lambda t)).

## Mathematical formulations
- Corollary 3.2: ||W_{l,j}(t)||^2 = ||W_{l,j}(0)||^2 exp(-2 lambda t) (gradient flow with L2).
- Algorithm `alg:wrs`: Theta(t+1) = Theta(t) - eta p - eta lambda Theta_BN(t); W_l[:,:,:,i] <- W_l[:,:,:,i] /
  ||W_l[:,:,:,i]||_2 every tau steps.

## Architecture
VGG16 with BatchNorm after every conv, ResNet18 and WideResNet-28-10 with BatchNorm added to every conv layer (l.712);
standard ResNets in Table `tab:adamp_wrs`; YOLOv3, DeepLabv3, CSRNet for other tasks. No MLP, no tabular data.

## Training protocol and hyperparameters
- Batch 100; decay searched in {5e-3, 5e-4, 5e-5}; tau in {10, 20, 30, 40, 50} chosen "based on their performance on
  the validation set" (l.712). *Stated*.
- Motivating runs (l.259, l.264): VGG16 100 epochs, lr /10 at epochs 30 and 60; ResNet18 200 epochs, lr /10 at 60,
  120, 160; initial lr 1e-3 (AdamW) or 0.1 (SGDM). *Stated*. Fig. `fig:wd_overfitting`: decay 0-200 versus 0-60,
  lr drops visible at epochs 60 and 120 (read from the figure).
- Table `table:img_recog` runs: epochs and lr schedule not stated in Methods. *Unknown* (inferred: the 200-epoch step
  schedule above, from Fig. `fig:wd_overfitting`'s axes).
- Seeds: "averaged over 3 trials (standard deviation in parentheses)" (Table `table:img_recog` caption). *Stated*.
- Data augmentation (Sec. "Datasets", l.708): flips, colour jitter, pad-and-crop. *Stated*.
- Selection: test accuracy reported; whether at the final epoch or at the best epoch is not stated. *Unknown*.

## Published results
Test accuracy, mean (std), 3 trials (Table `table:img_recog`; WD / WS+WD / WRS):
- Adam rows: VGG16 CIFAR-10 92.39(.17) / 92.57(.27) / 93.16(.21); CIFAR-100 64.44(.34) / 65.98(.35) / 68.48(.34);
  Tiny ImageNet 49.14(.56) / 50.67(.23) / 52.15(.73). ResNet18: 93.44(.11) / 93.28(.11) / 94.26(.13); 72.83(.11) /
  73.84(.10) / 75.95(.15); 57.34(.13) / 58.76(.18) / 62.17(.14). WideResNet: 94.17(.15) / 92.46(.16) / 94.59(.06);
  74.97(.15) / 75.34(.18) / 78.89(.05); 60.57(.20) / 61.70(.35) / 64.03(.26).
- SGDM rows: VGG16 92.24(.13) / 92.54(.13) / 92.37(.17); 69.79(.50) / 70.84(.21) / 69.69(.28); 57.90(.12) /
  58.15(.20) / 58.28(.04). ResNet18 94.37(.04) / 94.38(.04) / 94.41(.07); 76.13(.34) / 76.78(.31) / 76.77(.09);
  62.58(.20) / 63.01(.21) / 64.02(.17). WideResNet 94.14(.35) / 95.47(.03) / 95.22(.15); 80.25(.13) / 80.16(.06) /
  79.95(.18); 66.82(.16) / 66.77(.18) / 69.22(.08).
- Table `tab:adamp_wrs` (Tiny ImageNet, standard ResNets): AdamW ResNet18 57.67(.25), WideResNet 60.98(.48); AdamP
  62.14(.36), 62.91(.63); AdamW+WRS 62.17(.46), 63.30(.34); AdamP+WRS 61.99(.39), 63.05(.37); AdamW+WRS(IC)
  62.39(.25), 66.27(.40); AdamP+WRS(IC) 62.80(.30), 65.96(.37).
Not on this project's task; nothing added to `benchmarks/`.

## Ambiguities and reproduction notes
1. Adam or AdamW in Table `table:img_recog`: the live table labels the rows "Adam" and Methods says "If AdamW is not
   explicitly mentioned, we use the original Adam in the experiment" (l.712), so the WD baseline there may be Adam with
   coupled L2; the Results text says "especially for AdamW optimization" (l.739), and a commented-out copy of the table
   labels the rows "AdamW". Unresolved. Table `tab:adamp_wrs` is explicitly AdamW and is the number to use for I006.
2. The source holds a second, commented-out (`\CUT`) version of the table with a different t-test (WD 75.7, t=3.4498,
   p=0.003, l.863); the live caption (l.672) is the one quoted above.
3. The decline in Fig. `fig:wd_overfitting` is shown for SGDM with step drops; for AdamW the paper shows the rising
   effective gradient norm (Fig. `fig:grad_norm_and_acc`) but no peak-then-decline curve. Its schedule is a step
   schedule, so the decline is followed by a recovery at the next drop; under a cosine there is no later drop.
4. WRS changes three things at once (fixed hidden norms, a unit-norm classifier, decay moved onto the BatchNorm gains
   and shifts); the paper does not ablate them separately for the classification results.
5. Unit norm fixes the effective step relative to the update size: the per-step angle is lr x (update norm of a row),
   so the choice of norm acts like an lr multiplier for those weights. The paper tunes tau but not the norm.

## Ideas to test
- **I006, fixed-norm hidden rows (2026-12-17).** Each row of E028's hidden matrices 1-5 is scale-invariant (one
  BatchNorm unit per row). Arm: no decay on the hidden matrices, each row renormalized after every step (or every tau
  steps) to a fixed norm; output layer, gains, shifts and biases unchanged. With the norm fixed, the angular step is
  lr x (row update norm) / norm and anneals with the lr instead of sqrt(lr). Choose the fixed norm as each row's norm
  at the end of warmup, or as the equilibrium norm of the peak lr (issue Diagnosis 1), so that the early effective
  step matches E028's; unit norm (the paper's choice) would change the early dynamics too (Ambiguities 5). Expected,
  if the slow anneal causes the memorization: a smaller `auc_ema1_drop` at an unchanged kept-EMA val AUC, the decline
  absent as for "WD init" in Fig. `fig:wd_overfitting`. New key (illustrative): `optim.hidden_row_norm: {mode: fixed,
  every_steps: 1}`. Cost: one row-norm per hidden matrix per step.
- **I006, the full WRS recipe** (second arm): fixed hidden rows + output weight vector at fixed norm + decay 2e-2
  moved onto the BatchNorm gains and shifts. It addresses the output scale (the logit scale is then carried by gain_5,
  shift_5 and the bias, which are decayed or small) and restores a penalty on the hidden function through the gains.
- **I006, decay switched off for the hidden matrices after epoch X** ("WD init", Fig. `fig:wd_overfitting`): the
  cheapest variant; with no decay the norm stays nearly fixed and the angle anneals like the lr. X before the EMA-1
  peak (E028: epoch 70), for example 50 at 120 epochs. Key (illustrative): `optim.weight_decay_hidden_until_epoch`.
- **I006 outcome (2026-12-18).** Not tested; I006 was closed as wontfix. Its expected effect assumed that the slow
  anneal causes the memorization; AdamC, which also kept the hidden norms nearly fixed (layer 3 within 158.6-162.5 from
  epoch 10 to 40), brought the onset earlier and enlarged the drop instead (E039).

## Citation

```bibtex
@article{Liu2021Weight,
  title = {Weight Rescaling: Effective and Robust Regularization for Deep Neural Networks with Batch Normalization},
  author = {Ziquan Liu and Yufei Cui and Jia Wan and Yu Mao and Antoni B. Chan},
  journal = {ArXiv},
  volume = {abs/2102.03497},
  year = {2021},
  eprint = {2102.03497},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG}
}
```

Journal and volume added by hand on 2026-12-17 (I006, step 2): an @article without a journal makes BibTeX warn. They follow Semantic Scholar's entry for the arXiv record (journal "ArXiv"); no published venue was found.

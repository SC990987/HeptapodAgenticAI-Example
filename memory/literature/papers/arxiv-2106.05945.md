---
type: paper
id: arxiv:2106.05945
title: Does Knowledge Distillation Really Work?
authors: [Samuel Stanton, Pavel Izmailov, Polina Kirichenko, Alexander A. Alemi, Andrew
    Gordon Wilson]
year: 2021
venue: NeurIPS 2021
doi: null
url: https://arxiv.org/abs/2106.05945v2
code: null
datasets: [CIFAR-100, ImageNet, IMDB, MNIST]
tags: [distillation, fidelity, ensemble-teacher, self-distillation, research-2026-12-19]
relevance: medium
status: read
ingested: '2026-12-19'
version: v2
categories: [cs.LG, stat.ML]
source_sha256: 22202ba41b5fd8145b1744bdf198d62b10df05718e8150deffa52559713bef67
bibtex_source: s2
---

## TL;DR

> Abstract (verbatim): Knowledge distillation is a popular technique for training a small student network to emulate a larger teacher model, such as an ensemble of networks. We show that while knowledge distillation can improve student generalization, it does not typically work as it is commonly understood: there often remains a surprisingly large discrepancy between the predictive distributions of the teacher and the student, even in cases when the student has the capacity to perfectly match the teacher. We identify difficulties in optimization as a key reason for why the student is unable to match the teacher. We also show how the details of the dataset used for distillation play a role in how closely the student matches the teacher -- and that more closely matching the teacher paradoxically does not always lead to better student generalization.

Measures distillation fidelity (top-1 agreement and teacher-to-student KL on test) separately from student accuracy,
mostly for ResNet-56 ensembles distilled into one ResNet-56 on CIFAR-100, with checks on ImageNet and IMDB. Students
generalize better than an independent network but agree with the teacher on only about 85% of test points; the cause
is optimization (the student does not even match the teacher on the distillation data), not capacity or too little
distillation data. For HIGGS: what limits distilling the MLP-plus-transformer mixture into one transformer, how many
teacher members are worth it, and a warm-start variant suggested by the initialization ablation. Read 2026-12-19:
Abstract; Secs. Knowledge Distillation, Metrics and Evaluation, When is knowledge transfer successful?, What can
self-distillation tell us, Possible causes of low distillation fidelity, Should we do more data augmentation?, The data
recycling hypothesis, More distillation data lowers train agreement, Why is train agreement so low?, Discussion;
Appendix: training procedures, teacher ensemble size, dataset scale (Table `supp/tab:dataset_ablation`), alpha ablation.

## Claims
- **Fidelity stays low even when the student could match the teacher.** "there often remains a surprisingly large
  discrepancy between the predictive distributions of the teacher and the student, even in cases when the student has
  the capacity to perfectly match the teacher" (Abstract, l.144-147). *Shown* (CIFAR-100, ImageNet, IMDB).
- **Optimization is the main cause.** "the optimization method is unable to achieve high fidelity \emph{even on the
  distillation dataset} when extensive data augmentation or synthetic data is used" (Sec. More distillation data
  lowers train agreement, l.504-562); "We verify that the distillation fidelity cannot be significantly improved by
  training longer or with a different optimizer" (Sec. Why is train agreement so low?, l.562-666). *Shown* for
  ResNets with SGD and Adam.
- **Initialization near the teacher reaches the good basin.** With the student initialized at
  $\theta_s = \lambda \theta_t + (1-\lambda)\theta_r$: "if the student is initialized far from the teacher ($\lambda
  \leq 0.25$), the optimizer converges to a sub-optimal value of the distillation loss [...] However at $\lambda=0.375$
  there is a sudden change. The final train loss drops to the optimal value and the agreement drastically increases"
  (Sec. Why is train agreement so low?, l.562-666; Fig. `main/fig:init_ablation`). *Shown* for self-distillation of a
  ResNet-20 with LayerNorm on CIFAR-100, 3 trials.
- **Capacity is not the cause.** "increasing the student capacity has very little effect on fidelity in the
  ensemble-distillation setting" (Sec. Possible causes of low distillation fidelity, l.363-440). *Shown* in the
  appendix figure it cites.
- **More augmentation helps fidelity only slightly and can hurt optimization.** Even the best policy "only achieves a
  modest 86\% test agreement"; "the \textit{Noise} and \textit{OOD} augmentation strategies [...] fail on all
  metrics" (Sec. Should we do more data augmentation?, l.446-477). *Shown*.
- **Teacher data or fresh data.** A student distilled on the teacher's own training half "attains higher test accuracy
  than $s_1$ [fresh half], while showing worse ECE and lower fidelity"; "The best attributes of $s_0$ and $s_1$ are
  combined by $s_{0\cup 1}$" (Sec. The data recycling hypothesis, l.477-496). *Shown*, subsampled CIFAR-100.
- **Bigger teacher ensembles are easier to match, but the student's accuracy saturates.** "Deep ensembles with
  \textit{more} components are easier to emulate"; "the accuracy of the student does not substantially improve as we
  increase the number $m$ of models in the teacher ensemble past 4, even though both the accuracy of the teacher and
  the teacher-student agreement continue to increase monotonically with $m$" (App. teacher ensemble size,
  l.872-887). *Shown* for up to 12 ResNet-56 members on CIFAR-100.
- **Fidelity and generalization.** In self-distillation the student beats the teacher only "by virtue of failing at
  the distillation procedure"; with a 3-member teacher ensemble "fidelity becomes positively correlated with
  generalization" (Sec. What can self-distillation tell us, l.305-322). *Shown*.
- **True labels.** "in the self-distillation regime taking $\alpha > 0$ improves test accuracy, but not test
  agreement. When $k > 0$ there is a slight benefit when $\alpha=0.1$, but for most values tried the effect was
  deleterious to both accuracy and fidelity" (App. alpha ablation, l.1103-1110). *Shown*, CIFAR-100, $\tau=1$.

## Methods and algorithms
- Hinton-style distillation with the loss below; $\alpha = 0$ (teacher labels only) in all main-text experiments
  (Sec. Knowledge Distillation, l.221-245).
- Fidelity metrics: average top-1 agreement and average predictive KL from teacher to student, both on test. Control:
  "we also evaluate another student $s'$ distilled through an identical procedure from an independent teacher"
  (Sec. Metrics and Evaluation, l.245-264).
- Interventions studied: distillation set enlarged with SN-GAN samples; augmentation policies (Baseline crops and
  flips, Mixup, GAN, Rotation, Vertical Flip, Color Jitter, Combined, Noise, OOD); data recycling split
  $\mathcal{D}_0 / \mathcal{D}_1$; optimizer (SGD, Adam) and 300 / 1k / 5k epochs; initialization interpolated
  between teacher and random weights; student capacity; architecture (VGG); dataset (ImageNet, IMDB); label weight
  $\alpha$.

## Mathematical formulations
$\mathcal{L}_s := \alpha \mathcal{L}_{\mathrm{NLL}} + (1 - \alpha) \mathcal{L}_{\mathrm{KD}}$ with
$\mathcal{L}_{\mathrm{KD}}(\vec z_s, \vec z_t) := - \tau^2 \sum_{j=1}^c \sigma_j(\vec z_t/\tau) \log \sigma_j(\vec z_s/\tau)$
(Eq. `main/eq:kd_loss`, l.221-245). Agreement $\frac{1}{n} \sum_i \mathds{1}\{\argmax_j \sigma_j(\vec z_{t,i}) =
\argmax_j \sigma_j(\vec z_{s,i})\}$ (Eq. `main/eq:agreement_defn`) and predictive KL $\frac{1}{n}\sum_i
\mathrm{KL}(\hat p_t(\vec y|\vec x_i) \,||\, \hat p_s(\vec y|\vec x_i))$ (Eq. `main/eq:ts_kl_defn`), l.245-264.
As $\tau \to \infty$ the KD gradient approaches that of $\|\vec z_t - \vec z_s\|^2_2/2$ (l.221-245).

## Architecture
ResNet-56 teachers and students on CIFAR-100 (ResNet-20 with LayerNorm in place of BatchNorm for the optimization
study, because "with BatchNorm layers even when the teacher and the student have identical weights, they can make
different predictions", l.562-666); VGG in an appendix; bidirectional LSTM on IMDB; ResNet-50 on ImageNet per the
text (see Ambiguities).

## Training protocol and hyperparameters
- Teachers (CIFAR): "200 epochs with a batch size of 256 using SGD with momentum ($0.9$ momentum weight) and weight
  decay of $1.0 \times 10^{-4}$", cosine schedule $\eta_{max} = 0.1$, flips and crops (App. Teacher image
  classifiers, l.776-779). Stated.
- Students (CIFAR): "300 epochs, with a batch size of 128 using SGD with Nesterov momentum", weight decay $10^{-4}$,
  cosine $\eta_{max} = 5 \times 10^{-2}$ to $10^{-6}$ (App. Student image classifiers, l.779-782). Stated.
- ImageNet: teachers with weight decay $10^{-4}$, students without; 90 epochs, SGD momentum 0.9, cosine with 5-epoch
  linear ramp to 0.1, batch 1024 (App. ImageNet experiments, l.789-795). Stated.
- Seeds: 3 trials or runs for the figures and Table `supp/tab:dataset_ablation` (captions). Stated.
- Hyperparameter tuning of the baselines: unknown.

## Published results
- MNIST, LeNet-5 teacher on 200 examples, "84\% to 86\%" test accuracy; with enough distillation data the student
  reaches "over 99\% top-1 test agreement" (Sec. When is knowledge transfer successful?, l.269-305; 3 trials).
- CIFAR-100, 5-member ResNet-56 teacher: Mixup ($\tau=4$) "only achieves a modest 86\% test agreement"; Baseline
  ($\tau=4$) "achieving $84.5\%$ test agreement" (Sec. Should we do more data augmentation?, l.446-477; Fig.
  `main/fig:augmentation_comparison`, 3 runs).
- Self-distillation with 50k GAN images: "the student only achieves $95\%$ agreement with the teacher" on the
  distillation data; Rotation, Vertical Flip and Color Jitter train agreement "between $80\%$ and $90\%$"; Combined
  "just $60\%$ in self-distillation" (Sec. More distillation data lowers train agreement, l.504-562).
- ResNet-20 LayerNorm self-distillation, SGD: "$83.3\%$ agreement when training for $5k$ epochs compared to
  $78.95\%$ when training for $300$ epochs" (Sec. Why is train agreement so low?, l.562-666).
- Table `supp/tab:dataset_ablation` (test, mean (std) over 3 runs), teacher size 1 / 3 / 5:
  IMDB teacher acc 79.361 (0.132) / 81.807 (0.129) / 82.216 (0.207); student acc 80.353 (0.198) / 81.129 (0.057) /
  81.167 (0.196); agreement 86.488 (0.521) / 89.832 (0.349) / 90.793 (0.180); KL 0.124 (0.012) / 0.064 (0.003) /
  0.052 (0.001). ImageNet teacher acc 0.748 (0.001) / 0.764 (0.001) / 0.767 (0.001); student acc 0.753 (0.001) /
  0.755 (0.001) / 0.756 (0.001); agreement 0.855 / 0.878 / 0.884 (0.001 each); KL 0.217 (0.002) / 0.157 (0.001) /
  0.142 (0.001) (App. Dataset scale, l.1049-1099).

## Ambiguities and reproduction notes
1. ImageNet architecture: the text says "ensembles of $1$, $3$ and $5$ ResNet-50 teachers into a single ResNet-50
   model", while the caption of Table `supp/tab:dataset_ablation` says "ResNet-56 networks for CIFAR-100 and
   ImageNet" (l.1049-1099). Unresolved; the text is more specific, and the table has no CIFAR-100 rows.
2. Share of the ensemble gain kept (our arithmetic, not stated in the paper): on ImageNet the 5-member student gains
   0.756 - 0.748 = 0.008 over a single network against the teacher's 0.767 - 0.748 = 0.019, about 42%, assuming a
   size-1 teacher stands for an independently trained network. On IMDB the 5-member student (81.167) is above the
   single network (79.361) but the size-1 student is already 80.353.
3. All results are multi-class with argmax agreement. HIGGS is binary and scored by AUC; the paper's agreement metric
   has no direct analogue, and the closest is rank correlation between scores (used in E032).

## Ideas to test
- **Warm-start distillation of the transformer (inference, untested in the paper).** Initialize the student from a
  trained E034 seed and fine-tune it on the mixture's targets, rather than training from random weights. Basis: the
  initialization ablation (l.562-666), shown only for self-distillation. Cost: a few epochs at 166 s each. Expected
  gain: unknown; bounded by the mixture's gain over one transformer.
- **Teacher size.** The student's accuracy stopped improving past about 4 members on CIFAR-100 (l.872-887); a
  distillation teacher for HIGGS need not contain every seed.
- **Label weight.** For an ensemble teacher keep $\alpha$ at 0 or about 0.1 (l.1103-1110).
- **Fidelity control.** Judge a HIGGS student's fidelity against an independent transformer seed's agreement with the
  same teacher (l.245-264), not against an absolute value.

## Citation

```bibtex
@Article{Stanton2021DoesKD,
 author = {S. Stanton and Pavel Izmailov and P. Kirichenko and Alexander A. Alemi and A. Wilson},
 booktitle = {Neural Information Processing Systems},
 pages = {6906-6919},
 title = {Does Knowledge Distillation Really Work?},
 year = {2021}
}
```

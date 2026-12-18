---
type: paper
id: arxiv:2105.07576
title: Rethinking "Batch" in BatchNorm
authors: [Yuxin Wu, Justin Johnson]
year: 2021
venue: null
doi: null
url: https://arxiv.org/abs/2105.07576v1
code: null
datasets: [ImageNet]
tags: [batchnorm, population-statistics, precise-bn, evaluation, weight-averaging]
relevance: high
status: read
ingested: '2026-12-17'
version: v1
categories: [cs.CV]
source_sha256: dcef8f17bd256358e9b7a16114c0e5c9080405a315c5ad380ab78cf18970a73e
---

## TL;DR

> Abstract (verbatim): BatchNorm is a critical building block in modern convolutional neural networks. Its unique property of operating on "batches" instead of individual samples introduces significantly different behaviors from most other operations in deep learning. As a result, it leads to many hidden caveats that can negatively impact model's performance in subtle ways. This paper thoroughly reviews such problems in visual recognition tasks, and shows that a key to address them is to rethink different choices in the concept of "batch" in BatchNorm. By presenting these caveats and their mitigations, we hope this review can help researchers use BatchNorm more effectively.

A review of BatchNorm's "batch" choices in vision. For inference statistics, it shows that the running average
(EMA) of batch statistics kept during training lags a model that changes fast, and that recomputing them on a
fixed model state ("PreciseBN") with 10^3-10^4 images in batches of at least 100 gives stable accuracy at about
0.5% extra cost per epoch. It names weight averaging and quantization among the cases that need recomputed
statistics. For I005 it is the measured basis for re-estimating each weight EMA's statistics before every readout,
and for the number of rows and the batch size of that pass. Read for I005 (2026-12-17): Sec. "Whole Population as
a Batch" and its subsections, Sec. "Use Mini-batch in Inference", Appendix sections on PreciseBN.

## Claims
- **Running averages lag a changing model.** "Since each update iteration only contributes a small portion
  ($1-\lambda$) to EMA, a large number of updates are needed for EMA to converge to a stable estimate. The situation
  worsen as the model is being updated: EMA is largely dominated by input features from the past, which are
  outdated as the model evolves." (Sec. Inaccuracy of EMA, source.tex l.457-511). Shown on one channel of a
  ResNet-50: "EMA values lag behind the statistics produced by the current model, due to its weighting on
  historical samples." (Fig. `fig:ema-scatter` caption). *Shown* (one channel plotted; "Similar patterns exist in
  other channels and BN layers we have checked").
- **PreciseBN.** "(1) apply the (fixed) model on many mini-batches to collect batch statistics; (2) aggregate the
  per-batch statistics into population statistics." It keeps two properties: "(1) statistics are computed entirely
  from a \emph{fixed model state}, unlike EMA which uses historical states of the model; (2) all samples are equally
  weighted." (Sec. Towards Precise Population Statistics, l.511-571). *Stated*.
- **PreciseBN is better and more stable than EMA during training.** "the validation results evaluated with
  PreciseBN is better and also more stable than the one with EMA" (Sec. PreciseBN stabilizes inference results,
  l.571-596; ResNet-50, ImageNet, total batch 256). *Shown*, one run plotted.
- **Fast-moving weights make EMA worse.** At total batch 8192, "EMA produces extremely high-variance validation
  results"; "The phenomenon is most severe for the first 30 epochs of training when the learning rate is largest";
  the causes given: "(1) the 32$\x$ larger learning rate causes features to change more dramatically; (2) EMA are
  updated for 32$\x$ fewer times" (Sec. Large-batch training suffers more from EMA, l.596-614). *Shown*; the causes
  are the authors' belief ("We believe").
- **Sample count.** "PreciseBN is able to obtain stable performance with only $N = 10^3\sim 10^4$ samples." Table
  `tab:population-size` caption: "Standard deviation in the table comes from the random choice of samples.
  $N\ge 10^3$ can provide reasonably good results, even when the model is far from convergence (epoch 30)." Cost:
  "using PreciseBN increases the total training cost by merely 0.5\%", footnote: "Assume each epoch contains $10^6$
  images and backward cost is the same as forward" (Sec. PreciseBN only requires $10^3\sim 10^4$ samples,
  l.614-659). *Shown* (N counts images).
- **Batch size of the recomputation pass.** "population statistics estimated from small mini-batch sizes are
  inaccurate and degrade accuracy. A batch size $B \ge 10^2$ appears sufficient in our experiments." (Sec. Small
  batch causes accumulated errors, l.673-720; Table `tab:precisebn-batchsize`). *Shown*.
- **Aggregation.** "We aggregate statistics by $\mu_{pop} = \mathrm{E}[\mu_\mathcal{B}], \sigma_{pop}^2 =
  \mathrm{E}[\mu_\mathcal{B}^2 + \sigma_{B}^2] - \mathrm{E}[\mu_\mathcal{B}]^2$ in all experiments"; alternatives
  "all work similarly well in practice" (Sec. Aggregation of per-batch statistics, l.659-673). Both this estimator
  and the per-batch average of unbiased variances are unbiased; the latter has variance
  $\frac{\sigma^4}{N}(\kappa - 1 + \frac{2}{B-1})$, "Therefore, a small $B$ increases variance of the estimator"
  (App. Estimators of Population Variance, l.1744-1776). *Derived*.
- **A running average with momentum 0 is not PreciseBN.** "an EMA update is always followed by an SGD optimization
  step, which updates the representations and leaves the population statistics outdated again. This is unlike
  PreciseBN, which computes population statistics \textit{after} SGD optimization." (App. PreciseBN and EMA with
  $\lambda=0$, l.1723-1744). *Argued*.
- **When it matters.** "EMA is unable to precisely estimate population statistics when the model is not converged,
  especially during large-batch training. PreciseBN shall be used when a model needs to be evaluated in such
  scenarios." But "the final validation errors obtained by EMA is often as good as those from PreciseBN, given large
  enough batch size and converged model." (Sec. Discussions and Related Works, PreciseBN., l.722-747).
- **Weight averaging and quantization recompute statistics.** "\cite{brock2018large,Pavel_SWA} recompute statistics
  because the model weights go through averaging after training"; "\cite{shomron2020post,hubara2020improving,
  sun2019hybrid} recompute / recalibrate population statistics to compensate for the distribution shift caused by
  test-time quantization." (Sec. Other advantages, l.747-768). *Stated*, a literature summary; the cited papers are
  not carded here.
- **Batch statistics at inference.** "using mini-batch statistics in inference can be an effective and legitimate
  way to reduce train-test inconsistency. It improves model's performance when normalization batch size is small,
  and also in R-CNN's heads." (Sec. Mini-batch statistics outperform population statistics, l.933-954). *Shown* for
  those two cases only.

## Methods and algorithms
PreciseBN: freeze the weights, run N training samples through the network in batches of B with the BatchNorm layers
computing batch statistics, and aggregate the per-batch moments (Sec. Towards Precise Population Statistics;
Sec. Aggregation of per-batch statistics). An exact layer-by-layer variant exists but costs time quadratic in depth;
"with a large enough $B$, the later approximation is good enough" (App. Compute Population Statistics
Layer-by-Layer, l.1776-1807). Implementation cited: fvcore.

## Mathematical formulations
- Running average: $\mu_{EMA} \leftarrow \lambda \mu_{EMA} + (1-\lambda) \mu_\mathcal{B}$,
  $\sigma^2_{EMA} \leftarrow \lambda \sigma^2_{EMA} + (1-\lambda) \sigma_\mathcal{B}^2$ (Sec. Inaccuracy of EMA).
- Pooled variance (Eq. `eqn:var-ours`): $\hat{\sigma}^2 = \frac{N}{N-1}\left[ \sum_{i=1}^k \frac{\mu_i^2 +
  \sigma_i^2}{k} - (\sum_{i=1}^k\frac{\mu_i}{k})^2 \right]$; Ioffe's (Eq. `eqn:var-original`):
  $\hat{\sigma}^2 = \frac{B}{B-1}\sum_{i=1}^k \frac{\sigma_i^2}{k}$, with
  $\mathrm{Var}[\hat{\sigma}^2] = \frac{\sigma^4}{N}(\kappa - 1 + \frac{2}{B-1})$ (App. Estimators of Population
  Variance).
- For a feature map, "the total number of samples becomes $N\times H\times W$" (same appendix).

## Architecture
ResNet-50 on ImageNet for the population-statistics experiments (Sec. Inaccuracy of EMA; Sec. PreciseBN stabilizes
inference results).

## Training protocol and hyperparameters
| item | value | status |
|---|---|---|
| model, data | ResNet-50, ImageNet, 100 epochs, recipe of Goyal et al. (Sec. Inaccuracy of EMA) | stated |
| batch | total 256 on 8 GPUs, or 8192 across 256 GPUs with BatchNorm "within the 32 samples on each GPU"; learning rate scaled linearly with batch (Sec. Inaccuracy of EMA; Sec. Large-batch training suffers more from EMA) | stated |
| running-average momentum | $\lambda=0.9$ for the 8192 run (Sec. Inaccuracy of EMA); for the 256 run not restated | stated / unknown |
| PreciseBN | N in {10, 10^2, 10^3, 10^4} images, aggregation of Sec. Aggregation of per-batch statistics; B in {2, 10, 10^2, 10^3, N} at N = 10^4 (Tables `tab:population-size`, `tab:precisebn-batchsize`) | stated |
| models per table row | "three models taken from the previous experiments" (Sec. PreciseBN only requires ...): one trained model per row | inferred (from that sentence) |
| draws behind the ± | random choices of samples; number of draws not given | unknown |

## Published results
Validation error (%), ResNet-50 on ImageNet, one model per row, ± = sd over random choices of the N samples
(Table `tab:population-size`):

| Batch | Epoch | EMA | N=10 | N=10^2 | N=10^3 | N=10^4 |
| --: | --: | --: | --: | --: | --: | --: |
| 256 | 100 | 23.7 | 28.1 ± 0.5 | 24.0 ± 0.1 | 23.57 ± 0.05 | 23.54 ± 0.02 |
| 8192 | 30 | 52.8 | 45.5 ± 1.3 | 40.1 ± 0.2 | 39.44 ± 0.06 | 39.42 ± 0.03 |
| 8192 | 100 | 24.0 | 29.0 ± 0.7 | 24.1 ± 0.1 | 23.77 ± 0.05 | 23.73 ± 0.02 |

Recomputation batch size at N = 10^4 (Table `tab:precisebn-batchsize`, validation error %, ResNet-50, 100 epochs):
normalization batch 32: EMA 23.7; B = 2, 10, 10^2, 10^3, N: 28.8, 24.0, 23.5, 23.5, 23.5. Normalization batch 2:
EMA 35.5; 34.4, 32.3, 32.0, 32.0, 32.0. Not on this project's task: no benchmarks file.

## Ambiguities and reproduction notes
- N counts images. Each image gives H x W spatially correlated samples per channel (App. Estimators of Population
  Variance), so "10^3-10^4 samples" is not a count of independent samples per unit. In a tabular MLP each row is one
  sample per unit. So I005's 262,144 rows are 26-262 times the paper's N in counted samples. In samples per unit
  the comparison is looser, but nothing in the paper suggests that 262,144 independent rows are too few (inferred).
- The paper's "EMA" is BatchNorm's running average of the live model's batch statistics, not a weight EMA. I005's
  bug paired weights from one state (the weight EMA) with running statistics from others (the live model's recent
  states). The paper's requirement of "a fixed model state" applies directly to that pairing (reasoning).
- At B = 1,024, the two variance estimators differ only by the term 2/(B-1), about 0.002 in the variance formula,
  next to kappa - 1 (2 for a Gaussian). The choice between them does not matter for I005 (derived from App.
  Estimators of Population Variance). From the same formula, at N = 262,144 and kappa = 3, the relative standard
  error of a variance estimate is about 0.3% (derived).
- The ImageNet numbers are single trained models; no seed variation of the training runs is reported.

## Ideas to test
- **I005, rows per re-estimation (no change needed).** Table `tab:population-size` is flat from N = 10^3 to 10^4
  images (at most 0.04 points of error), and B >= 10^2 suffices (Table `tab:precisebn-batchsize`). I005's 262,144
  rows in batches of 1,024 sit above both. The post hoc check in I005 (readouts moved by at most 0.000013 val AUC
  between independent draws) agrees. A 4x smaller subset would likely also do, but the saving is small. Under the
  paper's cost model (backward = forward), re-estimating two EMAs on 262,144 rows costs about 2.6% of one 10M-row
  epoch (derived).
- **Re-estimate the live weights' statistics too, before their readouts.** The paper predicts that the live
  network's running statistics lag its weights while they move fast. I005's table shows the live weights' val AUC
  rising slightly when recomputed at the stop (bed C 0.89144-0.89197 logged, 0.89169-0.89220 recomputed; I005
  Symptom). Expected effect: small at the stop, larger early at a high learning rate. Cost: one more pass of the
  subset per readout. It would change how registered live-weight results are read, so it needs its own decision.
- Checked by E030 (I005, 2026-12-17, supported): the 30 EMA checkpoints of q013's BatchNorm runs not covered by the post hoc check (kept 5-epoch EMAs, end-of-run EMAs) read within 4.43e-05 val AUC of their readouts with statistics re-estimated on two fresh draws of 262,144 rows; the old code's readouts of the same end-of-run checkpoints were off by 0.00095-0.21133 (`analysis/i005_readout_check.py`).

## Citation

```bibtex
@article{Wu2021Rethinking,
  title = {Rethinking "Batch" in BatchNorm},
  author = {Yuxin Wu and Justin Johnson},
  journal = {ArXiv},
  volume = {abs/2105.07576},
  year = {2021},
  eprint = {2105.07576},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV}
}
```

Journal and volume added by hand on 2026-12-17 (I005's reference check): an @article without a journal makes BibTeX warn. They follow Semantic Scholar's entry (`labmind lit bibtex arxiv:2105.07576 --source s2`: journal "ArXiv", volume "abs/2105.07576", no other venue); the key and the arXiv author names are kept.

---
type: paper
id: arxiv:1811.03600
title: Measuring the Effects of Data Parallelism on Neural Network Training
authors: [Christopher J. Shallue, Jaehoon Lee, Joseph Antognini, Jascha Sohl-Dickstein,
  Roy Frostig, George E. Dahl]
year: 2018
venue: Journal of Machine Learning Research 20 (2019) 1-49
doi: null
url: https://arxiv.org/abs/1811.03600v3
code: null
datasets: []
tags: [batch-size, optimization, compute-budget]
relevance: medium
status: read
ingested: '2026-12-13'
version: v3
categories: [cs.LG, stat.ML]
source_sha256: d6a6dcc33e6c27df931910e392201c8b72a6579cef210bbd559d46ac47604a16
---

## TL;DR

> Abstract (verbatim): Recent hardware developments have dramatically increased the scale of data parallelism available for neural network training. Among the simplest ways to harness next-generation hardware is to increase the batch size in standard mini-batch neural network training algorithms. In this work, we aim to experimentally characterize the effects of increasing the batch size on training time, as measured by the number of steps necessary to reach a goal out-of-sample error. We study how this relationship varies with the training algorithm, model, and data set, and find extremely large variation between workloads. Along the way, we show that disagreements in the literature on how batch size affects model quality can largely be explained by differences in metaparameter tuning and compute budgets at different batch sizes. We find no evidence that larger batch sizes degrade out-of-sample performance. Finally, we discuss the implications of our results on efforts to train neural networks much faster in the future. Our experimental data is publicly available as a database of 71,638,836 loss measurements taken over the course of training for 168,160 individual models across 35 workloads.

Summary: a large empirical study (35 workloads, 168,160 models; images and language, no tabular data) of how the
number of steps to reach a goal validation error depends on batch size when lr, momentum and schedule are retuned
per batch size. Steps fall proportionally with batch size, then with diminishing returns, then not at all; the
turning point depends strongly on model and optimizer. With a fixed epoch budget smaller batches reach better error;
with a fixed step budget larger batches do. For this project: on a compute-bound device, batch 1024 versus batch 100
is a question of epochs needed, not of a quality ceiling.

## Claims

- **Universal shape** (Sec. "Contributions", source l.140): "increasing the batch size initially decreases the
  required number of training steps proportionally, but eventually there are diminishing returns until finally
  increasing the batch size no longer changes the required number of training steps."
- **No quality penalty from batch size per se** (abstract, l.88): "We find no evidence that larger batch sizes degrade
  out-of-sample performance." With the caveat (l.154): "additional regularization techniques may become important at
  larger batch sizes."
- **Budget decides** (Sec. "Solution Quality Depends on Compute Budget More Than Batch Size", l.899): "subject to a
  budget on training steps, larger batch sizes achieve better out-of-sample error than smaller batch sizes, but subject
  to a budget on training epochs, smaller batch sizes achieve better out-of-sample error than larger batch sizes."
  And (l.905): "the relevant question is not which batch size leads to the best performance, but rather how compute
  budget varies as a function of batch size."
- **Momentum extends scaling** (l.146): "SGD with momentum (as well as Nesterov momentum) can make use of much larger
  batch sizes than plain SGD".
- **No simple lr rule** (Sec. "The Best Learning Rate and Momentum Vary with Batch Size", l.727): the optimal
  effective lr "did not always follow either a linear or square root scaling heuristic"; lr and momentum should be
  tuned jointly.
- **Width is not a reliable predictor** (l.147): "wider models do \textit{not} always scale better to larger batch
  sizes"; data set size has no consistent effect on the maximum useful batch size (l.148).

## Methods and algorithms

Per workload and batch size, quasi-random search over lr, momentum and (where applicable) lr schedule; measure the
steps to reach a goal validation error for the best trial (Sec. "Experiments and Results", l.347-442).

## Mathematical formulations

None central; the steps-to-result curve is empirical.

## Architecture

Not applicable (simple CNNs, ResNets, VGG, transformers; data sets MNIST, Fashion MNIST, CIFAR-10, ImageNet,
Open Images, LM1B, Common Crawl; App. "Data Set Details", l.964-988).

## Training protocol and hyperparameters

| Item | Value | Status |
|---|---|---|
| Workloads | 35 workloads, 168,160 models, 71,638,836 loss measurements (abstract, l.88) | stated |
| Tuning | per batch size, quasi-random search over lr, momentum, schedule (Sec. Experiments) | stated |
| Tabular data | none | stated (by absence) |
| Robustness | results are for the best trial; robustness across trials not analyzed (l.948) | stated |

## Published results

No numbers transferable to HIGGS; the results are curves of steps to result per workload.

## Ambiguities and reproduction notes

1. "readers should be aware that the steps to result measurement is generally quite sensitive to the learning rate
   schedule" (Limitations, l.944). For this project, schedule (annealing) has already shown a larger effect than
   anything batch-related.
2. Results are for tuned lr per batch size; the project's comparisons between batch 100 (paper protocol, SGD) and
   batch 1024 (AdamW) also change the optimizer, so they cannot isolate a batch effect.

## Ideas to test

- **Compare batch sizes at equal epochs and equal steps, with lr retuned**: if the modern recipe at batch 1024 trails
  the paper's network, this paper predicts that the deficit comes from the epoch budget (fewer steps), not from the
  batch size itself (l.899). A run at batch 1024 for more epochs, or at batch 256-512 for the same epochs, tests it.
  On the M5, batch 1024 is compute-bound from width 512 up (project lesson), so a smaller batch costs more
  wall-clock per epoch only through per-step overhead; measure throughput before planning. Result, E009
  (2026-12-13, validation, 2 seeds): 120 epochs at batch 1024 (3 times the steps) did not raise the peak (0.8711 ±
  0.0007 against 0.8711 ± 0.0008) and lowered the final weights' AUC by 0.0177, through overfitting (E006). At this
  regularization the deficit is not the epoch budget; the caveat on regularization at larger batch sizes (l.154) is
  the open part. Batch size itself is not isolated: optimizer, width and activation also differ from the DN.
- Retune lr when changing batch; do not use a linear scaling rule (l.727).

## Citation

```bibtex
@article{Shallue2018Measuring,
  title = {Measuring the Effects of Data Parallelism on Neural Network Training},
  author = {Christopher J. Shallue and Jaehoon Lee and Joseph Antognini and Jascha Sohl-Dickstein and Roy Frostig and George E. Dahl},
  year = {2018},
  eprint = {1811.03600},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG},
  journal = {Journal of Machine Learning Research 20 (2019) 1-49}
}
```

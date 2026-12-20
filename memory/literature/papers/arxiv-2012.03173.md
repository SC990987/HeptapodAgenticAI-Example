---
type: paper
id: arxiv:2012.03173
title: 'Large-scale Robust Deep AUC Maximization: A New Surrogate Loss and Empirical
  Studies on Medical Image Classification'
authors: [Zhuoning Yuan, Yan Yan, Milan Sonka, Tianbao Yang]
year: 2020
venue: International Conference on Computer Vision (ICCV2021)
doi: null
url: https://arxiv.org/abs/2012.03173v2
code: null
datasets: [CheXpert (224k images), Melanoma, DDSM+, PatchCamelyon, imbalanced CIFAR-10/100,
  STL-10, Cat&Dog]
tags: [auc-maximization, surrogate-loss, libauc, two-stage-training, class-imbalance,
  medical-imaging]
relevance: medium
status: read
ingested: '2026-12-19'
version: v2
categories: [cs.LG, cs.CV, math.OC, stat.ML]
source_sha256: a35d17e61b6159ccdf2b2eac1f93e190127f4c0621ace837ddb35d18a54e5f5d
bibtex_source: s2
---

## TL;DR


> Abstract (verbatim): Deep AUC Maximization (DAM) is a new paradigm for learning a deep neural network by maximizing the AUC score of the model on a dataset. Most previous works of AUC maximization focus on the perspective of optimization by designing efficient stochastic algorithms, and studies on generalization performance of large-scale DAM on difficult tasks are missing. In this work, we aim to make DAM more practical for interesting real-world applications (e.g., medical image classification). First, we propose a new margin-based min-max surrogate loss function for the AUC score (named as AUC min-max-margin loss or simply AUC margin loss for short). It is more robust than the commonly used AUC square loss, while enjoying the same advantage in terms of large-scale stochastic optimization. Second, we conduct extensive empirical studies of our DAM method on four difficult medical image classification tasks, namely (i) classification of chest x-ray images for identifying many threatening diseases, (ii) classification of images of skin lesions for identifying melanoma, (iii) classification of mammogram for breast cancer screening, and (iv) classification of microscopic images for identifying tumor tissue. Our studies demonstrate that the proposed DAM method improves the performance of optimizing cross-entropy loss by a large margin, and also achieves better performance than optimizing the existing AUC square loss on these medical image classification tasks. Specifically, our DAM method has achieved the 1st place on Stanford CheXpert competition on Aug. 31, 2020. To the best of our knowledge, this is the first work that makes DAM succeed on large-scale medical image datasets. We also conduct extensive ablation studies to demonstrate the advantages of the new AUC margin loss over the AUC square loss on benchmark datasets. The proposed method is implemented in our open-sourced library LibAUC (www.libauc.org).

Summary: the AUC margin loss (AUC-M) replaces the square term of the min-max AUC square loss with a squared hinge and is
trained by a primal-dual algorithm (LibAUC). With 1% positives on binarized CIFAR/STL tasks it beats cross-entropy by
0.02-0.09 test AUC; with 10% positives the advantage mostly disappears and cross-entropy wins or ties in 4 of 8 cases
(e.g. CIFAR-10 DenseNet121: CE 0.898 ± 0.005 against AUC-M 0.887 ± 0.005). Its CheXpert win (0.9305 test AUC, first)
used a two-stage recipe (cross-entropy pre-training, then AUC-M on a re-initialized head and all layers) and a
five-network ensemble. For HIGGS (53% positives, 10M rows): the evidence for gains is tied to imbalance, so the expected
gain over cross-entropy is near zero; a fine-tuning screen is cheap if wanted.

## Claims
- **AUC losses beat CE under strong imbalance** (Sec. Performance on Benchmark datasets, l.481): "the AUC-M and AUC-S
  perform much better than non-AUC-based losses in most cases. Comparing AUC-M with AUC-S, we can see that AUC-M
  performs better in most cases, especially in the extremely imbalanced setting with imratio=$1\%$." *Shown* (Table
  `tab:results_benchmark`, 5 seeds).
- **Less imbalance, smaller or no advantage** (App. More Experiments on Benchmark Datasets, caption of Table
  `tab:results_benchmark_resnet`): "Note that when the imbalance ratio increases e.g., from $1\%$ to $10\%$, data
  becomes less imbalanced and the classification becomes easier." At 10% CE is best or tied in 4 of 8 settings. *Shown*.
- **CheXpert first place with a two-stage recipe and an ensemble** (Sec. CheXpert Competition, l.536-545): pre-training
  with CE, then "we replace the last classifier layer trained in the first step by random weights and use our DAM method
  to optimize the last classifier layer and all previous layers"; "Our final submission is the ensemble of five models
  trained by DAM with the AUC-M loss for each disease ... a mean testing AUC score of \textbf{0.9305}, which is
  currently ranked at \textbf{1st place}". *Shown* (Table `table:chexpert_test`). The margin over the second entry
  (0.9299, CE-trained) is 0.0006 on 500 test patients.
- **The two-stage framework** (App. A Two-stage Training Framework for DAM, caption of Fig.
  `fig:two_stage_training_frameowork`): "For the pretraining stage, we focus on learning representation by optimizing
  a standard CrossEntropy loss. For the AUC maximization stage, we focus on finetuning the decision boundary of
  classifier by optimizing AUC margin loss." *Stated*.

## Methods and algorithms
AUC-M: min over w, a, b and max over alpha >= 0 of a per-sample objective (Theorem `thm:AUCM`, Eq. `eqn:AUCFM`),
optimized by a proximal primal-dual SGD (PESG) with a regularization gamma and stagewise learning rate.

## Mathematical formulations
A_M(w) = E[(h(x) - a(w))^2 | y = 1] + E[(h(x') - b(w))^2 | y' = -1] + max_{alpha >= 0} {2 alpha (m - a(w) + b(w)) -
alpha^2} (Eq. `eqn:AUCM`, l.390-395); m is the margin. Equivalent sample-wise min-max form F_M with the positive
fraction p (Eq. `eqn:AUCFM`).

## Architecture
DenseNet121 and ResNet20 (ELU) on the benchmarks; DenseNet121/161/169/201 and Inception-ResNet-v2 on CheXpert (l.533).

## Training protocol and hyperparameters
- Benchmarks: binarized datasets with positives removed to imbalance ratio 1% or 10%; 9:1 train/validation split for
  tuning; 100 epochs, lr 0.1 decayed at 50% and 75%; weight decay 1e-4; batch 128 (32 for STL-10); gamma and margin m in
  {0.1, ..., 1.0} tuned; five seeds (Sec. Performance on Benchmark datasets, l.475-479). *Stated*.
- CheXpert: CE pre-training with Adam, lr 1e-5, 2 epochs, batch 32; then DAM with lr 0.1 decayed at 2000 and 8000
  iterations, 2 epochs, weight decay 0 (l.533-537). *Stated*.

## Published results
- Test AUC, imbalance 1%, mean ± std over 5 seeds (Table `tab:results_benchmark`, l.486-500), CE / AUC-S / AUC-M:
  CIFAR-10 (DenseNet121) 0.698 / 0.745 / 0.760; CIFAR-10 (ResNet20) 0.690 / 0.702 / 0.715; Cat&Dog (D) 0.718 / 0.803 /
  0.809.
- Imbalance 10% (Table `tab:results_benchmark_resnet`, l.1190-1222): CIFAR-10 (D) 0.898 / 0.889 / 0.887; Cat&Dog (R)
  0.920 / 0.897 / 0.920; CIFAR-10 (R) 0.898 / 0.872 / 0.898; STL-10 (R) 0.825 / 0.819 / 0.821; CIFAR-100 (D) 0.710 / 0.720 /
  0.723.
- CheXpert test (Table `table:chexpert_test`, l.548-560): Stanford baseline 0.9065; YWW 0.9289; Hierarchical Learning
  0.9299; DAM 0.9305.
Not HIGGS; nothing added to `benchmarks/`.

## Ambiguities and reproduction notes
1. No balanced (50%) or large-n tabular setting is tested; the trend from 1% to 10% positives is the only evidence on
   balance, and it points towards no gain at 53%.
2. The CheXpert result combines DAM with a five-network ensemble and label smoothing for uncertain labels; the share of
   the 0.0006 margin due to the loss is not isolated.
3. The benchmark baselines are trained by SGD with the same schedule as DAM; CE with a tuned modern recipe might
   narrow the 1% gap, not tested.

## Ideas to test
- **Two-stage AUC-M fine-tuning on HIGGS: low prior, cheap.** From E028's or E034's kept checkpoint, re-initialize the
  output layer and fine-tune all layers with AUC-M (LibAUC) for 2-5 epochs at a small learning rate; control: the same
  fine-tuning with BCE. Expected gain: about zero (balanced classes, 10M rows; CE ties or wins at 10% positives here).
  Cost: about 0.1-0.2 E028 runs per seed. Its other use: an AUC-M member trained differently might decorrelate an
  ensemble (card arxiv:2110.12899), to be judged by its ensemble gain, not its own AUC.

## Citation

```bibtex
@InProceedings{Yuan2020LargescaleRD,
 author = {Zhuoning Yuan and Yan Yan and Milan Sonka and Tianbao Yang},
 booktitle = {2021 IEEE/CVF International Conference on Computer Vision (ICCV)},
 pages = {3020-3029},
 title = {Large-scale Robust Deep AUC Maximization: A New Surrogate Loss and Empirical Studies on Medical Image Classification},
 year = {2021}
}
```

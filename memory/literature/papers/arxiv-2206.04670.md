---
type: paper
id: arxiv:2206.04670
title: 'PointNeXt: Revisiting PointNet++ with Improved Training and Scaling Strategies'
authors: [Guocheng Qian, Yuchen Li, Houwen Peng, Jinjie Mai, Hasan Abed Al Kader Hammoud,
  Mohamed Elhoseiny, Bernard Ghanem]
year: 2022
venue: NeurIPS 2022 (Semantic Scholar record)
doi: null
url: https://arxiv.org/abs/2206.04670v2
code: null
datasets: [ScanObjectNN, ModelNet40, S3DIS, ScanNet, ShapeNetPart]
tags: [point-cloud, training-recipe, data-augmentation, label-smoothing, research-2026-12-19]
relevance: low
status: read
ingested: '2026-12-19'
version: v2
categories: [cs.CV, cs.AI]
source_sha256: bc294730749ed30855b2e1fb39c3b116c6ca178c0a77b0716e1f4adcfa847ba2
bibtex_source: s2
---

## TL;DR

> Abstract (verbatim): PointNet++ is one of the most influential neural architectures for point cloud understanding. Although the accuracy of PointNet++ has been largely surpassed by recent networks such as PointMLP and Point Transformer, we find that a large portion of the performance gain is due to improved training strategies, i.e. data augmentation and optimization techniques, and increased model sizes rather than architectural innovations. Thus, the full potential of PointNet++ has yet to be explored. In this work, we revisit the classical PointNet++ through a systematic study of model training and scaling strategies, and offer two major contributions. First, we propose a set of improved training strategies that significantly improve PointNet++ performance. For example, we show that, without any change in architecture, the overall accuracy (OA) of PointNet++ on ScanObjectNN object classification can be raised from 77.9% to 86.1%, even outperforming state-of-the-art PointMLP. Second, we introduce an inverted residual bottleneck design and separable MLPs into PointNet++ to enable efficient and effective model scaling and propose PointNeXt, the next version of PointNets. PointNeXt can be flexibly scaled up and outperforms state-of-the-art methods on both 3D classification and segmentation tasks. For classification, PointNeXt reaches an overall accuracy of 87.7 on ScanObjectNN, surpassing PointMLP by 2.3%, while being 10x faster in inference. For semantic segmentation, PointNeXt establishes a new state-of-the-art performance with 74.9% mean IoU on S3DIS (6-fold cross-validation), being superior to the recent Point Transformer. The code and models are available at https://github.com/guochengqian/pointnext.

Point-cloud classification and segmentation: most of the gap between PointNet++ and newer architectures was training
recipe and model size, not architecture. On ScanObjectNN (about 15k objects), stronger augmentation and modern
optimization raised PointNet++ from 77.9% to 86.1% overall accuracy without architectural change. For HIGGS: E034
already trains with the parts of this recipe that apply (AdamW, cosine decay, weight decay); its augmentations
(resampling, scaling, jitter, colour drop) are not symmetries of a collision event, and label smoothing hurt AUC in
RealMLP's ablation (card arxiv:2407.04491). Read 2026-12-19: Abstract, Secs. Training modernization, Data
augmentation, Optimization techniques, Experiments (setups), Ablation training strategies; Table
`tab:ablate_scanobjectnn`.

## Claims
- **Recipe over architecture.** "we find that a large portion of the performance gain is due to improved training
  strategies, \textit{i.e.} data augmentation and optimization techniques, and increased model sizes rather than
  architectural innovations" (Abstract); "without any change in architecture, the overall accuracy (OA) of PointNet++
  on ScanObjectNN object classification can be raised from $77.9\%$ to $86.1\%$" (Abstract). *Shown* (Table
  `tab:ablate_scanobjectnn`).
- **Optimization steps.** Label smoothing, AdamW and cosine decay "consistently boost performance in both
  classification and segmentation tasks" (Sec. Ablation training strategies, l.335-358): ScanObjectNN OA 83.7 ± 0.2
  to 85.0 ± 0.5 (label smoothing), 85.6 ± 0.1 (AdamW), 86.1 ± 0.7 (cosine) (Table `tab:ablate_scanobjectnn`).
  *Shown*; some steps are within the quoted spreads.
- **Larger models favour stronger augmentation.** "Whereas random rotation drops the performance of PointNet++ by
  $0.3$\% mIoU in S3DIS [...] it is shown to be beneficial for larger-scale models (\eg raises $1.5$\% mIoU on
  PointNeXt-B)" (same section). *Shown*.
- **The recipe transfers across architectures.** "the OA of the representative methods can all be improved when
  equipped with our training strategies" (PointNet, DGCNN, PointMLP; Sec. Generalize to other networks). *Shown*
  (Table `tab:train_generalize`, not read).

## Methods and algorithms
Additive study: start from PointNet++ with its original recipe, remove or add one augmentation or optimization change
at a time, keep it if validation accuracy rises (Sec. Data augmentation, l.197-210; Sec. Optimization techniques,
l.210-216). Then architecture changes (receptive field, inverted residual MLP blocks, scaling) on top.

## Mathematical formulations
None needed here.

## Architecture
PointNet++ (set abstraction with ball query, PointNet per neighbourhood) and PointNeXt (inverted residual MLP blocks,
separable MLPs, normalized relative positions $\Delta_p$); not read in detail.

## Training protocol and hyperparameters
| item | value | status |
|---|---|---|
| default | CrossEntropy with label smoothing, AdamW, lr 1e-3, weight decay 1e-4, cosine decay, batch 32, one V100 (Sec. Experiments, setups) | stated |
| ScanObjectNN | weight decay 0.05, 250 epochs, 1,024 points resampled in training (Sec. Experiments) | stated |
| selection | "The best model on the validation set is selected for testing" | stated |
| spread | ± in Table `tab:ablate_scanobjectnn`; number of runs not stated in the sections read | unknown |

## Published results
ScanObjectNN overall accuracy, additive (Table `tab:ablate_scanobjectnn`): PointNet++ 77.9; + point resampling 81.4 ±
0.6; - jittering 82.5 ± 0.4; + height appending 83.6 ± 0.4; + random scaling 83.7 ± 0.2; + label smoothing 85.0 ±
0.5; Adam to AdamW 85.6 ± 0.1; step to cosine decay 86.1 ± 0.7; architecture steps to 86.7 ± 0.3; PointNeXt-S 87.7 ±
0.4. Not this project's task; no benchmarks file.

## Ambiguities and reproduction notes
1. The first step's Delta is printed as +2.5 although 81.4 - 77.9 = 3.5 (Table `tab:ablate_scanobjectnn`); 77.9 is
   probably the published PointNet++ number rather than the authors' rerun. Unresolved.
2. The ± spreads do not state their run count; several optimization steps (+0.5, +0.6) are within one spread.
3. Accuracy on object classification; label smoothing's effect on a ranking metric (AUC) is not measured here.

## Ideas to test
- None new for E034. The parts of the recipe that apply are in place (AdamW, cosine, weight decay, EMA). Its
  augmentations are not symmetries of an event (scaling the pTs or jittering would change masses), and label
  smoothing harmed AUC in RealMLP's ablation (card arxiv:2407.04491, l.1292). The paper's general lesson, that a tuned
  recipe can close most of an architecture gap, argues for comparing E034 with an MLP trained under the same recipe,
  as E034's rule already does (E035).

## Citation

```bibtex
@Article{Qian2022PointNeXtRP,
 author = {Guocheng Qian and Yu-Chen Li and Hou-Wen Peng and Jin-Jie Mai and Hasan Hammoud and M. Elhoseiny and Bernard Ghanem},
 booktitle = {Neural Information Processing Systems},
 journal = {ArXiv},
 title = {PointNeXt: Revisiting PointNet++ with Improved Training and Scaling Strategies},
 volume = {abs/2206.04670},
 year = {2022}
}
```

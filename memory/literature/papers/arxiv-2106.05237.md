---
type: paper
id: arxiv:2106.05237
title: 'Knowledge distillation: A good teacher is patient and consistent'
authors: [Lucas Beyer, Xiaohua Zhai, Amélie Royer, Larisa Markeeva, Rohan Anil, Alexander
    Kolesnikov]
year: 2021
venue: CVPR 2022
doi: null
url: https://arxiv.org/abs/2106.05237v2
code: null
datasets: [ImageNet, flowers102, pets, food101, sun397]
tags: [distillation, function-matching, consistent-teaching, mixup, ensemble-teacher,
  research-2026-12-19]
relevance: high
status: read
ingested: '2026-12-19'
version: v2
categories: [cs.CV, cs.AI, cs.LG]
source_sha256: a9f9d201953b6d543ab188fb39230f8413efe9bbde1fdced3f70ed759bc4b2d5
bibtex_source: s2
---

## TL;DR

> Abstract (verbatim): There is a growing discrepancy in computer vision between large-scale models that achieve state-of-the-art performance and models that are affordable in practical applications. In this paper we address this issue and significantly bridge the gap between these two types of models. Throughout our empirical investigation we do not aim to necessarily propose a new method, but strive to identify a robust and effective recipe for making state-of-the-art large scale models affordable in practice. We demonstrate that, when performed correctly, knowledge distillation can be a powerful tool for reducing the size of large models without compromising their performance. In particular, we uncover that there are certain implicit design choices, which may drastically affect the effectiveness of distillation. Our key contribution is the explicit identification of these design choices, which were not previously articulated in the literature. We back up our findings by a comprehensive empirical study, demonstrate compelling results on a wide range of vision datasets and, in particular, obtain a state-of-the-art ResNet-50 model for ImageNet, which achieves 82.8% top-1 accuracy.

Distillation as function matching: the student and the teacher must see exactly the same input view (consistent
teaching), the input space can be widened with aggressive mixup on which both are evaluated (function matching),
and training must run far longer than supervised training (patience). Precomputed teacher targets on one view
("fixed teacher") overfit and plateau lower; consistent function matching never overfit and eventually matched the
teacher on five image datasets; a ResNet-50 student of a BiT-ResNet-152x2 teacher (83.0%) reached 82.31% on ImageNet,
82.82% from a two-model ensemble teacher. For HIGGS: how to distil the MLP-plus-transformer mixture into one
transformer, with the symmetry copies as the consistent views. Read 2026-12-19: Abstract, Secs. Experimental setup,
Importance of consistent teaching, Importance of patient teaching, Scaling up to ImageNet, Distilling across model
families (ensemble teacher), Distilling on out-of-domain data; Table `tbl:inputres`.

## Claims
- **Consistency is required.** "the consistency criterion, \ie student and teacher seeing the same views, is the only
  way of performing distillation which reaches peak student performance across all datasets consistently" (Sec.
  Importance of consistent teaching, l.250-281); "for such small datasets, using a fixed teacher leads to strong
  overfitting. In contrast, function matching never reaches such loss on the training set while generalizing much
  better" (same section; Fig. `fig:consistency`, Flowers102, 10,000 epochs). *Shown*.
- **Patience.** The teacher "is always reached eventually, after a much larger number of epochs than one would ever use
  in a supervised training setup. Crucially, there is no overfitting even when we optimize for a 1M epochs." (Sec.
  Importance of patient teaching, l.281-320; Fig. `fig:patience`). *Shown* on the small datasets.
- **ImageNet.** Fixed teacher "starts overfitting after 600 epochs"; consistent teaching "continuously improves
  performance as the training duration increases"; function matching at 1200 epochs matches consistent teaching at
  4800; "the vanilla \textbf{ResNet-50} student architecture achieves \textbf{82.31\%} top-1" against the teacher's
  83.0% (Sec. Scaling up to ImageNet, l.320-338). *Shown*.
- **An ensemble teacher gives a better student.** Averaging the logits of the 224 px and 384 px teachers, "This
  teacher's student is better than our default teacher's student at every duration we tried [...] after 9600 epochs,
  reaches [...] \textbf{82.82\%}" (Sec. Distilling across different model families, l.370-466). *Shown*.
- **Students learn from unrelated inputs.** "even if the images are completely unrelated, distillation still works to
  some extent, though results get worse" (Sec. Distilling on the out-of-domain data, l.470-508). *Shown*.

## Methods and algorithms
Loss: $\mathrm{KL}(p_t\|p_s)$ with a temperature, no label term (Sec. Experimental setup). Four regimes (Sec. Importance
of consistent teaching): fixed teacher (precomputed targets, e.g. the teacher's mean over 1k crops while the student
sees random crops), independent noise (separate crops), consistent teaching (one crop for both), function matching
(consistent teaching on mixup images with mixing coefficient uniform in [0, 1]). The student is evaluated against
labels; hyperparameters chosen on validation splits (App. Training, validation and test splits).

## Mathematical formulations
- $\mathrm{KL}(p_t \| p_s) = \sum_{i\in\mathcal{C}}[-p_{t,i}\log p_{s,i} + p_{t,i}\log p_{t,i}]$, with $p \propto
  \exp(\log p / T)$ (Sec. Experimental setup).

## Architecture
Teacher BiT-M-ResNet-152x2 (ImageNet-21k pre-trained, GroupNorm and weight standardization); students BiT-ResNet-50
and MobileNet v3 (Sec. Experimental setup; Distilling across model families).

## Training protocol and hyperparameters
| item | value | status |
|---|---|---|
| data | flowers102, pets, food101, sun397, ImageNet (1,020 to 1,281,167 training images); selection on validation splits, results on test | stated |
| optimizer | Adam with default parameters, swept learning rate, decoupled weight decay swept, cosine without restarts, gradient clipping at global norm 1.0 | stated |
| batch | 512 (4096 on ImageNet) | stated |
| inputs | 128 px (224 px on ImageNet), inception crops, mixup coefficient uniform in [0, 1] for function matching | stated |
| length | up to 1M epochs on small sets; 300-9600 epochs on ImageNet (Table `tbl:inputres`) | stated |
| seeds | not stated in the sections read | unknown |

## Published results
ImageNet top-1, function matching, by epochs 300 / 1200 / 4800 / 9600 (Table `tbl:inputres`): T224 to S224 80.30 /
81.54 / 82.18 / 82.31; T384 to S224 80.46 / 81.82 / 82.33 / 82.64; ensemble teacher T384+224 to S224 82.12 / 82.71 /
82.82 at the longest three durations listed (App. full results table, l.602). Teacher 83.0%. Not this project's task;
no benchmarks file.

## Ambiguities and reproduction notes
1. Image crops change what is in the input, so the ideal target differs per crop and a precomputed teacher on another
   view is wrong for the student's view. For exact symmetries of HIGGS (the eight copies are the same physical
   event), the invariant target is right on every copy; the teacher's mean over the copies is then both consistent
   (with the true invariant function) and a better teacher (E033 showed the mean gains). Our reasoning, not tested in
   the paper.
2. The patience result comes from small datasets with thousands of epochs; HIGGS students see 10M rows. E032's student
   was not limited by fit: it sat as close to its teachers on training rows as on validation rows (KL 0.00118 against
   0.00135 nats; lesson `distil-a-seed-ensemble-into-one-network-for-two-thirds-of-its-gain`), which points to the
   student's capacity, not to coverage of the inputs.

## Ideas to test
- **Distil the E045 mixture into one E034 transformer, consistently.** Teacher: E045's chosen mixture (or ½T +
  ½E031), averaged over E033's eight symmetry copies, cached once on the 10M training rows. Student: E034's
  transformer trained on random symmetry copies against that cached invariant target (soft BCE, as `higgs.distill`),
  for at least E034's 40 epochs; optional arm: mixup inputs with the teacher evaluated on the mixed input (function
  matching; needs the teacher on the fly, about doubling the cost per epoch). Expected: unknown. E032 kept 64% of
  E031's gain with an MLP student; a transformer student starts from a higher single-model AUC, and the paper's
  students approached their teachers only with long schedules. Its value for the highest AUC is as a single model or
  as a new, less correlated ensemble member, not as a replacement for the ensemble it copies.

## Citation

```bibtex
@Article{Beyer2021KnowledgeDA,
 author = {L. Beyer and Xiao-Hua Zhai and A. Royer and L. Markeeva and Rohan Anil and Alexander Kolesnikov},
 booktitle = {Computer Vision and Pattern Recognition},
 journal = {2022 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
 pages = {10915-10924},
 title = {Knowledge distillation: A good teacher is patient and consistent},
 year = {2021}
}
```

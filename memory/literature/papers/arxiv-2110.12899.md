---
type: paper
id: arxiv:2110.12899
title: 'No One Representation to Rule Them All: Overlapping Features of Training Methods'
authors: [Raphael Gontijo-Lopes, Yann Dauphin, Ekin D. Cubuk]
year: 2021
venue: ICLR 2022
doi: null
url: https://arxiv.org/abs/2110.12899v3
code: null
datasets: [ImageNet]
tags: [ensembles, diversity, error-correlation, model-specialization, research-2026-12-19]
relevance: medium
status: read
ingested: '2026-12-19'
version: v3
categories: [cs.LG]
source_sha256: 64941c3a6691f5af00f0d34630ef193282bc4e40d6ba883a12353a756670cdde
---

## TL;DR

> Abstract (verbatim): Despite being able to capture a range of features of the data, high accuracy models trained with supervision tend to make similar predictions. This seemingly implies that high-performing models share similar biases regardless of training methodology, which would limit ensembling benefits and render low-accuracy models as having little practical use. Against this backdrop, recent work has developed quite different training techniques, such as large-scale contrastive learning, yielding competitively high accuracy on generalization and robustness benchmarks. This motivates us to revisit the assumption that models necessarily learn similar functions. We conduct a large-scale empirical study of models across hyper-parameters, architectures, frameworks, and datasets. We find that model pairs that diverge more in training methodology display categorically different generalization behavior, producing increasingly uncorrelated errors. We show these models specialize in subdomains of the data, leading to higher ensemble performance: with just 2 models (each with ImageNet accuracy ~76.5%), we can create ensembles with 83.4% (+7% boost). Surprisingly, we find that even significantly low-accuracy models can be used to improve high-accuracy models. Finally, we show diverging training methodology yield representations that capture overlapping (but not supersetting) feature sets which, when combined, lead to increased downstream performance.

An empirical study of 82 ImageNet classifiers, all within 74-78% accuracy, each paired with a fixed ResNet-50 base and
grouped by how differently it was trained (reinitialization, hyperparameters, architecture, objective, dataset). The
more the training differs, the more the errors decorrelate, the higher the two-model ensemble and the more efficiently
it converts disagreements into correct predictions; lower-accuracy models that are trained differently enough still
lift high-accuracy ones. For HIGGS: supports building the final mixture from different architectures rather than more
seeds of one (our transformer-MLP rank correlation is already lower than MLP-MLP). It is evidence about diversity, not
a recipe. Read 2026-12-19: Abstract; Secs. Model Categorization, Model Selection, Ensembling, the five results sections
on error inconsistency, ensemble efficiency, specialization and lower-accuracy models; Conclusion; App. Additional
Error Analysis.

## Claims
- **Diverging training gives uncorrelated errors.** "as we compare increasingly different training methodologies
  (``Reinit'' $\rightarrow$ ... $\rightarrow$ ``Dataset''), error inconsistency increases -- the number of examples
  where \textit{only one} model makes a correct prediction" (Sec. As training methodology diverges, l.711-736; Fig.
  `fig:comparing_models_in_ensemble`). *Shown*.
- **More inconsistency, better and more efficient ensembles.** "as uncorrelated errors increase, so does ensemble
  performance"; the conversion rate "also increases as training methods diverge" (Sec. As uncorrelated errors
  increase, l.736-762; Fig. `fig:performance_increases`). *Shown*; the left panel reports error inconsistency
  "linearly correlated with the ensemble performance improvement".
- **Two-model example.** "Relative to our base model ResNet-50 (76.5\% on ImageNet), the most differently-trained
  model ALIGN-ZeroShot (75.5\%) yields 83.4\% top-1 accuracy when ensembled, a boost of nearly 7\% accuracy"
  (l.736-762). *Shown*, one pair.
- **Specialization.** "as training methodology diverges, model specialize to different data subdomains" (Sec.
  Dissimilar training methodologies create specialized models, l.762-788); architecture changes give more
  specialization than reinitialization, but it "does not seem to correlate with specific classes", whereas dataset
  changes specialize by class groups (Sec. Model specialization depends on training methodology, l.788-806). *Shown*.
- **Lower-accuracy models can help.** ResNet-50 (76.2%) with CLIP-S-ZeroShot (63.3%) gives 77.7%; BiT-1k (82.85%)
  with only lower-accuracy models (max 77.44%) chosen greedily reaches 86.66%; "the low-accuracy models need to be
  different enough in their training methodology" (Sec. Different enough lower-accuracy models can improve accuracy,
  l.806-834; Fig. `fig:best_next`). *Shown*.
- **Calibration matters for ensembling.** "We found it necessary to calibrate all models using temperature scaling
  [...] to maximize ensemble performance" (Sec. Model Selection, l.685-699). *Stated*, no ablation read.
- **Bootstrapped deep ensembles do not help** (Sec. Different enough lower-accuracy models, l.809; also l.642): "In deep
  learning, bootstrapping has not been found to work well, since training on IID subsets of the data (with similar
  methodology) does not seem to yield ensembles that perform better than an individual model trained on the entire
  dataset". *Stated*, citing Nixon et al. (2020), which has no card here; not shown in this paper.
- **Speculation.** Why SGD does not find a single superset representation is left open: "\textit{why didn't SGD
  learn it?}" (Conclusion, l.896-916).

## Methods and algorithms
- Base model ResNet-50 with RandAugment; each ensemble is the base plus one model from a category: Reinits,
  Hyper-parameters (51 models; dropout, dropblock, learning rate, weight decay), Architectures (17; EfficientNet,
  ViT, DenseNet, VGG), Frameworks (2; SimCLR, distillation), Datasets (12; CLIP, ALIGN, BiT, trained on WIT, ALIGN
  data, JFT) (Secs. Model Categorization and Model Selection, l.664-699).
- Models restricted to 74-78% ImageNet accuracy unless stated, so ensemble gains are not due to one stronger member
  (l.685-699).
- Metrics: error inconsistency (fraction of examples where only one model is correct), relative and absolute ensemble
  accuracy, conversion rate, specialization angle $\theta$ in the confidence-confidence plot (l.711-788).
- Members calibrated with temperature scaling before ensembling (l.685-699). The ensembling rule itself was not read
  (inferred: averaging of calibrated predictions).

## Mathematical formulations
None beyond these definitions.

## Architecture
Not a method paper; members are published ImageNet models (ResNet-50, EfficientNet, ViT, DenseNet, VGG, SimCLR, CLIP,
ALIGN, BiT, MPL and others; App. Model List Per Category, l.944-1104, not read in detail).

## Training protocol and hyperparameters
- Data: ImageNet validation set used for evaluation (inferred from "ImageNet accuracy"; split not read). Unknown.
- Training of members: varies per model; not read. Unknown.
- Seeds or repeats per pair: unknown; Fig. `fig:performance_increases` shows category averages with error bars.

## Published results
- ResNet-50 (76.5%) + ALIGN-ZeroShot (75.5%): 83.4% top-1 (Sec. As uncorrelated errors increase, l.736-762).
- ResNet-50 (76.2%) + CLIP-S-ZeroShot (63.3%): 77.7%; BiT-1k (82.85%) plus lower-accuracy members (max 77.44%):
  86.66% (Sec. Different enough lower-accuracy models, l.806-834). The figure caption gives "86.7\%" and a maximum
  member accuracy of "77.9\%" (Fig. `fig:best_next`).
- No uncertainties are given for these numbers.

## Ambiguities and reproduction notes
1. Base accuracy is 76.5% in one section (l.736-762) and 76.2% in another (l.806-834); the text does not say why.
2. The greedy selection maximized accuracy on the same set it reports (l.806-834 does not mention a held-out split),
   so 86.66% is an optimistic number (our reading).
3. Classification accuracy on ImageNet with many classes; HIGGS is one binary output scored by AUC, where averaging
   two members' scores is the analogue of the ensemble and rank correlation the analogue of error consistency.

## Ideas to test
- **Architecture diversity in the final mixture.** HIGGS already shows it (E034 record, Analysis item 6, exploratory):
  rank correlation of the 2e-3 check with MLPs 0.9721-0.9773, against 0.9863 between two E028 seeds and 0.9859
  between two transformer checks; the equal-thirds mixture of two checks and E031 scored above either family alone. The paper predicts that seeds of a more different family help the mixture
  more than further seeds of one family. Cost: none in training; a registration and a few minutes of CPU on stored
  validation scores.
- **E034 and E041 as diversity.** E041 differs from E034 only in pair biases, between the paper's Hyper-parameters and
  Architectures categories; expect less decorrelation from mixing them than from mixing transformers with MLPs.
- **Calibrate before averaging.** For probability averaging the paper calibrates each member first (l.685-699); for
  AUC, averaging logits versus probabilities, or per-member temperature, is a cheap check on stored validation scores.

## Citation

```bibtex
@article{GontijoLopes2021No,
  title = {No One Representation to Rule Them All: Overlapping Features of Training Methods},
  author = {Raphael Gontijo-Lopes and Yann Dauphin and Ekin D. Cubuk},
  year = {2021},
  eprint = {2110.12899},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG},
  journal = {International Conference on Learning Representations (ICLR) 2022}
}
```

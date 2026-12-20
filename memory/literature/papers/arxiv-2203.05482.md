---
type: paper
id: arxiv:2203.05482
title: 'Model soups: averaging weights of multiple fine-tuned models improves accuracy
  without increasing inference time'
authors: [Mitchell Wortsman, Gabriel Ilharco, Samir Yitzhak Gadre, Rebecca Roelofs,
  Raphael Gontijo-Lopes, Ari S. Morcos, Hongseok Namkoong, Ali Farhadi, Yair Carmon,
  Simon Kornblith, Ludwig Schmidt]
year: 2022
venue: ICML 2022
doi: null
url: https://arxiv.org/abs/2203.05482v3
code: null
datasets: [ImageNet]
tags: [weight-averaging, model-soups, ensembles, fine-tuning, research-2026-12-19]
relevance: low
status: read
ingested: '2026-12-19'
version: v3
categories: [cs.LG, cs.CL, cs.CV]
source_sha256: 968111687116de4c6d849b03de841bf68fa68101fa0d3144d7ca6ef3dfbcaef7
bibtex_source: s2
---

## TL;DR

> Abstract (verbatim): The conventional recipe for maximizing model accuracy is to (1) train multiple models with various hyperparameters and (2) pick the individual model which performs best on a held-out validation set, discarding the remainder. In this paper, we revisit the second step of this procedure in the context of fine-tuning large pre-trained models, where fine-tuned models often appear to lie in a single low error basin. We show that averaging the weights of multiple models fine-tuned with different hyperparameter configurations often improves accuracy and robustness. Unlike a conventional ensemble, we may average many models without incurring any additional inference or memory costs -- we call the results "model soups." When fine-tuning large pre-trained models such as CLIP, ALIGN, and a ViT-G pre-trained on JFT, our soup recipe provides significant improvements over the best model in a hyperparameter sweep on ImageNet. The resulting ViT-G model, which attains 90.94% top-1 accuracy on ImageNet, achieved a new state of the art. Furthermore, we show that the model soup approach extends to multiple image classification and natural language processing tasks, improves out-of-distribution performance, and improves zero-shot performance on new downstream tasks. Finally, we analytically relate the performance similarity of weight-averaging and logit-ensembling to flatness of the loss and confidence of the predictions, and validate this relation empirically. Code is available at https://github.com/mlfoundations/model-soups.

Averages the weights of many models fine-tuned from one pre-trained initialization with different hyperparameters
("model soups"); the greedy soup adds a model only if held-out accuracy improves. On ImageNet with CLIP ViT-B/32 the
greedy soup beat the best single fine-tuned model and came close to the logit ensemble at the cost of one model. The
method relies on a shared pre-trained starting point; models trained from scratch from different initializations are
not expected to average well. For HIGGS, where every network is trained from random weights, it argues against
souping independent seeds and only supports averaging runs that share most of a trajectory. Read 2026-12-19: Abstract;
Secs. Method, Intuition and motivation, Fine-tuning CLIP and ALIGN (Table `tab:results`), Scope and limitations,
Related work on averaging model weights.

## Claims
- **Soups beat the best individual model after fine-tuning.** "averaging the weights of multiple models fine-tuned
  with different hyperparameter configurations often improves accuracy and robustness" (Abstract, l.133-144); "The
  greedy soup improves on over the best model in the hyperparameter sweep by 0.7 and 0.5 percentage points" for CLIP
  and ALIGN (Sec. Fine-tuning CLIP and ALIGN, l.471-597). *Shown*.
- **Ensembles stay ahead in distribution.** "Overall, ensembles achieve higher accuracy on ImageNet while the reverse
  is true on the distribution shifts" (Sec. Intuition and motivation, l.379-459; Fig. `fig:ose_wse_compare`).
  *Shown*.
- **Angle between solutions.** "the interpolation advantage is correlated with the angle $\phi$ and that varying the
  learning rate, seed, or data augmentation can produce solutions which are more orthogonal" (l.379-459; Fig.
  `fig:angles`). *Shown*, pairs fine-tuned from a shared initialization.
- **Shared initialization matters (reported from prior work).** The paper reports that "when training a pair of models
  from scratch on harder datasets such as ImageNet with the same hyperparameter configuration and initialization but
  different data order, interpolating weights achieves no better than random accuracy", while models that "share a
  portion of their optimization trajectory" do not lose accuracy when averaged (Sec. Related work, Averaging model
  weights, l.701-731). *Cited*, not shown in this paper.
- **Limits.** For an ImageNet-22k pre-trained model "these improvements are less substantial compared to those observed
  when fine-tuning CLIP and ALIGN"; "While ensembles improve model calibration [...] model soups do not have the same
  effect" (Sec. Scope and limitations, l.669-698). *Shown* (appendix figures).

## Methods and algorithms
- Uniform soup: average all fine-tuned weights. Greedy soup (Recipe `alg:greedy`): sort models by held-out validation
  accuracy, add each to the average only if validation accuracy does not drop. Learned soup: interpolation weights fit
  by gradient descent (appendix) (Sec. Method, l.238-336; Table `tab:methods`).
- The greedy soup uses a validation set "disjoint from the training and test sets" (l.238-336).

## Mathematical formulations
$\theta_{\mathcal{S}} = \frac{1}{|\mathcal{S}|}\sum_{i \in \mathcal{S}} \theta_i$ with
$\theta_i = \mathsf{FineTune}(\theta_0, h_i)$ (Sec. Method, l.238-336). Interpolation advantage
$\mathsf{Acc}(\frac{1}{2}\theta_1 + \frac{1}{2}\theta_2) - \frac{1}{2}(\mathsf{Acc}(\theta_1) + \mathsf{Acc}(\theta_2))$
(l.379-459).

## Architecture
CLIP ViT-B/32 and ALIGN fine-tuned on ImageNet; ViT-G/14 pre-trained on JFT-3B; text classifiers fine-tuned on GLUE
tasks (section titles; only the CLIP results were read).

## Training protocol and hyperparameters
- Fine-tuning from a pre-trained initialization with a random hyperparameter search (Sec. Fine-tuning CLIP and ALIGN,
  l.471-597). Stated. The search ranges (App. CLIP experiments, l.1159-1202) were not read: unknown here.
- "For both CLIP and ALIGN, the greedy soup selects 5 models" (l.471-597). Stated.
- Seeds: three random orders for the random-order greedy soup (Table `tab:results`); otherwise one number per method.

## Published results
Table `tab:results` (CLIP ViT-B/32 fine-tuned on ImageNet; ImageNet / distribution shifts, top-1 %): best individual
model 80.38 / 47.83; second best 79.89 / 43.87; uniform soup 79.97 / 51.45; greedy soup 81.03 / 50.75; greedy soup
(random order) 80.79 (0.05) / 51.30 (0.16); learned soup 80.89 / 51.07; learned soup (by layer) 81.37 / 50.87;
ensemble 81.19 / 50.77; greedy ensemble 81.90 / 49.44 (Sec. Fine-tuning CLIP and ALIGN, l.471-597). No uncertainty
except the random-order row. Abstract: ViT-G soup "attains 90.94\% top-1 accuracy on ImageNet" (l.133-144).

## Ambiguities and reproduction notes
1. The method text says only that the greedy soup's validation set is "disjoint from the training and test sets"
   (l.238-336); where it comes from and how many images it holds were not read.
2. The claim about training from scratch is the paper's summary of other work; this card does not support it with
   this paper's own experiments.

## Ideas to test
- **Do not soup independent HIGGS seeds.** Every E034, E041 and E028 network starts from its own random
  initialization, which is the from-scratch case the paper describes as failing; the logit or probability ensemble
  (E045) is the right tool for them.
- **Soups only along a shared trajectory (low priority).** Several short branches from one trained E034 checkpoint
  (different seeds or learning rates) could be weight-averaged; this is close to what the kept EMA already does along
  one run. Expected gain over the EMA: unknown and probably small; the paper's setting (large pre-trained models,
  ImageNet) differs from ours.

## Citation

```bibtex
@Article{Wortsman2022ModelSA,
 author = {M. Wortsman and Gabriel Ilharco and S. Gadre and Rebecca Roelofs and Raphael Gontijo-Lopes and Ari S. Morcos and Hongseok Namkoong and Ali Farhadi and Y. Carmon and Simon Kornblith and Ludwig Schmidt},
 booktitle = {International Conference on Machine Learning},
 journal = {ArXiv},
 title = {Model soups: averaging weights of multiple fine-tuned models improves accuracy without increasing inference time},
 volume = {abs/2203.05482},
 year = {2022}
}
```

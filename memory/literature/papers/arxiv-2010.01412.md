---
type: paper
id: arxiv:2010.01412
title: Sharpness-Aware Minimization for Efficiently Improving Generalization
authors: [Pierre Foret, Ariel Kleiner, Hossein Mobahi, Behnam Neyshabur]
year: 2020
venue: ICLR 2021
doi: null
url: https://arxiv.org/abs/2010.01412v3
code: null
datasets: [CIFAR-10, CIFAR-100, ImageNet]
tags: [sam, sharpness, noisy-labels, optimizer, generalization]
relevance: medium
status: read
ingested: '2026-12-14'
version: v3
categories: [cs.LG, stat.ML]
source_sha256: b6bdbe15c9755c20dcea355e54e0c1e38e2d5e3f852845f34902a6c7b0d80546
---

## TL;DR

> Abstract (verbatim): In today's heavily overparameterized models, the value of the training loss provides few guarantees on model generalization ability. Indeed, optimizing only the training loss value, as is commonly done, can easily lead to suboptimal model quality. Motivated by prior work connecting the geometry of the loss landscape and generalization, we introduce a novel, effective procedure for instead simultaneously minimizing loss value and loss sharpness. In particular, our procedure, Sharpness-Aware Minimization (SAM), seeks parameters that lie in neighborhoods having uniformly low loss; this formulation results in a min-max optimization problem on which gradient descent can be performed efficiently. We present empirical results showing that SAM improves model generalization across a variety of benchmark datasets (e.g., CIFAR-10, CIFAR-100, ImageNet, finetuning tasks) and models, yielding novel state-of-the-art performance for several. Additionally, we find that SAM natively provides robustness to label noise on par with that provided by state-of-the-art procedures that specifically target learning with noisy labels. We open source our code at \url{https://github.com/google-research/sam}.

Summary: SAM minimizes the worst-case training loss in a small neighbourhood of the weights (radius rho), approximated
by one extra gradient step per update, so each step costs two backward passes. Beyond its image-classification gains,
SAM was as robust to randomly flipped CIFAR-10 labels as dedicated noisy-label methods (40% noise: 93.4% against 68.8%
for SGD). For I002 it targets the same memorization mechanism as dropout and weight decay, at twice the cost per step
and with new optimizer code.

## Claims
- **Objective** (Sec. "Sharpness-Aware Minimization~(SAM)", Eq. `sam-loss`, l.610-690): "\min_{\boldsymbol{w}}
  L^{SAM}_\mathcal{S}(\boldsymbol{w}) + \lambda ||\boldsymbol{w}||_2^2 \text{~~~~~~where~~~~~~}
  L^{SAM}_\mathcal{S}(\boldsymbol{w}) \triangleq \max_{||\boldsymbol{\epsilon}||_p\leq \rho} L_S(\boldsymbol{w}+
  \boldsymbol{\epsilon})". *Definition*, motivated by a PAC-Bayes bound (Appendix "PAC Bayesian Generalization
  Bound").
- **Cost** (Sec. "Image Classification From Scratch", l.698): "As each SAM weight update requires two backpropagation
  operations (one to compute \hat{\boldsymbol{\epsilon}}(\boldsymbol{w}) and another to compute the final gradient),
  we allow each non-SAM training run to execute twice as many epochs as each SAM training run". *Stated*; the
  baselines were given the doubled budget.
- **Default radius** (l.698, footnote): "We found \rho=0.05 to be a solid default value". *Stated*.
- **Robustness to label noise** (Sec. "Robustness to Label Noise", l.822-825): "SAM provides a high degree of
  robustness to label noise, on par with that provided by state-of-the art procedures that specifically target
  learning with noisy labels." *Shown* (Table `tab:noisy_cifar`).
- **Smaller sub-batches for the perturbation are better** (Sec. "$m$-sharpness", l.832): "smaller values of $m$ tend to
  yield models having better generalization ability", m being the number of examples over which each perturbation is
  computed. *Shown* (Fig. `fig:msharpness`, middle).

## Methods and algorithms
Per step: compute the batch gradient g, set epsilon = rho g / ||g|| (p = 2), compute the gradient at w + epsilon and
apply it at w with the base optimizer; second-order terms dropped (Algorithm `alg:sam-algorithm`, Eq.
`eq:sam-gradient`). Any base optimizer can be used (SGD in the paper).

## Mathematical formulations
- Eq. `eq:dual-solution`: epsilon_hat(w) = rho sign(g) |g|^{q-1} / (||g||_q^q)^{1/p}; for p = 2, rho g / ||g||_2.
- Eq. `eq:sam-gradient`: grad L^SAM(w) approx grad L_S(w) evaluated at w + epsilon_hat(w).

## Architecture
Noisy-label experiments: ResNet-32 trained for 200 epochs (l.822); other experiments WideResNets, PyramidNet,
EfficientNets (Sec. "Empirical Evaluation").

## Training protocol and hyperparameters
- Label noise: CIFAR-10, "a fraction of the training set's labels are randomly flipped; the test set remains
  unmodified" (l.822); rho = 0.1 except 0.05 at 80% noise; mixup alpha in {1, 8, 16, 32}, best reported (same
  section). *Stated*. Base optimizer, lr, batch for this experiment: as in the cited protocol (*unknown* from the
  section read).
- rho tuned on {0.01, 0.02, 0.05, 0.1, 0.2, 0.5} with 10% of the training set held out (l.698). *Stated*.
- Runs: five replicas per condition with 95% confidence intervals for the from-scratch experiments (l.698); the
  noisy-label table gives single numbers (*unknown* number of runs).

## Published results
Not tabular, not HIGGS; nothing added to `benchmarks/`. Table `tab:noisy_cifar` (test accuracy % on clean CIFAR-10
test, noise 20 / 40 / 60 / 80%; their implementations, l.809-813): SGD 84.8 / 68.8 / 48.2 / 26.2; Mixup 93.0 / 90.0 /
83.8 / 70.2; Bootstrap + Mixup 93.3 / 92.0 / 87.6 / 72.0; SAM 95.1 / 93.4 / 90.5 / 77.9; Bootstrap + SAM 95.4 / 94.2 /
91.8 / 79.9.

## Ambiguities and reproduction notes
1. Label flips on a clean task, not overlapping classes (see card arxiv:1706.05394, Ambiguities 1).
2. The SGD baseline in the noisy-label table has no regularizer beyond the protocol's; whether SAM's margin survives
   against a well-tuned weight decay or dropout is not tested there.
3. With AdamW as the base optimizer the perturbation uses the raw gradient while the update is preconditioned;
   the paper's experiments use SGD, so SAM-AdamW is outside its evidence.

## Ideas to test
- **I002: SAM on the 5x512 lr-4e-3 recipe, only if the config-only arms fall short (2026-12-14).** Mechanism: flat
  solutions that resist fitting flipped labels (l.822-825), the memorization I002 shows. Cost on the M5: two forward
  and backward passes per step, about 0.6 h per 40-epoch 5x512 seed instead of 0.3 h, plus about 30 lines of optimizer
  wrapper code; per the paper's own protocol, compare against a control given the same compute (80 epochs, which for
  this recipe means a longer cosine and more overfitting, so the fair control is the 40-epoch run at equal wall-clock
  with the best decay or dropout). rho 0.05 as the start (l.698). Expected effect: uncertain at 10M rows with
  overlapping classes and an AdamW base (Ambiguities 1, 3); ranks below weight decay, dropout and symmetry
  augmentation per unit of compute.
- **I003:** SAM does not address dead layers; no direct bearing.

## Citation

```bibtex
@inproceedings{Foret2020Sharpnessaware,
  title = {Sharpness-Aware Minimization for Efficiently Improving Generalization},
  author = {Pierre Foret and Ariel Kleiner and Hossein Mobahi and Behnam Neyshabur},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year = {2021},
  eprint = {2010.01412},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG}
}
```

---
type: paper
id: arxiv:2208.08489
title: Understanding Scaling Laws for Recommendation Models
authors: [Newsha Ardalani, Carole-Jean Wu, Zeliang Chen, Bhargav Bhushanam, Adnan
    Aziz]
year: 2022
venue: null
doi: null
url: https://arxiv.org/abs/2208.08489v1
code: null
datasets: [internal Meta CTR data (5M to 5.12B training samples)]
tags: [ctr, recommender, scaling-law, learning-curve, irreducible-error, power-law-plus-constant, dlrm]
relevance: medium
status: read
ingested: '2026-12-19'
version: v1
categories: [cs.IR, cs.LG]
source_sha256: 7d9c4449d018c4492e5114b779feba915b2cbeedcc68e61bc61bf31c1dae6f15
---

## TL;DR


> Abstract (verbatim): Scale has been a major driving force in improving machine learning performance, and understanding scaling laws is essential for strategic planning for a sustainable model quality performance growth, long-term resource planning and developing efficient system infrastructures to support large-scale models. In this paper, we study empirical scaling laws for DLRM style recommendation models, in particular Click-Through Rate (CTR). We observe that model quality scales with power law plus constant in model size, data size and amount of compute used for training. We characterize scaling efficiency along three different resource dimensions, namely data, parameters and compute by comparing the different scaling schemes along these axes. We show that parameter scaling is out of steam for the model architecture under study, and until a higher-performing model architecture emerges, data scaling is the path forward. The key research questions addressed by this study include: Does a recommendation model scale sustainably as predicted by the scaling laws? Or are we far off from the scaling law predictions? What are the limits of scaling? What are the implications of the scaling laws on long-term hardware/system development?

Summary: for DLRM-style CTR models trained one epoch on 5M to 5.12B samples, test normalized entropy follows
L(x) = alpha x^-beta + gamma in data size, compute and parameters, with R^2 = 0.999 for data and compute. The constant
gamma ("the irreducible error") is fitted at 0.97-0.98 of the smallest observed normalized loss, and the data exponent
beta is 0.09-0.12. Parameter scaling is saturated; data scaling is not. For HIGGS this is the method behind question
E(iii): fit a power law plus constant to val AUC (or val log-loss) against training-set size at fixed model, and read
gamma as the limit of that model family, not the Bayes limit.

## Claims
- **Power law plus constant** (Sec. Summary, l.236): "recommendation models performance (test loss) after training for
  one epoch follows a power law plus constant relationship ($\alpha x^{-\beta} + \gamma$) with resource investment
  ... The constant $\gamma$ in the power law plus constant function identifies the limits of scaling: that is the best
  we can achieve if we can hypothetically scale resources to infinity." *Shown* (Fig. `fig:intro`, Table
  `tab:summary`).
- **Performance depends on data, weakly on parameters** (Sec. Data Scaling Efficiency, l.295): "recommendation system
  performance depends strongly on dataset size and weakly on parameter/model size ... These results imply that
  industry-scale models are operating within an overfitting regime." *Shown* (Fig. `fig:dse`).
- **Limit of scaling** (Sec. Summary, l.243): "The constant ($\gamma$) in the power-law trend captures the irreducible
  error. This implies that the best normalized test loss to achieve by scaling resources ... to infinity will saturate
  at 0.98." *Stated* from the fits.
- **Architecture shifts the curve, not its slope** (Sec. Discussion, l.485): "innovations in model architectures (e.g.
  transitioning from LSTM to Transformer) can improve the coefficient of the power-law ... and shift the curves
  downward, however they have negligible impact on the exponent" (citing Hestness et al., card arxiv:1712.00409).
  *Stated* from prior work.

## Methods and algorithms
Pareto-frontier curves over runs that scale one resource (data 5M-5.12B samples; embedding tables vertically or
horizontally, over-arch, MLP) with the others fixed; least-squares fits of alpha x^-beta + gamma (Secs. Data Scaling,
Parameter Scaling, Compute Scaling).

## Mathematical formulations
L(x) = alpha x^-beta + gamma, x in {D, P, C} (Table `tab:summary` caption, l.206-224).

## Architecture
DLRM-style model with embedding tables, MLPs and an over-arch (Sec. Model Architecture); details not read.

## Training protocol and hyperparameters
- Data: internal CTR data with timestamp, user and recommendation features (Sec. Dataset, l.543). *Stated*. Training
  sizes 5M ... 5120M samples, one epoch each, under a day on 8-16 V100s (Sec. Data Scaling, l.558-560). *Stated*.
- Metric: normalized entropy (log loss divided by the entropy of the background CTR), further normalized to the minimum
  observed NE (Sec. Performance Metric, l.549-555). *Stated*. Seeds: *unknown*.

## Published results
Table `tab:summary` (l.206-224), fits of L(x) = alpha x^-beta + gamma (normalized NE): data scaling alpha 0.07, beta
0.09-0.12, gamma 0.97-0.98, R^2 0.999, not saturated; parameter scaling alpha (0-0.5], beta 0.4-7.6, gamma 0.97-1,
R^2 0.9, saturated; compute scaling alpha 0.11, beta 0.12-0.15, gamma 0.98, R^2 0.999, not saturated.
Not HIGGS; nothing added to `benchmarks/`.

## Ambiguities and reproduction notes
1. A block headed "Summary of Scaling Laws" (l.260-281) with other constants (gamma about 0.77, "R-squared = ???") sits
   inside `\if 0 ... \fi` in the source and is not part of the paper; the numbers above are from the compiled Summary
   (l.232-258) and Table `tab:summary`.
2. gamma is "irreducible" only for the model family and one-epoch protocol fitted; it is an extrapolation, not a
   measured Bayes limit. The fitted range of x spans three orders of magnitude; HIGGS allows about 1.5 (0.3M-10M rows).
3. The metric is a normalized log loss, not AUC; a power law plus constant in AUC has no published support here.
4. The alpha, beta and gamma of Table `tab:summary` are "parameters of the pareto frontier curve fit" (caption, l.222):
   the data exponents describe the best model size at each data size (`fig:dse` caption, l.289, "pareto optimal curve"),
   not a model of fixed size. Line numbers corrected on 2026-12-20 (reference check of E047's report).

## Ideas to test
- **Data-scaling curve for E(iii), cheap headroom estimate.** Train E035's MLP recipe (or E034's transformer) on the
  first 0.31M, 0.625M, 1.25M, 2.5M, 5M and 10M training rows with a fixed number of optimizer steps or epochs to
  convergence, read the kept-EMA val log-loss and AUC, and fit alpha n^-beta + gamma. gamma bounds what more data of
  the same kind would give that model; the gap between the 10M point and gamma is the data-limited headroom. With the
  smaller subsets trained for more epochs, the total cost is about 1-2 E035 runs. This measures a model-family limit,
  not the Bayes AUC; it cannot show that 0.95 is reachable, only how much of the remaining gap more data would close.

  Done as E047 (2026-12-20): the MLP at 0.31M-10M and the transformer at 1.25M-10M rows, 40 epochs at every size, the
  decay scaled with the rows, twin-free validation AUC. From 5M to 10M rows the MLP gained +0.00923 and the transformer
  +0.00354; the MLP's gamma is not identified (0.95 at 299 to 2,141 times the rows under the fit with gamma = 0, about
  45 times under the free fit; the exponent 0.113 is of all of 1 - AUC and not comparable with this paper's NE
  exponents), and the transformer's fit levels off at 0.914 (0.911 to 0.921, one seed per size below 10M) (E047, Results
  and Analysis).

## Citation

```bibtex
@article{Ardalani2022Understanding,
  title = {Understanding Scaling Laws for Recommendation Models},
  author = {Newsha Ardalani and Carole-Jean Wu and Zeliang Chen and Bhargav Bhushanam and Adnan Aziz},
  year = {2022},
  eprint = {2208.08489},
  archivePrefix = {arXiv},
  primaryClass = {cs.IR}
}
```

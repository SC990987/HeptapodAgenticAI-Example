---
type: paper
id: arxiv:2008.13535
title: 'DCN V2: Improved Deep & Cross Network and Practical Lessons for Web-scale
  Learning to Rank Systems'
authors: [Ruoxi Wang, Rakesh Shivanna, Derek Z. Cheng, Sagar Jain, Dong Lin, Lichan
    Hong, Ed H. Chi]
year: 2020
venue: In Proceedings of the Web Conference 2021 (WWW '21)
doi: 10.1145/3442381.3450078
url: https://arxiv.org/abs/2008.13535v2
code: null
datasets: [Criteo (45M rows; 13 continuous + 26 categorical), MovieLens-1M (740k),
  synthetic polynomials]
tags: [ctr, recommender, cross-network, feature-interaction, multiplicative-interactions,
  auc, tuned-baselines]
relevance: medium
status: read
ingested: '2026-12-19'
version: v2
categories: [cs.IR, cs.LG, stat.ML]
source_sha256: 01b54ebd55ce96d27714971520d6566f8d73b102150f571d993410f029e6ad9d
bibtex_source: s2
---

## TL;DR


> Abstract (verbatim): Learning effective feature crosses is the key behind building recommender systems. However, the sparse and large feature space requires exhaustive search to identify effective crosses. Deep & Cross Network (DCN) was proposed to automatically and efficiently learn bounded-degree predictive feature interactions. Unfortunately, in models that serve web-scale traffic with billions of training examples, DCN showed limited expressiveness in its cross network at learning more predictive feature interactions. Despite significant research progress made, many deep learning models in production still rely on traditional feed-forward neural networks to learn feature crosses inefficiently. In light of the pros/cons of DCN and existing feature interaction learning approaches, we propose an improved framework DCN-V2 to make DCN more practical in large-scale industrial settings. In a comprehensive experimental study with extensive hyper-parameter search and model tuning, we observed that DCN-V2 approaches outperform all the state-of-the-art algorithms on popular benchmark datasets. The improved DCN-V2 is more expressive yet remains cost efficient at feature interaction learning, especially when coupled with a mixture of low-rank architecture. DCN-V2 is simple, can be easily adopted as building blocks, and has delivered significant offline accuracy and online business metrics gains across many web-scale learning to rank systems at Google.

Summary: DCN-V2's cross layer x_{l+1} = x_0 ⊙ (W_l x_l + b_l) + x_l builds explicit polynomial feature crosses (order
l+1 after l layers). On synthetic polynomials of uniform inputs, ReLU MLPs fit second-order monomials poorly even when
large (RMSE 4.7e-3 to 7.8e-2 against 1e-7 or less for one cross layer, Table `tab:2nd-order`). On Criteo, with every
baseline tuned and five runs each, DCN-V2 reads test AUC 0.8115 ± 0.00007 against 0.8098 ± 0.00006 for the tuned DNN
(+0.0017), while the older interaction models sit within 0.0003 of the DNN (Table `tab:baseline_comparison`). For HIGGS,
whose physics features are products and ratios of kinematic quantities, this is the clearest published case where an
explicit multiplicative layer beats a tuned MLP on millions of rows; its inputs, though, were mostly categorical
embeddings.

## Claims
- **ReLU MLPs are inefficient at monomials** (Sec. RQ1, l.668): "DNN's performance remains poor even with a wider and
  deeper structure (layer sizes [200, 200] for $f_1$ and $f_2$, [1024, 512, 256] for $f_3$). This suggests the
  inefficiency of DNN in modeling monomial patterns." *Shown* (Table `tab:2nd-order`, mean RMSE over 5 runs; noise-free
  synthetic targets, x uniform on [-1, 1]).
- **A tuned DNN is a tough baseline** (Sec. RQ3, l.915): "To our surprise, DNN performed neck to neck with most
  baselines and even outperformed certain models." *Shown* (Table `tab:baseline_comparison`).
- **Integration with a DNN closes the gaps** (Sec. RQ3, l.903): "When integrating the feature cross learning component
  with a DNN, the advantage of higher-order methods is less pronounced, and the performance gap among all the models
  are closing up on Criteo ... This suggests the importance of implicit feature interactions and the power of a
  well-tuned DNN model." *Shown*.
- **DCN-V2 beats the tuned DNN** (Sec. RQ3, l.908): "{DCN-V2} achieved the best performance (0.001 considered to be
  significant on Criteo ...) by explicitly modeling up to 3rd-order crosses beyond those implicit ones from DNN."
  *Shown*: 0.8115 (7.1e-5) against 0.8098 (5.9e-5), five runs each.
- **Cross layers alone beat ReLU layers at equal parameters** (Sec. Can Cross Layers Replace ReLU layers?, l.968):
  "the best performance per memory limit was also achieved by the cross network". *Shown* (Table `tab:logloss_memory`;
  single numbers, Criteo).

## Methods and algorithms
Cross network (Eq. `eq:cross_layer`) stacked on or parallel to a ReLU DNN; a low-rank mixture-of-experts variant
(DCN-Mix) to cut cost by about 30% (Sec. Cost-Effective Mixture of Low-Rank DCN). Bias and residual terms keep all
crosses up to the maximal order (Sec. RQ1, "Role of each component").

## Mathematical formulations
Cross layer (Eq. `eq:cross_layer`, l.291-294): $\vecx_{l+1} = \vecx_0 \odot (W_l \vecx_l + \vecb_l) + \vecx_l$, with
$W_l \in \mathbb{R}^{d \times d}$. With W = 1 w^T it falls back to the original DCN (l.307).

## Architecture
Best Criteo setting: DNN (2 layers, 768 units) with 2 stacked cross layers; DCN-Mix (2, 512) with 3 layers, 4 experts,
total rank 258 (Table `tab:baseline_comparison`). *Stated*.

## Training protocol and hyperparameters
- Data: Criteo, first 6 days for training, last day split equally into validation and test; 13 continuous features
  log-normalized (log(x+4) for feature 2, log(x+1) for the others), 26 categorical features embedded (Sec. Datasets,
  l.790). *Stated*.
- Optimizer: Adam, batch 512 (128 for MovieLens), He-normal init, gradient clipping at norm 10, EMA of the parameters
  with decay 0.9999 (Sec. Implementation Details, l.848). *Stated*.
- Tuning: lr 1e-4 to 1e-1 log scale, then 1e-4 to 5e-4 linear; training steps in {150k, ..., 300k}; 1-4 hidden layers
  of 562-1024 units; L2 in {0, 3e-5, 1e-4}; model-specific grids; parameter cap 5 x 1024^2 (l.852-855). *Stated*.
- Runs: "we report the mean and stddev out of 5 independent runs for the best configuration" (l.850). *Stated*.
- Selection: best configuration on validation, reported on test (*inferred* from the split description and l.850).

## Published results
Test AUC on Criteo, mean (stddev) over 5 runs, Table `tab:baseline_comparison` (l.920-960): PNN 0.8099 (6.1e-4);
DeepFM 0.8099 (1.5e-4); DLRM 0.8092 (3.1e-4); xDeepFM 0.8099 (1.8e-4); AutoInt+ 0.8101 (2.6e-5); DCN 0.8099 (1.7e-4);
DNN 0.8098 (5.9e-5); DCN-V2 0.8115 (7.1e-5); DCN-Mix 0.8112 (9.8e-5); CrossNet alone 0.8107 (2.4e-4).
MovieLens-1M AUC: DNN 0.8929 (2.3e-4); DCN-V2 0.8950 (2.7e-4); DCN-Mix 0.8964 (2.9e-4).
Fixed memory (Table `tab:logloss_memory`, l.985-995), Criteo AUC CrossNet vs DNN: 0.8096 vs 0.8091 (7.9e5 params) up to
0.8106 vs 0.80961 (2.6e6).
Synthetic (Table `tab:2nd-order`, l.672-690), RMSE: f_3 (100 inputs, 100 random pair products) DCN-V2 6.7e-7, DNN 1
layer 2.7e-1, DNN [1024, 512, 256] 7.8e-2.
Not HIGGS: nothing added to `benchmarks/`.

## Ambiguities and reproduction notes
1. The DCN-V2 gain over the DNN (+0.0017) is larger than in the independent BARS benchmark, where DCN (v1) and the DNN
   are within 0.0004 (card arxiv:2009.05794); the BARS v8 tables read here do not include DCN-V2, and FinalMLP's tuned
   comparison puts DCNv2 at 81.42% against 81.37% for an MLP alone (card arxiv:2304.00902), about +0.0005. The size of
   the gain therefore depends on who tunes the baseline.
2. The synthetic advantage is for exact, noise-free polynomials of bounded inputs. HIGGS's physics features are
   products of momenta with cosh and cos of angle differences, which are not low-order polynomials of the 21 raw columns
   (pT, eta, phi), so the synthetic result is suggestive only.
3. Criteo's interactions are mostly between categorical embeddings (39 fields); the paper's RQ2 used "only the
   categorical features" (l.858).

## Ideas to test
- **Cross layers beside E035's MLP (DCN-V2 "parallel" or "stacked") on HIGGS: modest prior, cheap.** A 3-layer full-rank
  cross network on the 28 inputs adds 3 x 28 x 28 weights, negligible next to a 5x512 MLP, so a screen costs about one
  E035 run per seed. Expected gain: unknown; the best published analogue is +0.0017 on Criteo against a tuned DNN
  (Table `tab:baseline_comparison`), and other tuned comparisons put it near +0.0005 (Ambiguity 1). The object
  transformer with pair features (E041) tests multiplicative physics interactions more directly; if E041 beats E034,
  cross layers on the MLP become a cheap way to test whether the MLP lacks the same products.

## Citation

```bibtex
@InProceedings{Wang2020DCNVI,
 author = {Ruoxi Wang and Rakesh Shivanna and Derek Z. Cheng and Sagar Jain and Dong Lin and Lichan Hong and Ed H. Chi},
 booktitle = {Proceedings of the Web Conference 2021},
 title = {DCN V2: Improved Deep \& Cross Network and Practical Lessons for Web-scale Learning to Rank Systems},
 year = {2021}
}
```

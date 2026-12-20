---
type: paper
id: arxiv:2403.02545
title: 'Wukong: Towards a Scaling Law for Large-Scale Recommendation'
authors:
- Buyun Zhang
- Liang Luo
- Yuxin Chen
- Jade Nie
- Xi Liu
- Daifeng Guo
- Yanli Zhao
- Shen Li
- Yuchen Hao
- Yantao Yao
- Guna Lakshminarayanan
- Ellie Dingqiao Wen
- Jongsoo Park
- Maxim Naumov
- Wenlin Chen
year: 2024
venue: ICML 2024
doi: null
url: https://arxiv.org/abs/2403.02545v4
code: null
datasets: [internal (146B rows, 720 features), Criteo Terabyte, Frappe, MicroVideo,
  MovieLens Latest, KuaiVideo, TaobaoAds]
tags: [ctr, recommender, scaling-law, factorization-machine, feature-interaction,
  auc]
relevance: medium
status: read
ingested: '2026-12-19'
version: v4
categories: [cs.LG, cs.AI]
source_sha256: 38c350305ef45445b315c7c92344be9181556f052a60f824580b3e7f8d0217fc
bibtex_source: s2
---

## TL;DR


> Abstract (verbatim): Scaling laws play an instrumental role in the sustainable improvement in model quality. Unfortunately, recommendation models to date do not exhibit such laws similar to those observed in the domain of large language models, due to the inefficiencies of their upscaling mechanisms. This limitation poses significant challenges in adapting these models to increasingly more complex real-world datasets. In this paper, we propose an effective network architecture based purely on stacked factorization machines, and a synergistic upscaling strategy, collectively dubbed Wukong, to establish a scaling law in the domain of recommendation. Wukong's unique design makes it possible to capture diverse, any-order of interactions simply through taller and wider layers. We conducted extensive evaluations on six public datasets, and our results demonstrate that Wukong consistently outperforms state-of-the-art models quality-wise. Further, we assessed Wukong's scalability on an internal, large-scale dataset. The results show that Wukong retains its superiority in quality over state-of-the-art models, while holding the scaling law across two orders of magnitude in model complexity, extending beyond 100 GFLOP/example, where prior arts fall short.

Summary: Wukong stacks factorization-machine blocks over per-feature embeddings and scales them up. On a 146B-row
internal dataset with 720 features, trained in one pass, its quality improves by about 0.1% LogLoss per quadrupling of
compute over two orders of magnitude, while DLRM, FinalMLP and AFN+ plateau and DCNv2 and AutoInt+ become unstable when
scaled. On the public sets it leads by a few 1e-4 AUC (Criteo Terabyte 0.8106 against 0.8100 for MaskNet). For HIGGS the
scaling law does not transfer: it needs fresh data for every step (146B one-pass examples) and hundreds of embedded
features, where HIGGS has 10M rows, 28 dense columns and a model that already overfits when widened (I002).

## Claims
- **A recommendation scaling law over two orders of magnitude** (Sec. Results, internal dataset, l.916-918): "\wukong
  holds its scaling law across two orders of magnitude in model complexity -- approximately translating to a 0.1\%
  improvement for every quadrupling of complexity." Fitted curve "y = -100 + 99.56x^{0.00071}" (l.915). *Shown* (Fig.
  `fig:scaling`), single runs per configuration.
- **Baselines plateau or break when scaled** (l.919-923): "AFN+, DLRM and FinalMLP tend to reach a plateau after a
  certain complexity level, while AutoInt+, DCNv2 and MaskNet failed to further enhance quality"; DCNv2 "consistently
  faced significant training instability issue when further scaled up". FinalMLP "starts to saturate beyond 36
  \gflop" and DLRM "beyond 31 \gflop" (Model-Specific Scaling). *Shown*.
- **Larger models are more data-efficient; no convergence within 146B examples** (App. Scaling Law on Training Data
  Volume, l.1286-1290): "large models are more data-efficient ... all \wukong models have consistently improved their
  model quality up to the end of 146B data ... the dataset size is still far less for the large model to converge".
  *Shown* (Fig. `fig:ne-data`), one pass over the data.
- **Public datasets** (Sec. Results, l.830): "\wukong is able to achieve state-of-the-art results in terms of AUC across
  all public datasets." *Shown* (Table `tab:eval-public`), margins of 0-0.004 AUC, no spread reported.

## Methods and algorithms
Embedding layer turns categorical and dense inputs into n embeddings of a common dimension d (dense inputs through an
MLP, Sec. Embedding Layer, l.405-409); an interaction stack of factorization-machine blocks (FMB) and linear compress
blocks (LCB) with residuals; scaling by more layers first, then wider FMB/LCB outputs (Sec. Scaling, l.579-595).

## Mathematical formulations
Fitted quality-vs-compute curve on the internal task (l.915): y = -100 + 99.56 x^0.00071 (quality in % improvement, x
the compute complexity).

## Architecture
Stacked FMB + LCB layers over X_0 in R^{n x d}; embedding dimension 160 on the internal dataset (Sec. Training, l.889).

## Training protocol and hyperparameters
- Internal: Adam lr 0.04, beta1 0.9, beta2 1 for the dense part; row-wise Adagrad lr 0.04 for embedding tables; global
  batch 262,144; online (one-pass) training; 128-256 H100 GPUs per run (Sec. Training, l.887-893). *Stated*.
- Public: grid search with "nearly 3000 individual runs" in total (eval section source, l.77 of
  `Sections/eval.tex`); AUC is the tuning metric (Sec. Metrics, l.803). *Stated*. Seeds and spread: *unknown* (no ± in
  Table `tab:eval-public`).
- Criteo Terabyte: the last day is the test set (Sec. Datasets). *Stated*.

## Published results
Table `tab:eval-public` (`Tables/public.tex`), test AUC, Criteo Terabyte: AFN+ 0.8023; AutoInt+ 0.8073; DCNv2 0.8096;
DLRM 0.8076; FinalMLP 0.8096; MaskNet 0.8100; xDeepFM 0.8084; Wukong 0.8106. KuaiVideo: MaskNet 0.7376, Wukong 0.7414.
Frappe and MovieLens Latest: Wukong ties FinalMLP (0.9868, 0.9723).
Internal: "over 0.2\% improvement in LogLoss" over all baselines across complexity levels (l.916). No plain-DNN baseline
in either table. Not HIGGS: nothing added to `benchmarks/`.

## Ambiguities and reproduction notes
1. "Quality" on the internal dataset is a relative LogLoss/NE improvement read off figures; no absolute numbers or
   seeds are given.
2. No tuned plain MLP appears in the public comparison, so the gain over the HIGGS-like baseline (a tuned MLP) is not
   measured here; FinalMLP, the closest, ties or trails Wukong by 0.0000-0.0025 AUC on the public sets.
3. The scaling is in a one-pass, effectively infinite-data regime. Whether any of it survives multi-epoch training on a
   fixed 10M-row dataset is not addressed; the related one-epoch overfitting of CTR models is on card arxiv:2209.06053.

## Ideas to test
- **None for HIGGS.** The scaling result requires new data per step and many embedded features; HIGGS's MLP already
  memorizes when widened or trained longer (I002, I006), and its 28 dense inputs give an FM stack little to factorize.
  Record as "not recommended" for the scaling question.

## Citation

```bibtex
@InProceedings{Zhang2024WukongTA,
 author = {Buyun Zhang and Liang Luo and Yuxin Chen and Jade Nie and Xi Liu and Daifeng Guo and Yanli Zhao and Shen Li and Yuchen Hao and Yantao Yao and Guna Lakshminarayanan and Ellie Dingqiao Wen and Jongsoo Park and Maxim Naumov and Wenlin Chen},
 booktitle = {International Conference on Machine Learning},
 title = {Wukong: Towards a Scaling Law for Large-Scale Recommendation},
 year = {2024}
}
```

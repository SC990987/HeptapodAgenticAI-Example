---
type: paper
id: arxiv:2506.05584
title: 'TabFlex: Scaling Tabular Learning to Millions with Linear Attention'
authors: [Yuchen Zeng, Tuan Dinh, Wonjun Kang, Andreas C Mueller]
year: 2025
venue: ICML 2025
doi: null
url: https://arxiv.org/abs/2506.05584v1
code: null
datasets: [TabZilla hard benchmark, OpenML higgs 98050-row subset, poker-hand 1025009
    rows, TuneTables test sets incl. higgs 67557-row subset]
tags: [tabpfn, tabular-foundation-model, in-context-learning, linear-attention, scaling,
  higgs-small-subset]
relevance: medium
status: read
ingested: '2026-12-19'
version: v1
categories: [cs.LG]
source_sha256: 063565696218f49fee83f7dca4d7f2b48e2d71a31bf57de965c2cd3a0a74e3ae
bibtex_source: s2
---

## TL;DR


> Abstract (verbatim): Leveraging the in-context learning (ICL) capability of Large Language Models (LLMs) for tabular classification has gained significant attention for its training-free adaptability across diverse datasets. Recent advancements, like TabPFN, excel in small-scale tabular datasets but struggle to scale for large and complex datasets. Our work enhances the efficiency and scalability of TabPFN for larger datasets by incorporating linear attention mechanisms as a scalable alternative to complexity-quadratic self-attention. Our model, TabFlex, efficiently handles tabular datasets with thousands of features and hundreds of classes, scaling seamlessly to millions of samples. For instance, TabFlex processes the poker-hand dataset with over a million samples in just 5 seconds. Our extensive evaluations demonstrate that TabFlex can achieve over a 2x speedup compared to TabPFN and a 1.5x speedup over XGBoost, outperforming 25 tested baselines in terms of efficiency across a diverse range of datasets. Furthermore, TabFlex remains highly effective on large-scale datasets, delivering strong performance with significantly reduced computational costs, especially when combined with data-efficient techniques such as dimensionality reduction and data sampling.

Summary: TabFlex replaces TabPFN's softmax attention with linear attention so the context can hold up to about a
million rows (poker-hand, 1,025,009 rows, AUC 0.84 in 4.88 s). On the 98,050-row OpenML higgs subset it reads AUC 0.76
against 0.72 for TabPFN and 0.79 for the fifth-best TabZilla baseline (Table `tab:tabzilla4`). For HIGGS: the route to
large contexts exists, but at 98K rows it already trails trained baselines; no full-HIGGS result.

## Claims
- **Million-row contexts in seconds** (Abstract, l.640): "\ours{} processes the \texttt{poker-hand} dataset with more
  than a million samples in just 5 seconds." *Shown* (Table `tab:tabzilla4`, l.1208: 4.88 s).
- **Comparable to baselines on hard datasets, faster** (caption of Table `tab:tabzilla4`): "\ours{} significantly
  outperforms \tabpfn{} on these datasets, achieving comparable performance to other baselines while maintaining
  exceptional speed." *Shown*; "comparable" means against the fifth-best baseline per dataset.
- **Linear attention, not sliding windows, makes long contexts work** (Table in Sec. Comparison with Other Attention
  Variant, l.1476-1486): AUC on Higgs (98,050 rows) 0.39 with sliding-window attention against 0.76 with linear
  attention. *Shown*.
- **Subsampling preserves performance on smaller sets** (Sec. Incorporating Data-Efficient Techniques, l.1340): "the
  original performance can be preserved with only 20\% of training data". *Shown* (Fig. `fig:ab_sampling`) on datasets
  with under 100 features.

## Methods and algorithms
TabPFN-style in-context learning (training rows as context, test rows as queries, one forward pass) with non-causal
linear attention (Secs. Softmax Attention vs. Linear Attention; Scaling TabPFN for Large Datasets; not read in detail);
TabZilla's protocol for baselines (Sec. Experimental Setup, l.1093).

## Mathematical formulations
Linear attention (Sec. Softmax Attention vs. Linear Attention); not copied.

## Architecture
Not read in detail.

## Training protocol and hyperparameters
- Evaluation: TabZilla setup and splits (l.1093); "Baseline results are summarized by the 5th highest AUC and the 5th
  lowest runtime for each dataset" (caption of Table `tab:tabzilla4`). *Stated*.
- Seeds and spread: *unknown* from the sections read.

## Published results
Table `tab:tabzilla4` (l.1192-1216), AUC (5th best baseline / TabPFN / TabFlex) and time in s: higgs (98,050 rows, 28
features) 0.79 / 0.72 / 0.76, 3.46 / 2.82 / 4.92 s; poker-hand (1,025,009 rows) 0.54 / 0.72 / 0.84, 504.52 / 15.36 /
4.88 s.
Table `tab:tunetables` (Appendix Additional Comparison with TuneTables, l.2160), accuracy on a 67,557-row higgs subset:
TabPFN .671, TuneTables .714 (30 tuning iterations, sourced from the TuneTables paper), TabFlex .691 (no tuning).
Not full HIGGS; nothing added to `benchmarks/`.

## Ambiguities and reproduction notes
1. The higgs entry is the 98K OpenML subset; no number at 1M or 10M HIGGS rows is given.
2. "5th best" is a moving reference: the strongest baselines on higgs are above 0.79 and are not named in this table.

## Ideas to test
- **None.** At 98K HIGGS rows the in-context model trails trained baselines by 0.03 AUC (Table `tab:tabzilla4`), and
  this project's trained networks gain from every one of the 10M rows.

## Citation

```bibtex
@InProceedings{Zeng2025TabFlexST,
 author = {Yuchen Zeng and Tuan Dinh and Wonjun Kang and Andreas C Mueller},
 booktitle = {International Conference on Machine Learning},
 title = {TabFlex: Scaling Tabular Learning to Millions with Linear Attention},
 year = {2025}
}
```

---
type: paper
id: arxiv:2502.05564
title: 'TabICL: A Tabular Foundation Model for In-Context Learning on Large Data'
authors: [Jingang Qu, David Holzmüller, Gaël Varoquaux, Marine Le Morvan]
year: 2025
venue: ICML 2025
doi: null
url: https://arxiv.org/abs/2502.05564v2
code: null
datasets: [TALENT (200 classification datasets; 171 with at most 10 classes)]
tags: [tabular-foundation-model, in-context-learning, tabpfn, scaling, large-data]
relevance: medium
status: read
ingested: '2026-12-19'
version: v2
categories: [cs.LG, cs.AI]
source_sha256: d60a95482e4ee4a36bc5945c84cfee165bfa824b1024420d403bbda676832d89
bibtex_source: s2
---

## TL;DR


> Abstract (verbatim): The long-standing dominance of gradient-boosted decision trees on tabular data is currently challenged by tabular foundation models using In-Context Learning (ICL): setting the training data as context for the test data and predicting in a single forward pass without parameter updates. While TabPFNv2 foundation model excels on tables with up to 10K samples, its alternating column- and row-wise attentions make handling large training sets computationally prohibitive. So, can ICL be effectively scaled and deliver a benefit for larger tables? We introduce TabICL, a tabular foundation model for classification, pretrained on synthetic datasets with up to 60K samples and capable of handling 500K samples on affordable resources. This is enabled by a novel two-stage architecture: a column-then-row attention mechanism to build fixed-dimensional embeddings of rows, followed by a transformer for efficient ICL. Across 200 classification datasets from the TALENT benchmark, TabICL is on par with TabPFNv2 while being systematically faster (up to 10 times), and significantly outperforms all other approaches. On 53 datasets with over 10K samples, TabICL surpasses both TabPFNv2 and CatBoost, demonstrating the potential of ICL for large data. Pretraining code, inference code, and pre-trained models are available at https://github.com/soda-inria/tabicl.

Summary: TabICL is a TabPFN-style in-context model whose column-then-row embedding lets the context reach 500K rows
(pretrained on synthetic tables of at most 60K rows). On the TALENT benchmark (64/16/20 splits, datasets far smaller
than HIGGS) it ranks with TabPFNv2 above tuned baselines. It does not report HIGGS and stops 20 times short of this
project's 10M training rows; the 500K-row case needed about 120GB of CPU memory.

## Claims
- **Context size** (Abstract, l.176): "pretrained on synthetic datasets with up to 60K samples and capable of handling
  500K samples on affordable resources." And (Introduction, l.202): "In practice, TabICL handles up to 500K samples and
  500 features with around 20GB of GPU memory". *Shown* as a memory measurement (Appendix, l.796), not as accuracy at
  500K rows.
- **Memory at 500K rows** (Appendix, l.796): "the computation requires less than 14GB of GPU memory. The CPU memory
  usage reaches approximately 120GB, which, however, can be significantly reduced through optional disk offloading via
  memory mapping." *Shown*.
- **Strong at large samples** (Sec. Results, l.396): "this demonstrates that foundation models can compete with the best
  deep learning or tree-based models, even in large-sample regimes where the latter have the most potential." *Shown* as
  ranks against sample size (Fig. `fig:mf_n_samples`, figure only, no table), within TALENT's size range.
- **Outlook** (l.452): "even with large data, pre-training induces implicit priors that give in-context transformers a
  competitive advantage." *Asserted* beyond the sizes tested.

## Methods and algorithms
Column-wise set-transformer embedding of each feature's distribution, row-wise attention with RoPE to a fixed-size row
token, then dataset-wise in-context learning over row tokens (Sec. The TabICL Architecture). 32-member test-time
ensemble over column and class shuffles and preprocessors (Sec. Benchmark, l.374).

## Mathematical formulations
Not needed for this project.

## Architecture
See Methods; not read in detail.

## Training protocol and hyperparameters
- Benchmark: TALENT, splits "64\% training, 16\% validation, and 20\% test data" (Sec. Benchmark, l.370). *Stated*.
- TabICL and TabPFNv2 trained on the training rows only; TabPFNv2 subsampled to 30K rows (l.374). *Stated*.
- Baselines are single tuned models, not ensembles (l.372, Limitations l.444-446). *Stated*.

## Published results
No HIGGS result. Results are ranks and relative accuracies in figures (`fig:rel_imp_over_mlp`, `fig:cdd_all`,
`fig:mf_n_samples`); no numbers copied.

## Ambiguities and reproduction notes
1. The largest TALENT dataset sizes are not stated in the sections read; "large" in Fig. `fig:mf_n_samples` is within
   TALENT's range, far below 10M rows.
2. Limitation (2), l.444: RoPE breaks column-permutation invariance.

## Ideas to test
- **None for full HIGGS.** The context ceiling (500K rows, 120GB CPU memory at 500 features) is 20 times below the
  training set, and the in-context model cannot learn from the remaining rows. A subsampled-context member for an
  ensemble would need its own validation screen; no evidence suggests it would reach 0.89.

## Citation

```bibtex
@InProceedings{Qu2025TabICLAT,
 author = {Jingang Qu and David Holzmüller and Gaël Varoquaux and Marine Le Morvan},
 booktitle = {International Conference on Machine Learning},
 title = {TabICL: A Tabular Foundation Model for In-Context Learning on Large Data},
 year = {2025}
}
```

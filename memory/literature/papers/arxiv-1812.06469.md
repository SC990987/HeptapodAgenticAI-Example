---
type: paper
id: arxiv:1812.06469
title: The Adverse Effects of Code Duplication in Machine Learning Models of Code
authors: [Miltiadis Allamanis]
year: 2018
venue: Proceedings of the 2019 ACM SIGPLAN International Symposium on New Ideas, New
  Paradigms, and Reflections on Programming and Software (Semantic Scholar record)
doi: null
url: https://arxiv.org/abs/1812.06469v6
code: https://github.com/Microsoft/near-duplicate-code-detector
datasets: [JavaScript-150k, Java-Large, Python docstrings, Concode, C#-19, Java GitHub
    Corpus]
tags: [duplicates, train-test-overlap, leakage, deduplication, reweighting, memorization,
  model-capacity, evaluation]
relevance: high
status: read
ingested: '2026-12-18'
version: v6
categories: [cs.SE, cs.LG]
source_sha256: 7e24587140cffd85b5abb5cac58a01caac6541e0cc6366960e983de5d4f7a22e
bibtex_source: s2
---

## TL;DR

> Abstract (verbatim): The field of big code relies on mining large corpora of code to perform some learning task. A significant threat to this approach has been recently identified by Lopes et al. (2017) who found a large amount of near-duplicate code on GitHub. However, the impact of code duplication has not been noticed by researchers devising machine learning models for source code. In this work, we explore the effects of code duplication on machine learning models showing that reported performance metrics are sometimes inflated by up to 100% when testing on duplicated code corpora compared to the performance on de-duplicated corpora which more accurately represent how machine learning models of code are used by software engineers. We present a duplication index for widely used datasets, list best practices for collecting code corpora and evaluating machine learning models on them. Finally, we release tools to help the community avoid this problem in future research.

Summary: the most complete treatment of the I007 situation in another field. It splits a metric into an unbiased
part and a duplication bias (Eq. `eq:duplicationf`), names the four train/test combinations (biased or deduplicated
training; test with or without cross-set and in-test duplicates), measures each on a language model and four other
models, finds the effect grows with model capacity, and recommends deduplicating, or down-weighting duplicate groups
to one sample, in training and evaluation.

## Claims

- **Duplication bias of an estimate** (Sec. Duplication Bias, l.300-348, Eq. `eq:duplicationf`): an average metric
  splits into (1-d) times the unbiased estimate plus d times a duplication bias, where d is "the proportion of the
  samples in the dataset that are duplicated". "the larger the duplication factor $d$, the larger the effect of the
  duplication bias $\beta.$" *Derivation*.
- **Two effects** (same section): "the duplication bias in the training loss causes a model to overweight some training
  samples (the in-train duplicates). During testing, the duplication bias will skew the reported performance metric.
  Furthermore, we expect cross-set duplicates to artificially improve any metric [...] giving the illusion that the
  model generalizes, where in fact it memorized duplicates." *Argued*, then measured below.
- **Which comparison isolates the effect** (Sec. Terminology, l.668-733): "comparison between the cross-set biased
  (\partrep) and unbiased test (\userfacing) is technically correct. This is because when training a model on
  (slightly) different datasets, there is no method that can distinguish between a model's capacity to learn from more
  (but duplicated) data and the effect of duplication." In-test duplicates add an arbitrary bias but "empirically it is
  always very close to the cross-set biased test metrics". *Stated and shown*.
- **Size of the effect** (Sec. Performance, l.799-841, Table `tbl:userImpact`): "The relative difference
  ($\Delta(\userfacing,~\partrep)$) ranges from a few percentage points to halved performance." Identifier metrics,
  the sparse ones, are hit hardest. *Shown*, 5 runs.
- **Capacity** (Sec. Model Capacity and Impact on Code Duplication, l.841-880, Fig. `fig:capacity`): "models that have
  larger capacity tend to be more heavily affected by code duplication" and "Comparison of different models under code
  duplication may not be indicative of their real performance [...] some models, having more capacity, can take better
  ``advantage'' of code duplication and report improved results only because they are able to better memorize the
  duplicated cross-set samples." *Shown* for one model family (embedding width varied), figure only.
- **Deduplicated training** (Sec. Analysis of Results, l.1016-1051): "training models with a biased dataset
  (\userfacing) almost always results in worse performance compared to training each model in an unbiased fashion (e.g.
  without duplicates, \idealworld)". *Shown with exceptions* (JsNice; see Published results and Ambiguities 2).
- **Recommendations** (Sec. Best Practices, l.1071-1119): deduplicate when the target distribution has no duplicates
  ("Does the distribution over which we expect the tool to be used contain duplicates? If not, then deduplication needs
  to be performed."); include "na{\"i}ve memorization methods in their baselines (e.g. $k$ nearest neighbors). If these
  baselines perform ``too well'' compared to other widely-used models, this can indicate a duplication issue."; and
  "An alternative to discarding duplicates is to down-weight duplicated samples in the loss function and performance
  metrics, such that each group of duplicated samples has the same weight as a single deduplicated sample".

## Methods and algorithms

Near-duplicate files are detected by Jaccard similarity of identifier and literal token sets and multisets (thresholds
0.8 and 0.7, files with fewer than 20 identifier tokens excluded; Sec. Detecting near-duplicates, l.361-422). Each
model is trained on the duplicated corpus (biased training) and on the deduplicated corpus (unbiased training, one file
kept per duplicate cluster) and tested on a test set with and without cross-set duplicates.

## Mathematical formulations

Eq. `eq:duplicationf` (Sec. Duplication Bias): $\hat{f} = (1-d)\,\bar{f} + d\,\beta$ with
$\bar{f}=\frac{1}{|X|}\sum_{x_i\in X} f(x_i)$ over unique samples, $\beta=\frac{1}{|D|-|X|}\sum_{x_i\in X}(c_i-1)f(x_i)$
and $d=\frac{\sum c_i - |X|}{|D|}$, where $c_i$ is the count of sample $x_i$.

Down-weighted alternative (Sec. Best Practices): $\bar{f} = \frac{1}{|X|}\sum_{x_i \in D}\frac{1}{c_i}f(x_i)$.

The project's I007 decomposition has the same form for AUC: all rows minus rows without a twin equals the twins'
share of backgrounds times the twins' excess (issue I007, Diagnosis).

## Architecture

Token-level feed-forward neural language model after Bengio et al. 2003 with embedding width D = K = 128 (Sec.
Autocompletion via Language Modeling, l.746-799); also code2vec, JsNice, PHOG and a Seq2Seq docstring model (Table
`tbl:othermethods`).

## Training protocol and hyperparameters

- Neural LM (stated, l.746-799): RMSProp, early stopping on validation ("pick the model that achieves the best
  performance on the validation set"), top 10k tokens, D = 128; "All results are averaged across 5 runs on random
  splits of the data."
- Other models (Sec. Tasks and Models, l.933-1016): "we re-split the datasets randomly assigning each file to a set"
  (stated); open-source implementations (code2vec, JsNice with "the author-provided data extraction utility"); their
  hyperparameters and runs per model are unknown from the sections read.
- Splits (inferred from Table `tbl:duplicationStats`, last column): the expected cross-set duplicate share is computed
  for a 6:4 split; the split used for the training runs is "reshuffled and slightly reduced" JavaScript-150k; exact
  proportions unknown from the sections read.

## Published results

Table `tbl:userImpact` (l.782), neural LM on reshuffled JavaScript-150k, mean ± SD over 5 random splits; columns:
unbiased test (biased training, test without duplicates), cross-set biased (biased training, test with cross-set
duplicates), relative difference, fully unbiased (deduplicated training and test):

| Metric | Unbiased test | Cross-set biased | Δ | Fully unbiased |
|---|---|---|---|---|
| Acc (%) | 49.1 ± 0.4 | 55.1 ± 0.4 | -10.9% | 49.2 ± 0.4 |
| Acc-ID (%) | 8.6 ± 0.7 | 17.7 ± 0.4 | -51.4% | 8.3 ± 0.3 |
| MRR | 0.674 ± 0.005 | 0.710 ± 0.000 | -5.1% | 0.674 ± 0.005 |
| MRR-ID | 0.136 ± 0.005 | 0.224 ± 0.005 | -39.3% | 0.132 ± 0.004 |
| PPL | 9.4 ± 1.0 | 7.5 ± 1.0 | +25.3% | 9.4 ± 1.0 |
| PPL-ID | 76.1 ± 1.1 | 55.4 ± 1.1 | +37.4% | 82.3 ± 1.1 |

Table `tbl:othermethods` (l.902), same column order, single values: code2vec method naming F1 44.71, 50.98 (-12.3%),
46.04; JsNice variable naming accuracy 34.44, 55.04 (-37.4%), 29.41; PHOG identifiers 48.94, 61.43 (-20.3%), 49.05;
PHOG string literals 25.62, 43.89 (-41.6%), 24.51; Seq2Seq docstring BLEU 12.32, 13.86 (-11.1%), not run.

Table `tbl:duplicationStats` (l.398): duplicated files d from 4.7% (Java-Small) to 68.7% (Concode); JavaScript-150k
20.7%, Python-150k 6.6%.

Not HIGGS, not tabular; nothing added to `benchmarks/`.

## Ambiguities and reproduction notes

1. The abstract's "inflated by up to 100\%" corresponds to the identifier accuracy (8.6 to 17.7, Table
   `tbl:userImpact`); most metrics move by 5-40%.
2. The claim that deduplicated training "almost always" helps (Sec. Analysis of Results) is mixed in the tables: the
   fully unbiased column is better for code2vec (46.04 against 44.71) and within one SD for the LM's accuracy and MRR,
   but worse for the LM's identifier metrics (Acc-ID 8.3 against 8.6, PPL-ID 82.3 against 76.1), PHOG's string
   literals and JsNice (29.41 against 34.44; the author attributes JsNice to the smaller dataset). Read it as: removing
   training duplicates changes the user-facing metric little, in either direction; removing evaluation duplicates
   changes the reported number a lot.
3. Code duplicates are near-duplicates whose share (5-69%) is larger than HIGGS's 4.6%, and the tasks reward exact
   recall of rare tokens, which HIGGS does not have. The capacity effect is a figure without numbers.

## Ideas to test

- **I007, evaluation without cross-set twins (2026-12-18).** The paper's "unbiased test" is the I007 metric
  `auc_nodup`: the same trained network, evaluated without the validation rows that have a training twin; comparing it
  with all rows isolates the twins' effect without retraining (Sec. Terminology). Cost: none beyond an index.
- **I007, deduplicated or 1/c-weighted training (2026-12-18).** Drop the second and third copies of each repeated
  training background, or weight each copy 1/c (Sec. Best Practices). For HIGGS the expected change of
  `auc_nodup` is small (Ambiguities 2; the repeats are 4.6% of rows and not a special region, I007 section b). Cost:
  one full training run per seed.
- **kNN sanity baseline.** A nearest-neighbour score on the validation rows (exact match to a training background)
  flags the twins trivially here; the measurement is already done in I007, so no new run is needed.

## Citation

```bibtex
@Article{Allamanis2018TheAE,
 author = {Miltiadis Allamanis},
 booktitle = {SIGPLAN symposium on New ideas, new paradigms, and reflections on programming and software},
 journal = {Proceedings of the 2019 ACM SIGPLAN International Symposium on New Ideas, New Paradigms, and Reflections on Programming and Software},
 title = {The adverse effects of code duplication in machine learning models of code},
 year = {2018}
}
```

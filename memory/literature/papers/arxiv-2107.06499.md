---
type: paper
id: arxiv:2107.06499
title: Deduplicating Training Data Makes Language Models Better
authors: [Katherine Lee, Daphne Ippolito, Andrew Nystrom, Chiyuan Zhang, Douglas Eck,
  Chris Callison-Burch, Nicholas Carlini]
year: 2021
venue: Annual Meeting of the Association for Computational Linguistics (Semantic Scholar
  record)
doi: null
url: https://arxiv.org/abs/2107.06499v2
code: https://github.com/google-research/deduplicate-text-datasets
datasets: [C4, RealNews, LM1B, Wiki-40B]
tags: [duplicates, deduplication, train-test-overlap, leakage, memorization, model-selection,
  language-models]
relevance: high
status: read
ingested: '2026-12-18'
version: v2
categories: [cs.CL, cs.LG]
source_sha256: de82672042b6d9d429319eafa9e3b1f6526dcc670f0844e223c1723ceba6b4b1
bibtex_source: s2
---

## TL;DR

> Abstract (verbatim): We find that existing language modeling datasets contain many near-duplicate examples and long repetitive substrings. As a result, over 1% of the unprompted output of language models trained on these datasets is copied verbatim from the training data. We develop two tools that allow us to deduplicate training datasets -- for example removing from C4 a single 61 word English sentence that is repeated over 60,000 times. Deduplication allows us to train models that emit memorized text ten times less frequently and require fewer train steps to achieve the same or better accuracy. We can also reduce train-test overlap, which affects over 4% of the validation set of standard datasets, thus allowing for more accurate evaluation. We release code for reproducing our work and performing dataset deduplication at https://github.com/google-research/deduplicate-text-datasets.

Summary: four language-modeling corpora contain duplicates within training and between training and validation (C4:
4.60% of validation examples have a near-duplicate in training). Deduplicating the training set leaves perplexity on
unique validation examples unchanged or better, cuts verbatim regeneration about tenfold, and shortens training;
validation examples with a training duplicate read much better than unique ones for released models (Transformer-XL
perplexity 10.11 against 23.58). For I007 it is the source for evaluating on the unique subset, for the statement that
overlap biases model selection, and for deduplicated training costing nothing in accuracy.

## Claims

- **Overlap is common and biases selection** (Introduction, l.107-170): "This train-test set overlap not only causes
  researchers to over-estimate model accuracy, but also biases model selection towards models and hyperparameters that
  intentionally overfit their training datasets." *Argued*; the over-estimation is shown (Table `tab:ppl_sota_models`),
  the selection bias is not measured.
- **Size of the overlap** (Sec. Train / Test Set Leakage, l.518-525): "4.6\% of the C4 validation set and 14.4\% of the
  RealNews validation set examples had an approximate duplicate in their respective training sets. Such duplication
  is problematic since it could cause evaluation metrics to be unfairly inflated for models that are better at
  memorizing their train sets." *Shown* (Table `tab:num_duplicates`).
- **Deduplicated training costs nothing in accuracy** (Introduction): "models trained on deduplicated datasets have no
  worse perplexity compared to baseline models trained on the original datasets. In some cases deduplication reduces
  perplexity by up to $10\%$." *Shown* in Fig. `fig:eval-ppl` (figure only).
- **The subsets tell the two effects apart** (Sec. Model Perplexity, l.535-568): "all models have similar perplexity on
  the original C4 validation set and on validation set examples that were identified as unique [...]. However, both
  models trained on deduplicated data have significantly higher perplexity on validation set examples that have
  duplicates in the training set than the model trained on the original C4." *Shown* (figure only).
- **Less memorization** (Introduction; Sec. No prompt, l.596-611): "By deduplicating the training dataset we reduce the
  rate of emitting memorized training data by a factor of $10\times$." *Shown* (Table `tab:memorizations_no_prompt`).
- **Released models are inflated on duplicated validation examples** (Sec. Impact on Existing Models, l.654-670): "For
  Transformer XL, the perplexity halves on examples identified as near-duplicates." *Shown*.
- **Limits** (Sec. Discussion, l.670-703): "We also do not investigate the negative consequences of deduplication. Some
  language tasks explicitly require memorization".

## Methods and algorithms

Two deduplication tools: exact substring matching with a suffix array (repeated substrings of at least 50 tokens) and
approximate document matching with MinHash (Secs. Exact Substring Duplication, Approximate Matching with MinHash).
Models are trained on the original, the exact-deduplicated and the near-duplicate-deduplicated C4 and evaluated on the
whole validation set, on its unique examples and on its examples with a training duplicate.

## Mathematical formulations

None needed here (perplexity, fraction of generated tokens inside a 50-token training match).

## Architecture

Decoder-only Transformer LMs in the T5 codebase: XL 1.5B (24 layers, 32 heads, d 2,048, FF 5,120) and base 110M (12
layers, 12 heads, d 768, FF 2,048) (Sec. Further Details on Model Training, l.932-943).

## Training protocol and hyperparameters

- Data (stated): C4 original (~365M examples), exact-deduplicated (~365M), near-duplicate-deduplicated (~350M); BPE
  vocabulary of 50K trained on the deduplicated C4; sequences of 512 tokens (Sec. Impact on Trained Models,
  l.525-535; Further Details, l.932-943).
- Optimizer (stated): Adafactor, constant learning rate 0.001 (XL) and 0.01 (base); batch 4,800; about 2 epochs (152K
  steps, 146K for the smaller deduplicated set).
- Seeds (stated): one XL model per dataset; three seeds of the base model per dataset.
- Stopping and selection (inferred): fixed step budget, no early stopping described.

## Published results

Table `tab:num_duplicates` (l.455-470), share of examples flagged by the near-duplicate tool (train with a duplicate in
train / train with a duplicate in validation / validation with a duplicate in train): C4 3.04% / 1.59% / 4.60%;
RealNews 13.63% / 1.25% / 14.35%; LM1B 4.86% / 0.07% / 4.92%; Wiki-40B 0.39% / 0.26% / 0.72%.

Table `tab:ppl_sota_models` (l.637), validation perplexity of released models on all, duplicated and unique examples:
Transformer-XL (LM1B) 21.77, 10.11, 23.58; GROVER-Base (RealNews) 15.44, 13.77, 15.73; GROVER-XL 9.15, 7.68, 9.45.
RealNews evaluated on the first 25k examples of each condition; single evaluations.

Table `tab:memorizations_no_prompt` (l.573), share of tokens in 100k unprompted generations inside a 50-token training
match, after 1 and 2 epochs: XL-Original 1.926%, 1.571%; XL-NearDup 0.189%, 0.264%; XL-ExactSubstr 0.138%, 0.168%.

Not HIGGS; nothing added to `benchmarks/`.

## Ambiguities and reproduction notes

1. The perplexity comparisons between training sets (Fig. `fig:eval-ppl`) are shown in a figure; the text gives "up
   to 10\%" and "almost 3 points" (Wiki-40B, XL) but no table.
2. Near-duplicates of text are fuzzy matches; HIGGS's twins are byte-identical rows, the exact case.
3. The selection-bias statement is an argument in the introduction, not an experiment; I007 measures it directly
   (twins favour the memorizing checkpoints; issue I007, Diagnosis, first item).

## Ideas to test

- **I007 (2026-12-18).** Report validation and test AUC on the rows without a training twin (the paper's "unique"
  subset) next to all rows, and select on the former. Training on the deduplicated training rows is supported as
  costing nothing (here measured in perplexity on language data); for HIGGS the expected change is small, since the
  repeats are 4.6% of rows. Cost: index only for evaluation; one full run per seed for training.

## Citation

```bibtex
@Article{Lee2021DeduplicatingTD,
 author = {Katherine Lee and Daphne Ippolito and Andrew Nystrom and Chiyuan Zhang and Douglas Eck and Chris Callison-Burch and Nicholas Carlini},
 booktitle = {Annual Meeting of the Association for Computational Linguistics},
 pages = {8424-8445},
 title = {Deduplicating Training Data Makes Language Models Better},
 year = {2021}
}
```

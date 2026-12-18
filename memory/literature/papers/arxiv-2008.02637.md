---
type: paper
id: arxiv:2008.02637
title: Question and Answer Test-Train Overlap in Open-Domain Question Answering Datasets
authors: [Patrick Lewis, Pontus Stenetorp, Sebastian Riedel]
year: 2020
venue: Conference of the European Chapter of the Association for Computational Linguistics
  (Semantic Scholar record)
doi: null
url: https://arxiv.org/abs/2008.02637v1
code: null
datasets: [Natural Questions (open), TriviaQA, WebQuestions]
tags: [train-test-overlap, duplicates, memorization, evaluation, stratified-evaluation,
  nearest-neighbour]
relevance: medium
status: read
ingested: '2026-12-18'
version: v1
categories: [cs.CL, cs.AI]
source_sha256: c1cb029b78b3df856e7b5c5d292b8d633b84bf3a542256eadde06db78b04f57c
bibtex_source: s2
---

## TL;DR

> Abstract (verbatim): Ideally Open-Domain Question Answering models should exhibit a number of competencies, ranging from simply memorizing questions seen at training time, to answering novel question formulations with answers seen during training, to generalizing to completely novel questions with novel answers. However, single aggregated test set scores do not show the full picture of what capabilities models truly have. In this work, we perform a detailed study of the test sets of three popular open-domain benchmark datasets with respect to these competencies. We find that 60-70% of test-time answers are also present somewhere in the training sets. We also find that 30% of test-set questions have a near-duplicate paraphrase in their corresponding training sets. Using these findings, we evaluate a variety of popular open-domain models to obtain greater insight into what extent they can actually generalize, and what drives their overall performance. We find that all models perform dramatically worse on questions that cannot be memorized from training sets, with a mean absolute performance difference of 63% between repeated and non-repeated data. Finally we show that simple nearest-neighbor models out-perform a BART closed-book QA model, further highlighting the role that training set memorization plays in these benchmarks

Summary: test sets of three QA benchmarks are stratified by their overlap with training (question overlap, answer
overlap only, no overlap) and seven models are scored on each stratum; the overlap stratum reads far better and a
pure lookup model matches a closed-book model overall. For I007 it is the example of reporting an evaluation metric
per overlap stratum rather than as one number.

## Claims

- **Overlap measured** (Sec. Question-Overlap, l.195-223): "between 27.5 and 33.6\% of the 1,000 annotated test
  questions had a duplicate in the training set" (manual annotation, Cohen's kappa 0.85). *Shown*.
- **Strata differ** (Abstract; Table `main_results_table`, l.225): "all models perform dramatically worse on questions
  that cannot be memorized from training sets, with a mean absolute performance difference of 63\% between repeated
  and non-repeated data". *Shown*.
- **Lookup matches a model** (Abstract; Sec. Nearest-Neighbor Models, l.276-280): "simple nearest-neighbor models
  out-perform a BART closed-book QA model". *Shown* (Table `main_results_table`).
- **Recommendation** (Sec. Conclusion, l.303-306): "performance on these datasets cannot be properly understood by
  overall QA accuracy and suggest that in future, a greater emphasis should be placed on more behaviour-driven
  evaluation, rather than pursuing single-number overall accuracy figures." *Recommendation*.

## Methods and algorithms

Answer overlap by matching normalized answer references ("lower-casing, stripping punctuation, removing articles and
normalizing whitespace"; Sec. Answer Overlap, l.185-195: 58%, 63.6% and 71.7% of test pairs in WebQuestions, Natural
Questions and TriviaQA); question overlap by manual annotation of 1,000 test questions per dataset against up to 50
training questions with a similar answer (Sec. Question-Overlap). Published models are evaluated on the
strata; two nearest-neighbour models return the answer of the most similar training question (TF-IDF, dense DPR
embeddings).

## Mathematical formulations

None (exact match).

## Architecture

Evaluated models: RAG, DPR, FiD (open book), T5-11B+SSM, BART (closed book), TF-IDF and dense nearest neighbour.

## Training protocol and hyperparameters

Not applicable to training: published models are scored per stratum. Whether they were retrained or taken as released
is unknown from the sections read (inferred: the original authors' models, since FiD has no WebQuestions result "as
the authors did not use it in their original work", Sec. Open-Book Models, l.266-272). One evaluation per model and
stratum.

## Published results

Table `main_results_table` (l.225), exact match on Open Natural Questions (total / question overlap / answer overlap
only / no overlap): RAG 44.5 / 70.7 / 34.9 / 24.8; DPR 41.3 / 69.4 / 34.6 / 19.3; FiD 51.4 / 71.3 / 48.3 / 34.5;
T5-11B+SSM 36.6 / 77.2 / 22.2 / 9.4; BART 26.5 / 67.6 / 10.2 / 0.8; dense nearest neighbour 26.7 / 69.4 / 7.0 / 0.0;
TF-IDF nearest neighbour 22.2 / 56.8 / 4.1 / 0.0. Not HIGGS; nothing added to `benchmarks/`.

## Ambiguities and reproduction notes

1. QA exact match on paraphrased questions is far from a classifier's AUC on byte-identical rows; the effect sizes do
   not transfer, only the practice of stratifying.
2. The question-overlap stratum comes from a 1,000-question annotated sample, not the full test set.

## Ideas to test

- **I007 (2026-12-18).** Report validation (and the registered test look's) AUC per stratum: rows with a training twin,
  rows without; for HIGGS AUC on the twin stratum needs the positives of the whole split as the other class (the twins
  are all background), as `analysis/i007_duplicates.py` already does. Cost: none.

## Citation

```bibtex
@Article{Lewis2020QuestionAA,
 author = {Patrick Lewis and Pontus Stenetorp and Sebastian Riedel},
 booktitle = {Conference of the European Chapter of the Association for Computational Linguistics},
 journal = {ArXiv},
 title = {Question and Answer Test-Train Overlap in Open-Domain Question Answering Datasets},
 volume = {abs/2008.02637},
 year = {2020}
}
```

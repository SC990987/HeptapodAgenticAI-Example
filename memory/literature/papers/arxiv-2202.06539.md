---
type: paper
id: arxiv:2202.06539
title: Deduplicating Training Data Mitigates Privacy Risks in Language Models
authors: [Nikhil Kandpal, Eric Wallace, Colin Raffel]
year: 2022
venue: International Conference on Machine Learning (Semantic Scholar record)
doi: null
url: https://arxiv.org/abs/2202.06539v3
code: https://github.com/nkandpa2/lm_memorization
datasets: [OpenWebText, C4]
tags: [duplicates, deduplication, memorization, membership-inference, dose-response,
  language-models]
relevance: medium
status: read
ingested: '2026-12-18'
version: v3
categories: [cs.CR, cs.CL, cs.LG]
source_sha256: 2badd6b256f0d80be18288d0d40c1d8dfb35184cdcc6f7cf14dff359a3a65562
bibtex_source: s2
---

## TL;DR

> Abstract (verbatim): Past work has shown that large language models are susceptible to privacy attacks, where adversaries generate sequences from a trained model and detect which sequences are memorized from the training set. In this work, we show that the success of these attacks is largely due to duplication in commonly used web-scraped training sets. We first show that the rate at which language models regenerate training sequences is superlinearly related to a sequence's count in the training set. For instance, a sequence that is present 10 times in the training data is on average generated ~1000 times more often than a sequence that is present only once. We next show that existing methods for detecting memorized sequences have near-chance accuracy on non-duplicated training sequences. Finally, we find that after applying methods to deduplicate training data, language models are considerably more secure against these types of privacy attacks. Taken together, our results motivate an increased focus on deduplication in privacy-sensitive applications and a reevaluation of the practicality of existing privacy attacks.

Summary: memorization as a function of the number of copies. Language models regenerate a training sequence
superlinearly more often the more copies of it they saw, more with model size and more with epochs; membership
inference is near chance for sequences seen once and succeeds mostly on duplicated ones; deduplicated training cuts
regenerated training data about twentyfold. For I007 it is the dose-response reference (memorization grows with the
number of copies and with training length) and a second source that deduplicated training is cheap.

## Claims

- **Dose-response** (Sec. Regeneration is Superlinearly Related to Duplicates, l.283-291): "All models that we test have
  a superlinear relationship between the number of times a training sequence is regenerated and the number of times
  that sequence is duplicated in the training data." and "samples which are not duplicated are very rarely regenerated
  by language models". *Shown* (Fig. `fig:teaser`, log-log slope above 1).
- **Model size** (Sec. Effect of Model Scale, l.298-300): "Larger models tend to regenerate more training data across
  all levels of duplication." *Shown* (117M against 345M).
- **Training length** (Sec. Effect of Increasing Epochs, l.303-314): "the regeneration rate increases over the course
  of training"; Fig. `fig:epochs` caption: "using twice as many epochs will cause the expected number of generations to
  increase by approximately 3 times for all duplication levels"; "stopping early does not change the fact that
  language models generate disproportionately many highly-duplicated training sequences." *Shown* (figure).
- **Detection relies on duplicates** (Sec. How Duplication Affects The Detection of Training Sequences, l.314-341): "for
  generated sequences only found once in the training data, all three scores yield classifiers that are close to
  chance"; "the TPR for the Reference Model method is as high as 0.60 for sequences that are duplicated many times but
  is only 0.10 for sequences that appear once." *Shown* (Figs. `fig:auroc`, `fig:tpr`).
- **Deduplication as a defense, at little cost** (Sec. Is Deduplication An Effective Defense?, l.356-380): "this defense
  comes at little-to-no cost in model performance, as training on deduplicated data does not harm language modeling
  perplexity \cite{lee2021deduplicating}." *Cited*, not measured here (card arxiv:2107.06499).
- **Evaluation** (Sec. Benefits and Drawbacks of Deduplication, l.402-406): "Deduplication between a model's train and
  test set is also necessary for proper evaluation". *Stated*.
- **Other domains open** (Sec. Duplication Beyond Text Data, l.386-387): "it is important to evaluate the relationship
  between duplication and privacy in non-language domains." *Stated as open*.

## Methods and algorithms

Sample sequences from trained LMs, count how often each 400-character training sequence appears in the training set
and how often it is regenerated; score generations with three membership-inference scores (reference model, zlib,
lowercase) and stratify by duplicate count (Secs. Experimental Setup, l.275-277; Detection, l.314-341).

## Mathematical formulations

None needed (rates, AUROC, TPR at FPR 0.1%).

## Architecture

Transformer LMs: Mistral 117M and 345M and a 1.5B model trained on OpenWebText; the two 1.5B models of Lee et al.
trained on C4 and on deduplicated C4 (Sec. Models, l.256-275).

## Training protocol and hyperparameters

- Models are released checkpoints trained by others (stated, Sec. Models); their training protocols are not restated
  here (unknown from the sections read, except the Lee et al. models, card arxiv:2107.06499).
- Generation (stated, Table `tab:model_inversion` caption): 1 million 256-token samples per model for the deduplication
  comparison.
- Runs: single models per configuration (inferred; no seeds reported).

## Published results

Table `tab:model_inversion` (l.356-380), 1.5B models trained on C4 and on deduplicated C4: unique 400-character training
sequences generated 1,427,212 against 68,090 (0.14% against 0.007% of all such sequences); membership-inference AUROC
zlib 0.76 against 0.67, reference model 0.88 against 0.87, lowercase 0.86 against 0.68. Dose-response curves are in
figures only. Not HIGGS; nothing added to `benchmarks/`.

## Ambiguities and reproduction notes

1. "Memorization" here is verbatim regeneration by a generative model, not a classifier's score shift on a seen row;
   the direction (more copies, more memorization; more epochs, more memorization) transfers, the superlinear shape need
   not. In I007, E028's training backgrounds seen 1, 2 and 3 times per epoch read 0.00608, 0.01202 and 0.01698 above
   unseen ones (issue I007, Diagnosis, last item): close to linear in the count.
2. The near-chance membership inference for sequences seen once is a property of these large LMs trained for few
   epochs; the project's networks see each row about 120 times and do separate once-seen rows from unseen ones (I007
   s1 - v0 = 0.0061 for E028).

## Ideas to test

- **I007 (2026-12-18).** Deduplicated training (keep one copy of each repeated background) removes the extra exposure
  that makes the repeated backgrounds the most memorized training rows; it does not remove the cross-set twins, which
  stay memorized at the once-seen level unless the training twins of evaluation rows are dropped. Cost: one full run
  per seed.

## Citation

```bibtex
@Article{Kandpal2022DeduplicatingTD,
 author = {Nikhil Kandpal and Eric Wallace and Colin A. Raffel},
 booktitle = {International Conference on Machine Learning},
 pages = {10697-10707},
 title = {Deduplicating Training Data Mitigates Privacy Risks in Language Models},
 year = {2022}
}
```

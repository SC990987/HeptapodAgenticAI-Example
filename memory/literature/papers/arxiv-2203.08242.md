---
type: paper
id: arxiv:2203.08242
title: 'Data Contamination: From Memorization to Exploitation'
authors: [Inbal Magar, Roy Schwartz]
year: 2022
venue: Annual Meeting of the Association for Computational Linguistics (Semantic Scholar
  record)
doi: null
url: https://arxiv.org/abs/2203.08242v1
code: null
datasets: [SST-2, SST-5, SNLI, Wikipedia]
tags: [contamination, duplicates, memorization, exploitation, dose-response, learning-rate-schedule,
  batch-size]
relevance: medium
status: read
ingested: '2026-12-18'
version: v1
categories: [cs.CL, cs.LG]
source_sha256: 41142097765310796474c3bcd19c77d106335f546a15f2e260d3dfe2f12c4848
bibtex_source: s2
---

## TL;DR

> Abstract (verbatim): Pretrained language models are typically trained on massive web-based datasets, which are often "contaminated" with downstream test sets. It is not clear to what extent models exploit the contaminated data for downstream tasks. We present a principled method to study this question. We pretrain BERT models on joint corpora of Wikipedia and labeled downstream datasets, and fine-tune them on the relevant task. Comparing performance between samples seen and unseen during pretraining enables us to define and quantify levels of memorization and exploitation. Experiments with two models and three downstream tasks show that exploitation exists in some cases, but in others the models memorize the contaminated data, but do not exploit it. We show that these two measures are affected by different factors such as the number of duplications of the contaminated data and the model size. Our results highlight the importance of analyzing massive web-scale datasets to verify that progress in NLP is obtained by better language understanding and not better data exploitation.

Summary: a controlled contamination experiment. Half of a test set is inserted, with labels, into the pretraining
corpus; the task-score difference between the seen and unseen halves (both random halves of one distribution) is the
"exploitation". It grows with the number of copies, is largest when contamination comes early in a decaying learning
rate schedule and with small batches, and is not guaranteed by memorization. For I007 it is the cleanest analogue of
comparing twin and non-twin evaluation rows drawn from the same distribution, and of exposure-dependent gains.

## Claims

- **Seen against unseen halves** (Sec. Our Method, l.93-115): "As both test sets are drawn randomly from the same
  distribution, differences in performance indicate that the model exploits the labeled examples observed during
  pretraining". *Method*.
- **Grows with copies** (Sec. Exploitation grows with contaminated data duplicates, l.157-173): "Both \memorization and
  \exploitation levels increase in proportion to the contaminated data, reaching 60\% \memorization and almost 40\%
  \exploitation when it appears 200 times". *Shown* (Fig. `combined_sst_size`, left).
- **Memorization is not exploitation** (Sec. Memorization does not guarantee exploitation, l.173-188): "Low
  \memorization values (10\% or less) lead to no \exploitation, but higher \memorization values do not guarantee
  \exploitation either. For example, training BERT-base with 600M Wikipedia tokens and SST-5 data leads to 15\%
  \memorization level, but less than 1\% \exploitation." *Shown*.
- **Timing and learning rate** (Sec. Early contamination leads to high exploitation, l.208-220): "early contamination
  leads to high \exploitation (up to 17\%), which drops as contamination is introduced later"; under linear decay "late
  contamination leads to no \exploitation (though \memorization levels remain relatively high)"; with a constant
  learning rate both measures rise in the last stage, so "both LR and contamination timing might affect label
  memorization." *Shown* (Fig. `combined_stage`).
- **Batch size** (Sec. Large batch size during pretraining reduces exploitation, l.220-235): "as we decrease the batch
  size, both measures increases [...] In the extreme case of batch size=2, \memorization reaches 49\%, and
  \exploitation reaches 14\%." *Shown* (Fig. `batch_size`).

## Methods and algorithms

Pretrain BERT (MLM only) on Wikipedia plus N copies of a labeled downstream corpus in which half of the test set is
included ("seen"); fine-tune on 1,000 training examples; memorization = MLM accuracy on the gold label, seen minus
unseen (before fine-tuning); exploitation = task accuracy, seen minus unseen (after fine-tuning) (Secs. Our Method,
l.93-129; Experimental Details, l.330-396).

## Mathematical formulations

Memorization and exploitation are differences of accuracies between the seen and unseen halves (l.115-129).

## Architecture

BERT-base and BERT-large (uncased), MLM objective only (Experimental Details).

## Training protocol and hyperparameters

- Pretraining (stated, l.330-396): 60M Wikipedia tokens plus 100 copies of the downstream corpus (varied in Sec.
  Exploitation grows...), sequences of 128 tokens, 1 epoch, batch 32, learning rate 5e-5, linear warmup over 10% of
  steps then linear decay.
- Fine-tuning (stated): 1,000 samples, 3 epochs, batch 8, AdamW at 2e-5 (beta1 0.9, beta2 0.999, eps 1e-6), no weight
  decay.
- Runs (stated): exploitation averaged over ten random trials, shaded SD in figures.

## Published results

Figures only for the factor studies (numbers quoted in Claims are from the text). Not HIGGS; nothing added to
`benchmarks/`.

## Ambiguities and reproduction notes

1. Contamination here is copies of evaluation examples inside a pretraining corpus, followed by fine-tuning; in HIGGS
   the twins are training rows of the classifier itself, seen at every epoch. The direction of the copy-count effect
   transfers; the timing result (late exposure under a decaying learning rate gives little exploitation) applies only
   loosely, since HIGGS twins are seen throughout training.
2. "Memorization without exploitation" warns that a measured memorization of training rows need not move the task
   metric. In I007 the link is measured directly: the twins' excess in validation AUC follows 1.02 × w × (s1 - v0)
   over 134 checkpoints (issue I007, Diagnosis).

## Ideas to test

- **I007 (2026-12-18).** Use the seen/unseen comparison as the standard readout: AUC on validation rows with a training
  twin against rows without, per checkpoint (already `analysis/i007_duplicates.py`). No new experiment.

## Citation

```bibtex
@Article{Magar2022DataCF,
 author = {Inbal Magar and Roy Schwartz},
 booktitle = {Annual Meeting of the Association for Computational Linguistics},
 journal = {ArXiv},
 title = {Data Contamination: From Memorization to Exploitation},
 volume = {abs/2203.08242},
 year = {2022}
}
```

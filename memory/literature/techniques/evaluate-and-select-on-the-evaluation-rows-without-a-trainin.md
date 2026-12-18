---
type: technique
id: evaluate-and-select-on-the-evaluation-rows-without-a-trainin
title: Evaluate and select on the evaluation rows without a training duplicate, next
  to all rows
tags: [duplicates, train-test-overlap, leakage, evaluation, model-selection, memorization]
sources: ['arxiv:1902.00423', 'arxiv:1812.06469', 'arxiv:2107.06499', 'arxiv:2008.02637', 'arxiv:2304.04653',
  'arxiv:2203.08242', 'arxiv:2207.07048', 'arxiv:2307.14338', 'arxiv:2406.19380', 'arxiv:2612.00810']
status: untested
evidence: [I007-uci-higgs-repeats-background-events-acro]
updated: '2026-12-18'
---

## What it is
When evaluation rows have exact or near copies in the training set, the metric on all evaluation rows mixes
generalization with memorization of those copies, and models or checkpoints that memorize more read better. The fix
is to compute the metric also on the evaluation rows without a training duplicate (the "unbiased test" of
arxiv:1812.06469, Sec. Terminology; the "unique" subset of arxiv:2107.06499, Sec. Model Perplexity; the "No overlap"
stratum of arxiv:2008.02637, Table `main_results_table`), report both, and select on the deduplicated number. Training is
left unchanged, so the comparison isolates the duplicates' effect: "comparison between the cross-set biased [...] and
unbiased test [...] is technically correct. This is because when training a model on (slightly) different datasets,
there is no method that can distinguish between a model's capacity to learn from more (but duplicated) data and the
effect of duplication" (arxiv:1812.06469, Sec. Terminology). Laroca et al. built one of their fair protocols this way for
the same reason (AOLP-Fair-B: "We kept the original training and validation sets and removed the duplicates from the
test set", arxiv:2304.04653, Sec. Duplicate-Free Splits). Where new data from the same source exist, the duplicates can
be replaced instead (ciFAIR, arxiv:1902.00423, Sec. The Duplicate-Free ciFAIR Test Dataset).

## Formulation
An average metric over a set with duplicates splits into an unbiased part and a duplication bias,
$\hat{f} = (1-d)\,\bar{f} + d\,\beta$, with $d$ the share of duplicated samples (arxiv:1812.06469, Eq.
`eq:duplicationf`). For AUC with duplicates only among the negatives, the same form holds exactly: AUC(all) = (1 - w)
AUC(positives against the other negatives) + w AUC(positives against the duplicated negatives), with w the duplicates'
share of the negatives, so AUC(all) - AUC(without them) = w × the duplicated negatives' excess (issue I007, Symptom and
Diagnosis; measured: 1.02 × w × (s1 - v0) + 0.00005 over 134 checkpoints). A seen/unseen
comparison of two random halves of one distribution measures the gain from the copies directly (arxiv:2203.08242, Sec.
Our Method).

## Reported effects
- Image classification, CIFAR (arxiv:1902.00423, Table `tbl:performance`, one run per model): replacing the 3.25%
  (CIFAR-10) and 10% (CIFAR-100) duplicated test images raised the error of six CNNs by 0.30-0.52 points (CIFAR-10) and
  2.33-3.52 points (CIFAR-100); the duplicated subset itself read 0% and 2.9% error for ResNet-110 against 5.3% and
  26.1% overall (Sec. Duplicate Statistics). Ranking: "only WRN and DenseNet swapped positions on CIFAR-10".
- Licence-plate OCR (arxiv:2304.04653, Tables `tab:results-aolp-a`, `tab:results-aolp-b`, `tab:results-ccpd`, one run
  per model inferred): errors "more than twice as high" on AOLP's fair splits; the best model under AOLP-B (CNNG,
  98.91%) was third under AOLP-Fair-B; CCPD's average fell from 80.3% to 77.6% with the ranking nearly unchanged.
- Code models (arxiv:1812.06469, Table `tbl:userImpact`, 5 random splits): next-token accuracy 49.1 ± 0.4 without
  cross-set duplicates against 55.1 ± 0.4 with them; identifier accuracy 8.6 against 17.7. The effect grows with model
  capacity (Fig. `fig:capacity`): "Comparison of different models under code duplication may not be indicative of
  their real performance".
- Language models (arxiv:2107.06499, Table `tab:ppl_sota_models`): Transformer-XL validation perplexity 10.11 on
  examples with a training near-duplicate against 23.58 on unique ones (21.77 overall); the overlap "biases model
  selection towards models and hyperparameters that intentionally overfit their training datasets" (Introduction,
  argued, not measured).
- Open-domain QA (arxiv:2008.02637, Table `main_results_table`): e.g. BART exact match 67.6 on the question-overlap
  stratum against 0.8 on no overlap (26.5 overall).
- Tabular intrusion detection (arxiv:2612.00810, Table `tab:dup`, 5 splits): 34.2%, 43.5% and 13.1% of test flows
  had an exact copy with the same label in training; there the copies came with conflicting labels and class-specific
  concentration, so removing them moved rare-class F1 in both directions ("not a uniform inflation"). The authors
  deduplicate before splitting and verify an empty train/test intersection (Sec. Datasets and cleaning).
- A retrieval model exploited near-copies that other models did not use (one dataset): TabR put about 35% of its
  attention on leaked almost-copies, and the task was "dramatically simpler for the \model, but not for other models"
  (arxiv:2307.14338, appendix l.1278-1284).
- Reporting: Kapoor and Narayanan list duplicates as leakage type L1.4 and ask reports to state "whether there are
  duplicates in the dataset, and if so, how they are handled" (arxiv:2207.07048, Sec. taxonomy l.311; Appendix l.1121).
  TabReD found leakage, including near-duplicates, in 11 of 100 tabular benchmark datasets; its audit lists the OpenML
  Higgs subset without a leak tag (arxiv:2406.19380, l.339 and appendix l.3059-3065).

## Implementation notes
- Exact duplicates are found by hashing each row's bytes and confirming matches row by row (I007's
  `analysis/i007_duplicates.py`); near-duplicate search (feature-space neighbours, MinHash, Jaccard on tokens) is
  needed only when copies are perturbed, which HIGGS's twins are not.
- For a binary AUC where all duplicates are negatives, keep all positives and drop the duplicated negatives; the
  dropped set must be fixed per split (a list of row indices), not recomputed per model.
- Within-split duplicates (rows repeated inside the evaluation split) add a separate, arbitrary bias; Allamanis found it
  "always very close to the cross-set biased test metrics" (arxiv:1812.06469, Sec. Terminology). In HIGGS validation
  they are rare (531 validation-validation pairs, I007 section a).
- The deduplicated metric has a slightly larger standard error (fewer negatives) and is not comparable with published
  numbers on all rows; report both.

## Our results
- I007 (2026-12-18, measurement, no fix run yet): on validation the twins add 0.00021 (SD 0.00004) to E003's DN and
  0.00053-0.00070 to the eight modern networks at their kept checkpoints, 0.00297 to E028's final weights; no project
  decision changes sign without them, and they understate the late decline of I006 by 0.0014-0.0023 (issue I007,
  Diagnosis). Status stays `untested` until the metric is logged and used for selection.

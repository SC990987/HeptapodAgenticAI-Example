---
type: technique
id: deduplicate-or-down-weight-repeated-training-rows
title: Deduplicate or down-weight repeated training rows
tags: [duplicates, deduplication, reweighting, memorization, training-data, leakage]
sources: ['arxiv:1812.06469', 'arxiv:2107.06499', 'arxiv:2202.06539', 'arxiv:2504.00638', 'arxiv:2203.08242',
  'arxiv:2612.00810']
status: untested
evidence: [I007-uci-higgs-repeats-background-events-acro]
updated: '2026-12-18'
---

## What it is
Repeated training rows are seen c times per epoch, so the loss over-weights them and the network memorizes them more
than other rows. Three variants: (a) keep one copy of each repeated row ("unbiased training", arxiv:1812.06469, Sec.
Terminology); (b) keep all copies but weight each 1/c in the loss, "such that each group of duplicated samples has the
same weight as a single deduplicated sample" (arxiv:1812.06469, Sec. Best Practices); (c) in addition, drop the
training copies of evaluation rows, which removes the cross-set overlap from the training side (decontamination;
evaluation unchanged). Variants (a) and (b) leave the cross-set twins in place: an evaluation row with one training
copy is then seen once per epoch, like any training row.

## Formulation
The duplication bias of the training loss is the $d\,\beta$ term of $\hat{f} = (1-d)\,\bar{f} + d\,\beta$
(arxiv:1812.06469, Eq. `eq:duplicationf`); variant (b) replaces it by
$\bar{f} = \frac{1}{|X|}\sum_{x_i \in D}\frac{1}{c_i}f(x_i)$ (same paper, Sec. Best Practices).

## Reported effects
- Code models (arxiv:1812.06469, Tables `tbl:userImpact`, `tbl:othermethods`): on the test set without duplicates,
  deduplicated training changed little and in both directions: LM accuracy 49.2 ± 0.4 against 49.1 ± 0.4 (5 splits),
  identifier accuracy 8.3 against 8.6; code2vec F1 46.04 against 44.71; JsNice 29.41 against 34.44 (attributed to the
  smaller dataset). The author's summary is that biased training "almost always results in worse performance"
  (Sec. Analysis of Results).
- Language models (arxiv:2107.06499, Introduction; Fig. `fig:eval-ppl`, figure only): deduplicated training gives "no
  worse perplexity" on unique validation data and "In some cases [...] reduces perplexity by up to $10\%$"; it emits
  memorized text about ten times less (Table `tab:memorizations_no_prompt`: 1.926% of tokens for the original data
  against 0.189% and 0.138% after one epoch); on validation examples with a training duplicate the deduplicated models
  read worse (higher perplexity) than the model trained on the original data, and alike on the unique examples (Sec.
  Model Perplexity).
- Dose-response (arxiv:2202.06539, Sec. Regeneration is Superlinearly Related to Duplicates; Sec. Effect of Increasing
  Epochs): regeneration grows superlinearly with the number of copies and with epochs ("twice as many epochs [...]
  approximately 3 times"); deduplicated C4 training cut regenerated training sequences from 1,427,212 to 68,090
  (Table `tab:model_inversion`). Contamination studies find the same direction for exploitation: both measures
  "increase in proportion to the contaminated data" up to 200 copies (arxiv:2203.08242, Sec. Exploitation grows...).
- Images (arxiv:2504.00638, synthetic and CIFAR-10, single runs inferred): duplicates concentrated in one class move
  the decision boundary and lower thresholded accuracy (0.76 to 0.72 at D-rate 40, two-Gaussian SVM, Sec. Non-uniform
  Duplication); uniform duplicates add little.
- Tabular intrusion detection (arxiv:2612.00810, Sec. Gains move the decision boundary, not the ranking; tree
  ensembles, 10 seeds): duplicating rows of one class (random oversampling) or weighting it changed rare-class PR-AUC
  by "at most 0.05 in absolute value", with both signs and unrelated to the F1 changes; "Reweighting therefore acts like
  a partial prior shift". Boosted detectors were the exception (+0.02 to +0.04 PR-AUC with XGBoost).

## Implementation notes
- Variant (a) shrinks the epoch (HIGGS: 9,769,152 distinct events of 10M rows, I007 section e) and shifts the class
  prior when the repeats sit in one class (HIGGS: +0.050 in log-odds toward background with them, I007 section e);
  the prior shift moves probabilities, not AUC. Variant (b) keeps the epoch length and the per-step batch composition
  close to the original.
- Variant (c) needs the evaluation rows' indices only, never their labels or scores; for the test split this means
  hashing the test rows' features, which is a read of test data and needs the user's decision (I007, Open).
- Deduplicated training changes the training set, so its effect on the metric cannot be separated from "a model's
  capacity to learn from more (but duplicated) data" (arxiv:1812.06469, Sec. Terminology); compare it on the
  deduplicated evaluation rows.

## Our results
- Not run (2026-12-18). I007 measures what the repeats do: training backgrounds seen 1, 2 and 3 times per epoch read
  0.00608, 0.01202 and 0.01698 above unseen ones for E028 (0.00155, 0.00355, 0.00532 for E003's DN), and the repeated
  events are not a special region (KS at chance), so variant (a) or (b) mainly removes extra memorization of 5.1% of
  the distinct backgrounds; the expected change of the AUC on rows without a twin is small. Variant (c) is the
  decisive test of I007's remainder at equal exposure (I007 section e).

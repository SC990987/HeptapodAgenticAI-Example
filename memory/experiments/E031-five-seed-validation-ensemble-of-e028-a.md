---
type: experiment
id: E031-five-seed-validation-ensemble-of-e028-a
title: Five-seed validation ensemble of E028, a diagnostic for ensemble-type methods
status: completed
result: supported
hypothesis: Averaging the saved validation scores of E028's five seeds (checkpoint
  ema1_best) raises the validation AUC above the mean of its members (0.89878 ± 0.00013)
  by at least 0.0005; predicted +0.0003 to +0.0008, below the +0.0013 that E003's
  five DN seeds gained over their best member, because E028's seeds are regularized
  and differ less
stage: screening
baseline: E028-final-model-of-i003-i002-s-final-configu
runs: [i003-final/1732524321-s4, i003-final/1732524321-s5, i003-final/1732524321-s6,
  i003-final/1732524321-s7, i003-final/1732524321-s8]
queue: null
sources: ['arxiv:2006.14284', 'arxiv:2406.19380', 'arxiv:2410.24210',
  E028-final-model-of-i003-i002-s-final-configu, E003-final-model-paper-protocol-dn-trained-to]
tags: [ensemble, transfer-hypothesis, diagnostic, research-2026-12-17]
date: '2026-12-17'
---

## Hypothesis and prediction
Written 2026-12-17, before any ensemble of E028's runs was scored (memory and the reports hold none; E003's five DN
seeds are the only five-seed ensemble measured so far, +0.0013 over their best member).

E028, I003's final model, is one network selected on validation; its five seeds read 0.89878 ± 0.00013 val AUC at the
kept 1-epoch EMA (ema1_best). Several methods from the literature search of 2026-12-17 earn their gain by averaging
members: seed ensembles of MLPs on large tabular data (MLP-PLR on Homesite 0.9629 against 0.9621 for one model, on
HomeCredit 0.8585 against 0.8568; arxiv:2406.19380, l.595 and l.629, at most 381k rows), TabM's weight-sharing
members (arxiv:2410.24210, `tab:large`), and distillation of an ensemble into one network, which kept about two thirds
of the ensemble's gain over its binary tabular datasets (mean accuracy 82.85 for the base model, 83.89 distilled,
84.40 for the ensemble teacher; arxiv:2006.14284, `tab:selavgs`). Whether any of them can help here depends first on
how much five independently trained E028 networks disagree, which their saved validation scores show at no cost.

Rule. Gain = AUC of the mean score of the five seeds minus the mean of the five members' AUCs, all at ema1_best on
the 500,000 validation rows.
1. Gain >= 0.0005, about four seed standard deviations of E028: supported. Distillation of the five-seed ensemble into
   one 5x512 network enters Next up first among the ensemble-type methods, TabM after it. Keeping two thirds of the
   gain, a distilled network would gain about 0.0003, which three seeds can resolve against E028's five. Using the
   ensemble itself as a model needs its own record and a registered test evaluation; that is the user's decision.
2. Gain < 0.0002: refuted. Distillation and TabM leave Next up: five independently trained copies of this network rank
   the validation events nearly alike, so methods that gain by averaging members have little to add at 10M rows.
3. Otherwise inconclusive: both stay in Next up, below the architecture screen.
Reported as well, outside the rule: the DeLong test of the ensemble against its best member (`labmind ensemble`) and
the mean gain of all 2-, 3- and 4-seed subsets, to see whether the gain still grows at five members.

Limits fixed in advance: one ensemble of five seeds whose checkpoints were selected on the same validation rows, so the
result ranks methods and makes no claim that ensembles beat the single model (the agenda asks for five independent
ensembles for such a claim). No test scores are read.

## Setup
E028's runs `i003-final/1732524321-s4` to `-s8`, checkpoint ema1_best, with the validation scores the runs saved
(`eval/val@ema1_best_scores.npz`, probabilities); no network is run again. Commands: `labmind ensemble --split
val@ema1_best i003-final/1732524321-s4 ... -s8` and `analysis/e031_val_ensemble.py` (member, subset and ensemble AUCs).
CPU, seconds. No test split is read.

## Results
Computed 2026-12-17 on the saved validation scores (CPU, seconds; no network run, no test score read).

```
$ labmind ensemble --split val@ema1_best i003-final/1732524321-s4 ... i003-final/1732524321-s8
member                    val@ema1_best AUC
i003-final/1732524321-s4  0.89856
i003-final/1732524321-s5  0.89882
i003-final/1732524321-s6  0.89889
i003-final/1732524321-s7  0.89880
i003-final/1732524321-s8  0.89886
ensemble of 5 (mean score): AUC 0.90116 ± 0.00042 [0.90034, 0.90198]
vs best member i003-final/1732524321-s6: +0.00227 ± 0.00007, p 3.08e-216
```

`analysis/e031_val_ensemble.py` (member AUCs equal the stored ones to six decimals):

| members | subsets | AUC of the mean score | gain over the subset's mean member, mean (range) |
| --: | --: | --: | --: |
| 1 | 5 | 0.898784 ± 0.000133 | - |
| 2 | 10 | 0.900260 | +0.001476 (+0.001406 to +0.001561) |
| 3 | 10 | 0.900758 | +0.001973 (+0.001895 to +0.002033) |
| 4 | 5 | 0.901008 | +0.002223 (+0.002150 to +0.002250) |
| 5 | 1 | 0.901158 | +0.002373 |

Rank correlation (Spearman) of two members' validation scores: 0.9858 on average (0.9850 to 0.9865 over the 10
pairs). Cost: the five seeds' training, 5,358-7,125 s each (`summary.json`, `session_seconds`), and five forward
passes per event at inference.

### Post hoc (added after the rule was applied, for the rigor review; validation only)
`python analysis/e031_val_ensemble.py --posthoc`:

```
POST HOC (written after the rule was applied; validation only)
rule gain +0.002373, jackknife-over-seeds SE 0.000075
fit gain(k) = A (1 - 1/k): A = +0.002962, max residual 0.000006; five seeds hold 80% of A
logits: median SD across seeds 0.260; SD of the ensemble logit over events 2.639
deciles of the ensemble score: median across-seed logit SD: 0.310 0.271 0.256 0.247 0.244 0.244 0.246 0.250 0.258 0.284
check: mean gain through positives +0.002373, through negatives +0.002373
share of the gain by decile, through positives: -0.00 -0.02 -0.01 0.06 0.17 0.25 0.27 0.19 0.09 0.02
share of the gain by decile, through negatives: 0.01 0.09 0.22 0.29 0.24 0.14 0.04 -0.02 -0.02 -0.00
unselected checkpoints at epoch 120 (five-seed ensemble vs mean member):
  final weights: members 0.88108 ± 0.00054, ensemble 0.90007, gain +0.01899
  1-epoch EMA  : members 0.88151 ± 0.00057, ensemble 0.90015, gain +0.01865
  5-epoch EMA  : members 0.88351 ± 0.00052, ensemble 0.90054, gain +0.01703
```

## Analysis
Rule 1 applies: the gain over the mean member, +0.00237 (jackknife over seeds SE 0.00008), is above 0.0005, so the
hypothesis is supported. The ensemble reads 0.90116 (DeLong SE 0.00042 over the 500,000 validation rows, the same as
each member's) against 0.89878 (seed SD 0.00013) for one seed, and +0.00227 over the best member (paired DeLong SE
0.00007, z about 31). The predicted size failed: the gain is about three times the predicted +0.0003 to +0.0008. That
prediction was anchored to E003's gain over its best member (+0.00133 ± 0.00011); on the rule's own measure, the gain
over the mean member, E003's five DN seeds gained +0.0040, more than E028's +0.0024, while over the best member they
gained less (+0.0013 against +0.0023) because the DN seeds' AUCs spread more. The reasoning's direction holds: E028's
seeds rank the validation events more alike (rank correlation 0.986, against 0.970-0.978 for DN pairs, E006).

Each added member still helps, by +0.00050, +0.00025 and +0.00015 for the third, fourth and fifth. The subset means
follow A (1 - 1/k) with A = +0.00296 (largest residual 6e-6), so five seeds hold 80% of the gain an unlimited ensemble
would reach and more seeds would add at most about +0.0006. The seeds' logits differ by 0.26 (median standard deviation
across seeds), nearly uniformly over the score range (0.24-0.31 by decile of the ensemble score), against a spread of
the ensemble logit over events of 2.64; the gain is realized in the middle deciles, where positives and negatives
overlap (deciles 5-8 carry 88% of it through the positives, deciles 3-6 89% through the negatives). At 10M training
rows a single E028 network still carries seed variance in its predictions, which the 0.00013 seed spread of its AUC
does not show.

The rule fixes one consequence: distillation of the five-seed ensemble into one 5x512 network enters Next up first
among the ensemble-type methods (E032), TabM after it. Two decisions were taken after the result and are recorded in
the agenda's decision log: Next up 2 is reordered by expected gain per hour, E033 first; and a compute bar for new
architectures: a candidate whose training takes c times E028's per seed (wall-clock on this machine) is worth adopting
only if its val AUC at its own validation-selected checkpoint beats the c-seed E028 ensemble at ema1_best, 0.90026,
0.90076, 0.90101 and 0.90116 for c = 2 to 5 (means over subsets), interpolated linearly for a non-integer c from
0.89878 at c = 1, with its inference cost reported beside it.

Cost of the ensemble: five networks of 1,071,105 parameters each, 28,811 s of training in all (5,358-7,125 s per
seed), five forward passes per event.

Limits, as fixed in advance: one ensemble, of checkpoints selected on the same validation rows, so this ranks methods
and is not a claim that ensembles beat the single model. The selection matters little next to the gain: ensembles of
the unselected epoch-120 checkpoints gain +0.0170 to +0.0190 over their mean members (post hoc above). There the seeds
have each lost about 0.017 of val AUC (issue I006), yet their ensembles read 0.90007-0.90054: the late decline is
largely specific to each seed, which bears on I006 and on the teacher checkpoint of E032.

Rigor review (2026-12-17): accept with caveats. Its required fixes to the wording (the labels of the ± figures, the
comparison with E003, where the seeds differ, the rule's consequence apart from later decisions, the failed size
prediction and the cost) are applied above. Order of pre-registration, checked by the review in the session
transcript because the record is not yet committed: hypothesis and rule written 2026-12-18 01:41:37 UTC, script
01:41:53, both commands 01:41:55, Results 01:43:43.

## Follow-ups
- E032 (distillation of this ensemble), E033 (symmetry averaging of E028), E034 (object transformer, against the
  compute bar above).
- The ensemble as a model needs its own registered test evaluation, the user's decision. The rigor review listed what
  it must fix in advance: the model (runs s4-s8 at ema1_best, unweighted mean of probabilities; subsets, other
  averages, symmetry averaging and E029's runs are other models); how the access is logged (`labmind ensemble` writes no
  ledger entry for test@ reads, agenda open question 6, so `higgs.evaluate` or labmind must cover it first, or the
  user approves a one-off readout that writes its own entry); integrity checks (checkpoint hashes, members' test AUCs
  equal to their ledger entries, the same 500,000 rows); the claim type (descriptive for one ensemble, or a claim that
  needs five independent five-seed ensembles, 20 more seeds); its relation to objective 2 (E028 carries it; the
  ensemble is better at higher compute); disclosures (selection on validation, members' test AUCs 0.89881-0.89920
  already known, the test history of E022 and E028); the noise (evaluation SE about 0.0004 on test, members' errors
  correlated at about 0.96); and a readout script committed before the look.
- I006: the epoch-120 ensembles (post hoc above) are recorded in its Diagnosis.

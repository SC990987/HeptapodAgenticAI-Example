# labmind compare, leaderboard and writeup read metrics at the best-val-AUC epoch, not at the final weights that train.select: final keeps

<!-- labmind:begin facts -->
This report documents issue [I004-labmind-tables-read-best-epoch-not-final](../../memory/issues/I004-labmind-tables-read-best-epoch-not-final.md), which has status open and severity medium. The study is at step 1 of 6 of the fix workflow (problem and evidence). Steps 2 to 6 remain (fixes from the literature; fix experiments; best fix and memory update; final model; final report).

The primary metric is `val_auc` (higher is better), and models are selected on validation data only.

The tables, figures, reproducibility record and references are generated from the run records and memory by `labmind writeup I004-labmind-tables-read-best-epoch-not-final` (labmind 0.2.0, 2026-12-14); the rest of the text is kept when they are refreshed.
<!-- labmind:end facts -->

## Summary
<!-- Written last, three to six sentences, for a reader who opens nothing else: the problem and its size, its
cause, the fix and the paper it came from, its effect with uncertainty on the issue metric and on the primary
metric, and the final model's result. This paragraph becomes the abstract. Delete this comment when done. -->

## 1. Problem and evidence
<!-- labmind:begin evidence -->
The issue also cites [E014](../../memory/experiments/E014-weight-decay-2e-2-against-1e-4-for-the-l.md), [E015](../../memory/experiments/E015-dropout-0-1-on-every-hidden-layer-of-the.md), [E016](../../memory/experiments/E016-dropout-0-2-on-every-hidden-layer-of-the.md), and `script:analysis/i002_screen_readout.py` as evidence.
<!-- labmind:end evidence -->

<!-- One to three paragraphs: what goes wrong, where and how much (the measurement, the numbers over seeds, the
analysis script by path), with figures saved in figures/ and shown here as ![caption](figures/<name>.png), then
what the diagnosis checked and ruled out. Delete this comment when done. -->

## 2. Fixes from the literature
<!-- How the search was run (phrasings, sources, citations followed), then a table with one row per candidate
(fix, source with section or table, mechanism it addresses, reported effect and setting, cost, decision) and a
paragraph on why each was tested or set aside. Cite papers as [@BibTeXKey], the key in each paper card's
Citation section. Delete this comment when done. -->

## 3. Experiments
<!-- labmind:begin experiments -->
No experiments belong to this study yet.
<!-- labmind:end experiments -->

<!-- The design in one or two paragraphs: the control, what each arm changes, fidelity, seeds, and the decision
rules fixed before the runs, quoted from the experiment records. Delete this comment when done. -->

## 4. Results
<!-- labmind:begin results -->
No runs yet.
<!-- labmind:end results -->

<!-- What the numbers show, rule by rule, and the rigor review's verdict with its caveats. Delete this comment
when done. -->

## 5. Best fix and final model
<!-- The fix chosen and why; how it was combined with the best configuration so far; the final runs (seeds,
fidelity); the pre-registered test evaluation and its result; where the final model's checkpoints are. Delete
this comment when done. -->

## 6. Discussion and limitations
<!-- Why the fix works (the mechanism), when it should not be expected to, the largest threat to validity and what
would remove it, open questions. Delete this comment when done. -->

## 7. What changed in memory
<!-- The issue's status, the experiments' verdicts, the lessons and techniques created or updated, and the agenda
decisions, by id. Delete this comment when done. -->

## Reproducibility
<!-- labmind:begin provenance -->
No runs yet.
<!-- labmind:end provenance -->

## References
<!-- labmind:begin references -->
The text cites no papers.
<!-- labmind:end references -->

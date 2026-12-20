# TabM's first-layer adapters switch off the six azimuthal angles in every member, which then underfit (E040: kept EMA-1 val AUC 0.0167 below its MLP control)

<!-- labmind:begin facts -->
This report documents issue [I008-tabm-s-first-layer-adapters-switch-off-t](../../memory/issues/I008-tabm-s-first-layer-adapters-switch-off-t.md), which has status wontfix and severity medium. The study is at step 1 of 6 of the fix workflow (problem and evidence). Steps 2 to 6 remain (fixes from the literature; fix experiments; best fix and memory update; final model; final report).

The problem is measured by `val_auc_drop_phi_permuted` (higher is better), read at the checkpoint that `val_auc` selects. The primary metric is `val_auc` (higher is better), and models are selected on validation data only.

The tables, figures, reproducibility record and references are generated from the run records and memory by `labmind writeup I008-tabm-s-first-layer-adapters-switch-off-t` (labmind 0.2.0, 2026-12-19); the rest of the text is kept when they are refreshed.
<!-- labmind:end facts -->

## Summary
This issue was closed without a study on 2026-12-19 by the user's decision: the project's priority became the highest
AUC, and TabM had already left the plan under E040's rule 2. In E040, TabM with four members on E035's MLP read a kept
1-epoch EMA val AUC 0.0167 below its MLP control (0.87993 against 0.89668, one seed), and its first-layer adapters
switched off the six azimuthal angles in every member. The evidence, the checks that found no implementation defect
and the ranked candidate causes are in the E040 report (`reports/E040-tabm-with-four-weight-sharing-members-on/`) and
in the issue's Diagnosis. No fix was tested, so the sections below are not written.

## 1. Problem and evidence
<!-- labmind:begin evidence -->
The problem shows in run `e040-tabm/f0893afa0a-s1` (seed 1, completed): its best `val_auc` is 0.8797 at epoch 39; `val_auc_drop_phi_permuted` was not logged.

The issue also cites [E040](../../memory/experiments/E040-tabm-with-four-weight-sharing-members-on.md), `script:analysis/e040_tabm_diagnosis.py`, `script:analysis/q015_q016_phi_permutation.py`, and `script:analysis/q015_q016_slices.py` as evidence.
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

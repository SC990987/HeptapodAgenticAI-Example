# iCloud sync leaves stale checkpoints and conflict copies in runs/

<!-- labmind:begin facts -->
This report documents issue [I009-icloud-sync-leaves-stale-checkpoints-and](../../memory/issues/I009-icloud-sync-leaves-stale-checkpoints-and.md), which has status wontfix and severity medium. The study is at step 1 of 6 of the fix workflow (problem and evidence). Steps 2 to 6 remain (fixes from the literature; fix experiments; best fix and memory update; final model; final report).

The problem is measured by `val_stale_or_copied_checkpoints` (lower is better), read at the checkpoint that `val_auc` selects. The primary metric is `val_auc` (higher is better), and models are selected on validation data only.

The tables, figures, reproducibility record and references are generated from the run records and memory by `labmind writeup I009-icloud-sync-leaves-stale-checkpoints-and` (labmind 0.2.0, 2026-12-20); the rest of the text is kept when they are refreshed.
<!-- labmind:end facts -->

## Summary
<!-- Written last, three to six sentences, for a reader who opens nothing else: the problem and its size, its
cause, the fix and the paper it came from, its effect with uncertainty on the issue metric and on the primary
metric, and the final model's result. This paragraph becomes the abstract. Delete this comment when done. -->

## 1. Problem and evidence
<!-- labmind:begin evidence -->
The problem shows in these runs, listed in the issue's `evidence` field:

| Run | State | Seed | Best val_auc | At epoch | val_stale_or_copied_checkpoints at that checkpoint |
| :-- | :-- | :-- | --: | --: | --: |
| `e047-curve-mlp/aed01378f1-s1` | completed | 1 | 0.8434 | 24 | not logged |
| `e047-curve-objformer/b9c8264d39-s1` | completed | 1 | 0.8964 | 37 | not logged |

The issue also cites [E047](../../memory/experiments/E047-validation-auc-against-the-number-of-tra.md) and `script:analysis/i009_checkpoint_scan.py` as evidence.
<!-- labmind:end evidence -->

The project folder lies in iCloud Drive, so the sync client uploads `runs/` (12 GB) and `data/` (3.8 GB) while
training replaces checkpoint files inside them. A scan of every run folder on 2026-12-20
(`analysis/i009_checkpoint_scan.py`, output in `tables/checkpoint_scan.txt`) compares the epoch stored in each
`last.pt`, `best.pt` and `ema<k>_best.pt` with the run's `summary.json`, and lists every file named `<stem> <n>.<ext>`,
the sync client's name for a conflict copy. Of 488 checkpoints in 180 run folders, one disagrees with its record:
`e047-curve-mlp/aed01378f1-s1/checkpoints/last.pt` holds epoch 38 (step 23,180) of a run that completed 40 epochs,
and the run's final state (epoch 40, step 24,400) sits in a conflict copy, `last 2.pt`. A second run,
`e047-curve-objformer/b9c8264d39-s1`, has a conflict copy of its kept 1-epoch EMA, `ema1_best 2.pt`, holding an older
best (epoch 17), while `ema1_best.pt` holds the recorded one (epoch 31). No file has been evicted to the cloud; the run
still training (q007's seed 5, E004) was not checked. The issue metric, `stale_or_copied_checkpoints` (checkpoints
whose stored epoch disagrees with their record, plus conflict copies under `runs/` and `data/`), is 3. The scan
computes it from the files; training does not log it, which is why the generated table shows it as not logged.

No reported result rests on the two affected files: E047 read each run at `ema1_best` and checked every readout
against its training record. The exposure lies ahead. E004's registered test evaluation reads the final weights
(`last.pt`) of five runs, and a resume or a `--checkpoint final` readout of `aed01378f1-s1` would load epoch 38
without any error.

The diagnosis ruled out the project's own code. labmind's `Checkpointer.save` writes each checkpoint to a hidden
temporary file, flushes it to disk and renames it over the target with `os.replace` (labmind 0.2.0,
`src/labmind/checkpoint.py`, l.97-104), and no code in the project produces the `<stem> <n>` name. Both copies have
whole-second birth times (1797733403.000000000 and 1797739391.000000000), unlike the fractional birth times of the
files the training wrote in the same folders, which marks the sync client as their author. The runs' records do not
predict which runs were hit: the two ran at 5.7 and 66.5 s per epoch, E047's other 13 runs at 4.3-83.9 s, and the
smoke and MPS-check runs at 0.0-13.1 s, all without copies. Both conflicts arose in one queue, q019, on the evening of
2026-12-19.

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

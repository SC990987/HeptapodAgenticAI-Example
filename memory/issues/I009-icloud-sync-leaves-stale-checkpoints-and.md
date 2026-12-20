---
type: issue
id: I009-icloud-sync-leaves-stale-checkpoints-and
title: iCloud sync leaves stale checkpoints and conflict copies in runs/
status: wontfix
severity: medium
phase: evidence
metric: stale_or_copied_checkpoints
metric_mode: min
evidence: ['run:e047-curve-mlp/aed01378f1-s1', 'run:e047-curve-objformer/b9c8264d39-s1',
  E047-validation-auc-against-the-number-of-tra, 'script:analysis/i009_checkpoint_scan.py']
sources: []
experiments: []
tags: [infrastructure, checkpoints, icloud, file-sync, provenance, test-hygiene]
created: '2026-12-20'
updated: '2026-12-20'
reason: 'Closed without a study by the user''s decision of 2026-12-20, to move on
  to the next experiments (E049, E050). The evidence stands as recorded; two checks
  that cost nothing stay inside the experiments: q020''s readout compares each kept
  checkpoint with its record and looks for copies, and E004''s seed 5 goes through
  analysis/i009_checkpoint_scan.py before its test look.'
---

## Symptom
Found 2026-12-20 while the project folder was checked for iCloud copies after the merge of `symmetry-copies-option`
(that merge made none). The project sits in iCloud Drive, which syncs `runs/` (12 GB) and `data/` (3.8 GB) while
training replaces checkpoints in place. Two checkpoints written during q019 (E047, evening of 2026-12-19) have iCloud
conflict copies, and in one run the checkpoint under the canonical name is stale:
- `runs/e047-curve-mlp/aed01378f1-s1/checkpoints/last.pt` holds epoch 38 (step 23,180), while the run completed 40
  epochs (summary.json `epochs_completed` 40); its final state, epoch 40 (step 24,400, `stop_reason`
  early_stopping), is in `last 2.pt`. A `--checkpoint final` readout of this run, or a resume, would read epoch 38.
- `runs/e047-curve-objformer/b9c8264d39-s1/checkpoints/ema1_best.pt` is right (epoch 31, as summary.json
  `ema.best.ema1`); `ema1_best 2.pt` holds an older best, epoch 17.

Measured by `analysis/i009_checkpoint_scan.py` (2026-12-20, 2.2 s; output
`reports/I009-icloud-sync-leaves-stale-checkpoints-and/tables/checkpoint_scan.txt`), which compares the epoch stored in
every `last.pt`, `best.pt` and `ema<k>_best.pt` with the run's summary.json and lists every file named
`<stem> <n>.<ext>` (iCloud's naming for conflict copies) and every evicted (dataless) file in the project: 180 run
folders, 488 checkpoints checked, one stored epoch that disagrees with its record (the `last.pt` above), two conflict
copies (both above), no evicted file; q007's seed 5 was not checked because it is training. Issue metric
`stale_or_copied_checkpoints` (minimize): checkpoints whose stored epoch disagrees with their record plus conflict
copies under `runs/` and `data/`; 3 on 2026-12-20. It is measured by the scan, not logged by training.

No reported number changes: E047 read every run at `ema1_best` and checked each CPU readout against the training
record. E004 seeds 1-4 hold their final epoch in `last.pt` and have no copies (scan above); E004's registered test
evaluation reads `--checkpoint final` (`last.pt`) of seeds 1-5, so seed 5 must pass the scan before that look.

## Diagnosis
Candidate causes and checks:
1. The project's own code writes the copies: ruled out. labmind's `Checkpointer.save` writes `.<name>.tmp`, fsyncs it
   and renames it over `<name>.pt` with `os.replace` (`../labmind/src/labmind/checkpoint.py`, l.97-104); nothing in
   `src/higgs/` or labmind names a file `<stem> <n>.pt`. In the two affected runs, each checkpoint our code wrote has a
   birth time within 0.03 s of its modification time, in fractions of a second (a new inode per save), while both
   copies' birth times are whole seconds (`last 2.pt` 1797733403.000000000, `ema1_best 2.pt` 1797739391.000000000; `stat`),
   the signature of a file created by the sync daemon.
2. The run stopped early, so `last.pt` is its true end: ruled out. summary.json and `last 2.pt` both record epoch 40,
   step 24,400.
3. iCloud evicted files to the cloud: none is evicted (no dataless flag anywhere in the project).
4. iCloud Drive's sync raced with checkpoint replacement: consistent with all of the above. In `aed01378f1-s1` the
   canonical name ended on the older version (`last.pt`, written at 1797733398.43, epoch 38) and the final save on the
   copy (modified at 1797733409.49, epoch 40); in `b9c8264d39-s1` the copy holds the older version. The daemon's
   conflict resolution can therefore leave either version under the canonical name, and nothing in the run's own
   records shows it. The rate of replacement does not explain which runs were hit: the two ran at 5.7 and 66.5 s per
   epoch (runs.jsonl, active seconds over epochs; the second copy is of `ema1_best.pt`, which is replaced only at a new
   best), while E047's other 13 runs (4.3-83.9 s per epoch), the smoke and MPS-check runs (0.0-13.1 s) and every other
   run have no copy. Both conflicts fall in one queue, q019, on the evening of 2026-12-19; what the daemon was doing then
   (an upload of `runs/`, for instance) is not recorded on this machine in a form checked here.

Exposure: any readout, resume (`train.init_from`, the same config and seed) or test look that opens a checkpoint by
name. q020's readout (`analysis/q020_readout.py`, E049 and E050) checks each run's kept EMA-1 checkpoint against its
record before any rule is read.

## Literature
Phrasings: stale or conflicted checkpoint files under a cloud file-synchronization client; crash-consistent
checkpoint installation and integrity validation (systems); write-write conflicts and last-writer-wins resolution in
file synchronization (distributed systems); POSIX rename atomicity under a sync layer. Searches 2026-12-20 (`labmind
lit search`): "silent checkpoint corruption in deep learning training" (0 matches); abstracts with checkpoint,
corruption and training (54 matches; one on topic, arXiv:2511.18323, checkpoint write protocols and a SHA-256
integrity guard on macOS/APFS); abstracts with iCloud (17 matches; one on topic, arXiv:2602.19433, iCloud Drive's
divergence from POSIX file semantics). Neither was carded or read: the study stopped at step 2 (Resolution).

## Candidate fixes
Not tested; listed as they stood when the study stopped.
1. Keep `runs/` and `data/` out of the synced tree: rename them `runs.nosync` and `data.nosync` (the project's venv
   already lives in `.venv.nosync`) with symlinks under the old names, after q007 ends. Run records and the test ledger
   store run ids, not paths, so they stay valid; labmind's `Project.rel` resolves symlinks, so printed paths would read
   `runs.nosync/...`; `.gitignore`'s `runs/` matches directories only and would need `/runs` and `/data`. The cloud
   copy of `runs/` would be removed from iCloud.
2. Detection before use: `analysis/i009_checkpoint_scan.py` (2 s for the whole project) before any readout, resume or
   test look that opens a checkpoint by name; q020's readout checks its runs this way.

## Resolution
Closed as wontfix on 2026-12-20, without a study, by the user's decision to move on to the next experiments (E049,
E050). The evidence above stands. Kept, at no cost to the experiments: q020's readout checks each kept checkpoint's
stored epoch and looks for copies before E049's and E050's rules are read, and E004's seed 5 goes through
`analysis/i009_checkpoint_scan.py` before E004's registered test look (it reads `last.pt`). The stale
`e047-curve-mlp/aed01378f1-s1/checkpoints/last.pt` stays as it is (run folders are not edited); a `--checkpoint
final` readout or resume of that run must use the state in `last 2.pt`, epoch 40.

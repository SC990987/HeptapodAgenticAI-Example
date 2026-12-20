---
type: lesson
id: commit-an-experiment-s-registration-before-its-first-run-an
title: 'Commit an experiment''s registration before its first run: an untracked record''s
  rule text has no witness'
kind: pitfall
status: supported
scope: [process, pre-registration, provenance, git]
evidence: [E045-final-ensemble-q018-s-transformer-seeds, E047-validation-auc-against-the-number-of-tra]
sources: []
created: '2026-12-20'
updated: '2026-12-20'
---

## Lesson
Commit an experiment's registration (the record's hypothesis, rule and analysis choices, its readout script and its
configs and queue) before its first run starts, with the user's approval. A run's `code.diff` snapshot holds tracked
files only, and file times attest scripts and configs but not what an untracked record said, so a record committed after
runs have finished leaves "written before any result" resting on the author's word.

## When it applies (and when it does not)
- Every experiment with a decision rule. The test-set rule (CLAUDE.md) already requires a committed readout before a
  test look; this extends the habit to validation-only experiments and to the record itself.
- In this project commits are made only when the user asks and are merged by the user, so the commit is requested when
  the registration is ready, before the queue command is given.
- It does not change what may be read during training: `labmind status` prints a running run's latest validation AUC,
  which a record's provenance note should mention when it was read.

## Evidence
- E045 (decision log, 2026-12-19, 22:50 CST): checksums taken at 09:28:52 pinned the three records but not
  `analysis/final_ensemble_readout.py`, last changed at 10:10:41 after E034 seed 1's first ten epochs had been read; the
  commit (6345e0a) came at 21:59, after q018 had ended. The selection depended on none of the script's readings, but the
  record and the commit message needed a correction.
- E047 (rigor review of 2026-12-20, finding 8): the record was untracked until 6345e0a at 21:59 CST, after six of q019's
  15 runs had finished. The readout (file time 16:43), the queue (16:41), the configs (16:22) and the first run's
  `code.diff` (the agenda's log of the rule's amendment, 20:16) attest the rest, but no file holds the record's rule
  text before 21:59 (E047, Results).

## How to apply
- When the record's Hypothesis and rule, its self-tested readout, its configs and its queue are ready, ask the user to
  approve one commit of them, then give the queue command.
- Write the commit's hash into the record's Setup; for a test evaluation, the registered readout checks that the record
  and script are committed and unchanged (as `analysis/final_ensemble_readout.py --test` does).
- If runs start before the commit, write a provenance note in the record's Results: what was written when, the file
  times and snapshots that attest it, and what was read before the commit.

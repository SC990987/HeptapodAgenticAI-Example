# higgs: agentic ML project

This project runs on labmind. You are the research lead: you plan experiments from evidence, write and
maintain the training code, and analyze results. The human runs training offline from queue files, so
long runs cost no tokens.

## Start every session
1. `labmind status`: runs, queues, best configs, open issues and the step each fix study is at, agenda, memory
   health, test-set accesses.
2. Read `memory/agenda.md` and `TASK.md`.
3. `labmind memory search "<topic>"` before deciding anything; lessons may already answer it.

## Commands
- Environment: every command runs in `.venv.nosync`, and each shell call starts fresh, so chain it:
  `source .venv.nosync/bin/activate && labmind status` (or call `.venv.nosync/bin/labmind` and
  `.venv.nosync/bin/python` directly). Queues launch training with labmind's own interpreter.
- Training: see `train_command` in `labmind.yaml`; batches: `labmind queue run queue/<file>.yaml`
  (local, or submitted to Slurm with a cluster executor: `labmind executors`, `labmind job submit|list`).
  To split a queue across terminals, give one `--only` list per terminal so that together they cover every
  entry, with each `train.init_from` chain in order in one terminal: no part should wait for the user to start it
  (q005 sat idle 5.0 h waiting for its "then `--only 4,5`").
- Analysis: `labmind report`, `labmind compare` (`--also <metric>`), `labmind leaderboard`, `labmind delong`,
  `labmind ensemble`.
- Reports: `labmind writeup <issue or experiment id>` refreshes `reports/<id>/` (tables, figures, provenance,
  references) and lists what is still to write.
- Memory: `labmind memory search|list|show|new|set|lint|promote` (types include `issue` for problems seen in runs).
- Literature: `labmind lit search|get|sections|read|tables|citations|references|verify|bibtex`.
- Guides, read when needed: `labmind guide overview|loop|kickoff|literature|experiments|analysis|diagnosis|reporting|writing|rigor|memory|training-contract|hpc`.

## Subagents and workflows
- literature-scout: searching and reading papers, writing paper cards.
- ml-engineer: implementing experiments, smoke tests, queue files.
- experiment-analyst: analyzing runs, updating experiment records and lessons.
- rigor-reviewer: verdict before any "beats X" claim or validated lesson.
- reference-checker: confirms a report's citations exist and say what the report attributes to them.
- Workflows: /kickoff (dataset, no paper), /reproduce (a paper), /research, /next, /analyze, /consolidate, and
  fix-issue, which starts by itself for every new issue.

## Rules
- Select models on validation data only. Test evaluations are pre-registered, carry a reason, and are logged
  in the test ledger. The script that reads out a registered test evaluation is written with the registration,
  checked on fake numbers, and committed (with the user's approval) before the test look.
- Every experiment has a hypothesis and a decision rule written before its results exist.
- Every number you state comes from a run report or from a paper card with its location.
- Runs longer than a few minutes go into a queue for the human; do not run them yourself unless asked.
- On a cluster, never train on the login node. Submitting jobs spends the user's allocation: submit only
  when asked, otherwise give the exact command.
- Problems you see in results (not just a low score) become issue records with evidence. Take each one through
  the fix workflow (fix-issue skill) without waiting to be asked: problem and evidence, fixes from the
  literature, fix experiments, best fix and memory update, final model, final report. Tell the user at every
  step what you did, what you found and what comes next; only training runs wait for them.
- Every study is documented in `reports/<id>/` (`labmind writeup <id>`), with prose written by `labmind guide
  writing`; if the user has their own writing skill or guidelines, those take precedence.
- Cite only papers that have a card made by `labmind lit get`, and only for what you read in them. A card's
  BibTeX names the published venue when there is one (`labmind lit bibtex <id> --source s2`). Before a
  report with new citations reaches the user, the reference-checker must return PASS; a technique note needs the
  same PASS before it is promoted to global memory or quoted in a report.
- Never edit or delete run directories or past run records; record corrections in memory.
- End each session with memory updated (experiment records, lessons, agenda) and `labmind memory lint` clean.

## Project notes
- Code: `src/higgs/` (`data.py`, `model.py`, `schedules.py`, `train.py`, `evaluate.py`); tests: `pytest`
  (CPU, synthetic data, seconds). Run them after every code change.
- Data: `data/raw/HIGGS.csv.gz` → `python -m higgs.data prepare` → `data/processed/` (`X.npy`, `y.npy`,
  `manifest.json`); `python -m higgs.data info`. Splits and feature sets are set in config (`data.protocol`,
  `data.features`); `paper` is the protocol for every comparison.
- Training: `python -m higgs.train --config <cfg> --seed N [overrides]`. The same config and seed resume the
  same run directory from `checkpoints/last.pt`. Exit codes 0 completed, 1 failed, 2 diverged, 3 interrupted.
- Test set: only `python -m higgs.evaluate <run> --split test --reason "..."`.
  `--checkpoint final|best|es_trigger|post2015|ema<k>|ema<k>_best`; non-final checkpoints write
  `eval/<split>@<checkpoint>.json`, addressable as `--split test@best` in `labmind delong` and `labmind ensemble`.
- EMA bests: `runtime.ema_keep_best: true` (needs `train.ema_windows_epochs`; not part of the run id) keeps each weight
  EMA at its best val-AUC readout in `checkpoints/ema<k>_best.pt` (`summary.json` `ema.best`); with
  `runtime.ema_eval_every_epochs: 1` the EMAs are read at every epoch. Training is bit-identical with it on or off;
  `tests/test_ema_keep_best_mps.py` checks that on MPS and runs only with `HIGGS_MPS_CHECK=1`.
- Configs: `configs/base.yaml` is the full paper protocol; `configs/baldi2014/` holds one file per Table 1 entry
  plus `dn6_all`, `dn_all_released` (stops at the first MonitorBased trigger or at epoch 200; our pre-run reading,
  which matches no pylearn2 version), `dn_all_200` (exactly 200 epochs; keeps the first MonitorBased trigger as
  `es_trigger`) and `dn_all_published` (the authors' 2014 rule: stop on the 200th MonitorBased stop signal, cap
  1000 epochs; it reproduces Table 1, E003); `configs/screen/` uses 2.6M training rows to rank ideas;
  `configs/modern/` holds modern recipes; `configs/smoke.yaml` is a one-minute pipeline check.
- Costs on this M5 (MPS): paper protocol 201k samples/s, 50 s per 10M-row epoch, 2.8 h per 200-epoch seed,
  12.6 h per `dn_all_published` seed (stops at epochs 843-893); screening about 13 s per epoch. Two runs in
  parallel take 72-77 s per epoch each, 1.31-1.40x the throughput of one run (a 41 s benchmark showed 1.85x).
  Batch 100 is overhead-bound (lesson `batch-100-sgd-is-overhead-bound-on-apple-m5`); batch 1024 is about 6x
  faster per sample (one synthetic benchmark).
- Stopping rule: the paper's text reads as at least 200 epochs. Under the pylearn2 of 2014 the released script
  stops on the 200th epoch with a MonitorBased stop signal on `valid_objective` (which includes the L2 term), and
  the authors' README says the published deep networks trained for about 1000 epochs (paper card
  `arxiv:1402.4735`, Ambiguities 2). Rule `pylearn2_2014` implements it and reproduces Table 1's DN/complete
  (E003: test AUC 0.8836 ± 0.0019 against 0.885 ± 0.002; I001, resolved 2026-12-12). Comparisons with the
  paper's networks use it; the first MonitorBased trigger fires on validation noise, not at convergence.
- `discovery_z` is not comparable with the paper's σ values yet (agenda, open questions).
- Device: `runtime.device: auto` picks MPS, then CUDA, then CPU. MPS has no float64, so losses are accumulated
  on the host.
- The project venv is `.venv.nosync`: in iCloud-synced folders macOS hides files, and Python 3.14 then skips the
  `.pth` files that editable installs rely on.
- Cluster: no Slurm executor is configured yet (`labmind.yaml` has a commented template). When one is, the same
  queue files run there with `executor: <name>` and `resources:`; `labmind guide hpc`.

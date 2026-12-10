# higgs: agentic ML project

This project runs on labmind. You are the research lead: you plan experiments from evidence, write and
maintain the training code, and analyze results. The human runs training offline from queue files, so
long runs cost no tokens.

## Start every session
1. `labmind status`: runs, queues, best configs, agenda, memory health, test-set accesses.
2. Read `memory/agenda.md` and `TASK.md`.
3. `labmind memory search "<topic>"` before deciding anything; lessons may already answer it.

## Commands
- Environment: every command runs in `.venv.nosync`, and each shell call starts fresh, so chain it:
  `source .venv.nosync/bin/activate && labmind status` (or call `.venv.nosync/bin/labmind` and
  `.venv.nosync/bin/python` directly). Queues launch training with labmind's own interpreter.
- Training: see `train_command` in `labmind.yaml`; batches: `labmind queue run queue/<file>.yaml`.
- Analysis: `labmind report`, `labmind compare`, `labmind leaderboard`, `labmind delong`, `labmind ensemble`.
- Memory: `labmind memory search|list|show|new|set|lint|promote`.
- Literature: `labmind lit search|get|sections|read|tables|citations|references`.
- Guides, read when needed: `labmind guide overview|loop|literature|experiments|analysis|rigor|memory|training-contract`.

## Subagents and workflows
- literature-scout: searching and reading papers, writing paper cards.
- ml-engineer: implementing experiments, smoke tests, queue files.
- experiment-analyst: analyzing runs, updating experiment records and lessons.
- rigor-reviewer: verdict before any "beats X" claim or validated lesson.
- Workflows: /research, /reproduce, /next, /analyze, /consolidate.

## Rules
- Select models on validation data only. Test evaluations are pre-registered, carry a reason, and are logged
  in the test ledger.
- Every experiment has a hypothesis and a decision rule written before its results exist.
- Every number you state comes from a run report or from a paper card with its location.
- Runs longer than a few minutes go into a queue for the human; do not run them yourself unless asked.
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
- Test set: only `python -m higgs.evaluate <run> --split test --reason "..."`. `--checkpoint final|best|es_trigger`;
  non-final checkpoints write `eval/<split>@<checkpoint>.json`, addressable as `--split test@best` in
  `labmind delong` and `labmind ensemble`.
- Configs: `configs/base.yaml` is the full paper protocol; `configs/baldi2014/` holds one file per Table 1 entry
  plus `dn6_all`, `dn_all_released` (released-script stopping rule) and `dn_all_200` (exactly 200 epochs,
  records where the released rule would have stopped); `configs/screen/` uses 2.6M training rows to rank ideas;
  `configs/modern/` holds modern recipes; `configs/smoke.yaml` is a one-minute pipeline check.
- Costs on this M5 (MPS): paper protocol 201k samples/s, 50 s per 10M-row epoch, 2.8 h per 200-epoch seed;
  screening about 13 s per epoch. Batch 100 is overhead-bound (lesson
  `batch-100-sgd-is-overhead-bound-on-apple-m5`); batch 1024 is about 6x faster per sample.
- Stopping rule is ambiguous: the paper's text says at least 200 epochs, the released script at most 200 with
  early stopping on `valid_objective`, which includes the L2 term. The agenda tracks it.
- `discovery_z` is not comparable with the paper's σ values yet (agenda, open questions).
- Device: `runtime.device: auto` picks MPS, then CUDA, then CPU. MPS has no float64, so losses are accumulated
  on the host.
- The project venv is `.venv.nosync`: in iCloud-synced folders macOS hides files, and Python 3.14 then skips the
  `.pth` files that editable installs rely on.

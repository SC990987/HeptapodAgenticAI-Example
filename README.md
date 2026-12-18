# HIGGS with labmind

This project reproduces, and then tries to beat, the deep-learning results of Baldi, Sadowski & Whiteson,
*Searching for exotic particles in high-energy physics with deep learning*, Nature Communications 5, 4308
(2014), [arXiv:1402.4735](https://arxiv.org/abs/1402.4735). It uses the UCI HIGGS dataset (11 million
simulated collision events). An AI research agent, working through [labmind](../labmind), plans the
experiments and writes the code and queue files. You run training offline, for example overnight, and then
ask the agent to analyze the results and plan what comes next. Training costs no tokens.

| Target | Test AUC | Source |
|---|---|---|
| Reproduce: deep network, 4 hidden layers of 300, all 28 features | 0.885 ± 0.002 | Table 1 |
| Beat: deep network, 5 hidden layers of 300 | 0.893 | Suppl. Table 3 |

The goals, data, protocol and constraints are in [TASK.md](TASK.md). The agent's plan, open questions and
decisions are in [memory/agenda.md](memory/agenda.md).

## Results

Test AUC, mean ± standard deviation over five seeds. Every model was selected on validation data only, and every
test evaluation was registered before it ran.

| Model | Test AUC | Record |
|---|---|---|
| Reproduction of Table 1's deep network (4 hidden layers of 300, all 28 features), paper protocol | 0.8836 ± 0.0019 | [E003](memory/experiments/E003-final-model-paper-protocol-dn-trained-to.md) |
| 5×512 SiLU MLP, AdamW, cosine schedule over 120 epochs, weight EMA (I002's final model) | 0.8917 ± 0.0018 | [E022](memory/experiments/E022-final-model-of-i002-weight-decay-2e-2-at.md) |
| Best so far: the same MLP with BatchNorm before each SiLU (I003's final model) | 0.89905 ± 0.00016 | [E028](memory/experiments/E028-final-model-of-i003-i002-s-final-configu.md) |

The reproduction agrees with Table 1's 0.885 ± 0.002 (Welch p = 0.29) once training follows the stopping rule of
the authors' 2014 code, which stopped these runs at epochs 843-893 (issue I001).

The best model, E028, is `configs/modern/i003_final.yaml`: five hidden layers of 512 SiLU units with BatchNorm
before each activation, AdamW at learning rate 4e-3 and weight decay 2e-2, batch 1024, and a cosine schedule over
120 epochs. It is read at its 1-epoch weight EMA (a running average of the weights), kept at its best validation
AUC (0.89878 ± 0.00013, epochs 70-75) with BatchNorm statistics re-estimated for the averaged weights. The
checkpoints are `runs/i003-final/1732524321-s4` to `-s8`, `checkpoints/ema1_best.pt`. On test it lies 0.00734
above I002's final model, paired by seed (95% CI +0.00508 to +0.00961), and 0.00605 above the paper's 0.893, with
three qualifications:
- 0.893 is a single published number without a spread. E028 has 2.9 times the parameters of the paper's 6-layer
  network in our count (1,071,105 against 370,201; the paper gives none), at about half the training arithmetic
  of the reproduction (1.5-2.0 h per seed on the M5 against 9.8-13.9 h).
- The gain over I002's model holds at the checkpoints each model keeps. At their final weights E028 is 0.0067
  lower on validation, because it declines late in its schedule (issue I006).
- Beating 0.893 (TASK.md, objective 2) is not claimed yet. It waits for our own five-seed measurement of the
  6-layer network (E004, queue q007, training now), a Welch test against it and a rigor review.

The study is written up in
[reports/I003-deep-modern-mlp-collapses-to-constant/README.md](reports/I003-deep-modern-mlp-collapses-to-constant/README.md).

## Setup

You need Python 3.10 or later.

```bash
python3 -m venv .venv.nosync
source .venv.nosync/bin/activate
pip install "labmind[plots]>=0.2.0" -e ".[dev,fast-prepare]"   # or -e "../labmind[plots]", to work on both
pytest                      # about 20 tests, CPU only, a few seconds
```

labmind is deliberately not a dependency in `pyproject.toml`, so this command installs it: from PyPI, or
from a checkout next to this repository (`-e "../labmind[plots]"`) if you are changing labmind too. The
`plots` extra adds matplotlib, which draws the figures in the study reports.

macOS notes:
- **iCloud-synced folders** (Documents, Desktop): name the virtual environment `*.nosync` as above. iCloud
  marks files in synced folders as hidden, and Python 3.14 skips hidden `.pth` files, which breaks editable
  installs with `ModuleNotFoundError`.
- **python.org builds** ship without CA certificates. labmind's arXiv tools fall back to `certifi` or the
  system bundle on their own. Other tools may need `pip install certifi` or the "Install
  Certificates.command" in the Python folder.

## Data

```bash
mkdir -p data/raw
curl -L -o data/raw/HIGGS.csv.gz \
  https://archive.ics.uci.edu/ml/machine-learning-databases/00280/HIGGS.csv.gz   # 2.8 GB
python -m higgs.data prepare    # about 30 s with pandas; writes data/processed/{X.npy,y.npy,manifest.json}
python -m higgs.data info
```

The manifest records the source file's SHA-256, which should be
`ea302c18164d4e3d916a1e2e83a9a8d07069fa6ebc7771e4c0540d54e593b698`. The splits follow the paper and the
authors' code: rows 0 to 10M train, the next 500k validate, the last 500k test.

## Running training

Training runs from queue files that the agent writes in `queue/`:

```bash
labmind queue list                                  # all queues and their progress
labmind queue run queue/q001-smoke.yaml             # one-minute end-to-end check
labmind queue run queue/q003-reproduce-dn-all.yaml --notify   # about 5.6 h on an M5
labmind queue status queue/q003-reproduce-dn-all.yaml
```

- **Overnight on a laptop:** plug it in, keep the lid open, and prefix the command with `caffeinate -i`
  so macOS does not sleep. A sleeping Mac pauses training until it wakes.
- **Stopping and resuming.** Press Ctrl-C once: the current run saves a checkpoint and exits. Run the same
  command again and the queue continues exactly where it stopped. Resumed training is bit-identical to an
  uninterrupted run, and a test checks this. A second Ctrl-C aborts immediately and loses at most the last
  ten minutes of training.
- **Idempotent.** A run's directory is `runs/<experiment>/<config hash>-s<seed>/`, so re-running a queue
  skips finished runs. Use `--retry-failed` to rerun failed or diverged ones.
- **Single runs** without a queue: `python -m higgs.train --config configs/smoke.yaml --seed 1 train.max_epochs=1`
  (dotted overrides; `+key=value` adds a key, `~key` removes one).
- **Progress:** `labmind status`, `labmind runs`, `labmind report <run>`, or `tail -f runs/<...>/stdout.log`.

Measured on an Apple M5 with 16 GB, using MPS: the paper's protocol (batch 100) processes 201k samples/s,
which is 50 s per epoch over 10M rows and 2.8 h per 200-epoch seed.

## Working with the agent

Start Claude Code in this folder from the activated environment (`source .venv.nosync/bin/activate && claude`),
or open the folder in VS Code and use the Claude Code panel. `CLAUDE.md` tells the agent how to use the
environment. Any agent that reads `AGENTS.md` works too. The agent starts each session with `labmind status`
and the agenda. Its workflows:

| Workflow | What it does |
|---|---|
| `/analyze [runs]` | after a queue: analyzes the runs, applies each experiment's pre-stated decision rule, updates experiment records and lessons |
| `/next [budget] [focus]` | plans the next experiments from the agenda, memory and results, implements and smoke-tests them, writes the queue file |
| `/research <question>` | turns a question into ranked, cited hypotheses: arXiv search, citation graph, paper cards |
| `/reproduce <arxiv id> [result]` | sets up a faithful reproduction: paper card, benchmark file, protocol-matched configs, smoke test, queue |
| `/consolidate` | memory upkeep: lint, merge duplicates, move lessons through their statuses, promote general lessons to global memory |
| `/fix-issue <issue id>` | starts by itself when the agent records a problem (an issue): evidence, fixes from the literature, fix experiments, the best fix with memory updated, the final model, and a report |

The usual loop: the agent writes a queue, you run it overnight, then `/analyze` and `/next`. When the
analysis finds a problem, the agent records it as an issue and takes it through the fix workflow on its own,
sending a short update after each of the six steps; it stops only when a queue needs to run. Subagents
(`.claude/agents/`) split the work into literature scout, ML engineer, experiment analyst, rigor reviewer and
reference checker. The rigor reviewer signs off on any "beats the paper" claim, and the reference checker on
every citation in a report.

Each study ends in `reports/<id>/`: a README with the problem, the fixes tried, results tables, learning
curves and comparison charts (PNG and PDF), the reproducibility record and the references, plus the tables
as CSV and LaTeX and a `references.bib`. `labmind writeup <id>` refreshes one; `reports/README.md` lists
them all.

## Rules the project enforces

- Models are selected on validation data only. The test set is touched only by
  `python -m higgs.evaluate <run> --split test --reason "<pre-registered reason>"`, and each access is logged
  in `memory/experiments/test_ledger.jsonl` (`labmind test-ledger`).
- Every published number lives in `benchmarks/*.yaml` with its location in the paper. Comparisons label
  proxies, such as validation AUC against a published test AUC, as proxies.
- Every experiment states its hypothesis and decision rule before results exist.

## Layout

```
src/higgs/        data.py (prepare, splits), model.py, schedules.py, train.py, evaluate.py
configs/          base.yaml (the paper protocol), baldi2014/ (one per Table 1 entry), screen/, modern/, smoke.yaml
queue/            queue files: what to train next, with seeds and cost estimates
benchmarks/       published results with their locations
memory/           literature/ (paper cards), experiments/ (run records, test ledger), issues/,
                  procedural/ (lessons, playbooks), agenda.md
reports/          one paper-ready report per study, with figures, tables and BibTeX (labmind writeup)
runs/             (git-ignored) one directory per run: config, metrics, checkpoints, evaluations, summary
tests/            CPU tests on synthetic data
```

## Status (2026-12-17)

- Objective 1 is met: E003 reproduces Table 1 (Results above). Objective 2 waits for E004.
- Training: queue q007, E004, the paper's 6-layer network under the authors' 2014 stopping rule (two of five
  seeds done, the third training).
- Issues: I001 and I003 are resolved and I002 is mitigated. Open: I005 (weight-EMA readouts of BatchNorm
  networks used the live network's statistics; fixed in the code and checked, study under way), I006 (the
  BatchNorm MLP memorizes late in its schedule; study under way) and I004 (labmind's tables read metrics at the
  best epoch; waits for a change to labmind).
- Studies and their reports: [reports/README.md](reports/README.md). Plan, decisions and open questions:
  [memory/agenda.md](memory/agenda.md).

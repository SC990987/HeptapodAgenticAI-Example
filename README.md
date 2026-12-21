# HIGGS with labmind

This repository is a worked example of [labmind](https://github.com/SC990987/labmind), an agentic
machine-learning research loop, on the HIGGS benchmark of Baldi, Sadowski & Whiteson, *Searching for exotic
particles in high-energy physics with deep learning*, Nature Communications 5, 4308 (2014),
[arXiv:1402.4735](https://arxiv.org/abs/1402.4735). The task is to separate simulated collision events in which a
hypothetical heavy Higgs boson is produced (signal) from top-quark pair production with the same visible final
state (background). The data are the UCI HIGGS dataset: 11 million simulated events, each with 21 low-level
detector measurements and 7 high-level features that physicists derived from them.

An AI research agent working through labmind read the literature, wrote and tested the code, planned the
experiments and analyzed the results. Training ran offline from the queue files it wrote, on one MacBook Air
(Apple M5, 16 GB), and cost no tokens. Counted from the first commit, the paper's deep network was reproduced on
day 3 and the paper's best network was beaten on day 8; on day 10 the test AUC reached 0.911.

## Results

![Test AUC on the HIGGS benchmark: the paper's models in gray, this project's models in orange](docs/figures/results-overview.png)

| Model | Test AUC | Source |
|---|---|---|
| Boosted decision trees, all 28 features (paper) | 0.81 ± 0.01 | Table 1 |
| Shallow neural network, all 28 features (paper) | 0.816 ± 0.004 | Table 1 |
| Deep network, 4 hidden layers of 300 tanh units, all 28 features (paper) | 0.885 ± 0.002 | Table 1 |
| Deep network, 5 hidden layers of 300, all 28 features (the paper's best) | 0.893 | Suppl. Table 3 |
| Reproduction of the paper's 4-hidden-layer network | 0.8836 ± 0.0019 | [E003](memory/experiments/E003-final-model-paper-protocol-dn-trained-to.md) |
| The paper's 5-hidden-layer network, trained here | 0.8897 ± 0.0011 | [E004](memory/experiments/E004-6-layer-dn-5-hidden-layers-of-300-under.md) |
| 5×512 SiLU MLP, AdamW, cosine schedule, weight EMA | 0.8917 ± 0.0018 | [E022](memory/experiments/E022-final-model-of-i002-weight-decay-2e-2-at.md) |
| The same MLP with BatchNorm before each activation | 0.89905 ± 0.00016 | [E028](memory/experiments/E028-final-model-of-i003-i002-s-final-configu.md) |
| Object transformer with pair features, average of three networks | 0.9111 | [E045](memory/experiments/E045-final-ensemble-q018-s-transformer-seeds.md) |

The project's rows give the mean ± standard deviation over five seeds. Table 1 gives standard deviations; for the
networks they are over five initializations, and the caption does not say what the boosted trees' spread is over.
Suppl. Table 3 gives a single number. The paper does not say how it counts layers. The authors' released script for
the "five-layer" network in Table 1 has four hidden layers and an output layer, so this project reads "DN 6 layers"
in Suppl. Table 3 as five hidden layers. E045 is one model, the average of three networks' predictions (DeLong
standard error 0.0004). Every model was selected on validation data only, and every
test evaluation was registered before it ran and logged in the [test ledger](memory/experiments/test_ledger.jsonl).
`analysis/overview_figures.py` reads these numbers from the records and draws the figure.

The objectives in [TASK.md](TASK.md):
1. Reproduce Table 1's deep network, 0.885 ± 0.002. Met by E003 at 0.8836 ± 0.0019 (Welch p = 0.29).
2. Beat the paper's best network, 0.893. Met by E028 under the rule registered before its test evaluation:
   0.89905 ± 0.00016, above 0.893 and above this project's five-seed measurement of the paper's 5-hidden-layer
   network (E004, 0.8897 ± 0.0011; Welch p = 4e-5). E028 has 2.9 times that network's parameters and trains with
   less than half the arithmetic of one E004 seed.
3. Reach the highest test AUC the evidence supports, with a target of 0.95. In progress; the best so far is E045
   at 0.9111.

## How the models were found

Three studies produced the models in the table.

### Reproducing the paper

The paper reports 200 to 1,000 epochs of training, ended once the momentum has reached its maximum at epoch 200 and
the validation error stops improving. Stopped at epoch 200, the earliest point that rule allows, the paper's deep
network reached 0.8654 ± 0.0029 (E001, two seeds), 0.020 short of Table 1. The agent traced the gap to the stopping
rule ([I001](reports/I001-dn-complete-below-table-1/README.md)). The authors' released script, run under pylearn2 as
it was in early 2014, stops on the 200th early-stopping signal, which came at epochs 843 to 893 here, and the
authors' README says the published deep networks trained for about 1,000 epochs. With that rule the network
reproduces Table 1 (E003).

### A modern MLP

Five hidden layers of 512 SiLU units, trained with AdamW (Loshchilov & Hutter, ICLR 2019,
[arXiv:1711.05101](https://arxiv.org/abs/1711.05101)) and a cosine schedule, peaked early and then memorized the
training data ([I002](reports/I002-modern-mlp-peaks-early-then-memorizes/README.md)). Stronger weight decay,
chosen in a screen against a control, and a longer schedule delayed the decline. The final model keeps an
exponential moving average (EMA) of the weights (Morales-Brotons, Vogels & Hendrikx, TMLR 2024,
[arXiv:2411.18704](https://arxiv.org/abs/2411.18704)), here over a one-epoch window and saved at its best
validation AUC, and reached 0.8917 (E022). Deeper variants collapsed
to a constant output ([I003](reports/I003-deep-modern-mlp-collapses-to-constant/README.md)). BatchNorm before
each activation (Ioffe & Szegedy, ICML 2015, [arXiv:1502.03167](https://arxiv.org/abs/1502.03167)) removed the
collapse, and with both fixes the test AUC reached 0.89905 (E028, `configs/modern/i003_final.yaml`).

### A transformer with pair features

Each event becomes eight tokens: the lepton, the missing energy, four jets, an event token holding the seven
high-level features, and a class token that the output layer reads
([E034](memory/experiments/E034-transformer-over-the-six-objects-with-th.md)). Four transformer blocks of width 64
with four attention heads relate the tokens to one another.
[E041](memory/experiments/E041-object-transformer-with-part-pair-featur.md) adds the pair features of Particle
Transformer (Qu, Li & Qian, ICML 2022, [arXiv:2202.03772](https://arxiv.org/abs/2202.03772)) as attention biases:
ln ΔR, ln kT, ln z and ln m² of every pair of objects, with |Δφ| in place of ΔR and the squared transverse mass in
place of m² for pairs with the missing energy. One network has 206,597 parameters and trains for 40 epochs
(`configs/modern/e041_objformer_pairs.yaml`). The average of three such networks, chosen on validation among four
candidate ensembles, reached 0.9111 (E045).

Each study is written up in [reports/](reports/README.md): the problem and its evidence, the fixes tried, results
tables and figures, the runs behind every number, and checked references.

## Setup

You need Python 3.10 or later.

```bash
python3 -m venv .venv.nosync
source .venv.nosync/bin/activate
pip install "labmind[plots]>=0.2.0" -e ".[dev,fast-prepare]"   # or -e "../labmind[plots]", to work on both
pytest                      # about 1,400 tests, CPU only, about two minutes
```

labmind is deliberately not a dependency in `pyproject.toml`, so this command installs it: from
[PyPI](https://pypi.org/project/labmind/), or from a checkout next to this repository (`-e "../labmind[plots]"`)
if you are changing labmind too. The `plots` extra adds matplotlib, which draws the figures in the study reports.

On macOS:
- In iCloud-synced folders (Documents, Desktop), name the virtual environment `*.nosync` as above. iCloud
  marks files in synced folders as hidden, and Python 3.14 skips hidden `.pth` files, which breaks editable
  installs with `ModuleNotFoundError`.
- Python builds from python.org ship without CA certificates. labmind's arXiv tools fall back to `certifi` or
  the system bundle on their own. Other tools may need `pip install certifi` or the "Install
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

- To train overnight on a laptop, plug it in, keep the lid open, and prefix the command with `caffeinate -i`
  so macOS does not sleep. A sleeping Mac pauses training until it wakes.
- Press Ctrl-C once to stop: the current run saves a checkpoint and exits. Run the same command again and the
  queue continues exactly where it stopped. Resumed training is bit-identical to an uninterrupted run, and a
  test checks this. A second Ctrl-C aborts immediately and loses at most the last ten minutes of training.
- A run's directory is `runs/<experiment>/<config hash>-s<seed>/`, so re-running a queue skips finished runs.
  Use `--retry-failed` to rerun failed or diverged ones.
- To train once without a queue, use
  `python -m higgs.train --config configs/smoke.yaml --seed 1 train.max_epochs=1` (dotted overrides;
  `+key=value` adds a key, `~key` removes one).
- `labmind status`, `labmind runs`, `labmind report <run>` and `tail -f runs/<...>/stdout.log` show progress.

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
analysis/         the scripts behind the reports' numbers; overview_figures.py draws the figure above
docs/figures/     the figure above and the numbers it shows (overview-data.json)
runs/             (git-ignored) one directory per run: config, metrics, checkpoints, evaluations, summary
tests/            CPU tests on synthetic data
```

## Status (2026-12-21)

- Objectives 1 and 2 are met, and objective 3 is in progress (see Results).
- The next step is the transformer at a larger width or depth (E049, stage 2), which led on validation in its first
  stage, together with issue I010: transformers of that size overfit from epochs 25 to 28 of the current recipe.
- I001, I003 and I005 are resolved, I002 is mitigated, and I006 to I009 were closed without a fix study. I004
  (labmind's tables read metrics at the best epoch, which needs a change to labmind) and I010 are open.
- The studies and their reports are listed in [reports/README.md](reports/README.md), and the plan, decisions and
  open questions are in [memory/agenda.md](memory/agenda.md).

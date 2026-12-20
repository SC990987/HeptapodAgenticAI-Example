# Task: higgs

## Objective
Maximize ROC AUC for classifying simulated collision events as signal (a hypothetical heavy-Higgs process) or
background (top-quark pair production with the same visible final state) on the UCI HIGGS dataset:
1. Reproduce Baldi, Sadowski & Whiteson (2014), arXiv:1402.4735, Table 1: deep network (DN) with complete
   features, test AUC 0.885 ± 0.002.
2. Beat their best network, the 5-hidden-layer DN at test AUC 0.893 (Suppl. Table 3), selecting on validation
   only.
3. The user's target (2026-12-19): test AUC 0.95, through the highest AUC the evidence supports, still
   selecting on validation only, with one pre-registered test evaluation per final model.

## Data
- Source: UCI HIGGS, `HIGGS.csv.gz` (2,816,407,858 bytes, sha256 `ea302c18164d4e3d916a1e2e83a9a8d07069fa6ebc7771e4c0540d54e593b698`),
  11,000,000 events: label (1 = signal, 53.0%), 21 low-level kinematic features and 7 high-level features
  (invariant masses derived from them). The features are already scaled; no further normalization (as in the
  paper).
- Download: `curl -L -o data/raw/HIGGS.csv.gz https://archive.ics.uci.edu/ml/machine-learning-databases/00280/HIGGS.csv.gz`
- Prepare: `python -m higgs.data prepare` writes `data/processed/X.npy` (float32, 11M x 28, 1.23 GB), `y.npy`
  (uint8) and `manifest.json` (checksum, rows, positive fraction, feature statistics); 32 s with pandas
  installed. `python -m higgs.data info` prints the manifest.
- Splits (`data.protocol: paper`, the default, as in the authors' `physics.py`): train rows [0, 10,000,000),
  validation [10,000,000, 10,500,000), test [10,500,000, 11,000,000). `data.train_limit` and `data.val_limit`
  keep the first N rows.
- Feature sets (`data.features`): `low` = columns 0-20, `high` = 21-27, `all` = 0-27.
- `data.protocol: hackathon` reproduces the course notebook's split (8.8M / 1.1M / 1.1M); results on it are
  not comparable with the paper.

## Metric and protocol
- Primary metric: ROC AUC (`auc`) on the validation split, which drives all selection (`labmind.yaml`).
- Test AUC only via `python -m higgs.evaluate <run> --split test --reason "<pre-registered reason>"`, which
  logs the access in `memory/experiments/test_ledger.jsonl`. Comparisons with the paper use the test AUC of
  the final model, as the paper did.
- Paper protocol (`configs/base.yaml`): tanh MLP; weights from N(0, σ) with σ = 0.1 (first layer), 0.05
  (hidden layers), 0.001 (output), zero biases; SGD with batch 100; learning rate 0.05 · 1.0000002^-step,
  floored at 1e-6; momentum 0.9 → 0.99 linearly over 200 epochs; 1e-5 · ΣW² (weights only) added to the loss;
  early stopping on the validation objective (patience 10, relative improvement 1e-5); final model evaluated.
  How long to train is ambiguous (see the agenda).
- Seeds: at least 2 for any comparison; 5, the paper's count, before claiming a published result is beaten.
  Claims go through the rigor-reviewer.
- Secondary: discovery significance (`discovery_z`), not comparable with the paper's σ values until its
  definition is reconstructed.

## Reference results
`benchmarks/higgs_baldi2014.yaml`, test AUC (Table 1: mean ± std over 5 runs; Suppl. Table 3: single values):

| Model | low-level (21) | high-level (7) | complete (28) |
|---|---|---|---|
| Boosted decision trees | 0.73 ± 0.01 | 0.78 ± 0.01 | 0.81 ± 0.01 |
| NN, 1 hidden layer of 300 | 0.733 ± 0.007 | 0.777 ± 0.001 | 0.816 ± 0.004 |
| DN, 4 hidden layers of 300 | 0.880 ± 0.001 | 0.800 ± <0.001 | 0.885 ± 0.002 |
| DN, 5 hidden layers of 300 (Suppl. Table 3) | 0.888 | 0.799 | **0.893** |

Discovery significance: `benchmarks/higgs_baldi2014_significance.yaml`. Protocol details, quotes and
ambiguities: paper card `memory/literature/papers/arxiv-1402.4735.md`.

## Constraints
- Hardware: Apple M5 laptop, 16 GB unified memory, PyTorch with the MPS backend. Measured: paper protocol
  201k samples/s = 50 s per 10M-row epoch = 2.8 h per 200-epoch seed; screening (2.6M rows) about 13 s per
  epoch.
- Training runs offline from queue files (`labmind queue run`), can be stopped with Ctrl-C and resumes
  exactly. Agent sessions run only smoke tests and calibrations of a few minutes.
- Queues may run longer than one night (the user's decision of 2026-12-20, replacing an 8-hour limit); each queue
  file states its estimated duration.
- Dependencies: numpy, PyYAML, torch; labmind from `../labmind` (editable install); pandas optional.

## Out of scope
- The SUSY benchmark of the same paper.
- Claims against the paper from the hackathon split or the screening protocol.
- Any use of test data for selection, tuning or early stopping.
- New hand-engineered input features: comparisons use the paper's 21, 7 and 28-feature sets. Models that
  compute physics quantities from these features inside the network (pair masses, ΔR or Δφ, Minkowski products,
  boosts) are allowed (the user's decision of 2026-12-18): they add no input column, and reports say when a
  model does this.

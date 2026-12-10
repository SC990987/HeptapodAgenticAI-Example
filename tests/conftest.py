from __future__ import annotations

import gzip
import textwrap
from pathlib import Path

import numpy as np
import pytest

N_ROWS = 2000


def write_synthetic_csv(path: Path, n: int = N_ROWS, seed: int = 0) -> None:
    """A HIGGS-shaped CSV: label, then 28 features; the label shifts a few features."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    x = rng.normal(size=(n, 28))
    x[:, :5] += 0.8 * y[:, None]
    x[:, 21:] += 0.5 * y[:, None]
    rows = np.column_stack([y, x])
    text = "\n".join(",".join(f"{v:.18e}" for v in row) for row in rows) + "\n"
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt") as fh:
        fh.write(text)


@pytest.fixture(autouse=True)
def isolated_home(tmp_path_factory, monkeypatch):
    monkeypatch.setenv("LABMIND_HOME", str(tmp_path_factory.mktemp("labmind_home")))


@pytest.fixture
def tiny_project(tmp_path, monkeypatch) -> Path:
    """A labmind project with a prepared 2,000-row synthetic dataset and a tiny CPU config."""
    from higgs.data import prepare

    root = tmp_path / "proj"
    (root / "data" / "raw").mkdir(parents=True)
    (root / "configs").mkdir()
    (root / "labmind.yaml").write_text(textwrap.dedent("""\
        name: tiny
        train_command: "{python} -m higgs.train --config {config} --seed {seed} {overrides}"
        primary_metric: auc
        primary_split: val
        metric_mode: max
        global_memory: true
        """))
    write_synthetic_csv(root / "data" / "raw" / "HIGGS.csv.gz")
    prepare(root / "data" / "raw" / "HIGGS.csv.gz", root / "data" / "processed", expected_rows=N_ROWS,
            chunk_rows=700, verbose=False)
    (root / "configs" / "tiny.yaml").write_text(textwrap.dedent("""\
        experiment:
          name: tiny
        seed: 1
        data:
          root: data/processed
          protocol: ranges
          ranges: {train: [0, 1200], val: [1200, 1600], test: [1600, 2000]}
          features: all
        model:
          widths: [16, 16]
          activation: tanh
          init: paper
          init_std: {first: 0.1, hidden: 0.05, output: 0.001}
        optim: {name: sgd, lr: 0.05, momentum: 0.9, l2_coeff: 1.0e-5}
        schedule:
          lr: {kind: exp_decay_per_step, factor: 1.0000002, min_lr: 1.0e-6}
          momentum: {kind: linear_epochs, end: 0.99, saturate_epochs: 200, offset: 1}
        train:
          batch_size: 50
          max_epochs: 4
          early_stopping: {monitor: val_objective, patience: 10, min_rel_improvement: 1.0e-5, min_epochs: 0}
          select: final
        eval:
          significance: {n_signal: 100, n_background: 1000, rel_background_uncertainty: 0.05, min_background_mc: 20}
        runtime: {device: cpu, log_every_steps: 5, checkpoint_every_minutes: 10}
        """))
    monkeypatch.chdir(root)
    return root

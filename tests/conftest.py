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


# I007: byte-identical background rows planted across the splits of TWIN_RANGES (twin_rows), and what the twin index
# of the training and validation rows must find (higgs.twins; tests/test_twins.py, test_twin_readouts.py and
# test_i007_readouts_mps.py)
TWIN_RANGES = {"train": [0, 1200], "val": [1200, 1600], "test": [1600, 2000]}
TWIN_COUNTS = {"val": 400, "val_with_twin": 40, "val_twin_counts": {"1": 36, "2": 4}, "val_without_twin": 360,
               "train": 1200, "train_with_val_twin": 41, "hash_collisions": 0, "label_mismatches": 0,
               "val_twins_positive": 0}


def twin_rows(n: int = N_ROWS, seed: int = 0) -> tuple[np.ndarray, np.ndarray, dict]:
    """(labels, float32 features, roles) of a HIGGS-shaped table with planted copies of background rows: 30 validation
    rows with one training twin, 4 with two (TTV), 3 training rows copied to two validation rows each (TVV), 10 pairs
    within the training rows, 5 within the validation rows, 10 test rows copying training rows and 5 copying
    validation rows that have no other twin (never read: they must not count), and one validation row one ulp away from
    a training row (not a twin). Every copy is a background with its source's label."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n).astype(np.int64)
    x = rng.normal(size=(n, 28)).astype(np.float32)
    x[:, :5] += np.float32(0.8) * y[:, None].astype(np.float32)
    x[:, 21:] += np.float32(0.5) * y[:, None].astype(np.float32)
    (t0, t1), (v0, v1), (s0, s1) = TWIN_RANGES["train"], TWIN_RANGES["val"], TWIN_RANGES["test"]

    def pool(a, b, k):
        rows = np.nonzero(y[a:b] == 0)[0] + a
        return list(rng.choice(rows, size=k, replace=False))

    tr, va, te = pool(t0, t1, 72), pool(v0, v1, 56), pool(s0, s1, 15)
    roles: dict[str, list] = {"tv": [], "ttv": [], "tvv": [], "tt": [], "vv": [], "test": [], "near": []}

    def copy(dst, src):
        x[dst], y[dst] = x[src], y[src]

    for _ in range(30):
        t, v = tr.pop(), va.pop()
        copy(v, t)
        roles["tv"].append((t, v))
    for _ in range(4):
        ta, tb, v = tr.pop(), tr.pop(), va.pop()
        copy(tb, ta)
        copy(v, ta)
        roles["ttv"].append((ta, tb, v))
    for _ in range(3):
        t, va_, vb = tr.pop(), va.pop(), va.pop()
        copy(va_, t)
        copy(vb, t)
        roles["tvv"].append((t, va_, vb))
    for _ in range(10):
        ta, tb = tr.pop(), tr.pop()
        copy(tb, ta)
        roles["tt"].append((ta, tb))
    for _ in range(5):
        va_, vb = va.pop(), va.pop()
        copy(vb, va_)
        roles["vv"].append((va_, vb))
    for _ in range(10):
        t, s = tr.pop(), te.pop()
        copy(s, t)
        roles["test"].append((t, s))
    for _ in range(5):
        v, s = va.pop(), te.pop()
        copy(s, v)
        roles["test"].append((v, s))
    t, v = tr.pop(), va.pop()
    copy(v, t)
    x[v, 7] = np.nextafter(x[v, 7], np.float32(np.inf))  # one ulp: not byte-identical
    roles["near"].append((t, v))
    return y, x, roles


def write_twin_csv(path: Path, n: int = N_ROWS, seed: int = 0) -> dict:
    """:func:`twin_rows` as a HIGGS-shaped CSV (each float32 value printed with enough digits to parse back exactly)."""
    y, x, roles = twin_rows(n, seed)
    lines = [",".join([str(int(label))] + [repr(float(v)) for v in row]) for label, row in zip(y, x)]
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt") as fh:
        fh.write("\n".join(lines) + "\n")
    return roles


@pytest.fixture
def twin_project(tmp_path, monkeypatch) -> Path:
    """A labmind project with :func:`twin_rows` prepared and a tiny CPU config of E035's kind (configs/twins.yaml: a
    BatchNorm SiLU MLP, AdamW, a cosine schedule, weight EMAs of 1 and 2 epochs read at every epoch on BatchNorm
    statistics re-estimated on 256 training rows and kept at their bests; batch 32, 37 steps per epoch)."""
    from higgs.data import prepare

    root = tmp_path / "proj"
    (root / "data" / "raw").mkdir(parents=True)
    (root / "configs").mkdir()
    (root / "labmind.yaml").write_text(textwrap.dedent("""\
        name: twins
        train_command: "{python} -m higgs.train --config {config} --seed {seed} {overrides}"
        primary_metric: auc
        primary_split: val
        metric_mode: max
        global_memory: true
        """))
    write_twin_csv(root / "data" / "raw" / "HIGGS.csv.gz")
    prepare(root / "data" / "raw" / "HIGGS.csv.gz", root / "data" / "processed", expected_rows=N_ROWS,
            chunk_rows=700, verbose=False)
    (root / "configs" / "twins.yaml").write_text(textwrap.dedent(f"""\
        experiment:
          name: twins
        seed: 1
        data:
          root: data/processed
          protocol: ranges
          ranges: {{train: {TWIN_RANGES['train']}, val: {TWIN_RANGES['val']}, test: {TWIN_RANGES['test']}}}
          features: all
        model:
          widths: [32, 32]
          activation: silu
          init: torch
          norm: batch
          dropout: 0.0
          residual: false
        optim: {{name: adamw, lr: 4.0e-3, betas: [0.9, 0.999], weight_decay: 2.0e-2, l2_coeff: 0.0}}
        schedule:
          lr: {{kind: cosine, warmup_epochs: 1, min_lr: 1.0e-5}}
          momentum: {{kind: constant}}
        train:
          batch_size: 32
          max_epochs: 6
          early_stopping: {{monitor: val_loss, patience: 10, min_rel_improvement: 1.0e-5, min_epochs: 6}}
          select: final
          ema_windows_epochs: [1, 2]
          ema_every_steps: 2
        eval:
          significance: {{n_signal: 100, n_background: 1000, rel_background_uncertainty: 0.05, min_background_mc: 20}}
        runtime: {{device: cpu, log_every_steps: 5, checkpoint_every_minutes: 10, ema_eval_every_epochs: 1,
                  ema_keep_best: true, ema_bn_reestimate_rows: 256}}
        """))
    monkeypatch.chdir(root)
    return root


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

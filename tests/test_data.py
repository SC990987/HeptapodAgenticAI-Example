import json

import numpy as np
import pytest

from higgs import data
from conftest import N_ROWS, write_synthetic_csv


def test_hackathon_split_matches_sklearn():
    sk = pytest.importorskip("sklearn.model_selection")
    n = 1003
    idx = np.arange(n)
    tr, rest = sk.train_test_split(idx, test_size=0.2, random_state=42)
    va, te = sk.train_test_split(rest, test_size=0.5, random_state=42)
    ours = data.hackathon_indices(n)
    assert np.array_equal(ours["train"], tr) and np.array_equal(ours["val"], va) and np.array_equal(ours["test"], te)


def test_paper_split_and_limits():
    cfg = {"protocol": "paper"}
    assert data.split_rows(cfg, "train", data.N_ROWS) == slice(0, 10_000_000)
    assert data.split_rows(cfg, "val", data.N_ROWS) == slice(10_000_000, 10_500_000)
    assert data.split_rows(cfg, "test", data.N_ROWS) == slice(10_500_000, 11_000_000)
    assert data.split_rows({"protocol": "paper", "train_limit": 2_600_000}, "train", data.N_ROWS) == slice(0, 2_600_000)
    with pytest.raises(ValueError, match="exceeds"):
        data.split_rows(cfg, "test", 1000)
    assert data.feature_columns({"features": "low"}) == (0, 21)
    assert data.feature_columns({"features": "high"}) == (21, 28)


def test_prepare_roundtrip_and_idempotence(tmp_path):
    src = tmp_path / "HIGGS.csv.gz"
    write_synthetic_csv(src, n=500)
    m = data.prepare(src, tmp_path / "out", expected_rows=500, chunk_rows=128, verbose=False)
    X = np.load(tmp_path / "out" / "X.npy")
    y = np.load(tmp_path / "out" / "y.npy")
    assert X.shape == (500, 28) and X.dtype == np.float32 and y.dtype == np.uint8
    raw = np.loadtxt(src, delimiter=",", dtype=np.float32)
    assert np.array_equal(X, raw[:, 1:]) and np.array_equal(y, raw[:, 0].astype(np.uint8))
    assert m["rows"] == 500 and len(m["source_sha256"]) == 64
    assert json.loads((tmp_path / "out" / "manifest.json").read_text())["rows"] == 500
    assert data.prepare(src, tmp_path / "out", expected_rows=500, verbose=False)["prepared_at"] == m["prepared_at"]
    with pytest.raises(ValueError, match="expected"):
        data.prepare(src, tmp_path / "bad", expected_rows=600, verbose=False, force=True)


def test_prepare_without_pandas_and_unknown_rows(tmp_path, monkeypatch):
    import builtins

    real_import = builtins.__import__

    def no_pandas(name, *args, **kwargs):
        if name == "pandas":
            raise ImportError
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_pandas)
    src = tmp_path / "HIGGS.csv"
    write_synthetic_csv(src, n=300)
    data.prepare(src, tmp_path / "out", expected_rows=None, chunk_rows=100, verbose=False)
    assert np.load(tmp_path / "out" / "X.npy").shape == (300, 28)


def test_load_split_features(tiny_project):
    cfg = {"root": "data/processed", "protocol": "ranges", "features": "high",
           "ranges": {"train": [0, 1200], "val": [1200, 1600], "test": [1600, N_ROWS]}}
    x, y = data.load_split(cfg, "val")
    assert x.shape == (400, 7) and y.shape == (400,) and x.dtype == np.float32

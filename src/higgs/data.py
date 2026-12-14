"""HIGGS data: one-time preparation from the UCI CSV, then splits and feature sets.

``python -m higgs.data prepare`` streams ``data/raw/HIGGS.csv.gz`` (11,000,000 rows:
label, 21 low-level features, 7 high-level features) into ``data/processed/X.npy``
(float32, 11M x 28, about 1.2 GB) and ``y.npy`` (uint8), with a ``manifest.json``
recording the source checksum, row count and per-feature statistics. The UCI
features are already scaled, so no normalization is applied (as in the paper).

Splits (``data.protocol``):

* ``paper``: rows [0, 10M) train, [10M, 10.5M) validation, [10.5M, 11M) test, exactly
  as the authors' released ``physics.py``; ``train_limit`` / ``val_limit`` keep the first
  N rows (the paper tuned hyper-parameters on 2.6M training and 100k validation examples).
* ``hackathon``: the course notebook's ``train_test_split(test_size=0.2, random_state=42)``
  followed by a 50/50 split of the remainder with ``random_state=42`` (8.8M / 1.1M / 1.1M),
  reproduced exactly without scikit-learn.
* ``ranges``: explicit ``data.ranges: {train: [a, b], val: [...], test: [...]}``.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

N_ROWS = 11_000_000
N_FEATURES = 28
FEATURE_NAMES = [
    "lepton_pt", "lepton_eta", "lepton_phi", "missing_energy_magnitude", "missing_energy_phi",
    "jet1_pt", "jet1_eta", "jet1_phi", "jet1_btag", "jet2_pt", "jet2_eta", "jet2_phi", "jet2_btag",
    "jet3_pt", "jet3_eta", "jet3_phi", "jet3_btag", "jet4_pt", "jet4_eta", "jet4_phi", "jet4_btag",
    "m_jj", "m_jjj", "m_lv", "m_jlv", "m_bb", "m_wbb", "m_wwbb",
]
FEATURE_SETS = {"low": (0, 21), "high": (21, 28), "all": (0, 28)}
PAPER_RANGES = {"train": (0, 10_000_000), "val": (10_000_000, 10_500_000), "test": (10_500_000, 11_000_000)}


# ---------------------------------------------------------------- preparation
def _sha256(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def _iter_chunks(src: Path, chunk_rows: int):
    """Yield float32 arrays of shape (rows, 29) from the CSV (gzip or plain)."""
    try:
        import pandas as pd

        reader = pd.read_csv(src, header=None, dtype=np.float32, chunksize=chunk_rows, engine="c")
        for frame in reader:
            yield frame.to_numpy(dtype=np.float32, copy=False)
        return
    except ImportError:
        pass
    import warnings

    opener = gzip.open if src.suffix == ".gz" else open
    with opener(src, "rt") as fh, warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # loadtxt warns when it reaches the end of the file
        while True:
            block = np.loadtxt(fh, delimiter=",", dtype=np.float32, max_rows=chunk_rows, ndmin=2)
            if block.size == 0:
                return
            yield block
            if block.shape[0] < chunk_rows:
                return


def prepare(src: str | Path = "data/raw/HIGGS.csv.gz", out: str | Path = "data/processed",
            expected_rows: int | None = N_ROWS, chunk_rows: int = 500_000, force: bool = False,
            verbose: bool = True) -> dict[str, Any]:
    """Convert the CSV into X.npy / y.npy plus manifest.json (idempotent unless ``force``)."""
    src, out = Path(src), Path(out)
    manifest_path = out / "manifest.json"
    if manifest_path.is_file() and not force:
        manifest = json.loads(manifest_path.read_text())
        if (out / "X.npy").is_file() and (out / "y.npy").is_file():
            if verbose:
                print(f"{out} is already prepared ({manifest['rows']:,} rows); use --force to redo it")
            return manifest
    if not src.is_file():
        raise FileNotFoundError(f"{src} not found; download it (2.8 GB) with: curl -L -o {src} "
                                "https://archive.ics.uci.edu/ml/machine-learning-databases/00280/HIGGS.csv.gz")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if verbose:
        print(f"checksumming {src} ...", flush=True)
    src_sha = _sha256(src)
    capacity = expected_rows or 0
    rows = 0
    x_tmp, y_tmp = out / "X.npy.tmp", out / "y.npy.tmp"
    if capacity:
        X = np.lib.format.open_memmap(x_tmp, mode="w+", dtype=np.float32, shape=(capacity, N_FEATURES))
        y = np.lib.format.open_memmap(y_tmp, mode="w+", dtype=np.uint8, shape=(capacity,))
        parts = None
    else:
        parts = []
    for block in _iter_chunks(src, chunk_rows):
        if block.shape[1] != N_FEATURES + 1:
            raise ValueError(f"expected {N_FEATURES + 1} columns, got {block.shape[1]}")
        n = block.shape[0]
        labels = block[:, 0]
        if not np.all((labels == 0) | (labels == 1)):
            raise ValueError(f"non-binary labels near row {rows}")
        if parts is None:
            if rows + n > capacity:
                raise ValueError(f"more than the expected {capacity:,} rows")
            X[rows:rows + n] = block[:, 1:]
            y[rows:rows + n] = labels.astype(np.uint8)
        else:
            parts.append(block)
        rows += n
        if verbose:
            print(f"  {rows:,} rows ({time.time() - t0:.0f}s)", flush=True)
    if parts is not None:
        full = np.concatenate(parts) if parts else np.zeros((0, N_FEATURES + 1), np.float32)
        with open(x_tmp, "wb") as fh:  # a file handle stops np.save from appending ".npy"
            np.save(fh, np.ascontiguousarray(full[:, 1:]))
        with open(y_tmp, "wb") as fh:
            np.save(fh, full[:, 0].astype(np.uint8))
    elif rows != capacity:
        raise ValueError(f"read {rows:,} rows, expected {capacity:,} (truncated download?)")
    else:
        X.flush()
        y.flush()
        del X, y
    x_tmp.replace(out / "X.npy")
    y_tmp.replace(out / "y.npy")
    Xr = np.load(out / "X.npy", mmap_mode="r")
    yr = np.load(out / "y.npy", mmap_mode="r")
    stats_rows = min(rows, PAPER_RANGES["train"][1])
    sample = np.asarray(Xr[:stats_rows:10], dtype=np.float64)  # every 10th training row
    manifest = {
        "dataset": "HIGGS (UCI Machine Learning Repository, Baldi, Sadowski, Whiteson 2014)",
        "source": str(src), "source_bytes": src.stat().st_size, "source_sha256": src_sha,
        "rows": int(rows), "features": FEATURE_NAMES, "feature_sets": FEATURE_SETS,
        "positive_fraction": float(np.mean(yr)),
        "train_feature_stats": {"rows_sampled": int(sample.shape[0]),
                                "mean": sample.mean(axis=0).round(5).tolist(),
                                "std": sample.std(axis=0).round(5).tolist(),
                                "min": sample.min(axis=0).round(5).tolist(),
                                "max": sample.max(axis=0).round(5).tolist()},
        "files": {"X.npy": {"dtype": "float32", "shape": list(Xr.shape)},
                  "y.npy": {"dtype": "uint8", "shape": list(yr.shape)}},
        "prepared_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seconds": round(time.time() - t0, 1),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    if verbose:
        print(f"wrote {out}/X.npy, y.npy, manifest.json: {rows:,} rows in {manifest['seconds']}s")
    return manifest


# ---------------------------------------------------------------- splits
def _sklearn_split(n: int, test_size: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Index arrays (train, test) identical to sklearn's ``train_test_split(..., random_state=seed)``."""
    n_test = math.ceil(test_size * n)
    n_train = n - n_test
    perm = np.random.RandomState(seed).permutation(n)
    return perm[n_test:n_test + n_train], perm[:n_test]


def hackathon_indices(n: int = N_ROWS) -> dict[str, np.ndarray]:
    train, rest = _sklearn_split(n, 0.2, 42)
    val_i, test_i = _sklearn_split(len(rest), 0.5, 42)
    return {"train": train, "val": rest[val_i], "test": rest[test_i]}


def split_rows(cfg_data: dict, split: str, n_rows: int) -> slice | np.ndarray:
    """Row selection for ``split`` (a slice for contiguous protocols, else sorted indices)."""
    protocol = cfg_data.get("protocol", "paper")
    limit = cfg_data.get(f"{split}_limit")
    if protocol in ("paper", "ranges"):
        ranges = PAPER_RANGES if protocol == "paper" else {k: tuple(v) for k, v in cfg_data["ranges"].items()}
        start, stop = ranges[split]
        if stop > n_rows:
            raise ValueError(f"{split} range [{start}, {stop}) exceeds the {n_rows:,} prepared rows")
        if limit:
            stop = min(stop, start + int(limit))
        return slice(start, stop)
    if protocol == "hackathon":
        if n_rows != N_ROWS:
            raise ValueError("the hackathon split is defined on the full 11M-row dataset")
        idx = np.sort(hackathon_indices(n_rows)[split])
        return idx[: int(limit)] if limit else idx
    raise ValueError(f"unknown data.protocol {protocol!r} (paper | hackathon | ranges)")


def feature_columns(cfg_data: dict) -> tuple[int, int]:
    name = cfg_data.get("features", "all")
    if name not in FEATURE_SETS:
        raise ValueError(f"data.features must be one of {list(FEATURE_SETS)}")
    return FEATURE_SETS[name]


def load_split(cfg_data: dict, split: str) -> tuple[np.ndarray, np.ndarray]:
    """(X float32 [n, d], y float32 [n]) for one split, read from the prepared arrays."""
    root = Path(cfg_data.get("root", "data/processed"))
    if not (root / "X.npy").is_file():
        raise FileNotFoundError(f"{root}/X.npy not found; run `python -m higgs.data prepare` first")
    X = np.load(root / "X.npy", mmap_mode="r")
    y = np.load(root / "y.npy", mmap_mode="r")
    rows = split_rows(cfg_data, split, X.shape[0])
    a, b = feature_columns(cfg_data)
    # writable, contiguous copies (a memmap view is read-only, which torch warns about)
    xs = np.require(X[rows, a:b], dtype=np.float32, requirements=["C", "W"])
    ys = np.require(y[rows], dtype=np.float32, requirements=["C", "W"])
    return xs, ys


def train_feature_means(cfg_data: dict) -> np.ndarray:
    """Training means of the selected features from ``manifest.json`` (``train_feature_stats``: every 10th row of
    the first 10M, rounded to 5 decimals), float32 [d]. Cut-out (``higgs.augment``) replaces masked features by them."""
    path = Path(cfg_data.get("root", "data/processed")) / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; run `python -m higgs.data prepare` first")
    manifest = json.loads(path.read_text())
    if manifest.get("features") != FEATURE_NAMES:
        raise ValueError(f"{path} lists features {manifest.get('features')}, expected {FEATURE_NAMES}")
    a, b = feature_columns(cfg_data)
    return np.asarray(manifest["train_feature_stats"]["mean"][a:b], dtype=np.float32)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m higgs.data", description="HIGGS data preparation")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare", help="convert data/raw/HIGGS.csv.gz into data/processed/*.npy")
    p.add_argument("--src", default="data/raw/HIGGS.csv.gz")
    p.add_argument("--out", default="data/processed")
    p.add_argument("--rows", type=int, default=N_ROWS, help="expected rows (0 = unknown)")
    p.add_argument("--force", action="store_true")
    s = sub.add_parser("info", help="print the manifest")
    s.add_argument("--out", default="data/processed")
    args = ap.parse_args(argv)
    if args.cmd == "prepare":
        prepare(args.src, args.out, expected_rows=args.rows or None, force=args.force)
    else:
        path = Path(args.out) / "manifest.json"
        if not path.is_file():
            print(f"{path} not found", file=sys.stderr)
            return 1
        m = json.loads(path.read_text())
        print(json.dumps({k: m[k] for k in ("rows", "positive_fraction", "source_sha256", "prepared_at")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

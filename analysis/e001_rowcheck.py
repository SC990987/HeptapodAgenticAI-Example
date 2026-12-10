"""E001 data check: rows of HIGGS.csv.gz at every split boundary equal the prepared arrays (read-only).

    python analysis/e001_rowcheck.py

Streams the gzipped CSV once (a few minutes) and compares the label and all 28 features of rows 0, 1, 4,999,999,
9,999,999, 10,000,000, 10,499,999, 10,500,000 and 10,999,999 with data/processed/X.npy and y.npy, exactly
(float32 parse of the CSV values, zero tolerance). Also counts the CSV rows. Adapted from the rigor review of
E001 (2026-12-10).
"""
from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ROWS = {0, 1, 4_999_999, 9_999_999, 10_000_000, 10_499_999, 10_500_000, 10_999_999}


def main() -> int:
    X = np.load(ROOT / "data/processed/X.npy", mmap_mode="r")
    y = np.load(ROOT / "data/processed/y.npy", mmap_mode="r")
    ok: dict[int, bool] = {}
    n = 0
    with gzip.open(ROOT / "data/raw/HIGGS.csv.gz", "rt") as fh:
        for i, line in enumerate(fh):
            if i in ROWS:
                v = np.array(line.split(","), dtype=np.float64)
                ok[i] = int(v[0]) == int(y[i]) and bool(np.array_equal(v[1:].astype(np.float32), X[i]))
            n = i + 1
    print(f"CSV rows {n:,}; X {X.shape}; y {y.shape}")
    for i in sorted(ok):
        print(f"  row {i:>10,}: {'equal' if ok[i] else 'DIFFERENT'}")
    return 0 if all(ok.values()) and len(ok) == len(ROWS) and n == X.shape[0] else 1


if __name__ == "__main__":
    raise SystemExit(main())

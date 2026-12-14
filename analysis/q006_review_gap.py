"""q006 rigor review (2026-12-14): is the modern MLPs' validation-minus-training BCE gap memorization, or an artifact
of the training subset or of where the rows sit in the file?

    python analysis/q006_review_gap.py [--threads 3]

Copied from the reviewer's check (check_gap.py), with repository-relative paths and the CPU thread limit made
explicit. At fixed weights it prints the mean BCE and the AUC on four sets of 200,000 rows:
  - rand: training rows drawn at random from [0, 10M) (numpy default_rng(777); independent of the 500k training
    subset of q006_checkpoints.py, which uses seed 20261213);
  - last200k and first200k: the last and the first 200,000 training rows (the last sit next to the validation rows
    in the file, so a drift along the file would separate the two);
  - val200k: the first 200,000 validation rows;
for five weight sets: the control (5x512, lr 2e-3) seed 1 at its final (last.pt) and peak (best.pt) weights, lr 4e-3
seed 1 and 5x1024 seed 1 at their final weights, and E003's DN seed 5 at its 2014-rule stop (last.pt). Memorization
predicts that the three training sets agree with each other and sit well below validation for the modern networks,
while the DN's gap stays small.
CPU only (q007 trains on the GPU); checkpoints are only read; nothing is written into run directories; the test split
[10.5M, 11M) is never read.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from labmind.config import load_yaml
from labmind.metrics import roc_auc

from higgs.data import PAPER_RANGES
from higgs.model import build_model

ROOT = Path(__file__).resolve().parents[1]
RUNS = [("modern-mlp-adamw/2e42d05b76-s1", "last"), ("modern-mlp-adamw/2e42d05b76-s1", "best"),
        ("modern-mlp-adamw-lr4e-3/b3b31322e2-s1", "last"), ("modern-mlp-adamw-5x1024-lr1e-3/da618b206c-s1", "last"),
        ("baldi2014-dn-all-published/21642f2c1e-s5", "last")]


def bce(yv: np.ndarray, z: np.ndarray) -> np.ndarray:
    return np.logaddexp(0.0, z) - yv * z


@torch.no_grad()
def logits(m, Xa: np.ndarray) -> np.ndarray:
    Xt = torch.from_numpy(Xa)
    return np.concatenate([m(Xt[i:i + 65536]).double().numpy() for i in range(0, len(Xa), 65536)])


def model(run: str, ck: str):
    s = torch.load(ROOT / "runs" / run / "checkpoints" / f"{ck}.pt", map_location="cpu", weights_only=True)
    m = build_model(28, load_yaml(ROOT / "runs" / run / "config.yaml")["model"])
    m.load_state_dict(s["model"])
    return m.eval()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=3, help="CPU threads (q007 keeps a performance core)")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    (t0, t1), (v0, v1) = PAPER_RANGES["train"], PAPER_RANGES["val"]
    assert (t0, t1, v0, v1) == (0, 10_000_000, 10_000_000, 10_500_000), PAPER_RANGES
    X = np.load(ROOT / "data/processed/X.npy", mmap_mode="r")
    y = np.load(ROOT / "data/processed/y.npy", mmap_mode="r")

    def rows(r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        assert r.min() >= t0 and r.max() < v1, "rows outside the training and validation splits"
        return np.array(X[r], dtype=np.float32), np.asarray(y[r]).astype(np.float64)

    rng = np.random.default_rng(777)
    sub_a = np.sort(rng.choice(t1 - t0, 200_000, replace=False)) + t0  # independent random training rows
    sub_b = np.arange(t1 - 200_000, t1)                                 # the last 200k training rows (next to val)
    sub_c = np.arange(t0, t0 + 200_000)                                 # the first 200k training rows
    val = np.arange(v0, v0 + 200_000)                                   # the first 200k validation rows
    with threadpool_limits(args.threads):
        sets = {k: rows(v) for k, v in dict(rand=sub_a, last200k=sub_b, first200k=sub_c, val200k=val).items()}
        for run, ck in RUNS:
            m = model(run, ck)
            res = {}
            for k, (Xa, ya) in sets.items():
                z = logits(m, Xa)
                res[k] = (bce(ya, z).mean(), roc_auc(ya, z))
            print(run, ck, " | ".join(f"{k}: BCE {b:.4f} AUC {a:.4f}" for k, (b, a) in res.items()), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

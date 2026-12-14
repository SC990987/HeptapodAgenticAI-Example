"""q006 rigor review (2026-12-14): how much of the modern MLPs' peak-to-final rise in validation BCE a linear
rescaling of the logit (logistic recalibration a + b z) removes, and the calibration slope with and without the
clip of the stored scores.

    python analysis/q006_review_recalib.py [--seeds s1 [s2]] [--threads 3]

Copied from the reviewer's check (recalib.py), with repository-relative paths, the CPU thread limit made explicit and
a --seeds option (default s1, the reviewer's runs). For the 5x512 control (lr 2e-3), lr 1e-3, lr 4e-3, 120 epochs and
5x1024 (lr 1e-3) arms, at the peak (checkpoints/best.pt) and final (checkpoints/last.pt) weights, on the 500,000
validation rows [10M, 10.5M):
  - the val BCE of the raw logits z and after the best logistic recalibration a + b z, fitted in-sample on the same
    rows by L-BFGS (an upper bound on what this family removes); the share of the peak-to-final rise it removes;
  - the calibration slope b from the checkpoint logits, and from the logits clipped at +-16.118 (what logit() of a
    float32 stored score clipped to [1e-7, 1 - 1e-7] returns; analysis/q006_val_slices.py used those before
    2026-12-14);
  - the contribution of the 0.1% largest |z| to the mean BCE of the final weights, and the largest |z|;
  - a robust logit scale, IQR / 1.349 (the SD for a normal distribution), at the peak and final weights.
CPU only (q007 trains on the GPU); checkpoints are only read; nothing is written into run directories; the test split
[10.5M, 11M) is never read.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

from labmind.config import load_yaml

from higgs.data import PAPER_RANGES
from higgs.model import build_model

ROOT = Path(__file__).resolve().parents[1]
GROUPS = ("modern-mlp-adamw/2e42d05b76", "modern-mlp-adamw-lr1e-3/f036f28c2c", "modern-mlp-adamw-lr4e-3/b3b31322e2",
          "modern-mlp-adamw-120ep/6f10c8bd25", "modern-mlp-adamw-5x1024-lr1e-3/da618b206c")


def bce(yy: np.ndarray, z: np.ndarray) -> np.ndarray:
    return np.logaddexp(0.0, z) - yy * z


def fit(z: np.ndarray, yy: np.ndarray) -> np.ndarray:
    """(a, b) minimizing the mean BCE of a + b z (L-BFGS from (0, 0.5))."""
    def f(w):
        return (np.logaddexp(0.0, w[0] + w[1] * z) - yy * (w[0] + w[1] * z)).mean()

    def g(w):
        p = 1 / (1 + np.exp(-np.clip(w[0] + w[1] * z, -700, 700)))
        return np.array([np.mean(p - yy), np.mean((p - yy) * z)])

    return minimize(f, np.array([0.0, 0.5]), jac=g, method="L-BFGS-B").x


@torch.no_grad()
def logits(run: str, ck: str, Xv: np.ndarray) -> np.ndarray:
    s = torch.load(ROOT / "runs" / run / "checkpoints" / f"{ck}.pt", map_location="cpu", weights_only=True)
    m = build_model(28, load_yaml(ROOT / "runs" / run / "config.yaml")["model"])
    m.load_state_dict(s["model"])
    m.eval()
    Xt = torch.from_numpy(Xv)
    return np.concatenate([m(Xt[i:i + 65536]).double().numpy() for i in range(0, len(Xv), 65536)])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", default=["s1"], help="seeds of each arm (the reviewer ran s1)")
    ap.add_argument("--threads", type=int, default=3, help="CPU threads (q007 keeps a performance core)")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    v0, v1 = PAPER_RANGES["val"]
    assert (v0, v1) == (10_000_000, 10_500_000), PAPER_RANGES
    X = np.load(ROOT / "data/processed/X.npy", mmap_mode="r")
    y = np.load(ROOT / "data/processed/y.npy", mmap_mode="r")
    Xv = np.array(X[v0:v1], dtype=np.float32)
    yv = np.asarray(y[v0:v1]).astype(np.float64)
    with threadpool_limits(args.threads):
        for s in args.seeds:
            for g in GROUPS:
                run = f"{g}-{s}"
                out = {}
                for ck in ("best", "last"):
                    z = logits(run, ck, Xv)
                    a, b = fit(z, yv)
                    zc = np.clip(z, -16.118, 16.118)
                    ac, bc = fit(zc, yv)
                    raw, rec = bce(yv, z).mean(), bce(yv, a + b * z).mean()
                    top = np.abs(z) > np.percentile(np.abs(z), 99.9)
                    out[ck] = (raw, rec, b, bc, bce(yv, z)[top].sum() / len(z), np.abs(z).max())
                    q75, q25 = np.percentile(z, [75, 25])
                    out[ck + "_iqr"] = (q75 - q25) / 1.349
                (r0, c0, b0, bc0, t0, m0), (r1, c1, b1, bc1, t1, m1) = out["best"], out["last"]
                iqr0, iqr1 = out["best_iqr"], out["last_iqr"]
                print(f"{run}: val BCE peak {r0:.4f} -> final {r1:.4f} (rise {r1 - r0:+.4f}); recalibrated peak {c0:.4f} "
                      f"-> final {c1:.4f} (rise {c1 - c0:+.4f}, {100 * (1 - (c1 - c0) / (r1 - r0)):.0f}% of the rise "
                      f"removed by recalibration); slope final {b1:.3f} (clipped logits {bc1:.3f}), peak {b0:.3f} "
                      f"({bc0:.3f}); top-0.1% |z| events' BCE share final {t1:.4f} of {r1:.4f}; max |z| final {m1:.0f} "
                      f"(peak {m0:.0f})", flush=True)
                print(f"   robust logit scale (IQR/1.349): peak {iqr0:.2f} final {iqr1:.2f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

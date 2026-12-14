"""q006 rigor review (2026-12-14): how much of the modern MLPs' peak-to-final rise in validation BCE survives the
best monotone recalibration of their scores (isotonic regression).

    python analysis/q006_review_recalib_iso.py [--seeds s1 [s2]] [--threads 3]

Copied from the reviewer's check (recalib_iso.py), with repository-relative paths, the CPU thread limit made explicit
and a --seeds option (default s1, the reviewer's runs). For the 5x512 control (lr 2e-3), lr 1e-3, lr 4e-3, 120 epochs
and 5x1024 (lr 1e-3) arms, at the peak (checkpoints/best.pt) and final (checkpoints/last.pt) weights, on the 500,000
validation rows [10M, 10.5M): the val BCE of the raw logits, and after an isotonic regression of the label on the
logit fitted in-sample on the same rows. In-sample isotonic fitting is an upper bound on what any monotone
recalibration removes, so the rise that survives it is a lower bound on the part of the decline that is lost ranking
and not miscalibration. E003's DN seed 5 at its 2014-rule stop, by the same procedure, for reference.
CPU only (q007 trains on the GPU); checkpoints are only read; nothing is written into run directories; the test split
[10.5M, 11M) is never read.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.isotonic import IsotonicRegression
from threadpoolctl import threadpool_limits

from labmind.config import load_yaml

from higgs.data import PAPER_RANGES
from higgs.model import build_model

ROOT = Path(__file__).resolve().parents[1]
GROUPS = ("modern-mlp-adamw/2e42d05b76", "modern-mlp-adamw-lr1e-3/f036f28c2c", "modern-mlp-adamw-lr4e-3/b3b31322e2",
          "modern-mlp-adamw-120ep/6f10c8bd25", "modern-mlp-adamw-5x1024-lr1e-3/da618b206c")
DN = "baldi2014-dn-all-published/21642f2c1e-s5"


def bce_p(yy: np.ndarray, p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -(yy * np.log(p) + (1 - yy) * np.log(1 - p))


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
                r = {}
                for ck in ("best", "last"):
                    z = logits(run, ck, Xv)
                    raw = (np.logaddexp(0.0, z) - yv * z).mean()
                    iso = IsotonicRegression(out_of_bounds="clip").fit(z, yv)
                    r[ck] = (raw, bce_p(yv, iso.predict(z)).mean())
                (r0, i0), (r1, i1) = r["best"], r["last"]
                print(f"{run}: raw val BCE {r0:.4f} -> {r1:.4f} (rise {r1 - r0:+.4f}); isotonic-recalibrated {i0:.4f} -> "
                      f"{i1:.4f} (rise {i1 - i0:+.4f}; {100 * (i1 - i0) / (r1 - r0):.0f}% of the raw rise survives)",
                      flush=True)
        # the DN at its stop, same procedure
        z = logits(DN, "last", Xv)
        iso = IsotonicRegression(out_of_bounds="clip").fit(z, yv)
        print(f"DN s5: raw {(np.logaddexp(0.0, z) - yv * z).mean():.4f}, isotonic-recalibrated "
              f"{bce_p(yv, iso.predict(z)).mean():.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

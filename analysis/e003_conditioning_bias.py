"""E003: expected upward bias of the five-seed mean from the go/no-go decision (a model, computed before any test look).

    python analysis/e003_conditioning_bias.py

E003 runs because E002's two seeds passed the 0.881 threshold on validation. If seeds are i.i.d. normal with mean
mu and SD sigma, and test equals validation at the same weights, the go decision keeps only draws whose two-seed
mean m12 is >= 0.881. Seeds 3-5 are unaffected, so the five-seed mean is biased upward by
    (2/5) * E[m12 - mu | m12 >= 0.881] = (2/5) * s * phi(a) / (1 - Phi(a)),  s = sigma / sqrt(2), a = (0.881 - mu) / s.
The registered figures (E003, committed in f19504a: about +0.0001 to +0.0006 if mu is 0.882-0.885, up to +0.0011 at
0.880) use sigma = 0.0035, E002's two-seed SD. The post-hoc update (rigor review, 2026-12-12) uses sigma = 0.0018,
the five-seed SD on validation. A Monte Carlo check confirms the formula. Validation data only; no correction is
applied to any result.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
THRESHOLD = 0.881


def bias(mu: float, sigma: float) -> float:
    s = sigma / math.sqrt(2)
    a = (THRESHOLD - mu) / s
    return 0.4 * s * stats.norm.pdf(a) / stats.norm.sf(a)


def monte_carlo(mu: float, sigma: float, n: int = 2_000_000, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    x = rng.normal(mu, sigma, size=(n, 5))
    keep = x[:, :2].mean(axis=1) >= THRESHOLD
    return float(x[keep].mean() - mu)


def main() -> None:
    val = [json.loads((ROOT / f"runs/baldi2014-dn-all-published/21642f2c1e-s{s}/eval/val.json").read_text())["auc"]
           for s in range(1, 6)]
    sd5 = float(np.std(val, ddof=1))
    print(f"five-seed val SD at the protocol checkpoint: {sd5:.5f}; seeds 1-2 mean minus seeds 3-5 mean on validation: "
          f"{np.mean(val[:2]) - np.mean(val[2:]):+.5f}")
    for label, sigma in (("registered (sigma 0.0035, E002's two seeds)", 0.0035),
                         (f"post-hoc update (sigma {sd5:.4f}, five seeds on validation)", sd5)):
        print(f"\n{label}: expected upward bias of the five-seed mean")
        for mu in (0.880, 0.881, 0.882, 0.883, 0.884, 0.885):
            print(f"  true mean {mu:.3f}: {bias(mu, sigma):+.5f} (Monte Carlo {monte_carlo(mu, sigma):+.5f})")


if __name__ == "__main__":
    main()

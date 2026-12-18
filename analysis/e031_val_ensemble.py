"""E031: five-seed validation ensemble of E028 (diagnostic for ensemble-type methods).

Reads the validation scores E028's runs saved at checkpoint ema1_best and reports each member's AUC, the AUC of the
mean score of every subset of 2 to 5 members, and the gain the rule of E031 is stated on:
AUC(mean score of the five) - mean of the five members' AUCs. Also the rank correlation of the members' scores.
Validation only: the script refuses any other split. CPU, seconds.

    python analysis/e031_val_ensemble.py [--split val@ema1_best]
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from labmind.metrics import roc_auc

ROOT = Path(__file__).resolve().parents[1]
RUNS = [f"i003-final/1732524321-s{s}" for s in range(4, 9)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val@ema1_best")
    ap.add_argument("--posthoc", action="store_true", help="post hoc checks added after the rule was applied")
    a = ap.parse_args()
    if not (a.split == "val" or a.split.startswith("val@")):
        raise SystemExit("validation splits only")
    ys, ss = [], []
    for r in RUNS:
        z = np.load(ROOT / "runs" / r / "eval" / f"{a.split}_scores.npz")
        ys.append(z["y"])
        ss.append(z["score"].astype(np.float64))
    for y in ys[1:]:
        if not np.array_equal(y, ys[0]):
            raise SystemExit("members were scored on different events")
    y = ys[0]
    auc = [roc_auc(y, s) for s in ss]
    for r, v in zip(RUNS, auc):
        stored = json.loads((ROOT / "runs" / r / "eval" / f"{a.split}.json").read_text())["auc"]
        print(f"{r}: AUC {v:.6f} (stored {stored:.6f})")
    mean_member = float(np.mean(auc))
    print(f"members: mean {mean_member:.6f}, sd {np.std(auc, ddof=1):.6f}, best {max(auc):.6f}")
    print("subsets: k, n, mean AUC of the mean score, gain over the subset's mean member (mean, min, max)")
    for k in range(2, len(RUNS) + 1):
        gains, aucs = [], []
        for idx in itertools.combinations(range(len(RUNS)), k):
            e = roc_auc(y, np.mean([ss[i] for i in idx], axis=0))
            aucs.append(e)
            gains.append(e - float(np.mean([auc[i] for i in idx])))
        print(f"  k={k}: n={len(gains)}, AUC {np.mean(aucs):.6f}, gain {np.mean(gains):+.6f} "
              f"({min(gains):+.6f} to {max(gains):+.6f})")
    full = roc_auc(y, np.mean(ss, axis=0))
    print(f"five-seed ensemble AUC {full:.6f}; rule gain (over the mean member) {full - mean_member:+.6f}; "
          f"over the best member {full - max(auc):+.6f}")
    rho = [spearmanr(ss[i], ss[j]).statistic for i, j in itertools.combinations(range(len(RUNS)), 2)]
    print(f"rank correlation of members' scores: mean {np.mean(rho):.4f} ({min(rho):.4f} to {max(rho):.4f})")
    if a.posthoc:
        posthoc(y, ss, auc, full - mean_member)


def frac_below(ref_sorted: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Fraction of ref_sorted below each value of s, ties counted half."""
    lo = np.searchsorted(ref_sorted, s, side="left")
    hi = np.searchsorted(ref_sorted, s, side="right")
    return (lo + 0.5 * (hi - lo)) / len(ref_sorted)


def posthoc(y: np.ndarray, ss: list[np.ndarray], auc: list[float], gain: float) -> None:
    """Post hoc checks added 2026-12-17 after the rule was applied, for the rigor review of E031 (not part of its rule)."""
    print("\nPOST HOC (written after the rule was applied; validation only)")
    n = len(ss)
    loo = []
    for i in range(n):
        idx = [j for j in range(n) if j != i]
        loo.append(roc_auc(y, np.mean([ss[j] for j in idx], axis=0)) - float(np.mean([auc[j] for j in idx])))
    jk = np.sqrt((n - 1) / n * np.sum((np.array(loo) - np.mean(loo)) ** 2))
    print(f"rule gain {gain:+.6f}, jackknife-over-seeds SE {jk:.6f}")
    ks = np.arange(2, n + 1)
    g = []
    for k in ks:
        g.append(np.mean([roc_auc(y, np.mean([ss[i] for i in idx], axis=0)) - float(np.mean([auc[i] for i in idx]))
                          for idx in itertools.combinations(range(n), k)]))
    x = 1 - 1 / ks
    amp = float(np.sum(x * np.array(g)) / np.sum(x * x))
    print(f"fit gain(k) = A (1 - 1/k): A = {amp:+.6f}, max residual {np.max(np.abs(amp * x - np.array(g))):.6f}; "
          f"five seeds hold {1 - 1 / n:.0%} of A")
    p = np.clip(np.array(ss), 1e-12, 1 - 1e-12)
    z = np.log(p / (1 - p))
    sd_seed = z.std(axis=0, ddof=1)
    ens = p.mean(axis=0)
    z_ens = np.log(ens / (1 - ens))
    print(f"logits: median SD across seeds {np.median(sd_seed):.3f}; SD of the ensemble logit over events "
          f"{z_ens.std():.3f}")
    edges = np.quantile(ens, np.linspace(0, 1, 11))
    dec = np.clip(np.searchsorted(edges, ens, side="right") - 1, 0, 9)
    print("deciles of the ensemble score: median across-seed logit SD:",
          " ".join(f"{np.median(sd_seed[dec == d]):.3f}" for d in range(10)))
    pos, neg = y == 1, y == 0
    neg_sorted = [np.sort(s[neg]) for s in ss]
    pos_sorted = [np.sort(s[pos]) for s in ss]
    f_ens_p = frac_below(np.sort(ens[neg]), ens[pos])
    f_mem_p = np.mean([frac_below(neg_sorted[m], ss[m][pos]) for m in range(n)], axis=0)
    gp = f_ens_p - f_mem_p  # per positive: gain in the share of negatives ranked below it
    f_ens_n = 1 - frac_below(np.sort(ens[pos]), ens[neg])
    f_mem_n = np.mean([1 - frac_below(pos_sorted[m], ss[m][neg]) for m in range(n)], axis=0)
    gn = f_ens_n - f_mem_n  # per negative: gain in the share of positives ranked above it
    print(f"check: mean gain through positives {gp.mean():+.6f}, through negatives {gn.mean():+.6f}")
    print("share of the gain by decile, through positives:",
          " ".join(f"{gp[dec[pos] == d].sum() / gp.sum():.2f}" for d in range(10)))
    print("share of the gain by decile, through negatives:",
          " ".join(f"{gn[dec[neg] == d].sum() / gn.sum():.2f}" for d in range(10)))
    print("unselected checkpoints at epoch 120 (five-seed ensemble vs mean member):")
    for split, label in [("val", "final weights"), ("val@ema1", "1-epoch EMA"), ("val@ema5", "5-epoch EMA")]:
        sc = [np.load(ROOT / "runs" / r / "eval" / f"{split}_scores.npz")["score"].astype(np.float64) for r in RUNS]
        m_auc = [roc_auc(y, s) for s in sc]
        e_auc = roc_auc(y, np.mean(sc, axis=0))
        print(f"  {label:13s}: members {np.mean(m_auc):.5f} ± {np.std(m_auc, ddof=1):.5f}, ensemble {e_auc:.5f}, "
              f"gain {e_auc - np.mean(m_auc):+.5f}")


if __name__ == "__main__":
    main()

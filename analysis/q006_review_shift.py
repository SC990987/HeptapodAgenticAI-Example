"""q006 rigor review (2026-12-14): can a classifier tell training rows from validation rows? (classifier two-sample
test for a shift between the splits)

    python analysis/q006_review_shift.py [--threads 3]

Copied from the reviewer's check (two_sample.py), with repository-relative paths and the CPU thread limit made
explicit. If the modern MLPs' large validation-minus-training gap came from a difference between the splits rather
than from memorization, the inputs (or inputs and label) of training and validation rows would be distinguishable.
The script draws 500,000 training rows at random from [0, 10M) (numpy default_rng(4242)) and takes the 500,000
validation rows [10M, 10.5M), labels them 0 and 1, shuffles, fits sklearn's HistGradientBoostingClassifier
(200 iterations, learning rate 0.1, random_state 0) on one half and prints the AUC on the other half, for the 28 inputs
alone and for the inputs with the signal label. Under exchangeable splits the AUC is 0.5, with a standard error of
sqrt((n + 1) / (12 (n/2)^2)) for n held-out rows split evenly between the classes. Last, the largest difference of a
feature mean between the two samples, in training SDs.
CPU only (at most --threads threads, q007 trains on the GPU); nothing is written into run directories; the test
split [10.5M, 11M) is never read.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from higgs.data import PAPER_RANGES

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=3, help="CPU threads (q007 keeps a performance core)")
    args = ap.parse_args()
    (t0, t1), (v0, v1) = PAPER_RANGES["train"], PAPER_RANGES["val"]
    assert (t0, t1, v0, v1) == (0, 10_000_000, 10_000_000, 10_500_000), PAPER_RANGES
    X = np.load(ROOT / "data/processed/X.npy", mmap_mode="r")
    y = np.load(ROOT / "data/processed/y.npy", mmap_mode="r")
    rng = np.random.default_rng(4242)
    tr = np.sort(rng.choice(t1 - t0, 500_000, replace=False)) + t0
    va = np.arange(v0, v1)
    A = np.concatenate([np.array(X[tr]), np.array(X[va])])
    lab = np.r_[np.zeros(len(tr)), np.ones(len(va))]
    yy = np.concatenate([np.asarray(y[tr]), np.asarray(y[va])]).astype(float)
    perm = rng.permutation(len(A))
    A, lab, yy = A[perm], lab[perm], yy[perm]
    n = len(A) // 2
    with threadpool_limits(args.threads):
        for name, feats in (("x only", A), ("x and label", np.c_[A, yy])):
            clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=0).fit(feats[:n], lab[:n])
            p = clf.predict_proba(feats[n:])[:, 1]
            auc = roc_auc_score(lab[n:], p)
            print(f"{name}: held-out AUC distinguishing train rows from val rows {auc:.4f} (n test {len(p):,}; "
                  f"SE under H0 ~ {np.sqrt((len(p) + 1) / (12 * (len(p) / 2) ** 2)):.4f})", flush=True)
    Xt, Xv = np.array(X[tr]), np.array(X[va])
    print("feature means, max |train - val| / SD:", float(np.max(np.abs(Xt.mean(0) - Xv.mean(0)) / Xt.std(0))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

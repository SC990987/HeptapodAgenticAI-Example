"""Evaluation noise, per-seed DeLong p-values and compute of E028's registered test evaluation (post hoc).

E028's amendment of 2026-12-17, committed in 15ff745 before the test look, requires the evaluation noise of the
five-seed mean to be stated beside the p-values. `analysis/i003_final_readout.py` was written before the amendment and
does not print it, so this script computes it from the files the registered evaluations wrote:
runs/i003-final/1732524321-s{4..8}/eval/test@ema1_best_scores.npz (E028, ledger accesses 15-19) and
runs/i002-final/e436bf34ef-s{4..8}/eval/test@ema1_best_scores.npz (E022, accesses 10-14). It evaluates no model and
makes no test access. Every number it prints is post hoc. The DeLong components are computed from sorted scores
(placement values), independently of the rank-based code of the rigor review that first gave these numbers.

Sections:
  1. DeLong covariance of the five E028 test AUCs on the shared rows: per-seed SE, error correlations, SE of the mean.
  2. Paired differences with E022 at the registered checkpoints: the evaluation SE of the mean paired difference and
     the seed SE; the kept epochs and the final weights' val AUC; the post hoc test without E022's collapsed seed 7.
  3. The margin over the 0.893 of "DN 6 layers" in evaluation SEs, and Welch's test if 0.893 carried the spread of
     Table 1's DN (SD 0.002 over five initializations).
  4. Per-seed paired DeLong z and log10 p (the readout prints p as 0 where it underflows).
  5. Compute: parameters, epochs and active hours of E028, E022, E003 and E004 from their summary.json files.

Usage: python analysis/i003_final_test_noise.py [--threads 3]
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (4, 5, 6, 7, 8)
E028 = "runs/i003-final/1732524321-s{s}"
E022 = "runs/i002-final/e436bf34ef-s{s}"
E003 = "runs/baldi2014-dn-all-published"
E004 = "runs/baldi2014-dn6-all-published"
PAPER_DN6 = 0.893          # Suppl. Table 3, "DN 6 layers" (paper card arxiv:1402.4735)
TABLE1_DN_SD = 0.002       # Table 1, DN on the complete features, 0.885 +- 0.002 over five initializations
CKPT = "test@ema1_best"


def placements(y, score):
    """DeLong structural components from sorted scores, ties counted one half."""
    import numpy as np
    s = score.astype(np.float64)
    pos, neg = s[y == 1], s[y == 0]                       # row order, the same in every run: components align
    pos_sorted, neg_sorted = np.sort(pos), np.sort(neg)
    m, n = len(pos), len(neg)
    lo = np.searchsorted(neg_sorted, pos, "left"); hi = np.searchsorted(neg_sorted, pos, "right")
    v10 = (lo + 0.5 * (hi - lo)) / n                      # per positive: share of negatives below it
    lo = np.searchsorted(pos_sorted, neg, "left"); hi = np.searchsorted(pos_sorted, neg, "right")
    v01 = ((m - hi) + 0.5 * (hi - lo)) / m                # per negative: share of positives above it
    return v10, v01


def delong_cov(comps):
    """Covariance matrix of the AUCs of several scorers of the same rows."""
    import numpy as np
    v10 = np.stack([c[0] for c in comps]); v01 = np.stack([c[1] for c in comps])
    m, n = v10.shape[1], v01.shape[1]
    a = v10 - v10.mean(1, keepdims=True); b = v01 - v01.mean(1, keepdims=True)
    return a @ a.T / (m - 1) / m + b @ b.T / (n - 1) / n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--threads", type=int, default=3)
    args = ap.parse_args()
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[k] = str(args.threads)
    import numpy as np
    from scipy import stats

    def load(tpl, s):
        d = ROOT / tpl.format(s=s)
        z = np.load(d / "eval" / f"{CKPT}_scores.npz")
        rec = json.loads((d / "eval" / f"{CKPT}.json").read_text())
        return z["y"], z["score"], rec, json.loads((d / "summary.json").read_text())

    y0 = None
    c28, c22, a28, a22, r28, r22, s28, s22 = [], [], [], [], [], [], [], []
    for s in SEEDS:
        for tpl, comps, aucs, recs, sums in ((E028, c28, a28, r28, s28), (E022, c22, a22, r22, s22)):
            y, sc, rec, summ = load(tpl, s)
            if y0 is None:
                y0 = y
            assert np.array_equal(y, y0), "test labels differ between runs"
            v10, v01 = placements(y, sc)
            assert abs(v10.mean() - rec["auc"]) < 1e-9 and abs(v01.mean() - rec["auc"]) < 1e-9, (tpl, s)
            comps.append((v10, v01)); aucs.append(rec["auc"]); recs.append(rec); sums.append(summ)
    a28, a22 = np.array(a28), np.array(a22)
    print(f"Test rows {len(y0):,}, positive fraction {y0.mean():.6f}; every AUC recomputed from scores matches its "
          f"eval file to 1e-9.")

    print("\n1. E028: DeLong covariance on the shared test rows")
    S = delong_cov(c28); se = np.sqrt(np.diag(S)); R = S / np.outer(se, se)
    off = R[np.triu_indices(5, 1)]
    se_mean = math.sqrt(S.sum()) / 5
    seed_se = a28.std(ddof=1) / math.sqrt(5)
    print("   per-seed DeLong SE " + " ".join(f"{v:.6f}" for v in se)
          + "  (eval files: " + " ".join(f"{r['auc_se']:.6f}" for r in r28) + ")")
    print(f"   error correlations between seeds: {off.min():.3f} to {off.max():.3f}")
    print(f"   evaluation SE of the five-seed mean AUC {se_mean:.6f} (bound, mean per-seed SE: {se.mean():.6f})")
    print(f"   mean {a28.mean():.5f}, SD {a28.std(ddof=1):.5f}; seed SE of the mean {seed_se:.6f}, "
          f"{se_mean / seed_se:.1f} times smaller than the evaluation SE")

    print("\n2. Paired with E022 at the registered checkpoints (1-epoch EMA kept at its best val AUC)")
    d = a28 - a22
    D = [(c28[i][0] - c22[i][0], c28[i][1] - c22[i][1]) for i in range(5)]
    SD_ = delong_cov(D)
    se_dmean = math.sqrt(SD_.sum()) / 5
    seed_se_d = d.std(ddof=1) / math.sqrt(5)
    t = d.mean() / seed_se_d; p = 2 * stats.t.sf(abs(t), 4)
    print("   differences by seed " + " ".join(f"s{s} {v:+.5f}" for s, v in zip(SEEDS, d)))
    print(f"   mean {d.mean():+.5f}, paired t {t:.2f} (df 4), p {p:.3g} (as the readout)")
    print(f"   evaluation SE of the mean paired difference {se_dmean:.6f}; seed SE {seed_se_d:.6f}")
    e28 = [x["ema"]["best"]["ema1"]["epoch"] for x in s28]; e22 = [x["ema"]["best"]["ema1"]["epoch"] for x in s22]
    f28 = np.array([x["final_val_auc"] for x in s28]); f22 = np.array([x["final_val_auc"] for x in s22])
    print(f"   kept epochs: E028 {e28}, E022 {e22} (from summary.json; the test files' epochs: "
          f"{[r['epoch'] for r in r28]}, {[r['epoch'] for r in r22]})")
    print(f"   final weights, val AUC: E028 {f28.mean():.5f} +- {f28.std(ddof=1):.5f}, "
          f"E022 {f22.mean():.5f} +- {f22.std(ddof=1):.5f}, difference {f28.mean() - f22.mean():+.5f}")
    dd = np.delete(d, SEEDS.index(7))
    t3 = dd.mean() / (dd.std(ddof=1) / 2); p3 = 2 * stats.t.sf(abs(t3), 3)
    print(f"   post hoc, without E022's collapsed seed 7: mean {dd.mean():+.5f}, range {dd.min():+.5f} to "
          f"{dd.max():+.5f}, t {t3:.2f} (df 3), p {p3:.2g}")

    print("\n3. Against the 0.893 of 'DN 6 layers'")
    margin = a28.mean() - PAPER_DN6
    t1 = margin / seed_se; p1 = 2 * stats.t.sf(abs(t1), 4)
    print(f"   margin {margin:+.5f}; one-sample t {t1:.2f} (df 4), p {p1:.3g} (as the readout)")
    print(f"   margin in evaluation SEs of the mean: {margin / se_mean:.1f}; registered threshold two SEs "
          f"= {2 * se.mean():.5f} on test")
    tw, pw = stats.ttest_ind_from_stats(a28.mean(), a28.std(ddof=1), 5, PAPER_DN6, TABLE1_DN_SD, 5, equal_var=False)
    v1, v2 = a28.var(ddof=1) / 5, TABLE1_DN_SD ** 2 / 5
    dfw = (v1 + v2) ** 2 / (v1 ** 2 / 4 + v2 ** 2 / 4)
    print(f"   post hoc, if 0.893 carried Table 1's DN spread (SD {TABLE1_DN_SD}, n 5): Welch t {tw:.2f}, "
          f"df {dfw:.2f}, p {pw:.2g}")

    print("\n4. Per-seed paired DeLong tests, E028 minus E022 on the same rows")
    for i, s in enumerate(SEEDS):
        z = d[i] / math.sqrt(SD_[i, i])
        lp = (stats.norm.logsf(abs(z)) + math.log(2)) / math.log(10)
        print(f"   seed {s}: {d[i]:+.5f}, SE {math.sqrt(SD_[i, i]):.6f}, z {z:.1f}, log10 p {lp:.1f}")

    print("\n5. Compute (summary.json)")
    rows = []
    for name, base, glob_ in (("E028", None, None), ("E022", None, None), ("E003", E003, "*-s[1-5]"),
                              ("E004", E004, "*-s[1-5]")):
        if name == "E028":
            sums = s28
        elif name == "E022":
            sums = s22
        else:
            sums = [json.loads(p.read_text()) for p in sorted((ROOT / base).glob(f"{glob_}/summary.json"))]
            sums = [x for x in sums if x.get("state") == "completed" or x.get("stop_reason")]
        par = {x["params"] for x in sums}; assert len(par) == 1, (name, par)
        ep = [x["epochs_completed"] for x in sums]; hrs = [x["active_seconds"] / 3600 for x in sums]
        rows.append((name, par.pop(), ep, hrs))
        print(f"   {name}: {rows[-1][1]:,} parameters; epochs {ep}; active hours "
              + " ".join(f"{h:.2f}" for h in hrs))
    p28, ep28 = rows[0][1], rows[0][2][0]
    for name, par, ep, _ in rows[2:]:
        r = [p28 * ep28 / (par * e) for e in ep]
        print(f"   E028 / {name}, parameters times epochs (rows per epoch equal): {min(r):.2f} to {max(r):.2f}; "
              f"parameters {p28 / par:.2f}x")
    for name, par in (("Table 1's DN (E003's network)", rows[2][1]), ("DN 6 layers (E004's network)", rows[3][1])):
        print(f"   E028 / {name} at the about 1000 epochs of the authors' README: {p28 * ep28 / (par * 1000):.2f}")


if __name__ == "__main__":
    main()

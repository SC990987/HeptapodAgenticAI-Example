"""I002 / E017 gate: the symmetry check of agenda Next up 2b, with the transformation code of the training path.

    python analysis/i002_symmetry_check.py [--root .] [--threads 4] [--json out.json]

CPU only. Reads data/processed (X.npy, y.npy, manifest.json) and the final checkpoints of E003 and E007 (read-only);
writes nothing unless --json is given. The group is built exactly as ``train.augment.symmetry`` builds it in training
(``higgs.augment.build_augmenter``: ``SymmetryGroup.from_data`` on the paper protocol's training rows [0, 10M)) and
applied with ``SymmetryGroup.apply``; networks are scored with ``higgs.train.predict``.

0. Columns and units. The six azimuthal and five pseudorapidity columns come from ``higgs.data.FEATURE_NAMES``, checked
   against the manifest. The other 17 are checked not to be angles: none has a negative value in the training rows,
   while every angle column is centred on zero. Each angle column's range over the training rows: its largest |value|
   (the half-period h of the textbook form), half-range and centre, and for the gridded columns the scale implied by
   their 1 mrad grid. Whether the six largest |values| agree within 1e-3 is reported as it comes out.
1. Gate (E017, Setup, Gate (1)): for each of the 7 non-identity elements, the largest two-sample Kolmogorov-Smirnov
   distance between the transformed copy of the 500k validation rows and the original, over the 28 columns, is below
   0.005, and every transformed azimuthal value lies inside [-h, h]. Both [-h, h] (h = the column's largest |value|)
   and the column's own measured range [lo, hi] are checked. Information only: the same distances for the textbook
   form (one common h, the largest of the six, and reflections about zero), and as a noise reference the distances
   between two independent 500k-row samples (the validation rows and the training rows [9.5M, 10M)). Also information
   only: each generator's distances on the 10M training rows, where sampling noise is smaller, against the distances
   between the two 5M-row halves; they tell a real asymmetry of a column from a fluctuation of the validation rows.
2. Information, not a gate: the val AUC and BCE of each of the 8 copies, and of the mean prediction (mean sigmoid
   score) over the 8 copies, for E003's five DN seeds and E007's two lr 4e-3 seeds (final weights,
   ``checkpoints/last.pt``). The identity copy's AUC is compared with the run's ``eval/val.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from labmind.metrics import roc_auc

from higgs.data import FEATURE_NAMES, PAPER_RANGES
from higgs.model import build_model
from higgs.symmetry import (ELEMENT_NAMES, N_ELEMENTS, REFLECT_AZIMUTH, REFLECT_ETA, ROTATE, SymmetryGroup,
                            angle_columns, column_ranges)
from higgs.train import predict

KS_LIMIT = 0.005
AGREEMENT = 1e-3
RUNS = {  # E003 (memory/experiments/E003-*.md, Results) and E007 (lr 4e-3 arm)
    "E003 DN": [f"baldi2014-dn-all-published/21642f2c1e-s{i}" for i in range(1, 6)],
    "E007 lr 4e-3": [f"modern-mlp-adamw-lr4e-3/b3b31322e2-s{i}" for i in range(1, 3)],
}


def ks_distance(a: np.ndarray, b: np.ndarray, a_sorted: bool = False) -> float:
    """Two-sample Kolmogorov-Smirnov statistic sup_x |F_a(x) - F_b(x)| (scipy.stats.ks_2samp's statistic)."""
    a = a if a_sorted else np.sort(a)
    b = np.sort(b)
    grid = np.concatenate([a, b])
    fa = np.searchsorted(a, grid, side="right") / a.size
    fb = np.searchsorted(b, grid, side="right") / b.size
    return float(np.abs(fa - fb).max())


def training_stats(X: np.ndarray, rows: slice, chunk: int = 1_000_000) -> dict[str, np.ndarray]:
    n_neg = np.zeros(X.shape[1], np.int64)
    total = np.zeros(X.shape[1], np.float64)
    for i in range(rows.start, rows.stop, chunk):
        block = np.asarray(X[i:min(i + chunk, rows.stop)])
        n_neg += (block < 0).sum(0)
        total += block.sum(0, dtype=np.float64)
    return {"negative_fraction": n_neg / (rows.stop - rows.start), "mean": total / (rows.stop - rows.start)}


def section_columns(X, manifest, train_rows, out):
    print("== 0. Columns and units (training rows [0, 10M)) ==")
    if manifest["features"] != FEATURE_NAMES:
        raise SystemExit("manifest.json's feature names differ from higgs.data.FEATURE_NAMES")
    phi, eta = angle_columns()
    others = [j for j in range(len(FEATURE_NAMES)) if j not in phi + eta]
    print(f"azimuthal ({len(phi)}): " + ", ".join(f"{j} {FEATURE_NAMES[j]}" for j in phi))
    print(f"pseudorapidity ({len(eta)}): " + ", ".join(f"{j} {FEATURE_NAMES[j]}" for j in eta))
    lo, hi = column_ranges(X[train_rows])
    st = training_stats(X, train_rows)
    print(f"other columns ({len(others)}): minimum over the training rows and share of negative values")
    for j in others:
        print(f"  {j:2d} {FEATURE_NAMES[j]:25s} min {lo[j]:10.7f}  negative {st['negative_fraction'][j]:.4f}")
    not_angles = all(st["negative_fraction"][j] == 0 for j in others)
    centred = all(abs(st["negative_fraction"][j] - 0.5) < 0.01 for j in phi + eta)
    print(f"the 17 have no negative value: {not_angles}; every angle column has 50 +- 1% negative values: {centred}")
    print("angle columns: range [lo, hi], largest |value|, half-range (hi - lo)/2, centre (lo + hi)/2, grid")
    largest = {}
    for j in phi + eta:
        col = np.asarray(X[train_rows, j])
        n_unique = int(np.unique(col).size)
        line = (f"  {j:2d} {FEATURE_NAMES[j]:20s} [{lo[j]: .7f}, {hi[j]: .7f}]  largest {max(-lo[j], hi[j]):.7f}  "
                f"half-range {(float(hi[j]) - float(lo[j])) / 2:.7f}  centre {(float(hi[j]) + float(lo[j])) / 2:+.2e}  ")
        if n_unique < 10_000:  # a 1 mrad grid: its step gives the column's own scale
            step = (float(hi[j]) - float(lo[j])) / (n_unique - 1)
            line += f"grid {n_unique} values, step {step:.4e}, pi in these units {math.pi * step / 1e-3:.7f}"
        else:
            line += f"continuous ({n_unique:,} values)"
        print(line)
        if j in phi:
            largest[FEATURE_NAMES[j]] = float(max(-lo[j], hi[j]))
    spread = max(largest.values()) - min(largest.values())
    agree = spread <= AGREEMENT
    print(f"largest |value| of the six azimuthal columns: {min(largest.values()):.7f} to {max(largest.values()):.7f}, "
          f"spread {spread:.3e}: agree within {AGREEMENT:g}: {'YES' if agree else 'NO'}")
    if not agree:
        print("  -> one common h would misplace the wrap-around by up to the spread; the transformation uses each "
              "column's own measured range (higgs.symmetry, Units)")
    out["columns"] = {"azimuthal": phi, "pseudorapidity": eta, "others": others, "others_not_angles": not_angles,
                      "angles_centred": centred, "largest_abs_azimuthal": largest, "spread": spread,
                      "agree_within_1e-3": agree,
                      "lo": {FEATURE_NAMES[j]: float(lo[j]) for j in phi + eta},
                      "hi": {FEATURE_NAMES[j]: float(hi[j]) for j in phi + eta}}
    return lo, hi


def copies_report(group: SymmetryGroup, XV: torch.Tensor, lo: np.ndarray, hi: np.ndarray, label: str) -> dict:
    """Largest KS distance over the columns for each non-identity element, and range checks of the azimuthal values."""
    xv = XV.numpy()
    sorted_cols = [np.sort(xv[:, j]) for j in range(xv.shape[1])]
    phi = group.azimuthal
    h_col = np.maximum(-lo, hi)
    rows = {}
    for k in range(1, N_ELEMENTS):
        t = group.apply(XV, k).numpy()
        ks = np.array([ks_distance(sorted_cols[j], t[:, j], a_sorted=True) for j in range(t.shape[1])])
        worst = int(ks.argmax())
        az = t[:, phi]
        outside_own = int(((az < lo[phi]) | (az > hi[phi])).sum())
        outside_h = int((np.abs(az) > h_col[phi]).sum())
        rows[k] = {"element": ELEMENT_NAMES[k], "max_ks": float(ks[worst]), "column": FEATURE_NAMES[worst],
                   "ks": {FEATURE_NAMES[j]: float(ks[j]) for j in range(len(ks)) if ks[j] > 0},
                   "azimuthal_outside_own_range": outside_own, "azimuthal_outside_pm_h": outside_h}
    print(f"{label}:")
    print(f"  {'element':40s} {'max KS':>9s}  column               {'outside [lo,hi]':>15s} {'outside [-h,h]':>14s}")
    for k, r in rows.items():
        print(f"  {k} {r['element']:38s} {r['max_ks']:9.6f}  {r['column']:20s} {r['azimuthal_outside_own_range']:15d} "
              f"{r['azimuthal_outside_pm_h']:14d}")
    return rows


def section_gate(X, lo, hi, train_rows, val_rows, out):
    print("\n== 1. Gate: KS distance of each transformed copy of the 500k validation rows from the original ==")
    t0 = time.time()
    group = SymmetryGroup.from_data(X[train_rows], 0, len(FEATURE_NAMES))  # as build_augmenter does in training
    assert np.array_equal(group.lo, lo) and np.array_equal(group.hi, hi)
    XV = torch.from_numpy(np.array(X[val_rows]))
    v_lo, v_hi = column_ranges(XV)
    ang = group.azimuthal + group.pseudorapidity
    inside = bool(np.all(v_lo[ang] >= lo[ang]) and np.all(v_hi[ang] <= hi[ang]))
    print(f"validation angle values inside the training ranges before any transformation: {inside}")
    print("half-periods used (per azimuthal column): " + ", ".join(
        f"{FEATURE_NAMES[j]} {group.half_period[j]:.7f}" for j in group.azimuthal))
    rows = copies_report(group, XV, lo, hi, "training-path transformation (each column's measured range)")
    worst = max(r["max_ks"] for r in rows.values())
    outside = sum(r["azimuthal_outside_pm_h"] + r["azimuthal_outside_own_range"] for r in rows.values())
    passed = worst < KS_LIMIT and outside == 0
    print(f"GATE (1): largest KS over the 7 elements and 28 columns {worst:.6f} (limit {KS_LIMIT}); transformed "
          f"azimuthal values outside [-h, h] or [lo, hi]: {outside} -> {'PASS' if passed else 'FAIL'}")
    # noise reference, information only: two independent 500k-row samples of the same distribution
    ref_rows = slice(PAPER_RANGES["train"][1] - XV.shape[0], PAPER_RANGES["train"][1])
    xr, xv = np.asarray(X[ref_rows]), XV.numpy()
    ref = np.array([ks_distance(xv[:, j], xr[:, j]) for j in range(xv.shape[1])])
    print(f"noise reference: KS between the validation rows and the training rows [{ref_rows.start:,}, "
          f"{ref_rows.stop:,}): largest {ref.max():.6f} ({FEATURE_NAMES[int(ref.argmax())]}), angle columns "
          f"{ref[ang].min():.6f}-{ref[ang].max():.6f}, median over the 28 {np.median(ref):.6f}")
    # comparison only: the textbook form, one h for the six azimuthal columns and reflections about zero
    h_common = float(np.max(np.maximum(-lo, hi)[group.azimuthal]))
    lo_t, hi_t = lo.copy(), hi.copy()
    for j in group.azimuthal:
        lo_t[j], hi_t[j] = -h_common, h_common
    for j in group.pseudorapidity:
        m = max(-lo[j], hi[j])
        lo_t[j], hi_t[j] = -m, m
    textbook = SymmetryGroup(lo_t, hi_t, group.azimuthal, group.pseudorapidity, names=FEATURE_NAMES)
    rows_t = copies_report(textbook, XV, lo, hi,
                           f"\ncomparison only: textbook form (one h = {h_common:.7f}, reflections about 0); "
                           "'outside [lo,hi]' counts values outside the column's own training range")
    train_ks = generators_on_training_rows(X, group, train_rows)
    print(f"({time.time() - t0:.0f}s)")
    out["generators_on_training_rows"] = train_ks
    out["gate"] = {"ks_limit": KS_LIMIT, "max_ks": worst, "outside": outside, "pass": passed,
                   "validation_inside_training_ranges": inside,
                   "noise_reference_ks": {FEATURE_NAMES[j]: float(ref[j]) for j in range(len(ref))},
                   "half_periods": {FEATURE_NAMES[j]: float(group.half_period[j]) for j in group.azimuthal},
                   "centres": {FEATURE_NAMES[j]: float(group.centre[j]) for j in ang},
                   "elements": rows, "textbook_comparison": {"h": h_common, "elements": rows_t}}
    return group, XV


def generators_on_training_rows(X, group: SymmetryGroup, rows: slice, chunk: int = 1_000_000) -> dict:
    """Information only: KS of each generator's copy of the 10M training rows against the original, column by column,
    where sampling noise is about 4.5 times smaller than on 500k rows; reference: two independent 5M-row halves."""
    print("\ninformation: KS of each generator's copy of the training rows [0, 10M) against the original "
          "(the training-path transformation, applied in 1M-row chunks)")
    gens = {ROTATE: group.azimuthal, REFLECT_AZIMUTH: group.azimuthal, REFLECT_ETA: group.pseudorapidity}
    result: dict = {}
    for k, cols in gens.items():
        orig, copy = [], []
        for i in range(rows.start, rows.stop, chunk):
            block = torch.from_numpy(np.array(X[i:min(i + chunk, rows.stop)]))
            orig.append(block[:, cols].numpy())
            copy.append(group.apply(block, k)[:, cols].numpy())
        o, t = np.concatenate(orig), np.concatenate(copy)
        result[ELEMENT_NAMES[k]] = {FEATURE_NAMES[j]: ks_distance(o[:, c], t[:, c]) for c, j in enumerate(cols)}
        print(f"  {ELEMENT_NAMES[k]:16s} " + "  ".join(f"{n} {v:.5f}" for n, v in result[ELEMENT_NAMES[k]].items()))
    half = (rows.start + rows.stop) // 2
    ref = {FEATURE_NAMES[j]: ks_distance(np.asarray(X[rows.start:half, j]), np.asarray(X[half:rows.stop, j]))
           for j in group.azimuthal + group.pseudorapidity}
    print(f"  noise reference, rows [{rows.start:,}, {half:,}) against [{half:,}, {rows.stop:,}): angle columns "
          f"{min(ref.values()):.5f}-{max(ref.values()):.5f}")
    result["noise_reference_halves"] = ref
    return result


def bce(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log1p(-p)))


def section_networks(root: Path, group: SymmetryGroup, XV: torch.Tensor, yv: np.ndarray, out):
    print("\n== 2. Information (not a gate): val AUC and BCE on the 8 copies and of the mean prediction ==")
    YV = torch.from_numpy(yv)
    results = {}
    for family, run_ids in RUNS.items():
        for run_id in run_ids:
            t0 = time.time()
            run = root / "runs" / run_id
            cfg = yaml.safe_load((run / "config.yaml").read_text())
            stored = json.loads((run / "eval" / "val.json").read_text())
            model = build_model(XV.shape[1], cfg["model"])
            model.load_state_dict(torch.load(run / "checkpoints" / "last.pt", map_location="cpu",
                                             weights_only=True)["model"])
            scores, per_copy = [], []
            for k in range(N_ELEMENTS):
                loss, s = predict(model, group.apply(XV, k), YV)
                scores.append(s)
                per_copy.append({"element": ELEMENT_NAMES[k], "auc": roc_auc(yv, s), "bce": loss})
            mean = np.mean(scores, axis=0)
            rec = {"family": family, "epoch": stored.get("epoch"), "stored_auc": stored["auc"], "copies": per_copy,
                   "mean_prediction": {"auc": roc_auc(yv, mean), "bce": bce(yv.astype(np.float64), mean)}}
            results[run_id] = rec
            aucs = [c["auc"] for c in per_copy]
            print(f"{run_id} ({family}, epoch {rec['epoch']}; {time.time() - t0:.0f}s): identity {aucs[0]:.5f} "
                  f"(eval/val.json {stored['auc']:.5f}, diff {aucs[0] - stored['auc']:+.1e}); copies "
                  f"{min(aucs):.5f}-{max(aucs):.5f}; mean prediction {rec['mean_prediction']['auc']:.5f} "
                  f"({rec['mean_prediction']['auc'] - aucs[0]:+.5f})")
            print("   AUC  " + " ".join(f"{a:.5f}" for a in aucs))
            print("   BCE  " + " ".join(f"{c['bce']:.5f}" for c in per_copy) +
                  f" | mean prediction {rec['mean_prediction']['bce']:.5f}")
    print("\nsummary per family, over seeds (mean +- SD; differences from each seed's identity copy):")
    summary = {}
    for family in RUNS:
        recs = [r for r in results.values() if r["family"] == family]
        drop = np.array([min(c["auc"] for c in r["copies"]) - r["copies"][0]["auc"] for r in recs])
        rise = np.array([max(c["auc"] for c in r["copies"][1:]) - r["copies"][0]["auc"] for r in recs])
        gain = np.array([r["mean_prediction"]["auc"] - r["copies"][0]["auc"] for r in recs])
        dbce = np.array([r["mean_prediction"]["bce"] - r["copies"][0]["bce"] for r in recs])
        sd = (lambda a: float(a.std(ddof=1)) if a.size > 1 else float("nan"))
        summary[family] = {"n": len(recs), "worst_copy_minus_identity": [float(drop.mean()), sd(drop)],
                           "best_other_copy_minus_identity": [float(rise.mean()), sd(rise)],
                           "mean_prediction_minus_identity_auc": [float(gain.mean()), sd(gain)],
                           "mean_prediction_minus_identity_bce": [float(dbce.mean()), sd(dbce)]}
        print(f"  {family} (n={len(recs)}): worst copy {drop.mean():+.5f} +- {sd(drop):.5f}, best other copy "
              f"{rise.mean():+.5f} +- {sd(rise):.5f}, mean prediction AUC {gain.mean():+.5f} +- {sd(gain):.5f}, "
              f"BCE {dbce.mean():+.5f} +- {sd(dbce):.5f}")
    out["networks"] = {"runs": results, "summary": summary}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[1]), help="project root (read-only)")
    ap.add_argument("--threads", type=int, default=4, help="CPU threads for torch")
    ap.add_argument("--json", default=None, help="also write every number to this JSON file")
    ap.add_argument("--no-networks", action="store_true", help="sections 0 and 1 only")
    args = ap.parse_args(argv)
    torch.set_num_threads(args.threads)
    root = Path(args.root)
    t0 = time.time()
    proc = root / "data" / "processed"
    X = np.load(proc / "X.npy", mmap_mode="r")
    yv = np.asarray(np.load(proc / "y.npy", mmap_mode="r")[slice(*PAPER_RANGES["val"])], dtype=np.float32)
    manifest = json.loads((proc / "manifest.json").read_text())
    train_rows, val_rows = slice(*PAPER_RANGES["train"]), slice(*PAPER_RANGES["val"])
    print(f"i002_symmetry_check: {proc} ({X.shape[0]:,} rows, sha256 {manifest['source_sha256'][:12]}); "
          f"torch {torch.__version__}, CPU, {args.threads} threads")
    out: dict = {"root": str(root), "torch": torch.__version__}
    lo, hi = section_columns(X, manifest, train_rows, out)
    group, XV = section_gate(X, lo, hi, train_rows, val_rows, out)
    if not args.no_networks:
        section_networks(root, group, XV, yv, out)
    print(f"\ndone in {time.time() - t0:.0f}s")
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

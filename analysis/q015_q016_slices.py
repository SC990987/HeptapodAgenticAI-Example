"""q015 and q016: where the object transformer (E034's check) and E032's students gain or fail against E028, and
exploratory ensembles across architectures (validation only).

    python analysis/q015_q016_slices.py [--json OUT]

Reads the saved validation scores of the kept 1-epoch EMAs (eval/val@ema1_best_scores.npz: float32 probabilities; the
CPU readouts of 2026-12-19 for E032, E034's checks and E040, E028's of 2026-12-17) and the 500,000 validation rows of
data/processed/X.npy (rows 10,000,000-10,500,000). Nothing is written in the run directories; no test score or test@ file
is read. Models: E028 (i003-final/1732524321-s4..s8, the five seeds; "E028" below is the mean of the five seeds' slice
AUCs), E031 (the mean probability of those five), E032's students (e032-distill/00eeef66c9-s1..s3, the mean of their
slice AUCs), the transformer checks at 2e-3 (the rate selected) and 4e-3, and TabM (E040 seed 1) for reference.
  1. b-tag content: the number of jets with any b-tag and with the top b-tag level (each b-tag column takes three
     values: 0, a middle and a top level);
  2. the high-level masses in deciles (m_jj, m_jjj, m_lv, m_jlv, m_bb, m_wbb, m_wwbb);
  3. jet pT: jet 1's pT in deciles and the scalar sum of the four jets' pT in m_bb's unit (higgs.objformer.PT_UNIT);
     the lepton's pT in deciles;
  4. score distributions: signal efficiency at background efficiencies 0.001-0.5, partial AUC per false-positive band,
     share of events with confident scores, overall Brier score and BCE;
  5. calibration: ECE over 20 equal-count bins, the logistic calibration slope and intercept on the logit of the score;
  6. exploratory ensembles (mean probability; labelled exploratory: every member was selected on these rows): the 2e-3
     check with each student, with E031's five networks (six equal weights, and half the check and half E031's mean), the
     three checks with each other, and a few wider mixtures; each against its best member by a paired DeLong test.
Per-slice differences carry a paired DeLong z (labmind.stats.delong_test on the slice's rows) against each E028 seed;
the range of z over the five seeds is printed.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_curve

from labmind.metrics import roc_auc
from labmind.stats import delong_test

from higgs.data import FEATURE_NAMES, PAPER_RANGES
from higgs.objformer import PT_UNIT

ROOT = Path(__file__).resolve().parents[1]
E028 = [f"i003-final/1732524321-s{s}" for s in (4, 5, 6, 7, 8)]
STUDENTS = [f"e032-distill/00eeef66c9-s{s}" for s in (1, 2, 3)]
CHECKS = {"1e-3": "e034-lrcheck-1e-3/2c65c63894-s1", "2e-3": "e034-lrcheck-2e-3/8e71e8f048-s1",
          "4e-3": "e034-lrcheck-4e-3/1190a6fccd-s1"}
TABM = "e040-tabm/f0893afa0a-s1"
F = {n: i for i, n in enumerate(FEATURE_NAMES)}
MASSES = ["m_jj", "m_jjj", "m_lv", "m_jlv", "m_bb", "m_wbb", "m_wwbb"]
FPRS = [0.001, 0.01, 0.1, 0.3, 0.5]
BANDS = [(0.0, 0.01), (0.01, 0.1), (0.1, 0.3), (0.3, 1.0)]


def load_val() -> tuple[np.ndarray, np.ndarray]:
    a, b = PAPER_RANGES["val"]
    X = np.load(ROOT / "data/processed/X.npy", mmap_mode="r")
    y = np.load(ROOT / "data/processed/y.npy", mmap_mode="r")
    return np.ascontiguousarray(X[a:b], dtype=np.float32), np.asarray(y[a:b]).astype(np.uint8)


def scores(run: str, y: np.ndarray) -> np.ndarray:
    z = np.load(ROOT / "runs" / run / "eval" / "val@ema1_best_scores.npz")
    assert np.array_equal(z["y"], y), run
    return z["score"].astype(np.float64)


def deciles(x: np.ndarray, q: int = 10) -> np.ndarray:
    edges = np.quantile(x, np.linspace(0, 1, q + 1))
    return np.clip(np.searchsorted(edges, x, side="right") - 1, 0, q - 1)


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p) - np.log1p(-p)


def calib(y: np.ndarray, p: np.ndarray) -> dict:
    z = logit(p)
    A = np.stack([np.ones_like(z), z], 1)
    w = np.zeros(2)
    for _ in range(30):
        q = 1 / (1 + np.exp(-(A @ w)))
        g = A.T @ (y - q)
        H = (A * (q * (1 - q))[:, None]).T @ A
        w += np.linalg.solve(H, g)
    idx = deciles(p, 20)
    ece = sum(abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).sum() for b in range(20)) / len(y)
    return {"intercept": float(w[0]), "slope": float(w[1]), "ece": float(ece), "mean_p": float(p.mean()),
            "clipped": float(np.mean((p <= 1e-7) | (p >= 1 - 1e-7)))}


def tpr_at(y, p, fprs):
    fpr, tpr, _ = roc_curve(y, p)
    return np.interp(fprs, fpr, tpr)


def band_auc(y, p, a, b, n=20001):
    fpr, tpr, _ = roc_curve(y, p)
    g = np.linspace(a, b, n)
    return float(np.trapezoid(np.interp(g, fpr, tpr), g))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    args = ap.parse_args()
    X, y = load_val()
    S = {r: scores(r, y) for r in E028 + STUDENTS + list(CHECKS.values()) + [TABM]}
    e031 = np.mean([S[r] for r in E028], 0)
    T2, T4 = S[CHECKS["2e-3"]], S[CHECKS["4e-3"]]
    out: dict = {"slices": {}}

    def table(title: str, groups: dict[str, np.ndarray]):
        print(f"\n  {title}")
        print(f"  {'slice':24s} {'rows':>7s} {'sig':>5s} | {'E028':>7s} {'E031':>7s} {'E032':>7s} {'T 2e-3':>7s} "
              f"{'T 4e-3':>7s} {'TabM':>7s} | {'E032-E028':>9s} {'T2-E028':>8s} (z range) {'T2-E031':>8s} "
              f"{'E031-E028':>9s}")
        res = {}
        for name, mask in groups.items():
            yy = y[mask]
            if not mask.any() or yy.min() == yy.max():  # empty slice (HIGGS has at most two b-tagged jets) or one class
                print(f"  {name:24s} {int(mask.sum()):7d} rows: skipped")
                continue
            a028 = np.mean([roc_auc(yy, S[r][mask]) for r in E028])
            a031 = roc_auc(yy, e031[mask])
            a032 = np.mean([roc_auc(yy, S[r][mask]) for r in STUDENTS])
            at2, at4 = roc_auc(yy, T2[mask]), roc_auc(yy, T4[mask])
            atb = roc_auc(yy, S[TABM][mask])
            zs = [delong_test(yy, S[r][mask], T2[mask])["z"] for r in E028]
            res[name] = {"n": int(mask.sum()), "signal": float(yy.mean()), "e028": a028, "e031": a031, "e032": a032,
                         "t2": at2, "t4": at4, "tabm": atb, "z_t2_vs_e028": [float(v) for v in zs]}
            print(f"  {name:24s} {mask.sum():7d} {yy.mean():5.3f} | {a028:.5f} {a031:.5f} {a032:.5f} {at2:.5f} "
                  f"{at4:.5f} {atb:.5f} | {a032 - a028:+9.5f} {at2 - a028:+8.5f} ({min(zs):5.1f} to {max(zs):5.1f}) "
                  f"{at2 - a031:+8.5f} {a031 - a028:+9.5f}")
        out["slices"][title] = res

    print("== 0. overall (kept 1-epoch EMA, validation)")
    for name, p in [("E028 s" + r[-1], S[r]) for r in E028] + [("E031 (5-seed mean)", e031)] + \
            [("E032 s" + r[-1], S[r]) for r in STUDENTS] + [(f"check {k}", S[v]) for k, v in CHECKS.items()] + \
            [("TabM s1", S[TABM])]:
        print(f"  {name:20s} AUC {roc_auc(y, p):.5f}")
    print("  paired DeLong (b - a on the same 500,000 rows; validation rows only, no seed variance):")
    for s in STUDENTS:
        d = [delong_test(y, S[r], S[s]) for r in E028]
        print(f"    E032 {s[-2:]} - E028 seeds: {', '.join(f'{v['diff']:+.5f}' for v in d)} (SE {d[0]['se']:.5f}, z "
              f"{min(v['z'] for v in d):.1f} to {max(v['z'] for v in d):.1f})")
    for name, p in [(f"E032 {s[-2:]}", S[s]) for s in STUDENTS] + [(f"check {k}", S[v]) for k, v in CHECKS.items()]:
        d = delong_test(y, e031, p)
        print(f"    {name} - E031 (five-seed mean): {d['diff']:+.5f} ± {d['se']:.5f} (z {d['z']:.1f}, p {d['p']:.1e})")
        out.setdefault("delong_vs_e031", {})[name] = d

    print("\n== 1. b-tag content")
    lv = np.zeros((len(X), 4), int)
    for j in range(4):
        col = X[:, F[f"jet{j + 1}_btag"]]
        mid = np.unique(col)[1]
        lv[:, j] = np.where(col <= 0.5 * mid, 0, np.where(col <= 1.5 * mid, 1, 2))
    n_any, n_top = (lv > 0).sum(1), (lv == 2).sum(1)
    table("jets with any b-tag", {f"{k} b-tagged" if k < 4 else "4 b-tagged": n_any == k for k in range(5)})
    table("jets at the top b-tag level", {f"{k} at top level": n_top == k for k in range(5)})

    print("\n== 2. high-level masses (deciles over validation; d0 lowest)")
    for mname in MASSES:
        idx = deciles(X[:, F[mname]])
        table(f"{mname} deciles", {f"{mname} d{d}": idx == d for d in range(10)})

    print("\n== 3. jet and lepton pT (deciles)")
    ht = sum(X[:, F[f"jet{j}_pt"]] * PT_UNIT[f"jet{j}_pt"] for j in range(1, 5))
    for name, v in (("jet1_pt", X[:, F["jet1_pt"]]), ("sum of jet pT (m_bb unit)", ht),
                    ("lepton_pt", X[:, F["lepton_pt"]])):
        idx = deciles(v)
        table(f"{name} deciles", {f"{name[:14]} d{d}": idx == d for d in range(10)})

    print("\n== 4. score distributions")
    models = {"E028 s6": S[E028[2]], "E031": e031, "E032 s2": S[STUDENTS[1]], "check 2e-3": T2, "check 4e-3": T4,
              "TabM": S[TABM]}
    print("  signal efficiency at background efficiency " + ", ".join(str(f) for f in FPRS)
          + " | partial AUC per FPR band " + ", ".join(f"[{a}, {b}]" for a, b in BANDS)
          + " | share p > 0.9, p < 0.1 | Brier | BCE")
    for name, p in models.items():
        t = tpr_at(y, p, FPRS)
        bands = [band_auc(y, p, a, b) for a, b in BANDS]
        bce = float(np.mean(-(y * np.log(np.clip(p, 1e-7, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-7, 1)))))
        print(f"  {name:11s} " + " ".join(f"{v:.4f}" for v in t) + " | " + " ".join(f"{v:.5f}" for v in bands)
              + f" | {np.mean(p > 0.9):.4f} {np.mean(p < 0.1):.4f} | {np.mean((p - y) ** 2):.5f} | {bce:.5f}")
        out.setdefault("scores", {})[name] = {"tpr": t.tolist(), "bands": bands, "bce": bce}
    print("  differences against E028 s6 (the median seed): " + "; ".join(
        f"{n}: " + " ".join(f"{a - b:+.4f}" for a, b in zip(tpr_at(y, p, FPRS), tpr_at(y, S[E028[2]], FPRS)))
        for n, p in models.items() if n != "E028 s6"))
    print("  score histograms by class (share of each class in 10 bins of width 0.1):")
    for name, p in models.items():
        hs = np.histogram(p[y == 1], bins=10, range=(0, 1))[0] / (y == 1).sum()
        hb = np.histogram(p[y == 0], bins=10, range=(0, 1))[0] / (y == 0).sum()
        print(f"    {name:11s} signal " + " ".join(f"{v:.3f}" for v in hs) + " | background "
              + " ".join(f"{v:.3f}" for v in hb))

    print("\n== 5. calibration (ECE, 20 equal-count bins; logistic fit of the label on the score's logit)")
    for name, p in [("E028 s" + r[-1], S[r]) for r in E028] + [("E031", e031)] + \
            [("E032 s" + r[-1], S[r]) for r in STUDENTS] + [(f"check {k}", S[v]) for k, v in CHECKS.items()] + \
            [("TabM", S[TABM])]:
        c = calib(y, p)
        out.setdefault("calibration", {})[name] = c
        print(f"  {name:11s} ECE {c['ece']:.5f}; slope {c['slope']:.4f}, intercept {c['intercept']:+.4f}; mean "
              f"score {c['mean_p']:.4f} against {y.mean():.4f}; clipped {c['clipped']:.1e}")

    print("\n== 6. exploratory ensembles (mean probability; every member selected on these validation rows)")
    from scipy.stats import spearmanr
    print(f"  rank correlations: check 2e-3 with E028 s6 {spearmanr(T2, S[E028[2]]).correlation:.4f}, with E031 "
          f"{spearmanr(T2, e031).correlation:.4f}, with E032 s2 {spearmanr(T2, S[STUDENTS[1]]).correlation:.4f}, "
          f"with check 4e-3 {spearmanr(T2, T4).correlation:.4f}, with check 1e-3 "
          f"{spearmanr(T2, S[CHECKS['1e-3']]).correlation:.4f}; E028 s4 with s6 "
          f"{spearmanr(S[E028[0]], S[E028[2]]).correlation:.4f}; E032 s1 with s2 "
          f"{spearmanr(S[STUDENTS[0]], S[STUDENTS[1]]).correlation:.4f}; E032 s2 with E031 "
          f"{spearmanr(S[STUDENTS[1]], e031).correlation:.4f}")

    def ens(name: str, members: dict[str, np.ndarray], weights: list[float] | None = None):
        w = np.ones(len(members)) / len(members) if weights is None else np.asarray(weights, float)
        p = sum(wi * m for wi, m in zip(w, members.values()))
        auc = roc_auc(y, p)
        best = max(members, key=lambda k: roc_auc(y, members[k]))
        d = delong_test(y, members[best], p)
        out.setdefault("ensembles", {})[name] = {"auc": auc, "best": best, "best_auc": roc_auc(y, members[best]),
                                                 "diff": d["diff"], "se": d.get("se"), "z": d["z"]}
        print(f"  {name:58s} AUC {auc:.5f}; best member {best} {roc_auc(y, members[best]):.5f}; "
              f"+{d['diff']:.5f} (z {d['z']:.1f})")

    for s in STUDENTS:
        ens(f"check 2e-3 + E032 {s[-2:]}", {"check 2e-3": T2, f"E032 {s[-2:]}": S[s]})
    ens("check 2e-3 + E031's five E028 networks (6 equal weights)", {"check 2e-3": T2, **{f"E028 {r[-2:]}": S[r] for r in E028}})
    ens("check 2e-3 and E031's mean, half and half", {"check 2e-3": T2, "E031": e031})
    ens("check 2e-3 + the three E032 students (4 equal weights)", {"check 2e-3": T2, **{f"E032 {s[-2:]}": S[s] for s in STUDENTS}})
    ens("check 2e-3 and the students' mean, half and half", {"check 2e-3": T2, "E032 mean": np.mean([S[s] for s in STUDENTS], 0)})
    for a, b in itertools.combinations(CHECKS, 2):
        ens(f"checks {a} + {b}", {f"check {a}": S[CHECKS[a]], f"check {b}": S[CHECKS[b]]})
    ens("the three checks", {f"check {k}": S[v] for k, v in CHECKS.items()})
    ens("checks 2e-3 + 4e-3 and E031's mean, equal thirds", {"check 2e-3": T2, "check 4e-3": T4, "E031": e031})
    ens("the three checks, three students and five E028 (11 equal)", {**{f"check {k}": S[v] for k, v in CHECKS.items()},
        **{f"E032 {s[-2:]}": S[s] for s in STUDENTS}, **{f"E028 {r[-2:]}": S[r] for r in E028}})
    ens("TabM + check 2e-3", {"TabM": S[TABM], "check 2e-3": T2})
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())

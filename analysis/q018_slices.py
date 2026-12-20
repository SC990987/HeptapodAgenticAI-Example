"""q018: where the object transformers (E034, E041) gain or fail against E031 and E028's networks, where E041 gains over
E034, where the late decline happens, and how differently the architectures err. Validation rows only.

    OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 nice -n 10 .venv.nosync/bin/python analysis/q018_slices.py [--json OUT]
        [--no-figures]
    .venv.nosync/bin/python analysis/q018_slices.py --figures-from OUT    # redraw the figures from a saved JSON

Written 2026-12-19, after q018 and its CPU readouts; analysis/q015_q016_slices.py (the 10-epoch checks) is the model.
Reads the saved validation scores (float32 probabilities; nothing is written in the run directories; no test score
and no test@ file is read):
  - the kept 1-epoch EMA of each q018 run: eval/val@ema1_best_scores.npz (CPU readout, 2026-12-19);
  - the epoch-40 weights of each q018 run: eval/val_scores.npz (final live weights) and eval/val@ema1_scores.npz (the
    1-epoch EMA at epoch 40), written by training on MPS;
  - E028's five networks at ema1_best (runs/i003-final/1732524321-s4..s8, CPU readouts of 2026-12-17); E031 is their
    mean probability; "E028" in the tables is the mean of the five networks' slice AUCs;
  - E035 (runs/i006-control/92e932d6a4-s1..s3), the rules' control, has no saved ema1_best scores: its kept EMA-1 is
    scored here in memory on the CPU from checkpoints/ema1_best.pt (its stored BatchNorm statistics, re-estimated at
    training for its own weights) and checked against summary.json; the scores are cached in the session scratchpad
    (--cache), never in the run directory. Its epoch-40 scores are eval/val_scores.npz and eval/val@ema1_scores.npz.
No ensemble or mixture that contains a q018 run is scored here (those are E045's candidates, scored only by its
registered readout): every AUC below is a single network's, E031's, or a mean over seeds of single networks' AUCs.

Sections
  0. overall AUC of every model read;
  1. b-tag content (jets with any b-tag, jets at the top b-tag level; among events with two jets at the top level and
     two untagged, the six classes of which slots hold the b-jets: E041's Setup found m_jj to be the untagged pair's
     mass only where jet 1 is a b-jet);
  2. the seven high-level masses in deciles;
  3. kinematics in deciles: jet 1's pT, the scalar sum of the four jets' pT (m_bb's unit, higgs.objformer.PT_UNIT),
     the lepton's pT, the missing energy, |lepton eta|;
  4. event geometry from E041's own pair features (higgs.objformer.PairFeatures, unstandardized): the smallest Delta R
     between two jets and between the lepton and a jet (deciles); whether the four jets are in pT order;
     every slice table gives, per model, the slice AUC, and per comparison the mean over seeds of the gain, the lowest
     and highest seed, and the range of the paired DeLong z (labmind.stats.delong_test on the slice's rows) over seeds;
  5. by target: signal efficiency at background efficiencies 0.001-0.5, partial AUC per false-positive band, Brier, BCE,
     calibration (ECE over 20 equal-count bins, logistic slope and intercept on the score's logit);
  6. the late decline by slice: slice AUC at epoch 40 (live weights; the 1-epoch EMA) minus at the kept EMA-1, for E034,
     E041 and E035;
  7. gain patterns across the slices with at least 40,000 rows: correlations between the comparisons' slice gains;
  8. how differently the architectures err: Spearman rank correlations between single networks' scores (E041 seeds,
     E034 seeds, E041 with E034, each with E031 and with E028's networks; E028's and E035's seed pairs as reference),
     and the correlation of the transformers' logit departures from E031 (logit(p) - logit(p_E031)) between seeds;
  9. figures (PNG and PDF) in the E034 and E041 report folders: q018-slice-gains, q018-late-decline-slices,
     q018-rank-correlations.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, rankdata
from sklearn.metrics import roc_curve

from labmind.metrics import roc_auc
from labmind.stats import delong_test

from higgs.data import FEATURE_NAMES, PAPER_RANGES
from higgs.objformer import OBJECTS, PAIRS, PT_UNIT, PairFeatures

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (1, 2, 3)
E034 = [f"e034-objformer/b3446b2f12-s{s}" for s in SEEDS]
E041 = [f"e041-objformer-pairs/da6f2828b5-s{s}" for s in SEEDS]
E035 = [f"i006-control/92e932d6a4-s{s}" for s in SEEDS]
E028 = [f"i003-final/1732524321-s{s}" for s in (4, 5, 6, 7, 8)]
F = {n: i for i, n in enumerate(FEATURE_NAMES)}
MASSES = ["m_jj", "m_jjj", "m_lv", "m_jlv", "m_bb", "m_wbb", "m_wwbb"]
FPRS = [0.001, 0.01, 0.1, 0.3, 0.5]
BANDS = [(0.0, 0.01), (0.01, 0.1), (0.1, 0.3), (0.3, 1.0)]
MIN_ROWS_PATTERN = 40_000
FIG_DIRS = [ROOT / "reports/E034-transformer-over-the-six-objects-with-th/figures",
            ROOT / "reports/E041-object-transformer-with-part-pair-featur/figures"]
DEFAULT_CACHE = Path("/private/tmp/claude-501/s/086045295082/scratchpad/q018_e035_ema1_best_val_scores.npz")


def load_val() -> tuple[np.ndarray, np.ndarray]:
    a, b = PAPER_RANGES["val"]
    X = np.load(ROOT / "data/processed/X.npy", mmap_mode="r")
    y = np.load(ROOT / "data/processed/y.npy", mmap_mode="r")
    return np.array(X[a:b], dtype=np.float32), np.asarray(y[a:b]).astype(np.uint8)


def scores(run: str, y: np.ndarray, name: str = "val@ema1_best_scores.npz") -> np.ndarray:
    assert "test" not in name
    z = np.load(ROOT / "runs" / run / "eval" / name)
    assert np.array_equal(z["y"].astype(np.uint8), y), (run, name)
    return z["score"].astype(np.float64)


def e035_kept(X: np.ndarray, y: np.ndarray, cache: Path) -> dict[str, np.ndarray]:
    """E035's kept EMA-1 scores on the validation rows, CPU, eval mode, the checkpoint's stored statistics."""
    if cache.is_file():
        z = np.load(cache)
        return {r: z[r.replace("/", "__")].astype(np.float64) for r in E035}
    import torch

    from labmind.config import load_yaml

    from higgs.model import build_model

    torch.set_num_threads(3)
    out = {}
    for r in E035:
        d = ROOT / "runs" / r
        m = build_model(28, load_yaml(d / "config.yaml")["model"])
        m.load_state_dict(torch.load(d / "checkpoints/ema1_best.pt", map_location="cpu", weights_only=True)["model"])
        m.eval()
        with torch.no_grad():
            Xt = torch.from_numpy(X)
            p = np.concatenate([torch.sigmoid(m(Xt[i:i + 65536])).double().numpy().reshape(-1)
                                for i in range(0, len(X), 65536)])
        auc = roc_auc(y, p)
        ref = json.loads((d / "summary.json").read_text())["ema"]["best"]["ema1"]["auc"]
        print(f"  E035 {r}: kept EMA-1 scored on the CPU {auc:.6f}, summary.json {ref:.6f} ({auc - ref:+.1e})")
        assert abs(auc - ref) < 1e-5, r
        out[r] = p
    np.savez_compressed(cache, **{r.replace("/", "__"): v.astype(np.float32) for r, v in out.items()})
    return {r: np.load(cache)[r.replace("/", "__")].astype(np.float64) for r in E035}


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
    return {"intercept": float(w[0]), "slope": float(w[1]), "ece": float(ece), "mean_p": float(p.mean())}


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
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--figures-from", type=Path, help="redraw the figures from a JSON this script wrote, and stop")
    ap.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    args = ap.parse_args()
    if args.figures_from:
        out = json.loads(args.figures_from.read_text())
        figures(out, out["rank_corr"]["keys"], np.array(out["rank_corr"]["matrix"]))
        return 0
    X, y = load_val()
    S = {r: scores(r, y) for r in E034 + E041 + E028}
    S.update(e035_kept(X, y, args.cache))
    END = {r: {"live40": scores(r, y, "val_scores.npz"), "ema1_40": scores(r, y, "val@ema1_scores.npz")}
           for r in E034 + E041 + E035}
    e031 = np.mean([S[r] for r in E028], 0)
    out: dict = {"slices": {}, "decline": {}}
    yf = y.astype(np.float64)

    print("== 0. overall validation AUC (kept 1-epoch EMA; single networks and E031)")
    for name, runs in (("E034", E034), ("E041", E041), ("E035", E035), ("E028", E028)):
        a = [roc_auc(y, S[r]) for r in runs]
        print(f"  {name}: " + ", ".join(f"{r.split('-')[-1]} {v:.6f}" for r, v in zip(runs, a)) + f"; mean {np.mean(a):.6f}")
    print(f"  E031 (mean probability of E028's five): {roc_auc(y, e031):.6f}")
    for name, runs in (("E034", E034), ("E041", E041), ("E035", E035)):
        for k, lab in (("live40", "live weights at epoch 40"), ("ema1_40", "1-epoch EMA at epoch 40")):
            a = [roc_auc(y, END[r][k]) for r in runs]
            print(f"  {name} {lab}: " + ", ".join(f"{v:.6f}" for v in a) + f"; mean {np.mean(a):.6f}")

    # ------------------------------------------------------------------ slice tables
    def table(title: str, groups: dict[str, np.ndarray]):
        print(f"\n  {title}")
        print(f"  {'slice':24s} {'rows':>7s} {'sig':>5s} | {'E028':>7s} {'E031':>7s} {'E035':>7s} {'E034':>7s} "
              f"{'E041':>7s} | {'E034-E031':>9s} [lo, hi] (z) | {'E041-E031':>9s} [lo, hi] (z) | "
              f"{'E041-E034':>9s} [lo, hi] (z, paired by seed) | {'E031-E028':>9s}")
        res = {}
        for name, mask in groups.items():
            yy = y[mask]
            if mask.sum() < 1000 or yy.min() == yy.max():
                print(f"  {name:24s} {int(mask.sum()):7d} rows: skipped")
                continue
            a028 = [roc_auc(yy, S[r][mask]) for r in E028]
            a031 = roc_auc(yy, e031[mask])
            a035 = [roc_auc(yy, S[r][mask]) for r in E035]
            a34 = [roc_auc(yy, S[r][mask]) for r in E034]
            a41 = [roc_auc(yy, S[r][mask]) for r in E041]
            z34 = [delong_test(yy, e031[mask], S[r][mask])["z"] for r in E034]
            z41 = [delong_test(yy, e031[mask], S[r][mask])["z"] for r in E041]
            zp = [delong_test(yy, S[a][mask], S[b][mask])["z"] for a, b in zip(E034, E041)]
            g34 = [v - a031 for v in a34]
            g41 = [v - a031 for v in a41]
            gp = [b - a for a, b in zip(a34, a41)]
            res[name] = {"n": int(mask.sum()), "signal": float(yy.mean()), "e028": float(np.mean(a028)), "e031": a031,
                         "e035": float(np.mean(a035)), "e034": a34, "e041": a41, "g34": g34, "g41": g41, "g41_34": gp,
                         "z34": z34, "z41": z41, "z41_34": zp, "e031_minus_e028": a031 - float(np.mean(a028)),
                         "e035_runs": a035, "e028_runs": a028}
            print(f"  {name:24s} {mask.sum():7d} {yy.mean():5.3f} | {np.mean(a028):.5f} {a031:.5f} {np.mean(a035):.5f} "
                  f"{np.mean(a34):.5f} {np.mean(a41):.5f} | {np.mean(g34):+9.5f} [{min(g34):+.5f}, {max(g34):+.5f}] "
                  f"({min(z34):5.1f}..{max(z34):5.1f}) | {np.mean(g41):+9.5f} [{min(g41):+.5f}, {max(g41):+.5f}] "
                  f"({min(z41):5.1f}..{max(z41):5.1f}) | {np.mean(gp):+9.5f} [{min(gp):+.5f}, {max(gp):+.5f}] "
                  f"({min(zp):5.1f}..{max(zp):5.1f}) | {a031 - np.mean(a028):+9.5f}")
        out["slices"][title] = res
        return res

    print("\n== 1. b-tag content")
    lv = np.zeros((len(X), 4), int)
    for j in range(4):
        col = X[:, F[f"jet{j + 1}_btag"]]
        mid = np.unique(col)[1]
        lv[:, j] = np.where(col <= 0.5 * mid, 0, np.where(col <= 1.5 * mid, 1, 2))
    n_any, n_top = (lv > 0).sum(1), (lv == 2).sum(1)
    table("jets with any b-tag", {f"{k} b-tagged": n_any == k for k in range(5)})
    table("jets at the top b-tag level", {f"{k} at top level": n_top == k for k in range(5)})
    # E041's Setup (eta-scale check): in events with two jets at the top b-tag level and the other two untagged, m_bb is
    # the tagged pair's mass in all six classes, and m_jj is the untagged pair's mass only where jet 1 is a b-jet
    clean = (n_top == 2) & (n_any == 2)
    table("b-pair class (two top-level b-tags, two untagged jets)",
          {f"b-jets {a + 1}{b + 1}" + (" (m_jj = untagged)" if a == 0 else ""): clean & (lv[:, a] == 2) & (lv[:, b] == 2)
           for a, b in itertools.combinations(range(4), 2)})

    print("\n== 2. high-level masses (deciles over validation; d0 lowest)")
    for mname in MASSES:
        idx = deciles(X[:, F[mname]])
        table(f"{mname} deciles", {f"{mname} d{d}": idx == d for d in range(10)})

    print("\n== 3. kinematics (deciles)")
    ht = sum(X[:, F[f"jet{j}_pt"]] * PT_UNIT[f"jet{j}_pt"] for j in range(1, 5))
    for name, v in (("jet1_pt", X[:, F["jet1_pt"]]), ("sum of jet pT", ht), ("lepton_pt", X[:, F["lepton_pt"]]),
                    ("missing energy", X[:, F["missing_energy_magnitude"]]), ("|lepton eta|", np.abs(X[:, F["lepton_eta"]]))):
        idx = deciles(v)
        table(f"{name} deciles", {f"{name[:14]} d{d}": idx == d for d in range(10)})

    print("\n== 4. event geometry (E041's pair features, unstandardized: Delta R in the module's units)")
    import torch

    with torch.no_grad():
        pf = PairFeatures(standardize=False)(torch.from_numpy(X)).double().numpy()  # (n, 15, 4): ln dR, ln kT, ln z, ln m2
    dr = np.exp(pf[:, :, 0])
    jets = [i for i, o in enumerate(OBJECTS) if o.startswith("jet")]
    lep = OBJECTS.index("lepton")
    jj = [p for p, (a, b) in enumerate(PAIRS) if a in jets and b in jets]
    lj = [p for p, (a, b) in enumerate(PAIRS) if lep in (a, b) and (a in jets or b in jets)]
    min_jj, min_lj = dr[:, jj].min(1), dr[:, lj].min(1)
    print(f"  pairs: {len(jj)} jet-jet, {len(lj)} lepton-jet; smallest jet-jet Delta R median {np.median(min_jj):.3f}, "
          f"lepton-jet {np.median(min_lj):.3f}")
    for name, v in (("min dR(jet, jet)", min_jj), ("min dR(lep, jet)", min_lj)):
        idx = deciles(v)
        table(f"{name} deciles", {f"{name[:16]} d{d}": idx == d for d in range(10)})
    pts = np.stack([X[:, F[f"jet{j}_pt"]] * PT_UNIT[f"jet{j}_pt"] for j in range(1, 5)], 1)
    ordered = np.all(np.diff(pts, axis=1) <= 0, axis=1)
    lead = np.argmax(pts, 1)
    print(f"  jets in pT order (common unit): {ordered.mean():.4f} of events")
    table("jet pT order", {"jets in pT order": ordered, "jets not in pT order": ~ordered})
    table("slot of the leading jet", {f"leading jet in slot {k + 1}": lead == k for k in range(4)})

    # ------------------------------------------------------------------ 5. by target
    print("\n== 5. by target: signal efficiency at background efficiency " + ", ".join(str(f) for f in FPRS)
          + " | partial AUC per FPR band " + ", ".join(f"[{a}, {b}]" for a, b in BANDS) + " | Brier | BCE | ECE, slope, "
          "intercept | share p > 0.9, p < 0.1")
    models = {**{f"E034 {r[-2:]}": S[r] for r in E034}, **{f"E041 {r[-2:]}": S[r] for r in E041},
              "E031": e031, **{f"E028 {r[-2:]}": S[r] for r in E028}, **{f"E035 {r[-2:]}": S[r] for r in E035}}
    for name, p in models.items():
        t = tpr_at(y, p, FPRS)
        bands = [band_auc(y, p, a, b) for a, b in BANDS]
        bce = float(np.mean(-(yf * np.log(np.clip(p, 1e-7, 1)) + (1 - yf) * np.log(np.clip(1 - p, 1e-7, 1)))))
        c = calib(yf, p)
        out.setdefault("scores", {})[name] = {"tpr": t.tolist(), "bands": bands, "bce": bce,
                                              "brier": float(np.mean((p - yf) ** 2)), **c}
        print(f"  {name:8s} " + " ".join(f"{v:.4f}" for v in t) + " | " + " ".join(f"{v:.5f}" for v in bands)
              + f" | {np.mean((p - yf) ** 2):.5f} | {bce:.5f} | {c['ece']:.4f} {c['slope']:.3f} {c['intercept']:+.3f} | "
              f"{np.mean(p > 0.9):.4f} {np.mean(p < 0.1):.4f}")
    t031 = tpr_at(y, e031, FPRS)
    for g, runs in (("E034", E034), ("E041", E041)):
        d = np.mean([tpr_at(y, S[r], FPRS) - t031 for r in runs], 0)
        print(f"  {g} minus E031, signal efficiency (mean over seeds): " + " ".join(f"{v:+.4f}" for v in d))
    d = np.mean([tpr_at(y, S[b], FPRS) - tpr_at(y, S[a], FPRS) for a, b in zip(E034, E041)], 0)
    print("  E041 minus E034, signal efficiency (mean of the seed pairs): " + " ".join(f"{v:+.4f}" for v in d))
    print("  score histograms by class (share of each class in 10 bins of width 0.1):")
    for name in ("E034 s1", "E041 s1", "E031", "E028 s6", "E035 s1"):
        p = models[name]
        hs = np.histogram(p[y == 1], bins=10, range=(0, 1))[0] / (y == 1).sum()
        hb = np.histogram(p[y == 0], bins=10, range=(0, 1))[0] / (y == 0).sum()
        print(f"    {name:8s} signal " + " ".join(f"{v:.3f}" for v in hs) + " | background " + " ".join(f"{v:.3f}" for v in hb))

    # ------------------------------------------------------------------ 6. late decline by slice
    print("\n== 6. the late decline by slice: slice AUC at epoch 40 minus at the kept EMA-1 (mean over seeds; "
          "live = live weights at 40, ema = 1-epoch EMA at 40)")
    dec_groups = {"all rows": np.ones(len(y), bool)}
    dec_groups.update({f"{k} at top level": n_top == k for k in range(3)})
    for mname in ("m_bb", "m_wwbb", "m_jjj"):
        idx = deciles(X[:, F[mname]])
        dec_groups.update({f"{mname} d{d}": idx == d for d in range(10)})
    idx = deciles(ht)
    dec_groups.update({f"sum jet pT d{d}": idx == d for d in range(10)})
    print(f"  {'slice':22s} {'rows':>7s} | {'E034 live':>9s} {'E034 ema':>9s} | {'E041 live':>9s} {'E041 ema':>9s} | "
          f"{'E035 live':>9s} {'E035 ema':>9s}")
    for name, mask in dec_groups.items():
        yy = y[mask]
        row = {}
        for g, runs in (("E034", E034), ("E041", E041), ("E035", E035)):
            k0 = [roc_auc(yy, S[r][mask]) for r in runs]
            row[g] = {k: [roc_auc(yy, END[r][k][mask]) - a for r, a in zip(runs, k0)] for k in ("live40", "ema1_40")}
        out["decline"][name] = {"n": int(mask.sum()), **row}
        print(f"  {name:22s} {mask.sum():7d} | " + " | ".join(
            f"{np.mean(row[g]['live40']):+9.5f} {np.mean(row[g]['ema1_40']):+9.5f}" for g in ("E034", "E041", "E035")))

    # ------------------------------------------------------------------ 7. gain patterns
    print(f"\n== 7. gain patterns across the slices with at least {MIN_ROWS_PATTERN:,} rows (Pearson r)")
    flat = [(t, n, r) for t, res in out["slices"].items() for n, r in res.items() if r["n"] >= MIN_ROWS_PATTERN]
    v = {k: np.array([f(r) for _, _, r in flat]) for k, f in (
        ("E034-E031", lambda r: np.mean(r["g34"])), ("E041-E031", lambda r: np.mean(r["g41"])),
        ("E041-E034", lambda r: np.mean(r["g41_34"])), ("E031-E028", lambda r: r["e031_minus_e028"]),
        ("E034-E028", lambda r: np.mean(r["e034"]) - r["e028"]), ("E035-E028", lambda r: r["e035"] - r["e028"]))}
    print(f"  {len(flat)} slices")
    pat = {}
    for a, b in (("E034-E031", "E031-E028"), ("E041-E031", "E031-E028"), ("E041-E034", "E034-E031"),
                 ("E041-E034", "E031-E028"), ("E041-E034", "E034-E028"), ("E034-E028", "E031-E028")):
        r = pearsonr(v[a], v[b])
        pat[f"{a} vs {b}"] = float(r.statistic)
        print(f"  {a} against {b}: r {r.statistic:+.2f}")
    for k in ("E034-E031", "E041-E031", "E041-E034"):
        neg = [(t, n) for (t, n, _), x in zip(flat, v[k]) if x < 0]
        print(f"  {k}: positive in {int((v[k] > 0).sum())} of {len(flat)} slices; range {v[k].min():+.5f} to "
              f"{v[k].max():+.5f}; negative in: {', '.join(n for _, n in neg) or 'none'}")
    seedwise = [n for t, n, r in flat if min(r["g41_34"]) <= 0]
    print(f"  slices where E041 - E034 is not positive in every seed pair: {', '.join(seedwise) or 'none'}")
    out["patterns"] = pat

    # ------------------------------------------------------------------ 8. how differently the architectures err
    print("\n== 8. Spearman rank correlations between single networks' validation scores (kept EMA-1)")
    names = {**{f"E034 {r[-2:]}": r for r in E034}, **{f"E041 {r[-2:]}": r for r in E041},
             **{f"E028 {r[-2:]}": r for r in E028}, **{f"E035 {r[-2:]}": r for r in E035}}
    ranks = {k: rankdata(S[r]) for k, r in names.items()}  # average ranks for ties: Pearson of ranks = Spearman
    ranks["E031"] = rankdata(e031)
    keys = list(names) + ["E031"]
    M = np.corrcoef(np.stack([ranks[k] for k in keys]))
    out["rank_corr"] = {"keys": keys, "matrix": M.tolist()}

    def rc(a, b):
        return M[keys.index(a), keys.index(b)]

    def summ(label, pairs):
        vals = [rc(a, b) for a, b in pairs]
        print(f"  {label:44s} {np.mean(vals):.4f} (range {min(vals):.4f}-{max(vals):.4f}, {len(vals)} pairs)")
        out.setdefault("rank_corr_summary", {})[label] = [float(np.mean(vals)), float(min(vals)), float(max(vals))]

    t34, t41 = [f"E034 {r[-2:]}" for r in E034], [f"E041 {r[-2:]}" for r in E041]
    m28, m35 = [f"E028 {r[-2:]}" for r in E028], [f"E035 {r[-2:]}" for r in E035]
    summ("E041 seed pairs", list(itertools.combinations(t41, 2)))
    summ("E034 seed pairs", list(itertools.combinations(t34, 2)))
    summ("E041 with E034, same seed", list(zip(t41, t34)))
    summ("E041 with E034, different seeds", [(a, b) for a in t41 for b in t34 if a[-2:] != b[-2:]])
    summ("E041 with E031", [(a, "E031") for a in t41])
    summ("E034 with E031", [(a, "E031") for a in t34])
    summ("E041 with single E028 networks", [(a, b) for a in t41 for b in m28])
    summ("E034 with single E028 networks", [(a, b) for a in t34 for b in m28])
    summ("E028 seed pairs (reference)", list(itertools.combinations(m28, 2)))
    summ("E028 networks with E031 (reference)", [(a, "E031") for a in m28])
    summ("E035 seed pairs (reference)", list(itertools.combinations(m35, 2)))
    summ("E035 with single E028 networks (reference)", [(a, b) for a in m35 for b in m28])
    summ("E041 with E035", [(a, b) for a in t41 for b in m35])
    summ("E034 with E035", [(a, b) for a in t34 for b in m35])

    print("\n  departures from E031 on the logit scale, d = logit(p) - logit(p_E031): Pearson r between networks' d")
    L031 = logit(e031)
    D = {k: logit(S[r]) - L031 for k, r in names.items()}

    def dsumm(label, pairs):
        vals = [float(np.corrcoef(D[a], D[b])[0, 1]) for a, b in pairs]
        print(f"  {label:44s} {np.mean(vals):+.4f} (range {min(vals):+.4f} to {max(vals):+.4f})")
        out.setdefault("departure_corr", {})[label] = [float(np.mean(vals)), float(min(vals)), float(max(vals))]

    dsumm("E041 seed pairs", list(itertools.combinations(t41, 2)))
    dsumm("E034 seed pairs", list(itertools.combinations(t34, 2)))
    dsumm("E041 with E034, same seed", list(zip(t41, t34)))
    dsumm("E041 with E034, different seeds", [(a, b) for a in t41 for b in t34 if a[-2:] != b[-2:]])
    dsumm("E028 seed pairs (reference)", list(itertools.combinations(m28, 2)))
    dsumm("E035 seed pairs (reference)", list(itertools.combinations(m35, 2)))
    print("  SD of d (logit units): " + ", ".join(f"{k} {D[k].std():.3f}" for k in t34 + t41 + m28[:2] + m35[:1]))

    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1, default=float))
    if not args.no_figures:
        figures(out, keys, M)
    return 0


def figures(out: dict, keys: list[str], M: np.ndarray) -> None:
    from labmind import plots

    for d in FIG_DIRS:
        d.mkdir(parents=True, exist_ok=True)
    c34, c41, c31 = plots.PALETTE[0], plots.PALETTE[1], plots.BASELINE_COLOR
    panels = [(f"{m} deciles", m) for m in MASSES] + [
        ("jet1_pt deciles", "jet 1 pT"), ("sum of jet pT deciles", "sum of jet pT"), ("lepton_pt deciles", "lepton pT"),
        ("missing energy deciles", "missing energy"), ("min dR(jet, jet) deciles", "smallest Delta R(jet, jet)"),
        ("min dR(lep, jet) deciles", "smallest Delta R(lepton, jet)")]
    with plots.style() as Figure:
        fig = Figure(figsize=(12.0, 11.0), layout="constrained")
        axs = fig.subplots(4, 4, sharey=True)
        for ax, (key, title) in zip(axs.flat, panels):
            res = out["slices"][key]
            xs = np.arange(len(res))
            g34 = np.array([r["g34"] for r in res.values()])
            g41 = np.array([r["g41"] for r in res.values()])
            ens = np.array([r["e031_minus_e028"] for r in res.values()])
            for g, c, lab in ((g34, c34, "E034 minus E031"), (g41, c41, "E041 minus E031")):
                ax.fill_between(xs, g.min(1), g.max(1), color=c, alpha=0.2, lw=0)
                ax.plot(xs, g.mean(1), color=c, lw=1.6, marker="o", ms=3, label=lab)
            ax.plot(xs, ens, color=c31, lw=1.2, ls="--", marker="s", ms=2.5, label="E031 minus one E028 network (mean)")
            ax.axhline(0, color=plots.BASELINE_COLOR, lw=0.8, ls=":")
            ax.set_title(title, fontsize=9)
            ax.set_xticks(xs)
            ax.set_xticklabels([str(i) for i in xs], fontsize=7)
            ax.set_xlabel("decile (0 lowest)", fontsize=8)
        bt = out["slices"]["jets at the top b-tag level"]
        btany = out["slices"]["jets with any b-tag"]
        for ax, res, title in ((axs.flat[13], bt, "jets at the top b-tag level"), (axs.flat[14], btany,
                                                                                    "jets with any b-tag")):
            xs = np.arange(len(res))
            g34 = np.array([r["g34"] for r in res.values()])
            g41 = np.array([r["g41"] for r in res.values()])
            ens = np.array([r["e031_minus_e028"] for r in res.values()])
            for g, c in ((g34, c34), (g41, c41)):
                ax.errorbar(xs, g.mean(1), yerr=[g.mean(1) - g.min(1), g.max(1) - g.mean(1)], color=c, marker="o",
                            ms=4, lw=0, elinewidth=1.2, capsize=2)
            ax.plot(xs, ens, color=c31, lw=0, marker="s", ms=4)
            ax.axhline(0, color=plots.BASELINE_COLOR, lw=0.8, ls=":")
            ax.set_xlim(-0.5, len(res) - 0.5)
            ax.set_xticks(xs)
            ax.set_xticklabels([k.split()[0] for k in res], fontsize=8)
            ax.set_xlabel("number of jets", fontsize=8)
            ax.set_title(title, fontsize=9)
        order = out["slices"]["jet pT order"]
        ax = axs.flat[15]
        xs = np.arange(len(order))
        g34 = np.array([r["g34"] for r in order.values()])
        g41 = np.array([r["g41"] for r in order.values()])
        ens = np.array([r["e031_minus_e028"] for r in order.values()])
        for g, c in ((g34, c34), (g41, c41)):
            ax.errorbar(xs, g.mean(1), yerr=[g.mean(1) - g.min(1), g.max(1) - g.mean(1)], color=c, marker="o", ms=4,
                        lw=0, elinewidth=1.2, capsize=2)
        ax.plot(xs, ens, color=c31, lw=0, marker="s", ms=4)
        ax.axhline(0, color=plots.BASELINE_COLOR, lw=0.8, ls=":")
        ax.set_xlim(-0.6, 1.6)
        ax.set_xticks(xs)
        ax.set_xticklabels(["in pT order", "not in order"], fontsize=8)
        ax.set_title("jets in pT order", fontsize=9)
        for ax in axs[:, 0]:
            ax.set_ylabel("slice val AUC difference", fontsize=8)
        axs.flat[2].legend(loc="upper left", fontsize=7)  # m_lv: its lines stay below 0.009
        fig.suptitle("Validation AUC gain per slice over E031 (five E028 MLPs); line: mean of three seeds, band or bar: "
                     "lowest to highest seed", fontsize=10)
        for d in FIG_DIRS:
            plots.save(fig, str(d / "q018-slice-gains"))

    # late decline
    dec = out["decline"]
    names = [n for n in dec if n != "all rows"]
    with plots.style() as Figure:
        fig = Figure(figsize=(11.0, 6.4), layout="constrained")
        axs = fig.subplots(2, 1, sharex=True)
        xs = np.arange(len(names) + 1)
        labs = ["all rows"] + names
        for ax, groups, title in ((axs[0], (("E034", c34, -0.15), ("E041", c41, 0.15)), "(a) the transformers"),
                                  (axs[1], (("E035", c31, 0.0),), "(b) the MLP control E035 (a scale ten times larger)")):
            for g, c, off in groups:
                v = np.array([np.mean(dec[n][g]["live40"]) for n in labs])
                ax.plot(xs + off, v, lw=0, marker="o", ms=3.5, color=c, label=f"{g}: live weights at epoch 40")
                v = np.array([np.mean(dec[n][g]["ema1_40"]) for n in labs])
                ax.plot(xs + off, v, lw=0, marker="x", ms=3.5, color=c, label=f"{g}: 1-epoch EMA at epoch 40")
            ax.axhline(0, color=plots.BASELINE_COLOR, lw=0.8, ls=":")
            ax.set_title(title, fontsize=9, loc="left")
            ax.set_ylabel("slice val AUC, epoch 40\nminus kept EMA-1", fontsize=8)
            ax.legend(loc="lower right", fontsize=7, ncol=2)
        axs[1].set_xticks(xs)
        axs[1].set_xticklabels(labs, rotation=90, fontsize=6.5)
        fig.suptitle("Late decline per slice, from the kept 1-epoch EMA to epoch 40 (mean of three seeds)", fontsize=10)
        for d in FIG_DIRS:
            plots.save(fig, str(d / "q018-late-decline-slices"))

    # rank correlations
    with plots.style() as Figure:
        fig = Figure(figsize=(7.4, 6.4), layout="constrained")
        ax = fig.subplots(1, 1)
        im = ax.imshow(M, cmap="Blues", vmin=0.95, vmax=1.0)
        ax.grid(False)  # the style's grid would run through the cells and their numbers
        groups = [k.split()[0] for k in keys]
        for b in [i + 0.5 for i in range(len(keys) - 1) if groups[i] != groups[i + 1]]:
            ax.axhline(b, color="white", lw=1.6)
            ax.axvline(b, color="white", lw=1.6)
        ax.set_xticks(range(len(keys)))
        ax.set_yticks(range(len(keys)))
        ax.set_xticklabels(keys, rotation=90, fontsize=7)
        ax.set_yticklabels(keys, fontsize=7)
        for i in range(len(keys)):
            for j in range(len(keys)):
                if i != j:
                    ax.text(j, i, f"{M[i, j]:.3f}"[1:], ha="center", va="center", fontsize=5.2,
                            color="white" if M[i, j] > 0.985 else plots.INK)
        fig.colorbar(im, ax=ax, shrink=0.8, label="Spearman rank correlation of validation scores")
        ax.set_title("Rank correlation between single networks (kept EMA-1) and E031", fontsize=10)
        for d in FIG_DIRS:
            plots.save(fig, str(d / "q018-rank-correlations"))
    print("\n== 9. figures: q018-slice-gains, q018-late-decline-slices, q018-rank-correlations (PNG and PDF) in "
          + ", ".join(str(d.relative_to(ROOT)) for d in FIG_DIRS))


if __name__ == "__main__":
    sys.exit(main())

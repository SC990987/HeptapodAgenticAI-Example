"""q006 (E006-E010): where the modern MLPs fail against the DN, and where the late decline happens (validation only).

    python analysis/q006_val_slices.py [--json OUT] [--threads 3] [--device cpu]

Scores are read from the run directories (nothing is written there; the test split is never read):
  - modern arms, final weights: eval/val_scores.npz (MPS, written at the end of training, the registered metric);
  - modern arms, peak weights: eval/val@best_scores.npz (python -m higgs.evaluate --split val --checkpoint best
    --device cpu, 2026-12-13; the epoch with the highest val AUC, chosen on validation, so optimistic: diagnosis only);
  - the DN: E003's five seeds at the 2014-rule stop (runs/baldi2014-dn-all-published/21642f2c1e-s1..s5).
Logits, for sections 3 and 4: the stored scores are float32 probabilities, and the logit of a score clipped to
[1e-7, 1 - 1e-7] saturates at +-16.12, while the final weights of the modern arms reach |logit| in the hundreds to
thousands. Since 2026-12-14 (q006 rigor review) the logits are therefore recomputed from the checkpoints the scores
came from (checkpoints/last.pt for the final weights and the DN's stop, checkpoints/best.pt for the peak), with
q006_checkpoints.logits_of on the CPU (--threads, default 3, so that q007's GPU queue keeps its performance core);
the script checks that they reproduce the stored scores' AUC. Before that date sections 3 and 4 used the clipped
logits, which overstated the calibration slopes of the final weights (section 3 prints both).
Reports:
  1. overall AUC; paired DeLong of the best modern arm (lr 4e-3) against the DN, seed k against seed k, at the final
     and the peak weights; the peak-to-final drop of every non-collapsed run (paired DeLong on the same rows);
  2. region of the input: AUC within deciles of the 13 continuous inputs and per b-tag multiplicity, for the DN (mean
     of five seeds) and the modern arms (mean of two seeds): the DN's lead per bin, and the decline (peak - final) per
     bin; events in the tails (any continuous input above its 99th percentile on validation) against the rest;
  3. calibration: ECE (20 equal-count bins, from the stored scores) and the calibration slope (logistic fit of the
     label on the checkpoint logit; < 1 = overconfident), with the slope from the clipped stored scores beside it and
     the share of rows beyond the clip;
  4. error overlap with the DN: logit correlation (Pearson on the checkpoint logits, and Spearman, which no monotone
     transform or clip changes), decision disagreement, the share of one model's errors that the other gets right,
     the overlap of the 5% highest-loss events; the score-average ensemble (diagnostic only); the logit correlations
     of every run with the DN and between the two seeds of each arm, at the final and the peak weights.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e001_val_slices import F, ll, load_val, quantile_bins  # noqa: E402
from e002_val_slices import CONTINUOUS, saved_scores  # noqa: E402
from q006_checkpoints import logits_of, model_from  # noqa: E402

from labmind.metrics import roc_auc  # noqa: E402
from labmind.stats import auc_ci, delong_test  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SEEDS = ("s1", "s2")
MODERN = {
    "control": "modern-mlp-adamw/2e42d05b76",
    "lr 1e-3": "modern-mlp-adamw-lr1e-3/f036f28c2c",
    "lr 4e-3": "modern-mlp-adamw-lr4e-3/b3b31322e2",
    "120 epochs": "modern-mlp-adamw-120ep/6f10c8bd25",
    "5x1024": "modern-mlp-adamw-5x1024-lr1e-3/da618b206c",
}
DN = {f"s{k}": ROOT / f"runs/baldi2014-dn-all-published/21642f2c1e-s{k}" for k in range(1, 6)}
DN_PAIR = "s5"  # the DN seed whose val AUC (0.88309) equals the five-seed mean, for pairwise readouts
CLIP = float(np.log((1 - 1e-7) / 1e-7))  # 16.118: the largest |logit()| of a stored score


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def ckpt_logits(run_dir: Path, ck: str, X: np.ndarray, device: str) -> np.ndarray:
    """Validation logits of checkpoints/<ck>.pt (float32 network, float64 result, not clipped)."""
    saved = torch.load(run_dir / "checkpoints" / f"{ck}.pt", map_location="cpu", weights_only=True)
    return logits_of(model_from(run_dir, saved["model"], device), X, device)


def calib_slope(y: np.ndarray, z: np.ndarray, iters: int = 25) -> tuple[float, float]:
    """Logistic regression of y on (1, z) by Newton's method: (intercept, slope)."""
    A = np.stack([np.ones_like(z), z], 1)
    w = np.zeros(2)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(A @ w, -60, 60)))
        g = A.T @ (y - p)
        H = (A * (p * (1 - p))[:, None]).T @ A
        w += np.linalg.solve(H, g)
    p = 1 / (1 + np.exp(-np.clip(A @ w, -60, 60)))
    assert np.abs(A.T @ (y - p)).max() / len(y) < 1e-8, "calibration fit did not converge"
    return float(w[0]), float(w[1])


def corr(a: np.ndarray, b: np.ndarray, ra: np.ndarray, rb: np.ndarray) -> tuple[float, float]:
    """(Pearson of the logits, Spearman = Pearson of their ranks)."""
    return float(np.corrcoef(a, b)[0, 1]), float(np.corrcoef(ra, rb)[0, 1])


def ece(y: np.ndarray, p: np.ndarray, nb: int = 20) -> float:
    idx, _ = quantile_bins(p, nb)
    return float(sum(abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).sum() for b in range(nb)) / len(y))


def bin_auc(y: np.ndarray, s: np.ndarray, m: np.ndarray) -> float:
    return roc_auc(y[m], s[m])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", help="write the numbers to this file")
    ap.add_argument("--threads", type=int, default=3, help="CPU threads (q007 keeps a performance core)")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    out: dict = {}
    X, y = load_val()
    yf = y.astype(float)
    S: dict[str, dict[str, np.ndarray]] = {}
    for lab, g in MODERN.items():
        for s in SEEDS:
            d = ROOT / "runs" / f"{g}-{s}"
            S[f"{lab} {s}"] = {"final": saved_scores(d, "val", y), "peak": saved_scores(d, "val@best", y)}
    for s, d in DN.items():
        S[f"DN {s}"] = {"final": saved_scores(d, "val", y)}
    # checkpoint logits for sections 3-4 (final = last.pt, peak = best.pt; the DN's stop = last.pt), checked against
    # the stored scores they must reproduce (MPS against CPU arithmetic: equal up to rounding)
    Z: dict[str, dict[str, np.ndarray]] = {}
    for lab, g in MODERN.items():
        for s in SEEDS:
            d = ROOT / "runs" / f"{g}-{s}"
            Z[f"{lab} {s}"] = {w: ckpt_logits(d, ck, X, args.device) for w, ck in (("final", "last"), ("peak", "best"))}
    for s, d in DN.items():
        Z[f"DN {s}"] = {"final": ckpt_logits(d, "last", X, args.device)}
    out["checkpoint_logits_check"] = {}
    for k, v in S.items():
        for w, p in v.items():
            c = {"auc_diff": roc_auc(y, Z[k][w]) - roc_auc(y, p), "max_abs_prob_diff": float(np.abs(expit(Z[k][w]) - p).max())}
            assert abs(c["auc_diff"]) < 1e-4, f"{k} {w}: the checkpoint does not reproduce the stored scores"
            out["checkpoint_logits_check"][f"{k} {w}"] = c
    chk = out["checkpoint_logits_check"].values()
    print(f"Checkpoint logits (CPU) against the stored scores, {len(chk)} weight sets: largest |AUC difference| "
          f"{max(abs(c['auc_diff']) for c in chk):.1e}, largest |probability difference| "
          f"{max(c['max_abs_prob_diff'] for c in chk):.1e}\n")
    R = {k: {w: rankdata(z) for w, z in v.items()} for k, v in Z.items()}  # ranks, for Spearman correlations

    # ------------------------------------------------------------ 1. overall
    print("1. Overall val AUC (DeLong 95% CI)")
    for k, v in S.items():
        line = f"  {k}: final {roc_auc(y, v['final']):.5f}"
        if "peak" in v:
            line += f", peak {roc_auc(y, v['peak']):.5f}"
        print(line)
    print("  DN minus lr 4e-3, paired DeLong (DN seed k against lr 4e-3 seed k; DN seeds 1-2 and the mean-AUC seed s5):")
    out["dn_minus_best_modern"] = {}
    for dn_s, m_s in (("s1", "s1"), ("s2", "s2"), (DN_PAIR, "s1"), (DN_PAIR, "s2")):
        for w in ("final", "peak"):
            t = delong_test(y, S[f"lr 4e-3 {m_s}"][w], S[f"DN {dn_s}"]["final"])
            out["dn_minus_best_modern"][f"DN {dn_s} - lr4e-3 {m_s} {w}"] = t
            print(f"    DN {dn_s} - lr 4e-3 {m_s} ({w}): {t['diff']:+.5f} +- {t['se']:.5f} (z {t['z']:.1f})")
    print("  Peak minus final, paired DeLong (the late decline, same rows):")
    out["peak_minus_final"] = {}
    for lab in MODERN:
        for s in SEEDS:
            t = delong_test(y, S[f"{lab} {s}"]["final"], S[f"{lab} {s}"]["peak"])
            out["peak_minus_final"][f"{lab} {s}"] = t
            print(f"    {lab} {s}: {t['diff']:+.5f} +- {t['se']:.5f} (z {t['z']:.1f})")

    # ------------------------------------------------------------ 2. regions of the input
    btag_cols = [F[f"jet{j}_btag"] for j in range(1, 5)]
    slices = {name: quantile_bins(X[:, F[name]])[0] for name in CONTINUOUS}
    slices["n_btag"] = np.minimum((X[:, btag_cols] > 0).sum(axis=1), 3)
    p99 = np.array([np.quantile(X[:, F[n]], 0.99) for n in CONTINUOUS])
    tail = (X[:, [F[n] for n in CONTINUOUS]] > p99).any(axis=1)
    rows = []
    for name, idx in slices.items():
        for b in np.unique(idx):
            m = idx == b
            r = {"var": name, "bin": int(b) + (1 if name != "n_btag" else 0), "n": int(m.sum()),
                 "sig": float(y[m].mean()), "dn": float(np.mean([bin_auc(y, S[f"DN {s}"]["final"], m) for s in DN]))}
            for lab in MODERN:
                r[f"{lab} final"] = float(np.mean([bin_auc(y, S[f"{lab} {s}"]["final"], m) for s in SEEDS]))
                r[f"{lab} peak"] = float(np.mean([bin_auc(y, S[f"{lab} {s}"]["peak"], m) for s in SEEDS]))
            rows.append(r)
    out["bins"] = rows
    dec = [r for r in rows if r["var"] != "n_btag"]
    for w in ("final", "peak"):
        lead = np.array([r["dn"] - r[f"lr 4e-3 {w}"] for r in dec])
        auc_dn = np.array([r["dn"] for r in dec])
        print(f"\n2. DN lead over lr 4e-3 ({w}) within deciles of the 13 continuous inputs: median {np.median(lead):+.4f}, "
              f"range {lead.min():+.4f} to {lead.max():+.4f}; Spearman-like rank correlation of the lead with the DN's "
              f"bin AUC {np.corrcoef(np.argsort(np.argsort(lead)), np.argsort(np.argsort(auc_dn)))[0, 1]:+.2f}")
        top = sorted(dec, key=lambda r: r["dn"] - r[f"lr 4e-3 {w}"], reverse=True)[:6]
        print("   largest leads: " + "; ".join(f"{r['var']} decile {r['bin']} {r['dn'] - r[f'lr 4e-3 {w}']:+.4f} "
                                             f"(DN {r['dn']:.4f})" for r in top))
        low = sorted(dec, key=lambda r: r["dn"] - r[f"lr 4e-3 {w}"])[:4]
        print("   smallest leads: " + "; ".join(f"{r['var']} decile {r['bin']} {r['dn'] - r[f'lr 4e-3 {w}']:+.4f}"
                                              for r in low))
        bt = [r for r in rows if r["var"] == "n_btag"]
        print("   per b-tag multiplicity (0/1/2/3+): DN " + "/".join(f"{r['dn']:.4f}" for r in bt) + f"; lr 4e-3 {w} "
              + "/".join(f"{r[f'lr 4e-3 {w}']:.4f}" for r in bt) + "; lead "
              + "/".join(f"{r['dn'] - r[f'lr 4e-3 {w}']:+.4f}" for r in bt))
        out[f"lead_{w}"] = {"median": float(np.median(lead)), "min": float(lead.min()), "max": float(lead.max())}
    print("\n   selected variables, AUC per decile (DN mean of 5 | lr 4e-3 final mean of 2 | lead):")
    for name in ("m_bb", "m_wwbb", "m_jjj", "lepton_pt", "missing_energy_magnitude", "n_btag"):
        rr = [r for r in rows if r["var"] == name]
        print(f"   {name}: " + " ".join(f"{r['bin']}:{r['dn']:.3f}|{r['lr 4e-3 final']:.3f}|{r['dn'] - r['lr 4e-3 final']:+.3f}"
                                      for r in rr))

    print("\n   The late decline (peak - final AUC, mean of two seeds) by region:")
    for lab in ("control", "lr 1e-3", "120 epochs", "5x1024", "lr 4e-3"):
        d = np.array([r[f"{lab} peak"] - r[f"{lab} final"] for r in dec])
        ov = float(np.mean([roc_auc(y, S[f"{lab} {s}"]["peak"]) - roc_auc(y, S[f"{lab} {s}"]["final"]) for s in SEEDS]))
        ext = np.array([r[f"{lab} peak"] - r[f"{lab} final"] for r in dec if r["bin"] in (1, 10)])
        mid = np.array([r[f"{lab} peak"] - r[f"{lab} final"] for r in dec if r["bin"] in (5, 6)])
        tails = []
        for s in SEEDS:
            pk, fi = S[f"{lab} {s}"]["peak"], S[f"{lab} {s}"]["final"]
            tails.append((bin_auc(y, pk, tail) - bin_auc(y, fi, tail), bin_auc(y, pk, ~tail) - bin_auc(y, fi, ~tail),
                          float((ll(yf, fi) - ll(yf, pk))[tail].mean()), float((ll(yf, fi) - ll(yf, pk))[~tail].mean())))
        tm = np.mean(tails, axis=0)
        print(f"   {lab}: overall {ov:+.4f}; within deciles median {np.median(d):+.4f} (range {d.min():+.4f} to "
              f"{d.max():+.4f}); outer deciles (1, 10) mean {ext.mean():+.4f} vs middle (5, 6) {mid.mean():+.4f}; tail "
              f"events ({tail.mean():.1%} of rows) {tm[0]:+.4f} vs the rest {tm[1]:+.4f}; BCE rise per event: tail "
              f"{tm[2]:+.4f}, rest {tm[3]:+.4f}")
        out.setdefault("decline_by_region", {})[lab] = {"overall": ov, "median_in_deciles": float(np.median(d)),
                                                      "min": float(d.min()), "max": float(d.max()),
                                                      "outer": float(ext.mean()), "middle": float(mid.mean()),
                                                      "tail_auc_drop": float(tm[0]), "rest_auc_drop": float(tm[1]),
                                                      "tail_bce_rise": float(tm[2]), "rest_bce_rise": float(tm[3]),
                                                      "tail_share": float(tail.mean())}

    # ------------------------------------------------------------ 3. calibration
    print("\n3. Calibration on validation: ECE (20 equal-count bins, stored scores); calibration slope b in logit P(y=1) "
          "= a + b z, z the checkpoint logit (in brackets: the slope from the stored scores' logits, clipped at "
          f"+-{CLIP:.2f}, and the share of rows with |z| beyond that clip)")
    out["calibration"] = {}
    for k, v in S.items():
        for w, p in v.items():
            a, b = calib_slope(yf, Z[k][w])
            _, b_clip = calib_slope(yf, logit(p))
            e = ece(yf, p)
            out["calibration"][f"{k} {w}"] = {"ece": e, "intercept": a, "slope": b, "slope_clipped_scores": b_clip,
                                              "share_beyond_clip": float((np.abs(Z[k][w]) > CLIP).mean())}
    for k in [f"{lab} {s}" for lab in MODERN for s in SEEDS] + [f"DN {s}" for s in DN]:
        c = out["calibration"]
        line = (f"  {k}: final ECE {c[f'{k} final']['ece']:.4f}, slope {c[f'{k} final']['slope']:.3f} "
                f"({c[f'{k} final']['slope_clipped_scores']:.3f}; {c[f'{k} final']['share_beyond_clip']:.2%})")
        if f"{k} peak" in c:
            line += (f" | peak ECE {c[f'{k} peak']['ece']:.4f}, slope {c[f'{k} peak']['slope']:.3f} "
                     f"({c[f'{k} peak']['slope_clipped_scores']:.3f}; {c[f'{k} peak']['share_beyond_clip']:.2%})")
        print(line)

    # ------------------------------------------------------------ 4. error overlap and ensembles
    print(f"\n4. Error overlap with the DN (seed {DN_PAIR}, val AUC equal to the five-seed mean) and ensembles")
    dn = S[f"DN {DN_PAIR}"]["final"]
    dz, dr = Z[f"DN {DN_PAIR}"]["final"], R[f"DN {DN_PAIR}"]["final"]
    yb = y.astype(bool)

    def hi(p: np.ndarray) -> np.ndarray:
        """The 5% highest-loss events; the stored scores' clip caps the loss at 16.1, far above this cut."""
        L = ll(yf, p)
        q = np.quantile(L, 0.95)
        assert q < CLIP - 1, "the 95th percentile of the loss reaches the clip of the stored scores"
        return L >= q

    out["overlap"] = {}
    pairs = [(f"lr 4e-3 {s}", w) for s in SEEDS for w in ("final", "peak")] + [("control s1", "final"),
                                                                              ("5x1024 s1", "final")]
    for k, w in pairs:
        p = S[k][w]
        e_m, e_d = (p > 0.5) != yb, (dn > 0.5) != yb
        pear, spear = corr(Z[k][w], dz, R[k][w], dr)
        r = {"logit_corr": pear, "rank_corr": spear,
             "disagree": float(((p > 0.5) != (dn > 0.5)).mean()),
             "err_modern": float(e_m.mean()), "err_dn": float(e_d.mean()),
             "both": float((e_m & e_d).mean()), "if_independent": float(e_m.mean() * e_d.mean()),
             "modern_err_dn_right": float((e_m & ~e_d).sum() / e_m.sum()),
             "dn_err_modern_right": float((e_d & ~e_m).sum() / e_d.sum()),
             "hi_loss_overlap": float((hi(p) & hi(dn)).sum() / hi(dn).sum())}
        pe = (p + dn) / 2
        t = delong_test(y, dn, pe)
        r["ensemble_auc"], r["ensemble_minus_dn"], r["ensemble_minus_dn_se"] = roc_auc(y, pe), t["diff"], t["se"]
        out["overlap"][f"{k} {w}"] = r
        print(f"  {k} ({w}) vs DN {DN_PAIR}: logit Pearson {r['logit_corr']:.4f} (Spearman {r['rank_corr']:.4f}); "
              f"decisions differ on {r['disagree']:.4f}; "
              f"errors modern {r['err_modern']:.4f} / DN {r['err_dn']:.4f}, both {r['both']:.4f} (independent "
              f"{r['if_independent']:.4f}); DN right on {r['modern_err_dn_right']:.1%} of the modern errors, modern right on "
              f"{r['dn_err_modern_right']:.1%} of the DN's; top-5% loss overlap {r['hi_loss_overlap']:.1%}; score-average "
              f"ensemble {r['ensemble_auc']:.5f} = DN {r['ensemble_minus_dn']:+.5f} +- {r['ensemble_minus_dn_se']:.5f}")
    ref = []
    for a_, b_ in itertools.combinations(DN, 2):
        pa, pb = S[f"DN {a_}"]["final"], S[f"DN {b_}"]["final"]
        pe = (pa + pb) / 2
        best = max(roc_auc(y, pa), roc_auc(y, pb))
        ref.append((*corr(Z[f"DN {a_}"]["final"], Z[f"DN {b_}"]["final"], R[f"DN {a_}"]["final"], R[f"DN {b_}"]["final"]),
                    roc_auc(y, pe) - best))
    ref = np.array(ref)
    m1, m2 = S["lr 4e-3 s1"]["final"], S["lr 4e-3 s2"]["final"]
    mm = (m1 + m2) / 2
    c12 = corr(Z["lr 4e-3 s1"]["final"], Z["lr 4e-3 s2"]["final"], R["lr 4e-3 s1"]["final"], R["lr 4e-3 s2"]["final"])
    print(f"  reference, DN pairs (10): logit Pearson {ref[:, 0].min():.4f}-{ref[:, 0].max():.4f} (Spearman "
          f"{ref[:, 1].min():.4f}-{ref[:, 1].max():.4f}); 2-seed ensemble minus the better seed {ref[:, 2].min():+.5f} "
          f"to {ref[:, 2].max():+.5f}")
    print(f"  reference, lr 4e-3 s1 + s2 (final): logit Pearson {c12[0]:.4f} (Spearman {c12[1]:.4f}); ensemble "
          f"{roc_auc(y, mm):.5f}, minus the better seed {roc_auc(y, mm) - max(roc_auc(y, m1), roc_auc(y, m2)):+.5f}")
    out["dn_pairs"] = {"logit_corr": ref[:, 0].tolist(), "rank_corr": ref[:, 1].tolist(), "ens_gain": ref[:, 2].tolist()}

    print(f"\n  Logit correlations, Pearson / Spearman, of every run with DN {DN_PAIR} and between the two seeds of an arm:")
    print(f"  | arm | weights | s1 vs DN {DN_PAIR} | s2 vs DN {DN_PAIR} | s1 vs s2 |")
    print("  |---|---|---|---|---|")
    out["logit_corr"] = {}
    for lab in MODERN:
        for w in ("final", "peak"):
            c = {"s1_dn": corr(Z[f"{lab} s1"][w], dz, R[f"{lab} s1"][w], dr),
                 "s2_dn": corr(Z[f"{lab} s2"][w], dz, R[f"{lab} s2"][w], dr),
                 "s1_s2": corr(Z[f"{lab} s1"][w], Z[f"{lab} s2"][w], R[f"{lab} s1"][w], R[f"{lab} s2"][w])}
            out["logit_corr"][f"{lab} {w}"] = c
            print(f"  | {lab} | {w} | " + " | ".join(f"{c[x][0]:.4f} / {c[x][1]:.4f}" for x in ("s1_dn", "s2_dn", "s1_s2"))
                  + " |")
    print(f"  | DN, 10 seed pairs | stop | Pearson {ref[:, 0].min():.4f}-{ref[:, 0].max():.4f} / Spearman "
          f"{ref[:, 1].min():.4f}-{ref[:, 1].max():.4f} | | |")
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""E001 (q003): where the paper-protocol DN fails, on validation data only.

    python analysis/e001_val_slices.py [--json OUT]

Reads the saved final validation scores (eval/val_scores.npz) of both seeds and recomputes, on
CPU, the validation scores of the es_trigger, best and final checkpoints (checkpoints are only
read; nothing is written into run directories). Reports:
  1. AUC checks: labmind roc_auc vs scikit-learn vs the stored eval/val.json; CPU vs MPS scores;
     label alignment with data/processed/y.npy;
  2. val AUC with DeLong 95% CI per seed and stopping rule, paired DeLong final vs es_trigger;
  3. seed agreement: score correlation, overlap of misclassified and high-loss events, the
     2-seed ensemble;
  4. iterate noise: weight average of the best and final checkpoints of each seed;
  5. calibration (reliability, ECE), and AUC / calibration / log-loss in bins of the high-level
     masses, lepton and jet pT, missing energy and b-tag multiplicity, with each bin's share of
     the log-loss gain from extra training (es_trigger -> final) and from seed ensembling.
The test split is never read.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from labmind.config import load_yaml
from labmind.metrics import roc_auc
from labmind.stats import auc_ci, delong_test

from higgs.data import FEATURE_NAMES, PAPER_RANGES
from higgs.model import build_model

ROOT = Path(__file__).resolve().parents[1]
RUNS = {"s1": ROOT / "runs/baldi2014-dn-all-200/e5ba492053-s1",
        "s2": ROOT / "runs/baldi2014-dn-all-200/e5ba492053-s2"}
F = {n: i for i, n in enumerate(FEATURE_NAMES)}


def load_val() -> tuple[np.ndarray, np.ndarray]:
    X = np.load(ROOT / "data/processed/X.npy", mmap_mode="r")
    y = np.load(ROOT / "data/processed/y.npy", mmap_mode="r")
    a, b = PAPER_RANGES["val"]
    return np.ascontiguousarray(X[a:b], dtype=np.float32), np.asarray(y[a:b]).astype(np.uint8)


def load_state(run_dir: Path, name: str) -> dict:
    return torch.load(run_dir / "checkpoints" / f"{name}.pt", map_location="cpu", weights_only=True)


@torch.no_grad()
def scores_from_state(run_dir: Path, state_dict: dict, X: np.ndarray, bs: int = 65536) -> np.ndarray:
    cfg = load_yaml(run_dir / "config.yaml")
    model = build_model(X.shape[1], cfg["model"])
    model.load_state_dict(state_dict)
    model.eval()
    Xt = torch.from_numpy(X)
    return np.concatenate([torch.sigmoid(model(Xt[i:i + bs])).double().numpy() for i in range(0, len(X), bs)])


def ll(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return -(y * np.log(p) + (1 - y) * np.log1p(-p))


def fmt_ci(c: dict) -> str:
    return f"{c['auc']:.5f} [{c['ci_low']:.5f}, {c['ci_high']:.5f}]"


def quantile_bins(x: np.ndarray, q: int = 10) -> tuple[np.ndarray, np.ndarray]:
    edges = np.quantile(x, np.linspace(0, 1, q + 1))
    idx = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, q - 1)
    return idx, edges


def reliability(y: np.ndarray, p: np.ndarray, nb: int = 20) -> dict:
    idx, _ = quantile_bins(p, nb)
    rows = [(float(p[idx == b].mean()), float(y[idx == b].mean()), int((idx == b).sum())) for b in range(nb)]
    ece = sum(n * abs(pm - ym) for pm, ym, n in rows) / len(y)
    return {"ece": ece, "max_abs_dev": max(abs(pm - ym) for pm, ym, _ in rows), "bins": rows}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", help="write the numbers to this file")
    args = ap.parse_args()
    out: dict = {}
    X, y = load_val()
    yb = y.astype(bool)
    N = len(y)
    print(f"val rows {PAPER_RANGES['val']}: n={N:,}, positive fraction {y.mean():.6f}")

    # ---------------------------------------------------------------- 1. scores and AUC checks
    S: dict[str, dict[str, np.ndarray]] = {}
    for s, d in RUNS.items():
        z = np.load(d / "eval/val_scores.npz")
        assert np.array_equal(z["y"], y), f"{s}: labels in val_scores.npz differ from y.npy[val]"
        stored = json.loads((d / "eval/val.json").read_text())
        mps_final = z["score"].astype(np.float64)
        cpu_final = scores_from_state(d, load_state(d, "last")["model"], X)
        es_state, best_state = load_state(d, "es_trigger"), load_state(d, "best")
        S[s] = {"final": mps_final, "final_cpu": cpu_final,
                "es": scores_from_state(d, es_state["model"], X),
                "best": scores_from_state(d, best_state["model"], X)}
        a_lab, a_skl = roc_auc(y, mps_final), roc_auc_score(y, mps_final)
        a_cpu = roc_auc(y, cpu_final)
        print(f"{s}: AUC stored {stored['auc']:.7f} | labmind {a_lab:.7f} | sklearn {a_skl:.7f} | "
              f"CPU recompute {a_cpu:.7f} (max |score diff| MPS vs CPU {np.abs(mps_final - cpu_final).max():.2e}) | "
              f"es_trigger epoch {es_state.get('epoch')} (summary val_auc vs recompute: "
              f"{roc_auc(y, S[s]['es']):.6f}), best epoch {best_state.get('epoch')}")
        out.setdefault("auc_checks", {})[s] = {"stored": stored["auc"], "labmind": a_lab, "sklearn": a_skl,
                                               "cpu": a_cpu, "es_epoch": es_state.get("epoch"),
                                               "best_epoch": best_state.get("epoch")}

    # ---------------------------------------------------------------- 2. per rule, CI and paired tests
    print("\nval AUC (DeLong 95% CI) per seed and rule; paired DeLong final - es_trigger")
    for s in RUNS:
        cf, ce = auc_ci(y, S[s]["final"]), auc_ci(y, S[s]["es"])
        t = delong_test(y, S[s]["es"], S[s]["final"])
        print(f"  {s}: 200-epoch (final) {fmt_ci(cf)} | released (es_trigger) {fmt_ci(ce)} | "
              f"diff {t['diff']:+.5f} ± {t['se']:.5f} (z {t['z']:.1f})")
        out.setdefault("val_ci", {})[s] = {"final": cf, "es_trigger": ce, "final_minus_es": t}
    for rule in ("final", "es"):
        v = [roc_auc(y, S[s][rule]) for s in RUNS]
        print(f"  2-seed {rule}: mean {np.mean(v):.5f}, spread (max-min) {max(v) - min(v):.5f}, sd {np.std(v, ddof=1):.5f}")
    t12 = delong_test(y, S["s1"]["final"], S["s2"]["final"])
    print(f"  s2 - s1 (final, paired): {t12['diff']:+.5f} ± {t12['se']:.5f} (z {t12['z']:.1f})")
    out["s2_minus_s1_final"] = t12

    # ---------------------------------------------------------------- 3. seed agreement
    p1, p2 = S["s1"]["final"], S["s2"]["final"]
    lg = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / np.clip(1 - p, 1e-7, 1))
    pear = float(np.corrcoef(lg(p1), lg(p2))[0, 1])
    spear = float(spearmanr(p1, p2).statistic)
    e1, e2 = (p1 > 0.5) != yb, (p2 > 0.5) != yb
    both, either = float((e1 & e2).mean()), float((e1 | e2).mean())
    l1, l2 = ll(y, p1), ll(y, p2)
    k = N // 10
    top1, top2 = set(np.argsort(-l1)[:k]), set(np.argsort(-l2)[:k])
    jac_top = len(top1 & top2) / len(top1 | top2)
    pe = (p1 + p2) / 2
    ens = auc_ci(y, pe)
    tens = delong_test(y, p2, pe)
    print(f"\nseed agreement (final): logit Pearson {pear:.4f}, Spearman {spear:.4f}; "
          f"error rate s1 {e1.mean():.4f}, s2 {e2.mean():.4f}; both wrong {both:.4f} (independent errors would give "
          f"{e1.mean() * e2.mean():.4f}), either {either:.4f}, Jaccard {both / either:.3f}; decisions differ on "
          f"{float(((p1 > 0.5) != (p2 > 0.5)).mean()):.4f}; top-10% loss sets Jaccard {jac_top:.3f}")
    print(f"  2-seed ensemble (mean prob) val AUC {fmt_ci(ens)}; vs best member s2 {tens['diff']:+.5f} ± {tens['se']:.5f}"
          f" (z {tens['z']:.1f}); log-loss members {l1.mean():.5f}/{l2.mean():.5f}, ensemble {ll(y, pe).mean():.5f}")
    out["seed_agreement"] = {"logit_pearson": pear, "spearman": spear, "err_s1": float(e1.mean()),
                             "err_s2": float(e2.mean()), "both_wrong": both, "either_wrong": either,
                             "independent_both": float(e1.mean() * e2.mean()), "top10_loss_jaccard": jac_top,
                             "ensemble": ens, "ensemble_minus_s2": tens}

    # ---------------------------------------------------------------- 4. iterate noise: weight averaging
    print("\niterate noise: weight average of best and final checkpoints (best was selected on val: optimistic)")
    for s, d in RUNS.items():
        sb, sf = load_state(d, "best"), load_state(d, "last")["model"]
        avg = {k2: (sb["model"][k2] + sf[k2]) / 2 for k2 in sf}
        pa = scores_from_state(d, avg, X)
        a_b, a_f, a_a = roc_auc(y, S[s]["best"]), roc_auc(y, S[s]["final_cpu"]), roc_auc(y, pa)
        a_pm = roc_auc(y, (S[s]["best"] + S[s]["final_cpu"]) / 2)
        print(f"  {s}: best (ep {sb.get('epoch')}) {a_b:.5f}, final (ep 200) {a_f:.5f}, weight average {a_a:.5f} "
              f"({a_a - max(a_b, a_f):+.5f} vs the better endpoint), prediction average {a_pm:.5f}")
        out.setdefault("weight_avg", {})[s] = {"best": a_b, "final": a_f, "weight_avg": a_a, "pred_avg": a_pm,
                                               "best_epoch": sb.get("epoch")}

    # ---------------------------------------------------------------- 5. calibration and slices
    for s in RUNS:
        r = reliability(y, S[s]["final"])
        print(f"\ncalibration {s} final: ECE {r['ece']:.4f}, max |mean p - observed| over 20 equal-count bins "
              f"{r['max_abs_dev']:.4f}; overall mean p {S[s]['final'].mean():.4f} vs observed {y.mean():.4f}")
        out.setdefault("calibration", {})[s] = r

    btag_cols = [F[f"jet{j}_btag"] for j in range(1, 5)]
    print("\nb-tag values per jet:", {FEATURE_NAMES[c]: np.unique(X[:, c]).round(4).tolist()[:6] for c in btag_cols})
    n_tag = (X[:, btag_cols] > 0).sum(axis=1)

    lf = (ll(y, S["s1"]["final"]) + ll(y, S["s2"]["final"])) / 2      # mean per-event loss, final
    le = (ll(y, S["s1"]["es"]) + ll(y, S["s2"]["es"])) / 2            # mean per-event loss, es_trigger
    lens = ll(y, pe)
    gain_train, gain_ens = le - lf, lf - lens                          # per-event log-loss gains
    slices = {name: quantile_bins(X[:, F[name]])[0] for name in
              ["m_bb", "m_wwbb", "m_wbb", "m_jjj", "m_jj", "m_jlv", "m_lv", "lepton_pt",
               "missing_energy_magnitude", "jet1_pt", "jet2_pt", "jet3_pt", "jet4_pt"]}
    slices["n_btag"] = np.minimum(n_tag, 3)
    print("\nper-bin table: deciles (b-tags: number of jets with b-tag > 0, 3 = 3 or 4).\n"
          "AUC s1/s2/ens = final checkpoints and their mean; es = es_trigger mean AUC; d_tr = mean final - es AUC;\n"
          "cal = mean p - observed (mean of seeds); share_tr / share_ens = bin's share of the total log-loss gain from\n"
          "training es_trigger -> final / from ensembling, divided by its share of events (1.00 = uniform)")
    summary = {}
    for name, idx in slices.items():
        print(f"\n[{name}]  bin  n       sig    AUC_s1  AUC_s2  AUC_ens AUC_es  d_tr    s2-s1   cal     LL_fin  share_tr share_ens")
        rows = []
        for b in np.unique(idx):
            m = idx == b
            ym = y[m]
            a1, a2 = roc_auc(ym, S["s1"]["final"][m]), roc_auc(ym, S["s2"]["final"][m])
            ae = roc_auc(ym, pe[m])
            aes = (roc_auc(ym, S["s1"]["es"][m]) + roc_auc(ym, S["s2"]["es"][m])) / 2
            cal = float(((S["s1"]["final"][m] + S["s2"]["final"][m]) / 2).mean() - ym.mean())
            sh_tr = gain_train[m].sum() / gain_train.sum() / (m.sum() / N)
            sh_en = gain_ens[m].sum() / gain_ens.sum() / (m.sum() / N)
            lo, hi = (float(X[m, F[name]].min()), float(X[m, F[name]].max())) if name != "n_btag" else (b, b)
            rows.append({"bin": int(b), "lo": lo, "hi": hi, "n": int(m.sum()), "sig": float(ym.mean()), "auc_s1": a1,
                         "auc_s2": a2, "auc_ens": ae, "auc_es": aes, "d_train": (a1 + a2) / 2 - aes,
                         "s2_minus_s1": a2 - a1, "cal": cal, "ll_final": float(lf[m].mean()),
                         "share_train": float(sh_tr), "share_ens": float(sh_en)})
            r = rows[-1]
            rng = f"{lo:6.3f}-{hi:6.3f}" if name != "n_btag" else f"{int(b)}"
            print(f"  {rng:>13s} {r['n']:7d} {r['sig']:.3f}  {a1:.4f}  {a2:.4f}  {ae:.4f}  {aes:.4f}  {r['d_train']:+.4f} "
                  f"{r['s2_minus_s1']:+.4f} {cal:+.4f} {r['ll_final']:.4f}  {sh_tr:5.2f}    {sh_en:5.2f}")
        d_tr = np.array([r["d_train"] for r in rows])
        summary[name] = {"rows": rows, "auc_range": [min(r["auc_ens"] for r in rows), max(r["auc_ens"] for r in rows)],
                         "d_train_range": [float(d_tr.min()), float(d_tr.max())],
                         "share_train_range": [min(r["share_train"] for r in rows), max(r["share_train"] for r in rows)],
                         "max_abs_cal": max(abs(r["cal"]) for r in rows)}
    print("\nsummary per slicing variable: within-bin ensemble AUC range | AUC gain from training (final - es) range |"
          " share of log-loss gain / share of events, range | max |calibration offset|")
    for name, sm in summary.items():
        print(f"  {name:26s} AUC {sm['auc_range'][0]:.4f}-{sm['auc_range'][1]:.4f} | d_train {sm['d_train_range'][0]:+.4f}"
              f" to {sm['d_train_range'][1]:+.4f} | share {sm['share_train_range'][0]:.2f}-{sm['share_train_range'][1]:.2f}"
              f" | cal {sm['max_abs_cal']:.4f}")
    out["slices"] = summary
    out["overall"] = {"ll_final_mean_seeds": float(lf.mean()), "ll_es_mean_seeds": float(le.mean()),
                      "ll_ensemble": float(lens.mean())}
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1, default=float) + "\n")
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""E002 (q004): where the long-trained DN still fails and where its gain over epoch 200 came from (read-only).

    python analysis/e002_val_slices.py [--json OUT] [--no-train-loss]

Compares, on the validation split only, each seed's protocol checkpoint of E002 (final weights at the 2014-rule
stop, eval/val_scores.npz, epochs 893 / 885) with the same seed's control, E001's epoch-200 final checkpoint
(eval/val_scores.npz), the method of analysis/e001_val_slices.py:
  1. checks: labels, stored AUCs, CPU recompute of last.pt against the saved MPS scores, and that E002's
     epoch-200 snapshot holds exactly E001's epoch-200 weights (the continuation's starting point);
  2. paired DeLong: arm vs control per seed, EMA20 vs live at the stop, seed 2 vs seed 1 at every 25-epoch
     snapshot (epochs 200-875) and at the stop;
  3. seed agreement and the 2-seed ensemble, at epoch 200 and at the stop;
  4. calibration (20 equal-count bins, ECE, mean predicted probability);
  5. region of the input: AUC within deciles of the 7 high-level masses, lepton pT, missing-energy magnitude
     and jet 1-4 pT, and per b-tag multiplicity; each bin's AUC gain and share of the log-loss gain;
  6. region of the score: signal efficiency at fixed background efficiency, the share of the AUC gain from
     each band of background efficiency, and the log-loss gain by decile of the control's score;
  7. generalization gap at fixed weights: BCE on all 10M training rows against the validation BCE.
Checkpoints and score files are only read; nothing is written into run directories. The test split is never read.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e001_val_slices import F, ROOT, ll, load_state, load_val, quantile_bins, reliability, scores_from_state  # noqa: E402

from labmind.config import load_yaml  # noqa: E402
from labmind.metrics import roc_auc  # noqa: E402
from labmind.stats import auc_ci, delong_test  # noqa: E402

from higgs.data import PAPER_RANGES  # noqa: E402
from higgs.model import build_model  # noqa: E402

SEEDS = ("s1", "s2")
E001 = {s: ROOT / f"runs/baldi2014-dn-all-200/e5ba492053-{s}" for s in SEEDS}
E002 = {s: ROOT / f"runs/baldi2014-dn-all-published/21642f2c1e-{s}" for s in SEEDS}
SNAPSHOTS = list(range(200, 876, 25))
CONTINUOUS = ["m_jj", "m_jjj", "m_lv", "m_jlv", "m_bb", "m_wbb", "m_wwbb", "lepton_pt",
              "missing_energy_magnitude", "jet1_pt", "jet2_pt", "jet3_pt", "jet4_pt"]
FPR_BANDS = [(0.0, 0.01), (0.01, 0.1), (0.1, 0.3), (0.3, 0.6), (0.6, 1.0)]
FPR_POINTS = [0.001, 0.01, 0.1, 0.3, 0.5]


def saved_scores(run_dir: Path, name: str, y: np.ndarray) -> np.ndarray:
    z = np.load(run_dir / "eval" / f"{name}_scores.npz")
    assert np.array_equal(z["y"], y), f"{run_dir.name}/{name}: labels differ from y.npy[val]"
    return z["score"].astype(np.float64)


def tpr_at(y: np.ndarray, p: np.ndarray, fprs) -> np.ndarray:
    fpr, tpr, _ = roc_curve(y, p)
    return np.interp(fprs, fpr, tpr)


def band_auc(y: np.ndarray, p: np.ndarray, a: float, b: float, n: int = 20001) -> float:
    fpr, tpr, _ = roc_curve(y, p)
    g = np.linspace(a, b, n)
    return float(np.trapezoid(np.interp(g, fpr, tpr), g))


@torch.no_grad()
def train_bce(run_dir: Path, state_dict: dict, device: str, chunk: int = 1_000_000) -> float:
    """Mean BCE (no L2 term) of fixed weights over all training rows [0, 10M)."""
    X = np.load(ROOT / "data/processed/X.npy", mmap_mode="r")
    Y = np.load(ROOT / "data/processed/y.npy", mmap_mode="r")
    a, b = PAPER_RANGES["train"]
    model = build_model(X.shape[1], load_yaml(run_dir / "config.yaml")["model"])
    model.load_state_dict(state_dict)
    model.to(device).eval()
    tot, n = 0.0, 0
    for i in range(a, b, chunk):
        xb = torch.from_numpy(np.ascontiguousarray(X[i:min(i + chunk, b)], dtype=np.float32)).to(device)
        yb = torch.from_numpy(np.asarray(Y[i:min(i + chunk, b)]).astype(np.float32)).to(device)
        for j in range(0, len(xb), 65536):
            out = model(xb[j:j + 65536])
            tot += float(torch.nn.functional.binary_cross_entropy_with_logits(out, yb[j:j + 65536], reduction="sum").cpu())
        n += len(xb)
    return tot / n


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", help="write the numbers to this file")
    ap.add_argument("--no-train-loss", action="store_true", help="skip the BCE over the 10M training rows")
    args = ap.parse_args()
    out: dict = {}
    X, y = load_val()
    N = len(y)
    yb = y.astype(bool)
    print(f"val rows {PAPER_RANGES['val']}: n={N:,}, positive fraction {y.mean():.6f}")

    # ------------------------------------------------------------ 1. checks and scores
    S: dict[str, dict[str, np.ndarray]] = {}
    for s in SEEDS:
        c, a = saved_scores(E001[s], "val", y), saved_scores(E002[s], "val", y)
        e20 = saved_scores(E002[s], "val@ema20", y)
        last = load_state(E002[s], "last")
        a_cpu = scores_from_state(E002[s], last["model"], X)
        snap200 = load_state(E002[s], "epoch_0200")["model"]
        src200 = load_state(E001[s], "last")["model"]
        same200 = all(torch.equal(snap200[k], src200[k]) for k in src200)
        stored = json.loads((E002[s] / "eval/val.json").read_text())
        print(f"{s}: E002 final AUC stored {stored['auc']:.7f}, recomputed {roc_auc(y, a):.7f}; last.pt epoch "
              f"{last['state']['epoch']}, CPU recompute AUC {roc_auc(y, a_cpu):.7f} (max |score diff| vs saved MPS "
              f"{np.abs(a - a_cpu).max():.1e}); E002 epoch-200 snapshot == E001 last.pt weights: {same200}")
        S[s] = {"control": c, "arm": a, "ema20": e20,
                "post2015": scores_from_state(E002[s], load_state(E002[s], "post2015")["model"], X)}
        for e in SNAPSHOTS:
            S[s][f"ep{e}"] = scores_from_state(E002[s], load_state(E002[s], f"epoch_{e:04d}")["model"], X)
        out.setdefault("checks", {})[s] = {"stored": stored["auc"], "recomputed": roc_auc(y, a),
                                           "cpu": roc_auc(y, a_cpu), "max_abs_diff": float(np.abs(a - a_cpu).max()),
                                           "snapshot200_equals_e001_last": same200}

    # ------------------------------------------------------------ 2. paired DeLong
    print("\n2. paired DeLong on val (diff = second minus first)")
    for s in SEEDS:
        t = delong_test(y, S[s]["control"], S[s]["arm"])
        te = delong_test(y, S[s]["arm"], S[s]["ema20"])
        tp = delong_test(y, S[s]["post2015"], S[s]["arm"])
        print(f"  {s}: arm - control {t['diff']:+.5f} +- {t['se']:.5f} (z {t['z']:.1f}); ema20 - live at the stop "
              f"{te['diff']:+.6f} +- {te['se']:.6f} (z {te['z']:.1f}); 2014 stop - post2015 stop {tp['diff']:+.5f} +- "
              f"{tp['se']:.5f} (z {tp['z']:.1f})")
        out.setdefault("delong", {})[s] = {"arm_minus_control": t, "ema20_minus_live": te, "stop_minus_post2015": tp}
    print("  seed 2 - seed 1 at the 25-epoch snapshots and at the stop:")
    rows = []
    for e in SNAPSHOTS:
        t = delong_test(y, S["s1"][f"ep{e}"], S["s2"][f"ep{e}"])
        rows.append({"epoch": e, "auc_s1": roc_auc(y, S["s1"][f"ep{e}"]), "auc_s2": roc_auc(y, S["s2"][f"ep{e}"]), **t})
    for k in ("arm", "ema20", "control"):
        t = delong_test(y, S["s1"][k], S["s2"][k])
        rows.append({"epoch": k, "auc_s1": roc_auc(y, S["s1"][k]), "auc_s2": roc_auc(y, S["s2"][k]), **t})
    for r in rows:
        print(f"    {str(r['epoch']):>8s}: s1 {r['auc_s1']:.5f} s2 {r['auc_s2']:.5f} diff {r['diff']:+.5f} +- {r['se']:.5f} (z {r['z']:.1f})")
    out["seed_gap_snapshots"] = rows

    # ------------------------------------------------------------ 3. seed agreement and ensembles
    print("\n3. seed agreement and 2-seed ensemble")
    lg = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / np.clip(1 - p, 1e-7, 1))
    for k in ("control", "arm"):
        p1, p2 = S["s1"][k], S["s2"][k]
        e1, e2 = (p1 > 0.5) != yb, (p2 > 0.5) != yb
        both, either = float((e1 & e2).mean()), float((e1 | e2).mean())
        pe = (p1 + p2) / 2
        better = p2 if roc_auc(y, p2) >= roc_auc(y, p1) else p1
        te = delong_test(y, better, pe)
        r = {"logit_pearson": float(np.corrcoef(lg(p1), lg(p2))[0, 1]), "err_s1": float(e1.mean()),
             "err_s2": float(e2.mean()), "both_wrong": both, "independent_both": float(e1.mean() * e2.mean()),
             "jaccard_errors": both / either, "decisions_differ": float(((p1 > 0.5) != (p2 > 0.5)).mean()),
             "ensemble": auc_ci(y, pe), "ensemble_minus_better": te}
        out.setdefault("agreement", {})[k] = r
        print(f"  {k}: logit Pearson {r['logit_pearson']:.4f}; error rate s1 {r['err_s1']:.4f} s2 {r['err_s2']:.4f}; both "
              f"wrong {both:.4f} (independent {r['independent_both']:.4f}); Jaccard {r['jaccard_errors']:.3f}; decisions "
              f"differ {r['decisions_differ']:.4f}; ensemble AUC {r['ensemble']['auc']:.5f} [{r['ensemble']['ci_low']:.5f}, "
              f"{r['ensemble']['ci_high']:.5f}], minus the better seed {te['diff']:+.5f} +- {te['se']:.5f} (z {te['z']:.1f})")

    # ------------------------------------------------------------ 4. calibration
    print("\n4. calibration (20 equal-count bins of the score)")
    for s in SEEDS:
        for k in ("control", "arm"):
            r = reliability(y, S[s][k])
            out.setdefault("calibration", {}).setdefault(s, {})[k] = {"ece": r["ece"], "max_abs_dev": r["max_abs_dev"],
                                                                      "mean_p": float(S[s][k].mean()), "bins": r["bins"]}
            dev = [pm - ym for pm, ym, _ in r["bins"]]
            print(f"  {s} {k:7s}: ECE {r['ece']:.4f}, max |dev| {r['max_abs_dev']:.4f}, mean p {S[s][k].mean():.4f} vs "
                  f"observed {y.mean():.4f}; dev by bin (low to high score): {' '.join(f'{d:+.3f}' for d in dev)}")

    # ------------------------------------------------------------ 5. region of the input
    print("\n5. AUC within bins of the input (deciles; b-tags: number of jets with b-tag > 0, 3 = 3 or 4)")
    btag_cols = [F[f"jet{j}_btag"] for j in range(1, 5)]
    slices = {name: quantile_bins(X[:, F[name]])[0] for name in CONTINUOUS}
    slices["n_btag"] = np.minimum((X[:, btag_cols] > 0).sum(axis=1), 3)
    lc = {s: ll(y, S[s]["control"]) for s in SEEDS}
    la = {s: ll(y, S[s]["arm"]) for s in SEEDS}
    gain_ll = sum(lc[s] - la[s] for s in SEEDS) / 2
    whole = {s: roc_auc(y, S[s]["arm"]) - roc_auc(y, S[s]["control"]) for s in SEEDS}
    summary, all_gain, all_ctrl, all_arm = {}, {s: [] for s in SEEDS}, {s: [] for s in SEEDS}, {s: [] for s in SEEDS}
    for name, idx in slices.items():
        rows = []
        for b in np.unique(idx):
            m = idx == b
            ym = y[m]
            ac = {s: roc_auc(ym, S[s]["control"][m]) for s in SEEDS}
            aa = {s: roc_auc(ym, S[s]["arm"][m]) for s in SEEDS}
            for s in SEEDS:
                all_gain[s].append(aa[s] - ac[s]); all_ctrl[s].append(ac[s]); all_arm[s].append(aa[s])
            rows.append({"bin": int(b), "n": int(m.sum()), "sig": float(ym.mean()),
                         **{f"auc_control_{s}": ac[s] for s in SEEDS}, **{f"auc_arm_{s}": aa[s] for s in SEEDS},
                         **{f"gain_{s}": aa[s] - ac[s] for s in SEEDS},
                         "share_ll": float(gain_ll[m].sum() / gain_ll.sum() / (m.sum() / N)),
                         "cal_arm": float(np.mean([S[s]["arm"][m].mean() for s in SEEDS]) - ym.mean()),
                         "cal_control": float(np.mean([S[s]["control"][m].mean() for s in SEEDS]) - ym.mean())})
        g = np.array([[r[f"gain_{s}"] for s in SEEDS] for r in rows])
        arm = np.array([[r[f"auc_arm_{s}"] for s in SEEDS] for r in rows]).mean(axis=1)
        sh = np.array([r["share_ll"] for r in rows])
        summary[name] = {"rows": rows, "auc_arm_range": [float(arm.min()), float(arm.max())],
                         "gain_range": [float(g.min()), float(g.max())], "share_ll_range": [float(sh.min()), float(sh.max())],
                         "lowest_bin": int(np.argmin(arm)), "max_abs_cal_arm": max(abs(r["cal_arm"]) for r in rows)}
        print(f"  {name:26s} arm AUC (mean of seeds) {arm.min():.4f}-{arm.max():.4f} (lowest in bin {int(np.argmin(arm)) + 1}) | "
              f"gain {g.min():+.4f} to {g.max():+.4f} | log-loss share/uniform {sh.min():.2f}-{sh.max():.2f} | "
              f"max |cal| arm {summary[name]['max_abs_cal_arm']:.4f}")
    print("  per-bin detail for the masses with the hardest bins (bin: AUC control s1/s2 -> arm s1/s2, gain s1/s2, share):")
    for name in ("m_bb", "m_wwbb", "m_wbb", "n_btag"):
        print(f"   [{name}] " + "; ".join(
            f"{r['bin'] + (1 if name != 'n_btag' else 0)}: {r['auc_control_s1']:.4f}/{r['auc_control_s2']:.4f} -> "
            f"{r['auc_arm_s1']:.4f}/{r['auc_arm_s2']:.4f} ({r['gain_s1']:+.4f}/{r['gain_s2']:+.4f}, {r['share_ll']:.2f})"
            for r in summary[name]["rows"]))
    for s in SEEDS:
        g = np.array(all_gain[s][:130])  # the 13 continuous variables x 10 deciles
        ctrl = np.array(all_ctrl[s][:130])
        print(f"  {s}: over the 130 decile bins the AUC gain is {g.min():+.4f} to {g.max():+.4f} (median {np.median(g):+.4f}; "
              f"whole split {whole[s]:+.4f}); bins with a gain: {(g > 0).sum()}/130; correlation of the gain with the "
              f"control's within-bin AUC {np.corrcoef(ctrl, g)[0, 1]:+.2f}")
        out.setdefault("region_summary", {})[s] = {"gain_min": float(g.min()), "gain_median": float(np.median(g)),
                                                   "gain_max": float(g.max()), "whole": whole[s],
                                                   "n_positive": int((g > 0).sum()),
                                                   "corr_gain_control_auc": float(np.corrcoef(ctrl, g)[0, 1])}
    out["slices"] = summary

    # ------------------------------------------------------------ 6. region of the score
    print("\n6. region of the score")
    for s in SEEDS:
        tc, ta = tpr_at(y, S[s]["control"], FPR_POINTS), tpr_at(y, S[s]["arm"], FPR_POINTS)
        tot = roc_auc(y, S[s]["arm"]) - roc_auc(y, S[s]["control"])
        bands = [(a, b, band_auc(y, S[s]["arm"], a, b) - band_auc(y, S[s]["control"], a, b)) for a, b in FPR_BANDS]
        print(f"  {s}: signal efficiency at background efficiency " + ", ".join(
            f"{f}: {c:.4f} -> {t:.4f} ({t - c:+.4f})" for f, c, t in zip(FPR_POINTS, tc, ta)))
        print(f"      share of the AUC gain ({tot:+.5f}) by band of background efficiency (band width in brackets): " +
              ", ".join(f"{a}-{b}: {d / tot:.2f} [{b - a:.2f}]" for a, b, d in bands))
        idx, _ = quantile_bins(S[s]["control"], 10)
        g = lc[s] - la[s]
        share = [float(g[idx == b].sum() / g.sum() / ((idx == b).mean())) for b in range(10)]
        print(f"      log-loss gain by decile of the control's score (share / uniform, low to high score): "
              f"{' '.join(f'{x:.2f}' for x in share)}; mean log-loss control {lc[s].mean():.5f} -> arm {la[s].mean():.5f}")
        out.setdefault("score_region", {})[s] = {"tpr_points": dict(zip(map(str, FPR_POINTS), zip(tc.tolist(), ta.tolist()))),
                                                 "auc_gain_share_by_band": {f"{a}-{b}": d / tot for a, b, d in bands},
                                                 "ll_share_by_control_score_decile": share}

    # ------------------------------------------------------------ 7. generalization gap at fixed weights
    if not args.no_train_loss:
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        print(f"\n7. BCE over the 10M training rows at fixed weights ({device}) vs val BCE")
        for s in SEEDS:
            for k, d, name in (("control", E001[s], "last"), ("arm", E002[s], "last")):
                tr = train_bce(d, load_state(d, name)["model"], device)
                va = float(ll(y, S[s][k]).mean())
                print(f"  {s} {k:7s}: train {tr:.5f}, val {va:.5f}, gap {va - tr:+.5f}")
                out.setdefault("gen_gap", {}).setdefault(s, {})[k] = {"train": tr, "val": va}

    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1, default=float) + "\n")
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

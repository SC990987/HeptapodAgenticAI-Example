"""E004 (q007): where the 6-layer DN gains or fails against E003's 4-hidden-layer DN on validation, at each run's
protocol checkpoint (final weights at the 2014-rule stop), and the seed spread at that checkpoint.

    python analysis/e004_val_slices.py [--json OUT] [--no-train-loss]

Scores: eval/val_scores.npz of baldi2014-dn6-all-published/0e71ceec0f-s1..s5 (E004) and of
baldi2014-dn-all-published/21642f2c1e-s1..s5 (E003). The method, bins and helpers of analysis/e003_val_slices.py
(its sections 1 and 3-7, 9), with E003's five final models in the place of its epoch-200 controls:
  1. checks: labels, stored AUCs against the saved scores (all ten runs), a CPU recompute of each E004 last.pt
     against the saved MPS scores, and the epoch stored in each E004 last.pt;
  2. the aggregate on these scores: each depth's five-seed mean and every 6-layer model against every 4-layer model
     on the same events (paired DeLong, 25 pairs), descriptive beside the registered Welch rule;
  3. seed spread at the protocol checkpoint for both depths: SD with its 95% CI, the variance ratio (F test,
     descriptive), standardized deviations, Grubbs' G, each seed against the other four (prediction t), pairwise
     paired DeLong of E004's seeds; E004's seed 5 on E003's scale;
  4. seed agreement and the five-seed score ensemble of each depth (a diagnostic, not a model of the protocol);
  5. calibration (20 equal-count bins, ECE) of every model;
  6. region of the input: AUC within deciles of the 13 continuous inputs and per b-tag multiplicity for every model;
     the hardest bins of each depth; the depth gain per bin (five-seed means) and its relation to E003's within-bin
     AUC; each bin's share of the log-loss gain; where E004's seed 5 differs from its seeds 1-4;
  7. region of the score: signal efficiency at fixed background efficiency, the share of the depth gain from each
     band of background efficiency, and the log-loss gain by decile of E003's mean score;
  8. generalization gap at fixed weights: BCE over the 10M training rows against the validation BCE, both depths.
Checkpoints and score files are only read; nothing is written into run directories; the test split is never read.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e001_val_slices import F, ROOT, ll, load_state, load_val, quantile_bins, reliability, scores_from_state  # noqa: E402
from e002_val_slices import CONTINUOUS, FPR_BANDS, FPR_POINTS, band_auc, saved_scores, tpr_at, train_bce  # noqa: E402
from e003_val_slices import grubbs_crit, sd_ci  # noqa: E402

from labmind.metrics import roc_auc  # noqa: E402
from labmind.stats import auc_ci, delong_test  # noqa: E402

from higgs.data import PAPER_RANGES  # noqa: E402

SEEDS = ("s1", "s2", "s3", "s4", "s5")
DN6 = {s: ROOT / f"runs/baldi2014-dn6-all-published/0e71ceec0f-{s}" for s in SEEDS}
DN4 = {s: ROOT / f"runs/baldi2014-dn-all-published/21642f2c1e-{s}" for s in SEEDS}
DEPTHS = {"dn6": DN6, "dn4": DN4}


def spread(v: np.ndarray) -> dict:
    sd = float(v.std(ddof=1))
    z = (v - v.mean()) / sd
    loo = {}
    for i, s in enumerate(SEEDS):
        rest = np.delete(v, i)
        tp = (v[i] - rest.mean()) / (rest.std(ddof=1) * math.sqrt(1 + 1 / len(rest)))
        loo[s] = {"minus_rest_mean": float(v[i] - rest.mean()), "rest_sd": float(rest.std(ddof=1)), "t_pred": float(tp),
                  "p_two": float(2 * stats.t.sf(abs(tp), len(rest) - 1))}
    return {"mean": float(v.mean()), "sd": sd, "sd_ci95": sd_ci(sd, len(v)), "range": float(v.max() - v.min()),
            "z": dict(zip(SEEDS, z.tolist())), "grubbs_G": float(np.abs(z).max()), "grubbs_crit": grubbs_crit(len(v)),
            "dev_from_mean": dict(zip(SEEDS, (v - v.mean()).tolist())), "loo": loo}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", help="write the numbers to this file")
    ap.add_argument("--no-train-loss", action="store_true", help="skip the BCE over the 10M training rows")
    args = ap.parse_args()
    out: dict = {}
    X, y = load_val()
    N = len(y)
    print(f"val rows {PAPER_RANGES['val']}: n={N:,}, positive fraction {y.mean():.6f}")

    # ------------------------------------------------------------ 1. checks and scores
    print("\n1. checks")
    S: dict[str, dict[str, np.ndarray]] = {d: {} for d in DEPTHS}
    AUC: dict[str, np.ndarray] = {}
    for d, runs in DEPTHS.items():
        for s in SEEDS:
            rec = json.loads((runs[s] / "eval/val.json").read_text())
            summ = json.loads((runs[s] / "summary.json").read_text())
            assert rec["checkpoint"] == "final" and rec["epoch"] == summ["epochs_completed"] == summ["stopping"]["stop_epoch"]
            S[d][s] = saved_scores(runs[s], "val", y)  # asserts the saved labels equal y.npy[val]
            chk = {"stored": rec["auc"], "recomputed": roc_auc(y, S[d][s]), "stop_epoch": rec["epoch"]}
            if d == "dn6":
                st = load_state(runs[s], "last")
                cpu = scores_from_state(runs[s], st["model"], X)
                chk.update(cpu=roc_auc(y, cpu), max_abs_diff_cpu_mps=float(np.abs(cpu - S[d][s]).max()),
                           last_pt_epoch=int(st["state"]["epoch"]))
            out.setdefault("checks", {}).setdefault(d, {})[s] = chk
            extra = (f"; CPU recompute of last.pt {chk['cpu']:.7f} (max |score diff| vs saved MPS "
                     f"{chk['max_abs_diff_cpu_mps']:.1e}); last.pt stored epoch {chk['last_pt_epoch']}") if d == "dn6" else ""
            print(f"  {d} {s}: stop epoch {rec['epoch']}, AUC stored {rec['auc']:.7f}, recomputed from the saved scores "
                  f"{chk['recomputed']:.7f}{extra}")
        AUC[d] = np.array([out["checks"][d][s]["stored"] for s in SEEDS])

    # ------------------------------------------------------------ 2. aggregate, cross pairs
    print("\n2. aggregate at the protocol checkpoint (the registered rule is the Welch test of "
          "analysis/e004_test_readout.py --validation; this section is descriptive)")
    for d in DEPTHS:
        print(f"  {d}: five-seed val AUC {AUC[d].mean():.6f} +- {AUC[d].std(ddof=1):.6f}")
    cross = {}
    for a in SEEDS:
        for b in SEEDS:
            t = delong_test(y, S["dn4"][b], S["dn6"][a])  # AUC(6-layer seed a) - AUC(4-layer seed b)
            cross[f"{a}-{b}"] = {k: t[k] for k in ("diff", "se", "z", "p")}
    diffs = np.array([v["diff"] for v in cross.values()])
    zs = np.array([v["z"] for v in cross.values()])
    print(f"  every 6-layer model against every 4-layer model on the same events (paired DeLong, 25 pairs): differences "
          f"{diffs.min():+.5f} to {diffs.max():+.5f} (median {np.median(diffs):+.5f}), z {zs.min():.1f} to {zs.max():.1f}; "
          f"positive in {(diffs > 0).sum()}/25")
    out["cross_pairs"] = cross

    # ------------------------------------------------------------ 3. seed spread
    print("\n3. seed spread at the protocol checkpoint")
    for d in DEPTHS:
        sp = spread(AUC[d])
        out.setdefault("spread", {})[d] = sp
        print(f"  {d}: SD {sp['sd']:.5f}, 95% CI [{sp['sd_ci95'][0]:.5f}, {sp['sd_ci95'][1]:.5f}], range {sp['range']:.5f}; "
              f"deviations from the five-seed mean " + ", ".join(f"{s} {v:+.5f}" for s, v in sp["dev_from_mean"].items()))
        print(f"      standardized " + ", ".join(f"{s} {v:+.2f}" for s, v in sp["z"].items()) + f"; Grubbs G {sp['grubbs_G']:.2f}"
              f" against the critical {sp['grubbs_crit']:.3f} (n 5, alpha 0.05, two-sided)")
        print(f"      each seed against the other four (prediction t, df 3, two-sided p, uncorrected): " + "; ".join(
            f"{s} {v['minus_rest_mean']:+.5f}, t {v['t_pred']:+.2f} (p {v['p_two']:.3f})" for s, v in sp["loo"].items()))
    Fv = out["spread"]["dn6"]["sd"] ** 2 / out["spread"]["dn4"]["sd"] ** 2
    p_f = float(2 * min(stats.f.cdf(Fv, 4, 4), stats.f.sf(Fv, 4, 4)))
    print(f"  variance ratio 6-layer / 4-layer {Fv:.2f}, F(4, 4) two-sided p {p_f:.2f} (descriptive)")
    out["spread"]["F"] = {"ratio": Fv, "p_two": p_f}
    s5 = out["spread"]["dn6"]["dev_from_mean"]["s5"]
    s5r = out["spread"]["dn6"]["loo"]["s5"]["minus_rest_mean"]
    sd4 = out["spread"]["dn4"]["sd"]
    dev4 = out["spread"]["dn4"]["dev_from_mean"]
    loo4 = {s: v["minus_rest_mean"] for s, v in out["spread"]["dn4"]["loo"].items()}
    print(f"  E004 seed 5 on E003's scale: {s5:+.5f} from its five-seed mean = {s5 / sd4:+.2f} E003 SDs; {s5r:+.5f} from "
          f"the mean of seeds 1-4 = {s5r / sd4:+.2f} E003 SDs. E003's deviations from its five-seed mean: "
          + ", ".join(f"{s} {v:+.5f}" for s, v in dev4.items()) + "; from the mean of the other four: "
          + ", ".join(f"{s} {v:+.5f}" for s, v in loo4.items()))
    pairs = {}
    for a, b in itertools.combinations(SEEDS, 2):
        t = delong_test(y, S["dn6"][a], S["dn6"][b])
        pairs[f"{b}-{a}"] = {k: t[k] for k in ("diff", "se", "z", "p")}
    print("  E004 pairwise paired DeLong (row minus column): " + "; ".join(
        f"{k} {v['diff']:+.5f} +- {v['se']:.5f} (z {v['z']:+.1f})" for k, v in pairs.items()))
    out["spread"]["dn6_pairs"] = pairs

    # ------------------------------------------------------------ 4. agreement and ensembles
    print("\n4. seed agreement and the five-seed score ensembles (diagnostic only)")
    lg = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / np.clip(1 - p, 1e-7, 1))
    ens = {}
    for d in DEPTHS:
        corr = [float(np.corrcoef(lg(S[d][a]), lg(S[d][b]))[0, 1]) for a, b in itertools.combinations(SEEDS, 2)]
        dec = [float(((S[d][a] > 0.5) != (S[d][b] > 0.5)).mean()) for a, b in itertools.combinations(SEEDS, 2)]
        ens[d] = np.mean([S[d][s] for s in SEEDS], axis=0)
        best = max(SEEDS, key=lambda s: roc_auc(y, S[d][s]))
        te = delong_test(y, S[d][best], ens[d])
        ce = auc_ci(y, ens[d])
        print(f"  {d}: logit Pearson over the 10 pairs {min(corr):.4f}-{max(corr):.4f} (mean {np.mean(corr):.4f}); decisions "
              f"differ on {np.mean(dec):.4f} of events; ensemble AUC {ce['auc']:.5f} [{ce['ci_low']:.5f}, {ce['ci_high']:.5f}], "
              f"minus the best seed ({best}) {te['diff']:+.5f} +- {te['se']:.5f} (z {te['z']:.1f}), minus the five-seed mean "
              f"{ce['auc'] - AUC[d].mean():+.5f}")
        out.setdefault("ensemble", {})[d] = {"corr_mean": float(np.mean(corr)), "decisions_differ": float(np.mean(dec)),
                                             "auc": ce, "best_seed": best, "minus_best": te}
    xc = [float(np.corrcoef(lg(S["dn6"][a]), lg(S["dn4"][b]))[0, 1]) for a in SEEDS for b in SEEDS]
    te = delong_test(y, ens["dn4"], ens["dn6"])
    print(f"  across depths: logit Pearson over the 25 pairs {min(xc):.4f}-{max(xc):.4f} (mean {np.mean(xc):.4f}); 6-layer "
          f"ensemble minus 4-layer ensemble {te['diff']:+.5f} +- {te['se']:.5f} (z {te['z']:.1f})")
    out["ensemble"]["cross"] = {"corr_mean": float(np.mean(xc)), "dn6_minus_dn4": te}

    # ------------------------------------------------------------ 5. calibration
    print("\n5. calibration (20 equal-count bins of the score)")
    for d in DEPTHS:
        ece = []
        for s in SEEDS:
            r = reliability(y, S[d][s])
            dev = [pm - ym for pm, ym, _ in r["bins"]]
            out.setdefault("calibration", {}).setdefault(d, {})[s] = {"ece": r["ece"], "max_abs_dev": r["max_abs_dev"],
                                                                      "mean_p": float(S[d][s].mean()), "dev": dev}
            ece.append(r["ece"])
        print(f"  {d}: ECE " + " / ".join(f"{e:.4f}" for e in ece) + f" (mean {np.mean(ece):.4f}); mean predicted "
              + " / ".join(f"{out['calibration'][d][s]['mean_p']:.4f}" for s in SEEDS) + f" (observed {y.mean():.4f}); per-bin "
              f"deviations {min(min(out['calibration'][d][s]['dev']) for s in SEEDS):+.3f} to "
              f"{max(max(out['calibration'][d][s]['dev']) for s in SEEDS):+.3f}")

    # ------------------------------------------------------------ 6. region of the input
    print("\n6. AUC within bins of the input (deciles; b-tags: jets with b-tag > 0, capped at 3; the split has 0, 1 or 2)")
    btag_cols = [F[f"jet{j}_btag"] for j in range(1, 5)]
    slices = {name: quantile_bins(X[:, F[name]])[0] for name in CONTINUOUS}
    slices["n_btag"] = np.minimum((X[:, btag_cols] > 0).sum(axis=1), 3)
    L = {d: {s: ll(y, S[d][s]) for s in SEEDS} for d in DEPTHS}
    gain_ll = sum(L["dn4"][s] for s in SEEDS) / 5 - sum(L["dn6"][s] for s in SEEDS) / 5
    bins = []
    for name, idx in slices.items():
        for b in np.unique(idx):
            m = idx == b
            ym = y[m]
            row = {"var": name, "bin": int(b) + (1 if name != "n_btag" else 0), "n": int(m.sum()), "sig": float(ym.mean()),
                   **{f"{d}_{s}": roc_auc(ym, S[d][s][m]) for d in DEPTHS for s in SEEDS},
                   "share_ll": float(gain_ll[m].sum() / gain_ll.sum() / (m.sum() / N))}
            row["mean_dn6"] = float(np.mean([row[f"dn6_{s}"] for s in SEEDS]))
            row["mean_dn4"] = float(np.mean([row[f"dn4_{s}"] for s in SEEDS]))
            row["gain"] = row["mean_dn6"] - row["mean_dn4"]
            w = stats.ttest_ind([row[f"dn6_{s}"] for s in SEEDS], [row[f"dn4_{s}"] for s in SEEDS], equal_var=False)
            row["welch_p"] = float(w.pvalue)
            bins.append(row)
    dec = [r for r in bins if r["var"] != "n_btag"]
    assert len(dec) == 130
    whole = float(AUC["dn6"].mean() - AUC["dn4"].mean())
    for d in DEPTHS:
        order = np.argsort([r[f"mean_{d}"] for r in bins])
        print(f"  {d}: hardest bins at the stop (five-seed mean within-bin AUC; whole split {AUC[d].mean():.4f}):")
        for i in order[:8]:
            r = bins[i]
            print(f"    {r['var']} bin {r['bin']} (n {r['n']:,}, signal fraction {r['sig']:.3f}): {r[f'mean_{d}']:.4f} "
                  f"({' '.join(f'{r[f'{d}_{s}']:.4f}' for s in SEEDS)})")
        lo3 = {s: [f"{bins[i]['var']}:{bins[i]['bin']}" for i in np.argsort([r[f'{d}_{s}'] for r in bins])[:3]] for s in SEEDS}
        print(f"    the three lowest bins per seed: " + "; ".join(f"{s} {v}" for s, v in lo3.items()))
        out.setdefault("hardest", {})[d] = [{"var": bins[i]["var"], "bin": bins[i]["bin"], "n": bins[i]["n"],
                                             "mean": bins[i][f"mean_{d}"]} for i in order[:8]]
        out.setdefault("lowest3", {})[d] = lo3
    g = np.array([r["gain"] for r in dec])
    c4 = np.array([r["mean_dn4"] for r in dec])
    gb = [r for r in bins if r["var"] == "n_btag"]
    print(f"  depth gain per bin (five-seed means, 6-layer minus 4-layer; whole split {whole:+.5f}): 130 decile bins "
          f"{g.min():+.4f} to {g.max():+.4f} (median {np.median(g):+.4f}); positive in {(g > 0).sum()}/130; Welch p < 0.05 "
          f"(uncorrected) in {sum(r['welch_p'] < 0.05 for r in dec)}/130; correlation with the 4-layer within-bin AUC "
          f"{np.corrcoef(c4, g)[0, 1]:+.2f}; b-tag multiplicity " + ", ".join(
              f"{r['bin']}: {r['mean_dn4']:.4f} -> {r['mean_dn6']:.4f} ({r['gain']:+.4f}, n {r['n']:,})" for r in gb))
    for lab, idx in (("smallest", np.argsort(g)[:5]), ("largest", np.argsort(g)[-5:][::-1])):
        print(f"    {lab} gains: " + "; ".join(f"{dec[i]['var']}:{dec[i]['bin']} {g[i]:+.4f} (4-layer {dec[i]['mean_dn4']:.4f})"
                                             for i in idx))
    per_var = {}
    for name in CONTINUOUS:
        gv = np.array([r["gain"] for r in dec if r["var"] == name])
        per_var[name] = {"min": float(gv.min()), "max": float(gv.max()), "lowest_decile": float(gv[0]),
                         "highest_decile": float(gv[-1])}
    print("    per input, gain in decile 1 / decile 10 (min-max over the ten): " + "; ".join(
        f"{k} {v['lowest_decile']:+.4f}/{v['highest_decile']:+.4f} ({v['min']:+.4f}-{v['max']:+.4f})" for k, v in per_var.items()))
    sh = np.array([r["share_ll"] for r in dec])
    print(f"  share of the five-seed log-loss gain per bin / its share of events: deciles {sh.min():.2f}-{sh.max():.2f}; "
          f"b-tag bins " + "/".join(f"{r['share_ll']:.2f}" for r in gb) + f"; mean log-loss 4-layer "
          f"{np.mean([L['dn4'][s].mean() for s in SEEDS]):.5f}, 6-layer {np.mean([L['dn6'][s].mean() for s in SEEDS]):.5f}")
    # E004's seed 5 against the mean of its seeds 1-4, by bin
    d5 = np.array([r["dn6_s5"] - np.mean([r[f"dn6_{s}"] for s in SEEDS[:4]]) for r in dec])
    w5 = float(AUC["dn6"][4] - AUC["dn6"][:4].mean())
    lo = [f"{dec[i]['var']}:{dec[i]['bin']} {d5[i]:+.4f}" for i in np.argsort(d5)[:3]]
    hi = [f"{dec[i]['var']}:{dec[i]['bin']} {d5[i]:+.4f}" for i in np.argsort(d5)[-3:]]
    b5 = [r["dn6_s5"] - np.mean([r[f"dn6_{s}"] for s in SEEDS[:4]]) for r in gb]
    print(f"  E004 seed 5 minus the mean of seeds 1-4, within-bin AUC: whole split {w5:+.5f}; 130 decile bins {d5.min():+.4f} "
          f"to {d5.max():+.4f} (median {np.median(d5):+.4f}); same sign as the whole split in {(np.sign(d5) == np.sign(w5)).sum()}"
          f"/130; lowest {lo}; highest {hi}; b-tag bins " + "/".join(f"{x:+.4f}" for x in b5))
    # the same statistic for E003's leading seed (seed 2) against its other four, for scale
    d2 = np.array([r["dn4_s2"] - np.mean([r[f"dn4_{s}"] for s in SEEDS if s != "s2"]) for r in dec])
    w2 = float(AUC["dn4"][1] - np.delete(AUC["dn4"], 1).mean())
    print(f"  for scale, E003 seed 2 minus the mean of its other four: whole split {w2:+.5f}; bins {d2.min():+.4f} to "
          f"{d2.max():+.4f} (median {np.median(d2):+.4f}); same sign in {(np.sign(d2) == np.sign(w2)).sum()}/130")
    out["s5_vs_rest"] = {"whole": w5, "min": float(d5.min()), "median": float(np.median(d5)), "max": float(d5.max()),
                         "same_sign": int((np.sign(d5) == np.sign(w5)).sum()), "btag": [float(x) for x in b5]}
    out["e003_s2_vs_rest"] = {"whole": w2, "min": float(d2.min()), "median": float(np.median(d2)), "max": float(d2.max()),
                              "same_sign": int((np.sign(d2) == np.sign(w2)).sum())}
    out["bins"] = bins
    out["gain_per_input"] = per_var

    # ------------------------------------------------------------ 7. region of the score
    print("\n7. region of the score (five-seed means)")
    tpr = {d: np.array([tpr_at(y, S[d][s], FPR_POINTS) for s in SEEDS]) for d in DEPTHS}
    for i, f in enumerate(FPR_POINTS):
        print(f"  signal efficiency at background efficiency {f}: 4-layer {tpr['dn4'][:, i].mean():.4f} +- "
              f"{tpr['dn4'][:, i].std(ddof=1):.4f}, 6-layer {tpr['dn6'][:, i].mean():.4f} +- {tpr['dn6'][:, i].std(ddof=1):.4f} "
              f"({tpr['dn6'][:, i].mean() - tpr['dn4'][:, i].mean():+.4f})")
    bands = {}
    for a, b in FPR_BANDS:
        m6 = np.mean([band_auc(y, S["dn6"][s], a, b) for s in SEEDS])
        m4 = np.mean([band_auc(y, S["dn4"][s], a, b) for s in SEEDS])
        bands[f"{a}-{b}"] = float((m6 - m4) / whole)
    print("  share of the depth gain in AUC by background-efficiency band: " + ", ".join(f"{k} {v:.2f}" for k, v in bands.items()))
    idx, _ = quantile_bins(ens["dn4"], 10)
    share = [float(gain_ll[idx == b].sum() / gain_ll.sum() / (idx == b).mean()) for b in range(10)]
    print("  log-loss gain by decile of the 4-layer ensemble's score (share / uniform): " + " ".join(f"{x:.2f}" for x in share))
    out["score_region"] = {"tpr": {str(f): [float(tpr['dn4'][:, i].mean()), float(tpr['dn6'][:, i].mean())]
                                   for i, f in enumerate(FPR_POINTS)}, "band_share": bands, "ll_share_by_dn4_decile": share}

    # ------------------------------------------------------------ 8. generalization gap at fixed weights
    if not args.no_train_loss:
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        print(f"\n8. BCE over the 10M training rows at fixed weights ({device}) vs val BCE (the stop's final weights)")
        for d, runs in DEPTHS.items():
            gaps = []
            for s in SEEDS:
                tr = train_bce(runs[s], load_state(runs[s], "last")["model"], device)
                va = float(L[d][s].mean())
                out.setdefault("gen_gap", {}).setdefault(d, {})[s] = {"train": tr, "val": va}
                gaps.append(va - tr)
                print(f"  {d} {s}: train {tr:.5f} val {va:.5f} gap {va - tr:+.5f}")
            print(f"  {d}: gap five-seed mean {np.mean(gaps):+.5f} +- {np.std(gaps, ddof=1):.5f}")
        g6 = [out["gen_gap"]["dn6"][s]["val"] - out["gen_gap"]["dn6"][s]["train"] for s in SEEDS]
        g4 = [out["gen_gap"]["dn4"][s]["val"] - out["gen_gap"]["dn4"][s]["train"] for s in SEEDS]
        t6 = [out["gen_gap"]["dn6"][s]["train"] for s in SEEDS]
        t4 = [out["gen_gap"]["dn4"][s]["train"] for s in SEEDS]
        print(f"  6-layer minus 4-layer: train BCE {np.mean(t6) - np.mean(t4):+.5f}, val BCE "
              f"{np.mean([out['gen_gap']['dn6'][s]['val'] for s in SEEDS]) - np.mean([out['gen_gap']['dn4'][s]['val'] for s in SEEDS]):+.5f}, "
              f"gap {np.mean(g6) - np.mean(g4):+.5f}")

    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1, default=float) + "\n")
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""E003 (q005): the validation rule, the seed spread and where the five final models fail (validation only).

    python analysis/e003_val_slices.py [--json OUT] [--no-train-loss]

Five seeds of the paper protocol trained to the published length: the protocol checkpoint is the final weights at
the 2014-rule stop (eval/val.json, eval/val_scores.npz of baldi2014-dn-all-published/21642f2c1e-s1..s5); each seed's
control is its own epoch-200 checkpoint (eval/val_scores.npz of baldi2014-dn-all-200/e5ba492053-s1..s5). Seeds 1-2
are E002's runs, seeds 3-5 ran in q005. Extends analysis/e002_val_slices.py (two seeds) to five, with its helpers:
  1. checks: labels, stored AUCs against the saved scores, CPU recompute of last.pt against the saved MPS scores;
  2. E003's validation rule as registered: five-seed mean val AUC at the protocol checkpoint (+- SD), the paired
     gain over each seed's own epoch-200 checkpoint (per-seed DeLong), the paired t on the gains (df 4), the rule
     (mean gain > 0.0054 with paired p < 0.05), and the five-seed mean against 0.881 (one-sample t, descriptive);
  3. seed spread: SD with its 95% CI, one-sided F(4, 4) against the published SD 0.002 (descriptive: the
     registered spread readout is on test), each seed's standardized deviation, Grubbs' G, each seed against the
     other four (prediction t, df 3), and the paired DeLong difference of every pair of seeds at the stop and at
     epoch 200; where seeds 1 and 2 differ from seeds 3-5 by input region;
  4. seed agreement and the five-seed score ensemble (a diagnostic, not a model of the protocol);
  5. calibration (20 equal-count bins, ECE) at epoch 200 and at the stop, every seed;
  6. region of the input: AUC within deciles of the 13 continuous inputs and per b-tag multiplicity, the gain of
     each bin (stop minus epoch 200), the hardest bins at the stop, and each bin's share of the log-loss gain;
  7. region of the score: signal efficiency at fixed background efficiency, the share of the AUC gain from each
     band of background efficiency, and the log-loss gain by decile of the control's score;
  8. the 2014-rule stop against the post-April-2015 stop (paired DeLong), and EMA20 against live at the stop;
  9. generalization gap at fixed weights: BCE over the 10M training rows against the validation BCE.
Checkpoints and score files are only read; nothing is written into run directories. The test split is never read.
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

from labmind.metrics import roc_auc  # noqa: E402
from labmind.stats import auc_ci, delong_test  # noqa: E402

from higgs.data import PAPER_RANGES  # noqa: E402

SEEDS = ("s1", "s2", "s3", "s4", "s5")
NEW = ("s3", "s4", "s5")
CTRL = {s: ROOT / f"runs/baldi2014-dn-all-200/e5ba492053-{s}" for s in SEEDS}
ARM = {s: ROOT / f"runs/baldi2014-dn-all-published/21642f2c1e-{s}" for s in SEEDS}
RULE_GAIN = 0.0054          # E003's validation rule: mean paired gain > 0.0054 with paired p < 0.05
THRESHOLD = 0.881           # the five-seed val mean against 0.881 (one-sample t), descriptive
PUBLISHED_SD = 0.002        # Table 1 DN/complete, SD over 5 initializations (card arxiv:1402.4735)


def t_summary(v: np.ndarray, mu0: float = 0.0) -> dict:
    n = len(v)
    m, sd = float(v.mean()), float(v.std(ddof=1))
    se = sd / math.sqrt(n)
    t = (m - mu0) / se
    q = stats.t.ppf(0.975, n - 1)
    return {"n": n, "mean": m, "sd": sd, "se": se, "t": t, "df": n - 1, "p_two": float(2 * stats.t.sf(abs(t), n - 1)),
            "p_greater": float(stats.t.sf(t, n - 1)), "ci95": [m - q * se, m + q * se]}


def sd_ci(sd: float, n: int, conf: float = 0.95) -> list[float]:
    a = 1 - conf
    return [sd * math.sqrt((n - 1) / stats.chi2.ppf(1 - a / 2, n - 1)), sd * math.sqrt((n - 1) / stats.chi2.ppf(a / 2, n - 1))]


def grubbs_crit(n: int, alpha: float = 0.05) -> float:
    t = stats.t.ppf(1 - alpha / (2 * n), n - 2)
    return (n - 1) / math.sqrt(n) * math.sqrt(t * t / (n - 2 + t * t))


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
    S: dict[str, dict[str, np.ndarray]] = {}
    for s in SEEDS:
        c, a = saved_scores(CTRL[s], "val", y), saved_scores(ARM[s], "val", y)
        sa = json.loads((ARM[s] / "eval/val.json").read_text())
        sc = json.loads((CTRL[s] / "eval/val.json").read_text())
        assert sa["checkpoint"] == "final" and sc["checkpoint"] == "final" and sc["epoch"] == 200
        a_cpu = scores_from_state(ARM[s], load_state(ARM[s], "last")["model"], X)
        S[s] = {"control": c, "arm": a, "ema20": saved_scores(ARM[s], "val@ema20", y),
                "post2015": scores_from_state(ARM[s], load_state(ARM[s], "post2015")["model"], X)}
        chk = {"stored_arm": sa["auc"], "recomputed_arm": roc_auc(y, a), "stored_control": sc["auc"],
               "recomputed_control": roc_auc(y, c), "cpu_arm": roc_auc(y, a_cpu),
               "max_abs_diff_cpu_mps": float(np.abs(a - a_cpu).max()), "stop_epoch": sa["epoch"]}
        out.setdefault("checks", {})[s] = chk
        print(f"{s}: stop (epoch {sa['epoch']}) AUC stored {sa['auc']:.7f}, recomputed {chk['recomputed_arm']:.7f}, CPU "
              f"recompute of last.pt {chk['cpu_arm']:.7f} (max |score diff| vs saved MPS {chk['max_abs_diff_cpu_mps']:.1e});"
              f" epoch 200 stored {sc['auc']:.7f}, recomputed {chk['recomputed_control']:.7f}")

    # ------------------------------------------------------------ 2. the validation rule
    print("\n2. E003 validation rule (protocol checkpoint = final weights at the 2014-rule stop)")
    arm = np.array([out["checks"][s]["stored_arm"] for s in SEEDS])
    ctl = np.array([out["checks"][s]["stored_control"] for s in SEEDS])
    rows = []
    for s in SEEDS:
        ca = auc_ci(y, S[s]["arm"])
        t = delong_test(y, S[s]["control"], S[s]["arm"])
        rows.append({"seed": s, "epoch": out["checks"][s]["stop_epoch"], "control": out["checks"][s]["stored_control"],
                     "arm": ca["auc"], "arm_ci": [ca["ci_low"], ca["ci_high"]], **{f"gain_{k}": v for k, v in t.items()}})
        print(f"  {s}: epoch 200 {rows[-1]['control']:.6f} -> stop (epoch {rows[-1]['epoch']}) {ca['auc']:.6f} "
              f"[{ca['ci_low']:.4f}, {ca['ci_high']:.4f}]; paired gain {t['diff']:+.5f} +- {t['se']:.5f} "
              f"(95% CI [{t['diff'] - 1.96 * t['se']:+.5f}, {t['diff'] + 1.96 * t['se']:+.5f}], z {t['z']:.1f})")
    gains = arm - ctl
    tg = t_summary(gains)
    tg35 = t_summary(gains[2:])
    t_rule = (tg["mean"] - RULE_GAIN) / tg["se"]
    helps = tg["mean"] > RULE_GAIN and tg["p_two"] < 0.05
    ta = t_summary(arm, THRESHOLD)
    print(f"  five-seed val AUC at the stop {arm.mean():.6f} +- {arm.std(ddof=1):.6f} (SD); seeds 3-5 "
          f"{arm[2:].mean():.6f} +- {arm[2:].std(ddof=1):.6f}; epoch 200 {ctl.mean():.6f} +- {ctl.std(ddof=1):.6f}")
    print(f"  paired gain {tg['mean']:+.6f} +- {tg['sd']:.6f} (SD over seeds): paired t {tg['t']:.2f} (df 4), two-sided "
          f"p {tg['p_two']:.2e}, 95% CI [{tg['ci95'][0]:+.5f}, {tg['ci95'][1]:+.5f}]; seeds 3-5 alone {tg35['mean']:+.5f} "
          f"+- {tg35['sd']:.5f} (t {tg35['t']:.1f}, df 2, p {tg35['p_two']:.2e})")
    print(f"  RULE: mean gain {tg['mean']:+.5f} > {RULE_GAIN} and paired p {tg['p_two']:.1e} < 0.05 -> "
          f"{'TRAINING LENGTH HELPS ON VALIDATION' if helps else 'rule not met'}; (not registered: one-sided t of gain > "
          f"{RULE_GAIN}: t {t_rule:.1f}, df 4, p {stats.t.sf(t_rule, 4):.1e}; smallest per-seed gain {gains.min():+.5f})")
    print(f"  five-seed val mean against {THRESHOLD} (one-sample t, descriptive): t {ta['t']:.2f} (df 4), one-sided p "
          f"{ta['p_greater']:.3f}, two-sided p {ta['p_two']:.3f}, 95% t-interval [{ta['ci95'][0]:.5f}, {ta['ci95'][1]:.5f}]")
    out["rule"] = {"rows": rows, "arm_mean": float(arm.mean()), "arm_sd": float(arm.std(ddof=1)),
                   "control_mean": float(ctl.mean()), "control_sd": float(ctl.std(ddof=1)), "gain": tg,
                   "gain_seeds35": tg35, "helps": helps, "t_vs_rule_gain": t_rule, "vs_threshold": ta}

    # ------------------------------------------------------------ 3. seed spread
    print("\n3. seed spread at the protocol checkpoint (validation; the registered spread readout is on test)")
    sd = float(arm.std(ddof=1))
    Fv = sd ** 2 / PUBLISHED_SD ** 2
    p_f = float(stats.f.sf(Fv, 4, 4))
    z = (arm - arm.mean()) / sd
    G = float(np.abs(z).max())
    loo = {}
    for i, s in enumerate(SEEDS):
        rest = np.delete(arm, i)
        tp = (arm[i] - rest.mean()) / (rest.std(ddof=1) * math.sqrt(1 + 1 / len(rest)))
        loo[s] = {"rest_mean": float(rest.mean()), "rest_sd": float(rest.std(ddof=1)), "t_pred": float(tp),
                  "p_two": float(2 * stats.t.sf(abs(tp), len(rest) - 1))}
    print(f"  SD {sd:.5f}, 95% CI [{sd_ci(sd, 5)[0]:.5f}, {sd_ci(sd, 5)[1]:.5f}]; against the published {PUBLISHED_SD}: "
          f"variance ratio F {Fv:.2f}, one-sided p (F(4, 4) upper tail) {p_f:.2f}; seeds 3-5 alone SD "
          f"{arm[2:].std(ddof=1):.5f}, range {arm[2:].max() - arm[2:].min():.5f}")
    print(f"  standardized deviations (x - mean) / SD: " + ", ".join(f"{s} {v:+.2f}" for s, v in zip(SEEDS, z))
          + f"; Grubbs G {G:.2f} against the critical {grubbs_crit(5):.3f} (n 5, alpha 0.05, two-sided; the largest "
          f"possible G at n 5 is {4 / math.sqrt(5):.3f})")
    print("  each seed against the other four (prediction t, df 3, two-sided p, no multiplicity correction): " +
          "; ".join(f"{s} {v['t_pred']:+.2f} (p {v['p_two']:.3f}; others {v['rest_mean']:.5f} +- {v['rest_sd']:.5f})"
                    for s, v in loo.items()))
    # post hoc (chosen after seeing three seeds within 0.00025): how often the tightest three of five i.i.d. normal
    # values span at most this fraction of the five-value SD
    triples = [list(t) for t in itertools.combinations(range(5), 3)]
    tight = lambda v: np.stack([np.ptp(v[..., t], axis=-1) for t in triples], -1).min(-1) / v.std(ddof=1, axis=-1)
    r_obs = float(tight(arm[None, :])[0])
    p_tight = float((tight(np.random.default_rng(0).standard_normal((400_000, 5))) <= r_obs).mean())
    print(f"  post hoc: the tightest three seeds span {r_obs:.3f} five-seed SDs; i.i.d. normal seeds do so or tighter with "
          f"probability {p_tight:.3f} (400,000 simulated sets; a statistic chosen after seeing the data, a description only)")
    pairs = {}
    for k in ("arm", "control"):
        for a_, b_ in itertools.combinations(SEEDS, 2):
            pairs.setdefault(k, {})[f"{b_}-{a_}"] = delong_test(y, S[a_][k], S[b_][k])
    print("  pairwise paired DeLong at the stop (row minus column: diff +- se, z):")
    for a_, b_ in itertools.combinations(SEEDS, 2):
        t = pairs["arm"][f"{b_}-{a_}"]
        t0 = pairs["control"][f"{b_}-{a_}"]
        print(f"    {b_} - {a_}: stop {t['diff']:+.5f} +- {t['se']:.5f} (z {t['z']:+.1f}) | epoch 200 {t0['diff']:+.5f} +- "
              f"{t0['se']:.5f} (z {t0['z']:+.1f})")
    out["spread"] = {"sd": sd, "sd_ci95": sd_ci(sd, 5), "F": Fv, "p_F_one_sided": p_f, "z": dict(zip(SEEDS, z.tolist())),
                     "grubbs_G": G, "grubbs_crit": grubbs_crit(5), "loo": loo,
                     "pairs": {k: {p: {kk: v[kk] for kk in ("diff", "se", "z", "p")} for p, v in d.items()}
                               for k, d in pairs.items()},
                     "sd_seeds35": float(arm[2:].std(ddof=1)), "range_seeds35": float(arm[2:].max() - arm[2:].min()),
                     "posthoc_tightest_triple": {"span_in_sd": r_obs, "p_iid_normal": p_tight}}

    # ------------------------------------------------------------ 4. agreement and the five-seed ensemble
    print("\n4. seed agreement and the five-seed score ensemble (diagnostic only)")
    lg = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / np.clip(1 - p, 1e-7, 1))
    for k in ("control", "arm"):
        corr = [float(np.corrcoef(lg(S[a_][k]), lg(S[b_][k]))[0, 1]) for a_, b_ in itertools.combinations(SEEDS, 2)]
        dec = [float(((S[a_][k] > 0.5) != (S[b_][k] > 0.5)).mean()) for a_, b_ in itertools.combinations(SEEDS, 2)]
        pe = np.mean([S[s][k] for s in SEEDS], axis=0)
        best = max(SEEDS, key=lambda s: roc_auc(y, S[s][k]))
        te = delong_test(y, S[best][k], pe)
        ce = auc_ci(y, pe)
        print(f"  {k}: logit Pearson over the 10 pairs {min(corr):.4f}-{max(corr):.4f} (mean {np.mean(corr):.4f}); "
              f"decisions differ on {np.mean(dec):.4f} of events (mean over pairs); ensemble AUC {ce['auc']:.5f} "
              f"[{ce['ci_low']:.5f}, {ce['ci_high']:.5f}], minus the best seed ({best}) {te['diff']:+.5f} +- {te['se']:.5f} "
              f"(z {te['z']:.1f}), minus the five-seed mean AUC {ce['auc'] - np.mean([roc_auc(y, S[s][k]) for s in SEEDS]):+.5f}")
        out.setdefault("ensemble", {})[k] = {"corr_mean": float(np.mean(corr)), "corr_range": [min(corr), max(corr)],
                                             "decisions_differ": float(np.mean(dec)), "auc": ce, "best_seed": best,
                                             "minus_best": te}

    # ------------------------------------------------------------ 5. calibration
    print("\n5. calibration (20 equal-count bins of the score)")
    for s in SEEDS:
        txt = []
        for k in ("control", "arm"):
            r = reliability(y, S[s][k])
            out.setdefault("calibration", {}).setdefault(s, {})[k] = {"ece": r["ece"], "max_abs_dev": r["max_abs_dev"],
                                                                      "mean_p": float(S[s][k].mean()),
                                                                      "dev": [pm - ym for pm, ym, _ in r["bins"]]}
            dev = out["calibration"][s][k]["dev"]
            txt.append(f"{k} ECE {r['ece']:.4f}, max |dev| {r['max_abs_dev']:.4f}, mean p {S[s][k].mean():.4f}, dev "
                       f"{min(dev):+.3f} to {max(dev):+.3f}")
        print(f"  {s}: " + " | ".join(txt) + f" (observed {y.mean():.4f})")
    e = np.array([[out["calibration"][s][k]["ece"] for s in SEEDS] for k in ("control", "arm")])
    print(f"  ECE five-seed mean: epoch 200 {e[0].mean():.4f} (range {e[0].min():.4f}-{e[0].max():.4f}), stop "
          f"{e[1].mean():.4f} (range {e[1].min():.4f}-{e[1].max():.4f})")

    # ------------------------------------------------------------ 6. region of the input
    print("\n6. AUC within bins of the input (deciles; b-tags: number of jets with b-tag > 0, capped at 3; the validation split has 0, 1 or 2)")
    btag_cols = [F[f"jet{j}_btag"] for j in range(1, 5)]
    slices = {name: quantile_bins(X[:, F[name]])[0] for name in CONTINUOUS}
    slices["n_btag"] = np.minimum((X[:, btag_cols] > 0).sum(axis=1), 3)
    lc = {s: ll(y, S[s]["control"]) for s in SEEDS}
    la = {s: ll(y, S[s]["arm"]) for s in SEEDS}
    gain_ll = sum(lc[s] - la[s] for s in SEEDS) / len(SEEDS)
    whole = {s: roc_auc(y, S[s]["arm"]) - roc_auc(y, S[s]["control"]) for s in SEEDS}
    bins = []  # one row per (variable, bin)
    for name, idx in slices.items():
        for b in np.unique(idx):
            m = idx == b
            ym = y[m]
            row = {"var": name, "bin": int(b) + (1 if name != "n_btag" else 0), "n": int(m.sum()), "sig": float(ym.mean()),
                   **{f"c_{s}": roc_auc(ym, S[s]["control"][m]) for s in SEEDS},
                   **{f"a_{s}": roc_auc(ym, S[s]["arm"][m]) for s in SEEDS},
                   "share_ll": float(gain_ll[m].sum() / gain_ll.sum() / (m.sum() / N))}
            bins.append(row)
    dec = [r for r in bins if r["var"] != "n_btag"]
    assert len(dec) == 130
    for s in SEEDS:
        g = np.array([r[f"a_{s}"] - r[f"c_{s}"] for r in dec])
        c = np.array([r[f"c_{s}"] for r in dec])
        gb = [r[f"a_{s}"] - r[f"c_{s}"] for r in bins if r["var"] == "n_btag"]
        rec = {"gain_min": float(g.min()), "gain_median": float(np.median(g)), "gain_max": float(g.max()),
               "whole": whole[s], "n_positive": int((g > 0).sum()), "corr_gain_control_auc": float(np.corrcoef(c, g)[0, 1]),
               "btag_gain": [float(x) for x in gb]}
        out.setdefault("region_summary", {})[s] = rec
        print(f"  {s}: gain over the 130 decile bins {rec['gain_min']:+.4f} to {rec['gain_max']:+.4f} (median "
              f"{rec['gain_median']:+.4f}; whole split {whole[s]:+.4f}); bins with a gain {rec['n_positive']}/130; "
              f"correlation of the gain with the control's within-bin AUC {rec['corr_gain_control_auc']:+.2f}; b-tag "
              f"multiplicity " + "/".join(str(r["bin"]) for r in bins if r["var"] == "n_btag") + " gains " + "/".join(f"{x:+.4f}" for x in gb))
    mean_arm = np.array([np.mean([r[f"a_{s}"] for s in SEEDS]) for r in bins])
    order = np.argsort(mean_arm)
    print("  hardest bins at the stop (five-seed mean within-bin AUC; per seed s1..s5; mean epoch-200 AUC):")
    hard = []
    for i in order[:8]:
        r = bins[i]
        hard.append({"var": r["var"], "bin": r["bin"], "n": r["n"], "mean_arm": float(mean_arm[i]),
                     "arm": [r[f"a_{s}"] for s in SEEDS], "mean_control": float(np.mean([r[f"c_{s}"] for s in SEEDS]))})
        print(f"    {r['var']} bin {r['bin']} (n {r['n']:,}, signal fraction {r['sig']:.3f}): {mean_arm[i]:.4f} "
              f"({' '.join(f'{r[f'a_{s}']:.4f}' for s in SEEDS)}); epoch 200 {hard[-1]['mean_control']:.4f}")
    lo_rank = {s: [f"{bins[i]['var']}:{bins[i]['bin']}" for i in np.argsort([r[f'a_{s}'] for r in bins])[:3]] for s in SEEDS}
    print("  the three lowest bins per seed: " + "; ".join(f"{s} {v}" for s, v in lo_rank.items()))
    sh = np.array([r["share_ll"] for r in bins])
    sh_dec = np.array([r["share_ll"] for r in dec])
    print(f"  share of the five-seed log-loss gain per bin / its share of events: deciles {sh_dec.min():.2f}-"
          f"{sh_dec.max():.2f}; b-tag bins " + "/".join(f"{r['share_ll']:.2f}" for r in bins if r["var"] == "n_btag"))
    # where seeds 1 and 2 differ from seeds 3-5
    print("  seed 1 and seed 2 minus the mean of seeds 3-5, within-bin AUC at the stop (130 decile bins):")
    for s in ("s1", "s2"):
        d = np.array([r[f"a_{s}"] - np.mean([r[f"a_{t}"] for t in NEW]) for r in dec])
        w = roc_auc(y, S[s]["arm"]) - np.mean([roc_auc(y, S[t]["arm"]) for t in NEW])
        top = [f"{dec[i]['var']}:{dec[i]['bin']} {d[i]:+.4f}" for i in np.argsort(d)[:3]]
        bot = [f"{dec[i]['var']}:{dec[i]['bin']} {d[i]:+.4f}" for i in np.argsort(d)[-3:]]
        print(f"    {s}: whole split {w:+.5f}; bins {d.min():+.4f} to {d.max():+.4f} (median {np.median(d):+.4f}); same sign "
              f"as the whole split in {(np.sign(d) == np.sign(w)).sum()}/130; lowest {top}; highest {bot}")
        out.setdefault("seed_vs_new", {})[s] = {"whole": float(w), "min": float(d.min()), "median": float(np.median(d)),
                                                "max": float(d.max()), "same_sign": int((np.sign(d) == np.sign(w)).sum())}
    out["bins"] = bins
    out["hardest"] = hard

    # ------------------------------------------------------------ 7. region of the score
    print("\n7. region of the score")
    for s in SEEDS:
        tc, ta_ = tpr_at(y, S[s]["control"], FPR_POINTS), tpr_at(y, S[s]["arm"], FPR_POINTS)
        tot = whole[s]
        bands = [(a, b, band_auc(y, S[s]["arm"], a, b) - band_auc(y, S[s]["control"], a, b)) for a, b in FPR_BANDS]
        idx, _ = quantile_bins(S[s]["control"], 10)
        g = lc[s] - la[s]
        share = [float(g[idx == b].sum() / g.sum() / ((idx == b).mean())) for b in range(10)]
        print(f"  {s}: signal eff. at bkg eff. " + ", ".join(f"{f}: {c:.4f}->{t:.4f}" for f, c, t in zip(FPR_POINTS, tc, ta_))
              + " | share of the AUC gain by bkg-eff. band: " + ", ".join(f"{a}-{b} {d / tot:.2f}" for a, b, d in bands)
              + " | log-loss gain by control-score decile (share/uniform): " + " ".join(f"{x:.2f}" for x in share))
        out.setdefault("score_region", {})[s] = {"tpr": {str(f): [float(c), float(t)] for f, c, t in zip(FPR_POINTS, tc, ta_)},
                                                 "band_share": {f"{a}-{b}": d / tot for a, b, d in bands},
                                                 "ll_share_by_control_decile": share,
                                                 "ll_control": float(lc[s].mean()), "ll_arm": float(la[s].mean())}
    for f in ("0.01", "0.1"):
        v = np.array([out["score_region"][s]["tpr"][f] for s in SEEDS])
        print(f"  signal efficiency at background efficiency {f}, five-seed mean: {v[:, 0].mean():.4f} -> {v[:, 1].mean():.4f}")
    b = np.array([[out["score_region"][s]["band_share"][k] for k in out["score_region"]["s1"]["band_share"]] for s in SEEDS])
    print("  share of the AUC gain by band, five-seed mean: " + ", ".join(
        f"{k} {v:.2f}" for k, v in zip(out["score_region"]["s1"]["band_share"], b.mean(axis=0))))

    # ------------------------------------------------------------ 8. stop vs post-2015, EMA20 vs live
    print("\n8. the 2014-rule stop against the post-2015 stop, and EMA20 against live at the stop (paired DeLong)")
    for s in SEEDS:
        tp = delong_test(y, S[s]["post2015"], S[s]["arm"])
        te = delong_test(y, S[s]["arm"], S[s]["ema20"])
        print(f"  {s}: stop - post2015 {tp['diff']:+.5f} +- {tp['se']:.5f} (z {tp['z']:.1f}); ema20 - live {te['diff']:+.6f} "
              f"+- {te['se']:.6f} (z {te['z']:.1f})")
        out.setdefault("stop_vs", {})[s] = {"stop_minus_post2015": tp, "ema20_minus_live": te}

    # ------------------------------------------------------------ 9. generalization gap at fixed weights
    if not args.no_train_loss:
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        print(f"\n9. BCE over the 10M training rows at fixed weights ({device}) vs val BCE")
        for s in SEEDS:
            txt = []
            for k, d in (("control", CTRL[s]), ("arm", ARM[s])):
                tr = train_bce(d, load_state(d, "last")["model"], device)
                va = float(ll(y, S[s][k]).mean())
                out.setdefault("gen_gap", {}).setdefault(s, {})[k] = {"train": tr, "val": va}
                txt.append(f"{k} train {tr:.5f} val {va:.5f} gap {va - tr:+.5f}")
            print(f"  {s}: " + " | ".join(txt))

    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1, default=float) + "\n")
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

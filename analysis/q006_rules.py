"""q006 (E006-E010, the modern MLP screen): the registered decision rules on the final weights (validation only).

    python analysis/q006_rules.py [--json OUT]

Registered metric (E006, "Metric and fidelity", common to E006-E010): the val AUC of the final weights at the end of
the cosine schedule, `eval/val.json` (train.select: final), seeds 1 and 2 per arm. Not `labmind compare`'s "best"
column (the epoch with the highest val AUC, a selection on validation that the registration excludes). A
`stop_reason` of "early_stopping" at the last epoch is not an early stop (min_epochs = max_epochs).

For every run: checks (eval/val.json is the final checkpoint at max_epochs; its AUC equals the AUC recomputed from
eval/val_scores.npz and the last 'eval' record of metrics.jsonl), the final val AUC with its DeLong 95% CI, the val
loss, and the in-training peak (information only). For every record: its rule as written, applied to the 2-seed
means and the per-seed values; the effect as the difference of 2-seed means (Welch t, df, p, 95% CI) and per seed
(paired DeLong on the same 500k validation rows, seed k against seed k). E006 is also compared with E003 (the 4-layer
DN under the 2014 rule, five seeds), with active hours per seed. For E007 also (added 2026-12-14 after the q006 rigor
review): all four pairings of a learning-rate arm's seeds with the 2e-3 seeds, and per arm the DeLong standard error
of the difference between its own two seeds beside its 2-seed SD. Nothing is written into run directories; the test
split is never read.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from labmind.metrics import roc_auc
from labmind.stats import auc_ci, delong_test, student_t_ppf, welch_test

ROOT = Path(__file__).resolve().parents[1]
SEEDS = ("s1", "s2")
ARMS = {  # label: (run group, record)
    "control 5x512 lr 2e-3": ("modern-mlp-adamw/2e42d05b76", "E006"),
    "lr 1e-3": ("modern-mlp-adamw-lr1e-3/f036f28c2c", "E007"),
    "lr 4e-3": ("modern-mlp-adamw-lr4e-3/b3b31322e2", "E007"),
    "8x512": ("modern-mlp-adamw-8x512/313046bbf4", "E008"),
    "120 epochs": ("modern-mlp-adamw-120ep/6f10c8bd25", "E009"),
    "5x1024 lr 1e-3": ("modern-mlp-adamw-5x1024-lr1e-3/da618b206c", "E010"),
}
E003 = {f"s{k}": (ROOT / f"runs/baldi2014-dn-all-published/21642f2c1e-s{k}",
                  ROOT / f"runs/baldi2014-dn-all-200/e5ba492053-s{k}") for k in range(1, 6)}
E006_THRESHOLD_NOTE = "E003's five-seed mean minus its seed SD"


def run_dir(group: str, seed: str) -> Path:
    return ROOT / "runs" / f"{group}-{seed}"


def metrics(d: Path) -> list[dict]:
    return [json.loads(line) for line in open(d / "metrics.jsonl")]


def load_run(d: Path) -> dict:
    rec = json.loads((d / "eval/val.json").read_text())
    summ = json.loads((d / "summary.json").read_text())
    status = json.loads((d / "status.json").read_text())
    cfg_epochs = summ["epochs_completed"]
    z = np.load(d / "eval/val_scores.npz")
    y, s = z["y"].astype(np.uint8), z["score"].astype(np.float64)
    ev = [r for r in metrics(d) if r.get("kind") == "eval" and r.get("split") == "val"]
    assert rec["checkpoint"] == "final", f"{d}: eval/val.json is {rec['checkpoint']}, not final"
    assert rec["epoch"] == cfg_epochs == ev[-1]["epoch"], f"{d}: eval/val.json epoch {rec['epoch']} != last epoch"
    recomputed = roc_auc(y, s)
    assert abs(recomputed - rec["auc"]) < 1e-9, f"{d}: stored AUC {rec['auc']} != recomputed {recomputed}"
    assert abs(ev[-1]["auc"] - rec["auc"]) < 1e-9, f"{d}: last logged AUC {ev[-1]['auc']} != eval/val.json"
    aucs = np.array([r["auc"] for r in ev])
    return {"dir": d, "y": y, "scores": s, "auc": rec["auc"], "loss": rec["loss"], "ci": auc_ci(y, s),
            "epoch": rec["epoch"], "peak_auc": float(aucs.max()), "peak_epoch": int(aucs.argmax()) + 1,
            "active_h": status["active_seconds"] / 3600, "stop_reason": status.get("reason"),
            "unique_scores": int(np.unique(s).size)}


def mean_sd(v) -> tuple[float, float]:
    v = np.asarray(v, dtype=float)
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0


def effect(base: list[dict], arm: list[dict], paired: bool = True) -> dict:
    """Difference of means (arm - base), Welch, and per-seed paired DeLong (seed k of arm against seed k of base)."""
    mb, sb = mean_sd([r["auc"] for r in base])
    ma, sa = mean_sd([r["auc"] for r in arm])
    w = welch_test(mb, sb, len(base), ma, sa, len(arm))
    q = student_t_ppf(0.975, w["df"]) if math.isfinite(w["df"]) else 1.96
    out = {"base_mean": mb, "base_sd": sb, "arm_mean": ma, "arm_sd": sa, "diff": w["diff"], "se": w["se"],
           "t": w["t"], "df": w["df"], "p": w["p"], "ci95": [w["diff"] - q * w["se"], w["diff"] + q * w["se"]]}
    if paired:
        out["paired"] = []
        for rb, ra in zip(base, arm):
            assert np.array_equal(rb["y"], ra["y"])
            t = delong_test(rb["y"], rb["scores"], ra["scores"])
            out["paired"].append({"diff": t["diff"], "se": t["se"], "z": t["z"], "p": t["p"]})
    return out


def fmt_effect(e: dict) -> str:
    s = (f"{e['diff']:+.5f} (Welch t {e['t']:.1f}, df {e['df']:.1f}, p {e['p']:.2g}, 95% CI "
         f"[{e['ci95'][0]:+.4f}, {e['ci95'][1]:+.4f}])")
    if "paired" in e:
        s += "; per seed, paired DeLong: " + ", ".join(
            f"s{i + 1} {p['diff']:+.5f} +- {p['se']:.5f} (z {p['z']:.0f})" for i, p in enumerate(e["paired"]))
    return s


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", help="write the numbers to this file")
    args = ap.parse_args()
    R = {label: [load_run(run_dir(g, s)) for s in SEEDS] for label, (g, _) in ARMS.items()}
    out: dict = {"runs": {}, "rules": {}}

    print("Final weights (eval/val.json, registered metric); the peak is information only (selected on validation)")
    print("| arm | record | run | epochs | final val AUC [DeLong 95% CI] | final val loss | peak val AUC (epoch) | "
          "active h |")
    print("|---|---|---|---|---|---|---|---|")
    for label, (g, rec_id) in ARMS.items():
        for s, r in zip(SEEDS, R[label]):
            print(f"| {label} | {rec_id} | `{g}-{s}` | {r['epoch']} | {r['auc']:.5f} [{r['ci']['ci_low']:.4f}, "
                  f"{r['ci']['ci_high']:.4f}] | {r['loss']:.5f} | {r['peak_auc']:.5f} ({r['peak_epoch']}) | "
                  f"{r['active_h']:.2f} |")
            out["runs"][f"{g}-{s}"] = {k: r[k] for k in ("auc", "loss", "epoch", "peak_auc", "peak_epoch", "active_h",
                                                       "stop_reason", "unique_scores")} | {"ci": r["ci"]}
    print("\n2-seed means (final weights): " + "; ".join(
        f"{label} {mean_sd([r['auc'] for r in R[label]])[0]:.5f} +- {mean_sd([r['auc'] for r in R[label]])[1]:.5f}"
        for label in ARMS))
    for label in ("8x512",):
        print(f"  {label}: distinct score values in eval/val_scores.npz: "
              + ", ".join(str(r["unique_scores"]) for r in R[label]))

    # ---------------------------------------------------------------- E003 reference
    dn = []
    for s, (pub, ctl) in E003.items():
        v = json.loads((pub / "eval/val.json").read_text())
        z = np.load(pub / "eval/val_scores.npz")
        h = (json.loads((pub / "status.json").read_text())["active_seconds"]
             + json.loads((ctl / "status.json").read_text())["active_seconds"]) / 3600
        dn.append({"auc": v["auc"], "loss": v["loss"], "y": z["y"].astype(np.uint8),
                   "scores": z["score"].astype(np.float64), "active_h": h, "epoch": v["epoch"]})
    dn_m, dn_sd = mean_sd([r["auc"] for r in dn])
    thr = dn_m - dn_sd
    print(f"\nE003 (4-layer DN, 2014 rule): val AUC {dn_m:.5f} +- {dn_sd:.5f} (n 5), threshold {thr:.5f} "
          f"({E006_THRESHOLD_NOTE}); active hours per seed (epochs 1-200 + continuation) "
          + ", ".join(f"{r['active_h']:.2f}" for r in dn) + " (seeds 1-4 ran in parallel pairs, seed 5 alone)")

    # ---------------------------------------------------------------- E006
    ctl = R["control 5x512 lr 2e-3"]
    m6, sd6 = mean_sd([r["auc"] for r in ctl])
    e = effect(dn, ctl, paired=False)
    verdict = "matches the DN on validation" if m6 >= thr else "below the DN"
    print(f"\nE006 rule: 2-seed mean {m6:.5f} >= {thr:.4f}? -> {verdict.upper()}; against E003's mean "
          f"{fmt_effect(e)}; active hours {ctl[0]['active_h']:.2f} / {ctl[1]['active_h']:.2f} (beside q007) against "
          f"E003's {min(r['active_h'] for r in dn):.2f}-{max(r['active_h'] for r in dn):.2f}")
    out["rules"]["E006"] = {"mean": m6, "sd": sd6, "threshold": thr, "verdict": verdict, "vs_E003": e}

    # ---------------------------------------------------------------- E007
    r7 = {}
    for label in ("lr 1e-3", "lr 4e-3"):
        e = effect(ctl, R[label])
        both = min(r["auc"] for r in R[label]) > max(r["auc"] for r in ctl)
        beats = e["diff"] > 0.001 and both
        r7[label] = {"effect": e, "both_seeds_above_both": both, "beats_2e-3": beats}
        print(f"E007 {label}: mean {e['arm_mean']:.5f} vs 2e-3 {e['base_mean']:.5f}: {fmt_effect(e)}; "
              f"diff > 0.001: {e['diff'] > 0.001}; both seeds above both of E006's: {both} -> beats 2e-3: {beats}")
    supported = not any(v["beats_2e-3"] for v in r7.values())
    best_lr = max(("lr 1e-3", "lr 4e-3", "control 5x512 lr 2e-3"), key=lambda k: mean_sd([r["auc"] for r in R[k]])[0])
    print(f"E007 rule -> {'SUPPORTED' if supported else 'REFUTED'} (an arm beats 2e-3: "
          f"{[k for k, v in r7.items() if v['beats_2e-3']]}); highest 2-seed mean: {best_lr} (carried into the next batch)")
    out["rules"]["E007"] = {"arms": r7, "supported": supported, "carried_lr": best_lr}
    # how much two seeds can carry (added 2026-12-14, q006 rigor review): every pairing of an arm's seed with a 2e-3
    # seed, and, per arm, the DeLong SE of the difference between its two seeds on the same rows (validation-sampling
    # noise) beside the 2-seed SD (a seed SD below that SE is not an estimate of the seed variance)
    print("E007, all four seed pairings (arm seed i against 2e-3 seed j, paired DeLong on the same rows):")
    for label in ("lr 1e-3", "lr 4e-3"):
        pairs = []
        for si, ra in zip(SEEDS, R[label]):
            for sj, rb in zip(SEEDS, ctl):
                t = delong_test(rb["y"], rb["scores"], ra["scores"])
                pairs.append({"arm_seed": si, "base_seed": sj, "diff": t["diff"], "se": t["se"], "z": t["z"]})
        r7[label]["all_pairings"] = pairs
        print(f"  {label}: " + "; ".join(f"{p['arm_seed']} - 2e-3 {p['base_seed']} {p['diff']:+.5f} +- {p['se']:.5f} "
                                          f"(z {p['z']:.1f})" for p in pairs)
              + f"; range {min(p['diff'] for p in pairs):+.5f} to {max(p['diff'] for p in pairs):+.5f}, smallest |z| "
              f"{min(abs(p['z']) for p in pairs):.1f}")
    print("E007, seed 2 - seed 1 within each arm (paired DeLong on the same rows) against the 2-seed SD:")
    for label in ("control 5x512 lr 2e-3", "lr 1e-3", "lr 4e-3"):
        a, b = R[label]
        t = delong_test(a["y"], a["scores"], b["scores"])
        sd = mean_sd([r["auc"] for r in R[label]])[1]
        out["rules"]["E007"].setdefault("within_arm", {})[label] = {"diff": t["diff"], "se": t["se"], "z": t["z"],
                                                                     "sd_2seed": sd}
        print(f"  {label}: {t['diff']:+.5f} +- {t['se']:.5f} (z {t['z']:.1f}); 2-seed SD {sd:.5f}")

    # ---------------------------------------------------------------- E008-E010: the shared three-way rule
    for rec_id, label, base_label in (("E008", "8x512", "control 5x512 lr 2e-3"),
                                      ("E009", "120 epochs", "control 5x512 lr 2e-3"),
                                      ("E010", "5x1024 lr 1e-3", "lr 1e-3")):
        base = R[base_label]
        e = effect(base, R[label])
        both = min(r["auc"] for r in R[label]) > max(r["auc"] for r in base)
        if e["diff"] > 0.002 and both:
            v = "supported"
        elif e["diff"] < 0.0005:
            v = "refuted"
        else:
            v = "inconclusive"
        print(f"{rec_id} {label} vs {base_label}: mean {e['arm_mean']:.5f} vs {e['base_mean']:.5f}: {fmt_effect(e)}; "
              f"both seeds above both: {both} -> {v.upper()}")
        out["rules"][rec_id] = {"arm": label, "baseline": base_label, "effect": e, "both_seeds_above_both": both,
                                "verdict": v}

    # ---------------------------------------------------------------- information only: the peaks
    print("\nInformation only (not the registered metric): 2-seed mean of the in-training peak val AUC: " + "; ".join(
        f"{label} {mean_sd([r['peak_auc'] for r in R[label]])[0]:.5f} (epochs "
        f"{'/'.join(str(r['peak_epoch']) for r in R[label])})" for label in ARMS))
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

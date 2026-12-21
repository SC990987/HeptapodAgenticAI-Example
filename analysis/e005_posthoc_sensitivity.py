"""E005, post hoc: how its readings depend on the noise scale s and on the choice of pairs (validation rows only).

Not part of E005's registered rule. Written on 2026-12-21 after the registered readout
(`analysis/e005_probe_validation.py`, 07:28 CST) and its rigor review, which computed these numbers in a scratch
script and by hand; this script recomputes them so that the record and the report quote a committed source.

Sections of the output:
1. The noise scale: s (SD over E004's five seeds, n - 1, as registered), the chi-square(4) 95% interval of the true
   seed SD in units of s, and s computed with n instead of n - 1.
2. Margins: for each seed, the s (in units of the measured one) above which its pair (ii) reads converged, and its
   distance from the converged bound in DeLong SE; the range of s over which the registered prediction holds, and the
   fiducial probability (chi-square, df 4) that the true seed SD lies below that range.
3. The registered prediction re-read at other noise scales: the ends of the 95% interval, s with n, and E003's s.
4. E003's annealed pairs (the code check, `e005_code_check_e003.json`) in units of E003's s, beside E004's pair (ii).
5. Pairs on the learning-rate floor, scored from E004's snapshots: E-10/E (the hypothesis's "last two snapshots"),
   the registered E-20/E (a consistency check against the registered readout), and five pairs 20 epochs apart over
   the last 100 epochs.
6. The 20-epoch weight EMA minus the live weights at the stop (`metrics.jsonl`), in units of s: the lesson's EMA
   variant against the registered G thresholds (no z: the logs hold no scores).

Reads `runs/` (read-only) and the registered outputs; writes
`reports/E005-validate-the-late-checkpoint-weight-aver/tables/e005_posthoc_sensitivity.{txt,json}`.
Usage: python analysis/e005_posthoc_sensitivity.py [--skip-snapshots]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "3")

import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e005_probe_validation as P  # noqa: E402

ROOT = P.ROOT
OUT = P.OUT
DF = len(P.SEEDS) - 1
FLOOR_PAIRS = ((30, 10), (40, 20), (60, 40), (80, 60), (100, 80))  # (E - a, E - b): 20 epochs apart, on the floor


def chi2_interval(df: int = DF, level: float = 0.95) -> tuple[float, float]:
    """The interval of the true SD in units of the sample SD: sqrt(df / chi2 quantiles)."""
    lo = math.sqrt(df / stats.chi2.ppf(1 - (1 - level) / 2, df))
    hi = math.sqrt(df / stats.chi2.ppf((1 - level) / 2, df))
    return lo, hi


def fiducial_below(k: float, df: int = DF) -> float:
    """P(true SD < k s) under df s^2 / sigma^2 ~ chi2(df)."""
    return float(stats.chi2.sf(df / k ** 2, df))


def readings_at(per_seed: dict, s: float) -> dict[str, dict[str, str]]:
    return {seed: {p: P.reading(per_seed[seed][p]["G"], per_seed[seed][p]["z"], s) for p in ("i", "ii")}
            for seed in P.SEEDS}


def holds_range(per_seed: dict, s_hat: float) -> tuple[float | None, float | None]:
    """The factors k (s = k s_hat) at which the registered prediction holds, as (lowest, highest) bounds.

    The readings change only where k s crosses G / 0.25 or G / 0.05 of some pair, so the prediction is read just
    above and below every such point."""
    cuts = sorted({per_seed[seed][p]["G"] / c / s_hat for seed in P.SEEDS for p in ("i", "ii")
                   for c in (P.NOISY_G, P.CONVERGED_G) if per_seed[seed][p]["G"] > 0})
    probes = sorted({x * f for x in cuts for f in (1 - 1e-9, 1 + 1e-9)} | {1.0})
    ok = [k for k in probes if P.prediction(readings_at(per_seed, k * s_hat))["holds"]]
    if not ok:
        return None, None
    # the prediction holds on one interval around k = 1 here; report the cut points that bound it
    lo = max([c for c in cuts if c < min(ok) + 1e-6] or [0.0])
    hi = min([c for c in cuts if c > max(ok) - 1e-6] or [math.inf])
    return lo, hi


def ema20_gaps(per_seed: dict) -> dict[str, dict]:
    out = {}
    for seed in P.SEEDS:
        stop = per_seed[seed]["stop"]
        rec = None
        with open(ROOT / "runs" / P.RUNS[seed] / "metrics.jsonl") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("kind") == "eval" and r.get("split") == "val" and r.get("epoch") == stop:
                    rec = r
        if rec is None or rec.get("auc_ema20") is None:
            raise SystemExit(f"{seed}: no eval record with auc_ema20 at the stop epoch {stop}")
        out[seed] = {"epoch": stop, "auc": rec["auc"], "auc_ema20": rec["auc_ema20"],
                     "gap": rec["auc_ema20"] - rec["auc"]}
    return out


def snapshot_pairs(per_seed: dict, s_hat: float) -> list[dict]:
    from e001_val_slices import load_val

    X, y = load_val()
    X = np.require(X, dtype=np.float32, requirements=["C", "W"])
    if len(y) != P.VAL_ROWS:
        raise SystemExit(f"validation split has {len(y)} rows, not {P.VAL_ROWS}")
    rows = []
    for seed in P.SEEDS:
        run = P.RUNS[seed]
        d = ROOT / "runs" / run
        E = per_seed[seed]["E"]
        pairs = [("E-10/E (hypothesis wording)", E - 10, E), ("E-20/E (registered)", E - 20, E)]
        pairs += [("floor", E - a, E - b) for a, b in FLOOR_PAIRS]
        cache: dict[int, dict] = {}

        def w(e: int) -> dict:
            if e not in cache:
                cache[e] = P.load_weights(d / "checkpoints" / f"epoch_{e:04d}.pt", e, run)
            return cache[e]

        for label, ea, eb in pairs:
            r = P.probe(d, w(ea), w(eb), X, y)
            row = {"seed": seed, "label": label, "epochs": [ea, eb], "G": r["G"], "G_over_s": r["G"] / s_hat,
                   "z": r["z"], "se": r["se"], "reading": P.reading(r["G"], r["z"], s_hat)}
            rows.append(row)
            print(f"  {seed} {label:28s} {ea}/{eb}: G {r['G']:+.8f} (G/s {r['G'] / s_hat:.4f}) z {r['z']:.2f} "
                  f"-> {row['reading']}", flush=True)
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--skip-snapshots", action="store_true", help="omit section 5 (the CPU scoring of snapshots)")
    a = ap.parse_args(argv)
    t0 = time.time()
    reg = json.loads((OUT / "e005_probe_validation.json").read_text())
    ps = {r["seed"]: r for r in reg["per_seed"]}
    if sorted(ps) != sorted(P.SEEDS):
        raise SystemExit(f"registered readout covers seeds {sorted(ps)}, not {list(P.SEEDS)}")
    s_hat = reg["noise_scale"]["s"]
    vals = [reg["noise_scale"]["values"][k] for k in P.SEEDS]
    if abs(P.noise_scale(vals) - s_hat) > 1e-15:
        raise SystemExit("s does not recompute from the registered values")
    registered = {k: {p: ps[k][p]["reading"] for p in ("i", "ii")} for k in P.SEEDS}
    again = readings_at(ps, s_hat)
    if registered != again:
        raise SystemExit(f"readings at s differ from the registered readout: {registered} against {again}")
    lines = ["E005, post hoc (not part of the registered rule; validation rows only)", ""]
    res: dict = {"s": s_hat, "post_hoc": True}

    # 1. the noise scale
    lo, hi = chi2_interval()
    s_n = float(np.std(vals, ddof=0))
    res["s_interval_factors"] = [lo, hi]
    res["s_with_n"] = s_n
    lines += ["1. noise scale", f"  s = {s_hat:.7f} (SD n - 1 of {', '.join(f'{v:.6f}' for v in vals)})",
              f"  95% interval of the true seed SD (chi-square, df {DF}): {lo:.3f} s to {hi:.3f} s",
              f"  s with n instead of n - 1: {s_n:.7f} ({s_n / s_hat:.4f} s)", ""]

    # 2. margins
    lines.append("2. margins of pair (ii) against the converged bound G < 0.05 s")
    res["margins"] = {}
    for k in P.SEEDS:
        g, se = ps[k]["ii"]["G"], ps[k]["ii"]["se"]
        need = g / P.CONVERGED_G / s_hat
        dist_se = (P.CONVERGED_G * s_hat - g) / se
        res["margins"][k] = {"epochs": ps[k]["ii"]["epochs"], "G": g, "G_over_s": g / s_hat,
                             "converged_if_s_above": need, "bound_minus_G_in_se": dist_se}
        lines.append(f"  {k} {ps[k]['ii']['epochs'][0]}/{ps[k]['ii']['epochs'][1]}: G/s {g / s_hat:.4f}; converged "
                     f"while s > {need:.3f} s_hat; bound - G = {dist_se:.2f} DeLong SE")
    k_lo, k_hi = holds_range(ps, s_hat)
    res["prediction_holds_for_factors"] = [k_lo, k_hi]
    res["fiducial_true_sd_below_lower"] = fiducial_below(k_lo) if k_lo else None
    lines += [f"  the registered prediction holds for {k_lo:.3f} s_hat < s"
              + (f" <= {k_hi:.3f} s_hat" if k_hi is not None and math.isfinite(k_hi) else ""),
              f"  fiducial P(true seed SD < {k_lo:.3f} s_hat) = {res['fiducial_true_sd_below_lower']:.3f}", ""]

    # 3. the prediction at other scales
    lines.append("3. the registered prediction re-read at other noise scales")
    res["re_read"] = {}
    e003 = json.loads((OUT / "e005_code_check_e003.json").read_text())
    s_e003 = e003["noise_scale_exact"]
    for name, s in (("s_hat", s_hat), (f"{lo:.3f} s_hat (95% low)", lo * s_hat), (f"{hi:.3f} s_hat (95% high)", hi * s_hat),
                    ("s with n", s_n), ("E003's s", s_e003)):
        rd = readings_at(ps, s)
        pr = P.prediction(rd)
        res["re_read"][name] = {"s": s, "readings": rd, "holds": pr["holds"], "counts": pr["counts"]}
        lines.append(f"  {name:24s} s {s:.7f}: pair (i) noisy {pr['counts']['i']['noisy']}/5, pair (ii) converged "
                     f"{pr['counts']['ii']['converged']}/5 -> prediction {'holds' if pr['holds'] else 'fails'}"
                     + ("" if pr["holds"] else f" ({'; '.join(pr['reasons'])})"))
    lines.append("")

    # 4. E003's annealed pairs against E004's
    lines.append(f"4. annealed pairs in units of their own experiment's s (E003: s = {s_e003:.6f}; E004: {s_hat:.6f})")
    res["e003_stop_pairs"] = {}
    for row in e003["rows"]:
        b = row["B"]
        res["e003_stop_pairs"][row["seed"]] = {"epochs": b["epochs"], "G": b["G"], "G_over_s": b["G"] / s_e003}
    g3 = [v["G_over_s"] for v in res["e003_stop_pairs"].values()]
    g4 = [ps[k]["ii"]["G"] / s_hat for k in P.SEEDS]
    lines += ["  E003 " + ", ".join(f"{k} {v['epochs'][0]}/{v['epochs'][1]} {v['G_over_s']:.4f}"
                                   for k, v in res["e003_stop_pairs"].items()),
              f"  E003 range {min(g3):.4f}-{max(g3):.4f} s; E004 pair (ii) range {min(g4):.4f}-{max(g4):.4f} s", ""]

    # 5. pairs on the floor
    if not a.skip_snapshots:
        lines.append("5. pairs on the learning-rate floor, read at s_hat (snapshots of E004's runs, CPU, float32)")
        rows = snapshot_pairs(ps, s_hat)
        for r in rows:
            if r["label"].startswith("E-20/E"):
                g_reg = ps[r["seed"]]["ii"]["G"]
                if r["epochs"] != ps[r["seed"]]["ii"]["epochs"] or abs(r["G"] - g_reg) > 1e-12:
                    raise SystemExit(f"{r['seed']}: the registered pair does not reproduce ({r['G']} against {g_reg})")
        res["floor_pairs"] = rows
        for r in rows:
            lines.append(f"  {r['seed']} {r['label']:28s} {r['epochs'][0]}/{r['epochs'][1]}: G {r['G']:+.8f} "
                         f"(G/s {r['G_over_s']:.4f}) z {r['z']:.2f} -> {r['reading']}")
        alt = [r for r in rows if r["label"].startswith("E-10/E")]
        scan = [r for r in rows if not r["label"].startswith("E-10/E")]
        tally = {k: sum(r["reading"] == k for r in scan) for k in ("converged", "inconclusive", "noisy")}
        res["floor_tally"] = tally
        lines += [f"  E-10/E: {sum(r['reading'] == 'converged' for r in alt)} of 5 converged; the registered E-20/E "
                  f"and the five floor pairs per seed: {tally['converged']} of {len(scan)} converged, "
                  f"{tally['inconclusive']} inconclusive, {tally['noisy']} noisy", ""]

    # 6. EMA-20 minus live at the stop
    gaps = ema20_gaps(ps)
    res["ema20_minus_live_at_stop"] = gaps
    lines.append("6. 20-epoch weight EMA minus live weights at the stop (metrics.jsonl), against the G thresholds only")
    for k, g in gaps.items():
        ratio = g["gap"] / s_hat
        by_g = "noisy (if z > 3)" if ratio >= P.NOISY_G else ("converged" if ratio < P.CONVERGED_G else "inconclusive")
        g["gap_over_s"] = ratio
        g["by_G_thresholds"] = by_g
        lines.append(f"  {k} epoch {g['epoch']}: EMA-20 {g['auc_ema20']:.6f} - live {g['auc']:.6f} = {g['gap']:+.6f} "
                     f"({ratio:.3f} s) -> {by_g}")
    lines.append("")
    res["seconds"] = round(time.time() - t0, 1)
    lines.append(f"seconds {res['seconds']}")
    text = "\n".join(lines) + "\n"
    print(text)
    (OUT / "e005_posthoc_sensitivity.txt").write_text(text)
    (OUT / "e005_posthoc_sensitivity.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    print(f"wrote {OUT / 'e005_posthoc_sensitivity.txt'} and .json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

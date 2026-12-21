"""Overview numbers for the README and the summary deck, read from the project's records.

Reads recorded values only: the published results (benchmarks/higgs_baldi2014.yaml), the registered test
evaluations (memory/experiments/test_ledger.jsonl), E045's registered readout
(reports/E045-final-ensemble-q018-s-transformer-seeds/data/e045_test_readout.json), the run records
(memory/experiments/runs.jsonl), validation curves from runs/*/metrics.jsonl, the git history, and training rows
[0, 4M) of data/processed/X.npy for one histogram and the single-feature AUCs (the training split is [0, 10M); no
validation or test row is read). It trains and evaluates no model.

Writes docs/figures/overview-data.json (the numbers, with their sources) and docs/figures/results-overview.png.

Usage: .venv.nosync/bin/python analysis/overview_figures.py
"""
from __future__ import annotations

import json
import statistics
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/figures"
LEDGER = ROOT / "memory/experiments/test_ledger.jsonl"
E045 = ROOT / "reports/E045-final-ensemble-q018-s-transformer-seeds/data/e045_test_readout.json"
# Registered test evaluations: run-id prefix, checkpoint, reason prefix, number of seeds, what the model is.
LEDGER_GROUPS = {
    "E001": ("baldi2014-dn-all-200/e5ba492053-s", "final", "E001", 2, "the paper's deep network, stopped at 200 epochs"),
    "E003": ("baldi2014-dn-all-published/21642f2c1e-s", "final", "E003", 5, "reproduction of Table 1's deep network"),
    "E004": ("baldi2014-dn6-all-published/0e71ceec0f-s", "final", "E004", 5,
             "the paper's 5-hidden-layer network, trained here"),
    "E022": ("i002-final/e436bf34ef-s", "ema1_best", "E022", 5, "5x512 SiLU MLP, AdamW, weight EMA"),
    "E028": ("i003-final/1732524321-s", "ema1_best", "E028", 5, "the same MLP with BatchNorm"),
}
# Validation AUC per epoch (live weights): run folders without the seed, in training order (the reproduction's
# runs continue the 200-epoch runs through train.init_from), and seeds.
CURVES = {
    "reproduction": (("runs/baldi2014-dn-all-200/e5ba492053-s", "runs/baldi2014-dn-all-published/21642f2c1e-s"),
                     (1, 2, 3, 4, 5)),
    "mlp_5x512": (("runs/modern-mlp-adamw/2e42d05b76-s",), (1, 2)),
    "mlp_8x512": (("runs/modern-mlp-adamw-8x512/313046bbf4-s",), (1, 2)),
}
FIT_ROWS = (0, 2_000_000)  # training rows: histograms, and the binned likelihood ratio of each single feature
AUC_ROWS = (2_000_000, 4_000_000)  # other training rows, on which the single-feature AUCs are read
HISTOGRAMS = ("m_bb", "m_wwbb")


def ledger_group(rows: list[dict], prefix: str, checkpoint: str, reason: str, n: int) -> dict:
    hits = [r for r in rows if r["run_id"].startswith(prefix) and r["checkpoint"] == checkpoint
            and r["reason"].startswith(reason) and r["split"] == "test"]
    assert len(hits) == n, (prefix, len(hits))
    aucs = [float(r["metrics"]["auc"]) for r in hits]
    return {"mean": statistics.mean(aucs), "sd": statistics.stdev(aucs), "n": n, "aucs": aucs,
            "date_utc": min(r["at"] for r in hits), "runs": [r["run_id"] for r in hits]}


def val_curve(run_dir: Path) -> dict[int, float]:
    out: dict[int, float] = {}
    for line in (run_dir / "metrics.jsonl").open():
        r = json.loads(line)
        if r.get("kind") == "eval" and r.get("split") == "val" and "auc" in r:
            out[int(r["epoch"])] = float(r["auc"])  # the last line of an epoch wins (a resume may repeat one)
    return out


def curves() -> dict:
    out = {}
    for name, (stems, seeds) in CURVES.items():
        per_seed = {s: {e: a for st in stems for e, a in val_curve(ROOT / f"{st}{s}").items()} for s in seeds}
        out[name] = {"runs": [f"{st}{s}"[len("runs/"):] for s in seeds for st in stems],
                     "seeds": {str(s): {"epochs": sorted(c), "auc": [c[e] for e in sorted(c)]} for s, c in per_seed.items()},
                     "last_epoch": {str(s): max(c) for s, c in per_seed.items()}}
    rep = out["reproduction"]
    common = min(int(v) for v in rep["last_epoch"].values())
    rep["mean"] = {"epochs": list(range(1, common + 1)),
                   "auc": [statistics.mean(rep["seeds"][str(s)]["auc"][e - 1] for s in CURVES["reproduction"][1])
                           for e in range(1, common + 1)]}
    for s in CURVES["reproduction"][1]:
        assert rep["seeds"][str(s)]["epochs"][:common] == list(range(1, common + 1)), s
    return out


def binned_ratio_auc(x_fit, y_fit, x_ev, y_ev, bins: int = 100) -> float:
    """AUC of one feature's binned likelihood ratio: fit on one set of training rows, read on another."""
    inner = np.unique(np.quantile(x_fit, np.linspace(0, 1, bins + 1)))[1:-1]
    k = len(inner) + 1
    b_fit, b_ev = np.searchsorted(inner, x_fit, side="right"), np.searchsorted(inner, x_ev, side="right")
    s = np.bincount(b_fit[y_fit], minlength=k) + 1.0
    b = np.bincount(b_fit[~y_fit], minlength=k) + 1.0
    order = np.argsort((s / s.sum()) / (b / b.sum()))
    se = np.bincount(b_ev[y_ev], minlength=k)[order].astype(float)
    be = np.bincount(b_ev[~y_ev], minlength=k)[order].astype(float)
    below = np.cumsum(be) - be
    return float((se * (below + 0.5 * be)).sum() / (se.sum() * be.sum()))


def features(names: list[str]) -> dict:
    X = np.load(ROOT / "data/processed/X.npy", mmap_mode="r")
    y = np.load(ROOT / "data/processed/y.npy", mmap_mode="r")
    assert AUC_ROWS[1] <= 10_000_000  # training split only
    xf, yf = np.asarray(X[FIT_ROWS[0]:FIT_ROWS[1]]), np.asarray(y[FIT_ROWS[0]:FIT_ROWS[1]]).astype(bool)
    xe, ye = np.asarray(X[AUC_ROWS[0]:AUC_ROWS[1]]), np.asarray(y[AUC_ROWS[0]:AUC_ROWS[1]]).astype(bool)
    hist = {}
    for name in HISTOGRAMS:
        v = xf[:, names.index(name)]
        lo, hi = np.quantile(v, [0.005, 0.995])
        edges = np.linspace(lo, hi, 41)
        sig, _ = np.histogram(v[yf], bins=edges, density=True)
        bkg, _ = np.histogram(v[~yf], bins=edges, density=True)
        hist[name] = {"column": names.index(name), "edges": edges.tolist(),
                      "centers": ((edges[:-1] + edges[1:]) / 2).tolist(), "signal": sig.tolist(),
                      "background": bkg.tolist(), "rows": list(FIT_ROWS), "signal_rows": int(yf.sum())}
    single = {n: binned_ratio_auc(xf[:, i], yf, xe[:, i], ye) for i, n in enumerate(names)}
    return {"histograms": hist, "single_feature_auc": dict(sorted(single.items(), key=lambda kv: -kv[1])),
            "single_feature_rows": {"fit": list(FIT_ROWS), "read": list(AUC_ROWS), "bins": 100}}


def project_stats() -> dict:
    runs = [json.loads(l) for l in (ROOT / "memory/experiments/runs.jsonl").open() if l.strip()]
    return {"experiments": len(list((ROOT / "memory/experiments").glob("E*.md"))),
            "issues": len(list((ROOT / "memory/issues").glob("I*.md"))),
            "paper_cards": len(list((ROOT / "memory/literature/papers").glob("*.md"))),
            "lessons": len(list((ROOT / "memory/procedural/lessons").glob("*.md"))),
            "reports": len(list((ROOT / "reports").glob("*/README.md"))),
            "runs": len(runs), "gpu_hours": sum(float(r.get("active_seconds") or 0) for r in runs) / 3600,
            "devices": sorted({str(r.get("hardware")) for r in runs}),
            "test_evaluations": sum(1 for l in LEDGER.open() if l.strip())}


def timeline(ours: dict) -> dict:
    log = subprocess.run(["git", "-C", str(ROOT), "log", "--reverse", "--format=%aI"], capture_output=True,
                         text=True, check=True).stdout.split()
    start = datetime.fromisoformat(log[0])
    days = {k: (datetime.fromisoformat(v["date_utc"].replace("Z", "+00:00")) - start).total_seconds() / 86400
            for k, v in ours.items()}
    return {"first_commit": log[0], "days_from_first_commit_to_test": days}


def draw(results: list[dict], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, ink2, grid, axis = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
    ours, paper = "#f47230", "#a6a6a6"  # emphasis: labmind's models in one hue, the paper's in gray
    rs = sorted(results, key=lambda r: r["auc"])
    fig, ax = plt.subplots(figsize=(8.0, 4.2), dpi=200)
    ys = np.arange(len(rs))
    ax.barh(ys, [r["auc"] - 0.78 for r in rs], left=0.78, height=0.56,
            color=[ours if r["ours"] else paper for r in rs], zorder=2)
    for yv, r in zip(ys, rs):
        ax.text(r["auc"] + 0.0015, yv, r["text"], va="center", ha="left", fontsize=9.5, color=ink)
    ax.set_yticks(ys, [r["label"] for r in rs], fontsize=9.5, color=ink)
    ax.set_xlim(0.78, 0.925)
    ax.set_xlabel("test AUC (higher is better; the axis starts at 0.78)", fontsize=9, color=ink2)
    ax.tick_params(axis="x", colors=ink2, labelsize=8.5)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=grid, linewidth=0.8, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(axis)
    fig.text(0.012, 0.965, "Test AUC on the HIGGS benchmark", fontsize=12, color=ink, va="top")
    fig.text(0.012, 0.905, "Orange: trained in this project with labmind (selected on validation).  "
             "Gray: published by Baldi et al. (2014).", fontsize=8.5, color=ink2, va="top")
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    bench = {e["key"]: e for e in yaml.safe_load((ROOT / "benchmarks/higgs_baldi2014.yaml").read_text())["entries"]}
    names = json.loads((ROOT / "data/processed/manifest.json").read_text())["features"]
    rows = [json.loads(l) for l in LEDGER.open() if l.strip()]
    ours = {k: {**ledger_group(rows, *v[:4]), "what": v[4]} for k, v in LEDGER_GROUPS.items()}
    e45 = json.loads(E045.read_text())
    ours["E045"] = {"mean": e45["result"]["auc"], "delong_se": e45["result"]["delong_se"],
                    "seed_jackknife_se": e45["result"]["jackknife"]["se"], "n": 3,
                    "date_utc": e45["meta"]["written_at"], "what": "three object transformers with pair features"}
    paper = {k: {"value": bench[k]["value"], "std": bench[k].get("std"), "where": bench[k]["where"]}
             for k in ("bdt_low", "bdt_high", "bdt_all", "nn_low", "nn_high", "nn_all", "dn_low", "dn_high",
                       "dn_all", "dn6_all")}
    results = [
        {"label": "Boosted decision trees (paper)", "auc": paper["bdt_all"]["value"], "ours": False},
        {"label": "Shallow neural network (paper)", "auc": paper["nn_all"]["value"], "ours": False},
        {"label": "Deep network, 4 hidden layers (paper)", "auc": paper["dn_all"]["value"], "ours": False},
        {"label": "Best network, 5 hidden layers (paper)", "auc": paper["dn6_all"]["value"], "ours": False},
        {"label": "Reproduction of the paper's network", "auc": ours["E003"]["mean"], "ours": True},
        {"label": "Modern MLP with BatchNorm (5 seeds)", "auc": ours["E028"]["mean"], "ours": True},
        {"label": "Object transformer, average of 3 networks", "auc": ours["E045"]["mean"], "ours": True},
    ]
    for r in results:  # published values at their published precision, ours to three decimals
        r["text"] = str(r["auc"]) if not r["ours"] else f"{r['auc']:.3f}"
    data = {"paper": paper, "ours": ours, "chart": results, "curves": curves(), **features(names),
            "stats": project_stats(), "timeline": timeline(ours),
            "sources": {"paper": "benchmarks/higgs_baldi2014.yaml", "ours": "memory/experiments/test_ledger.jsonl; "
                        "E045: reports/E045-final-ensemble-q018-s-transformer-seeds/data/e045_test_readout.json",
                        "curves": "runs/<run>/metrics.jsonl, val evaluations of the live weights",
                        "features": "data/processed/X.npy training rows; see single_feature_rows"}}
    (OUT / "overview-data.json").write_text(json.dumps(data, indent=1) + "\n")
    draw(results, OUT / "results-overview.png")
    for k, v in ours.items():
        print(f"{k}: {v['mean']:.6f}" + (f" ± {v['sd']:.6f}" if "sd" in v else "") + f"  n={v['n']}"
              f"  day {data['timeline']['days_from_first_commit_to_test'][k]:.2f}  ({v['date_utc']})")
    print({k: (round(v, 1) if isinstance(v, float) else v) for k, v in data["stats"].items()})
    print("first commit", data["timeline"]["first_commit"])
    c = data["curves"]
    rep = c["reproduction"]
    print("reproduction: last epochs", rep["last_epoch"], f"mean val AUC at epoch 200 {rep['mean']['auc'][199]:.4f},"
          f" at epoch {rep['mean']['epochs'][-1]} {rep['mean']['auc'][-1]:.4f}")
    for k in ("mlp_5x512", "mlp_8x512"):
        print(k, {s: (v["epochs"][-1], round(v["auc"][-1], 4), round(min(v["auc"]), 4)) for s, v in c[k]["seeds"].items()})
    print("single-feature AUC, top 8:", {k: round(v, 4) for k, v in list(data["single_feature_auc"].items())[:8]})
    print("wrote docs/figures/overview-data.json and docs/figures/results-overview.png")


if __name__ == "__main__":
    main()

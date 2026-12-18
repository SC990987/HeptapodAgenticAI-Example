"""E030: I005's fix checked on the EMA checkpoints not yet read on independent training rows (registered readout).

Experiment record: memory/experiments/E030-i005-s-fix-checked-on-the-unexamined-ema.md (hypothesis and decision rule
written before this script ran). Issue: memory/issues/I005-batchnorm-ema-readouts-use-live-statistics.md, metric
`ema_readout_error`.

For q013's ten BatchNorm runs (E028: runs/i003-final/1732524321-s4..s8; E029: runs/i003-final-wd4e-2/ece0601371-s4..s8)
and their checkpoints ema5_best.pt, ema1.pt and ema5.pt (30), the script reads on the CPU:
  1. the val AUC and BCE with the checkpoint's stored BatchNorm statistics (re-estimated by the training code on the
     262,144 rows of numpy default_rng(20261216)), against the logged readout (summary.json ema.best.ema5 for
     ema5_best; eval/val@ema1.json and eval/val@ema5.json for the end-of-run EMAs): the precondition, within 1e-5;
  2. the val AUC and BCE with the statistics re-estimated on two independent draws, D (default_rng(20261224)) and E
     (default_rng(20261225)), 262,144 rows each from the 9,737,856 training rows outside the original ones, in the
     order drawn, batches of 1,024, cumulative averages with only the BatchNorm layers in training mode
     (src/higgs/ema.py BatchNormStats.reestimate, called on these rows);
  3. ema_readout_error = |AUC(stored) - AUC(draw)| for both draws; decision: supported if all 60 values are below
     1e-4, refuted otherwise, inconclusive if the precondition fails;
  4. the control (old code, reported beside the rule): at epoch 120, ema1.pt and ema5.pt with last.pt's running
     statistics (what WeightEMA.copy_to(..., buffers_from=model) produced), against the mean of draws D and E;
  5. for scale, one run's DeLong standard error of the val AUC of E028's kept 1-epoch EMAs (eval/val@ema1_best_scores.npz).
Figure: reports/I005-batchnorm-ema-readouts-use-live-statistics/figures/i005-readout-check.{png,pdf}.

Run directories are only read; no test file is opened (every read in a run directory goes through _guard) and no test
row is read: only training rows [0, 10M) and validation rows [10M, 10.5M) of data/processed.

Usage:
  python analysis/i005_readout_check.py --self-test          # the decision logic on made-up numbers
  python analysis/i005_readout_check.py --threads 3 --json <out.json>
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "3")  # before numpy and torch: q007 trains on the GPU

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from labmind import plots  # noqa: E402
from labmind.config import load_yaml  # noqa: E402
from labmind.metrics import roc_auc  # noqa: E402

from higgs.data import PAPER_RANGES  # noqa: E402
from higgs.ema import BN_ROWS_SEED, BatchNormStats, reestimation_rows  # noqa: E402
from higgs.model import build_model  # noqa: E402

RUNS = {"E028": "runs/i003-final/1732524321", "E029": "runs/i003-final-wd4e-2/ece0601371"}
SEEDS = (4, 5, 6, 7, 8)
STEMS = ("ema5_best", "ema1", "ema5")
DRAWS = {"D": 20261224, "E": 20261225}
N_ROWS, BATCH = 262_144, 1024
THRESHOLD = 1e-4  # E030's rule: every ema_readout_error below it
PRECONDITION = 1e-5  # stored statistics reproduce the logged readout
N_TRAIN = PAPER_RANGES["train"][1]
FIG = ROOT / "reports/I005-batchnorm-ema-readouts-use-live-statistics/figures/i005-readout-check"
T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - T0:6.0f} s] {msg}", file=sys.stderr, flush=True)


# ---------------------------------------------------------------- decision (E030's rule)
def decide(precondition_diffs: list[float], errors: list[float]) -> str:
    if any(not np.isfinite(d) or d > PRECONDITION for d in precondition_diffs):
        return "inconclusive"
    if any(not np.isfinite(e) or e >= THRESHOLD for e in errors):
        return "refuted"
    return "supported"


def self_test() -> int:
    assert decide([0.0, 9e-6], [1e-6, 9.9e-5]) == "supported"
    assert decide([0.0, 9e-6], [1e-6, 1e-4]) == "refuted"
    assert decide([0.0, 9e-6], [1e-6, 0.2]) == "refuted"
    assert decide([2e-5], [1e-6]) == "inconclusive"
    assert decide([0.0], [float("nan")]) == "refuted"
    assert decide([float("nan")], [1e-6]) == "inconclusive"
    y = np.array([0, 0, 1, 1, 0, 1], dtype=np.uint8)
    s = np.array([0.1, 0.4, 0.35, 0.8, 0.35, 0.35])
    assert abs(delong_se(y, s)[0] - roc_auc(y.astype(np.float64), s)) < 1e-12  # placements average to the AUC
    print("self-test passed: decision rule and DeLong placements on made-up numbers")
    return 0


# ---------------------------------------------------------------- files (read only; never a test file)
def _guard(path: Path) -> Path:
    assert "test" not in path.name, path
    return path


def run_dir(exp: str, s: int) -> Path:
    return ROOT / f"{RUNS[exp]}-s{s}"


def read_json(path: Path) -> dict:
    return json.loads(_guard(path).read_text())


def load_ckpt(d: Path, stem: str):
    """(network in eval mode with the checkpoint's stored statistics, payload)."""
    saved = torch.load(_guard(d / "checkpoints" / f"{stem}.pt"), map_location="cpu", weights_only=True)
    m = build_model(28, load_yaml(_guard(d / "config.yaml"))["model"])
    m.load_state_dict(saved["model"])
    m.eval()
    return m, saved


def ckpt_epoch(saved: dict) -> int:
    return int(saved["epoch"]) if "epoch" in saved else int(saved["state"]["epoch"])


def logged(d: Path, stem: str) -> tuple[float, float, int | None]:
    """(val AUC, val BCE, epoch or None) the training code logged for this checkpoint."""
    if stem == "ema5_best":
        b = read_json(d / "summary.json")["ema"]["best"]["ema5"]
        return float(b["auc"]), float(b["loss"]), int(b["epoch"])
    e = read_json(d / "eval" / f"val@{stem}.json")
    return float(e["auc"]), float(e["loss"]), None


# ---------------------------------------------------------------- data
_CACHE: dict = {}


def xy():
    if "xy" not in _CACHE:
        _CACHE["xy"] = (np.load(ROOT / "data/processed/X.npy", mmap_mode="r"),
                        np.load(ROOT / "data/processed/y.npy", mmap_mode="r"))
    return _CACHE["xy"]


def val_data() -> tuple[np.ndarray, np.ndarray]:
    if "val" not in _CACHE:
        X, y = xy()
        a, b = PAPER_RANGES["val"]
        _CACHE["val"] = (np.array(X[a:b], dtype=np.float32), np.asarray(y[a:b]).astype(np.float64))
    return _CACHE["val"]


def draw_rows(name: str) -> torch.Tensor:
    """Draw D or E: 262,144 training rows outside the original re-estimation rows, in the order drawn."""
    key = f"draw_{name}"
    if key not in _CACHE:
        orig = reestimation_rows(N_TRAIN, N_ROWS, BN_ROWS_SEED)
        keep = np.ones(N_TRAIN, dtype=bool)
        keep[orig] = False
        idx = np.random.default_rng(DRAWS[name]).choice(np.flatnonzero(keep), size=N_ROWS, replace=False)
        assert not np.isin(idx, orig).any() and idx.max() < N_TRAIN
        X, _ = xy()
        order = np.argsort(idx, kind="stable")
        rows = np.empty((N_ROWS, X.shape[1]), dtype=np.float32)
        rows[order] = np.asarray(X[idx[order]], dtype=np.float32)
        _CACHE[key] = torch.from_numpy(rows)
    return _CACHE[key]


# ---------------------------------------------------------------- numerics
def reestimate(model, rows: torch.Tensor) -> None:
    """BatchNormStats.reestimate (src/higgs/ema.py) on the given rows, as analysis/i003_final_diagnosis.py section 5."""
    bn = BatchNormStats.__new__(BatchNormStats)  # the class's own method, on rows of our choice
    bn.rows, bn.batch_size, bn.seed, bn.indices = int(rows.shape[0]), BATCH, None, None
    bn.device, bn.X = rows.device, rows
    bn.calls, bn.reused, bn.seconds, bn._last = 0, 0, 0.0, {}
    assert bn.rows % bn.batch_size == 0
    bn.reestimate(model)


@torch.no_grad()
def logits(m, X: np.ndarray, bs: int = 65536) -> np.ndarray:
    m.eval()
    return np.concatenate([m(torch.from_numpy(X[i:i + bs])).reshape(-1).double().numpy() for i in range(0, len(X), bs)])


def bce(y: np.ndarray, z: np.ndarray) -> float:
    return float(np.mean(np.logaddexp(0.0, z) - y * z))


def readout(m) -> tuple[float, float]:
    Xv, yv = val_data()
    z = logits(m, Xv)
    return float(roc_auc(yv, z)), bce(yv, z)


def delong_se(y: np.ndarray, s: np.ndarray) -> tuple[float, float]:
    """(AUC from the placements, DeLong standard error); ties count one half."""
    s = s.astype(np.float64)
    pos, neg = s[y == 1], s[y == 0]
    ps, ns = np.sort(pos), np.sort(neg)
    m, n = len(pos), len(neg)
    lo, hi = np.searchsorted(ns, pos, "left"), np.searchsorted(ns, pos, "right")
    v10 = (lo + 0.5 * (hi - lo)) / n
    lo, hi = np.searchsorted(ps, neg, "left"), np.searchsorted(ps, neg, "right")
    v01 = ((m - hi) + 0.5 * (hi - lo)) / m
    return float(v10.mean()), float(np.sqrt(v10.var(ddof=1) / m + v01.var(ddof=1) / n))


# ---------------------------------------------------------------- the check
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    torch.set_num_threads(args.threads)

    print("E030: EMA checkpoints of q013's BatchNorm runs read with their stored statistics and with statistics "
          "re-estimated on independent training rows (draws D and E, 262,144 rows each); val AUC and BCE on the 500,000 "
          "validation rows, CPU")
    print("| exp | seed | checkpoint | epoch | logged AUC | stored: AUC / BCE | stored - logged AUC | draw D: AUC / BCE | "
          "draw E: AUC / BCE | ema_readout_error D, E |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    res, pre, errs = {}, [], []
    for exp in RUNS:
        for s in SEEDS:
            d = run_dir(exp, s)
            for stem in STEMS:
                log(f"{exp} s{s} {stem}")
                m, saved = load_ckpt(d, stem)
                info = saved.get("bn_reestimate") or {}
                assert info.get("seed") == BN_ROWS_SEED and info.get("rows") == N_ROWS, (d, stem, info)
                lg_auc, lg_bce, lg_epoch = logged(d, stem)
                ep = ckpt_epoch(saved)
                if lg_epoch is not None:
                    assert ep == lg_epoch, (d, stem, ep, lg_epoch)
                r = {"epoch": ep, "logged": (lg_auc, lg_bce), "stored": readout(m)}
                for name in DRAWS:
                    reestimate(m, draw_rows(name))
                    r[name] = readout(m)
                r["error"] = {name: abs(r["stored"][0] - r[name][0]) for name in DRAWS}
                res[(exp, s, stem)] = r
                pre.append(abs(r["stored"][0] - lg_auc))
                errs.extend(r["error"].values())
                print(f"| {exp} | {s} | {stem} | {ep} | {lg_auc:.6f} | {r['stored'][0]:.6f} / {r['stored'][1]:.6f} | "
                      f"{r['stored'][0] - lg_auc:+.1e} | {r['D'][0]:.6f} / {r['D'][1]:.6f} | {r['E'][0]:.6f} / "
                      f"{r['E'][1]:.6f} | {r['error']['D']:.1e}, {r['error']['E']:.1e} |")

    verdict = decide(pre, errs)
    print(f"\nPrecondition: largest |stored - logged| val AUC {max(pre):.2e} (limit {PRECONDITION:.0e}, 30 checkpoints)")
    print(f"ema_readout_error with the fix: largest {max(errs):.2e}, median {np.median(errs):.2e} over {len(errs)} values "
          f"(30 checkpoints x 2 draws; threshold {THRESHOLD:.0e})")
    for stem in STEMS:
        v = [e for (exp, s, st), r in res.items() if st == stem for e in r["error"].values()]
        print(f"   {stem}: largest {max(v):.2e}")
    dbce = [abs(r["stored"][1] - r[k][1]) for r in res.values() for k in DRAWS]
    print(f"   val BCE, |stored - draw|: largest {max(dbce):.2e} (reported, not part of the rule)")
    print(f"E030 decision: {verdict}")

    print("\nControl (old code, reported beside the rule): the end-of-run EMAs with last.pt's running statistics, against "
          "the mean of draws D and E")
    print("| exp | seed | checkpoint | old code AUC | re-estimated AUC (mean of D, E) | ema_readout_error, old code |")
    print("|---|---|---|---|---|---|")
    old = {}
    for exp in RUNS:
        for s in SEEDS:
            d = run_dir(exp, s)
            live, _ = load_ckpt(d, "last")
            live_buf = {k: v for k, v in live.state_dict().items() if "running" in k or "num_batches" in k}
            assert live_buf, "no BatchNorm buffers in last.pt"
            for stem in ("ema1", "ema5"):
                m, _ = load_ckpt(d, stem)
                sd = m.state_dict()
                sd.update(live_buf)
                m.load_state_dict(sd)
                a, _ = readout(m)
                ref = float(np.mean([res[(exp, s, stem)][k][0] for k in DRAWS]))
                old[(exp, s, stem)] = (a, ref, abs(a - ref))
                print(f"| {exp} | {s} | {stem} | {a:.5f} | {ref:.5f} | {abs(a - ref):.5f} |")
    for exp in RUNS:
        for stem in ("ema1", "ema5"):
            v = [old[(exp, s, stem)][2] for s in SEEDS]
            print(f"   {exp} {stem}: old-code ema_readout_error {min(v):.5f} to {max(v):.5f}")

    ses = []
    for s in SEEDS:
        z = np.load(_guard(run_dir("E028", s) / "eval" / "val@ema1_best_scores.npz"))
        ses.append(delong_se(z["y"].astype(np.uint8), z["score"])[1])
    print(f"\nScale: DeLong SE of one run's val AUC, E028's kept 1-epoch EMAs, seeds 4-8: {min(ses):.6f} to {max(ses):.6f} "
          f"(threshold {THRESHOLD:.0e} = {THRESHOLD / np.mean(ses):.2f} of their mean)")

    with plots.style() as Figure:
        fig = Figure(figsize=(7.2, 3.6), layout="constrained")
        ax = fig.subplots()
        groups = [(exp, stem) for exp in RUNS for stem in STEMS]
        floor = 1e-8
        for gx, (exp, stem) in enumerate(groups):
            fix = [max(r["error"][k], floor) for (e, s, st), r in res.items() if e == exp and st == stem for k in DRAWS]
            jit = np.linspace(-0.12, 0.12, len(fix))
            ax.scatter(gx + jit, fix, s=14, color=plots.PALETTE[0], label="with the fix (draws D and E)" if gx == 0 else None)
            if stem != "ema5_best":
                o = [old[(exp, s, stem)][2] for s in SEEDS]
                ax.scatter(gx + np.linspace(-0.08, 0.08, len(o)), o, s=18, facecolors="none",
                           edgecolors=plots.BASELINE_COLOR, label="old code (live statistics)" if gx == 1 else None)
        ax.axhline(THRESHOLD, color=plots.PALETTE[1], lw=1.0, ls="--", label="E030's threshold, 1e-4")
        ax.set_yscale("log")
        ax.set_xticks(range(len(groups)), [f"{e}\n{st}" for e, st in groups])
        ax.set_ylabel("ema_readout_error (val AUC)")
        ax.legend(loc="center right", fontsize=7)
        plots.save(fig, str(FIG))
    print(f"\nFigure: {FIG.relative_to(ROOT)}.png and .pdf (errors below {floor:.0e} drawn at {floor:.0e})")

    if args.json:
        args.json.write_text(json.dumps({
            "decision": verdict, "precondition_max": max(pre), "error_max": max(errs), "error_median": float(np.median(errs)),
            "checkpoints": {f"{e}:{s}:{st}": r for (e, s, st), r in res.items()},
            "old_code": {f"{e}:{s}:{st}": v for (e, s, st), v in old.items()}, "delong_se_val": ses}, indent=1))
    log("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""I003's final models, E028 (BatchNorm before each SiLU, weight decay 2e-2) and E029 (the same at 4e-2), against E022
(no normalization, 2e-2): why the BatchNorm networks memorize late in the cosine anneal, and I005's post hoc check of
the kept EMA checkpoints. Validation only, on the CPU (3 threads: q007 trains on the GPU, which is never touched).

    .venv.nosync/bin/python analysis/i003_final_diagnosis.py [--threads 3] [--only 1,2,...] [--json OUT]
                                                              [--no-figures]

Runs (seeds 4-8, 120 epochs, full protocol data, the same initialization and row order per seed): E022
runs/i002-final/e436bf34ef-s*, E028 runs/i003-final/1732524321-s* (seed 7 with the step-level diagnostics.jsonl),
E029 runs/i003-final-wd4e-2/ece0601371-s*; for context E025's bed D (runs/i003-wd2e-2-bn/92e932d6a4-s1..s3) and bed C
(runs/i003-wd4e-2-bn/66abf80829-s1..s3), 40 epochs. The registered verdicts (analysis/i003_final_readout.py
--validation) are not recomputed or changed here.

Checkpoints: ema1_best / ema5_best (each weight EMA at its best val AUC, BatchNorm statistics re-estimated on 262,144
training rows), best (the live weights at their best val AUC, with their running statistics), es_trigger (the live
weights at the first MonitorBased trigger), last (the final weights, epoch 120), ema1 / ema5 (the EMAs at epoch 120,
statistics re-estimated). Every network is evaluated in eval mode with the statistics its checkpoint stores, unless a
section says it re-estimates them.

 0. Inputs and checks: run states, epochs, checkpoint epochs; val.json against the last val record; the CPU readout
    of every checkpoint against the logged value (section 2 computes them).
 1. Curves by epoch (metrics.jsonl 'eval' and 'train' records): live, EMA-1 and EMA-5 val AUC and val BCE, the
    running training BCE (mean of an epoch's 2,000-step records), the learning rate; per run the epochs and lr of
    the EMA-1 peak, EMA-5 peak, live peak and val BCE minima, the declines to epoch 120, the EMA-1 minus live val AUC
    over training, and the running training BCE's fall per ten epochs.
 2. Ranking or calibration, at every checkpoint of E022, E028 and E029: val AUC, val BCE, the val BCE after isotonic
    and after Platt recalibration fitted on one half of the validation rows and applied to the other (two folds,
    halves from default_rng(20261217)), the Platt slope (all rows), the logit SD; the fixed-weight training BCE and
    AUC on the 500,000 training rows of the registered readout (default_rng(20261213)) and the gaps. The BCE rise from
    the kept EMA (and from the live peak) to the final weights split into a ranking part (the rise of the recalibrated
    BCE) and a calibration part (the rest).
 3. Where the final weights fail, against the kept EMA and E022's kept checkpoint, on the 500,000 validation rows:
    a. deciles of a reference score (the mean logit of E028's five kept EMAs): BCE per decile and the share of the
       final weights' excess BCE; the AUC difference split by decile through the placement values (the DeLong
       components); the AUC within each decile;
    b. the 21 low-level against the 7 high-level features: the AUC and BCE lost when each group's columns are
       permuted jointly across rows (default_rng(20261218)), and the input-gradient sensitivity per feature and group
       (mean |d logit / d x| times the feature's SD, first 20,000 validation rows); per-feature permutation importance
       on the first 100,000 validation rows for E028 (final, kept EMA) and E022 (kept);
    c. deciles of the four most important features (by E028's kept EMAs' permutation importance): BCE and AUC per
       decile, final against kept;
    d. concentration over rows: the share of the excess BCE carried by the rows with the largest excess, and by the
       rows with large |logit|; the features along which the final-minus-EMA logit varies (correlation ratio).
 4. Mechanism:
    a. per hidden layer the Frobenius norm of the linear weights, the BatchNorm gains (mean |gain|, share below 1e-3)
       and the output scale (norm of the last layer's gains times the output weights), at every checkpoint;
    b. the angle each layer's weights turn through between checkpoints, the learning-rate integral over the same
       span, and the change of the validation logits (RMS) between the kept EMA and the final weights;
    c. seed 7 over training (diagnostics.jsonl, streamed): per epoch the windows' gradient-norm maxima and update RMS
       per weight matrix, the batch training BCE, and the probes' gain-off shares and logit SD;
    d. the norm of a scale-invariant weight matrix under torch's AdamW, |W_t+1|^2 = (1 - lr wd)^2 |W_t|^2 +
       lr^2 D rho_t^2 (rho_t the step's update RMS from the diagnostics, D the matrix size; the momentum's radial term,
       which makes the norm grow by (1 + 2 beta1 / (1 - beta1)) times the orthogonal noise term, cancels the factor
       (1 - beta1) / (1 + beta1) by which the EMA m_hat shrinks white-noise gradients, so each step adds
       lr^2 D rho^2), started at each seed's initialization; against the measured norms of E028 (wd 2e-2) and of
       E029 (wd 4e-2, with seed 7's rho: E029 has no diagnostics); the effective angular step lr sqrt(D) rho / |W| at
       the onsets of the decline;
    e. the AdamW state at last.pt: RMS of m_hat / (sqrt(v_hat) + eps) per weight matrix, against the windows' RMS of
       g / sqrt(v_hat) (seed 7): the ratio a white-noise gradient gives is sqrt((1 - beta1) / (1 + beta1)) = 0.229;
    f. the live weights (best, es_trigger, last) with their BatchNorm statistics re-estimated on fresh training rows
       (draw A of section 5) against their logged readouts; the EMA-1 minus live val AUC at the live peak epoch split
       into weight averaging and statistics.
 5. I005's post hoc check (memory/issues/I005-batchnorm-ema-readouts-use-live-statistics.md), for checkpoints/
    ema1_best.pt of the ten BatchNorm runs: the stored statistics on the CPU, the statistics re-estimated on the
    original rows (numpy default_rng(20261216), 262,144 rows, as training did), and on fresh rows drawn from the
    training rows outside the original ones: A and B, 262,144 rows each (default_rng(20261221), (20261222)), and C,
    2,097,152 rows (default_rng(20261223)), each in the order drawn, cumulative average in batches of 1,024 with only
    the BatchNorm layers in training mode (src/higgs/ema.py BatchNormStats.reestimate, called on these rows); against
    eval/val@ema1_best.json. What the old code would have logged: the EMA weights with the live network's running
    statistics of the same epoch, reconstructible only at epoch 120 (ema1.pt, ema5.pt with last.pt's buffers).
 6. Figures for reports/I003-deep-modern-mlp-collapses-to-constant/figures/: i003-final-curves (live, EMA-1 and EMA-5
    val AUC by epoch, means with +-1 SD bands, kept epochs marked) and i003-final-mechanism ((a) layer 3's weight
    norm at the checkpoints against the recursion of 4d; (b) layer 3's effective angular step by epoch, with the
    EMA-1 and live peaks marked and the step E028 would take with the norm held at its epoch-30 value; (c) the
    running training BCE by epoch; (d) the fixed-weight gap val - train BCE at the checkpoints of section 2).

Run directories are only read (never written); no test file is opened (every read in a run directory goes through
_guard) and no test row is read: only training rows [0, 10M) and validation rows [10M, 10.5M) of data/processed.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "3")  # before numpy and torch: q007 trains on the GPU

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy import special, stats  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from labmind import plots  # noqa: E402
from labmind.config import load_yaml  # noqa: E402
from labmind.metrics import roc_auc  # noqa: E402

from higgs.data import FEATURE_NAMES, PAPER_RANGES  # noqa: E402
from higgs.ema import BN_ROWS_SEED, BatchNormStats, batchnorm_layers, reestimation_rows  # noqa: E402
from higgs.model import build_model  # noqa: E402
from higgs.schedules import lr_at  # noqa: E402

SEEDS = (4, 5, 6, 7, 8)
EXPS = {"E022": "runs/i002-final/e436bf34ef", "E028": "runs/i003-final/1732524321",
        "E029": "runs/i003-final-wd4e-2/ece0601371"}
LABEL = {"E022": "E022 (no norm, wd 2e-2)", "E028": "E028 (BatchNorm, wd 2e-2)", "E029": "E029 (BatchNorm, wd 4e-2)"}
WD = {"E022": 2e-2, "E028": 2e-2, "E029": 4e-2}
BN_EXPS = ("E028", "E029")
SCREEN = {"bed D": ("runs/i003-wd2e-2-bn/92e932d6a4", 2e-2), "bed C": ("runs/i003-wd4e-2-bn/66abf80829", 4e-2)}
CKPTS = ("ema1_best", "ema5_best", "best", "es_trigger", "last", "ema1", "ema5")
LIVE = ("best", "es_trigger", "last")
SPE, EPOCHS, LR0 = 9765, 120, 4e-3  # steps per epoch (10M rows, batch 1024), epochs, peak lr
N_TRAIN = PAPER_RANGES["train"][1]
SUBSET_SEED, SUBSET_N = 20261213, 500_000  # the registered readout's fixed training rows
HALF_SEED = 20261217  # halves of the validation rows for held-out recalibration
PERM_SEED = 20261218  # the row permutation of the permutation importance
DRAWS = {"A": (20261221, 262_144), "B": (20261222, 262_144), "C": (20261223, 2_097_152)}  # fresh BatchNorm rows
GAIN_OFF = 1e-3
LOW, HIGH = list(range(21)), list(range(21, 28))
BETA1 = 0.9
WEIGHTS = [f"blocks.{i}.linear.weight" for i in range(5)] + ["out.weight"]
DIAG = ROOT / "runs/i003-final/1732524321-s7/diagnostics.jsonl"
FIG_DIR = ROOT / "reports/I003-deep-modern-mlp-collapses-to-constant/figures"
COLOR = {"E022": plots.BASELINE_COLOR, "E028": plots.PALETTE[0], "E029": plots.PALETTE[1]}

OUT: dict = {}  # numbers for --json
CACHE: dict = {}  # validation logits (float32) and other shared results


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


# ---------------------------------------------------------------- files (read only; never a test file)
def run_dir(exp: str, s: int) -> Path:
    return ROOT / f"{EXPS[exp]}-s{s}"


def rid(exp: str, s: int) -> str:
    return f"{EXPS[exp].split('/', 1)[1]}-s{s}"


def _guard(path: Path) -> Path:
    if "test" in path.name.lower():
        raise RuntimeError(f"refusing to read {path}: no test file is read by this script")
    return path


def read_json(path: Path) -> dict:
    return json.loads(_guard(path).read_text())


def read_metrics(d: Path) -> tuple[dict[int, dict], list[dict]]:
    """('eval' val records by epoch, 'train' records) of metrics.jsonl with labmind's resume rewinds."""
    recs: list[dict] = []
    for line in _guard(d / "metrics.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("kind") == "event" and r.get("event") == "resume":
            cut = int(r["from_step"])
            recs = [x for x in recs if x.get("kind") not in ("train", "eval") or int(x.get("step", 0)) <= cut]
        recs.append(r)
    ev = {int(r["epoch"]): r for r in recs if r.get("kind") == "eval" and r.get("split", "val") == "val"}
    tr = [r for r in recs if r.get("kind") == "train"]
    return ev, tr


def load_ckpt(d: Path, stem: str):
    """(network in eval mode with the checkpoint's stored statistics, payload)."""
    saved = torch.load(_guard(d / "checkpoints" / f"{stem}.pt"), map_location="cpu", weights_only=True)
    m = build_model(28, load_yaml(_guard(d / "config.yaml"))["model"])
    m.load_state_dict(saved["model"])
    m.eval()
    return m, saved


def ckpt_epoch(saved: dict) -> int:
    return int(saved["epoch"]) if "epoch" in saved else int(saved["state"]["epoch"])


# ---------------------------------------------------------------- data (training rows [0, 10M), validation rows)
_X = None


def xy_memmap():
    global _X
    if _X is None:
        _X = (np.load(ROOT / "data/processed/X.npy", mmap_mode="r"), np.load(ROOT / "data/processed/y.npy", mmap_mode="r"))
    return _X


def val_data() -> tuple[np.ndarray, np.ndarray]:
    if "val" not in CACHE:
        X, y = xy_memmap()
        a, b = PAPER_RANGES["val"]
        CACHE["val"] = (np.array(X[a:b], dtype=np.float32), np.asarray(y[a:b]).astype(np.float64))
    return CACHE["val"]


def train_subset() -> tuple[np.ndarray, np.ndarray]:
    """The registered readout's 500,000 training rows (analysis/q006_checkpoints.py: sorted)."""
    if "train" not in CACHE:
        X, y = xy_memmap()
        a, b = PAPER_RANGES["train"]
        rows = np.sort(np.random.default_rng(SUBSET_SEED).choice(np.arange(a, b), SUBSET_N, replace=False))
        CACHE["train"] = (np.array(X[rows], dtype=np.float32), np.asarray(y[rows]).astype(np.float64))
    return CACHE["train"]


def rows_in_order(idx: np.ndarray) -> np.ndarray:
    """Training rows ``idx`` (into [0, 10M)) in the order given, read with one sorted pass over the memmap."""
    X, _ = xy_memmap()
    order = np.argsort(idx, kind="stable")
    out = np.empty((len(idx), X.shape[1]), dtype=np.float32)
    out[order] = np.asarray(X[idx[order]], dtype=np.float32)
    return out


def bn_rows(name: str) -> torch.Tensor:
    """BatchNorm re-estimation rows: 'orig' (training's rows) or a fresh draw from the training rows outside them."""
    key = f"bn_{name}"
    if key not in CACHE:
        orig = reestimation_rows(N_TRAIN, 262_144, BN_ROWS_SEED)
        if name == "orig":
            idx = orig
        else:
            seed, n = DRAWS[name]
            keep = np.ones(N_TRAIN, dtype=bool)
            keep[orig] = False
            idx = np.random.default_rng(seed).choice(np.flatnonzero(keep), size=n, replace=False)
            assert not np.isin(idx, orig).any()
        CACHE[key] = torch.from_numpy(rows_in_order(idx))
    return CACHE[key]


# ---------------------------------------------------------------- numerics
@torch.no_grad()
def logits(m, X: np.ndarray, bs: int = 65536) -> np.ndarray:
    Xt = torch.from_numpy(X)
    return np.concatenate([m(Xt[i:i + bs]).double().numpy() for i in range(0, len(X), bs)])


def bce_rows(y: np.ndarray, z: np.ndarray) -> np.ndarray:
    return np.logaddexp(0.0, z) - y * z


def bce(y: np.ndarray, z: np.ndarray) -> float:
    return float(bce_rows(y, z).mean())


def halves(n: int) -> tuple[np.ndarray, np.ndarray]:
    perm = np.random.default_rng(HALF_SEED).permutation(n)
    return perm[: n // 2], perm[n // 2:]


def _bce_p(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return -(y * np.log(p) + (1 - y) * np.log1p(-p))


def platt_fit(y: np.ndarray, z: np.ndarray) -> tuple[float, float]:
    """(a, b) of the logistic recalibration sigmoid(a + b z), maximum likelihood (L-BFGS)."""
    from scipy.optimize import minimize

    def f(w):
        t = w[0] + w[1] * z
        return float((np.logaddexp(0.0, t) - y * t).mean())

    def g(w):
        p = 1.0 / (1.0 + np.exp(-np.clip(w[0] + w[1] * z, -700, 700)))
        return np.array([np.mean(p - y), np.mean((p - y) * z)])

    w = minimize(f, np.array([0.0, 1.0]), jac=g, method="L-BFGS-B").x
    return float(w[0]), float(w[1])


def recalibrated(y: np.ndarray, z: np.ndarray) -> dict:
    """Held-out recalibration: fitted on one half of the rows, applied to the other, both ways (two folds)."""
    from sklearn.isotonic import IsotonicRegression

    A, B = halves(len(y))
    p_iso, p_pl = np.empty_like(z), np.empty_like(z)
    for fit, app in ((A, B), (B, A)):
        p_iso[app] = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(z[fit], y[fit]).predict(z[app])
        a, b = platt_fit(y[fit], z[fit])
        p_pl[app] = special.expit(a + b * z[app])
    a, b = platt_fit(y, z)
    return {"iso": float(_bce_p(y, p_iso).mean()), "platt": float(_bce_p(y, p_pl).mean()), "slope": b,
            "intercept": a}


def placements(y: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """DeLong placement values: per positive the share of negatives below it, per negative the share of positives
    above it (ties count one half); AUC = mean of either. Returns arrays aligned with y == 1 and y == 0."""
    pos = y == 1
    r_all = stats.rankdata(z)
    r_pos = stats.rankdata(z[pos])
    r_neg = stats.rankdata(z[~pos])
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    v10 = (r_all[pos] - r_pos) / n_neg
    v01 = 1.0 - (r_all[~pos] - r_neg) / n_pos
    return v10, v01


def msd(v) -> tuple[float, float]:
    a = np.asarray(v, dtype=np.float64)
    return float(a.mean()), float(a.std(ddof=1)) if a.size > 1 else 0.0


def fmt_msd(v, spec: str = ".5f") -> str:
    m, s = msd(v)
    return f"{m:{spec}} ± {s:{spec}}"


def lr_curve() -> np.ndarray:
    """lr of every optimizer step (0-based), E022/E028/E029's cosine schedule (identical in the three configs)."""
    if "lr" not in CACHE:
        sched = load_yaml(_guard(run_dir("E028", 4) / "config.yaml"))["schedule"]["lr"]
        CACHE["lr"] = np.array([lr_at(t, t // SPE, LR0, sched, SPE, EPOCHS) for t in range(SPE * EPOCHS)])
    return CACHE["lr"]


def lr_integral(e1: int, e2: int) -> float:
    """Sum of the lr over the optimizer steps of epochs e1+1 .. e2 (after epoch e1's evaluation up to epoch e2's)."""
    return float(lr_curve()[e1 * SPE:e2 * SPE].sum())


def val_logits(exp: str, s: int, stem: str) -> np.ndarray:
    key = ("z", exp, s, stem)
    if key not in CACHE:
        m, _ = load_ckpt(run_dir(exp, s), stem)
        CACHE[key] = logits(m, val_data()[0]).astype(np.float32)
    return CACHE[key].astype(np.float64)


# ---------------------------------------------------------------- 0. inputs
def section0() -> None:
    print("\n0. Inputs and checks")
    print("| experiment | seed | run | state | epochs | live best epoch | es_trigger epoch | EMA-1 best epoch | "
          "EMA-5 best epoch | val.json AUC = last val record |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    info = {}
    for exp in EXPS:
        for s in SEEDS:
            d = run_dir(exp, s)
            st = read_json(d / "status.json")
            sm = read_json(d / "summary.json")
            ev, _ = read_metrics(d)
            vj = read_json(d / "eval/val.json")
            same = abs(vj["auc"] - ev[max(ev)]["auc"]) < 1e-12
            best = sm["ema"]["best"]
            info[(exp, s)] = {"best": sm["best"]["epoch"], "es": (sm.get("es_trigger") or {}).get("epoch"),
                              "ema1": best["ema1"]["epoch"], "ema5": best["ema5"]["epoch"]}
            print(f"| {exp} | {s} | {rid(exp, s)} | {st.get('state')} | {sm['epochs_completed']} | {sm['best']['epoch']} | "
                  f"{info[(exp, s)]['es']} | {best['ema1']['epoch']} | {best['ema5']['epoch']} | {'yes' if same else 'NO'} |")
            if exp in BN_EXPS:
                k = read_json(d / "eval/val@ema1_best.json")
                assert k["epoch"] == best["ema1"]["epoch"] and abs(k["auc"] - best["ema1"]["auc"]) < 1e-5, (exp, s)
    for name, (pat, _) in SCREEN.items():
        for s in (1, 2, 3):
            d = ROOT / f"{pat}-s{s}"
            sm = read_json(d / "summary.json")
            print(f"| {name} (E025) | {s} | {d.relative_to(ROOT / 'runs')} | {read_json(d / 'status.json').get('state')} | "
                  f"{sm['epochs_completed']} | {sm['best']['epoch']} | {(sm.get('es_trigger') or {}).get('epoch')} | - | - | - |")
    CACHE["info"] = info
    OUT["checkpoint_epochs"] = {f"{e}-s{s}": v for (e, s), v in info.items()}


# ---------------------------------------------------------------- 1. curves
def curves(exp_or_dir, s: int | None = None) -> dict:
    d = exp_or_dir if s is None else run_dir(exp_or_dir, s)
    key = ("curves", str(d))
    if key in CACHE:
        return CACHE[key]
    ev, tr = read_metrics(d)
    ep = np.array(sorted(ev))
    out = {"epoch": ep}
    for k in ("auc", "loss", "auc_ema1", "loss_ema1", "auc_ema5", "loss_ema5", "lr"):
        out[k] = np.array([ev[e].get(k, np.nan) for e in ep], dtype=np.float64)
    per = {}
    for r in tr:  # a 'train' record's 0-based epoch + 1 is the epoch being trained
        per.setdefault(int(r["epoch"]) + 1, []).append(float(r["loss"]))
    out["train"] = np.array([np.mean(per[e]) if e in per else np.nan for e in ep])
    CACHE[key] = out
    return out


def _first_arg(v: np.ndarray, highest: bool) -> int:
    return int(np.nanargmax(v) if highest else np.nanargmin(v))


def section1() -> None:
    print("\n1. Curves by epoch (metrics.jsonl): the decline's timing, relative to the learning rate and the peaks")
    print("   Running training BCE: mean of the epoch's four 2,000-step 'train' records (train mode, batch statistics);"
          " lr: of the epoch's last step; lr/peak against 4e-3.")
    print("\n1a. Means ± SD over seeds 4-8 every ten epochs")
    print("| exp | epoch | lr/peak | running train BCE | live AUC | live BCE | EMA-1 AUC | EMA-1 BCE | EMA-5 AUC | "
          "EMA-5 BCE | EMA-1 - live AUC |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for exp in EXPS:
        C = [curves(exp, s) for s in SEEDS]
        for e in (1, 5, 10, 20, 30, 40, 50, 60, 70, 75, 80, 85, 90, 95, 100, 105, 110, 115, 120):
            i = e - 1
            g = lambda k: [c[k][i] for c in C]  # noqa: E731
            print(f"| {exp} | {e} | {C[0]['lr'][i] / LR0:.3f} | {fmt_msd(g('train'), '.4f')} | {fmt_msd(g('auc'))} | "
                  f"{fmt_msd(g('loss'))} | {fmt_msd(g('auc_ema1'))} | {fmt_msd(g('loss_ema1'))} | "
                  f"{fmt_msd(g('auc_ema5'))} | {fmt_msd(g('loss_ema5'))} | "
                  f"{fmt_msd([c['auc_ema1'][i] - c['auc'][i] for c in C], '+.4f')} |")
    print("\n1b. Per run: peaks and minima (first epoch with the extreme value), lr/peak there, declines to epoch 120")
    print("| exp | seed | EMA-1 peak AUC (epoch, lr/peak) | EMA-5 peak | live peak | live BCE min (epoch) | "
          "EMA-1 BCE min (epoch) | live decline | EMA-1 decline | EMA-5 decline | running train BCE at EMA-1 peak / "
          "live peak / 120 |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    summ = {}
    total_lr = lr_integral(0, EPOCHS)
    for exp in EXPS:
        rows = []
        for s in SEEDS:
            c = curves(exp, s)
            i1, i5, il = _first_arg(c["auc_ema1"], True), _first_arg(c["auc_ema5"], True), _first_arg(c["auc"], True)
            ib, ib1 = _first_arg(c["loss"], False), _first_arg(c["loss_ema1"], False)
            r = {"ema1_peak": c["auc_ema1"][i1], "ema1_ep": int(c["epoch"][i1]), "ema1_lr": c["lr"][i1] / LR0,
                 "ema5_peak": c["auc_ema5"][i5], "ema5_ep": int(c["epoch"][i5]), "ema5_lr": c["lr"][i5] / LR0,
                 "live_peak": c["auc"][il], "live_ep": int(c["epoch"][il]), "live_lr": c["lr"][il] / LR0,
                 "bce_min_ep": int(c["epoch"][ib]), "bce_min": c["loss"][ib], "bce1_min_ep": int(c["epoch"][ib1]),
                 "live_decl": c["auc"][il] - c["auc"][-1], "ema1_decl": c["auc_ema1"][i1] - c["auc_ema1"][-1],
                 "ema5_decl": c["auc_ema5"][i5] - c["auc_ema5"][-1], "tr_e1": c["train"][i1], "tr_live": c["train"][il],
                 "tr_end": c["train"][-1], "lr_left_e1": lr_integral(int(c["epoch"][i1]), EPOCHS) / total_lr,
                 "lr_left_live": lr_integral(int(c["epoch"][il]), EPOCHS) / total_lr}
            rows.append(r)
            print(f"| {exp} | {s} | {r['ema1_peak']:.5f} ({r['ema1_ep']}, {r['ema1_lr']:.3f}) | {r['ema5_peak']:.5f} "
                  f"({r['ema5_ep']}, {r['ema5_lr']:.3f}) | {r['live_peak']:.5f} ({r['live_ep']}, {r['live_lr']:.3f}) | "
                  f"{r['bce_min']:.5f} ({r['bce_min_ep']}) | {r['bce1_min_ep']} | {r['live_decl']:+.5f} | "
                  f"{r['ema1_decl']:+.5f} | {r['ema5_decl']:+.5f} | {r['tr_e1']:.4f} / {r['tr_live']:.4f} / "
                  f"{r['tr_end']:.4f} |")
        summ[exp] = rows
    print("\n1c. Means ± SD over seeds")
    print("| exp | EMA-1 peak epoch | lr/peak there | share of the schedule's lr integral left after it | live peak "
          "epoch | lr/peak there | lr integral left | live decline | EMA-1 decline | EMA-5 decline | running train "
          "BCE fall from the EMA-1 peak to 120 |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for exp, rows in summ.items():
        g = lambda k: [r[k] for r in rows]  # noqa: E731
        print(f"| {exp} | {fmt_msd(g('ema1_ep'), '.1f')} | {fmt_msd(g('ema1_lr'), '.3f')} | "
              f"{fmt_msd(g('lr_left_e1'), '.3f')} | {fmt_msd(g('live_ep'), '.1f')} | {fmt_msd(g('live_lr'), '.3f')} | "
              f"{fmt_msd(g('lr_left_live'), '.3f')} | {fmt_msd(g('live_decl'))} | {fmt_msd(g('ema1_decl'))} | "
              f"{fmt_msd(g('ema5_decl'))} | {fmt_msd([r['tr_e1'] - r['tr_end'] for r in rows], '.4f')} |")
    print("\n1d. Running training BCE: fall per ten-epoch block (mean over seeds; positive: falling)")
    blocks = [(10, 20), (20, 30), (30, 40), (40, 50), (50, 60), (60, 70), (70, 80), (80, 90), (90, 100), (100, 110),
              (110, 120)]
    print("| exp | " + " | ".join(f"{a}-{b}" for a, b in blocks) + " |")
    print("|---|" + "---|" * len(blocks))
    for exp in EXPS:
        C = [curves(exp, s) for s in SEEDS]
        print(f"| {exp} | " + " | ".join(f"{np.mean([c['train'][a - 1] - c['train'][b - 1] for c in C]):.4f}"
                                         for a, b in blocks) + " |")
    print("\n1e. Screen beds at 40 epochs for context (E025, seeds 1-3; their EMA readouts used the live statistics, "
          "I005): live peak epoch, live decline to epoch 40")
    for name, (pat, _) in SCREEN.items():
        vals = []
        for s in (1, 2, 3):
            c = curves(ROOT / f"{pat}-s{s}")
            il = _first_arg(c["auc"], True)
            vals.append((int(c["epoch"][il]), c["lr"][il] / LR0, c["auc"][il] - c["auc"][-1]))
        print(f"   {name}: " + "; ".join(f"s{s} peak at {e} (lr/peak {f:.3f}), decline {dcl:+.5f}"
                                         for s, (e, f, dcl) in zip((1, 2, 3), vals)))
    OUT["section1"] = {exp: rows for exp, rows in summ.items()}
    CACHE["s1"] = summ


# ---------------------------------------------------------------- 2. ranking or calibration; fixed-weight gap
def checkpoint_measures(exp: str, s: int, stem: str) -> dict:
    key = ("cm", exp, s, stem)
    if key in CACHE:
        return CACHE[key]
    d = run_dir(exp, s)
    m, saved = load_ckpt(d, stem)
    Xv, yv = val_data()
    Xt, yt = train_subset()
    zv = logits(m, Xv)
    zt = logits(m, Xt)
    if stem in ("last", "ema1_best", "best", "ema5_best"):
        CACHE[("z", exp, s, stem)] = zv.astype(np.float32)
    rc = recalibrated(yv, zv)
    r = {"epoch": ckpt_epoch(saved), "val_auc": roc_auc(yv, zv), "val_bce": bce(yv, zv), "iso": rc["iso"],
         "platt": rc["platt"], "slope": rc["slope"], "logit_sd": float(zv.std()), "train_bce": bce(yt, zt),
         "train_auc": roc_auc(yt, zt)}
    r["gap"] = r["val_bce"] - r["train_bce"]
    r["auc_gap"] = r["train_auc"] - r["val_auc"]
    # the logged value of the same weights and statistics
    ev, _ = read_metrics(d)
    e = r["epoch"]
    logged = {"last": ("eval/val.json", "auc"), "ema1_best": ("eval/val@ema1_best.json", "auc"),
              "ema1": ("eval/val@ema1.json", "auc"), "ema5": ("eval/val@ema5.json", "auc")}
    if stem in logged:
        r["logged_auc"] = read_json(d / logged[stem][0])["auc"]
    elif stem == "ema5_best":
        r["logged_auc"] = read_json(d / "summary.json")["ema"]["best"]["ema5"]["auc"]
    else:  # best, es_trigger: the live val record of that epoch
        r["logged_auc"] = ev[e]["auc"]
    CACHE[key] = r
    return r


def section2() -> None:
    print("\n2. Ranking or calibration, and the fixed-weight train-val gap, at every checkpoint (CPU, eval mode, the "
          "checkpoint's own BatchNorm statistics; validation 500,000 rows; training 500,000 rows of default_rng(20261213))")
    print("   iso / Platt: val BCE after recalibration fitted on one half of the validation rows and applied to the "
          "other (two folds); slope: the Platt slope on all rows (below 1: overconfident).")
    worst = 0.0
    for exp in EXPS:
        print(f"\n2a. {LABEL[exp]}")
        print("| seed | checkpoint | epoch | val AUC | val BCE | iso BCE | Platt BCE | Platt slope | logit SD | train BCE "
              "| train AUC | gap val - train BCE | gap train - val AUC |")
        print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for stem in CKPTS:
            rows = []
            for s in SEEDS:
                log(f"section 2: {exp} s{s} {stem}")
                r = checkpoint_measures(exp, s, stem)
                worst = max(worst, abs(r["val_auc"] - r["logged_auc"]))
                rows.append(r)
                print(f"| {s} | {stem} | {r['epoch']} | {r['val_auc']:.5f} | {r['val_bce']:.5f} | {r['iso']:.5f} | "
                      f"{r['platt']:.5f} | {r['slope']:.3f} | {r['logit_sd']:.3f} | {r['train_bce']:.5f} | "
                      f"{r['train_auc']:.5f} | {r['gap']:+.5f} | {r['auc_gap']:+.5f} |")
            g = lambda k: [r[k] for r in rows]  # noqa: E731
            print(f"| mean | {stem} | {np.mean(g('epoch')):.1f} | {np.mean(g('val_auc')):.5f} | {np.mean(g('val_bce')):.5f} "
                  f"| {np.mean(g('iso')):.5f} | {np.mean(g('platt')):.5f} | {np.mean(g('slope')):.3f} | "
                  f"{np.mean(g('logit_sd')):.3f} | {np.mean(g('train_bce')):.5f} | {np.mean(g('train_auc')):.5f} | "
                  f"{np.mean(g('gap')):+.5f} | {np.mean(g('auc_gap')):+.5f} |")
    print(f"\n   Check: the CPU val AUC of every checkpoint against its logged value (eval files, summary.json, or the "
          f"live val record of its epoch): largest |difference| {worst:.2e}")
    print("\n2b. The BCE rise to the final weights, split: ranking (the rise of the held-out isotonic BCE) and calibration "
          "(the rest); the AUC loss is ranking by definition")
    print("| exp | from | seed | val AUC change | val BCE rise | ranking part (iso) | calibration part | calibration "
          "share | ranking part (Platt) |")
    print("|---|---|---|---|---|---|---|---|---|")
    dec = {}
    for exp in EXPS:
        for frm in ("ema1_best", "best"):
            rows = []
            for s in SEEDS:
                a, b = checkpoint_measures(exp, s, frm), checkpoint_measures(exp, s, "last")
                dv, di, dp = b["val_bce"] - a["val_bce"], b["iso"] - a["iso"], b["platt"] - a["platt"]
                rows.append((b["val_auc"] - a["val_auc"], dv, di, dv - di, (dv - di) / dv if dv else float("nan"), dp))
                print(f"| {exp} | {frm} | {s} | {rows[-1][0]:+.5f} | {dv:+.5f} | {di:+.5f} | {dv - di:+.5f} | "
                      f"{rows[-1][4]:.2f} | {dp:+.5f} |")
            arr = np.array(rows)
            print(f"| {exp} | {frm} | mean | {arr[:, 0].mean():+.5f} | {arr[:, 1].mean():+.5f} | {arr[:, 2].mean():+.5f} | "
                  f"{arr[:, 3].mean():+.5f} | {arr[:, 3].sum() / arr[:, 1].sum():.2f} | {arr[:, 5].mean():+.5f} |")
            dec[f"{exp}:{frm}"] = arr.tolist()
    OUT["section2"] = {f"{e}:{s}:{k}": {kk: v for kk, v in CACHE[("cm", e, s, k)].items()} for e in EXPS
                       for s in SEEDS for k in CKPTS if ("cm", e, s, k) in CACHE}
    OUT["section2_decomposition"] = dec


# ---------------------------------------------------------------- 3. where the final weights fail
def section3() -> None:
    print("\n3. Where the final weights fail (validation rows only)")
    Xv, yv = val_data()
    pos = yv == 1
    ref = np.mean([val_logits("E028", s, "ema1_best") for s in SEEDS], axis=0)
    edges = np.quantile(ref, np.linspace(0, 1, 11))
    dec = np.clip(np.searchsorted(edges, ref, side="right") - 1, 0, 9)
    models = [("E028", "last"), ("E028", "ema1_best"), ("E029", "last"), ("E029", "ema1_best"), ("E022", "last"),
              ("E022", "ema1_best")]
    Z = {(e, k): {s: val_logits(e, s, k) for s in SEEDS} for e, k in models}
    print("\n3a. Deciles of the reference score (mean logit of E028's five kept EMAs; decile 1 lowest). Mean BCE per "
          "row over seeds 4-8")
    print("| decile | rows | positive share | E028 final | E028 kept | E028 excess | excess / kept | share of E028's "
          "excess | E029 final | E029 kept | E029 excess | excess / kept | share of E029's excess | E022 final | "
          "E022 kept |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    B = {mk: np.mean([bce_rows(yv, Z[mk][s]) for s in SEEDS], axis=0) for mk in models}
    tot28 = (B[("E028", "last")] - B[("E028", "ema1_best")]).sum()
    tot29 = (B[("E029", "last")] - B[("E029", "ema1_best")]).sum()
    deciles = []
    for k in range(10):
        sel = dec == k
        b = {mk: B[mk][sel].mean() for mk in models}
        ex28 = (B[("E028", "last")][sel] - B[("E028", "ema1_best")][sel]).sum()
        ex29 = (B[("E029", "last")][sel] - B[("E029", "ema1_best")][sel]).sum()
        deciles.append({"rows": int(sel.sum()), "pos": float(yv[sel].mean()), "share28": ex28 / tot28,
                        "share29": ex29 / tot29, **{f"{e}:{c}": float(v) for (e, c), v in b.items()}})
        print(f"| {k + 1} | {sel.sum():,} | {yv[sel].mean():.3f} | {b[('E028', 'last')]:.4f} | {b[('E028', 'ema1_best')]:.4f} "
              f"| {b[('E028', 'last')] - b[('E028', 'ema1_best')]:+.4f} | "
              f"{b[('E028', 'last')] / b[('E028', 'ema1_best')] - 1:+.3f} | {ex28 / tot28:.3f} | {b[('E029', 'last')]:.4f} | "
              f"{b[('E029', 'ema1_best')]:.4f} | {b[('E029', 'last')] - b[('E029', 'ema1_best')]:+.4f} | "
              f"{b[('E029', 'last')] / b[('E029', 'ema1_best')] - 1:+.3f} | {ex29 / tot29:.3f} | "
              f"{b[('E022', 'last')]:.4f} | {b[('E022', 'ema1_best')]:.4f} |")
    print(f"   total excess BCE (mean over rows): E028 {tot28 / len(yv):+.5f}, E029 {tot29 / len(yv):+.5f}")
    print("\n   The AUC change final minus kept EMA split by decile (placement values, mean over seeds): from the "
          "positives' side (each positive's share of negatives ranked below it) and the negatives' side; each side sums "
          "to the AUC change. Beside it, the AUC within the decile.")
    print("| decile | E028 via positives | E028 via negatives | E029 via positives | E029 via negatives | E028 AUC within "
          "(final / kept) | E029 AUC within (final / kept) | E022 AUC within (final / kept) |")
    print("|---|---|---|---|---|---|---|---|")
    contrib = {}
    for exp in BN_EXPS:
        cp, cn = np.zeros((len(SEEDS), 10)), np.zeros((len(SEEDS), 10))
        for j, s in enumerate(SEEDS):
            f10, f01 = placements(yv, Z[(exp, "last")][s])
            k10, k01 = placements(yv, Z[(exp, "ema1_best")][s])
            dp, dn = dec[pos], dec[~pos]
            for k in range(10):
                cp[j, k] = (f10 - k10)[dp == k].sum() / pos.sum()
                cn[j, k] = (f01 - k01)[dn == k].sum() / (~pos).sum()
        contrib[exp] = (cp.mean(0), cn.mean(0), cp.sum(1), cn.sum(1))
    within = {}
    for exp in EXPS:
        within[exp] = np.zeros((2, 10))
        for k in range(10):
            sel = dec == k
            for i, ck in enumerate(("last", "ema1_best")):
                within[exp][i, k] = np.mean([roc_auc(yv[sel], Z[(exp, ck)][s][sel]) for s in SEEDS])
    for k in range(10):
        print(f"| {k + 1} | {contrib['E028'][0][k]:+.5f} | {contrib['E028'][1][k]:+.5f} | {contrib['E029'][0][k]:+.5f} | "
              f"{contrib['E029'][1][k]:+.5f} | {within['E028'][0, k]:.4f} / {within['E028'][1, k]:.4f} | "
              f"{within['E029'][0, k]:.4f} / {within['E029'][1, k]:.4f} | {within['E022'][0, k]:.4f} / "
              f"{within['E022'][1, k]:.4f} |")
    for exp in BN_EXPS:
        print(f"   {exp}: AUC change per seed (via positives = via negatives = the AUC difference): "
              + ", ".join(f"s{s} {a:+.5f}" for s, a in zip(SEEDS, contrib[exp][2])))

    # b. low-level against high-level features
    print("\n3b. The 21 low-level against the 7 high-level features")
    print("   Joint permutation of a group's columns across all 500,000 validation rows (one permutation, "
          "default_rng(20261218)): val AUC lost and val BCE gained. Input-gradient sensitivity: mean over the first "
          "20,000 validation rows of |d logit / d x_j| times x_j's SD, summed over the group (share of the total).")
    perm = np.random.default_rng(PERM_SEED).permutation(len(yv))
    sd = Xv.std(axis=0)
    print("| exp | checkpoint | val AUC | AUC lost, low permuted | AUC lost, high permuted | BCE gained, low | "
          "BCE gained, high | sensitivity, low | sensitivity, high | low share of sensitivity |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    sens_all = {}
    grp = {}
    for e, k in models:
        rows = []
        for s in SEEDS:
            log(f"section 3b: {e} s{s} {k}")
            m, _ = load_ckpt(run_dir(e, s), k)
            z0 = Z[(e, k)][s]
            a0, b0 = roc_auc(yv, z0), bce(yv, z0)
            out = [a0]
            res = {}
            for name, cols in (("low", LOW), ("high", HIGH)):
                Xp = Xv.copy()
                Xp[:, cols] = Xv[perm][:, cols]
                zp = logits(m, Xp)
                res[name] = (a0 - roc_auc(yv, zp), bce(yv, zp) - b0)
                del Xp
            x = torch.from_numpy(Xv[:20000].copy()).requires_grad_(True)
            m(x).sum().backward()
            sens = (x.grad.abs().mean(0).numpy() * sd).astype(np.float64)
            sens_all[(e, k, s)] = sens
            rows.append((a0, res["low"][0], res["high"][0], res["low"][1], res["high"][1], sens[LOW].sum(),
                         sens[HIGH].sum(), sens[LOW].sum() / sens.sum()))
        arr = np.array(rows)
        grp[f"{e}:{k}"] = arr.tolist()
        print(f"| {e} | {k} | {arr[:, 0].mean():.5f} | {fmt_msd(arr[:, 1])} | {fmt_msd(arr[:, 2])} | "
              f"{fmt_msd(arr[:, 3])} | {fmt_msd(arr[:, 4])} | {arr[:, 5].mean():.3f} | {arr[:, 6].mean():.3f} | "
              f"{fmt_msd(arr[:, 7], '.3f')} |")
    print("\n   Input-gradient sensitivity per feature (mean over seeds): final / kept EMA, and the ratio")
    print("| feature | E028 final | E028 kept | ratio | E029 final | E029 kept | ratio | E022 final | E022 kept | ratio |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for j, name in enumerate(FEATURE_NAMES):
        cells = []
        for e in ("E028", "E029", "E022"):
            f = np.mean([sens_all[(e, "last", s)][j] for s in SEEDS])
            k = np.mean([sens_all[(e, "ema1_best", s)][j] for s in SEEDS])
            cells.append(f"{f:.3f} | {k:.3f} | {f / k:.2f}")
        print(f"| {j + 1} {name} | " + " | ".join(cells) + " |")
    print("\n   Per-feature permutation importance on the first 100,000 validation rows (val AUC lost when the feature's "
          "column is permuted; mean ± SD over seeds)")
    n1 = 100_000
    p1 = np.random.default_rng(PERM_SEED).permutation(n1)
    imp = {}
    for e, k in (("E028", "ema1_best"), ("E028", "last"), ("E022", "ema1_best")):
        vals = np.zeros((len(SEEDS), 28))
        for i, s in enumerate(SEEDS):
            log(f"section 3b: per-feature importance {e} s{s} {k}")
            m, _ = load_ckpt(run_dir(e, s), k)
            a0 = roc_auc(yv[:n1], Z[(e, k)][s][:n1])
            for j in range(28):
                Xp = Xv[:n1].copy()
                Xp[:, j] = Xv[:n1][p1, j]
                vals[i, j] = a0 - roc_auc(yv[:n1], logits(m, Xp))
        imp[(e, k)] = vals
    print("| feature | E028 kept | E028 final | final - kept | E022 kept |")
    print("|---|---|---|---|---|")
    order = np.argsort(-imp[("E028", "ema1_best")].mean(0))
    for j in order:
        print(f"| {j + 1} {FEATURE_NAMES[j]} | {fmt_msd(imp[('E028', 'ema1_best')][:, j])} | "
              f"{fmt_msd(imp[('E028', 'last')][:, j])} | "
              f"{fmt_msd(imp[('E028', 'last')][:, j] - imp[('E028', 'ema1_best')][:, j], '+.5f')} | "
              f"{fmt_msd(imp[('E022', 'ema1_best')][:, j])} |")
    top = [int(j) for j in order[:4]]

    # c. regions of the most important features
    print(f"\n3c. Deciles of the four most important features ({', '.join(FEATURE_NAMES[j] for j in top)}; by E028's kept "
          "EMAs): mean BCE per row over seeds, the excess of the final weights over the kept EMA and its share, and the "
          "AUC within the decile")
    regions = {}
    for j in top:
        x = Xv[:, j]
        qe = np.unique(np.quantile(x, np.linspace(0, 1, 11)))
        bins = np.clip(np.searchsorted(qe, x, side="right") - 1, 0, len(qe) - 2)
        print(f"\n   {FEATURE_NAMES[j]} (decile edges {', '.join(f'{v:.3g}' for v in qe)})")
        print("| decile | rows | positive share | E028 final | E028 kept | excess | excess / kept | share of E028's excess "
              "| AUC within E028 final / kept | E029 final | E029 kept | excess / kept | share of E029's excess | E022 kept |")
        print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        rr = []
        for k in range(len(qe) - 1):
            sel = bins == k
            ex = (B[("E028", "last")][sel] - B[("E028", "ema1_best")][sel]).sum()
            ex9 = (B[("E029", "last")][sel] - B[("E029", "ema1_best")][sel]).sum()
            af = np.mean([roc_auc(yv[sel], Z[("E028", "last")][s][sel]) for s in SEEDS])
            ak = np.mean([roc_auc(yv[sel], Z[("E028", "ema1_best")][s][sel]) for s in SEEDS])
            rr.append({"rows": int(sel.sum()), "share28": ex / tot28, "share29": ex9 / tot29, "auc_final": af,
                       "auc_kept": ak})
            print(f"| {k + 1} | {sel.sum():,} | {yv[sel].mean():.3f} | {B[('E028', 'last')][sel].mean():.4f} | "
                  f"{B[('E028', 'ema1_best')][sel].mean():.4f} | "
                  f"{(B[('E028', 'last')][sel] - B[('E028', 'ema1_best')][sel]).mean():+.4f} | "
                  f"{B[('E028', 'last')][sel].mean() / B[('E028', 'ema1_best')][sel].mean() - 1:+.3f} | {ex / tot28:.3f} | "
                  f"{af:.4f} / {ak:.4f} | {B[('E029', 'last')][sel].mean():.4f} | {B[('E029', 'ema1_best')][sel].mean():.4f} | "
                  f"{B[('E029', 'last')][sel].mean() / B[('E029', 'ema1_best')][sel].mean() - 1:+.3f} | {ex9 / tot29:.3f} | "
                  f"{B[('E022', 'ema1_best')][sel].mean():.4f} |")
        regions[FEATURE_NAMES[j]] = rr

    # d. concentration over rows
    print("\n3d. Concentration over rows (per seed, then the mean). Each row's excess BCE of the final weights over the "
          "kept EMA is positive (the row got worse) or negative (better); the net excess is the gross rise minus the "
          "gross fall. Shares are of the gross rise: carried by the 1% and 10% of rows with the largest excess, by rows "
          "where the final logit has |z| > 4, and by rows the final weights misclassify with |z| > 2")
    print("| exp | rows that got worse | gross rise / gross fall / net (per row) | share of the rise, top 1% rows | top "
          "10% rows | from |z_final| > 4 | rows with |z| > 4 (final / kept) | from misclassified, |z_final| > 2 | rows "
          "misclassified with |z| > 2 (final / kept) |")
    print("|---|---|---|---|---|---|---|---|---|")
    conc = {}
    for exp in BN_EXPS + ("E022",):
        rows = []
        for s in SEEDS:
            zf, zk = Z[(exp, "last")][s], Z[(exp, "ema1_best")][s]
            ex = bce_rows(yv, zf) - bce_rows(yv, zk)
            n = len(ex)
            up = ex > 0
            rise, fall = ex[up].sum(), -ex[~up].sum()
            srt = np.sort(ex)[::-1]
            wrong_f = ((zf > 2) & (yv == 0)) | ((zf < -2) & (yv == 1))
            wrong_k = ((zk > 2) & (yv == 0)) | ((zk < -2) & (yv == 1))
            rows.append((up.mean(), rise / n, fall / n, (rise - fall) / n, srt[: n // 100].sum() / rise,
                         srt[: n // 10].sum() / rise, ex[up & (np.abs(zf) > 4)].sum() / rise,
                         (np.abs(zf) > 4).mean(), (np.abs(zk) > 4).mean(), ex[up & wrong_f].sum() / rise,
                         wrong_f.mean(), wrong_k.mean()))
        a = np.array(rows).mean(0)
        conc[exp] = a.tolist()
        print(f"| {exp} | {a[0]:.3f} | {a[1]:.5f} / {a[2]:.5f} / {a[3]:+.5f} | {a[4]:.3f} | {a[5]:.3f} | {a[6]:.3f} | "
              f"{a[7]:.4f} / {a[8]:.4f} | {a[9]:.3f} | {a[10]:.4f} / {a[11]:.4f} |")
    print("\n   Along which features the final-minus-kept logit varies: correlation ratio (between-decile share of the "
          "variance) of dz = z_final - z_kept over deciles of each feature, mean over seeds; the five largest per "
          "experiment, and the low/high split of the sum")
    eta = {}
    fbins = []
    for j in range(28):
        qe = np.unique(np.quantile(Xv[:, j], np.linspace(0, 1, 11)))
        fbins.append(np.clip(np.searchsorted(qe, Xv[:, j], side="right") - 1, 0, len(qe) - 2))
    for exp in BN_EXPS + ("E022",):
        e2 = np.zeros((len(SEEDS), 28))
        for i, s in enumerate(SEEDS):
            dz = Z[(exp, "last")][s] - Z[(exp, "ema1_best")][s]
            var = dz.var()
            for j in range(28):
                bins = fbins[j]
                cnt = np.bincount(bins)
                mu = np.bincount(bins, weights=dz) / np.maximum(cnt, 1)
                e2[i, j] = float((cnt * (mu - dz.mean()) ** 2).sum() / len(dz) / var)
        eta[exp] = e2.mean(0)
        o = np.argsort(-eta[exp])[:5]
        print(f"   {exp}: " + ", ".join(f"{FEATURE_NAMES[j]} {eta[exp][j]:.3f}" for j in o)
              + f"; low-level sum {eta[exp][LOW].sum():.3f}, high-level sum {eta[exp][HIGH].sum():.3f}")
    OUT["section3"] = {"deciles": deciles, "contrib": {e: [v.tolist() for v in c] for e, c in contrib.items()},
                       "within": {e: w.tolist() for e, w in within.items()}, "groups": grp,
                       "importance": {f"{e}:{k}": v.mean(0).tolist() for (e, k), v in imp.items()},
                       "top_features": [FEATURE_NAMES[j] for j in top], "regions": regions, "concentration": conc,
                       "eta": {e: v.tolist() for e, v in eta.items()}}


# ---------------------------------------------------------------- 4. mechanism
def layer_stats(sd: dict, bn: bool) -> dict:
    r = {"norm": [float(sd[f"blocks.{i}.linear.weight"].double().norm()) for i in range(5)],
         "out": float(sd["out.weight"].double().norm())}
    if bn:
        g = [sd[f"blocks.{i}.norm.weight"].double() for i in range(5)]
        r["gain"] = [float(x.abs().mean()) for x in g]
        r["off"] = [float((x.abs() < GAIN_OFF).double().mean()) for x in g]
        r["outscale"] = float((g[4] * sd["out.weight"].double().reshape(-1)).norm())
    return r


def angle(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.double().reshape(-1), b.double().reshape(-1)
    return math.degrees(math.acos(max(-1.0, min(1.0, float(a @ b / (a.norm() * b.norm()))))))


def read_diagnostics() -> dict:
    """Seed 7's diagnostics.jsonl streamed: per step the update RMS of the six weight matrices; per epoch the windows'
    gradient-norm maxima, update RMS and batch BCE; per epoch the probes' gain-off shares and logit SD."""
    if "diag" in CACHE:
        return CACHE["diag"]
    T = SPE * EPOCHS
    rho = np.full((T, 6), np.nan, dtype=np.float32)
    ep_gn, ep_loss, ep_ggn = {}, {}, {}
    probes: dict[int, list] = {}
    resumes = 0
    with open(_guard(DIAG)) as fh:
        for line in fh:
            if line.startswith('{"kind":"window"'):
                r = json.loads(line)
                s1, n = int(r["step"]), int(r["n_steps"])
                for j, k in enumerate(WEIGHTS):
                    rho[s1 - n:s1, j] = [np.nan if v is None else v for v in r["update_rms_steps"][k]]
                e = int(r["epoch"]) + 1
                ep_gn.setdefault(e, []).append([r["grad_norm_max"][k] for k in WEIGHTS]
                                               + [r["grad_norm_max"][f"blocks.{i}.norm.weight"] for i in range(5)])
                ep_loss.setdefault(e, []).append(r["loss_mean"])
                ep_ggn.setdefault(e, []).append(r["global_grad_norm_max"])
            elif line.startswith('{"kind":"probe"'):
                r = json.loads(line)
                probes.setdefault(int(r["epoch"]) + 1, []).append(
                    ([lay.get("gain_off_share") for lay in r["layers"]], r["logit_sd"], int(r["step"])))
            elif line.startswith('{"kind":"resume"'):
                resumes += 1
    if resumes:
        raise RuntimeError("diagnostics.jsonl has resume records: this reader does not apply rewinds")
    out = {"rho": rho, "gn": {e: np.mean(v, axis=0) for e, v in ep_gn.items()},
           "loss": {e: float(np.mean(v)) for e, v in ep_loss.items()},
           "ggn": {e: float(np.mean(v)) for e, v in ep_ggn.items()},
           "off": {e: np.mean([p[0] for p in v], axis=0) for e, v in probes.items()},
           "off_all": [(p[2], p[0]) for e in sorted(probes) for p in probes[e]],
           "logit_sd": {e: float(np.mean([p[1] for p in v])) for e, v in probes.items()},
           "rho_epoch": np.nanmean(rho.reshape(EPOCHS, SPE, 6), axis=1)}
    CACHE["diag"] = out
    return out


def init_norms(s: int) -> np.ndarray:
    torch.manual_seed(s)  # as higgs.train: torch.manual_seed(seed), then build_model (the data draws no torch numbers)
    np.random.seed(s)
    m = build_model(28, load_yaml(_guard(run_dir("E028", s) / "config.yaml"))["model"])
    return np.array([float(m.blocks[i].linear.weight.detach().double().norm()) for i in range(5)])


def adam_rms(exp: str, s: int) -> np.ndarray:
    """RMS of m_hat / (sqrt(v_hat) + eps) per weight matrix (WEIGHTS order) in the AdamW state of checkpoints/last.pt
    (the final step); parameter group 0 holds the six weight matrices, the decayed ones, as indices 0-5."""
    key = ("adam", exp, s)
    if key not in CACHE:
        sv = torch.load(_guard(run_dir(exp, s) / "checkpoints/last.pt"), map_location="cpu", weights_only=True)
        st, pg = sv["optimizer"]["state"], sv["optimizer"]["param_groups"][0]
        assert list(pg["params"]) == list(range(6)) and pg["weight_decay"] == WD[exp], (exp, s)
        b1, b2 = pg["betas"]
        row = []
        for i in range(6):
            t = float(st[i]["step"])
            mh = st[i]["exp_avg"].double() / (1 - b1 ** t)
            vh = st[i]["exp_avg_sq"].double() / (1 - b2 ** t)
            row.append(float((mh / (vh.sqrt() + pg["eps"])).pow(2).mean().sqrt()))
        CACHE[key] = np.array(row)
        del sv
    return CACHE[key]


def reconstruct(wd: float, n0: np.ndarray, rho: np.ndarray) -> np.ndarray:
    """|W| of the five hidden weight matrices after every epoch (index 0: initialization) under
    |W_t+1|^2 = (1 - lr_t wd)^2 |W_t|^2 + lr_t^2 D rho_t^2 (module docstring, 4d)."""
    lr = lr_curve()
    D = np.array([512 * 28] + [512 * 512] * 4, dtype=np.float64)
    n2 = n0.astype(np.float64) ** 2
    traj = np.zeros((EPOCHS + 1, 5))
    traj[0] = n0
    for e in range(EPOCHS):
        sl = slice(e * SPE, (e + 1) * SPE)
        a = (1.0 - lr[sl] * wd) ** 2
        b = (lr[sl, None] ** 2) * D[None, :] * rho[sl, :5].astype(np.float64) ** 2
        for t in range(SPE):
            n2 = a[t] * n2 + b[t]
        traj[e + 1] = np.sqrt(n2)
    return traj


def section4() -> None:
    print("\n4. Mechanism")
    info = CACHE.get("info") or {}
    # a. norms and gains at the checkpoints
    print("\n4a. Per hidden layer at every checkpoint (mean over seeds 4-8): Frobenius norm of the linear weights |W|, the "
          "output weights' norm, BatchNorm mean |gain| and the share of gains below 1e-3, and the output scale "
          "|gain_L5 * w_out|")
    print("| exp | checkpoint | epoch | |W| L1 | L2 | L3 | L4 | L5 | |w_out| | mean|gain| L1-L5 | gain-off share L1-L5 | "
          "output scale |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    LS = {}
    for exp in EXPS:
        bn = exp in BN_EXPS
        for stem in CKPTS:
            rows, eps = [], []
            for s in SEEDS:
                saved = torch.load(_guard(run_dir(exp, s) / "checkpoints" / f"{stem}.pt"), map_location="cpu",
                                   weights_only=True)
                LS[(exp, s, stem)] = (ckpt_epoch(saved), layer_stats(saved["model"], bn))
                del saved
                rows.append(LS[(exp, s, stem)][1])
                eps.append(LS[(exp, s, stem)][0])
            nm = np.mean([r["norm"] for r in rows], axis=0)
            line = (f"| {exp} | {stem} | {np.mean(eps):.1f} | " + " | ".join(f"{v:.2f}" for v in nm)
                    + f" | {np.mean([r['out'] for r in rows]):.3f} | ")
            if bn:
                line += (" ".join(f"{v:.3f}" for v in np.mean([r["gain"] for r in rows], axis=0)) + " | "
                         + " ".join(f"{v:.3f}" for v in np.mean([r["off"] for r in rows], axis=0))
                         + f" | {np.mean([r['outscale'] for r in rows]):.3f} |")
            else:
                line += "- | - | - |"
            print(line)
    for name, (pat, _) in SCREEN.items():
        rows = []
        for s in (1, 2, 3):
            saved = torch.load(_guard(ROOT / f"{pat}-s{s}" / "checkpoints" / "last.pt"), map_location="cpu",
                               weights_only=True)
            rows.append(layer_stats(saved["model"], True))
        print(f"| {name} (E025, s1-3) | last | 40 | " + " | ".join(f"{v:.2f}" for v in np.mean([r['norm'] for r in rows], 0))
              + f" | {np.mean([r['out'] for r in rows]):.3f} | "
              + " ".join(f"{v:.3f}" for v in np.mean([r['gain'] for r in rows], 0)) + " | "
              + " ".join(f"{v:.3f}" for v in np.mean([r['off'] for r in rows], 0))
              + f" | {np.mean([r['outscale'] for r in rows]):.3f} |")
    print("\n   Ratios per seed: |W| at last / |W| at the kept EMA (ema1_best), per hidden layer; and E029 / E028 at last")
    for exp in EXPS:
        r = np.array([np.array(LS[(exp, s, "last")][1]["norm"]) / np.array(LS[(exp, s, "ema1_best")][1]["norm"])
                      for s in SEEDS])
        print(f"   {exp}: last / kept EMA, L1-L5 means " + " ".join(f"{v:.3f}" for v in r.mean(0))
              + f" (range {r.min():.3f}-{r.max():.3f}); output weights "
              + fmt_msd([LS[(exp, s, 'last')][1]['out'] / LS[(exp, s, 'ema1_best')][1]['out'] for s in SEEDS], '.3f'))
    r = np.array([np.array(LS[("E029", s, "last")][1]["norm"]) / np.array(LS[("E028", s, "last")][1]["norm"])
                  for s in SEEDS])
    print("   E029 / E028 at last, L1-L5 means " + " ".join(f"{v:.3f}" for v in r.mean(0))
          + f" (range {r.min():.3f}-{r.max():.3f})")
    for exp in BN_EXPS:
        print(f"   {exp} output scale last / kept EMA: "
              + fmt_msd([LS[(exp, s, 'last')][1]['outscale'] / LS[(exp, s, 'ema1_best')][1]['outscale'] for s in SEEDS],
                        '.3f'))

    # b. angles
    print("\n4b. The angle (degrees) each layer's weight matrix turns through between checkpoints, mean over seeds, with "
          "the learning-rate integral over the span (sum of lr over its steps) and the change of the validation logits "
          "(RMS of z_to - z_from); ema1_best and ema1 are 1-epoch weight averages")
    print("| exp | from (epoch) | to (epoch) | L1 | L2 | L3 | L4 | L5 | out | lr integral | val-logit RMS change |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    ANG = {}
    pairs = (("ema1_best", "best"), ("best", "last"), ("ema1_best", "last"), ("ema1", "last"))
    W8 = {}  # the weight matrices of one run's checkpoints at a time (memory)
    for exp in EXPS:
        per_seed = {}
        for s in SEEDS:
            W8 = {k: {w: torch.load(_guard(run_dir(exp, s) / "checkpoints" / f"{k}.pt"), map_location="cpu",
                                    weights_only=True)["model"][w] for w in WEIGHTS}
                  for k in ("ema1_best", "best", "last", "ema1")}
            per_seed[s] = {(a, b): [angle(W8[a][w], W8[b][w]) for w in WEIGHTS] for a, b in pairs}
        del W8
        for a, b in pairs:
            angs, lri, eps_a, eps_b, dz = [], [], [], [], []
            for s in SEEDS:
                ea = LS[(exp, s, a)][0]
                eb = LS[(exp, s, b)][0]
                angs.append(per_seed[s][(a, b)])
                lri.append(lr_integral(min(ea, eb), max(ea, eb)))
                eps_a.append(ea)
                eps_b.append(eb)
                if a in ("ema1_best", "best") and b == "last":
                    dz.append(float(np.sqrt(np.mean((val_logits(exp, s, b) - val_logits(exp, s, a)) ** 2))))
            ang = np.mean(angs, axis=0)
            ANG[(exp, a, b)] = (np.array(angs), np.array(lri), np.array(eps_a), np.array(eps_b))
            print(f"| {exp} | {a} ({np.mean(eps_a):.1f}) | {b} ({np.mean(eps_b):.1f}) | "
                  + " | ".join(f"{v:.2f}" for v in ang) + f" | {np.mean(lri):.2f} | "
                  + (f"{np.mean(dz):.3f}" if dz else "-") + " |")
    print("   E022's live best lies at epochs 98-119, so its best -> last span is shorter than E028's and E029's.")

    # c. seed 7 over training
    log("section 4c: reading seed 7's diagnostics.jsonl")
    dg = read_diagnostics()
    print("\n4c. E028 seed 7 over training (diagnostics.jsonl; per epoch the mean over its 25-step windows and 250-step "
          "probes): batch training BCE, gradient-norm maxima of the weight matrices (window maxima, averaged), their "
          "update RMS rho = RMS(g / sqrt(v_hat)), the probes' gain-off shares and logit SD (first 20,000 validation rows)")
    print("| epoch | lr/peak | batch BCE | |g| L1 | L2 | L3 | L4 | L5 | out | rho L1 | L2 | L3 | L4 | L5 | out | "
          "gain-off L1 | L2 | L3 | L4 | L5 | logit SD |")
    print("|---|" + "---|" * 21)
    lr = lr_curve()
    for e in (1, 2, 5, 10, 15, 20, 25, 30, 35, 40, 50, 60, 70, 75, 80, 85, 90, 95, 100, 105, 110, 115, 120):
        gn = dg["gn"][e]
        rh = dg["rho_epoch"][e - 1]
        off = dg["off"][e]
        print(f"| {e} | {lr[e * SPE - 1] / LR0:.3f} | {dg['loss'][e]:.4f} | " + " | ".join(f"{v:.3f}" for v in gn[:6])
              + " | " + " | ".join(f"{v:.3f}" for v in rh) + " | " + " | ".join(f"{v:.3f}" for v in off)
              + f" | {dg['logit_sd'][e]:.3f} |")
    offs = np.array([o for _, o in dg["off_all"]], dtype=np.float64)
    steps = np.array([st for st, _ in dg["off_all"]])
    late = steps > 35 * SPE
    print("   Gain-off shares over the probes after epoch 35 (min-max): " + "; ".join(
        f"L{i + 1} {offs[late, i].min():.3f}-{offs[late, i].max():.3f}" for i in range(5)))
    for i in range(5):
        fin = offs[-1, i]
        out_ = np.flatnonzero(np.abs(offs[:, i] - fin) > 0.01)
        after = steps[out_[-1]] / SPE if out_.size else 0.0
        print(f"   L{i + 1}: final share {fin:.3f}; every probe after epoch {after:.1f} lies within 0.01 of it")
    for e7 in ("ema1_best", "best", "es_trigger", "last"):
        ep, st_ = LS[("E028", 7, e7)]
        gn = dg["gn"][ep]
        print(f"   scale-free gradient |g| x |W| at {e7} (epoch {ep}): "
              + " ".join(f"L{i + 1} {gn[i] * st_['norm'][i]:.2f}" for i in range(5)))

    # d. the norm recursion
    log("section 4d: reconstructing the norms")
    print("\n4d. The norm recursion of a scale-invariant weight matrix under AdamW (module docstring), with seed 7's "
          "measured rho per step, started at each seed's initialization; measured / reconstructed |W| per checkpoint")
    rho = dg["rho"]
    if np.isnan(rho[:, :5]).any():
        raise RuntimeError("missing update RMS steps in diagnostics.jsonl")
    recs = {}
    print("| exp (wd) | seed | checkpoint (epoch) | measured L1-L5 | reconstructed L1-L5 | ratio L1-L5 |")
    print("|---|---|---|---|---|---|")
    ratios = {exp: [] for exp in BN_EXPS}
    for exp in BN_EXPS:
        for s in SEEDS:
            tr = reconstruct(WD[exp], init_norms(s), rho)
            recs[(exp, s)] = tr
            for stem in ("ema1_best", "best", "es_trigger", "last"):
                ep, st_ = LS[(exp, s, stem)]
                mn = np.array(st_["norm"])
                ratio = mn / tr[ep]
                if stem in LIVE:
                    ratios[exp].append(ratio)
                if s in (4, 7):
                    print(f"| {exp} ({WD[exp]:g}) | {s} | {stem} ({ep}) | " + " ".join(f"{v:.2f}" for v in mn) + " | "
                          + " ".join(f"{v:.2f}" for v in tr[ep]) + " | " + " ".join(f"{v:.2f}" for v in ratio) + " |")
    for exp in BN_EXPS:
        r = np.array(ratios[exp])
        print(f"   {exp}: measured / reconstructed over the live checkpoints (best, es_trigger, last) of seeds 4-8, "
              f"L1-L5 mean " + " ".join(f"{v:.2f}" for v in r.mean(0)) + "; range per layer "
              + " ".join(f"{a:.2f}-{b:.2f}" for a, b in zip(r.min(0), r.max(0))))
    tr7 = recs[("E028", 7)]
    print("   Reconstructed E028 seed 7, |W| L1-L5 by epoch: " + "; ".join(
        f"{e}: " + " ".join(f"{v:.1f}" for v in tr7[e]) for e in (1, 5, 10, 30, 50, 70, 80, 90, 100, 110, 120)))
    print("\n   Effective angular step of the scale-invariant layers per optimizer step, eta = lr sqrt(D) rho / |W| "
          "(radians; rho: seed 7's mean over the epoch, used for E029 too), at the EMA-1 peak (the kept EMA's epoch; "
          "|W| of ema1_best) and at the live peak (|W| of best); L2-L4, where the recursion holds within 25%")
    print("| exp | seed | EMA-1 peak epoch | lr/peak | eta L2 | L3 | L4 | live peak epoch | lr/peak | eta L2 | L3 | L4 |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    etas = {exp: [] for exp in BN_EXPS}
    D = np.array([512 * 28] + [512 * 512] * 4, dtype=np.float64)
    for exp in BN_EXPS:
        for s in SEEDS:
            row = []
            for stem in ("ema1_best", "best"):
                ep, st_ = LS[(exp, s, stem)]
                lr_e = lr[ep * SPE - 1]
                eta = lr_e * np.sqrt(D) * dg["rho_epoch"][ep - 1][:5] / np.array(st_["norm"])
                row += [ep, lr_e / LR0, *eta[1:4]]
            etas[exp].append(row)
            print(f"| {exp} | {s} | {row[0]} | {row[1]:.3f} | {row[2]:.4f} | {row[3]:.4f} | {row[4]:.4f} | {row[5]} | "
                  f"{row[6]:.3f} | {row[7]:.4f} | {row[8]:.4f} | {row[9]:.4f} |")
        a = np.array(etas[exp])
        print(f"| {exp} | mean | {a[:, 0].mean():.1f} | {a[:, 1].mean():.3f} | {a[:, 2].mean():.4f} | {a[:, 3].mean():.4f} "
              f"| {a[:, 4].mean():.4f} | {a[:, 5].mean():.1f} | {a[:, 6].mean():.3f} | {a[:, 7].mean():.4f} | "
              f"{a[:, 8].mean():.4f} | {a[:, 9].mean():.4f} |")
    for exp in BN_EXPS:
        a = np.array(etas[exp])
        print(f"   {exp}: eta at the EMA-1 peak, L2-L4 mean {a[:, 2:5].mean():.4f}; at the live peak {a[:, 7:10].mean():.4f}")
    a28, a29 = np.array(etas["E028"]), np.array(etas["E029"])
    print(f"   E029 / E028: lr at the EMA-1 peak {a29[:, 1].mean() / a28[:, 1].mean():.2f}x, eta there "
          f"{a29[:, 2:5].mean() / a28[:, 2:5].mean():.2f}x; lr at the live peak {a29[:, 6].mean() / a28[:, 6].mean():.2f}x, "
          f"eta there {a29[:, 7:10].mean() / a28[:, 7:10].mean():.2f}x")
    # rho of the runs without diagnostics: seed 7's, scaled per layer by the run's AdamW state at its final step
    # relative to seed 7's (4e: that state is white-noise-like, so its RMS is proportional to rho)
    ref = adam_rms("E028", 7)[:5]
    print("   Sensitivity to rho: seed 7's rho scaled per run and layer by RMS(m_hat / sqrt(v_hat)) at its last.pt over "
          "E028 seed 7's (scale factors L2-L4, mean over seeds: "
          + "; ".join(f"{e} " + " ".join(f"{v:.2f}" for v in np.mean([adam_rms(e, s)[:5] / ref for s in SEEDS], 0)[1:4])
                      for e in BN_EXPS) + ")")
    etas_s, ratios_s = {}, {}
    for exp in BN_EXPS:
        rows, rr = [], []
        for s in SEEDS:
            f = adam_rms(exp, s)[:5] / ref
            row = []
            for stem in ("ema1_best", "best"):
                ep, st_ = LS[(exp, s, stem)]
                lr_e = lr[ep * SPE - 1]
                row.append((lr_e * np.sqrt(D) * dg["rho_epoch"][ep - 1][:5] * f / np.array(st_["norm"]))[1:4].mean())
            rows.append(row)
            tr_s = reconstruct(WD[exp], init_norms(s), rho * np.append(f, 1.0)[None, :].astype(np.float32))
            rr += [np.array(LS[(exp, s, k)][1]["norm"]) / tr_s[LS[(exp, s, k)][0]] for k in LIVE]
        etas_s[exp], ratios_s[exp] = np.array(rows), np.array(rr)
        print(f"   {exp}: eta L2-L4 at the EMA-1 peak {etas_s[exp][:, 0].mean():.4f}, at the live peak "
              f"{etas_s[exp][:, 1].mean():.4f}; measured / reconstructed |W| at the live checkpoints, L1-L5 mean "
              + " ".join(f"{v:.2f}" for v in ratios_s[exp].mean(0)) + ", range per layer "
              + " ".join(f"{a:.2f}-{b:.2f}" for a, b in zip(ratios_s[exp].min(0), ratios_s[exp].max(0))))
    print(f"   E029 / E028 with the scaled rho: eta at the EMA-1 peak "
          f"{etas_s['E029'][:, 0].mean() / etas_s['E028'][:, 0].mean():.2f}x, at the live peak "
          f"{etas_s['E029'][:, 1].mean() / etas_s['E028'][:, 1].mean():.2f}x")
    OUT["eta_rho_scaled"] = {e: v.tolist() for e, v in etas_s.items()}
    print("   The same at the live peaks of E025's 40-epoch beds (checkpoints/best.pt, the 40-epoch cosine's lr; their EMA "
          "readouts used the live statistics, I005, so only the live peak is read):")
    for name, (pat, wd) in SCREEN.items():
        sched = load_yaml(_guard(ROOT / f"{pat}-s1" / "config.yaml"))["schedule"]["lr"]
        cells = []
        for s in (1, 2, 3):
            saved = torch.load(_guard(ROOT / f"{pat}-s{s}" / "checkpoints" / "best.pt"), map_location="cpu",
                               weights_only=True)
            ep = ckpt_epoch(saved)
            lr_e = lr_at(ep * SPE - 1, ep - 1, LR0, sched, SPE, 40)
            st_ = layer_stats(saved["model"], True)
            eta = lr_e * np.sqrt(D) * dg["rho_epoch"][ep - 1][:5] / np.array(st_["norm"])
            cells.append(f"s{s} epoch {ep}, lr/peak {lr_e / LR0:.3f}, eta L2-L4 {eta[1:4].mean():.4f}")
            del saved
        print(f"   {name} (wd {wd:g}): " + "; ".join(cells))
    t28 = recs[("E028", 7)]
    print("   The anneal of the effective step (reconstruction, seed 7's rho): eta(e) / eta(30) against lr(e) / lr(30), "
          "L3: " + "; ".join(
              f"epoch {e}: {lr[e * SPE - 1] * dg['rho_epoch'][e - 1][2] / t28[e][2] / (lr[30 * SPE - 1] * dg['rho_epoch'][29][2] / t28[30][2]):.3f} "
              f"vs {lr[e * SPE - 1] / lr[30 * SPE - 1]:.3f}" for e in (50, 70, 80, 90, 100, 110, 120)))

    # e. AdamW state at last.pt
    print("\n4e. AdamW at the final step (checkpoints/last.pt): RMS of m_hat / (sqrt(v_hat) + eps) per weight matrix, "
          "mean over seeds; for E028 seed 7 the ratio to the last epoch's rho (white-noise gradients: 0.229)")
    c_white = math.sqrt((1 - BETA1) / (1 + BETA1))
    for exp in EXPS:
        vals = []
        for s in SEEDS:
            row = adam_rms(exp, s)
            vals.append(row)
            if exp == "E028" and s == 7:
                last_rho = dg["rho_epoch"][-1]
                print("   E028 s7: RMS(m_hat/sqrt(v_hat)) " + " ".join(f"{v:.3f}" for v in row) + "; rho (epoch 120) "
                      + " ".join(f"{v:.3f}" for v in last_rho) + "; ratio " + " ".join(
                          f"{a / b:.3f}" for a, b in zip(row, last_rho)) + f" (white noise {c_white:.3f})")
        print(f"   {exp}: " + " ".join(f"{v:.3f}" for v in np.mean(vals, axis=0)) + " (L1-L5, out)")

    # f. live weights with re-estimated statistics; the EMA gain at the live peak
    print("\n4f. Live weights with their BatchNorm statistics re-estimated on fresh rows (draw A of section 5: 262,144 "
          "training rows outside the original ones, batches of 1,024) against the logged readout of the same weights")
    print("| exp | seed | checkpoint (epoch) | logged val AUC | re-estimated | change | logged val BCE | re-estimated |")
    print("|---|---|---|---|---|---|---|---|")
    XA = bn_rows("A")
    Xv, yv = val_data()
    gains = {}
    for exp in BN_EXPS:
        for s in SEEDS:
            ev, _ = read_metrics(run_dir(exp, s))
            for stem in LIVE:
                m, saved = load_ckpt(run_dir(exp, s), stem)
                ep = ckpt_epoch(saved)
                reestimate(m, XA)
                z = logits(m, Xv)
                a, b = roc_auc(yv, z), bce(yv, z)
                gains[(exp, s, stem)] = (ep, ev[ep]["auc"], a, ev[ep]["loss"], b, ev[ep]["auc_ema1"],
                                         ev[ep]["auc_ema5"])
                print(f"| {exp} | {s} | {stem} ({ep}) | {ev[ep]['auc']:.5f} | {a:.5f} | {a - ev[ep]['auc']:+.5f} | "
                      f"{ev[ep]['loss']:.5f} | {b:.5f} |")
    allc = np.array([v[2] - v[1] for v in gains.values()])
    print(f"   change of the live val AUC with re-estimated statistics, all 30: {allc.min():+.5f} to {allc.max():+.5f} "
          f"(mean {allc.mean():+.5f})")
    print("\n   At the live peak epoch (best.pt): EMA-1 minus live val AUC (logged, both from the val record) split into "
          "the statistics (live re-estimated - live logged) and weight averaging (EMA-1 - live re-estimated); and the "
          "kept EMA's lead over the live peak, split into averaging at the live peak and the EMA-1's earlier peak")
    print("| exp | seed | live peak epoch (lr/peak) | EMA-1 - live (logged) | statistics | averaging | kept EMA - live "
          "peak | EMA-1 peak - EMA-1 at the live peak |")
    print("|---|---|---|---|---|---|---|---|")
    decomp = {}
    for exp in ("E022",) + BN_EXPS:  # E022 has no BatchNorm: its EMA-1 - live is all averaging
        rows = []
        for s in SEEDS:
            kept = read_json(run_dir(exp, s) / "eval/val@ema1_best.json")["auc"]
            if exp == "E022":
                ev, _ = read_metrics(run_dir(exp, s))
                ep = (CACHE.get("info") or {})[(exp, s)]["best"]
                live, e1 = ev[ep]["auc"], ev[ep]["auc_ema1"]
                live_re = live
            else:
                ep, live, live_re, _, _, e1, _ = gains[(exp, s, "best")]
            rows.append((e1 - live, live_re - live, e1 - live_re, kept - live, kept - e1))
            print(f"| {exp} | {s} | {ep} ({lr[ep * SPE - 1] / LR0:.3f}) | {e1 - live:+.5f} | "
                  + ("- | " if exp == "E022" else f"{live_re - live:+.5f} | ")
                  + f"{e1 - live_re:+.5f} | {kept - live:+.5f} | {kept - e1:+.5f} |")
        a = np.array(rows).mean(0)
        decomp[exp] = a.tolist()
        print(f"| {exp} | mean | | {a[0]:+.5f} | " + ("- | " if exp == "E022" else f"{a[1]:+.5f} | ")
              + f"{a[2]:+.5f} | {a[3]:+.5f} | {a[4]:+.5f} |")
    print("\n   EMA-1 minus live val AUC over training (val records; mean over seeds), E022 for comparison (no "
          "statistics involved)")
    for exp in EXPS:
        C = [curves(exp, s) for s in SEEDS]
        print(f"   {exp}: " + ", ".join(f"epoch {e} {np.mean([c['auc_ema1'][e - 1] - c['auc'][e - 1] for c in C]):+.4f}"
                                        for e in (10, 20, 30, 50, 70, 80, 90, 100, 110, 120)))
    CACHE["LS"] = LS
    CACHE["recs"] = recs
    CACHE["etas"] = etas
    OUT["section4"] = {"norms": {f"{e}:{s}:{k}": {"epoch": v[0], **v[1]} for (e, s, k), v in LS.items()},
                       "ratios": {e: np.array(r).tolist() for e, r in ratios.items()},
                       "etas": etas, "live_reestimated": {f"{e}:{s}:{k}": v for (e, s, k), v in gains.items()},
                       "ema_gain_at_live_peak": decomp}


# ---------------------------------------------------------------- 5. I005
def reestimate(model, rows: torch.Tensor, batch_size: int = 1024) -> None:
    """BatchNormStats.reestimate (src/higgs/ema.py) on the given rows (a multiple of batch_size, in order): every
    BatchNorm layer reset, then the cumulative average over the batches with only those layers in training mode."""
    bn = BatchNormStats.__new__(BatchNormStats)  # the class's own method, on rows of our choice
    bn.rows, bn.batch_size, bn.seed, bn.indices = int(rows.shape[0]), int(batch_size), None, None
    bn.device, bn.X = rows.device, rows
    bn.calls, bn.reused, bn.seconds, bn._last = 0, 0, 0.0, {}
    assert bn.rows % bn.batch_size == 0
    bn.reestimate(model)


def bn_buffers(model) -> list[torch.Tensor]:
    return [b.detach().clone().double() for m in batchnorm_layers(model) for b in (m.running_mean, m.running_var)]


def section5() -> None:
    print("\n5. I005's post hoc check: the kept EMA checkpoints (checkpoints/ema1_best.pt) with their BatchNorm "
          "statistics re-estimated on independent training rows")
    print("   orig: the rows training used (numpy default_rng(20261216), 262,144); A, B: 262,144 fresh rows each "
          "(default_rng(20261221), (20261222)), C: 2,097,152 fresh rows (default_rng(20261223)), all drawn from the "
          "9,737,856 training rows outside the original ones, in the order drawn; batches of 1,024, cumulative average "
          "(BatchNormStats.reestimate). Val AUC and BCE on the 500,000 validation rows, eval mode, CPU.")
    Xv, yv = val_data()
    res = {}
    print("| exp | seed | kept epoch | logged val AUC | logged val BCE | CPU, stored statistics: AUC / BCE | orig: AUC / "
          "BCE | A | B | C (2.1M rows) | max |dAUC| vs logged (A, B, C) | max |dBCE| (A, B, C) | stats: orig vs stored, "
          "largest |diff| / layer RMS |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for exp in BN_EXPS:
        for s in SEEDS:
            d = run_dir(exp, s)
            log(f"section 5: {exp} s{s}")
            logged = read_json(d / "eval/val@ema1_best.json")
            m, saved = load_ckpt(d, "ema1_best")
            assert saved.get("bn_reestimate", {}).get("seed") == BN_ROWS_SEED, saved.get("bn_reestimate")
            stored = bn_buffers(m)
            z = logits(m, Xv)
            r = {"epoch": ckpt_epoch(saved), "logged": (logged["auc"], logged["loss"]), "stored": (roc_auc(yv, z), bce(yv, z))}
            for name in ("orig", "A", "B", "C"):
                reestimate(m, bn_rows(name))
                z = logits(m, Xv)
                r[name] = (roc_auc(yv, z), bce(yv, z))
                if name == "orig":  # largest |CPU - stored| of a layer's running mean or variance, over its RMS
                    new = bn_buffers(m)
                    r["stats_diff"] = max(float((a - b).abs().max() / b.pow(2).mean().sqrt())
                                          for a, b in zip(new, stored))
            res[(exp, s)] = r
            da = max(abs(r[k][0] - r["logged"][0]) for k in "ABC")
            db = max(abs(r[k][1] - r["logged"][1]) for k in "ABC")
            print(f"| {exp} | {s} | {r['epoch']} | {r['logged'][0]:.5f} | {r['logged'][1]:.5f} | {r['stored'][0]:.5f} / "
                  f"{r['stored'][1]:.5f} | {r['orig'][0]:.5f} / {r['orig'][1]:.5f} | {r['A'][0]:.5f} / {r['A'][1]:.5f} | "
                  f"{r['B'][0]:.5f} / {r['B'][1]:.5f} | {r['C'][0]:.5f} / {r['C'][1]:.5f} | {da:.5f} | {db:.5f} | "
                  f"{r['stats_diff']:.2e} |")
    allr = list(res.values())
    for k in ("stored", "orig", "A", "B", "C"):
        dA = np.array([r[k][0] - r["logged"][0] for r in allr])
        dB = np.array([r[k][1] - r["logged"][1] for r in allr])
        print(f"   {k}: val AUC minus logged {dA.min():+.6f} to {dA.max():+.6f} (mean {dA.mean():+.6f}); val BCE minus "
              f"logged {dB.min():+.6f} to {dB.max():+.6f} (mean {dB.mean():+.6f})")
    for exp in BN_EXPS:
        for k in ("A", "B", "C"):
            v = [res[(exp, s)][k][0] for s in SEEDS]
            print(f"   {exp} five-seed mean val AUC with draw {k}: {np.mean(v):.5f} (logged {np.mean([res[(exp, s)]['logged'][0] for s in SEEDS]):.5f})")
    print("\n   What the old code would have logged: the EMA weights with the live network's running statistics of the "
          "same epoch. Only epoch 120 has both (ema1.pt / ema5.pt, the EMAs at the stop, and last.pt, the live network "
          "at the stop); against the logged readouts (eval/val@ema1.json, val@ema5.json, statistics re-estimated)")
    print("| exp | seed | EMA | logged (re-estimated) AUC / BCE | old code (live statistics) AUC / BCE | difference AUC / BCE |")
    print("|---|---|---|---|---|---|")
    old = {}
    for exp in BN_EXPS:
        for s in SEEDS:
            d = run_dir(exp, s)
            live, _ = load_ckpt(d, "last")
            live_buf = {k: v for k, v in live.state_dict().items() if "running" in k or "num_batches" in k}
            for k in ("ema1", "ema5"):
                m, saved = load_ckpt(d, k)
                lg = read_json(d / f"eval/val@{k}.json")
                sd = m.state_dict()
                sd.update(live_buf)
                m.load_state_dict(sd)
                z = logits(m, Xv)
                a, b = roc_auc(yv, z), bce(yv, z)
                old[(exp, s, k)] = (lg["auc"], lg["loss"], a, b)
                print(f"| {exp} | {s} | {k} | {lg['auc']:.5f} / {lg['loss']:.5f} | {a:.5f} / {b:.5f} | "
                      f"{a - lg['auc']:+.5f} / {b - lg['loss']:+.5f} |")
    for exp in BN_EXPS:
        for k in ("ema1", "ema5"):
            v = np.array([old[(exp, s, k)] for s in SEEDS])
            print(f"   {exp} {k} at epoch 120: old code minus logged, val AUC {(v[:, 2] - v[:, 0]).min():+.5f} to "
                  f"{(v[:, 2] - v[:, 0]).max():+.5f}, val BCE {(v[:, 3] - v[:, 1]).min():+.5f} to "
                  f"{(v[:, 3] - v[:, 1]).max():+.5f}")
    info = CACHE.get("info") or {}
    print("\n   At the kept epochs it cannot be reconstructed: no checkpoint holds the live network's statistics of those "
          "epochs. Kept EMA epochs against the epochs of the live checkpoints (best, es_trigger, last):")
    for exp in BN_EXPS:
        print(f"   {exp}: " + "; ".join(
            f"s{s} kept {info[(exp, s)]['ema1']}, live checkpoints {info[(exp, s)]['best']}, {info[(exp, s)]['es']}, 120"
            for s in SEEDS))
    print("   The old code would also have kept other epochs: it chose them by its own readouts, which these runs never "
          "computed.")
    OUT["section5"] = {f"{e}:{s}": v for (e, s), v in res.items()}
    OUT["section5_old_code_epoch120"] = {f"{e}:{s}:{k}": v for (e, s, k), v in old.items()}


# ---------------------------------------------------------------- 6. figures
def section6() -> None:
    print("\n6. Figures")
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    info = CACHE["info"]
    # 6a. curves
    with plots.style() as Figure:
        fig = Figure(figsize=(10.0, 3.6), layout="constrained")
        axes = fig.subplots(1, 3, sharey=True)
        for ax, key, title, kept in zip(axes, ("auc", "auc_ema1", "auc_ema5"),
                                        ("live weights", "1-epoch weight EMA", "5-epoch weight EMA"),
                                        ("best", "ema1", "ema5")):
            for exp in EXPS:
                C = [curves(exp, s) for s in SEEDS]
                ep = C[0]["epoch"]
                v = np.array([c[key] for c in C])
                mu, sd = v.mean(0), v.std(0, ddof=1)
                ax.fill_between(ep, mu - sd, mu + sd, color=COLOR[exp], alpha=0.18, lw=0)
                ax.plot(ep, mu, color=COLOR[exp], lw=1.4, label=LABEL[exp] if key == "auc" else None)
                ke = [info[(exp, s)][kept] for s in SEEDS]
                kv = [c[key][e - 1] for c, e in zip(C, ke)]
                ax.plot(ke, kv, "o", ms=3.5, mfc="white" if kept == "best" else COLOR[exp], mec=COLOR[exp], mew=1.0)
            ax.set_title(title)
            ax.set_xlabel("epoch")
            ax.set_xlim(0, 121)
            ax.set_ylim(0.870, 0.9005)
        axes[0].set_ylabel("validation AUC (higher is better)")
        axes[0].legend(loc="lower right", fontsize=7)
        plots.save(fig, str(FIG_DIR / "i003-final-curves"))
    print(f"   wrote {FIG_DIR / 'i003-final-curves.png'} and .pdf")
    # 6b. mechanism
    LS, recs, dg = CACHE["LS"], CACHE["recs"], read_diagnostics()
    with plots.style() as Figure:
        fig = Figure(figsize=(9.6, 6.6), layout="constrained")
        (ax1, ax2), (ax3, ax4) = fig.subplots(2, 2)
        ep_axis = np.arange(EPOCHS + 1)
        for exp, ls in (("E028", "-"), ("E029", "--")):
            ax1.plot(ep_axis, recs[(exp, 7)][:, 2], color=COLOR[exp], lw=1.2, ls=ls,
                     label=f"recursion, wd {WD[exp]:g} (seed 7's rho)")
            for stem, mk in (("ema1_best", "s"), ("best", "o"), ("es_trigger", "^"), ("last", "D")):
                xs = [LS[(exp, s, stem)][0] for s in SEEDS]
                ys = [LS[(exp, s, stem)][1]["norm"][2] for s in SEEDS]
                ax1.plot(xs, ys, mk, ms=3.5, color=COLOR[exp], mfc="white" if stem == "ema1_best" else COLOR[exp])
        ax1.set_title("(a) layer 3: norm of the weights into BatchNorm")
        ax1.set_xlabel("epoch")
        ax1.set_ylabel("Frobenius norm |W3|")
        ax1.set_xlim(0, 121)
        ax1.legend(fontsize=7, loc="upper right")
        lr = lr_curve()
        D3 = 512 * 512
        epochs = np.arange(1, EPOCHS + 1)
        for exp, ls in (("E028", "-"), ("E029", "--")):
            tr = recs[(exp, 7)]
            eta = np.array([lr[e * SPE - 1] * math.sqrt(D3) * dg["rho_epoch"][e - 1][2] / tr[e][2] for e in epochs])
            ax2.plot(epochs, eta, color=COLOR[exp], lw=1.2, ls=ls, label=LABEL[exp])
            for stem in ("ema1", "best"):
                es_ = [info[(exp, s)][stem] for s in SEEDS]
                ax2.plot(es_, [eta[e - 1] for e in es_], "o", ms=3.5, color=COLOR[exp],
                         mfc=COLOR[exp] if stem == "ema1" else "white")
            if exp == "E028":  # the same lr and rho with the norm held at its epoch-30 value: the anneal of lr alone
                fixed = np.array([lr[e * SPE - 1] * math.sqrt(D3) * dg["rho_epoch"][e - 1][2] / tr[30][2]
                                  for e in epochs])
                ax2.plot(epochs, fixed, color=COLOR[exp], lw=0.9, ls=":", label="E028 with |W3| held at epoch 30")
        ax2.set_yscale("log")
        ax2.set_title("(b) effective angular step of layer 3")
        ax2.set_xlabel("epoch")
        ax2.set_ylabel("lr sqrt(D) rho / |W3| (rad per step)")
        ax2.set_xlim(0, 121)
        ax2.legend(fontsize=7, loc="lower left")
        for exp in EXPS:
            C = [curves(exp, s) for s in SEEDS]
            ep = C[0]["epoch"]
            v = np.array([c["train"] for c in C])
            mu, sd = v.mean(0), v.std(0, ddof=1)
            sel = ep >= 50
            ax3.fill_between(ep[sel], (mu - sd)[sel], (mu + sd)[sel], color=COLOR[exp], alpha=0.18, lw=0)
            ax3.plot(ep[sel], mu[sel], color=COLOR[exp], lw=1.2, label=LABEL[exp])
        ax3.set_title("(c) running training BCE (training mode)")
        ax3.set_xlabel("epoch")
        ax3.set_ylabel("training BCE (lower: closer fit)")
        ax3.set_xlim(50, 121)
        ax3.legend(fontsize=7, loc="lower left")
        for exp in EXPS:
            pts = [(CACHE[("cm", exp, s, k)]["epoch"], CACHE[("cm", exp, s, k)]["gap"]) for s in SEEDS
                   for k in ("ema1_best", "best", "es_trigger", "last") if ("cm", exp, s, k) in CACHE]
            if pts:
                xs, ys = zip(*pts)
                ax4.plot(xs, ys, "o", ms=3.5, color=COLOR[exp], label=LABEL[exp], alpha=0.9)
        ax4.set_title("(d) generalization gap at fixed weights")
        ax4.set_xlabel("epoch of the checkpoint")
        ax4.set_ylabel("val BCE - train BCE (lower is better)")
        ax4.set_xlim(60, 121)
        ax4.legend(fontsize=7, loc="upper left")
        plots.save(fig, str(FIG_DIR / "i003-final-mechanism"))
    print(f"   wrote {FIG_DIR / 'i003-final-mechanism.png'} and .pdf")


# ---------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--only", default="0,1,2,3,4,5,6")
    ap.add_argument("--json")
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    want = {int(x) for x in args.only.split(",") if x.strip()}
    if args.no_figures:
        want.discard(6)
    t0 = time.time()
    print("I003 final models: diagnosis of the late memorization of the BatchNorm networks (E028, E029 against E022) "
          "and I005's post hoc check; validation only, CPU")
    with threadpool_limits(args.threads):  # forward passes run under no_grad (logits); 3b takes input gradients
        section0()
        for k, fn in ((1, section1), (2, section2), (3, section3), (4, section4), (5, section5)):
            if k in want or (k in (1, 2, 4) and 6 in want):
                fn()
        if 6 in want:
            section6()
    print(f"\n(done in {time.time() - t0:.0f} s)")
    if args.json:
        Path(args.json).write_text(json.dumps(OUT, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

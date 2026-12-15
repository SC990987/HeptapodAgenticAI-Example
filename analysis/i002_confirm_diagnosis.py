"""I002 confirmation (E019-E021, queue q010), fix-workflow step 4: an independent check of the registered verdicts and
a diagnosis of the 9 runs beyond the pre-registered readout (analysis/i002_confirm_readout.py, which decides the
rules). Validation only, on the CPU.

    python analysis/i002_confirm_diagnosis.py [--json OUT] [--threads 3] [--only 0,1,2,3,4,5]

Runs, seeds 1-3 of each (runs/<group>-s<seed>): E019 weight decay 2e-2 at 120 epochs (i002-wd2e-2-120ep/e436bf34ef),
E020 weight decay 4e-2 (i002-wd4e-2/c7116377e7), E021 weight decay 2e-2 with symmetry copies
(i002-wd2e-2-symmetry/5d777b19e9); the comparator E014, weight decay 2e-2 at 40 epochs (i002-wd2e-2/87a97516e5); as
references the screen's control E011 (i002-control/427d380b5e, wd 1e-4) and E017, symmetry copies at wd 1e-4
(i002-symmetry/94f061ec2c), and E003's DN at the 2014-rule stop (runs/baldi2014-dn-all-published/21642f2c1e-s1..s5,
stored scores). Seed k of every modern arm starts from the same initial weights and data order (higgs.train), and the
symmetry arms E017 and E021 of seed k draw the same symmetry elements (higgs.augment: a stream of (seed, epoch)).
Run directories are only read; nothing is written there; the test split is never read.

Sources: metrics.jsonl ('eval': val AUC and BCE of the live weights after each epoch, with the lr of the epoch's last
step, and the EMA readouts auc_ema1/loss_ema1/auc_ema5/loss_ema5 on the full validation split at the epochs where the
training loop evaluated them: every 5 epochs, at each new best val AUC of the live weights, and at the stop; 'train':
the running training BCE of each 2000-step interval, in train mode, on augmented rows in E017 and E021), status.json,
summary.json, eval/val.json, eval/val_scores.npz (float32 probabilities), stdout.log, and the checkpoints best.pt (the
epoch with the highest val AUC of the live weights), es_trigger.pt (the first patience-10 signal on val BCE, deferred
to min_epochs: E019 and E020 only), last.pt (final weights, AdamW state), ema1.pt and ema5.pt (the EMAs at the stop).

  0. The registered verdicts, recomputed from the run files with no code from the readout: run health (state, stop
     reason, resumes, events, active minutes, median samples/s, commit); the final weights' val BCE and AUC
     (eval/val.json, checked against the last 'eval' record and the stored scores); E014's mean and sample SD and the
     derived bounds; E019's rule (final minus lowest val BCE, peak minus final val AUC, per seed and in the mean); the
     common rule for E020 and E021; the choice of the final configuration. Also, for the records: each arm minus E014,
     paired by seed (mean, SD, paired t 95% interval, df 2; Welch p over seeds), paired DeLong per seed on the stored
     scores, and E019's rule on a 5-epoch trailing mean of the curve (information only: the epoch-to-epoch noise of
     the live weights near the minimum).
  1. E021 seed 1: (a) per-epoch differences seed 1 minus the mean of seeds 2-3 of the same arm, in val BCE, val AUC
     and the running training BCE, for E021, E014 (same initial weights and data order, no copies) and E017 (same
     initial weights, data order and symmetry draws, wd 1e-4); (b) the largest rise of the running training BCE
     between two records of one epoch, against I003's +0.019 to +0.067; (c) hidden layers at best.pt and last.pt on
     the first 20,000 validation rows (dead units: largest pre-activation below -10; median |pre-activation|; weight
     norms; logit SD), AdamW's sqrt(exp_avg_sq) per weight matrix; (d) the logged EMA readouts; (e) stdout.log lines
     other than the epoch lines; (f) the fixed-weight training BCE (500,000 training rows drawn with numpy's
     default_rng(20261213), eval mode) and val BCE from the checkpoint logits; (g) whether seed 1's deficit is
     uniform: its val AUC against seeds 2 and 3 in the 93 slices of section 4.
  2. E019's late rise: (a) per seed, the live curve's lowest val BCE and peak val AUC with their epochs, lr and AdamW
     timescale 1/(lr x wd x 9,765), the change of the val BCE, the running training BCE and their gap from the lowest
     epoch to epoch 120; (b) the logged EMA readouts of E019, E014 and E011 (lowest val BCE and peak val AUC of each
     EMA and their epochs, against the final live weights); (c) per checkpoint (E019: best, es_trigger, last, ema1,
     ema5; E014: best, last), from logits recomputed on the CPU (float64 from float32): val BCE, isotonic-recalibrated
     val BCE (in-sample on the 500k rows, as the readout), its calibration part (raw minus isotonic), the logistic
     recalibration a + b z (slope b and its BCE), val AUC, fixed-weight training BCE and AUC, the gaps, the logit
     spread (SD, IQR/1.349, largest |logit|) and the logit quantiles by class; (d) the changes from es_trigger.pt and
     from best.pt to last.pt, split into a ranking part (the change of the isotonic BCE) and a calibration part; where
     the per-event loss increase sits (share from the 1% and 10% of events with the largest increase, by class, by
     decile of the earlier checkpoint's logit); (e) the live weights at the EMA-1's lowest val BCE, and the
     epoch-to-epoch noise of the EMA-1 and the live readouts (consecutive epochs that both have an EMA-1 readout,
     epochs 60-120); (f) jumps of the running training BCE above 0.005 within an epoch (E019, E014), with the lr and
     the val AUC around them.
  3. E020: (a) per seed, the epochs with val AUC below 0.6, the running-training-BCE records at or above 0.68 (the
     base-rate entropy is 0.6913), the largest rise between two records of one epoch, the spikes above +0.05 with the
     lr as a fraction of its peak; (b) the slope at the stop (val BCE and AUC over the last 5 and 10 epochs) against
     E014; (c) hidden layers at es_trigger.pt and last.pt, AdamW's sqrt(v); (d) the fixed-weight gap, recalibrated BCE
     and calibration slope of the final weights; (e) the logged EMA-5 readouts against the live weights; (f) the
     per-epoch shrink factor exp(-lr x wd x 9,765) of decoupled decay at the peak lr.
  4. Where E019 gains over E014 (final weights, seed pairs): checkpoint logits (checked against the stored scores and
     eval/val.json); (a) val AUC and BCE in 93 slices (validation deciles of the 7 high-level masses, lepton pT and
     the missing energy; the number of b-tagged jets), with E003's DN AUC per slice; (b) the AUC split by bands of the
     background efficiency (false-positive rate) of the ROC curve, and the signal efficiency at fixed background
     efficiency; (c) the val BCE by decile of the DN's mean score (a difficulty axis independent of both arms) and by
     class; (d) by the number of b-tagged jets, the fixed-weight training BCE and the val BCE of both arms; (e)
     `discovery_z` of the final weights.
  5. Figures (labmind.plots style, PNG and PDF) in reports/I002-modern-mlp-peaks-early-then-memorizes/figures/:
     i002-confirm-e019-curves, i002-confirm-e019-late-rise, i002-confirm-e020-instability, i002-confirm-e021-seed1,
     i002-confirm-e019-gain-by-slice.

Results: see the experiment records E019-E021 (Results, Analysis), which quote this script's output of 2026-12-15.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from matplotlib.lines import Line2D
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parent))
from q006_checkpoints import logits_of, model_from  # noqa: E402

from labmind import plots  # noqa: E402
from labmind.metrics import roc_auc  # noqa: E402
from labmind.stats import delong_test  # noqa: E402

from higgs.data import FEATURE_NAMES, PAPER_RANGES, load_split  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports/I002-modern-mlp-peaks-early-then-memorizes/figures"
SEEDS = (1, 2, 3)
ARMS = {  # record: (label, run group, weight decay, epochs)
    "E011": ("control, wd 1e-4, 40 epochs", "i002-control/427d380b5e", 1e-4, 40),
    "E014": ("wd 2e-2, 40 epochs", "i002-wd2e-2/87a97516e5", 2e-2, 40),
    "E017": ("symmetry copies, wd 1e-4, 40 epochs", "i002-symmetry/94f061ec2c", 1e-4, 40),
    "E019": ("wd 2e-2, 120 epochs", "i002-wd2e-2-120ep/e436bf34ef", 2e-2, 120),
    "E020": ("wd 4e-2, 40 epochs", "i002-wd4e-2/c7116377e7", 4e-2, 40),
    "E021": ("wd 2e-2 + symmetry copies, 40 epochs", "i002-wd2e-2-symmetry/5d777b19e9", 2e-2, 40),
}
NEW = ("E019", "E020", "E021")
DN = [ROOT / f"runs/baldi2014-dn-all-published/21642f2c1e-s{k}" for k in range(1, 6)]
STEPS_PER_EPOCH = 10_000_000 // 1024  # 9,765
PEAK_LR = 4e-3
SUBSET_SEED, SUBSET_N = 20261213, 500_000
N_VAL = 500_000
CLIP = float(np.log((1 - 1e-7) / 1e-7))  # 16.118: |logit| of a stored score clipped to [1e-7, 1 - 1e-7]
COLOR = {"E011": plots.BASELINE_COLOR, "E014": plots.PALETTE[2], "E017": plots.PALETTE[5], "E019": plots.PALETTE[0],
         "E020": plots.PALETTE[1], "E021": plots.PALETTE[6]}


def run_dir(arm: str, s: int) -> Path:
    return ROOT / "runs" / f"{ARMS[arm][1]}-s{s}"


def rid(arm: str, s: int) -> str:
    return f"{ARMS[arm][1]}-s{s}"


def msd(v) -> tuple[float, float]:
    v = np.asarray(v, dtype=np.float64)
    return float(v.mean()), float(v.std(ddof=1)) if v.size > 1 else float("nan")


def tau_epochs(lr: float, wd: float) -> float:
    """AdamW's averaging timescale in epochs, 1 / (lr x wd x steps per epoch) (arxiv:2405.13698, Eq. eq:tauepoch)."""
    return 1.0 / (lr * wd * STEPS_PER_EPOCH)


_READ: dict[Path, dict] = {}


def read(d: Path) -> dict:
    """Per-epoch validation records (live weights and logged EMAs), 2000-step 'train' records, events, status."""
    if d in _READ:
        return _READ[d]
    rows = [json.loads(line) for line in open(d / "metrics.jsonl") if line.strip()]
    by = {r["epoch"]: r for r in rows if r.get("kind") == "eval" and r.get("split", "val") == "val"}
    ev = [by[e] for e in sorted(by)]
    tr = [r for r in rows if r.get("kind") == "train"]
    n = len(ev)
    per_ep: dict[int, list[float]] = {}
    for r in tr:  # 'train' epochs are 0-based, 'eval' epochs count completed epochs
        per_ep.setdefault(r["epoch"] + 1, []).append(r["loss"])
    ema = {k: {r["epoch"]: r[k] for r in ev if k in r} for k in ("loss_ema1", "auc_ema1", "loss_ema5", "auc_ema5")}
    out = {"epoch": np.array([r["epoch"] for r in ev]), "auc": np.array([r["auc"] for r in ev]),
           "loss": np.array([r["loss"] for r in ev]), "lr": np.array([r["lr"] for r in ev]),
           "train": np.array([np.mean(per_ep[e]) if e in per_ep else np.nan for e in range(1, n + 1)]),
           "tr_step": np.array([r["step"] for r in tr]), "tr_loss": np.array([r["loss"] for r in tr]),
           "tr_lr": np.array([r["lr"] for r in tr]), "tr_epoch": np.array([r["epoch"] + 1 for r in tr]),
           "tr_sps": np.array([r["samples_per_s"] for r in tr]), "ema": ema,
           "events": [r for r in rows if r.get("kind") == "event"],
           "status": json.loads((d / "status.json").read_text()),
           "summary": json.loads((d / "summary.json").read_text()),
           "val": json.loads((d / "eval/val.json").read_text())}
    _READ[d] = out
    return out


def within_epoch_rises(R: dict) -> np.ndarray:
    """Rise of the running training BCE between consecutive 'train' records of the same epoch (NaN across epochs: the
    last 1,765 steps of an epoch are never logged)."""
    same = R["tr_epoch"][1:] == R["tr_epoch"][:-1]
    return np.where(same, np.diff(R["tr_loss"]), np.nan)


def trailing_mean(x: np.ndarray, k: int = 5) -> np.ndarray:
    c = np.cumsum(np.insert(x.astype(np.float64), 0, 0.0))
    out = np.full(len(x), np.nan)
    out[k - 1:] = (c[k:] - c[:-k]) / k
    return out


# ---------------------------------------------------------------- data and checkpoint logits
_DATA: dict[str, tuple[np.ndarray, np.ndarray]] = {}


def val_data() -> tuple[np.ndarray, np.ndarray]:
    if "val" not in _DATA:
        X, y = load_split({"root": str(ROOT / "data/processed"), "protocol": "paper", "features": "all"}, "val")
        assert X.shape == (N_VAL, 28)
        _DATA["val"] = (X, y.astype(np.float64))
    return _DATA["val"]


def train_subset() -> tuple[np.ndarray, np.ndarray]:
    """The 500,000 training rows of analysis/q006_checkpoints.py: default_rng(20261213), without replacement, sorted."""
    if "sub" not in _DATA:
        a, b = PAPER_RANGES["train"]
        assert (a, b) == (0, 10_000_000)
        rows = np.sort(np.random.default_rng(SUBSET_SEED).choice(np.arange(a, b), SUBSET_N, replace=False))
        X = np.load(ROOT / "data/processed/X.npy", mmap_mode="r")
        y = np.load(ROOT / "data/processed/y.npy", mmap_mode="r")
        _DATA["sub"] = (np.array(X[rows], dtype=np.float32), np.asarray(y[rows]).astype(np.float64))
    return _DATA["sub"]


_LOGITS: dict[tuple, np.ndarray] = {}


def logits(arm: str, s: int, ck: str, split: str = "val") -> np.ndarray:
    """Logits (float64 from the float32 network) of checkpoints/<ck>.pt on the CPU, eval mode."""
    key = (arm, s, ck, split)
    if key not in _LOGITS:
        d = run_dir(arm, s)
        saved = torch.load(d / "checkpoints" / f"{ck}.pt", map_location="cpu", weights_only=True)
        X = val_data()[0] if split == "val" else train_subset()[0]
        _LOGITS[key] = logits_of(model_from(d, saved["model"], "cpu"), X, "cpu")
    return _LOGITS[key]


def ck_epoch(arm: str, s: int, ck: str) -> int:
    saved = torch.load(run_dir(arm, s) / "checkpoints" / f"{ck}.pt", map_location="cpu", weights_only=True)
    return int(saved["state"]["epoch"]) if ck == "last" else int(saved["epoch"])


def bce_events(y: np.ndarray, z: np.ndarray) -> np.ndarray:
    return np.logaddexp(0.0, z) - y * z


def isotonic_bce(y: np.ndarray, z: np.ndarray) -> float:
    """Mean BCE after an isotonic regression of y on z fitted on the same rows (as the readout)."""
    from sklearn.isotonic import IsotonicRegression

    p = IsotonicRegression(out_of_bounds="clip").fit(z, y).predict(z)
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float((-(y * np.log(p) + (1 - y) * np.log(1 - p))).mean())


def platt(y: np.ndarray, z: np.ndarray) -> tuple[float, float, float]:
    """(a, b, BCE) of the logistic recalibration a + b z fitted in-sample (L-BFGS, as analysis/q006_review_recalib.py)."""
    from scipy.optimize import minimize

    def f(w):
        t = w[0] + w[1] * z
        return (np.logaddexp(0.0, t) - y * t).mean()

    def g(w):
        p = 1 / (1 + np.exp(-np.clip(w[0] + w[1] * z, -700, 700)))
        return np.array([np.mean(p - y), np.mean((p - y) * z)])

    w = minimize(f, np.array([0.0, 1.0]), jac=g, method="L-BFGS-B").x
    return float(w[0]), float(w[1]), float(f(w))


def ck_readout(arm: str, s: int, ck: str) -> dict:
    yv = val_data()[1]
    yt = train_subset()[1]
    zv, zt = logits(arm, s, ck, "val"), logits(arm, s, ck, "sub")
    a, b, pb = platt(yv, zv)
    r = {"epoch": ck_epoch(arm, s, ck), "val_bce": float(bce_events(yv, zv).mean()), "val_iso": isotonic_bce(yv, zv),
         "platt_a": a, "platt_b": b, "val_platt": pb, "val_auc": roc_auc(yv, zv),
         "train_bce": float(bce_events(yt, zt).mean()), "train_auc": roc_auc(yt, zt),
         "logit_sd": float(zv.std()), "logit_robust_sd": float(np.subtract(*np.percentile(zv, [75, 25])) / 1.349),
         "max_abs_logit": float(np.abs(zv).max()), "n_beyond_clip": int((np.abs(zv) > CLIP).sum()),
         "q_sig": np.percentile(zv[yv == 1], [1, 5, 25, 50, 75, 95, 99]).tolist(),
         "q_bkg": np.percentile(zv[yv == 0], [1, 5, 25, 50, 75, 95, 99]).tolist()}
    r["cal_part"] = r["val_bce"] - r["val_iso"]
    r["gap"] = r["val_bce"] - r["train_bce"]
    r["auc_gap"] = r["train_auc"] - r["val_auc"]
    return r


@torch.no_grad()
def layer_stats(arm: str, s: int, ck: str, n_rows: int = 20_000) -> dict:
    """Per hidden layer on the first 20,000 validation rows: dead units (largest pre-activation below -10, as
    analysis/q006_checkpoints.py), median |pre-activation|; weight norms; logit SD."""
    d = run_dir(arm, s)
    saved = torch.load(d / "checkpoints" / f"{ck}.pt", map_location="cpu", weights_only=True)
    m = model_from(d, saved["model"], "cpu")
    h = torch.from_numpy(val_data()[0][:n_rows])
    layers = []
    for blk in m.blocks:
        pre = blk.linear(h)
        h = blk.act(pre)
        layers.append({"dead": float((pre.max(dim=0).values < -10).float().mean()),
                       "med_abs_pre": float(pre.abs().median()), "pre_max": float(pre.max())})
    z = m.out(h).squeeze(-1)
    norms = {k: float(v.norm()) for k, v in saved["model"].items() if k.endswith("weight")}
    return {"epoch": ck_epoch(arm, s, ck), "layers": layers, "logit_sd": float(z.std()), "weight_norms": norms,
            "weight_norm_total": math.sqrt(sum(v * v for v in norms.values()))}


def adam_sqrt_v(arm: str, s: int) -> dict:
    """Median sqrt(exp_avg_sq) per weight matrix of checkpoints/last.pt (group 0: the weight matrices)."""
    saved = torch.load(run_dir(arm, s) / "checkpoints/last.pt", map_location="cpu", weights_only=True)
    opt = saved["optimizer"]
    names_w = [k for k in saved["model"] if k.endswith("weight")]
    order = opt["param_groups"][0]["params"]
    return {names_w[j]: float(torch.sqrt(opt["state"][i]["exp_avg_sq"].double()).median())
            for j, i in enumerate(order) if i in opt["state"]}


def short(name: str) -> str:
    return f"W{int(name.split('.')[1]) + 1}" if name.startswith("blocks") else "Wout"


# ---------------------------------------------------------------- 0. the registered verdicts, recomputed
def section0(out: dict) -> None:
    print("0. Registered verdicts recomputed from the run files (no code from analysis/i002_confirm_readout.py)")
    print("| record | run | state | stop reason | resumes | events | epochs | active min | median samples/s | commit |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    out["health"] = {}
    for arm in ("E014",) + NEW:
        for s in SEEDS:
            d = run_dir(arm, s)
            R = read(d)
            st = R["status"]
            meta = json.loads((d / "meta.json").read_text())
            rec = {"state": st["state"], "reason": st.get("reason"), "resumes": st.get("resumes"),
                   "events": [f"{e.get('event')}@{e.get('epoch')}" for e in R["events"]], "epochs": int(R["epoch"][-1]),
                   "active_min": st["active_seconds"] / 60, "median_sps": float(np.median(R["tr_sps"])),
                   "commit": meta["env"]["git"]["commit"][:7], "started": st["started_at"], "finished": st["finished_at"]}
            out["health"][rid(arm, s)] = rec
            print(f"| {arm} | `{rid(arm, s)}` | {rec['state']} | {rec['reason']} | {rec['resumes']} | "
                  f"{', '.join(rec['events'])} | {rec['epochs']} | {rec['active_min']:.1f} | "
                  f"{rec['median_sps'] / 1e3:.0f}k | {rec['commit']} |")

    # registered values with their checks
    reg: dict[tuple[str, int], dict] = {}
    for arm in ARMS:
        for s in SEEDS:
            d = run_dir(arm, s)
            R = read(d)
            v = R["val"]
            n_ep = ARMS[arm][3]
            assert v["checkpoint"] == "final" and v["epoch"] == n_ep and v["n"] == N_VAL, rid(arm, s)
            assert list(R["epoch"]) == list(range(1, n_ep + 1)), f"{rid(arm, s)}: not one eval record per epoch"
            assert v["loss"] == R["loss"][-1] and v["auc"] == R["auc"][-1], f"{rid(arm, s)}: eval/val.json != epoch {n_ep}"
            sc = np.load(d / "eval/val_scores.npz")["score"]
            assert sc.shape == (N_VAL,) and sc.min() < sc.max(), f"{rid(arm, s)}: constant or wrong-sized scores"
            reg[(arm, s)] = {"bce": float(v["loss"]), "auc": float(v["auc"]), "lowest": float(R["loss"].min()),
                             "lowest_epoch": int(R["epoch"][R["loss"].argmin()]), "peak": float(R["auc"].max()),
                             "peak_epoch": int(R["epoch"][R["auc"].argmax()])}
    out["registered"] = {f"{a} s{s}": v for (a, s), v in reg.items()}
    print("   final weights (eval/val.json = the last 'eval' record; scores not constant), per seed: val BCE / val AUC")
    for arm in ARMS:
        b = [reg[(arm, s)]["bce"] for s in SEEDS]
        a = [reg[(arm, s)]["auc"] for s in SEEDS]
        print(f"   {arm} {ARMS[arm][0]}: " + ", ".join(f"s{s} {x:.5f} / {y:.5f}" for s, x, y in zip(SEEDS, b, a))
              + f"; mean +- SD {msd(b)[0]:.5f} +- {msd(b)[1]:.5f} / {msd(a)[0]:.5f} +- {msd(a)[1]:.5f}")

    cb = np.array([reg[("E014", s)]["bce"] for s in SEEDS])
    ca = np.array([reg[("E014", s)]["auc"] for s in SEEDS])
    m, sd = cb.mean(), cb.std(ddof=1)
    am, asd = ca.mean(), ca.std(ddof=1)
    thr, floor, band = m - 2 * sd, am - asd, 2 * sd
    print(f"   E014: val BCE {m:.5f} +- {sd:.5f}, val AUC {am:.5f} +- {asd:.5f}; threshold {thr:.5f}, floor {floor:.5f}, "
          f"tie band {band:.5f}")
    verdicts = {}
    # E019, as its record words it
    db = np.array([reg[("E019", s)]["bce"] - reg[("E019", s)]["lowest"] for s in SEEDS])
    da = np.array([reg[("E019", s)]["peak"] - reg[("E019", s)]["auc"] for s in SEEDS])
    sup = bool((db <= 0.002).all() and (da <= 0.0005).all())
    ref = bool(db.mean() > 0.005 or da.mean() > 0.001)
    verdicts["E019"] = "supported" if sup else ("refuted" if ref else "inconclusive")
    print("   E019: final - lowest val BCE " + ", ".join(f"{x:+.5f}" for x in db) + f" (mean {db.mean():+.5f}); peak - "
          "final val AUC " + ", ".join(f"{x:+.5f}" for x in da) + f" (mean {da.mean():+.5f}); lowest at epochs "
          f"{[reg[('E019', s)]['lowest_epoch'] for s in SEEDS]}, peaks at {[reg[('E019', s)]['peak_epoch'] for s in SEEDS]}"
          f" -> {verdicts['E019']}")
    out["e019_rule"] = {"bce_final_minus_lowest": db.tolist(), "auc_peak_minus_final": da.tolist(),
                        "verdict": verdicts["E019"]}
    for arm in ("E020", "E021"):
        b = np.array([reg[(arm, s)]["bce"] for s in SEEDS])
        a = np.array([reg[(arm, s)]["auc"] for s in SEEDS])
        c1, c2, c3 = bool(m - b.mean() > band), bool((b < cb).all()), bool(a.mean() >= floor)
        verdicts[arm] = "supported" if (c1 and c2 and c3) else ("refuted" if not b.mean() < m else "inconclusive")
        print(f"   {arm}: mean val BCE {b.mean():.5f} (E014 {m:.5f}; below the threshold {thr:.5f}: {c1}); per seed minus "
              f"E014 " + ", ".join(f"{x:+.5f}" for x in b - cb) + f" (all < 0: {c2}); mean val AUC {a.mean():.5f} (>= floor "
              f"{floor:.5f}: {c3}) -> {verdicts[arm]}")
    arms = {k: (float(np.mean([reg[(k, s)]["bce"] for s in SEEDS])), float(np.mean([reg[(k, s)]["auc"] for s in SEEDS])))
            for k in ("E014", "E019", "E020", "E021")}
    elig = [k for k in arms if arms[k][1] >= floor]
    low = min(elig, key=lambda k: arms[k][0])
    tied = [k for k in elig if arms[k][0] - arms[low][0] <= band]
    cost = {"E014": (40, 1), "E020": (40, 1), "E021": (40, 2), "E019": (120, 1)}
    choice = min(tied, key=lambda k: (cost[k], k != "E014"))
    print(f"   final choice: eligible {elig} (mean val AUC >= {floor:.5f}); lowest mean val BCE {low} ({arms[low][0]:.5f}); "
          f"tied within {band:.5f}: {tied} -> {choice}")
    out["verdicts"], out["final_choice"] = verdicts, choice

    # effects for the records: arm minus E014, paired by seed
    from scipy import stats
    tq = float(stats.t.ppf(0.975, len(SEEDS) - 1))
    out["paired"] = {}
    print("   arm minus E014, paired by seed: mean +- SD [paired t 95%, df 2]; Welch p over seeds")
    for arm in NEW:
        rec = {}
        for key, lab in (("bce", "val BCE"), ("auc", "val AUC")):
            v = np.array([reg[(arm, s)][key] for s in SEEDS])
            c = np.array([reg[("E014", s)][key] for s in SEEDS])
            dd = v - c
            h = tq * dd.std(ddof=1) / math.sqrt(len(dd))
            p = float(stats.ttest_ind(v, c, equal_var=False).pvalue)
            rec[key] = {"diffs": dd.tolist(), "mean": float(dd.mean()), "sd": float(dd.std(ddof=1)),
                        "ci95": [float(dd.mean() - h), float(dd.mean() + h)], "welch_p": p}
        out["paired"][arm] = rec
        print(f"   {arm}: " + "; ".join(
            f"{lab} {rec[k]['mean']:+.5f} +- {rec[k]['sd']:.5f} [{rec[k]['ci95'][0]:+.5f}, {rec[k]['ci95'][1]:+.5f}], "
            f"Welch p {rec[k]['welch_p']:.2g}" for k, lab in (("bce", "val BCE"), ("auc", "val AUC"))))
    print("   paired DeLong on the stored validation scores, arm minus E014, same seed: dAUC (z, p)")
    out["delong"] = {}
    y = None
    for arm in NEW:
        res = []
        for s in SEEDS:
            za = np.load(run_dir("E014", s) / "eval/val_scores.npz")
            zb = np.load(run_dir(arm, s) / "eval/val_scores.npz")
            if y is None:
                y = za["y"].astype(np.float64)
            assert np.array_equal(zb["y"].astype(np.float64), y)
            t = delong_test(y, za["score"].astype(np.float64), zb["score"].astype(np.float64))
            res.append(t)
        out["delong"][arm] = res
        print(f"   {arm}: " + "; ".join(f"s{s} {t.get('diff', float('nan')):+.5f} (z {t.get('z', float('nan')):+.1f}, "
                                      f"p {t.get('p', float('nan')):.1g})" for s, t in zip(SEEDS, res)))
    # E019's rule on a 5-epoch trailing mean of the curve (information only)
    print("   E019 on a 5-epoch trailing mean of the live curve (information; the rule reads the raw epochs):")
    out["e019_smoothed"] = {}
    for s in SEEDS:
        R = read(run_dir("E019", s))
        tl, ta = trailing_mean(R["loss"]), trailing_mean(R["auc"])
        i_lo, i_pk = int(np.nanargmin(tl)), int(np.nanargmax(ta))
        rec = {"bce_rise": float(tl[-1] - tl[i_lo]), "lowest_epoch_end": int(R["epoch"][i_lo]),
               "auc_drop": float(ta[i_pk] - ta[-1]), "peak_epoch_end": int(R["epoch"][i_pk]),
               "noise_sd_bce_80_120": float(np.std(np.diff(R["loss"][79:]), ddof=1) / math.sqrt(2)),
               "noise_sd_auc_80_120": float(np.std(np.diff(R["auc"][79:]), ddof=1) / math.sqrt(2))}
        out["e019_smoothed"][s] = rec
        print(f"   s{s}: val BCE (epochs 116-120 mean) - lowest 5-epoch mean (ending at epoch {rec['lowest_epoch_end']}) "
              f"{rec['bce_rise']:+.5f}; highest 5-epoch mean AUC (ending {rec['peak_epoch_end']}) - epochs 116-120 "
              f"{rec['auc_drop']:+.5f}; epoch-to-epoch noise SD over epochs 80-120 (SD of first differences / sqrt 2): "
              f"BCE {rec['noise_sd_bce_80_120']:.5f}, AUC {rec['noise_sd_auc_80_120']:.5f}")


# ---------------------------------------------------------------- slices (sections 1g and 4)
def slices() -> dict[str, np.ndarray]:
    X, _ = val_data()
    F = {n: i for i, n in enumerate(FEATURE_NAMES)}
    feats = ["m_jj", "m_jjj", "m_lv", "m_jlv", "m_bb", "m_wbb", "m_wwbb", "lepton_pt", "missing_energy_magnitude"]
    out = {}
    for f in feats:
        x = X[:, F[f]]
        edges = np.quantile(x, np.linspace(0, 1, 11))
        out[f] = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, 9)
    btag = [F[f"jet{j}_btag"] for j in range(1, 5)]
    out["n_btag"] = np.minimum((X[:, btag] > 0).sum(axis=1), 3)
    return out


def stored(arm: str, s: int) -> np.ndarray:
    return np.load(run_dir(arm, s) / "eval/val_scores.npz")["score"].astype(np.float64)


# ---------------------------------------------------------------- 1. E021 seed 1
def section1(out: dict) -> None:
    print("\n1. E021 seed 1")
    out["e021"] = {}
    R = {(a, s): read(run_dir(a, s)) for a in ("E014", "E017", "E021", "E011") for s in SEEDS}
    print("   (a) seed 1 minus the mean of seeds 2-3 of the same arm (same initial weights and data order across arms; "
          "E017 and E021 also share the symmetry draws): val BCE / val AUC / running training BCE")
    print("| epoch | " + " | ".join(f"{a} dBCE | {a} dAUC | {a} d train BCE" for a in ("E021", "E014", "E017")) + " |")
    print("|---|" + "---|" * 9)
    rows = {}
    for e in (1, 5, 10, 15, 20, 25, 30, 35, 40):
        cells = []
        for a in ("E021", "E014", "E017"):
            f = lambda k: R[(a, 1)][k][e - 1] - 0.5 * (R[(a, 2)][k][e - 1] + R[(a, 3)][k][e - 1])  # noqa: E731
            rows.setdefault(a, {})[e] = (f("loss"), f("auc"), f("train"))
            cells += [f"{f('loss'):+.4f}", f"{f('auc'):+.4f}", f"{f('train'):+.4f}"]
        print(f"| {e} | " + " | ".join(cells) + " |")
    out["e021"]["seed1_minus_23"] = {a: {str(e): v for e, v in r.items()} for a, r in rows.items()}
    # the epoch from which seed 1's running training BCE stays above both other seeds (E021, E014)
    for a in ("E021", "E014", "E017"):
        t = np.array([R[(a, s)]["train"] for s in SEEDS])
        above = (t[0] > t[1]) & (t[0] > t[2])
        first = next((i + 1 for i in range(len(above)) if above[i:].all()), None)
        print(f"   {a}: seed 1's running training BCE is above both other seeds from epoch {first} on; at epoch 40 "
              f"{t[0, -1]:.4f} against {t[1, -1]:.4f}, {t[2, -1]:.4f}")
        out["e021"][f"{a}_train_above_from"] = first

    print("   (b) largest rise of the running training BCE between two records of one epoch (I003's collapses: +0.019 to "
          "+0.067; E008's 5x512 control at most +0.0013)")
    out["e021"]["largest_rise"] = {}
    for a in ("E011", "E014", "E017", "E021"):
        vals = []
        for s in SEEDS:
            r = within_epoch_rises(R[(a, s)])
            vals.append(float(np.nanmax(r)))
        out["e021"]["largest_rise"][a] = vals
        print(f"   {a}: " + ", ".join(f"s{s} {v:+.4f}" for s, v in zip(SEEDS, vals)))

    print("   (c) hidden layers 1-5 on the first 20,000 validation rows: dead % | median |pre-activation| | weight norms "
          "(W1-W5, Wout) | logit SD")
    out["e021"]["layers"] = {}
    for a in ("E021", "E014", "E017"):
        for s in SEEDS:
            for ck in ("best", "last") if a == "E021" else ("last",):
                L = layer_stats(a, s, ck)
                out["e021"]["layers"][f"{a} s{s} {ck}"] = L
                print(f"   {a} s{s} {ck:4s} (epoch {L['epoch']}): dead % " + " ".join(f"{100 * x['dead']:.0f}" for x in L["layers"])
                      + " | med |pre| " + " ".join(f"{x['med_abs_pre']:.2f}" for x in L["layers"])
                      + " | norms " + " ".join(f"{v:.1f}" for v in L["weight_norms"].values())
                      + f" (all {L['weight_norm_total']:.1f}) | logit SD {L['logit_sd']:.3f}")
    print("   AdamW sqrt(exp_avg_sq) at last.pt, median per weight matrix")
    out["e021"]["adam"] = {}
    for a in ("E021", "E014"):
        for s in SEEDS:
            v = adam_sqrt_v(a, s)
            out["e021"]["adam"][f"{a} s{s}"] = v
            print(f"   {a} s{s}: " + ", ".join(f"{short(k)} {x:.2e}" for k, x in v.items()))

    print("   (d) logged EMA readouts (full validation split): lowest val BCE and highest val AUC of each EMA, with epochs")
    out["e021"]["ema"] = {}
    for a in ("E021", "E014", "E017"):
        for s in SEEDS:
            e = R[(a, s)]["ema"]
            rec = {}
            for k in ("ema1", "ema5"):
                lo = min(e[f"loss_{k}"], key=e[f"loss_{k}"].get)
                pk = max(e[f"auc_{k}"], key=e[f"auc_{k}"].get)
                rec[k] = {"lowest": e[f"loss_{k}"][lo], "lowest_epoch": lo, "peak": e[f"auc_{k}"][pk], "peak_epoch": pk}
            out["e021"]["ema"][f"{a} s{s}"] = rec
            print(f"   {a} s{s}: ema1 lowest {rec['ema1']['lowest']:.5f} (epoch {rec['ema1']['lowest_epoch']}), peak "
                  f"{rec['ema1']['peak']:.5f} ({rec['ema1']['peak_epoch']}); ema5 lowest {rec['ema5']['lowest']:.5f} "
                  f"({rec['ema5']['lowest_epoch']}), peak {rec['ema5']['peak']:.5f} ({rec['ema5']['peak_epoch']}); live "
                  f"final {R[(a, s)]['loss'][-1]:.5f} / {R[(a, s)]['auc'][-1]:.5f}")

    print("   (e) stdout.log lines other than '[higgs] epoch' lines")
    for s in SEEDS:
        lines = (run_dir("E021", s) / "stdout.log").read_text().splitlines()
        other = [ln for ln in lines if not ln.startswith("[higgs] epoch")]
        print(f"   E021 s{s}: {len(lines)} lines; other: " + " || ".join(ln[:150] for ln in other))

    print("   (f) final weights at fixed weights: val BCE, fixed-weight training BCE (500k rows, eval mode), gap; val AUC, "
          "training AUC")
    out["e021"]["fixed"] = {}
    yv, yt = val_data()[1], train_subset()[1]
    for a in ("E021", "E017", "E014"):
        for s in SEEDS:
            zv, zt = logits(a, s, "last", "val"), logits(a, s, "last", "sub")
            rec = {"val_bce": float(bce_events(yv, zv).mean()), "train_bce": float(bce_events(yt, zt).mean()),
                   "val_auc": roc_auc(yv, zv), "train_auc": roc_auc(yt, zt)}
            out["e021"]["fixed"][f"{a} s{s}"] = rec
            print(f"   {a} s{s}: val BCE {rec['val_bce']:.5f}, training BCE {rec['train_bce']:.5f}, gap "
                  f"{rec['val_bce'] - rec['train_bce']:+.5f}; val AUC {rec['val_auc']:.5f}, training AUC "
                  f"{rec['train_auc']:.5f}")

    print("   (g) seed 1 against seeds 2 and 3 in the 93 slices of section 4 (stored scores): val AUC")
    y = val_data()[1]
    sl = slices()
    for a in ("E021", "E014", "E017"):
        P = {s: stored(a, s) for s in SEEDS}
        d1, below_both = [], 0
        n = 0
        for name, idx in sl.items():
            for b in np.unique(idx):
                msk = idx == b
                au = {s: roc_auc(y[msk], P[s][msk]) for s in SEEDS}
                d1.append(au[1] - 0.5 * (au[2] + au[3]))
                below_both += int(au[1] < au[2] and au[1] < au[3])
                n += 1
        d1 = np.array(d1)
        out["e021"][f"{a}_slices_seed1"] = {"n": n, "below_both": below_both, "d_min": float(d1.min()),
                                            "d_median": float(np.median(d1)), "d_max": float(d1.max())}
        print(f"   {a}: seed 1 below both other seeds in {below_both} of {n} slices; seed 1 minus the mean of seeds 2-3: "
              f"{d1.min():+.4f} to {d1.max():+.4f}, median {np.median(d1):+.4f}")


# ---------------------------------------------------------------- 2. E019's late rise
def section2(out: dict) -> None:
    print("\n2. E019's late rise")
    out["e019"] = {}
    print("   (a) the live curve per seed")
    for s in SEEDS:
        R = read(run_dir("E019", s))
        i_lo, i_pk = int(R["loss"].argmin()), int(R["auc"].argmax())
        lr_lo = float(R["lr"][i_lo])
        rec = {"lowest": float(R["loss"][i_lo]), "lowest_epoch": i_lo + 1, "lr_lowest": lr_lo,
               "tau_lowest": tau_epochs(lr_lo, 2e-2), "peak": float(R["auc"][i_pk]), "peak_epoch": i_pk + 1,
               "d_val": float(R["loss"][-1] - R["loss"][i_lo]), "d_train": float(R["train"][-1] - R["train"][i_lo]),
               "gap_lowest": float(R["loss"][i_lo] - R["train"][i_lo]), "gap_end": float(R["loss"][-1] - R["train"][-1])}
        out["e019"][f"curve s{s}"] = rec
        print(f"   s{s}: lowest val BCE {rec['lowest']:.5f} at epoch {rec['lowest_epoch']} (lr {lr_lo:.2e}, "
              f"{lr_lo / PEAK_LR:.2f} of the peak; AdamW timescale {rec['tau_lowest']:.1f} epochs), peak val AUC "
              f"{rec['peak']:.5f} at epoch {rec['peak_epoch']}; from the lowest epoch to 120: val BCE {rec['d_val']:+.5f}, "
              f"running training BCE {rec['d_train']:+.5f}, gap val - running training {rec['gap_lowest']:+.4f} -> "
              f"{rec['gap_end']:+.4f}")
    print("   (b) logged EMA readouts: lowest val BCE and highest val AUC of each EMA (epoch, lr), against the final live "
          "weights (eval/val.json)")
    for a in ("E019", "E014", "E011"):
        for s in SEEDS:
            R = read(run_dir(a, s))
            e = R["ema"]
            rec = {}
            for k in ("ema1", "ema5"):
                lo = min(e[f"loss_{k}"], key=e[f"loss_{k}"].get)
                pk = max(e[f"auc_{k}"], key=e[f"auc_{k}"].get)
                rec[k] = {"lowest": e[f"loss_{k}"][lo], "lowest_epoch": lo, "lr_lowest": float(R["lr"][lo - 1]),
                          "peak": e[f"auc_{k}"][pk], "peak_epoch": pk, "n_evals": len(e[f"loss_{k}"]),
                          "final_minus_lowest": float(R["loss"][-1] - e[f"loss_{k}"][lo]),
                          "peak_minus_final": float(e[f"auc_{k}"][pk] - R["auc"][-1])}
            out["e019"][f"ema {a} s{s}"] = rec
            print(f"   {a} s{s}: " + "; ".join(
                f"{k} lowest {rec[k]['lowest']:.5f} at epoch {rec[k]['lowest_epoch']} (lr {rec[k]['lr_lowest']:.2e}), peak "
                f"{rec[k]['peak']:.5f} at {rec[k]['peak_epoch']} ({rec[k]['n_evals']} readouts); final live weights "
                f"{rec[k]['final_minus_lowest']:+.5f} BCE, {-rec[k]['peak_minus_final']:+.5f} AUC" for k in ("ema1", "ema5")))
    for a in ("E019", "E014"):
        r1 = [out["e019"][f"ema {a} s{s}"]["ema1"] for s in SEEDS]
        print(f"   {a} mean of 3 seeds: ema1 lowest val BCE {msd([r['lowest'] for r in r1])[0]:.5f} +- "
              f"{msd([r['lowest'] for r in r1])[1]:.5f}, peak val AUC {msd([r['peak'] for r in r1])[0]:.5f} +- "
              f"{msd([r['peak'] for r in r1])[1]:.5f}; final live minus ema1 best: BCE "
              f"{msd([r['final_minus_lowest'] for r in r1])[0]:+.5f}, AUC {-msd([r['peak_minus_final'] for r in r1])[0]:+.5f}")

    print("   (c) checkpoints, logits recomputed on the CPU: epoch | val BCE | isotonic | calibration part | Platt slope b "
          "(its BCE) | val AUC | training BCE | gap | training AUC | AUC gap | logit SD | IQR/1.349 | largest |logit|")
    out["e019"]["ck"] = {}
    for a, cks in (("E019", ("best", "es_trigger", "last", "ema1", "ema5")), ("E014", ("best", "last", "ema1", "ema5"))):
        for s in SEEDS:
            for ck in cks:
                r = ck_readout(a, s, ck)
                out["e019"]["ck"][f"{a} s{s} {ck}"] = r
                print(f"   {a} s{s} {ck:10s} e{r['epoch']:3d} | {r['val_bce']:.5f} | {r['val_iso']:.5f} | {r['cal_part']:.5f} | "
                      f"{r['platt_b']:.3f} ({r['val_platt']:.5f}) | {r['val_auc']:.5f} | {r['train_bce']:.5f} | "
                      f"{r['gap']:+.5f} | {r['train_auc']:.5f} | {r['auc_gap']:+.5f} | {r['logit_sd']:.3f} | "
                      f"{r['logit_robust_sd']:.3f} | {r['max_abs_logit']:.1f}")
    print("   logit quantiles (1, 5, 25, 50, 75, 95, 99%) by class, E019 es_trigger -> last")
    for s in SEEDS:
        for ck in ("es_trigger", "last"):
            r = out["e019"]["ck"][f"E019 s{s} {ck}"]
            print(f"   s{s} {ck:10s}: signal " + " ".join(f"{q:+.2f}" for q in r["q_sig"]) + " | background "
                  + " ".join(f"{q:+.2f}" for q in r["q_bkg"]))

    print("   (d) changes to the final weights (last.pt), per seed: raw val BCE = ranking part (isotonic) + calibration "
          "part; training BCE; gaps; AUCs")
    yv = val_data()[1]
    out["e019"]["change"] = {}
    for a, frm in (("E019", "es_trigger"), ("E019", "best"), ("E014", "best")):
        for s in SEEDS:
            r0, r1 = out["e019"]["ck"][f"{a} s{s} {frm}"], out["e019"]["ck"][f"{a} s{s} last"]
            if r0["epoch"] == r1["epoch"]:
                print(f"   {a} s{s} {frm}: same epoch as last ({r1['epoch']}), no change")
                continue
            l0, l1 = bce_events(yv, logits(a, s, frm)), bce_events(yv, logits(a, s, "last"))
            dl = l1 - l0
            order = np.sort(dl)[::-1]
            pos = dl.sum()
            z0 = logits(a, s, frm)
            dec = np.clip(np.searchsorted(np.quantile(z0, np.linspace(0, 1, 11)), z0, side="right") - 1, 0, 9)
            rec = {"from_epoch": r0["epoch"], "d_raw": r1["val_bce"] - r0["val_bce"], "d_iso": r1["val_iso"] - r0["val_iso"],
                   "d_cal": r1["cal_part"] - r0["cal_part"], "d_train": r1["train_bce"] - r0["train_bce"],
                   "d_gap": r1["gap"] - r0["gap"], "d_auc": r1["val_auc"] - r0["val_auc"],
                   "d_train_auc": r1["train_auc"] - r0["train_auc"], "d_platt_b": r1["platt_b"] - r0["platt_b"],
                   "share_top1": float(order[: len(order) // 100].sum() / pos) if pos > 0 else float("nan"),
                   "share_top10": float(order[: len(order) // 10].sum() / pos) if pos > 0 else float("nan"),
                   "d_sig": float(dl[yv == 1].mean()), "d_bkg": float(dl[yv == 0].mean()),
                   "d_by_logit_decile": [float(dl[dec == b].mean()) for b in range(10)]}
            out["e019"]["change"][f"{a} s{s} {frm}"] = rec
            print(f"   {a} s{s} {frm} (e{rec['from_epoch']}) -> last: val BCE {rec['d_raw']:+.5f} = ranking "
                  f"{rec['d_iso']:+.5f} + calibration {rec['d_cal']:+.5f}; training BCE {rec['d_train']:+.5f}; gap "
                  f"{rec['d_gap']:+.5f}; val AUC {rec['d_auc']:+.5f}, training AUC {rec['d_train_auc']:+.5f}; Platt b "
                  f"{rec['d_platt_b']:+.3f}; per-event loss change: signal {rec['d_sig']:+.5f}, background "
                  f"{rec['d_bkg']:+.5f}; share of the net change from the 1% / 10% largest increases "
                  f"{rec['share_top1']:.2f} / {rec['share_top10']:.2f}; by decile of the earlier logit "
                  + " ".join(f"{x:+.4f}" for x in rec["d_by_logit_decile"]))

    print("   (e) the live weights at the EMA-1's lowest val BCE, and the epoch-to-epoch noise of both (E019, epochs >= 60: "
          "consecutive epochs that both have an EMA-1 readout; SD of the change / sqrt 2)")
    out["e019"]["ema_vs_live"] = {}
    for s in SEEDS:
        R = read(run_dir("E019", s))
        live = {"loss": dict(zip(R["epoch"].tolist(), R["loss"].tolist())),
                "auc": dict(zip(R["epoch"].tolist(), R["auc"].tolist()))}
        e1 = {"loss": R["ema"]["loss_ema1"], "auc": R["ema"]["auc_ema1"]}
        k = min(e1["loss"], key=e1["loss"].get)
        pairs = [e for e in sorted(e1["loss"]) if e >= 60 and (e + 1) in e1["loss"]]
        noise = {m: (float(np.std([e1[m][e + 1] - e1[m][e] for e in pairs], ddof=1) / math.sqrt(2)),
                     float(np.std([live[m][e + 1] - live[m][e] for e in pairs], ddof=1) / math.sqrt(2)))
                 for m in ("loss", "auc")}
        rec = {"epoch": k, "ema1": (e1["loss"][k], e1["auc"][k]), "live": (live["loss"][k], live["auc"][k]),
               "n_pairs": len(pairs), "noise": noise}
        out["e019"]["ema_vs_live"][f"s{s}"] = rec
        print(f"   s{s}: EMA-1 lowest at epoch {k}: EMA-1 {rec['ema1'][0]:.5f} / {rec['ema1'][1]:.5f}, live weights "
              f"{rec['live'][0]:.5f} / {rec['live'][1]:.5f} (val BCE / val AUC); noise over {len(pairs)} pairs: val BCE "
              f"EMA-1 {noise['loss'][0]:.5f}, live {noise['loss'][1]:.5f} (ratio {noise['loss'][1] / noise['loss'][0]:.1f}); "
              f"val AUC EMA-1 {noise['auc'][0]:.5f}, live {noise['auc'][1]:.5f}")
    print("   (f) jumps of the running training BCE above 0.005 within an epoch (epoch, rise, lr); live val AUC at the "
          "epochs before, of and after the jump")
    out["e019"]["jumps"] = {}
    for a in ("E019", "E014"):
        for s in SEEDS:
            R = read(run_dir(a, s))
            rises = within_epoch_rises(R)
            auc = dict(zip(R["epoch"].tolist(), R["auc"].tolist()))
            jumps = [(int(R["tr_epoch"][j + 1]), float(rises[j]), float(R["tr_lr"][j + 1])) for j in np.where(rises > 0.005)[0]]
            out["e019"]["jumps"][f"{a} s{s}"] = jumps
            print(f"   {a} s{s}: {len(jumps)} jumps, largest {np.nanmax(rises):+.4f}" + "".join(
                f"; e{e} {r:+.4f} (lr {lr:.2e}) val AUC {auc.get(e - 1, float('nan')):.4f} / {auc.get(e, float('nan')):.4f} / "
                f"{auc.get(e + 1, float('nan')):.4f}" for e, r, lr in jumps))


# ---------------------------------------------------------------- 3. E020
def section3(out: dict) -> None:
    print("\n3. E020 (weight decay 4e-2)")
    out["e020"] = {}
    for a in ("E020", "E014"):
        for s in SEEDS:
            R = read(run_dir(a, s))
            rises = within_epoch_rises(R)
            spikes = [(int(R["tr_epoch"][i + 1]), float(rises[i]), float(R["tr_lr"][i + 1] / PEAK_LR))
                      for i in np.where(rises > 0.05)[0]]
            high = [(int(R["tr_epoch"][i]), float(R["tr_loss"][i])) for i in np.where(R["tr_loss"] >= 0.68)[0]
                    if R["tr_epoch"][i] > 1]
            low_auc = [int(e) for e, v in zip(R["epoch"], R["auc"]) if v < 0.6]
            last_spike = max([e for e, _, _ in spikes], default=None)
            rec = {"low_auc_epochs": low_auc, "records_ge_068": high, "largest_rise": float(np.nanmax(rises)),
                   "spikes_gt_005": spikes, "last_spike_epoch": last_spike, "min_auc": float(R["auc"].min()),
                   "d_bce_last5": float(R["loss"][-1] - R["loss"][-6]), "d_bce_last10": float(R["loss"][-1] - R["loss"][-11]),
                   "d_auc_last5": float(R["auc"][-1] - R["auc"][-6]), "d_auc_last10": float(R["auc"][-1] - R["auc"][-11]),
                   "d_train_last5": float(R["train"][-1] - R["train"][-6])}
            out["e020"][f"{a} s{s}"] = rec
            print(f"   {a} s{s}: val AUC < 0.6 at epochs {low_auc or '-'} (lowest {rec['min_auc']:.4f}); running-training-"
                  f"BCE records >= 0.68 after epoch 1: {len(high)} ({sorted(set(e for e, _ in high)) or '-'}); largest rise "
                  f"within an epoch {rec['largest_rise']:+.4f}; rises > 0.05 (epoch, rise, lr/peak): "
                  + (", ".join(f"({e}, {r:+.3f}, {f:.2f})" for e, r, f in spikes) or "-")
                  + f"; last 5 / 10 epochs: val BCE {rec['d_bce_last5']:+.5f} / {rec['d_bce_last10']:+.5f}, val AUC "
                  f"{rec['d_auc_last5']:+.5f} / {rec['d_auc_last10']:+.5f}, running training BCE {rec['d_train_last5']:+.5f}")
    print("   (c) hidden layers (first 20,000 validation rows): dead % | median |pre-activation| | weight norms | logit SD")
    for s in SEEDS:
        for ck in ("es_trigger", "last"):
            L = layer_stats("E020", s, ck)
            out["e020"][f"layers s{s} {ck}"] = L
            print(f"   E020 s{s} {ck:10s} (epoch {L['epoch']}): dead % " + " ".join(f"{100 * x['dead']:.0f}" for x in L["layers"])
                  + " | med |pre| " + " ".join(f"{x['med_abs_pre']:.2f}" for x in L["layers"])
                  + " | norms " + " ".join(f"{v:.1f}" for v in L["weight_norms"].values())
                  + f" (all {L['weight_norm_total']:.1f}) | logit SD {L['logit_sd']:.3f}")
        v = adam_sqrt_v("E020", s)
        out["e020"][f"adam s{s}"] = v
        print(f"   E020 s{s} AdamW sqrt(v) median: " + ", ".join(f"{short(k)} {x:.2e}" for k, x in v.items()))
    print("   (d) final weights: val BCE, isotonic, Platt slope b, training BCE, gap, val / training AUC")
    for a in ("E020", "E014"):
        for s in SEEDS:
            r = ck_readout(a, s, "last")
            out["e020"][f"fixed {a} s{s}"] = r
            print(f"   {a} s{s}: val BCE {r['val_bce']:.5f}, isotonic {r['val_iso']:.5f} (calibration part "
                  f"{r['cal_part']:.5f}), Platt b {r['platt_b']:.3f}, training BCE {r['train_bce']:.5f}, gap {r['gap']:+.5f}; "
                  f"val AUC {r['val_auc']:.5f}, training AUC {r['train_auc']:.5f}; logit SD {r['logit_sd']:.3f}")
    print("   (e) logged EMA-5 val BCE (live in brackets) at epochs 15, 20, 25, 30, 35, 40")
    for a in ("E020", "E014"):
        for s in SEEDS:
            R = read(run_dir(a, s))
            e5 = R["ema"]["loss_ema5"]
            print(f"   {a} s{s}: " + ", ".join(f"e{e} {e5[e]:.4f} ({R['loss'][e - 1]:.4f})" for e in (15, 20, 25, 30, 35, 40)
                                         if e in e5))
            out["e020"][f"ema5 {a} s{s}"] = {e: e5[e] for e in (15, 20, 25, 30, 35, 40) if e in e5}
    print("   (f) per-epoch shrink factor of decoupled decay at the peak lr, exp(-lr x wd x 9,765), and the timescale")
    for wd in (1e-4, 2e-2, 4e-2):
        f = math.exp(-PEAK_LR * wd * STEPS_PER_EPOCH)
        out["e020"][f"shrink wd {wd:g}"] = f
        print(f"   wd {wd:g}: {f:.3f} per epoch, timescale {tau_epochs(PEAK_LR, wd):.2f} epochs")


# ---------------------------------------------------------------- 4. where E019 gains over E014
def roc_bands(y: np.ndarray, s: np.ndarray, edges=(0.0, 0.01, 0.1, 0.3, 1.0)) -> list[float]:
    """The AUC split into contributions of background-efficiency (FPR) bands: integral of TPR dFPR over each band."""
    from sklearn.metrics import roc_curve

    fpr, tpr, _ = roc_curve(y, s, drop_intermediate=False)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        grid = np.concatenate([[lo], fpr[(fpr > lo) & (fpr < hi)], [hi]])
        t = np.interp(grid, fpr, tpr)
        out.append(float(np.trapezoid(t, grid)))
    return out


def tpr_at(y: np.ndarray, s: np.ndarray, f: float) -> float:
    from sklearn.metrics import roc_curve

    fpr, tpr, _ = roc_curve(y, s)
    return float(np.interp(f, fpr, tpr))


def section4(out: dict) -> None:
    print("\n4. Where E019 gains over E014 (final weights, validation, seed pairs)")
    X, y = val_data()
    out["gain"] = {}
    Z = {(a, s): logits(a, s, "last") for a in ("E014", "E019") for s in SEEDS}
    P = {(a, s): stored(a, s) for a in ("E014", "E019") for s in SEEDS}
    L = {k: bce_events(y, z) for k, z in Z.items()}
    for (a, s), z in Z.items():
        v = read(run_dir(a, s))["val"]
        assert abs(roc_auc(y, z) - v["auc"]) < 1e-4 and abs(L[(a, s)].mean() - v["loss"]) < 1e-4, f"{a} s{s}"
    print("   checkpoint logits reproduce eval/val.json: AUC within 1e-4, BCE within 1e-4 (6 runs); largest |logit| "
          + ", ".join(f"{a} s{s} {np.abs(z).max():.1f}" for (a, s), z in Z.items()))
    P_dn = [np.load(d / "eval/val_scores.npz")["score"].astype(np.float64) for d in DN]
    sl = slices()
    rows = []
    for name, idx in sl.items():
        for b in np.unique(idx):
            m = idx == b
            r = {"slice": name, "bin": int(b), "n": int(m.sum()), "pos": float(y[m].mean())}
            if name != "n_btag":
                f = FEATURE_NAMES.index(name)
                r["range"] = (float(X[m, f].min()), float(X[m, f].max()))
            a14 = [roc_auc(y[m], P[("E014", s)][m]) for s in SEEDS]
            a19 = [roc_auc(y[m], P[("E019", s)][m]) for s in SEEDS]
            r["auc14"], r["dauc"] = float(np.mean(a14)), [x - w for x, w in zip(a19, a14)]
            r["bce14"] = float(np.mean([L[("E014", s)][m].mean() for s in SEEDS]))
            r["dbce"] = [float(L[("E019", s)][m].mean() - L[("E014", s)][m].mean()) for s in SEEDS]
            r["dn_auc"] = float(np.mean([roc_auc(y[m], p[m]) for p in P_dn]))
            rows.append(r)
    out["gain"]["slices"] = rows

    def lab(r):
        return f"{r['bin'] + 1} ({r['range'][0]:.3g}-{r['range'][1]:.3g})" if "range" in r else f"{r['bin']}"

    print(f"   (a) {len(rows)} slices: E014 val AUC (mean of 3 seeds), E019 - E014 (mean of 3 pairs; min-max), DN - E014, "
          "E019 - DN; val BCE E014 and E019 - E014")
    print("| slice | bin (range) | n | E014 AUC | E019 - E014 AUC | min / max of the pairs | DN - E014 | E019 - DN | "
          "E014 BCE | E019 - E014 BCE |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        d = np.array(r["dauc"])
        print(f"| {r['slice']} | {lab(r)} | {r['n']} | {r['auc14']:.4f} | {d.mean():+.4f} | {d.min():+.4f} / {d.max():+.4f} | "
              f"{r['dn_auc'] - r['auc14']:+.4f} | {r['auc14'] + d.mean() - r['dn_auc']:+.4f} | {r['bce14']:.4f} | "
              f"{np.mean(r['dbce']):+.4f} |")
    dm = np.array([np.mean(r["dauc"]) for r in rows])
    all_pos = sum(all(x > 0 for x in r["dauc"]) for r in rows)
    lead_dn = np.array([r["auc14"] + np.mean(r["dauc"]) - r["dn_auc"] for r in rows])
    gap_dn = np.array([r["dn_auc"] - r["auc14"] for r in rows])
    auc14 = np.array([r["auc14"] for r in rows])
    outer = np.array([r["slice"] != "n_btag" and r["bin"] in (0, 9) for r in rows])
    summ = {"n": len(rows), "all_pairs_positive": int(all_pos), "d_min": float(dm.min()), "d_median": float(np.median(dm)),
            "d_max": float(dm.max()), "d_outer": float(dm[outer].mean()), "d_inner": float(dm[~outer & np.array(
                [r["slice"] != "n_btag" for r in rows])].mean()),
            "corr_with_e014_auc": float(np.corrcoef(dm, auc14)[0, 1]), "corr_with_dn_minus_e014": float(np.corrcoef(dm, gap_dn)[0, 1]),
            "e019_above_dn": int((lead_dn > 0).sum()), "lead_dn_min": float(lead_dn.min()), "lead_dn_median": float(np.median(lead_dn)),
            "lead_dn_max": float(lead_dn.max())}
    out["gain"]["summary"] = summ
    imin, imax = int(dm.argmin()), int(dm.argmax())
    print(f"   E019 - E014 val AUC per slice: {dm.min():+.4f} ({rows[imin]['slice']} bin {lab(rows[imin])}) to {dm.max():+.4f} "
          f"({rows[imax]['slice']} bin {lab(rows[imax])}), median {np.median(dm):+.4f}; positive in all 3 pairs in "
          f"{all_pos} of {len(rows)} slices; outer deciles {summ['d_outer']:+.4f}, inner deciles {summ['d_inner']:+.4f}; "
          f"correlation over slices with E014's slice AUC {summ['corr_with_e014_auc']:+.2f}, with the DN's lead over E014 "
          f"{summ['corr_with_dn_minus_e014']:+.2f}; E019 above the DN in {summ['e019_above_dn']} of {len(rows)} slices "
          f"(E019 - DN {lead_dn.min():+.4f} to {lead_dn.max():+.4f}, median {np.median(lead_dn):+.4f})")
    for name in sl:
        sel = [i for i, r in enumerate(rows) if r["slice"] == name]
        print(f"   {name}: E019 - E014 by bin " + " ".join(f"{dm[i]:+.4f}" for i in sel))

    print("   (b) ROC: the AUC split by background-efficiency (FPR) band [0, 0.01, 0.1, 0.3, 1]; E019 - E014 per seed pair; "
          "signal efficiency at background efficiency 0.001, 0.01, 0.1")
    bands = {(a, s): roc_bands(y, P[(a, s)]) for a in ("E014", "E019") for s in SEEDS}
    tprs = {(a, s): [tpr_at(y, P[(a, s)], f) for f in (0.001, 0.01, 0.1)] for a in ("E014", "E019") for s in SEEDS}
    d_b = np.array([np.array(bands[("E019", s)]) - np.array(bands[("E014", s)]) for s in SEEDS])
    d_t = np.array([np.array(tprs[("E019", s)]) - np.array(tprs[("E014", s)]) for s in SEEDS])
    out["gain"]["roc_bands"] = {"E014": [bands[("E014", s)] for s in SEEDS], "E019": [bands[("E019", s)] for s in SEEDS],
                                "diff": d_b.tolist()}
    out["gain"]["tpr"] = {"E014": [tprs[("E014", s)] for s in SEEDS], "E019": [tprs[("E019", s)] for s in SEEDS],
                          "diff": d_t.tolist()}
    tot = d_b.sum(axis=1)
    for i, s in enumerate(SEEDS):
        print(f"   s{s}: band contributions E014 " + " ".join(f"{x:.5f}" for x in bands[("E014", s)])
              + "; E019 - E014 " + " ".join(f"{x:+.5f}" for x in d_b[i]) + f" (sum {tot[i]:+.5f}); shares "
              + " ".join(f"{x / tot[i]:.2f}" for x in d_b[i]) + "; signal efficiency E014 "
              + " ".join(f"{x:.4f}" for x in tprs[("E014", s)]) + ", E019 - E014 " + " ".join(f"{x:+.4f}" for x in d_t[i]))
    print("   mean over pairs: band differences " + " ".join(f"{x:+.5f}" for x in d_b.mean(0)) + "; signal efficiency "
          "differences " + " ".join(f"{x:+.4f} +- {sd:.4f}" for x, sd in zip(d_t.mean(0), d_t.std(0, ddof=1))))

    print("   (c) val BCE by decile of the DN's mean score (5 seeds) and by class: E014, E019 - E014 (mean of 3 pairs), "
          "share of the total gain; AUC within the decile")
    dn = np.mean(P_dn, axis=0)
    dec = np.clip(np.searchsorted(np.quantile(dn, np.linspace(0, 1, 11)), dn, side="right") - 1, 0, 9)
    tot_gain = np.mean([L[("E019", s)].mean() - L[("E014", s)].mean() for s in SEEDS])
    out["gain"]["dn_deciles"] = []
    for b in range(10):
        m = dec == b
        d = [float(L[("E019", s)][m].mean() - L[("E014", s)][m].mean()) for s in SEEDS]
        share = float(np.mean(d) * m.mean() / tot_gain)
        da = [roc_auc(y[m], P[("E019", s)][m]) - roc_auc(y[m], P[("E014", s)][m]) for s in SEEDS]
        a14 = float(np.mean([roc_auc(y[m], P[("E014", s)][m]) for s in SEEDS]))
        rec = {"bin": b + 1, "pos": float(y[m].mean()), "bce14": float(np.mean([L[("E014", s)][m].mean() for s in SEEDS])),
               "dbce": d, "share": share, "auc14": a14, "dauc": da}
        out["gain"]["dn_deciles"].append(rec)
        print(f"   DN-score decile {b + 1} (signal fraction {rec['pos']:.3f}): E014 BCE {rec['bce14']:.4f}, E019 - E014 "
              f"{np.mean(d):+.5f} (pairs {min(d):+.5f} to {max(d):+.5f}), share of the gain {share:.2f}; AUC within the "
              f"decile E014 {a14:.4f}, E019 - E014 {np.mean(da):+.4f}")
    for cls, lab_ in ((1, "signal"), (0, "background")):
        m = y == cls
        d = [float(L[("E019", s)][m].mean() - L[("E014", s)][m].mean()) for s in SEEDS]
        out["gain"][f"class {lab_}"] = d
        print(f"   {lab_}: E019 - E014 val BCE {np.mean(d):+.5f} (pairs " + ", ".join(f"{x:+.5f}" for x in d) + ")")

    print("   (d) by the number of b-tagged jets: fixed-weight training BCE (500k training rows) and val BCE of the final "
          "weights, E014 and E019 (mean of 3 seeds), and the gap val - training")
    Xt, yt = train_subset()
    F = {n: i for i, n in enumerate(FEATURE_NAMES)}
    btag = [F[f"jet{j}_btag"] for j in range(1, 5)]
    nb_t = np.minimum((Xt[:, btag] > 0).sum(axis=1), 3)
    nb_v = sl["n_btag"]
    out["gain"]["btag_fit"] = {}
    for b in np.unique(nb_v):
        mv, mt = nb_v == b, nb_t == b
        rec = {"n_val": int(mv.sum()), "n_train_subset": int(mt.sum())}
        for a in ("E014", "E019"):
            tr = [float(bce_events(yt[mt], logits(a, s, "last", "sub")[mt]).mean()) for s in SEEDS]
            va = [float(L[(a, s)][mv].mean()) for s in SEEDS]
            rec[a] = {"train": tr, "val": va, "gap": [v - t for v, t in zip(va, tr)]}
        out["gain"]["btag_fit"][int(b)] = rec
        print(f"   {int(b)} b-tagged jets (validation {rec['n_val']}, training subset {rec['n_train_subset']}): "
              + "; ".join(f"{a} training {np.mean(rec[a]['train']):.4f}, val {np.mean(rec[a]['val']):.4f}, gap "
                          f"{np.mean(rec[a]['gap']):+.4f}" for a in ("E014", "E019"))
              + f"; E019 - E014: training {np.mean(rec['E019']['train']) - np.mean(rec['E014']['train']):+.4f}, val "
              f"{np.mean(rec['E019']['val']) - np.mean(rec['E014']['val']):+.4f}")
    print("   (e) discovery significance of the final weights (eval/val.json `discovery_z`; not comparable with the paper)")
    dz = {a: [read(run_dir(a, s))["val"]["discovery_z"] for s in SEEDS] for a in ("E014", "E019")}
    out["gain"]["discovery_z"] = dz
    print("   " + "; ".join(f"{a} " + ", ".join(f"{x:.3f}" for x in v) for a, v in dz.items())
          + f"; E019 - E014 per seed " + ", ".join(f"{b - a:+.3f}" for a, b in zip(dz["E014"], dz["E019"])))


# ---------------------------------------------------------------- 5. figures
def fig_e019_curves() -> None:
    R = {(a, s): read(run_dir(a, s)) for a in ("E011", "E014", "E019") for s in SEEDS}
    lab = {"E011": "control, wd 1e-4, 40 epochs (E011)", "E014": "wd 2e-2, 40 epochs (E014, comparator)",
           "E019": "wd 2e-2, 120 epochs (E019)"}
    with plots.style() as Figure:
        fig = Figure(figsize=(11.0, 7.8), layout="constrained")
        axes = fig.subplots(2, 2)
        for col, key, ylab, ylim in ((0, "auc", "validation AUC (higher is better)", (0.835, 0.8965)),
                                     (1, "loss", "validation BCE (lower is better)", (0.402, 0.505))):
            ax = axes[0, col]
            for a in ("E011", "E014", "E019"):
                M = np.array([R[(a, s)][key] for s in SEEDS])
                ep = R[(a, 1)]["epoch"]
                ax.fill_between(ep, M.min(0), M.max(0), color=COLOR[a], alpha=0.16, lw=0, zorder=2)
                ax.plot(ep, M.mean(0), color=COLOR[a], lw=1.5, zorder=3, label=lab[a] + ", live weights")
            ax.set_ylim(*ylim)
            ax.set_xlim(0.5, 120.5)
            ax.set_xlabel("epoch")
            ax.set_ylabel(ylab)
            ax.ticklabel_format(axis="y", useOffset=False)
            # zoom: E019 per seed with its EMA-1 readouts, E014's final weights as a reference
            ax = axes[1, col]
            for i, s in enumerate(SEEDS):
                r = R[("E019", s)]
                ep, v = r["epoch"], r[key]
                ax.plot(ep, v, color=COLOR["E019"], lw=1.0, alpha=0.55 + 0.15 * i, zorder=3,
                        label="E019, live weights (one line per seed)" if i == 0 else None)
                e1 = r["ema"]["loss_ema1" if key == "loss" else "auc_ema1"]
                xs = sorted(e for e in e1 if e >= 60)
                ax.plot(xs, [e1[e] for e in xs], color=COLOR["E019"], lw=1.0, ls=(0, (2, 1.5)), zorder=3,
                        label="E019, EMA of the weights over 1 epoch (logged readouts)" if i == 0 else None)
                k = int(np.argmin(v)) if key == "loss" else int(np.argmax(v))
                ax.plot(ep[k], v[k], "o", color=COLOR["E019"], ms=5, mec=plots.SURFACE, mew=1.0, zorder=4,
                        label=("lowest live val BCE of each seed" if key == "loss" else "peak live val AUC of each seed")
                        if i == 0 else None)
            ref = np.mean([R[("E014", s)][key][-1] for s in SEEDS])
            ax.axhline(ref, color=COLOR["E014"], lw=1.2, ls=(0, (4, 2)), zorder=2,
                       label=f"E014 final weights, mean of 3 seeds ({ref:.4f})")
            ax.set_xlim(59.5, 120.5)
            ax.set_ylim(*((0.8705, 0.8965) if key == "auc" else (0.4025, 0.4505)))
            ax.set_xlabel("epoch")
            ax.set_ylabel(ylab)
            ax.ticklabel_format(axis="y", useOffset=False)
            ax.legend(fontsize=7.2, loc="lower right" if key == "auc" else "upper right")
        axes[0, 0].set_title("(a) validation AUC, mean of 3 seeds and their range", loc="left", fontsize=10)
        axes[0, 1].set_title("(b) validation BCE, mean of 3 seeds and their range", loc="left", fontsize=10)
        axes[1, 0].set_title("(c) validation AUC of E019, epochs 60-120", loc="left", fontsize=10)
        axes[1, 1].set_title("(d) validation BCE of E019, epochs 60-120", loc="left", fontsize=10)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncol=3, fontsize=7.8)
        print(plots.save(fig, FIG / "i002-confirm-e019-curves"))


def fig_e019_late_rise(out: dict) -> None:
    ch = out["e019"]["change"]
    ck = out["e019"]["ck"]
    yv = val_data()[1]
    with plots.style() as Figure:
        fig = Figure(figsize=(11.0, 4.4), layout="constrained")
        axes = fig.subplots(1, 3, width_ratios=[1.25, 1.0, 1.25])
        # (a) decomposition of the change of the val BCE, es_trigger -> last, per seed
        ax = axes[0]
        items = (("d_raw", "val\nBCE"), ("d_iso", "ranking\npart"), ("d_cal", "calibration\npart"),
                 ("d_train", "training\nBCE"))
        for j, (k, _) in enumerate(items):
            for i, s in enumerate(SEEDS):
                v = ch[f"E019 s{s} es_trigger"][k]
                ax.plot(j + (i - 1) * 0.12, v, "o", color=COLOR["E019"], ms=6, mec=plots.SURFACE, mew=1.0, zorder=3,
                        label="E019: es_trigger.pt (epochs 103-106)\nto epoch 120, one dot per seed"
                        if (j, i) == (0, 0) else None)
            if all(f"E014 s{s} best" in ch for s in SEEDS):
                for i, s in enumerate(SEEDS):
                    v = ch[f"E014 s{s} best"][k]
                    ax.plot(j + 0.42 + (i - 1) * 0.06, v, "s", color=COLOR["E014"], ms=4.5, mec=plots.SURFACE, mew=0.8,
                            zorder=3, label="E014: best.pt (epochs 38-39)\nto epoch 40" if (j, i) == (0, 0) else None)
        ax.axhline(0, color=plots.INK_2, lw=0.8)
        ax.set_xticks(range(len(items)))
        ax.set_xticklabels([lab for _, lab in items], fontsize=7.8)
        ax.set_ylabel("change to the final weights (BCE)")
        ax.set_xlim(-0.5, len(items) - 0.2)
        ax.legend(fontsize=6.8, loc="lower left")
        ax.set_title("(a) parts of the late change", loc="left", fontsize=10)
        # (b) logit distributions by class, seed 2, es_trigger vs last
        ax = axes[1]
        s = 2
        bins = np.linspace(-12, 12, 121)
        for ckn, ls, lw in (("es_trigger", (0, (3, 2)), 1.2), ("last", "-", 1.3)):
            z = logits("E019", s, ckn)
            e = ck[f"E019 s{s} {ckn}"]["epoch"]
            for cls, colr, nm in ((1, plots.PALETTE[0], "signal"), (0, plots.PALETTE[1], "background")):
                h, _ = np.histogram(z[yv == cls], bins=bins, density=True)
                ax.plot(0.5 * (bins[1:] + bins[:-1]), h, color=colr, ls=ls, lw=lw, label=f"{nm}, epoch {e}")
        ax.set_yscale("log")
        ax.set_ylim(1e-4, 12)  # headroom above the peaks (about 0.2) keeps the legend off the curves
        ax.set_xlabel("logit of the network (validation)")
        ax.set_ylabel("density (log scale)")
        ax.legend(fontsize=6.8, loc="upper left")
        ax.set_title("(b) E019 seed 2, logits by class", loc="left", fontsize=10)
        # (c) EMA-1 against live, E019 and E014: the val AUC lost from the EMA-1's best to the final weights
        ax = axes[2]
        for a, mk in (("E019", "o"), ("E014", "s")):
            for i, s in enumerate(SEEDS):
                r = out["e019"][f"ema {a} s{s}"]["ema1"]
                live = read(run_dir(a, s))
                ax.plot(r["lowest_epoch"] / ARMS[a][3], r["lowest"], mk, color=COLOR[a], ms=6, mfc="none", mew=1.3,
                        zorder=3)
                k = int(live["loss"].argmin())
                ax.plot((k + 1) / ARMS[a][3], live["loss"][k], mk, color=COLOR[a], ms=4.5, alpha=0.6, zorder=3)
                ax.plot(1.0, live["loss"][-1], mk, color=COLOR[a], ms=6, mec=plots.SURFACE, mew=1.0, zorder=4)
        # legend by proxies: colour and marker give the arm, fill and size give which weights
        proxy = [Line2D([], [], ls="", marker="o", color=COLOR["E019"], ms=6, label="E019 (120 epochs)"),
                 Line2D([], [], ls="", marker="s", color=COLOR["E014"], ms=5, label="E014 (40 epochs)"),
                 Line2D([], [], ls="", marker="o", color=plots.INK_2, ms=6, mfc="none", mew=1.3,
                        label="lowest val BCE, 1-epoch EMA"),
                 Line2D([], [], ls="", marker="o", color=plots.INK_2, ms=4.5, alpha=0.6,
                        label="lowest val BCE, live weights"),
                 Line2D([], [], ls="", marker="o", color=plots.INK_2, ms=6, label="final weights")]
        ax.legend(handles=proxy, fontsize=6.8, loc="upper left")
        ax.set_xlabel("epoch / epochs of the schedule")
        ax.set_ylabel("validation BCE (lower is better)")
        ax.set_xlim(0.38, 1.05)
        ax.set_title("(c) lowest EMA, lowest live, final", loc="left", fontsize=10)
        print(plots.save(fig, FIG / "i002-confirm-e019-late-rise"))


def fig_e020() -> None:
    R = {(a, s): read(run_dir(a, s)) for a in ("E014", "E020") for s in SEEDS}
    with plots.style() as Figure:
        fig = Figure(figsize=(11.0, 6.8), layout="constrained")
        axes = fig.subplots(2, 2)
        ax = axes[0, 0]
        for a in ("E014", "E020"):
            for i, s in enumerate(SEEDS):
                r = R[(a, s)]
                x = r["tr_step"] / STEPS_PER_EPOCH
                ax.plot(x, r["tr_loss"], color=COLOR[a], lw=0.9, alpha=0.5 + 0.2 * i,
                        label=f"{ARMS[a][0]} ({a}), one line per seed" if i == 0 else None)
        ax.axhline(0.6913, color=plots.INK_2, lw=0.8, ls=(0, (3, 3)))
        ax.text(39.5, 0.70, "entropy of the base rate (constant output), 0.6913", fontsize=7.2, color=plots.INK_2,
                ha="right", va="bottom")
        ax.set_yscale("log")
        ax.set_ylim(0.40, 2.6)
        ax.set_xlim(0, 40.5)
        ax.set_xlabel("epoch")
        ax.set_ylabel("running training BCE, 2000-step means (log scale)")
        ax.legend(fontsize=7.2, loc="upper right")
        ax.set_title("(a) training loss: spikes and plateaus at the base-rate entropy", loc="left", fontsize=10)
        ax = axes[0, 1]
        for a in ("E014", "E020"):
            for i, s in enumerate(SEEDS):
                r = R[(a, s)]
                ax.plot(r["epoch"], r["auc"], color=COLOR[a], lw=1.0, alpha=0.5 + 0.2 * i)
        ax.set_ylim(0.45, 0.9)
        ax.set_xlim(0.5, 40.5)
        ax.set_xlabel("epoch")
        ax.set_ylabel("validation AUC (higher is better)")
        ax.set_title("(b) validation AUC of the live weights, per seed", loc="left", fontsize=10)
        ax = axes[1, 0]
        for a in ("E014", "E020"):
            for i, s in enumerate(SEEDS):
                r = R[(a, s)]
                ax.plot(r["epoch"], r["loss"], color=COLOR[a], lw=1.0, alpha=0.5 + 0.2 * i)
                e5 = r["ema"]["loss_ema5"]
                xs = sorted(e5)
                ax.plot(xs, [e5[e] for e in xs], color=COLOR[a], lw=1.0, ls=(0, (2, 1.5)), alpha=0.5 + 0.2 * i,
                        label=f"{a} ({ARMS[a][0].split(',')[0]})" if i == 0 else None)
        ax.set_ylim(0.415, 0.72)
        ax.set_xlim(0.5, 40.5)
        ax.set_xlabel("epoch")
        ax.set_ylabel("validation BCE (lower is better)")
        ax.legend(fontsize=7.2, loc="upper right")
        ax.set_title("(c) val BCE: live weights (solid), 5-epoch EMA (dashed)", loc="left", fontsize=10)
        ax = axes[1, 1]
        lr = R[("E020", 1)]["lr"]
        ep = R[("E020", 1)]["epoch"]
        for wd, a in ((2e-2, "E014"), (4e-2, "E020")):
            ax.plot(ep, np.exp(-lr * wd * STEPS_PER_EPOCH), color=COLOR[a], lw=1.5,
                    label=f"wd {wd:g} ({a})")
        ax.set_xlim(0.5, 40.5)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("epoch")
        ax.set_ylabel("weight shrink per epoch, exp(-lr wd 9,765)")
        ax.legend(fontsize=7.2, loc="lower right")
        ax.set_title("(d) shrink of the weight matrices per epoch by decay alone", loc="left", fontsize=10)
        print(plots.save(fig, FIG / "i002-confirm-e020-instability"))


def fig_e021() -> None:
    R = {(a, s): read(run_dir(a, s)) for a in ("E014", "E017", "E021") for s in SEEDS}
    lab = {"E021": "wd 2e-2 + symmetry copies (E021)", "E014": "wd 2e-2 (E014)", "E017": "symmetry copies, wd 1e-4 (E017)"}
    ls = {"E021": "-", "E014": "-", "E017": (0, (4, 2))}
    with plots.style() as Figure:
        fig = Figure(figsize=(11.0, 3.9), layout="constrained")
        axes = fig.subplots(1, 3)
        for j, (key, ylab) in enumerate((("loss", "val BCE, seed 1 - mean of seeds 2-3"),
                                         ("auc", "val AUC, seed 1 - mean of seeds 2-3"),
                                         ("train", "running training BCE, seed 1 - mean of seeds 2-3"))):
            ax = axes[j]
            for a in ("E014", "E017", "E021"):
                d = R[(a, 1)][key] - 0.5 * (R[(a, 2)][key] + R[(a, 3)][key])
                ax.plot(R[(a, 1)]["epoch"], d, color=COLOR[a], lw=1.4, ls=ls[a], label=lab[a])
            ax.axhline(0, color=plots.INK_2, lw=0.8)
            ax.set_xlim(0.5, 40.5)
            ax.set_xlabel("epoch")
            ax.set_ylabel(ylab)
        axes[0].set_title("(a) validation BCE", loc="left", fontsize=10)
        axes[1].set_title("(b) validation AUC", loc="left", fontsize=10)
        axes[2].set_title("(c) running training BCE", loc="left", fontsize=10)
        handles, labels = axes[2].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncol=3, fontsize=7.8)
        print(plots.save(fig, FIG / "i002-confirm-e021-seed1"))


def fig_gain(out: dict) -> None:
    rows = out["gain"]["slices"]
    names = list(dict.fromkeys(r["slice"] for r in rows))
    with plots.style() as Figure:
        fig = Figure(figsize=(11.0, 4.6), layout="constrained")
        axes = fig.subplots(1, 2, width_ratios=[2.3, 1.0])
        ax = axes[0]
        for j, nm in enumerate(names):
            sel = [r for r in rows if r["slice"] == nm]
            for k, r in enumerate(sel):
                x = j + (k - (len(sel) - 1) / 2) * 0.08
                d = np.array(r["dauc"])
                ax.plot([x, x], [d.min(), d.max()], color=COLOR["E019"], lw=0.8, alpha=0.5)
                ax.plot(x, d.mean(), "o", color=COLOR["E019"], ms=3.6, zorder=3,
                        label="E019 - E014, mean of 3 seed pairs (line: their range)" if (j, k) == (0, 0) else None)
                ax.plot(x, r["dn_auc"] - r["auc14"], "_", color=plots.BASELINE_COLOR, ms=6, mew=1.4, zorder=2,
                        label="E003's DN - E014 (DN: mean of 5 seeds)" if (j, k) == (0, 0) else None)
        ax.axhline(0, color=plots.INK_2, lw=0.8)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels([n.replace("missing_energy_magnitude", "MET").replace("lepton_pt", "lepton pT") for n in names],
                           fontsize=7.8)
        ax.set_xlabel("slice variable (deciles left to right; b-tags 0, 1, 2)")
        ax.set_ylabel("difference in val AUC within the slice")
        ax.legend(fontsize=7.2, loc="lower left")
        ax.set_title("(a) val AUC per validation slice, final weights", loc="left", fontsize=10)
        ax = axes[1]
        d = np.array(out["gain"]["roc_bands"]["diff"])
        labels = ["0-0.01", "0.01-0.1", "0.1-0.3", "0.3-1"]
        for j in range(d.shape[1]):
            for i in range(d.shape[0]):
                ax.plot(j + (i - 1) * 0.12, d[i, j], "o", color=COLOR["E019"], ms=6, mec=plots.SURFACE, mew=1.0,
                        zorder=3, label="one seed pair" if (i, j) == (0, 0) else None)
            ax.plot(j, d[:, j].mean(), "_", color=plots.INK_2, ms=16, mew=1.6, zorder=2,
                    label="mean of 3 seed pairs" if j == 0 else None)
        ax.axhline(0, color=plots.INK_2, lw=0.8)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, fontsize=7.8)
        ax.set_xlabel("false-positive-rate band")
        ax.set_ylabel("E019 - E014, contribution to the AUC")
        ax.legend(fontsize=7.2, loc="upper left")
        ax.set_title("(b) gain by band of the ROC curve", loc="left", fontsize=10)
        print(plots.save(fig, FIG / "i002-confirm-e019-gain-by-slice"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--json", help="write the numbers to this file")
    ap.add_argument("--threads", type=int, default=3, help="CPU threads (q007 trains on the GPU)")
    ap.add_argument("--only", default="0,1,2,3,4,5", help="sections to run, comma-separated")
    args = ap.parse_args()
    only = {int(x) for x in args.only.split(",")}
    torch.set_num_threads(args.threads)
    out: dict = {}
    with threadpool_limits(args.threads):
        if 0 in only:
            section0(out)
        if 1 in only:
            section1(out)
        if 2 in only or 5 in only:
            section2(out)
        if 3 in only:
            section3(out)
        if 4 in only or 5 in only:
            section4(out)
        if 5 in only:
            FIG.mkdir(parents=True, exist_ok=True)
            fig_e019_curves()
            fig_e019_late_rise(out)
            fig_e020()
            fig_e021()
            fig_gain(out)
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

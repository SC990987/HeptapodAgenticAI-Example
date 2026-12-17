"""I003 screen (E023-E027, queue q012), fix-workflow step 4: an independent check of the registered verdicts and a
diagnosis of the screen's runs beyond the pre-registered readout (analysis/i003_screen_readout.py, which decides the
rules and is not imported here). Validation only, on the CPU (3 threads: q007 trains on the GPU).

    python analysis/i003_screen_diagnosis.py [--json OUT] [--threads 3] [--only 0,1,2,3,4,5,6,7]

Runs (runs/<group>-s<seed>; seeds 1-3 unless stated). Controls: E015 dropout 0.1 (bed A, i002-dropout01/8ee4930a6d),
E020 weight decay 4e-2 (bed C, i002-wd4e-2/c7116377e7), E014 weight decay 2e-2 at 40 epochs (bed D,
i002-wd2e-2/87a97516e5), E008 depth 8 (bed B, modern-mlp-adamw-8x512/313046bbf4 s1-2, with E023's seed 3
i003-control-8x512/313046bbf4-s3). Arms: E024 LayerNorm (i003-{dropout01,wd4e-2,wd2e-2}-ln), E025 BatchNorm (-bn),
E026 AdamW beta2 0.95 (-b2), E027 LayerNorm with shortcuts at depth 8 (i003-8x512-ln-res/a21b1de519). E023's replays:
i003-replay-dropout01/8ee4930a6d-s2, i003-replay-wd4e-2/c7116377e7-s3, i003-replay-final/e436bf34ef-s7, with their
originals i002-dropout01/8ee4930a6d-s2, i002-wd4e-2/c7116377e7-s3, i002-final/e436bf34ef-s7. E006 (5x512, lr 2e-3,
modern-mlp-adamw/2e42d05b76 s1-2) for E027's descriptive comparison. Epochs: an 'eval' record's epoch counts completed
epochs; a 'train' record's 0-based epoch + 1 is the epoch being trained (analysis/i003_evidence.py).

  0. The verdict-deciding numbers from metrics.jsonl, eval/val.json and summary.json, by code written here: per run
     auc_fall_max (largest fall of the live val AUC between consecutive per-epoch evaluations, whole run), the
     collapse test (after epoch 1, a val AUC below 0.6 or a 2,000-step running training BCE record at or above
     0.68), failure (a collapse or auc_fall_max >= 0.05), the final-weights val AUC (eval/val.json, checked equal to
     the last val record), the logged issue metric against the recomputation; E014's mean, SD and bar; each arm's
     rules, verdict and 6-seed mean auc_fall_max; the choice; E027's rule; E023 rule 1 (every training record's loss
     by step, every val record's loss, AUC, objective and EMA readouts by epoch, exact equality).
  1. Bed A with beta2 0.95 (E026) against its control (E015), and bed C (E026 against E020): val AUC per epoch to the
     collapse, the running training BCE (minimum, the rise to the record before the first at or above 0.68, the
     number of records it spans), the lr at the first record at or above 0.68 as a fraction of the peak; the training
     BCE of the beta2 arms against their controls at epochs 2 and 40 (train mode).
  2. Hidden layers on the first 20,000 validation rows in evaluation mode, at checkpoints/last.pt (final weights) and
     best.pt (the epoch of the best val AUC): the share of dead units (largest pre-activation below -10) and of units
     whose largest pre-activation is below 0. The pre-activation is the input of the SiLU, after the norm in normed
     blocks (higgs.diagnostics.preactivations, the definition of the step-level probes). At last.pt, per weight
     matrix, the share of entries with sqrt(v_hat) < 1e-8 (AdamW's bias-corrected second moment).
  3. Generalization at fixed weights: val BCE and AUC (all 500,000 validation rows) and training BCE and AUC on the
     500,000-row training subset of analysis/q006_checkpoints.py (default_rng(20261213)), both in evaluation mode, at
     last.pt and best.pt of every arm and control of beds A, C, D; the Frobenius norms of the linear weight matrices
     at last.pt.
  4. EMA readouts (train.ema_windows_epochs [1, 5]; read every 5 epochs, at new bests of the live val AUC and at the
     stop) against the live val AUC of the same evaluation, per arm and bed. The EMAs are evaluated with the live
     model's buffers (src/higgs/ema.py, copy_to(buffers_from=model)), so a BatchNorm EMA is read with running
     statistics of other weights. Post hoc, for the BatchNorm arms: the stop EMAs (checkpoints/ema1.pt, ema5.pt,
     which carry the live buffers) and last.pt re-read after recomputing every BatchNorm layer's statistics on the
     first 499,712 rows of the training subset (488 batches of 1,024 in training mode, cumulative averages, torch
     seed 0 for dropout), at bed A also with dropout off during the pass.
  5. E023's replays at single steps (diagnostics.jsonl): per step the batch BCE and each weight matrix's update RMS.
     For every 25-step window above its bar from epoch 2 to the first event, the onset step and precursor test of
     rule 2 applied to it and the chance rate p for that onset (as alternatives to the rule's first group, for
     description only); the record around E022 s7's jump in the unlogged steps 388,836-390,600; E020 s3's step
     40,041; the depth-8 seed 3's step 35,884. Batches whose loss lies more than 10 SDs above the mean of the 10,000
     before it (from epoch 2 to the first event), against the most extreme input row of the batch (largest |feature
     z-score| over the 28 features, training means and SDs): its percentile among the epoch's 9,765 batches, which are
     rebuilt from the training code's per-epoch permutation (torch.randperm with seed x 1,000,003 + epoch).
  6. Depth 8: E027's final and best val AUC against E006 and against the depth-8 controls.
  7. The normalized arms at last.pt: per hidden layer, the share of units whose norm gain is below 1e-3 in absolute
     value (the SiLU then sees the constant norm bias whatever the input), the median bias of those units, the share
     of them whose bias sits at SiLU's minimum (-1.2785, where its derivative is zero), and the share of them whose
     outgoing weight column (the next block's linear map, or the output layer) has norm below 1e-3.

Run directories are only read; nothing is written there; no test file is opened and no test row is read.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "3")  # before numpy and torch: q007 trains on the GPU
os.environ.setdefault("MKL_NUM_THREADS", "3")

import argparse  # noqa: E402
import copy  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy import stats  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import i002_confirm_diagnosis as cd  # noqa: E402
from q006_checkpoints import logits_of, model_from  # noqa: E402

from higgs.diagnostics import preactivations  # noqa: E402
from labmind.metrics import roc_auc  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
SPE, BS, N_TRAIN = 9765, 1024, 10_000_000
DEAD, LOW_AUC, HIGH_BCE, FAIL_FALL = -10.0, 0.6, 0.68, 0.05
N_ROWS_LAYERS = 20_000
SEEDS = (1, 2, 3)

GROUPS = {  # key: (record, bed, label, run group, seeds)
    "E015": ("E015", "A", "control: dropout 0.1", "i002-dropout01/8ee4930a6d", SEEDS),
    "E024A": ("E024", "A", "LayerNorm", "i003-dropout01-ln/e195d658fc", SEEDS),
    "E025A": ("E025", "A", "BatchNorm", "i003-dropout01-bn/a19bd4bd39", SEEDS),
    "E026A": ("E026", "A", "beta2 0.95", "i003-dropout01-b2/4bebfc40a5", SEEDS),
    "E020": ("E020", "C", "control: weight decay 4e-2", "i002-wd4e-2/c7116377e7", SEEDS),
    "E024C": ("E024", "C", "LayerNorm", "i003-wd4e-2-ln/e70557712c", SEEDS),
    "E025C": ("E025", "C", "BatchNorm", "i003-wd4e-2-bn/66abf80829", SEEDS),
    "E026C": ("E026", "C", "beta2 0.95", "i003-wd4e-2-b2/d496aa2a64", SEEDS),
    "E014": ("E014", "D", "control: weight decay 2e-2", "i002-wd2e-2/87a97516e5", SEEDS),
    "E024D": ("E024", "D", "LayerNorm", "i003-wd2e-2-ln/489c1e4dce", SEEDS),
    "E025D": ("E025", "D", "BatchNorm", "i003-wd2e-2-bn/92e932d6a4", SEEDS),
    "E026D": ("E026", "D", "beta2 0.95", "i003-wd2e-2-b2/5cbf7157a0", SEEDS),
    "E008": ("E008", "B", "control: depth 8", "modern-mlp-adamw-8x512/313046bbf4", (1, 2)),
    "E023B": ("E023", "B", "control: depth 8, E023's seed 3", "i003-control-8x512/313046bbf4", (3,)),
    "E027": ("E027", "B", "LayerNorm + shortcuts", "i003-8x512-ln-res/a21b1de519", SEEDS),
    "E006": ("E006", "-", "5x512, lr 2e-3 (q006)", "modern-mlp-adamw/2e42d05b76", (1, 2)),
}
BEDS = {"A": ["E015", "E024A", "E025A", "E026A"], "C": ["E020", "E024C", "E025C", "E026C"],
        "D": ["E014", "E024D", "E025D", "E026D"]}
REPLAYS = {  # key: (label, replay run, original run, seed, first event step from the readout's definition)
    "E015s2": ("E015 s2 (dropout 0.1)", "i003-replay-dropout01/8ee4930a6d-s2", "i002-dropout01/8ee4930a6d-s2", 2),
    "E020s3": ("E020 s3 (weight decay 4e-2)", "i003-replay-wd4e-2/c7116377e7-s3", "i002-wd4e-2/c7116377e7-s3", 3),
    "E022s7": ("E022 s7 (weight decay 2e-2, 120 epochs)", "i003-replay-final/e436bf34ef-s7", "i002-final/e436bf34ef-s7", 7),
    "D8s3": ("depth-8 seed 3 (not counted)", "i003-control-8x512/313046bbf4-s3", None, 3),
}


def rdir(key: str, s: int) -> Path:
    return RUNS / f"{GROUPS[key][3]}-s{s}"


def seeds_of(key: str) -> tuple[int, ...]:
    return GROUPS[key][4]


def msd(v) -> tuple[float, float]:
    v = np.asarray(v, dtype=np.float64)
    return float(v.mean()), (float(v.std(ddof=1)) if v.size > 1 else float("nan"))


# ---------------------------------------------------------------- run files
_RD: dict[Path, dict] = {}


def read(d: Path) -> dict:
    """Val records by epoch and training records of metrics.jsonl (no run of this screen was resumed: checked)."""
    if d in _RD:
        return _RD[d]
    rows = [json.loads(line) for line in open(d / "metrics.jsonl") if line.strip()]
    assert not any(r.get("kind") == "event" and r.get("event") == "resume" for r in rows), d
    ev = sorted([r for r in rows if r.get("kind") == "eval" and r.get("split", "val") == "val"], key=lambda r: r["epoch"])
    tr = [r for r in rows if r.get("kind") == "train"]
    ep = np.array([r["epoch"] for r in ev])
    assert list(ep) == list(range(1, len(ep) + 1)), d
    out = {"rows": rows, "ev": ev, "tr": tr, "epoch": ep, "auc": np.array([r["auc"] for r in ev]),
           "loss": np.array([r["loss"] for r in ev]), "lr": np.array([r["lr"] for r in ev]),
           "tr_step": np.array([r["step"] for r in tr]), "tr_loss": np.array([r["loss"] for r in tr]),
           "tr_lr": np.array([r["lr"] for r in tr]), "tr_epoch": np.array([r["epoch"] + 1 for r in tr]),
           "val": json.loads((d / "eval/val.json").read_text()),
           "summary": json.loads((d / "summary.json").read_text()),
           "status": json.loads((d / "status.json").read_text())}
    _RD[d] = out
    return out


def measures(d: Path) -> dict:
    R = read(d)
    ep, auc = R["epoch"], R["auc"]
    falls = auc[:-1] - auc[1:]
    i = int(np.argmax(falls))
    low = [int(e) for e, a in zip(ep, auc) if e >= 2 and a < LOW_AUC]
    hi = [(int(e), int(s), float(v)) for e, s, v in zip(R["tr_epoch"], R["tr_step"], R["tr_loss"])
          if e >= 2 and v >= HIGH_BCE]
    assert R["val"]["auc"] == auc[-1] and R["val"]["loss"] == R["loss"][-1], d  # eval/val.json is the last epoch
    m = {"fall": float(falls[i]), "fall_epoch": int(ep[i + 1]), "low": low, "hi": hi, "collapsed": bool(low or hi),
         "final": float(R["val"]["auc"]), "final_loss": float(R["val"]["loss"]), "epochs": int(ep[-1]),
         "best": float(auc.max()), "best_epoch": int(ep[int(np.argmax(auc))]),
         "state": R["status"].get("state"), "stop": R["summary"].get("stop_reason")}
    m["fails"] = m["collapsed"] or m["fall"] >= FAIL_FALL
    logged = R["summary"].get("auc_fall_max")
    m["logged_equal"] = None if logged is None else bool(logged == m["fall"] and
                                                         R["summary"]["auc_fall_max_epoch"] == m["fall_epoch"])
    return m


# ---------------------------------------------------------------- 0. the verdicts
def section0(out: dict) -> None:
    print("0. The verdict-deciding numbers, recomputed from the run files (no code from the readout)")
    M = {}
    for key in GROUPS:
        for s in seeds_of(key):
            M[(key, s)] = measures(rdir(key, s))
            assert M[(key, s)]["state"] == "completed", (key, s)
    e014 = np.array([M[("E014", s)]["final"] for s in SEEDS])
    mean, sd = msd(e014)
    bar = mean - sd
    print(f"   E014 final val AUC {', '.join(f'{v:.5f}' for v in e014)}: mean {mean:.5f}, SD {sd:.5f}, bar "
          f"{bar:.5f} ({bar:.8f})")
    out["e014"] = {"finals": e014.tolist(), "mean": mean, "sd": sd, "bar": bar}
    print("   | arm | bed | seed | collapsed | auc_fall_max (into epoch) | fails | final val AUC | best (epoch) | "
          "logged auc_fall_max equal |")
    print("   |---|---|---|---|---|---|---|---|---|")
    for key in GROUPS:
        for s in seeds_of(key):
            m = M[(key, s)]
            print(f"   | {key} | {GROUPS[key][1]} | {s} | {'yes' if m['collapsed'] else 'no'} | {m['fall']:.5f} "
                  f"({m['fall_epoch']}) | {'yes' if m['fails'] else 'no'} | {m['final']:.5f} | {m['best']:.5f} "
                  f"({m['best_epoch']}) | {m['logged_equal']} |")
    out["runs"] = {f"{k}-s{s}": v for (k, s), v in M.items()}
    arms = {}
    for arm in ("E024", "E025", "E026"):
        bed = {}
        for b in "ACD":
            rs = [M[(arm + b, s)] for s in SEEDS]
            bed[b] = {"fails": sum(r["fails"] for r in rs), "falls": [r["fall"] for r in rs],
                      "finals": [r["final"] for r in rs]}
        r1 = {b: ("supported" if bed[b]["fails"] == 0 else "refuted" if bed[b]["fails"] >= 2 else "inconclusive")
              for b in "AC"}
        dmean = float(np.mean(bed["D"]["finals"]))
        r2 = bed["D"]["fails"] == 0 and dmean >= bar
        if r1["A"] == r1["C"] == "supported" and r2:
            verdict = "supported"
        elif r1["A"] == r1["C"] == "refuted" or not r2:
            verdict = "refuted"
        else:
            verdict = "inconclusive"
        six = float(np.mean(bed["A"]["falls"] + bed["C"]["falls"]))
        arms[arm] = {"rule1": r1, "rule2": r2, "bedD_mean": dmean, "bedD_margin": dmean - bar, "verdict": verdict,
                     "six_seed_fall_mean": six, "beds": bed}
        print(f"   {arm}: rule 1 A {r1['A']} ({bed['A']['fails']} of 3 fail), C {r1['C']} ({bed['C']['fails']} of 3); "
              f"rule 2 {'passes' if r2 else 'fails'} (bed D mean {dmean:.5f}, {dmean - bar:+.5f} against the bar; "
              f"{bed['D']['fails']} fail) -> {verdict}; mean auc_fall_max over the 6 collapse-bed seeds {six:.5f}")
    sup = {a: v for a, v in arms.items() if v["verdict"] == "supported"}
    lo = min(v["six_seed_fall_mean"] for v in sup.values())
    tied = [a for a, v in sup.items() if v["six_seed_fall_mean"] - lo < 0.005]
    choice = max(tied, key=lambda a: (sup[a]["bedD_mean"], -int(a[1:])))
    print(f"   choice: supported {list(sup)}; lowest mean {lo:.5f}; tied within 0.005: {tied}; bed-D means "
          + ", ".join(f"{a} {sup[a]['bedD_mean']:.5f}" for a in tied) + f" -> {choice}")
    out["arms"], out["choice"] = arms, {"supported": list(sup), "tied": tied, "choice": choice}
    rs = [M[("E027", s)] for s in SEEDS]
    nf = sum(r["fails"] for r in rs)
    v27 = "supported" if nf == 0 else "refuted" if nf >= 2 else "inconclusive"
    print(f"   E027 (bed B): {nf} of 3 fail -> {v27}; auc_fall_max {', '.join(f'{r['fall']:.5f}' for r in rs)}")
    out["E027"] = {"fails": nf, "verdict": v27}

    print("   E023 rule 1: replays against their originals, exact equality")
    out["rule1"] = {}
    for key, (label, rep, orig, s) in REPLAYS.items():
        if orig is None:
            continue
        A, B = read(RUNS / orig), read(RUNS / rep)
        ta = {r["step"]: r for r in A["tr"]}
        tb = {r["step"]: r for r in B["tr"]}
        ea = {r["epoch"]: r for r in A["ev"]}
        eb = {r["epoch"]: r for r in B["ev"]}
        assert set(ta) == set(tb) and set(ea) == set(eb), key
        diff = sum(ta[k]["loss"] != tb[k]["loss"] for k in ta)
        n_ema = 0
        for e in ea:
            diff += sum(ea[e][f] != eb[e][f] for f in ("loss", "auc", "objective"))
            for f in ea[e]:
                if f.startswith(("auc_ema", "loss_ema")):
                    n_ema += 1
                    diff += ea[e][f] != eb[e].get(f)
        print(f"     {label}: {len(ta)} training records, {len(ea)} val evaluations, {n_ema} EMA values; "
              f"differences {diff}")
        out["rule1"][key] = {"train": len(ta), "val": len(ea), "ema": n_ema, "differences": int(diff)}


# ---------------------------------------------------------------- 1. bed A with beta2 0.95
def section1(out: dict) -> None:
    print("\n1. Collapse time course: E026 (beta2 0.95) against its controls (live weights, metrics.jsonl)")
    out["s1"] = {}
    for key in ("E015", "E026A", "E020", "E026C"):
        for s in SEEDS:
            R = read(rdir(key, s))
            peak = float(R["tr_lr"].max())
            e2 = R["tr_epoch"] >= 2
            first = next(((int(st), float(v), int(e), float(lr / peak)) for st, v, e, lr in
                          zip(R["tr_step"], R["tr_loss"], R["tr_epoch"], R["tr_lr"]) if e >= 2 and v >= HIGH_BCE), None)
            idx_first = None if first is None else int(np.where(R["tr_step"] == first[0])[0][0])
            upto = idx_first if idx_first is not None else len(R["tr_loss"])
            j_min = int(np.argmin(np.where(e2[:upto], R["tr_loss"][:upto], np.inf)))
            rise = n_rec = None
            if idx_first is not None:
                rise = float(R["tr_loss"][idx_first - 1] - R["tr_loss"][j_min])
                n_rec = idx_first - 1 - j_min
            low = [int(e) for e, a in zip(R["epoch"], R["auc"]) if e >= 2 and a < LOW_AUC]
            ep2 = float(np.mean(R["tr_loss"][R["tr_epoch"] == 2]))
            ep40 = float(np.mean(R["tr_loss"][R["tr_epoch"] == 40]))
            rec = {"auc_ep1_6": R["auc"][:6].round(5).tolist(), "first_low": low[0] if low else None,
                   "first_ge068": first, "min": (int(R["tr_step"][j_min]), float(R["tr_loss"][j_min])),
                   "rise_to_record_before": rise, "records": n_rec, "train_bce_epoch2": ep2, "train_bce_epoch40": ep40}
            out["s1"][f"{key}-s{s}"] = rec
            fr = (f"first record >= 0.68 at step {first[0]:,} (epoch {first[2]}, {first[1]:.4f}, lr {first[3]:.2f} of "
                  f"peak); rise from the minimum to the record before it {rise:+.4f} over {n_rec} records"
                  if first else "no record >= 0.68")
            print(f"   {key:6s} s{s}: val AUC ep1-6 {R['auc'][:6].round(4).tolist()}; first val AUC < 0.6 at epoch "
                  f"{low[0] if low else '-'}; running BCE minimum {R['tr_loss'][j_min]:.4f} at step "
                  f"{int(R['tr_step'][j_min]):,}; {fr}; train-mode BCE epoch 2 {ep2:.4f}, epoch 40 {ep40:.4f}")
    for key in ("E014", "E026D"):
        v2 = [float(np.mean(read(rdir(key, s))["tr_loss"][read(rdir(key, s))["tr_epoch"] == 2])) for s in SEEDS]
        v40 = [float(np.mean(read(rdir(key, s))["tr_loss"][read(rdir(key, s))["tr_epoch"] == 40])) for s in SEEDS]
        print(f"   {key:6s} train-mode BCE (mean of the epoch's records) epoch 2: {', '.join(f'{v:.4f}' for v in v2)}; "
              f"epoch 40: {', '.join(f'{v:.4f}' for v in v40)}")
        out["s1"][key] = {"train_bce_epoch2": v2, "train_bce_epoch40": v40}


# ---------------------------------------------------------------- 2. hidden layers
_VAL: dict = {}


def val_rows() -> tuple[np.ndarray, np.ndarray, torch.Tensor]:
    if not _VAL:
        Xv, yv = cd.val_data()
        _VAL["X"], _VAL["y"] = Xv, yv
        _VAL["Xs"] = torch.from_numpy(np.ascontiguousarray(Xv[:N_ROWS_LAYERS], dtype=np.float32))
    return _VAL["X"], _VAL["y"], _VAL["Xs"]


def load_model(d: Path, ck: str):
    saved = torch.load(d / "checkpoints" / f"{ck}.pt", map_location="cpu", weights_only=True)
    return model_from(d, saved["model"], "cpu"), saved


@torch.no_grad()
def layer_shares(model) -> list[dict]:
    _, _, Xs = val_rows()
    model.eval()
    _, pre = preactivations(model, Xs, keep=True)
    return [{"dead": float((z.amax(0) < DEAD).float().mean()), "below0": float((z.amax(0) < 0).float().mean())}
            for z in pre]


def vhat_tiny(model, saved) -> dict:
    """Per weight matrix of last.pt: the share of entries with sqrt(v_hat) < 1e-8 (AdamW's group 0 holds the weight
    matrices in model.parameters() order, src/higgs/train.py make_optimizer)."""
    names = [n for n, p in model.named_parameters() if any(p is w for w in model.weight_matrices())]
    opt = saved["optimizer"]
    g0 = opt["param_groups"][0]
    beta2 = float(g0["betas"][1])
    out = {}
    for name, i in zip(names, g0["params"]):
        st = opt["state"][i]
        v = st["exp_avg_sq"].double() / (1.0 - beta2 ** float(st["step"]))
        out[name] = float((v.sqrt() < 1e-8).double().mean())
    return out


def section2(out: dict) -> None:
    print("\n2. Hidden layers on the first 20,000 validation rows, eval mode; dead = largest pre-activation (after the "
          "norm in normed blocks) below -10; '<0' = largest pre-activation below 0")
    out["s2"] = {}
    for key in GROUPS:
        for s in seeds_of(key):
            d = rdir(key, s)
            rec = {}
            for ck in ("last", "best"):
                m, saved = load_model(d, ck)
                ep = int(saved["state"]["epoch"]) if ck == "last" else int(saved["epoch"])
                rec[ck] = {"epoch": ep, "layers": layer_shares(m)}
                if ck == "last":
                    rec["vhat_tiny"] = vhat_tiny(m, saved)
            out["s2"][f"{key}-s{s}"] = rec
            fmt = lambda L: " ".join(f"{100 * x['dead']:3.0f}/{100 * x['below0']:3.0f}" for x in L)  # noqa: E731
            vt = " ".join(f"{100 * v:3.0f}" for v in rec["vhat_tiny"].values())
            print(f"   {key:6s} s{s} last (ep {rec['last']['epoch']:3d}) dead/<0 % per layer: {fmt(rec['last']['layers'])}"
                  f" | best (ep {rec['best']['epoch']:2d}): {fmt(rec['best']['layers'])} | sqrt(v_hat)<1e-8 % per weight "
                  f"matrix at last: {vt}")


# ---------------------------------------------------------------- 3. generalization at fixed weights
def section3(out: dict) -> None:
    print("\n3. Fixed weights, eval mode: val BCE/AUC (500,000 rows) and training-subset BCE/AUC (500,000 rows)")
    Xv, yv, _ = val_rows()
    Xt, yt = cd.train_subset()
    out["s3"] = {}
    for bed, keys in BEDS.items():
        for key in keys:
            for s in SEEDS:
                d = rdir(key, s)
                rec = {}
                for ck in ("last", "best"):
                    m, saved = load_model(d, ck)
                    zv, zt = logits_of(m, Xv, "cpu"), logits_of(m, Xt, "cpu")
                    rec[ck] = {"epoch": int(saved["state"]["epoch"]) if ck == "last" else int(saved["epoch"]),
                               "val_bce": float(cd.bce_events(yv, zv).mean()), "val_auc": roc_auc(yv, zv),
                               "train_bce": float(cd.bce_events(yt, zt).mean()), "train_auc": roc_auc(yt, zt)}
                    rec[ck]["gap"] = rec[ck]["val_bce"] - rec[ck]["train_bce"]
                    if ck == "last":
                        rec["w_norms"] = [float(w.detach().norm()) for w in m.weight_matrices()]
                out["s3"][f"{key}-s{s}"] = rec
        print(f"   bed {bed}: mean over seeds 1-3 (last.pt | best.pt)")
        print("   | arm | val AUC last | val BCE last | train BCE last | gap last | train AUC last | epoch best | "
              "val AUC best | gap best | weight norms W1..Wout (last) |")
        print("   |---|---|---|---|---|---|---|---|---|---|")
        for key in keys:
            rr = [out["s3"][f"{key}-s{s}"] for s in SEEDS]
            f = lambda ck, k: msd([r[ck][k] for r in rr])  # noqa: E731
            wn = np.mean([r["w_norms"] for r in rr], axis=0)
            print(f"   | {key} ({GROUPS[key][2]}) | {f('last', 'val_auc')[0]:.5f} ± {f('last', 'val_auc')[1]:.5f} | "
                  f"{f('last', 'val_bce')[0]:.4f} | {f('last', 'train_bce')[0]:.4f} | {f('last', 'gap')[0]:+.4f} | "
                  f"{f('last', 'train_auc')[0]:.4f} | {', '.join(str(r['best']['epoch']) for r in rr)} | "
                  f"{f('best', 'val_auc')[0]:.5f} | {f('best', 'gap')[0]:+.4f} | {' '.join(f'{v:.1f}' for v in wn)} |")


# ---------------------------------------------------------------- 4. EMA readouts
@torch.no_grad()
def refresh_bn(model, X: np.ndarray, dropout: bool):
    m = copy.deepcopy(model)
    for mod in m.modules():
        if isinstance(mod, torch.nn.BatchNorm1d):
            mod.reset_running_stats()
            mod.momentum = None  # cumulative average over the pass
    m.train()
    if not dropout:
        for mod in m.modules():
            if isinstance(mod, torch.nn.Dropout):
                mod.eval()
    torch.manual_seed(0)
    Xt = torch.from_numpy(X)
    for i in range(0, (len(X) // BS) * BS, BS):
        m(Xt[i:i + BS])
    return m.eval()


def section4(out: dict) -> None:
    print("\n4. EMA readouts against the live val AUC of the same evaluation (logged; mean over seeds)")
    out["s4"] = {"logged": {}, "refresh": {}}
    for bed, keys in BEDS.items():
        for key in keys:
            per = {}
            for s in SEEDS:
                for r in read(rdir(key, s))["ev"]:
                    if "auc_ema1" in r and r["epoch"] % 5 == 0:
                        per.setdefault(r["epoch"], []).append((r["auc"], r["auc_ema1"], r["auc_ema5"]))
            rows = {e: np.mean(v, axis=0).tolist() for e, v in sorted(per.items()) if len(v) == 3}
            out["s4"]["logged"][key] = rows
            print(f"   bed {bed} {key:6s} ema1 - live / ema5 - live at epochs 5..40: "
                  + " ".join(f"{e}:{v[1] - v[0]:+.4f}/{v[2] - v[0]:+.4f}" for e, v in rows.items()))
    print("   BatchNorm arms: stop EMAs and last.pt re-read with recomputed BatchNorm statistics (val AUC, 500,000 rows)")
    Xv, yv, _ = val_rows()
    Xt = cd.train_subset()[0]
    for key in ("E025A", "E025C", "E025D"):
        for s in SEEDS:
            d = rdir(key, s)
            rec = {}
            for ck in ("last", "ema1", "ema5"):
                m, _ = load_model(d, ck)
                a0 = roc_auc(yv, logits_of(m, Xv, "cpu"))
                a1 = roc_auc(yv, logits_of(refresh_bn(m, Xt, dropout=True), Xv, "cpu"))
                rec[ck] = {"live_buffers": a0, "recomputed": a1}
                if key == "E025A":
                    rec[ck]["recomputed_no_dropout"] = roc_auc(yv, logits_of(refresh_bn(m, Xt, dropout=False), Xv, "cpu"))
            out["s4"]["refresh"][f"{key}-s{s}"] = rec
            print(f"   {key} s{s}: " + "; ".join(
                f"{ck} {v['live_buffers']:.5f} -> {v['recomputed']:.5f}"
                + (f" (dropout off {v['recomputed_no_dropout']:.5f})" if "recomputed_no_dropout" in v else "")
                for ck, v in rec.items()))


# ---------------------------------------------------------------- 5. replays at single steps
def load_diag(run: str) -> dict:
    loss, rms, wsteps = [], [], []
    with open(RUNS / run / "diagnostics.jsonl") as fh:
        for line in fh:
            r = json.loads(line)
            k = r["kind"]
            if k == "start":
                assert r["step"] == 0, run  # no resume
                params, weights = r["params"], r["weight_matrices"]
            elif k == "window":
                assert r["n_steps"] == 25
                loss.extend(r["loss_steps"])
                rms.append(np.array([r["update_rms_steps"][n] for n in weights], dtype=np.float64))
                wsteps.append(r["step"])
            elif k == "resume":
                raise AssertionError(f"resume in {run}")
    ws = np.array(wsteps)
    assert ws[0] == 25 and np.all(np.diff(ws) == 25) and len(loss) == ws[-1], run
    return {"loss": np.array(loss, dtype=np.float64), "rms": np.concatenate(rms, axis=1), "weights": weights}


class Bars:
    """Step bars (mean and SD, ddof 1, of the 10,000 batch losses before a step) and window bars (of the 400 window
    means before a window), as rule 2 defines them."""

    def __init__(self, loss: np.ndarray):
        self.loss = loss
        self.c1 = np.concatenate([[0.0], np.cumsum(loss)])
        self.c2 = np.concatenate([[0.0], np.cumsum(loss * loss)])
        self.wm = loss.reshape(-1, 25).mean(1)
        k = np.arange(400, len(self.wm))
        w1 = np.concatenate([[0.0], np.cumsum(self.wm)])
        w2 = np.concatenate([[0.0], np.cumsum(self.wm * self.wm)])
        m = (w1[k] - w1[k - 400]) / 400
        sd = np.sqrt((w2[k] - w2[k - 400] - 400 * m * m) / 399)
        self.w_above = np.zeros(len(self.wm), bool)
        self.w_above[k] = self.wm[k] > m + 3.2 * sd

    def z(self, s: int) -> float:
        i = s - 1
        if i < 10_000:
            return float("nan")
        m = (self.c1[i] - self.c1[i - 10_000]) / 10_000
        sd = np.sqrt((self.c2[i] - self.c2[i - 10_000] - 10_000 * m * m) / 9_999)
        return float((self.loss[i] - m) / sd)

    def above(self, s: int) -> bool:
        return self.z(s) > 3.2

    def onset_step(self, kw: int) -> tuple[int, bool]:
        """Onset step for onset window index kw (steps 25 kw + 1 .. 25 kw + 25); fallback flag."""
        for s in range(25 * (kw - 1) + 1, 25 * kw + 26):
            if self.above(s) and any(self.above(t) for t in range(s + 1, s + 10)):
                return s, False
        return 25 * kw + 1, True


def chance_p(spike: np.ndarray, onset: int) -> tuple[float, int, int]:
    s = np.arange(SPE + 9, onset - 1000 + 1)
    c = np.concatenate([[0], np.cumsum(spike)])
    hits = (c[s - 1] - c[s - 9]) > 0
    return float(hits.mean()), int(hits.sum()), int(len(s))


_PERM: dict = {}


def batch_extremes(seed: int, epoch0: int, zmax: np.ndarray) -> np.ndarray:
    """Per batch of 0-based epoch ``epoch0``: the largest per-row |feature z| of the batch (the training code's order)."""
    key = (seed, epoch0)
    if key not in _PERM:
        g = torch.Generator().manual_seed(seed * 1_000_003 + epoch0)
        order = torch.randperm(N_TRAIN, generator=g).numpy()[:SPE * BS].reshape(SPE, BS)
        _PERM[key] = zmax[order].max(1)
    return _PERM[key]


def row_extremes() -> np.ndarray:
    X = np.load(ROOT / "data/processed/X.npy", mmap_mode="r")
    s1, s2 = np.zeros(28), np.zeros(28)
    for i in range(0, N_TRAIN, 1_000_000):
        b = np.asarray(X[i:i + 1_000_000], dtype=np.float64)
        s1 += b.sum(0)
        s2 += (b * b).sum(0)
    mu = s1 / N_TRAIN
    sd = np.sqrt(s2 / N_TRAIN - mu * mu)
    z = np.empty(N_TRAIN, dtype=np.float32)
    for i in range(0, N_TRAIN, 1_000_000):
        z[i:i + 1_000_000] = np.abs((np.asarray(X[i:i + 1_000_000], dtype=np.float64) - mu) / sd).max(1)
    return z


def first_event(run: str) -> int:
    R = read(RUNS / run)
    hi = [int(s) for s, v, e in zip(R["tr_step"], R["tr_loss"], R["tr_epoch"]) if e >= 2 and v >= HIGH_BCE]
    low = [int(e) * SPE for e, a in zip(R["epoch"], R["auc"]) if e >= 2 and a < LOW_AUC]
    return min(hi[:1] + low[:1])


def section5(out: dict) -> None:
    print("\n5. E023's replays at single steps (batch BCE, update RMS per weight matrix; spike = RMS >= 2.3)")
    out["s5"] = {}
    zmax = row_extremes()
    for key, (label, run, _, seed) in REPLAYS.items():
        D = load_diag(run)
        loss, Rw, names = D["loss"], D["rms"], D["weights"]
        spike = (Rw >= 2.3).any(0)
        B = Bars(loss)
        E = first_event(run)
        rec = {"first_event": E}
        # every window above its bar from epoch 2 to the first event that starts a 4-window group with >= 2 above
        cands = []
        for kw in np.where(B.w_above)[0]:
            a = 25 * int(kw) + 1
            if a < SPE + 1 or 25 * int(kw) + 25 > E or B.w_above[kw:kw + 4].sum() < 2:
                continue
            s, fb = B.onset_step(int(kw))
            leads = [lead for lead in range(1, 9) if spike[s - lead - 1]]
            p = chance_p(spike, s)
            cands.append({"window": a, "lookback": a > E - 20_000, "onset": s, "fallback": fb, "leads": leads,
                          "lead0": bool(spike[s - 1]), "p": p[0], "z": B.z(s)})
        rec["candidates"] = cands
        uniq = {c["onset"]: c for c in cands}
        with_p = [c for c in uniq.values() if c["leads"] and c["p"] < 0.1]
        print(f"   {label}: first event at step {E:,}; {len(uniq)} distinct onset steps from windows above their bar "
              f"(epoch 2 to the first event), {sum(c['lookback'] for c in uniq.values())} in the look-back; with a "
              f"precursor (leads 1-8) and p < 0.1: "
              + (", ".join(f"{c['onset']:,} (leads {c['leads']}, p {c['p']:.4f})" for c in with_p) or "none"))
        # the first step whose batch loss exceeds the largest of the 10,000 before it: in the look-back, and for
        # E022 s7 also in the unlogged steps that end epoch 40
        starts = [("look-back", max(SPE + 10_001, E - 20_000 + 1))]
        if key == "E022s7":
            starts.append(("unlogged end of epoch 40", 388_836))
        rec["first_out"] = {}
        for what, a0 in starts:
            first_out = next((s for s in range(a0, E + 1) if loss[s - 1] > loss[s - 10_001:s - 1].max()), None)
            if first_out is None:
                continue
            lead_sp = [lead for lead in range(1, 9) if spike[first_out - lead - 1]]
            prev_sp = max((t for t in range(first_out - 1, SPE, -1) if spike[t - 1]), default=None)
            print(f"     first batch loss above the largest of the 10,000 before it ({what}, from step {a0:,}): step "
                  f"{first_out:,} ({loss[first_out - 1]:.4f}, z {B.z(first_out):.1f}); RMS spike at leads 1-8: "
                  f"{lead_sp or 'none'}; at the step itself: {bool(spike[first_out - 1])} (largest RMS "
                  f"{Rw[:, first_out - 1].max():.2f}); last earlier spike at step {prev_sp:,} (lead {first_out - prev_sp};"
                  f" batch loss {loss[prev_sp - 1]:.4f}, z {B.z(prev_sp):.2f}); chance rate p "
                  f"{chance_p(spike, first_out)[0]:.4f}")
            rec["first_out"][what] = {"step": first_out, "loss": float(loss[first_out - 1]), "z": B.z(first_out),
                                      "leads": lead_sp, "prev_spike": prev_sp, "p": chance_p(spike, first_out)[0]}
        # spike batches against the most extreme input row
        zs = np.array([B.z(s) for s in range(SPE + 1, E + 1)])
        big = [SPE + 1 + int(i) for i in np.where(zs > 10)[0]]
        pct = []
        for s in big:
            e0, b = (s - 1) // SPE, (s - 1) % SPE
            bm = batch_extremes(seed, e0, zmax)
            pct.append(float((bm < bm[b]).mean()))
        if pct:
            k90 = sum(p >= 0.9 for p in pct)
            bt = stats.binomtest(k90, len(pct), 0.1, alternative="greater")
            print(f"     batches with loss z > 10 (epoch 2 to the first event): {len(big)}; percentile of their most "
                  f"extreme row among the epoch's batches: median {np.median(pct):.2f}, {k90} of {len(pct)} in the top "
                  f"decile (binomial p {bt.pvalue:.2g} against 0.1)")
        rec["spike_batches"] = {"steps": big, "pct": pct}
        out["s5"][key] = rec
    # specific steps
    print("   specific steps:")
    for key, run_steps in (("E020s3", [40_041, 40_117]), ("D8s3", [35_884, 35_887]), ("E015s2", [28_847, 28_872, 34_698]),
                           ("E022s7", [389_989, 390_054, 390_218, 390_384])):
        D = load_diag(REPLAYS[key][1])
        loss, Rw = D["loss"], D["rms"]
        B = Bars(loss)
        for s in run_steps:
            # the next 20 steps against the bar of step s itself (the 10,000 batch losses before it), so that a spike
            # at s does not widen the bar of the steps after it
            i = s - 1
            m0 = (B.c1[i] - B.c1[i - 10_000]) / 10_000
            sd0 = np.sqrt((B.c2[i] - B.c2[i - 10_000] - 10_000 * m0 * m0) / 9_999)
            nxt = (loss[s:s + 20] - m0) / sd0
            print(f"     {key} step {s:,}: batch loss {loss[s - 1]:.4f} (z {B.z(s):.2f}); RMS per weight matrix "
                  f"{' '.join(f'{v:.2f}' for v in Rw[:, s - 1])}; next 20 steps against this step's bar: max z "
                  f"{nxt.max():.2f}, {int((nxt > 3.2).sum())} above 3.2")
    D = load_diag(REPLAYS["E022s7"][1])
    loss, Rw = D["loss"], D["rms"]
    print("     E022 s7, 100-step blocks of the unlogged steps that end epoch 40 (388,836-390,600) and after:")
    for a in range(389_836, 391_500, 100):
        seg = loss[a - 1:a + 99]
        print(f"       steps {a:,}-{a + 99:,}: batch loss mean {seg.mean():.4f}, max {seg.max():.4f}; "
              f"largest update RMS {Rw[:, a - 1:a + 99].max():.2f}")


# ---------------------------------------------------------------- 6. depth 8
def section6(out: dict) -> None:
    print("\n6. Depth 8 (final weights and best epoch, live val AUC)")
    out["s6"] = {}
    for key in ("E008", "E023B", "E027", "E006"):
        for s in seeds_of(key):
            m = measures(rdir(key, s))
            out["s6"][f"{key}-s{s}"] = m
            print(f"   {key:6s} s{s}: final {m['final']:.5f}, best {m['best']:.5f} (epoch {m['best_epoch']}), "
                  f"auc_fall_max {m['fall']:.4f} (epoch {m['fall_epoch']})")
    f27 = [out["s6"][f"E027-s{s}"]["final"] for s in SEEDS]
    f06 = [out["s6"][f"E006-s{s}"]["final"] for s in (1, 2)]
    b27 = [out["s6"][f"E027-s{s}"]["best"] for s in SEEDS]
    b06 = [out["s6"][f"E006-s{s}"]["best"] for s in (1, 2)]
    print(f"   E027 final {msd(f27)[0]:.5f} ± {msd(f27)[1]:.5f} against E006 {msd(f06)[0]:.5f} ({np.mean(f27) - np.mean(f06):+.5f}); "
          f"best {msd(b27)[0]:.5f} ± {msd(b27)[1]:.5f} against {msd(b06)[0]:.5f} ({np.mean(b27) - np.mean(b06):+.5f})")


# ---------------------------------------------------------------- 7. norm gains of the normalized arms
SILU_MIN = -1.2785  # argmin of x * sigmoid(x): SiLU's derivative is zero there


def section7(out: dict) -> None:
    print("\n7. Normalized arms at last.pt: units whose norm gain is below 1e-3 in absolute value (their SiLU input is "
          "the constant norm bias); % per layer; the median bias of those units; % of them with the bias within 0.01 of "
          "SiLU's minimum (-1.2785); % of them whose outgoing weight column (next block's linear map, or the output "
          "layer) has norm below 1e-3")
    out["s7"] = {}
    for key in ("E024A", "E024C", "E024D", "E025A", "E025C", "E025D", "E027"):
        for s in seeds_of(key):
            sd = torch.load(rdir(key, s) / "checkpoints" / "last.pt", map_location="cpu", weights_only=True)["model"]
            n = len([k for k in sd if k.startswith("blocks.") and k.endswith(".linear.weight")])
            rec = []
            for i in range(n):
                g = sd[f"blocks.{i}.norm.weight"].double()
                b = sd[f"blocks.{i}.norm.bias"].double()
                col = (sd[f"blocks.{i + 1}.linear.weight"] if i + 1 < n else sd["out.weight"]).double().norm(dim=0)
                off = g.abs() < 1e-3
                k_off = int(off.sum())
                rec.append({"off": k_off / len(g),
                            "bias_median_off": float(b[off].median()) if k_off else None,
                            "at_silu_min": float(((b[off] - SILU_MIN).abs() < 0.01).double().mean()) if k_off else None,
                            "cut": float((col[off] < 1e-3).double().mean()) if k_off else None})
            out["s7"][f"{key}-s{s}"] = rec
            pct = lambda v: "  -" if v is None else f"{100 * v:3.0f}"  # noqa: E731
            med = lambda v: "    -" if v is None else f"{v:+.3f}"  # noqa: E731
            print(f"   {key:6s} s{s}: off % {' '.join(pct(r['off']) for r in rec)} | bias median "
                  f"{' '.join(med(r['bias_median_off']) for r in rec)} | at SiLU min % "
                  f"{' '.join(pct(r['at_silu_min']) for r in rec)} | outgoing column < 1e-3 % {' '.join(pct(r['cut']) for r in rec)}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", type=Path)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--only", default="0,1,2,3,4,5,6,7")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    only = {int(x) for x in a.only.split(",")}
    out: dict = {}
    with threadpool_limits(a.threads):
        for k, f in enumerate((section0, section1, section2, section3, section4, section5, section6, section7)):
            if k in only:
                f(out)
    if a.json:
        a.json.write_text(json.dumps(out, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

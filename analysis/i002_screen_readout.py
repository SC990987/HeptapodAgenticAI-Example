"""I002 screen (E011-E018): the pre-registered readout of the issue metric. Written on 2026-12-14, before any run of
the screen existed, and checked on fake run directories (tests/test_i002_readout.py).

    python analysis/i002_screen_readout.py [--json OUT] [--threads 3]   # everything, on the CPU
    python analysis/i002_screen_readout.py --json-only                  # JSON files only: no torch, no data

It computes what E011 registers for the whole screen (memory/experiments/E011-i002-screen-control-the-lr-4e-3-modern-m.md,
"Metric and fidelity, common to the I002 screen" and "Common rule for a fix arm"), exactly as written there:
  Issue metric: the val BCE of the final weights, `loss` in eval/val.json (minimized). Primary metric: the val AUC
  of the same weights, `auc` in eval/val.json. Seeds 1-3 in every arm, paired by seed with the control (E011), whose
  3-seed mean and sample SD (ddof=1) of each metric set the thresholds of every fix arm's rule.
  Common rule for a fix arm (E012-E018): supported if (a) its 3-seed mean val BCE is below the control's by more than
  twice the control's val BCE seed SD, (b) its val BCE is lower than the control's in all 3 seed pairs, and (c) its
  mean val AUC is no lower than the control's mean minus one control val AUC seed SD; refuted if its mean val BCE is
  not below the control's; inconclusive otherwise. Among the decay arms that are supported (E012-E014), the one with
  the largest drop of the mean val BCE is the decay candidate (E012-E014, Decision rule).
  E011's own rule: on seeds 1 and 2 the control's final-weights val AUC within 0.001 and val BCE within 0.005 of
  E007's same seed (modern-mlp-adamw-lr4e-3/b3b31322e2-s1, -s2: the reproduction conditions), and in all 3 seeds the
  val BCE of each EMA at the stop (eval/val@ema1.json, val@ema5.json) within 0.003 of the live final weights' (the
  EMA condition). Supported if both reproduction conditions hold on seeds 1-2 and the EMA condition holds on all 3
  seeds; refuted if a reproduction condition fails; inconclusive otherwise. "Within" includes the bound. Whatever
  E011's outcome, its 3 seeds are the comparator of every fix arm.

Reported alongside, per run; none of it enters a verdict (I002 Symptom, the conditions of the rigor review of
2026-12-14):
  - The val BCE after isotonic recalibration: an isotonic regression of the label on the logit of the final weights
    (checkpoints/last.pt), fitted in-sample on the 500k validation rows (sklearn IsotonicRegression with
    out_of_bounds="clip", probabilities clipped to [1e-12, 1 - 1e-12]), the method of
    analysis/q006_review_recalib_iso.py. Fitted on the rows it scores, it is an upper bound on what any monotone
    recalibration removes. Per arm, its mean against the control's: E011 reports a BCE gain that disappears after
    recalibration as calibration, not as a fix; "disappears" is read here as "the arm's mean recalibrated val BCE is
    not below the control's" and printed as a flag beside the size of the recalibrated difference.
  - The fixed-weight gap: val BCE minus the BCE of the final weights on 500,000 training rows drawn once from
    [0, 10M) with numpy's default_rng(20261213) and sorted (analysis/q006_checkpoints.py, section 1); network in eval
    mode, so dropout is off; logits in float64. Also the training AUC minus the val AUC on the same rows.
  - The peak val AUC and its epoch (the first epoch with the highest val AUC among the 'eval' records of
    metrics.jsonl, as analysis/q006_curves.py), and the change from the peak to the final weights: peak minus final
    val AUC, and final minus peak-epoch val BCE (positive values: a decline after the peak).
  - The EMA readouts at the stop: val BCE and AUC in eval/val@ema1.json and val@ema5.json, and their differences
    from the final weights. A missing file is created first with the equivalent of
    `python -m higgs.evaluate <run> --split val --checkpoint ema<k> --device cpu` (validation only); --json-only
    creates nothing and reports it as missing.

Runs are located by experiment name and seed, runs/<experiment.name>/*-s<seed>; exactly one run directory per seed is
required (the readout stops with an error otherwise). For E011-E016 the hash in the run id must be the config hash in
queue/q008-i002-screen.yaml; E017 and E018 (i002-symmetry, i002-cutout; queue q009) are located by name only. A seed
without a run directory, or whose run has not completed, is "pending", and so is the verdict of an arm with a pending
seed or of every fix arm while a control seed is pending; a failed or diverged run gives its arm "no verdict". Every
completed run is checked, and the readout stops with an error if a check fails: eval/val.json is the final checkpoint
at epoch 40 on the 500,000 validation rows, its loss and AUC equal the last 'eval' record of metrics.jsonl (epoch 40),
and the run's config.yaml has the paper split, all 28 features, no training or validation limit, 40 epochs and
select final; the EMA files are the EMAs at epoch 40.

CPU only (queue q007 trains on the GPU), with the thread count limited. Checkpoints are only read; the only files it
can write into run directories are missing EMA readouts, through higgs.evaluate on the validation split. The test
split is never read.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (1, 2, 3)
EPOCHS = 40
N_VAL = 500_000
EMAS = ("ema1", "ema5")  # train.ema_windows_epochs [1, 5] of configs/modern/i002_control.yaml (higgs.ema.ema_name)
REPRO_AUC_TOL, REPRO_BCE_TOL, EMA_BCE_TOL = 0.001, 0.005, 0.003  # E011's own rule
E007_RUNS = {1: "modern-mlp-adamw-lr4e-3/b3b31322e2-s1", 2: "modern-mlp-adamw-lr4e-3/b3b31322e2-s2"}
SUBSET_SEED, SUBSET_N = 20261213, 500_000  # the fixed training rows of analysis/q006_checkpoints.py
TRAIN_ROWS, VAL_ROWS = (0, 10_000_000), (10_000_000, 10_500_000)  # higgs.data.PAPER_RANGES (asserted when used)
STOP_STATES = ("failed", "diverged")


@dataclass(frozen=True)
class Arm:
    key: str  # E011 ... E018
    label: str
    name: str  # experiment.name: runs/<name>/<hash>-s<seed>
    hash: str | None  # config hash of the queued config (queue q008); None: located by name only
    record: str


ARMS = {a.key: a for a in (
    Arm("E011", "control (lr 4e-3, wd 1e-4, EMAs of 1 and 5 epochs)", "i002-control", "427d380b5e",
        "E011-i002-screen-control-the-lr-4e-3-modern-m"),
    Arm("E012", "weight decay 1e-3", "i002-wd1e-3", "5684e72559", "E012-weight-decay-1e-3-against-1e-4-for-the-l"),
    Arm("E013", "weight decay 1e-2", "i002-wd1e-2", "352ab05af7", "E013-weight-decay-1e-2-against-1e-4-for-the-l"),
    Arm("E014", "weight decay 2e-2", "i002-wd2e-2", "87a97516e5", "E014-weight-decay-2e-2-against-1e-4-for-the-l"),
    Arm("E015", "dropout 0.1", "i002-dropout01", "8ee4930a6d", "E015-dropout-0-1-on-every-hidden-layer-of-the"),
    Arm("E016", "dropout 0.2", "i002-dropout02", "ead20ff4ea", "E016-dropout-0-2-on-every-hidden-layer-of-the"),
    Arm("E017", "random symmetry copies", "i002-symmetry", None, "E017-training-on-random-symmetry-copies-for-t"),
    Arm("E018", "cut-out", "i002-cutout", None, "E018-cut-out-on-the-inputs-of-the-lr-4e-3-mod"),
)}
CONTROL = "E011"
FIX_ARMS = tuple(k for k in ARMS if k != CONTROL)
DECAY_ARMS = ("E012", "E013", "E014")


class ReadoutError(RuntimeError):
    pass


# ---------------------------------------------------------------- statistics and rules (pure functions)
def mean_sd(values) -> tuple[float, float]:
    """Mean and sample SD (ddof=1) in float64."""
    v = np.asarray(values, dtype=np.float64)
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else float("nan")


def fix_rule(ctl_bce, ctl_auc, arm_bce, arm_auc) -> dict[str, Any]:
    """E011's common rule for a fix arm, on per-seed values ordered by seed (1, 2, 3) and paired by position."""
    cb, ca, ab, aa = (np.asarray(v, dtype=np.float64) for v in (ctl_bce, ctl_auc, arm_bce, arm_auc))
    if not len(cb) == len(ca) == len(ab) == len(aa) == len(SEEDS):
        raise ValueError("the rule needs one value per seed for the arm and the control")
    c_bce, c_bce_sd = mean_sd(cb)
    c_auc, c_auc_sd = mean_sd(ca)
    a_bce, a_auc = float(ab.mean()), float(aa.mean())
    drop = c_bce - a_bce  # positive: the arm's mean val BCE is below the control's
    pairs = ab - cb  # arm minus control, per seed
    floor = c_auc - c_auc_sd
    margin_ok = drop > 2.0 * c_bce_sd
    pairs_ok = bool(np.all(pairs < 0.0))
    auc_ok = a_auc >= floor
    if margin_ok and pairs_ok and auc_ok:
        verdict = "supported"
    elif not a_bce < c_bce:
        verdict = "refuted"
    else:
        verdict = "inconclusive"
    return {"verdict": verdict, "control_bce_mean": c_bce, "control_bce_sd": c_bce_sd, "control_auc_mean": c_auc,
            "control_auc_sd": c_auc_sd, "arm_bce_mean": a_bce, "arm_auc_mean": a_auc, "bce_drop": drop,
            "bce_threshold": 2.0 * c_bce_sd, "bce_pairs": pairs.tolist(), "auc_pairs": (aa - ca).tolist(),
            "auc_floor": floor, "auc_diff": a_auc - c_auc, "conditions": {"mean margin": margin_ok,
                                                                          "seed pairs": pairs_ok,
                                                                          "AUC guard": auc_ok}}


def e011_rule(ctl: dict[int, dict], e007: dict[int, dict]) -> dict[str, Any]:
    """E011's own rule: reproduction of E007 on seeds 1-2 and the EMA condition on seeds 1-3.

    ``ctl[s]`` holds the control's final ``loss`` and ``auc`` and ``ema[name]["loss"]``; ``e007[s]`` its ``loss``
    and ``auc``."""
    repro = {}
    for s in E007_RUNS:
        d_auc, d_bce = ctl[s]["auc"] - e007[s]["auc"], ctl[s]["loss"] - e007[s]["loss"]
        repro[s] = {"d_auc": d_auc, "d_bce": d_bce, "auc_ok": abs(d_auc) <= REPRO_AUC_TOL,
                    "bce_ok": abs(d_bce) <= REPRO_BCE_TOL}
    ema = {}
    for s in SEEDS:
        d = {k: ctl[s]["ema"][k]["loss"] - ctl[s]["loss"] for k in EMAS}
        ema[s] = {"d_bce": d, "ok": all(abs(v) <= EMA_BCE_TOL for v in d.values())}
    repro_ok = all(r["auc_ok"] and r["bce_ok"] for r in repro.values())
    ema_ok = all(e["ok"] for e in ema.values())
    verdict = "refuted" if not repro_ok else ("supported" if ema_ok else "inconclusive")
    return {"verdict": verdict, "reproduction": repro, "reproduction_ok": repro_ok, "ema": ema, "ema_ok": ema_ok}


def decay_candidate(rules: dict[str, dict]) -> str | None:
    """Among the supported decay arms, the one with the largest drop of the mean val BCE (None if none passes)."""
    passed = [k for k in DECAY_ARMS if (rules.get(k) or {}).get("verdict") == "supported"]
    return max(passed, key=lambda k: rules[k]["bce_drop"]) if passed else None


def peak_and_decline(evals: list[dict]) -> dict[str, Any]:
    """Peak val AUC (first epoch with the maximum) and the change from there to the last record."""
    auc = np.array([r["auc"] for r in evals], dtype=np.float64)
    loss = np.array([r["loss"] for r in evals], dtype=np.float64)
    pk = int(auc.argmax())
    return {"peak_auc": float(auc[pk]), "peak_epoch": int(evals[pk]["epoch"]), "peak_loss": float(loss[pk]),
            "auc_peak_minus_final": float(auc[pk] - auc[-1]), "bce_final_minus_peak": float(loss[-1] - loss[pk])}


# ---------------------------------------------------------------- runs
def find_run(runs_dir: Path, arm: Arm, seed: int) -> Path | None:
    """The run directory of (arm, seed): runs/<name>/*-s<seed>, exactly one; None if there is none."""
    found = sorted(p for p in (runs_dir / arm.name).glob(f"*-s{seed}") if p.is_dir())
    if len(found) > 1:
        raise ReadoutError(f"{arm.key} seed {seed}: {len(found)} run directories, exactly one is required: "
                           + ", ".join(f"{arm.name}/{p.name}" for p in found))
    if not found:
        return None
    if arm.hash is not None and found[0].name != f"{arm.hash}-s{seed}":
        raise ReadoutError(f"{arm.key} seed {seed}: run {arm.name}/{found[0].name} is not the queued configuration "
                           f"({arm.name}/{arm.hash}-s{seed}, queue/q008-i002-screen.yaml)")
    return found[0]


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def _val_evals(d: Path) -> list[dict]:
    """The validation 'eval' records of metrics.jsonl, one per epoch (the last one if a resume logged an epoch twice)."""
    rows = [json.loads(line) for line in (d / "metrics.jsonl").read_text().splitlines() if line.strip()]
    by_epoch = {r["epoch"]: r for r in rows if r.get("kind") == "eval" and r.get("split", "val") == "val"}
    return [by_epoch[e] for e in sorted(by_epoch)]


def read_run(d: Path, run_id: str, epochs: int = EPOCHS) -> dict[str, Any]:
    """Registered values of a run (eval/val.json, final weights) with the checks of the module docstring."""
    from labmind.config import load_yaml

    status = _read_json(d / "status.json") if (d / "status.json").is_file() else {}
    state = status.get("state", "unknown")
    out: dict[str, Any] = {"run_id": run_id, "dir": str(d), "state": state}
    if state != "completed":
        return out
    val = _read_json(d / "eval" / "val.json")
    cfg = load_yaml(d / "config.yaml") or {}
    data, train = cfg.get("data") or {}, cfg.get("train") or {}
    problems = []
    if val.get("checkpoint") != "final":
        problems.append(f"eval/val.json is the {val.get('checkpoint')!r} checkpoint, not 'final'")
    if val.get("epoch") != epochs:
        problems.append(f"eval/val.json is from epoch {val.get('epoch')}, not {epochs}")
    if val.get("n") != N_VAL:
        problems.append(f"eval/val.json has n = {val.get('n')}, not {N_VAL:,}")
    want = {"protocol": "paper", "features": "all", "train_limit": None, "val_limit": None}
    for k, v in want.items():
        if data.get(k) != v:
            problems.append(f"config.yaml data.{k} is {data.get(k)!r}, not {v!r}")
    if train.get("max_epochs") != epochs or train.get("select") != "final":
        problems.append(f"config.yaml train.max_epochs {train.get('max_epochs')!r} / select {train.get('select')!r}, "
                        f"not {epochs} / 'final'")
    evals = _val_evals(d)
    if not evals or evals[-1].get("epoch") != epochs:
        problems.append(f"the last 'eval' record of metrics.jsonl is not epoch {epochs}")
    elif abs(evals[-1]["loss"] - val["loss"]) > 1e-9 or abs(evals[-1]["auc"] - val["auc"]) > 1e-9:
        problems.append("eval/val.json differs from the last 'eval' record of metrics.jsonl")
    if problems:
        raise ReadoutError(f"{run_id}: " + "; ".join(problems))
    out.update(loss=float(val["loss"]), auc=float(val["auc"]), **peak_and_decline(evals))
    out["ema"] = {}
    for name in EMAS:
        p = d / "eval" / f"val@{name}.json"
        if not p.is_file():
            out["ema"][name] = None
            continue
        e = _read_json(p)
        if e.get("checkpoint") != name or e.get("epoch") != epochs:
            raise ReadoutError(f"{run_id}: eval/val@{name}.json is {e.get('checkpoint')!r} at epoch {e.get('epoch')}, "
                               f"not the {name} EMA at epoch {epochs}")
        out["ema"][name] = {"loss": float(e["loss"]), "auc": float(e["auc"])}
    return out


def collect(runs_dir: Path) -> dict[str, dict[int, dict]]:
    """Per arm and seed: the run's values, or {"state": "pending"} when it has no run directory."""
    runs: dict[str, dict[int, dict]] = {}
    for key, arm in ARMS.items():
        runs[key] = {}
        for s in SEEDS:
            d = find_run(runs_dir, arm, s)
            runs[key][s] = {"state": "pending"} if d is None else read_run(d, f"{arm.name}/{d.name}")
    return runs


def ready(rs: dict[int, dict]) -> tuple[str, str]:
    """("" if every seed completed, else "pending" or "no verdict" (a failed or diverged run); which seeds)."""
    bad = {s: r["state"] for s, r in rs.items() if r["state"] != "completed"}
    if not bad:
        return "", ""
    detail = ", ".join(f"seed {s} {v}" for s, v in bad.items())
    return ("no verdict" if any(v in STOP_STATES for v in bad.values()) else "pending"), detail


# ---------------------------------------------------------------- secondary readouts from the checkpoints (CPU)
def training_subset_rows() -> np.ndarray:
    """The 500,000 training rows of analysis/q006_checkpoints.py: default_rng(20261213), without replacement, sorted."""
    a, b = TRAIN_ROWS
    return np.sort(np.random.default_rng(SUBSET_SEED).choice(np.arange(a, b), SUBSET_N, replace=False))


def load_rows(rows) -> tuple[np.ndarray, np.ndarray]:
    from higgs.data import PAPER_RANGES

    if (tuple(PAPER_RANGES["train"]), tuple(PAPER_RANGES["val"])) != (TRAIN_ROWS, VAL_ROWS):
        raise ReadoutError(f"higgs.data.PAPER_RANGES changed: {PAPER_RANGES}")
    X = np.load(ROOT / "data/processed/X.npy", mmap_mode="r")
    y = np.load(ROOT / "data/processed/y.npy", mmap_mode="r")
    if isinstance(rows, tuple):
        a, b = rows
        return np.array(X[a:b], dtype=np.float32), np.asarray(y[a:b]).astype(np.float64)
    if rows.min() < TRAIN_ROWS[0] or rows.max() >= TRAIN_ROWS[1]:
        raise ReadoutError("training subset outside the training split")
    return np.array(X[rows], dtype=np.float32), np.asarray(y[rows]).astype(np.float64)


def bce(y: np.ndarray, z: np.ndarray) -> float:
    """Mean BCE from float64 logits (stable)."""
    return float((np.logaddexp(0.0, z) - y * z).mean())


def isotonic_bce(y: np.ndarray, z: np.ndarray) -> float:
    """Mean BCE after an isotonic regression of y on z fitted on the same rows (q006_review_recalib_iso.py)."""
    from sklearn.isotonic import IsotonicRegression

    p = IsotonicRegression(out_of_bounds="clip").fit(z, y).predict(z)
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float((-(y * np.log(p) + (1 - y) * np.log(1 - p))).mean())


def final_logits(d: Path, X: np.ndarray, bs: int = 65536) -> np.ndarray:
    """Logits (float64) of checkpoints/last.pt in eval mode (dropout off), on the CPU."""
    import torch

    from labmind.config import load_yaml
    from higgs.model import build_model

    saved = torch.load(d / "checkpoints" / "last.pt", map_location="cpu", weights_only=True)
    m = build_model(X.shape[1], load_yaml(d / "config.yaml")["model"])
    m.load_state_dict(saved["model"])
    m.eval()
    Xt = torch.from_numpy(X)
    with torch.no_grad():
        return np.concatenate([m(Xt[i:i + bs]).double().numpy() for i in range(0, len(X), bs)])


def checkpoint_readouts(d: Path, val: tuple[np.ndarray, np.ndarray], sub: tuple[np.ndarray, np.ndarray]) -> dict:
    """Recalibrated val BCE and the fixed-weight gap of the final weights."""
    from labmind.metrics import roc_auc

    (Xv, yv), (Xt, yt) = val, sub
    zv, zt = final_logits(d, Xv), final_logits(d, Xt)
    r = {"val_bce": bce(yv, zv), "val_bce_isotonic": isotonic_bce(yv, zv), "train_bce": bce(yt, zt),
         "val_auc": roc_auc(yv, zv), "train_auc": roc_auc(yt, zt)}
    r["gap"] = r["val_bce"] - r["train_bce"]
    r["auc_gap"] = r["train_auc"] - r["val_auc"]
    return r


def create_missing_emas(d: Path, run: dict) -> list[str]:
    """Evaluate a missing EMA readout on validation, on the CPU (higgs.evaluate), and read it back."""
    from higgs.evaluate import evaluate_run

    made = []
    for name in EMAS:
        if run["ema"].get(name) is None:
            print(f"[readout] creating {run['run_id']} eval/val@{name}.json: python -m higgs.evaluate {run['run_id']} "
                  f"--split val --checkpoint {name} --device cpu", flush=True)
            try:
                with contextlib.chdir(ROOT):  # data.root is relative to the project root
                    evaluate_run(d, "val", checkpoint=name, device="cpu")
            except ValueError as exc:  # no checkpoints/<name>.pt: the readout stays missing
                print(f"[readout] WARNING: {exc}", flush=True)
                continue
            made.append(name)
    if made:
        run["ema"] = read_run(d, run["run_id"])["ema"]
    return made


# ---------------------------------------------------------------- the readout
def readout(runs_dir: Path = ROOT / "runs", json_only: bool = False, threads: int = 3) -> dict[str, Any]:
    runs = collect(runs_dir)
    res: dict[str, Any] = {"runs_dir": str(runs_dir), "json_only": json_only, "runs": runs, "rules": {},
                           "created": []}
    e007 = {}  # E011's reproduction reference, checked before anything is computed
    for s, rid in E007_RUNS.items():
        d = runs_dir / rid
        if not (d / "status.json").is_file():
            raise ReadoutError(f"E007's run {rid} is missing from {runs_dir}")
        e007[s] = read_run(d, rid)
        if e007[s]["state"] != "completed":
            raise ReadoutError(f"E007's run {rid} is {e007[s]['state']}")
    res["e007"] = e007
    if not json_only:
        import torch
        from threadpoolctl import threadpool_limits

        torch.set_num_threads(threads)
        with threadpool_limits(threads):
            val = load_rows(VAL_ROWS)
            sub = load_rows(training_subset_rows())
            for key, rs in runs.items():
                for s, r in rs.items():
                    if r["state"] != "completed":
                        continue
                    d = Path(r["dir"])
                    res["created"] += [f"{r['run_id']} val@{n}" for n in create_missing_emas(d, r)]
                    r["checkpoint"] = checkpoint_readouts(d, val, sub)

    # E011's own rule
    ctl = runs[CONTROL]
    c_status, c_detail = ready(ctl)
    if c_status:
        res["rules"][CONTROL] = {"verdict": f"{c_status} ({c_detail})"}
    elif any(ctl[s]["ema"][k] is None for s in SEEDS for k in EMAS):
        res["rules"][CONTROL] = {"verdict": "pending (EMA readouts missing: " + ", ".join(
            f"seed {s} {k}" for s in SEEDS for k in EMAS if ctl[s]["ema"][k] is None) + ")"}
    else:
        res["rules"][CONTROL] = e011_rule(ctl, e007)

    # the common rule of every fix arm
    for key in FIX_ARMS:
        a_status, a_detail = ready(runs[key])
        if c_status:
            res["rules"][key] = {"verdict": f"{c_status} (control: {c_detail})"}
        elif a_status:
            res["rules"][key] = {"verdict": f"{a_status} ({a_detail})"}
        else:
            res["rules"][key] = fix_rule([ctl[s]["loss"] for s in SEEDS], [ctl[s]["auc"] for s in SEEDS],
                                         [runs[key][s]["loss"] for s in SEEDS], [runs[key][s]["auc"] for s in SEEDS])
    res["decay_candidate"] = decay_candidate(res["rules"])
    passed = [k for k in FIX_ARMS if res["rules"][k].get("verdict") == "supported"]
    res["largest_drop_supported"] = max(passed, key=lambda k: res["rules"][k]["bce_drop"]) if passed else None

    # secondary, per arm (information only): 3-seed means, and the recalibrated BCE against the control's
    sec: dict[str, Any] = {}
    for key, rs in runs.items():
        done = [rs[s] for s in SEEDS if rs[s]["state"] == "completed"]
        row: dict[str, Any] = {"n": len(done)}
        if done:
            row["peak_auc"] = mean_sd([r["peak_auc"] for r in done])[0]
            row["peak_epochs"] = [r["peak_epoch"] for r in done]
            row["auc_peak_minus_final"] = mean_sd([r["auc_peak_minus_final"] for r in done])[0]
            row["bce_final_minus_peak"] = mean_sd([r["bce_final_minus_peak"] for r in done])[0]
            for k in EMAS:
                vals = [r["ema"][k] for r in done if r["ema"][k] is not None]
                if len(vals) == len(done):
                    row[f"{k}_minus_final_bce"] = mean_sd([v["loss"] - r["loss"] for v, r in zip(vals, done)])[0]
                    row[f"{k}_minus_final_auc"] = mean_sd([v["auc"] - r["auc"] for v, r in zip(vals, done)])[0]
            if all("checkpoint" in r for r in done):
                for k in ("val_bce_isotonic", "gap", "auc_gap", "train_bce"):
                    row[k] = mean_sd([r["checkpoint"][k] for r in done])[0]
        sec[key] = row
    for key in FIX_ARMS:
        a, c = runs[key], ctl
        if all(a[s].get("checkpoint") and c[s].get("checkpoint") for s in SEEDS):
            d = [a[s]["checkpoint"]["val_bce_isotonic"] - c[s]["checkpoint"]["val_bce_isotonic"] for s in SEEDS]
            sec[key]["isotonic_pairs"] = d
            sec[key]["isotonic_diff"] = float(np.mean(d))
            rule = res["rules"][key]
            if "arm_bce_mean" in rule and rule["arm_bce_mean"] < rule["control_bce_mean"]:
                sec[key]["gain_disappears_after_recalibration"] = not float(np.mean(d)) < 0.0
    res["secondary"] = sec
    return res


# ---------------------------------------------------------------- printing
def _f(v, fmt: str = ".5f") -> str:
    return "-" if v is None or (isinstance(v, float) and math.isnan(v)) else format(v, fmt)


def _verdict(v: str) -> str:
    """The verdict word in capitals, its detail as written: "PENDING (seed 3 pending)"."""
    head, _, rest = v.partition(" (")
    return head.upper() + (f" ({rest}" if rest else "")


def report(res: dict[str, Any]) -> None:
    runs, rules = res["runs"], res["rules"]
    print(f"I002 screen readout (E011-E018), runs in {res['runs_dir']}"
          + (" [--json-only: no checkpoint readouts, no files created]" if res["json_only"] else ""))
    print("\n1. Registered values: the final weights, eval/val.json (val BCE `loss` = the issue metric; val AUC)")
    print("| record | arm | seed | run | state | val BCE | val AUC |")
    print("|---|---|---|---|---|---|---|")
    for key, arm in ARMS.items():
        for s in SEEDS:
            r = runs[key][s]
            print(f"| {key} | {arm.label} | {s} | `{r.get('run_id', f'{arm.name}/*-s{s}')}` | {r['state']} | "
                  f"{_f(r.get('loss'))} | {_f(r.get('auc'))} |")

    ctl = runs[CONTROL]
    rule = rules[CONTROL]
    print("\n2. E011's own rule (reproduction of E007 on seeds 1-2; EMAs within 0.003 val BCE of the final weights)")
    for s, e in res["e007"].items():
        print(f"   E007 seed {s}: `{e['run_id']}` val BCE {e['loss']:.5f}, val AUC {e['auc']:.5f}")
    if "reproduction" in rule:
        for s, r in rule["reproduction"].items():
            print(f"   seed {s}: control - E007 val AUC {r['d_auc']:+.5f} (|.| <= {REPRO_AUC_TOL}: {r['auc_ok']}), "
                  f"val BCE {r['d_bce']:+.5f} (|.| <= {REPRO_BCE_TOL}: {r['bce_ok']})")
        for s, e in rule["ema"].items():
            print(f"   seed {s}: EMA - final val BCE " + ", ".join(f"{k} {v:+.5f}" for k, v in e["d_bce"].items())
                  + f" (all |.| <= {EMA_BCE_TOL}: {e['ok']})")
    print(f"   E011 -> {_verdict(rule['verdict'])}")

    print("\n3. Common rule of the fix arms, against the control's 3 seeds")
    if all(ctl[s]["state"] == "completed" for s in SEEDS):
        mb, sb = mean_sd([ctl[s]["loss"] for s in SEEDS])
        ma, sa = mean_sd([ctl[s]["auc"] for s in SEEDS])
        print(f"   control (E011): val BCE {mb:.5f} +- {sb:.5f} (sample SD, ddof 1), threshold: below by more than "
              f"{2 * sb:.5f}; val AUC {ma:.5f} +- {sa:.5f}, floor {ma - sa:.5f}")
    for key in FIX_ARMS:
        r = rules[key]
        head = f"   {key} {ARMS[key].label} ({ARMS[key].name}):"
        if "conditions" not in r:
            print(f"{head} {_verdict(r['verdict'])}")
            continue
        c = r["conditions"]
        print(f"{head} mean val BCE {r['arm_bce_mean']:.5f} vs {r['control_bce_mean']:.5f}, drop {r['bce_drop']:+.5f} "
              f"(> {r['bce_threshold']:.5f}: {c['mean margin']}); arm - control per seed "
              + ", ".join(f"s{s} {d:+.5f}" for s, d in zip(SEEDS, r["bce_pairs"]))
              + f" (all < 0: {c['seed pairs']}); mean val AUC {r['arm_auc_mean']:.5f} vs floor {r['auc_floor']:.5f} "
              f"(>=: {c['AUC guard']}; arm - control {r['auc_diff']:+.5f}, per seed "
              + ", ".join(f"s{s} {d:+.5f}" for s, d in zip(SEEDS, r["auc_pairs"])) + ")"
              + f" -> {r['verdict'].upper()}" + ("" if r["verdict"] != "inconclusive" else
                                                 " (failed: " + ", ".join(k for k, v in c.items() if not v) + ")"))
    print(f"   decay candidate (largest mean val BCE drop among the supported decay arms E012-E014): "
          f"{res['decay_candidate'] or 'none'}")
    print(f"   largest mean val BCE drop among all supported arms (information for the 120-epoch follow-up): "
          f"{res['largest_drop_supported'] or 'none'}")

    print("\n4. Reported alongside, not decisive (per run): peak and decline from metrics.jsonl; EMAs at the stop; "
          "isotonic-recalibrated val BCE and the fixed-weight gap (500k training rows, seed 20261213, eval mode)")
    print("| record | seed | peak val AUC (epoch) | peak - final AUC | final - peak BCE | ema1 BCE / AUC | ema5 BCE / AUC "
          "| val BCE recalibrated | train BCE | gap val - train | AUC gap train - val |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for key in ARMS:
        for s in SEEDS:
            r = runs[key][s]
            if r["state"] != "completed":
                continue
            em = [r["ema"][k] for k in EMAS]
            ck = r.get("checkpoint") or {}
            print(f"| {key} | {s} | {r['peak_auc']:.5f} ({r['peak_epoch']}) | {r['auc_peak_minus_final']:+.5f} | "
                  f"{r['bce_final_minus_peak']:+.5f} | "
                  + " | ".join("missing" if e is None else f"{e['loss']:.5f} / {e['auc']:.5f}" for e in em)
                  + f" | {_f(ck.get('val_bce_isotonic'))} | {_f(ck.get('train_bce'))} | {_f(ck.get('gap'), '+.5f')} | "
                  f"{_f(ck.get('auc_gap'), '+.5f')} |")
    print("   3-seed means per arm (completed seeds only):")
    for key, row in res["secondary"].items():
        if not row["n"]:
            print(f"   {key}: no completed run")
            continue
        line = (f"   {key} (n {row['n']}): peak val AUC {row['peak_auc']:.5f} at epochs {row['peak_epochs']}, peak - "
                f"final AUC {row['auc_peak_minus_final']:+.5f}, final - peak BCE {row['bce_final_minus_peak']:+.5f}")
        for k in EMAS:
            if f"{k}_minus_final_bce" in row:
                line += f"; {k} - final BCE {row[f'{k}_minus_final_bce']:+.5f}, AUC {row[f'{k}_minus_final_auc']:+.5f}"
        if "gap" in row:
            line += (f"; recalibrated val BCE {row['val_bce_isotonic']:.5f}, gap {row['gap']:+.5f}, AUC gap "
                     f"{row['auc_gap']:+.5f}")
        if "isotonic_diff" in row:
            line += (f"; recalibrated BCE arm - control {row['isotonic_diff']:+.5f} (per seed "
                     + ", ".join(f"{d:+.5f}" for d in row["isotonic_pairs"]) + ")")
        if "gain_disappears_after_recalibration" in row:
            line += ("; the BCE gain DISAPPEARS after recalibration: calibration, not a fix (E011)"
                     if row["gain_disappears_after_recalibration"] else "; the BCE gain survives recalibration")
        print(line)
    if res["created"]:
        print("   created (validation only): " + ", ".join(res["created"]))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--json", help="write the numbers to this file")
    ap.add_argument("--json-only", action="store_true",
                    help="read JSON files only: no checkpoint readouts and no evaluation of missing EMA readouts")
    ap.add_argument("--threads", type=int, default=3, help="CPU threads (q007 keeps a performance core)")
    ap.add_argument("--runs-dir", type=Path, default=ROOT / "runs",
                    help="runs directory (default: the project's runs/; the tests point it at fake runs)")
    args = ap.parse_args(argv)
    try:
        res = readout(args.runs_dir.resolve(), json_only=args.json_only, threads=args.threads)
    except ReadoutError as exc:
        print(f"[readout] ERROR: {exc}")
        return 2
    report(res)
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

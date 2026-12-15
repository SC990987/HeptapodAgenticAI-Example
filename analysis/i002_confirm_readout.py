"""I002 confirmation (E019-E021, queue q010): the pre-registered readout. Written on 2026-12-14, before any run of
q010 existed, and checked on fake run directories (tests/test_i002_confirm_readout.py).

    python analysis/i002_confirm_readout.py [--json OUT] [--threads 3]   # everything, on the CPU
    python analysis/i002_confirm_readout.py --json-only                  # run files only: no torch, no data

It computes what the three records register (memory/experiments/E019-weight-decay-2e-2-at-120-epochs-the-regi.md,
E020-weight-decay-4e-2-against-2e-2-for-the-l.md and E021-symmetry-copies-on-top-of-weight-decay-2.md), quoted:

E019: "Decision rule (removal or delay), read from each run's per-epoch 'eval' records in `metrics.jsonl` (epochs
  1-120) and its final weights (`eval/val.json`, epoch 120), the peak being the first epoch with the highest val AUC,
  as in the screen readout:
  - supported (removal) if in all 3 seeds the final-weights val BCE is within 0.002 of the run's lowest per-epoch val
    BCE and the final-weights val AUC within 0.0005 of the run's peak val AUC;
  - refuted (delay) if the 3-seed mean of the final-weights val BCE minus the run's lowest val BCE exceeds 0.005, or
    the 3-seed mean of the peak val AUC minus the final-weights val AUC exceeds 0.001;
  - inconclusive otherwise.
  A run whose final weights give one score for every validation row (val AUC 0.5000) gives its arm no verdict (rigor
  review of the screen, 2026-12-14)."
E020: "Decision rule: the screen's common rule (E011) with E014 as the comparator, on the same seeds. E014's values
  come from its `eval/val.json` (I002 screen readout of 2026-12-14): val BCE 0.42623 ± 0.00081, val AUC 0.88374 ±
  0.00038 (sample SD, ddof 1). Supported if the 3-seed mean final-weights val BCE is below E014's by more than twice
  E014's val BCE seed SD (below 0.42461), lower than E014's in all 3 seed pairs, and the mean val AUC is no lower than
  E014's mean minus one E014 val AUC seed SD (0.88336); refuted if the mean val BCE is not below E014's; inconclusive
  otherwise. A run whose final weights give one score for every validation row (val AUC 0.5000) gives its arm no
  verdict. Choice of the final configuration: as E019."
E021: "Decision rule: as E020, with E014 as the comparator on the same seeds. Choice of the final configuration: as
  E019."
E019: "Choice of the final configuration (I002 step 5), common to E019, E020 and E021 and fixed before their runs:
  among E014, E019, E020 and E021, leaving out arms with no verdict, the arm with the lowest 3-seed mean final-weights
  val BCE whose mean val AUC is no lower than E014's mean minus one E014 val AUC seed SD (0.88336). An arm within twice
  E014's val BCE seed SD (0.00162) of the lowest is tied with it, and a tie goes to the cheaper arm (40 epochs before
  120, one switch before two); a tie between E014 and E020, which cost the same, goes to E014, the comparator. The
  final model trains that configuration with fresh seeds."
All three: no test evaluation.

Where the words leave room, they are read as follows (decided with this script, before any run of q010):
  - "Within" includes its bound, as in the screen readout; "exceeds", "by more than" and "lower than" exclude theirs.
    The rules use unrounded values; the numbers in parentheses in the records are those values rounded.
  - E014's values are read from its three runs (runs/i002-wd2e-2/87a97516e5-s1..s3, eval/val.json at epoch 40), and
    the readout stops with an error unless, to 5 decimals, they are the values the records state: val BCE mean and
    sample SD 0.42623 and 0.00081, val AUC mean and SD 0.88374 and 0.00038, and the derived BCE threshold 0.42461,
    AUC floor 0.88336 and tie band 0.00162.
  - "One score for every validation row": the final weights' stored scores (eval/val_scores.npz, 500,000 rows) take a
    single value. Such a run must have val AUC 0.5 in eval/val.json, and a run whose val AUC rounds to 0.5000 must
    give one score: if the two descriptions disagree, the readout stops with an error, for a human to decide.
  - As in the screen readout, a failed or diverged run also gives its arm no verdict, and a seed without a completed
    run leaves its arm pending.
  - E019, per run: the final-weights val BCE minus the lowest val BCE among its 'eval' records (epochs 1-120, the
    epoch-120 record included), and the peak val AUC minus the final-weights val AUC; final-weights values from
    eval/val.json, which must equal the epoch-120 record.
  - The final choice waits until no arm is pending. Only arms with no verdict are left out: an arm refuted or
    inconclusive under its own rule stays a candidate, as the choice rule is worded. Among the candidates whose mean
    val AUC reaches the floor, every arm whose mean val BCE is within the band of the lowest (bound included) is
    tied with it. Cost is ordered by epochs, then by switches on top of the screen's control: E014 and E020 (40, 1),
    E021 (40, 2), E019 (120, 1). Tied arms of equal cost (E014 and E020): E014, as the rule states (worded on 2026-12-14,
    before any run of q010, after this script first read the tie by the lower mean val BCE).

Reported alongside, not decisive, as in the screen readout (analysis/i002_screen_readout.py, whose functions this
script reuses at each arm's own length): per run, the peak val AUC and its epoch, the lowest val BCE and its epoch, the
change from the peak to the final weights, the EMA readouts at the stop (eval/val@ema1.json, val@ema5.json), the
isotonic-recalibrated val BCE and the fixed-weight gap (500,000 training rows drawn with numpy's
default_rng(20261213), network in eval mode); E019's curve every 20 epochs; per arm, the recalibrated val BCE against
E014's, seed by seed, with the screen's flag for a BCE gain that disappears after recalibration. The JSON output
(--json) also holds every run's per-epoch curve.

Runs are located by experiment name and seed, runs/<experiment.name>/*-s<seed>. Exactly one run directory per seed is
required, with the config hash of queue/q010-i002-confirm.yaml (E014's: queue/q008-i002-screen.yaml); the readout
stops with an error otherwise. Every completed run is checked, and the readout stops with an error if a check fails:
the screen readout's checks at the arm's length (eval/val.json is the final checkpoint at epoch 40, 120 for E019, on
the 500,000 validation rows and equals the last 'eval' record of metrics.jsonl; the EMA files are from that epoch;
config.yaml has the paper split, all 28 features, no row limit and select final), one 'eval' record for every epoch
from 1 to the last, the arm's settings in config.yaml (length, weight decay, symmetry switch, learning rate, batch
size, dropout, EMAs), and the stored validation scores.

CPU only (queue q007 trains on the GPU), with the thread count limited. Checkpoints are only read; the only files it
can write into run directories are missing EMA readouts, through higgs.evaluate on the validation split. The test
split is never read.
"""
from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _screen_readout():
    """analysis/i002_screen_readout.py, whose functions this readout reuses (one module object per process)."""
    name = "i002_screen_readout"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().with_name(f"{name}.py"))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod  # its dataclass looks the module up while the class is built
        spec.loader.exec_module(mod)
    return sys.modules[name]


screen = _screen_readout()
ReadoutError = screen.ReadoutError

SEEDS = screen.SEEDS  # (1, 2, 3), paired by seed with E014's
N_VAL = screen.N_VAL
EMAS = screen.EMAS  # ema1, ema5: train.ema_windows_epochs [1, 5] of configs/modern/i002_control.yaml
STOP_STATES = screen.STOP_STATES  # failed, diverged
SEED_BCE_TOL, SEED_AUC_TOL = 0.002, 0.0005  # E019 supported: every seed within these (bounds included)
MEAN_BCE_LIMIT, MEAN_AUC_LIMIT = 0.005, 0.001  # E019 refuted: a 3-seed mean exceeds one of these
STATED = {  # E014's values as the records state them (E020, Decision rule; E019, Choice of the final configuration)
    "val BCE mean": "0.42623", "val BCE SD": "0.00081", "val AUC mean": "0.88374", "val AUC SD": "0.00038",
    "val BCE threshold (mean - 2 SD)": "0.42461", "val AUC floor (mean - SD)": "0.88336",
    "tie band (2 val BCE SD)": "0.00162"}
CURVE_EPOCHS = (20, 40, 60, 80, 100, 120)  # E019's curve as printed


@dataclass(frozen=True)
class Arm:
    key: str  # E014, E019, E020, E021
    label: str
    name: str  # experiment.name: runs/<name>/<hash>-s<seed>
    hash: str  # config hash of the queued config (queue q010; E014: q008)
    record: str
    epochs: int  # train.max_epochs = train.early_stopping.min_epochs: the final weights are this epoch's
    switches: int  # switches on top of the screen's control (weight decay, symmetry copies): the tie rule's cost
    weight_decay: float
    symmetry: bool


ARMS = {a.key: a for a in (
    Arm("E014", "weight decay 2e-2, 40 epochs (comparator, q008)", "i002-wd2e-2", "87a97516e5",
        "E014-weight-decay-2e-2-against-1e-4-for-the-l", 40, 1, 2.0e-2, False),
    Arm("E019", "weight decay 2e-2, 120 epochs", "i002-wd2e-2-120ep", "e436bf34ef",
        "E019-weight-decay-2e-2-at-120-epochs-the-regi", 120, 1, 2.0e-2, False),
    Arm("E020", "weight decay 4e-2, 40 epochs", "i002-wd4e-2", "c7116377e7",
        "E020-weight-decay-4e-2-against-2e-2-for-the-l", 40, 1, 4.0e-2, False),
    Arm("E021", "weight decay 2e-2 + symmetry copies, 40 epochs", "i002-wd2e-2-symmetry", "5d777b19e9",
        "E021-symmetry-copies-on-top-of-weight-decay-2", 40, 2, 2.0e-2, True),
)}
COMPARATOR = "E014"
NEW_ARMS = ("E019", "E020", "E021")
CHOICE_ARMS = ("E014", "E019", "E020", "E021")


def expected_config(arm: Arm) -> dict[str, Any]:
    """The values config.yaml must hold (dotted keys; None: absent)."""
    return {"data.protocol": "paper", "data.features": "all", "data.train_limit": None, "data.val_limit": None,
            "train.max_epochs": arm.epochs, "train.early_stopping.min_epochs": arm.epochs, "train.select": "final",
            "train.batch_size": 1024, "train.ema_windows_epochs": [1, 5], "optim.name": "adamw", "optim.lr": 4.0e-3,
            "optim.weight_decay": arm.weight_decay, "model.dropout": 0.0,
            "train.augment.symmetry": True if arm.symmetry else None, "train.augment.cutout": None}


# ---------------------------------------------------------------- rules (pure functions)
def removal_rule(final_bce, lowest_bce, final_auc, peak_auc) -> dict[str, Any]:
    """E019's rule on per-seed values ordered by seed: the final weights' val BCE and AUC, each run's lowest val BCE
    and peak val AUC."""
    fb, lb, fa, pa = (np.asarray(v, dtype=np.float64) for v in (final_bce, lowest_bce, final_auc, peak_auc))
    if not len(fb) == len(lb) == len(fa) == len(pa) == len(SEEDS):
        raise ValueError("the rule needs one value per seed")
    d_bce, d_auc = fb - lb, pa - fa  # >= 0: the lowest and the peak include the final epoch
    bce_ok, auc_ok = bool(np.all(d_bce <= SEED_BCE_TOL)), bool(np.all(d_auc <= SEED_AUC_TOL))
    m_bce, m_auc = float(d_bce.mean()), float(d_auc.mean())
    bce_over, auc_over = m_bce > MEAN_BCE_LIMIT, m_auc > MEAN_AUC_LIMIT
    if bce_ok and auc_ok:
        verdict = "supported"
    elif bce_over or auc_over:
        verdict = "refuted"
    else:
        verdict = "inconclusive"
    return {"verdict": verdict, "bce_final_minus_lowest": d_bce.tolist(), "auc_peak_minus_final": d_auc.tolist(),
            "mean_bce_final_minus_lowest": m_bce, "mean_auc_peak_minus_final": m_auc,
            "conditions": {"every seed BCE within 0.002": bce_ok, "every seed AUC within 0.0005": auc_ok,
                           "mean BCE difference > 0.005": bce_over, "mean AUC difference > 0.001": auc_over}}


def final_choice(arms: dict[str, dict], floor: float, band: float) -> dict[str, Any]:
    """E019's choice of the final configuration.

    ``arms[key]``: ``status`` ('' when the arm has a verdict, else 'pending (...)' or 'no verdict (...)') and, when it
    has a verdict, ``bce_mean`` and ``auc_mean`` (3-seed means of the final weights)."""
    pending = {k: arms[k]["status"] for k in CHOICE_ARMS if arms[k]["status"].startswith("pending")}
    if pending:
        return {"choice": None, "status": "pending (" + "; ".join(f"{k} {v}" for k, v in pending.items()) + ")"}
    left_out = {k: arms[k]["status"] for k in CHOICE_ARMS if arms[k]["status"]}
    candidates = [k for k in CHOICE_ARMS if not arms[k]["status"]]
    eligible = [k for k in candidates if arms[k]["auc_mean"] >= floor]
    res: dict[str, Any] = {"left_out": left_out, "below_floor": [k for k in candidates if k not in eligible],
                           "eligible": eligible, "floor": floor, "band": band}
    if not eligible:
        return {**res, "choice": None, "status": "no arm reaches the AUC floor"}
    lowest = min(eligible, key=lambda k: arms[k]["bce_mean"])
    tied = [k for k in eligible if arms[k]["bce_mean"] - arms[lowest]["bce_mean"] <= band]
    choice = min(tied, key=lambda k: (ARMS[k].epochs, ARMS[k].switches, k != "E014", arms[k]["bce_mean"]))
    return {**res, "choice": choice, "status": "chosen", "lowest": lowest, "tied": tied,
            "by_tie_rule": choice != lowest}


# ---------------------------------------------------------------- runs
def find_run(runs_dir: Path, arm: Arm, seed: int) -> Path | None:
    """The run directory of (arm, seed): runs/<name>/*-s<seed>, exactly one, the queued configuration."""
    found = sorted(p for p in (runs_dir / arm.name).glob(f"*-s{seed}") if p.is_dir())
    if len(found) > 1:
        raise ReadoutError(f"{arm.key} seed {seed}: {len(found)} run directories, exactly one is required: "
                           + ", ".join(f"{arm.name}/{p.name}" for p in found))
    if not found:
        return None
    if found[0].name != f"{arm.hash}-s{seed}":
        queue = "q008-i002-screen" if arm.key == COMPARATOR else "q010-i002-confirm"
        raise ReadoutError(f"{arm.key} seed {seed}: run {arm.name}/{found[0].name} is not the queued configuration "
                           f"({arm.name}/{arm.hash}-s{seed}, queue/{queue}.yaml)")
    return found[0]


def _span(epochs: list[int]) -> str:
    return "none" if not epochs else f"{len(epochs)} records, epochs {epochs[0]}-{epochs[-1]}"


def read_run(d: Path, arm: Arm) -> dict[str, Any]:
    """The screen readout's values and checks at the arm's length, plus this readout's checks and E019's values."""
    from labmind.config import get_path, load_yaml

    run_id = f"{arm.name}/{d.name}"
    out = screen.read_run(d, run_id, epochs=arm.epochs)
    if out["state"] != "completed":
        return out
    cfg = load_yaml(d / "config.yaml") or {}
    problems = [f"config.yaml {k} is {get_path(cfg, k)!r}, not {v!r}" for k, v in expected_config(arm).items()
                if get_path(cfg, k) != v]
    evals = screen._val_evals(d)
    epochs = [int(r["epoch"]) for r in evals]
    if epochs != list(range(1, arm.epochs + 1)):
        problems.append(f"metrics.jsonl has {_span(epochs)}, not one 'eval' record for each epoch 1-{arm.epochs}")
    constant = None
    p = d / "eval" / "val_scores.npz"
    if not p.is_file():
        problems.append("eval/val_scores.npz is missing")
    else:
        with np.load(p) as z:
            s = np.asarray(z["score"])
        if s.shape != (N_VAL,):
            problems.append(f"eval/val_scores.npz holds {s.shape} scores, not ({N_VAL},)")
        else:
            constant = bool(s.min() == s.max())
            if constant and out["auc"] != 0.5:
                problems.append(f"one score for every validation row, but val AUC {out['auc']!r} in eval/val.json")
            if not constant and format(out["auc"], ".4f") == "0.5000":
                problems.append(f"val AUC {out['auc']!r} rounds to 0.5000, but the scores are not one value: the two "
                                "descriptions of a constant output in the records disagree")
    if problems:
        raise ReadoutError(f"{run_id}: " + "; ".join(problems))
    loss = np.array([r["loss"] for r in evals], dtype=np.float64)
    auc = np.array([r["auc"] for r in evals], dtype=np.float64)
    lo = int(loss.argmin())
    out.update(constant=constant, lowest_loss=float(loss[lo]), lowest_epoch=epochs[lo],
               bce_final_minus_lowest=out["loss"] - float(loss[lo]),
               auc_peak_minus_final_weights=out["peak_auc"] - out["auc"],
               curve={"epoch": epochs, "loss": loss.tolist(), "auc": auc.tolist()})
    return out


def collect(runs_dir: Path) -> dict[str, dict[int, dict]]:
    """Per arm and seed: the run's values, or {"state": "pending"} when it has no run directory."""
    runs: dict[str, dict[int, dict]] = {}
    for key, arm in ARMS.items():
        runs[key] = {}
        for s in SEEDS:
            d = find_run(runs_dir, arm, s)
            runs[key][s] = {"state": "pending"} if d is None else read_run(d, arm)
    return runs


def arm_status(rs: dict[int, dict]) -> str:
    """'' when every seed completed with more than one score; else 'no verdict (...)' or 'pending (...)'."""
    stopped = [f"seed {s} {r['state']}" for s, r in rs.items() if r["state"] in STOP_STATES]
    constant = [f"seed {s} gives one score for every validation row" for s, r in rs.items() if r.get("constant")]
    if stopped or constant:
        return "no verdict (" + ", ".join(stopped + constant) + ")"
    waiting = [f"seed {s} {r['state']}" for s, r in rs.items() if r["state"] != "completed"]
    return "pending (" + ", ".join(waiting) + ")" if waiting else ""


def comparator(rs: dict[int, dict]) -> dict[str, Any]:
    """E014's per-seed values and their statistics, checked against the values the records state."""
    bad = [f"seed {s} {r['state']}" for s, r in rs.items() if r["state"] != "completed" or r.get("constant")]
    if bad:
        raise ReadoutError("E014's runs (the comparator) must be completed with more than one score: " + ", ".join(bad))
    bce, auc = [rs[s]["loss"] for s in SEEDS], [rs[s]["auc"] for s in SEEDS]
    bm, bs = screen.mean_sd(bce)
    am, asd = screen.mean_sd(auc)
    values = {"val BCE mean": bm, "val BCE SD": bs, "val AUC mean": am, "val AUC SD": asd,
              "val BCE threshold (mean - 2 SD)": bm - 2.0 * bs, "val AUC floor (mean - SD)": am - asd,
              "tie band (2 val BCE SD)": 2.0 * bs}
    differ = [f"{k} {format(v, '.5f')} (records: {STATED[k]})" for k, v in values.items()
              if format(v, ".5f") != STATED[k]]
    if differ:
        raise ReadoutError("E014's values differ from those the records state: " + "; ".join(differ))
    return {"bce": bce, "auc": auc, "bce_mean": bm, "bce_sd": bs, "auc_mean": am, "auc_sd": asd,
            "threshold": bm - 2.0 * bs, "floor": am - asd, "band": 2.0 * bs}


def create_missing_emas(d: Path, run: dict, epochs: int) -> list[str]:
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
        run["ema"] = screen.read_run(d, run["run_id"], epochs=epochs)["ema"]
    return made


# ---------------------------------------------------------------- the readout
def _mean(values) -> float:
    return float(np.mean(np.asarray(values, dtype=np.float64)))


def secondary(runs: dict[str, dict[int, dict]]) -> dict[str, Any]:
    """3-seed means of the items reported alongside (completed seeds only), and each arm's recalibrated val BCE
    against E014's, seed by seed."""
    sec: dict[str, Any] = {}
    for key, rs in runs.items():
        done = [rs[s] for s in SEEDS if rs[s]["state"] == "completed"]
        row: dict[str, Any] = {"n": len(done)}
        if done:
            row["peak_auc"] = _mean([r["peak_auc"] for r in done])
            row["peak_epochs"] = [r["peak_epoch"] for r in done]
            row["lowest_epochs"] = [r["lowest_epoch"] for r in done]
            for k in ("auc_peak_minus_final", "bce_final_minus_peak", "bce_final_minus_lowest"):
                row[k] = _mean([r[k] for r in done])
            for k in EMAS:
                if all(r["ema"][k] is not None for r in done):
                    row[f"{k}_minus_final_bce"] = _mean([r["ema"][k]["loss"] - r["loss"] for r in done])
                    row[f"{k}_minus_final_auc"] = _mean([r["ema"][k]["auc"] - r["auc"] for r in done])
            if all("checkpoint" in r for r in done):
                for k in ("val_bce_isotonic", "gap", "auc_gap", "train_bce"):
                    row[k] = _mean([r["checkpoint"][k] for r in done])
        sec[key] = row
    c = runs[COMPARATOR]
    for key in NEW_ARMS:
        a = runs[key]
        if all(a[s].get("checkpoint") and c[s].get("checkpoint") for s in SEEDS):
            d = [a[s]["checkpoint"]["val_bce_isotonic"] - c[s]["checkpoint"]["val_bce_isotonic"] for s in SEEDS]
            sec[key]["isotonic_pairs"] = d
            sec[key]["isotonic_diff"] = _mean(d)
            if _mean([a[s]["loss"] for s in SEEDS]) < _mean([c[s]["loss"] for s in SEEDS]):
                sec[key]["gain_disappears_after_recalibration"] = not _mean(d) < 0.0
    return sec


def readout(runs_dir: Path = ROOT / "runs", json_only: bool = False, threads: int = 3) -> dict[str, Any]:
    runs = collect(runs_dir)
    res: dict[str, Any] = {"runs_dir": str(runs_dir), "json_only": json_only, "runs": runs, "rules": {},
                           "created": []}
    cmp_ = comparator(runs[COMPARATOR])  # checked before anything is computed
    res["comparator"] = cmp_
    if not json_only:
        import torch
        from threadpoolctl import threadpool_limits

        before = torch.get_num_threads()
        torch.set_num_threads(threads)
        try:
            with threadpool_limits(threads):
                val = screen.load_rows(screen.VAL_ROWS)
                sub = screen.load_rows(screen.training_subset_rows())
                for key, rs in runs.items():
                    for r in rs.values():
                        if r["state"] != "completed":
                            continue
                        d = Path(r["dir"])
                        res["created"] += [f"{r['run_id']} val@{n}"
                                           for n in create_missing_emas(d, r, ARMS[key].epochs)]
                        r["checkpoint"] = screen.checkpoint_readouts(d, val, sub)
        finally:
            torch.set_num_threads(before)

    status = {k: arm_status(runs[k]) for k in ARMS}
    res["status"] = status
    e019 = runs["E019"]
    res["rules"]["E019"] = {"verdict": status["E019"]} if status["E019"] else removal_rule(
        [e019[s]["loss"] for s in SEEDS], [e019[s]["lowest_loss"] for s in SEEDS], [e019[s]["auc"] for s in SEEDS],
        [e019[s]["peak_auc"] for s in SEEDS])
    for key in ("E020", "E021"):
        res["rules"][key] = {"verdict": status[key]} if status[key] else screen.fix_rule(
            cmp_["bce"], cmp_["auc"], [runs[key][s]["loss"] for s in SEEDS], [runs[key][s]["auc"] for s in SEEDS])

    arms: dict[str, dict] = {}
    for key in CHOICE_ARMS:
        arms[key] = {"status": status[key]}
        if not status[key]:
            arms[key].update(bce_mean=_mean([runs[key][s]["loss"] for s in SEEDS]),
                             auc_mean=_mean([runs[key][s]["auc"] for s in SEEDS]))
    res["choice_inputs"] = arms
    res["final_choice"] = final_choice(arms, cmp_["floor"], cmp_["band"])
    res["secondary"] = secondary(runs)
    return res


# ---------------------------------------------------------------- printing
_f = screen._f
_verdict = screen._verdict


def report(res: dict[str, Any]) -> None:
    runs, rules, cmp_ = res["runs"], res["rules"], res["comparator"]
    print(f"I002 confirmation readout (E019-E021 against E014), runs in {res['runs_dir']}"
          + (" [--json-only: no checkpoint readouts, no files created]" if res["json_only"] else ""))
    print("\n1. Registered values: the final weights, eval/val.json (val BCE `loss` = the issue metric; val AUC)")
    print("| record | arm | seed | run | state | val BCE | val AUC | one score for every row |")
    print("|---|---|---|---|---|---|---|---|")
    for key, arm in ARMS.items():
        for s in SEEDS:
            r = runs[key][s]
            one = "-" if r.get("constant") is None else ("YES" if r["constant"] else "no")
            print(f"| {key} | {arm.label} | {s} | `{r.get('run_id', f'{arm.name}/{arm.hash}-s{s}')}` | {r['state']} | "
                  f"{_f(r.get('loss'))} | {_f(r.get('auc'))} | {one} |")

    print("\n2. The comparator, E014 (3 seeds; sample SD, ddof 1), as the records state it")
    print(f"   val BCE {cmp_['bce_mean']:.5f} +- {cmp_['bce_sd']:.5f}, val AUC {cmp_['auc_mean']:.5f} +- "
          f"{cmp_['auc_sd']:.5f}; E020/E021 threshold: mean val BCE below {cmp_['threshold']:.5f}; AUC floor "
          f"{cmp_['floor']:.5f}; tie band of the final choice {cmp_['band']:.5f} (all equal to the stated values)")

    print("\n3. E019 (120 epochs), removal or delay: final weights against each run's lowest val BCE and peak val AUC "
          "(metrics.jsonl, epochs 1-120)")
    r = rules["E019"]
    if "conditions" in r:
        for i, s in enumerate(SEEDS):
            x = runs["E019"][s]
            print(f"   seed {s}: final val BCE {x['loss']:.5f}, lowest {x['lowest_loss']:.5f} "
                  f"(epoch {x['lowest_epoch']}), final - lowest {r['bce_final_minus_lowest'][i]:+.5f} "
                  f"(<= {SEED_BCE_TOL}: {r['bce_final_minus_lowest'][i] <= SEED_BCE_TOL}); peak val AUC "
                  f"{x['peak_auc']:.5f} (epoch "
                  f"{x['peak_epoch']}), final {x['auc']:.5f}, peak - final {r['auc_peak_minus_final'][i]:+.5f} (<= "
                  f"{SEED_AUC_TOL}: {r['auc_peak_minus_final'][i] <= SEED_AUC_TOL})")
        c = r["conditions"]
        print(f"   3-seed means: final - lowest val BCE {r['mean_bce_final_minus_lowest']:+.5f} (> {MEAN_BCE_LIMIT}: "
              f"{c['mean BCE difference > 0.005']}), peak - final val AUC {r['mean_auc_peak_minus_final']:+.5f} (> "
              f"{MEAN_AUC_LIMIT}: {c['mean AUC difference > 0.001']})")
    print(f"   E019 -> {_verdict(r['verdict'])}"
          + {"supported": " (removal)", "refuted": " (delay)"}.get(r["verdict"], ""))

    print("\n4. E020 and E021: the screen's common rule against E014's 3 seeds, paired by seed")
    for key in ("E020", "E021"):
        r = rules[key]
        head = f"   {key} {ARMS[key].label} ({ARMS[key].name}):"
        if "conditions" not in r:
            print(f"{head} {_verdict(r['verdict'])}")
            continue
        c = r["conditions"]
        print(f"{head} mean val BCE {r['arm_bce_mean']:.5f} vs {r['control_bce_mean']:.5f}, drop {r['bce_drop']:+.5f} "
              f"(> {r['bce_threshold']:.5f}: {c['mean margin']}); arm - E014 per seed "
              + ", ".join(f"s{s} {d:+.5f}" for s, d in zip(SEEDS, r["bce_pairs"]))
              + f" (all < 0: {c['seed pairs']}); mean val AUC {r['arm_auc_mean']:.5f} vs floor {r['auc_floor']:.5f} "
              f"(>=: {c['AUC guard']}; arm - E014 {r['auc_diff']:+.5f}, per seed "
              + ", ".join(f"s{s} {d:+.5f}" for s, d in zip(SEEDS, r["auc_pairs"])) + ")"
              + f" -> {r['verdict'].upper()}" + ("" if r["verdict"] != "inconclusive" else
                                                 " (failed: " + ", ".join(k for k, v in c.items() if not v) + ")"))

    print("\n5. Choice of the final configuration (E019; E020 and E021: as E019)")
    ch, arms = res["final_choice"], res["choice_inputs"]
    print("| record | arm | cost (epochs, switches) | status | mean val BCE | mean val AUC | AUC >= floor | tied |")
    print("|---|---|---|---|---|---|---|---|")
    for key in CHOICE_ARMS:
        a = arms[key]
        st = a["status"] or ("verdict: " + (rules[key]["verdict"] if key in rules else "supported (q008)"))
        ok = "-" if a["status"] else str(a["auc_mean"] >= cmp_["floor"])
        tied = "-" if "tied" not in ch or a["status"] else ("yes" if key in ch["tied"] else "no")
        print(f"| {key} | {ARMS[key].label} | ({ARMS[key].epochs}, {ARMS[key].switches}) | {st} | "
              f"{_f(a.get('bce_mean'))} | {_f(a.get('auc_mean'))} | {ok} | {tied} |")
    if ch["choice"] is None:
        print(f"   final configuration -> {_verdict(ch['status'])}")
    else:
        why = (f"tied with the lowest ({ch['lowest']}) within {ch['band']:.5f} and the cheapest of "
               + ", ".join(ch["tied"])) if ch["by_tie_rule"] else (
            "the lowest mean val BCE" + (f"; tied with it, none cheaper: {', '.join(ch['tied'])}"
                                         if len(ch["tied"]) > 1 else ""))
        print(f"   final configuration -> {ch['choice']} ({ARMS[ch['choice']].name}): {why}. The final model trains "
              f"it with fresh seeds.")
        if ch["left_out"]:
            print("   left out (no verdict): " + "; ".join(f"{k} {v}" for k, v in ch["left_out"].items()))
        if ch["below_floor"]:
            print(f"   below the AUC floor {ch['floor']:.5f}: " + ", ".join(ch["below_floor"]))

    print("\n6. Reported alongside, not decisive (per run): peak and lowest from metrics.jsonl; EMAs at the stop; "
          "isotonic-recalibrated val BCE and the fixed-weight gap (500k training rows, seed 20261213, eval mode)")
    print("| record | seed | peak val AUC (epoch) | peak - final AUC | lowest val BCE (epoch) | final - lowest BCE "
          "| ema1 BCE / AUC | ema5 BCE / AUC | val BCE recalibrated | train BCE | gap val - train "
          "| AUC gap train - val |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for key in ARMS:
        for s in SEEDS:
            r = runs[key][s]
            if r["state"] != "completed":
                continue
            ck = r.get("checkpoint") or {}
            print(f"| {key} | {s} | {r['peak_auc']:.5f} ({r['peak_epoch']}) | "
                  f"{r['auc_peak_minus_final_weights']:+.5f} | "
                  f"{r['lowest_loss']:.5f} ({r['lowest_epoch']}) | {r['bce_final_minus_lowest']:+.5f} | "
                  + " | ".join("missing" if r["ema"][k] is None else
                               f"{r['ema'][k]['loss']:.5f} / {r['ema'][k]['auc']:.5f}" for k in EMAS)
                  + f" | {_f(ck.get('val_bce_isotonic'))} | {_f(ck.get('train_bce'))} | {_f(ck.get('gap'), '+.5f')} | "
                  f"{_f(ck.get('auc_gap'), '+.5f')} |")
    print("   E019's curve (val AUC / val BCE at epochs " + ", ".join(map(str, CURVE_EPOCHS)) + "):")
    for s in SEEDS:
        r = runs["E019"][s]
        if r["state"] == "completed":
            cv = dict(zip(r["curve"]["epoch"], zip(r["curve"]["auc"], r["curve"]["loss"])))
            print(f"   seed {s}: "
                  + ", ".join(f"e{e} {cv[e][0]:.5f} / {cv[e][1]:.5f}" for e in CURVE_EPOCHS if e in cv))
    print("   3-seed means per arm (completed seeds only):")
    for key, row in res["secondary"].items():
        if not row["n"]:
            print(f"   {key}: no completed run")
            continue
        line = (f"   {key} (n {row['n']}): peak val AUC {row['peak_auc']:.5f} at epochs {row['peak_epochs']}, peak - "
                f"final AUC {row['auc_peak_minus_final']:+.5f}, lowest val BCE at epochs {row['lowest_epochs']}, "
                f"final - lowest BCE {row['bce_final_minus_lowest']:+.5f}")
        for k in EMAS:
            if f"{k}_minus_final_bce" in row:
                line += f"; {k} - final BCE {row[f'{k}_minus_final_bce']:+.5f}, AUC {row[f'{k}_minus_final_auc']:+.5f}"
        if "gap" in row:
            line += (f"; recalibrated val BCE {row['val_bce_isotonic']:.5f}, gap {row['gap']:+.5f}, AUC gap "
                     f"{row['auc_gap']:+.5f}")
        if "isotonic_diff" in row:
            line += (f"; recalibrated BCE arm - E014 {row['isotonic_diff']:+.5f} (per seed "
                     + ", ".join(f"{d:+.5f}" for d in row["isotonic_pairs"]) + ")")
        if "gain_disappears_after_recalibration" in row:
            line += ("; the BCE gain over E014 DISAPPEARS after recalibration: calibration, not a fix (E011)"
                     if row["gain_disappears_after_recalibration"] else "; the BCE gain over E014 survives "
                                                                         "recalibration")
        print(line)
    if res["created"]:
        print("   created (validation only): " + ", ".join(res["created"]))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--json", help="write the numbers to this file")
    ap.add_argument("--json-only", action="store_true",
                    help="read the run files only (JSON and stored scores): no checkpoint readouts and no evaluation "
                         "of missing EMA readouts")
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

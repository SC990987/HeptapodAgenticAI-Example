"""On MPS: I007's readouts and the second kept EMA leave training bit-identical, and data.drop_val_twins trains as a
file without the dropped rows would (I007's screen, E042-E044, Setup).

Run by hand right before queue q017, on the machine that trains it; q017 does not start otherwise:

    HIGGS_MPS_CHECK=1 .venv.nosync/bin/python -m pytest -q -rs tests/test_i007_readouts_mps.py

Five short runs through the control's training code path (E042: a SiLU MLP with BatchNorm before each activation,
AdamW with weight decay 2e-2 on the weight matrices, a cosine schedule with one warm-up epoch, weight EMAs of 1 and 5
epochs read at every epoch on re-estimated BatchNorm statistics and kept at their bests) on tiny synthetic data with
planted byte-identical rows across the splits (tests/conftest.py twin_rows: 40 validation rows with a training twin,
41 training rows with a validation twin), on MPS: A and B without I007's keys (E035's settings), C with
runtime.twin_readouts and runtime.ema_keep_best_nodup (E042's), D as C with data.drop_val_twins (E043's), and E without
I007's keys on a copy of the data file without D's dropped rows. It passes if

* A and B are bit-identical, so that MPS is deterministic here (if not, the check cannot be exact and says so);
* A and C are bit-identical but for the readouts themselves: the model, optimizer, EMA and generator states in
  checkpoints/last.pt and the training state beside them, every other checkpoint (ema<k>_best.pt but its
  val_auc_nodup), every training-loss line and validation record, every eval file and summary.json; C adds only the
  readouts, the index and ema<k>_best_nodup.pt;
* C's readouts are those of its own scores, at every epoch and for every EMA, and C keeps both EMAs at their best
  auc_<ema>_nodup;
* D runs on MPS, drops the 41 rows (36 steps per epoch instead of 37) and reads the same validation rows as C;
* D and E are bit-identical in the same sense as A and C: the drop is training on the kept rows, nothing else.

Python's own random state is not compared: training never draws from it and nothing seeds it. About 40-80 s.

Skipped unless MPS is available and HIGGS_MPS_CHECK=1. With HIGGS_MPS_CHECK=1 on a machine without MPS,
test_the_requested_check_can_run fails instead, so that a skipped check cannot let the queue command start q017.
tests/test_twin_readouts.py checks the same on the CPU in every run of the suite, and test_the_check_itself_on_the_cpu
runs this file's comparison on the CPU, with a control that must differ.
"""
import json
import math
import os
import shutil
import textwrap

import numpy as np
import pytest
import torch

from conftest import TWIN_COUNTS, TWIN_RANGES
from labmind.config import load_config
from labmind.metrics import roc_auc
from labmind.tracking.runs import load_run, select_runs
from higgs import train, twins

MPS_CHECK = os.environ.get("HIGGS_MPS_CHECK") == "1"
NAMES = ("ema1", "ema5")
TIMING = ("t", "samples_per_s", "evaluated_at", "session_seconds", "samples_per_second", "active_seconds")
READOUT_KEYS = tuple(f"auc{p}_{s}" for p in ("", *(f"_{n}" for n in NAMES)) for s in twins.READOUTS)
NEW_EVAL = ("auc_nodup", "n_nodup", "twin_index", *(f"auc_{n}_nodup" for n in NAMES))
EPOCHS, ROWS, BATCH = 12, 640, 32
N_TRAIN, N_DROP = 1200, TWIN_COUNTS["train_with_val_twin"]
STEPS, STEPS_DROP = N_TRAIN // BATCH, (N_TRAIN - N_DROP) // BATCH  # 37 and 36 per epoch

# E042's network, optimizer and EMA readouts (configs/modern/i007_control.yaml), scaled down: 3x128 instead of 5x512,
# batch 32 on 1,200 synthetic rows (37 steps per epoch), 12 epochs, an EMA update every 2 steps instead of 16,
# BatchNorm statistics re-estimated on 640 rows (20 batches of 32) instead of 262,144
CONFIG = textwrap.dedent(f"""\
    experiment:
      name: mps-i007-check
    seed: 4
    data:
      root: data/processed
      protocol: ranges
      ranges: {{train: {TWIN_RANGES['train']}, val: {TWIN_RANGES['val']}, test: {TWIN_RANGES['test']}}}
      features: all
    model:
      widths: [128, 128, 128]
      activation: silu
      init: torch
      norm: batch
      dropout: 0.0
      residual: false
    optim:
      name: adamw
      lr: 4.0e-3
      betas: [0.9, 0.999]
      weight_decay: 2.0e-2
      l2_coeff: 0.0
    schedule:
      lr: {{kind: cosine, warmup_epochs: 1, min_lr: 1.0e-5}}
      momentum: {{kind: constant}}
    train:
      batch_size: {BATCH}
      max_epochs: {EPOCHS}
      early_stopping: {{monitor: val_loss, patience: 10, min_rel_improvement: 1.0e-5, min_epochs: {EPOCHS}}}
      select: final
      ema_windows_epochs: [1, 5]
      ema_every_steps: 2
    eval:
      significance: {{n_signal: 100, n_background: 1000, rel_background_uncertainty: 0.05, min_background_mc: 20}}
    runtime: {{device: cpu, log_every_steps: 10, checkpoint_every_minutes: 10, ema_eval_every_epochs: 1,
              ema_keep_best: true, ema_bn_reestimate_rows: {ROWS}}}
    """)
I007 = ["+runtime.twin_readouts=true", "+runtime.ema_keep_best_nodup=true"]
ARMS = {"a": [], "b": [], "c": I007, "d": I007 + ["+data.drop_val_twins=true"]}  # E: run_check


def run(project, device: str, name: str, extra=()) -> object:
    args = ["--config", "configs/mps-i007-check.yaml", f"runtime.device={device}", f"experiment.name={name}", *extra]
    assert train.main(args) == 0, name
    (path,) = select_runs(project / "runs", [name])
    return load_run(path)


def load(rec, name: str) -> dict:
    return torch.load(rec.path / "checkpoints" / f"{name}.pt", map_location="cpu", weights_only=True)


def same(x, y) -> bool:
    """Bit-identical nested content: tensors by dtype, shape and value, everything else by ==."""
    if isinstance(x, torch.Tensor):
        return isinstance(y, torch.Tensor) and x.dtype == y.dtype and x.shape == y.shape and torch.equal(x, y)
    if isinstance(x, dict):
        return isinstance(y, dict) and x.keys() == y.keys() and all(same(x[k], y[k]) for k in x)
    if isinstance(x, (list, tuple)):
        return type(x) is type(y) and len(x) == len(y) and all(same(a, b) for a, b in zip(x, y))
    return x == y


def without(d: dict, *keys) -> dict:
    return {k: v for k, v in d.items() if k not in keys}


def entries_without_nodup(entries: dict) -> dict:
    return {n: None if v is None else without(v, "auc_nodup") for n, v in entries.items()}


def plain_state(state: dict) -> dict:
    """The training state without the throughput log and I007's records (the readouts' rows, the nodup bests and each
    kept EMA's auc_nodup)."""
    out = without(state, "samples_per_s", "twin_readouts", "ema_best_nodup")
    if "ema_best" in out:
        out["ema_best"] = entries_without_nodup(out["ema_best"])
    return out


def plain_summary(summary: dict) -> dict:
    out = without(summary, *TIMING, "twins", "drop_val_twins")
    if "ema" in out:
        ema = without(out["ema"], "best_nodup")
        for key in ("best", "final"):
            if key in ema:
                ema[key] = entries_without_nodup(ema[key])
        out["ema"] = ema
    return out


def same_npz(a, b, stem: str) -> bool:
    x, y = (np.load(r.path / "eval" / f"{stem}.npz") for r in (a, b))
    return x.files == y.files and all(np.array_equal(x[k], y[k]) for k in x.files)


def differences(a, b) -> list[str]:
    """What training decided differently in two runs, by name; [] if nothing. I007's readouts and records, which only
    ``b`` may have (run_check checks them on their own), are left out of the comparison."""
    out = []
    x, y = load(a, "last"), load(b, "last")
    for key in ("model", "optimizer", "ema"):
        if not same(x[key], y[key]):
            out.append(f"last.pt {key}")
    if not same(without(x["rng"], "python"), without(y["rng"], "python")):
        out.append("last.pt generator states")
    if not same(plain_state(x["state"]), plain_state(y["state"])) or x.keys() != y.keys():
        out.append("last.pt training state")
    ckpts = {p.stem for p in (a.path / "checkpoints").glob("*.pt")} - {"last"}
    if ckpts != {p.stem for p in (b.path / "checkpoints").glob("*.pt")} - {"last"} - {f"{n}_best_nodup" for n in NAMES}:
        out.append("the set of checkpoints")
    for name in sorted(ckpts):
        if (b.path / "checkpoints" / f"{name}.pt").is_file() and not same(
                without(load(a, name), "val_auc_nodup"), without(load(b, name), "val_auc_nodup")):
            out.append(f"{name}.pt")
    if [without(m, *TIMING) for m in a.train] != [without(m, *TIMING) for m in b.train] or not a.train:
        out.append("training-loss lines of metrics.jsonl")
    if ([without(e, *TIMING, *READOUT_KEYS) for e in a.evals] != [without(e, *TIMING, *READOUT_KEYS) for e in b.evals]
            or not a.evals):
        out.append("validation records of metrics.jsonl")
    stems = sorted(p.name for p in (a.path / "eval").glob("*"))
    if stems != sorted(p.name for p in (b.path / "eval").glob("*")):
        out.append("the set of eval files")
    for stem in [s for s in stems if (b.path / "eval" / s).is_file()]:
        if stem.endswith(".json"):
            ja, jb = (json.loads((r.path / "eval" / stem).read_text()) for r in (a, b))
            if without(ja, *TIMING, *NEW_EVAL) != without(jb, *TIMING, *NEW_EVAL):
                out.append(f"eval/{stem}")
        elif stem.endswith(".npz") and not same_npz(a, b, stem.removesuffix(".npz")):
            out.append(f"eval/{stem}")
    if plain_summary(a.summary) != plain_summary(b.summary):
        out.append("summary.json")
    return out


def reduced_copy(project) -> list[str]:
    """E's data: the prepared file without the training rows D drops (the index, read from its cache), and the
    overrides that point a run at it."""
    cfg = load_config(project / "configs" / "mps-i007-check.yaml", [])
    index = twins.load_index(cfg["data"])
    src, dst = project / "data" / "processed", project / "data" / "reduced"
    dst.mkdir()
    X, y = np.load(src / "X.npy"), np.load(src / "y.npy")
    keep = np.ones(X.shape[0], dtype=bool)
    keep[:N_TRAIN] = ~index.train_has_val_twin
    np.save(dst / "X.npy", X[keep])
    np.save(dst / "y.npy", y[keep])
    shutil.copy(src / "manifest.json", dst / "manifest.json")
    k = N_TRAIN - N_DROP
    return [f"data.root={dst}", f"data.ranges={{train: [0, {k}], val: [{k}, {k + 400}], test: [{k + 400}, {k + 800}]}}"]


def check_readouts(rec, project) -> None:
    """Every epoch's readouts are finite and those of the run's own scores; both EMAs are kept at their best
    auc_<ema>_nodup; the index is the planted one."""
    assert all(set(READOUT_KEYS) <= e.keys() and all(math.isfinite(e[k]) for k in READOUT_KEYS) for e in rec.evals)
    (event,) = [e for e in rec.events if e.get("event") == "twin_index"]
    assert {k: event[k] for k in TWIN_COUNTS} == TWIN_COUNTS and event["halves_seed"] == twins.HALVES_SEED
    cfg = load_config(project / "configs" / "mps-i007-check.yaml", [])
    index = twins.load_index(cfg["data"])
    last = rec.evals[-1]
    for prefix, stem in (("auc", "val"), *((f"auc_{n}", f"val@{n}") for n in NAMES)):
        z = np.load(rec.path / "eval" / f"{stem}_scores.npz")
        want = index.readouts(z["y"].astype(np.float32), z["score"].astype(np.float64), prefix)
        assert {k: last[k] for k in want} == want, prefix
    best = rec.summary["ema"]["best_nodup"]
    for n in NAMES:
        top = max(rec.evals, key=lambda e: e[f"auc_{n}_nodup"])  # the first maximum
        assert (best[n]["epoch"], best[n]["auc_nodup"]) == (top["epoch"], top[f"auc_{n}_nodup"])
        assert load(rec, f"{n}_best_nodup")["epoch"] == best[n]["epoch"]
        assert rec.summary["ema"]["best"][n]["auc_nodup"] == next(
            e[f"auc_{n}_nodup"] for e in rec.evals if e["epoch"] == rec.summary["ema"]["best"][n]["epoch"])


def run_check(project, device: str) -> dict:
    (project / "configs" / "mps-i007-check.yaml").write_text(CONFIG)
    runs = {k: run(project, device, f"i007-check-{k}", extra) for k, extra in ARMS.items()}
    runs["e"] = run(project, device, "i007-check-e", reduced_copy(project))
    a, b, c, d, e = (runs[k] for k in "abcde")
    assert a.config_hash == b.config_hash == c.config_hash != d.config_hash  # the drop is a data key
    for r in runs.values():  # every epoch has its EMA readouts, and both EMAs are kept on re-estimated statistics
        assert len(r.evals) == EPOCHS and all(f"auc_{n}" in ev for ev in r.evals for n in NAMES)
        assert r.summary["ema"]["bn_reestimate"]["rows"] == ROWS and sorted(r.summary["ema"]["best"]) == list(NAMES)
    # the runs are what they should be: A, B and E without I007's readouts, C and D with them, D on the kept rows
    for r in (a, b, e):
        assert "twins" not in r.summary and not any(set(READOUT_KEYS) & ev.keys() for ev in r.evals)
        assert not any(ev.get("event") in ("twin_index", "drop_val_twins") for ev in r.events)
    for r in (c, d):
        check_readouts(r, project)
    assert [r.summary["steps"] for r in (a, c, d, e)] == [EPOCHS * STEPS] * 2 + [EPOCHS * STEPS_DROP] * 2
    (drop,) = [ev for ev in d.events if ev.get("event") == "drop_val_twins"]
    assert (drop["dropped"], drop["train_rows"], drop["kept"]) == (N_DROP, N_TRAIN, N_TRAIN - N_DROP)
    assert d.summary["twins"]["key"] == c.summary["twins"]["key"]  # the same validation rows read
    return {"runs": runs, "a-b": differences(a, b), "a-c": differences(a, c), "e-d": differences(e, d)}


@pytest.mark.skipif(not (MPS_CHECK and torch.backends.mps.is_available()),
                    reason="the MPS check runs only with HIGGS_MPS_CHECK=1 on a machine with MPS (right before q017)")
def test_readouts_and_the_drop_train_as_they_should_on_mps(twin_project):
    res = run_check(twin_project, "mps")
    assert all(r.summary["device"] == "mps" for r in res["runs"].values())
    if res["a-b"]:
        pytest.fail("A and B, the same configuration, differ on MPS (" + ", ".join(res["a-b"])
                    + "): MPS is not deterministic here, so the check cannot be exact")
    assert not res["a-c"], ("runtime.twin_readouts and runtime.ema_keep_best_nodup (C) change training on MPS: "
                            + ", ".join(res["a-c"]))
    assert not res["e-d"], ("data.drop_val_twins (D) does not train on MPS as the data file without the dropped rows "
                            "(E): " + ", ".join(res["e-d"]))


@pytest.mark.skipif(not MPS_CHECK, reason="HIGGS_MPS_CHECK=1 is not set")
def test_the_requested_check_can_run():
    # the queue command starts q017 only if this file passes (E042-E044, Setup): a requested check must not pass by
    # skipping
    assert torch.backends.mps.is_available(), "HIGGS_MPS_CHECK=1 but MPS is not available: the check cannot run here"


def test_the_check_itself_on_the_cpu(twin_project):
    # the comparison above, on the CPU (where tests/test_twin_readouts.py shows the same), and a control run with
    # another seed, which must differ in everything the comparison reads
    res = run_check(twin_project, "cpu")
    assert res["a-b"] == res["a-c"] == res["e-d"] == []
    other = run(twin_project, "cpu", "i007-check-seed5", ["seed=5"])
    assert {"last.pt model", "last.pt ema", "last.pt optimizer", "last.pt generator states", "last.pt training state",
            "best.pt", "ema1.pt", "ema1_best.pt", "ema5.pt", "ema5_best.pt", "training-loss lines of metrics.jsonl",
            "validation records of metrics.jsonl", "eval/val.json", "eval/val_scores.npz", "eval/val@ema1.json",
            "summary.json"} <= set(differences(res["runs"]["a"], other))

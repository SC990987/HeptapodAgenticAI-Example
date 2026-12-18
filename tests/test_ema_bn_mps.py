"""On MPS: runtime.ema_bn_reestimate_rows leaves training bit-identical, and the kept EMA checkpoints reproduce their
logged readouts (I003's final model E028 and E029, Setup; I005).

Run by hand right before queue q013, on the machine that trains it; q013 does not start otherwise:

    HIGGS_MPS_CHECK=1 .venv.nosync/bin/python -m pytest -q -rs tests/test_ema_bn_mps.py

Four short runs through E028's training code path on tiny synthetic data, on MPS: a SiLU MLP with BatchNorm before each
activation and dropout 0.1 (so that the dropout masks draw from the MPS generator at every step), AdamW with weight decay
on the weight matrices, a cosine schedule with one warm-up epoch, and weight EMAs of 1 and 5 epochs read at every epoch
and kept at their bests (E022's runtime keys). A and B run with the switch off (an explicit null, which a BatchNorm
network with EMAs must state, I005), C with it on (the EMAs' BatchNorm
statistics re-estimated on 640 fixed training rows, 20 batches of 32, before every readout and EMA checkpoint), D with
it on and E023's step-level diagnostics (a window every 5 steps, a probe every 10). It passes if

* A and B are bit-identical, so that MPS is deterministic here (if not, the check cannot be exact and says so);
* A, C and D train bit-identically: the model, optimizer, EMA and generator states in checkpoints/last.pt and the
  training state beside them (but what the switch records), best.pt, every training-loss line, every live-weight
  validation record (loss, AUC, objective, the issue metric), eval/val.json (but its EMA entries) and val_scores.npz;
* C and D are bit-identical in everything else too: every EMA readout, ema<k>.pt and ema<k>_best.pt, every eval file,
  summary.json (but the diagnostics entry);
* C's re-estimated readouts are finite at every epoch and differ from A's (the switch is on), its EMA checkpoints hold
  statistics of 20 batches, and ``python -m higgs.evaluate <C> --split val --checkpoint ema1_best`` on MPS reproduces
  the logged val AUC and BCE of ema1's best readout to 1e-6;
* D's probes record ``gain_off_share`` for each BatchNorm layer, in [0, 1].

Python's own random state is not compared: training never draws from it and nothing seeds it. About 30-60 s.

Skipped unless MPS is available and HIGGS_MPS_CHECK=1. With HIGGS_MPS_CHECK=1 on a machine without MPS,
test_the_requested_check_can_run fails instead, so that a skipped check cannot let the queue command start q013.
tests/test_ema_bn.py checks the same on the CPU in every run of the suite, and test_the_check_itself_on_the_cpu runs this
file's comparison on the CPU, with a control that must differ.
"""
import json
import math
import os
import textwrap

import numpy as np
import pytest
import torch

from labmind.tracking.runs import load_run, select_runs
from higgs import evaluate, train
from higgs.diagnostics import read_records

MPS_CHECK = os.environ.get("HIGGS_MPS_CHECK") == "1"
NAMES = ("ema1", "ema5")
EMA_KEYS = tuple(f"{m}_{n}" for m in ("auc", "loss") for n in NAMES)
TIMING = ("t", "samples_per_s", "evaluated_at", "session_seconds", "samples_per_second", "active_seconds")
LIVE = ("epoch", "step", "split", "auc", "loss", "objective", "lr", "momentum", "auc_fall", "auc_fall_max",
        "auc_fall_max_epoch")
EPOCHS, STEPS_PER_EPOCH, WINDOW, PROBE, ROWS, BATCH = 12, 37, 5, 10, 640, 32
DESCRIBE = {"rows": ROWS, "batch_size": BATCH, "batches": ROWS // BATCH, "seed": 20261216}

# E028's network (BatchNorm before each SiLU) with dropout 0.1 and E022's EMA readouts, scaled down: 3x128 instead of
# 5x512, batch 32 on 1,200 synthetic rows (37 steps per epoch), 12 epochs, an EMA update every 2 steps instead of 16
CONFIG = textwrap.dedent(f"""\
    experiment:
      name: mps-ema-bn-check
    seed: 4
    data:
      root: data/processed
      protocol: ranges
      ranges: {{train: [0, 1200], val: [1200, 1600], test: [1600, 2000]}}
      features: all
    model:
      widths: [128, 128, 128]
      activation: silu
      init: torch
      norm: batch
      dropout: 0.1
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
              ema_keep_best: true, ema_bn_reestimate_rows: null}}
    """)
SWITCH = [f"+runtime.ema_bn_reestimate_rows={ROWS}"]
DIAG = ["+runtime.diagnostics=true", f"+runtime.diag_window_steps={WINDOW}", f"+runtime.diag_probe_every_steps={PROBE}"]
ARMS = {"a": [], "b": [], "c": SWITCH, "d": SWITCH + DIAG}  # only runtime keys differ


def run(project, device: str, name: str, extra=()) -> object:
    args = ["--config", "configs/mps-ema-bn-check.yaml", f"runtime.device={device}", f"experiment.name={name}", *extra]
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


def files(rec) -> set[str]:
    return {str(p.relative_to(rec.path)) for p in rec.path.rglob("*") if p.is_file()}


def same_npz(a, b, stem: str) -> bool:
    x, y = (np.load(r.path / "eval" / f"{stem}.npz") for r in (a, b))
    return x.files == y.files and all(np.array_equal(x[k], y[k]) for k in x.files)


def training_differences(a, b) -> list[str]:
    """What differs in the training of two runs (the switch and the diagnostics may differ), by name; [] if nothing."""
    out = []
    x, y = load(a, "last"), load(b, "last")
    for key in ("model", "optimizer", "ema"):
        if not same(x[key], y[key]):
            out.append(f"last.pt {key}")
    if not same(without(x["rng"], "python"), without(y["rng"], "python")):
        out.append("last.pt generator states")
    skip = ("samples_per_s", "ema_best", "ema_bn_reestimate", "ema_drop")  # ema_drop: I006's readout bookkeeping
    if not same(without(x["state"], *skip), without(y["state"], *skip)):
        out.append("last.pt training state")
    if set(x) - {"diagnostics"} != set(y) - {"diagnostics"}:
        out.append("last.pt contents")
    if not same(load(a, "best"), load(b, "best")):
        out.append("best.pt")
    if [without(m, *TIMING) for m in a.train] != [without(m, *TIMING) for m in b.train] or not a.train:
        out.append("training-loss lines of metrics.jsonl")
    if [{k: e.get(k) for k in LIVE} for e in a.evals] != [{k: e.get(k) for k in LIVE} for e in b.evals] or not a.evals:
        out.append("live-weight validation records of metrics.jsonl")
    ja, jb = (json.loads((r.path / "eval" / "val.json").read_text()) for r in (a, b))
    if without(ja, *TIMING, *EMA_KEYS) != without(jb, *TIMING, *EMA_KEYS):
        out.append("eval/val.json")
    if not same_npz(a, b, "val_scores"):
        out.append("eval/val_scores.npz")
    return out


def all_differences(a, b) -> list[str]:
    """Everything that differs between two runs whose switch settings are equal (the diagnostics may differ)."""
    out = training_differences(a, b)
    x, y = load(a, "last"), load(b, "last")
    if not same(without(x["state"], "samples_per_s"), without(y["state"], "samples_per_s")):
        out.append("last.pt training state (the switch's and the kept EMAs' entries)")
    ckpts = {p.stem for p in (a.path / "checkpoints").glob("*.pt")} - {"last"}
    if ckpts != {p.stem for p in (b.path / "checkpoints").glob("*.pt")} - {"last"}:
        out.append("the set of checkpoints")
    for name in sorted(ckpts - {"best"}):
        if (b.path / "checkpoints" / f"{name}.pt").is_file() and not same(load(a, name), load(b, name)):
            out.append(f"{name}.pt")
    if [without(e, *TIMING) for e in a.evals] != [without(e, *TIMING) for e in b.evals]:
        out.append("validation records of metrics.jsonl (the EMA readouts)")
    stems = sorted(p.name for p in (a.path / "eval").glob("*"))
    if stems != sorted(p.name for p in (b.path / "eval").glob("*")):
        out.append("the set of eval files")
    for stem in [s for s in stems if (b.path / "eval" / s).is_file()]:
        if stem.endswith(".json"):
            ja, jb = (json.loads((r.path / "eval" / stem).read_text()) for r in (a, b))
            if without(ja, *TIMING) != without(jb, *TIMING):
                out.append(f"eval/{stem}")
        elif stem.endswith(".npz") and not same_npz(a, b, stem.removesuffix(".npz")):
            out.append(f"eval/{stem}")
    if without(a.summary, *TIMING, "diagnostics") != without(b.summary, *TIMING, "diagnostics"):
        out.append("summary.json")
    if (files(a) ^ files(b)) - {"diagnostics.jsonl"}:
        out.append("the run directory's files")
    return out


def run_check(project, device: str) -> dict:
    (project / "configs" / "mps-ema-bn-check.yaml").write_text(CONFIG)
    runs = {k: run(project, device, f"ema-bn-check-{k}", extra) for k, extra in ARMS.items()}
    a, b, c, d = (runs[k] for k in "abcd")
    assert a.config_hash == b.config_hash == c.config_hash == d.config_hash  # runtime keys only
    steps = EPOCHS * STEPS_PER_EPOCH
    for r in runs.values():  # every epoch has its readouts, and both EMAs are kept
        assert r.summary["steps"] == steps and len(r.evals) == EPOCHS
        assert all(all(k in e for k in EMA_KEYS) for e in r.evals)
        assert all((r.path / "checkpoints" / f"{n}_best.pt").is_file() for n in NAMES)
    # the switch: recorded where E028's readout looks; C's readouts are finite and are not A's
    for r in (c, d):
        assert r.summary["ema"]["bn_reestimate"] == DESCRIBE and load(r, "last")["state"]["ema_bn_reestimate"] == DESCRIBE
        for n in NAMES:
            assert load(r, f"{n}_best")["bn_reestimate"] == load(r, n)["bn_reestimate"] == DESCRIBE
            tracked = [v for k, v in load(r, f"{n}_best")["model"].items() if k.endswith("num_batches_tracked")]
            assert len(tracked) == 3 and all(int(v) == ROWS // BATCH for v in tracked)
    assert "bn_reestimate" not in a.summary["ema"] and "ema_bn_reestimate" not in load(a, "last")["state"]
    assert all(math.isfinite(e[k]) for e in c.evals for k in EMA_KEYS)
    assert any(ea[k] != ec[k] for ea, ec in zip(a.evals, c.evals) for k in EMA_KEYS)
    # D's diagnostics: the probes record the share of units switched off by the BatchNorm gain
    recs = read_records(d.path / "diagnostics.jsonl")
    probes = [r for r in recs if r["kind"] == "probe"]
    assert len(probes) == steps // PROBE and len([r for r in recs if r["kind"] == "window"]) == math.ceil(steps / WINDOW)
    assert all(len(p["layers"]) == 3 and all(0 <= L["gain_off_share"] <= 1 for L in p["layers"]) for p in probes)
    res = {"runs": runs, "a-b": all_differences(a, b), "a-c": training_differences(a, c),
           "a-d": training_differences(a, d), "c-d": all_differences(c, d)}
    # then (it writes eval/val@ema1_best.json): the kept checkpoint of ema1 reproduces its logged readout through
    # higgs.evaluate on this device
    out = evaluate.evaluate_run(c.path, "val", checkpoint="ema1_best", device=device)
    best = c.summary["ema"]["best"]["ema1"]
    (logged,) = [e for e in c.evals if e["epoch"] == best["epoch"]]
    res["evaluate"] = {"epoch": (out["epoch"], best["epoch"]), "bn_reestimate": out.get("bn_reestimate"),
                       "auc": (out["auc"], logged["auc_ema1"], best["auc"]),
                       "loss": (out["loss"], logged["loss_ema1"], best["loss"])}
    return res


def assert_evaluate_reproduces(ev: dict) -> None:
    assert ev["epoch"][0] == ev["epoch"][1] and ev["bn_reestimate"] == DESCRIBE
    for key in ("auc", "loss"):
        got, logged, summary = ev[key]
        assert logged == summary and abs(got - logged) <= 1e-6, (key, got, logged)


@pytest.mark.skipif(not (MPS_CHECK and torch.backends.mps.is_available()),
                    reason="the MPS check runs only with HIGGS_MPS_CHECK=1 on a machine with MPS (right before q013)")
def test_the_reestimation_leaves_training_bit_identical_on_mps(tiny_project):
    res = run_check(tiny_project, "mps")
    assert all(r.summary["device"] == "mps" for r in res["runs"].values())
    if res["a-b"]:
        pytest.fail("A and B, the same configuration with the switch off, differ on MPS (" + ", ".join(res["a-b"])
                    + "): MPS is not deterministic here, so the check cannot be exact")
    assert not res["a-c"], "the switch on (C) changes training on MPS: " + ", ".join(res["a-c"])
    assert not res["a-d"], "the switch and the diagnostics on (D) change training on MPS: " + ", ".join(res["a-d"])
    assert not res["c-d"], "the diagnostics change the re-estimated readouts on MPS: " + ", ".join(res["c-d"])
    assert_evaluate_reproduces(res["evaluate"])


@pytest.mark.skipif(not MPS_CHECK, reason="HIGGS_MPS_CHECK=1 is not set")
def test_the_requested_check_can_run():
    # the queue command starts q013 only if this file passes (E028, Setup): a requested check must not pass by skipping
    assert torch.backends.mps.is_available(), "HIGGS_MPS_CHECK=1 but MPS is not available: the check cannot run here"


def test_the_check_itself_on_the_cpu(tiny_project):
    # the comparison above, on the CPU (where tests/test_ema_bn.py shows the same), and a control run with another
    # seed, which must differ in everything the comparison reads
    res = run_check(tiny_project, "cpu")
    assert res["a-b"] == res["a-c"] == res["a-d"] == res["c-d"] == []
    assert_evaluate_reproduces(res["evaluate"])
    other = run(tiny_project, "cpu", "ema-bn-check-seed5", ["seed=5", *SWITCH])
    a, c = res["runs"]["a"], res["runs"]["c"]
    (c.path / "eval" / "val@ema1_best.json").unlink()  # written by the evaluate step above, not by training
    (c.path / "eval" / "val@ema1_best_scores.npz").unlink()
    assert {"last.pt model", "last.pt optimizer", "last.pt ema", "last.pt generator states", "last.pt training state",
            "best.pt", "training-loss lines of metrics.jsonl", "live-weight validation records of metrics.jsonl",
            "eval/val.json", "eval/val_scores.npz"} <= set(training_differences(a, other))
    assert {"ema1.pt", "ema1_best.pt", "ema5.pt", "validation records of metrics.jsonl (the EMA readouts)",
            "eval/val@ema1.json", "eval/val@ema1_scores.npz", "summary.json"} <= set(all_differences(c, other))

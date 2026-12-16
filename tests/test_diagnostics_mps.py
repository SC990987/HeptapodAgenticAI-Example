"""On MPS: runtime.diagnostics leaves training bit-identical (I003's screen, E023-E027, Setup).

Run by hand right before queue q012, on the machine that trains it; q012 does not start otherwise:

    HIGGS_MPS_CHECK=1 .venv.nosync/bin/python -m pytest -q -rs tests/test_diagnostics_mps.py

Three short runs through the training code path of E023's replays on tiny synthetic data, on MPS: a SiLU MLP with
dropout 0.1 (E015's network, so the dropout masks draw from the MPS generator), AdamW with weight decay on the weight
matrices, a cosine schedule with one warm-up epoch, and weight EMAs of 1 and 5 epochs read at every epoch and kept at
their bests (E022's runtime keys). A and B run with the diagnostics off, C with them on (a window every 5 steps and a
probe every 10, so that its 444 steps write 89 windows and 44 probes, each window with the batch loss and every
tensor's update RMS of each of its steps, finite, the window maxima among them). It passes if A and B are
bit-identical, so that MPS is deterministic here, and A and C are bit-identical: the model, optimizer, EMA and
generator states in
checkpoints/last.pt and the training state beside them, every metrics.jsonl record (training-loss lines; validation
loss, AUC, objective, the issue metric auc_fall and the EMA readouts of every epoch), every file in eval/,
summary.json, and every other checkpoint. Python's own random state is not compared: training never draws from it and
nothing seeds it. If A and B differ, the check cannot be exact and the test fails saying so. About 20-40 s.

Skipped unless MPS is available and HIGGS_MPS_CHECK=1. With HIGGS_MPS_CHECK=1 on a machine without MPS,
test_the_requested_check_can_run fails instead, so that a skipped check cannot let the queue command start q012.
tests/test_diagnostics.py checks the same on the CPU in every run of the suite (also for batch norm, layer norm with
shortcuts, and q007's SGD path), and test_the_check_itself_on_the_cpu runs this file's comparison on the CPU, with a
control that must differ.
"""
import json
import math
import os
import textwrap

import pytest
import torch

from labmind.tracking.runs import load_run, select_runs
from higgs import train
from higgs.diagnostics import read_records

MPS_CHECK = os.environ.get("HIGGS_MPS_CHECK") == "1"
NAMES = ("ema1", "ema5")
TIMING = ("t", "samples_per_s", "evaluated_at", "session_seconds", "samples_per_second", "active_seconds")
EPOCHS, STEPS_PER_EPOCH, WINDOW, PROBE = 12, 37, 5, 10

# E015's network (dropout 0.1) with E022's EMA readouts, scaled down: 3x128 instead of 5x512, batch 32 on 1,200
# synthetic rows (37 steps per epoch), 12 epochs, an EMA update every 2 steps instead of 16
CONFIG = textwrap.dedent(f"""\
    experiment:
      name: mps-diag-check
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
      norm: none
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
      batch_size: 32
      max_epochs: {EPOCHS}
      early_stopping: {{monitor: val_loss, patience: 10, min_rel_improvement: 1.0e-5, min_epochs: {EPOCHS}}}
      select: final
      ema_windows_epochs: [1, 5]
      ema_every_steps: 2
    eval:
      significance: {{n_signal: 100, n_background: 1000, rel_background_uncertainty: 0.05, min_background_mc: 20}}
    runtime: {{device: cpu, log_every_steps: 10, checkpoint_every_minutes: 10, ema_eval_every_epochs: 1,
              ema_keep_best: true}}
    """)
ARMS = {  # the three runs: only runtime.diagnostics differs
    "a": [],
    "b": [],
    "c": ["+runtime.diagnostics=true", f"+runtime.diag_window_steps={WINDOW}",
          f"+runtime.diag_probe_every_steps={PROBE}"],
}


def run(project, device: str, name: str, extra=()) -> object:
    args = ["--config", "configs/mps-diag-check.yaml", f"runtime.device={device}", f"experiment.name={name}", *extra]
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


def differences(a, b) -> list[str]:
    """What differs between two runs of the same training (a: diagnostics off; b: either), by name; [] if nothing."""
    out = []
    x, y = load(a, "last"), load(b, "last")
    for key in ("model", "optimizer", "ema"):
        if not same(x[key], y[key]):
            out.append(f"last.pt {key}")
    if not same(without(x["rng"], "python"), without(y["rng"], "python")):
        out.append("last.pt generator states")
    if not same(without(x["state"], "samples_per_s"), without(y["state"], "samples_per_s")):
        out.append("last.pt training state")
    if set(x) != set(y) - {"diagnostics"}:
        out.append("last.pt contents")
    ckpts = {p.stem for p in (a.path / "checkpoints").glob("*.pt")} - {"last"}
    if ckpts != {p.stem for p in (b.path / "checkpoints").glob("*.pt")} - {"last"}:
        out.append("the set of checkpoints")
    for name in sorted(ckpts):
        if (b.path / "checkpoints" / f"{name}.pt").is_file() and not same(load(a, name), load(b, name)):
            out.append(f"{name}.pt")
    if [without(m, *TIMING) for m in a.train] != [without(m, *TIMING) for m in b.train] or not a.train:
        out.append("training-loss lines of metrics.jsonl")
    if [without(e, *TIMING) for e in a.evals] != [without(e, *TIMING) for e in b.evals] or not a.evals:
        out.append("validation records of metrics.jsonl")
    stems = sorted(p.name for p in (a.path / "eval").glob("*.json"))
    if stems != sorted(p.name for p in (b.path / "eval").glob("*.json")):
        out.append("the set of eval files")
    for stem in stems:
        ja, jb = (json.loads((r.path / "eval" / stem).read_text()) for r in (a, b))
        if without(ja, *TIMING) != without(jb, *TIMING):
            out.append(f"eval/{stem}")
    if without(a.summary, *TIMING) != without(b.summary, *TIMING, "diagnostics"):
        out.append("summary.json")
    if files(b) - files(a) - {"diagnostics.jsonl"} or files(a) - files(b):
        out.append("the run directory's files")
    return out


def run_check(project, device: str) -> dict:
    (project / "configs" / "mps-diag-check.yaml").write_text(CONFIG)
    runs = {k: run(project, device, f"diag-check-{k}", extra) for k, extra in ARMS.items()}
    a, b, c = runs["a"], runs["b"], runs["c"]
    assert a.config_hash == b.config_hash == c.config_hash  # runtime keys only
    # the runs are what they should be: C writes the diagnostics, A and B do not; every epoch has its readouts
    steps = EPOCHS * STEPS_PER_EPOCH
    assert c.summary["steps"] == steps and len(a.evals) == len(c.evals) == EPOCHS
    assert all("auc_ema1" in e for e in a.evals) and all((a.path / "checkpoints" / f"{n}_best.pt").is_file()
                                                          for n in NAMES)
    assert not (a.path / "diagnostics.jsonl").exists() and not (b.path / "diagnostics.jsonl").exists()
    recs = read_records(c.path / "diagnostics.jsonl")
    windows = [r for r in recs if r["kind"] == "window"]
    probes = [r for r in recs if r["kind"] == "probe"]
    assert len(windows) == math.ceil(steps / WINDOW) and len(probes) == steps // PROBE
    assert all(v is not None and math.isfinite(v) and v > 0 for w in windows
               for v in [w["loss_mean"], w["global_grad_norm_max"], *w["update_rms_max"].values()])
    # the per-step rows (E023's rules 2 and 3 read them): one value per step, finite, and the window maxima are theirs
    names = [r for r in recs if r["kind"] == "start"][0]["params"]
    for w in windows:
        assert len(w["loss_steps"]) == w["n_steps"] and w["loss_max"] == max(w["loss_steps"])
        assert list(w["update_rms_steps"]) == names
        for n, v in w["update_rms_steps"].items():
            assert len(v) == w["n_steps"] and w["update_rms_max"][n] == max(v)
            assert all(x is not None and math.isfinite(x) and x > 0 for x in v)
        assert all(x is not None and math.isfinite(x) and x > 0 for x in w["loss_steps"])
    assert all(p["rows"] == 400 and len(p["layers"]) == 3 and p["logit_sd"] > 0 for p in probes)
    return {"runs": runs, "a-b": differences(a, b), "a-c": differences(a, c)}


@pytest.mark.skipif(not (MPS_CHECK and torch.backends.mps.is_available()),
                    reason="the MPS check runs only with HIGGS_MPS_CHECK=1 on a machine with MPS (right before q012)")
def test_diagnostics_leave_training_bit_identical_on_mps(tiny_project):
    res = run_check(tiny_project, "mps")
    assert all(r.summary["device"] == "mps" for r in res["runs"].values())
    if res["a-b"]:
        pytest.fail("A and B, the same configuration with the diagnostics off, differ on MPS ("
                    + ", ".join(res["a-b"]) + "): MPS is not deterministic here, so the check cannot be exact")
    assert not res["a-c"], ("the diagnostics on (C) change training on MPS against the diagnostics off (A): "
                            + ", ".join(res["a-c"]))


@pytest.mark.skipif(not MPS_CHECK, reason="HIGGS_MPS_CHECK=1 is not set")
def test_the_requested_check_can_run():
    # the queue command starts q012 only if this file passes (E023, Setup): a requested check must not pass by skipping
    assert torch.backends.mps.is_available(), "HIGGS_MPS_CHECK=1 but MPS is not available: the check cannot run here"


def test_the_check_itself_on_the_cpu(tiny_project):
    # the comparison above, on the CPU (where tests/test_diagnostics.py shows the same), and a control run with
    # another seed, which must differ in everything the comparison reads
    res = run_check(tiny_project, "cpu")
    assert res["a-b"] == [] and res["a-c"] == []
    other = run(tiny_project, "cpu", "diag-check-seed5", ["seed=5"])
    diff = differences(res["runs"]["a"], other)
    assert {"last.pt model", "last.pt optimizer", "last.pt ema", "last.pt generator states", "last.pt training state",
            "best.pt", "ema1_best.pt", "training-loss lines of metrics.jsonl", "validation records of metrics.jsonl",
            "eval/val.json", "summary.json"} <= set(diff), diff

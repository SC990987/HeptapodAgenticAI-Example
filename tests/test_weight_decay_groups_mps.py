"""On MPS: AdamW's decay split into a hidden and an output group of equal values trains bit-identically to one group,
and the weight norms and I006's drop, read at every epoch, leave training bit-identical (I006's screen, E035-E039,
Setup).

Run by hand right before queue q014, on the machine that trains it; q014 does not start otherwise:

    HIGGS_MPS_CHECK=1 .venv.nosync/bin/python -m pytest -q -rs tests/test_weight_decay_groups_mps.py

Four short runs through the control's training code path (E035: a SiLU MLP with BatchNorm before each activation,
AdamW with weight decay 2e-2 on the weight matrices, a cosine schedule with one warm-up epoch, weight EMAs of 1 and 5
epochs read at every epoch on re-estimated BatchNorm statistics and kept at their bests) on tiny synthetic data, on
MPS: A and B with the decay in one group (the layout of E035 and E036), C with optim.weight_decay_hidden and
optim.weight_decay_output both 2e-2 (the hidden and output groups of E037-E039, at the control's values), D as A with
the two readings (the weight norms and the drop bookkeeping) switched off in the process. It passes if

* A and B are bit-identical, so that MPS is deterministic here (if not, the check cannot be exact and says so);
* A and C are bit-identical: the model, the optimizer's state (its group layout aside), the EMA and generator states
  in checkpoints/last.pt and the training state beside them, every other checkpoint, every training-loss line and
  validation record, every eval file and summary.json;
* A and D are bit-identical in the same, but the readings themselves (D's validation records and summary.json lack
  them).

Python's own random state is not compared: training never draws from it and nothing seeds it. About 30-60 s.

Skipped unless MPS is available and HIGGS_MPS_CHECK=1. With HIGGS_MPS_CHECK=1 on a machine without MPS,
test_the_requested_check_can_run fails instead, so that a skipped check cannot let the queue command start q014.
tests/test_weight_decay_groups.py and tests/test_ema_drop.py check the same on the CPU in every run of the suite, and
test_the_check_itself_on_the_cpu runs this file's comparison on the CPU, with a control that must differ.
"""
import json
import os
import textwrap

import numpy as np
import pytest
import torch

from labmind.tracking.runs import load_run, select_runs
from higgs import train

MPS_CHECK = os.environ.get("HIGGS_MPS_CHECK") == "1"
NAMES = ("ema1", "ema5")
TIMING = ("t", "samples_per_s", "evaluated_at", "session_seconds", "samples_per_second", "active_seconds")
NORMS = ("weight_norm_h1", "weight_norm_h2", "weight_norm_h3", "weight_norm_out")
DROP = tuple(f"auc_{n}_{k}" for n in NAMES for k in ("drop", "peak", "peak_epoch"))
DROP_SUMMARY = tuple(f"auc_{n}_{k}" for n in NAMES for k in ("drop", "drop_epoch", "peak", "peak_epoch"))
EPOCHS, STEPS_PER_EPOCH, ROWS, BATCH = 12, 37, 640, 32

# E035's network, optimizer and EMA readouts, scaled down: 3x128 instead of 5x512, batch 32 on 1,200 synthetic rows
# (37 steps per epoch), 12 epochs, an EMA update every 2 steps instead of 16, BatchNorm statistics re-estimated on 640
# rows (20 batches of 32) instead of 262,144
CONFIG = textwrap.dedent(f"""\
    experiment:
      name: mps-wd-check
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
SPLIT = ["+optim.weight_decay_hidden=2.0e-2", "+optim.weight_decay_output=2.0e-2"]
ARMS = {"a": [], "b": [], "c": SPLIT, "d": []}  # D: the readings off (run_check)


def run(project, device: str, name: str, extra=(), readings: bool = True) -> object:
    args = ["--config", "configs/mps-wd-check.yaml", f"runtime.device={device}", f"experiment.name={name}", *extra]
    with pytest.MonkeyPatch.context() as mp:
        if not readings:
            mp.setattr(train, "weight_norms", lambda model: {})
            mp.setattr(train, "ema_drop_update", lambda st, name, epoch, auc: {})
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


def same_npz(a, b, stem: str) -> bool:
    x, y = (np.load(r.path / "eval" / f"{stem}.npz") for r in (a, b))
    return x.files == y.files and all(np.array_equal(x[k], y[k]) for k in x.files)


def differences(a, b, readings: bool = True) -> list[str]:
    """What differs between two runs, by name; [] if nothing. The optimizer's group layout and the weight_decay_groups
    event may differ; with ``readings`` False, so may the readings (b has none)."""
    out = []
    x, y = load(a, "last"), load(b, "last")
    for key in ("model", "ema"):
        if not same(x[key], y[key]):
            out.append(f"last.pt {key}")
    if not same(x["optimizer"]["state"], y["optimizer"]["state"]):
        out.append("last.pt optimizer state")
    flat = [[i for g in z["optimizer"]["param_groups"] for i in g["params"]] for z in (x, y)]
    if flat[0] != flat[1]:
        out.append("last.pt optimizer parameter order")
    if not same(without(x["rng"], "python"), without(y["rng"], "python")):
        out.append("last.pt generator states")
    skip = ("samples_per_s",) if readings else ("samples_per_s", "ema_drop")
    if not same(without(x["state"], *skip), without(y["state"], *skip)) or x.keys() != y.keys():
        out.append("last.pt training state")
    ckpts = {p.stem for p in (a.path / "checkpoints").glob("*.pt")} - {"last"}
    if ckpts != {p.stem for p in (b.path / "checkpoints").glob("*.pt")} - {"last"}:
        out.append("the set of checkpoints")
    for name in sorted(ckpts):
        if (b.path / "checkpoints" / f"{name}.pt").is_file() and not same(load(a, name), load(b, name)):
            out.append(f"{name}.pt")
    if [without(m, *TIMING) for m in a.train] != [without(m, *TIMING) for m in b.train] or not a.train:
        out.append("training-loss lines of metrics.jsonl")
    reads = TIMING if readings else (*TIMING, *NORMS, *DROP)
    if [without(e, *reads) for e in a.evals] != [without(e, *reads) for e in b.evals] or not a.evals:
        out.append("validation records of metrics.jsonl")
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
    summary_skip = TIMING if readings else (*TIMING, *DROP_SUMMARY)
    if without(a.summary, *summary_skip) != without(b.summary, *summary_skip):
        out.append("summary.json")
    return out


def run_check(project, device: str) -> dict:
    (project / "configs" / "mps-wd-check.yaml").write_text(CONFIG)
    runs = {k: run(project, device, f"wd-check-{k}", extra, readings=k != "d") for k, extra in ARMS.items()}
    a, b, c, d = (runs[k] for k in "abcd")
    assert a.config_hash == b.config_hash == d.config_hash != c.config_hash  # C's keys are config keys
    for r in runs.values():  # every epoch has its readouts, and both EMAs are kept on re-estimated statistics
        assert r.summary["steps"] == EPOCHS * STEPS_PER_EPOCH and len(r.evals) == EPOCHS
        assert all(f"auc_{n}" in e for e in r.evals for n in NAMES)
        assert r.summary["ema"]["bn_reestimate"]["rows"] == ROWS and sorted(r.summary["ema"]["best"]) == list(NAMES)
    # the runs are what they should be: C has the hidden and output groups, D no readings, A both readings
    assert [g.get("decay_group") for g in load(c, "last")["optimizer"]["param_groups"]] == ["hidden", "output", "none"]
    assert len(load(a, "last")["optimizer"]["param_groups"]) == 2
    assert [e["event"] for e in c.events].count("weight_decay_groups") == 1
    assert not any(e.get("event") == "weight_decay_groups" for e in a.events)
    assert all(set(NORMS + DROP) <= e.keys() for e in a.evals) and set(DROP_SUMMARY) <= a.summary.keys()
    assert not any(set(NORMS + DROP) & e.keys() for e in d.evals)
    return {"runs": runs, "a-b": differences(a, b), "a-c": differences(a, c), "a-d": differences(a, d, readings=False)}


@pytest.mark.skipif(not (MPS_CHECK and torch.backends.mps.is_available()),
                    reason="the MPS check runs only with HIGGS_MPS_CHECK=1 on a machine with MPS (right before q014)")
def test_split_groups_and_readings_leave_training_bit_identical_on_mps(tiny_project):
    res = run_check(tiny_project, "mps")
    assert all(r.summary["device"] == "mps" for r in res["runs"].values())
    if res["a-b"]:
        pytest.fail("A and B, the same configuration, differ on MPS (" + ", ".join(res["a-b"])
                    + "): MPS is not deterministic here, so the check cannot be exact")
    assert not res["a-c"], ("the hidden and output decay groups at equal values (C) change training on MPS: "
                            + ", ".join(res["a-c"]))
    assert not res["a-d"], "the weight norms and the drop readings change training on MPS: " + ", ".join(res["a-d"])


@pytest.mark.skipif(not MPS_CHECK, reason="HIGGS_MPS_CHECK=1 is not set")
def test_the_requested_check_can_run():
    # the queue command starts q014 only if this file passes (E035-E039, Setup): a requested check must not pass by
    # skipping
    assert torch.backends.mps.is_available(), "HIGGS_MPS_CHECK=1 but MPS is not available: the check cannot run here"


def test_the_check_itself_on_the_cpu(tiny_project):
    # the comparison above, on the CPU (where tests/test_weight_decay_groups.py and tests/test_ema_drop.py show the
    # same), and a control run with another seed, which must differ in everything the comparison reads
    res = run_check(tiny_project, "cpu")
    assert res["a-b"] == res["a-c"] == res["a-d"] == []
    other = run(tiny_project, "cpu", "wd-check-seed5", ["seed=5"])
    assert {"last.pt model", "last.pt ema", "last.pt optimizer state", "last.pt generator states",
            "last.pt training state", "best.pt", "ema1.pt", "ema1_best.pt", "ema5.pt", "ema5_best.pt",
            "training-loss lines of metrics.jsonl", "validation records of metrics.jsonl", "eval/val.json",
            "eval/val_scores.npz", "eval/val@ema1.json", "summary.json"} <= set(differences(res["runs"]["a"], other))

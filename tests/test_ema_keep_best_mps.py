"""On MPS: runtime.ema_keep_best and the EMA readout cadence leave training bit-identical (E022, Setup).

Run by hand right before queue q011, on the machine that trains it; q011 does not start otherwise:

    HIGGS_MPS_CHECK=1 .venv.nosync/bin/python -m pytest -q -rs tests/test_ema_keep_best_mps.py

Three short runs through the training code path of E022's configuration (a SiLU MLP, AdamW with weight decay on the
weight matrices, a cosine schedule with one warm-up epoch, weight EMAs of 1 and 5 epochs) on tiny synthetic data, on
MPS: A with the switch off and EMA readouts every 5 epochs (E019's settings), B the same as A, and C with the switch on
and readouts every epoch (E022's settings). It passes if A and B are bit-identical, so that MPS is deterministic here,
and A and C are bit-identical: the model, optimizer and EMA state in checkpoints/last.pt (and the training state
beside them), every live metric (training-loss lines; the validation loss, AUC and objective of every epoch; the EMA
readouts at every epoch where A reads them; eval/val.json; summary.json, but the record of each EMA's best readout and
I006's drop from it, which depend on the epochs read), and the other checkpoints both runs write.
Generator states are not compared: E022's network has no dropout. If A and B differ, the check cannot be exact and the
test fails saying so. About 20-40 s.

Skipped unless MPS is available and HIGGS_MPS_CHECK=1. With HIGGS_MPS_CHECK=1 on a machine without MPS,
test_the_requested_check_can_run fails instead, so that a skipped check cannot let the queue command start q011.
tests/test_ema_keep_best.py checks the same on the CPU in every run of the suite, and test_the_check_itself_on_the_cpu
runs this file's comparison on the CPU, with a control that must differ.
"""
import json
import os
import textwrap

import pytest
import torch

from labmind.tracking.runs import load_run, select_runs
from higgs import train

MPS_CHECK = os.environ.get("HIGGS_MPS_CHECK") == "1"
NAMES = ("ema1", "ema5")
EMA_KEYS = tuple(f"{m}_{n}" for m in ("auc", "loss") for n in NAMES)
LIVE = ("epoch", "step", "auc", "loss", "objective", "lr", "momentum")  # an 'eval' record's live-weight metrics
TIMING = ("t", "samples_per_s", "evaluated_at", "session_seconds", "samples_per_second", "active_seconds")
# the training state's entries that only the EMA readouts decide: the throughput log, the kept EMAs' record and
# I006's drop bookkeeping
READOUT_STATE = ("samples_per_s", "ema_best", "ema_drop")
# I006's issue-metric fields of summary.json: each EMA's best readout and the drop from it, which depend on the
# epochs read (as summary.json's ema.best)
EMA_DROP_SUMMARY = tuple(f"auc_{n}_{k}" for n in NAMES for k in ("drop", "drop_epoch", "peak", "peak_epoch"))
EPOCHS = 12

# E022's network and optimizer settings (configs/modern/i002_final.yaml), scaled down: 3x128 instead of 5x512, batch 32
# on 1,200 synthetic rows (37 steps per epoch), 12 epochs, an EMA update every 2 steps instead of 16
CONFIG = textwrap.dedent(f"""\
    experiment:
      name: mps-check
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
      batch_size: 32
      max_epochs: {EPOCHS}
      early_stopping: {{monitor: val_loss, patience: 10, min_rel_improvement: 1.0e-5, min_epochs: {EPOCHS}}}
      select: final
      ema_windows_epochs: [1, 5]
      ema_every_steps: 2
    eval:
      significance: {{n_signal: 100, n_background: 1000, rel_background_uncertainty: 0.05, min_background_mc: 20}}
    runtime: {{device: cpu, log_every_steps: 10, checkpoint_every_minutes: 10}}
    """)
ARMS = {  # the three runs: switch and readout cadence
    "a": ["+runtime.ema_eval_every_epochs=5"],
    "b": ["+runtime.ema_eval_every_epochs=5"],
    "c": ["+runtime.ema_eval_every_epochs=1", "+runtime.ema_keep_best=true"],
}


def run(project, device: str, name: str, extra=()) -> object:
    args = ["--config", "configs/mps-check.yaml", f"runtime.device={device}", f"experiment.name={name}", *extra]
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


def eval_json(rec, stem: str) -> dict:
    return without(json.loads((rec.path / "eval" / f"{stem}.json").read_text()), *TIMING)


def differences(a, b) -> list[str]:
    """What differs between two runs of the same training (a: switch off; b: either), by name; [] if nothing."""
    out = []
    x, y = load(a, "last"), load(b, "last")
    for key in ("model", "optimizer", "ema"):
        if not same(x[key], y[key]):
            out.append(f"last.pt {key}")
    if not same(without(x["state"], *READOUT_STATE), without(y["state"], *READOUT_STATE)):
        out.append("last.pt training state")
    for name in ("best", "es_trigger", *NAMES):  # the other checkpoints the switch-off run writes
        if (a.path / "checkpoints" / f"{name}.pt").is_file() and not same(load(a, name), load(b, name)):
            out.append(f"{name}.pt")
    if [without(m, *TIMING) for m in a.train] != [without(m, *TIMING) for m in b.train] or not a.train:
        out.append("training-loss lines of metrics.jsonl")
    if [{k: e.get(k) for k in LIVE} for e in a.evals] != [{k: e.get(k) for k in LIVE} for e in b.evals]:
        out.append("validation metrics of metrics.jsonl")
    ev_b = {e["epoch"]: e for e in b.evals}
    read = [e for e in a.evals if "auc_ema1" in e]
    if not read or any(e[k] != ev_b.get(e["epoch"], {}).get(k) for e in read for k in EMA_KEYS):
        out.append("EMA readouts of metrics.jsonl")
    for stem in ("val", *(f"val@{n}" for n in NAMES)):
        if eval_json(a, stem) != eval_json(b, stem):
            out.append(f"eval/{stem}.json")
    sa, sb = without(a.summary, *TIMING, *EMA_DROP_SUMMARY), without(b.summary, *TIMING, *EMA_DROP_SUMMARY)
    sb["ema"] = without(sb.get("ema") or {}, "best")
    if sa != sb:
        out.append("summary.json")
    return out


def run_check(project, device: str) -> dict:
    (project / "configs" / "mps-check.yaml").write_text(CONFIG)
    runs = {k: run(project, device, f"check-{k}", extra) for k, extra in ARMS.items()}
    a, b, c = runs["a"], runs["b"], runs["c"]
    assert a.config_hash == b.config_hash == c.config_hash  # runtime keys only
    # the runs are what they should be: A reads its EMAs at fewer epochs than C, and only C keeps the bests
    read_a = [e["epoch"] for e in a.evals if "auc_ema1" in e]
    assert len(a.evals) == len(c.evals) == EPOCHS and 1 < len(read_a) < EPOCHS
    assert [e["epoch"] for e in c.evals if "auc_ema1" in e] == list(range(1, EPOCHS + 1))
    assert not (a.path / "checkpoints" / "ema1_best.pt").exists() and "best" not in a.summary["ema"]
    assert all((c.path / "checkpoints" / f"{n}_best.pt").is_file() for n in NAMES)
    assert sorted(c.summary["ema"]["best"]) == list(NAMES)
    return {"runs": runs, "a-b": differences(a, b), "a-c": differences(a, c)}


@pytest.mark.skipif(not (MPS_CHECK and torch.backends.mps.is_available()),
                    reason="the MPS check runs only with HIGGS_MPS_CHECK=1 on a machine with MPS (right before q011)")
def test_switch_and_cadence_leave_training_bit_identical_on_mps(tiny_project):
    res = run_check(tiny_project, "mps")
    assert all(r.summary["device"] == "mps" for r in res["runs"].values())
    if res["a-b"]:
        pytest.fail("A and B, the same configuration with the switch off, differ on MPS ("
                    + ", ".join(res["a-b"]) + "): MPS is not deterministic here, so the check cannot be exact")
    assert not res["a-c"], ("the switch on with readouts every epoch (C) changes training on MPS against the switch "
                            "off with readouts every 5 epochs (A): " + ", ".join(res["a-c"]))


@pytest.mark.skipif(not MPS_CHECK, reason="HIGGS_MPS_CHECK=1 is not set")
def test_the_requested_check_can_run():
    # the queue command starts q011 only if this file passes (E022, Setup): a requested check must not pass by skipping
    assert torch.backends.mps.is_available(), "HIGGS_MPS_CHECK=1 but MPS is not available: the check cannot run here"


def test_the_check_itself_on_the_cpu(tiny_project):
    # the comparison above, on the CPU (where tests/test_ema_keep_best.py shows the same), and a control run with
    # another seed, which must differ in everything the comparison reads
    res = run_check(tiny_project, "cpu")
    assert res["a-b"] == [] and res["a-c"] == []
    other = run(tiny_project, "cpu", "check-seed5", ARMS["a"] + ["seed=5"])
    diff = differences(res["runs"]["a"], other)
    assert {"last.pt model", "last.pt optimizer", "last.pt ema", "training-loss lines of metrics.jsonl",
            "validation metrics of metrics.jsonl", "EMA readouts of metrics.jsonl", "eval/val.json",
            "summary.json"} <= set(diff)

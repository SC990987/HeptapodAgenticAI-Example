"""On MPS: the networks of queue q016 (TabM, E040; the object transformer, E034, without and with E041's pair biases)
and of queue q020 (E041's transformer at E049's two sizes: width 128 with 8 heads, and 8 blocks) compute what they
compute on the CPU, train, read their EMAs, and repeat and resume bit-identically.

Run by hand right before queue q016, again before q018 (E034's and E041's 40-epoch screens), and before q020 (E049's two
arms, then E050's E041 seeds 4 and 5), on the machine that trains them; no such queue starts otherwise:

    HIGGS_MPS_CHECK=1 .venv.nosync/bin/python -m pytest -q -rs tests/test_models_mps.py

1. The queued networks at full size (the model sections of configs/modern/e040_tabm.yaml, e034_lrcheck_2e-3.yaml, the
   same as e034_objformer.yaml's (tests/test_configs.py), e041_objformer_pairs.yaml, e049_objformer_w128.yaml and
   e049_objformer_d8.yaml), built on the CPU from one seed and copied to MPS, on 2,048 HIGGS-like rows: the pair
   features, the logits in evaluation mode (TabM on running BatchNorm statistics), the training loss in training mode
   and every parameter's gradient agree with the CPU's within float32 rounding (features and logits within 1e-4, the
   loss within 1e-5 of itself, each gradient within 1e-3 of its norm).
2. For each kind, short runs of those networks through higgs.train on MPS, on tiny synthetic data with HIGGS-like
   columns (E035's recipe scaled down: AdamW, cosine with one warm-up epoch, the 1- and 2-epoch weight EMAs read at
   every epoch and kept at their bests, TabM's on re-estimated BatchNorm statistics): A, B the same run, and C, the
   same run interrupted after its first steps and resumed. A and B must be bit-identical, so that MPS is deterministic
   here (otherwise the check cannot be exact and fails saying so), and A and C too (exact resume): every checkpoint,
   every training-loss line and validation record but timing, every eval file, summary.json. Each run has finite
   losses and its kept EMAs, TabM its members' val AUCs in summary.json, and higgs.evaluate on MPS reproduces the
   kept 1-epoch EMA's val AUC.

Python's own random state is not compared: training never draws from it. About 1-2 min.

Skipped unless MPS is available and HIGGS_MPS_CHECK=1. With HIGGS_MPS_CHECK=1 on a machine without MPS,
test_the_requested_check_can_run fails instead, so that a skipped check cannot let the queue command start q016, q018
or q020.
test_the_check_itself_on_the_cpu runs both comparisons on the CPU, with controls that must differ; tests/test_tabm.py
and tests/test_objformer.py check the networks themselves.
"""
import copy
import json
import math
import os
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from labmind.config import load_config
from labmind.tracking.runs import load_run, select_runs

from higgs import train
from higgs.data import FEATURE_NAMES
from higgs.evaluate import evaluate_run
from higgs.model import build_model
from higgs.objformer import ETA_MAX, PHI_RANGES, PairFeatures
from higgs.tabm import TabM

REPO = Path(__file__).resolve().parents[1]
MPS_CHECK = os.environ.get("HIGGS_MPS_CHECK") == "1"
ON_MPS = pytest.mark.skipif(not (MPS_CHECK and torch.backends.mps.is_available()),
                            reason="the MPS check runs only with HIGGS_MPS_CHECK=1 on a machine with MPS "
                                   "(right before q016, q018 or q020)")
NETWORKS = {"tabm": "modern/e040_tabm.yaml", "objformer": "modern/e034_lrcheck_2e-3.yaml",
            "objformer-pairs": "modern/e041_objformer_pairs.yaml",
            # q020 (E049): E041's network at ParT's width (128, 8 heads) and at ParT's depth (8 blocks)
            "objformer-pairs-w128": "modern/e049_objformer_w128.yaml",
            "objformer-pairs-d8": "modern/e049_objformer_d8.yaml"}
TIMING = ("t", "samples_per_s", "evaluated_at", "session_seconds", "samples_per_second", "active_seconds")
EPOCHS = 3


def higgs_like(x: np.ndarray, seed: int) -> np.ndarray:
    """``x`` with HIGGS-like columns: pT, magnitudes, b-tags and masses ``|x| + 0.2``; azimuths uniform over their
    columns' ranges; pseudorapidities inside theirs."""
    g = np.random.default_rng(seed)
    out = np.abs(x) + 0.2
    for c, (lo, hi) in PHI_RANGES.items():
        out[:, FEATURE_NAMES.index(c)] = g.uniform(lo, hi, len(x))
    for c, m in ETA_MAX.items():
        out[:, FEATURE_NAMES.index(c)] = np.clip(x[:, FEATURE_NAMES.index(c)], -m, m)
    return out.astype(np.float32)


def queued_model(name: str) -> dict:
    return load_config(REPO / "configs" / NETWORKS[name])["model"]


# ---------------------------------------------------------------- 1. the networks, CPU against the device
def close(a: torch.Tensor, b: torch.Tensor, tol: float) -> bool:
    return a.shape == b.shape and bool(torch.isfinite(b).all()) and torch.allclose(a, b, rtol=tol, atol=tol)


def network_differences(device: str, control: bool = False) -> list[str]:
    """What differs between the CPU and ``device`` for the queued networks, by name; [] if nothing. ``control``
    changes the device's copies (every parameter by 1%, the azimuths' centres by 0.1) so that everything differs."""
    out = []
    g = torch.Generator().manual_seed(4)
    x = torch.from_numpy(higgs_like(torch.randn(2048, 28, generator=g).numpy(), seed=3))
    y = (torch.rand(2048, generator=g) < 0.5).float()
    features = PairFeatures()
    on_device = copy.deepcopy(features).to(device)
    if control:
        on_device.phi_centre += 0.1
    if not close(features(x), on_device(x.to(device)).cpu(), 1e-4):
        out.append("pair features")
    for name in NETWORKS:
        torch.manual_seed(0)
        cpu = build_model(28, queued_model(name))
        if isinstance(cpu, TabM):  # running statistics away from their initial values: one pass in training mode
            with torch.no_grad():
                cpu.train()(x)
        dev = copy.deepcopy(cpu).to(device)
        if control:
            with torch.no_grad():
                for p in dev.parameters():
                    p.mul_(1.01)
        with torch.no_grad():
            if not close(cpu.eval()(x), dev.eval()(x.to(device)).cpu(), 1e-4):
                out.append(f"{name} logits")
        losses = []
        for m, xm, ym in ((cpu, x, y), (dev, x.to(device), y.to(device))):
            m.train().zero_grad()
            loss = train.batch_loss(m, xm, ym)
            loss.backward()
            losses.append(loss.item())
        if not (math.isfinite(losses[1]) and abs(losses[0] - losses[1]) <= 1e-5 * abs(losses[0])):
            out.append(f"{name} loss")
        bad = [n for (n, p), q in zip(cpu.named_parameters(), dev.parameters())
               if p.grad is None or q.grad is None or not torch.isfinite(q.grad).all()
               or torch.linalg.vector_norm(q.grad.cpu() - p.grad) > 1e-3 * torch.linalg.vector_norm(p.grad) + 1e-7]
        if bad:
            out.append(f"{name} gradients ({len(bad)} of {len(list(cpu.parameters()))}: {', '.join(bad[:3])} ...)")
    return out


# ---------------------------------------------------------------- 2. short runs through higgs.train
def write_configs(project: Path) -> None:
    """One config per kind in ``project``: its queued network on the tiny data, E035's recipe scaled down."""
    root = project / "data" / "processed"
    X = np.load(root / "X.npy")
    np.save(root / "X.npy", higgs_like(X, seed=7))  # the labels still shift the pT and mass columns
    base = yaml.safe_load((project / "configs" / "tiny.yaml").read_text())
    for name in NETWORKS:
        cfg = {**base, "experiment": {"name": f"mps-{name}"}, "model": queued_model(name),
               "optim": {"name": "adamw", "lr": 2.0e-3, "betas": [0.9, 0.999], "weight_decay": 2.0e-2,
                         "l2_coeff": 0.0},
               "schedule": {"lr": {"kind": "cosine", "warmup_epochs": 1, "min_lr": 1.0e-5}, "momentum": None},
               "train": {"batch_size": 64, "max_epochs": EPOCHS, "select": "final", "ema_windows_epochs": [1, 2],
                         "ema_every_steps": 2,
                         "early_stopping": {"monitor": "val_loss", "patience": 10, "min_rel_improvement": 1.0e-5,
                                            "min_epochs": EPOCHS}},
               "runtime": {"device": "cpu", "log_every_steps": 5, "checkpoint_every_minutes": 10,
                           "ema_eval_every_epochs": 1, "ema_keep_best": True, "ema_bn_reestimate_rows": 640}}
        (project / "configs" / f"mps-{name}.yaml").write_text(yaml.safe_dump(cfg))


def run(project: Path, name: str, device: str, arm: str, *extra: str) -> Path:
    args = ["--config", f"configs/mps-{name}.yaml", f"runtime.device={device}", f"experiment.name=mps-{name}-{arm}",
            *extra]
    code = train.main(args)
    if "+runtime.max_hours=1e-12" in extra:
        assert code == 3, (name, arm, code)  # interrupted at its first check
        return project / "runs" / f"mps-{name}-{arm}"
    assert code == 0, (name, arm, code)
    (path,) = select_runs(project / "runs", [f"mps-{name}-{arm}"])
    return path


def same(x, y) -> bool:
    """Bit-identical nested content: tensors by dtype, shape and value; dicts without timing fields and Python's own
    random state; everything else by ==."""
    if isinstance(x, torch.Tensor):
        return isinstance(y, torch.Tensor) and x.dtype == y.dtype and x.shape == y.shape and torch.equal(x, y)
    if isinstance(x, np.ndarray):
        return isinstance(y, np.ndarray) and x.dtype == y.dtype and np.array_equal(x, y)
    if isinstance(x, dict):
        keys = {k for k in x if k not in TIMING and k != "python"}
        return (isinstance(y, dict) and keys == {k for k in y if k not in TIMING and k != "python"}
                and all(same(x[k], y[k]) for k in keys))
    if isinstance(x, (list, tuple)):
        return type(x) is type(y) and len(x) == len(y) and all(same(a, b) for a, b in zip(x, y))
    return x == y


def run_differences(a: Path, b: Path) -> list[str]:
    """What differs between two runs, by name; [] if nothing."""
    out = []
    ckpts = sorted(p.name for p in (a / "checkpoints").glob("*.pt"))
    if ckpts != sorted(p.name for p in (b / "checkpoints").glob("*.pt")):
        out.append("the set of checkpoints")
    for f in ckpts:
        if (b / "checkpoints" / f).is_file() and not same(
                torch.load(a / "checkpoints" / f, map_location="cpu", weights_only=False),
                torch.load(b / "checkpoints" / f, map_location="cpu", weights_only=False)):
            out.append(f)
    ra, rb = load_run(a), load_run(b)
    if not ra.train or not same(ra.train, rb.train):
        out.append("training-loss lines of metrics.jsonl")
    if not ra.evals or not same(ra.evals, rb.evals):
        out.append("validation records of metrics.jsonl")
    files = sorted(p.name for p in (a / "eval").iterdir())
    if files != sorted(p.name for p in (b / "eval").iterdir()):
        out.append("the set of eval files")
    for f in [f for f in files if (b / "eval" / f).is_file()]:
        if f.endswith(".json"):
            content = [json.loads((r / "eval" / f).read_text()) for r in (a, b)]
        else:
            content = [dict(np.load(r / "eval" / f)) for r in (a, b)]
        if not same(*content):
            out.append(f"eval/{f}")
    if not same(*(json.loads((r / "summary.json").read_text()) for r in (a, b))):
        out.append("summary.json")
    return out


def run_check(project: Path, device: str) -> dict:
    write_configs(project)
    res = {}
    for name in NETWORKS:
        a = run(project, name, device, "a")
        b = run(project, name, device, "b")
        run(project, name, device, "c", "+runtime.max_hours=1e-12")
        c = run(project, name, device, "c")
        summary = json.loads((a / "summary.json").read_text())
        assert summary["device"] == device and summary["epochs_completed"] == EPOCHS, (name, summary.get("device"))
        assert math.isfinite(summary["final_val_auc"]) and sorted(summary["ema"]["best"]) == ["ema1", "ema2"]
        assert all(math.isfinite(r["loss"]) for r in load_run(a).train), name
        if name == "tabm":
            assert summary["ema"]["bn_reestimate"]["rows"] == 640 and len(summary["tabm"]["ema1_best"]["auc"]) == 4
        else:
            assert "bn_reestimate" not in summary["ema"] and "tabm" not in summary
        res[name] = {"run": a, "a-b": run_differences(a, b), "a-c": run_differences(a, c)}
        ev = evaluate_run(b, "val", checkpoint="ema1_best", device=device)  # writes eval/val@ema1_best.json into B
        assert ev["auc"] == pytest.approx(summary["ema"]["best"]["ema1"]["auc"], abs=1e-7), name
    return res


# ---------------------------------------------------------------- the checks
@ON_MPS
def test_the_queued_networks_compute_on_mps_what_they_compute_on_the_cpu():
    assert not network_differences("mps"), "MPS differs from the CPU: " + "; ".join(network_differences("mps"))


@ON_MPS
def test_each_kind_trains_repeats_and_resumes_bit_identically_on_mps(tiny_project):
    res = run_check(tiny_project, "mps")
    for name, r in res.items():
        if r["a-b"]:
            pytest.fail(f"{name}: A and B, the same run, differ on MPS ({', '.join(r['a-b'])}): MPS is not "
                        "deterministic here, so the check cannot be exact")
        assert not r["a-c"], f"{name}: the resumed run differs on MPS: " + ", ".join(r["a-c"])


QUEUED_PARAMS = {"tabm": 1_096_308, "objformer": 201_857, "objformer-pairs": 206_597,
                 "objformer-pairs-w128": 801_929, "objformer-pairs-d8": 406_533}  # tests/test_configs.py, the records


def test_the_check_covers_the_queued_networks_at_their_sizes():
    # CPU, no data: the networks this file checks are the queued ones, at full size (E049's two arms included)
    assert set(NETWORKS) == set(QUEUED_PARAMS)
    for name, params in QUEUED_PARAMS.items():
        with torch.device("meta"):
            model = build_model(28, queued_model(name))
        assert sum(p.numel() for p in model.parameters()) == params, name


@pytest.mark.skipif(not MPS_CHECK, reason="HIGGS_MPS_CHECK=1 is not set")
def test_the_requested_check_can_run():
    # the queue commands start q016, q018 and q020 only if this file passes: a requested check must not pass by skipping
    assert torch.backends.mps.is_available(), "HIGGS_MPS_CHECK=1 but MPS is not available: the check cannot run here"


def test_the_check_itself_on_the_cpu(tiny_project):
    # both comparisons on the CPU, where they must find nothing, and their controls, where they must find everything
    assert network_differences("cpu") == []
    found = network_differences("cpu", control=True)
    assert found[0] == "pair features" and all(
        any(f.startswith(f"{name} {what}") for f in found) for name in NETWORKS for what in ("logits", "loss",
                                                                                            "gradients"))
    res = run_check(tiny_project, "cpu")
    assert all(r["a-b"] == r["a-c"] == [] for r in res.values()), {k: (r["a-b"], r["a-c"]) for k, r in res.items()}
    other = run(tiny_project, "objformer-pairs", "cpu", "seed5", "seed=5")
    assert {"last.pt", "ema1_best.pt", "training-loss lines of metrics.jsonl", "validation records of metrics.jsonl",
            "eval/val.json", "eval/val_scores.npz", "summary.json"} <= set(
        run_differences(res["objformer-pairs"]["run"], other))

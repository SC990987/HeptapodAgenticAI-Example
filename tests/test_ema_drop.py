"""I006's issue metric at every EMA readout, and each linear layer's weight norm at every epoch (CPU, synthetic data).

auc_<ema>_drop is the EMA's best readout so far in the run (auc_<ema>_peak, first reached at auc_<ema>_peak_epoch)
minus the current readout, in metrics.jsonl, in last.pt's training state and in summary.json (auc_<ema>_drop,
_drop_epoch, _peak, _peak_epoch). It follows the readouts at any cadence, survives a resume, is rebuilt from the
logged readouts for a checkpoint written before it existed (or restarts, with an event, if they cannot be read), and
starts afresh in a continuation. weight_norm_h<i> and weight_norm_out are the live weights' norms at every
validation evaluation. Neither reading changes training.
"""
import copy

import pytest
import torch

from labmind.interrupt import GracefulInterrupt
from labmind.tracking import Run
from labmind.tracking.runs import load_run, select_runs
from higgs import train
from higgs.diagnostics import (ema_drop_new, ema_drop_state, ema_drop_summary, ema_drop_update, weight_norm_names,
                               weight_norms)
from higgs.model import build_model

BASE = ["--config", "configs/tiny.yaml"]  # 24 steps per epoch, a train log (and heartbeat) every 5 steps
EMA = ["+train.ema_windows_epochs=[1, 2]", "+train.ema_every_steps=4"]  # EMAs of 1 and 2 epochs
ON = ["+runtime.ema_keep_best=true"]
NAMES = ("ema1", "ema2")
FIELDS = ("drop", "peak", "peak_epoch")
NORMS = ("weight_norm_h1", "weight_norm_h2", "weight_norm_out")  # tiny.yaml: widths [16, 16]
TIMING = ("t", "samples_per_s", "evaluated_at")


def every(k):
    return [f"+runtime.ema_eval_every_epochs={k}"]


def one_run(project, name):
    (path,) = select_runs(project / "runs", [name])
    return load_run(path)


def ckpt(rec, name="last"):
    return torch.load(rec.path / "checkpoints" / f"{name}.pt", weights_only=True)


def without(d, *keys):
    return {k: v for k, v in d.items() if k not in keys}


def same(x, y):
    """Bit-identical nested content: tensors by dtype, shape and value, everything else by ==."""
    if isinstance(x, torch.Tensor):
        return isinstance(y, torch.Tensor) and x.dtype == y.dtype and x.shape == y.shape and torch.equal(x, y)
    if isinstance(x, dict):
        return isinstance(y, dict) and x.keys() == y.keys() and all(same(x[k], y[k]) for k in x)
    if isinstance(x, (list, tuple)):
        return type(x) is type(y) and len(x) == len(y) and all(same(a, b) for a, b in zip(x, y))
    return x == y


def drop_view(rec):
    """Every validation record's EMA readouts and drop fields."""
    keys = [f"auc_{n}{s}" for n in NAMES for s in ("", *(f"_{f}" for f in FIELDS))]
    return [{k: e.get(k) for k in ["epoch", *keys]} for e in rec.evals]


def summary_drop(rec):
    return {k: v for k, v in rec.summary.items() if k.startswith("auc_ema")}


def recompute(rec, name):
    """(drop, peak, peak_epoch) after each of an EMA's readouts, from the logged readouts alone."""
    out, best = {}, None
    for e in rec.evals:
        if f"auc_{name}" in e:
            a = e[f"auc_{name}"]
            if best is None or a > best[0]:
                best = (a, e["epoch"])
            out[e["epoch"]] = (best[0] - a, best[0], best[1])
    return out


def stop_at_step(mp, step):
    """Request a graceful stop at the first heartbeat at or after optimizer step ``step``."""
    stops = []

    class Interrupt(GracefulInterrupt):
        def __enter__(self):
            stops.append(self)
            return super().__enter__()

    heartbeat = Run.heartbeat

    def beat(self, force=False, **progress):
        if stops and progress.get("step", -1) >= step:
            stops[-1].request("test")
        return heartbeat(self, force=force, **progress)

    mp.setattr(train, "GracefulInterrupt", Interrupt)
    mp.setattr(Run, "heartbeat", beat)


def test_update_rules():
    st = ema_drop_new()
    seq = [(1, 0.80), (2, 0.82), (3, 0.81), (4, 0.82), (5, 0.79), (6, float("nan")), (7, 0.83)]
    got = [ema_drop_update(st, "ema1", e, a) for e, a in seq]
    want = [(0.0, 0.80, 1), (0.0, 0.82, 2), (0.82 - 0.81, 0.82, 2),
            (0.0, 0.82, 2),  # a tie keeps the earlier epoch
            (0.82 - 0.79, 0.82, 2),
            (None, 0.82, 2),  # a non-finite readout has no drop and leaves the peak
            (0.0, 0.83, 7)]
    assert [(g["auc_ema1_drop"], g["auc_ema1_peak"], g["auc_ema1_peak_epoch"]) for g in got] == want
    assert st == {"peak": 0.83, "peak_epoch": 7, "drop": 0.0, "epoch": 7}
    assert ema_drop_state(seq) == st  # the rebuild from logged readouts
    assert ema_drop_summary({"ema1": st}, ["ema1"]) == {"auc_ema1_drop": 0.0, "auc_ema1_drop_epoch": 7,
                                                         "auc_ema1_peak": 0.83, "auc_ema1_peak_epoch": 7}
    first = ema_drop_new()
    assert ema_drop_update(first, "ema5", 3, float("nan")) == {"auc_ema5_drop": None, "auc_ema5_peak": None,
                                                                "auc_ema5_peak_epoch": None}
    assert first == {"peak": None, "peak_epoch": None, "drop": None, "epoch": 3}
    assert ema_drop_summary({"ema5": ema_drop_new()}, ["ema5"]) == {
        "auc_ema5_drop": None, "auc_ema5_drop_epoch": None, "auc_ema5_peak": None, "auc_ema5_peak_epoch": None}


@pytest.mark.parametrize("cadence", [1, 2])
def test_the_drop_at_every_readout(tiny_project, cadence):
    assert train.main(BASE + EMA + every(cadence) + ON + ["train.max_epochs=8", "experiment.name=r"]) == 0
    rec = one_run(tiny_project, "r")
    assert [e["epoch"] for e in rec.evals] == list(range(1, 9))
    state = ckpt(rec)["state"]["ema_drop"]
    for name in NAMES:
        want = recompute(rec, name)
        assert 1 < len(want) <= 8 and (len(want) == 8) == (cadence == 1)
        for e in rec.evals:
            got = tuple(e.get(f"auc_{name}_{f}") for f in FIELDS)
            assert got == (want.get(e["epoch"]) or (None, None, None)), (name, e["epoch"])
        last = max(want)
        drop, peak, peak_epoch = want[last]
        assert {k: rec.summary[f"auc_{name}_{k}"] for k in ("drop", "drop_epoch", "peak", "peak_epoch")} == \
            {"drop": drop, "drop_epoch": last, "peak": peak, "peak_epoch": peak_epoch}
        assert state[name] == {"peak": peak, "peak_epoch": peak_epoch, "drop": drop, "epoch": last}
        # the peak is the kept EMA's readout (runtime.ema_keep_best: a tie keeps the earlier epoch there too)
        assert rec.summary["ema"]["best"][name]["auc"] == peak
        assert rec.summary["ema"]["best"][name]["epoch"] == peak_epoch
    # the test bites: some readout lies below its EMA's best
    assert any((e.get(f"auc_{n}_drop") or 0.0) > 0.0 for e in rec.evals for n in NAMES)


def test_a_resumed_run_keeps_the_drop(tiny_project, monkeypatch):
    args = BASE + EMA + every(1) + ["train.max_epochs=8", "optim.lr=0.5"]
    assert train.main(args + ["experiment.name=ref"]) == 0
    ref = one_run(tiny_project, "ref")
    with monkeypatch.context() as mp:
        stop_at_step(mp, 101)  # inside epoch 5, after the readouts of epochs 1-4
        assert train.main(args + ["experiment.name=cut"]) == 3
    st = ckpt(one_run(tiny_project, "cut"))["state"]
    assert (st["epoch"], st["batch"]) == (4, 5) and all(st["ema_drop"][n]["epoch"] == 4 for n in NAMES)
    # what makes the test bite: some EMA's final peak is already in last.pt at the stop
    assert any(ref.summary[f"auc_{n}_peak_epoch"] <= 4 for n in NAMES)
    assert train.main(args + ["experiment.name=cut"]) == 0
    cut = one_run(tiny_project, "cut")
    assert cut.status["resumes"] == 1
    assert drop_view(cut) == drop_view(ref) and summary_drop(cut) == summary_drop(ref)
    assert ckpt(cut)["state"]["ema_drop"] == ckpt(ref)["state"]["ema_drop"]
    assert not any(e.get("event") == "ema_drop_restart" for e in cut.events)


def test_a_checkpoint_without_the_bookkeeping(tiny_project, monkeypatch):
    # a run stopped under the code of before I006 (no state["ema_drop"] in last.pt) and resumed under this one: the
    # readouts of its epochs are rebuilt from its metrics.jsonl
    args = BASE + EMA + every(1) + ["train.max_epochs=8", "optim.lr=0.5"]
    assert train.main(args + ["experiment.name=ref"]) == 0
    ref = one_run(tiny_project, "ref")
    assert any(ref.summary[f"auc_{n}_peak_epoch"] <= 4 for n in NAMES)  # the rebuild matters

    def cut_without_bookkeeping(name):
        with monkeypatch.context() as mp:
            stop_at_step(mp, 101)
            assert train.main(args + [f"experiment.name={name}"]) == 3
        path = one_run(tiny_project, name).path / "checkpoints" / "last.pt"
        payload = torch.load(path, weights_only=True)
        del payload["state"]["ema_drop"]
        torch.save(payload, path)

    cut_without_bookkeeping("old")
    assert train.main(args + ["experiment.name=old"]) == 0
    old = one_run(tiny_project, "old")
    assert drop_view(old) == drop_view(ref) and summary_drop(old) == summary_drop(ref)
    assert not any(e.get("event") == "ema_drop_restart" for e in old.events)
    # logs that cannot be read: the bookkeeping restarts at the resume, says so, and training goes on unchanged
    cut_without_bookkeeping("broken")

    def unreadable(path):
        raise OSError("unreadable")

    with monkeypatch.context() as mp:
        mp.setattr(train, "load_run", unreadable)
        assert train.main(args + ["experiment.name=broken"]) == 0
    broken = one_run(tiny_project, "broken")
    (event,) = [e for e in broken.events if e.get("event") == "ema_drop_restart"]
    assert event["epoch"] == 4 and event["reason"] == "OSError: unreadable"
    live = ("epoch", "step", "auc", "loss", "auc_ema1", "auc_ema2", *NORMS)
    assert [{k: e[k] for k in live} for e in broken.evals] == [{k: e[k] for k in live} for e in ref.evals]
    first = [e for e in broken.evals if e["epoch"] == 5][0]
    assert all((first[f"auc_{n}_drop"], first[f"auc_{n}_peak_epoch"]) == (0.0, 5) for n in NAMES)


def test_a_continuation_starts_afresh(tiny_project):
    assert train.main(BASE + EMA + every(1) + ["experiment.name=src", "train.max_epochs=2"]) == 0
    src = one_run(tiny_project, "src")
    init = f"+train.init_from={src.path.relative_to(tiny_project).as_posix()}"
    assert train.main(BASE + EMA + every(1) + ["experiment.name=cont", "train.max_epochs=6", init]) == 0
    cont = one_run(tiny_project, "cont")
    read = [e for e in cont.evals if "auc_ema1" in e]
    assert [e["epoch"] for e in read] == [3, 4, 5, 6]
    for name in NAMES:
        assert (read[0][f"auc_{name}_drop"], read[0][f"auc_{name}_peak_epoch"]) == (0.0, 3)
        assert all(e[f"auc_{name}_peak_epoch"] >= 3 for e in read)
        assert cont.summary[f"auc_{name}_peak_epoch"] >= 3


def test_weight_norms_at_every_epoch_and_no_drop_without_emas(tiny_project):
    assert train.main(BASE + ["experiment.name=w", "train.max_epochs=3"]) == 0
    rec = one_run(tiny_project, "w")
    assert len(rec.evals) == 3 and all(set(NORMS) <= e.keys() for e in rec.evals)
    assert len({e["weight_norm_h1"] for e in rec.evals}) == 3  # they move with training
    model = build_model(28, rec.config["model"])
    model.load_state_dict(ckpt(rec)["model"])  # the weights of the last epoch's evaluation
    want = {"weight_norm_h1": model.blocks[0].linear.weight, "weight_norm_h2": model.blocks[1].linear.weight,
            "weight_norm_out": model.out.weight}
    assert {k: rec.evals[-1][k] for k in NORMS} == {k: torch.linalg.vector_norm(w).item() for k, w in want.items()}
    # no EMA, no drop
    assert not any(k.startswith("auc_ema") for e in rec.evals for k in e)
    assert not any(k.startswith("auc_ema") for k in rec.summary)
    assert "ema_drop" not in ckpt(rec)["state"]


def test_reading_the_norms_changes_nothing():
    torch.manual_seed(5)
    model = build_model(28, {"widths": [8, 8, 8], "activation": "silu", "norm": "batch", "dropout": 0.1})
    model.train()
    before, rng = copy.deepcopy(model.state_dict()), torch.get_rng_state()
    norms = weight_norms(model)
    assert list(norms) == weight_norm_names(model) == ["weight_norm_h1", "weight_norm_h2", "weight_norm_h3",
                                                       "weight_norm_out"]
    assert all(type(v) is float and v > 0 for v in norms.values())
    after = model.state_dict()
    assert after.keys() == before.keys() and all(torch.equal(after[k], before[k]) for k in before)
    assert torch.equal(torch.get_rng_state(), rng) and model.training
    assert all(p.grad is None for p in model.parameters())


def test_the_readings_leave_training_bit_identical(tiny_project, monkeypatch):
    # the norms and the drop are read at every epoch; with both readings off the training is the same
    args = BASE + EMA + every(1) + ["train.max_epochs=4", "+model.dropout=0.1"]
    assert train.main(args + ["experiment.name=read"]) == 0
    with monkeypatch.context() as mp:
        mp.setattr(train, "weight_norms", lambda model: {})
        mp.setattr(train, "ema_drop_update", lambda st, name, epoch, auc: {})
        assert train.main(args + ["experiment.name=unread"]) == 0
    on, off = one_run(tiny_project, "read"), one_run(tiny_project, "unread")
    x, y = ckpt(on), ckpt(off)
    assert x.keys() == y.keys() == {"model", "optimizer", "rng", "state", "ema"}
    assert same(without(x, "state"), without(y, "state"))
    assert same(without(x["state"], "samples_per_s", "ema_drop"), without(y["state"], "samples_per_s", "ema_drop"))
    extra = (*TIMING, *NORMS, *(f"auc_{n}_{f}" for n in NAMES for f in FIELDS))
    assert [without(e, *extra) for e in on.evals] == [without(e, *extra) for e in off.evals]
    assert [without(m, *TIMING) for m in on.train] == [without(m, *TIMING) for m in off.train] != []
    assert all(set(NORMS) <= e.keys() for e in on.evals) and not any(set(NORMS) & e.keys() for e in off.evals)

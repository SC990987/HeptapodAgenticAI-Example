"""runtime.ema_keep_best: each weight EMA kept at its best readout (CPU, synthetic data)."""
import copy
import json
import math

import numpy as np
import pytest
import torch

from labmind.checkpoint import CheckpointManager
from labmind.interrupt import GracefulInterrupt
from labmind.project import find_project
from labmind.tracking import Run
from labmind.tracking.runs import load_run, select_runs
from higgs import evaluate, train
from higgs.ema import WeightEMA
from higgs.evaluate import checkpoint_file, evaluate_run

BASE = ["--config", "configs/tiny.yaml"]  # 24 steps per epoch, a train log (and heartbeat) every 5 steps
EMA = ["+train.ema_windows_epochs=[1, 2]", "+train.ema_every_steps=4"]  # EMAs of 1 and 2 epochs
ON = ["+runtime.ema_keep_best=true"]
DROPOUT = ["+model.dropout=0.1"]  # draws from the global torch generator at every training step
NAMES = ("ema1", "ema2")
EMA_KEYS = tuple(f"{m}_{n}" for m in ("auc", "loss") for n in NAMES)
TIMING = ("samples_per_s", "evaluated_at", "t")
# the training state's entries that only the EMA readouts decide: the throughput log, the kept EMAs' record and
# I006's drop bookkeeping
READOUT_STATE = ("samples_per_s", "ema_best", "ema_drop")


def every(k):
    return [f"+runtime.ema_eval_every_epochs={k}"]


def one_run(project, experiment):
    (path,) = select_runs(project / "runs", [experiment])
    return load_run(path)


def ckpt(rec, name="last"):
    return torch.load(rec.path / "checkpoints" / f"{name}.pt", weights_only=True)


def evals_by_epoch(rec):
    return {e["epoch"]: e for e in rec.evals if e.get("split") == "val"}


def eval_json(rec, stem):
    return {k: v for k, v in json.loads((rec.path / "eval" / f"{stem}.json").read_text()).items() if k not in TIMING}


def files(rec):
    return {p.relative_to(rec.path).as_posix() for p in rec.path.rglob("*") if p.is_file()}


def without(d, *keys):
    return {k: v for k, v in d.items() if k not in keys}


def same(x, y):
    """Bit-identical nested checkpoint content: tensors by dtype, shape and value, everything else by ==."""
    if isinstance(x, torch.Tensor):
        return isinstance(y, torch.Tensor) and x.dtype == y.dtype and x.shape == y.shape and torch.equal(x, y)
    if isinstance(x, dict):
        return isinstance(y, dict) and x.keys() == y.keys() and all(same(x[k], y[k]) for k in x)
    if isinstance(x, (list, tuple)):
        return type(x) is type(y) and len(x) == len(y) and all(same(a, b) for a, b in zip(x, y))
    return x == y


def assert_same_training(a, b):
    """last.pt (model, optimizer, EMA state, every generator state; the training state except the best-EMA record,
    I006's drop bookkeeping and the throughput log), the live weights' best.pt, every live-weight metric and every
    training-loss log line."""
    x, y = ckpt(a), ckpt(b)
    assert x.keys() == y.keys() == {"model", "optimizer", "rng", "state", "ema"}
    assert same(without(x, "state"), without(y, "state"))
    assert same(without(x["state"], *READOUT_STATE), without(y["state"], *READOUT_STATE))
    assert same(ckpt(a, "best"), ckpt(b, "best"))
    live = ("epoch", "step", "auc", "loss", "objective", "lr", "momentum")
    assert [{k: e[k] for k in live} for e in a.evals] == [{k: e[k] for k in live} for e in b.evals]
    assert [without(m, *TIMING) for m in a.train] == [without(m, *TIMING) for m in b.train] != []


def stop_at_step(mp, step):
    """Request a graceful stop at the first heartbeat at or after optimizer step ``step``: inside an epoch at a
    train-log interval (last.pt written mid-epoch), or at an epoch end (after that epoch's last.pt)."""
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


def test_switch_leaves_training_bit_identical(tiny_project):
    # (a) with dropout, a random number drawn by a best-EMA checkpoint save would change every later dropout mask,
    # so the weights, and the generator states saved in last.pt
    common = BASE + EMA + every(1) + DROPOUT + ["train.max_epochs=8"]
    assert train.main(common + ["experiment.name=without"]) == 0
    assert train.main(common + ON + ["experiment.name=with"]) == 0
    off, on = one_run(tiny_project, "without"), one_run(tiny_project, "with")
    assert off.config_hash == on.config_hash  # a runtime key: the run id does not change
    assert_same_training(off, on)
    assert "ema_best" not in ckpt(off)["state"] and sorted(ckpt(on)["state"]["ema_best"]) == list(NAMES)
    # the same EMA readouts (every epoch at this cadence), EMAs at the stop and validation files
    assert len(off.evals) == 8 and [{k: e[k] for k in EMA_KEYS} for e in off.evals] == \
        [{k: e[k] for k in EMA_KEYS} for e in on.evals]
    for name in NAMES:
        assert same(ckpt(off, name), ckpt(on, name)) and eval_json(off, f"val@{name}") == eval_json(on, f"val@{name}")
    assert eval_json(off, "val") == eval_json(on, "val")
    # the switch adds only the best-EMA checkpoints and the summary entry
    assert off.summary["ema"] == without(on.summary["ema"], "best")
    assert files(on) - files(off) == {f"checkpoints/{n}_best.pt" for n in NAMES} and files(off) <= files(on)


def test_readout_cadence_leaves_training_bit_identical(tiny_project):
    # (b) E019 read its EMAs every 5 epochs without the switch; the final model reads them every epoch with it
    common = BASE + EMA + DROPOUT + ["train.max_epochs=8"]
    assert train.main(common + every(5) + ["experiment.name=every5"]) == 0
    assert train.main(common + every(1) + ["experiment.name=every1"]) == 0
    assert train.main(common + every(1) + ON + ["experiment.name=every1-best"]) == 0
    e5, e1, e1b = (one_run(tiny_project, n) for n in ("every5", "every1", "every1-best"))
    assert e5.config_hash == e1.config_hash == e1b.config_hash
    assert_same_training(e5, e1)
    assert_same_training(e5, e1b)
    assert all(same(ckpt(e5, n), ckpt(e1b, n)) for n in NAMES)  # the EMAs at the stop
    # every 5 epochs, at the live weights' new bests and at the stop; the same values where both runs read
    read5 = [e for e in e5.evals if "auc_ema1" in e]
    assert {1, 5, 8} <= {e["epoch"] for e in read5} and len(read5) < 8
    ev1 = evals_by_epoch(e1)
    assert all(e[k] == ev1[e["epoch"]][k] for e in read5 for k in EMA_KEYS)


@pytest.mark.parametrize("cadence", [1, 3])
def test_each_ema_is_kept_at_its_best_readout(tiny_project, cadence):
    assert train.main(BASE + EMA + every(cadence) + ON + ["experiment.name=kb", "train.max_epochs=8"]) == 0
    rec = one_run(tiny_project, "kb")
    readouts = [e for e in rec.evals if "auc_ema1" in e]
    assert (len(readouts) == 8) if cadence == 1 else (3 < len(readouts) < 8)
    for name in NAMES:
        top = readouts[int(np.argmax([e[f"auc_{name}"] for e in readouts]))]  # first maximum: ties keep the earlier
        best = {"epoch": top["epoch"], "auc": top[f"auc_{name}"], "loss": top[f"loss_{name}"]}
        assert rec.summary["ema"]["best"][name] == best == ckpt(rec)["state"]["ema_best"][name]
        saved = ckpt(rec, f"{name}_best")
        assert (saved["epoch"], saved["val_auc"], saved["val_loss"]) == (best["epoch"], best["auc"], best["loss"])
        assert (saved["window_epochs"], saved["start_epoch"]) == (float(name[3:]), 0)
    # (d) `python -m higgs.evaluate <run> --checkpoint ema1_best --split val` reproduces the readout logged at the
    # saved epoch (auc_ema1, loss_ema1); ema2_best through evaluate_run
    assert evaluate.main([rec.run_id, "--checkpoint", "ema1_best", "--split", "val", "--device", "cpu"]) == 0
    outputs = {"ema1": eval_json(rec, "val@ema1_best"),
               "ema2": evaluate_run(rec.path, "val", checkpoint="ema2_best", device="cpu")}
    ev = evals_by_epoch(rec)
    for name, out in outputs.items():
        epoch = rec.summary["ema"]["best"][name]["epoch"]
        assert (out["checkpoint"], out["epoch"]) == (f"{name}_best", epoch)
        assert out["auc"] == pytest.approx(ev[epoch][f"auc_{name}"], abs=1e-6)
        assert out["loss"] == pytest.approx(ev[epoch][f"loss_{name}"], abs=1e-6)
        assert np.load(rec.path / "eval" / f"val@{name}_best_scores.npz")["score"].shape == (400,)
    # an EMA that peaked before the last epoch: its _best checkpoint holds its weights at that epoch, which a run
    # stopped there saves as its EMA at the stop (the schedules here do not depend on train.max_epochs)
    early = [(n, b["epoch"]) for n, b in rec.summary["ema"]["best"].items() if b["epoch"] < 8]
    assert early, "every EMA peaked at the last epoch: the test cannot tell a best from a final checkpoint"
    name, epoch = early[0]
    assert train.main(BASE + EMA + ["experiment.name=short", f"train.max_epochs={epoch}"]) == 0
    assert same(ckpt(rec, f"{name}_best")["model"], ckpt(one_run(tiny_project, "short"), name)["model"])
    assert not same(ckpt(rec, f"{name}_best")["model"], ckpt(rec, name)["model"])


def test_ties_keep_the_earlier_epoch(tiny_project):
    # lr 0 without the schedule's 1e-6 floor: the weights, and so every EMA, never move; every readout ties
    assert train.main(BASE + EMA + every(1) + ON + ["experiment.name=flat", "optim.lr=0.0",
                                                    "schedule.lr.min_lr=0.0"]) == 0
    rec = one_run(tiny_project, "flat")
    ev = evals_by_epoch(rec)
    assert sorted(ev) == [1, 2, 3, 4]
    for name in NAMES:
        assert len({ev[e][f"auc_{name}"] for e in ev}) == 1
        assert rec.summary["ema"]["best"][name]["epoch"] == ckpt(rec, f"{name}_best")["epoch"] == 1


def test_keep_ema_bests_rule(tmp_path):
    torch.manual_seed(0)
    model = torch.nn.Linear(3, 1)
    ema = WeightEMA(model.parameters(), [1, 2], steps_per_epoch=10, every_steps=1)
    ema_model, ckpts, bests = copy.deepcopy(model), CheckpointManager(tmp_path), {}
    aucs = [(0.70, math.nan), (0.75, 0.60), (0.75, 0.65), (0.74, 0.65)]  # (ema1, ema2) readouts at epochs 1-4
    improved, vectors = [], []
    for epoch, pair in enumerate(aucs, 1):
        with torch.no_grad():
            model.weight.add_(1.0)
        ema.update()
        vectors.append([ema.vector(i).clone() for i in range(2)])
        readout = {n: (1.0 - a, None, a) for n, a in zip(ema.names, pair)}
        improved.append(train.keep_ema_bests(ema, ema_model, model, readout, bests, epoch, ckpts))
    # strictly higher only (a tie keeps the earlier epoch); a NaN readout is never a best
    assert improved == [["ema1"], ["ema1", "ema2"], ["ema2"], []]
    assert bests == {"ema1": {"epoch": 2, "auc": 0.75, "loss": 1.0 - 0.75},
                     "ema2": {"epoch": 3, "auc": 0.65, "loss": 1.0 - 0.65}}
    for i, (name, epoch) in enumerate((("ema1", 2), ("ema2", 3))):  # each EMA's own weights at its best epoch
        saved = ckpts.load(f"{name}_best")
        assert saved["epoch"] == epoch and saved["window_epochs"] == ema.windows[i]
        assert torch.equal(torch.cat([saved["model"]["weight"].reshape(-1), saved["model"]["bias"]]),
                           vectors[epoch - 1][i])


def test_resume_ends_with_the_same_bests(tiny_project, monkeypatch):
    # (c) the best-EMA state is in last.pt, and an interrupted and resumed run ends with the same ema<k>_best.pt and
    # summary entry as an uninterrupted one
    args = BASE + EMA + every(1) + ON + DROPOUT + ["train.max_epochs=6"]
    # from scratch: stopped at the end of epoch 4 (step 96), and inside epoch 5 (step 101 = batch 5)
    pairs = [("ref", "cut-end", 96, (4, 0)), ("ref", "cut-mid", 101, (4, 5))]
    assert train.main(args + ["experiment.name=ref"]) == 0
    # a continuation (epochs 3-6) of a run without the switch (runtime keys may differ), stopped inside epoch 5
    assert train.main(BASE + EMA + DROPOUT + ["experiment.name=src", "train.max_epochs=2"]) == 0
    src = one_run(tiny_project, "src")
    init = f"+train.init_from={src.path.relative_to(tiny_project).as_posix()}"
    assert train.main(args + ["experiment.name=cref", init]) == 0
    pairs.append(("cref", "ccut", 101, (4, 5)))
    for ref_name, cut_name, step, at in pairs:
        extra = [init] if cut_name == "ccut" else []
        with monkeypatch.context() as mp:
            stop_at_step(mp, step)
            assert train.main(args + extra + [f"experiment.name={cut_name}"]) == 3
        st = ckpt(one_run(tiny_project, cut_name))["state"]
        assert (st["epoch"], st["batch"]) == at and sorted(st["ema_best"]) == list(NAMES)
        # what makes the test bite: some EMA's final best is already in last.pt at the stop, and later readouts are
        # lower, so a resumed run that lost the best-so-far state would end with a later epoch
        final = one_run(tiny_project, ref_name).summary["ema"]["best"]
        assert any(st["ema_best"][n] == final[n] for n in NAMES)
        assert train.main(args + extra + [f"experiment.name={cut_name}"]) == 0
    for ref_name, cut_name, _, _ in pairs:
        ref, cut = one_run(tiny_project, ref_name), one_run(tiny_project, cut_name)
        assert ref.config_hash == cut.config_hash and cut.status["resumes"] == 1
        assert_same_training(ref, cut)
        assert ckpt(ref)["state"]["ema_best"] == ckpt(cut)["state"]["ema_best"]
        assert all(same(ckpt(ref, f"{n}_best"), ckpt(cut, f"{n}_best")) for n in NAMES)
        assert ref.summary["ema"] == cut.summary["ema"]
        assert [{k: e.get(k) for k in EMA_KEYS} for e in ref.evals] == [{k: e.get(k) for k in EMA_KEYS}
                                                                          for e in cut.evals]
    # the continuation's EMAs, and so their bests, start at its own first epoch
    cref = one_run(tiny_project, "cref")
    assert cref.summary["ema"]["start_epoch"] == 2
    assert all(b["epoch"] > 2 for b in cref.summary["ema"]["best"].values())


def test_a_resume_that_changes_the_switch_is_refused(tiny_project, monkeypatch):
    # a runtime key could change between sessions of one run; after the first readout that would leave a best that
    # missed readouts (off -> on) or ema<k>_best.pt files that silently stop (on -> off)
    args = BASE + EMA + every(1)
    cases = [("on-off", ON, [], 29, "is off, but this run's EMAs were read with it on up to epoch 1"),
             ("off-on", [], ON, 29, "is on, but this run's EMAs were read with it off up to epoch 1"),
             ("early", [], ON, 5, None)]  # inside epoch 1, before any readout: nothing is lost
    assert train.main(args + ON + ["experiment.name=straight"]) == 0
    for name, first, then, step, refusal in cases:
        exp = [f"experiment.name={name}"]
        with monkeypatch.context() as mp:
            stop_at_step(mp, step)
            assert train.main(args + first + exp) == 3
        if refusal is None:
            assert train.main(args + then + exp) == 0
            best = one_run(tiny_project, name).summary["ema"]["best"]
            assert best == one_run(tiny_project, "straight").summary["ema"]["best"] and sorted(best) == list(NAMES)
            continue
        with pytest.raises(RuntimeError, match=refusal):
            train.main(args + then + exp)
        assert train.main(args + first + exp + ["--retry-failed"]) == 0  # the run goes on with its own setting
        assert ("best" in one_run(tiny_project, name).summary["ema"]) == bool(first)


def test_config_checks(tiny_project):
    with pytest.raises(ValueError, match="needs train.ema_windows_epochs"):
        train.main(BASE + ON + ["experiment.name=noema"])
    with pytest.raises(ValueError, match="true or false"):
        train.main(BASE + EMA + ["experiment.name=notbool", "+runtime.ema_keep_best=1"])


def test_evaluate_ema1_best_on_the_test_split_is_ledgered(tiny_project):
    # (e) the test split of a temporary project: its own ledger, never the real one
    assert [checkpoint_file(c) for c in ("ema5_best", "ema0p5_best", "ema20", "best")] == \
        ["ema5_best", "ema0p5_best", "ema20", "best"]
    for bad in ("ema_best", "ema5best", "ema5_best_best", "best_ema5", "ema5_final"):
        with pytest.raises(ValueError, match="unknown checkpoint"):
            checkpoint_file(bad)
    assert train.main(BASE + EMA + every(1) + ON + ["experiment.name=kb"]) == 0
    rec = one_run(tiny_project, "kb")
    assert find_project(rec.path).root.resolve() == tiny_project.resolve()
    out = evaluate_run(rec.path, "test", checkpoint="ema1_best", reason="unit test: ema1_best", device="cpu")
    assert out["epoch"] == rec.summary["ema"]["best"]["ema1"]["epoch"]
    assert out["test_accesses"] == {"this_run_before": 0, "project_total": 1}
    assert {"test@ema1_best.json", "test@ema1_best_scores.npz"} <= {p.name for p in (rec.path / "eval").iterdir()}
    assert eval_json(rec, "test@ema1_best")["checkpoint"] == "ema1_best"
    assert not (rec.path / "eval" / "test.json").exists()  # the final model's results are not touched
    (entry,) = [json.loads(line) for line in
                (tiny_project / "memory" / "experiments" / "test_ledger.jsonl").read_text().splitlines()]
    assert (entry["run_id"], entry["split"], entry["checkpoint"]) == (rec.run_id, "test", "ema1_best")
    # a run without the switch has no _best checkpoints
    assert train.main(BASE + EMA + ["experiment.name=plain"]) == 0
    with pytest.raises(ValueError, match="runtime.ema_keep_best not set"):
        evaluate_run(one_run(tiny_project, "plain").path, "val", checkpoint="ema1_best", device="cpu")

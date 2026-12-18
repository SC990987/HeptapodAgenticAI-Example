"""I006: AdamW's weight decay set apart for the hidden weight matrices and the output layer's, and the corrected (AdamC)
schedule of the hidden matrices' decay (optim.weight_decay_hidden, optim.weight_decay_output,
optim.weight_decay_schedule; CPU, synthetic data).

Without the keys the optimizer is the one of before: two groups, and the run ids of every existing config unchanged
(tests/test_configs.py pins them). With them the weight matrices form a hidden and an output group, in the parameters'
order, so a split into equal values trains bit-identically to one group; each group decays with its own value; the
corrected schedule sets the hidden group's decay to weight_decay_hidden x lr_t / optim.lr at every step (AdamW's
shrink per step lr_t**2 x weight_decay_hidden / optim.lr), logs it with the learning rate, and resumes bit-identically.
"""
import json
import textwrap

import pytest
import torch
import yaml
from torch.optim.optimizer import register_optimizer_step_pre_hook

from labmind.interrupt import GracefulInterrupt
from labmind.tracking import Run
from labmind.tracking.runs import load_run, select_runs
from higgs import train
from higgs.model import build_model

STEPS_PER_EPOCH, EPOCHS = 24, 4  # 1,200 training rows in batches of 50
LR, WD = 4.0e-3, 2.0e-2
# E035's network and optimizer (BatchNorm before each SiLU, AdamW, cosine with one warm-up epoch), scaled down, with
# dropout so that the generator states are compared too
CONFIG = textwrap.dedent(f"""\
    experiment:
      name: wd
    seed: 3
    data:
      root: data/processed
      protocol: ranges
      ranges: {{train: [0, 1200], val: [1200, 1600], test: [1600, 2000]}}
      features: all
    model:
      widths: [16, 16, 16]
      activation: silu
      init: torch
      norm: batch
      dropout: 0.1
      residual: false
    optim:
      name: adamw
      lr: {LR}
      betas: [0.9, 0.999]
      weight_decay: {WD}
      l2_coeff: 0.0
    schedule:
      lr: {{kind: cosine, warmup_epochs: 1, min_lr: 1.0e-5}}
      momentum: {{kind: constant}}
    train:
      batch_size: 50
      max_epochs: {EPOCHS}
      early_stopping: {{monitor: val_loss, patience: 10, min_rel_improvement: 1.0e-5, min_epochs: {EPOCHS}}}
      select: final
    eval:
      significance: {{n_signal: 100, n_background: 1000, rel_background_uncertainty: 0.05, min_background_mc: 20}}
    runtime: {{device: cpu, log_every_steps: 5, checkpoint_every_minutes: 10}}
    """)
EQUAL = [f"+optim.weight_decay_hidden={WD}", f"+optim.weight_decay_output={WD}"]
CORRECTED = ["+optim.weight_decay_schedule=corrected"]
HIDDEN = [f"blocks.{i}.linear.weight" for i in range(3)]
OUTPUT = ["out.weight"]
TIMING = ("t", "samples_per_s", "evaluated_at")


@pytest.fixture
def wd_project(tiny_project):
    (tiny_project / "configs" / "wd.yaml").write_text(CONFIG)
    return tiny_project


def train_run(project, name, extra=(), code=0):
    assert train.main(["--config", "configs/wd.yaml", f"experiment.name={name}", *extra]) == code
    (path,) = select_runs(project / "runs", [name])
    return load_run(path)


def ckpt(rec, name="last"):
    return torch.load(rec.path / "checkpoints" / f"{name}.pt", weights_only=True)


def same(x, y):
    """Bit-identical nested content: tensors by dtype, shape and value, everything else by ==."""
    if isinstance(x, torch.Tensor):
        return isinstance(y, torch.Tensor) and x.dtype == y.dtype and x.shape == y.shape and torch.equal(x, y)
    if isinstance(x, dict):
        return isinstance(y, dict) and x.keys() == y.keys() and all(same(x[k], y[k]) for k in x)
    if isinstance(x, (list, tuple)):
        return type(x) is type(y) and len(x) == len(y) and all(same(a, b) for a, b in zip(x, y))
    return x == y


def without(d, *keys):
    return {k: v for k, v in d.items() if k not in keys}


def cfg_optim(**keys):
    return {**yaml.safe_load(CONFIG)["optim"], **keys}


def tiny_model():
    torch.manual_seed(0)
    return build_model(28, yaml.safe_load(CONFIG)["model"])


def group_names(model, opt):
    names = {id(p): n for n, p in model.named_parameters()}
    return [[names[id(p)] for p in g["params"]] for g in opt.param_groups]


def others(model):
    return [n for n, _ in model.named_parameters() if n not in HIDDEN + OUTPUT]


def assert_same_training(a, b, same_groups=True):
    """last.pt (model, optimizer state, generator states, training state but the throughput log), every training-loss
    line and every validation record, eval/val.json and summary.json (timings aside)."""
    x, y = ckpt(a), ckpt(b)
    assert x.keys() == y.keys() == {"model", "optimizer", "rng", "state"}
    assert same(x["model"], y["model"]) and same(x["rng"], y["rng"])
    assert same(x["optimizer"]["state"], y["optimizer"]["state"])
    if same_groups:
        assert same(x["optimizer"], y["optimizer"])
    assert same(without(x["state"], "samples_per_s"), without(y["state"], "samples_per_s"))
    assert [without(m, *TIMING) for m in a.train] == [without(m, *TIMING) for m in b.train] != []
    assert [without(e, *TIMING) for e in a.evals] == [without(e, *TIMING) for e in b.evals] != []
    va, vb = (json.loads((r.path / "eval" / "val.json").read_text()) for r in (a, b))
    assert without(va, *TIMING) == without(vb, *TIMING)
    skip = (*TIMING, "session_seconds", "samples_per_second", "active_seconds")
    assert without(a.summary, *skip) == without(b.summary, *skip)


# --- the groups ------------------------------------------------------------------------------------------------------


def test_without_the_keys_the_optimizer_is_the_one_of_before():
    model = tiny_model()
    for keys in ({}, {"weight_decay_hidden": None, "weight_decay_output": None, "weight_decay_schedule": None}):
        assert train.weight_decay_split(cfg_optim(**keys)) is None
        opt, l2_in_loss = train.make_optimizer(model, cfg_optim(**keys))
        assert group_names(model, opt) == [HIDDEN + OUTPUT, others(model)] and not l2_in_loss
        assert [g["weight_decay"] for g in opt.param_groups] == [WD, 0.0]
        assert all("decay_group" not in g for g in opt.param_groups)
    opt, _ = train.make_optimizer(model, {"name": "sgd", "lr": 0.05, "momentum": 0.9, "l2_coeff": 1.0e-5})
    assert group_names(model, opt) == [HIDDEN + OUTPUT, others(model)]
    assert [g["weight_decay"] for g in opt.param_groups] == [2.0e-5, 0.0]


@pytest.mark.parametrize("keys,split", [
    ({"weight_decay_hidden": 0.08}, {"hidden": 0.08, "output": WD, "schedule": "constant"}),
    ({"weight_decay_output": 0.08}, {"hidden": WD, "output": 0.08, "schedule": "constant"}),
    ({"weight_decay_hidden": 0.08, "weight_decay_output": 0}, {"hidden": 0.08, "output": 0.0, "schedule": "constant"}),
    ({"weight_decay_schedule": "corrected"}, {"hidden": WD, "output": WD, "schedule": "corrected"}),
    ({"weight_decay_schedule": "constant", "weight_decay_hidden": None}, {"hidden": WD, "output": WD,
                                                                          "schedule": "constant"}),
])
def test_the_groups_and_their_defaults(keys, split):
    got = train.weight_decay_split(cfg_optim(**keys))
    assert got == split and all(type(got[k]) is float for k in ("hidden", "output"))
    model = tiny_model()
    opt, _ = train.make_optimizer(model, cfg_optim(**keys))
    assert group_names(model, opt) == [HIDDEN, OUTPUT, others(model)]
    assert [(g["decay_group"], g["weight_decay"]) for g in opt.param_groups] == \
        [("hidden", split["hidden"]), ("output", split["output"]), ("none", 0.0)]
    # the parameters keep the one-group layout's order, so the optimizer state's indices are the same
    one, _ = train.make_optimizer(model, cfg_optim())
    assert [id(p) for g in opt.param_groups for p in g["params"]] == \
        [id(p) for g in one.param_groups for p in g["params"]]
    assert train.decay_group(opt, "hidden") is opt.param_groups[0]
    # the tags survive a state_dict round trip, which replaces the group dicts: look the groups up after loading
    other, _ = train.make_optimizer(model, cfg_optim())
    fresh, _ = train.make_optimizer(model, cfg_optim(**keys))
    fresh.load_state_dict(opt.state_dict())
    assert train.decay_group(fresh, "output")["weight_decay"] == split["output"]
    assert train.decay_group(fresh, "hidden") is fresh.param_groups[0]
    with pytest.raises(ValueError):
        train.decay_group(other, "hidden")  # the one-group layout has no tags


@pytest.mark.parametrize("keys,message", [
    ({"name": "sgd", "weight_decay_hidden": 0.08}, "AdamW only"),
    ({"name": "sgd", "weight_decay_schedule": "corrected"}, "AdamW only"),
    ({"weight_decay_hidden": -0.01}, "non-negative"),
    ({"weight_decay_output": float("nan")}, "non-negative"),
    ({"weight_decay_output": float("inf")}, "non-negative"),
    ({"weight_decay_hidden": True}, "non-negative"),
    ({"weight_decay_hidden": "0.08"}, "non-negative"),
    ({"weight_decay": -1.0, "weight_decay_schedule": "corrected"}, "non-negative"),  # the default is checked too
    ({"weight_decay_schedule": "cosine"}, "weight_decay_schedule must be one of"),
])
def test_bad_keys_are_refused(keys, message):
    with pytest.raises(ValueError, match=message):
        train.weight_decay_split(cfg_optim(**keys))
    with pytest.raises(ValueError, match=message):
        train.make_optimizer(tiny_model(), cfg_optim(**keys))


def test_main_refuses_bad_keys_before_any_run_directory(wd_project):
    with pytest.raises(ValueError, match="AdamW only"):
        train.main(["--config", "configs/wd.yaml", "optim.name=sgd", "+optim.momentum=0.9",
                    "+optim.weight_decay_hidden=0.08"])
    with pytest.raises(ValueError, match="weight_decay_schedule"):
        train.main(["--config", "configs/wd.yaml", "+optim.weight_decay_schedule=cosine"])
    assert not (wd_project / "runs").exists()


def test_one_step_decays_each_group_by_its_own_value():
    # zero gradients: AdamW's update is then its decoupled decay alone, param x (1 - lr x weight_decay)
    model = tiny_model()
    opt, _ = train.make_optimizer(model, cfg_optim(weight_decay_hidden=0.08, weight_decay_output=0.03))
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    lr = 1.0e-3
    for g in opt.param_groups:
        g["lr"] = lr
    for p in model.parameters():
        p.grad = torch.zeros_like(p)
    opt.step()
    for n, p in model.named_parameters():
        wd = 0.08 if n in HIDDEN else 0.03 if n in OUTPUT else 0.0
        assert torch.equal(p.detach(), before[n].mul(1 - lr * wd) if wd else before[n]), n


# --- the corrected schedule ------------------------------------------------------------------------------------------


def test_corrected_decay_values():
    assert train.corrected_weight_decay(WD, LR, LR) == pytest.approx(WD, rel=1e-15)
    assert train.corrected_weight_decay(WD, LR / 2, LR) == pytest.approx(WD / 2, rel=1e-15)
    assert train.corrected_weight_decay(WD, LR / 24, LR) == pytest.approx(WD / 24, rel=1e-15)
    assert train.corrected_weight_decay(WD, 1.0e-5, LR) == pytest.approx(5.0e-5, rel=1e-15)
    assert train.corrected_weight_decay(WD, 0.0, LR) == 0.0
    for lr in (LR, 1.0e-3, 1.0e-5):  # AdamW's shrink per step, lr x decay, is lr**2 x weight_decay / lr_max
        assert lr * train.corrected_weight_decay(WD, lr, LR) == pytest.approx(lr ** 2 * WD / LR, rel=1e-15)
    # one AdamW step with zero gradients at lr 1e-3: the hidden matrices shrink by 1 - lr**2 x 2e-2 / 4e-3, the
    # output layer's by 1 - lr x 2e-2
    model = tiny_model()
    opt, _ = train.make_optimizer(model, cfg_optim(weight_decay_schedule="corrected"))
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    lr = 1.0e-3
    for g in opt.param_groups:
        g["lr"] = lr
    train.decay_group(opt, "hidden")["weight_decay"] = train.corrected_weight_decay(WD, lr, LR)
    for p in model.parameters():
        p.grad = torch.zeros_like(p)
    opt.step()
    for n in HIDDEN:
        shrink = 1 - lr * train.corrected_weight_decay(WD, lr, LR)
        assert shrink == pytest.approx(1 - lr ** 2 * WD / LR, rel=1e-15)
        assert torch.equal(dict(model.named_parameters())[n].detach(), before[n].mul(shrink))
    assert torch.equal(model.out.weight.detach(), before["out.weight"].mul(1 - lr * WD))


def record_steps():
    """Every optimizer step's groups: [{decay_group: (lr, weight_decay)}] (a global step pre-hook)."""
    seen = []

    def hook(opt, args, kwargs):
        seen.append({g.get("decay_group", i): (g["lr"], g["weight_decay"]) for i, g in enumerate(opt.param_groups)})

    return seen, register_optimizer_step_pre_hook(hook)


def test_corrected_decay_at_every_step(wd_project):
    seen, handle = record_steps()
    try:
        rec = train_run(wd_project, "corrected", CORRECTED)
    finally:
        handle.remove()
    assert len(seen) == STEPS_PER_EPOCH * EPOCHS
    sched = yaml.safe_load(CONFIG)["schedule"]["lr"]
    for step, groups in enumerate(seen):
        lr = train.lr_at(step, step // STEPS_PER_EPOCH, LR, sched, STEPS_PER_EPOCH, EPOCHS)
        assert groups == {"hidden": (lr, WD * lr / LR), "output": (lr, WD), "none": (lr, 0.0)}, step
    # a few steps by value: the first warm-up step, the end of the warm-up (lr 4e-3), the last step
    assert seen[0]["hidden"][1] == pytest.approx(WD / STEPS_PER_EPOCH, rel=1e-12)
    assert seen[STEPS_PER_EPOCH - 1]["hidden"][1] == pytest.approx(WD, rel=1e-12)
    assert seen[-1]["hidden"][1] < WD / 100 and seen[-1]["output"][1] == WD
    post = [s["hidden"][1] for s in seen[STEPS_PER_EPOCH:]]
    assert all(a >= b for a, b in zip(post, post[1:]))  # it decays with the cosine
    # logged with the learning rate it goes with, in every training and validation record
    assert rec.train and rec.evals
    assert all(r["weight_decay_hidden"] == WD * r["lr"] / LR for r in rec.train + rec.evals)
    (event,) = [e for e in rec.events if e.get("event") == "weight_decay_groups"]
    assert {k: event[k] for k in ("hidden", "output", "weight_decay_hidden", "weight_decay_output", "schedule",
                                  "lr_max")} == {"hidden": HIDDEN, "output": OUTPUT, "weight_decay_hidden": WD,
                                                 "weight_decay_output": WD, "schedule": "corrected", "lr_max": LR}


def test_constant_split_at_every_step(wd_project):
    seen, handle = record_steps()
    try:
        rec = train_run(wd_project, "constant", ["+optim.weight_decay_hidden=0.08"])
    finally:
        handle.remove()
    assert len(seen) == STEPS_PER_EPOCH * EPOCHS
    assert all((g["hidden"][1], g["output"][1], g["none"][1]) == (0.08, WD, 0.0) for g in seen)
    assert not any("weight_decay_hidden" in r for r in rec.train + rec.evals)
    (event,) = [e for e in rec.events if e.get("event") == "weight_decay_groups"]
    assert (event["weight_decay_hidden"], event["weight_decay_output"], event["schedule"]) == (0.08, WD, "constant")
    # without the keys: no event, no field
    seen, handle = record_steps()
    try:
        one = train_run(wd_project, "one")
    finally:
        handle.remove()
    assert all(g == {0: (g[0][0], WD), 1: (g[0][0], 0.0)} for g in seen)
    assert not any(e.get("event") == "weight_decay_groups" for e in one.events)
    assert not any("weight_decay_hidden" in r for r in one.train + one.evals)


def test_an_equal_split_trains_bit_identically_to_one_group(wd_project):
    one = train_run(wd_project, "one")
    split = train_run(wd_project, "split", EQUAL)
    assert one.config_hash != split.config_hash  # new config keys: a new run id
    assert_same_training(one, split, same_groups=False)
    assert len(ckpt(one)["optimizer"]["param_groups"]) == 2 and len(ckpt(split)["optimizer"]["param_groups"]) == 3
    # the comparison bites: another value for the output layer changes the training
    other = train_run(wd_project, "other", ["+optim.weight_decay_output=0.08"])
    assert not same(ckpt(one)["model"], ckpt(other)["model"])


def stop_at_step(mp, step):
    """Request a graceful stop at the first heartbeat at or after optimizer step ``step`` (a train-log interval)."""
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


@pytest.mark.parametrize("step,at", [(15, (0, 15)), (48, (2, 0)), (58, (2, 10))])
def test_the_corrected_schedule_resumes_bit_identically(wd_project, monkeypatch, step, at):
    # inside the warm-up, at an epoch end, and inside the cosine
    ref = train_run(wd_project, "ref", CORRECTED)
    with monkeypatch.context() as mp:
        stop_at_step(mp, step)
        train_run(wd_project, "cut", CORRECTED, code=3)
    cut = load_run(select_runs(wd_project / "runs", ["cut"])[0])
    st = ckpt(cut)["state"]
    assert (st["epoch"], st["batch"]) == at
    # the saved hidden group holds the decay of the last step taken, the output group its constant
    last = st["step"] - 1
    assert last == step - 1
    lr = train.lr_at(last, last // STEPS_PER_EPOCH, LR, yaml.safe_load(CONFIG)["schedule"]["lr"], STEPS_PER_EPOCH,
                     EPOCHS)
    groups = ckpt(cut)["optimizer"]["param_groups"]
    assert [(g["decay_group"], g["weight_decay"]) for g in groups] == \
        [("hidden", WD * lr / LR), ("output", WD), ("none", 0.0)]
    cut = train_run(wd_project, "cut", CORRECTED)
    assert cut.status["resumes"] == 1
    assert_same_training(ref, cut)

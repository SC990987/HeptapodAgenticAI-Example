"""runtime.ema_bn_reestimate_rows: BatchNorm statistics re-estimated for the weight EMAs (E028, I005; CPU, synthetic
data).

The re-estimated statistics equal a direct float64 computation over the fixed rows under the averaged weights, and
PyTorch's own cumulative average (momentum=None) bit for bit, without reading a value back from the device; the
live network, the optimizer and every random state are untouched; training is bit-identical with the switch on or off
(BatchNorm with and without the step-level diagnostics, and with dropout, whose masks draw from the global generator);
without BatchNorm the switch changes nothing at all; a run resumed mid-epoch, at an epoch end, at an epoch's last step
or after its final checkpoint writes the same readouts and kept checkpoints; a resume that changes the switch is
refused; the saved EMA checkpoints hold the statistics their readout used, so higgs.evaluate reproduces the logged
readouts; the switch is recorded where the readout of E028 looks for it.

The key is required with BatchNorm and EMAs (I005): a config without it is refused before its run directory is opened
(a completed run still exits 0); an explicit null trains as before the switch existed, with the live network's
statistics in the EMA readouts and checkpoints and a warning; without BatchNorm or without EMAs it may be left out.
higgs.evaluate warns on stderr when it reads an EMA checkpoint of a BatchNorm network that holds the live statistics."""
import copy
import json
import math
import random
import textwrap

import numpy as np
import pytest
import torch

from labmind.config import load_yaml
from labmind.interrupt import GracefulInterrupt
from labmind.tracking import Run
from labmind.tracking.runs import load_run, select_runs
from higgs import evaluate, train
from higgs.data import load_split
from higgs.diagnostics import read_records
from higgs.ema import BN_ROWS_SEED, BatchNormStats, WeightEMA, batchnorm_layers, reestimation_rows
from higgs.model import build_model

TIMING = ("t", "samples_per_s", "evaluated_at", "session_seconds", "samples_per_second", "active_seconds")
NAMES = ("ema1", "ema2")
EMA_KEYS = tuple(f"{m}_{n}" for m in ("auc", "loss") for n in NAMES)
SPE = 24  # 1,200 synthetic training rows, batch 50
ROWS = 600  # 12 batches of 50
DESCRIBE = {"rows": ROWS, "batch_size": 50, "batches": 12, "seed": BN_ROWS_SEED}
# E028's code path scaled down: a SiLU MLP with BatchNorm before each activation, AdamW with decoupled weight decay on
# the weight matrices, a cosine schedule with one warm-up epoch, EMAs of 1 and 2 epochs read at every epoch and kept at
# their bests. A train log every 5 steps: step 96 (the end of epoch 4) is not a log step, step 101 is (batch 5). The
# switch is off by an explicit null (the live network's statistics, as q012 ran); ON sets the rows.
BN = textwrap.dedent("""\
    experiment:
      name: bn
    seed: 4
    data:
      root: data/processed
      protocol: ranges
      ranges: {train: [0, 1200], val: [1200, 1600], test: [1600, 2000]}
      features: all
    model:
      widths: [32, 32, 32]
      activation: silu
      init: torch
      norm: batch
      dropout: 0.0
      residual: false
    optim:
      name: adamw
      lr: 4.0e-3
      betas: [0.9, 0.999]
      weight_decay: 4.0e-2
      l2_coeff: 0.0
    schedule:
      lr: {kind: cosine, warmup_epochs: 1, min_lr: 1.0e-5}
      momentum: {kind: constant}
    train:
      batch_size: 50
      max_epochs: 6
      early_stopping: {monitor: val_loss, patience: 10, min_rel_improvement: 1.0e-5, min_epochs: 6}
      select: final
      ema_windows_epochs: [1, 2]
      ema_every_steps: 4
    eval:
      significance: {n_signal: 100, n_background: 1000, rel_background_uncertainty: 0.05, min_background_mc: 20}
    runtime: {device: cpu, log_every_steps: 5, checkpoint_every_minutes: 10, ema_eval_every_epochs: 1,
              ema_keep_best: true, ema_bn_reestimate_rows: null}
    """)
ON = [f"+runtime.ema_bn_reestimate_rows={ROWS}"]
ABSENT = ["~runtime.ema_bn_reestimate_rows"]  # the key left out
SHORT = ["train.max_epochs=2", "train.early_stopping.min_epochs=2"]
DIAG = ["+runtime.diagnostics=true", "+runtime.diag_window_steps=4", "+runtime.diag_probe_every_steps=6"]
DROPOUT = ["model.dropout=0.1"]  # dropout masks draw from the global torch generator at every training step


@pytest.fixture
def bnp(tiny_project):
    (tiny_project / "configs" / "bn.yaml").write_text(BN)
    return tiny_project


def b(*extra):
    return ["--config", "configs/bn.yaml", *extra]


def one_run(project, experiment):
    (path,) = select_runs(project / "runs", [experiment])
    return load_run(path)


def ckpt(rec, name="last"):
    return torch.load(rec.path / "checkpoints" / f"{name}.pt", weights_only=True)


def without(d, *keys):
    return {k: v for k, v in d.items() if k not in keys}


def same(x, y):
    """Bit-identical nested checkpoint content: tensors by dtype, shape and value, everything else by ==."""
    if isinstance(x, torch.Tensor):
        return isinstance(y, torch.Tensor) and x.dtype == y.dtype and x.shape == y.shape and torch.equal(x, y)
    if isinstance(x, dict):
        return isinstance(y, dict) and x.keys() == y.keys() and all(same(x[k], y[k]) for k in x)
    if isinstance(x, (list, tuple)):
        return type(x) is type(y) and len(x) == len(y) and all(same(a, c) for a, c in zip(x, y))
    return x == y


def files(rec):
    return {p.relative_to(rec.path).as_posix() for p in rec.path.rglob("*") if p.is_file()}


def eval_json(rec, stem):
    return without(json.loads((rec.path / "eval" / f"{stem}.json").read_text()), *TIMING)


def records(rec):
    return [json.loads(x) for x in (rec.path / "metrics.jsonl").read_text().splitlines() if x.strip()]


def events(rec, name=None):
    return [r for r in records(rec) if r.get("kind") == "event" and (name is None or r.get("event") == name)]


def evals_by_epoch(rec):
    return {e["epoch"]: e for e in rec.evals if e.get("split", "val") == "val"}


def bn_buffers(state_dict):
    return {k: v for k, v in state_dict.items() if k.endswith(("running_mean", "running_var", "num_batches_tracked"))}


LIVE = ("epoch", "step", "auc", "loss", "objective", "lr", "momentum", "auc_fall", "auc_fall_max", "auc_fall_max_epoch")


def assert_same_training(a, c):
    """The training of runs a and c is bit-identical: last.pt's model, optimizer, every generator state and EMA state,
    the training state (except the throughput log and what the EMA readouts decide), best.pt, every training-loss
    line and every live-weight validation metric, eval/val.json (but its EMA entries) and eval/val_scores.npz."""
    x, y = ckpt(a), ckpt(c)
    assert same(without(x, "state"), without(y, "state"))
    skip = ("samples_per_s", "ema_best", "ema_bn_reestimate", "ema_drop")  # ema_drop: I006's readout bookkeeping
    assert same(without(x["state"], *skip), without(y["state"], *skip))
    assert same(ckpt(a, "best"), ckpt(c, "best"))
    assert [without(m, *TIMING) for m in a.train] == [without(m, *TIMING) for m in c.train] != []
    assert [{k: e.get(k) for k in LIVE} for e in a.evals] == [{k: e.get(k) for k in LIVE} for e in c.evals] != []
    assert without(eval_json(a, "val"), *EMA_KEYS) == without(eval_json(c, "val"), *EMA_KEYS)  # the live weights'
    x, y = (np.load(r.path / "eval" / "val_scores.npz") for r in (a, c))
    assert x.files == y.files and all(np.array_equal(x[k], y[k]) for k in x.files)


def stop_at_step(mp, step):
    """Request a graceful stop at the first heartbeat at or after optimizer step ``step`` (tests/test_ema_keep_best.py):
    inside an epoch at a train-log interval (last.pt written mid-epoch), or at an epoch end (after its readouts)."""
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


# ---------------------------------------------------------------- the re-estimation itself
def _trained_bn_model(dropout=0.2):
    """A BatchNorm network after a few AdamW steps (statistics and weights away from their start), with two EMAs."""
    torch.manual_seed(0)
    model = build_model(28, {"widths": [16, 16, 16], "activation": "silu", "init": "torch", "norm": "batch",
                             "dropout": dropout})
    opt, _ = train.make_optimizer(model, {"name": "adamw", "lr": 3e-2, "weight_decay": 0.1})
    ema = WeightEMA(model.parameters(), [1, 2], steps_per_epoch=5, every_steps=1)
    gen = torch.Generator().manual_seed(1)
    model.train()
    for _ in range(12):
        x = torch.randn(64, 28, generator=gen) * 2 + 0.5
        y = (torch.rand(64, generator=gen) < 0.5).float()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        ema.update()
    return model, opt, ema


def _reference_stats(params: dict[str, torch.Tensor], X: torch.Tensor, idx: np.ndarray, bs: int, n_layers: int,
                     eps: float = 1e-5):
    """In float64, directly: per BatchNorm layer, the mean over batches of each batch's mean and unbiased variance of
    the layer's input, with the layers below normalized by their batch statistics (training mode), dropout off."""
    p = {k: v.double() for k, v in params.items()}
    means = [[] for _ in range(n_layers)]
    variances = [[] for _ in range(n_layers)]
    for start in range(0, len(idx), bs):
        h = X[torch.from_numpy(idx[start:start + bs])].double()
        for i in range(n_layers):
            z = h @ p[f"blocks.{i}.linear.weight"].T + p[f"blocks.{i}.linear.bias"]
            mu, var_b = z.mean(0), z.var(0, unbiased=False)
            means[i].append(mu)
            variances[i].append(z.var(0, unbiased=True))
            zn = (z - mu) / torch.sqrt(var_b + eps) * p[f"blocks.{i}.norm.weight"] + p[f"blocks.{i}.norm.bias"]
            h = torch.nn.functional.silu(zn)
    return [torch.stack(m).mean(0) for m in means], [torch.stack(v).mean(0) for v in variances]


def test_reestimated_statistics_equal_a_float64_computation():
    model, _, ema = _trained_bn_model()
    X = torch.randn(1000, 28, generator=torch.Generator().manual_seed(2)) * 1.5 + 0.3
    bn = BatchNormStats(X, 400, 50)
    # the fixed rows: numpy's default_rng(20261216), in the order drawn, the same for every run
    assert BN_ROWS_SEED == 20261216 and np.array_equal(
        bn.indices, np.random.default_rng(20261216).choice(1000, size=400, replace=False))
    assert np.array_equal(bn.indices, reestimation_rows(1000, 400)) and len(set(bn.indices.tolist())) == 400
    assert torch.equal(bn.X, X[torch.from_numpy(bn.indices)])
    assert bn.describe() == {"rows": 400, "batch_size": 50, "batches": 8, "seed": 20261216}
    ema_model = copy.deepcopy(model)
    ema_model.train()  # the evaluation copy may be in either mode: each mode is restored
    for i in range(2):
        bn.load(ema, i, ema_model)
        params = dict(ema_model.named_parameters())
        assert torch.equal(torch.nn.utils.parameters_to_vector(ema_model.parameters()), ema.vector(i))
        ref_mean, ref_var = _reference_stats({k: v.detach() for k, v in params.items()}, X, bn.indices, 50, 3)
        for layer, m in enumerate(batchnorm_layers(ema_model)):
            assert int(m.num_batches_tracked) == 8 and m.momentum == 0.1
            assert torch.allclose(m.running_mean.double(), ref_mean[layer], rtol=1e-5, atol=1e-6), (i, layer)
            assert torch.allclose(m.running_var.double(), ref_var[layer], rtol=1e-5, atol=1e-6), (i, layer)
            # not the live statistics, and not what a biased variance or a pooled one would give exactly
            assert not torch.allclose(m.running_var.double(), ref_var[layer] * 49 / 50, rtol=1e-5, atol=1e-6)
        assert all(mod.training for mod in ema_model.modules())
    assert bn.calls == 2 and bn.reused == 0


def _host_reads(monkeypatch, fn):
    """Calls of tensor methods that read a value back to the host (a device synchronization on MPS) during ``fn()``."""
    calls = []
    for name in ("tolist", "item", "__float__", "__int__", "__bool__", "__index__", "cpu", "numpy"):
        def counted(self, *a, _orig=getattr(torch.Tensor, name), _name=name, **k):
            calls.append(_name)
            return _orig(self, *a, **k)
        monkeypatch.setattr(torch.Tensor, name, counted)
    try:
        fn()
    finally:
        monkeypatch.undo()
    return calls


def test_the_statistics_are_pytorchs_cumulative_average_bit_for_bit_without_reading_the_device(monkeypatch):
    model, _, ema = _trained_bn_model()
    X = torch.randn(1000, 28, generator=torch.Generator().manual_seed(3))
    bn = BatchNormStats(X, 400, 50)
    mine, ref = copy.deepcopy(model), copy.deepcopy(model)
    ema.copy_to(mine, 1)
    ema.copy_to(ref, 1)
    reads = _host_reads(monkeypatch, lambda: bn.reestimate(mine))
    assert reads == []  # no synchronization per batch and layer

    def pytorch_cumulative_average():  # momentum=None, as torch.optim.swa_utils.update_bn does it
        ref.eval()
        for m in batchnorm_layers(ref):
            m.reset_running_stats()
            m.momentum = None
            m.train()
        with torch.no_grad():
            for i in range(0, 400, 50):
                ref(bn.X[i:i + 50])

    reads = _host_reads(monkeypatch, pytorch_cumulative_average)
    assert reads == ["__float__"] * (3 * 8)  # float(num_batches_tracked): every batch, every layer
    assert same(bn_buffers(mine.state_dict()), bn_buffers(ref.state_dict()))
    assert all(m.momentum == 0.1 for m in batchnorm_layers(mine))  # restored
    # no autograd graph, also when called with gradients enabled: every forward pass runs without them
    grad_modes = []
    hooks = [m.register_forward_hook(lambda mod, inp, out: grad_modes.append(torch.is_grad_enabled()))
             for m in batchnorm_layers(mine)]
    with torch.enable_grad():
        bn.reestimate(mine)
    for h in hooks:
        h.remove()
    assert grad_modes == [False] * (3 * 8)


def test_the_live_network_optimizer_and_random_states_are_untouched():
    model, opt, ema = _trained_bn_model()
    X = torch.randn(1000, 28, generator=torch.Generator().manual_seed(2))
    torch.manual_seed(123)
    np.random.seed(7)
    random.seed(9)
    rng = (torch.get_rng_state(), np.random.get_state(), random.getstate())
    bn = BatchNormStats(X, 400, 50)  # drawing the rows uses its own generator
    ema_model = copy.deepcopy(model)
    live = {k: v.clone() for k, v in model.state_dict().items()}
    opt_state = copy.deepcopy(opt.state_dict())
    for mode in (True, False):
        model.train(mode)
        ema_model.train(not mode)
        for i in (0, 1, 0, 1):
            bn.load(ema, i, ema_model)
            train.predict(ema_model, X[:300], torch.zeros(300), 128)
        assert all(m.training is mode for m in model.modules()) and all(
            m.training is (not mode) for m in ema_model.modules())
    assert all(torch.equal(v, live[k]) for k, v in model.state_dict().items())  # weights and running statistics
    assert same(opt.state_dict(), opt_state)
    assert torch.equal(torch.get_rng_state(), rng[0]) and random.getstate() == rng[2]
    after = np.random.get_state()
    assert after[0] == rng[1][0] and np.array_equal(after[1], rng[1][1]) and after[2:] == rng[1][2:]
    # the same weights again: the statistics of the last re-estimation are reused, bit for bit; new weights: redone
    assert (bn.calls, bn.reused) == (2, 6)
    before = {k: v.clone() for k, v in bn_buffers(ema_model.state_dict()).items()}
    bn.load(ema, 1, ema_model)
    assert (bn.calls, bn.reused) == (2, 7) and same(bn_buffers(ema_model.state_dict()), before)
    with torch.no_grad():
        model.blocks[0].linear.weight.add_(0.01)
    ema.update()
    bn.load(ema, 1, ema_model)
    assert (bn.calls, bn.reused) == (3, 7) and not same(bn_buffers(ema_model.state_dict()), before)


def test_a_network_without_batchnorm_is_left_alone():
    torch.manual_seed(0)
    model = build_model(28, {"widths": [16, 16], "activation": "silu", "init": "torch", "norm": "layer"})
    ema = WeightEMA(model.parameters(), [1], steps_per_epoch=5, every_steps=1)
    bn = BatchNormStats(torch.randn(100, 28), 50, 25)
    ema_model = copy.deepcopy(model)
    buffers = {k: v.clone() for k, v in ema_model.named_buffers()}
    bn.load(ema, 0, ema_model)
    assert batchnorm_layers(model) == [] and bn.calls == 0 and bn.seconds == 0.0  # nothing to re-estimate
    assert torch.equal(torch.nn.utils.parameters_to_vector(ema_model.parameters()), ema.vector(0))
    assert all(torch.equal(v, buffers[k]) for k, v in ema_model.named_buffers())


def test_the_rows_must_fit():
    X = torch.zeros(100, 28)
    for rows, bs, message in ((30, 20, "multiple of"), (0, 20, "multiple of"), (120, 20, "exceeds the 100")):
        with pytest.raises(ValueError, match=message):
            BatchNormStats(X, rows, bs)


# ---------------------------------------------------------------- training: bit-identical, readouts re-estimated
CASES = {
    "batchnorm": [],  # E028's code path
    "batchnorm-diagnostics": DIAG,  # E028 seed 7's
    "batchnorm-dropout": DROPOUT,  # the dropout masks would show any number drawn from the global generator
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_training_is_bit_identical_with_the_switch(bnp, case):
    extra = CASES[case]
    assert train.main(b(*extra, "experiment.name=sw-off")) == 0
    assert train.main(b(*extra, *ON, "experiment.name=sw-on")) == 0
    off, on = one_run(bnp, "sw-off"), one_run(bnp, "sw-on")
    assert off.config_hash == on.config_hash  # a runtime key: the run id does not change
    assert_same_training(off, on)
    assert set(ckpt(on)) == set(ckpt(off)) == {"model", "optimizer", "rng", "state", "ema"} | (
        {"diagnostics"} if extra == DIAG else set())
    assert "ema_bn_reestimate" not in ckpt(off)["state"] and ckpt(on)["state"]["ema_bn_reestimate"] == DESCRIBE
    if extra == DIAG:  # the step-level records, probes of the live network included, are the same
        recs = [[without(r, "t") for r in read_records(x.path / "diagnostics.jsonl")] for x in (off, on)]
        assert recs[0] == recs[1] and any(r["kind"] == "probe" for r in recs[0])
    # the switch is on: the EMA readouts differ, and the EMA checkpoints hold statistics of their own
    ev_off, ev_on = evals_by_epoch(off), evals_by_epoch(on)
    assert sorted(ev_on) == list(range(1, 7)) and all(all(k in ev_on[e] for k in EMA_KEYS) for e in ev_on)
    assert any(ev_off[e][k] != ev_on[e][k] for e in ev_on for k in EMA_KEYS)
    live = bn_buffers(ckpt(off)["model"])
    assert same(bn_buffers(ckpt(off, "ema1")["model"]), live)  # off: the live network's statistics (I005)
    for name in NAMES:
        saved = bn_buffers(ckpt(on, name)["model"])
        assert not same(saved, live) and all(int(v) == 12 for k, v in saved.items() if k.endswith("tracked"))
    assert files(on) == files(off)


@pytest.mark.parametrize("norm", ["none", "layer"])
def test_without_batchnorm_the_switch_changes_nothing(bnp, capsys, norm):
    args = b(f"model.norm={norm}", *DROPOUT)
    assert train.main(args + ABSENT + ["experiment.name=sw-off"]) == 0  # without BatchNorm the key may be left out
    assert train.main(args + ON + ["experiment.name=sw-on"]) == 0
    assert "the model has no BatchNorm layer; nothing to re-estimate" in capsys.readouterr().out
    off, on = one_run(bnp, "sw-off"), one_run(bnp, "sw-on")
    assert off.config_hash == on.config_hash and files(off) == files(on)
    for name in ("best", *NAMES, *(f"{n}_best" for n in NAMES)):
        assert same(ckpt(off, name), ckpt(on, name)), name
    x, y = ckpt(off), ckpt(on)  # last.pt, its training state included (no ema_bn_reestimate entry)
    assert same(without(x, "state"), without(y, "state"))
    assert same(without(x["state"], "samples_per_s"), without(y["state"], "samples_per_s"))
    assert "ema_bn_reestimate" not in y["state"]
    # every record of metrics.jsonl (training, validation, events) and every file the run writes
    assert [without(r, *TIMING) for r in records(off)] == [without(r, *TIMING) for r in records(on)] != []
    for stem in ("val", "val@ema1", "val@ema2"):
        assert eval_json(off, stem) == eval_json(on, stem)
    for npz in ("val_scores", "val@ema1_scores", "val@ema2_scores"):
        a, c = (np.load(r.path / "eval" / f"{npz}.npz") for r in (off, on))
        assert a.files == c.files and all(np.array_equal(a[k], c[k]) for k in a.files)
    assert without(off.summary, *TIMING) == without(on.summary, *TIMING)
    assert events(off, "warning") == events(on, "warning") == [] and events(on, "ema_bn_reestimate") == []
    assert "ema_bn_reestimate_rows" not in load_yaml(off.path / "config.yaml")["runtime"]
    # higgs.evaluate has no BatchNorm statistics to warn about
    capsys.readouterr()
    out = evaluate.evaluate_run(off.path, "val", checkpoint="ema1_best", device="cpu")
    assert "WARNING" not in capsys.readouterr().err and "bn_live_statistics" not in out


# ---------------------------------------------------------------- what the runs record
def test_the_switch_is_recorded_and_the_kept_checkpoints_hold_their_readouts_statistics(bnp):
    assert train.main(b(*ON, "experiment.name=sw-on")) == 0
    rec = one_run(bnp, "sw-on")
    assert rec.summary["ema"]["bn_reestimate"] == DESCRIBE
    for name in NAMES:
        assert eval_json(rec, f"val@{name}")["bn_reestimate"] == DESCRIBE
        for stem in (name, f"{name}_best"):
            assert ckpt(rec, stem)["bn_reestimate"] == DESCRIBE
    (ev,) = events(rec, "ema_bn_reestimate")
    # one re-estimation per EMA and readout (every epoch); every checkpoint save (a new best, and each EMA at the stop)
    # reuses the statistics of its readout
    evs = evals_by_epoch(rec)
    new_bests = 0
    for n in NAMES:
        top = None
        for e in sorted(evs):
            if math.isfinite(evs[e][f"auc_{n}"]) and (top is None or evs[e][f"auc_{n}"] > top):
                top, new_bests = evs[e][f"auc_{n}"], new_bests + 1
    assert (ev["calls"], ev["reused"], ev["rows"], ev["batch_size"], ev["batches"], ev["seed"]) == \
        (2 * 6, new_bests + 2, ROWS, 50, 12, BN_ROWS_SEED) and ev["seconds"] >= 0
    assert events(rec, "warning") == []
    # the statistics in each saved EMA checkpoint are those of a re-estimation for its own weights on the fixed rows
    cfg = load_yaml(rec.path / "config.yaml")
    x, _ = load_split(cfg["data"], "train")
    bn = BatchNormStats(torch.from_numpy(x), ROWS, 50)
    for stem in ("ema1", "ema2", "ema1_best", "ema2_best"):
        saved = ckpt(rec, stem)["model"]
        m = build_model(28, cfg["model"])
        m.load_state_dict(saved)
        bn.reestimate(m)
        assert same(bn_buffers(m.state_dict()), bn_buffers(saved)), stem


def test_evaluate_reproduces_the_logged_readouts(bnp, capsys):
    assert train.main(b(*ON, "experiment.name=sw-on")) == 0
    assert "WARNING" not in capsys.readouterr().out
    rec = one_run(bnp, "sw-on")
    ev = evals_by_epoch(rec)
    for name in NAMES:  # what training wrote for the EMAs at the stop: the readout at the stop itself
        written = eval_json(rec, f"val@{name}")
        assert (written["epoch"], written["auc"], written["loss"]) == (6, ev[6][f"auc_{name}"], ev[6][f"loss_{name}"])
        assert written["bn_reestimate"] == DESCRIBE
    # E028's step 3: python -m higgs.evaluate <runs> --split val --checkpoint ema1_best
    assert evaluate.main([rec.run_id, "--split", "val", "--checkpoint", "ema1_best", "--device", "cpu"]) == 0
    outputs = {("ema1", "best"): eval_json(rec, "val@ema1_best"),
               ("ema2", "best"): evaluate.evaluate_run(rec.path, "val", checkpoint="ema2_best", device="cpu"),
               ("ema1", "final"): evaluate.evaluate_run(rec.path, "val", checkpoint="ema1", device="cpu"),
               ("ema2", "final"): evaluate.evaluate_run(rec.path, "val", checkpoint="ema2", device="cpu")}
    early = False
    for (name, which), out in outputs.items():
        epoch = rec.summary["ema"]["best"][name]["epoch"] if which == "best" else 6
        early |= epoch < 6
        assert out["epoch"] == epoch and out["bn_reestimate"] == DESCRIBE and out["checkpoint"] == (
            f"{name}_best" if which == "best" else name)
        assert out["auc"] == pytest.approx(ev[epoch][f"auc_{name}"], abs=1e-6)
        assert out["loss"] == pytest.approx(ev[epoch][f"loss_{name}"], abs=1e-6)
        if which == "best":
            assert rec.summary["ema"]["best"][name] == {"epoch": epoch, "auc": ev[epoch][f"auc_{name}"],
                                                        "loss": ev[epoch][f"loss_{name}"]}
        assert "bn_live_statistics" not in out
    assert "WARNING" not in capsys.readouterr().err  # re-estimated statistics: nothing to warn about
    assert early, "every EMA peaked at the last epoch: the test cannot tell a best from a final checkpoint"
    # the statistics matter: the same weights with the live network's final statistics give another loss
    saved = ckpt(rec, "ema1_best")
    live = ckpt(rec)["model"]
    m = build_model(28, load_yaml(rec.path / "config.yaml")["model"])
    m.load_state_dict({**saved["model"], **bn_buffers(live)})
    xv, yv = load_split(load_yaml(rec.path / "config.yaml")["data"], "val")
    loss, _ = train.predict(m, torch.from_numpy(xv), torch.from_numpy(yv))
    assert abs(loss - outputs[("ema1", "best")]["loss"]) > 1e-6


# ---------------------------------------------------------------- the key is required with BatchNorm and EMAs (I005)
def test_without_the_key_a_batchnorm_network_with_emas_is_refused_before_its_run_opens(bnp, monkeypatch, capsys):
    with pytest.raises(ValueError) as err:
        train.main(b(*ABSENT, "experiment.name=absent"))
    for needle in ("BatchNorm", "runtime.ema_bn_reestimate_rows", "issue I005", "a number of training rows", "262144",
                   "configs/modern/i003_final.yaml", "an explicit null", "queue q012", "the run id does not change"):
        assert needle in str(err.value), needle
    assert not (bnp / "runs" / "absent").exists()  # no run directory: setting the key is all a rerun needs
    # an interrupted run is refused as well and stays interrupted: no --retry-failed once the key is set
    with monkeypatch.context() as mp:
        stop_at_step(mp, 5)
        assert train.main(b(*SHORT, "experiment.name=cut")) == 3
    path = one_run(bnp, "cut").path
    with pytest.raises(ValueError, match="issue I005"):
        train.main(b(*SHORT, *ABSENT, "experiment.name=cut"))
    assert json.loads((path / "status.json").read_text())["state"] == "interrupted"
    assert train.main(b(*SHORT, "experiment.name=cut")) == 0  # resumed with its own setting, the explicit null
    assert one_run(bnp, "cut").status["resumes"] == 1  # the refused attempt opened nothing
    # a completed run exits 0 at once whatever its runtime keys say (queues rely on it), and nothing in it changes
    before = {p: p.read_bytes() for p in path.rglob("*") if p.is_file()}
    capsys.readouterr()
    assert train.main(b(*SHORT, *ABSENT, "experiment.name=cut")) == 0
    assert "already completed" in capsys.readouterr().out
    assert {p: p.read_bytes() for p in path.rglob("*") if p.is_file()} == before
    # without EMAs the key may be left out (without BatchNorm: test_without_batchnorm_the_switch_changes_nothing)
    assert train.main(b(*SHORT, *ABSENT, "~train.ema_windows_epochs", "~runtime.ema_keep_best",
                        "experiment.name=noema")) == 0
    assert "WARNING" not in capsys.readouterr().out and events(one_run(bnp, "noema"), "warning") == []
    # the check itself: the configured network, built on the meta device without drawing a random number
    cfg = load_yaml(bnp / "configs" / "bn.yaml")
    del cfg["runtime"]["ema_bn_reestimate_rows"]
    rng = torch.get_rng_state()
    assert train.ema_bn_choice_missing(cfg) and torch.equal(torch.get_rng_state(), rng)
    for edit in ({"runtime": {**cfg["runtime"], "ema_bn_reestimate_rows": None}},
                 {"model": {**cfg["model"], "norm": "layer"}}, {"train": without(cfg["train"], "ema_windows_epochs")}):
        assert not train.ema_bn_choice_missing({**cfg, **edit}), edit


def test_an_explicit_null_trains_as_before_with_the_live_statistics_and_a_warning(bnp, capsys):
    assert train.main(b(*SHORT, "experiment.name=live-stats")) == 0
    out = capsys.readouterr().out
    assert "WARNING: the model has BatchNorm layers" in out and "runtime.ema_bn_reestimate_rows is null" in out
    rec = one_run(bnp, "live-stats")
    assert load_yaml(rec.path / "config.yaml")["runtime"]["ema_bn_reestimate_rows"] is None
    (w,) = events(rec, "warning")
    assert w["topic"] == "ema_bn_live_statistics" and "I005" in w["message"] and "is null" in w["message"]
    # the readouts from before the switch existed: each EMA's averaged weights with the live network's statistics
    # (at the stop: those of last.pt), and nothing recorded about a re-estimation
    live = bn_buffers(ckpt(rec)["model"])
    for name in NAMES:
        assert same(bn_buffers(ckpt(rec, name)["model"]), live)
        assert "bn_reestimate" not in ckpt(rec, name) and "bn_reestimate" not in ckpt(rec, f"{name}_best")
        assert "bn_reestimate" not in eval_json(rec, f"val@{name}")
    assert "bn_reestimate" not in rec.summary["ema"] and "ema_bn_reestimate" not in ckpt(rec)["state"]
    assert events(rec, "ema_bn_reestimate") == []
    assert set(rec.summary["ema"]["final"]) == set(NAMES) and set(rec.summary["ema"]["best"]) == set(NAMES)


def test_evaluate_warns_on_an_ema_checkpoint_with_the_live_statistics(bnp, capsys):
    assert train.main(b(*SHORT, "experiment.name=live-stats")) == 0
    rec = one_run(bnp, "live-stats")
    ev = evals_by_epoch(rec)
    capsys.readouterr()
    outs = {}
    for name in (*NAMES, *(f"{n}_best" for n in NAMES), "final", "best"):
        outs[name] = evaluate.evaluate_run(rec.path, "val", checkpoint=name, device="cpu")
        err = capsys.readouterr().err
        if name.startswith("ema"):  # one warning, naming the run, the checkpoint and the issue
            assert err.count("WARNING") == 1 and f"{rec.run_id}, checkpoint {name}:" in err and "issue I005" in err
            assert "not one of the averaged weights" in err
            assert outs[name]["bn_live_statistics"] is True and "bn_reestimate" not in outs[name]
        else:  # the live network's own weights and statistics
            assert "WARNING" not in err and "bn_live_statistics" not in outs[name]
    for name in NAMES:
        assert set(outs[name]) == set(outs["best"]) | {"bn_live_statistics"}  # one boolean added, nothing else
        # the readout at the stop, as logged: the averaged weights with the live network's statistics
        assert (outs[name]["epoch"], outs[name]["checkpoint"]) == (2, name)
        assert outs[name]["auc"] == pytest.approx(ev[2][f"auc_{name}"], abs=1e-6)
        assert outs[name]["loss"] == pytest.approx(ev[2][f"loss_{name}"], abs=1e-6)
        assert eval_json(rec, f"val@{name}")["bn_live_statistics"] is True  # also in the file it wrote
    # python -m higgs.evaluate: the warning on stderr, the result line on stdout
    assert evaluate.main([rec.run_id, "--split", "val", "--checkpoint", "ema2_best", "--device", "cpu"]) == 0
    cap = capsys.readouterr()
    assert "issue I005" in cap.err and "issue I005" not in cap.out and "[val, ema2_best]: AUC" in cap.out


def test_config_checks(bnp):
    bad = (("true", "positive number"), ("0", "positive number"), ("-50", "positive number"),
           ("abc", "positive number"), ("1.5", "positive number"), ("610", "multiple of"),
           ("1250", "exceeds the 1,200 training rows"))
    for i, (value, message) in enumerate(bad):
        with pytest.raises(ValueError, match=message):
            train.main(b(f"+runtime.ema_bn_reestimate_rows={value}", f"experiment.name=bad{i}"))
    with pytest.raises(ValueError, match="needs train.ema_windows_epochs"):
        train.main(b(*ON, "~train.ema_windows_epochs", "~runtime.ema_keep_best", "experiment.name=noema"))
    assert train.main(b("+runtime.ema_bn_reestimate_rows=null", "experiment.name=nullrows", "train.max_epochs=1",
                        "train.early_stopping.min_epochs=1")) == 0  # null: off


# ---------------------------------------------------------------- resumes
def test_resumes_write_the_same_readouts_and_kept_checkpoints(bnp, monkeypatch):
    args = b(*ON, *DROPOUT)
    assert train.main(args + ["experiment.name=ref"]) == 0
    ref = one_run(bnp, "ref")
    final = ref.summary["ema"]["best"]
    # some EMA's final best comes before the last epoch, so a resumed run that lost or changed a best would show it
    assert any(v["epoch"] < 6 for v in final.values())
    for cut, step, at in (("cut-end", 96, (4, 0)), ("cut-mid", 101, (4, 5))):
        with monkeypatch.context() as mp:
            stop_at_step(mp, step)
            assert train.main(args + [f"experiment.name={cut}"]) == 3
        st = ckpt(one_run(bnp, cut))["state"]
        assert (st["epoch"], st["batch"]) == at and st["ema_bn_reestimate"] == DESCRIBE
        assert train.main(args + [f"experiment.name={cut}"]) == 0
    # a crash after the final epoch's checkpoint: the resumed session reads the EMAs at the stop again (re-estimated
    # anew, in a fresh process state) before it saves ema<k>.pt and eval/val@ema<k>.json
    with monkeypatch.context() as mp:
        def crash(*a, **k):
            raise RuntimeError("crash after the last checkpoint")
        mp.setattr(train, "evaluation_record", crash)
        with pytest.raises(RuntimeError, match="crash after the last checkpoint"):
            train.main(args + ["experiment.name=cut-final"])
    st = ckpt(one_run(bnp, "cut-final"))["state"]
    assert (st["epoch"], st["batch"], st["stop_reason"]) == (6, 0, "max_epochs")
    assert train.main(args + ["experiment.name=cut-final", "--retry-failed"]) == 0
    for cut in ("cut-end", "cut-mid", "cut-final"):
        rec = one_run(bnp, cut)
        assert rec.config_hash == ref.config_hash and rec.status["resumes"] == 1
        assert_same_training(ref, rec)
        assert ckpt(ref)["state"]["ema_best"] == ckpt(rec)["state"]["ema_best"]
        for name in (*NAMES, *(f"{n}_best" for n in NAMES)):
            assert same(ckpt(ref, name), ckpt(rec, name)), (cut, name)
        assert ref.summary["ema"] == rec.summary["ema"]
        assert [{k: e.get(k) for k in EMA_KEYS} for e in ref.evals] == [{k: e.get(k) for k in EMA_KEYS}
                                                                          for e in rec.evals]
        for name in NAMES:
            assert eval_json(ref, f"val@{name}") == eval_json(rec, f"val@{name}")


def test_a_resume_at_an_epochs_last_step_writes_the_same_readouts(bnp, monkeypatch):
    # a train log every 4 steps: step 96 is the last step of epoch 4, and the stop comes before its readouts
    args = b(*ON, "runtime.log_every_steps=4")
    assert train.main(args + ["experiment.name=ref4"]) == 0
    with monkeypatch.context() as mp:
        stop_at_step(mp, 96)
        assert train.main(args + ["experiment.name=last-step"]) == 3
    st = ckpt(one_run(bnp, "last-step"))["state"]
    assert (st["epoch"], st["batch"]) == (3, 24)
    assert train.main(args + ["experiment.name=last-step"]) == 0
    ref, rec = one_run(bnp, "ref4"), one_run(bnp, "last-step")
    # The same training. Only the lr logged in the resumed epoch-4 val record differs: a session that resumes after an
    # epoch's last step logs the next step's lr there (the resume path's own behaviour; no step uses it).
    assert same(without(ckpt(ref), "state"), without(ckpt(rec), "state"))
    assert same(without(ckpt(ref)["state"], "samples_per_s"), without(ckpt(rec)["state"], "samples_per_s"))
    assert same(ckpt(ref, "best"), ckpt(rec, "best"))
    assert [without(m, *TIMING) for m in ref.train] == [without(m, *TIMING) for m in rec.train] != []
    assert [{k: e.get(k) for k in LIVE if k != "lr"} for e in ref.evals] == \
        [{k: e.get(k) for k in LIVE if k != "lr"} for e in rec.evals]
    assert [{k: e.get(k) for k in EMA_KEYS} for e in ref.evals] == [{k: e.get(k) for k in EMA_KEYS} for e in rec.evals]
    for name in (*NAMES, *(f"{n}_best" for n in NAMES)):
        assert same(ckpt(ref, name), ckpt(rec, name)), name
    assert ref.summary["ema"] == rec.summary["ema"]


def test_a_resume_that_changes_the_switch_is_refused(bnp, monkeypatch):
    # after the first readout a change would mix statistics of two kinds in the readouts and the kept checkpoints
    cases = [("on-off", ON, [], 29, "is off \\(the live network's statistics\\), but this run's EMAs were read with "
                                    "600 rows"),
             ("off-on", [], ON, 29, "is 600 rows .*, but this run's EMAs were read with off"),
             ("rows", ON, ["+runtime.ema_bn_reestimate_rows=300"], 29, "is 300 rows .* were read with 600 rows"),
             ("early", [], ON, 5, None)]  # inside epoch 1, before any readout: nothing is lost
    assert train.main(b(*ON, "experiment.name=straight")) == 0
    for name, first, then, step, refusal in cases:
        exp = [f"experiment.name={name}"]
        with monkeypatch.context() as mp:
            stop_at_step(mp, step)
            assert train.main(b(*first, *exp)) == 3
        if refusal is None:
            assert train.main(b(*then, *exp)) == 0
            rec, straight = one_run(bnp, name), one_run(bnp, "straight")
            assert rec.summary["ema"] == straight.summary["ema"]
            assert all(same(ckpt(rec, f"{n}_best"), ckpt(straight, f"{n}_best")) for n in NAMES)
            continue
        with pytest.raises(RuntimeError, match=refusal):
            train.main(b(*then, *exp))
        assert train.main(b(*first, *exp, "--retry-failed")) == 0  # the run goes on with its own setting
        assert ("bn_reestimate" in one_run(bnp, name).summary["ema"]) == bool(first)

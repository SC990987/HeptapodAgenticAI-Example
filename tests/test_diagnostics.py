"""I003's issue metric in the val records, and step-level diagnostics behind runtime.diagnostics (CPU, synthetic data).

The issue metric (always on): auc_fall, auc_fall_max and auc_fall_max_epoch in every val record after the first equal a
recomputation from the val AUCs, also across a resume, a resume from a checkpoint written before the bookkeeping
existed, and a continuation. The diagnostics: switched on, they leave training bit-identical (AdamW with dropout and
kept EMAs, BatchNorm, LayerNorm with shortcuts, the paper protocol's SGD); their window and probe records hold what
higgs.diagnostics documents, with update RMS and gradient norms equal to a direct computation; the probe draws no
random numbers, changes no buffer and restores the mode; a resumed run writes the same records. The probe's
gain_off_share (E028) is the share of a normalized layer's units with |gain| < 1e-3, null without a norm, read in the
probe's one synchronization; the screen readout of q012 reads diagnostics files with and without it alike."""
import json
import math
import textwrap
from pathlib import Path

import numpy as np
import pytest
import torch

from labmind.config import config_hash, load_config
from labmind.interrupt import GracefulInterrupt
from labmind.tracking import Run
from labmind.tracking.runs import load_run, select_runs
from higgs import continuation, train
from higgs.diagnostics import (GAIN_OFF, LAYER_FIELDS, StepDiagnostics, _layer_stats, auc_fall_new, auc_fall_state,
                               auc_fall_update, preactivations, probe, read_records)
from higgs.model import build_model

TIMING = ("t", "samples_per_s", "evaluated_at", "session_seconds", "samples_per_second", "active_seconds")
FALL = ("auc_fall", "auc_fall_max", "auc_fall_max_epoch")
SPE = 24  # 1,200 synthetic training rows, batch 50
# E022's network and optimizer settings scaled down (as tests/test_ema_keep_best_mps.py): SiLU, AdamW with decoupled
# weight decay on the weight matrices, cosine with one warm-up epoch; a train log and a diagnostics window every 4 steps
MODERN = textwrap.dedent("""\
    experiment:
      name: modern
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
      lr: {kind: cosine, warmup_epochs: 1, min_lr: 1.0e-5}
      momentum: {kind: constant}
    train:
      batch_size: 50
      max_epochs: 6
      early_stopping: {monitor: val_loss, patience: 10, min_rel_improvement: 1.0e-5, min_epochs: 6}
      select: final
    eval:
      significance: {n_signal: 100, n_background: 1000, rel_background_uncertainty: 0.05, min_background_mc: 20}
    runtime: {device: cpu, log_every_steps: 4, checkpoint_every_minutes: 10}
    """)
DIAG = ["+runtime.diagnostics=true", "+runtime.diag_window_steps=4", "+runtime.diag_probe_every_steps=6"]
EMA = ["+train.ema_windows_epochs=[1, 2]", "+train.ema_every_steps=4", "+runtime.ema_eval_every_epochs=1",
       "+runtime.ema_keep_best=true"]
PAPER_2014 = ["--config", "configs/tiny.yaml", "train.max_epochs=12", "train.early_stopping.patience=2",
              "+train.early_stopping.rule=pylearn2_2014", "+train.early_stopping.max_stop_signals=3",
              "+train.ema_windows_epochs=[1, 2]", "+train.ema_every_steps=4"]


@pytest.fixture
def modern(tiny_project):
    (tiny_project / "configs" / "modern.yaml").write_text(MODERN)
    return tiny_project


def m(*extra):
    return ["--config", "configs/modern.yaml", *extra]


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
        return type(x) is type(y) and len(x) == len(y) and all(same(a, b) for a, b in zip(x, y))
    return x == y


def files(rec):
    return {p.relative_to(rec.path).as_posix() for p in rec.path.rglob("*") if p.is_file()}


def val_records(rec):
    return [without(e, *TIMING) for e in rec.evals if e.get("split", "val") == "val"]


def stop_at_step(mp, step):
    """Request a graceful stop at the first heartbeat at or after optimizer step ``step`` (a train-log interval inside
    an epoch, or an epoch end), as tests/test_ema_keep_best.py does."""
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


def recompute_falls(aucs):
    """[(auc_fall, auc_fall_max, auc_fall_max_epoch) or None per evaluation] from the val AUCs of epochs 1, 2, ..."""
    out, best, best_ep = [None], None, None
    for i in range(1, len(aucs)):
        fall = aucs[i - 1] - aucs[i]
        if best is None or fall > best:
            best, best_ep = fall, i + 1
        out.append((fall, best, best_ep))
    return out


def assert_falls_match_the_val_aucs(rec):
    ev = val_records(rec)
    assert [e["epoch"] for e in ev] == list(range(1, len(ev) + 1)) and len(ev) >= 4
    expected = recompute_falls([e["auc"] for e in ev])
    assert not any(k in ev[0] for k in FALL)  # the first evaluation has no previous one: the fields are omitted
    for e, exp in zip(ev[1:], expected[1:]):
        assert (e["auc_fall"], e["auc_fall_max"], e["auc_fall_max_epoch"]) == exp, e["epoch"]
    assert (rec.summary["auc_fall_max"], rec.summary["auc_fall_max_epoch"]) == expected[-1][1:]
    st = ckpt(rec)["state"]["auc_fall"]
    assert (st["max"], st["max_epoch"], st["prev"], st["prev_epoch"]) == (*expected[-1][1:], ev[-1]["auc"], len(ev))
    return [x[0] for x in expected[1:]]


# ---------------------------------------------------------------- the issue metric
def test_auc_fall_update_rules():
    st = auc_fall_new()
    assert auc_fall_update(st, 1, 0.80) == {}
    assert auc_fall_update(st, 2, 0.85) == {"auc_fall": pytest.approx(-0.05), "auc_fall_max": pytest.approx(-0.05),
                                            "auc_fall_max_epoch": 2}  # a rise is a negative fall
    assert auc_fall_update(st, 3, 0.75)["auc_fall_max_epoch"] == 3
    r = auc_fall_update(st, 4, 0.85)  # a rise does not lower the maximum
    assert (r["auc_fall_max"], r["auc_fall_max_epoch"]) == (pytest.approx(0.10), 3)
    r = auc_fall_update(st, 5, 0.75)  # an equal fall later keeps the earlier epoch (np.argmax's first maximum)
    assert r["auc_fall"] == r["auc_fall_max"] and r["auc_fall_max_epoch"] == 3
    assert auc_fall_state([(1, 0.5), (2, 0.6), (3, 0.4)]) == {"prev": 0.4, "prev_epoch": 3,
                                                              "max": 0.6 - 0.4, "max_epoch": 3}
    assert auc_fall_state([]) == auc_fall_new()


def test_auc_fall_in_every_val_record_equals_a_recomputation(modern):
    assert train.main(["--config", "configs/tiny.yaml", "train.max_epochs=8"]) == 0
    assert train.main(m("+model.dropout=0.1", "train.max_epochs=8", "train.early_stopping.min_epochs=8")) == 0
    falls = assert_falls_match_the_val_aucs(one_run(modern, "tiny"))
    falls += assert_falls_match_the_val_aucs(one_run(modern, "modern"))
    assert min(falls) < 0 < max(falls)  # rises and falls both occur, so the running maximum is exercised


def test_auc_fall_continues_across_a_resume(modern, monkeypatch):
    args = m(*EMA, "+model.dropout=0.1")
    assert train.main(args + ["experiment.name=ref"]) == 0
    ref = one_run(modern, "ref")
    assert_falls_match_the_val_aucs(ref)
    # stopped inside epoch 4; after epoch 3's evaluation; after epoch 3's last batch, before its evaluation (a train
    # log at the epoch's last step: the resumed run trains no batch and evaluates first). The log cadence is a
    # runtime key: the val records do not depend on it.
    for name, step, log, prev in (("cut-mid", 3 * SPE + 5, 5, 3), ("cut-end", 3 * SPE, 5, 3),
                                  ("cut-before-eval", 3 * SPE, 4, 2)):
        run_args = args + [f"runtime.log_every_steps={log}", f"experiment.name={name}"]
        with monkeypatch.context() as mp:
            stop_at_step(mp, step)
            assert train.main(run_args) == 3
        saved = ckpt(one_run(modern, name))["state"]
        assert (saved["auc_fall"]["prev_epoch"], saved["step"]) == (prev, step)
        assert train.main(run_args) == 0
        cut = one_run(modern, name)
        got, want = val_records(cut), val_records(ref)
        if name == "cut-before-eval":
            # Already so before I003 (HEAD 3da9ff7): a run resumed at an epoch's last step logs, in that epoch's val
            # record, the learning rate of the step after it. Training is unaffected; only this field differs.
            assert got[2]["lr"] != want[2]["lr"]
            got[2]["lr"] = want[2]["lr"]
        assert cut.status["resumes"] == 1 and got == want
        assert (cut.summary["auc_fall_max"], cut.summary["auc_fall_max_epoch"]) == \
            (ref.summary["auc_fall_max"], ref.summary["auc_fall_max_epoch"])
        assert same(ckpt(cut)["state"]["auc_fall"], ckpt(ref)["state"]["auc_fall"])


def test_auc_fall_is_rebuilt_for_a_checkpoint_written_before_it(modern, monkeypatch):
    # q007's case: a run checkpointed by the code before this change and resumed by this code
    args = m("+model.dropout=0.1")
    assert train.main(args + ["experiment.name=ref"]) == 0
    ref = one_run(modern, "ref")
    for name, broken in (("old", False), ("old-broken", True)):
        with monkeypatch.context() as mp:
            stop_at_step(mp, 3 * SPE + 5)
            assert train.main(args + [f"experiment.name={name}"]) == 3
        rec = one_run(modern, name)
        saved = ckpt(rec)
        del saved["state"]["auc_fall"]
        torch.save(saved, rec.path / "checkpoints" / "last.pt")
        with monkeypatch.context() as mp:
            if broken:  # the rebuild must never stop training: it starts afresh and records why
                def fail(*a, **k):
                    raise OSError("unreadable metrics")
                mp.setattr(continuation, "logged_values", fail)
            assert train.main(args + [f"experiment.name={name}"]) == 0
        rec = one_run(modern, name)
        ev, ev_ref = val_records(rec), val_records(ref)
        assert [without(e, *FALL) for e in ev] == [without(e, *FALL) for e in ev_ref]  # training unchanged
        if not broken:
            assert ev == ev_ref and rec.summary["auc_fall_max"] == ref.summary["auc_fall_max"]
            continue
        (event,) = rec.events_named("auc_fall_restart")
        assert event["epoch"] == 3 and "unreadable metrics" in event["reason"]
        assert not any(k in ev[3] for k in FALL)  # epoch 4, the first evaluation after the restart
        tail = recompute_falls([e["auc"] for e in ev[3:]])  # epochs 4-6 as 1-3
        assert [(e["auc_fall"], e["auc_fall_max"], e["auc_fall_max_epoch"]) for e in ev[4:]] == \
            [(f, mx, ep + 3) for f, mx, ep in tail[1:]]


def test_a_continuation_continues_auc_fall_over_its_source(tiny_project):
    # an exp-decay schedule depends on the step only, so epochs 4-7 of a continuation of a 3-epoch run are the epochs
    # 4-7 of a 7-epoch run (tests/test_continuation.py), and so are their issue-metric fields
    assert train.main(["--config", "configs/tiny.yaml", "experiment.name=src", "train.max_epochs=3"]) == 0
    src = one_run(tiny_project, "src")
    init = f"+train.init_from={src.path.relative_to(tiny_project).as_posix()}"
    assert train.main(["--config", "configs/tiny.yaml", "experiment.name=cont", "train.max_epochs=7", init]) == 0
    assert train.main(["--config", "configs/tiny.yaml", "experiment.name=whole", "train.max_epochs=7"]) == 0
    cont, whole = one_run(tiny_project, "cont"), one_run(tiny_project, "whole")
    ev_c, ev_w = val_records(cont), val_records(whole)
    assert [e["epoch"] for e in ev_c] == [4, 5, 6, 7]
    assert [{k: e[k] for k in ("auc", *FALL)} for e in ev_c] == [{k: e[k] for k in ("auc", *FALL)} for e in ev_w[3:]]
    assert ev_c[0]["auc_fall"] == val_records(src)[-1]["auc"] - ev_c[0]["auc"]
    assert (cont.summary["auc_fall_max"], cont.summary["auc_fall_max_epoch"]) == \
        (whole.summary["auc_fall_max"], whole.summary["auc_fall_max_epoch"])


# ---------------------------------------------------------------- diagnostics leave training unchanged
CASES = {
    "adamw-dropout-kept-emas": m(*EMA, "+model.dropout=0.1"),  # E015's and E022's code paths (dropout draws numbers)
    "batchnorm-dropout": m("model.norm=batch", "+model.dropout=0.1"),  # buffers the probe must not touch
    "layernorm-shortcuts": m("model.norm=layer", "model.residual=true"),
    "paper-sgd-2014": PAPER_2014,  # q007's code path: SGD, the pylearn2_2014 rule, EMAs
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_diagnostics_leave_training_bit_identical(modern, case):
    args = CASES[case]
    assert train.main(args + ["experiment.name=diag-off"]) == 0
    assert train.main(args + DIAG + ["experiment.name=diag-on"]) == 0
    off, on = one_run(modern, "diag-off"), one_run(modern, "diag-on")
    assert off.config_hash == on.config_hash  # runtime keys: the run id does not change
    x, y = ckpt(off), ckpt(on)
    assert set(y) - set(x) == {"diagnostics"} and "diagnostics" not in x  # last.pt is unchanged with the switch off
    assert same(without(x, "state"), without(y, "state", "diagnostics"))  # model, optimizer, every RNG, EMAs
    assert same(without(x["state"], "samples_per_s"), without(y["state"], "samples_per_s"))
    for name in ("best", "es_trigger", "ema1", "ema2", "ema1_best", "ema2_best"):
        if (off.path / "checkpoints" / f"{name}.pt").is_file():
            assert same(ckpt(off, name), ckpt(on, name)), name
    assert [without(r, *TIMING) for r in off.train] == [without(r, *TIMING) for r in on.train] != []
    assert val_records(off) == val_records(on)
    for stem in ("val",) + (("val@ema1", "val@ema2") if "ema" in case else ()):
        a, b = (json.loads((r.path / "eval" / f"{stem}.json").read_text()) for r in (off, on))
        assert without(a, *TIMING) == without(b, *TIMING), stem
    assert without(off.summary, *TIMING) == without(on.summary, *TIMING, "diagnostics")
    assert files(on) - files(off) == {"diagnostics.jsonl"} and files(off) <= files(on)
    recs = read_records(on.path / "diagnostics.jsonl")
    windows = [r for r in recs if r["kind"] == "window"]
    probes = [r for r in recs if r["kind"] == "probe"]
    assert len(windows) == math.ceil(on.summary["steps"] / 4) and len(probes) == on.summary["steps"] // 6
    names = [r for r in recs if r["kind"] == "start"][0]["params"]
    for w in windows:
        assert_window_consistent(w, names, adam=case != "paper-sgd-2014")
    if case == "paper-sgd-2014":  # SGD has no second moment
        assert all(w["update_rms_max"] is None for w in windows)
        assert all(p["sqrt_vhat_below_1e-8"] is None for p in probes)
    else:
        assert all(all(v is not None and v > 0 for v in w["update_rms_max"].values()) for w in windows)
        assert all(v is not None and v > 0 for w in windows for x in w["update_rms_steps"].values() for v in x)


# ---------------------------------------------------------------- what the records hold
def test_window_and_probe_records(modern):
    assert train.main(m(*DIAG, "+model.dropout=0.1", "experiment.name=d")) == 0
    rec = one_run(modern, "d")
    recs = read_records(rec.path / "diagnostics.jsonl")
    (start,) = [r for r in recs if r["kind"] == "start"]
    names = [n for n, _ in build_model(28, load_config("configs/modern.yaml", [])["model"]).named_parameters()]
    weights = [n for n in names if n.endswith("linear.weight")] + ["out.weight"]
    assert (start["step"], start["window_steps"], start["probe_every_steps"], start["probe_rows"]) == (0, 4, 6, 400)
    assert (start["params"], start["weight_matrices"], start["optimizer"]) == (names, weights, "adamw")
    windows = [r for r in recs if r["kind"] == "window"]
    assert [w["step"] for w in windows] == list(range(4, 6 * SPE + 1, 4))
    train_at = {r["step"]: r for r in rec.train}  # a train record every 4 steps: the same intervals as the windows
    for w in windows:
        assert w["n_steps"] == 4 and w["epoch"] == (w["step"] - 1) // SPE
        t = train_at[w["step"]]
        assert (w["epoch"], w["lr"], w["loss_mean"]) == (t["epoch"], t["lr"], t["loss"])  # exactly
        assert w["loss_max"] >= w["loss_mean"] > 0
        assert list(w["grad_norm_max"]) == names == list(w["update_rms_max"])
        assert_window_consistent(w, names)
        assert all(0 < v < math.inf for v in w["grad_norm_max"].values())
        assert w["global_grad_norm_max"] >= max(w["grad_norm_max"].values()) * (1 - 1e-6)
        # g**2 / v_hat <= 1 / (1 - beta2) for every entry, so the RMS is at most sqrt(1000)
        assert all(0 < v <= math.sqrt(1 / (1 - 0.999)) * (1 + 1e-5) for v in w["update_rms_max"].values())
    probes = [r for r in recs if r["kind"] == "probe"]
    assert [p["step"] for p in probes] == list(range(6, 6 * SPE + 1, 6))
    for p in probes:
        assert p["epoch"] == (p["step"] - 1) // SPE and p["rows"] == 400 and p["logit_sd"] > 0
        assert [x["layer"] for x in p["layers"]] == [1, 2, 3]
        for x in p["layers"]:
            assert 0 <= x["dead"] <= x["max_below_0"] <= 1 and 0 <= x["bias_below_m10"] <= 1
            assert math.isfinite(x["pre_median"]) and math.isfinite(x["bias_median"])
        assert list(p["sqrt_vhat_below_1e-8"]) == weights
        assert all(0 <= v <= 1 for v in p["sqrt_vhat_below_1e-8"].values())
    assert rec.summary["diagnostics"] == {"file": "diagnostics.jsonl", "window_steps": 4, "probe_every_steps": 6,
                                          "probe_rows": 400}


def test_the_last_window_is_flushed_at_the_end_of_training(modern):
    assert train.main(m("+runtime.diagnostics=true", "+runtime.diag_window_steps=5", "experiment.name=w5")) == 0
    windows = [r for r in read_records(one_run(modern, "w5").path / "diagnostics.jsonl") if r["kind"] == "window"]
    assert [w["step"] for w in windows] == list(range(5, 144, 5)) + [144]  # 6 x 24 steps: 28 windows of 5, then 4
    assert [w["n_steps"] for w in windows] == [5] * 28 + [4] and windows[-1]["epoch"] == 5


def test_a_resumed_run_writes_the_same_records(modern, monkeypatch):
    args = m(*DIAG, *EMA, "+model.dropout=0.1", "runtime.log_every_steps=5")
    assert train.main(args + ["experiment.name=ref"]) == 0
    ref = read_records(one_run(modern, "ref").path / "diagnostics.jsonl")
    n_params = len([r for r in ref if r["kind"] == "start"][0]["params"])
    # steps 53 (53 % 4 = 1) and 63 (3 steps of their window done), and 72 (an epoch's end, a window's end)
    for name, step in (("mid-window", 2 * SPE + 5), ("mid-window-3", 2 * SPE + 15), ("epoch-end", 3 * SPE)):
        with monkeypatch.context() as mp:
            stop_at_step(mp, step)
            assert train.main(args + [f"experiment.name={name}"]) == 3
        saved = ckpt(one_run(modern, name))
        assert saved["state"]["step"] == step
        assert saved["diagnostics"]["n_steps"] == step % 4  # the partial window's rows, loss and update-RMS sums
        assert tuple(saved["diagnostics"]["per_step"].shape) == (step % 4, 1 + n_params)
        assert train.main(args + [f"experiment.name={name}"]) == 0
        cut = read_records(one_run(modern, name).path / "diagnostics.jsonl")
        assert [r["from_step"] for r in cut if r["kind"] == "resume"] == [saved["state"]["step"]]
        assert [r["partial_window_steps"] for r in cut if r["kind"] == "start"] == [0, saved["state"]["step"] % 4]

        def body(recs):
            return [without(r, "t") for r in recs if r["kind"] in ("window", "probe")]

        assert body(cut) == body(ref) and len(body(ref)) == 36 + 24


# ---------------------------------------------------------------- the computations, directly
def _setup(opt_kind="adamw", seed=0):
    torch.manual_seed(seed)
    model = build_model(6, {"widths": [8, 8], "activation": "silu", "init": "torch"})
    if opt_kind in ("adamw", "adamw-large-eps"):  # with eps 0.02 the floor eps**2 binds for some entries
        opt, _ = train.make_optimizer(model, {"name": "adamw", "lr": 1e-2, "weight_decay": 0.1, "betas": [0.9, 0.99],
                                              "eps": 1e-8 if opt_kind == "adamw" else 0.02})
    elif opt_kind == "adamw-two-eps":  # not what make_optimizer builds: the per-tensor path
        w = model.weight_matrices()
        rest = [p for p in model.parameters() if all(p is not q for q in w)]
        opt = torch.optim.AdamW([{"params": w, "eps": 1e-8}, {"params": rest, "eps": 1e-3}], lr=1e-2,
                                betas=(0.9, 0.99), weight_decay=0.1)
    else:
        opt, _ = train.make_optimizer(model, {"name": "sgd", "lr": 0.05, "momentum": 0.9, "l2_coeff": 1e-3})
    return model, opt


@pytest.mark.parametrize("opt_kind", ["adamw", "adamw-large-eps", "adamw-two-eps", "sgd"])
def test_update_rms_and_gradient_norms_equal_a_direct_computation(tmp_path, opt_kind):
    model, opt = _setup(opt_kind)
    path = tmp_path / "d.jsonl"
    diag = StepDiagnostics(model, opt, path, torch.randn(50, 6), window_steps=1, probe_every_steps=1000)
    assert getattr(diag, "uniform", None) is {"adamw": True, "adamw-large-eps": True, "adamw-two-eps": False,
                                              "sgd": None}[opt_kind]
    floored = 0  # entries where v_hat < eps**2, so the floor decides the update
    gen = torch.Generator().manual_seed(1)
    for step in range(1, 7):
        x, y = torch.randn(32, 6, generator=gen), torch.randint(0, 2, (32,), generator=gen).float()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if step == 4:  # a tensor without gradient in one step (zero gradient): RMS 0 there
            model.blocks[1].linear.bias.grad.zero_()
        grads = {n: p.grad.detach().double().clone() for n, p in model.named_parameters()}
        opt.step()
        diag.after_step(loss, step, 0, 0.01)
        (w,) = [r for r in read_records(path) if r["kind"] == "window" and r["step"] == step]
        assert w["loss_mean"] == float(loss.detach()) and w["loss_max"] == pytest.approx(float(loss.detach()), rel=1e-7)
        for n, p in model.named_parameters():
            g = grads[n]
            assert torch.equal(p.grad.double(), g)  # the optimizer step left the gradient unchanged
            assert w["grad_norm_max"][n] == pytest.approx(float(g.norm()), rel=1e-6, abs=1e-12)
            if opt_kind == "sgd":
                continue
            st, group = opt.state[p], next(gr for gr in opt.param_groups if any(q is p for q in gr["params"]))
            vhat = st["exp_avg_sq"].double() / (1 - group["betas"][1] ** float(st["step"]))
            floored += int((vhat < group["eps"] ** 2).sum())
            rms = float(torch.sqrt((g ** 2 / torch.clamp(vhat, min=group["eps"] ** 2)).mean()))
            assert w["update_rms_max"][n] == pytest.approx(rms, rel=1e-5, abs=1e-9), (n, step)
            if step == 1 and n.endswith("weight"):  # v_hat = g**2 after the first step: RMS 1 unless the floor binds
                assert rms == pytest.approx(float((g ** 2 / group["eps"] ** 2).clamp(max=1).mean().sqrt()), rel=1e-5)
        total = math.sqrt(sum(float((g ** 2).sum()) for g in grads.values()))
        assert w["global_grad_norm_max"] == pytest.approx(total, rel=1e-6)
        assert (w["update_rms_max"] is None) == (opt_kind == "sgd")
    assert w["update_rms_max"] is None or w["update_rms_max"]["blocks.1.linear.bias"] > 0
    assert (floored > 0) == (opt_kind in ("adamw-large-eps", "adamw-two-eps"))


def assert_window_consistent(w, names, adam=True):
    """A window's per-step lists against its own summaries: one value per step; the maxima are the lists' maxima,
    exactly; the mean is the list's mean up to the float32 sum."""
    k = w["n_steps"]
    assert len(w["loss_steps"]) == k >= 1
    assert w["loss_max"] == max(w["loss_steps"])
    assert w["loss_mean"] == pytest.approx(sum(w["loss_steps"]) / k, rel=2e-6)
    if not adam:
        assert w["update_rms_steps"] is None and w["update_rms_max"] is None
        return
    assert list(w["update_rms_steps"]) == names == list(w["update_rms_max"])
    for n in names:
        assert len(w["update_rms_steps"][n]) == k and w["update_rms_max"][n] == max(w["update_rms_steps"][n]), n


@pytest.mark.parametrize("opt_kind", ["adamw", "adamw-large-eps", "adamw-two-eps", "sgd"])
def test_per_step_values_equal_a_direct_computation(tmp_path, opt_kind):
    # windows of 4 steps: steps 1-4 and 5-8, then the partial window of steps 9-10 written at the end of training
    model, opt = _setup(opt_kind, seed=3)
    path = tmp_path / "d.jsonl"
    diag = StepDiagnostics(model, opt, path, torch.randn(50, 6), window_steps=4, probe_every_steps=1000)
    names = [n for n, _ in model.named_parameters()]
    gen = torch.Generator().manual_seed(5)
    losses, rms, floored = [], [], 0
    for step in range(1, 11):
        x, y = torch.randn(32, 6, generator=gen) * (1 + step % 3), torch.randint(0, 2, (32,), generator=gen).float()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grads = {n: p.grad.detach().double().clone() for n, p in model.named_parameters()}
        opt.step()
        diag.after_step(loss, step, 0, 0.01)
        losses.append(loss.detach().clone())
        if opt_kind == "sgd":
            continue
        row = {}
        for n, p in model.named_parameters():  # sqrt(mean(g**2 / max(v_hat, eps**2))) in float64
            st, group = opt.state[p], next(gr for gr in opt.param_groups if any(q is p for q in gr["params"]))
            vhat = st["exp_avg_sq"].double() / (1 - group["betas"][1] ** float(st["step"]))
            floored += int((vhat < group["eps"] ** 2).sum())
            row[n] = float(torch.sqrt((grads[n] ** 2 / torch.clamp(vhat, min=group["eps"] ** 2)).mean()))
        rms.append(row)
    diag.flush(10, 0, 0.01)
    windows = [r for r in read_records(path) if r["kind"] == "window"]
    assert [(w["step"], w["n_steps"]) for w in windows] == [(4, 4), (8, 4), (10, 2)]
    for w in windows:
        assert_window_consistent(w, names, adam=opt_kind != "sgd")
        for i, s in enumerate(range(w["step"] - w["n_steps"] + 1, w["step"] + 1)):  # steps step - n_steps + 1 .. step
            got = w["loss_steps"][i]
            assert torch.tensor(got, dtype=torch.float32) == losses[s - 1]  # the float32 batch loss, round-tripped
            if opt_kind != "sgd":
                for n in names:
                    assert w["update_rms_steps"][n][i] == pytest.approx(rms[s - 1][n], rel=1e-5, abs=1e-9), (n, s)
    assert (floored > 0) == (opt_kind in ("adamw-large-eps", "adamw-two-eps"))  # the eps floor binds there
    if opt_kind != "sgd":  # the values vary from step to step, so a step's row cannot pass for another's
        assert len({w["update_rms_steps"]["blocks.0.linear.weight"][0] for w in windows}) == 3


def test_window_maxima_over_several_steps(tmp_path):
    model, opt = _setup()
    path = tmp_path / "d.jsonl"
    diag = StepDiagnostics(model, opt, path, torch.randn(50, 6), window_steps=3, probe_every_steps=1000)
    gen, norms, losses = torch.Generator().manual_seed(2), [], []
    for step in range(1, 7):  # inputs shrink, so the second window's maxima are below the first's
        x, y = torch.randn(32, 6, generator=gen) * 4 ** -step, torch.randint(0, 2, (32,), generator=gen).float()
        y[: step * 5] = 1 - y[: step * 5]
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norms.append({n: float(p.grad.norm()) for n, p in model.named_parameters()})
        losses.append(loss.detach())
        opt.step()
        diag.after_step(loss, step, step // 4, 0.01)
    w1, w2 = [r for r in read_records(path) if r["kind"] == "window"]
    assert [(w["step"], w["epoch"], w["n_steps"]) for w in (w1, w2)] == [(3, 0, 3), (6, 1, 3)]
    for w, sl in ((w1, slice(0, 3)), (w2, slice(3, 6))):  # each window's own steps only
        a, b, c = losses[sl]
        assert w["loss_mean"] == float(a + b + c) / 3  # float32 sum, as the train records
        assert w["loss_max"] == pytest.approx(max(float(v) for v in losses[sl]), rel=1e-7)
        for n in norms[0]:
            assert w["grad_norm_max"][n] == pytest.approx(max(s[n] for s in norms[sl]), rel=1e-6)
    assert w2["grad_norm_max"]["blocks.0.linear.weight"] < w1["grad_norm_max"]["blocks.0.linear.weight"]


def test_read_records_applies_the_resume_rewinds(tmp_path):
    # a crash after the checkpoint at step 50: the windows at 75 and 100 and the probe at 100 are written again
    recs = [{"kind": "start", "step": 0}] + [{"kind": "window", "step": s} for s in (25, 50, 75, 100)] + \
        [{"kind": "probe", "step": 100}, {"kind": "resume", "from_step": 50}, {"kind": "start", "step": 50}] + \
        [{"kind": "window", "step": s, "again": True} for s in (75, 100)] + [{"kind": "probe", "step": 100}]
    path = tmp_path / "d.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in recs) + "\n")
    got = read_records(path)
    assert [(r["kind"], r.get("step", r.get("from_step"))) for r in got] == \
        [("start", 0), ("window", 25), ("window", 50), ("resume", 50), ("start", 50), ("window", 75),
         ("window", 100), ("probe", 100)]
    assert all(r.get("again") for r in got if r["kind"] == "window" and r["step"] > 50)


def test_adamw_and_sgd_leave_the_gradients_unchanged():
    for foreach in (False, True):
        for kind in ("adamw", "sgd"):
            torch.manual_seed(0)
            lin = torch.nn.Linear(8, 4)
            opt = (torch.optim.AdamW(lin.parameters(), lr=1e-2, weight_decay=0.1, foreach=foreach) if kind == "adamw"
                   else torch.optim.SGD(lin.parameters(), lr=1e-2, momentum=0.9, weight_decay=0.1, foreach=foreach))
            for _ in range(2):
                opt.zero_grad()
                lin(torch.randn(16, 8)).pow(2).mean().backward()
                g = [p.grad.clone() for p in lin.parameters()]
                opt.step()
                assert all(torch.equal(a, p.grad) for a, p in zip(g, lin.parameters())), (kind, foreach)


@pytest.mark.parametrize("cfg", [{"norm": "none"}, {"norm": "layer"}, {"norm": "batch"},
                                 {"norm": "layer", "residual": True},
                                 {"norm": "batch", "residual": True, "dropout": 0.2},
                                 {"dropout": 0.1, "dropout_top": 0.3}])
def test_preactivations_mirror_the_model(cfg):
    torch.manual_seed(0)
    model = build_model(28, {"widths": [16, 16, 16], "activation": "silu", "init": "torch", **cfg})
    model.train()
    for _ in range(3):
        model(torch.randn(64, 28))  # batch norm: running statistics away from their start
    model.eval()
    x = torch.randn(100, 28)
    logits, pre = preactivations(model, x)
    assert torch.equal(logits, model(x)) and len(pre) == 3 and all(z.shape == (100, 16) for z in pre)
    blk = model.blocks[1]  # the pre-activation is the activation's input: after the norm, if any
    h = blk.linear(model.blocks[0](x))
    assert torch.equal(pre[1], blk.norm(h) if blk.norm is not None else h)


def test_the_probe_draws_no_random_numbers_changes_no_buffer_and_restores_the_mode():
    torch.manual_seed(0)
    model = build_model(28, {"widths": [16, 16], "activation": "silu", "init": "torch", "norm": "batch",
                             "dropout": 0.3})
    opt, _ = train.make_optimizer(model, {"name": "adamw", "lr": 1e-2, "weight_decay": 0.1})
    model.train()
    model(torch.randn(64, 28)).sum().backward()
    opt.step()
    buffers = {k: v.clone() for k, v in model.named_buffers()}
    weights = model.weight_matrices()
    names = [n for n, p in model.named_parameters() if any(p is w for w in weights)]
    for mode in (True, False):
        model.train(mode)
        x = torch.randn(200, 28)
        rng = torch.get_rng_state()
        out = probe(model, x, opt, names, weights)
        assert torch.equal(torch.get_rng_state(), rng) and model.training is mode
        assert all(m.training is mode for m in model.modules())
        assert all(torch.equal(v, buffers[k]) for k, v in model.named_buffers())  # running stats, batch counts
        assert out["rows"] == 200 and len(out["layers"]) == 2 and set(out["sqrt_vhat_below_1e-8"]) == set(names)


def test_probe_values_on_a_network_with_a_dead_layer():
    torch.manual_seed(0)
    model = build_model(28, {"widths": [16, 16, 16], "activation": "silu", "init": "torch"})
    opt, _ = train.make_optimizer(model, {"name": "adamw", "lr": 1e-3, "weight_decay": 0.0})
    weights = model.weight_matrices()
    names = ["blocks.0.linear.weight", "blocks.1.linear.weight", "blocks.2.linear.weight", "out.weight"]
    with torch.no_grad():  # hidden layer 2 dead: every pre-activation is its bias, -100 for 12 units, -5 for 4
        model.blocks[1].linear.weight.zero_()
        model.blocks[1].linear.bias.fill_(-100.0)
        model.blocks[1].linear.bias[:4] = -5.0
    x = torch.randn(300, 28)
    out = probe(model, x, opt, names, weights)
    assert out["sqrt_vhat_below_1e-8"] == {n: None for n in names}  # no AdamW step yet: no second moment
    l1, l2, l3 = out["layers"]
    z1 = model.blocks[0].linear(x).detach()
    top = z1.max(dim=0).values
    assert l1["dead"] == pytest.approx(float((top < -10).float().mean())) and l1["max_below_0"] == \
        pytest.approx(float((top < 0).float().mean()))
    assert l1["pre_median"] == pytest.approx(float(z1.median()), rel=1e-6)
    assert l1["bias_median"] == pytest.approx(float(model.blocks[0].linear.bias.detach().median()), rel=1e-6)
    assert (l2["dead"], l2["max_below_0"], l2["pre_median"], l2["bias_median"], l2["bias_below_m10"]) == \
        (0.75, 1.0, -100.0, -100.0, 0.75)
    # layer 3 sees the same input in every row, so the output is constant: logit SD 0 (up to the matmul's rounding)
    assert out["logit_sd"] == pytest.approx(0.0, abs=1e-5)
    # one AdamW step: layer 2's weights get no gradient through SiLU's flat region at -100... but the 4 units at -5 do
    loss = torch.nn.functional.binary_cross_entropy_with_logits(model(x), torch.ones(300))
    loss.backward()
    opt.step()
    out = probe(model, x, opt, names, weights)
    w2 = opt.state[model.blocks[1].linear.weight]["exp_avg_sq"]
    expected = float((torch.sqrt(w2 / (1 - 0.999)) < 1e-8).float().mean())
    assert out["sqrt_vhat_below_1e-8"]["blocks.1.linear.weight"] == pytest.approx(expected) and expected >= 0.75


# ---------------------------------------------------------------- gain_off_share (E028: units the norm gain switches off)
GAINS = [0.0, 5e-4, -5e-4, 9.99e-4, -9.99e-4, 1e-3, -1e-3, 2e-3]  # the first five have |gain| < 1e-3


def _probe_setup(norm, adam_step=True):
    torch.manual_seed(0)
    model = build_model(28, {"widths": [16, 16, 16], "activation": "silu", "init": "torch", "norm": norm})
    opt, _ = train.make_optimizer(model, {"name": "adamw", "lr": 1e-3, "weight_decay": 0.0})
    if adam_step:
        model.train()
        torch.nn.functional.binary_cross_entropy_with_logits(model(torch.randn(64, 28)), torch.ones(64)).backward()
        opt.step()
    weights = model.weight_matrices()
    names = [n for n, p in model.named_parameters() if any(p is w for w in weights)]
    return model, opt, names, weights


@pytest.mark.parametrize("norm", ["batch", "layer", "none"])
def test_gain_off_share_is_the_share_of_units_with_a_gain_below_1e_3(norm):
    model, opt, names, weights = _probe_setup(norm)
    x = torch.randn(300, 28)
    before = probe(model, x, opt, names, weights)
    if norm != "none":
        with torch.no_grad():
            model.blocks[0].norm.weight[:8] = torch.tensor(GAINS)
            model.blocks[1].norm.weight.zero_()  # layer 3 keeps its gains (about 1 after one step)
    out = probe(model, x, opt, names, weights)
    shares = [L["gain_off_share"] for L in out["layers"]]
    if norm == "none":  # no norm, no gain: null
        assert shares == [None] * 3 == [L["gain_off_share"] for L in before["layers"]]
        return
    assert [L["gain_off_share"] for L in before["layers"]] == [0.0] * 3
    assert shares == [5 / 16, 1.0, 0.0]
    # the share the readout of E028 takes from a checkpoint: |gain| < 1e-3 in the stored parameters
    sd = model.state_dict()
    assert shares == [float((sd[f"blocks.{i}.norm.weight"].abs() < 1e-3).double().mean()) for i in range(3)]
    # the gain switches the unit off: its pre-activation is the norm's bias in every row
    _, pre = preactivations(model.eval(), x)
    assert torch.equal(pre[1], model.blocks[1].norm.bias.detach().expand(300, 16))


def test_gain_off_share_leaves_the_other_layer_fields_unchanged():
    torch.manual_seed(1)
    z, bias = torch.randn(200, 16) * 3, torch.randn(16) * 20
    gain = torch.ones(16)
    gain[:3] = torch.tensor([0.0, -2e-4, 5e-3])
    without_gain, with_gain = _layer_stats(z, bias), _layer_stats(z, bias, gain)
    assert torch.equal(without_gain[:5], with_gain[:5]) and math.isnan(float(without_gain[5]))
    assert float(with_gain[5]) == 2 / 16 and LAYER_FIELDS[-1] == "gain_off_share" and GAIN_OFF == 1e-3


@pytest.mark.parametrize("norm", ["batch", "layer", "none"])
def test_the_probe_reads_the_device_once(monkeypatch, norm):
    # the field comes in the probe's one synchronization: one tolist(), no item(), no other read of a tensor's value
    # but float() of AdamW's step counters, which live on the host (as before the field existed)
    model, opt, names, weights = _probe_setup(norm)
    calls = []
    for name in ("tolist", "item", "__float__", "__int__", "__bool__", "__index__", "cpu", "numpy"):
        def counted(self, *a, _orig=getattr(torch.Tensor, name), _name=name, **k):
            calls.append((_name, self))
            return _orig(self, *a, **k)
        monkeypatch.setattr(torch.Tensor, name, counted)
    probe(model, torch.randn(300, 28), opt, names, weights)
    monkeypatch.undo()
    steps = [opt.state[w]["step"] for w in weights]
    assert [n for n, _ in calls if n == "tolist"] == ["tolist"]
    floats = [t for n, t in calls if n == "__float__"]
    assert len(floats) == len(weights) and all(any(t is s for s in steps) for t in floats)
    assert all(s.device.type == "cpu" for s in steps)
    assert {n for n, _ in calls} <= {"tolist", "__float__"}


@pytest.mark.parametrize("norm", ["batch", "layer", "none"])
def test_training_writes_gain_off_share_in_every_probe(modern, norm):
    assert train.main(m(*DIAG, f"model.norm={norm}", "experiment.name=gain")) == 0
    rec = one_run(modern, "gain")
    probes = [r for r in read_records(rec.path / "diagnostics.jsonl") if r["kind"] == "probe"]
    assert [p["step"] for p in probes] == list(range(6, 6 * SPE + 1, 6))
    for p in probes:
        assert [list(L) for L in p["layers"]] == [["layer", *LAYER_FIELDS]] * 3
        assert all((L["gain_off_share"] is None) if norm == "none" else 0 <= L["gain_off_share"] <= 1
                   for L in p["layers"])
    if norm != "none":  # the last probe follows the last update: the share in last.pt's parameters
        sd = ckpt(rec)["model"]
        assert [L["gain_off_share"] for L in probes[-1]["layers"]] == \
            [float((sd[f"blocks.{i}.norm.weight"].abs() < 1e-3).double().mean()) for i in range(3)]


def _screen_readout():
    """analysis/i003_screen_readout.py, the registered readout of q012 (E023), under a name of its own."""
    import importlib.util
    import sys

    path = Path(__file__).resolve().parents[1] / "analysis" / "i003_screen_readout.py"
    spec = importlib.util.spec_from_file_location("i003_screen_readout_for_diagnostics", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_the_screen_readout_reads_diagnostics_with_and_without_gain_off_share(modern, tmp_path):
    # q012's diagnostics files (E023) were written before the field; the screen readout reads both formats alike
    sr = _screen_readout()
    assert train.main(m("+runtime.diagnostics=true", "+runtime.diag_window_steps=25",
                        "+runtime.diag_probe_every_steps=25", "model.norm=batch", "experiment.name=w25")) == 0
    rec = one_run(modern, "w25")
    old = tmp_path / "before-the-field"
    old.mkdir()
    lines = []
    for line in (rec.path / "diagnostics.jsonl").read_text().splitlines():
        r = json.loads(line)
        for L in r.get("layers", []) if r.get("kind") == "probe" else []:
            assert L.pop("gain_off_share") == 0.0
        lines.append(json.dumps(r, separators=(",", ":")))
    (old / "diagnostics.jsonl").write_text("\n".join(lines) + "\n")
    new_d, old_d = sr.diagnostics_of(rec.path, "new"), sr.diagnostics_of(old, "old")
    assert len(new_d["windows"]["last"]) == 6 and new_d["windows"]["last"][-1] == 6 * SPE  # the last one partial
    for k in ("first", "last", "loss_mean"):
        assert np.array_equal(new_d["windows"][k], old_d["windows"][k])
    assert np.array_equal(new_d["loss"], old_d["loss"]) and np.array_equal(new_d["rms"], old_d["rms"])
    assert (new_d["params"], new_d["weights"]) == (old_d["params"], old_d["weights"])
    assert [[without(L, "gain_off_share") for L in p["layers"]] for p in new_d["probes"]] == \
        [p["layers"] for p in old_d["probes"]] and len(new_d["probes"]) == 5
    spikes = np.zeros(len(new_d["loss"]), dtype=bool)
    spikes[[9, 60]] = True
    assert sr.deaths(new_d["probes"], 30, spikes) == sr.deaths(old_d["probes"], 30, spikes)


# ---------------------------------------------------------------- config
def test_runtime_keys_do_not_enter_the_run_id():
    path = Path(__file__).resolve().parents[1] / "configs" / "modern" / "i002_dropout0.1.yaml"
    base = load_config(path, [])
    on = load_config(path, ["+runtime.diagnostics=true",
                            "+runtime.diag_window_steps=7", "+runtime.diag_probe_every_steps=99"])
    assert config_hash(base) == config_hash(on) == "8ee4930a6d"


def test_config_checks(modern):
    with pytest.raises(ValueError, match="true or false"):
        train.main(m("+runtime.diagnostics=1", "experiment.name=bad1"))
    with pytest.raises(ValueError, match=">= 1"):
        train.main(m("+runtime.diagnostics=true", "+runtime.diag_window_steps=0", "experiment.name=bad2"))
    assert train.main(m("+runtime.diagnostics=false", "train.max_epochs=1", "train.early_stopping.min_epochs=1",
                        "experiment.name=diag-off")) == 0
    assert not (one_run(modern, "diag-off").path / "diagnostics.jsonl").exists()

"""train.distill (E032; higgs.distill): training on the teachers' mean probability of each training row instead of its
0/1 label (CPU, synthetic data, seconds).

The soft-target loss is the binary cross-entropy against the target, and a run whose targets are exactly its labels
trains bit-identically to the run without train.distill (which also shows that the teacher pass draws no random
number). Under the shuffled data order every training batch fits the teachers' mean probability of its own rows, the
teachers' outputs in evaluation mode with their stored BatchNorm statistics, and the teachers score the training rows
and nothing else. A missing or mismatched targets file, or teacher, fails loudly, before a run directory is opened
when it can, and the file is never overwritten. Two runs started together compute the targets once; a failed pass
writes nothing. A resumed run is bit-identical to an uninterrupted one and refuses other targets. The defaults leave
existing configs unchanged (here: train.distill absent or null trains on the labels; tests/test_configs.py: run ids,
and no config but E032's sets the key)."""
import hashlib
import json
import random
import threading

import numpy as np
import pytest
import torch
import yaml

from labmind.config import load_config
from labmind.metrics import roc_auc
from labmind.tracking.runs import load_run, select_runs
from higgs import distill, train
from higgs.distill import TargetsError
from higgs.model import build_model

TIMING = ("t", "samples_per_s", "evaluated_at", "session_seconds", "samples_per_second", "active_seconds")
N_TRAIN = 1200  # tiny.yaml: train rows [0, 1200), val [1200, 1600), test [1600, 2000), batch 50, 24 steps per epoch
SCALE = 1024.0  # X[:, 0] = row / 1024 (exact in float32): each row says which row it is
TARGETS = "data/processed/distill/t.npy"
BN_MODEL = {"widths": [8], "activation": "silu", "init": "torch", "norm": "batch", "dropout": 0.0, "residual": False}
LINEAR = {"widths": [], "activation": "tanh", "init": "torch", "norm": "none", "dropout": 0.0, "residual": False}


@pytest.fixture
def dproj(tiny_project):
    """tiny_project with two columns rewritten: X[:, 0] = row / 1024 and X[:, 27] = 2 y - 1."""
    root = tiny_project / "data" / "processed"
    X, y = np.load(root / "X.npy"), np.load(root / "y.npy")
    X[:, 0] = np.arange(X.shape[0], dtype=np.float32) / np.float32(SCALE)
    X[:, 27] = 2.0 * y.astype(np.float32) - 1.0
    np.save(root / "X.npy", X)
    return tiny_project


def teacher(project, name, seed, model_cfg, state_dict, features="all", state="completed", files=("ema1_best",),
            **extra):
    """A finished teacher run as higgs.distill reads it: config.yaml, status.json and checkpoints/<file>.pt."""
    d = project / "runs" / name / f"00000000aa-s{seed}"
    (d / "checkpoints").mkdir(parents=True)
    cfg = {"experiment": {"name": name}, "seed": seed, "model": model_cfg,
           "data": {"root": "data/processed", "protocol": "ranges", "features": features,
                    "ranges": {"train": [0, 1200], "val": [1200, 1600], "test": [1600, 2000]}}}
    (d / "config.yaml").write_text(yaml.safe_dump(cfg))
    (d / "meta.json").write_text(json.dumps({"run_id": f"{name}/00000000aa-s{seed}"}))
    (d / "status.json").write_text(json.dumps({"state": state}))
    for f in files:
        torch.save({"model": state_dict, "epoch": 3, **extra}, d / "checkpoints" / f"{f}.pt")
    return f"{name}/00000000aa-s{seed}"


def bn_teacher(project, seed, **kw):
    """A SiLU network with BatchNorm whose stored statistics are far from any batch's (evaluation mode matters)."""
    with torch.random.fork_rng():
        torch.manual_seed(100 + seed)
        model = build_model(28, BN_MODEL)
        model.blocks[0].norm.running_mean.normal_(0.0, 2.0)
        model.blocks[0].norm.running_var.uniform_(0.5, 3.0)
        model.blocks[0].norm.num_batches_tracked.fill_(256)
    kw.setdefault("bn_reestimate", {"rows": 600, "batch_size": 50, "batches": 12, "seed": 20261216})
    return teacher(project, "teach", seed, BN_MODEL, model.state_dict(), **kw)


def label_teacher(project, seed):
    """A linear network with logit 1000 x X[:, 27] = +-1000: its probability is exactly the row's label."""
    model = build_model(28, LINEAR)
    with torch.no_grad():
        model.out.weight.zero_()
        model.out.weight[0, 27] = 1000.0
        model.out.bias.zero_()
    return teacher(project, "label-teach", seed, LINEAR, model.state_dict())


def config(project, name, teachers, checkpoint="ema1_best", targets=TARGETS, train_extra="", distill_extra=""):
    """configs/<name>.yaml: tiny.yaml with train.distill (and any extra lines under train and train.distill)."""
    (project / "configs" / f"{name}.yaml").write_text(
        f"extends: tiny.yaml\nexperiment:\n  name: {name}\ntrain:\n{train_extra}  distill:\n"
        f"    teachers: {json.dumps(teachers)}\n    checkpoint: {checkpoint}\n    targets: {targets}\n{distill_extra}")
    return f"configs/{name}.yaml"


def printed_json(capsys):
    """The JSON document python -m higgs.distill printed last (after its progress lines)."""
    text = capsys.readouterr().out
    return json.loads(text[text.index("{"):] if text.startswith("{") else text[text.index("\n{") + 1:])


def one_run(project, experiment):
    (path,) = select_runs(project / "runs", [experiment])
    return load_run(path)


def ckpt(rec, name="last"):
    return torch.load(rec.path / "checkpoints" / f"{name}.pt", weights_only=True)


def without(d, *keys):
    return {k: v for k, v in d.items() if k not in keys}


def same(x, y):
    """Bit-identical nested checkpoint content."""
    if isinstance(x, torch.Tensor):
        return isinstance(y, torch.Tensor) and x.dtype == y.dtype and x.shape == y.shape and torch.equal(x, y)
    if isinstance(x, dict):
        return isinstance(y, dict) and x.keys() == y.keys() and all(same(x[k], y[k]) for k in x)
    if isinstance(x, (list, tuple)):
        return type(x) is type(y) and len(x) == len(y) and all(same(a, c) for a, c in zip(x, y))
    return x == y


def assert_same_training(a, c):
    """Runs a and c trained bit-identically: last.pt (model, optimizer, every generator state, the state but the
    throughput and the targets' record), best.pt, every training and validation record, eval/val.json and the scores."""
    x, y = ckpt(a), ckpt(c)
    assert same(without(x, "state"), without(y, "state"))
    assert same(without(x["state"], "samples_per_s", "distill"), without(y["state"], "samples_per_s", "distill"))
    assert same(ckpt(a, "best"), ckpt(c, "best"))
    assert [without(m, *TIMING) for m in a.train] == [without(m, *TIMING) for m in c.train] != []
    assert [without(e, *TIMING) for e in a.evals] == [without(e, *TIMING) for e in c.evals] != []
    va, vc = (without(json.loads((r.path / "eval" / "val.json").read_text()), *TIMING) for r in (a, c))
    assert va == vc
    sa, sc = (np.load(r.path / "eval" / "val_scores.npz") for r in (a, c))
    assert all(np.array_equal(sa[k], sc[k]) for k in ("y", "score"))


def settings_of(project, rel, overrides=()):
    cfg = load_config(project / rel, list(overrides))
    return cfg, distill.settings(cfg)


def training_data(project):
    root = project / "data" / "processed"
    return np.load(root / "X.npy")[:N_TRAIN], np.load(root / "y.npy")[:N_TRAIN].astype(np.float32)


def eval_mode_mean(project, run_ids, X):
    """The teachers' mean probability computed apart from higgs.distill: each network built and loaded as
    higgs.evaluate does, scored by higgs.train.predict in evaluation mode, the mean in float64 stored in float32."""
    probs = []
    for run_id in run_ids:
        d = project / "runs" / run_id
        model = build_model(28, yaml.safe_load((d / "config.yaml").read_text())["model"])
        model.load_state_dict(torch.load(d / "checkpoints" / "ema1_best.pt", weights_only=True)["model"])
        _, scores = train.predict(model, torch.from_numpy(X), torch.zeros(len(X)), 65536)
        probs.append(scores)
    return (sum(probs) / len(probs)).astype(np.float32), probs


# ---------------------------------------------------------------- the loss
def test_the_soft_target_loss_is_the_cross_entropy_against_the_target_and_the_label_loss_at_the_labels():
    g = torch.Generator().manual_seed(0)
    z, t = torch.randn(4096, generator=g) * 3, torch.rand(4096, generator=g)
    y = (torch.rand(4096, generator=g) < 0.5).float()
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    s = torch.sigmoid(z.double())
    ref = -(t.double() * torch.log(s) + (1 - t.double()) * torch.log1p(-s)).mean()
    assert bce(z, t).double().item() == pytest.approx(ref.item(), rel=1e-6)
    assert torch.equal(bce(z, y.clone()), bce(z, y))  # targets equal to the labels: the label loss, bit for bit
    # its minimum over the logits is at the target's logit, where it is the target's mean binary entropy
    zt = torch.logit(t.double().clamp(1e-6, 1 - 1e-6))
    assert bce(zt, t.double()).item() == pytest.approx(distill.mean_entropy(t.numpy()), rel=1e-5)
    assert bce(zt, t.double()).item() < bce(zt + 0.1, t.double()).item()


def test_targets_equal_to_the_labels_train_bit_identically_to_the_labels(dproj):
    teachers = [label_teacher(dproj, 1), label_teacher(dproj, 2)]
    assert train.main(["--config", "configs/tiny.yaml", "experiment.name=plain"]) == 0
    assert train.main(["--config", config(dproj, "sat", teachers)]) == 0
    assert train.main(["--config", "configs/tiny.yaml", "experiment.name=distill-null", "+train.distill=null"]) == 0
    _, y = training_data(dproj)
    targets = np.load(dproj / TARGETS)
    assert targets.dtype == np.float32 and np.array_equal(targets, y)  # the teachers' mean probability is the label
    plain, sat, null = one_run(dproj, "plain"), one_run(dproj, "sat"), one_run(dproj, "distill-null")
    assert_same_training(plain, sat)
    assert_same_training(plain, null)  # train.distill: null is off
    assert ckpt(sat)["state"]["distill"] == {"targets_sha256": hashlib.sha256((dproj / TARGETS).read_bytes())
                                             .hexdigest(), "rows": [0, N_TRAIN]}
    assert "distill" not in ckpt(plain)["state"] and "distill" not in ckpt(null)["state"]
    (ev,) = sat.events_named("distill_targets")
    assert ev["computed"] is True and ev["rows"] == ev["file_rows"] == [0, N_TRAIN] and ev["teachers"] == teachers
    assert ev["target_entropy"] == 0.0 and ev["train_auc"] == {"teachers_mean": 1.0, "mean_probability": 1.0}
    assert sat.summary["distill"]["sha256"] == ev["sha256"] and "distill" not in plain.summary
    assert not plain.events_named("distill_targets")


# ---------------------------------------------------------------- the targets and their rows
def test_every_batch_fits_the_teachers_mean_probability_of_its_own_rows(dproj, monkeypatch):
    teachers = [bn_teacher(dproj, 1), bn_teacher(dproj, 2)]
    X, y = training_data(dproj)
    expected, probs = eval_mode_mean(dproj, teachers, X)
    seen_by_teachers = []
    load_teacher = distill.load_teacher

    def spy_teacher(cfg_t, saved, device):
        model = load_teacher(cfg_t, saved, device)
        model.register_forward_pre_hook(lambda m, inp: seen_by_teachers.append(inp[0].clone()))
        return model

    batches, fitted = [], []
    build = train.build_model

    def spy_build(d, cfg_model):
        model = build(d, cfg_model)
        model.register_forward_pre_hook(lambda m, inp: batches.append(inp[0].clone()) if m.training else None)
        return model

    bce = torch.nn.functional.binary_cross_entropy_with_logits

    def spy_bce(logits, target, *a, **k):
        if k.get("reduction", "mean") == "mean":  # training batches (predict sums)
            fitted.append(target.clone())
        return bce(logits, target, *a, **k)

    with monkeypatch.context() as mp:  # scoped: undoing the fixture's monkeypatch would undo tiny_project's chdir
        mp.setattr(distill, "load_teacher", spy_teacher)
        mp.setattr(train, "build_model", spy_build)
        mp.setattr(torch.nn.functional, "binary_cross_entropy_with_logits", spy_bce)
        assert train.main(["--config", config(dproj, "dst", teachers), "train.max_epochs=2"]) == 0
    targets = np.load(dproj / TARGETS)
    # the teachers in evaluation mode with their stored statistics, as higgs.evaluate reads a checkpoint
    assert np.array_equal(targets, expected)
    assert not np.allclose(probs[0], probs[1], atol=1e-3)  # two different teachers
    # each teacher scored the training rows, each once, in order, and nothing else
    assert len(seen_by_teachers) == 2 and all(torch.equal(s, torch.from_numpy(X)) for s in seen_by_teachers)
    # 2 epochs of 24 batches; every batch fitted the targets of its own rows, in a shuffled order
    assert len(batches) == len(fitted) == 48
    rows = [torch.round(b[:, 0] * SCALE).long() for b in batches]
    for r, b, t in zip(rows, batches, fitted):
        assert torch.equal(b, torch.from_numpy(X)[r])  # the batch's features are rows r
        assert torch.equal(t, torch.from_numpy(targets)[r])  # and its targets those of rows r
    assert not torch.equal(rows[0], torch.arange(50)) and not torch.equal(torch.cat(rows[:24]), torch.cat(rows[24:]))
    assert sorted(torch.cat(rows[:24]).tolist()) == list(range(N_TRAIN))  # one epoch: every row once
    assert not any(set(t.unique().tolist()) <= {0.0, 1.0} for t in fitted)  # targets, not labels
    run = one_run(dproj, "dst")
    m = json.loads((dproj / TARGETS).with_suffix(".json").read_text())
    assert m["rows"] == [0, N_TRAIN] and m["checkpoint"] == "ema1_best" and m["format"] == distill.FORMAT
    assert [t["run_id"] for t in m["teachers"]] == teachers
    for t, p in zip(m["teachers"], probs):
        assert t["sha256"] == hashlib.sha256((dproj / "runs" / t["run_id"] / "checkpoints" / "ema1_best.pt")
                                             .read_bytes()).hexdigest()
        assert t["train_auc"] == roc_auc(y, p) and t["epoch"] == 3 and t["bn_reestimate"]["rows"] == 600
    assert m["train_auc"] == {"teachers_mean": pytest.approx(np.mean([roc_auc(y, p) for p in probs])),
                              "mean_probability": roc_auc(y, targets)}
    tm = m["targets"]
    assert (tm["file"], tm["dtype"], tm["count"]) == ("t.npy", "float32", N_TRAIN)
    assert tm["sha256"] == hashlib.sha256((dproj / TARGETS).read_bytes()).hexdigest()
    assert tm["entropy"] == pytest.approx(distill.mean_entropy(targets)) and 0 < tm["entropy"] < np.log(2)
    src = json.loads((dproj / "data" / "processed" / "manifest.json").read_text())["source_sha256"]
    assert m["data"] == {"source_sha256": src, "x_shape": [2000, 28], "features": "all"}
    assert run.summary["distill"]["sha256"] == tm["sha256"] and run.summary["distill"]["rows"] == [0, N_TRAIN]


def test_the_teacher_pass_draws_no_random_number_and_a_shorter_run_reads_its_first_rows(dproj):
    teachers = [bn_teacher(dproj, 1), bn_teacher(dproj, 2)]
    rel = config(dproj, "dst", teachers)
    cfg, s = settings_of(dproj, rel)
    X, y = training_data(dproj)
    torch.manual_seed(5)
    np.random.seed(6)
    random.seed(7)
    before = (torch.get_rng_state(), np.random.get_state(), random.getstate())
    targets, info = distill.prepare(cfg, s, torch.from_numpy(X), y, "cpu", log=lambda m: None)
    assert info["computed"] is True and np.array_equal(targets, np.load(dproj / TARGETS))
    assert torch.equal(torch.get_rng_state(), before[0]) and random.getstate() == before[2]
    after = np.random.get_state()
    assert after[0] == before[1][0] and np.array_equal(after[1], before[1][1]) and after[2:] == before[1][2:]
    # a run on the first 600 training rows reads the first 600 targets of the same file
    cfg6, s6 = settings_of(dproj, rel, ["+data.train_limit=600"])
    part, info6 = distill.prepare(cfg6, s6, torch.from_numpy(X[:600]), y[:600], "cpu", log=lambda m: None)
    assert info6["computed"] is False and info6["rows"] == [0, 600] and info6["file_rows"] == [0, N_TRAIN]
    assert np.array_equal(part, targets[:600])
    with pytest.raises(ValueError, match="training rows"):  # the teachers score the training rows, nothing else
        distill.compute(cfg, s, distill.teacher_runs(s, "all"), torch.from_numpy(X[:600]), y[:600], "cpu", 65536)


def test_the_command_line_computes_once_then_checks(dproj, capsys):
    teachers = [bn_teacher(dproj, 1), bn_teacher(dproj, 2)]
    rel = config(dproj, "dst", teachers)
    assert distill.main(["--config", rel, "--device", "cpu"]) == 0
    first = printed_json(capsys)
    assert first["computed"] is True and first["rows"] == first["file_rows"] == [0, N_TRAIN]
    assert [t["run_id"] for t in first["teachers"]] == teachers and first["pass"]["device"] == "cpu"
    stamp = (dproj / TARGETS).stat().st_mtime_ns
    assert distill.main(["--config", rel, "--device", "cpu"]) == 0
    second = printed_json(capsys)
    assert second["computed"] is False and second["sha256"] == first["sha256"]
    assert (dproj / TARGETS).stat().st_mtime_ns == stamp  # read, not rewritten
    assert train.main(["--config", rel, "train.max_epochs=1"]) == 0
    (ev,) = one_run(dproj, "dst").events_named("distill_targets")
    assert ev["computed"] is False and ev["sha256"] == first["sha256"]
    assert distill.main(["--config", "configs/tiny.yaml"]) == 2  # no train.distill


# ---------------------------------------------------------------- failing loudly
def test_missing_targets_or_teachers_fail_loudly_before_a_run_directory_is_opened(dproj):
    teachers = [bn_teacher(dproj, 1), bn_teacher(dproj, 2)]
    cfg, s = settings_of(dproj, config(dproj, "dst", teachers))
    want = distill.expected(cfg, s, distill.teacher_runs(s, "all"))
    with pytest.raises(TargetsError, match="not found: the targets of train.distill have not been computed"):
        distill.load_targets(s, want)
    failed = teacher(dproj, "teach", 3, BN_MODEL, build_model(28, BN_MODEL).state_dict(), state="failed",
                     bn_reestimate={"rows": 600})
    low = teacher(dproj, "teach", 4, BN_MODEL, build_model(21, BN_MODEL).state_dict(), features="low",
                  bn_reestimate={"rows": 600})
    for name, ids, msg in (("gone", [teachers[0], "teach/00000000aa-s9"], "no run teach/00000000aa-s9"),
                           ("failed", [teachers[0], failed], "is failed; a teacher must be a completed run"),
                           ("low", [teachers[0], low], "trained on the 'low' features")):
        with pytest.raises(TargetsError, match=msg):
            train.main(["--config", config(dproj, name, ids)])
        assert not (dproj / "runs" / name).exists()
    with pytest.raises(TargetsError, match="has no ema1 checkpoint"):
        train.main(["--config", config(dproj, "noema1", teachers, checkpoint="ema1")])
    for kw, msg in (({"distill_extra": "    oops: 1\n"}, "exactly the keys"),
                    ({"train_extra": "  init_from: runs/x/y-s1\n"}, "cannot be combined with train.init_from")):
        with pytest.raises(ValueError, match=msg):
            train.main(["--config", config(dproj, "bad", teachers, **kw)])
        assert not (dproj / "runs" / "bad").exists()
    for key, value, msg in (("teachers", "[]", "non-empty list"),
                            ("teachers", json.dumps(teachers[:1] * 2), "distinct"),
                            ("checkpoint", "nope", "unknown checkpoint"), ("targets", "data/t.bin", "a .npy file")):
        with pytest.raises(ValueError, match=msg):
            train.main(["--config", config(dproj, "dst", teachers), f"train.distill.{key}={value}"])
    assert not (dproj / "runs").joinpath("dst").exists() and not (dproj / TARGETS).exists()


def test_mismatched_targets_fail_loudly_and_are_never_overwritten(dproj):
    teachers = [bn_teacher(dproj, 1, files=("ema1_best", "ema1")), bn_teacher(dproj, 2, files=("ema1_best", "ema1"))]
    rel = config(dproj, "dst", teachers)
    assert distill.main(["--config", rel, "--device", "cpu"]) == 0
    path, mpath = dproj / TARGETS, (dproj / TARGETS).with_suffix(".json")
    good, good_m = path.read_bytes(), mpath.read_text()

    def refused(args, msg, name="dst"):
        with pytest.raises(TargetsError, match=msg):
            train.main(args)
        assert not (dproj / "runs" / name).exists()  # refused before the run directory is opened

    # the array changed after it was written; then gone with its manifest still there
    bad = bytearray(good)
    bad[-3] ^= 0xFF
    path.write_bytes(bytes(bad))
    refused(["--config", rel], "the file changed after it was written")
    assert path.read_bytes() == bytes(bad)  # never overwritten
    path.unlink()
    refused(["--config", rel], "not found, but its manifest")
    path.write_bytes(good)
    # other teachers, another order, another checkpoint
    refused(["--config", config(dproj, "one", teachers[:1])], r"teachers \['teach/00000000aa-s1', ", "one")
    refused(["--config", config(dproj, "rev", teachers[::-1])], "teachers", "rev")
    refused(["--config", config(dproj, "e1", teachers, checkpoint="ema1")],
            "checkpoint 'ema1_best', the config names 'ema1'", "e1")
    # a teacher's checkpoint changed since the targets were made
    ck = dproj / "runs" / teachers[1] / "checkpoints" / "ema1_best.pt"
    saved = torch.load(ck, weights_only=True)
    original = ck.read_bytes()
    saved["model"]["out.bias"] += 1.0
    torch.save(saved, ck)
    refused(["--config", rel], "teach/00000000aa-s2: its checkpoint file had sha256")
    ck.write_bytes(original)
    # other data, rows the file does not cover, a damaged manifest
    dm = dproj / "data" / "processed" / "manifest.json"
    data_manifest = dm.read_text()
    dm.write_text(json.dumps({**json.loads(data_manifest), "source_sha256": "0" * 64}))
    refused(["--config", rel], r"data \{'source_sha256': '[0-9a-f]{64}'")
    dm.write_text(data_manifest)
    short = config(dproj, "short", teachers, targets="data/processed/distill/short.npy")
    assert distill.main(["--config", short, "--device", "cpu", "+data.train_limit=600"]) == 0
    refused(["--config", short], r"rows \[0, 600\] do not cover this run's training rows \[0, 1200\]", "short")
    mpath.write_text(good_m[:-20])
    refused(["--config", rel], "is not valid JSON")
    mpath.write_text(good_m)
    assert path.read_bytes() == good  # nothing was rewritten along the way
    assert train.main(["--config", rel, "train.max_epochs=1"]) == 0  # and the matching file trains


def test_a_sanity_check_stops_a_pass_that_scores_teachers_wrongly_and_nothing_is_written(dproj):
    # a teacher whose training-row AUC is far below the val AUC stored in its checkpoint
    ok, wrong = bn_teacher(dproj, 1), bn_teacher(dproj, 2, val_auc=0.999)
    with pytest.raises(TargetsError, match="not being scored as it was trained"):
        train.main(["--config", config(dproj, "dst", [ok, wrong])])
    assert not (dproj / TARGETS).exists() and not (dproj / TARGETS).with_suffix(".json").exists()
    assert one_run(dproj, "dst").state == "failed"  # refused inside the run (the pass runs there)
    # an EMA checkpoint of a BatchNorm network with the live network's statistics (I005)
    live = bn_teacher(dproj, 3, bn_reestimate=None)
    with pytest.raises(TargetsError, match="bn_reestimate; I005"):
        train.main(["--config", config(dproj, "live", [ok, live])])
    assert not (dproj / TARGETS).exists()


# ---------------------------------------------------------------- one writer
def test_two_runs_started_together_compute_the_targets_once(dproj, monkeypatch):
    teachers = [bn_teacher(dproj, 1), bn_teacher(dproj, 2)]
    cfg, s = settings_of(dproj, config(dproj, "dst", teachers))
    X, y = training_data(dproj)
    started, go = threading.Event(), threading.Event()
    calls = []
    compute = distill.compute

    def slow_compute(*a, **k):
        calls.append(threading.current_thread().name)
        started.set()
        assert go.wait(30)
        return compute(*a, **k)

    monkeypatch.setattr(distill, "compute", slow_compute)
    monkeypatch.setattr(distill, "LOCK_POLL_SECONDS", 0.01)
    results, logs = {}, {"a": [], "b": []}
    waited = threading.Event()

    def worker(name):
        def log(msg):
            logs[name].append(msg)
            if "held by another process" in msg:
                waited.set()
        results[name] = distill.prepare(cfg, s, torch.from_numpy(X), y, "cpu", log=log)

    a = threading.Thread(target=worker, args=("a",), name="a")
    a.start()
    assert started.wait(30)
    b = threading.Thread(target=worker, args=("b",), name="b")
    b.start()
    assert waited.wait(30)  # b waits on the lock while a computes
    assert not (dproj / TARGETS).with_suffix(".json").exists()
    go.set()
    a.join(30)
    b.join(30)
    assert calls == ["a"]  # one computation
    assert results["a"][1]["computed"] is True and results["b"][1]["computed"] is False
    assert np.array_equal(results["a"][0], results["b"][0]) and results["a"][1]["sha256"] == results["b"][1]["sha256"]


def test_a_failed_pass_leaves_no_file_and_an_array_without_its_manifest_is_recomputed(dproj, monkeypatch):
    teachers = [bn_teacher(dproj, 1), bn_teacher(dproj, 2)]
    cfg, s = settings_of(dproj, config(dproj, "dst", teachers))
    X, y = training_data(dproj)
    save = np.save

    def broken_save(fh, arr, *a, **k):
        save(fh, arr[: len(arr) // 2], *a, **k)
        raise OSError("disk full")

    with monkeypatch.context() as mp, pytest.raises(OSError, match="disk full"):
        mp.setattr(np, "save", broken_save)
        distill.prepare(cfg, s, torch.from_numpy(X), y, "cpu", log=lambda m: None)
    folder = (dproj / TARGETS).parent
    assert sorted(p.name for p in folder.iterdir()) == ["t.lock"]  # no array, no manifest, no temporary file
    # an array left without its manifest (a pass stopped between the two renames) is not trusted: it is recomputed
    (dproj / TARGETS).write_bytes(b"partial")
    targets, info = distill.prepare(cfg, s, torch.from_numpy(X), y, "cpu", log=lambda m: None)
    assert info["computed"] is True and np.array_equal(np.load(dproj / TARGETS), targets)


# ---------------------------------------------------------------- resuming
def test_a_resumed_run_is_bit_identical_and_refuses_other_targets(dproj):
    teachers = [bn_teacher(dproj, 1), bn_teacher(dproj, 2)]
    for name in ("ref", "cut", "chg"):
        config(dproj, name, teachers)
    assert train.main(["--config", "configs/ref.yaml"]) == 0
    assert train.main(["--config", "configs/cut.yaml", "+runtime.max_hours=1e-12"]) == 3
    cut = one_run(dproj, "cut")
    assert cut.state == "interrupted" and 0 < cut.step < 24  # inside the first epoch
    assert train.main(["--config", "configs/cut.yaml"]) == 0
    ref, cut = one_run(dproj, "ref"), one_run(dproj, "cut")
    assert cut.status["resumes"] == 1
    assert_same_training(ref, cut)
    assert ckpt(ref)["state"]["distill"] == ckpt(cut)["state"]["distill"]
    # other targets under a manifest that matches the config (as a recomputation that came out differently would be)
    assert train.main(["--config", "configs/chg.yaml", "+runtime.max_hours=1e-12"]) == 3
    path, mpath = dproj / TARGETS, (dproj / TARGETS).with_suffix(".json")
    arr = np.load(path)
    arr[0] = np.float32(0.5) if arr[0] != np.float32(0.5) else np.float32(0.25)
    np.save(path, arr)
    m = json.loads(mpath.read_text())
    m["targets"]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    mpath.write_text(json.dumps(m))
    with pytest.raises(RuntimeError, match="this run trained on targets"):
        train.main(["--config", "configs/chg.yaml"])
    assert one_run(dproj, "chg").state == "failed"

"""I007 in training (CPU, synthetic data with planted twins; tests/conftest.py twin_project): runtime.twin_readouts
(auc_nodup and the halves at every validation evaluation), runtime.ema_keep_best_nodup (each EMA kept at its best
auc_<ema>_nodup) and data.drop_val_twins (training without the training rows that have a validation twin).

The readouts and the second kept EMA leave training bit-identical, read the scores the evaluation already has, survive
a resume and are refused when a resume changes them; the drop trains exactly as a file without those rows would;
higgs.evaluate writes auc_nodup on the validation split only; configs without the keys never build an index."""
import json
import math
import shutil

import numpy as np
import pytest
import torch

from conftest import TWIN_COUNTS, TWIN_RANGES
from labmind.checkpoint import CheckpointManager
from labmind.config import config_hash, load_config
from labmind.interrupt import GracefulInterrupt
from labmind.metrics import roc_auc
from labmind.report import value_at_selection
from labmind.tracking import Run
from labmind.tracking.runs import load_run, select_runs
from higgs import evaluate, train, twins
from higgs.ema import BatchNormStats, WeightEMA, batchnorm_layers
from higgs.evaluate import evaluate_run
from higgs.model import build_model

BASE = ["--config", "configs/twins.yaml"]  # 37 steps per epoch, 6 epochs, EMAs ema1 and ema2 read at every epoch
ON = ["+runtime.twin_readouts=true", "+runtime.ema_keep_best_nodup=true"]
DROP = ["+data.drop_val_twins=true"]
DROPOUT = ["model.dropout=0.1"]  # draws from the global torch generator at every training step
NAMES = ("ema1", "ema2")
SUFFIXES = twins.READOUTS
READOUT_KEYS = tuple(f"auc{p}_{s}" for p in ("", "_ema1", "_ema2") for s in SUFFIXES)
TIMING = ("t", "samples_per_s", "evaluated_at", "session_seconds", "samples_per_second", "active_seconds")
NEW_EVAL = ("auc_nodup", "n_nodup", "auc_ema1_nodup", "auc_ema2_nodup")


def one_run(project, name):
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


def files(rec):
    return {p.relative_to(rec.path).as_posix() for p in rec.path.rglob("*") if p.is_file()}


def eval_json(rec, stem):
    return json.loads((rec.path / "eval" / f"{stem}.json").read_text())


def val_rows(project):
    y = np.load(project / "data" / "processed" / "y.npy")[slice(*TWIN_RANGES["val"])].astype(np.float32)
    return y


def index_of(project):
    cfg = load_config(project / "configs" / "twins.yaml", [])
    return twins.load_index(cfg["data"], cache=False)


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


def strip_best(entries):
    return {n: without(b, "auc_nodup") for n, b in entries.items()}


def assert_same_training(off, on):
    """Everything training decides is bit-identical; ``on`` may only add I007's readouts and records."""
    x, y = ckpt(off), ckpt(on)
    assert x.keys() == y.keys() == {"model", "optimizer", "rng", "state", "ema"}
    assert same(without(x, "state"), without(y, "state"))
    sx = without(x["state"], "samples_per_s", "ema_best")
    sy = without(y["state"], "samples_per_s", "ema_best", "ema_best_nodup", "twin_readouts")
    assert same(sx, sy)
    assert strip_best(x["state"]["ema_best"]) == strip_best(y["state"]["ema_best"])
    for name in ("best", *NAMES):
        assert same(ckpt(off, name), ckpt(on, name)), name
    for name in NAMES:  # the kept EMAs: the same weights and statistics; the payload adds val_auc_nodup
        assert same(ckpt(off, f"{name}_best"), without(ckpt(on, f"{name}_best"), "val_auc_nodup")), name
    assert [without(m, *TIMING) for m in off.train] == [without(m, *TIMING) for m in on.train] != []
    assert [without(e, *TIMING) for e in off.evals] == [without(e, *TIMING, *READOUT_KEYS) for e in on.evals]
    for stem in ("val", "val@ema1", "val@ema2"):
        assert without(eval_json(off, stem), *TIMING) == without(eval_json(on, stem), *TIMING, *NEW_EVAL), stem
        a, b = (np.load(r.path / "eval" / f"{stem}_scores.npz") for r in (off, on))
        assert a.files == b.files and all(np.array_equal(a[k], b[k]) for k in a.files)


# ---------------------------------------------------------------- the readouts change nothing in training
def test_readouts_and_the_nodup_bests_leave_training_bit_identical(twin_project):
    assert train.main(BASE + DROPOUT + ["experiment.name=readouts-off"]) == 0
    assert train.main(BASE + DROPOUT + ON + ["experiment.name=readouts-on"]) == 0
    off, on = one_run(twin_project, "readouts-off"), one_run(twin_project, "readouts-on")
    assert off.config_hash == on.config_hash  # runtime keys: the run id does not change
    assert_same_training(off, on)
    assert files(off) <= files(on) and files(on) - files(off) == {f"checkpoints/{n}_best_nodup.pt" for n in NAMES}
    # the summary adds the index, the nodup bests and each kept entry's auc_nodup, nothing else
    so, sn = without(off.summary, *TIMING), without(on.summary, *TIMING, "twins")
    eo, en = so.pop("ema"), sn.pop("ema")
    assert so == sn
    assert strip_best(eo["best"]) == strip_best(en["best"]) and set(en) - set(eo) == {"best_nodup"}
    assert {n: without(v, "auc_nodup") for n, v in en["final"].items()} == eo["final"]
    assert without(eo, "best", "final") == without(en, "best", "final", "best_nodup")
    assert "twin_readouts" not in ckpt(off)["state"] and "twins" not in off.summary
    assert not any(k in e for e in off.evals for k in READOUT_KEYS)


def test_logged_readouts_are_the_aucs_of_the_evaluated_scores(twin_project):
    assert train.main(BASE + ON + ["experiment.name=readouts-on"]) == 0
    rec = one_run(twin_project, "readouts-on")
    idx, yv = index_of(twin_project), val_rows(twin_project)
    assert all(set(READOUT_KEYS) <= e.keys() for e in rec.evals) and len(rec.evals) == 6
    last = rec.evals[-1]
    for prefix, stem in (("auc", "val"), ("auc_ema1", "val@ema1"), ("auc_ema2", "val@ema2")):
        scores = np.load(rec.path / "eval" / f"{stem}_scores.npz")["score"].astype(np.float64)
        want = idx.readouts(yv, scores, prefix)
        assert {k: last[k] for k in want} == want, prefix
        assert eval_json(rec, stem)["auc_nodup"] == want[f"{prefix}_nodup"]
        assert eval_json(rec, stem)["n_nodup"] == TWIN_COUNTS["val_without_twin"]
        assert want[f"{prefix}_nodup"] != last[prefix]  # the twins move the AUC here: the masks bite
    v = eval_json(rec, "val")
    assert (v["auc_ema1_nodup"], v["auc_ema2_nodup"]) == (last["auc_ema1_nodup"], last["auc_ema2_nodup"])
    # the event and the summary record the index
    (event,) = [e for e in rec.events if e.get("event") == "twin_index"]
    assert {k: event[k] for k in TWIN_COUNTS} == TWIN_COUNTS and event["halves_seed"] == twins.HALVES_SEED
    assert {k: rec.summary["twins"][k] for k in TWIN_COUNTS} == TWIN_COUNTS
    assert ckpt(rec)["state"]["twin_readouts"] == idx.state_entry()
    # labmind compare --also auc_nodup reads it at the epoch the val AUC selects
    best = max(rec.evals, key=lambda e: e["auc"])
    assert value_at_selection(rec, "auc_nodup") == best["auc_nodup"]


def test_each_kept_ema_records_its_auc_nodup_and_each_ema_is_kept_at_its_best_nodup(twin_project):
    assert train.main(BASE + ON + ["experiment.name=kb", "train.max_epochs=8"]) == 0
    rec = one_run(twin_project, "kb")
    ev = {e["epoch"]: e for e in rec.evals}
    epochs = sorted(ev)
    assert epochs == list(range(1, 9))
    for name in NAMES:
        kept = rec.summary["ema"]["best"][name]  # chosen on all rows, with its auc_nodup
        top = max(epochs, key=lambda e: (ev[e][f"auc_{name}"], -e))
        assert kept == {"epoch": top, "auc": ev[top][f"auc_{name}"], "loss": ev[top][f"loss_{name}"],
                        "auc_nodup": ev[top][f"auc_{name}_nodup"]} == ckpt(rec)["state"]["ema_best"][name]
        assert ckpt(rec, f"{name}_best")["val_auc_nodup"] == kept["auc_nodup"]
        nod = rec.summary["ema"]["best_nodup"][name]  # chosen on the rows without twins
        top = max(epochs, key=lambda e: (ev[e][f"auc_{name}_nodup"], -e))  # the first maximum
        assert nod == {"epoch": top, "auc_nodup": ev[top][f"auc_{name}_nodup"], "auc": ev[top][f"auc_{name}"],
                       "loss": ev[top][f"loss_{name}"]} == ckpt(rec)["state"]["ema_best_nodup"][name]
        saved = ckpt(rec, f"{name}_best_nodup")
        assert (saved["epoch"], saved["val_auc_nodup"], saved["val_auc"], saved["val_loss"]) == (
            nod["epoch"], nod["auc_nodup"], nod["auc"], nod["loss"])
        assert saved["bn_reestimate"] == rec.summary["ema"]["bn_reestimate"]
        # python -m higgs.evaluate --checkpoint ema<k>_best_nodup reproduces the readout of its epoch
        out = evaluate_run(rec.path, "val", checkpoint=f"{name}_best_nodup", device="cpu")
        assert (out["checkpoint"], out["epoch"]) == (f"{name}_best_nodup", nod["epoch"])
        assert out["auc"] == pytest.approx(nod["auc"], abs=1e-6)
        assert out["auc_nodup"] == pytest.approx(nod["auc_nodup"], abs=1e-6) and out["n_nodup"] == 360
    assert evaluate.main([rec.run_id, "--checkpoint", "ema1_best_nodup", "--split", "val", "--device", "cpu"]) == 0
    assert eval_json(rec, "val@ema1_best_nodup")["checkpoint"] == "ema1_best_nodup"


def test_keep_ema_bests_nodup_rule(tmp_path):
    torch.manual_seed(0)
    model = torch.nn.Linear(3, 1)
    ema = WeightEMA(model.parameters(), [1, 2], steps_per_epoch=10, every_steps=1)
    ema_model, ckpts = torch.nn.Linear(3, 1), CheckpointManager(tmp_path)
    ema_model.load_state_dict(model.state_dict())
    # (auc, auc_nodup) per EMA at epochs 1-4: ema1's best by nodup is epoch 3, by all rows epoch 2; ema2 ties at 2-3
    readouts = [{"ema1": (0.70, 0.69), "ema2": (0.60, math.nan)}, {"ema1": (0.75, 0.70), "ema2": (0.65, 0.64)},
                {"ema1": (0.74, 0.71), "ema2": (0.66, 0.64)}, {"ema1": (0.73, 0.71), "ema2": (0.67, 0.63)}]
    bests, kept, improved, vectors = {}, {}, [], []
    for epoch, r in enumerate(readouts, 1):
        with torch.no_grad():
            model.weight.add_(1.0)
        ema.update()
        vectors.append([ema.vector(i).clone() for i in range(2)])
        evaluated = {n: (1.0 - a, None, a) for n, (a, _) in r.items()}
        nodup = {n: b for n, (_, b) in r.items()}
        improved.append(train.keep_ema_bests_nodup(ema, ema_model, model, evaluated, nodup, bests, epoch, ckpts))
        train.keep_ema_bests(ema, ema_model, model, evaluated, kept, epoch, ckpts, nodup=nodup)
    # strictly higher only (a tie keeps the earlier epoch); a NaN readout is never a best
    assert improved == [["ema1"], ["ema1", "ema2"], ["ema1"], []]
    assert bests == {"ema1": {"epoch": 3, "auc_nodup": 0.71, "auc": 0.74, "loss": 1.0 - 0.74},
                     "ema2": {"epoch": 2, "auc_nodup": 0.64, "auc": 0.65, "loss": 1.0 - 0.65}}
    assert kept == {"ema1": {"epoch": 2, "auc": 0.75, "loss": 1.0 - 0.75, "auc_nodup": 0.70},
                    "ema2": {"epoch": 4, "auc": 0.67, "loss": 1.0 - 0.67, "auc_nodup": 0.63}}
    for i, (name, epoch) in enumerate((("ema1", 3), ("ema2", 2))):  # each EMA's own weights at its nodup best
        saved = ckpts.load(f"{name}_best_nodup")
        assert saved["epoch"] == epoch and saved["val_auc_nodup"] == bests[name]["auc_nodup"]
        assert torch.equal(torch.cat([saved["model"]["weight"].reshape(-1), saved["model"]["bias"]]),
                           vectors[epoch - 1][i])
    assert ckpts.load("ema1_best")["epoch"] == 2 and ckpts.load("ema1_best")["val_auc_nodup"] == 0.70


# ---------------------------------------------------------------- resume
def test_resume_ends_with_the_same_readouts_and_bests(twin_project, monkeypatch):
    args = BASE + ON + DROPOUT
    assert train.main(args + ["experiment.name=ref"]) == 0
    ref = one_run(twin_project, "ref")
    for name, step, at in (("cut-end", 74, (2, 0)), ("cut-mid", 79, (2, 5))):  # end of epoch 2; inside epoch 3
        with monkeypatch.context() as mp:
            stop_at_step(mp, step)
            assert train.main(args + [f"experiment.name={name}"]) == 3
        st = ckpt(one_run(twin_project, name))["state"]
        assert (st["epoch"], st["batch"]) == at and sorted(st["ema_best_nodup"]) == list(NAMES)
        assert train.main(args + [f"experiment.name={name}"]) == 0
        cut = one_run(twin_project, name)
        assert cut.status["resumes"] == 1
        assert same(without(ckpt(ref), "state"), without(ckpt(cut), "state"))
        assert same(without(ckpt(ref)["state"], "samples_per_s"), without(ckpt(cut)["state"], "samples_per_s"))
        for c in ("best", *NAMES, *(f"{n}_best" for n in NAMES), *(f"{n}_best_nodup" for n in NAMES)):
            assert same(ckpt(ref, c), ckpt(cut, c)), c
        assert [without(e, *TIMING) for e in ref.evals] == [without(e, *TIMING) for e in cut.evals]
        assert ref.summary["ema"] == cut.summary["ema"] and ref.summary["twins"]["key"] == cut.summary["twins"]["key"]
        assert len([e for e in cut.events if e.get("event") == "twin_index"]) == 2  # one per session


def test_a_resume_that_changes_the_readouts_is_refused(twin_project, monkeypatch):
    readouts = ["+runtime.twin_readouts=true"]
    cases = [("r-on-off", readouts, [], 40, "runtime.twin_readouts is off, but this run was read with it on"),
             ("r-off-on", [], readouts, 40, "runtime.twin_readouts is on .* but this run was read with it off"),
             ("k-on-off", ON, readouts, 40, "runtime.ema_keep_best_nodup is off, but this run's EMAs were read with "
                                            "it on up to epoch 1"),
             ("early", [], ON, 5, None)]  # inside epoch 1, before any evaluation: nothing is lost
    for name, first, then, step, refusal in cases:
        exp = [f"experiment.name={name}"]
        with monkeypatch.context() as mp:
            stop_at_step(mp, step)
            assert train.main(BASE + first + exp) == 3
        if refusal is None:
            assert train.main(BASE + then + exp) == 0
            assert sorted(one_run(twin_project, name).summary["ema"]["best_nodup"]) == list(NAMES)
            continue
        with pytest.raises(RuntimeError, match=refusal):
            train.main(BASE + then + exp)
        assert train.main(BASE + first + exp + ["--retry-failed"]) == 0  # the run goes on with its own setting


def test_a_resume_with_another_twin_index_is_refused(twin_project, monkeypatch):
    exp = BASE + ["+runtime.twin_readouts=true", "experiment.name=reindexed"]
    with monkeypatch.context() as mp:
        stop_at_step(mp, 40)
        assert train.main(exp) == 3
    manifest = twin_project / "data" / "processed" / "manifest.json"
    m = json.loads(manifest.read_text())
    m["prepared_at"] = "2027-01-01T00:00:00Z"  # the data re-prepared: another index key
    manifest.write_text(json.dumps(m))
    with pytest.raises(RuntimeError, match="twin index"):
        train.main(exp)


# ---------------------------------------------------------------- configuration
def test_config_checks(twin_project):
    cases = [(["+runtime.ema_keep_best_nodup=true"], "needs runtime.twin_readouts"),
             (["+runtime.twin_readouts=1"], "runtime.twin_readouts must be true or false"),
             (["+runtime.twin_readouts=true", "+runtime.ema_keep_best_nodup=yes-please"], "must be true or false"),
             (["+data.drop_val_twins=false"], "true or absent"),
             (["+data.drop_val_twins=null"], "true or absent"),
             (["data.protocol=hackathon", "+runtime.twin_readouts=true"], "contiguous"),
             (["data.protocol=hackathon", "+data.drop_val_twins=true"], "contiguous"),
             (["+train.distill={teachers: [a/b-s1], checkpoint: ema1_best, targets: t.npy}", "+data.drop_val_twins=true"],
              "with train.distill")]
    for extra, match in cases:
        with pytest.raises(ValueError, match=match):
            train.main(BASE + extra)
    with pytest.raises(ValueError, match="needs train.ema_windows_epochs"):
        train.main(BASE + ON + ["train.ema_windows_epochs=[]"])
    assert not (twin_project / "runs").exists()  # every refusal before a run directory is opened


def test_configs_without_the_keys_never_build_an_index(tiny_project, monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("a twin index was built for a config without I007's keys")
    monkeypatch.setattr(twins, "load_index", refuse)
    monkeypatch.setattr(twins, "build", refuse)
    args = ["--config", "configs/tiny.yaml", "+train.ema_windows_epochs=[1]", "+runtime.ema_keep_best=true"]
    assert train.main(args) == 0
    rec = one_run(tiny_project, "tiny")
    assert "twins" not in rec.summary and "best_nodup" not in rec.summary["ema"]
    assert not any(e.get("event") in ("twin_index", "drop_val_twins") for e in rec.events)
    assert not any("auc_nodup" in e for e in rec.evals) and "auc_nodup" not in eval_json(rec, "val")
    assert "auc_nodup" not in rec.summary["ema"]["best"]["ema1"]


# ---------------------------------------------------------------- data.drop_val_twins
def test_drop_val_twins_trains_as_a_file_without_those_rows(twin_project):
    assert train.main(BASE + DROP + ON + DROPOUT + ["experiment.name=drop"]) == 0
    assert train.main(BASE + ON + DROPOUT + ["experiment.name=ctl"]) == 0
    drop, ctl = one_run(twin_project, "drop"), one_run(twin_project, "ctl")
    base = load_config(twin_project / "configs" / "twins.yaml", DROPOUT)
    assert ctl.config_hash == config_hash(base) != drop.config_hash  # the key enters the run id only when set
    (ev,) = [e for e in drop.events if e.get("event") == "drop_val_twins"]
    n_drop = TWIN_COUNTS["train_with_val_twin"]
    assert (ev["dropped"], ev["train_rows"], ev["kept"]) == (n_drop, 1200, 1200 - n_drop)
    assert drop.summary["drop_val_twins"] == without(ev, "kind", "t", "event")
    assert drop.summary["steps"] == 6 * ((1200 - n_drop) // 32) == 6 * 36 and ctl.summary["steps"] == 6 * 37
    # the readouts of both arms are read on the same validation rows (the index of all 1,200 training rows)
    assert all(e["auc_nodup"] is not None for e in drop.evals)
    assert eval_json(drop, "val")["n_nodup"] == eval_json(ctl, "val")["n_nodup"] == TWIN_COUNTS["val_without_twin"]
    assert drop.summary["twins"]["key"] == ctl.summary["twins"]["key"]
    # the same training as a project whose file lacks those rows: same batches, steps, weights and BatchNorm rows
    idx = index_of(twin_project)
    X = np.load(twin_project / "data" / "processed" / "X.npy")
    y = np.load(twin_project / "data" / "processed" / "y.npy")
    keep = np.r_[~idx.train_has_val_twin, np.ones(800, dtype=bool)]
    reduced = twin_project / "reduced"
    reduced.mkdir()
    np.save(reduced / "X.npy", X[keep])
    np.save(reduced / "y.npy", y[keep])
    shutil.copy(twin_project / "data" / "processed" / "manifest.json", reduced / "manifest.json")
    k = 1200 - n_drop
    assert train.main(BASE + DROPOUT + ["experiment.name=reduced", f"data.root={reduced}",
                                        f"data.ranges={{train: [0, {k}], val: [{k}, {k + 400}], "
                                        f"test: [{k + 400}, {k + 800}]}}"]) == 0
    red = one_run(twin_project, "reduced")
    assert same(without(ckpt(drop), "state"), without(ckpt(red), "state"))
    for c in ("best", *NAMES, *(f"{n}_best" for n in NAMES)):
        assert same(ckpt(red, c), without(ckpt(drop, c), "val_auc_nodup")), c
    live = ("epoch", "step", "auc", "loss", "objective", "lr", "auc_ema1", "auc_ema2", "loss_ema1", "loss_ema2")
    assert [{k_: e[k_] for k_ in live} for e in drop.evals] == [{k_: e[k_] for k_ in live} for e in red.evals]
    assert not same(without(ckpt(drop), "state"), without(ckpt(ctl), "state"))
    # the EMAs' BatchNorm statistics were re-estimated on rows drawn from the kept rows
    saved = ckpt(drop, "ema1")
    model = build_model(28, {**base["model"], "dropout": 0.1})  # the drop run's model (DROPOUT)
    model.load_state_dict(saved["model"])
    stats = [b.clone() for m in batchnorm_layers(model) for b in (m.running_mean, m.running_var)]
    BatchNormStats(torch.from_numpy(X[:1200][~idx.train_has_val_twin]), 256, 32).reestimate(model)
    again = [b for m in batchnorm_layers(model) for b in (m.running_mean, m.running_var)]
    assert all(torch.equal(a, b) for a, b in zip(stats, again))
    BatchNormStats(torch.from_numpy(X[:1200]), 256, 32).reestimate(model)
    assert not all(torch.equal(a, b) for a, b in zip(stats, [b for m in batchnorm_layers(model)
                                                             for b in (m.running_mean, m.running_var)]))


# ---------------------------------------------------------------- higgs.evaluate
def test_evaluate_writes_auc_nodup_on_the_validation_split_only(twin_project, monkeypatch):
    assert train.main(BASE + ["experiment.name=plain"]) == 0  # no readouts in training
    rec = one_run(twin_project, "plain")
    out = evaluate_run(rec.path, "val", checkpoint="ema1_best", device="cpu")
    idx, yv = index_of(twin_project), val_rows(twin_project)
    scores = np.load(rec.path / "eval" / "val@ema1_best_scores.npz")["score"].astype(np.float64)
    nod = ~idx.val_has_twin
    assert out["auc_nodup"] == roc_auc(yv[nod], scores[nod]) and out["n_nodup"] == 360
    assert out["twin_index"] == idx.key and eval_json(rec, "val@ema1_best")["auc_nodup"] == out["auc_nodup"]
    with pytest.raises(ValueError, match="runtime.ema_keep_best_nodup not set"):
        evaluate_run(rec.path, "val", checkpoint="ema1_best_nodup", device="cpu")

    def refuse(*a, **k):
        raise AssertionError("the test split computed a twin index")
    monkeypatch.setattr(twins, "load_index", refuse)
    test = evaluate_run(rec.path, "test", checkpoint="ema1_best", reason="unit test: no auc_nodup", device="cpu")
    assert not {"auc_nodup", "n_nodup", "twin_index"} & set(test) and "auc_nodup" not in eval_json(rec, "test@ema1_best")
    with pytest.raises(AssertionError, match="test split computed"):  # the validation split does use it
        evaluate_run(rec.path, "val", device="cpu")

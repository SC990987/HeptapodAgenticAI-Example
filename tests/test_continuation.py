"""train.init_from, the pylearn2_2014 stopping rule and weight EMAs through train.main (CPU, synthetic data)."""
import hashlib
import json

import pytest
import torch

from labmind.tracking.runs import load_run, select_runs
from higgs import continuation, stopping, train
from higgs.evaluate import evaluate_run

BASE = ["--config", "configs/tiny.yaml"]


def one_run(project, experiment):
    (path,) = select_runs(project / "runs", [experiment])
    return load_run(path)


def rel(project, rec):
    return rec.path.relative_to(project).as_posix()


def tree_digest(path):
    return {p.relative_to(path).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(path.rglob("*")) if p.is_file()}


def ckpt(rec, name="last"):
    return torch.load(rec.path / "checkpoints" / f"{name}.pt", weights_only=True)


def evals_by_epoch(rec):
    return {e["epoch"]: e for e in rec.evals if e.get("split") == "val"}


def test_init_from_continuation_equals_the_straight_run(tiny_project):
    assert train.main(BASE + ["experiment.name=straight", "train.max_epochs=4"]) == 0
    assert train.main(BASE + ["experiment.name=src", "train.max_epochs=2"]) == 0
    src = one_run(tiny_project, "src")
    before = tree_digest(src.path)
    template = rel(tiny_project, src).replace("-s1", "-s{seed}")
    assert train.main(BASE + ["experiment.name=cont", "train.max_epochs=4", f"+train.init_from={template}"]) == 0
    straight, cont = one_run(tiny_project, "straight"), one_run(tiny_project, "cont")
    a, b = ckpt(straight), ckpt(cont)
    assert all(torch.equal(a["model"][k], b["model"][k]) for k in a["model"])  # bit-identical weights
    for i, st in a["optimizer"]["state"].items():  # and momentum buffers
        assert torch.equal(st["momentum_buffer"], b["optimizer"]["state"][i]["momentum_buffer"])
    ea, eb = evals_by_epoch(straight), evals_by_epoch(cont)
    assert sorted(eb) == [3, 4]  # epoch numbering continues
    for e in (3, 4):
        assert {k: ea[e][k] for k in ("auc", "loss", "objective", "lr", "momentum", "step")} == \
            {k: eb[e][k] for k in ("auc", "loss", "objective", "lr", "momentum", "step")}
    assert (b["state"]["epoch"], b["state"]["step"], b["state"]["stop_reason"]) == (4, 96, "max_epochs")
    assert b["state"]["es"] == a["state"]["es"] and b["state"]["best_auc"] == a["state"]["best_auc"]
    # provenance, a distinct run id, and the source untouched
    prov = cont.meta["init_from"]
    assert prov["run_id"] == src.run_id and prov["epoch"] == 2 and prov["template"] == template
    assert prov["sha256"] == before["checkpoints/last.pt"] == cont.summary["init_from"]["sha256"]
    assert cont.events_named("init_from")[0]["restored_check"]["auc"] == evals_by_epoch(src)[2]["auc"]
    assert len({straight.config_hash, src.config_hash, cont.config_hash}) == 3
    assert tree_digest(src.path) == before
    assert (cont.path / "checkpoints" / "best.pt").is_file()  # the restored best_epoch refers to it
    # rerunning the same command finds the completed continuation
    assert train.main(BASE + ["experiment.name=cont", "train.max_epochs=4", f"+train.init_from={template}"]) == 0


def test_pylearn2_2014_rule_from_scratch(tiny_project):
    # lr = 0: the objective never improves after epoch 1; patience 2 -> stop signals at epochs 3, 4, 5, ...
    args = BASE + ["experiment.name=r14", "optim.lr=0.0", "train.max_epochs=20", "train.early_stopping.patience=2",
                   "+train.early_stopping.rule=pylearn2_2014", "+train.early_stopping.max_stop_signals=3"]
    assert train.main(args) == 0
    rec = one_run(tiny_project, "r14")
    assert rec.epoch == 5 and rec.summary["stop_reason"] == "early_stopping"  # the 3rd signal, not the 1st
    st = rec.summary["stopping"]
    assert (st["stop_signals"], st["first_trigger_epoch"], st["post2015_stop_epoch"]) == (3, 3, None)
    assert [(e["epoch"], e["es_countdown"], e["es_signals"]) for e in rec.evals] == \
        [(1, 2, 0), (2, 1, 0), (3, 0, 1), (4, -1, 2), (5, -2, 3)]
    assert rec.summary["es_trigger"]["epoch"] == 3 and (rec.path / "checkpoints" / "es_trigger.pt").is_file()


def test_init_from_with_2014_rule_and_emas(tiny_project):
    # lr 0 without the schedule's 1e-6 floor: the weights never move
    common = ["optim.lr=0.0", "schedule.lr.min_lr=0.0", "train.early_stopping.patience=2"]
    assert train.main(BASE + common + ["experiment.name=src", "train.max_epochs=4",
                                       "train.early_stopping.min_epochs=4"]) == 0
    src = one_run(tiny_project, "src")  # countdown 2, 1, 0, -1: two stop signals by epoch 4
    assert src.epoch == 4 and src.summary["es_trigger"]["epoch"] == 3
    assert train.main(BASE + common + [
        "experiment.name=cont", "train.max_epochs=20", f"+train.init_from={rel(tiny_project, src)}",
        "+train.early_stopping.rule=pylearn2_2014", "+train.early_stopping.max_stop_signals=5",
        "+train.ema_windows_epochs=[1, 2]", "+train.ema_every_steps=4", "+runtime.ema_eval_every_epochs=2"]) == 0
    rec = one_run(tiny_project, "cont")
    # signals counted from epoch 1: 2 in the source, then epochs 5, 6, 7 -> the 5th at epoch 7
    assert rec.epoch == 7 and rec.summary["stopping"]["stop_signals"] == 5
    assert rec.summary["stopping"]["first_trigger_epoch"] == 3
    assert rec.meta["init_from"]["replay"]["signals"] == 2
    ev = evals_by_epoch(rec)
    assert [ev[e]["es_signals"] for e in (5, 6, 7)] == [3, 4, 5]
    # EMAs: at the first epoch (a new best of this run), every 2 epochs and at the stop; lr = 0 keeps the
    # weights fixed, so every EMA equals the live weights
    assert sorted(e for e in ev if "auc_ema1" in ev[e]) == [5, 6, 7]
    assert all(ev[e]["auc_ema2"] == ev[e]["auc"] for e in (5, 6, 7))
    for name in ("ema1", "ema2"):
        assert (rec.path / "checkpoints" / f"{name}.pt").is_file()
        stored = json.loads((rec.path / "eval" / f"val@{name}.json").read_text())
        assert stored["checkpoint"] == name and stored["epoch"] == 7
        assert (rec.path / "eval" / f"val@{name}_scores.npz").is_file()
    val = json.loads((rec.path / "eval" / "val.json").read_text())
    assert val["auc_ema1"] == rec.summary["ema"]["final"]["ema1"]["auc"] == ev[7]["auc_ema1"]
    assert rec.summary["ema"]["start_epoch"] == 4 and rec.summary["ema"]["updates"] == 3 * 24 // 4
    out = evaluate_run(rec.path, "val", checkpoint="ema1", device="cpu")
    assert out["auc"] == pytest.approx(val["auc_ema1"], abs=1e-6)


def test_replayed_signal_count_from_a_logged_run(tiny_project):
    args = BASE + ["experiment.name=logged", "optim.lr=0.0", "train.max_epochs=6",
                   "train.early_stopping.patience=2", "train.early_stopping.min_epochs=6"]
    assert train.main(args) == 0
    rec = one_run(tiny_project, "logged")
    values = continuation.logged_values(rec.path, "objective", tiny_project)
    rp = stopping.replay([values[e] for e in range(1, 7)], 2, 1e-5, "pylearn2_2014", 200)
    es = ckpt(rec)["state"]["es"]
    assert (rp["es"]["countdown"], rp["es"]["best"]) == (es["countdown"], es["best"]) == (-3, es["best"])
    assert rp["signals"] == 4 and rp["first_trigger"] == rec.summary["es_trigger"]["epoch"] == 3
    # a log that does not reproduce the checkpointed state is refused loudly
    cont = BASE + ["experiment.name=cont", "optim.lr=0.0", "train.max_epochs=10",
                   "train.early_stopping.patience=2", "train.early_stopping.min_epochs=6",
                   f"+train.init_from={rel(tiny_project, rec)}"]
    lines = (rec.path / "metrics.jsonl").read_text().splitlines()
    doctored = []
    for line in lines:
        r = json.loads(line)
        if r.get("kind") == "eval" and r["epoch"] == 4:
            r["objective"] = r["objective"] * 0.5  # a new best at epoch 4: countdown would be 2 - 2 = 0
        doctored.append(json.dumps(r))
    (rec.path / "metrics.jsonl").write_text("\n".join(doctored) + "\n")
    with pytest.raises(continuation.InitFromError, match="differs from a replay"):
        train.main(cont)
    assert not (tiny_project / "runs" / "cont").exists()  # refused before any run directory was created


def test_init_from_refuses_incompatible_configs(tiny_project):
    assert train.main(BASE + ["experiment.name=src", "train.max_epochs=2"]) == 0
    src = one_run(tiny_project, "src")
    init = f"+train.init_from={rel(tiny_project, src)}"
    cases = [
        (["model.widths=[16, 8]"], "model.widths"),
        (["optim.lr=0.01"], "optim.lr"),
        (["train.batch_size=40"], "train.batch_size"),
        (["data.features=low"], "data.features"),
        (["--seed", "2"], "seed"),
        (["train.max_epochs=2"], "must exceed"),
        (["train.early_stopping.patience=3"], "differs from a replay"),
        (["+train.early_stopping.rule=pylearn2_2014", "+train.early_stopping.max_stop_signals=1"], None),
    ]
    for extra, match in cases:
        args = BASE + ["experiment.name=bad", "train.max_epochs=6", init] + extra
        if match is None:  # allowed: the stopping rule may change (and 0 signals so far < 1)
            assert train.main(args) == 0
            continue
        with pytest.raises(continuation.InitFromError, match=match):
            train.main(args)
        assert not (tiny_project / "runs" / "bad").exists()
    # a source that did not complete is refused too
    assert train.main(BASE + ["experiment.name=cut", "+runtime.max_hours=1e-12"]) == 3
    with pytest.raises(continuation.InitFromError, match="interrupted"):
        train.main(BASE + ["experiment.name=bad2", "train.max_epochs=6",
                           f"+train.init_from={rel(tiny_project, one_run(tiny_project, 'cut'))}"])


def test_resume_after_interrupt_with_ema_is_exact(tiny_project):
    ema = ["+train.ema_windows_epochs=[1, 2]", "+train.ema_every_steps=4", "+runtime.ema_eval_every_epochs=2",
           "+train.early_stopping.rule=pylearn2_2014", "+train.early_stopping.max_stop_signals=50"]
    # from scratch: reference vs a run cut at step 5 (between EMA updates at steps 4 and 8), then resumed
    assert train.main(BASE + ema + ["experiment.name=ref"]) == 0
    assert train.main(BASE + ema + ["experiment.name=cut", "+runtime.max_hours=1e-12"]) == 3
    assert one_run(tiny_project, "cut").step == 5
    assert train.main(BASE + ema + ["experiment.name=cut"]) == 0
    # a continuation cut at its own first interval, then resumed
    assert train.main(BASE + ["experiment.name=src", "train.max_epochs=2"]) == 0
    init = f"+train.init_from={rel(tiny_project, one_run(tiny_project, 'src'))}"
    assert train.main(BASE + ema + ["experiment.name=cref", init]) == 0
    assert train.main(BASE + ema + ["experiment.name=ccut", init, "+runtime.max_hours=1e-12"]) == 3
    assert one_run(tiny_project, "ccut").step == 48 + 5
    assert train.main(BASE + ema + ["experiment.name=ccut", init]) == 0
    for ref_name, cut_name in (("ref", "cut"), ("cref", "ccut")):
        ref, cut = one_run(tiny_project, ref_name), one_run(tiny_project, cut_name)
        assert ref.config_hash == cut.config_hash and cut.status["resumes"] == 1
        a, b = ckpt(ref), ckpt(cut)
        assert all(torch.equal(a["model"][k], b["model"][k]) for k in a["model"])
        assert torch.equal(a["ema"]["anchor"], b["ema"]["anchor"])
        assert all(torch.equal(x, y) for x, y in zip(a["ema"]["resid"], b["ema"]["resid"]))
        assert a["ema"]["updates"] == b["ema"]["updates"]
        for name in ("ema1", "ema2"):
            ma, mb = ckpt(ref, name)["model"], ckpt(cut, name)["model"]
            assert all(torch.equal(ma[k], mb[k]) for k in ma)
        keys = ("auc", "objective", "auc_ema1", "loss_ema2", "es_countdown", "es_signals")
        assert [{k: e.get(k) for k in keys} for e in ref.evals] == [{k: e.get(k) for k in keys} for e in cut.evals]


def test_snapshots_every_k_epochs(tiny_project):
    assert train.main(BASE + ["experiment.name=snap", "train.max_epochs=5", "+runtime.keep_snapshots=10",
                              "+runtime.snapshot_every_epochs=2"]) == 0
    rec = one_run(tiny_project, "snap")
    assert sorted(p.name for p in (rec.path / "checkpoints").glob("epoch_*.pt")) == \
        ["epoch_0002.pt", "epoch_0004.pt"]


def test_continuing_past_a_source_that_stopped_at_its_first_trigger(tiny_project):
    # default rule, no minimum: the source stops at its first stop signal (epoch 3), so it has no es_trigger
    common = ["optim.lr=0.0", "schedule.lr.min_lr=0.0", "train.early_stopping.patience=2"]
    assert train.main(BASE + common + ["experiment.name=src", "train.max_epochs=10"]) == 0
    src = one_run(tiny_project, "src")
    assert src.epoch == 3 and src.summary["es_trigger"] is None
    assert train.main(BASE + common + [
        "experiment.name=cont", "train.max_epochs=10", f"+train.init_from={rel(tiny_project, src)}",
        "+train.early_stopping.rule=pylearn2_2014", "+train.early_stopping.max_stop_signals=3"]) == 0
    cont = one_run(tiny_project, "cont")
    assert cont.epoch == 5 and cont.summary["es_trigger"]["epoch"] == 3  # the first trigger, in the source
    trig = torch.load(cont.path / "checkpoints" / "es_trigger.pt", weights_only=True)
    final_src = ckpt(src)["model"]
    assert trig["epoch"] == 3 and all(torch.equal(trig["model"][k], final_src[k]) for k in final_src)


def test_failed_before_the_first_checkpoint_reinitializes_on_retry(tiny_project, monkeypatch):
    assert train.main(BASE + ["experiment.name=src", "train.max_epochs=2"]) == 0
    args = BASE + ["experiment.name=cont", "train.max_epochs=4",
                   f"+train.init_from={rel(tiny_project, one_run(tiny_project, 'src'))}"]
    monkeypatch.setattr(continuation, "RESTORE_TOL", {"auc": -1.0})  # force the restored-weights check to fail
    with pytest.raises(continuation.InitFromError, match="restored weights"):
        train.main(args)
    cont = one_run(tiny_project, "cont")
    assert cont.state == "failed" and not (cont.path / "checkpoints" / "last.pt").exists()
    monkeypatch.setattr(continuation, "RESTORE_TOL", {"auc": 1e-4, "loss": 1e-4})
    assert train.main(args + ["--retry-failed"]) == 0
    cont = one_run(tiny_project, "cont")
    assert cont.state == "completed" and cont.epoch == 4
    assert cont.events_named("resume")[0]["note"].startswith("no checkpoint yet; re-initialized")

import json

import numpy as np
import pytest
import torch

from labmind.tracking.runs import load_run, select_runs
from higgs import train
from higgs.evaluate import evaluate_run


def runs(project, selector):
    return [load_run(p) for p in select_runs(project / "runs", [selector])]


def test_train_completes_and_writes_contract_files(tiny_project):
    assert train.main(["--config", "configs/tiny.yaml"]) == 0
    (rec,) = runs(tiny_project, "tiny")
    assert rec.state == "completed" and rec.epoch == 4 and rec.summary["params"] == 28 * 16 + 16 + 16 * 16 + 16 + 17
    val = json.loads((rec.path / "eval" / "val.json").read_text())
    assert 0.5 < val["auc"] <= 1.0 and val["checkpoint"] == "final" and "discovery_z" in val
    scores = np.load(rec.path / "eval" / "val_scores.npz")
    assert scores["y"].shape == scores["score"].shape == (400,)
    assert [e["epoch"] for e in rec.evals] == [1, 2, 3, 4]
    assert train.main(["--config", "configs/tiny.yaml"]) == 0  # completed: nothing to do
    assert len(runs(tiny_project, "tiny")) == 1


def test_resume_is_bit_identical(tiny_project):
    # reference run, uninterrupted
    assert train.main(["--config", "configs/tiny.yaml", "experiment.name=ref"]) == 0
    # same config, stopped mid-epoch by a session time budget (runtime keys do not change the run id)
    assert train.main(["--config", "configs/tiny.yaml", "experiment.name=cut", "+runtime.max_hours=1e-12"]) == 3
    (cut,) = runs(tiny_project, "cut")
    assert cut.state == "interrupted" and 0 < cut.step < 24  # stopped inside the first epoch
    assert train.main(["--config", "configs/tiny.yaml", "experiment.name=cut"]) == 0
    (ref,) = runs(tiny_project, "ref")
    (cut,) = runs(tiny_project, "cut")
    assert ref.config_hash == cut.config_hash and cut.status["resumes"] == 1
    a = torch.load(ref.path / "checkpoints" / "last.pt", weights_only=True)["model"]
    b = torch.load(cut.path / "checkpoints" / "last.pt", weights_only=True)["model"]
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert [e["auc"] for e in ref.evals] == [e["auc"] for e in cut.evals]


def test_early_stopping_follows_pylearn2_monitor_rule(tiny_project):
    # lr = 0: the validation objective never improves after the first epoch
    args = ["--config", "configs/tiny.yaml", "optim.lr=0.0", "train.max_epochs=20",
            "train.early_stopping.patience=2"]
    assert train.main(args + ["experiment.name=es0"]) == 0
    (rec,) = runs(tiny_project, "es0")
    assert rec.epoch == 3 and rec.summary["stop_reason"] == "early_stopping"  # countdown 2 -> 1 -> 0
    assert rec.summary["es_trigger"] is None  # it stopped when triggered: nothing was deferred
    with pytest.raises(ValueError, match="never triggered"):
        evaluate_run(rec.path, "val", checkpoint="es_trigger", device="cpu")
    assert train.main(args + ["experiment.name=es5", "train.early_stopping.min_epochs=5"]) == 0
    (rec,) = runs(tiny_project, "es5")
    assert rec.epoch == 5  # the paper-text rule: never before min_epochs
    # ...but where the rule without a minimum would have stopped is recorded, with its weights
    assert rec.summary["es_trigger"]["epoch"] == 3 and rec.events_named("early_stopping_deferred")
    out = evaluate_run(rec.path, "val", checkpoint="es_trigger", device="cpu")
    assert out["epoch"] == 3 and out["checkpoint"] == "es_trigger"
    assert (rec.path / "eval" / "val@es_trigger.json").is_file()
    final = json.loads((rec.path / "eval" / "val.json").read_text())
    assert final["checkpoint"] == "final" and final["epoch"] == 5  # not overwritten


def test_divergence_is_detected(tiny_project):
    # ReLU does not saturate: an absurd learning rate overflows float32 within a few steps
    assert train.main(["--config", "configs/tiny.yaml", "experiment.name=boom", "model.activation=relu",
                       "optim.lr=1.0e+30", "~schedule.lr"]) == 2
    (rec,) = runs(tiny_project, "boom")
    assert rec.state == "diverged" and "non-finite" in rec.status["reason"]
    # a diverged run is not silently retried
    from labmind.tracking.run import RunFinished

    with pytest.raises(RunFinished):
        train.main(["--config", "configs/tiny.yaml", "experiment.name=boom", "model.activation=relu",
                    "optim.lr=1.0e+30", "~schedule.lr"])


def test_test_evaluation_requires_reason_and_is_ledgered(tiny_project):
    assert train.main(["--config", "configs/tiny.yaml"]) == 0
    (rec,) = runs(tiny_project, "tiny")
    with pytest.raises(ValueError, match="reason"):
        evaluate_run(rec.path, "test", device="cpu")
    out = evaluate_run(rec.path, "test", reason="unit test", device="cpu")
    assert (rec.path / "eval" / "test.json").is_file() and (rec.path / "eval" / "test_scores.npz").is_file()
    assert out["test_accesses"] == {"this_run_before": 0, "project_total": 1}
    ledger = (tiny_project / "memory" / "experiments" / "test_ledger.jsonl").read_text().splitlines()
    assert json.loads(ledger[0])["reason"] == "unit test"
    best = evaluate_run(rec.path, "test", checkpoint="best", reason="unit test: best checkpoint", device="cpu")
    assert best["test_accesses"] == {"this_run_before": 1, "project_total": 2}
    assert (rec.path / "eval" / "test@best_scores.npz").is_file()
    assert json.loads((rec.path / "eval" / "test.json").read_text())["checkpoint"] == "final"
    val = evaluate_run(rec.path, "val", device="cpu")  # validation re-evaluation is not ledgered
    stored = json.loads((rec.path / "eval" / "val.json").read_text())
    assert val["auc"] == pytest.approx(stored["auc"], abs=1e-6)

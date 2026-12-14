"""analysis/i002_screen_readout.py, the pre-registered readout of the I002 screen (E011-E018), on fake run directories
in tmp_path: every verdict of E011's common rule and each of its failure conditions (mean margin, a seed pair, the AUC
guard), E011's own rule, pending, running and diverged runs, the checks that stop the readout, and the secondary
readouts' methods on synthetic arrays. No real run directory and no HIGGS data are read."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from labmind.config import dump_yaml

REPO = Path(__file__).resolve().parents[1]


def _load(name: str):
    path = REPO / "analysis" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # dataclasses look their module up while the class is built
    spec.loader.exec_module(mod)
    return mod


ro = _load("i002_screen_readout")

# ---------------------------------------------------------------- fake runs
E007 = {1: (0.4586, 0.87129), 2: (0.4547, 0.87105)}  # (val BCE, val AUC) of E007's lr 4e-3 seeds, rounded
CONTROL = {1: (0.4590, 0.8713), 2: (0.4550, 0.8711), 3: (0.4570, 0.8712)}  # BCE 0.4570 +- 0.0020, AUC 0.8712 +- 0.0001
CONTROL_EMA = {1: (0.4580, 0.4575), 2: (0.4560, 0.4540), 3: (0.4580, 0.4590)}  # (ema1, ema5) val BCE: within 0.003
# Thresholds from the control: the mean val BCE must drop by more than 2 x 0.0020 = 0.0040, the mean AUC floor is 0.8711.
ARMS = {  # key: {seed: (val BCE, val AUC)}
    "E012": {1: (0.4490, 0.8714), 2: (0.4450, 0.8712), 3: (0.4470, 0.8713)},  # all three conditions hold
    "E013": {1: (0.4570, 0.8713), 2: (0.4530, 0.8711), 3: (0.4550, 0.8712)},  # drop 0.0020: mean margin fails
    "E014": {1: (0.4440, 0.8713), 2: (0.4420, 0.8711), 3: (0.4580, 0.8712)},  # drop 0.0090, but seed 3 is higher
    "E015": {1: (0.4440, 0.8700), 2: (0.4400, 0.8698), 3: (0.4420, 0.8699)},  # drop 0.0150, AUC 0.8699 < 0.8711
    "E016": {1: (0.4600, 0.8705), 2: (0.4560, 0.8703), 3: (0.4580, 0.8704)},  # mean BCE above the control's
    "E018": {1: (0.4500, 0.8712)},  # seeds 2 and 3 not run yet; E017 has no run at all
}
EXPECTED = {"E011": "supported", "E012": "supported", "E013": "inconclusive", "E014": "inconclusive",
            "E015": "inconclusive", "E016": "refuted", "E017": "pending", "E018": "pending"}
FAILED = {"E013": ["mean margin"], "E014": ["seed pairs"], "E015": ["AUC guard"]}
FAKE_HASH = {"E017": "aaaaaaaaaa", "E018": "bbbbbbbbbb"}  # their configs come from another queue


def make_run(runs: Path, name: str, run_hash: str, seed: int, bce: float, auc: float, *, ema=None,
             state: str = "completed", checkpoint: str = "final", epoch: int = 40, data: dict | None = None,
             last_loss: float | None = None) -> Path:
    """A run directory with the files the readout reads: a curve that peaks at epoch 20 (AUC +0.0012, BCE -0.008)."""
    d = runs / name / f"{run_hash}-s{seed}"
    d.mkdir(parents=True)
    (d / "status.json").write_text(json.dumps({"state": state}))
    if state != "completed":
        return d
    cfg = {"experiment": {"name": name}, "seed": seed,
           "data": data or {"root": "data/processed", "protocol": "paper", "features": "all", "train_limit": None,
                            "val_limit": None},
           "train": {"batch_size": 1024, "max_epochs": 40, "select": "final"}}
    dump_yaml(cfg, d / "config.yaml")
    lines = []
    for e in range(1, 41):
        if e <= 20:
            a, lo = auc + 0.0012 - 0.03 * (20 - e) / 19, bce - 0.008 + 0.05 * (20 - e) / 19
        else:
            a, lo = auc + 0.0012 * (40 - e) / 20, bce - 0.008 * (40 - e) / 20
        if e == 40 and last_loss is not None:
            lo = last_loss
        lines.append(json.dumps({"kind": "train", "epoch": e - 1, "step": e * 9765 - 1765, "loss": 0.4}))
        lines.append(json.dumps({"kind": "eval", "split": "val", "epoch": e, "step": e * 9765, "loss": lo, "auc": a}))
    (d / "metrics.jsonl").write_text("\n".join(lines) + "\n")
    (d / "eval").mkdir()
    (d / "eval" / "val.json").write_text(json.dumps({"n": 500_000, "auc": auc, "loss": bce, "checkpoint": checkpoint,
                                                     "epoch": epoch}))
    for name_k, loss_k in zip(ro.EMAS, ema or ()):
        (d / "eval" / f"val@{name_k}.json").write_text(json.dumps(
            {"n": 500_000, "auc": auc - 0.0001, "loss": loss_k, "checkpoint": name_k, "epoch": 40}))
    return d


def build_screen(runs: Path, control=CONTROL, control_ema=CONTROL_EMA, e007=E007, arms=ARMS) -> Path:
    for s, (b, a) in e007.items():
        make_run(runs, "modern-mlp-adamw-lr4e-3", "b3b31322e2", s, b, a)
    c = ro.ARMS["E011"]
    for s, (b, a) in control.items():
        make_run(runs, c.name, c.hash, s, b, a, ema=control_ema.get(s))
    for key, seeds in arms.items():
        arm = ro.ARMS[key]
        for s, (b, a) in seeds.items():
            make_run(runs, arm.name, arm.hash or FAKE_HASH[key], s, b, a, ema=(b, b))
    return runs


def verdicts(res: dict) -> dict:
    return {k: v["verdict"] for k, v in res["rules"].items()}


# ---------------------------------------------------------------- the screen on fake numbers
def test_every_verdict_and_failure_condition(tmp_path):
    res = ro.readout(build_screen(tmp_path / "runs"), json_only=True)
    got = verdicts(res)
    assert {k: v.split(" ")[0] for k, v in got.items()} == EXPECTED
    assert got["E017"] == "pending (seed 1 pending, seed 2 pending, seed 3 pending)"
    assert got["E018"] == "pending (seed 2 pending, seed 3 pending)"
    for key, failed in FAILED.items():
        assert [k for k, ok in res["rules"][key]["conditions"].items() if not ok] == failed, key
    assert all(res["rules"]["E012"]["conditions"].values())
    r = res["rules"]["E012"]
    assert r["control_bce_mean"] == pytest.approx(0.4570) and r["control_bce_sd"] == pytest.approx(0.0020)
    assert r["control_auc_mean"] == pytest.approx(0.8712) and r["control_auc_sd"] == pytest.approx(0.0001)
    assert r["bce_threshold"] == pytest.approx(0.0040) and r["auc_floor"] == pytest.approx(0.8711)
    assert r["bce_pairs"] == pytest.approx([-0.0100] * 3) and r["bce_drop"] == pytest.approx(0.0100)
    assert res["rules"]["E014"]["bce_pairs"] == pytest.approx([-0.0150, -0.0130, +0.0010])
    assert res["decay_candidate"] == "E012" and res["largest_drop_supported"] == "E012"
    e = res["rules"]["E011"]
    assert e["reproduction_ok"] and e["ema_ok"]
    assert e["reproduction"][1]["d_auc"] == pytest.approx(0.00001) and e["reproduction"][2]["d_bce"] == \
        pytest.approx(0.0003)
    assert e["ema"][3]["d_bce"] == pytest.approx({"ema1": 0.0010, "ema5": 0.0020})


def test_secondary_readouts_from_the_logs_and_the_ema_files(tmp_path):
    res = ro.readout(build_screen(tmp_path / "runs"), json_only=True)
    r = res["runs"]["E012"][2]
    assert r["run_id"] == "i002-wd1e-3/5684e72559-s2" and r["state"] == "completed"
    assert (r["loss"], r["auc"]) == (0.4450, 0.8712)
    assert r["peak_epoch"] == 20 and r["peak_auc"] == pytest.approx(0.8724)
    assert r["auc_peak_minus_final"] == pytest.approx(0.0012) and r["bce_final_minus_peak"] == pytest.approx(0.008)
    assert r["ema"] == {"ema1": {"loss": 0.4450, "auc": pytest.approx(0.8711)},
                        "ema5": {"loss": 0.4450, "auc": pytest.approx(0.8711)}}
    sec = res["secondary"]
    assert sec["E011"]["n"] == 3 and sec["E011"]["peak_epochs"] == [20, 20, 20]
    assert sec["E011"]["ema5_minus_final_bce"] == pytest.approx((-0.0015 - 0.0010 + 0.0020) / 3)
    assert sec["E018"]["n"] == 1 and sec["E017"] == {"n": 0}
    assert "checkpoint" not in r and "gap" not in sec["E012"]  # --json-only reads no checkpoint
    assert res["created"] == []


@pytest.mark.parametrize("change,verdict", [
    ({"e007": {1: E007[1], 2: (0.4547, 0.87000)}}, "refuted"),  # seed 2: control - E007 AUC +0.0011 > 0.001
    ({"e007": {1: (0.4530, 0.87129), 2: E007[2]}}, "refuted"),  # seed 1: control - E007 BCE +0.0060 > 0.005
    ({"control_ema": {**CONTROL_EMA, 3: (0.4580, 0.4610)}}, "inconclusive"),  # seed 3: ema5 - final +0.0040
    ({"control_ema": {**CONTROL_EMA, 2: None}}, "pending (EMA readouts missing: seed 2 ema1, seed 2 ema5)"),
])
def test_e011_own_rule(tmp_path, change, verdict):
    res = ro.readout(build_screen(tmp_path / "runs", **change), json_only=True)
    assert verdicts(res)["E011"] == verdict
    # E011's outcome never changes the fix arms' comparison with the rerun
    assert verdicts(res)["E012"] == "supported"


def test_e011_bounds_are_inclusive():
    # exact binary arithmetic: the differences equal the tolerances
    def ctl(ema1: float, ema5: float, auc: float = 0.001, loss: float = 0.0):
        return {"loss": loss, "auc": auc, "ema": {"ema1": {"loss": ema1}, "ema5": {"loss": ema5}}}

    e007 = {1: {"loss": 0.0, "auc": 0.0}, 2: {"loss": 0.005, "auc": 0.002}}
    c = {1: ctl(0.003, -0.003), 2: ctl(0.003, 0.0, auc=0.001, loss=0.0), 3: ctl(0.0, 0.0)}
    r = ro.e011_rule(c, e007)  # seed 1: AUC +0.001; seed 2: AUC -0.001, BCE -0.005; EMAs +-0.003
    assert r["verdict"] == "supported" and r["reproduction_ok"] and r["ema_ok"]
    c[3] = ctl(0.0, 0.0031)
    assert ro.e011_rule(c, e007)["verdict"] == "inconclusive"
    c[3], e007[1] = ctl(0.0, 0.0), {"loss": 0.0, "auc": -0.0001}  # seed 1: AUC +0.0011
    assert ro.e011_rule(c, e007)["verdict"] == "refuted"


def test_pending_running_and_diverged_runs(tmp_path):
    runs = tmp_path / "runs"
    control = {s: v for s, v in CONTROL.items() if s != 3}
    build_screen(runs, control=control)
    res = ro.readout(runs, json_only=True)
    assert verdicts(res)["E011"] == "pending (seed 3 pending)"
    assert all(verdicts(res)[k] == "pending (control: seed 3 pending)" for k in ro.FIX_ARMS)

    runs = tmp_path / "runs2"
    arms = {k: v for k, v in ARMS.items() if k not in ("E014", "E016")}
    build_screen(runs, arms=arms)
    for key, states in (("E014", {3: "diverged"}), ("E016", {2: "running"})):
        arm = ro.ARMS[key]
        for s, (b, a) in ARMS[key].items():
            make_run(runs, arm.name, arm.hash, s, b, a, ema=(b, b), state=states.get(s, "completed"))
    res = ro.readout(runs, json_only=True)
    assert verdicts(res)["E014"] == "no verdict (seed 3 diverged)"
    assert verdicts(res)["E016"] == "pending (seed 2 running)"
    assert verdicts(res)["E012"] == "supported"  # the other arms are unaffected


@pytest.mark.parametrize("damage,message", [
    ("second_run", "exactly one is required"),
    ("wrong_hash", "is not the queued configuration"),
    ("best_checkpoint", "'best' checkpoint, not 'final'"),
    ("epoch_39", "from epoch 39, not 40"),
    ("train_limit", "data.train_limit is 2600000"),
    ("log_mismatch", "differs from the last 'eval' record"),
    ("no_e007", "E007's run modern-mlp-adamw-lr4e-3/b3b31322e2-s2 is missing"),
])
def test_checks_stop_the_readout(tmp_path, damage, message):
    runs = tmp_path / "runs"
    arms = {k: v for k, v in ARMS.items() if k != "E013"}
    e007 = {1: E007[1]} if damage == "no_e007" else E007
    build_screen(runs, arms=arms, e007=e007)
    arm, seeds = ro.ARMS["E013"], ARMS["E013"]
    for s, (b, a) in seeds.items():
        kw = {}
        if s == 2:
            kw = {"best_checkpoint": {"checkpoint": "best"}, "epoch_39": {"epoch": 39},
                  "train_limit": {"data": {"protocol": "paper", "features": "all", "train_limit": 2_600_000,
                                           "val_limit": None}},
                  "log_mismatch": {"last_loss": b + 1e-4}}.get(damage, {})
        h = "0123456789" if damage == "wrong_hash" and s == 1 else arm.hash
        make_run(runs, arm.name, h, s, b, a, ema=(b, b), **kw)
    if damage == "second_run":
        make_run(runs, arm.name, "0123456789", 2, *seeds[2], ema=(0.4, 0.4))
    with pytest.raises(ro.ReadoutError, match=message):
        ro.readout(runs, json_only=True)
    assert ro.main(["--runs-dir", str(runs), "--json-only"]) == 2


def test_cli_prints_the_verdicts_and_writes_json(tmp_path, capsys):
    runs = build_screen(tmp_path / "runs")
    out = tmp_path / "readout.json"
    assert ro.main(["--runs-dir", str(runs), "--json-only", "--json", str(out)]) == 0
    text = capsys.readouterr().out
    assert "E011 -> SUPPORTED" in text
    assert "-> SUPPORTED" in text.split("E012 weight decay 1e-3")[1].splitlines()[0]
    assert "-> INCONCLUSIVE (failed: AUC guard)" in text.split("E015 dropout 0.1")[1].splitlines()[0]
    assert "-> REFUTED" in text.split("E016 dropout 0.2")[1].splitlines()[0]
    assert "decay candidate (largest mean val BCE drop among the supported decay arms E012-E014): E012" in text
    saved = json.loads(out.read_text())
    assert {k: v["verdict"].split(" ")[0] for k, v in saved["rules"].items()} == EXPECTED


# ---------------------------------------------------------------- the rule as a pure function
def test_fix_rule_edges():
    c_bce, c_auc = [0.4590, 0.4550, 0.4570], [0.8713, 0.8711, 0.8712]
    assert ro.fix_rule(c_bce, c_auc, c_bce, c_auc)["verdict"] == "refuted"  # equal means: "not below"
    floor = ro.mean_sd(c_auc)[0] - ro.mean_sd(c_auc)[1]
    low = [b - 0.010 for b in c_bce]
    assert ro.fix_rule(c_bce, c_auc, low, [floor + 1e-7] * 3)["verdict"] == "supported"  # "no lower than" the floor
    assert ro.fix_rule(c_bce, c_auc, low, [floor - 1e-7] * 3)["verdict"] == "inconclusive"
    just = [b - 0.0041 for b in c_bce]  # a drop just above 2 x SD = 0.0040
    assert ro.fix_rule(c_bce, c_auc, just, c_auc)["verdict"] == "supported"
    assert ro.fix_rule(c_bce, c_auc, [b - 0.0039 for b in c_bce], c_auc)["verdict"] == "inconclusive"
    rules = {"E012": {"verdict": "supported", "bce_drop": 0.010}, "E013": {"verdict": "supported", "bce_drop": 0.020},
             "E014": {"verdict": "inconclusive", "bce_drop": 0.030}, "E015": {"verdict": "supported", "bce_drop": 0.5}}
    assert ro.decay_candidate(rules) == "E013"  # largest drop among the supported decay arms only
    assert ro.decay_candidate({"E012": {"verdict": "refuted", "bce_drop": -0.1}}) is None


# ---------------------------------------------------------------- secondary methods (synthetic arrays)
def test_training_subset_is_the_one_of_q006_checkpoints():
    q6 = _load("q006_checkpoints")
    assert (ro.SUBSET_SEED, ro.SUBSET_N) == (q6.SUBSET_SEED, q6.SUBSET_N) == (20261213, 500_000)
    a, b = q6.PAPER_RANGES["train"]
    expected = np.sort(np.random.default_rng(q6.SUBSET_SEED).choice(np.arange(a, b), q6.SUBSET_N, replace=False))
    assert np.array_equal(ro.training_subset_rows(), expected)
    assert (ro.TRAIN_ROWS, ro.VAL_ROWS) == (tuple(q6.PAPER_RANGES["train"]), tuple(q6.PAPER_RANGES["val"]))


def test_isotonic_bce_is_the_method_of_q006_review_recalib_iso():
    from sklearn.isotonic import IsotonicRegression

    iso_mod = _load("q006_review_recalib_iso")
    rng = np.random.default_rng(0)
    t = rng.normal(size=20_000)
    y = (rng.random(20_000) < 1 / (1 + np.exp(-t))).astype(np.float64)
    z = 3.0 * t  # overconfident but well ranked
    ref = iso_mod.bce_p(y, IsotonicRegression(out_of_bounds="clip").fit(z, y).predict(z)).mean()
    assert ro.isotonic_bce(y, z) == pytest.approx(ref, rel=1e-12)
    assert ro.isotonic_bce(y, z) < ro.bce(y, t) < ro.bce(y, z)  # in-sample isotonic beats even the true logit
    assert ro.bce(y, z) == pytest.approx(float((np.logaddexp(0, z) - y * z).mean()))


def test_checkpoint_readouts_run_the_network_in_eval_mode(tmp_path):
    from higgs.model import build_model

    cfg = {"model": {"widths": [8, 8], "activation": "silu", "init": "torch", "dropout": 0.5}}
    torch.manual_seed(0)
    m = build_model(28, cfg["model"])
    d = tmp_path / "run"
    (d / "checkpoints").mkdir(parents=True)
    dump_yaml(cfg, d / "config.yaml")
    torch.save({"model": m.state_dict(), "state": {"epoch": 40}}, d / "checkpoints" / "last.pt")
    rng = np.random.default_rng(1)
    Xv, Xt = rng.normal(size=(500, 28)).astype(np.float32), rng.normal(size=(400, 28)).astype(np.float32)
    yv, yt = (rng.random(500) < 0.5).astype(np.float64), (rng.random(400) < 0.5).astype(np.float64)
    z1, z2 = ro.final_logits(d, Xv), ro.final_logits(d, Xv)
    m.eval()
    with torch.no_grad():
        ref = m(torch.from_numpy(Xv)).double().numpy()
    assert np.array_equal(z1, z2) and np.allclose(z1, ref)  # dropout off: deterministic, equal to eval mode
    m.train()
    with torch.no_grad():
        assert not np.allclose(m(torch.from_numpy(Xv)).double().numpy(), ref)  # dropout on in train mode
    r = ro.checkpoint_readouts(d, (Xv, yv), (Xt, yt))
    assert r["gap"] == pytest.approx(r["val_bce"] - r["train_bce"]) and r["val_bce"] == pytest.approx(ro.bce(yv, ref))
    assert r["auc_gap"] == pytest.approx(r["train_auc"] - r["val_auc"])
    assert r["val_bce_isotonic"] <= r["val_bce"] + 1e-12


def test_duplicate_epoch_records_after_a_resume_keep_the_last(tmp_path):
    runs = tmp_path / "runs"
    d = make_run(runs, "i002-control", "427d380b5e", 1, 0.4590, 0.8713, ema=(0.4580, 0.4575))
    rows = (d / "metrics.jsonl").read_text().splitlines()
    rows.insert(10, json.dumps({"kind": "eval", "split": "val", "epoch": 30, "step": 1, "loss": 0.1, "auc": 0.99}))
    (d / "metrics.jsonl").write_text("\n".join(rows) + "\n")
    r = ro.read_run(d, "i002-control/427d380b5e-s1")
    assert r["peak_epoch"] == 20  # the stray epoch-30 record was replaced by the later one

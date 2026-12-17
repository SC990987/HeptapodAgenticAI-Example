"""analysis/i003_final_readout.py, the registered readout of I003's final model (E028) and of E029 (queue q013), on
fake run directories in tmp_path: its self-test in a fresh process; rule 1 per seed against the screen's own reading
(analysis/i003_evidence.py's collapse() on the same files) and the training code's auc_fall_update; the bounds of
rules 1-3, E029's rules and the optimism fit; the validation readout of both branches of rule 3 through the command
line, with E029 beside it; the no-verdict case (exit 3, E029 read against E022); the checks that stop the readout
(exit 2) and those that only flag; seed 7's step-level record; the test readout without torch, its refusal of the
other checkpoint's test file, the paired tests against E022, the ledger totals with and without E004's evaluation; the
checkpoint passes on real-size BatchNorm networks; the registration (records, reasons, queue). No real run directory,
no HIGGS data and no test split are read."""
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
SCRIPT = Path(os.environ.get("I003_FINAL_READOUT", REPO / "analysis" / "i003_final_readout.py"))


def _load():
    spec = importlib.util.spec_from_file_location("i003_final_readout", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


fr = _load()
E022_KEPT = [fr.FAKE_E022[s][3] for s in fr.SEEDS]
ABOVE_E022 = [0.8935, 0.8945, 0.8950, 0.8920, 0.8940]  # made-up test AUCs: above E022, not distinguishable from 0.893
HIGH = [0.8990, 0.8985, 0.9001, 0.8979, 0.8995]  # made-up test AUCs above 0.893 with p < 0.05


def env() -> dict:
    return {**os.environ, "PYTHONPATH": os.pathsep.join([str(REPO / "src"), os.environ.get("PYTHONPATH", "")]),
            "OMP_NUM_THREADS": "3"}


def _screen_modules():
    sys.path.insert(0, str(REPO / "analysis"))
    import i002_confirm_diagnosis as cd  # noqa: E402
    import i003_evidence as evid  # noqa: E402

    return cd, evid


# ---------------------------------------------------------------- the self-test, in a fresh process
def test_selftest_passes_in_a_fresh_process():
    out = subprocess.run([sys.executable, str(SCRIPT), "--selftest"], capture_output=True, text=True, env=env(),
                         cwd=REPO, timeout=300)
    assert out.returncode == 0, out.stdout + out.stderr
    assert "selftest PASSED" in out.stdout and "[FAIL]" not in out.stdout and "[skip]" not in out.stdout
    for line in ("[ok] neither torch nor higgs.evaluate loaded",
                 "[ok] the 7 disclosures equal the record's 'Disclosed with the result'",
                 "[ok] the two test reasons (ema1_best, final) equal the record's commands",
                 "[ok] queue/q013-i003-final.yaml queues E028's seeds 4-8",
                 "SYNTHETIC NUMBERS (selftest), NOT A RESULT: --validation, rule 3 keeps the EMA (E029 complete)",
                 "SYNTHETIC NUMBERS (selftest), NOT A RESULT: --validation, rule 3 keeps the final weights",
                 "SYNTHETIC NUMBERS (selftest), NOT A RESULT: --validation, E028 without a verdict: E029 against E022",
                 "SYNTHETIC NUMBERS (selftest), NOT A RESULT: the test readout, checkpoint ema1_best",
                 "SYNTHETIC NUMBERS (selftest), NOT A RESULT: the test readout, checkpoint final"):
        assert line in out.stdout, line


# ---------------------------------------------------------------- rule 1: the issue metric
def test_auc_fall_update_equals_the_training_code():
    from higgs.diagnostics import DEAD, PROBE_ROWS, auc_fall_new, auc_fall_update

    rng = np.random.default_rng(1)
    for _ in range(20):
        a, b = fr.auc_fall_new(), auc_fall_new()
        for e, x in enumerate(rng.choice([0.80, 0.81, 0.79, 0.50, 0.85], size=40), 1):  # ties included
            assert fr.auc_fall_update(a, e, x) == auc_fall_update(b, e, x)
        assert a == b
    assert (fr.DEAD, fr.PROBE_ROWS) == (DEAD, PROBE_ROWS)


@pytest.mark.parametrize("fail,fails,collapsed", [(None, False, False), ("fall", True, False),
                                                   ("collapse", True, True), ("train", True, True),
                                                   ("epoch1", False, False)])
def test_rule1_reads_the_runs_as_the_screen_does(tmp_path, fail, fails, collapsed):
    cd, evid = _screen_modules()
    root = fr.fake_project(tmp_path, {**fr.KEEP, 6: {**fr.KEEP[6], "fail": fail}})
    inp = fr.load_validation(root)
    im = inp["runs"][6]["issue"]
    c = evid.collapse(cd.read(Path(inp["runs"][6]["dir"])))
    assert (im["fails"], im["collapsed"]) == (fails, collapsed)
    assert im["fails"] == bool(c["collapsed"] or c["auc_fall_max"] >= 0.05) and im["collapsed"] == c["collapsed"]
    assert (im["auc_fall_max"], im["auc_fall_max_epoch"]) == (c["auc_fall_max"], c["auc_fall_epoch"])
    assert [e for e, _ in im["low_auc_epochs"]] == c["low_auc_epochs"]
    assert len(im["train_records_ge_068"]) == c["n_train_records_ge_068"]
    for r in inp["comparators"]["E022"]:  # E022's seeds as the screen reads them
        c = evid.collapse(cd.read(Path(r["dir"])))
        assert r["issue"]["collapsed"] == c["collapsed"] and r["issue"]["auc_fall_max"] == c["auc_fall_max"]


def test_issue_metric_bounds():
    ep, tr_e, tr_s = list(range(1, 6)), list(range(5)), [e * 9765 + 2000 for e in range(5)]
    ok = [0.40] * 5

    def im(auc, loss=ok):
        return fr.issue_metric(ep, auc, tr_e, tr_s, loss)

    assert not im([0.55, 0.88, 0.88, 0.88, 0.88])["fails"]  # epoch 1 does not count
    assert im([0.88, 0.88, 0.88, 0.88, 0.5999])["collapsed"]  # below 0.6 after epoch 1
    assert not im([0.6] * 5)["fails"]  # 0.6 is not below 0.6
    assert im([0.88] * 5, [0.40, 0.68, 0.40, 0.40, 0.40])["collapsed"]  # at or above 0.68, epoch 2 (0-based 1)
    assert not im([0.88] * 5, [0.69, 0.40, 0.40, 0.40, 0.40])["fails"]  # the first epoch's record does not count
    assert not im([0.88] * 5, [0.40, 0.6799, 0.40, 0.40, 0.40])["fails"]
    r = im([0.75, 0.70, 0.70, 0.70, 0.70])  # a fall of 0.05 (0.75 - 0.70 >= 0.05 in float64)
    assert r["fails"] and not r["collapsed"] and r["auc_fall_max_epoch"] == 2
    assert not im([0.75, 0.7001, 0.70, 0.70, 0.70])["fails"]  # 0.0499 then 0.0001
    r = im([0.80, 0.70, 0.80, 0.70, 0.80])  # tied falls: the first pair's later epoch
    assert r["auc_fall_max_epoch"] == 2 and r["auc_fall_max"] == pytest.approx(0.1)
    with pytest.raises(ValueError):
        fr.issue_metric([1], [0.8], [], [], [])


def test_rule1_counts():
    assert [fr.rule1(f)["verdict"] for f in ([False] * 5, [True] + [False] * 4, [True, True] + [False] * 3)] == \
        ["supported", "inconclusive", "refuted"]
    assert fr.rule1([False, True, False, True, True])["failed_seeds"] == [5, 7, 8]
    with pytest.raises(ValueError):
        fr.rule1([False] * 4)


# ---------------------------------------------------------------- rules 2 and 3, I003, E029 (pure functions)
def test_rule2_threshold_and_the_paired_wording():
    thr = float(np.mean(E022_KEPT) - np.std(E022_KEPT, ddof=1))
    assert round(thr, 5) == 0.88959
    at = [t for t in (thr, np.nextafter(thr, 0.0), np.nextafter(thr, 1.0)) if fr.mean_sd([float(t)] * 5)[0] == thr]
    assert at, "no five equal AUCs average to the threshold exactly"
    r = fr.rule2([float(at[0])] * 5, E022_KEPT)
    assert r["mean"] == r["threshold"] == thr and r["passes"]  # "at least" includes the bound itself
    assert not fr.rule2([float(np.nextafter(at[0], 0.0))] * 5, E022_KEPT)["passes"]
    for shift in (0.003, -0.003, 0.0):
        sel = [x + shift + 0.0004 * (i % 2) for i, x in enumerate(E022_KEPT)]
        r = fr.rule2(sel, E022_KEPT)
        ci = stats.ttest_rel(sel, E022_KEPT).confidence_interval(0.95)
        assert r["paired"]["ci95"] == pytest.approx([ci.low, ci.high], abs=1e-12)
        want = fr.VAL_WORDS[1] if ci.low > 0 else (fr.VAL_WORDS[-1] if ci.high < 0 else fr.VAL_WORDS[0])
        assert r["beside"] == want
    assert fr.rule2([x + 0.003 for x in E022_KEPT], E022_KEPT)["beside"] == "higher than E022 on validation"
    assert fr.rule2([x - 0.003 + 0.0004 * (i % 2) for i, x in enumerate(E022_KEPT)],
                    E022_KEPT)["beside"] == "lower"


def test_rule3_bounds_and_the_i003_status():
    z = [0.0] * 5
    assert fr.rule3([0.001] * 5, z)["choice"] == fr.FINAL  # every seed >= 0.001, but the mean is not > 0.002
    assert fr.rule3([0.002] * 5, z)["choice"] == fr.FINAL  # "more than 0.002" excludes 0.002
    assert fr.rule3([0.0021] * 5, z)["choice"] == fr.KEPT
    assert fr.rule3([0.001] + [0.003] * 4, z)["choice"] == fr.KEPT  # "at least 0.001" includes 0.001
    r = fr.rule3([0.0009] + [0.005] * 4, z)
    assert r["choice"] == fr.FINAL and not r["conditions"]["every seed >= 0.001"] and r["conditions"]["mean > 0.002"]
    assert [fr.i003_status(a, b) for a, b in (("supported", True), ("inconclusive", True), ("refuted", True),
                                              ("supported", False), ("inconclusive", False))] == \
        ["resolved for its final configuration", "mitigated", fr.I003_NEXT, fr.I003_NEXT, fr.I003_NEXT]
    assert "LayerNorm, E024" in fr.I003_NEXT


def test_e029_verdict():
    W = fr.E029_WORDS
    assert fr.e029_verdict("supported", W[1]) == "supported"
    assert fr.e029_verdict("supported", W[0]) == "inconclusive"
    assert fr.e029_verdict("inconclusive", W[1]) == "inconclusive"
    assert fr.e029_verdict("refuted", W[1]) == "refuted"
    assert fr.e029_verdict("supported", W[-1]) == "refuted"


def test_optimism_is_the_raw_maximum_minus_the_quartic_fit_maximum():
    rng = np.random.default_rng(3)
    epochs = np.arange(1, 121)
    auc = 0.894 - 2e-6 * (epochs - 88.0) ** 2 + rng.normal(0, 2e-4, 120)
    o = fr.optimism(epochs, auc)
    coef = np.polyfit(epochs[60:], auc[60:], 4)  # the same least-squares quartic, another implementation
    grid = np.linspace(61, 120, 5901)
    fit = np.polyval(coef, grid)
    assert o["points"] == 60 and o["raw_max"] == auc.max()
    assert o["fit_max"] == pytest.approx(fit.max(), abs=1e-9)
    assert o["optimism"] == pytest.approx(auc.max() - fit.max(), abs=1e-9)


# ---------------------------------------------------------------- the validation readout through the command line
@pytest.mark.parametrize("runs,chosen,e029", [("KEEP", "ema1_best", True), ("KEEP_FINAL", "final", False)])
def test_validation_cli_both_branches(tmp_path, capsys, runs, chosen, e029):
    root = fr.fake_project(tmp_path, getattr(fr, runs), e029=fr.E029_HIGHER if e029 else None)
    out = tmp_path / "validation.json"
    assert fr.main(["--validation", "--no-checkpoints", "--root", str(root), "--json", str(out)]) == 0
    text = capsys.readouterr().out
    assert "RULE 1 -> SUPPORTED" in text and "RULE 2 -> PASSES" in text and "FLAGS" not in text
    assert ("RULE 3 -> the kept EMA (checkpoint ema1_best)" if chosen == fr.KEPT else
            "RULE 3 -> the final weights (checkpoint final)") in text
    assert "I003 -> RESOLVED FOR ITS FINAL CONFIGURATION" in text and fr.test_command(chosen) in text
    assert fr.DISCLOSE_CHECKPOINT[chosen] in text and all(x in text for x in fr.DISCLOSE_OTHER)
    other = fr.FINAL if chosen == fr.KEPT else fr.KEPT
    assert fr.DISCLOSE_CHECKPOINT[other] not in text and fr.REASONS[other] not in text
    assert "E028 seed 7 (i003-final/1732524321-s7): 3,765 of the 3,765 steps" in text
    assert "E022 seed 7 (E023's replay, i003-replay-final/e436bf34ef-s7): 3,765 of the 3,765 steps" in text
    saved = json.loads(out.read_text())
    assert saved["mode"] == "validation" and saved["rules"]["rule3"]["choice"] == chosen
    assert saved["checkpoint_passes"] is None and saved["rules"]["i003"] == "resolved for its final configuration"
    if e029:
        assert 'RULE 2 -> "4e-2 higher on validation"' in text and "E029 -> SUPPORTED" in text
        assert saved["e029"]["status"] == "complete" and saved["e029"]["rules"]["verdict"] == "supported"
    else:
        assert "E029, BatchNorm at weight decay 4e-2" in text and ": absent (" in text
        assert saved["e029"]["status"] == "absent" and saved["e029"]["rules"] is None


@pytest.mark.parametrize("fails,r1,status", [
    ({5: "fall"}, "inconclusive", "mitigated"),
    ({5: "collapse", 8: "train"}, "refuted", "back to step 4"),
    ({4: "epoch1"}, "supported", "resolved for its final configuration"),
])
def test_rule1_outcomes_set_the_i003_status(tmp_path, capsys, fails, r1, status):
    runs = {s: {**v, "fail": fails.get(s)} for s, v in fr.KEEP.items()}
    root = fr.fake_project(tmp_path, runs)
    assert fr.main(["--validation", "--no-checkpoints", "--root", str(root)]) == 0
    text = capsys.readouterr().out
    assert f"RULE 1 -> {r1.upper()}" in text and f"I003 -> {status.upper()}" in text
    for s in fails:
        if fails[s] != "epoch1":
            assert f"   seed {s}: " in text and "-> FAILS" in text


def test_rule2_failing_sends_i003_back_to_step_4(tmp_path):
    low = {s: {**v, "auc": v["auc"] - 0.0060} for s, v in fr.KEEP.items()}
    res = fr.validation_rules(fr.load_validation(fr.fake_project(tmp_path, low)))
    assert res["rule1"]["verdict"] == "supported" and res["rule2"]["verdict"] == "fails"
    assert res["i003"] == fr.I003_NEXT


def test_no_verdict_exits_3_and_reads_e029_against_e022(tmp_path, capsys):
    root = fr.fake_project(tmp_path, {**fr.KEEP, 5: {**fr.KEEP[5], "state": "failed"}}, e029=fr.E029_HIGHER)
    out = tmp_path / "nv.json"
    assert fr.main(["--validation", "--no-checkpoints", "--root", str(root), "--json", str(out)]) == 3
    text = capsys.readouterr().out
    assert "NO VERDICT (E028, No verdict): run i003-final/1732524321-s5 failed" in text
    assert "read against E022's five runs instead, descriptively (no verdict)" in text and "E029 ->" not in text
    saved = json.loads(out.read_text())
    r = saved["e029"]["descriptive"]
    want = stats.ttest_rel([fr.E029_HIGHER[s]["auc"] + 0.0045 for s in fr.SEEDS], E022_KEPT)
    assert r["against"] == "E022" and r["test"]["p"] == pytest.approx(want.pvalue, rel=1e-6)
    assert fr.main(["--root", str(root)]) == 3  # the test mode: no verdict either
    assert "NO VERDICT" in capsys.readouterr().out
    (root / "runs" / fr.RUNS[4] / "eval" / "test@ema1_best.json").write_text("{}")
    assert fr.main(["--root", str(root)]) == 3
    assert "FLAG: test files exist although no test evaluation is registered" in capsys.readouterr().out
    # a constant score is not a no-verdict case in E028 (unlike E022): it is rule 1's to read
    root = fr.fake_project(tmp_path / "b", {**fr.KEEP, 6: {**fr.KEEP[6], "fail": "collapse"}})
    assert fr.main(["--validation", "--no-checkpoints", "--root", str(root)]) == 0


def test_a_diverged_run_gives_no_verdict_even_beside_a_running_one(tmp_path, capsys):
    root = fr.fake_project(tmp_path, {**fr.KEEP, 6: {**fr.KEEP[6], "state": "running"},
                                      8: {**fr.KEEP[8], "state": "diverged"}})
    assert fr.main(["--validation", "--no-checkpoints", "--root", str(root)]) == 3
    assert "NO VERDICT (E028, No verdict): run i003-final/1732524321-s8 diverged" in capsys.readouterr().out


def _damage(root: Path, damage: str) -> None:
    d = root / "runs" / fr.RUNS[8]
    if damage == "pending":
        shutil.rmtree(d)
    elif damage == "running":
        fr.edit_json(d / "status.json", state="running")
    elif damage == "no ema1_best file":
        for name in ("val@ema1_best.json", "val@ema1_best_scores.npz"):
            (d / "eval" / name).unlink()
    elif damage == "readouts every 5":
        fr.edit_jsonl(d / "metrics.jsonl", lambda x: x if x["kind"] != "eval" or x["epoch"] % 5 == 0
                      or x["epoch"] == 1 else None)
    elif damage == "missing EMA readout":
        fr.edit_jsonl(d / "metrics.jsonl", lambda x: {k: v for k, v in x.items() if k not in ("auc_ema1", "loss_ema1")}
                      if x["kind"] == "eval" and x["epoch"] == 7 else x)
    elif damage == "two runs of a seed":
        shutil.copytree(d, d.with_name("0123456789-s8"))
    elif damage == "val.json at epoch 119":
        fr.edit_json(d / "eval" / "val.json", epoch=119)
    elif damage == "kept BCE":
        p = d / "eval" / "val@ema1_best.json"
        fr.edit_json(p, loss=fr._read_json(p)["loss"] + 2e-5)
    elif damage == "no summary bn_reestimate":
        p = d / "summary.json"
        fr.edit_json(p, ema={k: v for k, v in fr._read_json(p)["ema"].items() if k != "bn_reestimate"})
    elif damage == "kept file without bn_reestimate":
        fr.edit_json(d / "eval" / "val@ema1_best.json", bn_reestimate=fr._ABSENT)
    elif damage == "other re-estimation seed":
        fr.edit_json(d / "eval" / "val@ema1_best.json", bn_reestimate={**fr.BN_REESTIMATE, "seed": 1})
    elif damage == "config without re-estimation":
        fr.edit_config(d / "config.yaml", {"runtime.ema_bn_reestimate_rows": fr._ABSENT})
    elif damage == "no BatchNorm":
        fr.edit_config(d / "config.yaml", {"model.norm": "none"})
    elif damage == "seed in config":
        fr.edit_config(d / "config.yaml", {"seed": 9})
    elif damage == "logged auc_fall_max":
        fr.edit_jsonl(d / "metrics.jsonl", lambda x: {**x, "auc_fall_max_epoch": 1}
                      if x["kind"] == "eval" and x["epoch"] == 60 else x)
    elif damage == "unlogged auc_fall":
        fr.edit_jsonl(d / "metrics.jsonl", lambda x: {k: v for k, v in x.items() if not k.startswith("auc_fall")}
                      if x["kind"] == "eval" and x["epoch"] == 3 else x)
    elif damage == "summary auc_fall_max":
        fr.edit_json(d / "summary.json", auc_fall_max_epoch=1)
    elif damage == "train records of an epoch":
        fr.edit_jsonl(d / "metrics.jsonl", lambda x: None if x["kind"] == "train" and x["epoch"] == 99 else x)
    elif damage == "E022's kept AUC":
        fr.edit_json(root / "runs" / fr.E022_RUNS[4] / "eval" / "val@ema1_best.json", auc=0.8919)
    elif damage == "E022's failures":
        fr.edit_jsonl(root / "runs" / fr.E022_RUNS[8] / "metrics.jsonl",
                      lambda x: {**x, "auc": x["auc"] + 0.03} if x["kind"] == "eval" and x["epoch"] == 33 else x)
    elif damage == "bed D's peak":
        fr.edit_jsonl(root / "runs" / fr.BED_D_RUNS[1] / "metrics.jsonl",
                      lambda x: {**x, "auc": 0.8925} if x["kind"] == "eval" and x["epoch"] == 32 else x)


@pytest.mark.parametrize("damage,message", [
    ("pending", "not every run has completed (i003-final/1732524321-s8 pending (no run directory))"),
    ("running", "not every run has completed (i003-final/1732524321-s8 running)"),
    ("no ema1_best file", "eval/val@ema1_best.json, eval/val@ema1_best_scores.npz missing (write it first"),
    ("readouts every 5", "not one 'eval' record for each epoch 1-120"),
    ("missing EMA readout", "no finite auc_ema1 and loss_ema1 at epochs [7]"),
    ("two runs of a seed", "E028 seed 8: 2 run directories, exactly one is required"),
    ("val.json at epoch 119", "eval/val.json is checkpoint 'final' at epoch 119"),
    ("kept BCE", "eval/val@ema1_best.json BCE"),
    ("no summary bn_reestimate", "summary.json ema.bn_reestimate is None"),
    ("kept file without bn_reestimate", "eval/val@ema1_best.json bn_reestimate is None"),
    ("other re-estimation seed", "eval/val@ema1_best.json bn_reestimate is {'rows': 262144, 'batch_size': 1024, "
                                 "'batches': 256, 'seed': 1}"),
    ("config without re-estimation", "config.yaml runtime.ema_bn_reestimate_rows is None, not 262144"),
    ("no BatchNorm", "config.yaml model.norm is 'none', not 'batch'"),
    ("seed in config", "config.yaml seed is 9, not 8"),
    ("logged auc_fall_max", "the logged issue metric at epoch 60"),
    ("unlogged auc_fall", "the logged issue metric at epoch 3"),
    ("summary auc_fall_max", "auc_fall_max in summary.json"),
    ("train records of an epoch", "no running training BCE record in epochs [100]"),
    ("E022's kept AUC", "E022 kept val AUC ('0.89190'"),
    ("E022's failures", "E022 failing seeds (7,) (record: (7, 8))"),
    ("bed D's peak", "bed D peak epoch (32, 30, 30) (record: (30, 30, 30))"),
])
def test_checks_stop_the_readout(tmp_path, capsys, damage, message):
    root = fr.fake_project(tmp_path, fr.KEEP)
    _damage(root, damage)
    assert fr.main(["--validation", "--no-checkpoints", "--root", str(root)]) == 2
    err = capsys.readouterr().err
    assert message in err and "ERROR" in err


def test_the_kept_file_within_1e5_is_accepted(tmp_path):
    root = fr.fake_project(tmp_path, fr.KEEP)
    p = root / "runs" / fr.RUNS[6] / "eval" / "val@ema1_best.json"
    rec = json.loads(p.read_text())
    p.write_text(json.dumps({**rec, "auc": rec["auc"] + 9e-6, "loss": rec["loss"] - 9e-6}))  # the MPS readout
    inp = fr.load_validation(root)
    assert inp["runs"][6]["kept"]["auc"] == rec["auc"] + 9e-6  # rules 2 and 3 read the file


def test_flags_that_leave_the_rules_unchanged(tmp_path, capsys):
    root = fr.fake_project(tmp_path, fr.KEEP, e029=fr.E029_HIGHER)
    fr.edit_config(root / "runs" / fr.RUNS[5] / "config.yaml", {"runtime.diagnostics": True})
    fr.edit_config(root / "runs" / fr.RUNS_E029[6] / "config.yaml", {"runtime.diagnostics": True})
    fr.edit_json(root / "runs" / fr.RUNS[4] / "eval" / "val@ema1.json", bn_reestimate=fr._ABSENT)
    (root / "runs" / fr.RUNS[8] / "eval" / "test.json").write_text("not json: --validation must not read it")
    assert fr.main(["--validation", "--no-checkpoints", "--root", str(root)]) == 0
    text = capsys.readouterr().out
    for needle in ("i003-final/1732524321-s5: step-level diagnostics on (runtime.diagnostics), registered for E028's "
                   "seed 7 only", "i003-final-wd4e-2/ece0601371-s6: step-level diagnostics on",
                   "i003-final/1732524321-s4: eval/val@ema1.json bn_reestimate is None",
                   "i003-final/1732524321-s8: test files exist already (test.json)"):
        assert needle in text, needle
    assert "RULE 1 -> SUPPORTED" in text and "E029 -> SUPPORTED" in text


def test_seed7_without_its_diagnostics_is_flagged_not_stopped(tmp_path, capsys):
    root = fr.fake_project(tmp_path, fr.KEEP, diagnostics=False)
    fr.edit_config(root / "runs" / fr.RUNS[7] / "config.yaml", {"runtime.diag_window_steps": 50})
    assert fr.main(["--validation", "--no-checkpoints", "--root", str(root)]) == 0
    text = capsys.readouterr().out
    assert "i003-final/1732524321-s7: no diagnostics.jsonl: seed 7's step-level record is not available" in text
    assert "i003-final/1732524321-s7: config.yaml has the step-level diagnostics" in text
    assert "E028 seed 7 (i003-final/1732524321-s7): not available (no diagnostics.jsonl)" in text
    assert "E022 seed 7 (E023's replay, i003-replay-final/e436bf34ef-s7): not available" in text


# ---------------------------------------------------------------- E029
def test_e029_states(tmp_path):
    root = fr.fake_project(tmp_path / "absent", fr.KEEP)
    assert fr.load_e029(root)["status"] == "absent"
    root = fr.fake_project(tmp_path / "pending", fr.KEEP, e029={**fr.E029_HIGHER, 7: {**fr.E029_HIGHER[7],
                                                                                    "state": "running"}})
    e = fr.load_e029(root)
    assert e["status"] == "pending" and "ece0601371-s7 running" in e["message"]
    root = fr.fake_project(tmp_path / "nv", fr.KEEP, e029={**fr.E029_HIGHER, 5: {**fr.E029_HIGHER[5],
                                                                               "state": "diverged"}})
    assert fr.load_e029(root)["status"] == "no verdict"
    root = fr.fake_project(tmp_path / "bad", fr.KEEP, e029=fr.E029_HIGHER)
    fr.edit_config(root / "runs" / fr.RUNS_E029[4] / "config.yaml", {"optim.weight_decay": 0.02})
    e = fr.load_e029(root)
    assert e["status"] == "inconsistent" and "optim.weight_decay is 0.02, not 0.04" in e["message"]
    inp = fr.load_validation(root)  # E029's files do not stop E028's readout
    assert fr.report_validation(inp, fr.validation_rules(inp), e).count("inconsistent") >= 1


@pytest.mark.parametrize("shift,fail,word,verdict", [
    (-0.0015, None, "lower", "refuted"),
    (+0.0015, {6: "fall"}, "4e-2 higher on validation", "inconclusive"),
    (+0.0015, {6: "fall", 7: "train"}, "4e-2 higher on validation", "refuted"),
    (0.0, None, "no difference detectable with five seeds", "inconclusive"),
])
def test_e029_rules(tmp_path, shift, fail, word, verdict):
    e029 = {s: {**v, "auc": v["auc"] + shift + (0.0002 * (i % 2) if shift == 0.0 else 0.0001 * (i % 2)),
                "fail": (fail or {}).get(s)} for i, (s, v) in enumerate(fr.KEEP.items())}
    if shift == 0.0:
        e029 = {s: {**v, "auc": v["auc"] - 0.0001 + 0.0002 * (i % 2) * (-1) ** (i // 2)} for i, (s, v) in
                enumerate(e029.items())}
    root = fr.fake_project(tmp_path, fr.KEEP, e029=e029)
    inp = fr.load_validation(root)
    res = fr.validation_rules(inp)
    r = fr.e029_rules(fr.load_e029(root), inp["runs"], res["checkpoint"])
    a = [inp["runs"][s]["kept"]["auc"] for s in fr.SEEDS]
    b = [fr.load_e029(root)["runs"][s]["kept"]["auc"] for s in fr.SEEDS]
    assert r["rule2"]["test"]["p"] == pytest.approx(stats.ttest_rel(b, a).pvalue, rel=1e-6)
    assert r["rule2"]["wording"] == word and r["verdict"] == verdict


def test_e029_kept_checkpoints_may_differ(tmp_path):
    # E029's rule 3 keeps its final weights while E028 keeps the EMA: rule 2 compares those two checkpoints
    e029 = {s: {**v, "gain": 0.0012} for s, v in fr.E029_HIGHER.items()}
    root = fr.fake_project(tmp_path, fr.KEEP, e029=e029)
    inp = fr.load_validation(root)
    res = fr.validation_rules(inp)
    r = fr.e029_rules(fr.load_e029(root), inp["runs"], res["checkpoint"])
    assert r["rule2"]["checkpoints"] == [fr.FINAL, fr.KEPT]
    e29 = fr.load_e029(root)["runs"]
    assert r["rule2"]["test"]["diffs"] == pytest.approx([e29[s]["final"]["auc"] - inp["runs"][s]["kept"]["auc"]
                                                         for s in fr.SEEDS])


# ---------------------------------------------------------------- seed 7's step-level record
def test_step_record_reads_the_range_per_step_with_rewinds(tmp_path):
    p = tmp_path / "diagnostics.jsonl"
    fr.fake_diagnostics(p, loss={388_835: 0.99, 388_836: 0.70, 392_600: 0.68, 392_601: 0.99},
                        rms={388_835: ("out.weight", 5.0), 392_600: ("blocks.4.linear.weight", 2.3)},
                        resume=(391_000, 391_250))
    r = fr.step_record(p)
    assert r["steps"] == r["expected"] == 3765 and (r["first_step"], r["last_step"]) == fr.STEP_RANGE
    assert r["loss_ge_068"] == 2 and r["first_loss_ge_068"] == 388_836  # 388,835 and 392,601 lie outside
    assert r["loss_max"] == 0.70 and r["loss_max_step"] == 388_836
    assert r["spike_steps"] == 1 and r["first_spike"] == 392_600  # 2.3 counts; the 5.0 at 388,835 lies outside
    assert r["rms_max"]["out.weight"] == [0.5, 388_836] and r["global_grad_norm_max"] == 2.0  # rewound 9.0 and 50.0
    assert len(r["probes"]) == 15 and max(max(x["dead"]) for x in r["probes"]) < 0.5
    assert fr.step_record(tmp_path / "missing.jsonl") is None


def test_step_record_reads_compact_json_like_the_training_code(tmp_path):
    src, p = tmp_path / "spaced.jsonl", tmp_path / "compact.jsonl"
    fr.fake_diagnostics(src, first=392_501, last=392_650, loss={392_590: 0.75})
    rows = [json.loads(x) for x in src.read_text().splitlines()]
    p.write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows))  # as higgs.diagnostics writes
    assert p.read_text().startswith('{"kind":"start"')
    a, b = fr.step_record(src), fr.step_record(p)
    assert a == {**b, "file": a["file"]} and b["steps"] == 100 and b["loss_ge_068"] == 1


# ---------------------------------------------------------------- the test readout
def test_test_mode_runs_without_torch_or_higgs_evaluate(tmp_path):
    root = fr.fake_project(tmp_path, fr.KEEP, test={"checkpoint": fr.KEPT, "aucs": ABOVE_E022})
    code = ("import importlib.util, sys\n"
            f"spec = importlib.util.spec_from_file_location('fr', {str(SCRIPT)!r})\n"
            "m = importlib.util.module_from_spec(spec)\n"
            "spec.loader.exec_module(m)\n"
            f"rc = m.main(['--root', {str(root)!r}])\n"
            "print('LOADED', sorted(k for k in sys.modules if k.split('.')[0] == 'torch' or k == 'higgs.evaluate'))\n"
            "sys.exit(rc)\n")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env(), cwd=tmp_path,
                         timeout=120)
    assert out.returncode == 0, out.stdout + out.stderr
    assert "LOADED []" in out.stdout
    assert 'TEST RULE -> "Above E022 on test"' in out.stdout
    assert 'WORDING (binding) -> "not distinguishable from 0.893"' in out.stdout
    assert "test-set accesses in the ledger: 19" in out.stdout and "FLAGS" not in out.stdout
    assert fr.DISCLOSE_CHECKPOINT[fr.KEPT] in out.stdout and fr.DISCLOSE_CHECKPOINT[fr.FINAL] not in out.stdout


@pytest.mark.parametrize("runs,chosen", [("KEEP", "ema1_best"), ("KEEP_FINAL", "final")])
def test_test_mode_refuses_the_other_checkpoint(tmp_path, capsys, runs, chosen):
    root = fr.fake_project(tmp_path, getattr(fr, runs), test={"checkpoint": chosen, "aucs": ABOVE_E022})
    assert fr.main(["--root", str(root), "--json", str(tmp_path / "test.json")]) == 0
    text = capsys.readouterr().out
    saved = json.loads((tmp_path / "test.json").read_text())
    assert saved["readout"]["checkpoint"] == chosen and saved["reason"] == fr.REASONS[chosen]
    epochs = [p["epoch"] for p in saved["readout"]["per_seed"]]
    assert epochs == ([120] * 5 if chosen == fr.FINAL else [fr.KEEP[s]["ema_peak"] for s in fr.SEEDS])
    assert f"E028 registered test readout (checkpoint {chosen}" in text
    other = "test.json" if chosen == fr.KEPT else "test@ema1_best.json"
    (root / "runs" / fr.RUNS[7] / "eval" / other).write_text("{}")
    assert fr.main(["--root", str(root)]) == 2
    assert "test files of the checkpoint rule 3 did not choose" in capsys.readouterr().err


def test_test_mode_waits_for_the_registered_evaluation(tmp_path, capsys):
    root = fr.fake_project(tmp_path, fr.KEEP)
    assert fr.main(["--root", str(root)]) == 2
    assert "must come first" in capsys.readouterr().err


@pytest.mark.parametrize("aucs,rule,binding", [
    (ABOVE_E022, "Above E022 on test", "not distinguishable from 0.893"),
    ([0.8890, 0.8900, 0.8905, 0.8862, 0.8895], "below E022", "below 0.893"),
    ([0.8925, 0.8920, 0.8940, 0.8890, 0.8915], "no difference detectable with five seeds",
     "not distinguishable from 0.893"),
])
def test_the_test_rule_is_the_paired_t_by_seed_against_e022(tmp_path, aucs, rule, binding):
    root = fr.fake_project(tmp_path, fr.KEEP, test={"checkpoint": fr.KEPT, "aucs": aucs})
    inp, res, test, info = fr.load_test(root)
    r = fr.test_readout(inp, res, test, info)
    mine = [p["test_auc"] for p in r["per_seed"]]
    e022 = [json.loads((root / "runs" / fr.E022_RUNS[s] / "eval" / "test@ema1_best.json").read_text())["auc"]
            for s in fr.SEEDS]
    sp = stats.ttest_rel(mine, e022)
    assert r["vs_e022"]["p"] == pytest.approx(sp.pvalue, rel=1e-9) and r["vs_e022"]["diff"] == pytest.approx(
        np.mean(np.subtract(mine, e022)))
    assert r["test_rule"] == rule and r["binding"] == binding and r["objective2"].startswith("not claimed")


def test_paired_delong_against_e022_on_the_same_rows(tmp_path):
    from labmind.stats import delong_test

    root = fr.fake_project(tmp_path, fr.KEEP, test={"checkpoint": fr.KEPT, "aucs": ABOVE_E022})
    _, _, _, info = fr.load_test(root)
    for s in fr.SEEDS:
        with np.load(root / "runs" / fr.E022_RUNS[s] / "eval" / "test@ema1_best_scores.npz") as a, \
                np.load(root / "runs" / fr.RUNS[s] / "eval" / "test@ema1_best_scores.npz") as b:
            want = delong_test(a["y"], a["score"], b["score"])
        got = info["delong"][s]
        assert got["diff"] == pytest.approx(want["diff"]) and got["p"] == pytest.approx(want["p"])
        assert got["diff"] > 0 and got["ci95"][0] < got["diff"] < got["ci95"][1]
    # labels that differ: flagged, not computed
    p = root / "runs" / fr.E022_RUNS[7] / "eval" / "test@ema1_best_scores.npz"
    with np.load(p) as z:
        y, sc = z["y"], z["score"]
    np.savez_compressed(p.with_suffix(""), y=y[::-1].copy(), score=sc)
    _, _, _, info = fr.load_test(root)
    assert info["delong"][7] is None and info["delong"][6] is not None
    assert any("seed 7: the labels of E022's and E028's test scores differ" in x for x in info["flags"])


@pytest.mark.parametrize("e004,total,objective2", [
    (None, 19, "the claim waits for E004's registered evaluation"),
    ("before", 24, "above 0.893 and above E004's test AUCs"),
    ("after", 24, "above 0.893 and above E004's test AUCs"),
])
def test_ledger_totals_and_objective_2(tmp_path, e004, total, objective2):
    root = fr.fake_project(tmp_path, fr.KEEP, test={"checkpoint": fr.KEPT, "aucs": HIGH}, e004=e004)
    inp, res, test, info = fr.load_test(root)
    r = fr.test_readout(inp, res, test, info)
    assert info["flags"] == [] and info["ledger_test_accesses"] == info["expected_accesses"] == total
    assert r["binding"] == "above 0.893" and r["objective2"].startswith(objective2)
    assert "The claim needs the rigor review." in fr.report_test(inp, res, r, info)
    assert ("came after this one" in info["history"]) == (e004 == "after")
    assert info["history"].startswith(f"Test history, as the ledger records it: {19 if e004 == 'before' else 14} test "
                                      "accesses before this evaluation (E001 4: ")
    assert "; E022 5: i002-final/e436bf34ef-s4 (ema1_best)" in info["history"]


def test_a_test_file_in_an_e029_run_is_flagged_in_both_modes(tmp_path, capsys):
    root = fr.fake_project(tmp_path, fr.KEEP, e029=fr.E029_HIGHER, test={"checkpoint": fr.KEPT, "aucs": ABOVE_E022})
    (root / "runs" / fr.RUNS_E029[5] / "eval" / "test@ema1_best.json").write_text("not json: never read")
    needle = "i003-final-wd4e-2/ece0601371-s5: test@ema1_best.json: test files in an E029 run"
    assert fr.main(["--root", str(root)]) == 0
    assert needle in capsys.readouterr().out
    shutil.rmtree(root / "runs" / fr.EXPERIMENT)  # --validation needs no E028 test file: start again without them
    root = fr.fake_project(tmp_path / "v", fr.KEEP, e029=fr.E029_HIGHER)
    (root / "runs" / fr.RUNS_E029[5] / "eval" / "test@ema1_best.json").write_text("not json: never read")
    assert fr.main(["--validation", "--no-checkpoints", "--root", str(root)]) == 0
    assert needle in capsys.readouterr().out


def test_an_outside_access_and_a_test_file_without_bn_statistics_are_flagged(tmp_path):
    outside = [fr.ledger_entry("i003-wd2e-2-bn/92e932d6a4-s1", "final", "curious", 0.885),
               fr.ledger_entry(fr.E022_RUNS[4], "final", fr.E022_REASON, 0.887)]  # an E022 run at another checkpoint
    root = fr.fake_project(tmp_path, fr.KEEP, test={"checkpoint": fr.KEPT, "aucs": ABOVE_E022}, extra_before=outside)
    fr.edit_json(root / "runs" / fr.RUNS[6] / "eval" / "test@ema1_best.json", bn_reestimate=fr._ABSENT)
    _, _, _, info = fr.load_test(root)
    f = info["flags"]
    assert any("registered runs and these 5: i003-wd2e-2-bn/92e932d6a4-s1" in x for x in f)
    assert any("registered runs and these 5: i002-final/e436bf34ef-s4" in x and "checkpoint final" in x for x in f)
    assert any("21 test accesses, not the 19" in x for x in f)
    assert any("1732524321-s6: eval/test@ema1_best.json bn_reestimate is None" in x for x in f)
    assert "16 test accesses before this evaluation" in info["history"] and "other 1 (flagged)" in info["history"]


# ---------------------------------------------------------------- the checkpoint passes (CPU, synthetic rows)
def test_checkpoint_passes_on_real_size_batchnorm_networks(tmp_path, capsys, monkeypatch):
    from labmind.config import dump_yaml, load_config, load_yaml
    from labmind.metrics import roc_auc
    from higgs.diagnostics import preactivations
    from higgs.model import build_model

    root = fr.fake_project(tmp_path, fr.KEEP, e029=fr.E029_HIGHER)
    rng = np.random.default_rng(0)
    xv, xt = rng.normal(size=(600, 28)).astype(np.float32), rng.normal(size=(500, 28)).astype(np.float32)
    yv, yt = (rng.random(600) < 0.53).astype(np.float64), (rng.random(500) < 0.53).astype(np.float64)
    nets = {}

    def save(d: Path, stem: str, seed: int, bn: bool = True) -> None:
        torch.manual_seed(seed)
        m = build_model(28, load_yaml(d / "config.yaml")["model"])
        if bn:  # BatchNorm with stored statistics and some gains switched off, as after training
            for i, blk in enumerate(m.blocks):
                blk.norm.running_mean.normal_(0, 0.5)
                blk.norm.running_var.uniform_(0.5, 2.0)
                with torch.no_grad():
                    off = 64 * (i + 1)  # 12.5%, 25%, ... of each layer off, by gains of +1e-4 and -1e-4
                    blk.norm.weight[:off:2], blk.norm.weight[1:off:2] = 1e-4, -1e-4
                    blk.norm.weight[off:off + 32] = -0.5  # negative gains that are not off
                    blk.norm.bias[:10] = -20.0  # ten dead units per layer (with a gain of 1e-4 their input is -20)
        (d / "checkpoints").mkdir(exist_ok=True)
        payload = {"model": m.state_dict(), "epoch": 120}
        if stem == fr.KEPT:
            payload["bn_reestimate"] = dict(fr.BN_REESTIMATE)
        torch.save(payload, d / "checkpoints" / f"{stem}.pt")
        nets[d.name, stem] = m.eval()

    for i, s in enumerate(fr.SEEDS):
        for j, stem in enumerate(("last", fr.KEPT)):
            save(root / "runs" / fr.RUNS[s], stem, 100 * i + j)
    save(root / "runs" / fr.RUNS_E029[4], "last", 7)  # E029: one seed with its checkpoints, the others missing
    save(root / "runs" / fr.RUNS_E029[4], fr.KEPT, 8)
    e022 = root / "runs" / fr.E022_RUNS[4]  # E022 (no BatchNorm): one seed
    dump_yaml({**load_config(REPO / "configs" / "modern" / "i002_final.yaml"), "seed": 4}, e022 / "config.yaml")
    save(e022, "last", 9, bn=False)
    save(e022, fr.KEPT, 10, bn=False)
    screen = fr._screen_readout()
    monkeypatch.setattr(screen, "load_rows", lambda rows: (xv, yv) if isinstance(rows, tuple) else (xt, yt))
    monkeypatch.setattr(screen, "training_subset_rows", lambda: np.arange(500))
    inp = fr.load_validation(root)
    for s in fr.SEEDS:  # the files' val AUCs as the CPU computes them on these rows, so that no AUC flag is due
        for part, stem in (("final", "last"), ("kept", fr.KEPT)):
            with torch.no_grad():
                inp["runs"][s][part]["auc"] = roc_auc(yv, nets[f"{fr.HASH}-s{s}", stem](torch.from_numpy(xv))
                                                      .double().numpy())
    threads = torch.get_num_threads()
    passes = fr.checkpoint_passes(inp, fr.load_e029(root), threads=2)
    assert torch.get_num_threads() == threads  # restored
    assert not any("gives val AUC" in x for x in passes["flags"])
    for s in fr.SEEDS:
        for name, stem in ((fr.FINAL, "last"), (fr.KEPT, fr.KEPT)):
            p, m = passes["E028"][s][name], nets[f"{fr.HASH}-s{s}", stem]
            assert p["gap"] == pytest.approx(p["val_bce"] - p["train_bce"])
            assert p["val_bce_isotonic"] <= p["val_bce"] + 1e-12
            with torch.no_grad():
                z = m(torch.from_numpy(xv)).double().numpy()
                _, pre = preactivations(m, torch.from_numpy(xv), keep=True)
            assert p["val_bce"] == pytest.approx(float(np.mean(np.logaddexp(0, z) - yv * z)), rel=1e-6)
            assert p["dead"] == pytest.approx([float((q.amax(0) < -10).double().mean()) for q in pre])
            assert p["dead"] == pytest.approx([10 / 512] * 5)
            assert p["gain_off"] == pytest.approx([64 * (i + 1) / 512 for i in range(5)])
    assert passes["E029"][4][fr.FINAL]["gain_off"] == pytest.approx([64 * (i + 1) / 512 for i in range(5)])
    assert passes["E022"][4][fr.KEPT]["gain_off"] is None and len(passes["E022"][4][fr.KEPT]["dead"]) == 5
    assert any(f"{fr.RUNS_E029[5]}: checkpoints/last.pt missing" in x for x in passes["flags"])
    assert any(f"{fr.E022_RUNS[5]}: checkpoints/last.pt missing" in x for x in passes["flags"])
    # a kept checkpoint whose val AUC is not its file's, or without the re-estimation record, is flagged
    inp["runs"][6]["kept"]["auc"] += 2e-4
    torch.save({"model": nets[f"{fr.HASH}-s7", fr.KEPT].state_dict()},
               root / "runs" / fr.RUNS[7] / "checkpoints" / f"{fr.KEPT}.pt")
    passes = fr.checkpoint_passes(inp, None, threads=2)
    assert any(f"{fr.RUNS[6]}: checkpoints/ema1_best.pt gives val AUC" in x for x in passes["flags"])
    assert any(f"{fr.RUNS[7]}: checkpoints/ema1_best.pt bn_reestimate is None" in x for x in passes["flags"])
    text = fr.report_validation(inp, fr.validation_rules(inp), None, None, passes, None)
    assert "c. Checkpoint passes on the CPU" in text and "| 4 | final |" in text and "| E022 | 4 | ema1_best |" in text
    assert "| E028 | mean of 5 | final | 0.0195 |" in text and "| - | - | - | - | - |" in text
    assert fr.main(["--validation", "--root", str(root), "--threads", "2"]) == 0  # through the command line
    assert "d. Share of dead units per hidden layer" in capsys.readouterr().out


# ---------------------------------------------------------------- the registration
def test_the_records_register_what_the_readout_implements():
    reg = fr.registered_text()
    assert reg["disclose"] == [fr.norm(x) for x in fr.DISCLOSE]
    assert reg["reasons"] == {k: fr.norm(v) for k, v in fr.REASONS.items()}
    assert reg["command_runs"] == [f"i003-final/<hash>-s{s}" for s in fr.SEEDS]
    assert [p[:60] for p in fr.REGISTERED_PHRASES if fr.norm(p) not in reg["flat"]] == []
    flat29 = fr.norm((REPO / fr.RECORD_E029).read_text())
    assert [p[:60] for p in fr.REGISTERED_PHRASES_E029 if fr.norm(p) not in flat29] == []
    for chosen, reason in fr.REASONS.items():  # pasted into a shell inside double quotes
        assert not set(reason) & set('"$`\\!') and f'--reason "{reason}"' in fr.test_command(chosen)
        assert f"--checkpoint {chosen} " in fr.test_command(chosen)
    from labmind.config import config_hash, load_config

    assert config_hash(load_config(REPO / fr.CONFIG)) == fr.HASH
    assert config_hash(load_config(REPO / fr.CONFIG_E029)) == fr.HASH_E029
    assert config_hash(load_config(REPO / fr.CONFIG, fr.DIAG_OVERRIDES)) == fr.HASH  # runtime keys: same run id


def _queue(runs: list[dict]) -> str:
    import yaml

    return yaml.safe_dump({"name": "q013-i003-final", "runs": runs}, sort_keys=False)


def _entries() -> list[dict]:
    out = []
    for key in ("E028", "E029"):
        for s in fr.SEEDS:
            e = {"config": fr.CONFIGS[key], "seeds": [s], "note": f"{key} seed {s} (run id {fr.RUN_IDS[key][s]})",
                 "record": fr.RECORD_IDS[key]}
            if key == "E028" and s == 7:
                e["overrides"] = list(fr.DIAG_OVERRIDES)
            out.append(e)
    return out


@pytest.mark.parametrize("change,problem", [
    (None, None),
    ("no diagnostics on seed 7", "entry 3: config, seeds, overrides, record"),
    ("E029 first", "entry 0: config, seeds, overrides, record"),
    ("a note without the run id", "entry 9: the note does not name the run id"),
    ("an override that changes the run id", "entry 2: the configuration hashes to"),
    ("one entry missing", "9 entries, not 10"),
])
def test_queue_check(tmp_path, change, problem):
    shutil.copytree(REPO / "configs", tmp_path / "configs")
    entries = _entries()
    if change == "no diagnostics on seed 7":
        del entries[3]["overrides"]
    elif change == "E029 first":
        entries = entries[5:] + entries[:5]
    elif change == "a note without the run id":
        entries[9]["note"] = "E029 seed 8"
    elif change == "an override that changes the run id":
        entries[2]["overrides"] = ["optim.lr=0.002"]
    elif change == "one entry missing":
        entries = entries[:9]
    (tmp_path / "queue").mkdir()
    (tmp_path / fr.QUEUE).write_text(_queue(entries))
    got = fr.queue_check(tmp_path)
    assert (got == []) if problem is None else any(problem in x for x in got), got
    assert fr.queue_check(tmp_path / "nowhere") == [f"{fr.QUEUE} does not exist"]

"""analysis/i002_final_readout.py, the registered readout of I002's final model (E022, queue q011), on fake run
directories in tmp_path: its self-test in a fresh process, the bounds of rules 1-4 and the optimism fit, the
validation readout of both branches of rule 4 through the command line, the no-verdict case (exit 3) and the checks
that stop the readout (exit 2), the test readout without torch, its refusal of the other checkpoint's test file, the
ledger totals with and without E004's evaluation, and the checkpoint passes on real-size random networks with
synthetic rows. No real run directory, no HIGGS data and no test split are read."""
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
SCRIPT = REPO / "analysis" / "i002_final_readout.py"


def _load():
    spec = importlib.util.spec_from_file_location("i002_final_readout", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


fr = _load()
E011_BCE = [r[0] for r in fr.FAKE_COMPARATORS["E011"]]
E011_AUC = [r[1] for r in fr.FAKE_COMPARATORS["E011"]]
E014_BCE = [r[0] for r in fr.FAKE_COMPARATORS["E014"]]
E014_AUC = [r[1] for r in fr.FAKE_COMPARATORS["E014"]]
ABOVE_E003 = [0.8920, 0.8935, 0.8950, 0.8928, 0.8942]  # made-up test AUCs: above E003's DN, not distinguishable
HIGH = [0.8990, 0.8985, 0.9001, 0.8979, 0.8995]  # made-up test AUCs above 0.893 with p < 0.05


def env() -> dict:
    return {**os.environ, "PYTHONPATH": os.pathsep.join([str(REPO / "src"), os.environ.get("PYTHONPATH", "")]),
            "OMP_NUM_THREADS": "3"}


# ---------------------------------------------------------------- the self-test, in a fresh process
def test_selftest_passes_in_a_fresh_process():
    out = subprocess.run([sys.executable, str(SCRIPT), "--selftest"], capture_output=True, text=True, env=env(),
                         cwd=REPO, timeout=300)
    assert out.returncode == 0, out.stdout + out.stderr
    assert "selftest PASSED" in out.stdout and "[FAIL]" not in out.stdout and "[skip]" not in out.stdout
    for line in ("[ok] neither torch nor higgs.evaluate loaded",
                 "[ok] the 6 disclosures equal the record's 'Disclosed with the result'",
                 "[ok] the two test reasons (ema1_best, final) equal the record's commands",
                 "SYNTHETIC NUMBERS (selftest), NOT A RESULT: --validation, rule 4 keeps the EMA",
                 "SYNTHETIC NUMBERS (selftest), NOT A RESULT: --validation, rule 4 keeps the final weights",
                 "SYNTHETIC NUMBERS (selftest), NOT A RESULT: the test readout, checkpoint ema1_best",
                 "SYNTHETIC NUMBERS (selftest), NOT A RESULT: the test readout, checkpoint final"):
        assert line in out.stdout, line


# ---------------------------------------------------------------- the rules (pure functions)
def test_rule1_against_e011():
    rm, rs = np.mean(E011_BCE), np.std(E011_BCE, ddof=1)
    threshold, lowest = rm - 2 * rs, min(E011_BCE)
    floor = np.mean(E011_AUC) - np.std(E011_AUC, ddof=1)
    assert (round(threshold, 5), round(lowest, 5), round(floor, 5)) == (0.44739, 0.45469, 0.871)
    good_auc = [0.888] * 5
    assert fr.rule1([threshold - 1e-6] * 5, good_auc, E011_BCE, E011_AUC)["verdict"] == "supported"
    assert fr.rule1([threshold + 1e-6] * 5, good_auc, E011_BCE, E011_AUC)["verdict"] == "inconclusive"
    one_at_lowest = [0.42] * 4 + [lowest]  # "each seed lies below E011's lowest": a seed at the lowest is not below
    r = fr.rule1(one_at_lowest, good_auc, E011_BCE, E011_AUC)
    assert r["verdict"] == "inconclusive" and not r["conditions"]["every seed below E011's lowest"]
    r = fr.rule1([0.42] * 5, [floor - 1e-6] * 5, E011_BCE, E011_AUC)  # "no lower than" the floor
    assert r["verdict"] == "inconclusive" and not r["conditions"]["mean val AUC no lower than E011's mean - SD"]
    assert fr.rule1([0.42] * 5, [floor + 1e-9] * 5, E011_BCE, E011_AUC)["verdict"] == "supported"
    assert fr.rule1([rm - 1e-6] * 5, good_auc, E011_BCE, E011_AUC)["verdict"] == "inconclusive"  # below the mean
    assert fr.rule1([rm] * 5, good_auc, E011_BCE, E011_AUC)["verdict"] == "refuted"  # "not below 0.46016"
    with pytest.raises(ValueError):
        fr.rule1([0.42] * 4, [0.888] * 4, E011_BCE, E011_AUC)  # five seeds or nothing


@pytest.mark.parametrize("bce,verdict", [
    ([0.4210, 0.4180, 0.4230, 0.4195, 0.4205], "120 epochs confirmed"),
    ([0.4300, 0.4310, 0.4295, 0.4305, 0.4302], "reversed"),
    ([0.4240, 0.4290, 0.4215, 0.4280, 0.4250], "not detectable with these seeds"),
])
def test_rule2_is_welch_two_sided_against_e014(bce, verdict):
    r = fr.rule2(bce, [0.889] * 4 + [0.8895], E014_BCE, E014_AUC)
    sp = stats.ttest_ind(bce, E014_BCE, equal_var=False)
    ci = sp.confidence_interval(0.95)
    assert r["verdict"] == verdict
    assert r["bce"]["p"] == pytest.approx(sp.pvalue, abs=1e-12) and r["bce"]["df"] == pytest.approx(sp.df)
    assert r["bce"]["ci95"] == pytest.approx([ci.low, ci.high], abs=1e-12)
    assert r["auc"]["diff"] == pytest.approx(np.mean([0.889] * 4 + [0.8895]) - np.mean(E014_AUC))


def test_rule3_bounds_on_the_ema():
    z = [0.0] * 5
    assert fr.decline_rule([0.002] * 5, z, z, [0.0005] * 5)["verdict"] == "removal"  # "within" includes the bound
    assert fr.decline_rule([0.0021] + [0.0] * 4, z, z, z)["verdict"] == "inconclusive"  # one seed out, mean small
    assert fr.decline_rule(z, z, [0.0] * 4 + [-0.0006], z)["verdict"] == "inconclusive"
    assert fr.decline_rule([0.005] * 5, z, z, z)["verdict"] == "inconclusive"  # "exceeds" excludes the bound
    assert fr.decline_rule([0.0051] * 5, z, z, z)["verdict"] == "delay"
    assert fr.decline_rule(z, z, z, [0.001] * 5)["verdict"] == "inconclusive"
    r = fr.decline_rule(z, z, z, [0.0011] * 5)
    assert r["verdict"] == "delay" and r["conditions"]["mean AUC difference > 0.001"]


def test_rule4_bounds_and_the_i002_status():
    z = [0.0] * 5
    assert fr.rule4([0.001] * 5, z)["choice"] == fr.FINAL  # every seed >= 0.001, but the mean is not > 0.002
    assert fr.rule4([0.002] * 5, z)["choice"] == fr.FINAL  # "more than 0.002" excludes 0.002
    assert fr.rule4([0.0021] * 5, z)["choice"] == fr.KEPT
    assert fr.rule4([0.001] + [0.003] * 4, z)["choice"] == fr.KEPT  # "at least 0.001" includes 0.001
    r = fr.rule4([0.0009] + [0.005] * 4, z)
    assert r["choice"] == fr.FINAL and not r["conditions"]["every seed >= 0.001"] and r["conditions"]["mean > 0.002"]
    assert fr.rule4([0.8945, 0.8950, 0.8960, 0.8940, 0.8955], [0.8905, 0.8912, 0.8920, 0.8900, 0.8915])["choice"] == \
        fr.KEPT  # gains 0.0038-0.0040
    assert [fr.i002_status(a, b) for a, b in (("supported", "removal"), ("supported", "delay"),
                                              ("supported", "inconclusive"), ("inconclusive", "removal"),
                                              ("refuted", "delay"))] == \
        ["resolved", "mitigated", "mitigated", "still investigating", "still investigating"]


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
    assert o["fit_max_epoch"] == pytest.approx(grid[fit.argmax()], abs=0.011)
    assert o["optimism"] == pytest.approx(auc.max() - fit.max(), abs=1e-9)
    sparse = [e for e in epochs if e % 5 == 0 or e in (86, 87, 88)]  # E019's 63-74 readouts: only those in 61-120
    o2 = fr.optimism(sparse, auc[np.array(sparse) - 1])
    assert o2["points"] == sum(61 <= e <= 120 for e in sparse)


# ---------------------------------------------------------------- the validation readout through the command line
@pytest.mark.parametrize("runs,chosen", [("KEEP", "ema1_best"), ("KEEP_FINAL", "final")])
def test_validation_cli_both_branches(tmp_path, capsys, runs, chosen):
    root = fr.fake_project(tmp_path, getattr(fr, runs))
    out = tmp_path / "validation.json"
    assert fr.main(["--validation", "--no-checkpoints", "--root", str(root), "--json", str(out)]) == 0
    text = capsys.readouterr().out
    assert "RULE 1 -> SUPPORTED" in text and 'RULE 2 -> "120 epochs confirmed"' in text and "RULE 3 -> DELAY" in text
    assert ("RULE 4 -> the kept EMA (checkpoint ema1_best)" if chosen == fr.KEPT else
            "RULE 4 -> the final weights (checkpoint final)") in text
    assert "I002 -> MITIGATED" in text and fr.test_command(chosen) in text
    assert fr.DISCLOSE_CHECKPOINT[chosen] in text and all(x in text for x in fr.DISCLOSE_OTHER)
    other = fr.FINAL if chosen == fr.KEPT else fr.KEPT
    assert fr.DISCLOSE_CHECKPOINT[other] not in text and fr.REASONS[other] not in text
    saved = json.loads(out.read_text())
    assert saved["mode"] == "validation" and saved["rules"]["rule4"]["choice"] == chosen
    assert saved["checkpoint_passes"] is None and saved["rules"]["i002"] == "mitigated"


def test_the_live_weights_rule_is_secondary(tmp_path):
    # the live weights decline (E019's rule finds delay) while the EMA does not: rule 3, on the EMA, decides
    runs = {s: {**v, "ema_d_auc": 0.0002, "ema_d_bce": 0.0010, "live_d_auc": 0.0030, "live_d_bce": 0.0080}
            for s, v in fr.KEEP.items()}
    res = fr.validation_rules(fr.load_validation(fr.fake_project(tmp_path, runs)))
    assert (res["rule3"]["verdict"], res["live_rule"]["verdict"], res["i002"]) == ("removal", "delay", "resolved")


def test_no_verdict_exits_3_in_both_modes(tmp_path, capsys):
    root = fr.fake_project(tmp_path / "a", {**fr.KEEP, 5: {**fr.KEEP[5], "state": "failed"}})
    assert fr.main(["--validation", "--no-checkpoints", "--root", str(root)]) == 3
    assert "NO VERDICT (E022, No verdict): run i002-final/e436bf34ef-s5 failed" in capsys.readouterr().out
    assert fr.main(["--root", str(root)]) == 3
    root = fr.fake_project(tmp_path / "b", {**fr.KEEP, 8: {**fr.KEEP[8], "constant": "kept"}})
    assert fr.main(["--validation", "--no-checkpoints", "--root", str(root)]) == 3
    assert "the kept EMA gives one score for every validation row" in capsys.readouterr().out
    # a no-verdict outcome registers no test evaluation: test files found anyway are flagged
    (root / "runs" / fr.RUNS[4] / "eval" / "test@ema1_best.json").write_text("{}")
    assert fr.main(["--root", str(root)]) == 3
    assert "FLAG: test files exist although no test evaluation is registered" in capsys.readouterr().out
    # val AUC 0.5000 at four decimals counts too, whatever the number of distinct scores
    root = fr.fake_project(tmp_path / "c", {**fr.KEEP, 4: {**fr.KEEP[4], "auc": 0.49996, "gain": 0.0011}})
    assert fr.main(["--validation", "--no-checkpoints", "--root", str(root)]) == 3
    text = capsys.readouterr().out
    assert "e436bf34ef-s4: the final weights' val AUC is 0.499960, 0.5000 at four decimals" in text
    assert "kept EMA" not in text  # 0.50106: not 0.5000


@pytest.mark.parametrize("damage,message", [
    ("pending", "not every run has completed (i002-final/e436bf34ef-s8 pending (no run directory))"),
    ("running", "not every run has completed (i002-final/e436bf34ef-s8 running)"),
    ("no ema1_best file", "eval/val@ema1_best.json, eval/val@ema1_best_scores.npz missing (write it first"),
    ("readouts every 5", "not one 'eval' record for each epoch 1-120"),
    ("missing EMA readout", "no finite auc_ema1 and loss_ema1 at epochs [7]"),
    ("two runs of a seed", "seed 8: 2 run directories, exactly one is required"),
    ("val.json at epoch 119", "eval/val.json is checkpoint 'final' at epoch 119"),
    ("kept BCE", "eval/val@ema1_best.json BCE"),
])
def test_checks_stop_the_readout(tmp_path, capsys, damage, message):
    root = fr.fake_project(tmp_path, fr.KEEP)
    d = root / "runs" / fr.RUNS[8]
    if damage == "pending":
        shutil.rmtree(d)
    elif damage == "running":
        (d / "status.json").write_text(json.dumps({"state": "running"}))
    elif damage == "no ema1_best file":
        for name in ("val@ema1_best.json", "val@ema1_best_scores.npz"):
            (d / "eval" / name).unlink()
    elif damage == "readouts every 5":
        lines = [json.loads(x) for x in (d / "metrics.jsonl").read_text().splitlines()]
        keep = [x for x in lines if x["kind"] != "eval" or x["epoch"] % 5 == 0 or x["epoch"] == 1]
        (d / "metrics.jsonl").write_text("".join(json.dumps(x) + "\n" for x in keep))
    elif damage == "missing EMA readout":
        lines = [json.loads(x) for x in (d / "metrics.jsonl").read_text().splitlines()]
        for x in lines:
            if x["kind"] == "eval" and x["epoch"] == 7:
                del x["auc_ema1"], x["loss_ema1"]
        (d / "metrics.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    elif damage == "two runs of a seed":
        shutil.copytree(d, d.with_name("0123456789-s8"))
    elif damage == "val.json at epoch 119":
        p = d / "eval" / "val.json"
        p.write_text(json.dumps({**json.loads(p.read_text()), "epoch": 119}))
    elif damage == "kept BCE":
        p = d / "eval" / "val@ema1_best.json"
        rec = json.loads(p.read_text())
        p.write_text(json.dumps({**rec, "loss": rec["loss"] + 2e-5}))
    assert fr.main(["--validation", "--no-checkpoints", "--root", str(root)]) == 2
    err = capsys.readouterr().err
    assert message in err and "ERROR" in err


def test_the_kept_file_within_1e5_is_accepted(tmp_path):
    root = fr.fake_project(tmp_path, fr.KEEP)
    p = root / "runs" / fr.RUNS[6] / "eval" / "val@ema1_best.json"
    rec = json.loads(p.read_text())
    p.write_text(json.dumps({**rec, "auc": rec["auc"] + 9e-6, "loss": rec["loss"] - 9e-6}))  # the MPS readout
    inp = fr.load_validation(root)
    assert inp["runs"][6]["kept"]["auc"] == rec["auc"] + 9e-6  # rule 4 reads the file


# ---------------------------------------------------------------- the test readout
def test_test_mode_runs_without_torch_or_higgs_evaluate(tmp_path):
    root = fr.fake_project(tmp_path, fr.KEEP, test={"checkpoint": fr.KEPT, "aucs": ABOVE_E003})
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
    assert 'TEST RULE -> "Above E003\'s DN on test"' in out.stdout
    assert 'WORDING (binding) -> "not distinguishable from 0.893"' in out.stdout
    assert "test-set accesses in the ledger: 14" in out.stdout and "FLAGS" not in out.stdout
    assert fr.DISCLOSE_CHECKPOINT[fr.KEPT] in out.stdout and fr.DISCLOSE_CHECKPOINT[fr.FINAL] not in out.stdout


@pytest.mark.parametrize("runs,chosen", [("KEEP", "ema1_best"), ("KEEP_FINAL", "final")])
def test_test_mode_refuses_the_other_checkpoint(tmp_path, capsys, runs, chosen):
    root = fr.fake_project(tmp_path, getattr(fr, runs), test={"checkpoint": chosen, "aucs": ABOVE_E003})
    assert fr.main(["--root", str(root), "--json", str(tmp_path / "test.json")]) == 0
    text = capsys.readouterr().out
    saved = json.loads((tmp_path / "test.json").read_text())
    assert saved["readout"]["checkpoint"] == chosen and saved["reason"] == fr.REASONS[chosen]
    epochs = [p["epoch"] for p in saved["readout"]["per_seed"]]
    assert epochs == ([120] * 5 if chosen == fr.FINAL else [fr.KEEP[s]["ema_peak"] for s in fr.SEEDS])
    assert f"E022 registered test readout (checkpoint {chosen}" in text
    other = "test.json" if chosen == fr.KEPT else "test@ema1_best.json"
    (root / "runs" / fr.RUNS[7] / "eval" / other).write_text("{}")
    assert fr.main(["--root", str(root)]) == 2
    assert "test files of the checkpoint rule 4 did not choose" in capsys.readouterr().err


def test_test_mode_waits_for_the_registered_evaluation(tmp_path, capsys):
    root = fr.fake_project(tmp_path, fr.KEEP)
    assert fr.main(["--root", str(root)]) == 2
    assert "must come first" in capsys.readouterr().err


@pytest.mark.parametrize("e004,total,objective2", [
    (None, 14, "the claim waits for E004's registered evaluation"),
    ("before", 19, "above 0.893 and above E004's test AUCs"),
    ("after", 19, "above 0.893 and above E004's test AUCs"),
])
def test_ledger_totals_and_objective_2(tmp_path, e004, total, objective2):
    root = fr.fake_project(tmp_path, fr.KEEP, test={"checkpoint": fr.KEPT, "aucs": HIGH}, e004=e004)
    inp, res, test, info = fr.load_test(root)
    r = fr.test_readout(inp, res, test, info)
    assert info["flags"] == [] and info["ledger_test_accesses"] == info["expected_accesses"] == total
    assert r["binding"] == "above 0.893" and r["objective2"].startswith(objective2)
    assert "The claim needs the rigor review." in fr.report_test(inp, res, r, info)
    assert ("came after this one" in info["history"]) == (e004 == "after")
    assert info["history"].startswith(f"Test history, as the ledger records it: {14 if e004 == 'before' else 9} test "
                                      "accesses before this evaluation (E001 4: ")


def test_a_ledger_of_14_with_e004s_files_but_not_its_entries_is_flagged(tmp_path):
    root = fr.fake_project(tmp_path, fr.KEEP, test={"checkpoint": fr.KEPT, "aucs": ABOVE_E003})
    for rid in fr.E004_RUNS.values():  # E004's test files without its ledger entries
        fr._write(root / "runs" / rid / "eval" / "test.json", {"auc": 0.889, "checkpoint": "final", "split": "test"})
    _, _, _, info = fr.load_test(root)
    assert any("E004's registered evaluation is incomplete" in x for x in info["flags"])
    assert info["expected_accesses"] == 14


def test_an_outside_access_is_flagged(tmp_path):
    outside = [fr.ledger_entry("i002-wd2e-2/87a97516e5-s1", "final", "curious", 0.885)]
    root = fr.fake_project(tmp_path, fr.KEEP, test={"checkpoint": fr.KEPT, "aucs": ABOVE_E003}, extra_before=outside)
    _, _, _, info = fr.load_test(root)
    assert any("outside E001's 4, E003's 5, E004's 5 registered runs and these 5: i002-wd2e-2/87a97516e5-s1" in x
               for x in info["flags"])
    assert any("15 test accesses, not the 14" in x for x in info["flags"])
    assert "10 test accesses before this evaluation" in info["history"] and "other 1 (flagged)" in info["history"]


# ---------------------------------------------------------------- the checkpoint passes (CPU, synthetic rows)
def test_checkpoint_passes_on_real_size_networks(tmp_path, capsys, monkeypatch):
    from labmind.config import load_yaml
    from higgs.model import build_model

    root = fr.fake_project(tmp_path, fr.KEEP)
    nets = {}
    for i, s in enumerate(fr.SEEDS):  # a different random 5x512 network for each run and checkpoint
        d = root / "runs" / fr.RUNS[s]
        (d / "checkpoints").mkdir()
        for j, stem in enumerate(("last", "ema1_best")):
            torch.manual_seed(100 * i + j)
            m = build_model(28, load_yaml(d / "config.yaml")["model"])
            nets[s, stem] = m
            torch.save({"model": m.state_dict(), "epoch": 120 if stem == "last" else fr.KEEP[s]["ema_peak"]},
                       d / "checkpoints" / f"{stem}.pt")
    rng = np.random.default_rng(0)
    xv, xt = rng.normal(size=(600, 28)).astype(np.float32), rng.normal(size=(500, 28)).astype(np.float32)
    yv, yt = (rng.random(600) < 0.53).astype(np.float64), (rng.random(500) < 0.53).astype(np.float64)
    screen = fr._screen_readout()
    monkeypatch.setattr(screen, "load_rows", lambda rows: (xv, yv) if isinstance(rows, tuple) else (xt, yt))
    monkeypatch.setattr(screen, "training_subset_rows", lambda: np.arange(500))
    threads = torch.get_num_threads()
    passes = fr.checkpoint_passes(fr.load_validation(root), threads=2)
    assert torch.get_num_threads() == threads  # restored
    for s in fr.SEEDS:
        for name, stem in ((fr.FINAL, "last"), (fr.KEPT, "ema1_best")):
            p = passes[s][name]
            assert p["gap"] == pytest.approx(p["val_bce"] - p["train_bce"])
            assert p["auc_gap"] == pytest.approx(p["train_auc"] - p["val_auc"])
            assert p["val_bce_isotonic"] <= p["val_bce"] + 1e-12
            m = nets[s, stem].eval()
            with torch.no_grad():
                z = m(torch.from_numpy(xv)).double().numpy()
            assert p["val_bce"] == pytest.approx(float(np.mean(np.logaddexp(0, z) - yv * z)), rel=1e-6)
        assert passes[s][fr.FINAL]["val_bce"] != passes[s][fr.KEPT]["val_bce"]  # two checkpoints, two networks
    assert fr.main(["--validation", "--root", str(root), "--threads", "2"]) == 0
    text = capsys.readouterr().out
    assert "b. Checkpoint passes on the CPU" in text and "| 4 | final |" in text and "| 8 | ema1_best |" in text


# ---------------------------------------------------------------- the registration
def test_the_record_registers_what_the_readout_implements():
    reg = fr.registered_text()
    assert reg["disclose"] == [fr.norm(x) for x in fr.DISCLOSE]
    assert reg["reasons"] == {k: fr.norm(v) for k, v in fr.REASONS.items()}
    assert reg["command_runs"] == [fr.RUNS[s] for s in fr.SEEDS]
    assert [p[:60] for p in fr.REGISTERED_PHRASES if fr.norm(p) not in reg["flat"]] == []
    for chosen, reason in fr.REASONS.items():  # pasted into a shell inside double quotes
        assert not set(reason) & set('"$`\\!') and f'--reason "{reason}"' in fr.test_command(chosen)
        assert f"--checkpoint {chosen} " in fr.test_command(chosen)

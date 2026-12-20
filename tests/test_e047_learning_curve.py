"""analysis/e047_learning_curve.py, E047's readout (rule amended 2026-12-19): its self-test in a fresh process (the
guard, rules 4-6 at their bounds, the fits on exact curves, synthetic curves through rule 3's bootstrap with the
verdict each must give, among them a clear floor, a pure power law without a floor and noisy points, and real mode on
fake run folders with its refusals, rule 1's flag and rerun, and an audit that no file whose name contains 'test' is
opened); the script's run ids against the configs and queue q019; real mode's refusal, with every readout command, while
inputs are missing. No real run directory, no HIGGS data and no test split are read."""
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

from labmind.config import config_hash, load_config, load_yaml

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "analysis" / "e047_learning_curve.py"
QUEUE = REPO / "queue" / "q019-e047-learning-curve.yaml"
N_CHECKS = 54  # the self-test's checks; a change to the self-test changes this number
ENV = {**os.environ, "OMP_NUM_THREADS": "3", "MKL_NUM_THREADS": "3",
       "PYTHONPATH": os.pathsep.join([str(REPO / "src"), os.environ.get("PYTHONPATH", "")])}


def _load():
    spec = importlib.util.spec_from_file_location("e047_learning_curve", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


lc = _load()


def test_selftest_passes_in_a_fresh_process():
    out = subprocess.run([sys.executable, str(SCRIPT), "--selftest"], capture_output=True, text=True, env=ENV,
                         cwd=REPO, timeout=600)
    assert out.returncode == 0, out.stdout[-3000:] + out.stderr[-3000:]
    assert f"selftest PASSED ({N_CHECKS} checks)" in out.stdout and "[FAIL]" not in out.stdout
    assert out.stdout.count("[ok]") == N_CHECKS
    assert out.stdout.startswith("SYNTHETIC NUMBERS (selftest), NOT A RESULT")
    for verdict_check in ("clear floor at AUC 0.905, seed SD 2e-4: data-saturated",
                          "pure power law 0.1 x^-0.1, no floor, seed SD 3e-4: not identified",
                          "pure power law, noisy points (seed SD 2e-3): not identified",
                          "floor at AUC 0.97, above 0.95: as measured",
                          "floor at AUC 0.92 but a gain of 0.008: as measured",
                          "clear floor, the transformer's four sizes: data-saturated",
                          "no file whose name contains 'test' was opened"):
        assert f"[ok] {verdict_check}" in out.stdout, verdict_check


def test_the_scripts_runs_are_the_configs_and_queue_q019s():
    queued = {(e["config"], e["seeds"][0]) for e in load_yaml(QUEUE)["runs"]}
    mine = set()
    for arm, spec in lc.ARMS.items():
        for n, runs in lc.arm_runs(arm).items():
            for r in runs:
                if n == lc.FULL:  # the 10M point: E035's runs (both MLP arms) and q018's E034 runs
                    want = ({"i006-control/92e932d6a4"} if arm != "objformer" else {"e034-objformer/b3446b2f12"})
                    assert f"{r.experiment}/{r.hash}" in want and r.seed in (1, 2, 3)
                    assert r.weight_decay == 0.02 and r.train_limit is None
                    continue
                rel = f"configs/modern/e047_curve_{arm.replace('-', '_')}_{n}.yaml"
                c = load_config(REPO / rel, [])
                assert (c["experiment"]["name"], config_hash(c)) == (r.experiment, r.hash), rel
                assert c["optim"]["weight_decay"] == r.weight_decay == lc.decay(arm, n), rel
                assert (c["data"]["train_limit"], c["train"]["max_epochs"]) == (r.train_limit, r.max_epochs) == (n, 40)
                mine.add((rel, r.seed))
    assert mine == queued and len(mine) == 15


def test_real_mode_refuses_and_prints_every_readout_command_while_inputs_are_missing(tmp_path):
    # an empty runs folder: nothing is read, exit 2, and the readout command names all 21 runs
    out = subprocess.run([sys.executable, str(SCRIPT), "--runs", str(tmp_path)], capture_output=True, text=True,
                         env=ENV, cwd=REPO, timeout=300)
    assert out.returncode == 2, out.stdout + out.stderr
    _, specs = lc.plan({})
    ids = [r.run_id for r in specs]
    assert len(ids) == len(set(ids)) == 21
    assert lc.EVAL.format(ids=" ".join(ids)) in out.stdout
    assert "--split val --checkpoint ema1_best --device cpu" in out.stdout and "refuses to run" in out.stdout


@pytest.mark.parametrize("name,refused", [("val@ema1_best_scores.npz", False), ("summary.json", False),
                                          ("test.json", True), ("val@ema1_best_test_scores.npz", True),
                                          ("twins-test.npz", True), ("latest_test.yaml", True)])
def test_the_guard_refuses_every_file_whose_name_contains_test(name, refused):
    if refused:
        with pytest.raises(SystemExit, match="validation only"):
            lc._guard(Path("runs/x") / name)
    else:
        assert lc._guard(Path("runs/x") / name) == Path("runs/x") / name


def test_the_command_line_refuses_a_foreign_rerun_and_a_json_under_runs(tmp_path):
    with pytest.raises(SystemExit, match="not one of E047's runs"):
        lc.main(["--runs", str(tmp_path), "--rerun", "other/0123456789-s1=other/abcdef0123-s1"])
    with pytest.raises(SystemExit, match="not under runs/"):
        lc.main(["--runs", str(tmp_path), "--json", str(REPO / "runs" / "e047.json")])

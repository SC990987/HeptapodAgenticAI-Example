"""analysis/i006_screen_readout.py, the registered readout of I006's screen (E035-E039, queue q014), on fake run
directories: its self-test in a fresh process (six scenarios that take every verdict of the rule and of the control's
rule, and the checks that stop the readout), and its pure rules at their bounds, on exact binary fractions: the
control's four SDs and epoch 38, the arms' 2 x s and 1 x s', the drop difference at zero, the order of the verdicts.
No real run directory, no HIGGS data and no test split are read."""
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "analysis" / "i006_screen_readout.py"


def _load():
    spec = importlib.util.spec_from_file_location("i006_screen_readout", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


sr = _load()


def test_selftest_passes_in_a_fresh_process():
    env = {**os.environ, "OMP_NUM_THREADS": "3",
           "PYTHONPATH": os.pathsep.join([str(REPO / "src"), os.environ.get("PYTHONPATH", "")])}
    out = subprocess.run([sys.executable, str(SCRIPT), "--selftest"], capture_output=True, text=True, env=env,
                         cwd=REPO, timeout=600)
    assert out.returncode == 0, out.stdout[-3000:] + out.stderr[-3000:]
    assert "selftest PASSED" in out.stdout and "[FAIL]" not in out.stdout
    assert out.stdout.count("[ok]") == 39
    assert "SYNTHETIC NUMBERS (selftest), NOT A RESULT" in out.stdout


def stats(drop, drop_sd, kept=0.75, kept_sd=0.0625, peaks=(30, 30, 30)):
    return {"drop_mean": drop, "drop_sd": drop_sd, "kept_mean": kept, "kept_sd": kept_sd, "peaks": list(peaks),
            "peak_mean": sum(peaks) / len(peaks)}


@pytest.mark.parametrize("drop,sd,peaks,informative", [
    (0.5, 0.0625, (30, 38, 38), True),
    (0.5, 0.125, (30, 30, 30), False),  # 0.5 does not exceed 4 x 0.125: strictly more than four SDs
    (0.5, 0.0625, (30, 39, 30), False),  # a peak after epoch 38
    (0.5, 0.0625, (40, 40, 40), False),
    (0.0, 0.0, (30, 30, 30), False),  # no drop at all
])
def test_the_control_rule_at_its_bounds(drop, sd, peaks, informative):
    assert sr.control_rule(stats(drop, sd, peaks=peaks))["informative"] is informative


CONTROL = stats(1.0, 0.125, kept=0.75, kept_sd=0.125)


@pytest.mark.parametrize("arm,verdict", [
    (stats(0.5, 0.125, kept=0.75), sr.SUPPORTED),  # 0.5 lower > 2 x 0.125
    (stats(0.5, 0.25, kept=0.75), sr.INCONCLUSIVE),  # 0.5 lower, not more than 2 x 0.25 (the arm's larger SD)
    (stats(0.75, 0.0625, kept=0.75), sr.INCONCLUSIVE),  # 0.25 lower, not more than 2 x 0.125 (the control's SD)
    (stats(0.5, 0.125, kept=0.625), sr.SUPPORTED),  # kept lower by 0.125, not more than 1 x 0.125
    (stats(0.5, 0.125, kept=0.5), sr.REFUTED),  # kept lower by 0.25 > 1 x 0.125
    (stats(0.5, 0.125, kept=0.5, kept_sd=0.25), sr.SUPPORTED),  # ... not more than 1 x 0.25 (the arm's larger SD)
    (stats(1.0, 0.125, kept=0.75), sr.REFUTED),  # the drop difference is 0: >= 0
    (stats(1.5, 0.125, kept=1.0), sr.REFUTED),  # a larger drop, whatever the kept EMA
    (stats(0.5, 0.125, kept=0.75, peaks=(30, 39, 30)), sr.LATE),  # a peak in the last two epochs
    (stats(0.5, 0.125, kept=0.75, peaks=(38, 38, 38)), sr.SUPPORTED),  # epoch 38 is early enough
    (stats(1.0, 0.125, kept=0.75, peaks=(40, 40, 40)), sr.REFUTED),  # refuted before the late peak
    (stats(0.5, 0.125, kept=0.5, peaks=(40, 30, 30)), sr.REFUTED),  # the kept-EMA clause before the late peak
    (stats(0.75, 0.0625, kept=0.75, peaks=(39, 30, 30)), sr.LATE),  # a late peak is named even when 2 x s fails
])
def test_the_rule_at_its_bounds(arm, verdict):
    got = sr.arm_verdict(arm, CONTROL, True)
    assert got["verdict"] == verdict, got["why"]
    assert got["s"] == max(arm["drop_sd"], CONTROL["drop_sd"])
    assert got["s_prime"] == max(arm["kept_sd"], CONTROL["kept_sd"])


def test_an_uninformative_control_leaves_every_arm_inconclusive():
    for arm in (stats(0.5, 0.125), stats(1.5, 0.125), stats(0.5, 0.125, peaks=(40, 40, 40))):
        assert sr.arm_verdict(arm, CONTROL, False)["verdict"] == sr.INCONCLUSIVE


def test_drop_fields_and_first_peak():
    assert sr.drop_fields([0.5, 0.75, 0.625, 0.75, 0.25]) == [(0.0, 0.5, 1), (0.0, 0.75, 2), (0.125, 0.75, 2),
                                                               (0.0, 0.75, 2), (0.5, 0.75, 2)]
    assert sr.first_peak([0.5, 0.75, 0.625, 0.75]) == (0.75, 2)


def test_the_arms_match_the_queue_and_the_configs():
    assert sorted(sr.ARMS) == ["E035", "E036", "E037", "E038", "E039"] and sr.QUEUE == "queue/q014-i006-screen.yaml"
    assert sr.EPOCHS == 40 and sr.SEEDS == (1, 2, 3) and sr.LATEST_PEAK == 38

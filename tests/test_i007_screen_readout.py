"""analysis/i007_screen_readout.py, the registered readout of I007's screen (E042-E044, queue q017), on fake run
directories and fake data: its self-test in a fresh process (scenarios that take every verdict of E043's and E044's
rules and both of E042's, the CPU readout of fake checkpoints through find_groups' mask, and the checks that stop the
readout), and its pure rules at their bounds: E042's 1e-5, E043's 0.0002, 0.0003 and 0.0004, E044's five of six
seed-folds and twice the SE, the first maximum of a readout, and the Mann-Whitney AUC against a pairwise count.
No real run directory, no HIGGS data and no test split are read."""
import importlib.util
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from labmind.metrics import roc_auc
from higgs import twins
from higgs.ema import BN_ROWS_SEED

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "analysis" / "i007_screen_readout.py"


def _load():
    spec = importlib.util.spec_from_file_location("i007_screen_readout", SCRIPT)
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
    assert out.stdout.count("[ok]") == 55
    assert "SYNTHETIC NUMBERS (selftest), NOT A RESULT" in out.stdout


# ---------------------------------------------------------------- E042
@pytest.mark.parametrize("diffs,informative", [
    ((0.0, 1e-5, -1e-5), True),  # "within 1e-5": |logged - CPU| <= 1e-5
    ((0.0, 1e-5 + 1e-12, 0.0), False),
    ((0.0, 0.0, -1e-5 - 1e-12), False),
    ((math.nan, 0.0, 0.0), False),  # no readout is no agreement
])
def test_the_control_rule_at_its_bound(diffs, informative):
    got = sr.control_rule([{"diff": d} for d in diffs])
    assert got["informative"] is informative and len(got["why"]) == sum(not abs(d) <= 1e-5 for d in diffs)


# ---------------------------------------------------------------- E043
def ema1(nodup: float, gap: float, auc: float | None = None) -> dict:
    return {"nodup_mean": nodup, "gap_mean": gap, "auc_mean": nodup + gap if auc is None else auc}


CTL = ema1(0.0, 0.0007)  # the arms' auc_ema1_nodup below the control's: 0.0 - arm, exact at the bounds


@pytest.mark.parametrize("arm,verdict", [
    (ema1(0.0, 0.0002), sr.SUPPORTED),  # the gap at most 0.0002 (equal), auc_ema1_nodup not below
    (ema1(0.0, 0.0002 + 1e-12), sr.INCONCLUSIVE),  # the gap just above 0.0002, below 0.0004
    (ema1(-0.0002, 0.0001), sr.SUPPORTED),  # 0.0002 below: "no more than 0.0002 below" (equal)
    (ema1(-0.0002 - 1e-12, 0.0001), sr.INCONCLUSIVE),  # more than 0.0002 below, not more than 0.0003
    (ema1(-0.0003, 0.0001), sr.INCONCLUSIVE),  # 0.0003 below (equal): not "more than 0.0003 below"
    (ema1(-0.0003 - 1e-12, 0.0001), sr.REFUTED),  # more than 0.0003 below
    (ema1(0.0, 0.0004), sr.REFUTED),  # the gap at least 0.0004 (equal)
    (ema1(0.0, 0.0004 - 1e-12), sr.INCONCLUSIVE),
    (ema1(0.0005, 0.0), sr.SUPPORTED),  # above the control's: never refuted by that clause
    (ema1(-0.001, 0.0005), sr.REFUTED),  # both refuted clauses
])
def test_e043_rule_at_its_bounds(arm, verdict):
    got = sr.e043_rule(CTL, arm, True)
    assert got["verdict"] == verdict, (got["why"], got["nodup_below"])
    assert got["gap"] == arm["gap_mean"] and got["control_gap"] == CTL["gap_mean"]


def test_e043_bounds_are_the_exact_floats():
    # the cases above meet the bounds exactly: 0.0 - (-0.0002) is the float 2e-4, and so on
    assert (0.0 - -0.0002, 0.0 - -0.0003) == (sr.SUPPORT_NODUP, sr.REFUTE_NODUP)
    assert (sr.SUPPORT_GAP, sr.REFUTE_GAP, sr.SUPPORT_NODUP, sr.REFUTE_NODUP) == (2e-4, 4e-4, 2e-4, 3e-4)


def test_an_uninformative_control_leaves_e043_inconclusive():
    for arm in (ema1(0.0, 0.0001), ema1(-0.001, 0.001)):
        assert sr.e043_rule(CTL, arm, False)["verdict"] == sr.INCONCLUSIVE


# ---------------------------------------------------------------- E044
def seeds(diffs, same=(0, 0, 0)):
    return [{"diff": d, "diff_all": 0.0, "same": s} for d, s in zip(diffs, same)]


D = 1e-4  # three seeds x - D, x, x + D: sample SD D, SE D / sqrt(3), 2 SE = 1.1547 D


@pytest.mark.parametrize("diffs,same,verdict", [
    ((0.2 * D, 1.2 * D, 2.2 * D), (0, 0, 0), sr.HELPS),  # mean 1.2 D > 2 SE
    ((0.1 * D, 1.1 * D, 2.1 * D), (0, 0, 0), sr.NO_EFFECT),  # mean 1.1 D within 2 SE
    ((-2.2 * D, -1.2 * D, -0.2 * D), (0, 0, 0), sr.HURTS),
    ((-2.1 * D, -1.1 * D, -0.1 * D), (1, 1, 1), sr.NO_EFFECT),
    ((0.2 * D, 1.2 * D, 2.2 * D), (2, 2, 1), sr.NO_EFFECT),  # five of six seed-folds pick the same epoch: first
    ((0.2 * D, 1.2 * D, 2.2 * D), (2, 1, 1), sr.HELPS),  # four of six: the SE decides
    ((D, D, D), (1, 1, 1), sr.HELPS),  # SE 0, mean positive
    ((0.0, 0.0, 0.0), (0, 0, 0), sr.NO_EFFECT),  # SE 0, mean 0
])
def test_e044_rule_at_its_bounds(diffs, same, verdict):
    got = sr.e044_rule(seeds(diffs, same))
    assert got["verdict"] == verdict, got["why"]
    assert got["same"] == sum(same) and got["folds"] == 6
    assert got["mean"] == pytest.approx(sum(diffs) / 3, abs=1e-15)


def test_e044_folds_pick_the_first_maximum_and_read_the_other_half():
    halves = {"half_a": [0.5, 0.7, 0.7, 0.6], "nodup_half_a": [0.5, 0.6, 0.6, 0.8],
              "half_b": [0.9, 0.1, 0.2, 0.3], "nodup_half_b": [0.4, 0.3, 0.9, 0.9]}
    got = sr.e044_seed(halves)
    ab, ba = got["folds"]
    assert (ab["epoch_all"], ab["epoch_nodup"], ba["epoch_all"], ba["epoch_nodup"]) == (2, 4, 1, 3)  # ties: earliest
    assert (ab["nodup_at_all"], ab["nodup_at_nodup"], ab["all_at_all"], ab["all_at_nodup"]) == (0.3, 0.9, 0.1, 0.3)
    assert (ba["nodup_at_all"], ba["nodup_at_nodup"], ba["all_at_all"], ba["all_at_nodup"]) == (0.5, 0.6, 0.5, 0.7)
    assert got["diff"] == pytest.approx(((0.9 - 0.3) + (0.6 - 0.5)) / 2) and got["same"] == 0
    same = sr.e044_seed({k: [0.1, 0.2, 0.1] for k in halves})
    assert same["same"] == 2 and same["diff"] == 0.0 and same["diff_all"] == 0.0
    assert sr.first_max([0.25, 0.5, 0.5, 0.25]) == 2


# ---------------------------------------------------------------- the AUC and the names
def test_mann_whitney_auc_counts_pairs_with_ties_as_halves():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 400).astype(bool)
    s = np.round(rng.normal(size=400) + y, 1)  # many ties
    pos, neg = s[y], s[~y]
    pairs = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    assert sr.mw_auc(y, s) == pytest.approx(pairs / (pos.size * neg.size), abs=1e-15)
    assert sr.mw_auc(y, s) == pytest.approx(roc_auc(y.astype(np.float32), s), abs=1e-12)
    assert math.isnan(sr.mw_auc(np.ones(3, bool), np.arange(3.0)))


def test_the_readout_names_the_screen_as_the_code_writes_it():
    assert sr.QUEUE == "queue/q017-i007-screen.yaml" and sr.EPOCHS == 40 and sr.SEEDS == (1, 2, 3)
    assert sr.READOUTS == twins.READOUTS and sr.HALVES_SEED == twins.HALVES_SEED
    assert sr.BN_REESTIMATE == {"rows": 262_144, "batch_size": 1024, "batches": 256, "seed": BN_ROWS_SEED}
    assert set(sr.READOUT_KEYS) == {f"auc{p}_{r}" for p in ("", "_ema1", "_ema5") for r in twins.READOUTS}
    assert sr.REAL_COUNTS["val_with_twin"] + sr.REAL_COUNTS["val_without_twin"] == sr.REAL_COUNTS["val"]
    assert sr.REAL_HALVES["a_nodup"] + sr.REAL_HALVES["b_nodup"] == sr.REAL_COUNTS["val_without_twin"]
    assert (sr.TRAIN_END, sr.VISIBLE) == (10_000_000, 10_500_000)

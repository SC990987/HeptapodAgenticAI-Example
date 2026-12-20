"""analysis/q020_readout.py, the readout of queue q020 (E049's stage 1 and E050): its self-test in a fresh process (the
records' rule sentences; fake runs, fake score files and fake data in a temporary folder: both arms leading, one
refuted, one inconclusive, a diverged run, a failed run, a kept EMA-1 below 0.9, each pre-rule check failing and one
within its tolerance, a missing CPU readout, E050 supported, refuted and inconclusive and a seed that did not finish,
a recorded number not reproduced; the files and rows it refuses; the queue's run ids), and the rules' pure parts at
their bounds. No real run directory, no HIGGS data and no test split are read."""
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "analysis" / "q020_readout.py"
N_CHECKS = 91  # the self-test's checks; a change to the self-test changes this number


def _load():
    spec = importlib.util.spec_from_file_location("q020_readout", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


q = _load()


def test_selftest_passes_in_a_fresh_process():
    env = {**os.environ, "OMP_NUM_THREADS": "3", "MKL_NUM_THREADS": "3",
           "PYTHONPATH": os.pathsep.join([str(REPO / "src"), os.environ.get("PYTHONPATH", "")])}
    out = subprocess.run([sys.executable, str(SCRIPT), "--selftest"], capture_output=True, text=True, env=env,
                         cwd=REPO, timeout=900)
    assert out.returncode == 0, out.stdout[-3000:] + out.stderr[-3000:]
    assert f"selftest PASS ({N_CHECKS} checks)" in out.stdout and "[FAIL]" not in out.stdout
    assert out.stdout.count("[ok]") == N_CHECKS
    assert out.stdout.startswith("SYNTHETIC NUMBERS (selftest), NOT A RESULT")


# ---------------------------------------------------------------- E049 rule 1, stage 1
@pytest.mark.parametrize("gain,outcome", [
    (0.0006, "lead"), (0.003, "lead"), (float(np.nextafter(0.0006, 0.0)), "inconclusive"), (1e-12, "inconclusive"),
    (0.0, "refuted"), (-0.0, "refuted"), (-0.002, "refuted")])
def test_stage1_outcome_at_its_bounds(gain, outcome):
    assert q.stage1_outcome(gain) == outcome


def test_both_arms_lead_stage_2_takes_the_width_first_and_the_combined_size_comes_next():
    out = q.stage1_next({"width": "lead", "depth": "lead"})
    assert out["complete"] and out["stage2"] == ["width", "depth"] and out["rate_check_1e-3"] == []
    assert out["next"].startswith("stage 2 (seeds 2 and 3) for the width then the depth arms")
    assert "the combined size (width 128 and 8 blocks" in out["next"]


@pytest.mark.parametrize("width,depth,stage2,dimension", [
    ("lead", "inconclusive", ["width"], "width 128 (ParT's width)"),
    ("refuted", "lead", ["depth"], "8 blocks (ParT's depth)")])
def test_the_dimension_that_leads_is_the_one_to_scale_next(width, depth, stage2, dimension):
    out = q.stage1_next({"width": width, "depth": depth})
    assert out["complete"] and out["stage2"] == stage2 and f"{dimension} is the dimension to scale next" in out["next"]


def test_a_run_not_supported_goes_to_a_rate_check_at_1e_3_not_stage_2():
    out = q.stage1_next({"width": "not supported", "depth": "refuted"})
    assert out["complete"] and out["stage2"] == [] and out["rate_check_1e-3"] == ["width"]
    assert out["next"] == "no arm goes to stage 2; for the width arm: a 10-epoch rate check at 1e-3, not stage 2"


@pytest.mark.parametrize("other", ["pending", "stopped"])
def test_stage_1_is_not_decided_while_an_arm_is_pending_or_stopped(other):
    out = q.stage1_next({"width": "lead", "depth": other})
    assert not out["complete"] and out["open"] == ["depth"] and out["next"].startswith("not decided")


# ---------------------------------------------------------------- E050 rule 1
@pytest.mark.parametrize("gain,se,decision", [
    (0.0021, 0.001, "supported"), (0.002, 0.001, "inconclusive"),  # equal to twice the SE is not more than it
    (1e-9, 0.001, "inconclusive"), (0.0, 0.001, "refuted"), (-1e-4, 0.001, "refuted")])
def test_e050_decision_at_its_bounds(gain, se, decision):
    assert q.e050_decision(gain, se) == decision


# ---------------------------------------------------------------- the k-seed fit and rule 3 at stage 1
def test_the_fit_recovers_a_and_b_and_through_e041s_two_values_gives_the_registered_ones():
    A, B = 0.912, 0.003
    fit = q.fit_inverse_k({k: A - B / k for k in range(1, 6)})
    assert fit["A"] == pytest.approx(A, abs=1e-12) and fit["B"] == pytest.approx(B, abs=1e-12)
    assert fit["ks"] == [1, 2, 3, 4, 5] and max(abs(r) for r in fit["residuals"].values()) < 1e-12
    # E041's mean single network (0.908984) and its three-seed ensemble T (0.910938): A 0.911915, B 0.002931
    two = q.fit_inverse_k({1: 0.908984, 3: 0.910938})
    assert two["A"] == pytest.approx(q.REGISTERED_FIT["A"], abs=5e-7)
    assert two["B"] == pytest.approx(q.REGISTERED_FIT["B"], abs=5e-7)
    assert 0.910938 - 0.908984 == pytest.approx(q.REGISTERED_FIT["G3"], abs=1e-12)
    with pytest.raises(ValueError, match="at least two values of k"):
        q.fit_inverse_k({1: 0.9})


@pytest.mark.parametrize("c,break_even", [(2.3, 0.000552), (1.9, 0.000463)])  # E049 rule 1: +0.00055, +0.00046
def test_rule3_break_even_gain_is_the_registrations_estimate(c, break_even):
    fit, g3 = q.REGISTERED_FIT, q.REGISTERED_FIT["G3"]
    info = q.rule3_info(q.COMPARATOR, c, fit, g3)
    assert info["k_3c"] == pytest.approx(3 * c) and info["break_even_gain1"] == pytest.approx(break_even, abs=5e-7)
    assert info["e041_at_3c"] == pytest.approx(fit["A"] - fit["B"] / (3 * c), abs=1e-15)
    # an arm whose Gain1 is the break-even projects onto E041's 3c-seed ensemble
    at = q.rule3_info(q.COMPARATOR + info["break_even_gain1"], c, fit, g3)
    assert at["projected_minus_e041_at_3c"] == pytest.approx(0.0, abs=1e-15)


def _auc(y: np.ndarray, s: np.ndarray) -> float:
    pos, neg = s[y == 1], s[y == 0]
    gt = (pos[:, None] > neg[None, :]).mean()
    eq = (pos[:, None] == neg[None, :]).mean()
    return float(gt + 0.5 * eq)


def test_the_k_seed_table_averages_the_auc_of_every_k_subsets_mean():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    scores = {s: y + rng.normal(0.0, 1.5, 400) for s in (1, 2, 3, 4)}
    memo: dict = {}
    t = q.ksubset_table(y, scores, (1, 2, 3, 4), memo)
    assert [t[k]["n"] for k in (1, 2, 3, 4)] == [4, 6, 4, 1] and len(memo) == 15
    assert t[1]["mean"] == pytest.approx(np.mean([_auc(y, scores[s]) for s in scores]), abs=1e-12)
    pairs = [(a, b) for a in scores for b in scores if a < b]
    assert t[2]["mean"] == pytest.approx(np.mean([_auc(y, (scores[a] + scores[b]) / 2) for a, b in pairs]), abs=1e-12)
    assert t[4]["subsets"]["1+2+3+4"] == pytest.approx(_auc(y, np.mean(list(scores.values()), axis=0)), abs=1e-12)
    assert q.ksubset_table(y, scores, (1, 3), memo)[2]["subsets"] == {"1+3": memo["1+3"]}  # read from the memo


# ---------------------------------------------------------------- what it refuses to read
@pytest.mark.parametrize("name", ["test@ema1_best.json", "test@ema1_best_scores.npz", "test.json", "test_ledger.jsonl",
                                  "X_test.npy"])
def test_the_guard_refuses_any_file_named_test(tmp_path, name):
    (tmp_path / name).write_text("{}")
    for read in (q.read_json, q.load_npz, q.load_payload):
        with pytest.raises(q.ReadoutError, match="reads no test file"):
            read(tmp_path / name)


def test_the_guard_reads_validation_files(tmp_path):
    (tmp_path / "val@ema1_best.json").write_text('{"auc": 0.9}')
    assert q.read_json(tmp_path / "val@ema1_best.json") == {"auc": 0.9}


def test_no_row_at_or_after_the_end_of_the_validation_rows_is_read(tmp_path):
    world = q.World(root=tmp_path, data=tmp_path, train=(0, 10), val=(10, 15), arms={}, e041=q.E041)
    np.save(tmp_path / "y.npy", np.arange(20))
    assert list(q._rows(world, "y", slice(10, 15))) == [10, 11, 12, 13, 14]
    assert list(q._rows(world, "y", np.array([0, 3, 14]))) == [0, 3, 14]
    for rows in (slice(10, 16), slice(15, 20), np.array([2, 15])):
        with pytest.raises(q.ReadoutError, match="no row at or after 15"):
            q._rows(world, "y", rows)


@pytest.mark.parametrize("name,copy", [("last 2.pt", True), ("ema1_best 2.pt", True), ("ema5_best 13.pt", True),
                                       ("last.pt", False), ("ema1_best.pt", False), ("last2.pt", False),
                                       ("last 2.json", False)])
def test_an_icloud_copy_is_a_checkpoint_named_name_space_number(name, copy):
    assert bool(q.ICLOUD.match(name)) is copy


def test_the_readout_reads_the_registered_numbers():
    assert (q.COMPARATOR, q.LEAD, q.FLOOR, q.SES, q.CPU_TOL) == (0.908984, 0.0006, 0.9, 2.0, 1e-6)
    assert q.CHECKPOINT == "ema1_best" and q.E041_GAP == {"ema1_best": 0.0093, "last": 0.0157}
    assert (q.GAP_SEED, q.GAP_ROWS, q.GAP_BATCH) == (20261213, 500_000, 16384)  # analysis/q018_fit_gap.py
    assert [q.KNOWN[f"E041 s{s} kept EMA-1"][0] for s in (1, 2, 3)] == [0.909184, 0.908943, 0.908825]
    assert q.KNOWN["E041 mean session seconds, seeds 1-3"][0] == 7388.4

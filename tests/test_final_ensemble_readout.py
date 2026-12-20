"""analysis/final_ensemble_readout.py, the registered readout of E045 (the final model, chosen on validation and read
once on test): its self-test in a fresh process (fake runs, fake score files and fake data in a temporary folder:
every variant case, every candidate chosen once, the test path with its refusals and integrity checks, the checks that
stop --validate, the eight copies through E033's code on real networks with random weights, and the command line), and
the rule's pure parts at their bounds. No real run directory, no HIGGS data and no test split are read."""
import importlib.util
import math
import os
import statistics
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "analysis" / "final_ensemble_readout.py"
N_CHECKS = 138  # the self-test's checks; a change to the self-test changes this number


def _load():
    spec = importlib.util.spec_from_file_location("final_ensemble_readout", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


fe = _load()


def test_selftest_passes_in_a_fresh_process():
    env = {**os.environ, "OMP_NUM_THREADS": "3", "MKL_NUM_THREADS": "3",
           "PYTHONPATH": os.pathsep.join([str(REPO / "src"), os.environ.get("PYTHONPATH", "")])}
    out = subprocess.run([sys.executable, str(SCRIPT), "--selftest"], capture_output=True, text=True, env=env,
                         cwd=REPO, timeout=900)
    assert out.returncode == 0, out.stdout[-3000:] + out.stderr[-3000:]
    assert f"selftest PASS ({N_CHECKS} checks)" in out.stdout and "[FAIL]" not in out.stdout
    assert out.stdout.count("[ok]") == N_CHECKS
    assert out.stdout.startswith("SYNTHETIC NUMBERS (selftest), NOT A RESULT")


# ---------------------------------------------------------------- the compute bar and rule 1
@pytest.mark.parametrize("c,bar", [(1.0, 0.89878), (2.0, 0.90026), (3.0, 0.90076), (4.0, 0.90101), (5.0, 0.90116),
                                   (1.5, (0.89878 + 0.90026) / 2), (4.25, 0.90101 + 0.25 * (0.90116 - 0.90101))])
def test_the_bar_is_the_decision_logs_interpolated_linearly(c, bar):
    assert fe.bar_at(c) == pytest.approx(bar, abs=1e-15)


@pytest.mark.parametrize("c", [0.999, 5.001, math.nan, math.inf])
def test_no_bar_outside_one_to_five(c):
    with pytest.raises(fe.ReadoutError, match=r"outside \[1, 5\]"):
        fe.bar_at(c)


def test_rule1_at_its_bounds():
    zero = [0.0, 0.0, 0.0]
    assert fe.rule1([5e-4] * 3, zero)["rule1"]  # gain >= 0.0005 (equal), pooled SD 0
    assert not fe.rule1([float(np.nextafter(5e-4, 0.0))] * 3, zero)["rule1"]
    s = 2.0 ** -11  # exact arithmetic: gain 2s, pooled SD s
    assert fe.rule1([s, 2 * s, 3 * s], [-s, 0.0, s])["pooled_sd"] == s
    assert not fe.rule1([s, 2 * s, 3 * s], [-s, 0.0, s])["gain_above_2_pooled_sd"]  # "more than twice": not equal
    assert fe.rule1([x + 2.0 ** -30 for x in (s, 2 * s, 3 * s)], [-s, 0.0, s])["gain_above_2_pooled_sd"]


def test_a_variant_without_two_finished_seeds_is_not_formed():
    seeds = [{"seed": 1, "state": "completed", "kept_auc": 0.91, "seconds": 6000.0},
             {"seed": 2, "state": "failed"}, {"seed": 3, "state": "diverged"}]
    r = fe.variant_report("E041", seeds, [0.89662, 0.89660, 0.89681], 5421.35)
    assert not r["formed"] and not r["qualifies"]


def test_c_outside_the_bar_stops_only_when_rule1_holds():
    def seeds(auc: float) -> list[dict]:
        return [{"seed": i, "state": "completed", "kept_auc": auc + 1e-5 * i, "seconds": 6 * 5421.0} for i in (1, 2, 3)]

    with pytest.raises(fe.ReadoutError, match=r"outside \[1, 5\]"):
        fe.variant_report("E034", seeds(0.902), [0.89662, 0.89660, 0.89681], 5421.35)
    r = fe.variant_report("E034", seeds(0.8967), [0.89662, 0.89660, 0.89681], 5421.35)
    assert not r["rule1"] and r["bar"] is None and not r["qualifies"]


# ---------------------------------------------------------------- the variant
def _rep(by_seed: dict, q: bool = True) -> dict:
    return {"qualifies": q, "kept_by_seed": by_seed, "mean": statistics.mean(by_seed.values())}


Z3 = {"s1": 0.0, "s2": 0.0, "s3": 0.0}


@pytest.mark.parametrize("e041,V", [
    ({k: 2e-4 for k in Z3}, "E041"),  # a lead of exactly 0.0002 ("at least"), paired SE 0
    ({k: float(np.nextafter(2e-4, 0.0)) for k in Z3}, "E034"),
    ({"s1": 8e-4, "s2": -3e-4, "s3": 9e-4}, "E034"),  # the margin holds, the paired mean is within 2 SE
    ({"s1": 4e-4, "s3": 4e-4}, "E041"),  # a failed E041 seed: paired over s1 and s3
])
def test_e041_over_e034(e041, V):
    assert fe.choose_variant(_rep(Z3), _rep(e041))["V"] == V


def test_one_or_neither_qualifies():
    assert fe.choose_variant(_rep(Z3), _rep(Z3, q=False))["V"] == "E034"
    assert fe.choose_variant(_rep(Z3, q=False), _rep(Z3))["V"] == "E041"
    assert fe.choose_variant(_rep(Z3, q=False), _rep(Z3, q=False))["V"] is None
    assert set(fe.candidate_parts(None)) == {"C2", "C2x8"}


# ---------------------------------------------------------------- the selection
MACS = {"C1": 4_830_000, "C2": 5_300_000, "C3": 10_130_000, "C4": 81_040_000}


@pytest.mark.parametrize("aucs,se,best,chosen", [
    ({"C1": 0.0, "C2": 1e-4, "C3": 1.5e-4, "C4": 2e-4}, 0.0, "C4", "C2"),  # C1 exactly 0.0002 below: "less than"
    ({"C1": 0.0, "C2": 0.0, "C3": 1e-3, "C4": 0.0}, 5e-4, "C3", "C1"),  # exactly 2 SE below: "no more than"
    ({"C1": 0.0, "C2": 0.0, "C3": 1e-3, "C4": 0.0}, float(np.nextafter(5e-4, 0.0)), "C3", "C3"),
    ({"C1": 0.0, "C2": 0.0, "C3": 1e-3, "C4": 1e-3}, 0.0, "C3", "C3"),  # an exact tie for B: the cheaper
    ({"C1": 1e-3, "C2": 0.0, "C3": 5e-4, "C4": 0.0}, 1.0, "C1", "C1"),  # B the cheapest
])
def test_selection_at_its_bounds(aucs, se, best, chosen):
    got = fe.select(aucs, MACS, lambda a, b: se)
    assert (got["best"], got["chosen"]) == (best, chosen)


@pytest.mark.parametrize("V,n_t,want", [("E034", 3, (4_830_000, 5_300_000, 10_130_000, 81_040_000)),
                                        ("E041", 3, (5_040_000, 5_300_000, 10_340_000, 82_720_000)),
                                        ("E041", 2, (3_360_000, 5_300_000, 8_660_000, 69_280_000))])
def test_inference_cost(V, n_t, want):
    parts = fe.candidate_parts(V)
    assert tuple(fe.inference_macs(parts[k], n_t, 5, V) for k in ("C1", "C2", "C3", "C4")) == want


def test_the_jackknife_sums_two_delete_one_variances():
    rng = np.random.default_rng(0)
    t, e = ["t1", "t2", "t3"], ["e1", "e2", "e3", "e4", "e5"]
    x = {r: float(rng.normal()) for r in t + e}

    def stat(drop: frozenset) -> float:  # a weighted mean of the two groups' means, as M is of its members
        return (0.5 * statistics.mean([x[r] for r in t if r not in drop])
                + 0.5 * statistics.mean([x[r] for r in e if r not in drop]))

    jk = fe.jackknife(stat, t, e)
    want = 0.25 * statistics.variance([x[r] for r in t]) / 3 + 0.25 * statistics.variance([x[r] for r in e]) / 5
    assert jk["var"] == pytest.approx(want, rel=1e-12) and jk["se"] == pytest.approx(math.sqrt(want), rel=1e-12)
    assert jk["parts"]["T"]["n"] == 3 and jk["parts"]["E"]["n"] == 5


# ---------------------------------------------------------------- never a test file outside --test
@pytest.mark.parametrize("name", ["test@ema1_best.json", "test@ema1_best_scores.npz", "test_ledger.jsonl",
                                  "test@ema1_best_sym8_scores.npz"])
def test_the_guard_refuses_test_files(name):
    with pytest.raises(fe.ReadoutError, match="refusing"):
        fe._guard(Path("runs/x/eval") / name)


def test_the_data_rows_stop_at_the_validation_rows(tmp_path):
    world = fe._fake_world(tmp_path, {"train": 10, "val": 5, "test": 5})
    with pytest.raises(fe.ReadoutError, match="no row at or after"):
        fe._rows(world, "y", world.val[0], world.val[1] + 1)


def test_the_test_command_discards_the_printout_and_refuses_shell_characters():
    cmd = fe.test_command(["e041-objformer-pairs/da6f2828b5-s1"], "E045's registered test evaluation")
    assert "--split test --checkpoint ema1_best --device cpu" in cmd and cmd.endswith('" > /dev/null')
    with pytest.raises(ValueError):
        fe.test_command(["x"], 'a "quoted" reason')


def test_differences_compare_floats_exactly_and_nan_as_equal():
    assert fe.differences({"a": [1.0, math.nan]}, {"a": [1.0, math.nan]}) == []
    assert fe.differences({"a": 0.1}, {"a": float(np.nextafter(0.1, 1.0))})

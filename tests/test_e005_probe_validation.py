"""analysis/e005_probe_validation.py, E005's registered probe. Tests its pure parts on made-up numbers: E from the stop,
the readings at their bounds, the noise scale, the prediction with its no-inversion condition, the lesson's branches
and the weight average. Also runs its self-test (synthetic runs in a temporary folder) in a fresh process. No run
directory, no HIGGS row and no test split are read."""
import importlib.util
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "analysis" / "e005_probe_validation.py"
N_CHECKS = 80  # the self-test's checks; a change to the self-test changes this number


def _load():
    spec = importlib.util.spec_from_file_location("e005_probe_validation", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


m = _load()
N, I, C = "noisy", "inconclusive", "converged"


# ---------------------------------------------------------------- E and the pairs
@pytest.mark.parametrize("stop,by,e", [
    (903, "early_stopping", 900), (804, "early_stopping", 800), (783, "early_stopping", 780),
    (806, "early_stopping", 800), (849, "early_stopping", 840), (800, "early_stopping", 800),
    (809, "early_stopping", 800), (999, "early_stopping", 990), (1000, "early_stopping", 1000),
    (1000, "max_epochs", 1000)])
def test_e_is_the_largest_multiple_of_10_not_after_the_stop(stop, by, e):
    assert m.annealed_end(stop, by) == e
    assert m.pairs_for(stop, by) == {"i": (180, 200), "ii": (e - 20, e)}


@pytest.mark.parametrize("stop,by", [(890, "max_epochs"), (500, "time_budget"), (500, None), (1010, "early_stopping"),
                                     (-1, "early_stopping"), (903.0, "early_stopping"), (True, "early_stopping")])
def test_e_is_refused_without_a_2014_rule_or_cap_stop(stop, by):
    with pytest.raises(m.ProbeError):
        m.annealed_end(stop, by)


def test_e004_stops_give_the_registered_annealed_pairs():
    pairs = [m.pairs_for(s, "early_stopping")["ii"] for s in (903, 804, 783, 806, 849)]
    assert pairs == [(880, 900), (780, 800), (760, 780), (780, 800), (820, 840)]


# ---------------------------------------------------------------- readings at their bounds
S = 0.0018
HI, LO = 0.25 * S, 0.05 * S


@pytest.mark.parametrize("g,z,want", [
    (HI, 3.0 + 1e-9, N), (HI, 3.0, I), (HI, float(np.nextafter(3.0, 4.0)), N), (float(np.nextafter(HI, 0.0)), 99.0, I),
    (0.01, math.inf, N), (0.01, 2.999, I), (0.01, -4.0, I), (0.01, math.nan, I),
    (LO, 99.0, I), (float(np.nextafter(LO, 0.0)), 99.0, C), (0.0, 0.0, C), (-0.002, -30.0, C), (-0.002, 30.0, C),
    (0.00023, 1.9, I), (0.00001, 1.9, C), (0.00003, 3.4, C), (0.00165, 14.6, N), (0.00060, 3.0, I)])
def test_reading_at_its_bounds(g, z, want):
    assert m.reading(g, z, S) == want


@pytest.mark.parametrize("s", [0.0, -0.001, math.nan, math.inf])
def test_reading_needs_a_positive_finite_scale(s):
    with pytest.raises(m.ProbeError):
        m.reading(0.001, 5.0, s)


def test_reading_refuses_a_nan_gain():
    with pytest.raises(m.ProbeError):
        m.reading(math.nan, 5.0, S)


# ---------------------------------------------------------------- the noise scale
def test_noise_scale_is_the_sample_sd_of_the_record_example():
    s = m.noise_scale(m.E003_FIVE)
    assert s == pytest.approx(float(np.std(m.E003_FIVE, ddof=1)), abs=1e-15)
    assert round(s, 4) == 0.0018 and round(float(np.std(m.E003_FIVE)), 4) == 0.0016  # n - 1 gives the record's 0.0018


@pytest.mark.parametrize("vals", [[0.88] * 4, [0.88, 0.88, 0.88, 0.88, math.nan], [0.88] * 6])
def test_noise_scale_needs_five_finite_values(vals):
    with pytest.raises(m.ProbeError):
        m.noise_scale(vals)


# ---------------------------------------------------------------- the prediction and the lesson's branches
def _rd(ri, rii):
    return {s: {"i": a, "ii": b} for s, a, b in zip(m.SEEDS, ri, rii)}


@pytest.mark.parametrize("ri,rii,holds,branch", [
    ([N] * 5, [C] * 5, True, "validated"),
    ([N, N, N, N, I], [C, C, C, C, I], True, "validated"),
    ([N, N, N, I, I], [C] * 5, False, "supported"),           # 3 of 5 noisy
    ([N] * 5, [C, C, C, I, I], False, "supported"),           # 3 of 5 converged
    ([N, N, N, N, C], [C] * 5, False, "supported"),           # 4 of 5 noisy but an inversion in pair (i)
    ([N] * 5, [C, C, C, C, N], False, "supported"),           # 4 of 5 converged but an inversion in pair (ii)
    ([N] * 5, [C, C, C, N, N], False, "deprecated"),          # pair (ii) noisy in 2 seeds
    ([I] * 5, [N] * 5, False, "deprecated"),
    ([I] * 5, [I] * 5, False, "supported")])
def test_prediction_and_lesson_outcome(ri, rii, holds, branch):
    p = m.prediction(_rd(ri, rii))
    o = m.lesson_outcome(p)
    assert p["holds"] is holds and o["branch"] == branch
    assert bool(p["reasons"]) is (not holds)


def test_inversions_are_named_by_seed():
    p = m.prediction(_rd([N, N, C, N, N], [C, N, C, C, C]))
    assert p["inversions"] == ["s3: pair (i) reads converged", "s2: pair (ii) reads noisy"]


def test_the_deprecated_branch_keeps_both_sentences():
    o = m.lesson_outcome(m.prediction(_rd([N] * 5, [N, N, C, C, C])))
    assert o["sentences"] == [m.OUTCOME["supported"], m.OUTCOME["deprecated"]]


def test_prediction_needs_the_five_seeds_and_known_readings():
    with pytest.raises(m.ProbeError):
        m.prediction({s: {"i": N, "ii": C} for s in m.SEEDS[:4]})
    with pytest.raises(m.ProbeError):
        m.prediction(_rd([N] * 4 + ["noise"], [C] * 5))


def test_the_outcome_sentences_and_the_rule_are_the_records():
    record = (REPO / m.RECORD).read_text()
    assert m.norm(m.registered_rule(record)) == m.norm(m.RULE)
    assert all(m.norm(t) in m.norm(m.RULE) for t in m.OUTCOME.values())


# ---------------------------------------------------------------- the weight average
def test_the_average_is_half_the_sum_of_every_entry():
    import torch

    g = torch.Generator().manual_seed(0)
    a = {"blocks.0.linear.weight": torch.randn(3, 2, generator=g), "out.bias": torch.randn(1, generator=g)}
    b = {k: torch.randn(v.shape, generator=g) for k, v in a.items()}
    w = m.average_state(a, b)
    assert set(w) == set(a)
    assert all(torch.equal(w[k], ((a[k].double() + b[k].double()) / 2).float()) for k in a)
    with pytest.raises(m.ProbeError):
        m.average_state(a, {"out.bias": b["out.bias"]})


# ---------------------------------------------------------------- the self-test, in a fresh process
def test_selftest_passes_in_a_fresh_process():
    env = {**os.environ, "OMP_NUM_THREADS": "3", "MKL_NUM_THREADS": "3",
           "PYTHONPATH": os.pathsep.join([str(REPO / "src"), os.environ.get("PYTHONPATH", "")])}
    out = subprocess.run([sys.executable, str(SCRIPT), "--selftest", "--threads", "2"], capture_output=True, text=True,
                         env=env, cwd=REPO, timeout=600)
    assert out.returncode == 0, out.stdout[-3000:] + out.stderr[-3000:]
    assert f"selftest PASSED ({N_CHECKS} checks)" in out.stdout and "[FAIL]" not in out.stdout
    assert out.stdout.count("[ok]") == N_CHECKS
    assert out.stdout.startswith("SYNTHETIC NUMBERS (selftest), NOT A RESULT")

"""analysis/i003_screen_readout.py, the registered readout of I003's screen (E023-E027, queue q012), on fake run
directories: its self-test in a fresh process (three scenarios that take every branch of E023's rules 1-3, of the
common rule of E024-E026 and of E027, and the checks that stop the readout), and its pure rules at their bounds: the
bars' histories, the onset group's look-back and epoch, the onset step's second deviation and fallback, the precursor's
leads, the chance rate and its bound, the slower precursor's blocks, and rule 2's verdict with replays pending. No real
run directory, no HIGGS data and no test split are read."""
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "analysis" / "i003_screen_readout.py"


def _load():
    spec = importlib.util.spec_from_file_location("i003_screen_readout", SCRIPT)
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
    assert out.stdout.count("[ok]") >= 31
    assert "SYNTHETIC NUMBERS (selftest), NOT A RESULT" in out.stdout


def seeds(*outcomes):
    """Fake per-seed measures: 'pass', 'fail', 'pending', 'no verdict'."""
    out = []
    for i, o in enumerate(outcomes):
        if o in ("pass", "fail"):
            out.append({"label": f"s{i + 1}", "status": sr.DONE, "fails": o == "fail", "final_auc": 0.8840})
        else:
            out.append({"label": f"s{i + 1}", "status": o})
    return out


@pytest.mark.parametrize("outcomes,verdict", [
    (("pass", "pass", "pass"), "supported"), (("fail", "pass", "pass"), "inconclusive"),
    (("fail", "fail", "pass"), "refuted"), (("fail", "fail", "fail"), "refuted"),
    (("fail", "fail", "pending"), "refuted"), (("fail", "pass", "pending"), "pending"),
    (("pass", "no verdict", "pass"), "no verdict"),
])
def test_rule1_counts_failing_seeds(outcomes, verdict):
    assert sr.bed_rule1(seeds(*outcomes))["verdict"] == verdict


def test_rule2_needs_no_failure_and_the_mean_at_the_bar():
    s = seeds("pass", "pass", "pass")
    for m, a in zip(s, (0.88336, 0.88336, 0.88336)):
        m["final_auc"] = a
    assert sr.bed_rule2(s, 0.88336)["verdict"] == "passes"  # "at least": the bar itself passes
    assert sr.bed_rule2(s, 0.883361)["verdict"] == "fails"
    assert sr.bed_rule2(seeds("pass", "fail", "pending"), 0.8)["verdict"] == "fails"  # a failing seed decides it
    assert sr.bed_rule2(seeds("pass", "pass", "pending"), 0.8)["verdict"] == "pending"


@pytest.mark.parametrize("r1a,r1c,r2,verdict", [
    ("supported", "supported", "passes", "supported"), ("supported", "inconclusive", "passes", "inconclusive"),
    ("refuted", "refuted", "passes", "refuted"), ("supported", "supported", "fails", "refuted"),
    ("refuted", "supported", "passes", "inconclusive"), ("refuted", "refuted", "pending", "refuted"),
    ("supported", "pending", "passes", "pending"), ("supported", "supported", "no verdict", "no verdict"),
])
def test_arm_verdict(r1a, r1c, r2, verdict):
    assert sr.arm_verdict(r1a, r1c, r2) == verdict


def test_choice_ties_below_0005_and_breaks_them_by_bed_d():
    arms = {"E024": {"verdict": "supported", "mean_fall_6": 0.010, "d_mean_auc": 0.8838},
            "E025": {"verdict": "supported", "mean_fall_6": 0.0149, "d_mean_auc": 0.8845},
            "E026": {"verdict": "supported", "mean_fall_6": 0.0151, "d_mean_auc": 0.8850}}
    c = sr.choose(arms)
    assert (c["choice"], c["tied"], c["combination"]) == ("E025", ["E024", "E025"], ["E025", "E026"])
    arms["E025"]["verdict"] = "inconclusive"
    c = sr.choose(arms)  # E026 is 0.0051 above E024: not a tie
    assert (c["choice"], c["tied"], c["combination"]) == ("E024", ["E024"], ["E024", "E026"])
    for a in arms.values():
        a["verdict"] = "refuted"
    assert sr.choose(arms)["choice"] is None


W0, OUT, B0 = "blocks.0.linear.weight", "out.weight", "blocks.0.linear.bias"


def make_D(loss, spikes=(), params=(W0, OUT, B0)):
    """Diagnostics arrays as diagnostics_of() returns them, from per-step batch losses (windows of 25 from step 1)
    and RMS spikes [(step, tensor, value)] on an update RMS of 1.0 elsewhere."""
    S = len(loss)
    first = np.arange(1, S + 1, 25)
    rms = np.ones((len(params), S))
    for t, n, v in spikes:
        rms[list(params).index(n), t - 1] = v
    return {"windows": {"first": first, "last": first + 24, "loss_mean": loss.reshape(-1, 25).mean(axis=1)},
            "loss": loss, "rms": rms, "params": list(params), "weights": [n for n in params if n.endswith("weight")],
            "probes": []}


def losses(steps=60_000, jump=None, blips=(), shift=None, bursts=()):
    x = sr.fake_losses(steps)
    if shift:
        x[shift[0] - 1:] += shift[1]
    for b in blips:
        x[b - 1] += 0.05
    for a, n in bursts:
        x[a - 1:a - 1 + n] += 0.01
    if jump:
        x[jump - 1:] += 0.19
    return x


def test_a_window_or_step_needs_its_full_history():
    # window 400 (steps 10,001-10,025) is the first with 400 windows before it, step 10,001 the first with 10,000
    on = sr.find_onset(make_D(losses(jump=10_001)), 1_000, 10_500)
    assert on["group"]["onset_window"]["steps"] == [10_001, 10_025] and on["onset_step"] == 10_001
    # a jump at 9,976 (window 399): neither that window nor its steps have a bar; step 10,001 is the first that can
    on = sr.find_onset(make_D(losses(jump=9_976)), 1_000, 10_500)
    assert on["group"]["onset_window"]["steps"] == [10_001, 10_025] and on["onset_step"] == 10_001
    assert on["search"] == [9_976, 10_025] and not on["onset_fallback"]
    bars = sr.StepBars(losses(jump=9_976))
    assert bars.bar(10_000) is None and bars.bar(10_001) is not None and not bars.above(9_976)


@pytest.mark.parametrize("event,onset_window", [
    (50_000, [30_001, 30_025]),  # look-back 30,001-50,000: the whole burst inside
    (50_001, [30_026, 30_050]),  # look-back from 30,002: the burst's first window is out, its other two are a group
    (50_051, None),  # look-back from 30,052: one burst window left, no group
])
def test_the_onset_group_lies_within_the_20000_steps_that_end_at_the_first_event(event, onset_window):
    D = make_D(losses(bursts=[(30_001, 75)]))  # windows 30,001-30,075 above their bar
    on = sr.find_onset(D, 1_000, event)
    assert on["lookback"] == [event - 19_999, event]
    assert (on["group"]["onset_window"]["steps"] if on["group"] else None) == onset_window
    assert on["groups_in_run"] == [{"first_step": 30_001, "last_step": 30_075, "windows_above": 3}]


def test_the_onset_group_ends_at_the_first_event_and_lies_after_epoch_1():
    D = make_D(losses(jump=20_001))  # windows 20,001-20,025 and 20,026-20,050 above their bars
    assert sr.find_onset(D, 1_000, 20_050)["onset_step"] == 20_001
    assert sr.find_onset(D, 1_000, 20_049)["group"] is None  # the group's second window ends past the first event
    # with 12,000 steps per epoch, a jump at 10,001 lies in epoch 1: no group after epoch 1 before the event
    on = sr.find_onset(make_D(losses(jump=10_001)), 12_000, 12_600)
    assert on["group"] is None and on["lookback"] == [12_001, 12_600] and on["groups_in_run"] == []


@pytest.mark.parametrize("blip,onset", [(30_000 - 12, 30_000), (30_000 - 10, 30_000), (30_000 - 9, 30_000 - 9)])
def test_the_onset_step_needs_a_second_deviation_within_9_steps(blip, onset):
    # the jump at 30,000 is the second deviation of a blip 9 steps before it, not of one 10 or 12 steps before
    on = sr.find_onset(make_D(losses(jump=30_000, blips=[blip])), 1_000, 31_000)
    assert on["onset_step"] == onset and not on["onset_fallback"]
    assert on["single_steps_above"] == ([blip] if onset != blip else [])


def test_the_second_deviation_may_lie_past_the_onset_window_and_the_fallback():
    # a shift of 0.002 from 30,001: windows cross their bar, single steps do not -> the fallback
    on = sr.find_onset(make_D(losses(shift=(30_001, 0.002))), 1_000, 31_000)
    assert on["onset_fallback"] and on["onset_step"] == 30_001 and on["onset_detail"] is None
    # with blips at 30,025 (the onset window's last step) and 30,030 (the next window): the onset step is 30,025
    on = sr.find_onset(make_D(losses(shift=(30_001, 0.002), blips=[30_025, 30_030])), 1_000, 31_000)
    assert (on["onset_step"], on["second_step"], on["onset_fallback"]) == (30_025, 30_030, False)


@pytest.mark.parametrize("lead,precursor", [(0, False), (1, True), (8, True), (9, False)])
def test_a_precursor_is_a_weight_matrix_spike_1_to_8_steps_before_the_onset_step(lead, precursor):
    D = make_D(losses(jump=30_000), spikes=[(30_000 - lead, OUT, 2.3), (30_000 - 3, B0, 9.0)])
    on = sr.find_onset(D, 1_000, 31_000)
    assert on["onset_step"] == 30_000
    r = sr.rule2_collapse(D, D["weights"], on, 1_000)
    assert r["precursor"] is precursor and r["counts"]
    assert [x["lead"] for x in r["precursors"]] == ([lead] if precursor else [])
    assert r["at_onset"] == ({OUT: 2.3} if lead == 0 else {})
    every = sr.rule2_collapse(D, D["params"], on, 1_000)  # biases count only there
    assert sorted(x["lead"] for x in every["precursors"]) == sorted([3] + ([lead] if precursor else []))
    D["rms"][1, 30_000 - lead - 1] = 2.2999  # below 2.3
    assert not sr.rule2_collapse(D, D["weights"], on, 1_000)["precursor"]


def p_brute(spk, lo, hi):
    hits = [any(spk[t - 1] for t in range(s - 8, s)) for s in range(lo, hi + 1)]
    return sum(hits) / len(hits)


@pytest.mark.parametrize("run,counts", [(1_892, True), (1_893, False)])
def test_the_chance_rate_and_its_bound(run, counts):
    # onset step 21,008, 1,000 steps per epoch: s = 1,009 (the ninth step of epoch 2) to 20,008, 19,000 steps. A run
    # of k spike steps from 5,000 covers s = 5,001 to 5,000 + k + 7: 1,899 steps (p 0.09995) or 1,900 (p 0.1)
    on = {"onset_step": 21_008, "why": ""}
    D = make_D(losses(steps=25_000), spikes=[(t, W0, 2.5) for t in range(5_000, 5_000 + run)])
    r = sr.rule2_collapse(D, D["weights"], on, 1_000)
    assert r["chance_steps"] == [1_009, 20_008] and r["p_steps"] == 19_000 and r["p_hits"] == run + 7
    assert r["p"] == pytest.approx(p_brute(sr.spike_steps(D, D["weights"]), 1_009, 20_008)) and r["counts"] is counts
    early = sr.rule2_collapse(D, D["weights"], {"onset_step": 2_008}, 1_000)  # s from 1,009 to 1,008: none
    assert early["p"] is None and not early["counts"] and "undefined" in early["why"]
    assert sr.rule2_collapse(D, D["weights"], {"onset_step": 2_009}, 1_000)["p_steps"] == 1


def test_the_slower_precursor_blocks():
    # onset step 5,500, 1,000 steps per epoch: the pre-onset block is 4,500-5,499, then 3,500-4,499, 2,500-3,499,
    # 1,500-2,499; 500-1,499 starts before epoch 2 (step 1,001) and is dropped
    def slower(spikes):
        D = make_D(losses(steps=6_000), spikes=spikes)
        return sr.slower_precursor(D, D["weights"], 5_500, 1_000)

    s = slower([(5_000, W0, 2.5), (1_200, W0, 2.6), (4_000, W0, 2.4)])
    assert s["blocks_before"] == 3 and s["chance_bound"] == 2 / 4 and s["slower"] == [W0]
    assert s["matrices"][W0] == {"pre_onset_max": 2.5, "earlier_max": 2.4, "slower": True}
    assert slower([(5_000, W0, 2.5), (1_600, W0, 2.5)])["slower"] == []  # equal to an earlier block's maximum
    assert slower([(5_499, W0, 2.29)])["slower"] == []  # below 2.3
    assert slower([(4_499, W0, 2.5)])["slower"] == []  # in the block before the pre-onset block
    D = make_D(losses(steps=6_000))
    assert not sr.slower_precursor(D, D["weights"], 1_900, 1_000)["assessed"]  # 900-1,899 starts in epoch 1


def run_outcome(kind):
    if kind == "open":
        return {"status": sr.PENDING}
    return {"status": sr.DONE, "rule2": {"counts": kind != "no", "precursor": kind == "pre"}}


@pytest.mark.parametrize("kinds,verdict", [
    (("pre", "pre", "count"), sr.FOLLOW_UP), (("pre", "count", "count"), sr.SET_ASIDE),
    (("pre", "no", "no"), sr.UNTESTED), (("pre", "pre", "open"), sr.FOLLOW_UP),
    (("count", "count", "open"), sr.SET_ASIDE), (("no", "no", "open"), sr.UNTESTED),
    (("pre", "count", "open"), sr.PENDING), (("pre", "no", "open"), sr.PENDING), (("no", "open", "open"), sr.PENDING),
])
def test_rule2_verdict_over_the_replays(kinds, verdict):
    res = sr.rule2_e023({f"r{i}": run_outcome(k) for i, k in enumerate(kinds)}, "rule2")
    assert res["verdict"] == verdict and res["of"] == 3


def test_the_first_event_is_the_earlier_of_the_training_record_and_the_val_evaluation():
    vr = [{"epoch": e, "step": 9_765 * e, "auc": 0.8 if e < 5 else 0.5} for e in range(1, 8)]
    m = {"first_train_record_ge_068": {"epoch": 5, "step": 41_060, "loss": 0.69}, "low_auc_epochs": [5, 6, 7]}
    assert sr.first_event(m, vr) == {"step": 41_060, "by": "training record", "epoch": 5, "value": 0.69}
    m["first_train_record_ge_068"]["step"] = 48_826
    assert sr.first_event(m, vr)["step"] == 48_825 and sr.first_event(m, vr)["by"] == "val AUC"
    assert sr.first_event({"first_train_record_ge_068": None, "low_auc_epochs": []}, vr) is None


def test_train_intervals_restart_at_a_resume():
    rows = [{"kind": "train", "epoch": 0, "step": 250}, {"kind": "train", "epoch": 0, "step": 500},
            {"kind": "train", "epoch": 0, "step": 600},  # a graceful stop's partial record
            {"kind": "event", "event": "resume", "from_step": 600},
            {"kind": "train", "epoch": 0, "step": 850}, {"kind": "train", "epoch": 1, "step": 1250}]
    assert [(a, b) for a, b, _ in sr.train_intervals(rows, 1000)] == [(0, 250), (250, 500), (500, 600), (600, 850),
                                                                         (1000, 1250)]
    crash = rows[:2] + [{"kind": "train", "epoch": 0, "step": 750, "loss": 9.9},
                        {"kind": "event", "event": "resume", "from_step": 600}] + rows[4:]
    assert [(a, b) for a, b, _ in sr.train_intervals(crash, 1000)] == [(0, 250), (250, 500), (600, 850), (1000, 1250)]

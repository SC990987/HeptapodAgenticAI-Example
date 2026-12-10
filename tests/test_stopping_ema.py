"""Pure-function tests: the pylearn2 stopping rules and the weight EMAs (CPU, no data)."""
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from higgs import stopping
from higgs.ema import WeightEMA, ema_beta, ema_name

REPO = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- stopping rules
def test_pylearn2_2014_stops_at_the_nth_signal_across_resets():
    # patience 2: improve, plateau (signals at 4 and 5), improve (reset at 6), plateau (signals at 8 and 9)
    values = [1.0, 0.9, 0.9, 0.9, 0.9, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8]
    rp = stopping.replay(values, patience=2, rel=1e-5, rule="pylearn2_2014", max_signals=4)
    assert rp["countdowns"][:9] == [2, 2, 1, 0, -1, 2, 1, 0, -1]
    assert rp["first_trigger"] == 4 and rp["stop_epoch"] == 9  # 4th signal, counted across the reset at epoch 6
    assert rp["es"]["post2015"] == 8  # first signal at least 4 epochs after the first trigger (4 + 4)
    assert rp["bests"] == [1, 2, 6]
    # the default rule stops at the first signal
    assert stopping.replay(values, 2, 1e-5)["first_trigger"] == 4


def test_pylearn2_2014_never_stops_while_the_objective_keeps_improving():
    values = [1.0 - 0.01 * e for e in range(50)]
    rp = stopping.replay(values, patience=10, rel=1e-5, rule="pylearn2_2014", max_signals=3)
    assert rp["stop_epoch"] is None and rp["signals"] == 0 and rp["es"]["first_trigger"] is None
    # an improvement smaller than the relative threshold does not reset the countdown
    flat = [1.0] + [1.0 - 1e-7 * e for e in range(1, 20)]
    rp = stopping.replay(flat, patience=2, rel=1e-5, rule="pylearn2_2014", max_signals=3)
    assert rp["first_trigger"] == 3 and rp["stop_epoch"] == 5


def test_post2015_epoch_is_not_reached_when_signals_are_consecutive():
    # every epoch from the first trigger signals: the 2014 rule stops at T1 + N - 1, before T1 + N
    values = [1.0] + [1.0] * 20
    rp = stopping.replay(values, patience=2, rel=1e-5, rule="pylearn2_2014", max_signals=3)
    assert rp["first_trigger"] == 3 and rp["stop_epoch"] == 5 and rp["es"]["post2015"] is None


def test_replay_matches_the_e001_analysis_replay():
    path = REPO / "analysis" / "e001_curves.py"
    if not path.is_file():
        pytest.skip("analysis/e001_curves.py not present")
    spec = importlib.util.spec_from_file_location("e001_curves", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rng = np.random.default_rng(0)
    for _ in range(20):
        values = list(0.5 + 0.1 * np.exp(-np.arange(300) / 40) + 0.002 * rng.standard_normal(300))
        trig, cds, bests = mod.replay_es(values)
        rp = stopping.replay(values, 10, 1e-5, "pylearn2_2014", 200)
        assert (rp["first_trigger"], rp["countdowns"], rp["bests"]) == (trig, cds, bests)
        assert rp["signals"] == sum(c <= 0 for c in cds)
        assert rp["es"]["signals"] == min(200, rp["signals"])  # the 2014 counters stop at the rule's stop


@pytest.mark.parametrize("seed,signals,countdown,trigger", [(1, 30, -9, 67), (2, 42, -20, 92)])
def test_replay_of_e001_logs_gives_the_stop_signal_counts(seed, signals, countdown, trigger):
    run = REPO / "runs" / "baldi2014-dn-all-200" / f"e5ba492053-s{seed}"
    if not (run / "metrics.jsonl").is_file():
        pytest.skip("E001 run directories not present")
    vals = {}
    for line in (run / "metrics.jsonl").read_text().splitlines():  # read-only
        r = json.loads(line)
        if r.get("kind") == "eval" and r.get("split") == "val":
            vals[r["epoch"]] = r["objective"]
    rp = stopping.replay([vals[e] for e in range(1, 201)], 10, 1e-5, "pylearn2_2014", 200)
    assert (rp["signals"], rp["es"]["countdown"], rp["first_trigger"], rp["stop_epoch"]) == \
        (signals, countdown, trigger, None)


# ---------------------------------------------------------------- weight EMAs
def _reference(ws: list[torch.Tensor], beta: float) -> torch.Tensor:
    ref = ws[0].double().clone()
    for w in ws[1:]:
        ref += beta * (w.double() - ref)
    return ref


def test_ema_names_and_beta():
    assert [ema_name(k) for k in (1, 5, 20, 0.5)] == ["ema1", "ema5", "ema20", "ema0p5"]
    # paper protocol: alpha = 1 - 1/(k * 100000), applied as alpha**16 every 16 steps
    assert ema_beta(20, 100_000, 16) == pytest.approx(1 - (1 - 1 / 2e6) ** 16, rel=1e-9)
    assert ema_beta(1, 100_000, 1) == pytest.approx(1e-5, rel=1e-12)
    with pytest.raises(ValueError):
        ema_beta(0.5, 2, 1)  # a window of one step or less


def test_ema_matches_the_float64_recurrence_with_reanchoring():
    torch.manual_seed(0)
    p = [torch.nn.Parameter(torch.randn(30, 7)), torch.nn.Parameter(torch.randn(7))]
    ema = WeightEMA(p, [1, 5], steps_per_epoch=40, every_steps=4, start_step=0)
    history = [torch.cat([q.detach().reshape(-1) for q in p]).clone()]
    step = 0
    for epoch in range(6):
        for _ in range(40):
            with torch.no_grad():
                for q in p:
                    q.add_(0.01 * torch.randn_like(q) + 0.001)  # noise plus drift
            step += 1
            if ema.due(step):
                ema.update()
                history.append(torch.cat([q.detach().reshape(-1) for q in p]).clone())
        ema.reanchor()
    assert ema.updates == 6 * 40 // 4 == len(history) - 1
    for i, k in enumerate([1, 5]):
        ref = _reference(history, ema_beta(k, 40, 4))
        assert torch.allclose(ema.vector(i).double(), ref, atol=1e-6, rtol=0)
    # reanchoring changes the representation, not the averages
    before = [ema.vector(i).clone() for i in range(2)]
    with torch.no_grad():
        p[0].add_(0.3)
    ema.reanchor()
    assert all(torch.allclose(ema.vector(i), before[i], atol=1e-6) for i in range(2))


def test_ema_keeps_float32_precision_where_a_plain_lerp_freezes():
    # paper-like 20-epoch window (beta = 8e-6) on weights of size 1 that drift slowly: a plain float32
    # lerp loses every update (|w - ema| * beta is below half an ulp of 1.0); the anchored EMA does not
    p = [torch.nn.Parameter(torch.ones(1000))]
    spe = 100_000
    ema = WeightEMA(p, [20], steps_per_epoch=spe, every_steps=16)
    plain = p[0].detach().clone()
    beta = ema_beta(20, spe, 16)
    history = [p[0].detach().clone()]
    for epoch in range(4):
        for u in range(625):  # 10,000 steps per "epoch" to keep the test fast
            with torch.no_grad():
                p[0].add_(1e-6)  # slow drift: 2.5e-3 in total
            ema.update()
            plain.lerp_(p[0].detach(), beta)
            history.append(p[0].detach().clone())
        ema.reanchor()
    ref = _reference(history, beta)
    # what the EMA holds (anchor + resid, summed in float64); vector() rounds it to float32 only when read out
    held = ema.anchor.double() + ema.resid[0].double()
    err_anchored = float((held - ref).abs().max())
    err_plain = float((plain.double() - ref).abs().max())
    drift = float((ref - 1.0).abs().max())  # how far the true average moved: 2.4e-5
    assert drift > 1e-5
    assert err_anchored < 1e-3 * drift
    assert err_plain > 0.5 * drift  # the plain lerp barely moved


def test_ema_state_dict_round_trip_and_config_check():
    torch.manual_seed(1)
    p = [torch.nn.Parameter(torch.randn(5, 3))]
    ema = WeightEMA(p, [1, 20], steps_per_epoch=10, every_steps=2, start_step=7, start_epoch=3)
    with torch.no_grad():
        p[0].add_(1.0)
    ema.update()
    ema.best_raw_auc = 0.8
    sd = ema.state_dict()
    other = WeightEMA(p, [1, 20], steps_per_epoch=10, every_steps=2)
    other.load_state_dict(sd)
    assert (other.start_step, other.start_epoch, other.updates, other.best_raw_auc) == (7, 3, 1, 0.8)
    assert all(torch.equal(other.vector(i), ema.vector(i)) for i in range(2))
    with pytest.raises(ValueError, match="differs"):
        WeightEMA(p, [1, 5], steps_per_epoch=10, every_steps=2).load_state_dict(sd)
    assert ema.due(9) and not ema.due(8) and not ema.due(7)
    assert math.isclose(ema.betas[0], ema_beta(1, 10, 2))

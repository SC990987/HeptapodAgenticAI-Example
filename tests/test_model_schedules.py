import math

import pytest
import torch

from higgs.model import build_model, count_params
from higgs.schedules import lr_at, momentum_at

PAPER = {"activation": "tanh", "init": "paper", "init_std": {"first": 0.1, "hidden": 0.05, "output": 0.001}}


@pytest.mark.parametrize("n_in,widths,expected", [
    (28, [300] * 4, 279_901),    # the paper's "five-layer" DN ("279,901 parameters in the largest deep network")
    (28, [300] * 5, 370_201),    # "DN 6 layers"
    (28, [1000], 30_001),        # "a shallow network with only 30,001 parameters"
    (28, [10_000], 300_001),     # "The largest shallow network had 300,001 parameters"
    (28, [300], 9_001),          # Table 1 NN
    (21, [300] * 4, 277_801),    # low-level features
])
def test_parameter_counts_match_the_paper(n_in, widths, expected):
    assert count_params(build_model(n_in, {"widths": widths, **PAPER})) == expected


def test_paper_initialization():
    torch.manual_seed(0)
    m = build_model(28, {"widths": [300] * 4, **PAPER})
    lin = [b.linear for b in m.blocks]
    assert lin[0].weight.std().item() == pytest.approx(0.1, rel=0.05)
    assert lin[1].weight.std().item() == pytest.approx(0.05, rel=0.05)
    assert m.out.weight.std().item() == pytest.approx(0.001, rel=0.25)
    assert all(float(layer.bias.detach().abs().max()) == 0.0 for layer in lin + [m.out])


def test_variants_forward():
    x = torch.randn(8, 28)
    for cfg in ({"norm": "batch", "residual": True, "dropout": 0.1}, {"norm": "layer", "activation": "silu"},
                {"dropout_top": 0.5}):
        m = build_model(28, {"widths": [32, 32, 32], "init": "torch", **{"activation": "tanh", **cfg}})
        assert m(x).shape == (8,)
    with pytest.raises(ValueError):
        build_model(28, {"widths": [8], "activation": "nope"})


def test_paper_learning_rate_schedule():
    sched = {"kind": "exp_decay_per_step", "factor": 1.0000002, "min_lr": 1e-6}
    lr = lambda t: lr_at(t, 0, 0.05, sched, 100_000, 1000)  # noqa: E731
    assert lr(0) == 0.05
    assert lr(100_000) == pytest.approx(0.05 / 1.0000002 ** 100_000, rel=1e-12)  # one 10M-row epoch
    floor_step = math.log(0.05 / 1e-6) / math.log(1.0000002)  # about 54M steps (541 epochs)
    assert lr(int(floor_step) - 1000) > 1e-6 and lr(int(floor_step) + 1000) == 1e-6


def test_paper_momentum_schedule():
    sched = {"kind": "linear_epochs", "end": 0.99, "saturate_epochs": 200, "offset": 1}
    assert momentum_at(0, 0.9, sched) == pytest.approx(0.9 + 0.09 / 200)  # pylearn2 counts the pre-training monitor
    assert momentum_at(99, 0.9, sched) == pytest.approx(0.945)  # (99 + 1) / 200 of the way
    assert momentum_at(199, 0.9, sched) == pytest.approx(0.99)
    assert momentum_at(700, 0.9, sched) == pytest.approx(0.99)
    assert momentum_at(5, 0.9, {"kind": "constant"}) == 0.9


def test_cosine_with_warmup():
    sched = {"kind": "cosine", "warmup_epochs": 1, "min_lr": 1e-5}
    f = lambda t: lr_at(t, t // 10, 1e-3, sched, 10, 5)  # noqa: E731  10 steps/epoch, 5 epochs
    assert f(0) == pytest.approx(1e-4) and f(9) == pytest.approx(1e-3)
    assert f(50) == pytest.approx(1e-5) and f(10) > f(30) > f(45) > f(49) > 1e-5

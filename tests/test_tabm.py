"""model.kind tabm (E040; higgs.tabm): k MLPs sharing their weight matrices (CPU, synthetic data, seconds).

A TabM with one member and unit adapters computes the MLP of the same weights; member i is exactly the MLP whose
weight matrices are the shared ones with member i's adapters folded in, with member i's BatchNorm channels and output
layer, so the members never mix (their BatchNorm statistics included). The first adapter starts with random signs and
the others with 1. The training loss is the mean of the members' losses; the prediction is the logit of their mean
probability, finite for any logits. Weight decay applies to the weight matrices, the shared ones and the members'
output layer, as E035 decays its six, and not to the adapters, biases or BatchNorm parameters; their norms are
logged under the MLP's names. A run trains, reads its EMAs on
re-estimated BatchNorm statistics of the members' channels, writes each member's val AUC at the kept EMAs to
summary.json, and higgs.evaluate reproduces them; an interrupted run resumes bit-identically."""
import json
import math

import numpy as np
import pytest
import torch
import yaml

from labmind.config import load_config
from labmind.metrics import roc_auc

from higgs import train
from higgs.evaluate import evaluate_run
from higgs.model import MLP, build_model
from higgs.tabm import TabM, ensemble_logit, member_report

MLP_CFG = {"widths": [12, 10, 8], "activation": "silu", "norm": "batch", "dropout": 0.0, "init": "torch"}
TIMING = ("t", "samples_per_s", "evaluated_at", "session_seconds", "samples_per_second", "active_seconds")


def tabm(k: int, norm: str = "batch", seed: int = 0, **kw) -> TabM:
    torch.manual_seed(seed)
    return build_model(28, {**MLP_CFG, "norm": norm, "kind": "tabm", "k": k, **kw}).double()


def scramble_bn(model: torch.nn.Module, seed: int) -> None:
    """Running statistics and affine parameters far from their initial values, so that evaluation mode matters."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, torch.nn.BatchNorm1d):
                m.running_mean.copy_(torch.randn(m.running_mean.shape, generator=g, dtype=m.running_mean.dtype))
                m.running_var.copy_(torch.rand(m.running_var.shape, generator=g, dtype=m.running_var.dtype) + 0.5)
                m.weight.copy_(torch.rand(m.weight.shape, generator=g, dtype=m.weight.dtype) + 0.5)
                m.bias.copy_(torch.randn(m.bias.shape, generator=g, dtype=m.bias.dtype))


def member_as_mlp(model: TabM, i: int, norm: str) -> MLP:
    """Member ``i`` of ``model`` as a plain MLP: weight matrices W_l diag(r_{l,i}), member i's BatchNorm channels
    (statistics and affine parameters) and output layer."""
    mlp = build_model(28, {**MLP_CFG, "norm": norm}).double()
    with torch.no_grad():
        for blk, tb in zip(mlp.blocks, model.blocks):
            blk.linear.weight.copy_(tb.linear.weight * tb.adapter[i])
            blk.linear.bias.copy_(tb.linear.bias)
            if norm == "batch":
                d = blk.linear.out_features
                for name in ("weight", "bias", "running_mean", "running_var"):
                    getattr(blk.norm, name).copy_(getattr(tb.norm, name)[i * d:(i + 1) * d])
        mlp.out.weight.copy_(model.out_weight[i:i + 1])
        mlp.out.bias.copy_(model.out_bias[i:i + 1])
    return mlp


@pytest.mark.parametrize("norm", ["batch", "none"])
def test_one_member_with_unit_adapters_is_the_mlp_of_the_same_weights(norm):
    torch.manual_seed(1)
    mlp = build_model(28, {**MLP_CFG, "norm": norm}).double()
    scramble_bn(mlp, 2)
    model = tabm(1, norm)
    with torch.no_grad():
        for blk, tb in zip(mlp.blocks, model.blocks):
            tb.adapter.fill_(1.0)
            tb.linear.load_state_dict(blk.linear.state_dict())
            if norm == "batch":
                tb.norm.load_state_dict(blk.norm.state_dict())
        model.out_weight.copy_(mlp.out.weight)
        model.out_bias.copy_(mlp.out.bias)
    x = torch.randn(64, 28, dtype=torch.float64)
    for mode in ("train", "eval"):  # batch statistics, then running statistics
        mlp.train(mode == "train")
        model.train(mode == "train")
        assert torch.allclose(model(x), mlp(x), rtol=0, atol=1e-12), mode
        assert torch.allclose(model.member_logits(x)[:, 0], mlp(x), rtol=0, atol=1e-12), mode
    if norm == "batch":  # and the running statistics the training-mode pass fed are the MLP's
        for blk, tb in zip(mlp.blocks, model.blocks):
            assert torch.allclose(tb.norm.running_mean, blk.norm.running_mean, rtol=0, atol=1e-12)
            assert torch.allclose(tb.norm.running_var, blk.norm.running_var, rtol=0, atol=1e-12)


@pytest.mark.parametrize("norm", ["batch", "none"])
def test_each_member_is_its_own_mlp_and_the_members_never_mix(norm):
    k = 4
    model = tabm(k, norm, seed=3)
    scramble_bn(model, 4)
    with torch.no_grad():  # adapters away from 1, so that the members differ in every layer
        for tb in model.blocks[1:]:
            tb.adapter.copy_(torch.rand(tb.adapter.shape, dtype=tb.adapter.dtype) + 0.5)
    x = torch.randn(64, 28, dtype=torch.float64)
    model.eval()
    z = model.member_logits(x)
    for i in range(k):  # evaluation mode: member i's running statistics
        assert torch.allclose(z[:, i], member_as_mlp(model, i, norm).eval()(x), rtol=0, atol=1e-11), i
    # training mode: each member's BatchNorm normalizes its own channels over the batch, and feeds its own running
    # statistics: training-mode member i is training-mode MLP i, running statistics included
    mlps = [member_as_mlp(model, i, norm).train() for i in range(k)]
    model.train()
    z = model.member_logits(x)
    for i, mlp in enumerate(mlps):
        assert torch.allclose(z[:, i], mlp(x), rtol=0, atol=1e-11), i
        if norm == "batch":
            for blk, tb in zip(mlp.blocks, model.blocks):
                d = blk.linear.out_features
                assert torch.allclose(tb.norm.running_mean[i * d:(i + 1) * d], blk.norm.running_mean, atol=1e-12)
                assert torch.allclose(tb.norm.running_var[i * d:(i + 1) * d], blk.norm.running_var, atol=1e-12)
    # changing one member's first adapter moves that member's logits only, in training mode too
    before = model.member_logits(x).detach()
    with torch.no_grad():
        model.blocks[0].adapter[2].mul_(-0.5)
    after = model.member_logits(x).detach()
    assert not torch.allclose(after[:, 2], before[:, 2])
    keep = [0, 1, 3]
    assert torch.equal(after[:, keep], before[:, keep])


def test_the_first_adapter_starts_with_random_signs_and_the_others_with_one():
    model = tabm(4, seed=5)
    first = model.blocks[0].adapter
    assert set(first.unique().tolist()) == {-1.0, 1.0} and first.shape == (4, 28)
    assert len({tuple(r) for r in first.tolist()}) == 4  # the members' first adapters differ
    for tb in model.blocks[1:]:
        assert torch.equal(tb.adapter, torch.ones_like(tb.adapter))
    assert not torch.equal(tabm(4, seed=6).blocks[0].adapter, first)  # drawn from the seeded generator
    assert torch.equal(tabm(4, seed=5).blocks[0].adapter, first)
    bound = 1 / math.sqrt(8)  # each output layer as nn.Linear(8, 1) initializes its own
    assert model.out_weight.abs().max() <= bound and model.out_bias.abs().max() <= bound


def test_the_loss_is_the_mean_of_the_members_losses():
    model = tabm(4, seed=7)
    x, y = torch.randn(50, 28, dtype=torch.float64), torch.randint(0, 2, (50,)).double()
    model.train()  # batch statistics: every pass below computes the same logits
    loss = train.batch_loss(model, x, y)
    z = model.member_logits(x)
    each = [torch.nn.functional.binary_cross_entropy_with_logits(z[:, i], y) for i in range(4)]
    assert torch.allclose(loss, torch.stack(each).mean(), rtol=0, atol=1e-14)
    ens = torch.nn.functional.binary_cross_entropy_with_logits(ensemble_logit(z), y)
    assert not torch.allclose(loss, ens)  # not the loss of the mean prediction
    # soft targets (train.distill) enter every member's loss in the same way
    t = torch.rand(50, dtype=torch.float64)
    loss_t = train.batch_loss(model, x, t)
    each_t = [torch.nn.functional.binary_cross_entropy_with_logits(z[:, i], t) for i in range(4)]
    assert torch.allclose(loss_t, torch.stack(each_t).mean(), rtol=0, atol=1e-14)
    # the MLP's loss is unchanged: the binary cross-entropy of its logits
    torch.manual_seed(0)
    mlp = build_model(28, MLP_CFG).double()
    assert torch.equal(train.batch_loss(mlp, x, y), torch.nn.functional.binary_cross_entropy_with_logits(mlp(x), y))


def test_the_prediction_is_the_logit_of_the_members_mean_probability():
    model = tabm(4, seed=8).eval()
    x, y = torch.randn(200, 28, dtype=torch.float64), torch.randint(0, 2, (200,)).double()
    z = model.member_logits(x)
    p = torch.sigmoid(z).mean(1)
    assert torch.allclose(torch.sigmoid(model(x)), p, rtol=0, atol=1e-14)
    bce = -(y * p.log() + (1 - y) * (1 - p).log()).mean()  # what predict() reports as the val loss
    assert torch.allclose(torch.nn.functional.binary_cross_entropy_with_logits(model(x), y), bce, atol=1e-13)
    # stable for any logits: members at +-1000 and mixed signs
    zz = torch.tensor([[1000.0, 1000.0], [-1000.0, -1000.0], [1000.0, -1000.0], [30.0, -2.0]], dtype=torch.float64)
    lz = ensemble_logit(zz)
    assert torch.isfinite(lz).all()
    assert torch.allclose(torch.sigmoid(lz), torch.sigmoid(zz).mean(1), rtol=0, atol=1e-15)
    assert lz[0] > 600 and lz[1] < -600 and abs(float(lz[2])) < 1e-12


def test_weight_decay_applies_to_the_shared_matrices_and_the_members_output_layer_only():
    # as E035 decays its five hidden and its output weight matrices and nothing else (E040, Setup, amended 2026-12-18)
    model = tabm(4, seed=9).float()
    opt, l2_in_loss = train.make_optimizer(model, {"name": "adamw", "lr": 1e-3, "weight_decay": 0.02})
    names = {id(p): n for n, p in model.named_parameters()}
    # each group keeps model.parameters() order, in which TabM's own out_weight and out_bias come first
    decayed = [names[id(p)] for g in opt.param_groups if g["weight_decay"] > 0 for p in g["params"]]
    assert decayed == ["out_weight", "blocks.0.linear.weight", "blocks.1.linear.weight", "blocks.2.linear.weight"]
    assert [g["weight_decay"] for g in opt.param_groups] == [0.02, 0.0] and not l2_in_loss
    assert sorted(names[id(p)] for p in opt.param_groups[1]["params"]) == sorted(
        [f"blocks.{i}.{n}" for i in range(3) for n in ("adapter", "linear.bias", "norm.weight", "norm.bias")]
        + ["out_bias"])
    assert [names[id(p)] for p in model.weight_matrices()] == [
        "blocks.0.linear.weight", "blocks.1.linear.weight", "blocks.2.linear.weight", "out_weight"]
    # the L2 term (optim.l2_coeff) reads the same matrices
    assert torch.equal(train.l2_penalty(model), sum((p * p).sum() for p in model.weight_matrices()))
    with pytest.raises(ValueError, match="model.kind mlp only"):  # I006's split names the MLP's output layer
        train.make_optimizer(model, {"name": "adamw", "lr": 1e-3, "weight_decay": 0.02, "weight_decay_output": 0.08})


def test_the_weight_norms_name_the_shared_matrices_and_the_output_layer_as_the_mlps():
    from higgs.diagnostics import weight_norm_names, weight_norms

    model = tabm(4, seed=9).float()
    assert weight_norm_names(model) == ["weight_norm_h1", "weight_norm_h2", "weight_norm_h3", "weight_norm_out"]
    norms = weight_norms(model)
    assert list(norms) == weight_norm_names(model)
    with torch.no_grad():
        out, h2 = (float(torch.linalg.vector_norm(w)) for w in (model.out_weight, model.blocks[1].linear.weight))
    assert norms["weight_norm_out"] == pytest.approx(out, rel=1e-6)
    assert norms["weight_norm_h2"] == pytest.approx(h2, rel=1e-6)
    mlp = build_model(28, MLP_CFG)  # the MLP's names, from its nn.Linear layers
    assert weight_norm_names(mlp) == ["weight_norm_h1", "weight_norm_h2", "weight_norm_h3", "weight_norm_out"]


# ---------------------------------------------------------------- training runs (tiny_project)
RUN = {
    "experiment": {"name": "tabm-run"},
    "model": {"kind": "tabm", "k": 3, "widths": [16, 16], "activation": "silu", "norm": "batch", "dropout": 0.0,
              "init": "torch"},
    "optim": {"name": "adamw", "lr": 3.0e-3, "weight_decay": 2.0e-2, "betas": [0.9, 0.999], "l2_coeff": 0.0},
    "schedule": {"lr": {"kind": "cosine", "warmup_epochs": 1, "min_lr": 1.0e-5}, "momentum": None},
    "train": {"batch_size": 50, "max_epochs": 4, "select": "final", "ema_windows_epochs": [1, 2], "ema_every_steps": 2,
              "early_stopping": {"monitor": "val_loss", "patience": 10, "min_rel_improvement": 1.0e-5,
                                 "min_epochs": 4}},
    "runtime": {"device": "cpu", "log_every_steps": 5, "ema_eval_every_epochs": 1, "ema_keep_best": True,
                "ema_bn_reestimate_rows": 600},
}


def write_config(project, name: str, cfg: dict) -> str:
    base = yaml.safe_load((project / "configs" / "tiny.yaml").read_text())
    for key, value in cfg.items():
        base[key] = {**base.get(key, {}), **value} if isinstance(value, dict) and key != "schedule" else value
    path = project / "configs" / f"{name}.yaml"
    path.write_text(yaml.safe_dump(base))
    return str(path.relative_to(project))


def the_run(project, name: str):
    (d,) = (project / "runs" / name).iterdir()
    return d


def test_a_tabm_run_reads_its_emas_on_reestimated_statistics_and_reports_its_members(tiny_project, capsys):
    cfg = write_config(tiny_project, "tabm", RUN)
    assert train.main(["--config", cfg]) == 0
    out = capsys.readouterr().out
    d = the_run(tiny_project, "tabm-run")
    summary = json.loads((d / "summary.json").read_text())
    assert summary["params"] == sum(p.numel() for p in build_model(28, load_config(cfg)["model"]).parameters())
    assert summary["ema"]["bn_reestimate"]["rows"] == 600 and "re-estimated" in out
    t = summary["tabm"]
    assert t["k"] == 3 and set(t) == {"k", "final", "ema1_best", "ema2_best"}
    best = summary["ema"]["best"]
    for name in ("ema1", "ema2"):
        r = t[f"{name}_best"]
        assert r["epoch"] == best[name]["epoch"] and len(r["auc"]) == 3
        # the kept readout's AUC (float32 scores there, float64 member probabilities here: a near tie may swap)
        assert r["auc_ensemble"] == pytest.approx(best[name]["auc"], abs=1e-4)
        assert r["auc_member_mean"] == pytest.approx(np.mean(r["auc"])) and r["logit_spread"] > 0
        saved = torch.load(d / "checkpoints" / f"{name}_best.pt", weights_only=True)
        assert saved["bn_reestimate"]["rows"] == 600
        # higgs.evaluate reads the kept EMA: the readout's AUC, and the same members
        ev = evaluate_run(d, "val", checkpoint=f"{name}_best", device="cpu")
        assert ev["auc"] == pytest.approx(best[name]["auc"], abs=1e-12)
        assert ev["members"]["auc"] == pytest.approx(r["auc"], abs=1e-12)
    assert t["final"]["auc_ensemble"] == pytest.approx(summary["final_val_auc"], abs=1e-4)
    records = [json.loads(line) for line in (d / "metrics.jsonl").read_text().splitlines()]
    val = [r for r in records if r.get("split") == "val"]  # every val record has the three weight norms
    assert len(val) == 4 and all({"weight_norm_h1", "weight_norm_h2", "weight_norm_out"} <= r.keys() for r in val)
    assert "TabM members at ema1_best" in out
    # the members differ: their first adapters' random signs
    model = build_model(28, load_config(cfg)["model"])
    model.load_state_dict(torch.load(d / "checkpoints" / "ema1_best.pt", weights_only=True)["model"])
    assert len({tuple(r) for r in model.blocks[0].adapter.sign().tolist()}) == 3
    # member_report on the evaluation copy agrees with a direct computation
    from higgs.data import load_split
    xv, yv = load_split(load_config(cfg)["data"], "val")
    rep = member_report(model, torch.from_numpy(xv), yv)
    model.eval()
    with torch.no_grad():
        z = model.member_logits(torch.from_numpy(xv)).double().numpy()
    assert rep["auc"] == pytest.approx([roc_auc(yv, z[:, i]) for i in range(3)], abs=1e-12)


def test_an_interrupted_tabm_run_resumes_bit_identically(tiny_project):
    cfg = write_config(tiny_project, "tabm", RUN)
    assert train.main(["--config", cfg, "experiment.name=whole"]) == 0
    assert train.main(["--config", cfg, "experiment.name=parts", "+runtime.max_hours=1e-12"]) == 3  # stops at step 5
    assert train.main(["--config", cfg, "experiment.name=parts"]) == 0
    a, b = the_run(tiny_project, "whole"), the_run(tiny_project, "parts")
    for f in sorted(p.name for p in (a / "checkpoints").iterdir()):
        sa = torch.load(a / "checkpoints" / f, weights_only=False)
        sb = torch.load(b / "checkpoints" / f, weights_only=False)
        assert_same(sa, sb, f)
    for f in ("val.json", "val@ema1.json", "val@ema2.json"):
        ja, jb = json.loads((a / "eval" / f).read_text()), json.loads((b / "eval" / f).read_text())
        assert {k: v for k, v in ja.items() if k not in TIMING} == {k: v for k, v in jb.items() if k not in TIMING}
    sa, sb = (json.loads((x / "summary.json").read_text()) for x in (a, b))
    assert sa["tabm"] == sb["tabm"] and sa["ema"] == sb["ema"]


def assert_same(x, y, where: str) -> None:
    """Equal tensors (bit for bit) and values, recursively; timing fields and Python's own random state skipped."""
    if isinstance(x, torch.Tensor):
        assert isinstance(y, torch.Tensor) and torch.equal(x, y), where
    elif isinstance(x, dict):
        keys = {k for k in x if k not in TIMING and k != "python"}
        assert keys == {k for k in y if k not in TIMING and k != "python"}, where
        for k in keys:
            assert_same(x[k], y[k], f"{where}.{k}")
    elif isinstance(x, (list, tuple)):
        assert len(x) == len(y), where
        for i, (u, v) in enumerate(zip(x, y)):
            assert_same(u, v, f"{where}[{i}]")
    elif isinstance(x, np.ndarray):
        assert np.array_equal(x, y), where
    else:
        assert x == y, where

"""model.kind (higgs.model.build_model): the default builds the MLP exactly as before, the other kinds are refused what
they do not have, and higgs.train refuses, before any run directory exists, the runtime and optimizer keys that name
the MLP's layers and a null learning rate (CPU, seconds). tests/test_configs.py checks that no config but E034's,
E040's and E041's sets the key and that every other run id is unchanged."""
import pytest
import torch
import yaml

from higgs import train
from higgs.model import MLP, MODEL_KINDS, build_model, init_weights, model_kind

PAPER = {"widths": [300, 300, 300, 300], "activation": "tanh", "init": "paper",
         "init_std": {"first": 0.1, "hidden": 0.05, "output": 0.001}, "norm": "none", "dropout": 0.0,
         "dropout_top": 0.0, "residual": False}
MODERN = {**PAPER, "widths": [512] * 5, "activation": "silu", "init": "torch", "norm": "batch"}
TABM = {**MODERN, "kind": "tabm", "k": 4}
OBJ = {"kind": "objformer", "width": 64, "depth": 4, "heads": 4, "ffn_mult": 4, "pair_bias": None, "activation": "gelu",
       "norm": "layer", "dropout": 0.0, "init": "torch", "widths": None, "init_std": None, "dropout_top": None,
       "residual": None}


def old_build_model(n_in, cfg_model):
    """higgs.model.build_model before model.kind existed (git show 5013dca:src/higgs/model.py)."""
    model = MLP(n_in, list(cfg_model["widths"]), activation=cfg_model.get("activation", "tanh"),
                norm=cfg_model.get("norm", "none"), dropout=float(cfg_model.get("dropout", 0.0)),
                dropout_top=float(cfg_model.get("dropout_top", 0.0)),
                residual=bool(cfg_model.get("residual", False)))
    init_weights(model, cfg_model)
    return model


@pytest.mark.parametrize("cfg_model", [PAPER, MODERN, {**MODERN, "kind": None}, {**MODERN, "kind": "mlp"},
                                       {**PAPER, "residual": True, "norm": "layer", "dropout": 0.1}])
def test_without_model_kind_the_mlp_is_built_as_before(cfg_model):
    torch.manual_seed(11)
    new = build_model(28, cfg_model)
    after_new = torch.get_rng_state()
    torch.manual_seed(11)
    old = old_build_model(28, {k: v for k, v in cfg_model.items() if k != "kind"})
    assert torch.equal(torch.get_rng_state(), after_new)  # the same random numbers drawn
    assert type(new) is MLP and new.state_dict().keys() == old.state_dict().keys()
    assert all(torch.equal(a, b) for a, b in zip(new.state_dict().values(), old.state_dict().values()))
    assert model_kind(cfg_model) == "mlp"


@pytest.mark.parametrize("cfg_model", [PAPER, MODERN, TABM, OBJ, {**OBJ, "pair_bias": {"widths": [64, 64]}}])
def test_every_kind_builds_on_the_meta_device_without_drawing_random_numbers(cfg_model):
    # what train.ema_bn_choice_missing and higgs.distill rely on
    before = torch.get_rng_state()
    with torch.device("meta"):
        model = build_model(28, cfg_model)
    assert torch.equal(torch.get_rng_state(), before)
    assert all(p.is_meta for p in model.parameters())


def test_unknown_kinds_and_keys_of_other_kinds_are_refused():
    assert MODEL_KINDS == ("mlp", "tabm", "objformer")
    with pytest.raises(ValueError, match="model.kind must be one of"):
        build_model(28, {**MODERN, "kind": "resnet"})
    for cfg_model, key in (({**MODERN, "k": 4}, "model.k"), ({**MODERN, "depth": 4}, "model.depth"),
                           ({**TABM, "width": 64}, "model.width"), ({**TABM, "pair_bias": {"widths": [8]}},
                                                                     "model.pair_bias"),
                           ({**OBJ, "k": 4}, "model.k")):
        with pytest.raises(ValueError, match=key):
            build_model(28, cfg_model)
    with pytest.raises(ValueError, match="model.k"):
        build_model(28, {**MODERN, "kind": "tabm"})  # no k
    for bad in ({"k": 0}, {"k": 2.0}, {"norm": "layer"}, {"residual": True}, {"init": "paper"}):
        with pytest.raises(ValueError):
            build_model(28, {**TABM, **bad})


def write(project, name: str, model: dict, **sections) -> str:
    cfg = yaml.safe_load((project / "configs" / "tiny.yaml").read_text())
    cfg["experiment"] = {"name": name}
    cfg["model"] = model
    cfg["optim"] = {"name": "adamw", "lr": 1.0e-3, "weight_decay": 0.02}
    for key, value in sections.items():
        cfg[key] = {**(cfg.get(key) or {}), **value}
    path = project / "configs" / f"{name}.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return str(path.relative_to(project))


SMALL_TABM = {**TABM, "widths": [8], "k": 2}
SMALL_OBJ = {**OBJ, "width": 8, "depth": 1, "heads": 2, "ffn_mult": 1}


@pytest.mark.parametrize("model", [SMALL_TABM, SMALL_OBJ], ids=["tabm", "objformer"])
def test_keys_that_name_the_mlps_layers_and_a_null_lr_are_refused_before_a_run_opens(tiny_project, model):
    cases = [
        ({"runtime": {"diagnostics": True}}, "runtime.diagnostics"),
        ({"optim": {"weight_decay_output": 0.08}}, "weight_decay_hidden, _output and _schedule"),
        ({"optim": {"weight_decay_schedule": "corrected"}}, "weight_decay_hidden, _output and _schedule"),
        ({"optim": {"lr": None}}, "optim.lr is null"),
    ]
    for i, (sections, message) in enumerate(cases):
        cfg = write(tiny_project, f"refused-{i}", model, **sections)
        with pytest.raises(ValueError, match=message):
            train.main(["--config", cfg])
        assert not (tiny_project / "runs" / f"refused-{i}").exists()
    # the MLP keeps runtime.diagnostics and the I006 keys; a null rate is refused for it too
    mlp = {**MODERN, "widths": [8]}
    cfg = write(tiny_project, "mlp-null-lr", mlp, optim={"lr": None})
    with pytest.raises(ValueError, match="optim.lr is null"):
        train.main(["--config", cfg])
    cfg = write(tiny_project, "mlp-split", mlp, optim={"weight_decay_output": 0.08},
                train={"max_epochs": 1}, runtime={"diagnostics": True})
    assert train.main(["--config", cfg]) == 0

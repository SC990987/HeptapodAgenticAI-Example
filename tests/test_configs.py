"""Configs of E004 (dn6_all_published), of the modern screen (E006-E010) and of the I002 screen (E011-E016, queue q008):
resolved values, the keys each differs in from its parent, run-id hashes, and the cosine schedule over a whole run
(CPU, no data, no training)."""
import importlib.util
import sys
from pathlib import Path

import pytest
import torch

from labmind.checkpoint import CheckpointManager
from labmind.config import config_hash, diff_configs, get_path, load_config, load_yaml

from higgs import data
from higgs.ema import ema_name
from higgs.model import build_model, count_params
from higgs.schedules import lr_at

REPO = Path(__file__).resolve().parents[1]


def cfg(rel: str, overrides=()) -> dict:
    return load_config(REPO / "configs" / rel, list(overrides))


def changed(a: dict, b: dict) -> set[str]:
    """Dotted keys whose values differ between two resolved configs, run-id keys and the others alike."""
    return set(diff_configs([a, b], include_non_semantic=True))


# ---------------------------------------------------------------- run ids
@pytest.mark.parametrize("rel,overrides,expected", [
    # E002/E003: the continuations of E001's runs (runs/baldi2014-dn-all-published/21642f2c1e-s1..s5)
    ("baldi2014/dn_all_published.yaml", ["train.init_from=runs/baldi2014-dn-all-200/e5ba492053-s{seed}"],
     "21642f2c1e"),
    ("baldi2014/dn_all_200.yaml", [], "e5ba492053"),  # E001/E003
    ("baldi2014/dn_all_released.yaml", ["experiment.name=calibrate", "train.max_epochs=3"], "3ec2472cc5"),  # q002
    ("smoke.yaml", [], "6a019940f9"),  # q001
])
def test_configs_with_runs_keep_their_run_ids(rel, overrides, expected):
    assert config_hash(cfg(rel, overrides)) == expected


@pytest.mark.parametrize("rel,expected", [
    ("baldi2014/dn6_all_published.yaml", "0e71ceec0f"),  # E004, queue q007
    ("modern/mlp_adamw.yaml", "2e42d05b76"),  # E006 (train.select: final), queue q006
    ("modern/mlp_adamw_lr1e-3.yaml", "f036f28c2c"),  # E007
    ("modern/mlp_adamw_lr4e-3.yaml", "b3b31322e2"),  # E007
    ("modern/mlp_adamw_8x512.yaml", "313046bbf4"),  # E008
    ("modern/mlp_adamw_120ep.yaml", "6f10c8bd25"),  # E009
    ("modern/mlp_adamw_5x1024_lr1e-3.yaml", "da618b206c"),  # E010
    ("modern/i002_control.yaml", "427d380b5e"),  # E011, queue q008
    ("modern/i002_wd1e-3.yaml", "5684e72559"),  # E012
    ("modern/i002_wd1e-2.yaml", "352ab05af7"),  # E013
    ("modern/i002_wd2e-2.yaml", "87a97516e5"),  # E014
    ("modern/i002_dropout0.1.yaml", "8ee4930a6d"),  # E015
    ("modern/i002_dropout0.2.yaml", "ead20ff4ea"),  # E016
])
def test_queued_configs_have_the_run_ids_in_their_queues(rel, expected):
    # q006, q007 and q008 were written against these ids (and analysis/e004_test_readout.py and
    # analysis/i002_screen_readout.py name their runs by them): an edit that changes a run id must come with new queue
    # entries and a new readout
    assert config_hash(cfg(rel)) == expected


# ---------------------------------------------------------------- E004: dn6_all_published
def test_dn6_all_published_is_dn_all_published_with_five_hidden_layers():
    pub, dn6 = cfg("baldi2014/dn_all_published.yaml"), cfg("baldi2014/dn6_all_published.yaml")
    assert changed(pub, dn6) == {"experiment.name", "benchmark", "model.widths", "runtime.snapshot_every_epochs",
                                 "runtime.keep_snapshots"}
    assert set(diff_configs([pub, dn6])) == {"model.widths"}  # the only difference that enters the run id
    assert dn6["experiment"]["name"] == "baldi2014-dn6-all-published" and dn6["benchmark"] == "higgs_baldi2014:dn6_all"
    assert dn6["model"]["widths"] == [300] * 5 and count_params(build_model(28, dn6["model"])) == 370_201
    # the network, optimizer, schedules and data of the paper's DN 6 layers (dn6_all.yaml)
    six = cfg("baldi2014/dn6_all.yaml")
    assert all(dn6[k] == six[k] for k in ("data", "model", "optim", "schedule", "eval"))


def test_dn6_all_published_has_the_stopping_and_ema_keys_of_dn_all_published():
    pub, dn6 = cfg("baldi2014/dn_all_published.yaml"), cfg("baldi2014/dn6_all_published.yaml")
    for key in ("train.max_epochs", "train.batch_size", "train.init_from", "train.early_stopping", "train.select",
                "train.final_test", "train.ema_windows_epochs", "train.ema_every_steps",
                "runtime.ema_eval_every_epochs"):
        assert get_path(dn6, key) == get_path(pub, key), key
    tr = dn6["train"]
    es = tr["early_stopping"]
    assert (es["rule"], es["monitor"], es["max_stop_signals"], es["min_epochs"], es["patience"],
            es["min_rel_improvement"]) == ("pylearn2_2014", "val_objective", 200, 0, 10, 1.0e-5)
    assert (tr["max_epochs"], tr["init_from"], tr["select"], tr["batch_size"]) == (1000, None, "final", 100)
    assert (tr["ema_windows_epochs"], tr["ema_every_steps"], dn6["runtime"]["ema_eval_every_epochs"]) == \
        ([1, 5, 20], 16, 5)
    assert (dn6["runtime"]["snapshot_every_epochs"], dn6["runtime"]["keep_snapshots"]) == (10, 100)


def test_dn6_snapshot_settings_keep_every_snapshot_to_epoch_1000(tmp_path):
    rt = cfg("baldi2014/dn6_all_published.yaml")["runtime"]
    every, keep = rt["snapshot_every_epochs"], rt["keep_snapshots"]
    ckpt = CheckpointManager(tmp_path, keep_snapshots=keep)
    # train.py saves last.pt at every epoch end and links it as epoch_XXXX.pt when the epoch is a multiple of
    # snapshot_every_epochs; the epochs in between only replace last.pt
    for epoch in range(every, 1001, every):
        ckpt.save({"epoch": torch.tensor(epoch)}, snapshot_epoch=epoch)
    snaps = sorted(p.name for p in tmp_path.glob("epoch_*.pt"))
    assert snaps == [f"epoch_{e:04d}.pt" for e in range(10, 1001, 10)]  # all 100, none pruned
    for e in (180, 200, 850, 870):  # E005's noisy pair, and an annealed pair 20 epochs apart
        assert int(torch.load(tmp_path / f"epoch_{e:04d}.pt", weights_only=True)["epoch"]) == e
    ckpt.save({"epoch": torch.tensor(1010)}, snapshot_epoch=1010)  # a 101st would drop the oldest
    assert not (tmp_path / "epoch_0010.pt").exists() and (tmp_path / "epoch_1010.pt").exists()


def test_e004_readout_names_the_runs_of_dn6_all_published():
    path = REPO / "analysis" / "e004_test_readout.py"
    if not path.is_file():
        pytest.skip("analysis/e004_test_readout.py not present")
    spec = importlib.util.spec_from_file_location("e004_test_readout", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    h = config_hash(cfg("baldi2014/dn6_all_published.yaml"))
    assert mod.RUNS == {f"s{i}": f"baldi2014-dn6-all-published/{h}-s{i}" for i in range(1, 6)}


# ---------------------------------------------------------------- the modern screen, E006-E010
MODERN = {  # file: (experiment.name, the keys it changes against mlp_adamw.yaml besides experiment.name)
    "mlp_adamw_lr1e-3.yaml": ("modern-mlp-adamw-lr1e-3", {"optim.lr": 1.0e-3}),  # E007
    "mlp_adamw_lr4e-3.yaml": ("modern-mlp-adamw-lr4e-3", {"optim.lr": 4.0e-3}),  # E007
    "mlp_adamw_8x512.yaml": ("modern-mlp-adamw-8x512", {"model.widths": [512] * 8}),  # E008
    "mlp_adamw_120ep.yaml": ("modern-mlp-adamw-120ep",  # E009
                             {"train.max_epochs": 120, "train.early_stopping.min_epochs": 120}),
    "mlp_adamw_5x1024_lr1e-3.yaml": ("modern-mlp-adamw-5x1024-lr1e-3",  # E010
                                     {"model.widths": [1024] * 5, "optim.lr": 1.0e-3}),
}


def test_modern_control_is_e006_as_registered():
    c = cfg("modern/mlp_adamw.yaml")
    assert c["experiment"]["name"] == "modern-mlp-adamw"
    assert c["train"]["select"] == "final"  # the registered metric: the final weights, no selection over epochs
    assert (c["model"]["widths"], c["model"]["activation"], c["model"]["init"], c["model"]["norm"],
            c["model"]["residual"], c["model"]["dropout"]) == ([512] * 5, "silu", "torch", "none", False, 0.0)
    o = c["optim"]
    assert (o["name"], o["lr"], o["betas"], o["weight_decay"], o["l2_coeff"]) == \
        ("adamw", 2.0e-3, [0.9, 0.999], 1.0e-4, 0.0)
    s = c["schedule"]["lr"]
    assert (s["kind"], s["warmup_epochs"], s["min_lr"]) == ("cosine", 1, 1.0e-5) and "total_epochs" not in s
    t = c["train"]
    assert (t["batch_size"], t["max_epochs"], t["early_stopping"]["min_epochs"]) == (1024, 40, 40)
    d = c["data"]  # full protocol data: train rows [0, 10M), the whole 500k validation split
    assert (d["protocol"], d["features"], d["train_limit"], d["val_limit"]) == ("paper", "all", None, None)


@pytest.mark.parametrize("name", sorted(MODERN))
def test_modern_arm_differs_from_the_control_only_in_its_keys(name):
    exp, keys = MODERN[name]
    control, arm = cfg("modern/mlp_adamw.yaml"), cfg(f"modern/{name}")
    assert changed(control, arm) == {"experiment.name", *keys}
    assert arm["experiment"]["name"] == exp
    for key, value in keys.items():
        got = get_path(arm, key)
        assert got == value and type(got) is type(value), key  # floats, not strings such as "1e-3"


def test_width_arm_differs_from_the_lr_1e3_arm_only_in_width():
    # E010 compares 5x1024 with E007's 1e-3 arm, not with the control
    lr1, wide = cfg("modern/mlp_adamw_lr1e-3.yaml"), cfg("modern/mlp_adamw_5x1024_lr1e-3.yaml")
    assert changed(lr1, wide) == {"experiment.name", "model.widths"}


@pytest.mark.parametrize("name,params", [("mlp_adamw.yaml", 1_065_985), ("mlp_adamw_8x512.yaml", 1_853_953),
                                         ("mlp_adamw_5x1024_lr1e-3.yaml", 4_229_121)])
def test_modern_parameter_counts_match_the_records(name, params):
    assert count_params(build_model(28, cfg(f"modern/{name}")["model"])) == params


@pytest.mark.parametrize("name,epochs", [("mlp_adamw.yaml", 40), ("mlp_adamw_120ep.yaml", 120)])
def test_cosine_spans_the_whole_run_and_reaches_min_lr_at_the_last_step(name, epochs):
    c = cfg(f"modern/{name}")
    sched, base, max_epochs = c["schedule"]["lr"], c["optim"]["lr"], c["train"]["max_epochs"]
    rows = data.split_rows(c["data"], "train", data.N_ROWS)
    spe = (rows.stop - rows.start) // c["train"]["batch_size"]  # train.py: n // batch_size, last batch dropped
    assert max_epochs == epochs and spe == 9765

    def lr(step: int) -> float:  # as train.py calls it before optimizer step `step` (0-based)
        return lr_at(step, step // spe, base, sched, spe, max_epochs)

    total = spe * max_epochs
    assert lr(0) == pytest.approx(base / spe) and lr(spe - 1) == pytest.approx(base)  # one warm-up epoch
    assert lr(spe + (total - spe) // 2) == pytest.approx((base + sched["min_lr"]) / 2, rel=1e-5)  # midpoint
    last = lr(total - 1)  # the run's last optimizer step
    assert sched["min_lr"] <= last == pytest.approx(sched["min_lr"], rel=1e-9)
    assert lr(total) == sched["min_lr"]
    if epochs == 120:  # not the 40-epoch schedule: at the end of epoch 40 the lr is still about 0.76 x 2e-3
        assert lr(40 * spe - 1) == pytest.approx(0.759 * base, rel=1e-2)


# ---------------------------------------------------------------- the I002 screen, E011-E016 (queue q008)
I002 = {  # file: (record, experiment.name, run-id hash, the key it changes against i002_control.yaml)
    "i002_control.yaml": ("E011", "i002-control", "427d380b5e", {}),
    "i002_wd1e-3.yaml": ("E012", "i002-wd1e-3", "5684e72559", {"optim.weight_decay": 1.0e-3}),
    "i002_wd1e-2.yaml": ("E013", "i002-wd1e-2", "352ab05af7", {"optim.weight_decay": 1.0e-2}),
    "i002_wd2e-2.yaml": ("E014", "i002-wd2e-2", "87a97516e5", {"optim.weight_decay": 2.0e-2}),
    "i002_dropout0.1.yaml": ("E015", "i002-dropout01", "8ee4930a6d", {"model.dropout": 0.1}),
    "i002_dropout0.2.yaml": ("E016", "i002-dropout02", "ead20ff4ea", {"model.dropout": 0.2}),
}
I002_ORDER = list(I002)  # the queue's order within each seed


def test_i002_control_is_e007_lr4e3_with_two_weight_emas():
    lr4, ctl = cfg("modern/mlp_adamw_lr4e-3.yaml"), cfg("modern/i002_control.yaml")
    assert changed(lr4, ctl) == {"experiment.name", "train.ema_windows_epochs"}
    assert set(diff_configs([lr4, ctl])) == {"train.ema_windows_epochs"}  # the only difference in the run id
    assert ctl["experiment"]["name"] == "i002-control" and ctl["train"]["ema_windows_epochs"] == [1, 5]
    # train.py's defaults apply: an EMA update every 16 steps, a validation readout every 5 epochs (and at new bests
    # and the stop); the readout reads eval/val@ema1.json and val@ema5.json
    assert "ema_every_steps" not in ctl["train"] and "ema_eval_every_epochs" not in ctl["runtime"]
    assert [ema_name(k) for k in ctl["train"]["ema_windows_epochs"]] == ["ema1", "ema5"]
    o, t, m = ctl["optim"], ctl["train"], ctl["model"]
    assert (o["name"], o["lr"], o["weight_decay"], m["dropout"], m["dropout_top"]) == ("adamw", 4.0e-3, 1.0e-4, 0.0, 0.0)
    assert (t["batch_size"], t["max_epochs"], t["early_stopping"]["min_epochs"], t["select"]) == (1024, 40, 40, "final")
    d = ctl["data"]  # full protocol data, as E007
    assert (d["protocol"], d["features"], d["train_limit"], d["val_limit"]) == ("paper", "all", None, None)


@pytest.mark.parametrize("name", I002_ORDER[1:])
def test_i002_arm_differs_from_the_control_only_in_its_key(name):
    _, exp, _, keys = I002[name]
    control, arm = cfg("modern/i002_control.yaml"), cfg(f"modern/{name}")
    assert changed(control, arm) == {"experiment.name", *keys}
    assert arm["experiment"]["name"] == exp
    for key, value in keys.items():
        got = get_path(arm, key)
        assert got == value and type(got) is type(value), key  # floats, not strings such as "1e-3"


def test_q008_runs_the_six_configs_by_seed_with_their_run_ids():
    q = load_yaml(REPO / "queue" / "q008-i002-screen.yaml")
    assert q["name"] == "q008-i002-screen" and q["estimated_hours"] > 0
    runs = q["runs"]
    assert [(e["config"], e["seeds"]) for e in runs] == [(f"configs/modern/{n}", [s]) for s in (1, 2, 3)
                                                          for n in I002_ORDER]
    for e in runs:
        rec, exp, h, _ = I002[Path(e["config"]).name]
        assert e["record"].startswith(f"{rec}-") and (REPO / "memory" / "experiments" / f"{e['record']}.md").is_file()
        assert f"{exp}/{h}-s{e['seeds'][0]}" in e["note"] and not e.get("overrides")


def test_i002_readout_names_the_queued_runs():
    path = REPO / "analysis" / "i002_screen_readout.py"
    spec = importlib.util.spec_from_file_location("i002_screen_readout", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # its dataclass looks the module up
    spec.loader.exec_module(mod)
    for name, (rec, exp, h, _) in I002.items():
        c = cfg(f"modern/{name}")
        assert (mod.ARMS[rec].name, mod.ARMS[rec].hash) == (c["experiment"]["name"], config_hash(c)) == (exp, h)
    for rec, exp in (("E017", "i002-symmetry"), ("E018", "i002-cutout")):  # code arms, queue q009: by name only
        assert (mod.ARMS[rec].name, mod.ARMS[rec].hash) == (exp, None)
    for arm in mod.ARMS.values():
        assert (REPO / "memory" / "experiments" / f"{arm.record}.md").is_file() and arm.record.startswith(arm.key)
    h4 = config_hash(cfg("modern/mlp_adamw_lr4e-3.yaml"))
    assert mod.E007_RUNS == {s: f"modern-mlp-adamw-lr4e-3/{h4}-s{s}" for s in (1, 2)}
    assert mod.EMAS == tuple(ema_name(k) for k in cfg("modern/i002_control.yaml")["train"]["ema_windows_epochs"])

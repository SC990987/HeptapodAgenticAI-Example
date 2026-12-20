"""Configs of E004 (dn6_all_published), of the modern screen (E006-E010), of the I002 screen (E011-E016, queue q008;
the run ids of E017-E018, queue q009), of the I002 confirmation (E019-E021, queue q010), of I002's final model (E022,
queue q011), of I003's screen (E023-E027, queue q012): resolved values, the keys each differs in from its parent,
run-id hashes, and the cosine schedule over a whole run; I003's final model (E028) and its weight-decay arm (E029),
queue q013; I006's screen (E035-E039, queue q014): the control's training hash, the decay keys each arm sets, the
optimizer groups they build, the queue's order and the readout's runs; E032's distillation config (queue q015): E028's
with the three train.distill keys, its teachers E028's runs, and no other config with the key; E040's TabM, E034's
object transformer, its learning-rate checks and E041's pair biases (queue q016, stage 1): E035's recipe with the
model.kind keys, the checks' ten-epoch cosine, and no other config with model.kind; E034's and E041's screens (queue
q018): the rate the checks selected (2e-3, the same in both), no config left with a null rate, and the queue's
seed-major order with its run ids; I007's screen (E042-E044, queue q017): the control's runtime keys and E035's training
hash, F3's data key, no other config with I007's keys, the queue's order and the readout's runs; E049's two sizes and
E050's seeds (queue q020): each size is E041's config with its model keys and nothing else, at its parameters and
multiply-adds per event, E050's seeds train E041's config unchanged, the queue's order and the readout's runs; every
config's run id, frozen; every config loads, and those of BatchNorm networks with weight EMAs state how the EMAs are
read (I005) (CPU, no data, no training)."""
import importlib.util
import re
import sys
from pathlib import Path

import pytest
import torch

from labmind.checkpoint import CheckpointManager
from labmind.config import config_hash, diff_configs, get_path, load_config, load_yaml

from higgs import data, distill, train
from higgs.ema import batchnorm_layers, ema_name
from higgs.evaluate import checkpoint_file
from higgs.model import build_model, count_params, model_kind
from higgs.objformer import ObjectTransformer
from higgs.schedules import lr_at
from higgs.tabm import TabM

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
    ("modern/i002_symmetry.yaml", "94f061ec2c"),  # E017, queue q009
    ("modern/i002_cutout.yaml", "c388524511"),  # E018
    ("modern/i002_wd2e-2_120ep.yaml", "e436bf34ef"),  # E019, queue q010
    ("modern/i002_wd4e-2.yaml", "c7116377e7"),  # E020
    ("modern/i002_wd2e-2_symmetry.yaml", "5d777b19e9"),  # E021
    ("modern/i002_final.yaml", "e436bf34ef"),  # E022, queue q011: E019's training hash
    ("modern/i003_replay_dropout01.yaml", "8ee4930a6d"),  # E023, queue q012: E015's training hash
    ("modern/i003_replay_wd4e-2.yaml", "c7116377e7"),  # E023: E020's
    ("modern/i003_replay_final.yaml", "e436bf34ef"),  # E023: E022's
    ("modern/i003_control_8x512.yaml", "313046bbf4"),  # E023: E008's
    ("modern/i003_dropout01_ln.yaml", "e195d658fc"),  # E024, bed A
    ("modern/i003_wd4e-2_ln.yaml", "e70557712c"),  # E024, bed C
    ("modern/i003_wd2e-2_ln.yaml", "489c1e4dce"),  # E024, bed D
    ("modern/i003_dropout01_bn.yaml", "a19bd4bd39"),  # E025
    ("modern/i003_wd4e-2_bn.yaml", "66abf80829"),
    ("modern/i003_wd2e-2_bn.yaml", "92e932d6a4"),
    ("modern/i003_dropout01_b2.yaml", "4bebfc40a5"),  # E026
    ("modern/i003_wd4e-2_b2.yaml", "d496aa2a64"),
    ("modern/i003_wd2e-2_b2.yaml", "5cbf7157a0"),
    ("modern/i003_8x512_ln_res.yaml", "a21b1de519"),  # E027, bed B
    ("modern/i003_final.yaml", "1732524321"),  # E028, queue q013
    ("modern/i003_final_wd4e-2.yaml", "ece0601371"),  # E029, queue q013
    ("modern/i006_control.yaml", "92e932d6a4"),  # E035, queue q014: bed D's training hash (E025's i003_wd2e-2_bn)
    ("modern/i006_wd8e-2.yaml", "4217e69737"),  # E036
    ("modern/i006_wd8e-2_hidden.yaml", "4423402d14"),  # E037
    ("modern/i006_wd8e-2_output.yaml", "6e0fb7724f"),  # E038
    ("modern/i006_adamc_hidden.yaml", "f73812f3cc"),  # E039
    ("modern/i007_control.yaml", "92e932d6a4"),  # E042, queue q017: E035's training hash
    ("modern/i007_drop_val_twins.yaml", "e21f9a8fbb"),  # E043
])
def test_queued_configs_have_the_run_ids_in_their_queues(rel, expected):
    # q006 to q014 were written against these ids (and analysis/e004_test_readout.py, i002_screen_readout.py,
    # i002_confirm_readout.py, i002_final_readout.py, i003_screen_readout.py, i003_final_readout.py and
    # i006_screen_readout.py name their runs by them): an edit that changes a run id must come with new queue entries
    # and a new readout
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


@pytest.mark.parametrize("name,epochs", [("mlp_adamw.yaml", 40), ("mlp_adamw_120ep.yaml", 120),
                                         ("i002_wd2e-2.yaml", 40), ("i002_wd2e-2_120ep.yaml", 120)])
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
    if epochs == 120:  # not the 40-epoch schedule: at the end of epoch 40 the lr is still about 0.76 x its peak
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


# ---------------------------------------------------------------- the I002 confirmation, E019-E021 (queue q010)
I002_CONFIRM = {  # file: (record, experiment.name, run-id hash, parent, the keys it changes against its parent)
    "i002_wd4e-2.yaml": ("E020-weight-decay-4e-2-against-2e-2-for-the-l", "i002-wd4e-2", "c7116377e7",
                         "i002_control.yaml", {"optim.weight_decay": 4.0e-2}),
    "i002_wd2e-2_symmetry.yaml": ("E021-symmetry-copies-on-top-of-weight-decay-2", "i002-wd2e-2-symmetry",
                                  "5d777b19e9", "i002_wd2e-2.yaml", {"train.augment.symmetry": True}),
    "i002_wd2e-2_120ep.yaml": ("E019-weight-decay-2e-2-at-120-epochs-the-regi", "i002-wd2e-2-120ep", "e436bf34ef",
                               "i002_wd2e-2.yaml", {"train.max_epochs": 120, "train.early_stopping.min_epochs": 120}),
}
I002_CONFIRM_ORDER = list(I002_CONFIRM)  # the queue's order within each seed: E020, E021, E019


@pytest.mark.parametrize("name", I002_CONFIRM_ORDER)
def test_i002_confirm_config_differs_from_its_parent_only_in_its_keys(name):
    _, exp, _, parent, keys = I002_CONFIRM[name]
    base, arm = cfg(f"modern/{parent}"), cfg(f"modern/{name}")
    assert changed(base, arm) == {"experiment.name", *keys}
    assert arm["experiment"]["name"] == exp
    for key, value in keys.items():
        got = get_path(arm, key)
        assert got == value and type(got) is type(value), key  # floats and ints, not strings such as "4e-2"


def test_i002_confirm_arms_against_e014_and_e017():
    e014 = cfg("modern/i002_wd2e-2.yaml")
    # E020 is E014 with twice the weight decay; E021 is E017 (symmetry copies) with E014's weight decay
    assert changed(e014, cfg("modern/i002_wd4e-2.yaml")) == {"experiment.name", "optim.weight_decay"}
    assert changed(cfg("modern/i002_symmetry.yaml"), cfg("modern/i002_wd2e-2_symmetry.yaml")) == \
        {"experiment.name", "optim.weight_decay"}
    assert get_path(e014, "train.augment") is None  # E014 (and E019, E020) train on the stored rows


def test_e019_runs_the_whole_120_epoch_cosine_and_nothing_stops_it_early():
    c = cfg("modern/i002_wd2e-2_120ep.yaml")
    tr, es = c["train"], c["train"]["early_stopping"]
    # train.py stops early only when a MonitorBased stop signal comes at or after min_epochs (rule monitor_based, the
    # default; tests/test_train_evaluate.py), so with min_epochs = max_epochs = 120 the run ends at epoch 120
    assert (tr["max_epochs"], es["min_epochs"], es.get("rule", "monitor_based")) == (120, 120, "monitor_based")
    assert c["runtime"]["max_hours"] is None and tr["select"] == "final" and not tr.get("init_from")
    sched, base = c["schedule"]["lr"], c["optim"]["lr"]
    assert (sched["kind"], sched["warmup_epochs"], sched["min_lr"], base) == ("cosine", 1, 1.0e-5, 4.0e-3)
    assert "total_epochs" not in sched  # the cosine spans train.max_epochs
    spe = 9765

    def lr_end(epoch: int, max_epochs: int = 120) -> float:  # the lr of the last optimizer step of epoch `epoch`
        return lr_at(epoch * spe - 1, epoch - 1, base, sched, spe, max_epochs)

    assert lr_end(1) == pytest.approx(base)  # end of the warm-up epoch
    assert lr_end(60) > base / 2 > lr_end(61)  # above half the peak for the first 60 epochs (E019, Hypothesis)
    assert lr_end(40) == pytest.approx(0.75819 * base, rel=1e-5)  # E014's last epoch: still 76% of the peak
    assert lr_end(40, max_epochs=40) == pytest.approx(1.0e-5, rel=1e-6)  # E014's own schedule ends there
    assert lr_end(120) == pytest.approx(1.0e-5, rel=1e-6)


def test_q010_runs_the_three_arms_by_seed_with_their_run_ids():
    q = load_yaml(REPO / "queue" / "q010-i002-confirm.yaml")
    assert q["name"] == "q010-i002-confirm" and q["estimated_hours"] > 0 and "q007" in q["description"]
    assert "i002_confirm_readout.py" in q["description"]
    runs = q["runs"]
    assert [(e["config"], e["seeds"]) for e in runs] == [(f"configs/modern/{n}", [s]) for s in (1, 2, 3)
                                                          for n in I002_CONFIRM_ORDER]
    for e in runs:
        rec, exp, h, _, _ = I002_CONFIRM[Path(e["config"]).name]
        assert e["record"] == rec and (REPO / "memory" / "experiments" / f"{rec}.md").is_file()
        assert h == config_hash(cfg(e["config"].removeprefix("configs/")))
        assert f"{exp}/{h}-s{e['seeds'][0]}" in e["note"] and not e.get("overrides")


def test_i002_confirm_readout_names_the_queued_runs():
    path = REPO / "analysis" / "i002_confirm_readout.py"
    spec = importlib.util.spec_from_file_location("i002_confirm_readout", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # its dataclass looks the module up
    spec.loader.exec_module(mod)
    for name, (rec, exp, h, _, _) in {**I002_CONFIRM, "i002_wd2e-2.yaml": (
            "E014-weight-decay-2e-2-against-1e-4-for-the-l", "i002-wd2e-2", "87a97516e5", None, None)}.items():
        c = cfg(f"modern/{name}")
        arm = mod.ARMS[rec[:4]]
        assert (arm.name, arm.hash, arm.record) == (c["experiment"]["name"], config_hash(c), rec) == (exp, h, rec)
        assert (arm.epochs, arm.weight_decay, arm.symmetry) == (
            c["train"]["max_epochs"], c["optim"]["weight_decay"], bool(get_path(c, "train.augment.symmetry")))
        for key, value in mod.expected_config(arm).items():  # what the readout checks in each run's config.yaml
            assert get_path(c, key) == value, (name, key)
    assert mod.EMAS == tuple(ema_name(k) for k in cfg("modern/i002_wd2e-2.yaml")["train"]["ema_windows_epochs"])


# ---------------------------------------------------------------- I002's final model, E022 (queue q011)
E022_RECORD = "E022-final-model-of-i002-weight-decay-2e-2-at"


def test_i002_final_is_e019_with_two_runtime_keys():
    # E022, Setup: it sets only experiment.name and the runtime keys ema_eval_every_epochs 1 and ema_keep_best true,
    # none of which enters the config hash, so the runs keep E019's training hash in runs/i002-final/
    e019, final = cfg("modern/i002_wd2e-2_120ep.yaml"), cfg("modern/i002_final.yaml")
    assert changed(e019, final) == {"experiment.name", "runtime.ema_eval_every_epochs", "runtime.ema_keep_best"}
    assert diff_configs([e019, final]) == {}  # nothing that enters the run id
    assert config_hash(final) == config_hash(e019) == "e436bf34ef"
    assert final["experiment"]["name"] == "i002-final"
    rt = final["runtime"]
    assert (rt["ema_eval_every_epochs"], rt["ema_keep_best"]) == (1, True)
    assert type(rt["ema_eval_every_epochs"]) is int and rt["ema_keep_best"] is True  # not the strings "1", "true"
    assert "ema_eval_every_epochs" not in e019["runtime"] and "ema_keep_best" not in e019["runtime"]  # E019: every 5
    # the EMAs that are read and kept: ema1 (rules 3 and 4) and ema5 (reported); no test evaluation by training
    assert [ema_name(k) for k in final["train"]["ema_windows_epochs"]] == ["ema1", "ema5"]
    assert final["train"]["final_test"] is False and final["train"]["select"] == "final"


def test_q011_runs_e022_seeds_4_to_8_with_their_run_ids():
    q = load_yaml(REPO / "queue" / "q011-i002-final.yaml")
    assert q["name"] == "q011-i002-final" and q["estimated_hours"] == pytest.approx(6.3)
    assert "q007" in q["description"] and "i002_final_readout.py" in q["description"]
    assert "test_ema_keep_best_mps.py" in q["description"]  # the MPS check runs right before the queue
    runs = q["runs"]
    assert [(e["config"], e["seeds"]) for e in runs] == [("configs/modern/i002_final.yaml", [s]) for s in range(4, 9)]
    h = config_hash(cfg("modern/i002_final.yaml"))
    for e in runs:
        assert e["record"] == E022_RECORD and (REPO / "memory" / "experiments" / f"{E022_RECORD}.md").is_file()
        assert f"i002-final/{h}-s{e['seeds'][0]}" in e["note"] and not e.get("overrides")


def test_i002_final_readout_names_the_queued_runs_and_its_comparators():
    path = REPO / "analysis" / "i002_final_readout.py"
    spec = importlib.util.spec_from_file_location("i002_final_readout", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    c = cfg("modern/i002_final.yaml")
    h = config_hash(c)
    assert (mod.CONFIG, mod.EXPERIMENT, mod.HASH, mod.RECORD_ID) == (
        "configs/modern/i002_final.yaml", c["experiment"]["name"], h, E022_RECORD)
    assert mod.RUNS == {s: f"i002-final/{h}-s{s}" for s in range(4, 9)}
    q = load_yaml(REPO / mod.QUEUE)
    assert [mod.RUNS[e["seeds"][0]] in e["note"] for e in q["runs"]] == [True] * 5
    for key, value in mod.expected_config().items():  # what the readout checks in each run's config.yaml
        assert get_path(c, key) == value and type(get_path(c, key)) is type(value), key
    assert mod.EPOCHS == c["train"]["max_epochs"] and (mod.FINAL, mod.KEPT) == ("final", f"{ema_name(1)}_best")

    def run_ids(rel: str, seeds, overrides=()) -> dict:
        cc = cfg(rel, overrides)
        return {s: f"{cc['experiment']['name']}/{config_hash(cc)}-s{s}" for s in seeds}

    # the comparators: E011 (rule 1), E014 (rule 2), E019 (selection seeds), E003 (test rule), and the ledger's runs
    assert mod.E011_RUNS == run_ids("modern/i002_control.yaml", (1, 2, 3))
    assert mod.E014_RUNS == run_ids("modern/i002_wd2e-2.yaml", (1, 2, 3))
    assert mod.E019_RUNS == run_ids("modern/i002_wd2e-2_120ep.yaml", (1, 2, 3))
    assert mod.E003_RUNS == run_ids("baldi2014/dn_all_published.yaml", range(1, 6),
                                    ["train.init_from=runs/baldi2014-dn-all-200/e5ba492053-s{seed}"])
    assert mod.E004_RUNS == run_ids("baldi2014/dn6_all_published.yaml", range(1, 6))
    assert mod.E001_RUNS == run_ids("baldi2014/dn_all_200.yaml", (1, 2))


# ---------------------------------------------------------------- I003's screen, E023-E027 (queue q012)
I003_RECORDS = {
    "E023": "E023-i003-screen-controls-three-collapses-rep",
    "E024": "E024-layernorm-before-the-activation-against",
    "E025": "E025-batchnorm-before-the-activation-against",
    "E026": "E026-adam-beta2-0-95-instead-of-0-999-against",
    "E027": "E027-layernorm-with-residual-connections-at-d",
}
I003_BEDS = {"A": ("i002_dropout0.1.yaml", "dropout01"), "C": ("i002_wd4e-2.yaml", "wd4e-2"),
             "D": ("i002_wd2e-2.yaml", "wd2e-2"), "B": ("mlp_adamw_8x512.yaml", None)}
I003_FIXES = {  # arm suffix: (record, the keys it sets)
    "ln": ("E024", {"model.norm": "layer"}),
    "bn": ("E025", {"model.norm": "batch"}),
    "b2": ("E026", {"optim.betas": [0.9, 0.95]}),
}
# The BatchNorm arms' EMAs were read with the live network's statistics (q012); since I005 a config states it, by an
# explicit null of a runtime key that leaves the run ids as they were
I003_BN_RUNTIME = {"runtime.ema_bn_reestimate_rows": None}
I003_DIAG = {"runtime.diagnostics": True, "runtime.diag_window_steps": 25, "runtime.diag_probe_every_steps": 250}
I003_REPLAYS = {  # E023's configs: (the config whose runs they repeat, experiment.name, seed of the queued run)
    "i003_replay_dropout01.yaml": ("i002_dropout0.1.yaml", "i003-replay-dropout01", 2),
    "i003_replay_wd4e-2.yaml": ("i002_wd4e-2.yaml", "i003-replay-wd4e-2", 3),
    "i003_replay_final.yaml": ("i002_final.yaml", "i003-replay-final", 7),
    "i003_control_8x512.yaml": ("mlp_adamw_8x512.yaml", "i003-control-8x512", 3),
}


def _arm_files():
    for bed in ("C", "D", "A"):
        for suffix in I003_FIXES:
            yield bed, suffix, f"i003_{I003_BEDS[bed][1]}_{suffix}.yaml"


@pytest.mark.parametrize("bed,suffix,name", list(_arm_files()))
def test_i003_arm_differs_from_its_bed_only_in_its_fix(bed, suffix, name):
    rec, keys = I003_FIXES[suffix]
    base, arm = cfg(f"modern/{I003_BEDS[bed][0]}"), cfg(f"modern/{name}")
    runtime = I003_BN_RUNTIME if suffix == "bn" else {}
    assert changed(base, arm) == {"experiment.name", *keys, *runtime}
    assert diff_configs([base, arm]) == {k: [get_path(base, k), v] for k, v in keys.items()}  # the run id's part
    assert arm["experiment"]["name"] == "i003-" + name.removeprefix("i003_").removesuffix(".yaml").replace("_", "-")
    for key, value in {**keys, **runtime}.items():
        got = get_path(arm, key, "<absent>")
        assert got == value and type(got) is type(value), key
    assert not get_path(arm, "runtime.diagnostics")  # the arms run without the step-level diagnostics


def test_e027_is_e008_with_layernorm_and_shortcuts():
    e008, arm = cfg("modern/mlp_adamw_8x512.yaml"), cfg("modern/i003_8x512_ln_res.yaml")
    assert changed(e008, arm) == {"experiment.name", "model.norm", "model.residual"}
    assert (arm["experiment"]["name"], arm["model"]["norm"], arm["model"]["residual"]) == ("i003-8x512-ln-res", "layer",
                                                                                         True)
    m = build_model(28, arm["model"])  # the shortcut skips hidden layer 1 (28 to 512) and wraps layers 2-8
    assert [b.residual for b in m.blocks] == [False] + [True] * 7
    assert all(type(b.norm).__name__ == "LayerNorm" for b in m.blocks)


@pytest.mark.parametrize("name", sorted(I003_REPLAYS))
def test_e023_configs_keep_the_training_hash_of_the_runs_they_repeat(name):
    parent, exp, _ = I003_REPLAYS[name]
    base, rep = cfg(f"modern/{parent}"), cfg(f"modern/{name}")
    assert changed(base, rep) == {"experiment.name", *I003_DIAG}
    assert diff_configs([base, rep]) == {} and config_hash(rep) == config_hash(base)
    assert rep["experiment"]["name"] == exp
    for key, value in I003_DIAG.items():
        got = get_path(rep, key)
        assert got == value and type(got) is type(value), key
    if name == "i003_replay_final.yaml":  # E022's runtime keys are kept, so the EMA readouts match the original's
        assert (rep["runtime"]["ema_eval_every_epochs"], rep["runtime"]["ema_keep_best"]) == (1, True)


def _load_readout():
    path = REPO / "analysis" / "i003_screen_readout.py"
    spec = importlib.util.spec_from_file_location("i003_screen_readout", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _run_id(rel: str, seed: int) -> str:
    c = cfg(rel)
    return f"{c['experiment']['name']}/{config_hash(c)}-s{seed}"


def test_q012_runs_the_screen_in_its_order_with_its_run_ids():
    q = load_yaml(REPO / "queue" / "q012-i003-screen.yaml")
    assert q["name"] == "q012-i003-screen" and q["estimated_hours"] == pytest.approx(19.3)
    for needle in ("q007", "test_diagnostics_mps.py", "i003_screen_readout.py", "--notify"):
        assert needle in q["description"], needle
    expected = [("i003_replay_wd4e-2.yaml", 3, "E023")]
    for bed in ("C", "D"):
        expected += [(f"i003_{I003_BEDS[bed][1]}_{x}.yaml", s, I003_FIXES[x][0]) for s in (1, 2, 3) for x in I003_FIXES]
    expected += [("i003_replay_dropout01.yaml", 2, "E023")]
    expected += [(f"i003_dropout01_{x}.yaml", s, I003_FIXES[x][0]) for s in (1, 2, 3) for x in I003_FIXES]
    expected += [("i003_control_8x512.yaml", 3, "E023")] + [("i003_8x512_ln_res.yaml", s, "E027") for s in (1, 2, 3)]
    expected += [("i003_replay_final.yaml", 7, "E023")]
    runs = q["runs"]
    assert len(runs) == len(expected) == 34
    for e, (name, seed, rec) in zip(runs, expected):
        assert (e["config"], e["seeds"], e["record"]) == (f"configs/modern/{name}", [seed], I003_RECORDS[rec])
        assert (REPO / "memory" / "experiments" / f"{e['record']}.md").is_file() and not e.get("overrides")
        assert f"(run id {_run_id(f'modern/{name}', seed)})" in e["note"]


def test_i003_readout_names_the_queued_runs():
    mod = _load_readout()
    q = load_yaml(REPO / mod.QUEUE)
    queued = {_run_id(e["config"].removeprefix("configs/"), e["seeds"][0]) for e in q["runs"]}
    named = {s.run_id for arm in mod.ARMS.values() for specs in arm.values() for s in specs}
    named |= {s.run_id for s in mod.E027_RUNS} | {rep.run_id for _, _, rep in mod.REPLAYS.values()}
    named |= {mod.DEPTH8.run_id}
    assert named == queued  # every queued run is read, and the readout reads no other new run
    for specs in [s for arm in mod.ARMS.values() for s in arm.values()] + [mod.E027_RUNS, mod.E006_RUNS] + \
            [b[2] for b in mod.BEDS.values()] + [mod.BED_B]:
        for s in specs:
            c = cfg(s.config)
            assert (s.name, s.hash, s.epochs) == (c["experiment"]["name"], config_hash(c), c["train"]["max_epochs"])
    for orig, rep in [(o, r) for _, o, r in mod.REPLAYS.values()]:
        for s in (orig, rep):
            c = cfg(s.config)
            assert (s.name, s.hash, s.epochs) == (c["experiment"]["name"], config_hash(c), c["train"]["max_epochs"])
        assert orig.hash == rep.hash and orig.seed == rep.seed
    assert mod.RECORDS == I003_RECORDS
    for rec in I003_RECORDS.values():
        assert (REPO / "memory" / "experiments" / f"{rec}.md").is_file()


# ---------------------------------------------------------------- I003's final model, E028, and E029 (queue q013)
E028_RECORD = "E028-final-model-of-i003-i002-s-final-configu"
E029_RECORD = "E029-batchnorm-at-weight-decay-4e-2-instead-o"
BN_ROWS = 262_144  # runtime.ema_bn_reestimate_rows: 256 batches of 1,024


def test_i003_final_is_e022_with_batchnorm_and_reestimated_ema_statistics():
    # E028, Setup: BatchNorm before each SiLU (E025's fix) in I002's final configuration; the EMAs' BatchNorm statistics
    # re-estimated for the averaged weights (I005), a runtime key that leaves the run id to model.norm alone
    e022, final = cfg("modern/i002_final.yaml"), cfg("modern/i003_final.yaml")
    assert changed(e022, final) == {"experiment.name", "model.norm", "runtime.ema_bn_reestimate_rows"}
    assert diff_configs([e022, final]) == {"model.norm": ["none", "batch"]}  # what enters the run id
    assert config_hash(final) == "1732524321" != config_hash(e022)
    assert final["experiment"]["name"] == "i003-final" and final["model"]["norm"] == "batch"
    rows = final["runtime"]["ema_bn_reestimate_rows"]
    assert rows == BN_ROWS and type(rows) is int and rows % final["train"]["batch_size"] == 0
    train_rows = data.split_rows(final["data"], "train", data.N_ROWS)
    assert rows <= train_rows.stop - train_rows.start == 10_000_000
    rt = final["runtime"]  # E022's runtime keys: the 1- and 5-epoch EMAs read at every epoch and kept at their bests
    assert (rt["ema_eval_every_epochs"], rt["ema_keep_best"]) == (1, True)
    assert [ema_name(k) for k in final["train"]["ema_windows_epochs"]] == ["ema1", "ema5"]
    assert final["train"]["final_test"] is False and final["train"]["select"] == "final"
    assert not get_path(final, "runtime.diagnostics")  # seed 7 sets them in its queue entry
    model = build_model(28, final["model"])
    assert count_params(model) == 1_071_105 == 1_065_985 + 5 * 2 * 512  # E022's network and 5 BatchNorm gains, biases
    assert all(type(b.norm).__name__ == "BatchNorm1d" for b in model.blocks) and not any(b.residual for b in model.blocks)


def test_e029_is_e028_at_weight_decay_4e_2():
    final, wd = cfg("modern/i003_final.yaml"), cfg("modern/i003_final_wd4e-2.yaml")
    assert changed(final, wd) == {"experiment.name", "optim.weight_decay"}
    assert wd["experiment"]["name"] == "i003-final-wd4e-2" and config_hash(wd) == "ece0601371"
    assert wd["optim"]["weight_decay"] == 4.0e-2 and type(wd["optim"]["weight_decay"]) is float
    assert wd["runtime"]["ema_bn_reestimate_rows"] == BN_ROWS
    # E025's bed C arm (BatchNorm at 4e-2, 40 epochs) and E028 differ from it in the epochs and EMA keys only
    assert {k.split(".")[0] for k in changed(cfg("modern/i003_wd4e-2_bn.yaml"), wd)} <= {"experiment", "train",
                                                                                         "runtime", "schedule"}


def test_the_e028_runs_keep_their_run_id_with_the_diagnostics_of_seed_7():
    diag = ["+runtime.diagnostics=true", "+runtime.diag_window_steps=25", "+runtime.diag_probe_every_steps=250"]
    assert config_hash(cfg("modern/i003_final.yaml", diag)) == "1732524321"


def test_q013_runs_e028_then_e029_seeds_4_to_8_with_their_run_ids():
    q = load_yaml(REPO / "queue" / "q013-i003-final.yaml")
    assert q["name"] == "q013-i003-final"
    for needle in ("test_ema_bn_mps.py", "HIGGS_MPS_CHECK=1", "q007-dn6-published.yaml", "--checkpoint ema1_best",
                   "--split val", "--notify", "--only 0,1,2,3,4", "i003_final_readout.py"):
        assert needle in q["description"], needle
    runs = q["runs"]
    assert len(runs) == 10
    diag = ["+runtime.diagnostics=true", "+runtime.diag_window_steps=25", "+runtime.diag_probe_every_steps=250"]
    for i, e in enumerate(runs):
        rel, rec = ("modern/i003_final.yaml", E028_RECORD) if i < 5 else ("modern/i003_final_wd4e-2.yaml", E029_RECORD)
        seed = 4 + i % 5
        assert (e["config"], e["seeds"], e["record"]) == (f"configs/{rel}", [seed], rec)
        assert (REPO / "memory" / "experiments" / f"{rec}.md").is_file()
        assert f"(run id {_run_id(rel, seed)})" in e["note"]
        assert e.get("overrides") == (diag if i == 3 else None), i  # E028 seed 7 only


def test_i003_final_readout_names_the_queued_runs():
    path = REPO / "analysis" / "i003_final_readout.py"
    spec = importlib.util.spec_from_file_location("i003_final_readout", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    for key, rel, rec in (("E028", "modern/i003_final.yaml", E028_RECORD),
                          ("E029", "modern/i003_final_wd4e-2.yaml", E029_RECORD)):
        c = cfg(rel)
        assert (mod.CONFIGS[key], mod.EXPERIMENTS[key], mod.HASHES[key], mod.RECORD_IDS[key]) == (
            f"configs/{rel}", c["experiment"]["name"], config_hash(c), rec)
        assert mod.RUN_IDS[key] == {s: _run_id(rel, s) for s in range(4, 9)}
        for k, value in mod.expected_config(key).items():  # what the readout checks in each run's config.yaml
            assert get_path(c, k) == value and type(get_path(c, k)) is type(value), (key, k)
    q = load_yaml(REPO / mod.QUEUE)
    queued = [_run_id(e["config"].removeprefix("configs/"), e["seeds"][0]) for e in q["runs"]]
    assert queued == [*mod.RUNS.values(), *mod.RUNS_E029.values()]
    assert q["runs"][3]["overrides"] == mod.DIAG_OVERRIDES and mod.DIAG_SEED == 7
    from higgs.ema import BN_ROWS_SEED
    c = cfg("modern/i003_final.yaml")
    assert mod.BN_REESTIMATE == {"rows": BN_ROWS, "batch_size": c["train"]["batch_size"],
                                 "batches": BN_ROWS // c["train"]["batch_size"], "seed": BN_ROWS_SEED}


# ---------------------------------------------------------------- I005: how each config reads BatchNorm networks' EMAs
CONFIGS = sorted(p.relative_to(REPO / "configs").as_posix() for p in (REPO / "configs").rglob("*.yaml"))
BN_EMA_CONFIGS = {  # every config that resolves to BatchNorm with weight EMAs, and its runtime.ema_bn_reestimate_rows:
    "modern/i003_dropout01_bn.yaml": None,  # q012 (E025) read the EMAs with the live network's statistics
    "modern/i003_wd4e-2_bn.yaml": None,
    "modern/i003_wd2e-2_bn.yaml": None,
    "modern/i003_final.yaml": BN_ROWS,  # q013 (E028, E029) re-estimated them
    "modern/i003_final_wd4e-2.yaml": BN_ROWS,
    "modern/i006_control.yaml": BN_ROWS,  # q014 (E035-E039) re-estimates them
    "modern/i006_wd8e-2.yaml": BN_ROWS,
    "modern/i006_wd8e-2_hidden.yaml": BN_ROWS,
    "modern/i006_wd8e-2_output.yaml": BN_ROWS,
    "modern/i006_adamc_hidden.yaml": BN_ROWS,
    "modern/e032_distill.yaml": BN_ROWS,  # q015 (E032): E028's configuration with train.distill
    "modern/e040_tabm.yaml": BN_ROWS,  # q016 (E040): TabM, BatchNorm over the members' channels
    "modern/i007_control.yaml": BN_ROWS,  # q017 (E042, E043): E035's readouts
    "modern/i007_drop_val_twins.yaml": BN_ROWS,
    # q019 (E047): E035's configuration on the first n training rows, its weight decay scaled with n (primary arm) and
    # unscaled (secondary arm); tests/test_e047_configs.py
    **{f"modern/e047_curve_mlp_{arm}{n}.yaml": BN_ROWS for arm in ("", "wdfixed_")
       for n in (312500, 625000, 1250000, 2500000, 5000000)},
}


@pytest.mark.parametrize("rel", CONFIGS)
def test_every_config_loads_and_states_how_a_batchnorm_networks_emas_are_read(rel):
    # higgs.train refuses a BatchNorm network with weight EMAs whose runtime section leaves the key out (I005)
    c = cfg(rel)
    lo, hi = data.feature_columns(c["data"])
    with torch.device("meta"):  # the configured network, without memory or random numbers
        model = build_model(hi - lo, c["model"])
    bn_ema = bool(batchnorm_layers(model)) and bool((c.get("train") or {}).get("ema_windows_epochs"))
    assert bn_ema == (rel in BN_EMA_CONFIGS)
    assert not train.ema_bn_choice_missing(c) and not train.ema_bn_choice_missing(c, model)
    if bn_ema:
        rows = c["runtime"]["ema_bn_reestimate_rows"]
        assert rows == BN_EMA_CONFIGS[rel] and type(rows) is type(BN_EMA_CONFIGS[rel])


# ---------------------------------------------------------------- I006's screen, E035-E039 (queue q014)
I006 = {  # file: (record, experiment.name, run-id hash, the optim keys it sets against the control)
    "i006_control.yaml": ("E035-i006-screen-control-batchnorm-mlp-weight", "i006-control", "92e932d6a4", {}),
    "i006_wd8e-2.yaml": ("E036-i006-screen-weight-decay-8e-2-on-all-six", "i006-wd8e-2", "4217e69737",
                         {"optim.weight_decay": 8.0e-2}),
    "i006_wd8e-2_hidden.yaml": ("E037-i006-screen-weight-decay-8e-2-on-the-hid", "i006-wd8e-2-hidden", "4423402d14",
                                {"optim.weight_decay_hidden": 8.0e-2, "optim.weight_decay_output": 2.0e-2}),
    "i006_wd8e-2_output.yaml": ("E038-i006-screen-weight-decay-8e-2-on-the-out", "i006-wd8e-2-output", "6e0fb7724f",
                                {"optim.weight_decay_hidden": 2.0e-2, "optim.weight_decay_output": 8.0e-2}),
    "i006_adamc_hidden.yaml": ("E039-i006-screen-corrected-decay-adamc-on-the", "i006-adamc-hidden", "f73812f3cc",
                               {"optim.weight_decay_hidden": 2.0e-2, "optim.weight_decay_output": 2.0e-2,
                                "optim.weight_decay_schedule": "corrected"}),
}
I006_ORDER = list(I006)  # the queue's order within each seed
I006_GROUPS = {  # file: (hidden matrices' decay, output layer's decay, schedule; None: one group of six matrices)
    "i006_control.yaml": (2.0e-2, 2.0e-2, None),
    "i006_wd8e-2.yaml": (8.0e-2, 8.0e-2, None),
    "i006_wd8e-2_hidden.yaml": (8.0e-2, 2.0e-2, "constant"),
    "i006_wd8e-2_output.yaml": (2.0e-2, 8.0e-2, "constant"),
    "i006_adamc_hidden.yaml": (2.0e-2, 2.0e-2, "corrected"),
}
I006_HIDDEN = [f"blocks.{i}.linear.weight" for i in range(5)]


def test_i006_control_is_bed_d_with_its_emas_read_on_reestimated_statistics():
    # E035, Setup: bed D of I003's screen (E025's BatchNorm arm at weight decay 2e-2), its EMAs read at every epoch on
    # re-estimated BatchNorm statistics and kept at their bests: runtime keys, so the run id is bed D's, under a new
    # experiment.name (the same name would resume q012's finished runs)
    bed, ctl = cfg("modern/i003_wd2e-2_bn.yaml"), cfg("modern/i006_control.yaml")
    assert changed(bed, ctl) == {"experiment.name", "runtime.ema_bn_reestimate_rows", "runtime.ema_eval_every_epochs",
                                 "runtime.ema_keep_best"}
    assert diff_configs([bed, ctl]) == {}  # nothing that enters the run id
    assert config_hash(ctl) == config_hash(bed) == "92e932d6a4"
    assert ctl["experiment"]["name"] == "i006-control" != bed["experiment"]["name"]
    rt = ctl["runtime"]
    assert (rt["ema_bn_reestimate_rows"], rt["ema_eval_every_epochs"], rt["ema_keep_best"]) == (BN_ROWS, 1, True)
    assert type(rt["ema_bn_reestimate_rows"]) is int and BN_ROWS % ctl["train"]["batch_size"] == 0
    assert [ema_name(k) for k in ctl["train"]["ema_windows_epochs"]] == ["ema1", "ema5"]
    assert (ctl["train"]["max_epochs"], ctl["train"]["early_stopping"]["min_epochs"]) == (40, 40)
    assert ctl["train"]["select"] == "final" and ctl["train"]["final_test"] is False
    assert ctl["model"]["widths"] == [512] * 5 and ctl["model"]["norm"] == "batch" and ctl["model"]["dropout"] == 0.0
    o = ctl["optim"]
    assert (o["name"], o["lr"], o["weight_decay"], o["l2_coeff"]) == ("adamw", 4.0e-3, 2.0e-2, 0.0)
    assert not any(k in o for k in train.WD_SPLIT_KEYS)
    assert ctl["schedule"]["lr"]["kind"] == "cosine" and ctl["schedule"]["lr"]["warmup_epochs"] == 1
    assert ctl["data"] == cfg("modern/i003_final.yaml")["data"]  # the full protocol data of every comparison


@pytest.mark.parametrize("name", I006_ORDER[1:])
def test_i006_arm_differs_from_the_control_only_in_its_keys(name):
    rec, exp, h, keys = I006[name]
    ctl, arm = cfg("modern/i006_control.yaml"), cfg(f"modern/{name}")
    assert changed(ctl, arm) == {"experiment.name", *keys}
    assert set(diff_configs([ctl, arm])) == set(keys)  # every key it sets enters the run id
    for k, v in keys.items():
        assert get_path(arm, k) == v and type(get_path(arm, k)) is type(v), k
    assert (arm["experiment"]["name"], config_hash(arm)) == (exp, h)
    assert (REPO / "memory" / "experiments" / f"{rec}.md").is_file()


@pytest.mark.parametrize("name", I006_ORDER)
def test_i006_configs_build_their_decay_groups(name):
    c = cfg(f"modern/{name}")
    hidden, output, schedule = I006_GROUPS[name]
    model = build_model(28, c["model"])
    opt, l2_in_loss = train.make_optimizer(model, c["optim"])
    names = {id(p): n for n, p in model.named_parameters()}
    groups = [([names[id(p)] for p in g["params"]], g["weight_decay"], g.get("decay_group")) for g in opt.param_groups]
    other = [n for n in names.values() if n not in I006_HIDDEN + ["out.weight"]]
    assert not l2_in_loss and len(other) == 5 * 3 + 1  # each block's bias, BatchNorm gain and shift; the output bias
    if schedule is None:  # the one group of before
        assert hidden == output and groups == [(I006_HIDDEN + ["out.weight"], hidden, None), (other, 0.0, None)]
        assert train.weight_decay_split(c["optim"]) is None
    else:
        assert groups == [(I006_HIDDEN, hidden, "hidden"), (["out.weight"], output, "output"), (other, 0.0, "none")]
        assert train.weight_decay_split(c["optim"]) == {"hidden": hidden, "output": output, "schedule": schedule}


@pytest.mark.parametrize("rel", CONFIGS)
def test_no_config_but_the_i006_arms_splits_the_decay(rel):
    split = train.weight_decay_split(cfg(rel).get("optim") or {})
    name = rel.removeprefix("modern/")
    assert (split is None) == (I006_GROUPS.get(name, (0, 0, None))[2] is None), rel


def test_q014_runs_the_screen_seed_major_with_its_run_ids():
    q = load_yaml(REPO / "queue" / "q014-i006-screen.yaml")
    assert q["name"] == "q014-i006-screen" and q["estimated_hours"] == pytest.approx(7.7)
    for needle in ("test_weight_decay_groups_mps.py", "HIGGS_MPS_CHECK=1", "q007-dn6-published.yaml", "--notify",
                   "i006_screen_readout.py", "No test evaluation"):
        assert needle in q["description"], needle
    runs = q["runs"]
    assert len(runs) == 15
    for i, e in enumerate(runs):
        name, seed = I006_ORDER[i % 5], 1 + i // 5
        assert (e["config"], e["seeds"], e["record"]) == (f"configs/modern/{name}", [seed], I006[name][0])
        assert not e.get("overrides") and e["note"].startswith(f"{I006[name][0][:4]} seed {seed} ")
        assert f"(run id {_run_id(f'modern/{name}', seed)})" in e["note"]
    # the two terminals' lists cover every entry once, and each terminal reaches every seed
    only = [sorted(map(int, m.split(","))) for m in re.findall(r"--only ([\d,]+)", q["description"])]
    assert len(only) == 2 and sorted(only[0] + only[1]) == list(range(15))
    assert all({1 + i // 5 for i in part} == {1, 2, 3} for part in only)


def test_i006_readout_names_the_queued_runs():
    path = REPO / "analysis" / "i006_screen_readout.py"
    spec = importlib.util.spec_from_file_location("i006_screen_readout", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    assert list(mod.ARMS) == ["E035", "E036", "E037", "E038", "E039"] and mod.CONTROL == "E035"
    for (key, arm), name in zip(mod.ARMS.items(), I006_ORDER):
        rec, exp, h, keys = I006[name]
        c = cfg(f"modern/{name}")
        assert (arm.config, arm.record, arm.name, arm.hash) == (f"modern/{name}", rec, exp, h) and key == rec[:4]
        assert mod.RUN_IDS[key] == {s: _run_id(f"modern/{name}", s) for s in (1, 2, 3)}
        for k, v in arm.optim.items():  # what the readout checks in each run's config.yaml (None: absent)
            assert get_path(c, f"optim.{k}") == v and type(get_path(c, f"optim.{k}")) is type(v), (key, k)
        assert arm.schedule == I006_GROUPS[name][2]
    q = load_yaml(REPO / mod.QUEUE)
    queued = sorted(_run_id(e["config"].removeprefix("configs/"), e["seeds"][0]) for e in q["runs"])
    assert queued == sorted(r for v in mod.RUN_IDS.values() for r in v.values())
    from higgs.diagnostics import weight_norm_names
    from higgs.ema import BN_ROWS_SEED
    c = cfg("modern/i006_control.yaml")
    assert mod.BN_REESTIMATE == {"rows": BN_ROWS, "batch_size": c["train"]["batch_size"],
                                 "batches": BN_ROWS // c["train"]["batch_size"], "seed": BN_ROWS_SEED}
    assert (mod.LR_MAX, mod.WD, mod.EPOCHS) == (c["optim"]["lr"], c["optim"]["weight_decay"], c["train"]["max_epochs"])
    assert mod.HIDDEN == I006_HIDDEN and mod.OUTPUT == ["out.weight"]
    assert list(mod.NORMS) == weight_norm_names(build_model(28, c["model"]))


# ---------------------------------------------------------------- E032: E028's five seeds distilled into one (q015)
E032_RECORD = "E032-distil-e028-s-five-seed-ensemble-into-on"
E032_KEYS = {"train.distill.teachers", "train.distill.checkpoint", "train.distill.targets"}


def test_e032_is_e028_with_the_distillation_keys():
    # E032, Setup: E028's recipe (i003_final.yaml: 120 epochs, EMA readouts at every epoch on re-estimated BatchNorm
    # statistics, kept at their bests) with BCE against the mean probability of E028's five ema1_best checkpoints
    final, dst = cfg("modern/i003_final.yaml"), cfg("modern/e032_distill.yaml")
    assert changed(final, dst) == {"experiment.name", *E032_KEYS}
    assert set(diff_configs([final, dst])) == E032_KEYS  # every key it sets enters the run id
    assert dst["experiment"]["name"] == "e032-distill" and config_hash(dst) == "00eeef66c9"
    s = distill.settings(dst)
    assert s["teachers"] == [_run_id("modern/i003_final.yaml", k) for k in range(4, 9)]  # E028's runs (queue q013)
    assert s["teachers"] == [f"i003-final/1732524321-s{k}" for k in range(4, 9)]
    assert s["checkpoint"] == "ema1_best" and checkpoint_file(s["checkpoint"]) == "ema1_best"  # higgs.evaluate's name
    assert s["targets"] == "data/processed/distill/e028_ema1_best_mean.npy"  # beside the data, as data.root
    assert dst["data"]["root"] == "data/processed" and dst["data"]["protocol"] == "paper"
    # the teachers score the 10M training rows of the paper protocol and nothing else
    assert data.split_rows(dst["data"], "train", data.N_ROWS) == slice(0, 10_000_000)
    assert dst["data"]["train_limit"] is None and dst["data"]["features"] == "all"
    rt, tr = dst["runtime"], dst["train"]
    assert (rt["ema_eval_every_epochs"], rt["ema_keep_best"], rt["ema_bn_reestimate_rows"]) == (1, True, BN_ROWS)
    assert (tr["max_epochs"], tr["early_stopping"]["min_epochs"], tr["select"], tr["final_test"]) == (120, 120, "final",
                                                                                                     False)
    assert not tr.get("init_from") and not tr.get("augment")


@pytest.mark.parametrize("rel", CONFIGS)
def test_no_config_but_e032_sets_train_distill(rel):
    # off is the default: every other config trains on the 0/1 labels with the code it ran before
    c = cfg(rel)
    assert (distill.settings(c) is None) == (rel != "modern/e032_distill.yaml"), rel
    assert ("distill" in (c.get("train") or {})) == (rel == "modern/e032_distill.yaml"), rel


def test_q015_runs_e032_seeds_1_to_3_with_their_run_ids():
    q = load_yaml(REPO / "queue" / "q015-e032-distill.yaml")
    assert q["name"] == "q015-e032-distill" and q["estimated_hours"] == pytest.approx(4.6)
    for needle in ("q007-dn6-published.yaml", "--notify", "No test evaluation", "--checkpoint ema1_best",
                   "--split val", "e028_ema1_best_mean.npy"):
        assert needle in q["description"], needle
    runs = q["runs"]
    assert len(runs) == 3
    for i, e in enumerate(runs):
        assert (e["config"], e["seeds"], e["record"]) == ("configs/modern/e032_distill.yaml", [i + 1], E032_RECORD)
        assert not e.get("overrides") and e["note"].startswith(f"E032 seed {i + 1} ")
        assert f"(run id {_run_id('modern/e032_distill.yaml', i + 1)})" in e["note"]
        assert _run_id("modern/e032_distill.yaml", i + 1) in q["description"]
    assert (REPO / "memory" / "experiments" / f"{E032_RECORD}.md").is_file()
    assert "--only" not in q["description"]  # one terminal: seeds 2 and 3 read the targets seed 1 computes


# ---------------------------------------------------------------- E040 (TabM), E034 (object transformer), E041 (q016)
E040_RECORD = "E040-tabm-with-four-weight-sharing-members-on"
E034_RECORD = "E034-transformer-over-the-six-objects-with-th"
E041_RECORD = "E041-object-transformer-with-part-pair-featur"
E034_CHECKS = {"1e-3": (1.0e-3, "2c65c63894"), "2e-3": (2.0e-3, "8e71e8f048"), "4e-3": (4.0e-3, "1190a6fccd")}
# The checks' kept 1-epoch EMA val AUCs (q016, seed 1, 10 epochs; summary.json ema.best.ema1.auc), and the rate their
# rule selects for the screens of E034 and E041 (E034, Setup): the highest, a difference below 0.0003 going to the lower
# rate
E034_CHECK_AUCS = {1.0e-3: 0.9011376093722312, 2.0e-3: 0.9025523230201979, 4.0e-3: 0.9026490004851055}
E034_LR = 2.0e-3
KIND_CONFIGS ={"modern/e040_tabm.yaml": "tabm", "modern/e034_objformer.yaml": "objformer",
                "modern/e041_objformer_pairs.yaml": "objformer",
                # q020 (E049): E041's configuration at ParT's width or at ParT's depth
                "modern/e049_objformer_w128.yaml": "objformer", "modern/e049_objformer_d8.yaml": "objformer",
                **{f"modern/e034_lrcheck_{lr}.yaml": "objformer" for lr in E034_CHECKS},
                # q019 (E047): E034's configuration on the first n training rows (tests/test_e047_configs.py)
                **{f"modern/e047_curve_objformer_{n}.yaml": "objformer" for n in (1250000, 2500000, 5000000)}}
OBJFORMER_KEYS = {"model.kind", "model.width", "model.depth", "model.heads", "model.ffn_mult", "model.pair_bias",
                  "model.activation", "model.norm", "model.widths", "model.init_std", "model.init_std.first",
                  "model.init_std.hidden", "model.init_std.output", "model.dropout_top", "model.residual"}
RECIPE = ("optim", "schedule", "train", "runtime", "data", "eval")  # E035's, except what each config sets


def same_recipe(a: dict, b: dict, *, but: set[str] = frozenset()) -> None:
    keys = {k for k in changed(a, b) if k.split(".")[0] in RECIPE} - set(but)
    assert not keys, keys


def test_e040_is_e035_with_four_tabm_members():
    control, tabm = cfg("modern/i006_control.yaml"), cfg("modern/e040_tabm.yaml")
    assert changed(control, tabm) == {"experiment.name", "model.kind", "model.k"}
    assert set(diff_configs([control, tabm])) == {"model.kind", "model.k"}  # both enter the run id
    assert tabm["experiment"]["name"] == "e040-tabm" and config_hash(tabm) == "f0893afa0a"
    assert (tabm["model"]["kind"], tabm["model"]["k"], tabm["model"]["widths"]) == ("tabm", 4, [512] * 5)
    with torch.device("meta"):
        model = build_model(28, tabm["model"])
    assert isinstance(model, TabM) and model.k == 4 and count_params(model) == 1_096_308
    assert [b.norm.num_features for b in model.blocks] == [4 * 512] * 5  # each member's own BatchNorm channels
    # weight decay on the weight matrices as E035's: the five shared ones and the members' output layer (4 x 512)
    shared = [id(b.linear.weight) for b in model.blocks]
    assert [id(w) for w in model.weight_matrices()] == shared + [id(model.out_weight)]
    assert tuple(model.out_weight.shape) == (4, 512)
    o, tr, rt = tabm["optim"], tabm["train"], tabm["runtime"]
    assert (o["name"], o["lr"], o["weight_decay"]) == ("adamw", 4e-3, 2e-2)
    assert (tr["max_epochs"], tr["batch_size"]) == (40, 1024)
    assert (rt["ema_eval_every_epochs"], rt["ema_keep_best"], rt["ema_bn_reestimate_rows"]) == (1, True, BN_ROWS)
    assert tr["ema_windows_epochs"] == [1, 5] and not rt.get("diagnostics")


def test_the_checks_rule_selects_2e_3():
    best = max(E034_CHECK_AUCS, key=E034_CHECK_AUCS.get)
    assert best == 4.0e-3 and E034_CHECK_AUCS[best] - E034_CHECK_AUCS[2.0e-3] < 3e-4  # 0.000097: the lower rate
    assert E034_CHECK_AUCS[2.0e-3] - E034_CHECK_AUCS[1.0e-3] >= 3e-4  # 0.0014: not the rate below it
    assert E034_LR == 2.0e-3 and {E034_CHECKS[k][0] for k in E034_CHECKS} == set(E034_CHECK_AUCS)


def refuses_a_null_rate(rel: str, tmp_path: Path, monkeypatch) -> None:
    # higgs.train still refuses a null optim.lr before any run directory is opened; from an empty directory, so that a
    # run could only ever start there (no labmind.yaml, no data), never under the project's runs/
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="optim.lr is null"):
        train.main(["--config", str(REPO / "configs" / rel), "optim.lr=null"])
    assert not any(tmp_path.iterdir())


def test_e034_is_e035s_recipe_with_the_object_transformer_at_the_checks_rate(tmp_path, monkeypatch):
    control, e034 = cfg("modern/i006_control.yaml"), cfg("modern/e034_objformer.yaml")
    assert changed(control, e034) == {"experiment.name", "optim.lr"} | OBJFORMER_KEYS
    same_recipe(control, e034, but={"optim.lr"})
    assert e034["experiment"]["name"] == "e034-objformer" and e034["optim"]["lr"] == E034_LR  # q016's check
    assert config_hash(e034) == "b3446b2f12"
    m = e034["model"]
    assert (m["kind"], m["width"], m["depth"], m["heads"], m["ffn_mult"], m["activation"], m["norm"]) == (
        "objformer", 64, 4, 4, 4, "gelu", "layer")
    assert m["pair_bias"] is None and all(m[k] is None for k in ("widths", "init_std", "dropout_top", "residual"))
    with torch.device("meta"):
        model = build_model(28, m)
    assert isinstance(model, ObjectTransformer) and model.pairs is None and count_params(model) == 201_857
    assert not batchnorm_layers(model)  # nothing to re-estimate: the EMAs are read as they are
    refuses_a_null_rate("modern/e034_objformer.yaml", tmp_path, monkeypatch)


@pytest.mark.parametrize("lr", sorted(E034_CHECKS))
def test_e034_checks_are_e034_at_their_rate_with_the_cosine_fitted_to_ten_epochs(lr):
    e034, check = cfg("modern/e034_objformer.yaml"), cfg(f"modern/e034_lrcheck_{lr}.yaml")
    value, expected_hash = E034_CHECKS[lr]
    rate = {"optim.lr"} if value != E034_LR else set()  # the 2e-3 check trains at the screen's own rate
    assert changed(e034, check) == {"experiment.name", "train.max_epochs", "train.early_stopping.min_epochs"} | rate
    if value == E034_LR:  # the screen is the selected check at 40 epochs, its cosine fitted to them
        assert diff_configs([check, e034]) == {"train.max_epochs": [10, 40],
                                               "train.early_stopping.min_epochs": [10, 40]}
    assert check["optim"]["lr"] == value and config_hash(check) == expected_hash
    assert check["experiment"]["name"] == f"e034-lrcheck-{lr}"
    assert check["train"]["max_epochs"] == check["train"]["early_stopping"]["min_epochs"] == 10
    sched, spe = check["schedule"]["lr"], 10_000_000 // 1024
    assert (sched["kind"], sched["warmup_epochs"], sched["min_lr"]) == ("cosine", 1, 1e-5)
    assert "total_epochs" not in sched  # the cosine spans train.max_epochs
    assert lr_at(0, 0, value, sched, spe, 10) == pytest.approx(value / spe)  # one warm-up epoch
    assert lr_at(spe - 1, 0, value, sched, spe, 10) == pytest.approx(value)
    assert lr_at(10 * spe - 1, 9, value, sched, spe, 10) == pytest.approx(1e-5, rel=1e-3)  # down at the last step


def test_e041_is_e034_with_the_pair_bias_at_the_same_rate(tmp_path, monkeypatch):
    e034, e041 = cfg("modern/e034_objformer.yaml"), cfg("modern/e041_objformer_pairs.yaml")
    assert changed(e034, e041) == {"experiment.name", "model.pair_bias", "model.pair_bias.widths"}
    assert e041["model"]["pair_bias"] == {"widths": [64, 64]} and e041["optim"]["lr"] == e034["optim"]["lr"] == E034_LR
    assert load_yaml(REPO / "configs" / "modern" / "e041_objformer_pairs.yaml")["optim"]["lr"] == E034_LR  # stated
    assert e041["experiment"]["name"] == "e041-objformer-pairs" and config_hash(e041) == "da6f2828b5"
    with torch.device("meta"):
        model = build_model(28, e041["model"])
    assert model.pairs is not None and count_params(model) == 206_597
    refuses_a_null_rate("modern/e041_objformer_pairs.yaml", tmp_path, monkeypatch)


@pytest.mark.parametrize("rel", CONFIGS)
def test_no_config_but_e034_e040_e041_sets_model_kind(rel):
    # absent is the default: every other config builds the MLP of before (tests/test_model_kinds.py)
    c = cfg(rel)
    assert model_kind(c["model"]) == KIND_CONFIGS.get(rel, "mlp"), rel
    assert ("kind" in c["model"]) == (rel in KIND_CONFIGS), rel
    assert c["optim"].get("lr") is not None, rel  # no rate is left to be set (higgs.train refuses a null one)


def test_q016_runs_stage_1_only_tabm_seed_1_then_the_three_checks():
    q = load_yaml(REPO / "queue" / "q016-tabm-objformer-check.yaml")
    assert q["name"] == "q016-tabm-objformer-check" and q["estimated_hours"] > 0
    expected = [("configs/modern/e040_tabm.yaml", [1], E040_RECORD)] + [
        (f"configs/modern/e034_lrcheck_{lr}.yaml", [1], E034_RECORD) for lr in ("1e-3", "2e-3", "4e-3")]
    assert [(e["config"], e["seeds"], e["record"]) for e in q["runs"]] == expected
    for e in q["runs"]:
        rel = e["config"].removeprefix("configs/")
        assert not e.get("overrides") and f"(run id {_run_id(rel, 1)})" in e["note"]
        assert _run_id(rel, 1) in q["description"]
    for needle in ("HIGGS_MPS_CHECK=1", "tests/test_models_mps.py", "q007-dn6-published.yaml", "--notify",
                   "No test evaluation", "0.89808", "3 h"):
        assert needle in q["description"], needle
    assert "--only" not in q["description"] and "e041" not in " ".join(e["config"] for e in q["runs"])
    for record in (E040_RECORD, E034_RECORD, E041_RECORD):
        assert (REPO / "memory" / "experiments" / f"{record}.md").is_file()


# ---------------------------------------------------------------- I007's screen, E042-E044 (queue q017)
I007 = {  # file: (record, experiment.name, run-id hash)
    "i007_control.yaml": ("E042-i007-screen-control-e035-s-recipe-with-t", "i007-control", "92e932d6a4"),
    "i007_drop_val_twins.yaml": ("E043-i007-f3-train-without-the-23-276-trainin", "i007-drop-val-twins", "e21f9a8fbb"),
}
I007_ORDER = list(I007)  # the queue's order within each seed
I007_RUNTIME = {"runtime.twin_readouts", "runtime.ema_keep_best_nodup"}


def test_i007_control_is_e035_with_the_twin_readouts():
    # E042, Setup: E035's configuration with I007's readouts, runtime keys only, so the run id is E035's training hash
    # under a new experiment.name (the same name would resume q014's finished runs)
    e035, ctl = cfg("modern/i006_control.yaml"), cfg("modern/i007_control.yaml")
    assert changed(e035, ctl) == {"experiment.name", *I007_RUNTIME}
    assert diff_configs([e035, ctl]) == {}  # nothing that enters the run id
    assert config_hash(ctl) == config_hash(e035) == "92e932d6a4" and ctl["experiment"]["name"] == "i007-control"
    rt = ctl["runtime"]
    assert rt["twin_readouts"] is True and rt["ema_keep_best_nodup"] is True and "drop_val_twins" not in ctl["data"]
    assert train.twin_settings(ctl) == {"twin_readouts": True, "ema_keep_best_nodup": True, "drop_val_twins": False}
    assert (rt["ema_bn_reestimate_rows"], rt["ema_eval_every_epochs"], rt["ema_keep_best"]) == (BN_ROWS, 1, True)
    assert ctl["data"] == cfg("modern/i003_final.yaml")["data"]  # the full protocol data of every comparison
    assert (REPO / "memory" / "experiments" / f"{I007['i007_control.yaml'][0]}.md").is_file()


def test_i007_drop_is_the_control_with_the_drop_only():
    # E043, Setup: the control with data.drop_val_twins: true, a data key, so a new training hash
    ctl, drop = cfg("modern/i007_control.yaml"), cfg("modern/i007_drop_val_twins.yaml")
    assert changed(ctl, drop) == {"experiment.name", "data.drop_val_twins"}
    assert set(diff_configs([ctl, drop])) == {"data.drop_val_twins"}  # it enters the run id
    assert drop["data"]["drop_val_twins"] is True
    assert (drop["experiment"]["name"], config_hash(drop)) == ("i007-drop-val-twins", "e21f9a8fbb")
    assert train.twin_settings(drop) == {"twin_readouts": True, "ema_keep_best_nodup": True, "drop_val_twins": True}
    assert (REPO / "memory" / "experiments" / f"{I007['i007_drop_val_twins.yaml'][0]}.md").is_file()


@pytest.mark.parametrize("rel", CONFIGS)
def test_no_config_but_the_i007_ones_sets_their_keys(rel):
    # off is the default: every other config trains and reads its runs with the code it ran before
    c = cfg(rel)
    name = rel.removeprefix("modern/")
    want = {"twin_readouts": name in I007, "ema_keep_best_nodup": name in I007,
            "drop_val_twins": name == "i007_drop_val_twins.yaml"}
    assert train.twin_settings(c) == want, rel
    assert ("drop_val_twins" in (c.get("data") or {})) == want["drop_val_twins"], rel
    assert {k for k in I007_RUNTIME if k.split(".")[1] in (c.get("runtime") or {})} == (I007_RUNTIME if name in I007
                                                                                          else set()), rel


# Every config's run id (labmind.config.config_hash), frozen: an edit that changes one must come with new queue entries
# and readouts. e034_objformer.yaml and e041_objformer_pairs.yaml joined with the rate of E034's check (2e-3, queue
# q018); with their null placeholder they had no runs.
RUN_ID_HASHES = {
    "baldi2014/dn6_all.yaml": "eabadcd035",
    "baldi2014/dn6_all_published.yaml": "0e71ceec0f",
    "baldi2014/dn_all.yaml": "204cf4066b",
    "baldi2014/dn_all_200.yaml": "e5ba492053",
    "baldi2014/dn_all_published.yaml": "ec4849840c",
    "baldi2014/dn_all_released.yaml": "f8ef8b3ff7",
    "baldi2014/dn_high.yaml": "e38b6fec8f",
    "baldi2014/dn_low.yaml": "699a48e3ba",
    "baldi2014/nn_all.yaml": "5c32269f5c",
    "baldi2014/nn_high.yaml": "769089651f",
    "baldi2014/nn_low.yaml": "c880d324fa",
    "base.yaml": "204cf4066b",
    "modern/e032_distill.yaml": "00eeef66c9",
    "modern/e034_lrcheck_1e-3.yaml": "2c65c63894",
    "modern/e034_lrcheck_2e-3.yaml": "8e71e8f048",
    "modern/e034_lrcheck_4e-3.yaml": "1190a6fccd",
    "modern/e034_objformer.yaml": "b3446b2f12",
    "modern/e040_tabm.yaml": "f0893afa0a",
    "modern/e041_objformer_pairs.yaml": "da6f2828b5",
    "modern/e047_curve_mlp_1250000.yaml": "1251ea4fed",  # E047, queue q019
    "modern/e047_curve_mlp_2500000.yaml": "c021a772ff",
    "modern/e047_curve_mlp_312500.yaml": "d75d629028",
    "modern/e047_curve_mlp_5000000.yaml": "cfc13529e6",
    "modern/e047_curve_mlp_625000.yaml": "aed01378f1",
    "modern/e047_curve_mlp_wdfixed_1250000.yaml": "e8ad015283",
    "modern/e047_curve_mlp_wdfixed_2500000.yaml": "c1b5cbd8dc",
    "modern/e047_curve_mlp_wdfixed_312500.yaml": "91ab3b1b2a",
    "modern/e047_curve_mlp_wdfixed_5000000.yaml": "de7422ff5a",
    "modern/e047_curve_mlp_wdfixed_625000.yaml": "8be0c4442a",
    "modern/e047_curve_objformer_1250000.yaml": "6069e67e0f",
    "modern/e047_curve_objformer_2500000.yaml": "b9c8264d39",
    "modern/e047_curve_objformer_5000000.yaml": "490185d82f",
    "modern/e049_objformer_d8.yaml": "405d818676",  # E049, queue q020
    "modern/e049_objformer_w128.yaml": "4f3d0b421f",
    "modern/i002_control.yaml": "427d380b5e",
    "modern/i002_cutout.yaml": "c388524511",
    "modern/i002_dropout0.1.yaml": "8ee4930a6d",
    "modern/i002_dropout0.2.yaml": "ead20ff4ea",
    "modern/i002_final.yaml": "e436bf34ef",
    "modern/i002_symmetry.yaml": "94f061ec2c",
    "modern/i002_wd1e-2.yaml": "352ab05af7",
    "modern/i002_wd1e-3.yaml": "5684e72559",
    "modern/i002_wd2e-2.yaml": "87a97516e5",
    "modern/i002_wd2e-2_120ep.yaml": "e436bf34ef",
    "modern/i002_wd2e-2_symmetry.yaml": "5d777b19e9",
    "modern/i002_wd4e-2.yaml": "c7116377e7",
    "modern/i003_8x512_ln_res.yaml": "a21b1de519",
    "modern/i003_control_8x512.yaml": "313046bbf4",
    "modern/i003_dropout01_b2.yaml": "4bebfc40a5",
    "modern/i003_dropout01_bn.yaml": "a19bd4bd39",
    "modern/i003_dropout01_ln.yaml": "e195d658fc",
    "modern/i003_final.yaml": "1732524321",
    "modern/i003_final_wd4e-2.yaml": "ece0601371",
    "modern/i003_replay_dropout01.yaml": "8ee4930a6d",
    "modern/i003_replay_final.yaml": "e436bf34ef",
    "modern/i003_replay_wd4e-2.yaml": "c7116377e7",
    "modern/i003_wd2e-2_b2.yaml": "5cbf7157a0",
    "modern/i003_wd2e-2_bn.yaml": "92e932d6a4",
    "modern/i003_wd2e-2_ln.yaml": "489c1e4dce",
    "modern/i003_wd4e-2_b2.yaml": "d496aa2a64",
    "modern/i003_wd4e-2_bn.yaml": "66abf80829",
    "modern/i003_wd4e-2_ln.yaml": "e70557712c",
    "modern/i006_adamc_hidden.yaml": "f73812f3cc",
    "modern/i006_control.yaml": "92e932d6a4",
    "modern/i006_wd8e-2.yaml": "4217e69737",
    "modern/i006_wd8e-2_hidden.yaml": "4423402d14",
    "modern/i006_wd8e-2_output.yaml": "6e0fb7724f",
    "modern/i007_control.yaml": "92e932d6a4",
    "modern/i007_drop_val_twins.yaml": "e21f9a8fbb",
    "modern/mlp_adamw.yaml": "2e42d05b76",
    "modern/mlp_adamw_120ep.yaml": "6f10c8bd25",
    "modern/mlp_adamw_5x1024_lr1e-3.yaml": "da618b206c",
    "modern/mlp_adamw_8x512.yaml": "313046bbf4",
    "modern/mlp_adamw_lr1e-3.yaml": "f036f28c2c",
    "modern/mlp_adamw_lr4e-3.yaml": "b3b31322e2",
    "screen/dn_all.yaml": "5c36abaa06",
    "smoke.yaml": "6a019940f9",
}


@pytest.mark.parametrize("rel", CONFIGS)
def test_every_config_keeps_its_run_id(rel):
    assert config_hash(cfg(rel)) == RUN_ID_HASHES[rel], rel  # a new config gets its line here


def test_the_frozen_run_ids_name_every_config():
    assert set(RUN_ID_HASHES) == set(CONFIGS)


def test_q017_runs_the_screen_seed_major_with_its_run_ids():
    q = load_yaml(REPO / "queue" / "q017-i007-screen.yaml")
    assert q["name"] == "q017-i007-screen" and q["estimated_hours"] == pytest.approx(3.1)
    for needle in ("tests/test_i007_readouts_mps.py", "HIGGS_MPS_CHECK=1", "q007-dn6-published.yaml", "--notify",
                   "q015-e032-distill.yaml", "q016-tabm-objformer-check.yaml", "i007_screen_readout.py",
                   "No test evaluation", "3.1 h"):
        assert needle in q["description"], needle
    runs = q["runs"]
    assert len(runs) == 6
    for i, e in enumerate(runs):
        name, seed = I007_ORDER[i % 2], 1 + i // 2
        rec = I007[name][0]
        assert (e["config"], e["seeds"], e["record"]) == (f"configs/modern/{name}", [seed], rec)
        assert not e.get("overrides") and e["note"].startswith(f"{rec[:4]} seed {seed} ")
        assert f"(run id {_run_id(f'modern/{name}', seed)})" in e["note"] and "min" in e["note"]
        assert _run_id(f"modern/{name}", seed).split("-s")[0] in q["description"]
    assert "--only" not in q["description"]  # one terminal: two batch-1024 runs share the GPU no better


def test_i007_readout_names_the_queued_runs():
    path = REPO / "analysis" / "i007_screen_readout.py"
    spec = importlib.util.spec_from_file_location("i007_screen_readout", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    assert list(mod.ARMS) == ["E042", "E043"] and (mod.CONTROL, mod.F3) == ("E042", "E043")
    for (key, arm), name in zip(mod.ARMS.items(), I007_ORDER):
        rec, exp, h = I007[name]
        assert (arm.config, arm.record, arm.name, arm.hash, arm.drop) == (f"modern/{name}", rec, exp, h,
                                                                           name == "i007_drop_val_twins.yaml")
        assert key == rec[:4] and mod.RUN_IDS[key] == {s: _run_id(f"modern/{name}", s) for s in (1, 2, 3)}
    assert mod.RECORDS["E044"] == "E044-i007-f2-select-each-ema-s-epoch-on-the-a"
    assert (REPO / "memory" / "experiments" / f"{mod.RECORDS['E044']}.md").is_file()
    q = load_yaml(REPO / mod.QUEUE)
    queued = sorted(_run_id(e["config"].removeprefix("configs/"), e["seeds"][0]) for e in q["runs"])
    assert queued == sorted(r for v in mod.RUN_IDS.values() for r in v.values())
    assert mod.E035 == ("i006-control", config_hash(cfg("modern/i006_control.yaml")))
    c = cfg("modern/i007_control.yaml")
    assert mod.BN_REESTIMATE["rows"] == c["runtime"]["ema_bn_reestimate_rows"] == BN_ROWS
    assert mod.EPOCHS == c["train"]["max_epochs"] and [ema_name(k) for k in c["train"]["ema_windows_epochs"]] == list(
        mod.EMAS)


# ---------------------------------------------------------------- E034's and E041's screens (queue q018)
SCREENS = {  # file: (record, experiment.name, run-id hash), in the queue's order within each seed
    "e034_objformer.yaml": (E034_RECORD, "e034-objformer", "b3446b2f12"),
    "e041_objformer_pairs.yaml": (E041_RECORD, "e041-objformer-pairs", "da6f2828b5"),
}
Q018_COMMAND = ("HIGGS_MPS_CHECK=1 .venv.nosync/bin/python -m pytest -q -rs tests/test_models_mps.py && "
                ".venv.nosync/bin/labmind queue run queue/q018-objformer-screens.yaml --notify; "
                ".venv.nosync/bin/labmind queue run queue/q007-dn6-published.yaml --notify")


def test_q018_runs_the_two_screens_seed_major_with_their_run_ids():
    q = load_yaml(REPO / "queue" / "q018-objformer-screens.yaml")
    assert q["name"] == "q018-objformer-screens" and q["estimated_hours"] == pytest.approx(12.6)
    for needle in (Q018_COMMAND, "Ctrl-C once", "not measured on the GPU", "No test evaluation", "12.6 h",
                   "--split val --checkpoint ema1_best --device cpu", "0.901138", "0.902552", "0.902649", "0.0003"):
        assert needle in q["description"], needle
    runs = q["runs"]
    assert len(runs) == 6
    for i, e in enumerate(runs):
        name, seed = list(SCREENS)[i % 2], 1 + i // 2
        rec, exp, h = SCREENS[name]
        run_id = f"{exp}/{h}-s{seed}"
        assert (e["config"], e["seeds"], e["record"]) == (f"configs/modern/{name}", [seed], rec)
        assert _run_id(f"modern/{name}", seed) == run_id and RUN_ID_HASHES[f"modern/{name}"] == h
        assert not e.get("overrides") and e["note"].startswith(f"{rec[:4]} seed {seed} ")
        assert f"(run id {run_id})" in e["note"] and run_id in q["description"]
        c = cfg(f"modern/{name}")
        assert (c["optim"]["lr"], c["train"]["max_epochs"], c["train"]["early_stopping"]["min_epochs"]) == (
            E034_LR, 40, 40)
        assert (REPO / "memory" / "experiments" / f"{rec}.md").is_file()
    assert "--only" not in q["description"]  # one terminal: two batch-1024 runs share the GPU no better


# ---------------------------------------------------------------- E049's sizes and E050's seeds (queue q020)
E049_RECORD = "E049-capacity-of-the-object-transformer-at-10"
E050_RECORD = "E050-two-more-e041-seeds-for-the-transformer"
# file: (experiment.name, run-id hash, the model keys it sets, parameters, multiply-adds per event counted as E041's
# record counts them: analysis/q018_rules.py's mac_count, which analysis/q020_readout.py's macs_per_event repeats)
E049_ARMS = {
    "e049_objformer_w128.yaml": ("e049-objformer-w128", "4f3d0b421f", {"width": 128, "heads": 8}, 801_929, 6_441_344),
    "e049_objformer_d8.yaml": ("e049-objformer-d8", "405d818676", {"depth": 8}, 406_533, 3_286_080),
}
E041_PARAMS, E041_MACS = 206_597, 1_680_448  # E041, Setup (1.6804M)
Q020 = "queue/q020-e049-capacity-e050-seeds.yaml"
Q020_ORDER = [("e049_objformer_w128.yaml", 1, E049_RECORD), ("e049_objformer_d8.yaml", 1, E049_RECORD),
              ("e041_objformer_pairs.yaml", 4, E050_RECORD), ("e041_objformer_pairs.yaml", 5, E050_RECORD)]
Q020_COMMAND = ("while pgrep -f 'queue run queue/q007' >/dev/null; do sleep 120; done; HIGGS_MPS_CHECK=1 "
                ".venv.nosync/bin/python -m pytest -q -rs tests/test_models_mps.py && "
                ".venv.nosync/bin/labmind queue run queue/q020-e049-capacity-e050-seeds.yaml --notify")


def _load_q020_readout():
    path = REPO / "analysis" / "q020_readout.py"
    spec = importlib.util.spec_from_file_location("q020_readout", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _header(rel: str) -> str:
    """A config's leading comment, as one line."""
    lines = (REPO / "configs" / rel).read_text().splitlines()
    return " ".join(line.removeprefix("#").strip() for line in lines if line.startswith("#"))


@pytest.mark.parametrize("name", list(E049_ARMS))
def test_e049_arm_is_e041_with_its_model_keys_and_nothing_else(name, tmp_path, monkeypatch):
    e041, arm = cfg("modern/e041_objformer_pairs.yaml"), cfg(f"modern/{name}")
    exp, h, keys, params, _ = E049_ARMS[name]
    assert changed(e041, arm) == {"experiment.name"} | {f"model.{k}" for k in keys}
    assert diff_configs([e041, arm]) == {f"model.{k}": [e041["model"][k], v] for k, v in keys.items()}
    # the file sets only these: every other key, the rate included, is E041's
    assert load_yaml(REPO / "configs" / "modern" / name) == {
        "extends": "e041_objformer_pairs.yaml", "experiment": {"name": exp}, "model": keys}
    assert arm["experiment"]["name"] == exp and config_hash(arm) == h == RUN_ID_HASHES[f"modern/{name}"]
    assert arm["optim"]["lr"] == E034_LR and arm["model"]["pair_bias"] == {"widths": [64, 64]}
    with torch.device("meta"):
        model = build_model(28, arm["model"])
    assert isinstance(model, ObjectTransformer) and model.pairs is not None and count_params(model) == params
    assert len(model.blocks) == arm["model"]["depth"]
    assert all(b.qkv.in_features // b.heads == 16 for b in model.blocks)  # head width 16, as E041's
    refuses_a_null_rate(f"modern/{name}", tmp_path, monkeypatch)


def test_e049_multiply_adds_per_event_are_the_numbers_the_configs_state():
    mod = _load_q020_readout()
    # one batch of 64 rows, as mac_count's; the count depends on shapes only, so random rows stand in for the data
    X = torch.randn(64, 28, generator=torch.Generator().manual_seed(0)).numpy()
    e041 = mod.macs_per_event(cfg("modern/e041_objformer_pairs.yaml")["model"], X)
    assert (e041["total"], e041["params"]) == (E041_MACS, E041_PARAMS)
    for name, (_, _, _, params, macs) in E049_ARMS.items():
        got = mod.macs_per_event(cfg(f"modern/{name}")["model"], X)
        assert (got["total"], got["params"]) == (macs, params), name
        assert got["total"] == got["linear"] + got["attention"] + got["placement"]
        head = _header(f"modern/{name}")
        for needle in (f"{params:,} parameters (E041 {E041_PARAMS:,})", f"{macs / 1e6:.4f}M multiply-adds per event",
                       f"{macs / E041_MACS:.2f} times E041's {E041_MACS / 1e6:.4f}M",
                       f"{got['linear']:,.0f} in the linear layers", f"{got['pair_linear']:,} in the pair network",
                       f"{got['attention']:,} in the attention products", f"{got['placement']:,} in the dense product",
                       "Queue q020"):
            assert needle in head, (name, needle)


def test_q020_runs_e049s_arms_then_e050s_seeds_with_their_run_ids():
    q = load_yaml(REPO / Q020)
    assert q["name"] == "q020-e049-capacity-e050-seeds" and q["estimated_hours"] == pytest.approx(12.9)
    runs = q["runs"]
    assert [(e["config"], e["seeds"], e["record"]) for e in runs] == [
        (f"configs/modern/{name}", [seed], rec) for name, seed, rec in Q020_ORDER]
    run_ids = [_run_id(f"modern/{name}", seed) for name, seed, _ in Q020_ORDER]
    assert run_ids == ["e049-objformer-w128/4f3d0b421f-s1", "e049-objformer-d8/405d818676-s1",
                       "e041-objformer-pairs/da6f2828b5-s4", "e041-objformer-pairs/da6f2828b5-s5"]
    for e, (name, seed, rec), run_id in zip(runs, Q020_ORDER, run_ids):
        # no overrides: E050's seeds train E041's config as it is, under the run id of q018's seeds 1-3
        assert not e.get("overrides") and e["note"].startswith(f"{rec[:4]} seed {seed} (run id {run_id})")
        assert re.search(r"about \d\.\d+-\d\.\d+ h", e["note"]) and run_id in q["description"]
        assert (REPO / "memory" / "experiments" / f"{rec}.md").is_file()
    evaluate = (".venv.nosync/bin/python -m higgs.evaluate " + " ".join(run_ids)
                + " --split val --checkpoint ema1_best --device cpu")
    for needle in (Q020_COMMAND, evaluate, "analysis/q020_readout.py", "tests/test_q020_readout.py",
                   "No test evaluation", "12.9 h", "12.4-13.4 h", "0.908984", "0.910938", "7,388.4", "1e-6"):
        assert needle in q["description"], needle
    assert "--only" not in q["description"]  # one terminal: two runs share the GPU at 1.02-1.05 times one's throughput
    assert "--split test" not in q["description"]


def test_q020_readout_names_the_queued_runs():
    mod = _load_q020_readout()
    assert mod.QUEUE == Q020 and mod.RECORDS == {"E049": E049_RECORD, "E050": E050_RECORD}
    specs = {**mod.ARMS, "E041": mod.E041}
    for spec in specs.values():
        c = cfg(spec.config)
        assert (spec.name, spec.hash) == (c["experiment"]["name"], config_hash(c)), spec.key
    assert [a.config for a in mod.ARMS.values()] == [f"modern/{name}" for name in E049_ARMS]  # the width arm first
    assert mod.E041.config == "modern/e041_objformer_pairs.yaml"
    q = load_yaml(REPO / Q020)
    assert [specs[k].run_id(s) for k, s in mod.QUEUE_ORDER] == [
        _run_id(e["config"].removeprefix("configs/"), e["seeds"][0]) for e in q["runs"]]
    # E041's seeds 1-3 (q018) give the comparator and T; seeds 4 and 5 are E050's
    assert (mod.OLD_SEEDS, mod.NEW_SEEDS, mod.ARM_SEED) == ((1, 2, 3), (4, 5), 1)
    assert mod.COMPARATOR == 0.908984 and mod.KNOWN["T, seeds 1-3"][0] == 0.910938

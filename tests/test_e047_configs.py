"""E047's configs and queue (q019): validation AUC against the number of training rows for E035's MLP and E034's object
transformer (rule amended 2026-12-19). Each config extends its arm's parent (i006_control.yaml, E035;
e034_objformer.yaml, E034) and sets experiment.name, data.train_limit and runtime.log_every_steps 100; the primary arms
also set optim.weight_decay to the parent's times 10M/n (arxiv:2405.13698), the only decay key in effect in either
chain, and the secondary MLP arm keeps E035's decay. Each config reads the first n training rows and all 500,000
validation rows, its 262,144 BatchNorm re-estimation rows lie inside the n rows, its warm-up, cosine and EMA windows are
counted in epochs of the n rows, and its decay reaches the optimizer. The queue has one entry per run, in its order,
with the record, seeds and run ids of E047's Setup, the readout command for every run id, and no run id is E035's or
E034's (CPU, no data, no training)."""
import re
from collections import Counter
from fractions import Fraction
from pathlib import Path

import pytest
import torch

from labmind.config import config_hash, diff_configs, load_config, load_yaml

from higgs import data, train
from higgs.ema import batchnorm_layers, ema_beta, reestimation_rows
from higgs.model import build_model, model_kind
from higgs.schedules import lr_at

REPO = Path(__file__).resolve().parents[1]
RECORD = "E047-validation-auc-against-the-number-of-tra"
QUEUE = REPO / "queue" / "q019-e047-learning-curve.yaml"
FULL = 10_000_000  # the paper protocol's training rows: the parents' n
SIZES = (312_500, 625_000, 1_250_000, 2_500_000, 5_000_000)
ARMS = {  # arm: (parent config, the parent's experiment.name and run-id hash, this arm's experiment.name, whether
    #             its decay is scaled with n, {n: the config's run-id hash}), frozen: an edit that changes one needs new
    #             queue entries
    "mlp": ("i006_control.yaml", "i006-control", "92e932d6a4", "e047-curve-mlp", True,
            {312_500: "d75d629028", 625_000: "aed01378f1", 1_250_000: "1251ea4fed", 2_500_000: "c021a772ff",
             5_000_000: "cfc13529e6"}),
    "objformer": ("e034_objformer.yaml", "e034-objformer", "b3446b2f12", "e047-curve-objformer", True,
                  {1_250_000: "6069e67e0f", 2_500_000: "b9c8264d39", 5_000_000: "490185d82f"}),
    # E035's decay unscaled: the same configurations as the MLP arm of the first draft, so the same hashes
    "mlp-wdfixed": ("i006_control.yaml", "i006-control", "92e932d6a4", "e047-curve-mlp-wdfixed", False,
                    {312_500: "91ab3b1b2a", 625_000: "8be0c4442a", 1_250_000: "e8ad015283", 2_500_000: "c1b5cbd8dc",
                     5_000_000: "de7422ff5a"}),
}
CONFIGS = [(arm, n) for arm, spec in ARMS.items() for n in spec[5]]
DECAY_KEYS = ("weight_decay", "l2_coeff", "weight_decay_hidden", "weight_decay_output")  # the numeric decay keys
# The queue's order: the primary MLP's seed 1 from the smallest size up (the smallest run, with the largest decay, is
# the first check of the new settings), the transformer from the largest size down (its 5M point gives the 5M-to-10M
# gain first), the primary MLP's seed-2 replicates at 5M and 2.5M, then the secondary arm from the smallest size up; a
# queue stopped early leaves whole runs and the decisive points first.
ORDER = ([("mlp", n, 1) for n in SIZES] + [("objformer", n, 1) for n in (5_000_000, 2_500_000, 1_250_000)]
         + [("mlp", 5_000_000, 2), ("mlp", 2_500_000, 2)] + [("mlp-wdfixed", n, 1) for n in SIZES])
E035_RUNS = [f"i006-control/92e932d6a4-s{s}" for s in (1, 2, 3)]  # q014: the 10M point of both MLP arms
E034_RUNS = [f"e034-objformer/b3446b2f12-s{s}" for s in (1, 2, 3)]  # q018: the transformer's 10M point
PROTOCOL_ROWS = 11_000_000  # rows of the prepared X.npy (the paper protocol's splits need all of them)
Q019_COMMAND = (".venv.nosync/bin/labmind queue run queue/q019-e047-learning-curve.yaml --notify; "
                ".venv.nosync/bin/labmind queue run queue/q007-dn6-published.yaml --notify")
READOUT = re.compile(r"python -m higgs\.evaluate ((?:[^\s-]\S* )+)--split val --checkpoint ema1_best --device cpu")


def rel(arm: str, n: int) -> str:
    return f"modern/e047_curve_{arm.replace('-', '_')}_{n}.yaml"


def cfg(path: str) -> dict:
    return load_config(REPO / "configs" / path, [])


def run_id(arm: str, n: int, seed: int) -> str:
    c = cfg(rel(arm, n))
    return f"{c['experiment']['name']}/{config_hash(c)}-s{seed}"


def scaled_decay(arm: str, n: int) -> Fraction:
    """The arm's weight decay at n as an exact fraction: E035's and E034's 2e-2, times 10M/n in the primary arms."""
    return Fraction(2, 100) * (Fraction(FULL, n) if ARMS[arm][4] else 1)


def test_the_e047_configs_are_the_thirteen_of_the_record():
    on_disk = {p.name for p in (REPO / "configs" / "modern").glob("e047_*.yaml")}
    assert on_disk == {Path(rel(arm, n)).name for arm, n in CONFIGS} and len(on_disk) == 13
    assert (REPO / "memory" / "experiments" / f"{RECORD}.md").is_file()


@pytest.mark.parametrize("arm,n", CONFIGS)
def test_each_config_differs_from_its_parent_only_in_name_rows_log_interval_and_scaled_decay(arm, n):
    parent_file, parent_name, parent_hash, name, scaled, hashes = ARMS[arm]
    # the file itself: extends, experiment.name, data.train_limit, runtime.log_every_steps and, in the primary arms,
    # optim.weight_decay, nothing else
    raw = load_yaml(REPO / "configs" / rel(arm, n))
    want = {"extends": parent_file, "experiment": {"name": name}, "data": {"train_limit": n},
            "runtime": {"log_every_steps": 100}}
    if scaled:
        want["optim"] = {"weight_decay": float(scaled_decay(arm, n))}
    assert raw == want
    assert type(raw["data"]["train_limit"]) is int and type(raw["runtime"]["log_every_steps"]) is int
    text = (REPO / "configs" / rel(arm, n)).read_text()
    if scaled:  # written as the exact decimal (0.64, not 0.6400000001) and stated with its formula in the header
        written = re.search(r"^  weight_decay: (\S+)$", text, re.M).group(1)
        assert Fraction(written) == scaled_decay(arm, n) and written == f"{float(scaled_decay(arm, n)):.2f}"
        assert f"2e-2 x 10,000,000 / n = 2e-2 x {FULL // n} = {written}" in text
    parent, c = cfg(f"modern/{parent_file}"), cfg(rel(arm, n))
    keys = {"experiment.name", "data.train_limit", "runtime.log_every_steps"} | ({"optim.weight_decay"} if scaled
                                                                                 else set())
    assert set(diff_configs([parent, c], include_non_semantic=True)) == keys
    assert diff_configs([parent, c]) == {"data.train_limit": [None, n], **(  # the differences in the run id
        {"optim.weight_decay": [0.02, float(scaled_decay(arm, n))]} if scaled else {})}
    assert parent["data"]["train_limit"] is None  # the parent trains on all 10M rows
    assert parent["data"]["val_limit"] is None and c["data"]["val_limit"] is None
    assert parent["runtime"]["log_every_steps"] == 2000 and c["runtime"]["log_every_steps"] == 100
    assert (parent["experiment"]["name"], config_hash(parent)) == (parent_name, parent_hash)
    assert (c["experiment"]["name"], config_hash(c)) == (name, hashes[n])
    assert model_kind(c["model"]) == ("objformer" if arm == "objformer" else "mlp")


@pytest.mark.parametrize("arm,n", CONFIGS)
def test_every_decay_key_is_the_parents_times_10m_over_n_in_the_primary_arms(arm, n):
    parent, c = cfg(f"modern/{ARMS[arm][0]}")["optim"], cfg(rel(arm, n))["optim"]
    factor = FULL / n if ARMS[arm][4] else 1.0
    assert parent["name"] == c["name"] == "adamw"
    for key in DECAY_KEYS:  # every decay value the parent's chain sets, scaled the same way (0 stays 0)
        assert (key in parent) == (key in c), key
        if key in parent:
            assert c[key] == pytest.approx(parent[key] * factor, rel=1e-12, abs=0.0), key
    assert (parent["weight_decay"], parent["l2_coeff"]) == (0.02, 0.0)  # the only decay in effect is AdamW's
    assert train.weight_decay_split(parent) is None and train.weight_decay_split(c) is None  # no per-group decay
    assert "weight_decay_schedule" not in parent and "weight_decay_schedule" not in c
    assert Fraction(c["weight_decay"]).limit_denominator(10_000) == scaled_decay(arm, n)


@pytest.mark.parametrize("arm,n", CONFIGS)
def test_the_decay_reaches_the_optimizer_on_the_weight_matrices_only(arm, n):
    c = cfg(rel(arm, n))
    torch.manual_seed(0)
    model = build_model(28, c["model"])
    opt, l2_in_loss = train.make_optimizer(model, c["optim"])
    assert isinstance(opt, torch.optim.AdamW) and not l2_in_loss  # optim.l2_coeff 0.0: no L2 term in the loss
    decay, other = opt.param_groups
    assert decay["weight_decay"] == float(scaled_decay(arm, n)) and other["weight_decay"] == 0.0
    assert {id(p) for p in decay["params"]} == {id(w) for w in model.weight_matrices()}
    assert decay["lr"] == other["lr"] == c["optim"]["lr"]


@pytest.mark.parametrize("arm,n", CONFIGS)
def test_the_primary_arms_keep_adamws_timescale_in_epochs(arm, n):
    # tau_epoch = 1 / (lr x wd x n / B): lr x wd x n is the parent's exactly in the primary arms (wd x n = 2e-2 x 10M),
    # and with steps per epoch n // B its value differs from the parent's by the floor alone (below 0.1%); unscaled it
    # grows as 10M / n (41 epochs at 312,500 for the MLP)
    c, parent = cfg(rel(arm, n)), cfg(f"modern/{ARMS[arm][0]}")
    bs, lr = c["train"]["batch_size"], c["optim"]["lr"]
    assert lr == parent["optim"]["lr"] == (2.0e-3 if arm == "objformer" else 4.0e-3)

    def tau(wd: float, rows: int) -> float:
        return 1.0 / (lr * wd * (rows // bs))

    tau_full = tau(parent["optim"]["weight_decay"], FULL)
    if ARMS[arm][4]:
        assert Fraction(c["optim"]["weight_decay"]).limit_denominator(10_000) * n == Fraction(2, 100) * FULL
        assert tau(c["optim"]["weight_decay"], n) == pytest.approx(tau_full, rel=1e-3)
    else:
        assert tau(c["optim"]["weight_decay"], n) == pytest.approx(tau_full * FULL / n, rel=1e-3)
    assert tau_full == pytest.approx(1.28 if arm != "objformer" else 2.56, abs=0.005)


def test_the_run_ids_are_new_and_distinct_from_each_other_and_from_e035_and_e034():
    ids = [run_id(arm, n, seed) for arm, n, seed in ORDER]
    assert len(set(ids)) == len(ids) == 15
    assert not set(ids) & set(E035_RUNS + E034_RUNS)
    for arm, n in CONFIGS:
        _, parent_name, parent_hash, name, _, _ = ARMS[arm]
        c = cfg(rel(arm, n))
        assert config_hash(c) != parent_hash and c["experiment"]["name"] == name != parent_name
    # one hash per size and arm: no two configs share a run folder (the arms differ in experiment.name and the primary
    # arms in the decay, so even the MLP arms' hashes differ)
    assert len({config_hash(cfg(rel(arm, n))) for arm, n in CONFIGS}) == len(CONFIGS)
    assert len({config_hash(cfg(rel(arm, n))) for arm, n in CONFIGS} | {"92e932d6a4", "b3446b2f12"}) == 15


@pytest.mark.parametrize("arm,n", CONFIGS)
def test_each_config_reads_the_first_n_training_rows_and_all_validation_rows(arm, n):
    parent, c = cfg(f"modern/{ARMS[arm][0]}"), cfg(rel(arm, n))
    assert c["data"]["protocol"] == "paper" and data.feature_columns(c["data"]) == (0, 28)
    assert data.split_rows(c["data"], "train", PROTOCOL_ROWS) == slice(0, n)
    assert data.split_rows(parent["data"], "train", PROTOCOL_ROWS) == slice(0, FULL)
    for d in (c["data"], parent["data"]):  # the 500,000 validation rows of every comparison, untouched
        assert data.split_rows(d, "val", PROTOCOL_ROWS) == slice(10_000_000, 10_500_000)


@pytest.mark.parametrize("arm,n", CONFIGS)
def test_the_batchnorm_reestimation_rows_lie_inside_the_training_rows(arm, n):
    c = cfg(rel(arm, n))
    rows, bs = c["runtime"]["ema_bn_reestimate_rows"], c["train"]["batch_size"]
    # inherited from E035 (a runtime key); higgs.train refuses more rows than n, with or without BatchNorm
    assert rows == 262_144 and type(rows) is int and rows % bs == 0 and rows <= n
    idx = reestimation_rows(n, rows)
    assert idx.size == rows and len(set(idx.tolist())) == rows and 0 <= idx.min() and idx.max() < n
    with torch.device("meta"):
        model = build_model(28, c["model"])
    assert bool(batchnorm_layers(model)) == (arm != "objformer")  # the transformer has nothing to re-estimate
    assert not train.ema_bn_choice_missing(c, model)


@pytest.mark.parametrize("arm,n", CONFIGS)
def test_the_schedules_and_emas_are_counted_in_epochs_of_the_n_rows(arm, n):
    c = cfg(rel(arm, n))
    tr, rt, lr = c["train"], c["runtime"], c["optim"]["lr"]
    sched, spe, epochs = c["schedule"]["lr"], n // tr["batch_size"], tr["max_epochs"]
    assert (epochs, tr["early_stopping"]["min_epochs"], tr["select"]) == (40, 40, "final")  # MonitorBased deferred
    assert (sched["kind"], sched["warmup_epochs"], sched["min_lr"]) == ("cosine", 1, 1e-5)
    assert "total_epochs" not in sched  # the cosine spans train.max_epochs of these rows
    assert lr == (2.0e-3 if arm == "objformer" else 4.0e-3)
    assert lr_at(0, 0, lr, sched, spe, epochs) == pytest.approx(lr / spe)  # one warm-up epoch of the n rows
    assert lr_at(spe - 1, 0, lr, sched, spe, epochs) == pytest.approx(lr)
    assert lr_at(epochs * spe - 1, epochs - 1, lr, sched, spe, epochs) == pytest.approx(1e-5, rel=1e-3)
    assert tr["ema_windows_epochs"] == [1, 5] and (rt["ema_eval_every_epochs"], rt["ema_keep_best"]) == (1, True)
    for k in tr["ema_windows_epochs"]:  # windows of k epochs of these rows, updated every 16 steps
        assert 0 < ema_beta(k, spe, tr.get("ema_every_steps", 16)) < 1


def test_every_size_writes_training_records():
    # what the config headers state: a training record every runtime.log_every_steps (100) steps within an epoch, so
    # every size logs its training loss (with E035's 2,000 the runs up to 1.25M rows would write none)
    for arm, n in CONFIGS:
        c = cfg(rel(arm, n))
        records = (n // c["train"]["batch_size"]) // c["runtime"]["log_every_steps"]
        assert records == {312_500: 3, 625_000: 6, 1_250_000: 12, 2_500_000: 24, 5_000_000: 48}[n], (arm, n)
        assert (n // c["train"]["batch_size"]) // 2000 == {312_500: 0, 625_000: 0, 1_250_000: 0, 2_500_000: 1,
                                                           5_000_000: 2}[n]


def test_q019_runs_one_entry_per_run_in_its_order_with_the_run_ids():
    q = load_yaml(QUEUE)
    assert q["name"] == "q019-e047-learning-curve" and q["created_by"] == "agent"
    assert q["estimated_hours"] == pytest.approx(3.6)
    runs = q["runs"]
    assert [(e["config"], e["seeds"], e["record"]) for e in runs] == [
        (f"configs/{rel(arm, n)}", [seed], RECORD) for arm, n, seed in ORDER]
    for e, (arm, n, seed) in zip(runs, ORDER):
        assert not e.get("overrides") and e["note"].startswith(f"E047 {arm} n={n:,} seed {seed} ")
        rid = run_id(arm, n, seed)
        assert f"(run id {rid})" in e["note"] and rid in q["description"]
        if ARMS[arm][4]:
            assert f"weight decay {float(scaled_decay(arm, n)):.2f}" in e["note"]
    for needle in (Q019_COMMAND, "Ctrl-C once", "No test evaluation", "3.6 h", "--device cpu",
                   "analysis/e047_learning_curve.py", "twins-paper-e71f87dd402a.npz", "val_twins == 0", "477,163",
                   "2e-2 x 10,000,000/n", "runtime.log_every_steps 100", "80 epochs"):
        assert needle in q["description"], needle
    assert "--only" not in q["description"]  # one terminal: two batch-1024 runs share the GPU no better


def test_q019_gives_the_per_example_readout_command_for_every_run_id():
    # the analysis reads each run's eval/val@ema1_best_scores.npz: E047's 15 runs and the 10M points (E035's three
    # runs, E034's three), each named once in a higgs.evaluate command of the description
    q = load_yaml(QUEUE)
    named = [rid for m in READOUT.finditer(q["description"]) for rid in m.group(1).split()]
    want = [run_id(arm, n, seed) for arm, n, seed in ORDER] + E035_RUNS + E034_RUNS
    assert sorted(named) == sorted(want) and len(named) == len(set(named)) == 21
    assert q["description"].count("OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 nice -n 10 .venv.nosync/bin/python -m "
                                  "higgs.evaluate ") == len(list(READOUT.finditer(q["description"])))


def test_q019_seeds_are_those_of_the_record():
    # E047, Setup: the primary MLP seed 1 at every size and seed 2 at 2.5M and 5M; the transformer seed 1 at 1.25M,
    # 2.5M and 5M; the secondary MLP seed 1 at every size; every config is queued
    seeds = Counter((arm, n, seed) for arm, n, seed in ORDER)
    want = ({("mlp", n, 1) for n in SIZES} | {("mlp", n, 2) for n in (2_500_000, 5_000_000)}
            | {("objformer", n, 1) for n in (1_250_000, 2_500_000, 5_000_000)} | {("mlp-wdfixed", n, 1) for n in SIZES})
    assert set(seeds) == want and set(seeds.values()) == {1}
    assert {(arm, n) for arm, n, _ in ORDER} == set(CONFIGS)

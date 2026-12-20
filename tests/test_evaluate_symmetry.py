"""higgs.evaluate's eight-copy symmetry readout (``--symmetry-copies 8``, ``evaluate_run(..., symmetry_copies=8)``; E045)
against the file contract of analysis/final_ensemble_readout.py (CPU, synthetic data, seconds).

Off (the default, or 1) changes nothing and builds no group: the same json but its time stamp, the same score file
(``y`` and ``score``), the same printout and ledger entry, no other file. With 8: copy 0 is the plain readout's scores;
copy k is the network's readout of ``SymmetryGroup.apply(rows, k)``, the group built by ``SymmetryGroup.from_data`` from
the protocol's training rows (``data.train_limit`` does not apply; rows given as indices, as in the hackathon protocol,
are read through them); the score file holds exactly ``y`` (uint8, n), ``copies`` (float32, (8, n)) and ``score``
(float32, the float64 mean of the copies, cast); the json has split, checkpoint ``<checkpoint>_sym8``,
epoch, n, the AUC of the float64 mean and ``symmetry``; a test readout is one ledger entry per run under
``<checkpoint>_sym8``, a validation readout none; labmind reads it as ``test@ema1_best_sym8``. The model kinds: an MLP
at its final weights, BatchNorm MLPs at their kept 1-epoch EMA (statistics re-estimated, and the live network's), the
object transformer without and with pair biases, TabM. A network blind to the angle columns gives eight equal copies.
Other values, a feature set without angle columns and a test readout without a reason are refused before anything is
written. Every run, score file and ledger entry is in a temporary project, never the repository's."""
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from conftest import N_ROWS, write_synthetic_csv
from labmind.metrics import roc_auc
from labmind.project import find_project
from labmind.tracking.runs import load_run

from higgs import evaluate, train
from higgs.data import FEATURE_NAMES, prepare
from higgs.evaluate import evaluate_run
from higgs.model import build_model
from higgs.objformer import ETA_MAX, PHI_RANGES
from higgs.symmetry import ELEMENT_NAMES, N_ELEMENTS, SymmetryGroup
from higgs.train import predict

REPO = Path(__file__).resolve().parents[1]
RANGES = {"train": [0, 1200], "val": [1200, 1600], "test": [1600, 2000]}
TRAIN, VAL = slice(*RANGES["train"]), slice(*RANGES["val"])
ANGLES = [j for j, n in enumerate(FEATURE_NAMES) if n.endswith(("_phi", "_eta"))]
REASON = "unit test: E045's eight-copy readout (synthetic)"

TINY = """\
experiment:
  name: tiny
seed: 1
data:
  root: data/processed
  protocol: ranges
  ranges: {train: [0, 1200], val: [1200, 1600], test: [1600, 2000]}
  features: all
model:
  widths: [16, 16]
  activation: tanh
  init: paper
  init_std: {first: 0.1, hidden: 0.05, output: 0.001}
optim: {name: sgd, lr: 0.05, momentum: 0.9, l2_coeff: 1.0e-5}
schedule:
  lr: {kind: exp_decay_per_step, factor: 1.0000002, min_lr: 1.0e-6}
  momentum: {kind: linear_epochs, end: 0.99, saturate_epochs: 200, offset: 1}
train:
  batch_size: 50
  max_epochs: 3
  early_stopping: {monitor: val_objective, patience: 10, min_rel_improvement: 1.0e-5, min_epochs: 0}
  select: final
eval:
  significance: {n_signal: 100, n_background: 1000, rel_background_uncertainty: 0.05, min_background_mc: 20}
runtime: {device: cpu, log_every_steps: 5, checkpoint_every_minutes: 10}
"""
ADAMW = {"optim": {"name": "adamw", "lr": 3.0e-3, "weight_decay": 2.0e-2, "betas": [0.9, 0.999], "l2_coeff": 0.0},
         "schedule": {"lr": {"kind": "cosine", "warmup_epochs": 1, "min_lr": 1.0e-5}, "momentum": None}}
EMA = {"train": {"ema_windows_epochs": [1, 2], "ema_every_steps": 2,
                 "early_stopping": {"monitor": "val_loss", "patience": 10, "min_rel_improvement": 1.0e-5,
                                    "min_epochs": 3}},
       "runtime": {"ema_eval_every_epochs": 1, "ema_keep_best": True, "ema_bn_reestimate_rows": 600}}
MLP_BN = {"widths": [16, 16], "activation": "silu", "norm": "batch", "dropout": 0.0, "init": "torch"}
OBJ = {"kind": "objformer", "width": 16, "depth": 2, "heads": 2, "ffn_mult": 2, "pair_bias": None, "activation": "gelu",
       "norm": "layer", "dropout": 0.0, "init": "torch", "widths": None, "init_std": None, "dropout_top": None,
       "residual": None}
TABM = {"kind": "tabm", "k": 2, "widths": [16, 16], "activation": "silu", "norm": "batch", "dropout": 0.0,
        "init": "torch"}
RUNS = {  # experiment name -> the sections that replace (model, schedule) or update (the others) tiny.yaml's
    "tiny": {},  # tanh MLP, SGD: read at its final weights
    "invariant": {},  # the same network, its first layer's weights on the 11 angle columns set to 0 after training
    "limited": {"data": {"train_limit": 600}},  # trained on rows [0, 600) of the protocol's [0, 1200)
    "high": {"data": {"features": "high"}},  # the seven high-level columns: no angle column
    "mlp-bn": {**ADAMW, **EMA, "model": MLP_BN},  # E028's kind: kept EMA, BatchNorm statistics re-estimated
    "mlp-bn-live": {**ADAMW, **EMA, "model": MLP_BN, "runtime": {**EMA["runtime"], "ema_bn_reestimate_rows": None}},
    "obj": {**ADAMW, **EMA, "model": OBJ},  # E034's kind
    "obj-pairs": {**ADAMW, **EMA, "model": {**OBJ, "pair_bias": {"widths": [8]}}},  # E041's kind
    "tabm": {**ADAMW, **EMA, "model": TABM},
}


@dataclass
class Project:
    root: Path

    def run(self, name: str) -> Path:
        (d,) = (self.root / "runs" / name).iterdir()
        return d

    def run_id(self, name: str) -> str:
        return load_run(self.run(name), with_metrics=False).run_id

    def ledger(self) -> list[dict]:
        p = self.root / "memory" / "experiments" / "test_ledger.jsonl"
        return [json.loads(x) for x in p.read_text().splitlines()] if p.is_file() else []


def physical(X: np.ndarray) -> np.ndarray:
    """HIGGS-like columns (the object transformer takes logarithms of pair quantities): azimuths uniform inside the
    ranges of higgs.objformer, pseudorapidities clipped to its |eta| limits, every other column positive. The labels
    still shift the transverse momenta and the masses."""
    rng = np.random.default_rng(11)
    X = X.copy()
    for j, name in enumerate(FEATURE_NAMES):
        if name in PHI_RANGES:
            X[:, j] = rng.uniform(*PHI_RANGES[name], X.shape[0])
        elif name in ETA_MAX:
            X[:, j] = np.clip(X[:, j], -ETA_MAX[name], ETA_MAX[name])
        else:
            X[:, j] = np.abs(X[:, j]) + 0.2
    return X.astype(np.float32)


@pytest.fixture(scope="module")
def project(tmp_path_factory) -> Project:
    """A temporary labmind project (2,000 synthetic rows, protocol ranges) with one completed run per entry of RUNS,
    trained once for the module."""
    root = tmp_path_factory.mktemp("sym8") / "proj"
    assert REPO.resolve() not in root.resolve().parents  # never the repository's runs, ledger or memory
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("LABMIND_HOME", str(tmp_path_factory.mktemp("labmind_home")))
        (root / "data" / "raw").mkdir(parents=True)
        (root / "configs").mkdir()
        (root / "labmind.yaml").write_text("name: sym8\ntrain_command: \"{python} -m higgs.train --config {config} "
                                           "--seed {seed} {overrides}\"\nprimary_metric: auc\nprimary_split: val\n"
                                           "metric_mode: max\nglobal_memory: true\n")
        write_synthetic_csv(root / "data" / "raw" / "HIGGS.csv.gz")
        prepare(root / "data" / "raw" / "HIGGS.csv.gz", root / "data" / "processed", expected_rows=N_ROWS,
                chunk_rows=700, verbose=False)
        xp = root / "data" / "processed" / "X.npy"
        np.save(xp, physical(np.load(xp)))
        (root / "configs" / "tiny.yaml").write_text(TINY)
        mp.chdir(root)
        assert find_project().root.resolve() == root.resolve()
        for name, sections in RUNS.items():
            cfg = yaml.safe_load(TINY)
            for key, value in sections.items():
                cfg[key] = value if key in ("model", "schedule") else {**cfg.get(key, {}), **value}
            cfg["experiment"] = {"name": name}
            (root / "configs" / f"{name}.yaml").write_text(yaml.safe_dump(cfg))
            assert train.main(["--config", f"configs/{name}.yaml"]) == 0, name
    p = Project(root)
    ck = p.run("invariant") / "checkpoints" / "last.pt"
    payload = torch.load(ck, map_location="cpu", weights_only=True)
    payload["model"]["blocks.0.linear.weight"][:, ANGLES] = 0.0
    torch.save(payload, ck)
    return p


@pytest.fixture(autouse=True)
def in_project(project, monkeypatch):
    monkeypatch.chdir(project.root)  # data.root is relative to the project root, as in the real project


def stem(split: str, checkpoint: str) -> str:
    return split if checkpoint == "final" else f"{split}@{checkpoint}"


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def listing(d: Path) -> dict[str, tuple[int, int]]:
    return {p.name: (p.stat().st_size, p.stat().st_mtime_ns) for p in (d / "eval").iterdir()}


def network(d: Path, checkpoint: str) -> torch.nn.Module:
    cfg = yaml.safe_load((d / "config.yaml").read_text())
    model = build_model(len(FEATURE_NAMES), cfg["model"])
    saved = torch.load(d / "checkpoints" / f"{evaluate.checkpoint_file(checkpoint)}.pt", weights_only=True)
    model.load_state_dict(saved["model"])
    return model.eval()


def rows(project: Project, part: slice) -> tuple[torch.Tensor, torch.Tensor]:
    X, y = np.load(project.root / "data" / "processed" / "X.npy"), np.load(project.root / "data" / "processed" / "y.npy")
    return torch.from_numpy(X[part].copy()), torch.from_numpy(y[part].astype(np.float32))


def the_group(project: Project, part: slice = TRAIN) -> SymmetryGroup:
    return SymmetryGroup.from_data(np.load(project.root / "data" / "processed" / "X.npy")[part], 0, len(FEATURE_NAMES))


def without_time(path: Path) -> str:
    doc = json.loads(path.read_text())
    assert isinstance(doc.pop("evaluated_at"), str)
    return json.dumps(doc, indent=2)


# ---------------------------------------------------------------- off: nothing changes
@pytest.mark.parametrize("name,checkpoint", [("tiny", "final"), ("mlp-bn", "ema1_best"), ("tabm", "ema1_best")])
def test_off_is_the_plain_readout_unchanged(project, name, checkpoint, monkeypatch):
    def no_group(cfg_data):
        raise AssertionError("the symmetry group (the protocol's training rows) was read with the option off")

    monkeypatch.setattr(evaluate, "symmetry_group", no_group)
    d = project.run(name)
    before = listing(d) if (d / "eval").is_dir() else {}
    js, npz = d / "eval" / f"{stem('val', checkpoint)}.json", d / "eval" / f"{stem('val', checkpoint)}_scores.npz"
    a = evaluate_run(d, "val", checkpoint, device="cpu")
    text_a, za = without_time(js), load_npz(npz)
    b = evaluate_run(d, "val", checkpoint, device="cpu", symmetry_copies=1)
    text_b, zb = without_time(js), load_npz(npz)
    assert text_a == text_b and json.loads(js.read_text())["checkpoint"] == checkpoint
    assert {k: v for k, v in a.items() if k != "evaluated_at"} == {k: v for k, v in b.items() if k != "evaluated_at"}
    assert "symmetry" not in a and ("members" in a) == (name == "tabm")
    assert list(za) == list(zb) == ["y", "score"]
    assert all(za[k].dtype == zb[k].dtype and np.array_equal(za[k], zb[k]) for k in za)
    assert set(listing(d)) - set(before) <= {js.name, npz.name}  # no other file, no *_sym* file
    # today's readout: the network on the rows as given
    xv, yv = rows(project, VAL)
    _, s = predict(network(d, checkpoint), xv, yv, 65536)
    assert np.array_equal(za["score"], s.astype(np.float32)) and a["auc"] == roc_auc(yv.numpy(), s)


def test_off_prints_and_ledgers_as_before(project, capsys, monkeypatch):
    def no_group(cfg_data):
        raise AssertionError("the symmetry group (the protocol's training rows) was read with the option off")

    monkeypatch.setattr(evaluate, "symmetry_group", no_group)
    d, rid = project.run("tiny"), project.run_id("tiny")
    lines = []
    for extra in ([], ["--symmetry-copies", "1"]):
        n = len(project.ledger())
        assert evaluate.main([rid, "--split", "test", "--device", "cpu", "--reason", REASON, *extra]) == 0
        js = json.loads((d / "eval" / "test.json").read_text())
        (entry,) = project.ledger()[n:]
        assert set(entry) == {"at", "run_id", "split", "checkpoint", "reason", "metrics"}
        assert (entry["run_id"], entry["split"], entry["checkpoint"], entry["reason"]) == (rid, "test", "final", REASON)
        assert entry["metrics"] == {"auc": js["auc"], "discovery_z": js["discovery_z"]}
        out = capsys.readouterr().out
        z = js["discovery_z"]
        z_txt = f"{z:.2f}" if z is not None and np.isfinite(z) else "n/a"
        accesses = sum(e["run_id"] == rid for e in project.ledger())
        assert out == (f"{find_project().rel(d)} [test, final]: AUC {js['auc']:.5f} ± {js['auc_se']:.5f}, accuracy "
                       f"{js['accuracy']:.4f}, discovery Z {z_txt} | test accesses: this run {accesses}, project "
                       f"{len(project.ledger())}\n")
        lines.append(out.split(" | ")[0])
    assert lines[0] == lines[1]
    assert not any("sym" in f for f in os.listdir(d / "eval"))


# ---------------------------------------------------------------- the eight copies, every model kind
KINDS = [("tiny", "final"), ("mlp-bn", "ema1_best"), ("mlp-bn-live", "ema1_best"), ("obj", "ema1_best"),
         ("obj-pairs", "ema1_best"), ("tabm", "ema1_best")]


@pytest.mark.parametrize("name,checkpoint", KINDS, ids=[k[0] for k in KINDS])
def test_the_eight_copies_and_their_files(project, name, checkpoint, capsys):
    d = project.run(name)
    n_ledger = len(project.ledger())
    plain = evaluate_run(d, "val", checkpoint, device="cpu")
    zp = load_npz(d / "eval" / f"{stem('val', checkpoint)}_scores.npz")
    before = listing(d)
    out = evaluate_run(d, "val", checkpoint, device="cpu", symmetry_copies=8)
    written = {f for f, v in listing(d).items() if before.get(f) != v}
    sym8 = f"{checkpoint}_sym8"
    assert written == {f"val@{sym8}.json", f"val@{sym8}_scores.npz"}  # the plain files are left as they are
    assert len(project.ledger()) == n_ledger  # a validation readout is not ledgered
    z = load_npz(d / "eval" / f"val@{sym8}_scores.npz")
    js = json.loads((d / "eval" / f"val@{sym8}.json").read_text())
    n = RANGES["val"][1] - RANGES["val"][0]

    # the score file: exactly y (uint8, n), copies (float32, (8, n)) and score (float32: the float64 mean, cast)
    assert list(z) == ["y", "copies", "score"]
    assert z["y"].dtype == np.uint8 and z["y"].shape == (n,) and np.array_equal(z["y"], zp["y"])
    assert z["copies"].dtype == np.float32 and z["copies"].shape == (N_ELEMENTS, n) == (8, n)
    mean64 = z["copies"].astype(np.float64).mean(axis=0)
    assert z["score"].dtype == np.float32 and z["score"].shape == (n,)
    assert np.array_equal(z["score"], mean64.astype(np.float32))

    # copy 0 is the plain readout's scores; copy k the network's readout of group.apply(rows, k), the group of the
    # protocol's training rows [0, 1200); the copies differ (the network reads the angle columns)
    assert np.abs(z["copies"][0].astype(np.float64) - zp["score"].astype(np.float64)).max() <= 1e-6
    group = the_group(project)
    xv, yv = rows(project, VAL)
    model = network(d, checkpoint)
    want = np.stack([predict(model, group.apply(xv, k), yv, 65536)[1] for k in range(N_ELEMENTS)])
    assert np.array_equal(z["copies"].astype(np.float64), want)
    assert all(not np.array_equal(want[0], want[k]) for k in range(1, N_ELEMENTS))

    # the json: the plain readout's fields of the float64 mean, the name, the epoch, n, the group
    assert js["split"] == "val" and js["checkpoint"] == out["checkpoint"] == sym8 and js["n"] == n
    saved = torch.load(d / "checkpoints" / f"{evaluate.checkpoint_file(checkpoint)}.pt", weights_only=True)
    epoch = json.loads((d / "summary.json").read_text())["epochs_completed"] if checkpoint == "final" else \
        saved["epoch"]
    assert js["epoch"] == plain["epoch"] == epoch
    assert js["auc"] == out["auc"] == roc_auc(z["y"].astype(bool), mean64)
    yy, pp = z["y"].astype(np.float64), np.clip(mean64, 1e-12, 1 - 1e-12)  # E033's BCE of the mean
    assert js["loss"] == pytest.approx(float(-np.mean(yy * np.log(pp) + (1 - yy) * np.log1p(-pp))), rel=1e-12)
    assert js["symmetry"] == {
        "copies": 8,
        "half_periods": {FEATURE_NAMES[j]: float(group.half_period[j]) for j in group.azimuthal},
        "centres": {FEATURE_NAMES[j]: float(group.centre[j]) for j in group.azimuthal + group.pseudorapidity},
        "elements": list(ELEMENT_NAMES)}
    assert list(js["symmetry"]["half_periods"]) == [f for f in FEATURE_NAMES if f.endswith("_phi")]
    pj = json.loads((d / "eval" / f"{stem('val', checkpoint)}.json").read_text())
    assert set(pj) - {"members"} <= set(js) and set(js) - set(pj) == {"symmetry"}  # the plain layout, plus symmetry
    assert ("members" in plain) == (name == "tabm") and "members" not in js
    assert js.get("bn_reestimate") == plain.get("bn_reestimate")
    assert js.get("bn_live_statistics") == plain.get("bn_live_statistics") == (True if name == "mlp-bn-live" else None)
    if name == "mlp-bn-live":  # I005's warning, for the plain readout and for the eight copies
        assert capsys.readouterr().err.count("WARNING") == 2
    for key in ("auc_nodup", "n_nodup", "twin_index"):  # I007's fields of a validation readout, of the mean
        assert key in js and key in pj


def test_a_network_blind_to_the_angle_columns_gives_eight_equal_copies(project):
    d = project.run("invariant")
    plain = evaluate_run(d, "val", "final", device="cpu")
    out = evaluate_run(d, "val", "final", device="cpu", symmetry_copies=8)
    z, zp = load_npz(d / "eval" / "val@final_sym8_scores.npz"), load_npz(d / "eval" / "val_scores.npz")
    assert all(np.array_equal(z["copies"][k], z["copies"][0]) for k in range(N_ELEMENTS))
    assert np.array_equal(z["copies"][0], zp["score"]) and np.array_equal(z["score"], zp["score"])
    assert out["auc"] == plain["auc"]
    group, (xv, _) = the_group(project), rows(project, VAL)  # ... while the rows themselves move under the group
    assert all(not torch.equal(group.apply(xv, k), xv) for k in range(1, N_ELEMENTS))


def test_the_group_is_the_protocols_training_rows_whatever_the_run_trained_on(project):
    out = evaluate_run(project.run("limited"), "val", "final", device="cpu", symmetry_copies=8)
    full, first = (evaluate.symmetry_record(the_group(project, part)) for part in (TRAIN, slice(0, 600)))
    assert full["half_periods"] != first["half_periods"]  # the two readings differ on these rows
    assert out["symmetry"] == full


def test_training_rows_given_as_indices_are_read_through_them(project, monkeypatch):
    """A protocol without contiguous rows (hackathon, defined on the full 11M rows only, so its indices are faked here):
    the group of its training rows, read chunk by chunk through the index, is the group of those rows gathered whole."""
    from higgs import data
    from higgs.symmetry import column_ranges

    X = np.load(project.root / "data" / "processed" / "X.npy")
    idx = np.sort(np.random.default_rng(5).choice(N_ROWS, 900, replace=False))
    asked = []
    monkeypatch.setattr(data, "split_rows", lambda cfg, split, n: asked.append((split, cfg.get("train_limit"))) or idx)
    g = evaluate.symmetry_group({"root": "data/processed", "protocol": "hackathon", "features": "low",
                                 "train_limit": 100})
    ref = SymmetryGroup.from_data(X[idx, 0:21], 0, 21)
    assert asked == [("train", None)]
    assert all(np.array_equal(getattr(g, k), getattr(ref, k)) for k in ("lo", "hi", "half_period", "centre"))
    assert (g.azimuthal, g.pseudorapidity, g.names) == (ref.azimuthal, ref.pseudorapidity, ref.names)
    gathered = evaluate._GatheredRows(np.load(project.root / "data" / "processed" / "X.npy", mmap_mode="r"), idx, 0, 21)
    lo, hi = column_ranges(gathered, chunk_rows=128)  # several chunks
    assert np.array_equal(lo, X[idx, 0:21].min(0)) and np.array_equal(hi, X[idx, 0:21].max(0))


# ---------------------------------------------------------------- the test split: ledger and names
def test_a_test_readout_is_ledgered_once_per_run_under_the_sym8_name(project, capsys):
    names = ["obj-pairs", "mlp-bn"]
    ids = [project.run_id(x) for x in names]
    before = {x: listing(project.run(x)) for x in names}
    n = len(project.ledger())
    assert evaluate.main([*ids, "--split", "test", "--checkpoint", "ema1_best", "--symmetry-copies", "8", "--device",
                          "cpu", "--reason", REASON]) == 0
    new = project.ledger()[n:]
    assert sorted(e["run_id"] for e in new) == sorted(ids)
    printed = capsys.readouterr().out.splitlines()
    assert len(printed) == 2 and all("[test, ema1_best_sym8]: AUC " in line and "| test accesses: this run 1, project"
                                     in line for line in printed)
    for x in names:
        d = project.run(x)
        assert {f for f, v in listing(d).items() if before[x].get(f) != v} == {"test@ema1_best_sym8.json",
                                                                               "test@ema1_best_sym8_scores.npz"}
        js = json.loads((d / "eval" / "test@ema1_best_sym8.json").read_text())
        z = load_npz(d / "eval" / "test@ema1_best_sym8_scores.npz")
        auc = roc_auc(z["y"].astype(bool), z["copies"].astype(np.float64).mean(axis=0))
        (entry,) = [e for e in new if e["run_id"] == load_run(d, with_metrics=False).run_id]
        assert (entry["split"], entry["checkpoint"], entry["reason"]) == ("test", "ema1_best_sym8", REASON)
        assert abs(entry["metrics"]["auc"] - auc) <= 1e-9 and abs(js["auc"] - auc) <= 1e-9
        assert entry["metrics"] == {"auc": js["auc"], "discovery_z": js["discovery_z"]}
        assert (js["split"], js["checkpoint"], js["n"], js["symmetry"]["copies"]) == ("test", "ema1_best_sym8", 400, 8)
        assert js["epoch"] == torch.load(d / "checkpoints" / "ema1_best.pt", weights_only=True)["epoch"]
        assert "auc_nodup" not in js  # never on test
    # labmind reads the readout under its name, as test@best
    from labmind import api
    res = api.delong(ids[0], ids[1], split="test@ema1_best_sym8", project_dir=project.root)
    aucs = [json.loads((project.run(x) / "eval" / "test@ema1_best_sym8.json").read_text())["auc"] for x in names]
    assert res["auc_a"] == pytest.approx(aucs[0], abs=1e-12) and res["auc_b"] == pytest.approx(aucs[1], abs=1e-12)


def test_another_checkpoint_is_named_after_it(project):
    d, rid = project.run("tiny"), project.run_id("tiny")
    n = len(project.ledger())
    out = evaluate_run(d, "test", "final", reason=REASON, device="cpu", symmetry_copies=8)
    (entry,) = project.ledger()[n:]
    assert entry["checkpoint"] == out["checkpoint"] == "final_sym8" and entry["run_id"] == rid
    assert out["test_accesses"]["project_total"] == n + 1
    assert (d / "eval" / "test@final_sym8.json").is_file() and (d / "eval" / "test@final_sym8_scores.npz").is_file()


# ---------------------------------------------------------------- refusals, before anything is written
@pytest.mark.parametrize("bad", [0, 2, 4, 7, 9, 16, -8, True, 8.0, "8", None])
def test_other_values_are_refused(project, bad):
    d = project.run("tiny")
    before, n = listing(d), len(project.ledger())
    with pytest.raises(ValueError, match="must be 8"):
        evaluate_run(d, "test", "final", reason=REASON, device="cpu", symmetry_copies=bad)
    assert listing(d) == before and len(project.ledger()) == n


@pytest.mark.parametrize("value", ["0", "2", "4", "16"])
def test_the_command_line_refuses_other_values(project, capsys, value):
    d = project.run("tiny")
    before, n = listing(d), len(project.ledger())
    with pytest.raises(SystemExit) as exc:
        evaluate.main([project.run_id("tiny"), "--split", "test", "--symmetry-copies", value, "--device", "cpu",
                       "--reason", REASON])
    assert exc.value.code == 2 and "--symmetry-copies must be 8" in capsys.readouterr().err
    assert listing(d) == before and len(project.ledger()) == n


def test_no_angle_columns_no_copies_and_no_test_readout_without_a_reason(project):
    d = project.run("high")
    before, n = listing(d), len(project.ledger())
    with pytest.raises(ValueError, match="no azimuthal or pseudorapidity column"):
        evaluate_run(d, "test", "final", reason=REASON, device="cpu", symmetry_copies=8)
    d2 = project.run("mlp-bn")
    before2 = listing(d2)
    with pytest.raises(ValueError, match="reason"):
        evaluate_run(d2, "test", "ema1_best", device="cpu", symmetry_copies=8)
    assert listing(d) == before and listing(d2) == before2 and len(project.ledger()) == n
